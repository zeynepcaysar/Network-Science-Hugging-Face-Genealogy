"""Replicate files of the ladder: one file per simulated network, written once and read back by key (MODEL-01, MODEL-02; D-06).

A replicate is the statistics of one network (validation.measure), kept as arrays in data/.cache/ladder/ (load.DATA, so HFG_DATA moves
it; git-ignored with the rest of data/):

    rep_{block}_{version}_{group}_{rung}_{seed}.npz        arrays of numbers and the text of its stamp, nothing else

    block    the stage that asked for the network: "ladder" here; later plans add "step", "alpha", "forecast", "limits" and so on
    rung     the name in the file name and in the tables; the random numbers follow the rung of the spec (see make_task)

Interruption (MODEL-01). A file is complete or absent: write() fills a temp file in the same folder (its name holds the process id) and
os.replace()s it onto the final name, so a killed run leaves at most a temp file that no reader looks at. run() grows only the networks
whose file is missing, unreadable or written under another stamp, so a repeated run grows nothing and a killed one grows what is left.

The stamp (md5) covers the settings, the labels, the step, the numpy version and validation.STATS_VERSION: a network whose parameters,
step or statistics code changed counts as missing. read() uses np.load(allow_pickle=False), so a file can hold arrays and nothing that
could run code (T-08-01), and it checks the stamp before it returns anything.

Ordering (MODEL-02). Nothing here depends on which worker finishes first: every network has its own file and the table stage reads the
files by key in seed order, so the table has the same bytes whatever --max-workers is.

    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1", ladder.POOLED_SEEDS)
    ladder_runs.run([task], max_workers=4)          # prints counts and seconds, never a statistic
    arrays = ladder_runs.read(ladder_runs.path_for(task, seed), ladder_runs.stamp_for(task, seed))     # None when missing or stale
"""
import gc
import hashlib
import json
import os
import re
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import load
from rq2lib import ladder, stagekit, validation, validation_rule

KEY = re.compile(r"[A-Za-z0-9_-]+")     # what a block, version, group or rung may be made of: nothing that is a path
CHUNK = 10                              # networks per work item: the schedule is built once per item and the worker process is then renewed
READ_ERRORS = (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error)   # a file that cannot be read counts as absent


class TaskFailed(RuntimeError):
    """A work item failed: the message names its key (block, version, group, rung, seeds) and the error."""


# ---------------------------------------------------------------- files
def cache_root():
    """The folder of the replicate files: load.DATA / ".cache" / "ladder" (not created until a file is written)."""
    return load.DATA / ".cache" / "ladder"


def _key(text, what):
    if not isinstance(text, str) or not KEY.fullmatch(text):
        raise ValueError(f"{what} must be made of letters, digits, '_' and '-', not {text!r}")
    return text


def _seed(seed):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"a seed must be an integer, not {seed!r}")
    return int(seed)


def path_of(root, block, version, group, rung, seed):
    """root / rep_{block}_{version}_{group}_{rung}_{seed}.npz; ValueError for a key that is not made of letters, digits, '_' and '-'."""
    name = "_".join(("rep", _key(block, "block"), _key(version, "version"), _key(group, "group"), _key(rung, "rung"), str(_seed(seed))))
    return Path(root) / (name + ".npz")


def _plain(value):
    """json default: numpy scalars as numbers, anything else is refused (a spec holds numbers, text, tuples and dicts)."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not part of a stamp")


def stamp_of(spec, labels, step):
    """The md5 text over the settings, the labels, the step, numpy's version and validation.STATS_VERSION."""
    payload = {"spec": spec, "labels": list(labels), "step": float(step), "numpy": np.__version__, "statistics": validation.STATS_VERSION}
    return hashlib.md5(json.dumps(payload, sort_keys=True, default=_plain).encode("utf-8")).hexdigest()


def write(path, arrays, stamp):
    """Write arrays and the stamp as an npz: temp file in the folder of path, then os.replace, so the file is complete or absent.

    ValueError for an array of objects (nothing may need a pickle) or one named "stamp". A failed write leaves neither a final nor a temp file.
    """
    path = Path(path)
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    if "stamp" in arrays:
        raise ValueError('an array may not be named "stamp"')
    bad = [name for name, value in arrays.items() if value.dtype == object]
    if bad:
        raise ValueError(f"arrays of objects are never stored (allow_pickle is off): {bad}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp, "wb") as handle:
            np.savez(handle, stamp=np.array(stamp), **arrays)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def read(path, stamp):
    """{name: array} of a replicate file written under this stamp; None when it is absent, unreadable, truncated or of another stamp."""
    try:
        with np.load(path, allow_pickle=False) as found:
            if "stamp" not in found.files or str(found["stamp"]) != stamp:
                return None
            return {name: found[name] for name in found.files if name != "stamp"}
    except READ_ERRORS:
        return None


def measure(net):
    """{statistic: 0-d array} of one network: validation.statistics, after the gate of D-07 (a network with aging is refused until it is closed)."""
    validation_rule.require_decision(net)
    return {name: np.array(value, np.float64) for name, value in validation.statistics(net).items()}


# ---------------------------------------------------------------- tasks
def make_task(block, version, group, rung, seeds, spec=None, step=load.SIM_STEP):
    """The dict run() takes: one (block, version, group, rung) with its seeds, the spec that is grown and the step.

    Without a spec the settings of the rung are used (ladder.settings), and a rung that ladder.py does not define raises ValueError naming
    it; the block "ladder" always comes this way and refuses a spec, so the rungs of the ladder come from the parameter files only. With a
    spec (a dict with the keys of ladder.SPEC_KEYS, for the blocks of the later plans) that dict is grown and stamped, `rung` is only the
    name in the file name and the tables (letters, digits, '_' and '-'), and the random numbers follow spec["rung"] (labels_of), so that a
    plan that grows one rung at several steps or settings can share one stream. FileNotFoundError, naming the stage to run, when a parameter
    file is missing.
    """
    _key(block, "block"), _key(rung, "rung"), _key(group, "group")
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    seeds = tuple(_seed(s) for s in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of distinct integers")
    step = float(step)
    if not 0.0 <= step <= 1.0:
        raise ValueError(f"step must be in [0, 1], got {step}")
    if spec is None:
        spec = ladder.settings(version, group, rung)
    else:
        if block == "ladder":
            raise ValueError('the block "ladder" takes its rungs from the parameter files and refuses a spec')
        spec = dict(spec)
        if set(spec) != set(ladder.SPEC_KEYS):
            raise ValueError(f"a spec has exactly the keys {ladder.SPEC_KEYS}, not {sorted(spec)}")
        _key(spec["rung"], "the rung of a spec")
    return {"block": block, "version": version, "group": group, "rung": rung, "seeds": seeds, "spec": spec, "step": step}


def labels_of(task, seed):
    """The label tuple of one network of a task: ladder.labels(block, version, group, spec["rung"], seed)."""
    return ladder.labels(task["block"], task["version"], task["group"], task["spec"]["rung"], seed)


def path_for(task, seed):
    """The replicate file of one network of a task (the rung of the task is in the name)."""
    return path_of(cache_root(), task["block"], task["version"], task["group"], task["rung"], seed)


def stamp_for(task, seed):
    """The stamp that the replicate file of one network of a task must carry."""
    return stamp_of(task["spec"], labels_of(task, seed), task["step"])


def missing_seeds(task):
    """The seeds of a task whose file is absent, unreadable or written under another stamp, in the order of the task."""
    return [seed for seed in task["seeds"] if read(path_for(task, seed), stamp_for(task, seed)) is None]


def key_text(task, seeds):
    """'block version group rung seeds a-b' for messages."""
    return f"{task['block']} {task['version']} {task['group']} {task['rung']} seeds {min(seeds)}-{max(seeds)}"


# ---------------------------------------------------------------- the run
def _work(task, seeds, replicate):
    """One work item in a worker process: grow, measure and write the networks of these seeds; returns the seconds and the peak memory."""
    start = time.time()
    schedule = None
    for seed in seeds:
        if replicate is None:
            if schedule is None:
                schedule = ladder.schedule_of(task["version"], task["group"])
            net = ladder.grow(schedule, task["spec"], labels_of(task, seed), task["step"])
            arrays = measure(net)
            del net
        else:
            arrays = replicate(task, seed)
        write(path_for(task, seed), arrays, stamp_for(task, seed))
        gc.collect()
    return {"seconds": time.time() - start, "peak_mb": stagekit.peak_memory_mb()}


def run(tasks, max_workers, replicate=None):
    """Grow the networks that are missing, ten per work item, in at most max_workers processes; returns {"grown": n, "complete": m}.

    Prints how many networks are to grow and how many are complete, then the seconds so far and the projected end after every work item;
    never a statistic. replicate(task, seed) -> arrays, a function of a stage module, replaces the grow-and-measure pair where a stage
    grows or measures differently. The first failed work item stops the run (TaskFailed naming its key); files that are finished stay.
    """
    items, complete = [], 0
    for task in tasks:
        missing = missing_seeds(task)
        complete += len(task["seeds"]) - len(missing)
        items += [(task, tuple(missing[i:i + CHUNK])) for i in range(0, len(missing), CHUNK)]
    total = sum(len(seeds) for _, seeds in items)
    print(f"note: {total} networks to grow ({complete} complete)", flush=True)
    if total == 0:
        return {"grown": 0, "complete": complete}
    start, grown = time.time(), 0
    pool = ProcessPoolExecutor(max_workers=max_workers, max_tasks_per_child=1)
    futures = {pool.submit(_work, task, seeds, replicate): (task, seeds) for task, seeds in items}
    try:
        for future in as_completed(futures):
            task, seeds = futures[future]
            try:
                done = future.result()
            except Exception as e:  # a failed item stops the run; what is finished stays
                raise TaskFailed(f"{key_text(task, seeds)} failed: {type(e).__name__}: {e}") from e
            grown += len(seeds)
            spent = time.time() - start
            end = time.strftime("%H:%M", time.localtime(start + spent * total / grown))
            peak = done["peak_mb"]
            print(f"note: {grown}/{total} networks, {spent:.0f}s so far, projected end {end}; {key_text(task, seeds)} took {done['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return {"grown": grown, "complete": complete}
