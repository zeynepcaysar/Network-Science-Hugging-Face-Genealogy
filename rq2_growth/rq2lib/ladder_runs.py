"""Replicate files of the ladder: one file per simulated network, written once and read back by key (MODEL-01, MODEL-02; D-06).

A replicate is what the later stages read of one network (measure below), kept as arrays in data/.cache/ladder/ (load.DATA, so HFG_DATA moves
it; git-ignored with the rest of data/):

    rep_{block}_{version}_{group}_{rung}_{seed}.npz        arrays of numbers and the text of its stamp, nothing else

    block    the stage that asked for the network: "ladder" here; later plans add "step", "alpha", "forecast", "limits" and so on
    rung     the name in the file name and in the tables; the random numbers follow the rung of the spec (see make_task)

Interruption (MODEL-01). A file is complete or absent: write() fills a temp file in the same folder (its name holds the process id) and
os.replace()s it onto the final name, so a killed run leaves at most a temp file that no reader looks at. run() grows only the networks
whose file is missing, unreadable or written under another stamp, so a repeated run grows nothing and a killed one grows what is left.

The stamp (md5) covers the settings, the labels, the step, the numpy version, validation.STATS_VERSION and the fixed x_min and minimum tail of the
tail fit: a network whose parameters or step changed counts as missing, and one whose statistics changed when STATS_VERSION was raised with them. read() uses np.load(allow_pickle=False), so a file can hold arrays and nothing that
could run code (T-08-01), and it checks the stamp before it returns anything.

The origin (since 2026-12-27, WR-04 of the Phase 8 review). The stamp does not cover the arrival schedule, the simulator or the code of measure(). Every file written since then
therefore also holds origin_of(): the md5 of the code that grew and measured it (docstrings and comments left out) and of the arrivals it was grown on. read_of() and
missing_seeds() treat a file whose origin is not the present one as missing. A file without an origin is from before the guard and is read as it was: the frozen data and that
code had not changed, and no network was grown again for the guard. The stamps are what they were.

Ordering (MODEL-02). Nothing here depends on which worker finishes first: every network has its own file and the table stage reads the
files by key in seed order, so the table has the same bytes whatever --max-workers is.

    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1", ladder.POOLED_SEEDS)
    ladder_runs.run([task], max_workers=4)          # prints counts and seconds, never a statistic
    arrays = ladder_runs.read_of(task, seed)        # None when missing or stale

The simulator step (plan 08-06). run() refuses, before it grows anything, a task whose step is not the committed one of its class: the rungs with an
age curve (M3, the joint fit) take the step in results/rq2/numbers_ladder_step.csv under chosen_divisor_aged, the others the one under
chosen_divisor_aging_free (check_step, chosen_step; rq2_growth/ladder_step.py writes the file). Only the block "step" of that stage may grow another
step. Every replicate of a network with aging carries rule_stamp() of validation_rule, the md5 of the closed degree-shape rule. pilot() times one
network per task kind without measuring it.
"""
import gc
import hashlib
import inspect
import json
import math
import os
import re
import textwrap
import time
import types
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import events, forward_sim, ladder, stagekit, tail_fit, turnover, validation, validation_rule

KEY = re.compile(r"[A-Za-z0-9_-]+")     # what a block, version, group or rung may be made of: nothing that is a path
CHUNK = 10                              # networks per work item: the schedule is built once per item and the worker process is then renewed
AGED_CHUNK = 2                          # the same for a network with aging, which takes 10 to 15 times longer (plan 08-07: ladder_chunk)
READ_ERRORS = (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error)   # a file that cannot be read counts as absent
STEP_NUMBERS = "numbers_ladder_step"    # results/rq2/<this>.csv: the chosen step of each class of rungs, written by rq2_growth/ladder_step.py (plan 08-06)
STEP_CLASSES = ("aged", "aging_free")   # the rungs with an age curve (ladder.AGED_RUNGS) and the others; each has its own step
_noted = set()                          # the default-step notes already printed by this process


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
    payload = {"spec": spec, "labels": list(labels), "step": float(step), "numpy": np.__version__, "statistics": validation.STATS_VERSION,
               "tail": [tail_fit.XMIN, tail_fit.MIN_TAIL]}
    return hashlib.md5(json.dumps(payload, sort_keys=True, default=_plain).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the origin: what the stamp leaves out (WR-04)
ORIGIN = "origin"        # the name under which a replicate file holds it
IN_THE_SPEC = "in the spec"   # the arrivals of a task whose spec names its start state by an md5 (the forecast)
_code, _arrivals = {}, {}


def _ours(value):
    """True for a module or function of this repository (load.py, rq2lib, a stage): not for a package."""
    try:
        path = Path(inspect.getsourcefile(value) or "").resolve()
    except TypeError:
        return False
    return Path(load.__file__).resolve().parent in path.parents and "site-packages" not in path.parts


def _names_of(code):
    """Every global and attribute name that a code object uses, nested functions included."""
    out = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            out |= _names_of(const)
    return out


def code_md5(*functions):
    """md5 over the source of these functions and of every function of this repository that they call, docstrings and comments left out, with the plain constants they read."""
    key = tuple(functions)
    if key not in _code:
        seen, todo = {}, list(functions)
        while todo:
            f = inspect.unwrap(todo.pop())
            name = f"{Path(inspect.getsourcefile(f)).name}:{f.__qualname__}"   # not the module: that of a stage is __main__ here and __mp_main__ in a worker process
            if name in seen:
                continue
            names, scope = _names_of(f.__code__), f.__globals__
            modules = [scope[n] for n in names if isinstance(scope.get(n), types.ModuleType) and _ours(scope[n])]
            found = [value for n in sorted(names) for value in [scope.get(n)] + [getattr(m, n, None) for m in modules] if value is not None]
            constants = sorted(repr(v) for v in found if isinstance(v, (int, float, str, tuple)) and not isinstance(v, bool))
            seen[name] = validation_rule.rule_stamp(textwrap.dedent(inspect.getsource(f))) + repr(constants)
            todo += [v for v in found if isinstance(v, types.FunctionType) and _ours(v)]
        _code[key] = hashlib.md5("\n".join(f"{n} {seen[n]}" for n in sorted(seen)).encode("utf-8"), usedforsecurity=False).hexdigest()
    return _code[key]


def arrivals_md5(schedule):
    """md5 over the arrivals of a schedule: the entry second and the id of every root, the second and the number of parents of every slot."""
    digest = hashlib.md5(usedforsecurity=False)
    for values in (schedule.root_sec, schedule.slot_sec, schedule.slot_m):
        digest.update(np.ascontiguousarray(values, np.int64).tobytes())
    digest.update("\n".join(map(str, schedule.root_ids if schedule.root_ids is not None else ())).encode("utf-8"))
    return digest.hexdigest()


def origin_of(task, replicate=None, schedule=None):
    """"<md5 of the code> <md5 of the arrivals>" of the networks of a task: the simulator and measure(), or replicate(), the function of a stage that grows its own way."""
    if replicate is not None:
        return f"{code_md5(replicate, forward_sim.simulate_forward, measure)} {IN_THE_SPEC}"
    key = (str(load.DATA), task["version"], task["group"])
    if schedule is not None:
        _arrivals[key] = arrivals_md5(schedule)
    elif key not in _arrivals:
        _arrivals[key] = arrivals_md5(ladder.schedule_of(task["version"], task["group"]))
    return f"{code_md5(load.simulate, ladder.grow, measure)} {_arrivals[key]}"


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


def measure(net, window=None, node_sec=None, since=None):
    """{name: array} of one network: everything the table, the diagnostics and the figures of the later plans read, so no network is grown twice.

    The same function reads a real and a simulated network, after the gate of D-07 (a network with aging is refused until the rule of plan
    08-05 is closed). window (start, end) in epoch seconds is the window of the young share (default events.family_window(net); the real network
    passes fitness_real.window() and node_sec=load.supplement_sec(net), a simulated one neither); `since` (epoch second) moves the histogram and the
    four shares to the children dated at or after it (the forecast), while the monthly arrays always cover the 34 months of turnover.window_months().

    Scalars (0-d): n_nodes, n_edges, leaf_share, top10_share, young and young_hits (counted hits of the last 12 months whose parent is under 90 days
    old, and all such hits; no young share when there is no dated link), mean_depth, kmax_over_n, alpha5, alpha5_se and alpha5_tail (the tail
    fit of tail_fit at x_min 5: a diagnostic, never scored), overlap_new_skipped and overlap_total_skipped (months without a top-20 list), and the
    simulator's counters n_m_capped, n_edges_short and n_fallback_slots (0 for a loaded network).
    Arrays: hist_k and hist_n (the child counts that occur and the number of models with each, zeros included); overlap_new and overlap_total (34
    month-to-month overlaps, NaN where none exists, ranked by new children in the month and by all children so far); links, top1_new and top10_new
    (links of the month and those to its top 1 and top 10 by new children), top1_so_far and top10_so_far (shares of all links so far).
    """
    validation_rule.require_decision(net)
    months = turnover.window_months()
    counts = validation.child_counts(net, since)
    hist_k, hist_n = validation.degree_hist(counts)
    new, total = validation.top20_overlap(net, months, "new"), validation.top20_overlap(net, months, "total")
    young = {"young": 0, "hits": 0}
    if (net.t != load.NO_TIME).any():
        start, end = events.family_window(net) if window is None else window
        young = validation.young_share(net, events.replay(net, start, end, node_sec))
    conc = validation.concentration(net, months)
    alpha, alpha_se, alpha_tail = tail_fit.alpha_of_hist((hist_k, hist_n), tail_fit.XMIN)
    meta = net.meta
    arrays = {"hist_k": hist_k, "hist_n": hist_n, "n_nodes": net.n_nodes, "n_edges": net.n_edges,
              "leaf_share": validation.leaf_share(net, since, node_sec), "top10_share": validation.top_share(net, validation.TOP_N, since),
              "overlap_new": new["series"], "overlap_total": total["series"], "overlap_new_skipped": new["n_skipped"],
              "overlap_total_skipped": total["n_skipped"], "young": young["young"], "young_hits": young["hits"],
              "mean_depth": validation.mean_depth(net, since, node_sec), "kmax_over_n": validation.kmax_over_n(net),
              "alpha5": alpha, "alpha5_se": alpha_se, "alpha5_tail": alpha_tail,
              **{name: conc[name] for name in ("links", "top1_new", "top10_new", "top1_so_far", "top10_so_far")},
              **{name: int(meta.get(name, 0)) for name in ("n_m_capped", "n_edges_short", "n_fallback_slots")}}
    return {name: np.asarray(value) for name, value in arrays.items()}


def in_arrival_order(net, node_sec):
    """(the network, its node seconds) with the models in the order of load.arrivals_like: roots by entry second, then the others by their second (WR-03).

    A tie in a monthly top-20 list goes to the smaller node index. In a grown network that is the older model; in a loaded one it is the first id. The real side is put
    into the order of the grown side before measure() reads it, so that both follow one rule. No other statistic depends on the order.
    """
    entry, _ = load.pool_entry(net)
    root = np.bincount(net.child, minlength=net.n_nodes) == 0
    roots, others = np.flatnonzero(root), np.flatnonzero(~root)
    order = np.concatenate([roots[np.lexsort((roots, entry[roots]))], others[np.lexsort((others, net.node_sec[others]))]])
    place = np.empty(net.n_nodes, np.int64)
    place[order] = np.arange(net.n_nodes)
    nodes = None if net.nodes is None else net.nodes.iloc[order].reset_index(drop=True)
    return load.Net(net.ids[order], net.node_sec[order], place[net.parent], place[net.child], net.rel, nodes, net.meta), np.asarray(node_sec)[order]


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


def dropped_rungs(name, rungs):
    """The optional rungs that the table results/rq2/{name}.csv holds and `rungs` does not name: a request that writes it would delete their rows without a word."""
    path = load.results_dir("rq2") / f"{name}.csv"
    if not path.is_file():
        return []
    held = set(pd.read_csv(path, usecols=["rung"], dtype=str, keep_default_na=False)["rung"])
    return [rung for rung in ladder.OPTIONAL_RUNGS if rung in held and rung not in rungs]


def dropped_text(name, dropped):
    """The error message for dropped_rungs()."""
    return (f"results/rq2/{name}.csv holds {', '.join(dropped)}, which this request does not name, so its rows would be lost; run without --rungs, or delete the file first if the "
            "rung is to go")


def read_of(task, seed, replicate=None):
    """read() of one network of a task, None also when the file names another origin than the present one (origin_of); a file without an origin is from before that guard."""
    got = read(path_for(task, seed), stamp_for(task, seed))
    if got is not None and ORIGIN in got and str(got[ORIGIN]) != origin_of(task, replicate):
        return None
    return got


def missing_seeds(task, replicate=None):
    """The seeds of a task whose file is absent, unreadable or written under another stamp or origin, in the order of the task."""
    return [seed for seed in task["seeds"] if read_of(task, seed, replicate) is None]


def key_text(task, seeds):
    """'block version group rung seeds a-b' for messages."""
    return f"{task['block']} {task['version']} {task['group']} {task['rung']} seeds {min(seeds)}-{max(seeds)}"


# ---------------------------------------------------------------- the step (plan 08-06)
def _class_of_rung(rung):
    if rung not in ladder.ALL_RUNGS:
        raise ValueError(f"rung {rung!r} is not defined in ladder.py; the rungs are {ladder.ALL_RUNGS}")
    return "aged" if rung in ladder.AGED_RUNGS else "aging_free"


def _chosen_divisor(cls):
    """The divisor of load.SIM_STEP that ladder_step.py chose for a class, or None when the numbers file is absent and the class has no age curve.

    FileNotFoundError, naming the stage to run, when the file is absent and the class is the one with aging (no later stage may fall back to the
    default step unnoticed); ValueError when the file lacks the class or holds something that is not a positive whole number.
    """
    path = load.results_dir("rq2") / (STEP_NUMBERS + ".csv")
    if not path.is_file():
        if cls == "aged":
            raise FileNotFoundError(f"{path} not found - the step of a network with aging comes from rq2_growth/ladder_step.py (plan 08-06); run it first")
        if cls not in _noted:
            _noted.add(cls)
            print(f"note: {path.name} not found (run rq2_growth/ladder_step.py): the rungs without aging use the default step {load.SIM_STEP:g}", flush=True)
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    found = frame.loc[frame["name"] == f"chosen_divisor_{cls}", "value"]
    if len(found) != 1:
        raise ValueError(f"{path} has {len(found)} rows named chosen_divisor_{cls}, expected 1 (run rq2_growth/ladder_step.py)")
    text = found.iloc[0]
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise ValueError(f"{path}: chosen_divisor_{cls} is {text!r}, expected a positive whole number")
    return int(text)


def chosen_step(rung):
    """The committed simulator step for a rung: load.SIM_STEP divided by the chosen divisor of its class (plan 08-06).

    FileNotFoundError naming rq2_growth/ladder_step.py for M3 and the joint fit when the numbers file is absent; load.SIM_STEP, with a note, for the other
    rungs in that case; ValueError for a rung that ladder.py does not define.
    """
    divisor = _chosen_divisor(_class_of_rung(rung))
    return load.SIM_STEP if divisor is None else load.SIM_STEP / divisor


def check_step(task):
    """None when the step of a task is the committed one of its class, ValueError otherwise; the block "step" of ladder_step.py is exempt.

    A spec with an age curve needs the step of the class with aging, every other spec the step of the class without.
    """
    if task["block"] == "step":
        return None
    cls = "aged" if task["spec"]["aging"] is not None else "aging_free"
    divisor = _chosen_divisor(cls)
    want = load.SIM_STEP if divisor is None else load.SIM_STEP / divisor
    if not math.isclose(task["step"], want, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{key_text(task, task['seeds'])} is to be grown at step {task['step']:g}, but the committed step of the rungs "
                         f"{'with' if cls == 'aged' else 'without'} aging is {want:g} (results/rq2/{STEP_NUMBERS}.csv, rq2_growth/ladder_step.py): "
                         f"pass step=ladder_runs.chosen_step(rung)")
    return None


def _pilot_one(task):
    """One work item of pilot(): seconds to load the schedule, seconds to grow one network on the first pilot seed, peak memory; nothing is measured or written."""
    start = time.time()
    schedule = ladder.schedule_of(task["version"], task["group"])
    loaded = time.time()
    net = ladder.grow(schedule, task["spec"], labels_of(task, ladder.PILOT_SEEDS[0]), task["step"])
    done = time.time()
    del net
    return {"load_seconds": loaded - start, "seconds": done - loaded, "peak_mb": stagekit.peak_memory_mb()}


def chunk_size(chunk, task):
    """Networks per work item of a task: `chunk` is None (CHUNK), a whole number, or a function of the task (ladder_chunk)."""
    size = CHUNK if chunk is None else (chunk(task) if callable(chunk) else chunk)
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1:
        raise ValueError(f"networks per work item must be a positive whole number, got {size!r}")
    return int(size)


def ladder_chunk(task):
    """AGED_CHUNK networks per work item for a task with an age curve, CHUNK for the others (the long runs of plan 08-07 stay in small items)."""
    return AGED_CHUNK if task["spec"]["aging"] is not None else CHUNK


def pilot(tasks, workers, chunk=None):
    """Time one network per task on ladder.PILOT_SEEDS[0] and project the run; nothing is measured (no statistic exists afterwards) and no file is written.

    The tasks run at most `workers` at a time, each in its own process (one in this process when workers is 1), so the seconds are those of a loaded
    machine. Prints one line per task and a projection; returns {"kinds": [{key, version, group, rung, step, n_seeds, seconds, load_seconds, peak_mb}],
    "cpu_hours", "wall_hours", "peak_gb"}. cpu_hours counts, for the seeds of each task, the growth of every network and one schedule load per work item
    of `chunk` networks (CHUNK, or ladder_chunk); peak_gb adds the `workers` largest peaks.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if workers == 1:
        timed = [_pilot_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
            timed = [future.result() for future in [pool.submit(_pilot_one, task) for task in tasks]]
    kinds, cpu = [], 0.0
    for task, got in zip(tasks, timed):
        n = len(task["seeds"])
        key = f"{task['block']} {task['version']} {task['group']} {task['rung']}"
        kinds.append({"key": key, "version": task["version"], "group": task["group"], "rung": task["rung"], "step": task["step"], "n_seeds": n, **got})
        cpu += (n * got["seconds"] + -(-n // chunk_size(chunk, task)) * got["load_seconds"]) / 3600
        peak = got["peak_mb"]
        print(f"note: pilot {key} step {task['step']:g}: {got['seconds']:.1f} s to grow, {got['load_seconds']:.1f} s to load"
              f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    peaks = sorted((k["peak_mb"] or 0.0 for k in kinds), reverse=True)[:workers]
    out = {"kinds": kinds, "cpu_hours": cpu, "wall_hours": cpu / workers, "peak_gb": sum(peaks) / 1024}
    print(f"note: pilot projects {cpu:.2f} CPU-hours, {out['wall_hours']:.2f} hours on {workers} workers, peak memory about {out['peak_gb']:.1f} GB "
          f"({len(kinds)} networks timed)", flush=True)
    return out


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
        if task["spec"]["aging"] is not None:
            arrays = {**arrays, "rule_stamp": np.array(validation_rule.rule_stamp())}   # the rule that was closed when this network was read (plan 08-05)
        write(path_for(task, seed), {**arrays, ORIGIN: np.array(origin_of(task, replicate, schedule))}, stamp_for(task, seed))
        gc.collect()
    return {"seconds": time.time() - start, "peak_mb": stagekit.peak_memory_mb()}


def run(tasks, max_workers, replicate=None, chunk=None):
    """Grow the networks that are missing, `chunk` per work item (default CHUNK), in at most max_workers processes; returns {"grown": n, "complete": m}.

    Prints how many networks are to grow and how many are complete, then the seconds so far and the projected end after every work item;
    never a statistic. replicate(task, seed) -> arrays, a function of a stage module, replaces the grow-and-measure pair where a stage
    grows or measures differently. The first failed work item stops the run (TaskFailed naming its key); files that are finished stay.
    """
    for task in tasks:
        check_step(task)
    items, complete = [], 0
    for task in tasks:
        missing = missing_seeds(task, replicate)
        complete += len(task["seeds"]) - len(missing)
        size = chunk_size(chunk, task)
        items += [(task, tuple(missing[i:i + size])) for i in range(0, len(missing), size)]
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
