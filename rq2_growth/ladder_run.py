"""RQ2 growth-model ladder, step 1: grow the networks of the rungs and keep their statistics, one file per network (MODEL-01, MODEL-02; D-01, D-03, D-04, D-05).

Run:   python rq2_growth/ladder_run.py [--versions full no_swarm quant_collapsed] [--groups pooled Llama ...] [--rungs M0 M1 M1p M2 M3 joint gamma M1p_upper]
                                        [--seeds 100] [--max-workers 20] [--pilot | --status] [--provisional]
       There is no argument that sets a parameter, a step, a seed range or a rule: the rungs come from the committed parameter files, the step of each
       class of rungs from results/rq2/numbers_ladder_step.csv (plan 08-06), and a miss is a result, not a reason to change one (D-14 of Phase 7, D-07 here).
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version and group; the parameter files of
       rq2lib.ladder.settings (params_, aging_params_{version}.csv, aging_fitness.csv, aging_groups.csv, aging_spread_families.csv, and ladder_params.csv of
       rq2_growth/ladder_fixed_beta.py for a and the spread of M1 and M2 at beta 1);
       results/rq2/numbers_ladder_step.csv through rq2lib.ladder_runs.chosen_step; HFG_RESULTS replaces results/.
Request: the default is the whole of D-03 to D-05: 3 versions x 5 groups (pooled, then the four families) x 7 rungs x 100 networks = 10,500 (REQUIRED).
       The optional rung M1p_upper (M1' at the upper limit of the measured beta, plan 08-18; its parameters are the rows m1p_upper of results/rq2/ladder_params.csv)
       belongs to the default request as soon as those rows are there: 12,000 networks, a final table, the rows of the seven unchanged. --rungs M1p_upper
       grows its 1,500 networks and writes no table. A request without it does not replace a table that holds it (exit 2).
       Seeds: 1001 to 1100 for the pooled group, 1101 to 1200 for each family. Order of work: no_swarm (pooled, then the families), then full, then
       quant_collapsed, so that an early stop leaves the headline version complete. A work item is 10 networks without aging and 2 with aging.
Gates (D-07): a request with M3 or the joint rung is refused, before anything is grown, while validation_rule.SHAPE_DECISION is empty (exit 1, names the
       decision) or while results/rq2/numbers_ladder_step.csv is absent (exit 1, names rq2_growth/ladder_step.py). M0 to M2, M1p and gamma are not held to them.
Steps: per version, group and rung one task; a network is grown by load.simulate on the observed arrival schedule under the stream ("ladder", "ladder",
       version, group, rung, seed) at ladder_runs.chosen_step(rung), measured (rq2lib.ladder_runs.measure) and written to data/.cache/ladder/
       rep_ladder_{version}_{group}_{rung}_{seed}.npz (git-ignored) under a stamp of its settings, labels, step, numpy version and statistics code. A file
       that is complete and carries the stamp is kept: a repeated, killed or restarted run grows only what is missing; two runs at once write the same arrays
       for a key (the last rename wins without harm). Nothing here depends on the order in which workers finish or on their number.
Output: when every requested network is there and the request is the required one (or --provisional): results/rq2/ladder_networks.csv (one row per network,
       its simulated statistics, its step and its stamp, no real value; the column provisional says whether the request was smaller than the required one) and
       results/rq2/numbers_ladder_run.csv (networks, step and the three counters per cell, the rule stamp); load.save_table, 8 significant digits, sorted by
       version, group, rung and seed, no date or time of the run. The console shows counts, seconds, a projected end and memory, never a statistic.
       --status prints the complete and missing networks per version, group and rung and grows nothing (exit 0 when none is missing, 3 otherwise);
       --pilot times one network per cell and prints the projected hours, and grows and writes nothing else.
Runtime and memory: from the pilot of plan 08-06, a pooled network takes about 10 s without aging at the committed step (1/4 of the default) and 9 to 14 s with
       aging at the default step, plus the start-up of each work item; each worker holds one network and its schedule (about 1 GB). --pilot gives the projection.
Exit codes: 0 done (including nothing to grow; a smaller request without --provisional is grown and writes no table); 1 an input file or a gate is missing,
       a task failed (finished files stay) or a replicate needed for the table is missing; 2 a bad argument, or the table there holds the
       optional rung and the request does not; 3 --status found networks missing.
"""
import argparse
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import ladder, ladder_runs, params, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_run"
RQ = "rq2"
MAX_WORKERS = 20   # other programs may share the machine
VERSION_ORDER = ("no_swarm", "full", "quant_collapsed")   # the order of work: the headline version first
N_SEEDS = len(ladder.POOLED_SEEDS)
COLUMNS = ("version", "group", "rung", "seed", "step", "n_nodes", "n_edges", "leaf_share", "top10_share", "overlap_new_median", "overlap_total_median",
           "young_share", "mean_depth", "kmax_over_n", "alpha5", "alpha5_tail", "n_m_capped", "n_edges_short", "n_fallback_slots", "stamp", "provisional")
TEXT = ("version", "group", "rung", "stamp")
INTEGERS = ("seed", "n_nodes", "n_edges", "n_m_capped", "n_edges_short", "n_fallback_slots")
COUNTERS = ("n_m_capped", "n_edges_short", "n_fallback_slots")


class Missing(RuntimeError):
    """A replicate file that the table needs is absent, unreadable or written under another stamp or another rule."""


# ---------------------------------------------------------------- the request
def seeds_of(group, n):
    """The first n seeds of a group: 1001 to 1100 for the pooled network, 1101 to 1200 for each family."""
    return (ladder.POOLED_SEEDS if group == "pooled" else ladder.FAMILY_SEEDS)[:n]


def request_keys(versions, groups, rungs, n_seeds):
    """[(version, group, rung, seed)] in the order of work: versions as VERSION_ORDER, then the groups of ladder.GROUPS, the rungs of ladder.ALL_RUNGS and the seeds."""
    return [(version, group, rung, seed)
            for version in VERSION_ORDER if version in versions
            for group in ladder.GROUPS if group in groups
            for rung in ladder.ALL_RUNGS if rung in rungs
            for seed in seeds_of(group, n_seeds)]


REQUIRED = tuple(request_keys(VERSION_ORDER, ladder.GROUPS, ladder.RUNGS, N_SEEDS))   # 3 x 5 x 7 x 100 = 10,500 keys


def tasks_of(keys):
    """One task per (version, group, rung) of the keys, in the order of their first key, each at ladder_runs.chosen_step(rung); reads the parameter files."""
    cells = {}
    for version, group, rung, seed in keys:
        cells.setdefault((version, group, rung), []).append(seed)
    return [ladder_runs.make_task("ladder", version, group, rung, seeds, step=ladder_runs.chosen_step(rung)) for (version, group, rung), seeds in cells.items()]


def gate(rungs):
    """D-07: ValueError naming SHAPE_DECISION when a rung with aging is requested before the rule of plan 08-05 is closed (the step file is asked for by chosen_step)."""
    if any(rung in ladder.AGED_RUNGS for rung in rungs):
        validation_rule.require_decision(types.SimpleNamespace(meta={"aging": "requested"}))


# ---------------------------------------------------------------- the table
def _median(values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float("nan")


def row_of(task, seed, got):
    """One row of ladder_networks.csv from the replicate arrays of one network: its simulated statistics, its step and its stamp."""
    hits = int(got["young_hits"])
    row = {"version": task["version"], "group": task["group"], "rung": task["rung"], "seed": seed, "step": task["step"],
           "n_nodes": int(got["n_nodes"]), "n_edges": int(got["n_edges"]), "leaf_share": float(got["leaf_share"]), "top10_share": float(got["top10_share"]),
           "overlap_new_median": _median(got["overlap_new"]), "overlap_total_median": _median(got["overlap_total"]),
           "young_share": float(got["young"]) / hits if hits else float("nan"), "mean_depth": float(got["mean_depth"]), "kmax_over_n": float(got["kmax_over_n"]),
           "alpha5": float(got["alpha5"]), "alpha5_tail": float(got["alpha5_tail"]), "stamp": ladder_runs.stamp_for(task, seed)}
    row.update({name: int(got[name]) for name in COUNTERS})
    return row


def table_frame(rows, provisional):
    """ladder_networks.csv as a typed frame sorted by version, group, rung and seed (the order of load.VERSIONS, ladder.GROUPS and ladder.ALL_RUNGS)."""
    frame = pd.DataFrame(rows).assign(provisional=bool(provisional))
    frame = frame.loc[:, list(COLUMNS)]
    order = pd.DataFrame({"v": frame["version"].map(load.VERSIONS.index), "g": frame["group"].map(ladder.GROUPS.index),
                          "r": frame["rung"].map(ladder.ALL_RUNGS.index), "s": frame["seed"]})
    frame = frame.loc[order.sort_values(["v", "g", "r", "s"], kind="stable").index].reset_index(drop=True)
    for column in COLUMNS:
        if column in INTEGERS:
            frame[column] = frame[column].astype("int64")
        elif column not in TEXT and column != "provisional":
            frame[column] = frame[column].astype(float)
    return frame


def number_rows(frame, provisional):
    """The numbers-file rows (version, family = group, series = rung, name, value): per cell the networks, the step and the totals of the three counters."""
    out = [("", "", "", "n_rows", len(frame)), ("", "", "", "n_cells", len(frame.groupby(["version", "group", "rung"]))),
           ("", "", "", "provisional", bool(provisional)), ("", "", "", "rule_stamp", validation_rule.rule_stamp())]
    for (version, group, rung), cell in frame.groupby(["version", "group", "rung"], sort=False):
        out += [(version, group, rung, "n_networks", len(cell)), (version, group, rung, "step", float(cell["step"].iloc[0]))]
        out += [(version, group, rung, name, int(cell[name].sum())) for name in COUNTERS]
    return out


def collect(keys, provisional=False):
    """Write ladder_networks.csv and numbers_ladder_run.csv from the replicate files of the keys and return the table; Missing, writing nothing, when one file is not there.

    The files are read in the order of the keys under the stamp of the current settings and step; a replicate with aging must also carry the stamp of the
    closed degree-shape rule (validation_rule.rule_stamp), or the table is refused.
    """
    rows, lost = [], []
    rule = validation_rule.rule_stamp()
    for task in tasks_of(keys):
        for seed in task["seeds"]:
            got = ladder_runs.read_of(task, seed)
            if got is None or (task["spec"]["aging"] is not None and str(got.get("rule_stamp")) != rule):
                lost.append((task, seed))
            else:
                rows.append(row_of(task, seed, got))
    if lost:
        task, seed = lost[0]
        raise Missing(f"{len(lost)} of {len(keys)} replicate files are missing, stale or written under another rule (for example "
                      f"{ladder_runs.key_text(task, [seed])}): run rq2_growth/ladder_run.py again")
    frame = table_frame(rows, provisional)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, provisional)])
    print(f"wrote {load.save_table(frame, 'ladder_networks', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_run', RQ, float_format=params.FLOAT_FORMAT)}")
    return frame


# ---------------------------------------------------------------- the stage
def build_parser():
    """The argument parser: what to grow, how many workers, a status, a pilot and a provisional table; nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=ladder.GROUPS, default=list(ladder.GROUPS), help="groups of the network (default: pooled and the four families)")
    ap.add_argument("--rungs", nargs="+", choices=list(ladder.ALL_RUNGS), default=None,
                    help="rungs of the ladder (default: the seven required ones, and the optional M1p_upper when results/rq2/ladder_params.csv has its rows)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS,
                    help=f"networks per version, group and rung, the first N of the seeds of the group (default {N_SEEDS})")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {MAX_WORKERS})")
    ap.add_argument("--pilot", action="store_true", help="time one network per version, group and rung, print the projected hours, grow and write nothing else")
    ap.add_argument("--status", action="store_true", help="print the complete and missing networks per version, group and rung and grow nothing (exit 0 or 3)")
    ap.add_argument("--provisional", action="store_true", help="write the table of a request smaller than the required one, every row marked provisional")
    return ap


def status(tasks, replicate=None):
    """Print the complete and missing networks per cell and in all; 0 when none is missing, 3 otherwise. Nothing is grown."""
    total = missing_total = 0
    for task in tasks:
        n, lost = len(task["seeds"]), len(ladder_runs.missing_seeds(task, replicate))
        total, missing_total = total + n, missing_total + lost
        print(f"status: {task['version']} {task['group']} {task['rung']}: {n - lost} complete, {lost} missing", flush=True)
    print(f"status: {total - missing_total} of {total} networks complete, {missing_total} missing", flush=True)
    return 0 if missing_total == 0 else 3


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.seeds <= N_SEEDS:
        ap.error(f"--seeds must be between 1 and {N_SEEDS}")
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    if args.pilot and args.status:
        ap.error("--pilot and --status cannot be asked for together")
    rungs = ladder.default_rungs() if args.rungs is None else tuple(args.rungs)
    keys = request_keys(args.versions, args.groups, rungs, args.seeds)
    smaller = not set(REQUIRED) <= set(keys)   # the optional rung may be there as well
    if not (args.status or args.pilot) and (args.provisional or not smaller):   # this request writes the table
        dropped = ladder_runs.dropped_rungs("ladder_networks", rungs)
        if dropped:
            print(f"error: {ladder_runs.dropped_text('ladder_networks', dropped)}", file=sys.stderr)
            return 2
    try:  # both gates and every parameter file are read before the first network is grown
        gate(rungs)
        tasks = tasks_of(keys)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.status:
        return status(tasks)
    if args.pilot:
        ladder_runs.pilot(tasks, args.max_workers, chunk=ladder_runs.ladder_chunk)
        return 0
    try:
        done = ladder_runs.run(tasks, args.max_workers, chunk=ladder_runs.ladder_chunk)
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: done, {done['grown']} networks grown, {done['complete']} were complete", flush=True)
    if smaller and not args.provisional:
        print(f"note: no table written: this request ({len(keys)} networks) is smaller than the required one ({len(REQUIRED)}); pass --provisional "
              f"to write a table marked provisional", flush=True)
        return 0
    try:
        collect(keys, provisional=smaller)
    except (Missing, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
