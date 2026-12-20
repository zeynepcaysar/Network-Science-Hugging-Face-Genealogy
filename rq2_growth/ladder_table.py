"""RQ2 growth-model ladder, step 2: score the rungs against the real network, one table (MODEL-02, MODEL-03; D-01, D-04, D-06).

Run:   python rq2_growth/ladder_table.py [--versions full no_swarm quant_collapsed] [--rungs M0 M1 M2] [--provisional]
       A --versions or --rungs subset, or fewer than 100 networks in a row, needs --provisional: the run then marks every row provisional;
       without it the run exits 2 and writes nothing. There is no argument that sets a parameter, a step or a rule: a rung that fails a
       statistic is a result and nothing is changed because of it.
Input: the replicate files of rq2_growth/ladder_run.py (data/.cache/ladder, through rq2lib.ladder_runs; a file of another stamp is not read);
       the frozen network through load.py for the real values; results/rq2/params_{version}.csv and fitness_params_{version}.csv for the
       settings that make the stamps. HFG_DATA replaces data/, HFG_RESULTS replaces results/.
Steps: per version the leaf share and the top-10 edge share of the real pooled four-family network (rq2lib.validation, the same functions as
       for a simulated network); per rung and statistic the values of the simulated networks in seed order, scored by rq2lib.validation_rule
       (D-06): the rung fails the statistic when the real value lies outside the central 95% of the simulated values (the 2.5 and 97.5
       percentiles; a value exactly on a limit is inside); the table also gives the direction of the real value against the band and the
       size of the miss against the ensemble median (real minus median, and that over the real value).
Output: results/rq2/ladder_table.csv (one row per version, group, rung and statistic: version, group, rung, statistic, role, step,
       n_networks, real, median, lo, hi, fails, direction, miss, miss_rel, provisional; role is "counted") and
       results/rq2/numbers_ladder_table.csv (the same numbers, one per row). Written through load.save_table with 8 significant digits; no
       file holds a date or time of the run, and replicates are read by key in seed order, so a rerun gives the same bytes whatever
       --max-workers was.
Coverage: three versions x pooled x three rungs x two statistics = 18 rows. The aged rungs, the other statistics and the families come
       with later plans; no network with aging is scored here.
Exit codes: 0 done (a rung that fails exits 0); 1 an input is missing (the message names the stage to run) or a row has no network;
       2 a partial run without --provisional or a bad argument.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import ladder, ladder_runs, params, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_table"
RQ = "rq2"
GROUP = "pooled"
MIN_NETWORKS = len(ladder.POOLED_SEEDS)     # a row with fewer networks than this is partial
ROLE = "counted"
OUTCOME_CODES = {"inside": 0, "above": 1, "below": -1, "none": 2}
COLUMNS = ("version", "group", "rung", "statistic", "role", "step", "n_networks", "real", "median", "lo", "hi", "fails", "direction",
           "miss", "miss_rel", "provisional")
TEXT = ("version", "group", "rung", "statistic", "role", "direction")


def build_parser():
    """The argument parser: what to score and whether the table may be partial, and nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--rungs", nargs="+", choices=list(ladder.RUNGS), default=list(ladder.TRACER_RUNGS), help="rungs of the ladder (default: M0 M1 M2)")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions or rungs or fewer networks")
    return ap


def real_values(version):
    """{statistic: value} of the real pooled four-family network of a version, by the functions that read a simulated network."""
    return validation.statistics(load.load_net(version, families=params.FAMILIES))


def collect(version, rung):
    """({statistic: values in seed order}, n_networks) of the replicate files of one version and rung that carry the current stamp."""
    task = ladder_runs.make_task("ladder", version, GROUP, rung, ladder.POOLED_SEEDS)
    found = [got for got in (ladder_runs.read(ladder_runs.path_for(task, s), ladder_runs.stamp_for(task, s)) for s in task["seeds"])
             if got is not None]
    return {name: np.array([float(got[name]) for got in found], np.float64) for name in validation.STATISTICS}, len(found)


def table_frame(rows, provisional):
    """ladder_table.csv as a typed frame in the order of the rows: text as str, n_networks as Int64, floats as float, fails as True, False or empty."""
    frame = pd.DataFrame([{c: r.get(c) for c in COLUMNS} for r in rows], columns=list(COLUMNS))
    frame["provisional"] = bool(provisional)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column == "n_networks":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif column == "fails":
            frame[column] = frame[column].astype(object)
        elif column != "provisional":
            frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


def number_rows(rows, provisional):
    """The numbers-file rows (version, family = group, series = rung, name, value): every cell of the table, one number each."""
    out = [("", "", "", "provisional", bool(provisional)), ("", "", "", "n_rows", len(rows)), ("", "", "", "min_networks", MIN_NETWORKS),
           ("", "", "", "seed_first", ladder.POOLED_SEEDS[0]), ("", "", "", "seed_last", ladder.POOLED_SEEDS[-1]),
           ("", "", "", "step", load.SIM_STEP)]
    for r in rows:
        stat = r["statistic"]
        fails = float("nan") if r["fails"] is None else int(r["fails"])
        for name, value in (("real", r["real"]), ("sim_median", r["median"]), ("sim_lo", r["lo"]), ("sim_hi", r["hi"]), ("n_networks", r["n_networks"]),
                            ("fails", fails), ("outcome", OUTCOME_CODES[r["direction"]]), ("miss", r["miss"]), ("miss_rel", r["miss_rel"])):
            out.append((r["version"], r["group"], r["rung"], f"{stat}_{name}", value))
    return out


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    versions = [v for v in load.VERSIONS if v in args.versions]
    rungs = [r for r in ladder.RUNGS if r in args.rungs]
    partial = set(versions) != set(load.VERSIONS) or set(rungs) != set(ladder.TRACER_RUNGS)
    if partial and not args.provisional:
        print("error: a --versions or --rungs subset would write a final-looking table; pass --provisional", file=sys.stderr)
        return 2

    # (a) the inputs, all read before anything is written: the real values and the replicate files of every row
    try:
        real = {v: real_values(v) for v in versions}
        sims = {(v, r): collect(v, r) for v in versions for r in rungs}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    short = [(key, n) for key, (_, n) in sims.items() if n < MIN_NETWORKS]
    if short and not args.provisional:
        print(f"error: {len(short)} of {len(sims)} rows have fewer than {MIN_NETWORKS} networks (for example {short[0][0][0]} {short[0][0][1]}: "
              f"{short[0][1]}); run rq2_growth/ladder_run.py, or pass --provisional", file=sys.stderr)
        return 2
    empty = [key for key, (_, n) in sims.items() if n == 0]
    if empty:
        print(f"error: no replicate file for {empty[0][0]} {empty[0][1]} (and {len(empty) - 1} more rows): run rq2_growth/ladder_run.py first", file=sys.stderr)
        return 1

    # (b) the table: one row per version, rung and statistic, scored by the rule of D-06
    rows = []
    for version in versions:
        for rung in rungs:
            values, n = sims[(version, rung)]
            for statistic in validation.STATISTICS:
                got = validation_rule.score(real[version][statistic], values[statistic])
                rows.append({"version": version, "group": GROUP, "rung": rung, "statistic": statistic, "role": ROLE, "step": load.SIM_STEP,
                             "n_networks": n, "real": real[version][statistic], "median": got["median"], "lo": got["lo"], "hi": got["hi"],
                             "fails": got["fails"], "direction": got["direction"], "miss": got["miss"], "miss_rel": got["miss_rel"]})
    table = table_frame(rows, bool(args.provisional))
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(rows, bool(args.provisional))])
    print(f"wrote {load.save_table(table, 'ladder_table', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_table', RQ, float_format=params.FLOAT_FORMAT)}")
    fails = sum(r["fails"] is True for r in rows)
    none = sum(r["fails"] is None for r in rows)
    print(f"result: {fails} fail, {len(rows) - fails - none} inside, {none} without an estimate, of {len(rows)} rows"
          f"{' (provisional)' if args.provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
