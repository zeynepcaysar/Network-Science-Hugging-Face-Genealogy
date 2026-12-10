"""RQ2 hub stage: who the hubs are each month and how fast they change, on the three network versions (AGE-02; D-07, D-15). This is the
first part of the stage (plan 07-02: the real network); the aging-free control networks, the four matched base models, the figure and
the note follow in the same plan.

Run:   python rq2_growth/hubs.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--max-workers 1] [--provisional]
       A --versions subset or fewer than 20 seeds need --provisional (the run then says so in numbers_hubs.csv); without it the
       run exits 2 and writes nothing. --seeds 0 runs the real network only.
Input: the frozen network through load.py (HFG_DATA replaces data/): per version the pooled four-family network (the universe of every
       Phase 5 and 6 stage). No kernel, no fitness and no aging estimate is needed for the real network.
Steps: per version, the monthly top 20 of January 2024 to October 2026 (rq2lib.turnover), ranked two ways (D-07): by the children
       received in the month (new, the headline) and by all children received before the month (total, beside it); ties by node index.
       A month with fewer than 20 models that have a positive count has no list and is counted as skipped; the overlap of a month is
       taken against the previous calendar month and only when both have a list (empty otherwise, never 0). Also the number of models
       that were ever in a list and the months each spent in the lists.
Output (results/rq2/, HFG_RESULTS replaces results/): hub_turnover.csv (version, network, mode, month, overlap, lo, hi, n_seeds,
       n_skipped: one row per month from 2024-02, network "real" or a control; n_skipped is the number of runs, 1 for the real network,
       that have no overlap in the month), hub_top20.csv (version, mode, month, rank, id, new, total: the real lists) and
       numbers_hubs.csv. Written only through load.save_table with 8 significant digits; no file holds a date or time of the run, and
       results are collected by key and assembled in a fixed order, so a rerun gives the same bytes whatever --max-workers is.
Coverage: three versions x two rankings x 34 months (33 overlaps) on the real network.
Held-out data (D-15): turnover is read on the real network and on networks without aging only; rq2lib.turnover refuses a network that
       was grown with aging (rq2lib.heldout).
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad argument.
"""
import argparse
import gc
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import params, turnover  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "hubs"
RQ = "rq2"
N_SEEDS = 20  # the default number of seeds of every control (plan 07-02, D-04)
REAL = "real"
TURNOVER_COLUMNS = ("version", "network", "mode", "month", "overlap", "lo", "hi", "n_seeds", "n_skipped")
TURNOVER_TEXT = ("version", "network", "mode", "month")
TURNOVER_INT = ("n_seeds", "n_skipped")
TOP20_COLUMNS = ("version", "mode", "month", "rank", "id", "new", "total")
TOP20_INT = ("rank", "new", "total")


# ---------------------------------------------------------------- summaries of one ranking
def summarise(result):
    """The scalar summaries of a turnover.turnover_of dict: median overlap, listed and skipped months, models ever listed, their median
    months and the number that were listed in one month only."""
    nodes, spent = result["in_top"]
    return {"median_overlap": result["median_overlap"], "n_months_listed": result["n_months"] - result["n_skipped"],
            "n_months_skipped": result["n_skipped"], "ever_in_top": len(nodes),
            "median_months_in_top": float(np.median(spent)) if len(spent) else float("nan"),
            "one_month_models": int((spent == 1).sum())}


def top20_rows(net, version, mode, result):
    """The rows of hub_top20.csv of one ranking: one per rank of every month that has a list."""
    rows = []
    for month, listed in zip(result["months"], result["tops"]):
        if listed is None:
            continue
        new, total = turnover.monthly_counts(net, int(month))
        for rank, node in enumerate(listed, start=1):
            rows.append({"version": version, "mode": mode, "month": turnover.month_label(month), "rank": rank, "id": str(net.ids[node]),
                         "new": int(new[node]), "total": int(total[node])})
    return rows


# ---------------------------------------------------------------- tasks (one worker process each)
def real_task(spec):
    """One version: the real pooled four-family network ranked both ways. Keys: results (per mode), top20 (rows)."""
    version = spec["version"]
    net = load.load_net(version, families=params.FAMILIES)
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges", flush=True)
    out = {"results": {}, "top20": []}
    for mode in turnover.MODES:
        result = turnover.turnover_of(net, mode)
        out["results"][mode] = {"months": result["months"], "overlaps": result["overlaps"], "summary": summarise(result)}
        out["top20"] += top20_rows(net, version, mode, result)
    return out


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = {"real": real_task}[spec["kind"]](spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def turnover_rows(version, network, mode, months, overlaps, lo=None, hi=None, n_seeds=1, n_skipped=None):
    """The hub_turnover.csv rows of one (version, network, mode): one per month from the second one; lo and hi only for a control."""
    rows = []
    for i in range(1, len(months)):
        rows.append({"version": version, "network": network, "mode": mode, "month": turnover.month_label(months[i]),
                     "overlap": overlaps[i], "lo": float("nan") if lo is None else lo[i], "hi": float("nan") if hi is None else hi[i],
                     "n_seeds": n_seeds, "n_skipped": int(np.isnan(overlaps[i])) if n_skipped is None else int(n_skipped[i])})
    return rows


def typed_turnover(rows):
    """hub_turnover.csv as a typed frame in TURNOVER_COLUMNS order, floats rounded to the 8 digits that are written."""
    frame = pd.DataFrame(rows)[list(TURNOVER_COLUMNS)]
    for column in TURNOVER_TEXT:
        frame[column] = frame[column].astype(str)
    for column in TURNOVER_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in ("overlap", "lo", "hi"):
        frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def typed_top20(rows):
    """hub_top20.csv as a typed frame in TOP20_COLUMNS order."""
    frame = pd.DataFrame(rows, columns=list(TOP20_COLUMNS))
    for column in TOP20_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    return frame


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help=f"seeds of every control network (default {N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="allow a --versions subset or fewer seeds than the default; the run is marked provisional in numbers_hubs.csv")
    args = ap.parse_args()
    if args.seeds < 0:
        ap.error("--seeds must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.seeds < N_SEEDS
    if partial and not args.provisional:
        print(f"error: a --versions subset or fewer than {N_SEEDS} seeds would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    print(f"note: {len(versions)} version(s), {args.seeds} seed(s) per control{' (provisional)' if args.provisional else ''}", flush=True)

    # (a) one task per version for the real network; results are collected by key and assembled in the fixed order
    keys = [("real", version) for version in versions]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {"kind": key[0], "version": key[1]}) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key[0]} {key[1]} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key[0]} {key[1]} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (b) the tables in a fixed order
    rows, top20, numbers = [], [], [("", "", "", name, value) for name, value in (
        ("top", turnover.TOP), ("first_month", turnover.FIRST_MONTH), ("last_month", turnover.LAST_MONTH), ("n_seeds", args.seeds),
        ("provisional", bool(args.provisional)))]
    for version in versions:
        done = results[("real", version)]
        top20 += done["top20"]
        for mode in turnover.MODES:
            one = done["results"][mode]
            rows += turnover_rows(version, REAL, mode, one["months"], one["overlaps"])
            numbers += [(version, REAL, mode, name, value) for name, value in one["summary"].items()]
    print(f"wrote {load.save_table(typed_turnover(rows), 'hub_turnover', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(typed_top20(top20), 'hub_top20', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_frame([(STAGE, *row) for row in numbers]), 'numbers_hubs', RQ, float_format=params.FLOAT_FORMAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
