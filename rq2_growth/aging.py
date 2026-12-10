"""RQ2 aging stage: the joint fit of the attachment kernel and a 12-step aging curve of the four families pooled, and the Phase 8
parameter file it writes (AGE-01; D-01, D-02, D-03). This is the first part of the stage (plan 07-01: the parameter files);
plan 07-09 extends it (the real curves with their controls, parametric forms and check runs) and plan 07-13 adds its note.

Run:   python rq2_growth/aging.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
       A subset of versions or fewer than 1000 replicates need --provisional: the run then marks every row provisional and exits
       2 without it, writing nothing.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec, on by default).
       Window: from the full pooled net, as the headline stage (rq2lib.events.family_window), used unchanged for every version.
Steps: per version one pooled four-family net, its age pieces cut at the 11 edges of rq2lib.agefit.AGE_EDGES_DAYS_FINE (12 bins:
       0-1, 1-3, 3-7, 7-14, 14-30, 30-60, 60-90, 90-180, 180-270, 270-365, 365-730 and 730+ days since the parent's pool entry) and
       the dated parents only (the delayed parents, undated or created after their first child, leave hits and exposure; degrees
       are untouched). Every child counts, launch activity included (D-03). Two fits on the headline k_trunc cut-off: "joint"
       (kernel (k + a)^beta and the curve together, beta free) and "beta1" (beta fixed at 1, a and the curve refitted), each with
       the two-way cluster bootstrap of rq2lib.bootstrap on the shared weights of net key pooled4 (--reps replicates, warm-started
       at the point). The curve is relative to the 30-60 day bin (value 1), a step function averaged over degrees.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_params_{version}.csv for each version run, 2 fits x 12 bins, written only
       through load.save_table with 8 significant digits and read back by rq2lib.aging_params.read_aging_params. No file holds a
       date or time of the run, so a rerun gives the same bytes, whatever --max-workers is. The rows of a run with fewer
       than 1000 replicates are marked provisional; the point values do not depend on the replicate count (point_id stamps them).
Coverage: three versions x pooled four families x two fits x 12 bins. Every row states n_hits and hit_share (the hits of the fit
       over the edges of the dated parents' pool). A fit without an estimate (no hit in the reference bin) stops the run.
Runtime and memory: one task per version in its own worker process (max_tasks_per_child=1), about 1.5 GB each; a replicate costs
       about 0.15 s per fit.
Exit codes: 0 done, 1 a task or an input failed (nothing is written), 2 a partial run without --provisional or a bad argument.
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

import load  # noqa: E402
from rq2lib import agefit, aging_params, bootstrap, events, exposure, params, stagekit  # noqa: E402

STAGE = "aging"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the Phase 5 stages
FIT_BETA = (("joint", None), ("beta1", 1.0))  # fit name, beta (None = free)
DEFAULT_REPS = bootstrap.N_BOOT
EDGES_LO_DAYS = (0.0,) + tuple(float(e) for e in agefit.AGE_EDGES_DAYS_FINE)
NAN = float("nan")


# ---------------------------------------------------------------- one task
def fit_rows_of(version, name, point, limits, rd, stamps):
    """The 12 rows (one per age bin) of one fit in AGING_PARAM_COLUMNS terms: dicts."""
    labels = aging_params.bin_labels(EDGES_LO_DAYS)
    n_bins = len(EDGES_LO_DAYS)
    nan_bins = np.full(n_bins, NAN)
    lim = limits or {"a_lo": NAN, "a_hi": NAN, "beta_lo": NAN, "beta_hi": NAN, "values_lo": nan_bins, "values_hi": nan_bins,
                     "n_boot": 0, "n_boot_failed": 0}
    fixed = name == "beta1"
    rows = []
    for b in range(n_bins):
        rows.append({
            "version": version, "group": "pooled", "fit": name, "bin": b, "age_bin": labels[b], "edge_lo_days": EDGES_LO_DAYS[b],
            "edge_hi_days": EDGES_LO_DAYS[b + 1] if b + 1 < n_bins else NAN, "value": point["values"][b],
            "value_lo": lim["values_lo"][b], "value_hi": lim["values_hi"][b], "hits": int(rd["hits_bin"][b]),
            "n_parents": int(rd["parents_bin"][b]), "a": point["a"], "a_lo": lim["a_lo"], "a_hi": lim["a_hi"], "beta": point["beta"],
            "beta_lo": NAN if fixed else lim["beta_lo"], "beta_hi": NAN if fixed else lim["beta_hi"], "beta_fixed": fixed,
            "ref_bin": agefit.REF_BIN, "k_trunc": int(rd["k_trunc"]), "n_hits": int(rd["n_hits"]), "hit_share": rd["hit_share"],
            "parents": aging_params.PARENTS, "n_boot": lim["n_boot"], "n_boot_failed": lim["n_boot_failed"],
            "converged": bool(point["converged"]), "window_start": stamps["window_start"], "window_end": stamps["window_end"],
            "supplement_md5": stamps["supplement_md5"], "estimator": agefit.ESTIMATOR, "provisional": stamps["provisional"]})
    return rows


def aging_task(spec):
    """One version on the pooled four-family net: the rows of both fits."""
    version, start, end, reps = spec["version"], spec["start"], spec["end"], spec["reps"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {stagekit.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%}), "
          f"{int(rep['delayed'].sum()):,} delayed parents left out", flush=True)
    ctx, ages = agefit.age_context(net, rep, bounds, months, version, NET_KEY)
    rd = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    n_bins = ages["n_bins"]
    table = agefit.prepare(rd, n_bins)
    rows = []
    for name, beta in FIT_BETA:
        point = agefit.fit(table, beta=beta)
        if point["fit_note"]:
            raise ValueError(f"{version} {name}: no estimate ({point['fit_note']})")
        limits = None
        if reps:
            limits = agefit.summarise(point, agefit.replicates(ctx, rd, n_bins, point, reps, beta=beta))
        print(f"note: {version} {name}: a = {point['a']:.4g}, beta = {point['beta']:.4g}, {rd['n_hits']:,} hits "
              f"({rd['hit_share']:.2%} of the pool's edges), k_trunc {rd['k_trunc']}"
              f"{'' if point['converged'] else ', DID NOT CONVERGE'}", flush=True)
        if not point["converged"]:
            print(f"warning: {version} {name}: the fit did not converge", flush=True)
        rows += fit_rows_of(version, name, point, limits, rd, spec["stamps"])
    gc.collect()
    return {"rows": rows}


def run_task(spec):
    """Entry point of one worker process: the rows of the task plus its seconds and peak memory."""
    t0 = time.time()
    out = aging_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"bootstrap replicates per fit (default {DEFAULT_REPS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions fitted at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions or fewer replicates than the default")
    args = ap.parse_args()
    if args.reps < 0:
        ap.error("--reps must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    if args.reps > 0:
        ap.error("replicates arrive with the bootstrap commit of plan 07-01")
    partial = set(args.versions) != set(load.VERSIONS) or args.reps < DEFAULT_REPS
    if partial and not args.provisional:
        print(f"error: a subset of versions or fewer than {DEFAULT_REPS} replicates would write final-looking results; "
              "pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) one window from the full pooled net, used unchanged for every version (as the headline stage does)
    try:
        supplement = stagekit.supplement_md5()
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.reps} replicates per fit"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"window_start": stagekit.iso(start), "window_end": stagekit.iso(end), "supplement_md5": supplement,
              "provisional": bool(args.provisional)}

    # (b) one task per version in its own process; results are collected by version, so the output does not depend on --max-workers
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {"version": key, "start": start, "end": end, "reps": args.reps, "stamps": stamps})
                   for key in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the parameter files, one per version
    try:
        for version in versions:
            frame = aging_params.aging_params_frame(results[version]["rows"])
            print(f"wrote {aging_params.write_aging_params(frame, version)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
