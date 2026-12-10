"""RQ2 fitness sensitivities: the D-02 12-month run and the D-04 all-k run of the estimator, and the matched-base fitness, hold-out and
OUT-03 rows (FIT-01 to FIT-04, OUT-03; D-02, D-04, D-05, D-08, D-15; user decision U-3).

Run:   python rq2_growth/fitness_sensitivity.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                                [--rule CSV] [--groups PARQUET] [--null CSV] [--outside PARQUET] [--size PARQUET]
                                                [--official CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the stage calls rq2lib.fitness_real.preflight first and refuses (exit 4, nothing written) without a fitness_rule.csv that passes
       fitness_rule.check_rule, without the frozen groups table whose md5 equals its sidecar's, or when fitness_null.csv differs from the
       null the rule was set from. The rule, the cutoff, the score, the statistics and the estimators are those of fitness.py; nothing
       here changes them.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of the
       kernel stage through rq2lib.params, the committed rule table, the committed M1 null and the frozen group table (md5 checked
       only), the frozen outside tables and the frozen official list (OUT-03 only; the readings never see them). Window: the pooled
       four-family window of the full version.
Steps: per version one worker process; three runs of the D-01 estimator through rq2lib.fitness_real.standard_readings.
       primary: the whole-life headline run, the same inputs and rows as fitness.py, so its pooled and family rows equal that table.
       span12 (D-02): the pieces and hits in the first 12 months after a node's pool entry only, and the nodes that entered less than 12
       months before the window end are dropped (fitness.estimate_eta span_months=12); checks that the spread of eta is not an artefact
       of long exposure. all_k (D-04): the same chain at the reading's all_k row (a, beta) of the same params file; checks that the
       kernel truncation at k_trunc does not drive the result. Per reading and run: the pool, the nodes with at least 10 hits and their
       share of the hits (FIT-04), sd of log eta over those nodes, the NB2 overdispersion phi over the pool, and for the primary run the
       share of expected hits above k_trunc. A non-primary run adds the Spearman rank correlation of its eta with the primary eta over
       the nodes selected in both runs (rho_selected, the headline of the comparison) and of the gamma-shrunk eta over the nodes in both
       pools (rho_shrunk, secondary), each with its node count.
       Readings: the pooled network, the four families and the four matched bases (D-15, U-3). A matched base reads the family reading
       of its family (the family's kernel row, eta and cohorts) restricted to the nodes of its base unit (groups.base_masks): coverage,
       sd of log eta, phi refitted on the base pool nodes, and the share above k_trunc are taken over the base nodes only; a node in
       two base units counts in each. For the base rows of the primary run the D-05 hold-out of the family (the kernel and eta fitted
       before the cutoff, shrunk with the family's pre-cutoff phi) is scored on the base nodes only (holdout.gain with node_weight =
       the base indicator): the gain per hit, its 95% interval over parent-cluster replicates (replicate weight = parent weight x base
       indicator, eta held fixed: conditional on the pre-cutoff eta), one within-cohort shuffle and the 95th percentile of 200 within-
       cohort shuffles, drawn from the streams of fitness.py (rng_for("fitness", version, family, "p95" / "single")) so a base row
       reads the very shuffles of its family row. The M1 null has no base reading (simulated networks carry no matched bases): base
       rows are read against their family rows and their own intervals, not against the null.
       OUT-03 within each base: the partial Spearman of the family eta (nodes with at least 10 hits; and the shrunk eta of the base's
       family parents with a child) with the five outside measures of rankcorr.measure_arrays, controlling for the entry month only (one
       family level), with the same 1,000-replicate parent bootstrap as fitness_outside.py. The official flag of the frozen list enters
       only here, after eta exists (FIT-01); few nodes of a base are official, so those rows are descriptive.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_sensitivity.csv (one row per version, reading, run), fitness_sensitivity_outside.csv
       (OUT-03 rows per version, base, set, measure), numbers_fitness_sensitivity.csv, fitness_sensitivity.md (generated note, marked
       preliminary: D-15) and fitness_sensitivity.png. Written only through load.save_table, note.write_note and load.save_fig after
       load.use_style(); floats carry 8 significant digits, no file holds a date or a time of the run, and worker results are collected by
       key and assembled in order, so a rerun gives the same bytes whatever --max-workers is.
Time:  see the measured run time recorded in the plan 06-12 summary (1,000 replicates, --max-workers 3, one task per version).
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional (nothing is written); 4 refused
       by the D-08 preflight (nothing is written).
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
from rq2lib import bootstrap, fitness_real, params, rankcorr  # noqa: E402
from rq2lib.stagekit import iso, peak_memory_mb  # noqa: E402

STAGE = "fitness_sensitivity"
RQ = "rq2"
SPAN = 12  # D-02: months after a node's pool entry that the 12-month run keeps
RUNS = (("primary", "headline", None), ("span12", "headline", SPAN))  # (run, kernel fit, span_months)
READINGS = params.FAMILIES
EXIT_REFUSED = fitness_real.EXIT_REFUSED
COLUMNS = (
    "version", "reading", "role", "run", "fit", "span_months", "kernel_group", "a", "beta", "n_pool", "n_selected", "node_share", "hit_share",
    "sd_log_eta", "phi", "phi_converged", "share_above_ktrunc", "rho_selected", "n_both_selected", "rho_shrunk", "n_both_pool",
    "params_md5", "groups_md5", "reps", "provisional")
TEXT = ("version", "reading", "role", "run", "fit", "kernel_group", "params_md5", "groups_md5")
BOOLS = ("phi_converged", "provisional")
INTS = ("span_months", "n_pool", "n_selected", "n_both_selected", "n_both_pool", "reps")


def role_of(reading):
    return "pooled" if reading == "pooled" else "family"


# ---------------------------------------------------------------- one reading of one run
def share_above(got):
    """Share of the reading's expected hits that comes from pieces above k_trunc (D-04): NaN without a k_trunc or an exposed node."""
    est, share = got["estimate"], got["share_above"]
    use = est["in_pool"] & np.isfinite(share) & (est["expected"] > 0)
    return float((share[use] * est["expected"][use]).sum() / est["expected"][use].sum()) if use.any() else float("nan")


def reading_row(version, name, run, fit, span, got, ref, stamps, reps):
    """The row of one reading in one run. ref is the primary reading of the same name (None in the primary run)."""
    row = {"version": version, "reading": name, "role": role_of(name), "run": run, "fit": fit, "span_months": span,
           "kernel_group": name, "a": got["a"], "beta": got["beta"], **got["coverage"], "sd_log_eta": got["sd_log_eta"], "phi": got["phi"],
           "phi_converged": got["phi_fit"]["converged"], "share_above_ktrunc": share_above(got), "params_md5": stamps["params_md5"],
           "groups_md5": stamps["groups_md5"], "reps": reps}
    if ref is not None:
        est, base = got["estimate"], ref["estimate"]
        both = got["selected"] & ref["selected"]
        both_pool = est["in_pool"] & base["in_pool"]
        row.update(rho_selected=rankcorr.unadjusted(est["eta"][both], base["eta"][both]), n_both_selected=int(both.sum()),
                   rho_shrunk=rankcorr.unadjusted(got["eta_shrunk"][both_pool], ref["eta_shrunk"][both_pool]),
                   n_both_pool=int(both_pool.sum()))
    return row


# ---------------------------------------------------------------- one version (one worker process)
def run_task(spec):
    """The rows of one version: the readings of every run with the rank correlations to the primary run."""
    t0 = time.time()
    version, reps = spec["version"], spec["reps"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    stamps = {"params_md5": inp["params_md5"], "groups_md5": spec["groups_md5"]}
    codes = inp["cohort_family"]
    rows, primary = [], None
    for run, fit, span in RUNS:
        readings = fitness_real.standard_readings(inp, fit=fit, span_months=span)
        if run == "primary":
            primary = readings
        for name in READINGS:
            got = readings[name]
            rows.append(reading_row(version, name, run, fit, span, got, None if run == "primary" else primary[name], stamps, reps))
            print(f"note: {version} {run} {name}: {got['coverage']['n_selected']:,} nodes with at least {10} hits, "
                  f"sd log eta = {got['sd_log_eta']:.4g}, phi = {got['phi']:.4g}"
                  f"{'' if run == 'primary' else ', rho = ' + format(rows[-1]['rho_selected'], '.4g')}", flush=True)
        if run != "primary":
            del readings
        gc.collect()
    del inp, codes
    gc.collect()
    return {"rows": rows, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def round8(values):
    """Floats rounded to the 8 significant digits that are written, so the table holds what the CSV shows."""
    return pd.to_numeric(values).astype(float).map(lambda v: float(format(v, ".8g")))


def table_frame(rows, versions, provisional):
    """fitness_sensitivity.csv as one typed frame ordered by version, reading and run: text as str, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[list(COLUMNS)].copy()
    runs = [r for r, _, _ in RUNS]
    order = np.lexsort([frame["run"].map(runs.index).to_numpy(), frame["reading"].map(list(READINGS).index).to_numpy(),
                        frame["version"].map(versions.index).to_numpy()])
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].where(frame[column].notna(), "").astype(str)
        elif column in BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = round8(frame[column])
    return frame


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"parent-cluster replicates (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a --versions subset or fewer replicates")
    ap.add_argument("--rule", type=Path, default=None, help="rule table (default: results/rq2/fitness_rule.csv)")
    ap.add_argument("--groups", type=Path, default=None, help="frozen group table (default: rq2_growth/external/groups.parquet)")
    ap.add_argument("--null", type=Path, default=None, help="the null the rule was set from (default: results/rq2/fitness_null.csv)")
    ap.add_argument("--outside", type=Path, default=None, help="frozen outside measures (default: rq2_growth/external/)")
    ap.add_argument("--size", type=Path, default=None, help="frozen size table (default: rq2_growth/external/)")
    ap.add_argument("--official", type=Path, default=None, help="frozen official list (default: rq2_growth/external/)")
    args = ap.parse_args()
    for name in ("reps", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")

    # (a) D-08: the pre-registration is complete before any eta of the real network is computed
    try:
        pre = fitness_real.preflight(args.rule, args.groups, args.null)
    except fitness_real.PreflightError as e:
        print(f"error: refused by the pre-registration order (D-08): {e}", file=sys.stderr)
        return EXIT_REFUSED
    partial = set(args.versions) != set(load.VERSIONS)
    if (partial or args.reps < bootstrap.N_BOOT) and not args.provisional:
        print(f"error: a --versions subset or fewer than {bootstrap.N_BOOT} replicates would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    try:
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: window {iso(start)} to {iso(end)}; {args.reps} bootstrap replicates{' (provisional)' if args.provisional else ''}", flush=True)

    # (b) one task per version; results are collected by key and assembled in order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "groups_md5": pre["groups_md5"]})
                   for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}",
                  flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the table
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, bool(args.provisional))
    print(f"wrote {load.save_table(table, 'fitness_sensitivity', RQ, float_format=params.FLOAT_FORMAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
