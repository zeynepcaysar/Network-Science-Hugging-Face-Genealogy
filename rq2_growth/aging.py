"""RQ2 aging stage: the joint fit of the attachment kernel and a 12-step aging curve of the four families pooled, the Phase 8 parameter
files it writes, and the curve against four kinds of networks grown without aging (AGE-01; D-01, D-02, D-03, D-04). Plan 07-01 wrote
the parameter files, plan 07-09 extends the stage (final intervals, controls, claim rule; check rows and the smooth shapes in its
second half), and plan 07-13 adds the note, which is a mode that reads committed tables only: a plain run writes no note.

Run:   python rq2_growth/aging.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--seeds 20] [--max-workers 1] [--provisional]
       A subset of versions, fewer than 1000 replicates or fewer than 20 seeds need --provisional: the run then marks every row of
       the parameter files provisional and exits 2 without it, writing nothing. --seeds 0 runs no control network (the claim column
       is then empty). The controls need results/rq2/params_{version}.csv and fitness_params_{version}.csv (not for --seeds 0).
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec, on by default).
       Window: from the full pooled net, as the headline stage (rq2lib.events.family_window), used unchanged for every version and for
       the control networks. The controls read the primary kernel offset a of params_{version}.csv and the pooled lognormal sigma of
       fitness_params_{version}.csv through rq2lib.control_nets.
Steps: per version one pooled four-family net, its age pieces cut at the 11 edges of rq2lib.agefit.AGE_EDGES_DAYS_FINE (12 bins:
       0-1, 1-3, 3-7, 7-14, 14-30, 30-60, 60-90, 90-180, 180-270, 270-365, 365-730 and 730+ days since the parent's pool entry) and
       the dated parents only (the delayed parents, undated or created after their first child, leave hits and exposure; degrees
       are untouched). Every child counts, launch activity included (D-03). Two fits on the headline k_trunc cut-off: "joint"
       (kernel (k + a)^beta and the curve together, beta free) and "beta1" (beta fixed at 1, a and the curve refitted), each with
       the two-way cluster bootstrap of rq2lib.bootstrap on the shared weights of net key pooled4 (--reps replicates in tasks of
       250 with disjoint replicate ranges, warm-started at the point). The curve is relative to the 30-60 day bin (value 1), a step
       function averaged over degrees.
       Controls (D-04): per version 20 networks (seeds 701 to 720) of each of M0, M1, M2 at the measured strength and gamma fitness
       without attachment (rq2lib.control_nets), grown on the version's own arrival schedule WITHOUT aging (a network with
       meta["aging"] set stops the run), read by the same chain (events.replay without the date supplement, 12 age bins, the
       dated parents, the control's own k_trunc), both fits, point only.
       Claim rule (rq2lib.age_claim, fixed and tested before the final run): in an age bin older than the 30-60 day reference bin
       aging is claimed where the real value lies strictly below the 2.5 percentile of the seeds of EVERY control. It is applied to
       the headline row (dated parents) of each fit. A claim says the rate per model falls with age faster than in any of these
       networks without aging; it does not say why.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_params_{version}.csv for each version run (2 fits x 12 bins, through
       rq2lib.aging_params), aging_curve.csv (version, row, fit, bin, age_bin, value, lo, hi, the 2.5 and 97.5 percentiles of each
       control per bin, claim: "True", "False" or empty) and aging_controls.csv (version, control, seed, fit, a, beta, k_trunc, n_hits,
       converged, fit_note, bin, age_bin, value, hits). Written only through load.save_table with 8 significant digits; no file holds
       a date or time of the run, so a rerun gives the same bytes, whatever --max-workers is. The rows of a run with fewer than
       1000 replicates are marked provisional; the point values do not depend on the replicate count (point_id stamps them).
Coverage: three versions x pooled four families x two fits x 12 bins; four controls x 20 seeds x three versions x two fits.
       Every parameter row states n_hits and hit_share (the hits of the fit over the edges of the dated parents' pool). A fit
       without an estimate (no hit in the reference bin) stops the run.
Runtime and memory: one task per (version, fit, chunk of replicates) and per (version, control, chunk of 5 seeds) in its own worker
       process (max_tasks_per_child=1), about 1.5 to 2 GB each; a replicate costs about 0.15 s per fit and a control network about
       10 s, so --max-workers 8 takes a few tens of minutes.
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
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import age_claim, agefit, aging_params, bootstrap, control_nets, events, exposure, params, stagekit  # noqa: E402

STAGE = "aging"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the Phase 5 stages
FIT_BETA = (("joint", None), ("beta1", 1.0))  # fit name, beta (None = free)
FITS = tuple(name for name, _ in FIT_BETA)
DEFAULT_REPS = bootstrap.N_BOOT
DEFAULT_SEEDS = control_nets.N_SEEDS
REPS_PER_TASK = 250  # replicates of one fit in one worker process (disjoint replicate ranges, merged in order)
SEEDS_PER_TASK = 5   # seeds of one control grown in one worker process
EDGES_LO_DAYS = (0.0,) + tuple(float(e) for e in agefit.AGE_EDGES_DAYS_FINE)
N_BINS = len(EDGES_LO_DAYS)
NAN = float("nan")
ROW_ORDER = ("headline",)  # the rows of aging_curve.csv, in file order
CURVE_COLUMNS = (("version", "row", "fit", "bin", "age_bin", "value", "lo", "hi")
                 + tuple(f"{c}_{end}" for c in control_nets.CONTROLS for end in ("lo", "hi")) + ("claim",))
CONTROL_COLUMNS = ("version", "control", "seed", "fit", "a", "beta", "k_trunc", "n_hits", "converged", "fit_note", "bin", "age_bin",
                   "value", "hits")


def round8(values):
    """The values as floats with the 8 significant digits the tables carry, so a claim recomputed from a file equals the stage's own."""
    return np.array([float(format(float(v), ".8g")) for v in np.asarray(values, np.float64)])


def require_aging_free(net, name):
    """Raise ValueError when a control network was grown with aging (meta["aging"] is set): a control has none (D-04)."""
    spec = net.meta.get("aging")
    if spec is not None:
        raise ValueError(f"control {name} was grown with aging {spec!r}; a control network must have none (D-04)")


# ---------------------------------------------------------------- one real net
def real_context(version, start, end):
    """(net, rep, ctx, ages) of the pooled four-family net of a version: the replay, the 12-bin age pieces and the bootstrap context."""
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
    return net, rep, ctx, ages


def brief(rd):
    """What the parameter rows and the curve need of a row_data dict (small, so a worker can return it)."""
    return {"hits_bin": rd["hits_bin"], "parents_bin": rd["parents_bin"], "k_trunc": rd["k_trunc"], "n_hits": rd["n_hits"],
            "hit_share": rd["hit_share"], "n_edges_pool": rd["n_edges_pool"], "fit_note": rd["fit_note"]}


def fit_rows_of(version, name, point, limits, rd, stamps):
    """The 12 rows (one per age bin) of one fit in AGING_PARAM_COLUMNS terms: dicts."""
    labels = aging_params.bin_labels(EDGES_LO_DAYS)
    nan_bins = np.full(N_BINS, NAN)
    lim = limits or {"a_lo": NAN, "a_hi": NAN, "beta_lo": NAN, "beta_hi": NAN, "values_lo": nan_bins, "values_hi": nan_bins,
                     "n_boot": 0, "n_boot_failed": 0}
    fixed = name == "beta1"
    rows = []
    for b in range(N_BINS):
        rows.append({
            "version": version, "group": "pooled", "fit": name, "bin": b, "age_bin": labels[b], "edge_lo_days": EDGES_LO_DAYS[b],
            "edge_hi_days": EDGES_LO_DAYS[b + 1] if b + 1 < N_BINS else NAN, "value": point["values"][b],
            "value_lo": lim["values_lo"][b], "value_hi": lim["values_hi"][b], "hits": int(rd["hits_bin"][b]),
            "n_parents": int(rd["parents_bin"][b]), "a": point["a"], "a_lo": lim["a_lo"], "a_hi": lim["a_hi"], "beta": point["beta"],
            "beta_lo": NAN if fixed else lim["beta_lo"], "beta_hi": NAN if fixed else lim["beta_hi"], "beta_fixed": fixed,
            "ref_bin": agefit.REF_BIN, "k_trunc": int(rd["k_trunc"]), "n_hits": int(rd["n_hits"]), "hit_share": rd["hit_share"],
            "parents": aging_params.PARENTS, "n_boot": lim["n_boot"], "n_boot_failed": lim["n_boot_failed"],
            "converged": bool(point["converged"]), "window_start": stamps["window_start"], "window_end": stamps["window_end"],
            "supplement_md5": stamps["supplement_md5"], "estimator": agefit.ESTIMATOR, "provisional": stamps["provisional"]})
    return rows


# ---------------------------------------------------------------- tasks (one worker process each)
def final_task(spec):
    """One (version, fit, chunk of replicates) of the headline row: the point fit, its coverage and the replicates start_rep ... start_rep + n - 1."""
    version, name, beta = spec["version"], spec["fit"], dict(FIT_BETA)[spec["fit"]]
    net, rep, ctx, ages = real_context(version, spec["start"], spec["end"])
    rd = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    n_bins = ages["n_bins"]
    table = agefit.prepare(rd, n_bins)
    point = agefit.fit(table, beta=beta)
    if point["fit_note"]:
        raise ValueError(f"{version} {name}: no estimate ({point['fit_note']})")
    boot = agefit.replicates(ctx, rd, n_bins, point, spec["n"], beta=beta, start_rep=spec["start_rep"])
    print(f"note: {version} {name} replicates {spec['start_rep']} to {spec['start_rep'] + spec['n'] - 1}: a = {point['a']:.4g}, "
          f"beta = {point['beta']:.4g}, {rd['n_hits']:,} hits ({rd['hit_share']:.2%} of the pool's edges), k_trunc {rd['k_trunc']}"
          f"{'' if point['converged'] else ', DID NOT CONVERGE'}", flush=True)
    return {"point": point, "rd": brief(rd), "boot": boot}


def control_fit(sim, version, name, seed, start, end):
    """The two fits of one control network read by the chain of the real stage: {fit: {a, beta, values, k_trunc, n_hits, converged, fit_note, hits_bin}}."""
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)  # no date supplement: a simulated network has none (as fitness_sim.prepare)
    ctx, ages = agefit.age_context(sim, rep, bounds, months, version, f"{STAGE}:{name}:{seed}")
    rd = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    n_bins = ages["n_bins"]
    table = None if rd["fit_note"] else agefit.prepare(rd, n_bins)
    out = {}
    for fit_name, beta in FIT_BETA:
        point = agefit.fit(table, beta=beta) if table is not None else None
        note_text = rd["fit_note"] if point is None else point["fit_note"]
        has = point is not None and not point["fit_note"]
        out[fit_name] = {"a": point["a"] if has else NAN, "beta": point["beta"] if has else NAN,
                         "values": np.asarray(point["values"], np.float64) if has else np.full(n_bins, NAN),
                         "k_trunc": rd["k_trunc"], "n_hits": int(rd["n_hits"]), "converged": bool(has and point["converged"]),
                         "fit_note": note_text, "hits_bin": np.asarray(rd["hits_bin"], np.int64)}
    return out


def control_task(spec):
    """One control of one version for a chunk of seeds: each grown on the version's arrival schedule without aging and fitted. Key: runs."""
    version, name = spec["version"], spec["name"]
    net = load.load_net(version, families=params.FAMILIES)
    schedule = load.arrivals_like(net)
    del net
    runs = []
    for seed in spec["seeds"]:
        sim = control_nets.simulate_control(schedule, name, version, seed, settings=spec["settings"])
        require_aging_free(sim, name)
        runs.append({"seed": seed, "fits": control_fit(sim, version, name, seed, spec["start"], spec["end"])})
        del sim
        gc.collect()
    print(f"note: {version} {name} seeds {spec['seeds'][0]} to {spec['seeds'][-1]} fitted", flush=True)
    return {"runs": runs}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = {"final": final_task, "control": control_task}[spec["kind"]](spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- assembly
def merge_boot(chunks):
    """The replicates of the chunks of one fit, in replicate order, as one dict of arrays (as agefit.replicates returns them)."""
    return {key: np.concatenate([c["boot"][key] for c in chunks], axis=0) for key in ("a", "beta", "values", "converged")}


def control_matrix(runs, fit):
    """{control: array seeds x bins} of the values of a fit, in seed order, from the control tasks' runs of one version."""
    return {name: np.vstack([run["fits"][fit]["values"] for run in runs[name]]) for name in control_nets.CONTROLS if runs.get(name)}


def curve_rows(version, row, fit, values, lo, hi, matrices, ref_bin):
    """The aging_curve.csv rows of one (version, row, fit): 12 dicts, with the controls' band and the claim of age_claim.below_all.

    values, lo, hi are the real step values and their limits; matrices is {control: seeds x bins} of the same fit (empty without
    control networks: the band cells are empty and so is the claim). Everything is rounded to the 8 digits the file carries before
    the rule is applied, so the claim can be recomputed from the committed tables.
    """
    values, lo, hi = round8(values), round8(lo), round8(hi)
    matrices = {name: np.vstack([round8(r) for r in m]) for name, m in matrices.items()}
    flags = age_claim.below_all(values, matrices, ref_bin)
    bands = {name: age_claim.control_band(m) for name, m in matrices.items()}
    labels = aging_params.bin_labels(EDGES_LO_DAYS)
    rows = []
    for b in range(N_BINS):
        out = {"version": version, "row": row, "fit": fit, "bin": b, "age_bin": labels[b], "value": values[b], "lo": lo[b], "hi": hi[b]}
        for name in control_nets.CONTROLS:
            out[f"{name}_lo"], out[f"{name}_hi"] = (float(bands[name][0][b]), float(bands[name][1][b])) if name in bands else (NAN, NAN)
        out["claim"] = "" if flags[b] is None else str(flags[b])
        rows.append(out)
    return rows, flags


def control_rows(version, name, run):
    """The aging_controls.csv rows of one control network: both fits, one row per bin."""
    labels = aging_params.bin_labels(EDGES_LO_DAYS)
    rows = []
    for fit in FITS:
        one = run["fits"][fit]
        values = round8(one["values"])
        for b in range(N_BINS):
            rows.append({"version": version, "control": name, "seed": run["seed"], "fit": fit, "a": one["a"], "beta": one["beta"],
                         "k_trunc": NAN if one["k_trunc"] is None else one["k_trunc"], "n_hits": one["n_hits"],
                         "converged": one["converged"], "fit_note": one["fit_note"], "bin": b, "age_bin": labels[b], "value": values[b],
                         "hits": int(one["hits_bin"][b])})
    return rows


def typed_curve(rows):
    """aging_curve.csv as a typed frame in CURVE_COLUMNS order, rows in the order version, row, fit, bin."""
    frame = pd.DataFrame(rows, columns=list(CURVE_COLUMNS))
    for column in ("version", "row", "fit", "age_bin", "claim"):
        frame[column] = frame[column].astype(str)
    frame["bin"] = pd.to_numeric(frame["bin"]).astype("Int64")
    for column in CURVE_COLUMNS:
        if column not in ("version", "row", "fit", "age_bin", "claim", "bin"):
            frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


def typed_controls(rows):
    """aging_controls.csv as a typed frame in CONTROL_COLUMNS order, rows in the order version, control, seed, fit, bin."""
    frame = pd.DataFrame(rows, columns=list(CONTROL_COLUMNS))
    for column in ("version", "control", "fit", "fit_note", "age_bin"):
        frame[column] = frame[column].astype(str)
    for column in ("seed", "n_hits", "bin", "hits"):
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    frame["k_trunc"] = pd.to_numeric(frame["k_trunc"]).astype("Int64")
    frame["converged"] = frame["converged"].astype(bool)
    for column in ("a", "beta", "value"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"bootstrap replicates per fit (default {DEFAULT_REPS}; fewer need --provisional)")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                    help=f"seeds of every control network (default {DEFAULT_SEEDS}; fewer need --provisional; 0 runs no control)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions, fewer replicates or fewer seeds than the default")
    args = ap.parse_args()
    if args.reps < 0:
        ap.error("--reps must be at least 0")
    if not 0 <= args.seeds <= DEFAULT_SEEDS:
        ap.error(f"--seeds must be between 0 and {DEFAULT_SEEDS}")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.reps < DEFAULT_REPS or args.seeds < DEFAULT_SEEDS
    if partial and not args.provisional:
        print(f"error: a subset of versions, fewer than {DEFAULT_REPS} replicates or fewer than {DEFAULT_SEEDS} seeds would write final-looking "
              "results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) one window from the full pooled net, used unchanged for every version (as the headline stage does); the control settings
    try:
        supplement = stagekit.supplement_md5()
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
        settings = {v: control_nets.control_settings(v) for v in versions} if args.seeds else {}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.reps} replicates per fit, {args.seeds} seeds per control"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    for version in settings:
        print(f"note: {version}: controls with a = {settings[version]['a']:.8g}, lognormal sigma = {settings[version]['sigma']:.8g}", flush=True)
    stamps = {"window_start": stagekit.iso(start), "window_end": stagekit.iso(end), "supplement_md5": supplement,
              "provisional": bool(args.provisional)}

    # (b) one task per (version, fit, chunk of replicates) and per (version, control, chunk of seeds); collected by key, assembled in order
    chunks = [(s, min(REPS_PER_TASK, args.reps - s)) for s in range(0, args.reps, REPS_PER_TASK)] or [(0, 0)]
    seeds = list(control_nets.CONTROL_SEEDS[:args.seeds])
    seed_chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("final", v, fit, j) for v in versions for fit in FITS for j in range(len(chunks))]
    keys += [("control", v, name, j) for v in versions for name in control_nets.CONTROLS for j in range(len(seed_chunks))]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "start": start, "end": end}
            if key[0] == "final":
                spec.update(fit=key[2], start_rep=chunks[key[3]][0], n=chunks[key[3]][1])
            else:
                spec.update(name=key[2], seeds=seed_chunks[key[3]], settings=settings[key[1]])
            futures[key] = pool.submit(run_task, spec)
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {' '.join(str(k) for k in key)} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {' '.join(str(k) for k in key)} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the parameter files, the curve and the controls tables, in a fixed order
    try:
        curve, controls_out, parameter_frames = [], [], {}
        for version in versions:
            runs = {name: [run for j in range(len(seed_chunks)) for run in results[("control", version, name, j)]["runs"]]
                    for name in control_nets.CONTROLS} if seed_chunks else {}
            for name in control_nets.CONTROLS if seed_chunks else ():
                for run in runs[name]:
                    controls_out += control_rows(version, name, run)
            rows = []
            for fit, beta in FIT_BETA:
                done = [results[("final", version, fit, j)] for j in range(len(chunks))]
                point, rd = done[0]["point"], done[0]["rd"]
                limits = agefit.summarise(point, merge_boot(done)) if args.reps else None
                rows += fit_rows_of(version, fit, point, limits, rd, stamps)
                lo = limits["values_lo"] if limits else np.full(N_BINS, NAN)
                hi = limits["values_hi"] if limits else np.full(N_BINS, NAN)
                matrices = control_matrix(runs, fit) if runs else {}
                new, flags = curve_rows(version, "headline", fit, point["values"], lo, hi, matrices, agefit.REF_BIN)
                curve += new
                print(f"note: {version} {fit}: a = {point['a']:.4g}, beta = {point['beta']:.4g}"
                      f"{f' [{limits['beta_lo']:.4g}, {limits['beta_hi']:.4g}]' if limits and beta is None else ''}, "
                      f"{rd['n_hits']:,} hits, k_trunc {rd['k_trunc']}; aging claimed {age_claim.claimed_span(flags, EDGES_LO_DAYS)} "
                      f"(bins {age_claim.claimed_bins(flags)})", flush=True)
                if not point["converged"]:
                    print(f"warning: {version} {fit}: the fit did not converge", flush=True)
            parameter_frames[version] = aging_params.aging_params_frame(rows)
        for version in versions:
            print(f"wrote {aging_params.write_aging_params(parameter_frames[version], version)}")
        print(f"wrote {load.save_table(typed_curve(curve), 'aging_curve', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(typed_controls(controls_out), 'aging_controls', RQ, float_format=params.FLOAT_FORMAT)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
