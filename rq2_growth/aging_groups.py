"""RQ2 aging rows of the four matched base models (and, from the second task of plan 07-13, of the four families): the age curve and
the joint beta of each group on the three versions (AGE-01; D-01, D-02, D-03). A group is described and never tested: the aging-free
control networks of D-04 are pooled networks, so no row of this stage carries a claim that models age, and Phase 8 reads the pooled
parameter files only (this stage writes none).

Run:   python rq2_growth/aging_groups.py [--groups bases] [--versions full no_swarm quant_collapsed] [--reps 200] [--max-workers 1] [--provisional]
       A subset of versions or fewer than 200 replicates need --provisional: the run then marks every row provisional and exits 2
       without it, writing nothing. --groups bases alone is a complete run (it writes the two tables and no figure).
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec, on by default).
       Window: from the full pooled net, as the headline stage (rq2lib.events.family_window), used unchanged for every version.
Steps: per version one pooled four-family net, replayed once; the matched base units of rq2lib.groups (the subtrees of a base model
       and its paired instruct model) on the age pieces of the five-bin grid of rq2lib.agekernel (0-30, 30-90, 90-180, 180-365 and
       365+ days since the parent's pool entry; the 30-90 day bin is the reference, value 1), the base_25m window (the unit's first 25
       calendar months), the dated parents only (the delayed parents, undated or created after their first child, leave hits and
       exposure; degrees are untouched) and every child counted, launch activity included (D-03). Two fits per group by
       rq2lib.agefit on the headline k_trunc cut-off of the group: "joint" (kernel (k + a)^beta and the curve together, beta free)
       and "beta1" (beta fixed at 1, a and the curve refitted), each with the two-way cluster bootstrap of rq2lib.bootstrap on the shared
       weights of net key pooled4 (--reps replicates). A joint fit that did not converge or whose beta lies on a bound of the kernel
       fit is n/a (empty values and a fit_note); its beta = 1 row stays. The seed models of a unit that are delayed parents leave the
       row (left_out): on the real data google/gemma-2-9b is dated after its first child, so a row built from dated parents rests on
       its instruct model gemma-2-9b-it for that base.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_groups.csv (version, group "base:<label>", window, grid, ref_bin, fit, bin,
       age_bin, value, lo, hi, hits, n_parents, a, beta, beta_lo, beta_hi, n_hits, hit_share, min_hits_fine, min_parents_fine,
       k_trunc, n_boot, n_boot_failed, converged, wide, left_out, fit_note, provisional) and numbers_aging_groups.csv (per version
       and group: the joint beta with its interval, the bin values and the hit share). Written only through load.save_table with 8
       significant digits; no file holds a date or time of the run, so a rerun gives the same bytes, whatever --max-workers is.
       There is no claim column and no aging_params file: a group row is a description (the intervals are wide, and two groups
       whose intervals overlap are not called different). Each curve is relative to its own reference bin and its own month
       factors, so two groups are comparable in shape only.
Coverage: four matched bases x three versions x two fits x five bins. Every row states n_hits and hit_share (the hits of the fit
       over the edges of the group's dated parents).
Runtime and memory: one task per version in its own worker process (max_tasks_per_child=1), about 3 GB each; a replicate costs a
       fraction of a second per fit, so --max-workers 3 takes a few minutes.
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
from kernel_age import units_of  # noqa: E402  (the matched base units of Phase 5, used as is)
from rq2lib import agefit, agekernel, aging_params, events, exposure, groups, heldout, kernel, params, stagekit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_groups"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the Phase 5 stages
N_REPS = 200  # replicates of a group fit (a sensitivity-size run: groups are small, so the intervals are wide)
COARSE_EDGES = agekernel.AGE_EDGES_DAYS  # 30, 90, 180, 365 days: the five-bin grid of Phase 5
COARSE_REF_BIN = 1  # the 30-90 day bin
COARSE_NAME = "5 bins"
FIT_BETA = (("joint", None), ("beta1", 1.0))  # fit name, beta (None = free)
FITS = tuple(name for name, _ in FIT_BETA)
GROUP_CHOICES = ("bases",)
BETA_BOUND_TOL = 1e-6  # a joint beta this close to a bound of the kernel fit is not an estimate
NAN = float("nan")
GROUP_COLUMNS = ("version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a",
                 "beta", "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot",
                 "n_boot_failed", "converged", "wide", "left_out", "fit_note", "provisional")
TEXT_COLUMNS = ("version", "group", "window", "grid", "fit", "age_bin", "left_out", "fit_note")
INT_COLUMNS = ("ref_bin", "bin", "hits", "n_parents", "n_hits", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot", "n_boot_failed")
BOOL_COLUMNS = ("converged", "wide", "provisional")
FLOAT_COLUMNS = ("value", "lo", "hi", "a", "beta", "beta_lo", "beta_hi", "hit_share")


# ---------------------------------------------------------------- one group
def base_units(net, rep, bounds, months):
    """[(group, node mask, window, calendar month mask)] of the four matched bases: the unit cut to the dated parents.

    The unit is the subtree union of a base model and its paired instruct model (rq2lib.groups, D-08), the window the unit's first 25
    calendar months (base_25m, D-09); the mask has the delayed parents (undated or created after their first child) removed, as
    the headline of the aging stage does, so their hits and exposure leave the row and their degrees are untouched.
    """
    dated = agefit.dated_mask(rep)
    return [(group, mask & dated, window, month_mask) for group, mask, window, month_mask in units_of(net, rep, bounds, months, ("bases",))]


def brief(rd):
    """What the rows and the numbers need of a row_data dict (small, so a worker can return it)."""
    return {"k_trunc": rd["k_trunc"], "n_hits": int(rd["n_hits"]), "n_hits_all": int(rd["n_hits_all"]), "hit_share": rd["hit_share"],
            "n_edges_pool": int(rd["n_edges_pool"]), "fit_note": rd["fit_note"]}


def joint_problem(point):
    """Why a joint point fit is not an estimate ("" when it is): it did not converge, or beta sits on a bound of the kernel fit."""
    beta = float(point["beta"])
    if not point["converged"]:
        return "joint fit did not converge"
    if beta <= kernel.BETA_MIN + BETA_BOUND_TOL or beta >= kernel.BETA_MAX - BETA_BOUND_TOL:
        return f"joint fit: beta {beta:.4g} is on a bound of the kernel fit ({kernel.BETA_MIN:g} to {kernel.BETA_MAX:g})"
    return ""


def group_row(ctx, ages, node_mask, ref_bin, reps, calendar_mask=None, hit_mask=None):
    """The joint and the beta = 1 row of one group by agefit: {"rd", "hits_bin", "parents_bin", "expo_bin", "fits": {fit: {...}}}.

    node_mask (bool per node; the caller has already cut it to the dated parents), calendar_mask (bool per calendar month: the
    group's window) and hit_mask (bool per counted hit of ctx: removes hits only, the exposure stays) go to agefit.age_row; ref_bin
    is the reference bin of the grid; reps the number of bootstrap replicates (0 gives no interval). Each fit is {"point", "limits",
    "fit_note", "converged"}. The point is None, and fit_note says why, when the group has no fit or when the joint fit did not
    converge or has beta on a bound (that row is n/a and costs no bootstrap work); the beta = 1 fit stays.
    """
    n_bins = int(ages["n_bins"])
    rd = agefit.age_row(ctx, ages, node_mask=node_mask, hit_mask=hit_mask, calendar_mask=calendar_mask)
    table = None if rd["fit_note"] else agefit.prepare(rd, n_bins)
    fits = {}
    for name, beta in FIT_BETA:
        point = agefit.fit(table, beta=beta, ref_bin=ref_bin) if table is not None else None
        note = rd["fit_note"] if point is None else point["fit_note"]
        if point is not None and not note and beta is None:
            note = joint_problem(point)
        if note:
            fits[name] = {"point": None, "limits": None, "fit_note": note, "converged": False}
            continue
        limits = None
        if reps:
            limits = agefit.summarise(point, agefit.replicates(ctx, rd, n_bins, point, reps, beta=beta, ref_bin=ref_bin))
        fits[name] = {"point": point, "limits": limits, "fit_note": "", "converged": bool(point["converged"])}
    return {"rd": brief(rd), "hits_bin": np.asarray(rd["hits_bin"], np.int64), "parents_bin": np.asarray(rd["parents_bin"], np.int64),
            "expo_bin": np.asarray(rd["expo_bin"], np.float64), "fits": fits}


# ---------------------------------------------------------------- rows and numbers
def group_rows(version, unit, done, stamps):
    """The aging_groups.csv rows of one group: one per (fit, bin) as dicts in GROUP_COLUMNS terms.

    unit: group, window, grid, ref_bin, edges_lo_days (lower edge of every bin), wide, left_out, min_hits_fine and min_parents_fine
    (the fine-bin minima that chose the grid, None for a group on a fixed grid). done: the group_row result.
    """
    labels = aging_params.bin_labels(unit["edges_lo_days"])
    n_bins = len(labels)
    rows = []
    for name in FITS:
        one = done["fits"][name]
        point, limits = one["point"], one["limits"]
        values = np.asarray(point["values"], np.float64) if point else np.full(n_bins, NAN)
        lo = limits["values_lo"] if limits else np.full(n_bins, NAN)
        hi = limits["values_hi"] if limits else np.full(n_bins, NAN)
        fixed = name == "beta1"
        for b in range(n_bins):
            rows.append({
                "version": version, "group": unit["group"], "window": unit["window"], "grid": unit["grid"], "ref_bin": unit["ref_bin"],
                "fit": name, "bin": b, "age_bin": labels[b], "value": values[b], "lo": lo[b], "hi": hi[b],
                "hits": int(done["hits_bin"][b]), "n_parents": int(done["parents_bin"][b]),
                "a": point["a"] if point else NAN, "beta": point["beta"] if point else NAN,
                "beta_lo": NAN if fixed or not limits else limits["beta_lo"], "beta_hi": NAN if fixed or not limits else limits["beta_hi"],
                "n_hits": done["rd"]["n_hits"], "hit_share": done["rd"]["hit_share"],
                "min_hits_fine": unit["min_hits_fine"], "min_parents_fine": unit["min_parents_fine"],
                "k_trunc": done["rd"]["k_trunc"], "n_boot": limits["n_boot"] if limits else 0,
                "n_boot_failed": limits["n_boot_failed"] if limits else 0, "converged": one["converged"], "wide": unit["wide"],
                "left_out": unit["left_out"], "fit_note": one["fit_note"], "provisional": stamps["provisional"]})
    return rows


def group_numbers(version, unit, done):
    """The numbers of one group: (version, family = group, series = fit, name, value) tuples."""
    out = []
    for name in FITS:
        one = done["fits"][name]
        point, limits = one["point"], one["limits"]
        fixed = name == "beta1"

        def add(key, value, series=name):
            out.append((version, unit["group"], series, key, value))

        add("a", point["a"] if point else NAN)
        add("beta", point["beta"] if point else NAN)
        add("beta_lo", NAN if fixed or not limits else limits["beta_lo"])
        add("beta_hi", NAN if fixed or not limits else limits["beta_hi"])
        add("converged", one["converged"])
        add("fit_note", one["fit_note"])
        add("n_boot", limits["n_boot"] if limits else 0)
        for b in range(len(unit["edges_lo_days"])):
            add(f"bin{b}_value", point["values"][b] if point else NAN)
            add(f"bin{b}_lo", limits["values_lo"][b] if limits else NAN)
            add(f"bin{b}_hi", limits["values_hi"][b] if limits else NAN)
    for key, value in (("n_hits", done["rd"]["n_hits"]), ("hit_share", done["rd"]["hit_share"]), ("k_trunc", stagekit.or_nan(done["rd"]["k_trunc"])),
                       ("grid", unit["grid"]), ("window", unit["window"]), ("ref_bin", unit["ref_bin"]), ("wide", unit["wide"]),
                       ("left_out", unit["left_out"]), ("n_edges_pool", done["rd"]["n_edges_pool"])):
        out.append((version, unit["group"], "", key, value))
    return out


def typed_groups(rows):
    """aging_groups.csv as a typed frame in GROUP_COLUMNS order, rows in the order version, group, fit, bin."""
    frame = pd.DataFrame(rows, columns=list(GROUP_COLUMNS))
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


# ---------------------------------------------------------------- the task of one version (one worker process)
def version_task(spec):
    """One version: the pooled four-family net replayed once, then every wanted group. Keys: units (unit dict, group_row result), seconds."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {stagekit.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%}), "
          f"{int(rep['delayed'].sum()):,} delayed parents left out", flush=True)
    out = []
    if "bases" in spec["groups"]:
        ctx, ages = agefit.age_context(net, rep, bounds, months, version, NET_KEY, edges_days=COARSE_EDGES)
        ids = list(net.ids)
        for (group, mask, window, calendar), (label, base_id, instruct_id) in zip(base_units(net, rep, bounds, months), groups.BASE_PAIRS):
            done = group_row(ctx, ages, mask, COARSE_REF_BIN, spec["reps"], calendar_mask=calendar)
            left_out = ";".join(i for i in (base_id, instruct_id) if i in ids and bool(rep["delayed"][ids.index(i)]))
            unit = {"group": group, "window": window, "grid": COARSE_NAME, "ref_bin": COARSE_REF_BIN,
                    "edges_lo_days": (0.0,) + tuple(float(e) for e in COARSE_EDGES), "wide": True, "left_out": left_out,
                    "min_hits_fine": None, "min_parents_fine": None}
            out.append((unit, done))
            joint = done["fits"]["joint"]
            print(f"note: {version} {group}: {done['rd']['n_hits']:,} hits ({done['rd']['hit_share']:.2%} of the pool's edges), k_trunc "
                  f"{done['rd']['k_trunc']}; joint "
                  + (f"beta = {joint['point']['beta']:.4g}" if joint["point"] else f"n/a ({joint['fit_note']})")
                  + (f"; left out as delayed parents: {left_out}" if left_out else ""), flush=True)
            gc.collect()
        del ctx, ages
    return {"units": out}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = version_task(spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES), help="groups to fit (default: all)")
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--reps", type=int, default=N_REPS, help=f"bootstrap replicates per fit (default {N_REPS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions or fewer replicates")
    args = ap.parse_args()
    if args.reps < 0:
        ap.error("--reps must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.reps < N_REPS
    if partial and not args.provisional:
        print(f"error: a subset of versions or fewer than {N_REPS} replicates would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    wanted = [g for g in GROUP_CHOICES if g in args.groups]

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
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.reps} replicates per fit{' (provisional)' if args.provisional else ''}",
          flush=True)

    # (b) one task per version, collected by key and assembled in order, so the output does not depend on --max-workers
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "groups": wanted}) for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the tables in a fixed order
    try:
        stamps = {"provisional": bool(args.provisional)}
        rows, numbers = [], [("", "", "", name, value) for name, value in (
            ("n_reps", args.reps), ("provisional", bool(args.provisional)), ("window_start", stagekit.iso(start)),
            ("window_end", stagekit.iso(end)), ("supplement_md5", supplement), ("estimator", agefit.ESTIMATOR),
            ("coarse_edges_days", ";".join(str(e) for e in COARSE_EDGES)), ("coarse_ref_bin", COARSE_REF_BIN))]
        order = {group: i for i, group in enumerate("base:" + label for label in params.BASE_LABELS)}
        for version in versions:
            for unit, done in sorted(results[version]["units"], key=lambda pair: order.get(pair[0]["group"], len(order))):
                rows += group_rows(version, unit, done, stamps)
                numbers += group_numbers(version, unit, done)
        numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
        bad = [n for n in numbers_df["name"].unique() if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"numbers named {bad} would be held-out statistics (D-15)")
        print(f"wrote {load.save_table(typed_groups(rows), 'aging_groups', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers_df, 'numbers_aging_groups', RQ, float_format=params.FLOAT_FORMAT)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
