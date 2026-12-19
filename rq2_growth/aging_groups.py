"""RQ2 aging rows of the four matched base models and of the four families: the age curve and the joint beta of each group on the
three versions (AGE-01; D-01, D-02, D-03). A group is described and never tested: the aging-free control networks of D-04 are pooled
networks, so no row of this stage carries a claim that models age, and Phase 8 reads the pooled parameter files only (this stage
writes none).

Run:   python rq2_growth/aging_groups.py [--groups bases families] [--versions full no_swarm quant_collapsed] [--reps 200] [--max-workers 1] [--provisional]
       A subset of versions or fewer than 200 replicates need --provisional: the run then marks every row provisional and exits 2
       without it, writing nothing. --groups bases alone is a complete run (it writes the two tables and no figure); the figure is
       drawn when both groups are run, and then needs results/rq2/aging_params_{version}.csv (the pooled headline curve).
       results/rq2/aging_recovery.csv and numbers_aging_recovery.csv are read once for the caption of the figure when the table is there (the
       caption says how the step-curve recovery check came out, from the stage's own verdict, or that the table was not read; a provisional
       table or numbers file, or a numbers file without stage_passes, stops the run with exit 1); no table or number depends on it.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec, on by default).
       Window: from the full pooled net, as the headline stage (rq2lib.events.family_window), used unchanged for every version.
Steps: per version one pooled four-family net, replayed once, the dated parents only (the delayed parents, undated or created after
       their first child, leave hits and exposure; degrees are untouched) and every child counted, launch activity included (D-03).
       Matched bases: the units of rq2lib.groups (the subtrees of a base model and its paired instruct model) on the five-bin grid
       of rq2lib.agekernel (0-30, 30-90, 90-180, 180-365 and 365+ days since the parent's pool entry; the 30-90 day bin is the
       reference, value 1), in the unit's first 25 calendar months (base_25m), flagged wide. Families: the four families on the
       whole window (a model of two families counts in both rows, as in Phase 5), on a grid that a rule picks from the family's own
       hits: GRID_MIN_HITS and GRID_MIN_PARENTS were set, tested and committed before the first family row was computed, and they,
       the edges and the reference bin do not change after it. The twelve bins of rq2lib.agefit (reference 30-60 days) when every
       one of them has at least 100 hits and 30 distinct parents with a hit; else the five bins (flagged wide) when the 30-90 day
       bin has at least 100 hits; else none (n/a, grid "none"). Two fits per group by rq2lib.agefit on the group's own headline
       k_trunc cut-off: "joint" (kernel (k + a)^beta and the curve together, beta free) and "beta1" (beta fixed at 1, a and the curve
       refitted), each with the two-way cluster bootstrap of rq2lib.bootstrap on the shared weights of net key pooled4 (--reps
       replicates). A joint fit that did not converge or whose beta lies on a bound of the kernel fit is n/a (empty values and a
       fit_note); its beta = 1 row stays. The seed models of a base unit that are delayed parents leave the row (left_out): on
       the real data google/gemma-2-9b is dated after its first child, so the Gemma row rests on gemma-2-9b-it for that base.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_groups.csv (version, group "base:<label>" or the family, window, grid,
       ref_bin, fit, bin, age_bin, value, lo, hi, hits, n_parents, a, beta, beta_lo, beta_hi, n_hits, hit_share, min_hits_fine,
       min_parents_fine, k_trunc, n_boot, n_boot_failed, converged, wide, left_out, fit_note, provisional; min_hits_fine and
       min_parents_fine are the smallest hit count and parent count over the twelve fine bins, the numbers that chose a family's grid),
       numbers_aging_groups.csv (per version and group: the beta with its interval, the bin values, the hit share, the grid) and
       aging_groups.png (top row the families beside the pooled headline curve, bottom row the bases; one column per version; the
       joint fit; a group on the five bins is dashed, with its reference bin in the legend). Written only through load.save_table
       and load.save_fig with 8 significant digits; no file holds a date or time of the run, so a rerun gives the same bytes,
       whatever --max-workers is. There is no claim column and no aging_params file: a group row is a description (the intervals
       are wide, and two groups whose intervals overlap are not called different). Each curve is relative to its own reference
       bin and its own month factors, so two groups are comparable in shape only.
Coverage: four matched bases and four families x three versions x two fits x five or twelve bins (one row per fit where the rule
       gives no grid). Every row states n_hits and hit_share (the hits of the fit over the edges of the group's dated parents).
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
from rq2lib import agefit, agekernel, aging_caveats, aging_params, events, exposure, groups, heldout, kernel, params, stagekit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_groups"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the Phase 5 stages
N_REPS = 200  # replicates of a group fit (a sensitivity-size run: groups are small, so the intervals are wide)
COARSE_EDGES = agekernel.AGE_EDGES_DAYS  # 30, 90, 180, 365 days: the five-bin grid of Phase 5
COARSE_REF_BIN = 1  # the 30-90 day bin
COARSE_NAME = "5 bins"
FINE_EDGES = agefit.AGE_EDGES_DAYS_FINE  # the twelve bins of the pooled aging stage
FINE_REF_BIN = agefit.REF_BIN  # the 30-60 day bin
FINE_NAME = "12 bins"
NONE_NAME = "none"
# The grid rule. These two numbers were set, with their test (tests/test_aging_groups.py), before the first family row was computed,
# and nothing about the rule, the edges or the reference bins changes after a family row has been seen (T-07-23).
GRID_MIN_HITS = 100     # hits a bin needs; for the five bins only the reference bin is asked
GRID_MIN_PARENTS = 30   # distinct parents with a hit a bin needs for the twelve bins (the Phase 5 thin-class cut-off)
COARSE_REF_FINE_BINS = tuple(b for b, lo in enumerate((0,) + tuple(FINE_EDGES)) if COARSE_EDGES[COARSE_REF_BIN - 1] <= lo < COARSE_EDGES[COARSE_REF_BIN])
FIT_BETA = (("joint", None), ("beta1", 1.0))  # fit name, beta (None = free)
FITS = tuple(name for name, _ in FIT_BETA)
GROUP_CHOICES = ("bases", "families")
BETA_BOUND_TOL = 1e-6  # a joint beta this close to a bound of the kernel fit is not an estimate
NAN = float("nan")
GROUP_COLUMNS = ("version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a",
                 "beta", "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot",
                 "n_boot_failed", "converged", "wide", "left_out", "fit_note", "provisional")
TEXT_COLUMNS = ("version", "group", "window", "grid", "fit", "age_bin", "left_out", "fit_note")
INT_COLUMNS = ("ref_bin", "bin", "hits", "n_parents", "n_hits", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot", "n_boot_failed")
BOOL_COLUMNS = ("converged", "wide", "provisional")
FLOAT_COLUMNS = ("value", "lo", "hi", "a", "beta", "beta_lo", "beta_hi", "hit_share")
GROUP_ORDER = tuple(params.FAMILIES) + tuple("base:" + label for label in params.BASE_LABELS)  # the order of the rows of every version


# ---------------------------------------------------------------- the grid rule
def grid_for(hits, parents):
    """"12 bins", "5 bins" or None: the grid of a family from its hits and distinct parents with a hit in the twelve fine bins.

    The twelve bins when every fine bin has at least GRID_MIN_HITS hits and GRID_MIN_PARENTS parents with a hit; else the five
    bins when the coarse reference bin (30 to 90 days, the fine bins 30-60 and 60-90) has at least GRID_MIN_HITS hits; else None.
    """
    hits, parents = np.asarray(hits), np.asarray(parents)
    if len(hits) != len(FINE_EDGES) + 1 or len(parents) != len(hits):
        raise ValueError(f"grid_for needs {len(FINE_EDGES) + 1} fine bins of hits and of parents, got {len(hits)} and {len(parents)}")
    if (hits >= GRID_MIN_HITS).all() and (parents >= GRID_MIN_PARENTS).all():
        return FINE_NAME
    if int(hits[list(COARSE_REF_FINE_BINS)].sum()) >= GRID_MIN_HITS:
        return COARSE_NAME
    return None


# ---------------------------------------------------------------- one group
def base_units(net, rep, bounds, months):
    """[(group, node mask, window, calendar month mask)] of the four matched bases: the unit cut to the dated parents.

    The unit is the subtree union of a base model and its paired instruct model (rq2lib.groups, D-08), the window the unit's first 25
    calendar months (base_25m, D-09); the mask has the delayed parents (undated or created after their first child) removed, as
    the headline of the aging stage does, so their hits and exposure leave the row and their degrees are untouched.
    """
    dated = agefit.dated_mask(rep)
    return [(group, mask & dated, window, month_mask) for group, mask, window, month_mask in units_of(net, rep, bounds, months, ("bases",))]


def family_units(net, rep):
    """[(family, node mask)] of the four families in params order: the family's nodes cut to the dated parents.

    A node of two families (a merge child) is in both masks, so its hits count in both family rows, as in Phase 5; the window of a
    family is the whole window of the net.
    """
    dated = agefit.dated_mask(rep)
    return [(family, groups.family_mask(net, family) & dated) for family in params.FAMILIES]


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


def group_row(ctx, ages, node_mask, ref_bin, reps, calendar_mask=None, hit_mask=None, rd=None):
    """The joint and the beta = 1 row of one group by agefit: {"rd", "hits_bin", "parents_bin", "expo_bin", "fits": {fit: {...}}}.

    node_mask (bool per node; the caller has already cut it to the dated parents), calendar_mask (bool per calendar month: the
    group's window) and hit_mask (bool per counted hit of ctx: removes hits only, the exposure stays) go to agefit.age_row; ref_bin
    is the reference bin of the grid; reps the number of bootstrap replicates (0 gives no interval). rd is the row_data of the same
    masks when the caller has it already (the grid rule needs it). Each fit is {"point", "limits", "fit_note", "converged"}. The
    point is None, and fit_note says why, when the group has no fit or when the joint fit did not converge or has beta on a bound
    (that row is n/a and costs no bootstrap work); the beta = 1 fit stays.
    """
    n_bins = int(ages["n_bins"])
    if rd is None:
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


def no_grid(rd, note):
    """The group_row-shaped result of a family that the grid rule gives no grid: no fit of either kind, the reason in fit_note."""
    fits = {name: {"point": None, "limits": None, "fit_note": note, "converged": False} for name in FITS}
    return {"rd": brief(rd), "hits_bin": np.asarray(rd["hits_bin"], np.int64), "parents_bin": np.asarray(rd["parents_bin"], np.int64),
            "expo_bin": np.asarray(rd["expo_bin"], np.float64), "fits": fits}


# ---------------------------------------------------------------- rows and numbers
def group_rows(version, unit, done, stamps):
    """The aging_groups.csv rows of one group: one per (fit, bin) as dicts in GROUP_COLUMNS terms (one per fit when there is no grid).

    unit: group, window, grid, ref_bin, edges_lo_days (lower edge of every bin; None without a grid), wide, left_out, min_hits_fine and
    min_parents_fine (the fine-bin minima that chose the grid, None for a group on a fixed grid). done: the group_row result.
    """
    has_grid = unit["edges_lo_days"] is not None
    labels = aging_params.bin_labels(unit["edges_lo_days"]) if has_grid else [""]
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
                "version": version, "group": unit["group"], "window": unit["window"], "grid": unit["grid"],
                "ref_bin": unit["ref_bin"] if has_grid else NAN, "fit": name, "bin": b if has_grid else NAN, "age_bin": labels[b],
                "value": values[b], "lo": lo[b], "hi": hi[b],
                "hits": int(done["hits_bin"][b]) if has_grid else NAN, "n_parents": int(done["parents_bin"][b]) if has_grid else NAN,
                "a": point["a"] if point else NAN, "beta": point["beta"] if point else NAN,
                "beta_lo": NAN if fixed or not limits else limits["beta_lo"], "beta_hi": NAN if fixed or not limits else limits["beta_hi"],
                "n_hits": done["rd"]["n_hits"], "hit_share": done["rd"]["hit_share"],
                "min_hits_fine": NAN if unit["min_hits_fine"] is None else unit["min_hits_fine"],
                "min_parents_fine": NAN if unit["min_parents_fine"] is None else unit["min_parents_fine"],
                "k_trunc": stagekit.or_nan(done["rd"]["k_trunc"]), "n_boot": limits["n_boot"] if limits else 0,
                "n_boot_failed": limits["n_boot_failed"] if limits else 0, "converged": one["converged"], "wide": unit["wide"],
                "left_out": unit["left_out"], "fit_note": one["fit_note"], "provisional": stamps["provisional"]})
    return rows


def group_numbers(version, unit, done):
    """The numbers of one group: (version, family = group, series = fit, name, value) tuples."""
    out = []
    n_bins = len(unit["edges_lo_days"]) if unit["edges_lo_days"] is not None else 0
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
        for b in range(n_bins):
            add(f"bin{b}_value", point["values"][b] if point else NAN)
            add(f"bin{b}_lo", limits["values_lo"][b] if limits else NAN)
            add(f"bin{b}_hi", limits["values_hi"][b] if limits else NAN)
    extra = [] if unit["min_hits_fine"] is None else [("min_hits_fine", unit["min_hits_fine"]), ("min_parents_fine", unit["min_parents_fine"])]
    for key, value in (("n_hits", done["rd"]["n_hits"]), ("hit_share", done["rd"]["hit_share"]), ("k_trunc", stagekit.or_nan(done["rd"]["k_trunc"])),
                       ("grid", unit["grid"]), ("window", unit["window"]), ("ref_bin", unit["ref_bin"] if n_bins else NAN),
                       ("wide", unit["wide"]), ("left_out", unit["left_out"]), ("n_edges_pool", done["rd"]["n_edges_pool"])) + tuple(extra):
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
def unit_of(group, window, grid, ref_bin, edges, wide, left_out="", minima=None):
    """The description of a group that group_rows and group_numbers read."""
    lows = None if edges is None else (0.0,) + tuple(float(e) for e in edges)
    return {"group": group, "window": window, "grid": grid, "ref_bin": ref_bin, "edges_lo_days": lows, "wide": wide, "left_out": left_out,
            "min_hits_fine": None if minima is None else minima[0], "min_parents_fine": None if minima is None else minima[1]}


def note_group(version, unit, done):
    joint = done["fits"]["joint"]
    print(f"note: {version} {unit['group']} ({unit['grid']}): {done['rd']['n_hits']:,} hits ({done['rd']['hit_share']:.2%} of the pool's edges), "
          f"k_trunc {done['rd']['k_trunc']}; joint "
          + (f"beta = {joint['point']['beta']:.4g}" if joint["point"] else f"n/a ({joint['fit_note']})")
          + (f"; left out as delayed parents: {unit['left_out']}" if unit["left_out"] else ""), flush=True)


def version_task(spec):
    """One version: the pooled four-family net replayed once, then every wanted group. Key: units, a list of (unit, group_row result)."""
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
    out, pending = [], []
    if "families" in spec["groups"]:  # the twelve-bin pass: every family's fine tallies choose its grid (grid_for)
        ctx, ages = agefit.age_context(net, rep, bounds, months, version, NET_KEY, edges_days=FINE_EDGES)
        for family, mask in family_units(net, rep):
            rd = agefit.age_row(ctx, ages, node_mask=mask)
            hits, parents = np.asarray(rd["hits_bin"], np.int64), np.asarray(rd["parents_bin"], np.int64)
            grid, minima = grid_for(hits, parents), (int(hits.min()), int(parents.min()))
            if grid == FINE_NAME:
                unit = unit_of(family, "family", FINE_NAME, FINE_REF_BIN, FINE_EDGES, False, minima=minima)
                done = group_row(ctx, ages, mask, FINE_REF_BIN, reps, rd=rd)
            elif grid == COARSE_NAME:
                pending.append((family, mask, minima))
                continue
            else:
                unit = unit_of(family, "family", NONE_NAME, None, None, True, minima=minima)
                done = no_grid(rd, f"no grid: {int(hits[list(COARSE_REF_FINE_BINS)].sum())} hits in the 30-90 day bin, fewer than {GRID_MIN_HITS}")
            out.append((unit, done))
            note_group(version, unit, done)
            gc.collect()
        del ctx, ages
        gc.collect()
    if "bases" in spec["groups"] or pending:  # the five-bin pass: the families that the rule put on five bins, and the bases
        ctx, ages = agefit.age_context(net, rep, bounds, months, version, NET_KEY, edges_days=COARSE_EDGES)
        for family, mask, minima in pending:
            unit = unit_of(family, "family", COARSE_NAME, COARSE_REF_BIN, COARSE_EDGES, True, minima=minima)
            done = group_row(ctx, ages, mask, COARSE_REF_BIN, reps)
            out.append((unit, done))
            note_group(version, unit, done)
            gc.collect()
        if "bases" in spec["groups"]:
            ids = list(net.ids)
            for (group, mask, window, calendar), (label, base_id, instruct_id) in zip(base_units(net, rep, bounds, months), groups.BASE_PAIRS):
                done = group_row(ctx, ages, mask, COARSE_REF_BIN, reps, calendar_mask=calendar)
                left_out = ";".join(i for i in (base_id, instruct_id) if i in ids and bool(rep["delayed"][ids.index(i)]))
                unit = unit_of(group, window, COARSE_NAME, COARSE_REF_BIN, COARSE_EDGES, True, left_out=left_out)
                out.append((unit, done))
                note_group(version, unit, done)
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


# ---------------------------------------------------------------- the figure
PLOT_EDGES = {FINE_NAME: (0.5,) + tuple(float(e) for e in FINE_EDGES) + (1460.0,),
              COARSE_NAME: (0.5,) + tuple(float(e) for e in COARSE_EDGES) + (1460.0,)}  # bin edges as drawn: from half a day to four years
REF_TEXT = {FINE_NAME: "ref 30-60 d", COARSE_NAME: "ref 30-90 d"}
CAPTION_HEAD = (
    "Attachment against a model's age since its pool entry, joint fit (kernel and curve together), dated parents only. Top row: the four "
    "families on the whole window; bottom row: the four matched base models on their first 25 calendar months. Grey: the pooled four "
    "families (twelve bins, reference 30-60 days). Solid: a group on the twelve bins; dashed: a group on the five bins (reference "
    "30-90 days, flagged wide), chosen for each family by a rule on its hits (at least 100 hits and 30 parents in every one of the twelve "
    "bins). Each curve is relative to its own reference bin and its own month factors, so groups are comparable in shape only; the "
    "shaded bands are 95% two-way bootstrap limits (200 replicates), wide for a small group, and overlapping bands are not a difference. "
    "No row claims that models age: a group is described, not tested. Bins younger than the reference bin carry the uploader's own "
    "launch children; ")
CAPTION_TAIL = " The beta = 1 rows are in aging_groups.csv."


def recovery_clause(recovery):
    """The clause of the caption on the recovery check of the step curve, from aging_caveats.read_recovery's facts (None: not read).

    "Passed" is the stage's own verdict (stage_passes): a stage that failed on a shape parameter, a flagged quantity or a network without an
    estimate while every bin passed is not described as passed."""
    if recovery is None:
        return ("the recovery check of the step curve (aging_recovery.csv) was not read for this figure, so the figure does not say how well "
                "the curve was recovered there.")
    n_bins, n_failed, n_young = recovery["n_bins"], recovery["n_failed"], recovery["n_young"]
    if not n_bins:
        return "aging_recovery.md records no bin of the step curve, so the figure does not say how well the curve was recovered there."
    if recovery["stage_passes"]:
        return "the step curve passed the recovery check with no more misses than chance allows (aging_recovery.md)."
    if not n_failed:
        return ("the step curve did not pass the recovery check, although no bin of it is marked failed (the failure is in a shape parameter, a "
                "flagged quantity or a network without an estimate; aging_recovery.md).")
    if n_young:
        return "the step-curve recovery failed in the youngest bins (aging_recovery.md)."
    return "the step-curve recovery failed in part, but not in the youngest bins (aging_recovery.md)."


def caption(recovery):
    """The text under the figure; its recovery clause follows the committed recovery table (recovery_clause), the rest is fixed."""
    return CAPTION_HEAD + recovery_clause(recovery) + CAPTION_TAIL


def read_recovery():
    """The facts of the committed recovery check (aging_caveats.read_recovery: the step-bin counts of results/rq2/aging_recovery.csv and
    stage_passes of numbers_aging_recovery.csv, HFG_RESULTS applies), or None when the table is not there; ValueError naming the file when a
    table is provisional or the numbers file has no stage_passes."""
    return aging_caveats.read_recovery()


def read_pooled(version):
    """The pooled headline joint curve of a version from its aging parameter file: (values, bin edges as drawn), sorted by bin."""
    rows = aging_params.fit_rows(aging_params.read_aging_params(version), "joint").sort_values("bin")
    return rows["value"].to_numpy(float)


def groups_figure(frame, versions, recovery=None):
    """Two rows (families, bases) by one column per version: the joint age curve of every group beside the pooled headline curve.
    recovery: the facts of the recovery check (read_recovery) that the caption reads, or None."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    kinds = (("families", tuple(params.FAMILIES)), ("bases", tuple("base:" + label for label in params.BASE_LABELS)))
    colour = {**{f: load.FAMILY_COLORS[f] for f in params.FAMILIES},
              **{"base:" + label: load.FAMILY_COLORS[family] for family, label in zip(params.FAMILIES, params.BASE_LABELS)}}
    fig, axes = plt.subplots(len(kinds), len(versions), sharex=True, sharey=True, figsize=(4.6 * len(versions) + 0.8, 3.9 * len(kinds) + 1.2),
                             squeeze=False)
    shown = []
    what = {}  # group -> {version: what is drawn: its grid, "no joint fit" or "no grid"}
    for r, (_, members) in enumerate(kinds):
        for c, version in enumerate(versions):
            ax = axes[r][c]
            pooled = read_pooled(version)
            ax.axhline(1.0, color="0.6", linewidth=0.6, zorder=1)
            ax.stairs(pooled, np.array(PLOT_EDGES[FINE_NAME]), baseline=None, color="0.55", linewidth=2.6, zorder=2)
            shown.extend(pooled[np.isfinite(pooled) & (pooled > 0)].tolist())
            for group in members:
                part = frame[(frame["version"] == version) & (frame["group"] == group) & (frame["fit"] == "joint")].sort_values("bin")
                grid = part["grid"].iloc[0] if len(part) else NONE_NAME
                values = part["value"].to_numpy(float) if len(part) else np.array([])
                if grid in PLOT_EDGES and len(values) and np.isfinite(values).any():
                    edges = np.array(PLOT_EDGES[grid])
                    lo, hi = part["lo"].to_numpy(float), part["hi"].to_numpy(float)
                    if np.isfinite(lo).all():
                        ax.stairs(hi, edges, baseline=lo, fill=True, color=colour[group], alpha=0.10, linewidth=0, zorder=3)
                        shown.extend(lo[lo > 0].tolist() + hi[hi > 0].tolist())
                    ax.stairs(values, edges, baseline=None, color=colour[group], linestyle="-" if grid == FINE_NAME else "--", linewidth=1.5, zorder=4)
                    shown.extend(values[np.isfinite(values) & (values > 0)].tolist())
                    what.setdefault(group, {})[version] = f"{grid}, {REF_TEXT[grid]}"
                else:
                    what.setdefault(group, {})[version] = "no joint fit" if grid in PLOT_EDGES else "no grid"
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1, 10, 100, 1000])
            ax.set_xticklabels(["1", "10", "100", "1,000"])
            ax.xaxis.set_minor_locator(NullLocator())
            if r == 0:
                ax.set_title(version)
            if c == 0:
                ax.set_ylabel(f"relative rate per model\n({kinds[r][0]})")
            if r == len(kinds) - 1:
                ax.set_xlabel("age since pool entry (days)")
    positive = np.array([v for v in shown if np.isfinite(v) and v > 0])
    if len(positive):
        axes[0][0].set_ylim(bottom=float(positive.min()) / 1.6, top=float(positive.max()) * 1.4)
    handles = [Line2D([0], [0], color="0.55", linewidth=2.6, label="pooled four families (12 bins, ref 30-60 d)")]
    for group in dict.fromkeys(g for _, members in kinds for g in members):
        by = what.get(group, {})
        kinds_here = list(dict.fromkeys(by.values()))
        text = kinds_here[0] if len(kinds_here) == 1 else "; ".join(f"{k} on {', '.join(v for v in by if by[v] == k)}" for k in kinds_here)
        dashed = kinds_here and kinds_here[0].startswith(COARSE_NAME)
        handles.append(Line2D([0], [0], color=colour[group], linestyle="--" if dashed else "-", linewidth=1.5,
                              label=f"{group.replace('base:', '')} ({text})"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.062))
    fig.text(0.01, 0.005, caption(recovery), fontsize=5.8, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.16, 1, 0.99))
    return fig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES), help="groups to fit (default: both)")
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
    drawn = len(wanted) == len(GROUP_CHOICES)  # the figure shows both rows

    # (a) one window from the full pooled net, used unchanged for every version (as the headline stage does); the pooled curves of the figure
    try:
        supplement = stagekit.supplement_md5()
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
        recovery = None
        if drawn:
            for version in versions:
                read_pooled(version)  # refuses a missing or malformed parameter file before any run time is spent
            recovery = read_recovery()  # for the caption of the figure only; None when the table is not there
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

    # (c) the tables and the figure in a fixed order
    try:
        stamps = {"provisional": bool(args.provisional)}
        run_numbers = [("n_reps", args.reps), ("provisional", bool(args.provisional)), ("window_start", stagekit.iso(start)),
                       ("window_end", stagekit.iso(end)), ("supplement_md5", supplement), ("estimator", agefit.ESTIMATOR),
                       ("coarse_edges_days", ";".join(str(e) for e in COARSE_EDGES)), ("coarse_ref_bin", COARSE_REF_BIN)]
        if "families" in wanted:
            run_numbers += [("grid_min_hits", GRID_MIN_HITS), ("grid_min_parents", GRID_MIN_PARENTS),
                            ("fine_edges_days", ";".join(str(e) for e in FINE_EDGES)), ("fine_ref_bin", FINE_REF_BIN)]
        rows, numbers = [], [("", "", "", name, value) for name, value in run_numbers]
        order = {group: i for i, group in enumerate(GROUP_ORDER)}
        for version in versions:
            for unit, done in sorted(results[version]["units"], key=lambda pair: order[pair[0]["group"]]):
                rows += group_rows(version, unit, done, stamps)
                numbers += group_numbers(version, unit, done)
        numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
        bad = [n for n in numbers_df["name"].unique() if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"numbers named {bad} would be held-out statistics (D-15)")
        frame = typed_groups(rows)
        print(f"wrote {load.save_table(frame, 'aging_groups', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers_df, 'numbers_aging_groups', RQ, float_format=params.FLOAT_FORMAT)}")
        if drawn:
            print(f"wrote {load.save_fig(groups_figure(frame, versions, recovery), 'aging_groups', RQ)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
