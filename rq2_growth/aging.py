"""RQ2 aging stage: the joint fit of the attachment kernel and a 12-step aging curve of the four families pooled, the Phase 8 parameter
files it writes, and the curve against four kinds of networks grown without aging (AGE-01; D-01, D-02, D-03, D-04). Plan 07-01 wrote
the parameter files, plan 07-09 extends the stage (final intervals, controls, claim rule, check rows, the smooth shapes beside the
step curve, numbers and figure), and plan 07-13 adds the note, which is a mode that reads committed tables only: a plain run writes
no note.

Run:   python rq2_growth/aging.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--seeds 20] [--max-workers 1] [--provisional]
       python rq2_growth/aging.py --note
       --note (last, after aging_month_bias, aging_recovery, aging_spread, aging_rule, aging_beta, aging_groups and aging_checks if it
       was run) renders results/rq2/aging.md from the committed tables of those stages (rq2lib.aging_note; among them
       numbers_aging_month_bias.csv, the size of the month-factor bias on the real curve), computes nothing, takes no other argument and
       exits 1 naming the first missing or provisional input; with results/rq2/aging_checks.csv present the claim is stated on five
       controls.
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
       the headline row (dated parents) of each fit and to the all_parents row, the population of the control networks (which keep
       every node, so the dated-parent headline and the controls differ by the delayed parents); the claim cell of the other check
       rows is empty and claim_changed_bins lists the bins whose verdict differs between the two. A claim says the rate per model
       falls with age faster than in any of these networks without aging; it does not say why.
       Check rows (point and 200 replicates, both fits): all_parents (the delayed parents kept, entering at their first child's
       second), k_ge_1 (parents that already have a child: the cells with k = 0 leave hits and exposure) and first_bin_reference
       (the curve relative to the 0-1 day bin; the same fit, rescaled). Separability share of the 12-bin model of the headline
       row (the step curve is one average over degrees; rq2_growth/kernel_age.py separability_of). The share of all hits that
       belongs to dated parents.
       Smooth shapes beside the step curve (D-02, description only: Phase 8 reads the step curve whichever shape is closest):
       exponential (tau), power law (nu) and lognormal on the same pieces, dated-parent mask and truncation, by
       rq2lib.ageparam.profile (estimator ageparam-1, the function tested on planted networks in plan 07-04), with the deviance
       against the step model. The recovery of the youngest step bins failed in the first recovery run; the step-curve recovery was
       redone against the value the estimator returns without noise, at a smaller simulator step, and aging_recovery.md has its outcome.
       A claim is made only for bins older than the reference bin.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_params_{version}.csv for each version run (2 fits x 12 bins, through
       rq2lib.aging_params), aging_curve.csv (version, row, fit, bin, age_bin, value, lo, hi, the 2.5 and 97.5 percentiles of each
       control per bin, claim: "True", "False" or empty; rows headline, all_parents, k_ge_1, first_bin_reference), aging_controls.csv
       (version, control, seed, fit, a, beta, k_trunc, n_hits, converged, fit_note, bin, age_bin, value, hits), aging_parametric.csv
       (version, kind, estimator, parameters, param_1, param_2, a, beta, loglik, deviance_vs_step, ...), numbers_aging.csv and
       aging_curve.png (two rows of panels, joint and beta = 1, one column per version: age on a log axis, the headline and the
       all_parents row, the control ranges as shaded bands, the claimed bins marked). Written only through load.save_table and
       load.save_fig with 8 significant digits; no file holds a date or time of the run, so a rerun gives the same bytes,
       whatever --max-workers is. The rows of a run with fewer than 1000 replicates are marked provisional; the point values do
       not depend on the replicate count (point_id stamps them). No note is written (plan 07-13).
Coverage: three versions x pooled four families x two fits x 12 bins x four rows; four controls x 20 seeds x three versions x two fits;
       three smooth shapes x three versions. Every parameter row states n_hits and hit_share (the hits of the fit over the edges of
       the dated parents' pool). A headline fit without an estimate (no hit in the reference bin) stops the run; a check row or a
       control without one is written with empty values.
Runtime and memory: one task per (version, fit, chunk of 250 replicates), (version, check row), (version, smooth shape) and
       (version, control, chunk of 5 seeds), each in its own worker process (max_tasks_per_child=1), about 1.5 to 2 GB each; a
       replicate costs about 0.15 s per fit, a control network about 10 s, so --max-workers 8 takes a few tens of minutes.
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
from kernel_age import separability_of  # noqa: E402  (the stage that measured the separability of the 5-bin model; used as is)
from rq2lib import age_claim, agefit, ageparam, aging_note, aging_params, bootstrap, control_nets, events, exposure, heldout, params, stagekit  # noqa: E402
from rq2lib.aging_note import FAMILIES_OPEN, FIVE_CONTROLS, FOUR_CONTROLS, NoteInputError  # noqa: E402, F401  (the fixed sentences of the note)
from rq2lib.note import write_note  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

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
CHECK_ROWS = ("all_parents", "k_ge_1", "first_bin_reference")  # the labelled check rows beside the headline (point and CHECK_REPS replicates)
ROW_ORDER = ("headline",) + CHECK_ROWS  # the rows of aging_curve.csv, in file order
CLAIM_ROWS = ("headline", "all_parents")  # the rows the claim rule is applied to: the dated parents and the controls' own population
CHECK_REPS = 200  # replicates of a check row and of the separability share
KINDS = ageparam.KINDS  # exp, power, lognormal
PARAM_COLUMNS = ("version", "kind", "estimator", "parameters", "param_1", "param_2", "a", "beta", "loglik", "deviance_vs_step",
                 "converged", "at_bound", "fit_note", "k_trunc", "n_hits")
PARAM_NAMES = {"exp": "tau_days", "power": "nu", "lognormal": "mu;sigma"}  # what param_1 and param_2 hold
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
    extras = None
    if spec["extras"]:  # once per version: the coverage and the separability of the 12-bin model of the headline row
        hit = np.asarray(rep["hit"], bool)
        dated = ~np.asarray(rep["delayed"], bool)[np.asarray(net.parent)[hit]]
        extras = {"dated_hit_share": float(dated.mean()) if hit.any() else NAN, "n_hits_all": int(hit.sum()),
                  "separability": separability_of(ctx, rd, spec["sep_reps"])}
    print(f"note: {version} {name} replicates {spec['start_rep']} to {spec['start_rep'] + spec['n'] - 1}: a = {point['a']:.4g}, "
          f"beta = {point['beta']:.4g}, {rd['n_hits']:,} hits ({rd['hit_share']:.2%} of the pool's edges), k_trunc {rd['k_trunc']}"
          f"{'' if point['converged'] else ', DID NOT CONVERGE'}", flush=True)
    return {"point": point, "rd": brief(rd), "boot": boot, "extras": extras}


def check_task(spec):
    """One (version, check row): both fits of the row with the point and CHECK_REPS replicates. Key: fits {fit: {point, limits, rd}}.

    all_parents keeps the delayed parents (delayed entry); k_ge_1 drops the cells of degree 0 (hits and exposure); first_bin_reference
    refits the headline row with the 0-1 day bin as reference. A fit without an estimate has an empty point (NaN values).
    """
    version, row, reps = spec["version"], spec["row"], spec["reps"]
    net, rep, ctx, ages = real_context(version, spec["start"], spec["end"])
    dated = stagekit.all_true_to_none(agefit.dated_mask(rep))
    ref = 0 if row == "first_bin_reference" else agefit.REF_BIN
    rd = agefit.age_row(ctx, ages, node_mask=None if row == "all_parents" else dated, k_min=1 if row == "k_ge_1" else 0)
    n_bins = ages["n_bins"]
    table = None if rd["fit_note"] else agefit.prepare(rd, n_bins)
    out = {}
    for fit_name, beta in FIT_BETA:
        point = agefit.fit(table, beta=beta, ref_bin=ref) if table is not None else None
        has = point is not None and not point["fit_note"]
        limits = agefit.summarise(point, agefit.replicates(ctx, rd, n_bins, point, reps, beta=beta, ref_bin=ref)) if has and reps else None
        out[fit_name] = {"point": point if has else None, "limits": limits, "rd": brief(rd),
                         "fit_note": rd["fit_note"] if point is None else point["fit_note"]}
        if has:
            print(f"note: {version} {row} {fit_name}: a = {point['a']:.4g}, beta = {point['beta']:.4g}, {rd['n_hits']:,} hits, "
                  f"k_trunc {rd['k_trunc']}{'' if point['converged'] else ', DID NOT CONVERGE'}", flush=True)
        else:
            print(f"warning: {version} {row} {fit_name}: no estimate ({out[fit_name]['fit_note']})", flush=True)
    return {"fits": out}


def param_task(spec):
    """One (version, smooth shape): ageparam.profile on the pieces of the headline row, with the deviance against the step model."""
    version, kind = spec["version"], spec["shape"]
    net, rep, ctx, ages = real_context(version, spec["start"], spec["end"])
    node_mask = stagekit.all_true_to_none(agefit.dated_mask(rep))
    rd = agefit.age_row(ctx, ages, node_mask=node_mask)
    out = ageparam.profile(ctx, ages, kind, node_mask=node_mask, k_max=rd["k_trunc"], with_deviance=True)
    print(f"note: {version} {kind}: parameters {out['params']}, a = {out['a']:.4g}, beta = {out['beta']:.4g}, deviance against the "
          f"step model {out['deviance_step']:.5g}{', ON A BOUND' if out['at_bound'] else ''}{', ' + out['fit_note'] if out['fit_note'] else ''}", flush=True)
    return {"profile": out, "k_trunc": rd["k_trunc"], "n_hits": int(rd["n_hits"])}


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
    out = {"final": final_task, "check": check_task, "param": param_task, "control": control_task}[spec["kind"]](spec)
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


def param_frame(rows):
    """aging_parametric.csv as a typed frame in PARAM_COLUMNS order."""
    frame = pd.DataFrame(rows, columns=list(PARAM_COLUMNS))
    for column in ("version", "kind", "estimator", "parameters", "fit_note"):
        frame[column] = frame[column].astype(str)
    for column in ("k_trunc", "n_hits"):
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in ("converged", "at_bound"):
        frame[column] = frame[column].astype(bool)
    for column in ("param_1", "param_2", "a", "beta", "loglik", "deviance_vs_step"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


def param_row(version, kind, done):
    """The aging_parametric.csv row of one (version, smooth shape) from a param task's result."""
    out = done["profile"]
    values = list(out["params"]) + [NAN, NAN]
    return {"version": version, "kind": kind, "estimator": ageparam.ESTIMATOR, "parameters": PARAM_NAMES[kind], "param_1": values[0],
            "param_2": values[1] if kind == "lognormal" else NAN, "a": out["a"], "beta": out["beta"], "loglik": out["loglik"],
            "deviance_vs_step": out["deviance_step"], "converged": bool(out["converged"]), "at_bound": bool(out["at_bound"]),
            "fit_note": out["fit_note"], "k_trunc": done["k_trunc"], "n_hits": done["n_hits"]}


def fit_numbers(version, fit, row, point, limits, rd, flags=None):
    """The numbers of one (version, fit, row): (version, family = fit, series = row, name, value) tuples.

    point is None for a check row without an estimate (the numbers are then empty). flags (age_claim verdicts) adds the claimed bins and
    the claimed span in words. Every value of a bin comes with its 95% limits.
    """
    has = point is not None
    fixed = fit == "beta1"
    out = []

    def add(name, value):
        out.append((version, fit, row, name, value))

    values = np.asarray(point["values"], np.float64) if has else np.full(N_BINS, NAN)
    lo = limits["values_lo"] if limits else np.full(N_BINS, NAN)
    hi = limits["values_hi"] if limits else np.full(N_BINS, NAN)
    add("a", point["a"] if has else NAN)
    add("a_lo", limits["a_lo"] if limits else NAN)
    add("a_hi", limits["a_hi"] if limits else NAN)
    add("beta", point["beta"] if has else NAN)
    add("beta_lo", NAN if fixed or not limits else limits["beta_lo"])
    add("beta_hi", NAN if fixed or not limits else limits["beta_hi"])
    add("hit_share", rd["hit_share"])
    add("n_hits", int(rd["n_hits"]))
    add("k_trunc", NAN if rd["k_trunc"] is None else int(rd["k_trunc"]))
    add("n_boot", limits["n_boot"] if limits else 0)
    add("n_boot_failed", limits["n_boot_failed"] if limits else 0)
    add("converged", bool(has and point["converged"]))
    for b in range(N_BINS):
        add(f"bin{b}_value", values[b])
        add(f"bin{b}_lo", lo[b])
        add(f"bin{b}_hi", hi[b])
    if flags is not None:
        add("claimed_bins", age_claim.claimed_bins(flags))
        add("claimed_span", age_claim.claimed_span(flags, EDGES_LO_DAYS))
    return out


def separability_numbers(version, sep):
    """The separability numbers of the 12-bin model of one version (names as in numbers_kernel_age.csv): (version, "pooled", "", name, value)."""
    names = (("separability_share", "share"), ("separability_share_lo", "share_lo"), ("separability_share_hi", "share_hi"),
             ("separability_share_outside_ci", "share_outside_ci"), ("separability_d_null", "d_null"),
             ("separability_d_degree", "d_degree"), ("separability_d_rank1", "d_rank1"), ("separability_d_sat", "d_sat"),
             ("separability_interaction_df", "df"))
    return [(version, "pooled", "", name, sep[key]) for name, key in names]


def parametric_numbers(version, kind, row):
    """The numbers of one smooth shape: (version, family = kind, series = "", name, value)."""
    out = [(version, kind, "", name, row[name]) for name in ("param_1", "param_2", "a", "beta", "loglik", "deviance_vs_step", "converged",
                                                              "at_bound", "k_trunc", "n_hits")]
    return out + [(version, kind, "", "estimator", row["estimator"]), (version, kind, "", "parameters", row["parameters"])]


def control_numbers(version, name, fit, runs):
    """The numbers of one control and fit over its seeds: seeds, converged fits and the median k_trunc."""
    trunc = [run["fits"][fit]["k_trunc"] for run in runs if run["fits"][fit]["k_trunc"] is not None]
    return [(version, name, fit, "n_seeds", len(runs)), (version, name, fit, "n_converged", sum(r["fits"][fit]["converged"] for r in runs)),
            (version, name, fit, "k_trunc_median", float(np.median(trunc)) if trunc else NAN)]


# ---------------------------------------------------------------- the figure
CONTROL_COLORS = {"M0": "#E69F00", "M1": "#56B4E9", "M2_measured": "#009E73", "gamma": "#CC79A7"}  # Okabe-Ito, colour-blind safe
CONTROL_LINES = {"M0": ":", "M1": "--", "M2_measured": "-.", "gamma": (0, (3, 1, 1, 1))}
FIT_TITLES = {"joint": "joint fit (beta free)", "beta1": "beta = 1"}
PLOT_EDGES = (0.5,) + tuple(float(e) for e in agefit.AGE_EDGES_DAYS_FINE) + (1460.0,)  # bin edges as drawn: the first bin from half a day, the last to four years
FIGURE_CAPTION = (
    "Attachment against a model's age since its pool entry, relative to its rate in the 30-60 day reference bin (light grey column; "
    "the curve is a step function averaged over degrees), four families pooled. Top row: kernel and curve fitted together; bottom row: beta fixed at 1. "
    "Black: the dated parents (headline) with the 95% band of 1,000 two-way bootstrap replicates; orange dashed: all parents, "
    "delayed entry. Coloured bands: the central 95% of 20 seeds of four networks grown without aging (M0 uniform, M1 popularity "
    "only, M2_measured popularity plus fitness, gamma fitness only). Bars at the bottom: age bins where the real value lies below "
    "the 2.5 percentile of every control (aging claimed), black for the headline and orange for all parents; no bar means no claim. "
    "Bins younger than the reference bin are shown, never claimed (the first days hold the uploader's own launch children). The age "
    "axis starts at half a day and the last bin is drawn to four years.")


def curve_figure(curve, versions, seeds):
    """Two rows (joint, beta = 1) by one column per version: the headline and all_parents curves, the control bands and the claimed bins."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(len(FITS), len(versions), sharex=True, sharey="row", figsize=(4.6 * len(versions) + 0.8, 3.7 * len(FITS) + 1.9),
                             squeeze=False)
    edges = np.array(PLOT_EDGES)
    shown_of_row = {}  # the plotted values of each row of panels, which set the shared y range
    for r, fit in enumerate(FITS):
        for c, version in enumerate(versions):
            ax = axes[r][c]
            shown = shown_of_row.setdefault(r, [])
            part = curve[(curve["version"] == version) & (curve["fit"] == fit)]

            def rows_of(row):
                return part[part["row"] == row].sort_values("bin")

            head, allp = rows_of("headline"), rows_of("all_parents")
            ax.axvspan(edges[agefit.REF_BIN], edges[agefit.REF_BIN + 1], color="0.92", zorder=0)
            ax.axhline(1.0, color="0.6", linewidth=0.6, zorder=1)
            for name in control_nets.CONTROLS if seeds else ():
                lo, hi = head[f"{name}_lo"].to_numpy(float), head[f"{name}_hi"].to_numpy(float)
                if np.isfinite(lo).all() and np.isfinite(hi).all():
                    ax.stairs(hi, edges, baseline=lo, fill=True, color=CONTROL_COLORS[name], alpha=0.22, linewidth=0, zorder=2)
                    for edge in (lo, hi):
                        ax.stairs(edge, edges, baseline=None, color=CONTROL_COLORS[name], linestyle=CONTROL_LINES[name], linewidth=0.8, zorder=3)
                    shown.extend(lo.tolist() + hi.tolist())
            lo, hi, val = head["lo"].to_numpy(float), head["hi"].to_numpy(float), head["value"].to_numpy(float)
            if np.isfinite(lo).all():
                ax.stairs(hi, edges, baseline=lo, fill=True, color="0.35", alpha=0.35, linewidth=0, zorder=4)
                shown.extend(lo.tolist() + hi.tolist())
            ax.stairs(allp["value"].to_numpy(float), edges, baseline=None, color="#D55E00", linestyle="--", linewidth=1.3, zorder=5)
            ax.stairs(val, edges, baseline=None, color="black", linewidth=1.7, zorder=6)
            shown.extend(val.tolist() + allp["value"].to_numpy(float).tolist())
            for row, (y0, y1), colour in (("headline", (0.0, 0.035), "black"), ("all_parents", (0.04, 0.075), "#D55E00")):
                for _, one in rows_of(row).iterrows():
                    if one["claim"] == "True":
                        b = int(one["bin"])
                        ax.axvspan(edges[b], edges[b + 1], ymin=y0, ymax=y1, color=colour, linewidth=0, zorder=7)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1, 10, 100, 1000])
            ax.set_xticklabels(["1", "10", "100", "1,000"])
            ax.xaxis.set_minor_locator(NullLocator())
            if r == 0:
                ax.set_title(version)
            if c == 0:
                ax.set_ylabel(f"relative rate per model\n({FIT_TITLES[fit]})")
            if r == len(FITS) - 1:
                ax.set_xlabel("age since pool entry (days)")
    for r, values in shown_of_row.items():
        positive = np.array([v for v in values if np.isfinite(v) and v > 0])
        if len(positive):  # room under the lowest curve for the claim bars (the lowest 8% of the axes)
            axes[r][0].set_ylim(bottom=float(positive.min()) / 2.2, top=float(positive.max()) * 1.3)
    handles = [Line2D([0], [0], color="black", linewidth=1.7, label="dated parents (headline)"),
               Patch(color="0.35", alpha=0.35, label="95% bootstrap band"),
               Line2D([0], [0], color="#D55E00", linestyle="--", linewidth=1.3, label="all parents")]
    if seeds:
        handles += [Patch(color=CONTROL_COLORS[n], alpha=0.35, label=f"{n} (no aging)") for n in control_nets.CONTROLS]
    handles += [Patch(color="black", label="aging claimed, headline"), Patch(color="#D55E00", label="aging claimed, all parents"),
                Patch(color="0.92", label="reference bin (30-60 days)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.15, 1, 0.99))
    return fig


# ---------------------------------------------------------------- the note
def note_main():
    """Render aging.md from the committed tables of results/rq2/ (nothing is computed); 0 done, 1 a missing or provisional input."""
    try:
        text, _ = aging_note.render(load.results_dir(RQ), heldout.HELD_OUT_DECLARATION)
    except aging_note.NoteInputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {write_note(text, load.results_dir(RQ) / 'aging.md')}")
    return 0


# ---------------------------------------------------------------- main
def main():
    if "--note" in sys.argv[1:]:
        if len(sys.argv) != 2:
            print("error: --note takes no other argument (it reads the committed tables and computes nothing)", file=sys.stderr)
            return 2
        return note_main()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"bootstrap replicates per fit (default {DEFAULT_REPS}; fewer need --provisional)")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                    help=f"seeds of every control network (default {DEFAULT_SEEDS}; fewer need --provisional; 0 runs no control)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions, fewer replicates or fewer seeds than the default")
    ap.add_argument("--note", action="store_true", help="render results/rq2/aging.md from the committed tables and exit (no other argument)")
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

    # (b) the tasks: smooth shapes first (the slowest), then the final fits in chunks of replicates, the check rows and the control
    # networks; collected by key and assembled in order, so the output does not depend on --max-workers
    chunks = [(s, min(REPS_PER_TASK, args.reps - s)) for s in range(0, args.reps, REPS_PER_TASK)] or [(0, 0)]
    check_reps = min(args.reps, CHECK_REPS)
    seeds = list(control_nets.CONTROL_SEEDS[:args.seeds])
    seed_chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("param", v, kind) for v in versions for kind in KINDS]
    keys += [("final", v, fit, j) for v in versions for fit in FITS for j in range(len(chunks))]
    keys += [("check", v, row) for v in versions for row in CHECK_ROWS]
    keys += [("control", v, name, j) for v in versions for name in control_nets.CONTROLS for j in range(len(seed_chunks))]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "start": start, "end": end}
            if key[0] == "final":
                spec.update(fit=key[2], start_rep=chunks[key[3]][0], n=chunks[key[3]][1], extras=key[2] == "joint" and key[3] == 0,
                            sep_reps=check_reps)
            elif key[0] == "check":
                spec.update(row=key[2], reps=check_reps)
            elif key[0] == "param":
                spec.update(shape=key[2])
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

    # (c) the parameter files and the tables in a fixed order
    try:
        curve, controls_out, parametric, parameter_frames = [], [], [], {}
        numbers = [("", "", "", name, value) for name, value in (
            ("n_reps", args.reps), ("n_check_reps", check_reps), ("n_seeds", args.seeds), ("seed_first", control_nets.CONTROL_SEEDS[0]),
            ("seed_last", control_nets.CONTROL_SEEDS[max(args.seeds, 1) - 1]), ("claim_low_percentile", age_claim.LOW),
            ("ref_bin", agefit.REF_BIN), ("n_bins", N_BINS), ("provisional", bool(args.provisional)),
            ("estimator_step", agefit.ESTIMATOR), ("estimator_shape", ageparam.ESTIMATOR))]
        for version in versions:
            runs = {name: [run for j in range(len(seed_chunks)) for run in results[("control", version, name, j)]["runs"]]
                    for name in control_nets.CONTROLS} if seed_chunks else {}
            for name in control_nets.CONTROLS if seed_chunks else ():
                for run in runs[name]:
                    controls_out += control_rows(version, name, run)
            rows, block, verdicts = [], {}, {}
            for fit, beta in FIT_BETA:
                done = [results[("final", version, fit, j)] for j in range(len(chunks))]
                point, rd = done[0]["point"], done[0]["rd"]
                limits = agefit.summarise(point, merge_boot(done)) if args.reps else None
                rows += fit_rows_of(version, fit, point, limits, rd, stamps)
                matrices = control_matrix(runs, fit) if runs else {}
                bounds = {"headline": (point, limits, rd, agefit.REF_BIN)}
                for row in CHECK_ROWS:
                    one = results[("check", version, row)]["fits"][fit]
                    bounds[row] = (one["point"], one["limits"], one["rd"], 0 if row == "first_bin_reference" else agefit.REF_BIN)
                for row in ROW_ORDER:
                    r_point, r_limits, r_rd, ref = bounds[row]
                    values = r_point["values"] if r_point is not None else np.full(N_BINS, NAN)
                    lo = r_limits["values_lo"] if r_limits else np.full(N_BINS, NAN)
                    hi = r_limits["values_hi"] if r_limits else np.full(N_BINS, NAN)
                    block[(row, fit)], flags = curve_rows(version, row, fit, values, lo, hi, matrices if row in CLAIM_ROWS else {}, ref)
                    verdicts[(row, fit)] = flags
                    numbers += fit_numbers(version, fit, row, r_point, r_limits, r_rd, flags if row in CLAIM_ROWS else None)
                changed = age_claim.changed_bins(verdicts[("headline", fit)], verdicts[("all_parents", fit)])
                numbers.append((version, fit, "headline", "claim_changed_bins", ";".join(str(b) for b in changed)))
                print(f"note: {version} {fit}: a = {point['a']:.4g}, beta = {point['beta']:.4g}"
                      f"{f' [{limits['beta_lo']:.4g}, {limits['beta_hi']:.4g}]' if limits and beta is None else ''}, "
                      f"{rd['n_hits']:,} hits, k_trunc {rd['k_trunc']}; aging claimed {age_claim.claimed_span(verdicts[('headline', fit)], EDGES_LO_DAYS)} "
                      f"(bins {age_claim.claimed_bins(verdicts[('headline', fit)])}); with all parents "
                      f"{age_claim.claimed_span(verdicts[('all_parents', fit)], EDGES_LO_DAYS)}, verdict differs in bins "
                      f"{';'.join(str(b) for b in changed) or 'none'}", flush=True)
                if not point["converged"]:
                    print(f"warning: {version} {fit}: the fit did not converge", flush=True)
                for name in control_nets.CONTROLS if runs else ():
                    numbers += control_numbers(version, name, fit, runs[name])
            for row in ROW_ORDER:
                for fit in FITS:
                    curve += block[(row, fit)]
            first = results[("final", version, "joint", 0)]["extras"]
            numbers += [(version, "pooled", "", "dated_hit_share", first["dated_hit_share"]),
                        (version, "pooled", "", "n_hits_all", first["n_hits_all"])] + separability_numbers(version, first["separability"])
            for kind in KINDS:
                row = param_row(version, kind, results[("param", version, kind)])
                parametric.append(row)
                numbers += parametric_numbers(version, kind, row)
            parameter_frames[version] = aging_params.aging_params_frame(rows)
        # every check, every frame and the figure are built before the first write, so a failure here leaves results/rq2 as it was
        curve_frame = typed_curve(curve)
        controls_frame = typed_controls(controls_out)
        parametric_frame = param_frame(parametric)
        numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
        bad = [n for n in numbers_df["name"].unique() if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"numbers named {bad} would be held-out statistics (D-15)")
        for version in versions:
            aging_params.check_aging_params_frame(parameter_frames[version], version)
        figure = curve_figure(curve_frame, versions, args.seeds)
        for version in versions:
            print(f"wrote {aging_params.write_aging_params(parameter_frames[version], version)}")
        print(f"wrote {load.save_table(curve_frame, 'aging_curve', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(controls_frame, 'aging_controls', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(parametric_frame, 'aging_parametric', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers_df, 'numbers_aging', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_fig(figure, 'aging_curve', RQ)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
