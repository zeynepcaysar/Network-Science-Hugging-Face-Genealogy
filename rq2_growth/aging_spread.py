"""RQ2 second fitness reading: the fitness spread phi and the held-out gain recomputed with the measured aging curve in the kernel, set
against networks that have popularity and aging but no fitness (AGE-01; D-05). Secondary: it has no rule, no threshold and no label.

Run:   python rq2_growth/aging_spread.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--shuffles 200] [--gain-reps 1000]
                                         [--max-workers 8] [--provisional]
       A --versions subset or fewer than 20 seeds, 200 shuffles or 1,000 gain replicates need --provisional: the run then marks every
       row provisional; without it the run exits 2 and writes nothing. --seeds 0 reads the real network only.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement; results/rq2/aging_params_{version}.csv of
       plan 07-01 (stage rq2_growth/aging.py: the kernel point and the 12-step curve of the joint and beta = 1 fits, through
       rq2lib.aging_params); results/rq2/params_{version}.csv (the plain context's window); the pooled row of the committed
       fitness_{version}.csv, which is quoted and never recomputed. No Phase 6 file is changed and the pre-registered rule is not
       evaluated: this reading is not part of it, so no preflight is run. results/rq2/numbers_aging.csv (the degree cut of the aging curve)
       and results/rq2/numbers_aging_recovery.csv (the default step of the simulator and the shift of the youngest age bins that the
       recovery check measures there) are read for the two caveat sentences of the note only (rq2lib.aging_caveats): a table does not
       depend on them, and a missing file or name, a provisional recovery numbers file or one without stage_passes stops the run with exit 1
       before any task.
Steps: per version one pooled four-family net with all parents (delayed entry, as the Phase 6 reading), its age pieces at the 11
       edges of rq2lib.agefit.AGE_EDGES_DAYS_FINE, and for each of the two kernel rows (joint, beta = 1) the aged reading of
       rq2lib.aging_fitness: phi and the held-out gain per hit of eta fitted before fitness_rule.CUTOFF, with the kernel point of the
       whole window read from the committed aging parameter file and the point of the months before the cutoff refitted by
       rq2lib.agefit on those months. The matched bases read the pooled aged reading inside their unit (phi refitted on the base
       nodes, the gain scored with node_weight, the same shuffles); simulated networks carry no matched bases, so their null cells
       are empty and shown as n/a. Null networks: for each version and kernel row, 20 networks (seeds 501 to 520, rq2lib.aging_sim)
       grown on the version's arrival schedule with the aging of that row and no fitness, each read by the same chain with its OWN
       aging fit of the same row type (so the null carries the estimation noise of the curve). The reading is then set against the
       largest null value of phi and of the gain (and the rank p of phi, whose smallest value with 20 networks is 1/21).
Output (results/rq2/, HFG_RESULTS replaces results/): aging_fitness.csv (the typed spread file of rq2lib.aging_fitness, one row per
       version, kernel row and group; Phase 8 and plans 07-07 and 07-08 read it), aging_spread_null.csv (one row per null network),
       numbers_aging_spread.csv and aging_spread.md (the generated note). Written only through load.save_table and note.write_note
       with 8 significant digits; no file holds a date or time of the run, and results are collected by key and assembled in order,
       so a rerun gives the same bytes whatever --max-workers is. A failed task or input stops the run before anything is written.
Coverage: three versions x two kernel rows x (the pooled reading and the four matched bases), and 20 null networks per version and
       kernel row (the bases have none).
Runtime and memory: one task per version for the real readings (a few minutes: 200 shuffles and 1,000 replicates for five readings
       of two rows) and one per (version, kernel row, 5 seeds) for the null networks (about a minute per network, about 1.5 GB per
       worker); --max-workers 8 for the real data.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad argument.

Families (--families, plan 07-14; may be dropped without changing a required result)
Run:   python rq2_growth/aging_spread.py --families [--versions ...] [--shuffles 200] [--gain-reps 1000] [--max-workers 3] [--provisional]
Input: results/rq2/aging_groups.csv (the grid of each family and version, "12 bins", "5 bins" or "none", chosen by the aging rows of the
       families and read here, never chosen again; a missing, provisional or incomplete file stops the run with exit 1 and names its plan,
       07-13 Task 2), the committed aging_fitness.csv (the pooled rows, quoted) and the family rows of fitness_{version}.csv (phi_plain and
       gain_plain). Steps: per version, family and kernel row (joint, beta = 1) the family's own aging fit on its grid (rq2lib.agefit on its
       dated parents; the months before the cutoff refitted on the same grid), then rq2lib.aging_fitness.second_reading with the family's
       nodes of the Phase 6 reading (a model of two families in its first family) as the mask, so the value stands beside the plain value of
       the same family. A family on grid "none", a fit with a fit_note, without convergence or with a joint beta on a bound of the kernel
       fit gives its counts and no value. FAMILY_MIN_SELECTED (parents with at least 10 hits, for phi) and FAMILY_MIN_POST_HITS (hits after
       the cutoff, for the gain) were set and tested before any family reading was computed. A family is described and not tested: no network
       without fitness is grown per family, so the null columns are empty (n/a in the note).
Output: aging_spread_families.csv (the columns of aging_fitness.csv, group = the family, plus grid, n_post_hits and fit_note; every row
       secondary and without a label), numbers_aging_spread_families.csv and aging_spread_families.md. read_spread and Phase 8 read none of
       them, and the four files of the plain run are not touched. One task per version.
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
from rq2lib import (agefit, agekernel, aging_caveats, aging_fitness, aging_params, aging_sim, bootstrap, events, exposure, fitness,  # noqa: E402
                    fitness_params, fitness_real, groups, heldout, holdout, kernel, note, params, stagekit)
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import all_true_to_none, peak_memory_mb  # noqa: E402

STAGE = "aging_spread"
RQ = "rq2"
N_SEEDS = len(aging_sim.NULL_SEEDS)  # 20 null networks per version and kernel row
SEEDS_PER_TASK = 5       # null networks of one (version, row) that one worker process grows one after the other
AGE_NET_KEY = "pooled4"  # the key of the age context: the weights of the Phase 5 aging stage
SHUFFLE_STREAM = "aging_spread_shuffle"
KERNEL_FITS = aging_fitness.KERNEL_FITS
GROUPS = aging_fitness.GROUPS
OUTPUTS = ("aging_fitness.csv", "aging_spread_null.csv", "numbers_aging_spread.csv", "aging_spread.md")
NULL_COLUMNS = ("version", "kernel_fit", "seed", "fit_note", "fit_converged", "a", "beta", "pre_a", "pre_beta", "phi", "phi_converged",
                "lognormal_sigma", "n_pool", "n_hits", "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "provisional")
NULL_TEXT = ("version", "kernel_fit", "fit_note")
NULL_BOOLS = ("fit_converged", "phi_converged", "provisional")
NULL_INTS = ("seed", "n_pool", "n_hits", "n_selected")
SECONDARY_SENTENCE = "This is a secondary reading: it is not part of the decision rule and carries no label."  # D-05, quoted by the note
ABOVE_SENTENCE = ("{version}, {fit} row: phi ({phi}) and the hold-out gain ({gain}) of the aged reading both lie above the largest value "
                  "of the {n} networks with popularity and aging but no fitness ({null_phi} and {null_gain}). What is left is consistent "
                  "with a node effect that popularity and aging do not produce.")
NOT_ABOVE_SENTENCE = ("{version}, {fit} row: phi ({phi}) or the hold-out gain ({gain}) of the aged reading does not lie above the largest "
                      "value of the {n} networks with popularity and aging but no fitness ({null_phi} and {null_gain}). On this row "
                      "popularity and aging can produce the reading without fitness.")
NO_NULL_SENTENCE = "{version}, {fit} row: no network without fitness was grown in this run, so the reading is not set against a null."
NOT_PLANTABLE_SENTENCE = ("On {version} the spread of the beta = 1 row is below {minimum} or its phi fit did not converge, so Phase 8's M3 "
                          "(popularity, fitness and aging) cannot be grown from the measured spread on that version.")
CUT_SUBJECT = "the aged readings and the networks without fitness of this note"   # what the degree-cut sentence says the curve is behind
STEP_SUBJECT = "the null comparison of this note"                                # what the step-lag sentence says networks were grown for
COHORT_CAVEAT = ("The cohorts that normalise each node's expected hits (family x entry-month) already remove the part of an age effect "
                 "that a family and an entry month share. A phi that hardly moves between the plain and the aged reading is therefore "
                 "not evidence that aging is weak.")


# ---------------------------------------------------------------- one network
def read_network(sim, version, fit, seed):
    """The row of one simulated network: its own aging fit of the row type, then the aged reading of the pooled net (no shuffles, no interval).

    The network has no delayed parent, so every parent is dated. A network whose own whole-window fit has no estimate gets a row
    with the reason in fit_note and no number; one whose pre-cutoff fit has none keeps phi and has no gain.
    """
    nan = float("nan")
    key = f"{STAGE}:{fit}:{seed}"
    start, stop = events.family_window(sim)
    months, bounds = exposure.month_bounds(start, stop)
    rep = events.replay(sim, start, stop)
    ctx = bootstrap.net_context(sim, rep, bounds, months, version, key)
    ctx_age, ages = agefit.age_context(sim, rep, bounds, months, version, key)
    codes, _ = fitness.family_codes(sim)
    dated = all_true_to_none(agefit.dated_mask(rep))
    own = aging_fitness.fit_point(ctx_age, ages, fit, dated)
    row = {"version": version, "kernel_fit": fit, "seed": int(seed), "fit_note": own["fit_note"], "fit_converged": bool(own["converged"]),
           "a": own["a"], "beta": own["beta"], "pre_a": nan, "pre_beta": nan, "phi": nan, "phi_converged": False, "lognormal_sigma": nan,
           "n_pool": 0, "n_hits": 0, "n_selected": 0, "hit_coverage": nan, "sd_log_eta_selected": nan, "gain": nan}
    if own["fit_note"]:
        return row
    pre, _ = holdout.cutoff_masks(ctx)
    own_pre = aging_fitness.fit_point(ctx_age, ages, fit, dated, pre)
    row.update(pre_a=own_pre["a"], pre_beta=own_pre["beta"])
    if own_pre["fit_note"]:
        row["fit_note"] = "pre-cutoff: " + own_pre["fit_note"]
    got = aging_fitness.second_reading({"ctx": ctx, "cohort_family": codes}, ages, own, own_pre)
    row.update({key_: got[key_] for key_ in ("phi", "phi_converged", "lognormal_sigma", "n_pool", "n_hits", "n_selected", "hit_coverage", "gain")})
    row["sd_log_eta_selected"] = got["sd_log_eta"]
    return row


# ---------------------------------------------------------------- tasks (one worker process each)
def real_task(spec):
    """The spread rows of one version: both kernel rows, the pooled reading and the four matched bases."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    inp = fitness_real.real_inputs(version, start, end)
    net, ctx = inp["net"], inp["ctx"]
    rep = events.replay(net, start, end, node_sec=inp["created_sec"])
    ctx_age, ages = agefit.age_context(net, rep, inp["bounds"], inp["months"], version, AGE_NET_KEY)
    dated = all_true_to_none(agefit.dated_mask(rep))
    pre, _ = holdout.cutoff_masks(ctx)
    masks = groups.base_masks(net)
    frame = aging_params.read_aging_params(version)
    rows = []
    for fit in KERNEL_FITS:
        fit_rows = aging_params.fit_rows(frame, fit)
        point = {**aging_params.kernel_point(fit_rows), "values": np.asarray(aging_params.aging_spec(fit_rows)[2], np.float64)}
        pre_point = aging_fitness.fit_point(ctx_age, ages, fit, dated, pre)
        chain = aging_fitness.read_chain(inp, ages, point, pre_point)
        labels = (SHUFFLE_STREAM, version, fit)
        for group in GROUPS:
            mask = None if group == "pooled" else masks[group.split(":", 1)[1]]
            got = aging_fitness.summarise(chain, mask, spec["shuffles"], spec["gain_reps"], labels)
            rows.append({"version": version, "group": group, "kernel_fit": fit, "a": point["a"], "beta": point["beta"], "phi": got["phi"],
                         "phi_converged": got["phi_converged"], "n_pool": got["n_pool"], "n_hits": got["n_hits"],
                         "n_selected": got["n_selected"], "hit_coverage": got["hit_coverage"], "sd_log_eta_selected": got["sd_log_eta"],
                         "gain": got["gain"], "gain_lo": got["gain_lo"], "gain_hi": got["gain_hi"],
                         "gain_shuffle_p95": got["gain_shuffle_p95"], "reading": aging_fitness.READING,
                         "cutoff": aging_fitness.CUTOFF, "aging_point_id": aging_params.point_id(fit_rows)})
        print(f"note: {version} {fit}: pooled phi = {rows[-len(GROUPS)]['phi']:.4g}, gain = {rows[-len(GROUPS)]['gain']:.4g}", flush=True)
    return {"rows": rows}


def null_task(spec):
    """The rows of some null networks of one version and kernel row: grown without fitness with that row's aging, each read by its own fit."""
    version, fit = spec["version"], spec["fit"]
    point = aging_sim.aging_point(version, fit)
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    rows = []
    for seed in spec["seeds"]:
        sim = aging_sim.simulate_aged(schedule, point, None, (aging_sim.NULL_STREAM, version, fit, seed))
        row = read_network(sim, version, fit, seed)
        print(f"note: {version} {fit} seed {seed}: own beta = {row['beta']:.4g}, phi = {row['phi']:.4g}, gain = {row['gain']:.4g}"
              f"{'' if not row['fit_note'] else ', ' + row['fit_note']}", flush=True)
        rows.append(row)
        del sim
        gc.collect()
    return {"rows": rows}


def run_task(spec):
    """Entry point of one worker process: the rows of the task plus its seconds and peak memory."""
    t0 = time.time()
    out = real_task(spec) if spec["kind"] == "real" else null_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def null_frame(rows, provisional):
    """aging_spread_null.csv as a typed frame ordered by version, kernel fit and seed: text as str, flags as bool, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**row, "provisional": bool(provisional)} for row in rows], columns=list(NULL_COLUMNS))
    if len(frame):
        order = np.lexsort((frame["seed"].to_numpy(), frame["kernel_fit"].map(KERNEL_FITS.index).to_numpy(),
                            frame["version"].map(load.VERSIONS.index).to_numpy()))
        frame = frame.iloc[order].reset_index(drop=True)
    for column in NULL_COLUMNS:
        if column in NULL_TEXT:
            frame[column] = frame[column].astype(str)
        elif column in NULL_BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in NULL_INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def null_columns(null, version, fit, phi):
    """{phi_null_p97_5, phi_null_max, gain_null_max, phi_rank_p} of a pooled row against the finite null values of its version and row."""
    part = null[(null["version"] == version) & (null["kernel_fit"] == fit)]
    phis, gains = part["phi"].to_numpy(float), part["gain"].to_numpy(float)
    band_phi, band_gain = fitness.band(phis), fitness.band(gains)
    return {"phi_null_p97_5": band_phi["p97_5"], "phi_null_max": band_phi["max"], "gain_null_max": band_gain["max"],
            "phi_rank_p": fitness.rank_p(phis, phi)}


def assemble_spread(real_rows, null, plain, provisional):
    """The typed spread frame: the real rows with the null columns of the pooled rows (empty for a base), the quoted plain values and provisional."""
    nan = float("nan")
    rows = []
    for row in real_rows:
        pooled = row["group"] == "pooled"
        extra = null_columns(null, row["version"], row["kernel_fit"], row["phi"]) if pooled else {
            "phi_null_p97_5": nan, "phi_null_max": nan, "gain_null_max": nan, "phi_rank_p": nan}
        quoted = plain[row["version"]] if pooled else {"phi": nan, "gain": nan}
        rows.append({**row, **extra, "phi_plain": quoted["phi"], "gain_plain": quoted["gain"], "provisional": bool(provisional)})
    return aging_fitness.spread_frame(rows)


# ---------------------------------------------------------------- numbers
def number_rows(spread, null, seeds, shuffles, gain_reps, provisional):
    """The numbers-file rows (version, group, kernel row, name, value) of the spread and the null networks."""
    out = [("", "", "", "n_seeds", seeds), ("", "", "", "n_shuffles", shuffles), ("", "", "", "n_gain_reps", gain_reps),
           ("", "", "", "provisional", provisional), ("", "", "", "cutoff", aging_fitness.CUTOFF),
           ("", "", "", "sigma_plant_min", aging_sim.SIGMA_PLANT_MIN), ("", "", "", "null_seed_first", aging_sim.NULL_SEEDS[0]),
           ("", "", "", "null_seed_last", aging_sim.NULL_SEEDS[N_SEEDS - 1])]
    names = ("a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits", "n_selected", "hit_coverage",
             "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_null_p97_5", "phi_null_max", "gain_null_max",
             "phi_rank_p", "phi_plain", "gain_plain", "aging_point_id")
    for _, row in spread.iterrows():
        for name in names:
            out.append((row["version"], row["group"], row["kernel_fit"], name, row[name]))
        if row["group"] == "pooled":
            sigma = aging_sim.plantable_sigma(row)
            part = null[(null["version"] == row["version"]) & (null["kernel_fit"] == row["kernel_fit"])]
            out += [(row["version"], "pooled", row["kernel_fit"], "plantable", sigma is not None),
                    (row["version"], "pooled", row["kernel_fit"], "n_null_networks", int(np.isfinite(part["phi"].to_numpy(float)).sum())),
                    (row["version"], "pooled", row["kernel_fit"], "phi_above_null",
                     bool(row["phi"] > row["phi_null_max"]) if np.isfinite(row["phi_null_max"]) else ""),
                    (row["version"], "pooled", row["kernel_fit"], "gain_above_null",
                     bool(row["gain"] > row["gain_null_max"]) if np.isfinite(row["gain_null_max"]) else "")]
    return out


# ---------------------------------------------------------------- note
def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or not np.isfinite(float(value)) else format(float(value), ".3g")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def sentence(row, part):
    """The fixed sentence for a pooled row (ABOVE_SENTENCE, NOT_ABOVE_SENTENCE or NO_NULL_SENTENCE), chosen by the numbers."""
    fields = {"version": row["version"], "fit": row["kernel_fit"], "phi": g3(row["phi"]), "gain": g3(row["gain"]),
              "n": int(np.isfinite(part["phi"].to_numpy(float)).sum()), "null_phi": g3(row["phi_null_max"]), "null_gain": g3(row["gain_null_max"])}
    if not (np.isfinite(row["phi_null_max"]) and np.isfinite(row["gain_null_max"])):
        return NO_NULL_SENTENCE.format(**fields)
    return (ABOVE_SENTENCE if row["phi"] > row["phi_null_max"] and row["gain"] > row["gain_null_max"] else NOT_ABOVE_SENTENCE).format(**fields)


def render_note(spread, null, versions, n_seeds, provisional, caveats=()):
    """The note as text (LF line ends, final newline) from the typed spread and null frames; nothing in it depends on when the run was made.

    caveats: sentences (rq2lib.aging_caveats) that go in one paragraph right after the paragraph on how the networks without fitness are grown;
    none by default, and then the text is the one without them."""
    lines = ["# Second fitness reading: fitness with aging in the kernel", "",
             "Phi (the overdispersion of node hit counts beyond the kernel) and the held-out gain per hit are read again with the measured "
             "aging curve of the joint estimator in the kernel, on the pooled four-family network of each version, once with the "
             "kernel that was fitted together with the curve (joint) and once with beta fixed at 1. They are set against "
             f"{n_seeds} networks per version and kernel row that have popularity and aging but no fitness, each read by the same chain "
             "with its own aging fit. Generated by `rq2_growth/aging_spread.py` from the frozen v1 data and the aging parameter file."
             + (" This run is provisional." if provisional else ""), ""]
    if caveats:
        lines += [" ".join(caveats), ""]
    lines += [SECONDARY_SENTENCE + " The locked Phase 6 label and the files of that phase do not change.", "",
             "## Both readings side by side", "",
             "Plain is the committed Phase 6 reading (kernel in the degree alone); aged has the aging curve in the kernel. Gain is "
             "per held-out hit, with its parent-bootstrap interval.", ""]
    pooled = spread[spread["group"] == "pooled"]
    rows = [[r["version"], r["kernel_fit"], g3(r["a"]), g3(r["beta"]), g3(r["phi_plain"]), g3(r["phi"]), g3(r["gain_plain"]),
             f"{g3(r['gain'])} [{g3(r['gain_lo'])}, {g3(r['gain_hi'])}]", g3(r["phi_null_max"]), g3(r["gain_null_max"]), g3(r["phi_rank_p"])]
            for _, r in pooled.iterrows()]
    lines += table(["version", "kernel row", "a", "beta", "phi plain", "phi aged", "gain plain", "gain aged", "null max phi", "null max gain",
                    "rank p of phi"], rows)
    lines += ["", f"With {n_seeds} networks without fitness the smallest rank p of phi is 1/{1 + n_seeds}.", "",
              "## What the networks without fitness give", ""]
    rows = []
    for _, r in pooled.iterrows():
        part = null[(null["version"] == r["version"]) & (null["kernel_fit"] == r["kernel_fit"])]
        phis, gains = fitness.band(part["phi"].to_numpy(float)), fitness.band(part["gain"].to_numpy(float))
        rows.append([r["version"], r["kernel_fit"], str(phis["n"]), g3(phis["p50"]), g3(phis["max"]), g3(gains["p50"]), g3(gains["max"])])
    lines += table(["version", "kernel row", "networks", "phi median", "phi max", "gain median", "gain max"], rows)
    lines += ["", "## Against the largest null value", ""]
    for _, r in pooled.iterrows():
        part = null[(null["version"] == r["version"]) & (null["kernel_fit"] == r["kernel_fit"])]
        lines += [f"- {sentence(r, part)}"]
    lines += ["", "## The matched base models", "",
              "A base model is read inside the pooled aged reading: its nodes keep the eta and the cohorts of the pooled reading, phi is "
              "refitted on them and the gain is scored on them. Simulated networks carry no matched bases, so the null cells are n/a.", ""]
    bases = spread[spread["group"] != "pooled"]
    lines += table(["version", "kernel row", "base", "pool nodes", "phi", "gain", "null"],
                   [[r["version"], r["kernel_fit"], r["group"].split(":", 1)[1], str(int(r["n_pool"])), g3(r["phi"]), g3(r["gain"]), "n/a"]
                    for _, r in bases.iterrows()])
    lines += ["", "## Caveat", "", COHORT_CAVEAT, "", "## The spread that Phase 8's M3 uses", "",
              "Phi gives a lognormal sigma = sqrt(log(1 + phi)). A spread is plantable when its phi fit converged and its sigma is at least "
              f"{aging_sim.SIGMA_PLANT_MIN} (the rule is fixed in `rq2lib.aging_sim`; the weakest fitness that Phase 6 planted was 0.25). "
              "The beta = 1 row is the one M3 reads; the joint row is the second Phase 8 candidate.", ""]
    rows = []
    for _, r in pooled.iterrows():
        sigma = aging_sim.plantable_sigma(r)
        rows.append([r["version"], r["kernel_fit"], g3(r["phi"]), "yes" if r["phi_converged"] else "no", g3(r["lognormal_sigma"]),
                     "yes" if sigma is not None else "no"])
    lines += table(["version", "kernel row", "phi", "phi fit converged", "sigma", "plantable"], rows)
    lines += [""]
    for _, r in pooled[pooled["kernel_fit"] == "beta1"].iterrows():
        if aging_sim.plantable_sigma(r) is None:
            lines += [f"- {NOT_PLANTABLE_SENTENCE.format(version=r['version'], minimum=aging_sim.SIGMA_PLANT_MIN)}"]
    lines += ["", "## Held out", "", heldout.HELD_OUT_DECLARATION, "", "## Run", "",
              "`python rq2_growth/aging_spread.py` (after plan 07-01's `rq2_growth/aging.py` has written `results/rq2/aging_params_{version}.csv`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the family rows (plan 07-14, --families)
# The cut-offs of a family row. They were set, with their test (tests/test_aging_spread.py), before the first family reading was
# computed, and nothing about them changes after a family row has been seen.
FAMILY_MIN_SELECTED = 100    # parents of the family with at least 10 hits (fitness.MIN_HITS), for phi
FAMILY_MIN_POST_HITS = 1000  # hits of the family after the cutoff, for the gain
FAMILY_STAGE = "aging_spread_families"
NO_GRID = "none"
GRIDS = {"12 bins": (agefit.AGE_EDGES_DAYS_FINE, agefit.REF_BIN), "5 bins": (agekernel.AGE_EDGES_DAYS, 1)}  # grid name -> (edges in days, reference bin)
FAMILY_EXTRA = ("grid", "n_post_hits", "fit_note")
FAMILY_COLUMNS = aging_fitness.SPREAD_COLUMNS + FAMILY_EXTRA
FAMILY_TYPES = {**aging_fitness.TYPES, "grid": "text", "n_post_hits": "int", "fit_note": "text"}
FAMILY_SHUFFLE_STREAM = "aging_spread_family_shuffle"
BETA_BOUND_TOL = 1e-6  # a joint beta this close to a bound of the kernel fit is not an estimate (as in aging_groups.py)
PRE_PREFIX = "pre-cutoff: "
GROUPS_PLAN = "plan 07-13 Task 2 (python rq2_growth/aging_groups.py --groups families)"
DEGREE_CUT_SENTENCE = ("A family's aging curve is fitted only on parent-moments with at most k_trunc children, the cut of that family's own fit "
                       "(the table below), so a reading that puts the curve into the kernel applies it to parents above the cut as well, "
                       "where it was not fitted; this changes no value in the tables.")
FAMILY_TESTED_SENTENCE = ("A family is described and not tested: there is no network grown without fitness per family (a simulated attachment "
                          "is not restricted to a family), so the null columns of aging_spread_families.csv are empty and read n/a here, and "
                          "two families whose values lie close are compared by eye and not called different.")


def read_family_grids(versions, path=None):
    """{(version, family): grid} for the four families on `versions`, read from results/rq2/aging_groups.csv (plan 07-13 Task 2).

    The grid is "12 bins", "5 bins" or "none" and is read, never chosen again. FileNotFoundError when the file is missing; ValueError when
    it is provisional, has no row for a family on a version, or names a grid outside those three. Every message names the plan that writes it.
    """
    path = load.results_dir(RQ) / "aging_groups.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - the family rows read the grid of each family from it; run {GROUPS_PLAN}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in ("version", "group", "grid", "provisional") if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} has no column {missing}; it is written by {GROUPS_PLAN}")
    frame = frame[frame["group"].isin(params.FAMILIES)]
    if (frame["provisional"] == "True").any():
        raise ValueError(f"{path} holds provisional family rows; run {GROUPS_PLAN} as a complete run")
    out = {}
    for version in versions:
        for family in params.FAMILIES:
            seen = sorted(set(frame[(frame["version"] == version) & (frame["group"] == family)]["grid"]))
            if not seen:
                raise ValueError(f"{path} has no row for {family} on {version}; {GROUPS_PLAN} writes the family rows")
            if len(seen) != 1 or (seen[0] not in GRIDS and seen[0] != NO_GRID):
                raise ValueError(f"{path} gives {family} on {version} the grid {seen}: expected one of {[*GRIDS, NO_GRID]} ({GROUPS_PLAN})")
            out[(version, family)] = seen[0]
    return out


def cut_off(row):
    """A copy of a family row with the values removed that its counts cannot carry; the counts and the fit_note stay.

    phi (with its convergence flag and the spread of log eta) needs FAMILY_MIN_SELECTED parents with at least 10 hits, the gain (with its
    interval and shuffle limit) needs FAMILY_MIN_POST_HITS hits after the cutoff. A row whose whole-window fit has no estimate (a fit_note that
    is not about the pre-cutoff fit) loses both. A pre-cutoff fit without an estimate has no gain to score and keeps phi.
    """
    nan = float("nan")
    out = dict(row)
    no_estimate = bool(out.get("fit_note")) and not str(out["fit_note"]).startswith(PRE_PREFIX)
    if no_estimate or out["n_selected"] < FAMILY_MIN_SELECTED:
        out.update(phi=nan, phi_converged=False, sd_log_eta_selected=nan)
    if no_estimate or out["n_post_hits"] < FAMILY_MIN_POST_HITS:
        out.update(gain=nan, gain_lo=nan, gain_hi=nan, gain_shuffle_p95=nan)
    return out


def family_estimate(ctx_age, ages, fit, node_mask, ref_bin, calendar_mask=None):
    """(point, rd, note) of one family's aging fit on a grid: the agefit.fit dict or None, the row data, and why there is no point ("" with one).

    There is no point when the row has no fit, the fit has a fit_note or did not converge, or a joint beta sits on a bound of the kernel fit.
    """
    rd = agefit.age_row(ctx_age, ages, node_mask=node_mask, calendar_mask=calendar_mask)
    if rd["fit_note"]:
        return None, rd, rd["fit_note"]
    point = agefit.fit(agefit.prepare(rd, ages["n_bins"]), beta=None if fit == "joint" else 1.0, ref_bin=ref_bin)
    note = point["fit_note"]
    if not note and not point["converged"]:
        note = "fit did not converge"
    if not note and fit == "joint":
        beta = float(point["beta"])
        if beta <= kernel.BETA_MIN + BETA_BOUND_TOL or beta >= kernel.BETA_MAX - BETA_BOUND_TOL:
            note = f"joint fit: beta {beta:.4g} is on a bound of the kernel fit ({kernel.BETA_MIN:g} to {kernel.BETA_MAX:g})"
    return (None if note else point), rd, note


def fit_free_counts(inputs, ages, read_mask):
    """{n_pool, n_hits, n_selected, hit_share} of the family's pool, from the hits alone (a kernel point plays no part in the counts)."""
    ctx = aging_fitness.aged_ctx(inputs["ctx"], ages, np.ones(int(ages["n_bins"])))
    est = fitness.estimate_eta(ctx, 1.0, 1.0, cohort_family=inputs["cohort_family"])
    pool = est["in_pool"] & read_mask
    return fitness.coverage(est["n"], fitness.select_nodes(est["n"]) & pool, pool)


def family_task(spec):
    """The rows of one version: the four families on their grids, both kernel rows. Keys: rows (dicts of the family columns), extras."""
    nan = float("nan")
    version, start, end, grids = spec["version"], spec["start"], spec["end"], spec["grids"]
    inp = fitness_real.real_inputs(version, start, end)
    net, ctx, codes = inp["net"], inp["ctx"], inp["cohort_family"]
    rep = events.replay(net, start, end, node_sec=inp["created_sec"])
    dated = agefit.dated_mask(rep)
    pre, post = holdout.cutoff_masks(ctx)
    plain = {family: aging_fitness.plain_values(version, reading=family) for family in params.FAMILIES}
    rows, extras = [], []
    for grid in (*GRIDS, NO_GRID):  # one age context at a time: the pieces of a grid are large
        members = [family for family in params.FAMILIES if grids[family] == grid]
        if not members:
            continue
        edges, ref = GRIDS.get(grid, GRIDS["5 bins"])  # a family without a grid still gets its counts, from the coarse pieces
        ctx_age, ages = agefit.age_context(net, rep, inp["bounds"], inp["months"], version, AGE_NET_KEY, edges_days=edges)
        for family in members:
            read_mask = codes == params.FAMILIES.index(family)  # the nodes of the Phase 6 family reading: a model of two families in its first
            fit_mask = groups.family_mask(net, family) & dated  # the nodes of aging_groups.py: the family's dated parents
            counts = fit_free_counts(inp, ages, read_mask)
            n_post = int((post[ctx["hit_month"]] & read_mask[ctx["hit_parent"]]).sum())
            for fit in KERNEL_FITS:
                row = {"version": version, "group": family, "kernel_fit": fit, "a": nan, "beta": nan, "phi": nan, "phi_converged": False,
                       "n_pool": counts["n_pool"], "n_hits": counts["n_hits"], "n_selected": counts["n_selected"], "hit_coverage": counts["hit_share"],
                       "sd_log_eta_selected": nan, "gain": nan, "gain_lo": nan, "gain_hi": nan, "gain_shuffle_p95": nan,
                       "phi_null_p97_5": nan, "phi_null_max": nan, "gain_null_max": nan, "phi_rank_p": nan,
                       "phi_plain": plain[family]["phi"], "gain_plain": plain[family]["gain"], "reading": aging_fitness.READING,
                       "cutoff": aging_fitness.CUTOFF, "aging_point_id": "", "provisional": spec["provisional"], "grid": grid,
                       "n_post_hits": n_post, "fit_note": ""}
                if grid == NO_GRID:
                    row["fit_note"] = f"no grid: aging_groups.csv gives {family} the grid {NO_GRID}"
                    rows.append(cut_off(row))
                    continue
                point, rd, note = family_estimate(ctx_age, ages, fit, fit_mask, ref)
                extras += [(version, family, fit, "k_trunc", stagekit.or_nan(rd["k_trunc"])), (version, family, fit, "fit_hits", int(rd["n_hits"])),
                           (version, family, fit, "fit_hit_share", rd["hit_share"])]
                if point is None:
                    row["fit_note"] = note
                    rows.append(cut_off(row))
                    continue
                row.update(a=point["a"], beta=point["beta"])
                pre_point, _, pre_note = family_estimate(ctx_age, ages, fit, fit_mask, ref, calendar_mask=pre)
                if pre_point is None:
                    row["fit_note"] = PRE_PREFIX + pre_note
                    pre_point = {"a": nan, "beta": nan, "values": point["values"]}
                got = aging_fitness.second_reading({"ctx": ctx, "cohort_family": codes}, ages, point, pre_point, node_mask=read_mask,
                                                   n_shuffles=spec["shuffles"], gain_reps=spec["gain_reps"],
                                                   labels=(FAMILY_SHUFFLE_STREAM, version, fit, family))
                row.update({key: got[key] for key in ("phi", "phi_converged", "n_pool", "n_hits", "n_selected", "hit_coverage", "gain", "gain_lo",
                                                      "gain_hi", "gain_shuffle_p95")})
                row["sd_log_eta_selected"] = got["sd_log_eta"]
                row = cut_off(row)
                rows.append(row)
                print(f"note: {version} {family} ({grid}) {fit}: phi = {row['phi']:.4g}, gain = {row['gain']:.4g}, {row['n_selected']:,} parents with 10+ hits, "
                      f"{n_post:,} hits after the cutoff{'' if not row['fit_note'] else ', ' + row['fit_note']}", flush=True)
            gc.collect()
        del ctx_age, ages
        gc.collect()
    return {"rows": rows, "extras": extras}


def run_family_task(spec):
    """Entry point of one worker process: the family rows of one version plus its seconds and peak memory."""
    t0 = time.time()
    out = family_task(spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


def family_frame(rows):
    """aging_spread_families.csv as a typed frame in FAMILY_COLUMNS order, rows by version, kernel fit and family.

    ValueError for a column that names a label, a reading other than secondary, a missing or unknown column, and a row twice.
    """
    frame = pd.DataFrame(list(rows))
    named = [c for c in frame.columns if "label" in str(c).lower()]
    if named:
        raise ValueError(f"the family rows have a column that names a label {named}: a family row carries no label (D-05)")
    wanted = [c for c in FAMILY_COLUMNS if c not in aging_fitness.COMPUTED]
    missing, extra = [c for c in wanted if c not in frame.columns], [c for c in frame.columns if c not in wanted]
    if missing or extra:
        raise ValueError(f"family rows need exactly {wanted}: missing {missing}, unknown {extra}")
    if set(frame["reading"]) - {aging_fitness.READING}:
        raise ValueError(f"every family row must say {aging_fitness.READING!r} (D-05)")
    if frame.duplicated(["version", "group", "kernel_fit"]).any():
        raise ValueError("a (version, family, kernel_fit) twice in the family rows")
    shape, sigma = fitness_params._moments(pd.to_numeric(frame["phi"]).to_numpy(float))
    frame["gamma_shape"], frame["lognormal_sigma"] = pd.Series(shape, index=frame.index), pd.Series(sigma, index=frame.index)
    frame = frame[list(FAMILY_COLUMNS)].copy()
    for column, kind in FAMILY_TYPES.items():
        if kind == "text":
            frame[column] = frame[column].astype(str)
        elif kind == "bool":
            frame[column] = frame[column].astype(bool)
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    order = np.lexsort((frame["group"].map(list(params.FAMILIES).index).to_numpy(), frame["kernel_fit"].map(KERNEL_FITS.index).to_numpy(),
                        frame["version"].map(load.VERSIONS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def family_number_rows(frame, extras, shuffles, gain_reps, provisional):
    """The numbers-file rows (version, family, kernel row, name, value) of the family frame plus the cut-offs and the fit sizes."""
    out = [("", "", "", name, value) for name, value in (
        ("family_min_selected", FAMILY_MIN_SELECTED), ("family_min_post_hits", FAMILY_MIN_POST_HITS), ("min_hits_selected", fitness.MIN_HITS),
        ("n_shuffles", shuffles), ("n_gain_reps", gain_reps), ("provisional", provisional), ("cutoff", aging_fitness.CUTOFF),
        ("n_bins_fine", len(agefit.AGE_EDGES_DAYS_FINE) + 1), ("n_bins_coarse", len(agekernel.AGE_EDGES_DAYS) + 1))]
    names = ("a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits", "n_selected", "hit_coverage",
             "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_plain", "gain_plain", "n_post_hits", "grid", "fit_note")
    for _, row in frame.iterrows():
        out += [(row["version"], row["group"], row["kernel_fit"], name, row[name]) for name in names]
    return out + list(extras)


def family_cell(row, value_name, count_name, unit):
    """A value as three significant digits, or n/a with the reason: no estimate when the fit has none, else the count under its cut-off."""
    if not pd.isna(row[value_name]):
        return g3(row[value_name])
    if row["fit_note"] and not str(row["fit_note"]).startswith(PRE_PREFIX):
        return "n/a (no estimate)"
    return f"n/a ({int(row[count_name]):,} {unit})"


def render_family_note(frame, numbers, pooled, versions, provisional):
    """The family note as text (LF line ends, final newline): the typed family frame, the numbers frame, the pooled spread rows (quoted), the versions."""
    lines = ["# Second fitness reading per family: fitness with aging in the kernel", "",
             "Phi (the overdispersion of node hit counts beyond the kernel) and the held-out gain per hit, read with each family's own measured aging "
             "curve in the kernel, for Llama, Mistral, Qwen and Gemma on the "
             f"{', '.join(versions[:-1]) + ' and ' + versions[-1] if len(versions) > 1 else versions[0]} version{'s' if len(versions) > 1 else ''}, "
             "once with the kernel fitted together with the curve (joint) and once with beta fixed at 1. Pooled stays the headline: the pooled reading "
             "comes first, quoted from the committed spread file of aging_spread.md, and the family rows follow it. "
             "Generated by `rq2_growth/aging_spread.py --families` from the frozen v1 data." + (" This run is provisional." if provisional else ""), "",
             SECONDARY_SENTENCE + " No row below carries a label, and neither the pooled spread file nor a Phase 6 file changes.", "",
             "## Pooled reading (quoted)", "",
             "The pooled four-family reading of the committed spread file: plain (kernel in the degree alone, Phase 6) and aged (the pooled curve in the kernel).", ""]
    rows = [[r["version"], r["kernel_fit"], g3(r["phi_plain"]), g3(r["phi"]), g3(r["gain_plain"]), g3(r["gain"])]
            for _, r in pooled[pooled["group"] == "pooled"].iterrows() if r["version"] in versions]
    lines += table(["version", "kernel row", "phi plain", "phi aged", "gain plain", "gain aged"], rows)
    lines += ["", "## The four families", "",
              "Each family is fitted on the age grid that the aging rows of the families chose for it (aging_groups.csv), on its dated parents, and read "
              "on its own nodes (a model of two families in its first family, as in Phase 6), so the aged value stands beside the plain value of the "
              "same family. A cell whose count is below its cut-off, or whose fit has no estimate, is n/a with the reason. Gain is per held-out hit, "
              "with the parent-bootstrap interval of the gain in brackets.", ""]
    for version in versions:
        lines += [f"**{version}**", ""]
        rows = []
        for _, r in frame[frame["version"] == version].iterrows():
            gain = family_cell(r, "gain", "n_post_hits", "hits after the cutoff")
            if not pd.isna(r["gain"]):
                gain += f" [{g3(r['gain_lo'])}, {g3(r['gain_hi'])}]"
            rows.append([r["group"], r["kernel_fit"], r["grid"], g3(r["a"]), g3(r["beta"]), g3(r["phi_plain"]),
                         family_cell(r, "phi", "n_selected", "parents"), g3(r["gain_plain"]), gain, f"{int(r['n_selected']):,}", f"{int(r['n_post_hits']):,}"])
        lines += table(["family", "kernel row", "grid", "a", "beta", "phi plain", "phi aged", "gain plain", "gain aged", "parents with 10+ hits",
                        "hits after the cutoff"], rows) + [""]

    def of(version, family, name):
        got = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == "joint") & (numbers["name"] == name)]["value"]
        return got.iloc[0] if len(got) else ""

    def whole(name):
        return numbers[(numbers["version"] == "") & (numbers["name"] == name)]["value"].iloc[0]

    lines += ["## What a family row is", "", FAMILY_TESTED_SENTENCE, "",
              "A family is read inside the pooled aged reading: its nodes keep the fitness and the cohorts of the pooled reading under the family's own "
              "curve, so the month factors come from the whole pool, while the Phase 6 family reading takes them from the family alone. The two are "
              "comparable in kind and not identical in construction.", "",
              DEGREE_CUT_SENTENCE, "",
              "Each cell is k_trunc of the joint fit, then the share of the family's edges that the fit uses as hits.", "",
              "| family | " + " | ".join(versions) + " |", "|---|" + "---|" * len(versions)]
    for family in params.FAMILIES:
        cells = []
        for version in versions:
            k, share = of(version, family, "k_trunc"), of(version, family, "fit_hit_share")
            cells.append(f"{int(float(k)):,}, {g3(float(share))}" if k != "" and share != "" else "n/a")
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    lines += ["", "## Cut-offs and grids", "",
              f"A family's phi needs {whole('family_min_selected')} parents with at least {whole('min_hits_selected')} hits, and its gain needs "
              f"{whole('family_min_post_hits')} hits after the cutoff; both were set before any family reading was computed. The grid of a family is read "
              f"from aging_groups.csv and not chosen again: {whole('n_bins_fine')} age bins (the grid 12 bins), {whole('n_bins_coarse')} age bins (the grid "
              "5 bins, wide) or none (no fit, only the counts).", "",
              "| family | " + " | ".join(versions) + " |", "|---|" + "---|" * len(versions)]
    for family in params.FAMILIES:
        lines.append(f"| {family} | " + " | ".join(str(frame[(frame["version"] == v) & (frame["group"] == family)]["grid"].iloc[0]) for v in versions) + " |")
    lines += ["", "## The matched base models", "",
              "The four matched base models keep their own rows in `aging_spread.md`; this note does not repeat them.", "",
              "## Held out", "", heldout.HELD_OUT_DECLARATION, "", "## Run", "",
              "`python rq2_growth/aging_spread.py --families --max-workers 3` (after the aging rows of the families, `rq2_growth/aging_groups.py`, "
              "and the plain spread run).", ""]
    return "\n".join(lines)


def families_main(args):
    """The --families run: the second reading of each family on its own grid, written to three files of its own; the exit code."""
    partial = set(args.versions) != set(load.VERSIONS) or args.shuffles < holdout.N_SHUFFLES or args.gain_reps < bootstrap.N_BOOT
    if partial and not args.provisional:
        print(f"error: a --versions subset, fewer than {holdout.N_SHUFFLES} shuffles or {bootstrap.N_BOOT} gain replicates would write final-looking "
              "results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    try:
        grids = read_family_grids(versions)
        pooled = aging_fitness.read_spread()
        for version in versions:
            for fit in KERNEL_FITS:
                aging_fitness.spread_row(pooled, version, fit)
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: {len(versions)} version(s), the four families, {args.shuffles} shuffles, {args.gain_reps} gain replicates"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_family_task, {"version": v, "start": start, "end": end, "shuffles": args.shuffles, "gain_reps": args.gain_reps,
                                                    "provisional": bool(args.provisional), "grids": {f: grids[(v, f)] for f in params.FAMILIES}})
                   for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)
    try:
        frame = family_frame([row for v in versions for row in results[v]["rows"]])
        extras = [item for v in versions for item in results[v]["extras"]]
        numbers = numbers_frame([(FAMILY_STAGE, *row) for row in family_number_rows(frame, extras, args.shuffles, args.gain_reps, bool(args.provisional))])
        bad = [name for name in numbers["name"] if any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"a number name holds a held-out name (D-15): {sorted(set(bad))}")
        text = render_family_note(frame, numbers, pooled, versions, bool(args.provisional))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(frame, 'aging_spread_families', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_aging_spread_families', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'aging_spread_families.md')}")
    return 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help=f"null networks per version and kernel row (default {N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--shuffles", type=int, default=holdout.N_SHUFFLES, help="within-cohort shuffles of the gain control of the real rows")
    ap.add_argument("--gain-reps", type=int, default=bootstrap.N_BOOT, help="parent-bootstrap replicates of the gain interval of the real rows")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset, fewer seeds, shuffles or replicates")
    ap.add_argument("--families", action="store_true",
                    help="the second reading of each of the four families on the age grid of aging_groups.csv, written to three files of its own "
                         "(no null network; --seeds is not used)")
    args = ap.parse_args()
    if not 0 <= args.seeds <= N_SEEDS:
        ap.error(f"--seeds must be between 0 and {N_SEEDS}")
    for name in ("shuffles", "gain_reps"):
        if getattr(args, name) < 0:
            ap.error(f"--{name.replace('_', '-')} must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    if args.families:
        return families_main(args)
    partial = (set(args.versions) != set(load.VERSIONS) or args.seeds < N_SEEDS or args.shuffles < holdout.N_SHUFFLES
               or args.gain_reps < bootstrap.N_BOOT)
    if partial and not args.provisional:
        print(f"error: a --versions subset, fewer than {N_SEEDS} seeds, {holdout.N_SHUFFLES} shuffles or {bootstrap.N_BOOT} gain replicates "
              "would write final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) the inputs that must exist before anything is run: the aging parameter files (plan 07-01), the quoted Phase 6 rows, the window
    try:
        for version in versions:
            aging_params.read_aging_params(version)
    except FileNotFoundError as e:
        print(f"error: {e} (plan 07-01's stage: python rq2_growth/aging.py)", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        plain = {version: aging_fitness.plain_values(version) for version in versions}
        start, end = fitness_real.window()
        caveats = [aging_caveats.cut_sentence(CUT_SUBJECT, aging_caveats.read_cut(versions), versions),
                   aging_caveats.step_lag_sentence(STEP_SUBJECT, versions)]  # for the note only: a missing name stops the run before any task
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: {len(versions)} version(s), {args.seeds} null networks per row, {args.shuffles} shuffles, {args.gain_reps} gain replicates"
          f"{' (provisional)' if args.provisional else ''}", flush=True)

    # (b) one task per version for the real readings and one per (version, kernel row, chunk of seeds) for the nulls, collected by key
    seeds = list(aging_sim.NULL_SEEDS[:args.seeds])
    chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    specs = {("real", v): {"kind": "real", "version": v, "start": start, "end": end, "shuffles": args.shuffles, "gain_reps": args.gain_reps}
             for v in versions}
    for v in versions:
        for fit in KERNEL_FITS:
            for j, chunk in enumerate(chunks):
                specs[("null", v, fit, j)] = {"kind": "null", "version": v, "fit": fit, "seeds": chunk}
    keys = list(specs)
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, specs[key]) for key in keys}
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

    # (c) the tables and the note
    try:
        null = null_frame([row for key in keys if key[0] == "null" for row in results[key]["rows"]], bool(args.provisional))
        spread = assemble_spread([row for key in keys if key[0] == "real" for row in results[key]["rows"]], null, plain, bool(args.provisional))
        numbers = numbers_frame([(STAGE, *row) for row in number_rows(spread, null, args.seeds, args.shuffles, args.gain_reps, bool(args.provisional))])
        bad = [name for name in numbers["name"] if any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"a number name holds a held-out name (D-15): {sorted(set(bad))}")
        text = render_note(spread, null, versions, args.seeds, bool(args.provisional), caveats=caveats)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {aging_fitness.write_spread(spread)}")
    print(f"wrote {load.save_table(null, 'aging_spread_null', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_aging_spread', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'aging_spread.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
