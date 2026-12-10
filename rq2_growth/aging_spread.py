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
       evaluated: this reading is not part of it, so no preflight is run.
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
from rq2lib import (agefit, aging_fitness, aging_params, aging_sim, bootstrap, events, exposure, fitness, fitness_real,  # noqa: E402
                    groups, heldout, holdout, note, params)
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


def render_note(spread, null, versions, n_seeds, provisional):
    """The note as text (LF line ends, final newline) from the typed spread and null frames; nothing in it depends on when the run was made."""
    lines = ["# Second fitness reading: fitness with aging in the kernel", "",
             "Phi (the overdispersion of node hit counts beyond the kernel) and the held-out gain per hit are read again with the measured "
             "aging curve of the joint estimator in the kernel, on the pooled four-family network of each version, once with the "
             "kernel that was fitted together with the curve (joint) and once with beta fixed at 1. They are set against "
             f"{n_seeds} networks per version and kernel row that have popularity and aging but no fitness, each read by the same chain "
             "with its own aging fit. Generated by `rq2_growth/aging_spread.py` from the frozen v1 data and the aging parameter file."
             + (" This run is provisional." if provisional else ""), "",
             SECONDARY_SENTENCE + " The locked Phase 6 label and the files of that phase do not change.", "",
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


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help=f"null networks per version and kernel row (default {N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--shuffles", type=int, default=holdout.N_SHUFFLES, help="within-cohort shuffles of the gain control of the real rows")
    ap.add_argument("--gain-reps", type=int, default=bootstrap.N_BOOT, help="parent-bootstrap replicates of the gain interval of the real rows")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset, fewer seeds, shuffles or replicates")
    args = ap.parse_args()
    if not 0 <= args.seeds <= N_SEEDS:
        ap.error(f"--seeds must be between 0 and {N_SEEDS}")
    for name in ("shuffles", "gain_reps"):
        if getattr(args, name) < 0:
            ap.error(f"--{name.replace('_', '-')} must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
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
        text = render_note(spread, null, versions, args.seeds, bool(args.provisional))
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
