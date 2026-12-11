"""RQ2 cut-list checks of the aging claim (AGE-01; D-03, D-04, D-13): the fifth control network, M2 at lognormal sigma 1, and the claim
read again with all five controls. Plan 07-10. Dropping this stage leaves the phase complete (D-13): every required result stands
without it, and results/rq2/aging.md then states the claim on four controls.

Run:   python rq2_growth/aging_checks.py [--checks sigma1] [--versions full no_swarm quant_collapsed] [--seeds 20] [--reps 200]
                                         [--max-workers 1] [--provisional]
       After aging.py (the final run of plan 07-09) and before the last `python rq2_growth/aging.py --note`, which states the claim on
       five controls as soon as results/rq2/aging_checks.csv exists. A subset of versions, fewer than 200 replicates, fewer than 20
       seeds, or a --checks list without sigma1 needs --provisional: the run then marks every row provisional and exits 2 without
       it, writing nothing. A committed table always holds the claim on five controls, so a run without sigma1 is never final.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement; the committed results of plan 07-09:
       aging_curve.csv (the headline and all_parents curves with their claim against four controls), aging_controls.csv (the 4 x 20
       networks, read and not grown again) and numbers_aging.csv. The controls read results/rq2/params_{version}.csv and
       fitness_params_{version}.csv through rq2lib.control_nets. The window is the one of aging.py (rq2lib.events.family_window of
       the full pooled net), used unchanged for every version.
Steps: sigma1: per version 20 networks (seeds 701 to 720, stream name M2_sigma1) of M2 with the version's primary kernel offset a and a
       lognormal fitness of sigma 1, grown on the version's own arrival schedule without aging (a network with meta["aging"] set stops
       the run), read by the same chain as the other controls (aging.control_fit: events.replay without the date supplement, 12 age
       bins, the dated parents, the control's own k_trunc), both fits, point only. The claim rule of plan 07-09 (rq2lib.age_claim,
       unchanged) is applied again to the headline row and to the all_parents row with five controls. The word "every" of the
       note's first section is checked too: a claimed bin is listed when the real value is not below the lowest seed of every
       control, although it is below the 2.5 percentile of each.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_checks.csv (version, group "pooled", check, fit, bin, age_bin, value, lo, hi,
       headline_value, claim_four, claim_five, n_hits, k_trunc, hit_share, seed_min, headline_k_trunc, headline_hit_share, n_boot,
       n_boot_failed, fit_note, wide, provisional; for sigma1 value, lo and hi are the median and the 2.5 and 97.5 percentiles of the
       seeds, seed_min the lowest seed, and the two claim columns the claim of the headline row with four and with five controls),
       numbers_aging_checks.csv (per version and fit, under the names of numbers_aging.csv: the claimed span and bins with five
       controls, claim_changed_bins, bins_removed (claimed with four and not with five, empty when none) and
       bins_not_below_every_seed) and aging_checks.md (the generated note). Written only through load.save_table and
       note.write_note with 8 significant digits; no file holds a date or time of the run, so a rerun gives the same bytes, whatever
       --max-workers is. No file of plan 07-09 is rewritten.
Coverage: three versions x 20 seeds x two fits x 12 bins for the fifth control. The headline curve, its claim columns and the parameter
       files keep their bytes (T-07-19): a check never becomes the result.
Runtime and memory: one task per (version, chunk of 5 seeds), each in its own worker process (max_tasks_per_child=1), about 1.5 to 2 GB each;
       a control network costs about 10 s, so --max-workers 8 takes a few minutes.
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

import aging  # noqa: E402  (the stage whose claim is read again: its control fit, rounding and constants are used as they are)
import load  # noqa: E402
from rq2lib import age_claim, agefit, aging_params, control_nets, events, heldout, params, stagekit  # noqa: E402
from rq2lib.note import write_note  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_checks"
RQ = "rq2"
ALL_CHECKS = ("sigma1", "no_own_uploader", "no_first_week")  # what the stage can run; the code knows the first now
CHECKS = ("sigma1",)
FITS = aging.FITS
FIT_BETA = aging.FIT_BETA
EDGES_LO_DAYS = aging.EDGES_LO_DAYS
N_BINS = aging.N_BINS
REF_BIN = agefit.REF_BIN
DEFAULT_REPS = aging.CHECK_REPS  # replicates of a check run (200)
DEFAULT_SEEDS = control_nets.N_SEEDS
SEEDS_PER_TASK = aging.SEEDS_PER_TASK
SIGMA1 = control_nets.SIGMA1_NAME  # the stream name of the fifth control network
CHECK_SIGMA1 = "sigma1"            # the name of its check
FIVE = "five controls"
NAN = float("nan")
LABELS = tuple(aging_params.bin_labels(EDGES_LO_DAYS))
CHECK_COLUMNS = ("version", "group", "check", "fit", "bin", "age_bin", "value", "lo", "hi", "headline_value", "claim_four", "claim_five",
                 "n_hits", "k_trunc", "hit_share", "seed_min", "headline_k_trunc", "headline_hit_share", "n_boot", "n_boot_failed",
                 "fit_note", "wide", "provisional")
TEXT_COLUMNS = ("version", "group", "check", "fit", "age_bin", "claim_four", "claim_five", "fit_note")
FLOAT_COLUMNS = ("value", "lo", "hi", "headline_value", "n_hits", "k_trunc", "hit_share", "seed_min", "headline_k_trunc", "headline_hit_share")
INT_COLUMNS = ("bin", "n_boot", "n_boot_failed")
BOOL_COLUMNS = ("wide", "provisional")
NOT_RUN = {"no_own_uploader": "the curve without children from the parent's own uploader",
           "no_first_week": "the curve without the parent's first 7 days"}


# ---------------------------------------------------------------- the claim with five controls (pure functions)
def is_partial(checks, versions, reps, seeds):
    """True for a run that must be provisional: a subset of versions, fewer than DEFAULT_REPS replicates or DEFAULT_SEEDS seeds, or no sigma1."""
    return (set(versions) != set(load.VERSIONS) or reps < DEFAULT_REPS or seeds < DEFAULT_SEEDS or CHECK_SIGMA1 not in checks)


def claims(real, all_parents, controls, sigma1, ref_bin=REF_BIN):
    """The claim of one fit with four and with five controls, by the rule of rq2lib.age_claim, as a dict.

    real, all_parents: one value per bin (the headline and the all_parents row); controls: {name: seeds x bins} of the four controls;
    sigma1: seeds x bins of the fifth. Keys: four, five (flags of the headline row), all_five (flags of the all_parents row against
    five), removed (bins claimed with four and not with five), changed (bins whose verdict differs between the headline and the
    all_parents row, both read against five) and not_every_seed (claimed bins, with five controls, in which the real value is not below
    the lowest seed of every control: the 2.5 percentile is below it and the minimum is not).
    """
    real = np.asarray(real, np.float64)
    five_controls = {**controls, SIGMA1: sigma1}
    four = age_claim.below_all(real, controls, ref_bin)
    five = age_claim.below_all(real, five_controls, ref_bin)
    all_five = age_claim.below_all(all_parents, five_controls, ref_bin)
    removed = [b for b in range(len(five)) if four[b] is True and five[b] is not True]
    changed = age_claim.changed_bins(five, all_five)
    not_every = []
    for b, flag in enumerate(five):
        if flag is not True:
            continue
        lowest = [np.nanmin(np.asarray(m, np.float64)[:, b]) for m in five_controls.values()]
        if not all(real[b] < low for low in lowest):
            not_every.append(b)
    return {"four": four, "five": five, "all_five": all_five, "removed": removed, "changed": changed, "not_every_seed": not_every}


def bins_text(bins):
    return ";".join(str(b) for b in bins)


def claim_numbers(version, fit, out):
    """The numbers of one (version, fit) from claims(): (version, family = fit, series, name, value) tuples, under the names of numbers_aging.csv."""
    return [(version, fit, "headline", "claimed_bins", age_claim.claimed_bins(out["five"])),
            (version, fit, "headline", "claimed_span", age_claim.claimed_span(out["five"], EDGES_LO_DAYS)),
            (version, fit, "headline", "claim_changed_bins", bins_text(out["changed"])),
            (version, fit, "headline", "bins_removed", bins_text(out["removed"])),
            (version, fit, "headline", "bins_not_below_every_seed", bins_text(out["not_every_seed"])),
            (version, fit, "all_parents", "claimed_bins", age_claim.claimed_bins(out["all_five"])),
            (version, fit, "all_parents", "claimed_span", age_claim.claimed_span(out["all_five"], EDGES_LO_DAYS))]


def numbers_table(rows, run):
    """The numbers frame of the stage: rows are (version, family, series, name, value) tuples, run the run-level numbers {name: value}."""
    run_rows = [("", "", "", name, value) for name, value in run.items()]
    bad = [n for _, _, _, n, _ in rows if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]
    if bad:
        raise ValueError(f"numbers named {sorted(set(bad))} would be held-out statistics (D-15)")
    return numbers_frame([(STAGE, *row) for row in run_rows + list(rows)])


def empty_checks():
    """An empty aging_checks table (text), for a note without check rows."""
    return pd.DataFrame({c: pd.Series([], dtype=str) for c in CHECK_COLUMNS})


# ---------------------------------------------------------------- the note
def number_of(numbers, version, family, series, name, default=None):
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == series) & (numbers["name"] == name)]
    if len(rows) != 1:
        if default is not None:
            return default
        raise ValueError(f"numbers_aging_checks has {len(rows)} rows for {version!r} {family!r} {series!r} {name!r}")
    return rows["value"].iloc[0]


def bin_names(text):
    """'6;8' as '60-90d and 180-270d'."""
    parts = [LABELS[int(b)] for b in text.split(";") if b != ""]
    return " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else "".join(parts)


FIT_TEXT = {"joint": "joint fit", "beta1": "beta = 1 fit"}


def sigma1_section(numbers, versions):
    """The paragraphs about the fifth control: how it was grown, the claim with five controls, the bins it removed, the word 'every'."""
    n_seeds = number_of(numbers, "", "", "", "n_seeds")
    lines = [f"M2 at sigma 1 is grown like the other controls: {n_seeds} networks per version on the version's own arrivals, the version's "
             "primary kernel offset a, weight eta (k + a) with a lognormal eta of sigma 1, and no aging. The measured strength of the "
             "pooled rows is far below that (lognormal sigma 0.2 to 0.25 on the three versions), so this control asks whether stronger "
             "fitness than we measured makes the real curve look less steep than a network without aging can be.", ""]
    parts = {fit: [] for fit in aging.FITS}
    for v in versions:
        for fit in aging.FITS:
            parts[fit].append(f"{v} {number_of(numbers, v, fit, 'headline', 'claimed_span')}")
    lines += [f"With all five controls aging is claimed, with the joint fit (beta free): {'; '.join(parts['joint'])}.",
              f"With beta fixed at 1: {'; '.join(parts['beta1'])}.", ""]
    flagged = []
    for v in versions:
        for fit in aging.FITS:
            text = number_of(numbers, v, fit, "headline", "bins_not_below_every_seed")
            if text:
                flagged.append(f"{v} ({FIT_TEXT[fit]}): {bin_names(text)}")
    if flagged:
        lines += ["In these claimed bins the real value is below the 2.5 percentile of every control and not below the lowest seed of every "
                  "control, so \"every\" holds for the rule and not for the seeds: " + "; ".join(flagged) + ".", ""]
    else:
        lines += ["In every claimed bin the real value is also below the lowest seed of every one of the five controls, so \"faster than in "
                  "every network grown without aging\" holds seed by seed.", ""]
    changed = []
    for v in versions:
        for fit in aging.FITS:
            text = number_of(numbers, v, fit, "headline", "claim_changed_bins")
            if text:
                changed.append(f"{v} ({FIT_TEXT[fit]}): {bin_names(text)}")
    lines.append("Keeping all parents, as the networks grown without aging do, changes the verdict with five controls in "
                 + ("these age bins: " + "; ".join(changed) + "." if changed else "no age bin on any version."))
    return lines


def render_note(numbers, checks, ran=None):
    """aging_checks.md as text (LF line ends, final newline) from the numbers frame, the aging_checks table and the checks that were run.

    ran defaults to the checks that have rows. The first paragraph says whether the claimed span changes, and the checks that
    were not run are named (D-13).
    """
    ran = tuple(c for c in ALL_CHECKS if c in set(checks["check"])) if ran is None else tuple(ran)
    versions = [v for v in load.VERSIONS if ((numbers["version"] == v) & (numbers["name"] == "claimed_span")).any()]
    removed = []
    for v in versions:
        for fit in aging.FITS:
            text = number_of(numbers, v, fit, "headline", "bins_removed")
            if text:
                removed.append(f"{v} ({FIT_TEXT[fit]}): {bin_names(text)}")
    failures = []
    for v in versions:
        for fit in aging.FITS:
            total = number_of(numbers, v, fit, SIGMA1, "n_seeds", default="")
            done = number_of(numbers, v, fit, SIGMA1, "n_converged", default="")
            if total != "" and done != "" and int(done) < int(total):
                failures.append(f"{v} ({FIT_TEXT[fit]}): {int(total) - int(done)} of {total}")
    first = []
    if failures:
        first.append("Some networks of the fifth control did not converge: " + "; ".join(failures) + ".")
    if removed:
        first.append("The fifth control, M2 at sigma 1, removes claimed bins: " + "; ".join(removed) + ".")
    else:
        first.append("The fifth control, M2 at sigma 1, removes no claimed bin on any version or fit: the claimed span is the one with "
                     "four controls.")
    missing = [c for c in ALL_CHECKS if c not in ran]
    lines = ["# Checks of the aging claim (cut list)", "", " ".join(first), ""]
    lines += sigma1_section(numbers, versions)
    lines += ["", "## Checks that were not run" if missing else "## Checks"]
    if missing:
        lines += ["", "Cut-list checks not run in this run (D-13): " + "; ".join(f"{c} ({NOT_RUN[c]})" for c in missing)
                  + ". A check that was not run is not a result."]
    lines += ["", "## Run", "", "`python rq2_growth/aging_checks.py`, then `python rq2_growth/aging.py --note`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- inputs (the committed results of plan 07-09)
def read_text_table(name):
    path = load.results_dir(RQ) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run rq2_growth/aging.py first (plan 07-09)")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def to_float(series):
    return pd.to_numeric(series.replace("", np.nan), errors="coerce").to_numpy(np.float64)


def read_inputs(versions, provisional):
    """{"curve": frame, "controls": frame, "numbers": frame} of plan 07-09, as text; ValueError for a provisional or short run when final.

    A final run needs the final curve of aging.py: not provisional, and 20 seeds per control.
    """
    inputs = {"curve": read_text_table("aging_curve.csv"), "controls": read_text_table("aging_controls.csv"),
              "numbers": read_text_table("numbers_aging.csv")}
    flat = inputs["numbers"]
    state = flat[(flat["version"] == "") & (flat["family"] == "") & (flat["series"] == "")].set_index("name")["value"]
    if not provisional and (state.get("provisional") == "True" or int(state.get("n_seeds", "0")) < DEFAULT_SEEDS):
        raise ValueError("numbers_aging.csv is provisional or has fewer than 20 seeds per control: rerun rq2_growth/aging.py in full "
                         "(a check of the final claim reads the final curve)")
    missing = [v for v in versions if not (inputs["curve"]["version"] == v).any()]
    if missing:
        raise ValueError(f"aging_curve.csv has no rows for {missing}")
    return inputs


def curve_of(inputs, version, row, fit):
    """(values, claim flags as given in the file) of one row of aging_curve.csv, in bin order."""
    frame = inputs["curve"]
    part = frame[(frame["version"] == version) & (frame["row"] == row) & (frame["fit"] == fit)].copy()
    part["bin"] = part["bin"].astype(int)
    part = part.sort_values("bin")
    if list(part["bin"]) != list(range(N_BINS)):
        raise ValueError(f"aging_curve.csv: {version} {row} {fit} does not have the {N_BINS} bins")
    return to_float(part["value"]), [{"True": True, "False": False, "": None}[c] for c in part["claim"]], list(part["claim"])


def control_matrices(inputs, version, fit):
    """{control: seeds x bins} of the four committed controls of a (version, fit), seeds in order."""
    frame = inputs["controls"]
    out = {}
    for name in control_nets.CONTROLS:
        part = frame[(frame["version"] == version) & (frame["fit"] == fit) & (frame["control"] == name)].copy()
        part["seed"], part["bin"] = part["seed"].astype(int), part["bin"].astype(int)
        part["value"] = to_float(part["value"])
        out[name] = part.pivot(index="seed", columns="bin", values="value").sort_index().to_numpy(np.float64)
    return out


# ---------------------------------------------------------------- tasks (one worker process each)
def sigma1_task(spec):
    """One version for a chunk of seeds: M2 at sigma 1 grown on the version's arrival schedule without aging and fitted. Key: runs."""
    version = spec["version"]
    net = load.load_net(version, families=params.FAMILIES)
    schedule = load.arrivals_like(net)
    del net
    runs = []
    for seed in spec["seeds"]:
        sim = control_nets.simulate_sigma1(schedule, version, seed, settings=spec["settings"])
        aging.require_aging_free(sim, SIGMA1)
        runs.append({"seed": seed, "fits": aging.control_fit(sim, version, SIGMA1, seed, spec["start"], spec["end"])})
        del sim
        gc.collect()
    print(f"note: {version} {SIGMA1} seeds {spec['seeds'][0]} to {spec['seeds'][-1]} fitted", flush=True)
    return {"runs": runs}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = {"sigma1": sigma1_task}[spec["kind"]](spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- rows
def sigma1_rows(version, fit, out, runs, provisional):
    """The aging_checks.csv rows of the fifth control for one (version, fit): 12 dicts, with the claim with four and with five controls."""
    matrix = np.vstack([aging.round8(r["fits"][fit]["values"]) for r in runs])
    lo, hi = age_claim.control_band(matrix)
    n_hits = float(np.median([r["fits"][fit]["n_hits"] for r in runs]))
    trunc = [r["fits"][fit]["k_trunc"] for r in runs if r["fits"][fit]["k_trunc"] is not None]
    failed = sum(1 for r in runs if not np.isfinite(r["fits"][fit]["values"]).any())
    note = f"{failed} of {len(runs)} seeds without an estimate" if failed else ""
    rows = []
    for b in range(N_BINS):
        finite = matrix[:, b][np.isfinite(matrix[:, b])]
        rows.append({"version": version, "group": "pooled", "check": CHECK_SIGMA1, "fit": fit, "bin": b, "age_bin": LABELS[b],
                     "value": float(np.median(finite)) if len(finite) else NAN, "lo": lo[b], "hi": hi[b], "headline_value": out["real"][b],
                     "claim_four": "" if out["four_file"][b] is None else str(out["four_file"][b]),
                     "claim_five": "" if out["five"][b] is None else str(out["five"][b]), "n_hits": n_hits,
                     "k_trunc": float(np.median(trunc)) if trunc else NAN, "hit_share": NAN, "seed_min": float(finite.min()) if len(finite) else NAN,
                     "headline_k_trunc": NAN, "headline_hit_share": NAN, "n_boot": 0, "n_boot_failed": 0, "fit_note": note,
                     "wide": False, "provisional": provisional})
    return rows


def typed_checks(rows):
    """aging_checks.csv as a typed frame in CHECK_COLUMNS order."""
    frame = pd.DataFrame(rows, columns=list(CHECK_COLUMNS))
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checks", nargs="+", choices=CHECKS, default=list(CHECKS), help="checks to run (default: all the code knows)")
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to run (default: all three)")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help=f"seeds of the fifth control (default {DEFAULT_SEEDS}; fewer need --provisional)")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"bootstrap replicates of a check run (default {DEFAULT_REPS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a partial run")
    args = ap.parse_args()
    if not 1 <= args.seeds <= DEFAULT_SEEDS:
        ap.error(f"--seeds must be between 1 and {DEFAULT_SEEDS}")
    if args.reps < 0:
        ap.error("--reps must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    checks = [c for c in ALL_CHECKS if c in args.checks]
    versions = [v for v in load.VERSIONS if v in args.versions]
    if is_partial(checks, versions, args.reps, args.seeds) and not args.provisional:
        print(f"error: a subset of versions, a run without sigma1, fewer than {DEFAULT_REPS} replicates or fewer than {DEFAULT_SEEDS} seeds "
              "would write final-looking results; pass --provisional", file=sys.stderr)
        return 2

    # (a) the inputs of plan 07-09 and the window of aging.py, used unchanged for every version
    try:
        inputs = read_inputs(versions, args.provisional)
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
        settings = {v: control_nets.control_settings(v) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.seeds} seeds of the fifth control"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    for version in versions:
        print(f"note: {version}: {SIGMA1} with a = {settings[version]['a']:.8g}, lognormal sigma = {control_nets.SIGMA1:g} "
              f"(measured {settings[version]['sigma']:.4g})", flush=True)

    # (b) the tasks, collected by key and assembled in order, so the output does not depend on --max-workers
    seeds = list(control_nets.CONTROL_SEEDS[:args.seeds])
    seed_chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("sigma1", v, j) for v in versions for j in range(len(seed_chunks))] if CHECK_SIGMA1 in checks else []
    results, key = {}, keys[0] if keys else None
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "start": start, "end": end, "seeds": seed_chunks[key[2]], "settings": settings[key[1]]}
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

    # (c) the tables and the note in a fixed order
    try:
        rows, numbers = [], []
        for version in versions:
            numbers += [(version, SIGMA1, "", "a", settings[version]["a"]), (version, SIGMA1, "", "measured_sigma", settings[version]["sigma"])]
            if CHECK_SIGMA1 not in checks:
                continue
            runs = [run for j in range(len(seed_chunks)) for run in results[("sigma1", version, j)]["runs"]]
            for fit, _ in FIT_BETA:
                real, four_file, four_text = curve_of(inputs, version, "headline", fit)
                allp, _, _ = curve_of(inputs, version, "all_parents", fit)
                matrices = control_matrices(inputs, version, fit)
                sigma1 = np.vstack([aging.round8(r["fits"][fit]["values"]) for r in runs])
                out = claims(real, allp, matrices, sigma1)
                if out["four"] != four_file:
                    raise ValueError(f"{version} {fit}: the claim with four controls recomputed from aging_controls.csv differs from the claim column "
                                     "of aging_curve.csv")
                out.update(real=real, four_file=four_file)
                rows += sigma1_rows(version, fit, out, runs, bool(args.provisional))
                numbers += claim_numbers(version, fit, out)
                numbers += [(version, fit, SIGMA1, "n_seeds", len(runs)), (version, fit, SIGMA1, "n_converged", sum(r["fits"][fit]["converged"] for r in runs))]
                print(f"note: {version} {fit}: aging claimed {age_claim.claimed_span(out['five'], EDGES_LO_DAYS)} with five controls "
                      f"(bins {age_claim.claimed_bins(out['five'])}); removed by the fifth control: {bins_text(out['removed']) or 'none'}; "
                      f"not below every seed: {bins_text(out['not_every_seed']) or 'none'}", flush=True)
        run_numbers = {"n_reps": args.reps, "n_seeds": args.seeds, "seed_first": control_nets.CONTROL_SEEDS[0],
                       "seed_last": control_nets.CONTROL_SEEDS[args.seeds - 1], "sigma1_sigma": control_nets.SIGMA1,
                       "claim_low_percentile": age_claim.LOW, "ref_bin": REF_BIN, "checks": ";".join(checks), "provisional": bool(args.provisional),
                       "estimator": agefit.ESTIMATOR}
        numbers_df = numbers_table(numbers, run_numbers)
        frame = typed_checks(rows)
        text = render_note(numbers_df, frame, ran=tuple(checks))
        print(f"wrote {load.save_table(frame, 'aging_checks', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers_df, 'numbers_aging_checks', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {write_note(text, load.results_dir(RQ) / 'aging_checks.md')}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
