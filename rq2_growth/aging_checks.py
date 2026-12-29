"""RQ2 cut-list checks of the aging claim (AGE-01; D-03, D-04, D-13): the fifth control network, M2 at lognormal sigma 1, with the claim
read again on all five controls, and the two launch check runs of the aging curve (without children from the parent's own
uploader, without the parent's first 7 days). Plan 07-10. Dropping this stage leaves the phase complete (D-13): every required
result stands without it, and results/rq2/aging.md then states the claim on four controls.

Run:   python rq2_growth/aging_checks.py [--checks sigma1 no_own_uploader no_first_week] [--versions full no_swarm quant_collapsed] [--seeds 20] [--reps 200]
                                         [--max-workers 1] [--provisional]
       After aging.py (the final run of plan 07-09) and before the last `python rq2_growth/aging.py --note`, which states the claim on
       five controls as soon as results/rq2/aging_checks.csv exists (it comes after aging_groups.py, whose five-bin base rows the
       own-uploader check sits beside). A subset of versions, fewer than 200 replicates, fewer than 20
       seeds, or a --checks list without sigma1 needs --provisional: the run then marks every row provisional and exits 2 without
       it, writing nothing. A committed table always holds the claim on five controls, so a run without sigma1 is never final.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement; the committed results of plan 07-09:
       aging_curve.csv (the headline and all_parents curves with their claim against four controls), aging_controls.csv (the 4 x 20
       networks, read and not grown again), numbers_aging.csv and, for the own-uploader check, aging_groups.csv of plan 07-13 (the
       headline rows of the four matched bases). The controls read results/rq2/params_{version}.csv and
       fitness_params_{version}.csv through rq2lib.control_nets. The window is the one of aging.py (rq2lib.events.family_window of
       the full pooled net), used unchanged for every version.
Steps: sigma1: per version 20 networks (seeds 701 to 720, stream name M2_sigma1) of M2 with the version's primary kernel offset a and a
       lognormal fitness of sigma 1, grown on the version's own arrival schedule without aging (a network with meta["aging"] set stops
       the run), read by the same chain as the other controls (aging.control_fit: events.replay without the date supplement, 12 age
       bins, the dated parents, the control's own k_trunc), both fits, point only. The claim rule of plan 07-09 (rq2lib.age_claim,
       unchanged) is applied again to the headline row and to the all_parents row with five controls. The word "every" of the
       note's first section is checked too: a claimed bin is listed when the real value is not below the lowest seed of every
       control, although it is below the 2.5 percentile of each.
       no_own_uploader: the hits whose child was uploaded by the account of its parent leave the numerator; the exposure and the degrees
       stay (agefit.age_row hit_mask). The share removed is printed. The same check is run for the four matched bases by
       aging_groups.group_row on the five-bin grid of aging_groups.csv, flagged wide (the first 25 months of each base unit).
       no_first_week: the age bins younger than 7 days (bins 0 to 2) leave hits and exposure (agefit.age_row bins), the other bins
       are refitted. A simulated network carries no matched-base subtrees, so sigma1 has no base row, and the first bin of the
       five-bin grid ends at 30 days, so no_first_week has none either. A check run uses CHECK_REPS = 200 bootstrap replicates (the
       shared weights of net key pooled4) and its own k_trunc: the cut and the fitted share are written beside the headline's.
       A base interval is called degenerate when a bin other than the reference bin has zero width or at least 10% of its replicates
       failed (a bootstrap over few parents draws a replicate without hits: with two models both Poisson(1) weights are 0 in 13.5% of
       the draws); the note says so in one sentence and never reads such a row as evidence.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_checks.csv (version, group "pooled", check, fit, bin, age_bin, value, lo, hi,
       headline_value, claim_four, claim_five, n_hits, k_trunc, hit_share, seed_min, headline_k_trunc, headline_hit_share, n_boot,
       n_boot_failed, fit_note, wide, provisional; for sigma1 value, lo and hi are the median and the 2.5 and 97.5 percentiles of the
       seeds, seed_min the lowest seed, and the two claim columns the claim of the headline row with four and with five controls),
       numbers_aging_checks.csv (per version and fit, under the names of numbers_aging.csv: the claimed span and bins with five
       controls, claim_changed_bins, bins_removed (claimed with four and not with five, empty when none) and
       bins_not_below_every_seed; per check run and group the hits, k_trunc, fitted share, removed share and degeneracy flag) and
       aging_checks.md (the generated note). For a check run, value, lo and hi are the point value and the 95% limits of 200
       replicates, headline_value is the committed headline value of the same bin, and the two claim columns are empty: a check run is
       described beside the headline and no rule is applied to it. Written only through load.save_table and
       note.write_note with 8 significant digits; no file holds a date or time of the run, so a rerun gives the same bytes, whatever
       --max-workers is. No file of plan 07-09 is rewritten.
Coverage: three versions x 20 seeds x two fits x 12 bins for the fifth control; three versions x two fits x 12 bins for each launch check;
       three versions x four matched bases x two fits x 5 bins for the own-uploader check. The headline curve, its claim columns and the parameter
       files keep their bytes (T-07-19): a check never becomes the result.
Runtime and memory: one task per (version, chunk of 5 seeds), (version, launch check) and (version, matched bases), each in its own worker
       process (max_tasks_per_child=1), about 1.5 to 3 GB each; a control network costs about 10 s and a replicate 0.15 s per fit, so
       --max-workers 8 takes a few minutes.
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
import aging_groups  # noqa: E402  (the five-bin rows of the matched bases that the own-uploader check sits beside)
import load  # noqa: E402
from rq2lib import age_claim, agefit, aging_params, control_nets, events, exposure, heldout, params, stagekit  # noqa: E402
from rq2lib.note import write_note  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_checks"
RQ = "rq2"
ALL_CHECKS = ("sigma1", "no_own_uploader", "no_first_week")
CHECKS = ALL_CHECKS
LAUNCH_CHECKS = ("no_own_uploader", "no_first_week")  # the two check runs of D-03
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
FIRST_WEEK_DAYS = 7.0  # the first week: the age bins whose upper edge is at most this many days
FIRST_WEEK_BINS = tuple(b for b in range(N_BINS - 1) if EDGES_LO_DAYS[b + 1] <= FIRST_WEEK_DAYS)  # (0, 1, 2)
KEPT_BINS = tuple(b for b in range(N_BINS) if b not in FIRST_WEEK_BINS)
COARSE_LABELS = tuple(aging_params.bin_labels((0.0,) + tuple(float(e) for e in aging_groups.COARSE_EDGES)))  # 0-30d ... 365d+
COARSE_REF_BIN = aging_groups.COARSE_REF_BIN
DEGENERATE_FAILED_SHARE = 0.10  # a base row whose replicates failed at least this often is called degenerate
SHOWN_BINS = (0, 4, 6, 8, 11)  # the bins of the short curve the note prints per row
SHOWN_COARSE = (0, 4)
BASE_GROUPS = tuple(g for g in aging_groups.GROUP_ORDER if g.startswith("base:"))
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


def own_uploader_hits(net, ctx):
    """Bool per counted hit of ctx: the child was uploaded by the account of its parent (the parent's author text equals the child's).

    An empty or missing author is nobody's account, so a child without an author is never an own-uploader child.
    """
    frame = net.nodes
    if frame is None or "author" not in frame.columns:
        return np.zeros(len(ctx["hit_edge"]), bool)
    author = frame["author"].to_numpy(object)
    edge = ctx["hit_edge"]
    parent_author, child_author = author[net.parent[edge]], author[net.child[edge]]
    named = pd.notna(parent_author) & (pd.Series(parent_author).astype(str).to_numpy() != "")
    return np.asarray(named & (parent_author == child_author), bool)


def launch_row(check, net, rep, ctx, ages):
    """agefit.age_row of a launch check on the dated parents: no_own_uploader drops the own-uploader hits (exposure stays), no_first_week
    drops the age bins of FIRST_WEEK_BINS from hits and exposure."""
    dated = stagekit.all_true_to_none(agefit.dated_mask(rep))
    if check == "no_own_uploader":
        return agefit.age_row(ctx, ages, node_mask=dated, hit_mask=~own_uploader_hits(net, ctx))
    if check == "no_first_week":
        return agefit.age_row(ctx, ages, node_mask=dated, bins=KEPT_BINS)
    raise ValueError(f"launch check must be one of {LAUNCH_CHECKS}, not {check!r}")


def removed_share(head, cut):
    """The share of the counted hits that a check run leaves out: 1 - hits of the check row / hits of the headline row (NaN without hits)."""
    return 1.0 - cut["n_hits_all"] / head["n_hits_all"] if head["n_hits_all"] else NAN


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
    measured = [float(number_of(numbers, v, SIGMA1, "", "measured_sigma", default="nan")) for v in versions]
    measured = [m for m in measured if np.isfinite(m)]
    strength = f" (lognormal sigma {min(measured):.2g} to {max(measured):.2g} on the pooled rows)" if measured else ""
    lines = [f"M2 at sigma 1 is grown like the other controls: {n_seeds} networks per version on the version's own arrivals, the version's "
             "primary kernel offset a, weight eta (k + a) with a lognormal eta of sigma 1, and no aging. The measured strength is far "
             f"below that{strength}, so this control asks whether stronger fitness than we measured makes a network without aging fall "
             "as steeply as the real curve."
             , ""]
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


def empty(cell):
    """True for an empty cell of a text or typed table: '', None or NaN."""
    return cell is None or cell == "" or (isinstance(cell, float) and np.isnan(cell)) or (isinstance(cell, str) and cell.lower() == "nan")


def g3(cell):
    """A cell as 3 significant digits; 'n/a' for an empty cell."""
    return "n/a" if empty(cell) else format(float(cell), ".3g")


def count_text(cell):
    return "n/a" if empty(cell) else f"{int(round(float(cell))):,}"


def percent_text(cell):
    return "n/a" if empty(cell) else f"{float(cell):.1%}"


def check_cells(checks, version, group, check, fit):
    """The rows of one (version, group, check, fit) of the aging_checks table, in bin order, as dicts of text."""
    part = checks[(checks["version"] == version) & (checks["group"] == group) & (checks["check"] == check) & (checks["fit"] == fit)]
    return sorted(part.to_dict("records"), key=lambda r: int(r["bin"]))


def curve_text(rows, shown):
    """'label value [lo, hi] (headline h)' of the shown bins, joined by semicolons."""
    parts = []
    for r in rows:
        if int(r["bin"]) in shown:
            interval = f" [{g3(r['lo'])}, {g3(r['hi'])}]" if not empty(r["value"]) and not empty(r["lo"]) else ""
            parts.append(f"{r['age_bin']} {g3(r['value'])}{interval} (headline {g3(r['headline_value'])})")
    return "; ".join(parts)


LAUNCH_TITLES = {"no_own_uploader": "without children from the parent's own uploader", "no_first_week": "without the parent's first 7 days"}
LAUNCH_WHAT = {"no_own_uploader": "A child counts as the parent's own when it was uploaded by the same account; those hits leave the numerator and the "
                                  "exposure stays.",
               "no_first_week": "The age bins younger than 7 days (0-1d, 1-3d and 3-7d) leave hits and exposure; the other bins are refitted, with "
                                "the reference bin 30-60d unchanged."}


def launch_failures(checks, ran, versions):
    """The pooled rows of a launch check that have no estimate: 'check version (fit)' strings, with the reason."""
    out = []
    for check in LAUNCH_CHECKS:
        if check not in ran:
            continue
        for v in versions:
            for fit in aging.FITS:
                rows = check_cells(checks, v, "pooled", check, fit)
                if rows and all(empty(r["value"]) for r in rows):
                    out.append(f"{check} on {v} ({FIT_TEXT[fit]}): {rows[0]['fit_note'] or 'no estimate'}")
    return out


def launch_section(check, numbers, checks, versions):
    """The section of one launch check on the pooled net: what it removes, the curve at a few bins, the degree cut and the fitted share."""
    lines = [f"## Check run: {LAUNCH_TITLES[check]}", "",
             "This is a check run beside the headline, not a result: the headline curve counts every child, launch activity included (D-03). "
             "No claim rule is applied to it. " + LAUNCH_WHAT[check], ""]
    removed = "; ".join(f"{v} {percent_text(number_of(numbers, v, 'pooled', check, 'share_removed', default=''))}" for v in versions)
    lines += [f"Share of the counted hits of the dated parents that the check removed: {removed}.", ""]
    changed = []
    for v in versions:
        for fit in aging.FITS:
            rows = check_cells(checks, v, "pooled", check, fit)
            if not rows:
                continue
            first = rows[0]
            lines.append(f"- {v}, {FIT_TEXT[fit]}: {curve_text(rows, SHOWN_BINS)}. Fitted on {count_text(first['n_hits'])} hits "
                         f"({percent_text(first['hit_share'])} of the dated parents' edges), k_trunc {count_text(first['k_trunc'])}; the headline "
                         f"has k_trunc {count_text(first['headline_k_trunc'])} and {percent_text(first['headline_hit_share'])}.")
            if not empty(first["k_trunc"]) and not empty(first["headline_k_trunc"]) and round(float(first["k_trunc"])) != round(float(first["headline_k_trunc"])):
                changed.append(f"{v} ({FIT_TEXT[fit]}): {count_text(first['k_trunc'])} against {count_text(first['headline_k_trunc'])}")
    lines += ["", ("The degree cut k_trunc of the check run differs from the headline's on " + "; ".join(changed) + ", so the two curves are fitted on "
                   "different parent-moments there." if changed else
                   "The degree cut k_trunc of the check run is the headline's on every version and fit.")
              + (" The fitted share of the edges is smaller than the headline's: the removed hits leave the numerator and the pool of "
                 "edges stays." if check == "no_own_uploader" else ""), ""]
    return lines


def bases_section(numbers, checks, versions):
    """The matched-base rows of the own-uploader check: the curve at the first and last bin, the models left out and the degeneracy of the intervals."""
    lines = ["### Matched bases", "",
             "The four matched base models have a row for this check on the five-bin grid of aging_groups.csv (0-30d, 30-90d, 90-180d, "
             "180-365d, 365d+; reference 30-90d), in the first 25 calendar months of each base unit, flagged wide. They are described and "
             "never tested: a base row rests on one base model, its instruct pair and their descendants.", ""]
    flagged, left_out, thin, cut_changed, shares = [], {}, [], [], []
    for v in versions:
        for group in BASE_GROUPS:
            parts = []
            share = number_of(numbers, v, group, "no_own_uploader", "share_removed", default="")
            if not empty(share):
                shares.append(float(share))
            for fit in aging.FITS:
                rows = check_cells(checks, v, group, "no_own_uploader", fit)
                if not rows:
                    continue
                if all(empty(r["value"]) for r in rows):
                    parts.append(f"{FIT_TEXT[fit]} n/a ({rows[0]['fit_note'] or 'no estimate'})")
                    thin.append(f"{v} {group.replace('base:', '')} ({FIT_TEXT[fit]})")
                else:
                    parts.append(f"{FIT_TEXT[fit]}: {curve_text(rows, SHOWN_COARSE)}")
                if not empty(rows[0]["k_trunc"]) and not empty(rows[0]["headline_k_trunc"]) \
                        and round(float(rows[0]["k_trunc"])) != round(float(rows[0]["headline_k_trunc"])):
                    cut_changed.append(f"{v} {group.replace('base:', '')} ({FIT_TEXT[fit]}): {count_text(rows[0]['k_trunc'])} against "
                                       f"{count_text(rows[0]['headline_k_trunc'])}")
                series = f"no_own_uploader:{fit}"
                if number_of(numbers, v, group, series, "interval_degenerate", default="False") == "True":
                    flagged.append(f"{v} {group.replace('base:', '')} ({FIT_TEXT[fit]})")
                gone = number_of(numbers, v, group, series, "left_out", default="")
                if gone:
                    left_out.setdefault(group.replace("base:", ""), set()).add(gone)
            lines.append(f"- {v}, {group.replace('base:', '')}: " + "; ".join(parts) + ".")
    lines.append("")
    if shares:
        lines += [f"The check removed {min(shares):.1%} to {max(shares):.1%} of the counted hits of a base row. "
                  + ("The degree cut k_trunc differs from the headline's on " + "; ".join(cut_changed) + "." if cut_changed else
                     "The degree cut k_trunc is that of the headline base row (aging_groups.csv) on every row; the fitted share of the edges is "
                     "smaller, as for the pooled rows (the columns k_trunc, hit_share, headline_k_trunc and headline_hit_share hold both)."), ""]
    if left_out:
        lines += ["Models left out as delayed parents (their hits and exposure are not in these rows, as in aging_groups.csv): "
                  + "; ".join(f"{', '.join(sorted(models))} ({base})" for base, models in sorted(left_out.items())) + ".", ""]
    if flagged:
        lines += ["Some base intervals are degenerate: " + "; ".join(flagged) + ". A bootstrap over so few parents draws replicates without hits "
                  "or an interval of no width, so these rows are read as ranges and never as evidence.", ""]
    else:
        lines += ["No base interval is degenerate: none has zero width in a bin other than the reference bin, and fewer than 10% of the replicates "
                  "failed in every row. The base intervals are still wide and are read as ranges, not as evidence.", ""]
    return lines


def render_note(numbers, checks, ran=None):
    """aging_checks.md as text (LF line ends, final newline) from the numbers frame, the aging_checks table and the checks that were run.

    ran defaults to the checks that have rows. The first paragraph puts failures first and then says whether the claimed span changes
    with the fifth control; the checks that were not run are named (D-13).
    """
    ran = tuple(c for c in ALL_CHECKS if c in set(checks["check"])) if ran is None else tuple(ran)
    versions = [v for v in load.VERSIONS if ((numbers["version"] == v) & (numbers["name"] == "claimed_span")).any()]
    if not versions:
        versions = [v for v in load.VERSIONS if (checks["version"] == v).any()]
    first = []
    failures = []
    for v in versions:
        for fit in aging.FITS:
            total = number_of(numbers, v, fit, SIGMA1, "n_seeds", default="")
            done = number_of(numbers, v, fit, SIGMA1, "n_converged", default="")
            if total != "" and done != "" and int(done) < int(total):
                failures.append(f"{v} ({FIT_TEXT[fit]}): {int(total) - int(done)} of {total}")
    if failures:
        first.append("Some networks of the fifth control did not converge: " + "; ".join(failures) + ".")
    missing_fits = launch_failures(checks, ran, versions)
    if missing_fits:
        first.append("Some check runs have no estimate: " + "; ".join(missing_fits) + ".")
    if CHECK_SIGMA1 in ran:
        removed = []
        for v in versions:
            for fit in aging.FITS:
                text = number_of(numbers, v, fit, "headline", "bins_removed")
                if text:
                    removed.append(f"{v} ({FIT_TEXT[fit]}): {bin_names(text)}")
        if removed:
            first.append("The fifth control, M2 at sigma 1, removes claimed bins: " + "; ".join(removed) + ".")
        else:
            first.append("The fifth control, M2 at sigma 1, removes no claimed bin on any version or fit: the claimed span is the one with "
                         "four controls.")
    launch = [c for c in LAUNCH_CHECKS if c in ran]
    if launch:
        first.append("The launch check runs are shown beside the headline curve and carry no claim: " + " and ".join(LAUNCH_TITLES[c] for c in launch) + ".")
    missing = [c for c in ALL_CHECKS if c not in ran]
    lines = ["# Checks of the aging claim (cut list)", "", " ".join(first), ""]
    if CHECK_SIGMA1 in ran:
        lines += ["## The fifth control: M2 at sigma 1", ""] + sigma1_section(numbers, versions)
    for check in launch:
        lines += [""] + launch_section(check, numbers, checks, versions)
        if check == "no_own_uploader":
            lines += bases_section(numbers, checks, versions)
    reasons = []
    if CHECK_SIGMA1 in ran:
        reasons.append("sigma1: a simulated network carries no matched-base subtrees, so there is no base row")
    if "no_first_week" in ran:
        reasons.append("no_first_week: the first bin of the five-bin grid of the matched bases ends at 30 days, so the first 7 days lie inside it "
                       "and the check cannot be cut on that grid")
    if reasons:
        lines += ["", "## Where a matched base has no row", "", "; ".join(reasons) + ".", ""]
    if missing:
        lines += ["", "## Checks that were not run", "", "Cut-list checks not run in this run (D-13): "
                  + "; ".join(f"{c} ({NOT_RUN[c]})" for c in missing) + ". A check that was not run is not a result.", ""]
    lines += ["## Run", "", "`python rq2_growth/aging_checks.py`, then `python rq2_growth/aging.py --note`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- inputs (the committed results of plan 07-09)
def read_text_table(name):
    path = load.results_dir(RQ) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run rq2_growth/aging.py first (plan 07-09)")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def to_float(series):
    return pd.to_numeric(series.replace("", np.nan), errors="coerce").to_numpy(np.float64)


def read_inputs(versions, provisional, with_groups=False):
    """{"curve", "controls", "numbers"} of plan 07-09 and, with with_groups, "groups" (aging_groups.csv of plan 07-13), as text frames.

    ValueError for a provisional or short input when the run is final: a check of the final claim reads the final curve (not
    provisional, 20 seeds per control) and the final base rows (not provisional).
    """
    inputs = {"curve": read_text_table("aging_curve.csv"), "controls": read_text_table("aging_controls.csv"),
              "numbers": read_text_table("numbers_aging.csv")}
    if with_groups:
        inputs["groups"] = read_text_table("aging_groups.csv").rename(columns={"k_trunc": "k_trunc_head", "hit_share": "hit_share_head"})
        if not provisional and (inputs["groups"]["provisional"] == "True").any():
            raise ValueError("aging_groups.csv is provisional: rerun rq2_growth/aging_groups.py in full (a check of the final base rows reads them)")
        for version in versions:
            if not set(BASE_GROUPS) <= set(inputs["groups"].loc[inputs["groups"]["version"] == version, "group"]):
                raise ValueError(f"aging_groups.csv has no base rows for {version}: run rq2_growth/aging_groups.py (plan 07-13)")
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


def headline_cut(inputs, version, fit):
    """(k_trunc, hit_share) of the headline fit of a version, from numbers_aging.csv (floats; NaN when empty)."""
    flat = inputs["numbers"]
    out = []
    for name in ("k_trunc", "hit_share"):
        rows = flat[(flat["version"] == version) & (flat["family"] == fit) & (flat["series"] == "headline") & (flat["name"] == name)]
        if len(rows) != 1:
            raise ValueError(f"numbers_aging.csv has {len(rows)} rows for {version} {fit} headline {name}")
        out.append(to_float(rows["value"])[0])
    return tuple(out)


def group_rows_of(inputs, version, group, fit):
    """The five rows of a matched base of aging_groups.csv (headline of the own-uploader check), in bin order."""
    frame = inputs["groups"]
    part = frame[(frame["version"] == version) & (frame["group"] == group) & (frame["fit"] == fit)].copy()
    part["bin"] = part["bin"].astype(int)
    part = part.sort_values("bin")
    if list(part["bin"]) != list(range(len(COARSE_LABELS))):
        raise ValueError(f"aging_groups.csv: {version} {group} {fit} does not have the {len(COARSE_LABELS)} bins of the five-bin grid")
    return part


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


def pooled_task(spec):
    """One (version, launch check) on the pooled net: both fits of the check row, the point and spec['reps'] replicates. Key: fits."""
    version, check, reps = spec["version"], spec["check"], spec["reps"]
    net, rep, ctx, ages = aging.real_context(version, spec["start"], spec["end"])
    head = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    rd = launch_row(check, net, rep, ctx, ages)
    n_bins = ages["n_bins"]
    table = None if rd["fit_note"] else agefit.prepare(rd, n_bins)
    fits = {}
    for name, beta in FIT_BETA:
        point = agefit.fit(table, beta=beta) if table is not None else None
        has = point is not None and not point["fit_note"]
        limits = agefit.summarise(point, agefit.replicates(ctx, rd, n_bins, point, reps, beta=beta)) if has and reps else None
        fits[name] = {"point": point if has else None, "limits": limits, "fit_note": rd["fit_note"] if point is None else point["fit_note"]}
        print(f"note: {version} {check} {name}: " + (f"a = {point['a']:.4g}, beta = {point['beta']:.4g}, " if has else f"no estimate ({fits[name]['fit_note']}), ")
              + f"{rd['n_hits']:,} hits, k_trunc {rd['k_trunc']}, {removed_share(head, rd):.1%} of the counted hits left out", flush=True)
    return {"fits": fits, "rd": aging.brief(rd), "share_removed": removed_share(head, rd)}


def bases_task(spec):
    """One version, the own-uploader check of the four matched bases on the five-bin grid (aging_groups.group_row with the hit mask). Key: bases."""
    version, start, end, reps = spec["version"], spec["start"], spec["end"], spec["reps"]
    net = load.load_net(version, families=params.FAMILIES)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ctx, ages = agefit.age_context(net, rep, bounds, months, version, aging_groups.NET_KEY, edges_days=aging_groups.COARSE_EDGES)
    drop = own_uploader_hits(net, ctx)
    out = {}
    for group, mask, window, calendar in aging_groups.base_units(net, rep, bounds, months):
        head = agefit.age_row(ctx, ages, node_mask=mask, calendar_mask=calendar)
        done = aging_groups.group_row(ctx, ages, mask, COARSE_REF_BIN, reps, calendar_mask=calendar, hit_mask=~drop)
        out[group] = {"done": done, "share_removed": removed_share(head, done["rd"])}
        joint = done["fits"]["joint"]
        print(f"note: {version} {group} no_own_uploader: {done['rd']['n_hits']:,} hits, k_trunc {done['rd']['k_trunc']}, "
              f"{out[group]['share_removed']:.1%} of the counted hits left out; joint "
              + (f"beta = {joint['point']['beta']:.4g}" if joint["point"] else f"n/a ({joint['fit_note']})"), flush=True)
        gc.collect()
    return {"bases": out}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = {"sigma1": sigma1_task, "pooled": pooled_task, "bases": bases_task}[spec["kind"]](spec)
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


def sigma1_block(inputs, version, fit, runs, provisional):
    """(rows, numbers) of the fifth control for one (version, fit): the claim with four and with five controls, checked against the file's four."""
    real, four_file, _ = curve_of(inputs, version, "headline", fit)
    allp, _, _ = curve_of(inputs, version, "all_parents", fit)
    matrices = control_matrices(inputs, version, fit)
    sigma1 = np.vstack([aging.round8(r["fits"][fit]["values"]) for r in runs])
    out = claims(real, allp, matrices, sigma1)
    if out["four"] != four_file:
        raise ValueError(f"{version} {fit}: the claim with four controls recomputed from aging_controls.csv differs from the claim column "
                         "of aging_curve.csv")
    out.update(real=real, four_file=four_file)
    numbers = claim_numbers(version, fit, out) + [(version, fit, SIGMA1, "n_seeds", len(runs)),
                                                   (version, fit, SIGMA1, "n_converged", sum(r["fits"][fit]["converged"] for r in runs))]
    print(f"note: {version} {fit}: aging claimed {age_claim.claimed_span(out['five'], EDGES_LO_DAYS)} with five controls "
          f"(bins {age_claim.claimed_bins(out['five'])}); removed by the fifth control: {bins_text(out['removed']) or 'none'}; "
          f"not below every seed: {bins_text(out['not_every_seed']) or 'none'}", flush=True)
    return sigma1_rows(version, fit, out, runs, provisional), numbers


def check_rows(version, group, check, fit, labels, one, head_values, head_cut, provisional, wide=False):
    """The aging_checks.csv rows of one launch check, (version, group, fit): one dict per bin.

    one: {"point", "limits", "fit_note"} of the fit (point None: no estimate, empty values), plus "rd" (the brief row_data of the check);
    head_values: the headline value of every bin; head_cut: (k_trunc, hit_share) of the headline fit. The claim columns stay empty.
    """
    n = len(labels)
    point, limits, rd = one["point"], one["limits"], one["rd"]
    values = np.asarray(point["values"], np.float64) if point else np.full(n, NAN)
    lo = np.asarray(limits["values_lo"], np.float64) if limits else np.full(n, NAN)
    hi = np.asarray(limits["values_hi"], np.float64) if limits else np.full(n, NAN)
    k_trunc = NAN if rd["k_trunc"] is None else float(rd["k_trunc"])
    rows = []
    for b in range(n):
        rows.append({"version": version, "group": group, "check": check, "fit": fit, "bin": b, "age_bin": labels[b], "value": values[b],
                     "lo": lo[b], "hi": hi[b], "headline_value": head_values[b], "claim_four": "", "claim_five": "",
                     "n_hits": float(rd["n_hits"]), "k_trunc": k_trunc, "hit_share": rd["hit_share"], "seed_min": NAN,
                     "headline_k_trunc": head_cut[0], "headline_hit_share": head_cut[1],
                     "n_boot": limits["n_boot"] if limits else 0, "n_boot_failed": limits["n_boot_failed"] if limits else 0,
                     "fit_note": one["fit_note"], "wide": wide, "provisional": provisional})
    return rows


def degenerate(rows, ref_bin):
    """True when a base interval is degenerate: zero width in a bin other than the reference bin, or at least DEGENERATE_FAILED_SHARE of its replicates failed."""
    boot = int(rows[0]["n_boot"])
    if boot == 0:
        return False
    if int(rows[0]["n_boot_failed"]) / boot >= DEGENERATE_FAILED_SHARE:
        return True
    return any(np.isfinite(r["lo"]) and r["lo"] == r["hi"] for r in rows if r["bin"] != ref_bin)


def check_numbers(version, group, check, fit, rows, ref_bin, base=False):
    """The numbers of one launch check row: (version, family = group, series = check:fit, name, value) tuples."""
    series = f"{check}:{fit}"
    first = rows[0]
    out = [(version, group, series, "n_hits", first["n_hits"]), (version, group, series, "k_trunc", first["k_trunc"]),
           (version, group, series, "hit_share", first["hit_share"]), (version, group, series, "headline_k_trunc", first["headline_k_trunc"]),
           (version, group, series, "headline_hit_share", first["headline_hit_share"]), (version, group, series, "n_boot", first["n_boot"]),
           (version, group, series, "n_boot_failed", first["n_boot_failed"]), (version, group, series, "has_estimate", bool(np.isfinite(
               [r["value"] for r in rows]).any()))]
    if base:
        out.append((version, group, series, "interval_degenerate", degenerate(rows, ref_bin)))
    return out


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
        inputs = read_inputs(versions, args.provisional, with_groups="no_own_uploader" in checks)
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
        settings = {v: control_nets.control_settings(v) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.seeds} seeds of the fifth control, {args.reps} replicates of a check run"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    for version in versions:
        print(f"note: {version}: {SIGMA1} with a = {settings[version]['a']:.8g}, lognormal sigma = {control_nets.SIGMA1:g} "
              f"(measured {settings[version]['sigma']:.4g})", flush=True)

    # (b) the tasks, collected by key and assembled in order, so the output does not depend on --max-workers
    seeds = list(control_nets.CONTROL_SEEDS[:args.seeds])
    seed_chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("sigma1", v, j) for v in versions for j in range(len(seed_chunks))] if CHECK_SIGMA1 in checks else []
    keys += [("pooled", v, c) for c in LAUNCH_CHECKS if c in checks for v in versions]
    keys += [("bases", v) for v in versions] if "no_own_uploader" in checks else []
    results, key = {}, keys[0] if keys else None
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "start": start, "end": end, "reps": args.reps}
            if key[0] == "sigma1":
                spec.update(seeds=seed_chunks[key[2]], settings=settings[key[1]])
            elif key[0] == "pooled":
                spec.update(check=key[2])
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
            if CHECK_SIGMA1 in checks:
                runs = [run for j in range(len(seed_chunks)) for run in results[("sigma1", version, j)]["runs"]]
                for fit, _ in FIT_BETA:
                    sigma_rows, sigma_numbers = sigma1_block(inputs, version, fit, runs, bool(args.provisional))
                    rows += sigma_rows
                    numbers += sigma_numbers
            for check in LAUNCH_CHECKS:
                if check not in checks:
                    continue
                done = results[("pooled", version, check)]
                numbers.append((version, "pooled", check, "share_removed", done["share_removed"]))
                for fit, _ in FIT_BETA:
                    real, _, _ = curve_of(inputs, version, "headline", fit)
                    one = {**done["fits"][fit], "rd": done["rd"]}
                    mine = check_rows(version, "pooled", check, fit, LABELS, one, real, headline_cut(inputs, version, fit), bool(args.provisional))
                    rows += mine
                    numbers += check_numbers(version, "pooled", check, fit, mine, REF_BIN)
            if "no_own_uploader" in checks:
                for group in BASE_GROUPS:
                    unit = results[("bases", version)]["bases"][group]
                    numbers.append((version, group, "no_own_uploader", "share_removed", unit["share_removed"]))
                    for fit, _ in FIT_BETA:
                        head = group_rows_of(inputs, version, group, fit)
                        one = {**unit["done"]["fits"][fit], "rd": unit["done"]["rd"]}
                        cut = (float(head["k_trunc_head"].iloc[0]) if head["k_trunc_head"].iloc[0] != "" else NAN,
                               float(head["hit_share_head"].iloc[0]) if head["hit_share_head"].iloc[0] != "" else NAN)
                        mine = check_rows(version, group, "no_own_uploader", fit, COARSE_LABELS, one, to_float(head["value"]), cut,
                                          bool(args.provisional), wide=True)
                        rows += mine
                        numbers += check_numbers(version, group, "no_own_uploader", fit, mine, COARSE_REF_BIN, base=True)
                        numbers.append((version, group, f"no_own_uploader:{fit}", "left_out", head["left_out"].iloc[0]))
                        numbers.append((version, group, f"no_own_uploader:{fit}", "n_parents_reference_bin", int(unit["done"]["parents_bin"][COARSE_REF_BIN])))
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
