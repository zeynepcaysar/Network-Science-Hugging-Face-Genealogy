"""The aging note aging.md, rendered from committed tables only (AGE-01; plan 07-13, D-13, D-15, D-16).

`aging.py --note` calls render(); this module reads the files of results/rq2/ that the stages of the phase wrote, computes nothing
beyond counts, ranges and differences of what they hold, and returns the text. No estimator, no simulator, no network and no
data file is touched, so one pass of the stages in run order (aging, aging_recovery, aging_spread, aging_rule, aging_beta,
aging_groups, aging_checks when it was run) and then `aging.py --note` gives every byte again (Phase 9). Every number of the note
goes through Inputs.cell, Inputs.fact or Inputs.derived, which record it in a ledger with the file it came from; the test of the
note checks the text against that ledger. The wording stays with what the data are consistent with: no sentence says why models gain
children.

The first paragraph, in this order: a recovery check that did not pass (failed rows, or a failure that no row shows); a version on which M3 has no fitness to plant; the population
check (the age bins whose verdict changes when all parents are kept, as the control networks keep them, or that none does); the
fixed sentence FOUR_CONTROLS (FIVE_CONTROLS when results/rq2/aging_checks.csv exists, with the bins the fifth control removed); only
then the claimed span per version. aging_checks.csv is read with numbers_aging_checks.csv, whose rows are (version, family = fit,
series = headline) and the names claimed_span, claim_changed_bins and bins_removed (plan 07-10).

    text, ledger = aging_note.render(results_dir, declaration)    # NoteInputError names the first missing or provisional input
"""
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from rq2lib import aging_verdict
from rq2lib.note import count, g3, percent

VERSIONS = ("full", "no_swarm", "quant_collapsed")  # load.VERSIONS, spelled here so the note reads no data module
FITS = ("joint", "beta1")
CONTROLS = ("M0", "M1", "M2_measured", "gamma")
CONTROL_WORDS = {"M0": "M0", "M1": "M1", "M2_measured": "M2 at the measured strength", "gamma": "gamma (fitness without attachment)"}
SETTING_OF = {"joint": "step_joint", "beta1": "step_beta1"}  # the recovery setting that plants the curve of each fit
CHECK_ROWS = ("headline", "all_parents", "k_ge_1", "first_bin_reference")
SHOWN_BINS = (0, 4, 6, 8, 11)  # the bins of the short curve per version
YOUNG_BINS = 3  # the bins younger than 7 days, where the planted step curve is hardest to recover and the month-factor bias is largest
NEAR_ONE = (0.8, 1.25)  # the range in which the seeds of M0 and M1 "stay near one"
NOT_CLOSE_RATIO = 2  # "not close on phi": the phi of the real network is below half of both simulated means, on every version
RECOVERY_FILE = "numbers_aging_recovery.csv"
MONTH_BIAS_FILE = "numbers_aging_month_bias.csv"  # what a refit with one factor per UTC day moves in the headline curve (aging_month_bias.py)
STEP_SETTINGS = ("step_beta1", "step_joint")
FIT_WORDS = {"joint": "joint fit", "beta1": "beta = 1 fit"}
PASS_RULE_DECISION = "13 Dec 2026"  # the day the owner decided to change the pass rule of the recovery check
STEP_CHOICE_DECISION = "19 Dec 2026"  # the day the owner chose the step of the recovery check, after a probe of coarser steps
RECOVERY_HEADING = "Recovery of planted curves, judged against the estimator's value without noise"  # the section on the synthetic networks
TABLE_INPUTS = ("numbers_aging.csv", "aging_curve.csv", "aging_parametric.csv", RECOVERY_FILE, "aging_recovery.csv",
                "numbers_aging_rule.csv", "aging_rule.csv", "aging_fitness.csv", "numbers_aging_spread.csv", "numbers_aging_beta.csv",
                "aging_groups.csv", "numbers_aging_groups.csv", MONTH_BIAS_FILE)
INPUTS = TABLE_INPUTS + tuple(f"params_{v}.csv" for v in VERSIONS)
CHECK_INPUTS = ("aging_checks.csv", "numbers_aging_checks.csv")  # read only when aging_checks.csv exists

FOUR_CONTROLS = ("The claim rests on four networks grown without aging. The fifth, with stronger fitness than we measured, is "
                 "cut-list work and is not part of it.")
FIVE_CONTROLS = "The claim rests on all five networks grown without aging, the fifth having stronger fitness than we measured."
FAMILIES_OPEN = ("The family rows were not run for this note. They are open for Phase 9: the code that would run them is "
                 "aging_groups.py with its default groups.")
NO_GROUP_CLAIM = ("No group row carries a claim that models age. The networks grown without aging are pooled networks, so a group is "
                  "described here and not tested, and Phase 8 reads the pooled parameter files only.")
CUT_LIST = ("Cut-list work that this note does not depend on: the control with stronger fitness than we measured and the two check "
            "runs of the curve without launch activity (aging_checks.md), the count of unsloth mirrors (unsloth_mirrors.md), the "
            "smaller releases (release_small.md), and the family rows of the hub and spread blocks (hub_families.md and "
            "aging_spread_families.md). Each of them exists only if it was run. When aging_checks.csv exists, this note states the "
            "claim on five controls instead of four; no other cut-list file changes it.")
FITNESS_TESTS = ("These are two different tests. The rule of the first reads networks in which age is not in the kernel; the second "
                 "puts age in the kernel. The second is a secondary reading, it has no label, and it does not change the agreed "
                 "sentence.")
SECOND_LIMIT = ("The aging of these simulated networks is the same for every degree and uses the twelve age bins of the estimator, so "
                "neither test can show whether aging that differs by degree would read as fitness.")
HEADLINE_KERNEL = "The Phase 5 kernel stays the headline kernel; the joint beta is a second reading, with age in the model."
NOT_AVERAGED = "The curve is an average over degrees: one value per age bin for every parent, whatever its number of children."


class NoteInputError(Exception):
    """A missing or provisional input; the message names the file."""


class Inputs:
    """The committed tables of results/rq2/ as text frames, and the ledger of every number put into the note."""

    def __init__(self, results):
        self.results = Path(results)
        self.frames = {}
        self.ledger = []  # (file, what, text)
        names = list(INPUTS)
        if (self.results / CHECK_INPUTS[0]).exists():
            names += list(CHECK_INPUTS)
        self.with_checks = len(names) > len(INPUTS)
        for name in names:
            path = self.results / name
            if not path.is_file():
                raise NoteInputError(f"{name} is not in {self.results}: run the stage that writes it")
            try:
                frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
            except (ValueError, pd.errors.ParserError) as e:
                raise NoteInputError(f"{name} cannot be read: {e}") from e
            if self._provisional(frame):
                raise NoteInputError(f"{name} is marked provisional; rerun the stage in full")
            self.frames[name] = frame
        if self.with_checks:
            checks = self.frames["aging_checks.csv"]
            if "check" not in checks.columns or "sigma1" not in set(checks["check"]):
                raise NoteInputError("aging_checks.csv has no sigma1 rows: the fifth control was not run, so the claim on five controls "
                                     "cannot be stated")

    @staticmethod
    def _provisional(frame):
        if "provisional" in frame.columns:
            values = frame["provisional"]
        elif {"name", "value"} <= set(frame.columns):
            values = frame.loc[frame["name"] == "provisional", "value"]
        else:
            return False
        return any(v == "True" for v in values)

    # ---- the ledger
    def put(self, file, what, text):
        self.ledger.append((file, what, text))
        return text

    def derived(self, files, what, value, fmt=g3):
        """A number computed from the named files (a count, a range end, a difference); recorded as such."""
        return self.put("+".join(files) if not isinstance(files, str) else files, f"derived: {what}", fmt(value))

    def fact(self, file, what, text):
        """Text that is part of a table, such as an age-bin label, a model name or an estimator name."""
        return self.put(file, what, str(text))

    # ---- reading
    def rows(self, file, **where):
        frame = self.frames[file]
        keep = pd.Series(True, index=frame.index)
        for column, value in where.items():
            keep &= frame[column] == str(value)
        return frame[keep]

    def raw(self, file, column, **where):
        rows = self.rows(file, **where)
        if len(rows) != 1:
            raise NoteInputError(f"{file}: {len(rows)} rows for {where}, expected one")
        return rows[column].iloc[0]

    def cell(self, file, column, fmt=g3, **where):
        """One cell of a table, formatted and recorded; 'n/a' for an empty cell."""
        text = self.raw(file, column, **where)
        if text == "":
            return "n/a"
        return self.put(file, f"{column} {where}", fmt(text))

    def number(self, version, name, family="", series="", file="numbers_aging.csv"):
        rows = self.rows(file, version=version, family=family, series=series, name=name)
        if len(rows) != 1:
            raise NoteInputError(f"{file}: {len(rows)} rows for version={version!r} family={family!r} series={series!r} name={name!r}")
        return rows["value"].iloc[0]

    def figure(self, file, name, version="", family="", series="", fmt=g3):
        return self.put(file, name, fmt(self.number(version, name, family, series, file)))


def join(items):
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def finite_range(values):
    """(lowest, highest, number of values that are not finite) of a list of numbers; None for both ends when no value is finite."""
    finite = [v for v in values if math.isfinite(v)]
    return (min(finite) if finite else None, max(finite) if finite else None, len(values) - len(finite))


def number_text(n):
    return count(n)


def labels(curve):
    """age_bin label by bin number, from the headline joint rows of one version."""
    return {int(b): a for b, a in zip(curve["bin"], curve["age_bin"])}


def curve_of(inputs, version, row, fit):
    frame = inputs.rows("aging_curve.csv", version=version, row=row, fit=fit).copy()
    for column in frame.columns:
        if column not in ("version", "row", "fit", "age_bin", "claim"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("bin").reset_index(drop=True)


def bin_list(numbers_text):
    """The bins of a 'a;b;c' text (claim_changed_bins, bins_removed), as ints; empty for ''."""
    return [int(part) for part in numbers_text.split(";") if part != ""]


# ---------------------------------------------------------------- the facts, computed from the tables
def claim_state(inputs):
    """{(version, fit): {'span', 'bins' (set, the claim as stated), 'changed' (list), 'removed' (list), 'headline_bins' (the four-control claim)}}."""
    out = {}
    for version in VERSIONS:
        for fit in FITS:
            head = curve_of(inputs, version, "headline", fit)
            four = {int(b) for b, c in zip(head["bin"], head["claim"]) if c == "True"}
            if inputs.with_checks:
                file = "numbers_aging_checks.csv"
                span = inputs.put(file, f"claimed_span {version} {fit}", inputs.number(version, "claimed_span", fit, "headline", file))
                changed = bin_list(inputs.number(version, "claim_changed_bins", fit, "headline", file))
                removed = bin_list(inputs.number(version, "bins_removed", fit, "headline", file))
            else:
                file = "numbers_aging.csv"
                span = inputs.put(file, f"claimed_span {version} {fit}", inputs.number(version, "claimed_span", fit, "headline", file))
                changed = bin_list(inputs.number(version, "claim_changed_bins", fit, "headline", file))
                removed = []
            out[(version, fit)] = {"span": span, "bins": four - set(removed), "changed": changed, "removed": removed, "four": four,
                                   "head": head}
    return out


def stage_passes(inputs):
    """The verdict of the recovery stage (stage_passes of numbers_aging_recovery.csv) as a bool; NoteInputError when the row is missing or is
    not 1, 0, True or False. Every sentence of the note on how the recovery came out follows this verdict, never the counts of rows alone: a
    stage fails on a network without an estimate, a flagged quantity or a miss count with every row marked passed."""
    rows = inputs.rows(RECOVERY_FILE, version="", family="", series="", name="stage_passes")
    if len(rows) != 1:
        raise NoteInputError(f"{RECOVERY_FILE} has no stage_passes row, so it does not say whether the check passed - run aging_recovery.py again")
    text = rows["value"].iloc[0]
    if text in ("1", "True"):
        return True
    if text in ("0", "False"):
        return False
    raise NoteInputError(f"{RECOVERY_FILE}: stage_passes is {text!r}, not 1 or 0")


def rows_failed(rec):
    """True when the counts of recovery_facts show a failure: a group that did not pass or an asserted row marked failed."""
    return rec["n_passed"] < rec["n_checks"] or rec["n_rows_failed"] > 0


def unshown_failure(inputs):
    """What the numbers file counts when the stage failed and no row is marked failed, as the end of 'no row is marked failed, but ...': a
    quantity flagged by the guard and a miss count over its bound are in the numbers; when neither is, what is left of the stage's rule is a
    network without a usable estimate or a quantity without a row in the tolerance table."""
    value = lambda name: float(inputs.number("", name, file=RECOVERY_FILE))
    causes = []
    if value("n_bias_flags") > 0:
        causes.append("a quantity flagged by the guard")
    if value("n_tol_misses") > value("tol_miss_bound"):
        causes.append("more tolerance misses than the bound allows")
    if value("n_interval_misses") > value("interval_miss_bound"):
        causes.append("more interval misses than the bound allows")
    if causes:
        return f"the numbers file counts {join(causes)}"
    return ("the numbers file counts no flagged quantity and no miss count over its bound, which leaves a network without a usable estimate "
            "or a quantity without a row in the tolerance table")


def recovery_facts(inputs):
    """The outcome of the planted-curve recovery: the verdict of the stage, counts of groups, of the planted shape parameters, of the step
    bins and of the asserted rows marked failed, and, for a stage that failed with no row marked failed, what the numbers file counts
    (failure_reason).

    NoteInputError when the stage passed and a group or an asserted row failed: the table and the numbers file are not of one run.
    """
    n_checks = int(inputs.number("", "n_checks", file=RECOVERY_FILE))
    n_passed = int(inputs.number("", "n_checks_passed", file=RECOVERY_FILE))
    passes = stage_passes(inputs)
    rec = inputs.frames["aging_recovery.csv"]
    asserted = rec[rec["role"] == "asserted"]
    shape = asserted[asserted["quantity"].isin(("tau", "nu", "beta"))]
    n_bins, n_failed, n_young = step_failures(rec)
    facts = {"n_checks": n_checks, "n_passed": n_passed, "n_shape": len(shape), "n_shape_ok": int((shape["passed"] == "True").sum()),
             "n_bins": n_bins, "n_bins_failed": n_failed, "n_young_failed": n_young, "n_rows_failed": int((asserted["passed"] != "True").sum()),
             "stage_passes": passes, "failure_reason": ""}
    if passes and rows_failed(facts):
        raise NoteInputError(f"stage_passes of {RECOVERY_FILE} says the stage passed, but aging_recovery.csv has {facts['n_rows_failed']} failed "
                             f"asserted rows and the numbers file counts {n_passed} of {n_checks} groups passed - the files are not of one run")
    if not passes and not rows_failed(facts):
        facts["failure_reason"] = unshown_failure(inputs)
    return facts


def step_failures(rec):
    """(bins checked, bins failed, young bins failed) of the asserted step-curve bins of an aging_recovery.csv frame read as text."""
    asserted = rec[rec["role"] == "asserted"]
    steps = asserted[asserted["quantity"] == "bin"]
    failed = steps[steps["passed"] != "True"]
    young = failed[failed["bin"].astype(float) < YOUNG_BINS]
    return len(steps), len(failed), len(young)


def recovery_error(inputs, version, fit, bin_number):
    """Mean error of the step value of one bin over the asserted seeds of the recovery setting of the fit, against the weighted bin
    average of the planted curve (estimate minus bin_average): the planted curve a claimed bin is compared with, as before the recovery
    check judged a bin against what the estimator returns without noise (the column planted)."""
    rec = inputs.frames["aging_recovery.csv"]
    rows = rec[(rec["role"] == "asserted") & (rec["setting"] == SETTING_OF[fit]) & (rec["quantity"] == "bin") & (rec["version"] == version)]
    rows = rows[rows["bin"].astype(float) == bin_number]
    if not len(rows):
        return None
    return float((pd.to_numeric(rows["estimate"]) - pd.to_numeric(rows["bin_average"])).mean())


def point_not_interval(inputs, state):
    """Claimed bins whose real 95% upper limit is not below the 2.5 percentile of every control: the claim compares the point value."""
    found = []
    for (version, fit), s in state.items():
        head = s["head"]
        for _, r in head.iterrows():
            b = int(r["bin"])
            if b not in s["bins"]:
                continue
            lows = {c: float(r[f"{c}_lo"]) for c in CONTROLS}
            lowest = min(lows.values())
            if float(r["hi"]) >= lowest:
                found.append({"version": version, "fit": fit, "bin": b, "label": r["age_bin"], "value": float(r["value"]),
                              "hi": float(r["hi"]), "lowest": lowest, "closest": min(lows, key=lows.get),
                              "margin": lowest - float(r["value"]), "error": recovery_error(inputs, version, fit, b)})
    return found


def closest_controls(state, ref):
    """Per (version, fit): Counter of the control with the lowest 2.5 percentile in every bin of the claim, and in every bin left open."""
    out = {}
    for key, s in state.items():
        claimed, open_bins = Counter(), Counter()
        for _, r in s["head"].iterrows():
            b = int(r["bin"])
            if b <= ref:  # the reference bin and the younger bins carry no claim
                continue
            lows = {c: float(r[f"{c}_lo"]) for c in CONTROLS}
            (claimed if b in s["bins"] else open_bins)[min(lows, key=lows.get)] += 1
        out[key] = (claimed, open_bins)
    return out


def phase5_beta(inputs, version):
    rows = inputs.rows(f"params_{version}.csv", group="pooled", series="all", fit="headline")
    if len(rows) != 1:
        raise NoteInputError(f"params_{version}.csv: {len(rows)} rows for the pooled headline kernel, expected one")
    return rows.iloc[0]


# ---------------------------------------------------------------- the sections
def point_paragraphs(inputs, found):
    """The rule compares the point value, not the interval: the claimed bins whose upper limit is not below every control, with their margins."""
    out = []
    if found:
        lines = []
        for f in found:
            text = (f"{f['version']}, {'joint fit' if f['fit'] == 'joint' else 'beta = 1 fit'}, {inputs.fact('aging_curve.csv', 'age bin', f['label'])}: "
                    f"point {inputs.derived('aging_curve.csv', 'point', f['value'])}, upper limit {inputs.derived('aging_curve.csv', 'hi', f['hi'])}, "
                    f"lowest control {inputs.figure('numbers_aging.csv', 'claim_low_percentile')} percentile "
                    f"{inputs.derived('aging_curve.csv', 'lowest', f['lowest'])} "
                    f"({f['closest']}); the point lies {inputs.derived('aging_curve.csv', 'margin', f['margin'])} below it")
            if f["error"] is not None:
                err = inputs.derived("aging_recovery.csv", "mean recovery error", f["error"])
                if f["error"] < 0 and -f["error"] >= f["margin"]:
                    text += (f"; on planted step curves, at the recovery step, the estimate in this bin came back {err} from the planted bin "
                             "average (estimate minus bin average), which is more than the margin, so a bias of that size and sign would "
                             "remove it")
                else:
                    text += (f"; on planted step curves, at the recovery step, the estimate in this bin came back {err} from the planted bin "
                             "average (estimate minus bin average), which does not remove the margin")
            lines.append(text)
        out += ["The rule compares the real point value with the controls, not its interval. In these claimed bins the real upper "
                "limit is not below every control:", ""] + [f"- {line}" for line in lines] + ["",
                "These bins are claimed by the rule as it stands; the rule was not changed after seeing them.", ""]
    else:
        out += ["The rule compares the real point value with the controls, not its interval. In every claimed bin the real upper limit "
                "is also below every control.", ""]
    return out


def point_sentence(inputs, found):
    """One sentence for the first section: which claimed bins are close to the closest control, and where the figures are."""
    if not found:
        return "In every claimed bin the real upper limit is also below every control; the rule is spelled out under How it was decided."
    groups = {}
    for f in found:
        groups.setdefault((f["version"], f["fit"]), []).append(inputs.fact("aging_curve.csv", "age bin", f["label"]))
    parts = [f"{v} ({'joint fit' if fit == 'joint' else 'beta = 1 fit'}): {join(labels)}" for (v, fit), labels in groups.items()]
    n = inputs.derived("aging_curve.csv", "claimed bins close to a control", len(found), count)
    return (f"In {n} claimed {'bin' if len(found) == 1 else 'bins'} the real upper limit is not below the closest control, so the claim "
            f"there rests on the point value ({'; '.join(parts)}); the figures and the rule are under How it was decided.")


def first_section(inputs, state, rec, ref):
    out = ["## What was found", ""]
    ledger_file = "numbers_aging_recovery.csv+aging_recovery.csv"
    para = []
    if rows_failed(rec):
        para.append(
            f"The test on synthetic data failed: {inputs.derived(ledger_file, 'checks passed', rec['n_passed'], count)} of "
            f"{inputs.derived(ledger_file, 'checks', rec['n_checks'], count)} setting-and-seed groups passed. The planted decay time, the "
            f"planted power and the joint beta came back in {inputs.derived(ledger_file, 'shape checks passed', rec['n_shape_ok'], count)} of "
            f"{inputs.derived(ledger_file, 'shape checks', rec['n_shape'], count)} parameter checks. The planted step curve did not come back in "
            f"{inputs.derived(ledger_file, 'failed bins', rec['n_bins_failed'], count)} of "
            f"{inputs.derived(ledger_file, 'bins', rec['n_bins'], count)} age bins, and "
            f"{inputs.derived(ledger_file, 'failed young bins', rec['n_young_failed'], count)} of those lie in the three youngest bins, "
            "so no claim is made for them.")
    elif not rec["stage_passes"]:
        para.append("The test on synthetic data did not pass its count rule, although no setting-and-seed group failed and no row of its table "
                    f"is marked failed ({rec['failure_reason']}), so the planted curves are not shown to be recovered.")
    else:
        para.append(f"The test on synthetic data passed in all {inputs.derived(ledger_file, 'checks', rec['n_checks'], count)} setting-and-seed "
                    f"groups, on networks grown at 1/{step_divisor(inputs)} of the simulator's default step and judged against the value the "
                    "estimator returns on the planted curve without noise, not against the planted bin average. It does not show that the real "
                    "curve is right or that the planted bin averages came back.")
    flagged = [v for v in VERSIONS if inputs.number(v, "m3_without_fitness", "M3", "", "numbers_aging_beta.csv") == "True"]
    if flagged:
        import aging_beta  # the fixed sentence of the stage that grew these networks
        para.append(aging_beta.M3_WITHOUT_FITNESS.format(versions=join(flagged)))
    changed = [(v, fit, [state[(v, fit)]["head"].set_index("bin")["age_bin"][b] for b in state[(v, fit)]["changed"]])
               for v in VERSIONS for fit in FITS if state[(v, fit)]["changed"]]
    if changed:
        parts = [f"{v} ({'joint fit' if fit == 'joint' else 'beta = 1 fit'}): {join(inputs.fact('aging_curve.csv', 'age bin', b) for b in bins)}"
                 for v, fit, bins in changed]
        para.append("Keeping all parents, as the networks grown without aging do, changes the verdict in these age bins: "
                    + "; ".join(parts) + ".")
    else:
        para.append("Keeping all parents, as the networks grown without aging do, changes the verdict in no age bin on any version.")
    para.append(FIVE_CONTROLS if inputs.with_checks else FOUR_CONTROLS)
    if inputs.with_checks:
        parts = []
        for v in VERSIONS:
            for fit in FITS:
                s = state[(v, fit)]
                names = [inputs.fact("aging_curve.csv", "age bin", s["head"].set_index("bin")["age_bin"][b]) for b in s["removed"]]
                parts.append(f"{v} ({'joint fit' if fit == 'joint' else 'beta = 1 fit'}): " + (join(names) if names else "none"))
        para.append("Bins that the fifth control removed from the claim: " + "; ".join(parts) + ".")
    spans = "; ".join(f"{v} {state[(v, 'joint')]['span']}" for v in VERSIONS)
    para.append(f"With beta free (the joint fit) the rate at which a model gains children falls with its age faster than in every "
                f"network grown without aging, in these ages: {spans}.")
    out += [" ".join(para), ""]

    spans1 = "; ".join(f"{v} {state[(v, 'beta1')]['span']}" for v in VERSIONS)
    closest = closest_controls(state, ref)
    beta1_open = Counter()
    for v in VERSIONS:
        beta1_open.update(closest[(v, "beta1")][1])
    names1 = join(CONTROL_WORDS[c] for c in sorted(beta1_open)) if beta1_open else ""
    out += ["The claim depends on beta being free. With beta fixed at 1, the fit that M3 of Phase 8 reads, the claim "
            f"is smaller: {spans1}."
            + (f" In the age bins left open the control that comes closest is {names1}, which falls as far as the real "
               "curve or further, in the lower part of its seed range." if beta1_open else ""), ""]

    found = point_not_interval(inputs, state)
    out += [point_sentence(inputs, found), ""]

    out += ["Per version, the age curve at a few bins (relative to the reference bin; with bootstrap limits; the youngest bin carries "
            "launch activity and no claim) and the beta of the joint fit beside the beta of the Phase 5 kernel:", ""]
    for v in VERSIONS:
        head = state[(v, "joint")]["head"].set_index("bin")
        cells = []
        for b in SHOWN_BINS:
            r = head.loc[b]
            cells.append(f"{inputs.fact('aging_curve.csv', 'age bin', r['age_bin'])} {inputs.derived('aging_curve.csv', 'value', r['value'])} "
                         f"[{inputs.derived('aging_curve.csv', 'lo', r['lo'])}, {inputs.derived('aging_curve.csv', 'hi', r['hi'])}]")
        beta = inputs.figure("numbers_aging.csv", "beta", v, "joint", "headline")
        lo = inputs.figure("numbers_aging.csv", "beta_lo", v, "joint", "headline")
        hi = inputs.figure("numbers_aging.csv", "beta_hi", v, "joint", "headline")
        p5 = phase5_beta(inputs, v)
        p5text = (f"{inputs.put(f'params_{v}.csv', 'beta', g3(p5['beta']))} "
                  f"[{inputs.put(f'params_{v}.csv', 'beta_lo', g3(p5['beta_lo']))}, {inputs.put(f'params_{v}.csv', 'beta_hi', g3(p5['beta_hi']))}]")
        out.append(f"- {v}: {'; '.join(cells)}. Joint beta {beta} [{lo}, {hi}], Phase 5 beta {p5text}.")
    out += ["", HEADLINE_KERNEL, ""]
    return out


def decided_section(inputs, state, ref):
    ref_label = inputs.fact("aging_curve.csv", "reference age bin", state[("full", "joint")]["head"].set_index("bin")["age_bin"][ref])
    out = ["## How it was decided", "",
           f"A bin older than the reference bin ({ref_label}) is claimed where the real value lies below the "
           f"{inputs.figure('numbers_aging.csv', 'claim_low_percentile')} percentile of every control. A control is a network grown on the "
           f"observed arrivals of the version without aging, {inputs.figure('numbers_aging.csv', 'n_seeds', fmt=count)} seeds each, read "
           "by the same chain as the real network: "
           f"{join(CONTROL_WORDS[c] for c in CONTROLS)}. The rule was fixed and tested before the final run and was not changed after "
           "seeing a result. A claim says that the rate per model falls with age faster than in any of these networks; it does not "
           "say why.", ""]
    closest = closest_controls(state, ref)
    out.append("The control that comes closest, bin by bin:")
    out.append("")
    for fit in FITS:
        total = Counter()
        for v in VERSIONS:
            total.update(closest[(v, fit)][0])
        if not total:
            continue
        n_all = inputs.derived("aging_curve.csv", "claimed bins", sum(total.values()), count)
        parts = [f"{CONTROL_WORDS[c]} in {inputs.derived('aging_curve.csv', 'bins', n, count)}" for c, n in total.most_common()]
        out.append(f"- {'joint fit' if fit == 'joint' else 'beta = 1 fit'}: of {n_all} claimed bins on all versions, the closest is "
                   f"{join(parts)}.")
    joint = [(v, state[(v, "joint")]["head"]) for v in VERSIONS]
    near, m2 = [], []
    for v, head in joint:
        old = head[head["bin"].astype(int) > ref]
        near += [float(x) for c in ("M0", "M1") for col in (f"{c}_lo", f"{c}_hi") for x in old[col]]
        m2 += [float(x) for col in ("M2_measured_lo", "M2_measured_hi") for x in head[head["bin"].astype(int) == head["bin"].astype(int).max()][col]]
    near_lo, near_hi, near_missing = finite_range(near)
    m2_lo, m2_hi, m2_missing = finite_range(m2)
    shown = lambda what, value: inputs.derived("aging_curve.csv", what, value) if value is not None else "n/a"
    lost = lambda n: inputs.derived("aging_curve.csv", "missing seed values", n, count) + (" of the values is" if n == 1 else " of the values are") + " missing"
    if not near_missing and near_lo is not None and NEAR_ONE[0] <= near_lo and near_hi <= NEAR_ONE[1]:
        first = (f"M0 and M1 stay near one in every bin older than the reference: their seeds range from {shown('near-one low', near_lo)} "
                 f"to {shown('near-one high', near_hi)} in all these bins on all versions. ")
    else:
        first = (f"M0 and M1 are not shown to stay near one in every bin older than the reference: their seeds range from "
                 f"{shown('near-one low', near_lo)} to {shown('near-one high', near_hi)} in these bins on all versions"
                 + (f"; {lost(near_missing)}" if near_missing else "") + ". ")
    out += ["", first + f"M2 at the measured strength falls to {shown('M2 oldest low', m2_lo)} to {shown('M2 oldest high', m2_hi)} in the "
                "oldest bin" + (f" ({lost(m2_missing)})" if m2_missing else "") + ". The closest control is the one the real curve has "
                "to lie below.", ""]
    out += point_paragraphs(inputs, point_not_interval(inputs, state))
    return out


def fitness_section(inputs):
    rule_file = "numbers_aging_rule.csv"
    n_called = int(inputs.number("", "n_nofitness_called", file=rule_file))
    n_nets = int(inputs.number("", "n_nofitness_networks", file=rule_file))
    n_und = int(inputs.number("", "n_nofitness_undetermined", file=rule_file))
    triggered = inputs.number("", "verdict_triggered", file=rule_file) in ("1", "True")
    finding = aging_verdict.finding({"triggered": triggered, "n_networks": n_nets, "n_undetermined": n_und})
    out = ["## What it means for the fitness finding", "",
           f"The finding, agreed before any network was labelled: {inputs.put(rule_file, 'finding', finding)}. The rule called fitness in "
           f"{inputs.derived(rule_file, 'called', n_called, count)} of {inputs.derived(rule_file, 'networks', n_nets, count)} networks grown "
           f"with popularity and aging but without fitness; {inputs.derived(rule_file, 'undetermined', n_und, count)} were undetermined.", ""]
    fit = inputs.frames["aging_fitness.csv"]
    pooled = fit[fit["group"] == "pooled"]
    n_rows = len(pooled)
    above = pooled[(pooled["phi"].astype(float) > pooled["phi_null_max"].astype(float))
                   & (pooled["gain"].astype(float) > pooled["gain_null_max"].astype(float))]
    n_null = inputs.figure("numbers_aging_spread.csv", "n_seeds", fmt=count)
    phi_lo, phi_hi = pooled["phi"].astype(float).min(), pooled["phi"].astype(float).max()
    out += [f"A second reading puts age in the kernel. It was made on {inputs.derived('aging_fitness.csv', 'rows', n_rows, count)} rows "
            f"(three versions, two kernel fits). With age in the kernel, the phi and the held-out gain of the real network lie above "
            f"the largest value of all {n_null} networks grown without fitness in {inputs.derived('aging_fitness.csv', 'rows above', len(above), count)} "
            f"of the {n_rows} rows; its phi lies between "
            f"{inputs.derived('aging_fitness.csv', 'phi low', phi_lo)} and {inputs.derived('aging_fitness.csv', 'phi high', phi_hi)}.",
            "", FITNESS_TESTS, ""]
    rule = inputs.frames["aging_rule.csv"].copy()
    rule["phi"] = pd.to_numeric(rule["phi"])
    lines, far = [], True
    for v in VERSIONS:
        real = inputs.cell("aging_fitness.csv", "phi_plain", g3, version=v, group="pooled", kernel_fit="joint")
        means = [rule[(rule["version"] == v) & (rule["cell"] == cell)]["phi"].mean() for cell in ("pop_aging", "pop_fitness_aging")]
        nofit = inputs.derived("aging_rule.csv", "mean phi no fitness", means[0])
        withfit = inputs.derived("aging_rule.csv", "mean phi with fitness", means[1])
        lines.append(f"- {v}: no fitness {nofit}, with fitness {withfit}, real network {real}.")
        raw = inputs.raw("aging_fitness.csv", "phi_plain", version=v, group="pooled", kernel_fit="joint")
        far = far and raw != "" and float(raw) * NOT_CLOSE_RATIO < min(means)  # an empty or NaN phi claims no distance
    head = ("The first test has a limit. The networks it reads are not close to the real network on phi, the signal the rule reads "
            if far else "The signal the rule reads is phi ")
    if triggered:
        tail = (("So the test shows" if far else "The test shows") + " that aging of this kind can be read as fitness by the rule, not that "
                "the phi of the real network comes from aging.")
    else:
        tail = "The rule did not read fitness in the simulated networks."
    out += [head + "(mean phi of the simulated networks beside phi of the real network):", ""] + lines + ["", tail, "", SECOND_LIMIT, ""]
    sep = ", ".join(f"{v} {inputs.figure('numbers_aging.csv', 'separability_share', v, 'pooled')}" for v in VERSIONS)
    out += [f"For the real curve, the share of what age adds to the model of month and degree that one age profile accounts for is: "
            f"{sep}.", ""]
    beta = inputs.frames["numbers_aging_beta.csv"]
    n_cmp = inputs.figure("numbers_aging_beta.csv", "n_comparisons", fmt=count)
    n_hit = inputs.figure("numbers_aging_beta.csv", "n_hit", fmt=count)
    n_miss = inputs.figure("numbers_aging_beta.csv", "n_miss", fmt=count)
    own = beta[(beta["family"] == "joint") & (beta["series"] == "beta_joint") & (beta["name"] == "outcome")]
    n_own = inputs.derived("numbers_aging_beta.csv", "joint candidate hits on the joint beta", int((own["value"] == "0").sum()), count)
    out += [f"Growing networks from the fitted rows and reading beta on them as on the real network: of {n_cmp} comparisons, {n_hit} hit "
            f"and {n_miss} miss. {n_own} of the hits are the joint candidate returning the joint beta that was planted in it; that "
            "is the estimator giving back its own input, not independent support.", ""]
    return out


def recovery_sentence(rec):
    """What came back on the planted curves, from the counts of recovery_facts: the shape parameters, then the bins of the step curve.

    A pass is read under the count rule of the recovery stage: no more misses than chance allows, not every check. A stage that did not pass
    (stage_passes) with no group and no row failed is said not to have passed, whatever its bins show."""
    if not rec["stage_passes"] and not rows_failed(rec):
        return (f"The stage did not pass its count rule all the same: no row is marked failed, but {rec['failure_reason']}, so the shape "
                "parameters and the step curve are not shown to be recovered. The details are in aging_recovery.md.")
    if rec["stage_passes"] and rec["n_shape"] and rec["n_shape_ok"] == rec["n_shape"] and rec["n_bins"] and not rec["n_bins_failed"]:
        return "The shape parameters and the step curve passed with no more misses than chance allows. The counts are in aging_recovery.md."
    if not rec["n_shape"]:
        shapes = "No planted shape parameter was checked"
    elif rec["n_shape_ok"] == rec["n_shape"]:
        shapes = "The decay time, the power and the joint beta each came back on every check"
    else:
        shapes = "Not every shape parameter came back"
    if not rec["n_bins"]:
        step = "no bin of the step curve was checked"
    elif not rec["n_bins_failed"]:
        step = "the step curve passed with no more misses than chance allows"
    elif rec["n_young_failed"] * 2 > rec["n_bins_failed"]:
        step = "the step curve did not, mostly in the youngest bins"
    else:
        step = "the step curve did not, and not mostly in the youngest bins"
    return f"{shapes}; {step}. The details are in aging_recovery.md."


def target_range(inputs, version):
    """(lowest, highest) of target over bin average minus one, over the YOUNG_BINS youngest bins and both step settings, on the planted networks."""
    values = []
    for setting in STEP_SETTINGS:
        for b in range(YOUNG_BINS):
            rows = inputs.rows(RECOVERY_FILE, version=version, family="pooled", series=setting, name=f"bin{b}_target_vs_average")
            values += [float(x) for x in rows["value"]]
    if not values:
        raise NoteInputError(f"{RECOVERY_FILE}: no bin{{b}}_target_vs_average row of the {YOUNG_BINS} youngest bins for {version}")
    return min(values), max(values)


def month_bias_paragraph(inputs):
    """The month-factor bias of the step estimator: its size on the planted networks (target against the planted bin average) and on the
    real data (a refit with one factor per UTC day, from numbers_aging_month_bias.csv)."""
    n_young = int(inputs.number("", "n_young_bins", file=MONTH_BIAS_FILE))
    if n_young != YOUNG_BINS:
        raise NoteInputError(f"{MONTH_BIAS_FILE}: n_young_bins is {n_young}, the note reads the {YOUNG_BINS} youngest bins")
    ranges = []
    for version in VERSIONS:
        low, high = target_range(inputs, version)
        ranges.append(f"{version} {inputs.derived(RECOVERY_FILE, f'target over bin average, lowest {version}', low, percent)} to "
                      f"{inputs.derived(RECOVERY_FILE, f'target over bin average, highest {version}', high, percent)}")
    parts = []
    for version in VERSIONS:
        for fit in FITS:
            young, anywhere, share = (inputs.figure(MONTH_BIAS_FILE, name, version, fit, "headline", fmt=percent)
                                      for name in ("max_abs_shift_young", "max_abs_shift", "max_shift_over_half_width"))
            parts.append(f"{version}, {FIT_WORDS[fit]}: the three youngest bins by at most {young}, any bin by at most {anywhere}, at most "
                         f"{share} of the half-width of the 95% interval")
    return ("The step estimator holds one factor per calendar month, and the arrivals come in bursts within a month: the month-factor bias. "
            "On the planted networks the value the estimator returns without noise therefore differs from the planted bin average in the "
            "three youngest bins (target over bin average minus one, over both step settings; in wide bins the shape of the curve, which a "
            f"step model does not reproduce, contributes too): {'; '.join(ranges)}. A step bin is judged against that value, not against "
            "the bin average. On the real data, a refit with one factor per UTC day moves the headline curve by: " + "; ".join(parts)
            + ". The committed curve is the month-factor fit and is not refitted.")


def stage_figure(inputs, name, fmt):
    """A stage-wide figure of numbers_aging_recovery.csv; n/a when the stage could not form it (an empty or NaN cell)."""
    raw = inputs.raw(RECOVERY_FILE, "value", version="", family="", series="", name=name)
    if raw == "" or not math.isfinite(float(raw)):
        return inputs.put(RECOVERY_FILE, name, "n/a")
    return inputs.figure(RECOVERY_FILE, name, fmt=fmt)


def pass_rule_paragraph(inputs):
    """The pass rule of the recovery check: it was changed after the first run failed, why, what it asks of this run, the pass probability of
    an unbiased estimate as an accepted independence figure, and how the planted bin average fares under the same rule."""
    figure = lambda name, fmt=count: stage_figure(inputs, name, fmt)
    passed = stage_passes(inputs)
    old_passes = inputs.number("", "old_target_passes", file=RECOVERY_FILE) in ("1", "True")
    return (f"The pass rule of this check was changed after the first recovery run failed (the owner's decision of {PASS_RULE_DECISION}). That run "
            "asked every tau, nu and beta to lie inside its interval and its tolerance, every bin inside its tolerance, and at most one bin per "
            f"setting and seed outside its interval. For this run's {figure('n_tol_checks')} tolerance checks an unbiased estimate would pass the "
            f"tolerance part of that rule alone with probability about {figure('p_old_rule_tol_part', percent)}; the first run had its own "
            "number of checks, and aging_recovery.md gives the figure for them. The check now asks for no quantity "
            f"flagged by the guard (a test of the mean error of each quantity at a family-wise level), at most {figure('tol_miss_bound')} of "
            f"the {figure('n_tol_checks')} tolerance checks missed and at most {figure('interval_miss_bound')} of the "
            f"{figure('n_interval_checks')} interval checks missed; the bounds were fixed before the run. An unbiased estimate passes this "
            f"rule with probability about {figure('p_pass_unbiased', percent)}, a figure the owner accepted before this run and not a target "
            "the rule was tuned to. The figure is an independence approximation: we treat the checks as independent, while the checks of one "
            "fit on one network share that network, so a large miss count is somewhat more likely than it says; the calibration errors of "
            f"one version and setting had a mean correlation of {figure('mean_error_corr', g3)}. In this run {figure('n_bias_flags')} of "
            f"{figure('n_asserted')} asserted quantities were flagged by the guard, {figure('n_tol_misses')} tolerance misses and "
            f"{figure('n_interval_misses')} interval misses were counted, so the stage {'passed' if passed else 'failed'}. With the planted "
            f"bin average as the target, the same rule gives {figure('n_bias_flags_bin_average')} flags and "
            f"{'passes' if old_passes else 'fails'}.")


def step_divisor(inputs):
    """The default step over the recovery step as a whole number (32), recorded in the ledger."""
    return inputs.derived(RECOVERY_FILE, "default step over recovery step", float(inputs.number("", "default_step", file=RECOVERY_FILE))
                          / float(inputs.number("", "recovery_step", file=RECOVERY_FILE)), lambda x: str(round(x)))


def step_choice_sentence(inputs):
    """Who chose the step of the recovery check and when. The probe is named, not quoted: no number of it, and no claim that it showed the
    chosen step would pass."""
    return (f"The owner chose 1/{step_divisor(inputs)} of the default step on {STEP_CHOICE_DECISION}, after a probe of coarser steps suggested "
            "that they would probably leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on "
            f"{PASS_RULE_DECISION}, before the probe.")


def recovery_section(inputs, rec):
    n = inputs.frames["numbers_aging_recovery.csv"]
    out = [f"## {RECOVERY_HEADING}", "",
           f"Networks were grown on the observed arrivals of each version with a known aging curve, and the estimators were asked to "
           f"return it. The planted decay time was {inputs.figure('numbers_aging_recovery.csv', 'planted_tau_days')} days and the planted "
           f"power {inputs.figure('numbers_aging_recovery.csv', 'planted_nu')}. Groups passed (one group per asserted seed), by version "
           "and setting:", "",
           "| setting | " + " | ".join(VERSIONS) + " |", "|---|" + "---|" * len(VERSIONS)]
    for setting in ("exp_tau120", "power_nu1", "step_beta1", "step_joint"):
        cells = []
        for v in VERSIONS:
            passed = inputs.figure("numbers_aging_recovery.csv", "n_passed", v, "pooled", setting, fmt=count)
            seeds = inputs.figure("numbers_aging_recovery.csv", "n_assert_seeds", v, "pooled", setting, fmt=count)
            cells.append(f"{passed} of {seeds}")
        out.append(f"| {setting} | " + " | ".join(cells) + " |")
    out += ["", f"In all, {inputs.figure('numbers_aging_recovery.csv', 'n_checks_passed', fmt=count)} of "
                f"{inputs.figure('numbers_aging_recovery.csv', 'n_checks', fmt=count)} groups passed. " + recovery_sentence(rec), ""]
    out += [step_choice_sentence(inputs), ""]
    out += [month_bias_paragraph(inputs), "", pass_rule_paragraph(inputs), ""]
    return out


def shapes_section(inputs, state):
    out = ["## Check rows and smooth shapes", "",
           "The headline curve is printed beside its check rows: all parents (the delayed parents kept), parents that already have a "
           "child, and the curve relative to the youngest bin. Joint fit, value per age bin:", ""]
    for v in VERSIONS:
        head = state[(v, "joint")]["head"]
        out.append(f"{v}:")
        out.append("")
        out.append("| row | " + " | ".join(inputs.fact("aging_curve.csv", "age bin", a) for a in head["age_bin"]) + " |")
        out.append("|---|" + "---|" * len(head))
        for row in CHECK_ROWS:
            frame = curve_of(inputs, v, row, "joint")
            out.append(f"| {row} | " + " | ".join(inputs.derived("aging_curve.csv", f"{row} value", x) for x in frame["value"]) + " |")
        out.append("")
    param = inputs.frames["aging_parametric.csv"]
    estimator = inputs.fact("aging_parametric.csv", "estimator", param["estimator"].iloc[0])
    out += [f"Three smooth shapes were fitted to the same pieces by the estimator {estimator}: exponential (tau, in days), power law "
            "(nu) and lognormal. They describe the curve and Phase 8 reads the step curve whichever is closest. The deviance is "
            "against the step model; a smaller deviance is closer.", "",
            "| version | exponential tau | power law nu | lognormal mu and sigma | closest |", "|---|---|---|---|---|"]
    for v in VERSIONS:
        rows = {r["kind"]: r for _, r in param[param["version"] == v].iterrows()}
        dev = {k: float(r["deviance_vs_step"]) for k, r in rows.items()}
        closest = min(dev, key=dev.get)
        out.append(f"| {v} | {inputs.derived('aging_parametric.csv', 'tau', rows['exp']['param_1'], g3)} | "
                   f"{inputs.derived('aging_parametric.csv', 'nu', rows['power']['param_1'], g3)} | "
                   f"{inputs.derived('aging_parametric.csv', 'mu', rows['lognormal']['param_1'], g3)} and "
                   f"{inputs.derived('aging_parametric.csv', 'sigma', rows['lognormal']['param_2'], g3)} | {closest} |")
    out.append("")
    return out


def group_table(inputs, groups):
    out = ["| version | group | grid | joint beta [limits] | hits |", "|---|---|---|---|---|"]
    for v in VERSIONS:
        for g in groups:
            rows = inputs.rows("aging_groups.csv", version=v, group=g, fit="joint")
            first = rows.iloc[0]
            grid = inputs.fact("aging_groups.csv", "grid", first["grid"])
            n_hits = inputs.derived("aging_groups.csv", "n_hits", first["n_hits"], count)
            if first["beta"] == "":
                beta = f"n/a ({inputs.fact('aging_groups.csv', 'fit_note', first['fit_note'])})" if first["fit_note"] else "n/a"
            else:
                lo = inputs.derived("aging_groups.csv", "beta_lo", first["beta_lo"]) if first["beta_lo"] != "" else "n/a"
                hi = inputs.derived("aging_groups.csv", "beta_hi", first["beta_hi"]) if first["beta_hi"] != "" else "n/a"
                beta = f"{inputs.derived('aging_groups.csv', 'beta', first['beta'])} [{lo}, {hi}]"
            wide = " (wide)" if first["wide"] == "True" else ""
            out.append(f"| {v} | {g} | {grid}{wide} | {beta} | {n_hits} |")
    return out


def bases_section(inputs):
    frame = inputs.frames["aging_groups.csv"]
    bases = list(dict.fromkeys(g for g in frame["group"] if g.startswith("base:")))
    out = ["## Matched base models", "",
           "The four matched base models on their first twenty-five calendar months, on the five-bin grid and flagged wide. Their curves are in "
           "aging_groups.png and their rows in aging_groups.csv.", ""]
    out += group_table(inputs, bases) + [""]
    left = [(v, g, frame[(frame["version"] == v) & (frame["group"] == g)]["left_out"].iloc[0]) for v in VERSIONS for g in bases]
    left = [(v, g, m) for v, g, m in left if m != ""]
    if left:
        models = sorted({inputs.fact("aging_groups.csv", "left out", m) for _, _, m in left})
        groups = sorted({g.split(":", 1)[1] for _, g, _ in left})
        versions = [v for v in VERSIONS if any(x[0] == v for x in left)]
        out += [f"Base models left out: {join(models)} ({join(inputs.fact('aging_groups.csv', 'group', g) for g in groups)}), on "
                f"{join(versions)}. It is a delayed parent (undated, or created after its first child), and delayed parents leave "
                "hits and exposure, so the row of that group rests on the other model of its pair.", ""]
    else:
        out += ["No base model is left out: none of them is a delayed parent.", ""]
    out += [NO_GROUP_CLAIM, ""]
    return out


def families_section(inputs):
    frame = inputs.frames["aging_groups.csv"]
    families = list(dict.fromkeys(g for g in frame["group"] if not g.startswith("base:")))
    out = ["## Families", ""]
    if not families:
        return out + [FAMILIES_OPEN, "", NO_GROUP_CLAIM, ""]
    out += ["Each family on the whole window, on the twelve bins of the headline when every bin has at least "
            f"{inputs.figure('numbers_aging_groups.csv', 'grid_min_hits', fmt=count)} hits and "
            f"{inputs.figure('numbers_aging_groups.csv', 'grid_min_parents', fmt=count)} parents with a hit, else on the five bins "
            "(flagged wide). The rule was set before any family row was computed.", ""]
    out += group_table(inputs, families) + ["", NO_GROUP_CLAIM, ""]
    return out


def coverage_section(inputs):
    dated, fitted = [], []
    for v in VERSIONS:
        share = inputs.figure("numbers_aging.csv", "dated_hit_share", v, "pooled", fmt=percent)
        hits = inputs.figure("numbers_aging.csv", "n_hits_all", v, "pooled", fmt=count)
        dated.append(f"{v} {share} of {hits} hits")
        n_fit = inputs.figure("numbers_aging.csv", "n_hits", v, "joint", "headline", fmt=count)
        edge_share = inputs.figure("numbers_aging.csv", "hit_share", v, "joint", "headline", fmt=percent)
        cut = inputs.figure("numbers_aging.csv", "k_trunc", v, "joint", "headline", fmt=count)
        fitted.append(f"{v} {n_fit} hits, {edge_share} of the edges of the dated parents, cut at {cut} children")
    return ["## Coverage", "",
            "The headline curve is fitted on part of the hits, and it is cut twice. First, only dated parents are used. The hits that "
            f"belong to dated parents: {'; '.join(dated)}. The other hits belong to delayed parents, which leave hits and exposure; "
            "their degrees stay as they are.", "",
            "Second, the fit keeps a parent only while it has no more children than the cut, the upper edge of the highest degree class "
            "that still has enough distinct parents; every parent-moment above the cut is dropped, hits and exposure alike. What the "
            f"curve is fitted on, by version (hits, their share of all edges of the dated parents, the cut): {'; '.join(fitted)}. So the "
            "curve says nothing about the rate of a model while it has more children than the cut, which means the very largest hubs. "
            "The claim above holds for models below the cut; it is not a finding that the largest hubs do or do not age.", "",
            "The headline counts launch activity: children uploaded by the parent's own account in its first days are in the curve, "
            "which is one reason for the height of the youngest bins.", "",
            NOT_AVERAGED + " The check rows above print beside it the same curve with all parents kept, "
            "with parents that already have a child, and relative to the youngest bin.", ""]


def direction(default, recovery):
    """'smaller', 'larger' or 'about the same' (equal to three significant digits) for the size of the error at the recovery step against
    the error at the default step; both are taken in absolute value."""
    d, r = abs(float(default)), abs(float(recovery))
    if format(d, ".3g") == format(r, ".3g"):
        return "about the same"
    return "smaller" if r < d else "larger"


def absolute(value):
    return g3(abs(float(value)))


def step_text(value):
    """A simulator step in the format of the caveat sentences of the other notes (0.000625 and 1.95313e-05)."""
    return format(float(value), "g")


def shift_text(inputs, b):
    """The range over the versions and the step settings of the mean relative error of the step value against the no-noise target at the default
    step in age bin b, as percent ('-16.0% to -10.2%'), from numbers_aging_recovery.csv."""
    values = [float(inputs.number(v, f"bin{b}_default_rel_error", "pooled", setting, RECOVERY_FILE)) for v in VERSIONS for setting in STEP_SETTINGS]
    low = inputs.derived(RECOVERY_FILE, f"bin {b} shift at the default step, lowest", min(values), percent)
    high = inputs.derived(RECOVERY_FILE, f"bin {b} shift at the default step, highest", max(values), percent)
    return low if low == high else f"{low} to {high}"


def nu_spread(inputs):
    """The standard deviation (ddof 1) of the error of nu over the calibration seeds of power_nu1, per version, from aging_recovery.csv; versions
    with fewer than two finite errors are left out."""
    rec = inputs.frames["aging_recovery.csv"]
    out = []
    for version in VERSIONS:
        rows = rec[(rec["version"] == version) & (rec["setting"] == "power_nu1") & (rec["quantity"] == "nu") & (rec["role"] == "calibration")]
        errors = (pd.to_numeric(rows["estimate"], errors="coerce") - pd.to_numeric(rows["planted"], errors="coerce")).dropna()
        if len(errors) >= 2:
            out.append(float(errors.std(ddof=1)))
    return out


def nu_sentence(inputs):
    """The sentence on the error of nu at the two steps. The error of nu is the absolute value of the mean error over seeds 1 to 3. When the
    difference of the averages over the versions is within the spread between seeds (the smallest standard deviation of the error of nu over the
    calibration seeds) the sentence says that the error is about the same at both steps, with no direction; else it gives the directions and
    says that the difference is larger than the spread."""
    n = RECOVERY_FILE
    raw = {v: [float(inputs.number(v, name, "pooled", "power_nu1", n)) for name in ("nu_default_error", "nu_recovery_error")] for v in VERSIONS}
    ns = [inputs.figure(n, name, "no_swarm", "pooled", "power_nu1", fmt=absolute) for name in ("nu_default_error", "nu_recovery_error")]
    default, recovery = (sum(abs(raw[v][i]) for v in VERSIONS) / len(VERSIONS) for i in (0, 1))
    files = (n, "aging_recovery.csv")
    shown = [inputs.derived(n, f"mean error of nu over the versions, {name}", x) for name, x in (("default step", default), ("recovery step", recovery))]
    difference = abs(recovery - default)
    diff_text = inputs.derived(n, "difference of the mean errors of nu", difference)
    spread = nu_spread(inputs)
    where = f"averaged over {join(VERSIONS)} it was {shown[0]} and {shown[1]}, which is {direction(default, recovery)}"
    spread_text = ""
    if spread:
        low, high = (inputs.derived(files, f"spread of the error of nu between calibration seeds, {name}", x) for name, x in (("lowest", min(spread)), ("highest", max(spread))))
        spread_text = f" (the standard deviation of the error of nu over the calibration seeds is {low if low == high else f'{low} to {high}'})"
    no_swarm = direction(*raw["no_swarm"])
    if spread and difference <= min(spread):
        return (f"For nu (absolute value) the error is about the same at the two steps, with no direction that three seeds can show: on no_swarm "
                f"it was {ns[0]} at the default step and {ns[1]} at the recovery step, which is {no_swarm}; {where}, and the difference of "
                f"{diff_text} is within the spread between seeds{spread_text}.")
    return (f"For nu (absolute value) it was {ns[0]} and {ns[1]} on no_swarm, which is {no_swarm}; {where}, and the difference of {diff_text}"
            + (f" is larger than the spread between seeds{spread_text}." if spread else "."))


def phase8_section(inputs):
    n = RECOVERY_FILE
    pairs = []
    for setting in ("step_beta1", "power_nu1"):
        names = ("bin_default_abs_error", "bin_recovery_abs_error")
        raw = [inputs.number("no_swarm", name, "pooled", setting, n) for name in names]
        shown = [inputs.figure(n, name, "no_swarm", "pooled", setting, fmt=absolute) for name in names]
        pairs.append((shown, direction(*raw)))
    default = inputs.figure(n, "default_step", fmt=step_text)
    recovery = inputs.figure(n, "recovery_step", fmt=step_text)
    (step, step_word), (power, power_word) = pairs
    return ["## What Phase 8 reads", "",
            "The pooled parameter files aging_params_{version}.csv: for each version the twelve-step curve of the joint fit and of the "
            "fit with beta fixed at 1, with the kernel offset a and beta. Model M3 reads the beta = 1 row. The claim, the "
            "group rows of the matched bases and families, and this note are not read.", "",
            "A network grown from the step curve at the default step ages differently from the curve, mostly in the youngest bins: against the "
            "value the estimator returns on the planted curve without noise, the mean relative error of the step value is "
            f"{shift_text(inputs, 0)} in age bin 0 and {shift_text(inputs, 1)} in age bin 1, over {join(VERSIONS)} and the settings "
            f"{join(STEP_SETTINGS)}. The simulator reads a model's age at the first second of a batch. The recovery check grows its networks "
            f"at a step of {recovery} (the default step {default} divided by {step_divisor(inputs)}) and grows comparison networks at the default "
            f"step. On no_swarm, with three seeds, the mean absolute error of the step values was {step[0]} at the default step and {step[1]} "
            f"at the recovery step, which is {step_word}. For the power-law bins it was {power[0]} and {power[1]}, which is {power_word}. "
            f"{nu_sentence(inputs)}", "",
            "All networks grown with the step curve at the default step carry the youngest-bin shift that the recovery check measures: among them "
            "the networks of the Phase 7 second fitness reading, the rule test (D-06), the beta check and the M3 networks of Phase 8. "
            "load.py is owned by Person A and is not changed in this phase. aging_recovery.md gives the exact in-batch draws that remove "
            "the shift.", ""]


def render(results, declaration):
    """(text, ledger): the aging note from the committed tables of the results folder. NoteInputError names a missing or provisional input."""
    inputs = Inputs(results)
    state = claim_state(inputs)
    rec = recovery_facts(inputs)
    ref = int(inputs.number("", "ref_bin"))
    lines = ["# Aging of attachment", ""]
    lines += first_section(inputs, state, rec, ref)
    lines += decided_section(inputs, state, ref)
    lines += fitness_section(inputs)
    lines += recovery_section(inputs, rec)
    lines += shapes_section(inputs, state)
    lines += bases_section(inputs)
    lines += families_section(inputs)
    lines += coverage_section(inputs)
    lines += ["## Cut list", "", CUT_LIST, ""]
    lines += ["## Held-out data", "", declaration, ""]
    lines += phase8_section(inputs)
    lines += ["Generated by `rq2_growth/aging.py --note` from the committed files of results/rq2/: " + ", ".join(
        list(TABLE_INPUTS) + [f"params_{{version}}.csv"] + (list(CHECK_INPUTS) if inputs.with_checks else [])) + ".", ""]
    return "\n".join(lines), inputs.ledger
