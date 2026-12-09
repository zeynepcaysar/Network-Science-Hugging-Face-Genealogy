"""The pre-registered fitness decision rule (D-07, D-08, U-4, U-5): thresholds from calibration values, the classifier and the rule table.

The 2x2 recovery matrix (plan 06-07) and the real-data fitness verdict (plans 06-08 and 06-09) read every cell with one rule, which
is written here, as code, before any real fitness number exists. This is fitness-rule-3. fitness-rule-1 failed its recovery matrix
on simulated networks (commit ec040d3) and became fitness-rule-2 by the user's decision U-4; fitness-rule-2 failed it too (commit
85455d5) and became fitness-rule-3 by the user's decision U-5 (both in 06-CONTEXT.md). The rule was therefore amended twice, each time
after it failed on simulated networks and before any real fitness number was computed. The rule asks two questions with two
different signals, and says "undetermined" when the two fitness signals disagree:

    phi test        = phi > T_phi
                      (phi: NB2 overdispersion beyond the kernel, not the spread of fitness itself)
    hold-out test   = gain > T_gain  AND  gain > gain_shuffle_p95
                      (gain: held-out Poisson log-likelihood gain per hit of kernel x eta over the kernel alone;
                      gain_shuffle_p95: the 95th percentile of the same gain over N_SHUFFLES = 200 shuffles of eta within cohort,
                      drawn from one named stream)
    fitness = yes   when both tests are yes;  fitness = no when both are no
    label undetermined, cause "signals_disagree", fitness and PA not read, when exactly one test is yes (either direction)
    PA = yes        with fitness = no:   kernel_beta_lo > T_kernel_beta
                    with fitness = yes:  fe_beta > T_fe_beta
    label (PA, fitness):  (no, no) M0,  (yes, no) M1,  (no, yes) fitness_only,  (yes, yes) M2

A signal that is not finite also gives the label undetermined, with the cause "not_finite". The two causes are kept apart because the
recovery matrix treats them differently: an asserted seed is wrong when its label is neither the label of its plant nor an
undetermined with the cause "signals_disagree" (a disagreement is a miss of the plant, not a false claim), and an undetermined with the
cause "not_finite" is wrong. The matrix passes when no asserted seed is wrong. An undetermined seed of a cell with planted fitness is
fitness that was planted and not found, so the count of right labels of such a cell is the power of the rule.

Why the kernel beta is not used once fitness is found: a Poisson process with a gamma rate is, given its own history, a birth
process with intensity (k + s) / (b + t) (Polya-Lundberg), so gamma fitness without PA looks like linear PA plus hyperbolic aging
and the pooled kernel shows beta near 1 in the fitness-only cell. The within-node FE statistic (Phase 5, D-14) compares each node with
itself and does not carry that confusion, so it decides PA there; the point is reported, not asserted.

Why the no-fitness branch reads the lower limit of the kernel beta interval and not the point: D-07 names "the kernel beta CI", and
every verdict of this project reads a dependence-aware interval (the two-way parent x uploader cluster bootstrap) rather than a
point. On the real data kernel_beta_lo is the Phase 5 primary row's beta_lo (1,000 replicates); on simulated nets it is the same
bootstrap with 200 replicates. Since fitness-rule-2 the threshold itself is placed between the LOWER LIMITS of the M0 and M1
calibration seeds, so it is placed on the statistic that the test reads (U-4, change 1).

Thresholds come only from calibration values (D-08): the null seeds of fitness_null (M1) and the calibration seeds of
fitness_recovery, which are disjoint from the seeds the matrix asserts with. Nothing here sees a test seed or a real number.

    T_gain          = null_edge of the version's M1 null seeds: max(null maximum, null mean + MARGIN_SD sd), the project's 4-sd
                      tolerance, so a test seed is not above a threshold set by twenty null seeds only by chance
    T_phi           = max(null_edge of the M0 calibration seeds and the M1 null seeds pooled, phi floor); the phi floor is the
                      smallest phi of the version's calibration seeds of the weakest planted fitness (lognormal sigma 0.25, in
                      the fitness-only and in the M2 cell), so fitness means "at least as strong as the weakest planted
                      fitness used for calibration"; the threshold row records which of the two cells set the floor (set_by)
    T_kernel_beta   = midpoint of max M0 and min M1 calibration kernel beta LOWER LIMIT (kernel_beta_lo)
    T_fe_beta       = midpoint of max fitness-only and min M2 calibration FE beta

The FE threshold is a midpoint and not "the fitness-only maximum plus its sd" (RESEARCH open question 3): the fitness-only
calibration FE betas sit on the lower bound -1, so that sd is about 0 and the threshold would collapse onto the bound and label any
off-bound value PA. The midpoint uses the edges of both classes and its separation check fails loudly on overlap.

Every threshold carries a separation check. The two midpoint thresholds need the lower class strictly below the upper class (the
maximum of the lower class below the minimum of the upper class). T_phi and T_gain need every no-fitness value (M0 calibration seeds
and M1 null seeds) at or below the threshold and at least PASS_SHARE (80%) of the calibration seeds of each lognormal sigma 1
fitness cell (fitness-only and M2) strictly above it; the share is stored (upper_share, the smaller of the two cells). A failed
check is stored as separated False and reported; check_rule refuses such a table. A threshold is never retuned to make a check
pass. The dedupe columns of D-19 and the per-family null rows of D-20 never enter the rule.

The rule table (fitness_rule.csv, one row per version x threshold, RULE_COLUMNS) stores the thresholds with RULE_VERSION, the D-05
cutoff and score and the D-06 statistics, so the pre-registration is one committed file. It is written through load.save_table
and read through read_rule, which refuses a missing or unknown column.

    thresholds = {row["threshold"]: row["value"] for row in build_thresholds(m1, m0, fitness_only, m2, m1_calibration, weak)}
    result = classify(dict(kernel_beta_lo=0.9, fe_beta=-0.5, phi=2e-5, gain=0.0, gain_shuffle_p95=0.0), thresholds)   # label "M1"
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import params
from rq2lib.numbers import as_bool

RQ = "rq2"
RULE_VERSION = "fitness-rule-3"
CUTOFF = "2026-05-01T00:00:00Z"  # D-05: eta is fitted before this date and scored on the six months after it (holdout.py imports it)
SCORE = "heldout_loglik_gain_per_hit"  # D-05: held-out Poisson log-likelihood gain per hit, kernel x eta against the kernel alone
STATISTICS = ("phi_nb2", "sd_log_eta_min10hits")  # D-06: NB2 phi and the sd of log eta over nodes with at least 10 hits
MIN_HITS = 10  # FIT-04: nodes below this have no free eta in the headline set
MARGIN_SD = 4.0  # the project's tolerance in sd of a calibration band
PASS_SHARE = 0.8  # U-4: the share of the sigma 1 fitness calibration seeds that must lie above T_phi and T_gain (a separation check only; U-5 removed the M2 test mark)
SIGNALS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle_p95")  # what a cell is read from
CELLS = ("M0", "M1", "fitness_only", "M2")
THRESHOLDS = ("phi", "gain", "kernel_beta", "fe_beta")
UNDETERMINED = "undetermined"
CAUSES = ("", "signals_disagree", "not_finite")  # why a label is undetermined: "" when it is not
LABELS = {(False, False): "M0", (True, False): "M1", (False, True): "fitness_only", (True, True): "M2"}  # (PA, fitness)

RULE_TEXT = (
    "Fitness is read from two tests. The phi test is yes when the NB2 overdispersion phi beyond the kernel exceeds T_phi. The hold-out "
    "test is yes when the held-out gain per hit (Poisson log-likelihood of kernel x eta against the kernel alone, eta fitted before "
    "2026-05-01 and scored on the months after it) exceeds T_gain and also exceeds the 95th percentile of the same gain over 200 "
    "shuffles of eta within cohort. When both tests are yes, fitness is found. When both are no, fitness is not found. When exactly "
    "one is yes, in either direction, the label is undetermined and neither fitness nor preferential attachment is read; the cause is "
    "called signals disagree. T_gain is the larger of the maximum and the mean plus 4 sd of the M1 null seeds of the version. T_phi is "
    "the larger of two values: the same edge (maximum, or mean plus 4 sd) taken over the M0 calibration seeds and the M1 null seeds "
    "together, and the phi floor, the smallest phi among the calibration seeds of the weakest planted fitness (lognormal sigma 0.25, "
    "fitness-only and with attachment), so that fitness means at least as strong as the weakest planted fitness used for calibration. "
    "With no fitness, preferential attachment is found when the lower limit of the kernel beta interval (two-way parent x uploader "
    "cluster bootstrap) exceeds T_kernel_beta, the midpoint between the largest M0 and the smallest M1 calibration lower limit. With "
    "fitness, the kernel beta is not used (gamma fitness without attachment mimics beta near 1) and preferential attachment is found "
    "when the within-node FE beta exceeds T_fe_beta, the midpoint between the largest fitness-only and the smallest M2 calibration FE "
    "beta. The label is (PA, fitness): (no, no) M0, (yes, no) M1, (no, yes) fitness_only, (yes, yes) M2; a needed signal that is not "
    "finite gives the label undetermined with the cause not finite. Every threshold comes from calibration seeds only and carries a "
    "separation check that is reported when it fails and never retuned: the two midpoint thresholds need the lower class strictly "
    "below the upper class, and T_phi and T_gain need every no-fitness value (M0 calibration seeds, M1 null seeds) at or below the "
    "threshold and at least 80% of the calibration seeds of each lognormal sigma 1 fitness cell (fitness-only and M2) above it. In the "
    "recovery matrix a test seed of an asserted cell is wrong when its label is neither the label of its plant nor an undetermined "
    "caused by signals disagree; an undetermined caused by a signal that is not finite is wrong. The matrix passes when no asserted "
    "seed is wrong. An undetermined seed of a cell with planted fitness is fitness that was planted and not found, so the count of "
    "right labels in such a cell is the power of the rule; it is reported and not asserted.")

RULE_COLUMNS = ("version", "rule_version", "threshold", "value", "set_by", "lower_classes", "upper_classes", "lower_edge", "upper_edge",
                "upper_share", "separated", "n_lower", "n_upper", "cutoff", "score", "statistics", "min_hits", "calibration_seeds",
                "test_seeds", "null_md5", "provisional")
TEXT_COLUMNS = ("version", "rule_version", "threshold", "set_by", "lower_classes", "upper_classes", "cutoff", "score", "statistics", "null_md5")
BOOL_COLUMNS = ("separated", "provisional")
INT_COLUMNS = ("n_lower", "n_upper", "min_hits", "calibration_seeds", "test_seeds")
FLOAT_COLUMNS = ("value", "lower_edge", "upper_edge", "upper_share")


def _round8(values):
    """Floats rounded to the 8 significant digits that are written, so a reader gets exactly what the CSV shows."""
    return values.astype(float).map(lambda v: float(format(v, ".8g")))


def _finite(values):
    array = np.asarray(values, dtype=float).ravel()
    return array[np.isfinite(array)]


# ---------------------------------------------------------------- thresholds
def null_edge(values):
    """max(maximum, mean + MARGIN_SD x sd) of the finite values (sd with ddof 1); NaN with fewer than two finite values."""
    finite = _finite(values)
    if finite.size < 2:
        return float("nan")
    return float(max(finite.max(), finite.mean() + MARGIN_SD * finite.std(ddof=1)))


def _pooled(cells, signal):
    """The finite calibration values of one signal over several cells ({signal: array} dicts), as one array."""
    parts = []
    for cell in cells:
        if signal not in cell:
            raise ValueError(f"calibration values need the signal {signal!r}, got {sorted(cell)}")
        parts.append(_finite(cell[signal]))
    return np.concatenate(parts)


def share_ok(count, total):
    """True when count of total reaches PASS_SHARE (80%): 8 of 10 does, 7 of 10 does not; false when total is 0."""
    return bool(total > 0 and count >= round(PASS_SHARE * total, 9))


def _above(values, value):
    """(number of values strictly above value, number of values): a value that is not finite is counted and is never above."""
    values = np.asarray(values, dtype=float).ravel()
    return int((values > value).sum()), int(values.size)


def _threshold_row(threshold, value, lower, upper_cells, lower_classes, upper_classes, set_by, share):
    """One threshold row: the value, the edges of the two classes, the share of the upper seeds above it and the check.

    lower is the finite no-fitness (or lower class) values, upper_cells the raw arrays of the upper class, one per cell. share True
    is the T_phi / T_gain check (lower edge at or below the value, each upper cell at least PASS_SHARE above it); share False the
    midpoint check (lower edge strictly below upper edge). upper_share is the smallest share over the upper cells.
    """
    upper = np.concatenate([_finite(values) for values in upper_cells])
    lower_edge = float(lower.max()) if lower.size else float("nan")
    upper_edge = float(upper.min()) if upper.size else float("nan")
    counts = [_above(values, value) for values in upper_cells]
    upper_share = min(c / n for c, n in counts) if counts and all(n > 0 for _, n in counts) else float("nan")
    if share:
        separated = bool(lower.size and lower_edge <= value and all(share_ok(c, n) for c, n in counts))
    else:
        separated = bool(lower.size and upper.size and lower_edge < upper_edge)
    return {"threshold": threshold, "value": float(value), "set_by": set_by, "lower_classes": lower_classes, "upper_classes": upper_classes,
            "lower_edge": lower_edge, "upper_edge": upper_edge, "upper_share": float(upper_share), "separated": separated,
            "n_lower": int(lower.size), "n_upper": int(upper.size)}


def build_thresholds(m1, m0, fitness_only, m2, m1_calibration, weak):
    """The four thresholds (THRESHOLDS order) from calibration values; each cell is {signal: array of values}.

    m1 is the committed M1 null (its phi and gain), m0 the M0 calibration seeds (phi, gain, kernel_beta_lo), fitness_only and m2 the
    lognormal sigma 1 calibration seeds (phi, gain, fe_beta), m1_calibration the M1 calibration seeds (kernel_beta_lo) and weak
    {cell name: {"phi": values}} the sigma 0.25 cells of fitness-only and M2 (their smallest phi is the phi floor).

    phi: max(null_edge(M0 and M1 null pooled), phi floor); gain: null_edge(M1 null); for both the no-fitness cells (M0, M1 null) must lie
    at or below the value and at least PASS_SHARE of each sigma 1 fitness cell above it. kernel_beta: midpoint of max M0 and min M1
    calibration kernel_beta_lo (strict); fe_beta: midpoint of max fitness_only and min M2 (strict). Each row carries set_by, the edges,
    upper_share and separated; a failed check is reported in the row and the value is not moved.
    """
    rows = []
    floor_cell, floor = None, float("nan")
    for cell, values in weak.items():
        finite = _pooled([values], "phi")
        if finite.size and (floor_cell is None or finite.min() < floor):
            floor_cell, floor = cell, float(finite.min())
    edge = null_edge(_pooled([m0, m1], "phi"))
    value = max(edge, floor) if np.isfinite(edge) and np.isfinite(floor) else float("nan")
    set_by = "null_edge" if not floor > edge else f"phi_floor:{floor_cell}"
    rows.append(_threshold_row("phi", value, _pooled([m0, m1], "phi"), [fitness_only["phi"], m2["phi"]], "M0;M1", "fitness_only;M2", set_by, True))
    rows.append(_threshold_row("gain", null_edge(_pooled([m1], "gain")), _pooled([m0, m1], "gain"), [fitness_only["gain"], m2["gain"]],
                               "M0;M1", "fitness_only;M2", "null_edge", True))
    for signal, lower_cell, upper_cell, lower_name, upper_name, source in (
            ("kernel_beta", m0, m1_calibration, "M0", "M1", "kernel_beta_lo"), ("fe_beta", fitness_only, m2, "fitness_only", "M2", "fe_beta")):
        lower, upper = _pooled([lower_cell], source), _pooled([upper_cell], source)
        midpoint = (lower.max() + upper.min()) / 2 if lower.size and upper.size else float("nan")
        rows.append(_threshold_row(signal, midpoint, lower, [upper_cell[source]], lower_name, upper_name, "midpoint", False))
    return rows


# ---------------------------------------------------------------- classifier
def _fmt(value):
    return format(float(value), ".4g")


def _num(value):
    """A number as it is printed in a reason: 4 significant digits, or n/a when it is missing or not finite."""
    return "n/a" if value is None or not np.isfinite(float(value)) else _fmt(value)


def classify(signals, thresholds):
    """{fitness, pa, label, cause, reason} of one cell from its signals ({name: number}, SIGNALS) and the thresholds ({name: value}).

    phi test: phi > T_phi. Hold-out test: gain > T_gain and gain > gain_shuffle_p95. Both yes: fitness. Both no: no fitness. Exactly
    one yes (either direction): label UNDETERMINED, cause "signals_disagree", fitness and pa None; the reason names both tests with
    their numbers and prints both PA signals against their thresholds as information only. With fitness decided, PA reads
    kernel_beta_lo against T_kernel_beta when fitness is False and fe_beta against T_fe_beta when it is True (the kernel beta is not used
    then). A needed signal that is not finite gives label UNDETERMINED, cause "not_finite", with the signal named in reason (fitness and
    pa are then None, or pa is None when only the PA signal is missing). cause is "" for every other label. ValueError for a threshold
    that is missing or not finite.
    """
    for name in THRESHOLDS:
        if name not in thresholds or not np.isfinite(thresholds[name]):
            raise ValueError(f"the rule needs a finite threshold {name!r}, got {thresholds.get(name)!r}")
    for name in ("phi", "gain", "gain_shuffle_p95"):
        if not np.isfinite(signals.get(name, np.nan)):
            return {"fitness": None, "pa": None, "label": UNDETERMINED, "cause": "not_finite",
                    "reason": f"{name} is not finite, fitness cannot be read"}
    phi, gain, shuffle = float(signals["phi"]), float(signals["gain"]), float(signals["gain_shuffle_p95"])
    phi_test = bool(phi > thresholds["phi"])
    holdout_test = bool(gain > thresholds["gain"] and gain > shuffle)
    tests_reason = (f"phi test {'yes' if phi_test else 'no'}: phi {_fmt(phi)} vs T_phi {_fmt(thresholds['phi'])}; hold-out test "
                    f"{'yes' if holdout_test else 'no'}: gain {_fmt(gain)} vs T_gain {_fmt(thresholds['gain'])} and shuffle p95 {_fmt(shuffle)}")
    if phi_test != holdout_test:
        pa_reason = (f"kernel_beta_lo {_num(signals.get('kernel_beta_lo'))} vs T_kernel_beta {_fmt(thresholds['kernel_beta'])}, "
                     f"fe_beta {_num(signals.get('fe_beta'))} vs T_fe_beta {_fmt(thresholds['fe_beta'])}")
        return {"fitness": None, "pa": None, "label": UNDETERMINED, "cause": "signals_disagree",
                "reason": f"signals disagree: {tests_reason}; fitness and PA are not read (PA signals, information only: {pa_reason})"}
    fitness = phi_test
    fitness_reason = f"fitness {'yes' if fitness else 'no'}: {tests_reason}"
    signal, threshold = ("fe_beta", "fe_beta") if fitness else ("kernel_beta_lo", "kernel_beta")
    if not np.isfinite(signals.get(signal, np.nan)):
        return {"fitness": fitness, "pa": None, "label": UNDETERMINED, "cause": "not_finite",
                "reason": f"{fitness_reason}; {signal} is not finite, PA cannot be read"}
    value = float(signals[signal])
    pa = bool(value > thresholds[threshold])
    pa_reason = f"PA {'yes' if pa else 'no'}: {signal} {_fmt(value)} vs T_{threshold} {_fmt(thresholds[threshold])}"
    return {"fitness": fitness, "pa": pa, "label": LABELS[(pa, fitness)], "cause": "", "reason": f"{fitness_reason}; {pa_reason}"}


# ---------------------------------------------------------------- rule table
def rule_frame(rows):
    """DataFrame with RULE_COLUMNS from one dict per row (a value for every column, no other key), typed, floats rounded to 8 digits.

    version must be in load.VERSIONS, threshold in THRESHOLDS, and a (version, threshold) pair may occur once (ValueError naming
    the problem). Rows come out in the order of load.VERSIONS then THRESHOLDS.
    """
    frame = pd.DataFrame(list(rows))
    missing = [c for c in RULE_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in RULE_COLUMNS]
    if missing or extra:
        raise ValueError(f"rule rows need exactly the RULE_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(RULE_COLUMNS)].copy()
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    for column in BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in FLOAT_COLUMNS:
        frame[column] = _round8(pd.to_numeric(frame[column]))
    for column, vocabulary in (("version", load.VERSIONS), ("threshold", THRESHOLDS)):
        unknown = sorted(set(frame[column]) - set(vocabulary))
        if unknown:
            raise ValueError(f"{column} {unknown} is not in the vocabulary {list(vocabulary)}")
    if frame.duplicated(["version", "threshold"]).any():
        raise ValueError("a (version, threshold) pair occurs twice in the rule rows")
    order = np.lexsort((frame["threshold"].map(THRESHOLDS.index).to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def write_rule(frame):
    """Write fitness_rule.csv to results/rq2 through load.save_table; the frame must come from rule_frame."""
    if list(frame.columns) != list(RULE_COLUMNS):
        raise ValueError("the frame must come from rule_frame (RULE_COLUMNS in order)")
    return load.save_table(frame, "fitness_rule", RQ, float_format=params.FLOAT_FORMAT)


def read_rule(path=None):
    """The rule table as a typed DataFrame (text, bool, Int64, float); ValueError for a missing or unknown column.

    path None means results/rq2/fitness_rule.csv (HFG_RESULTS applies). Booleans go through numbers.as_bool, so the text "False" is
    never True.
    """
    path = load.results_dir(RQ) / "fitness_rule.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/fitness_recovery.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in RULE_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in RULE_COLUMNS]
    if missing or extra:
        raise ValueError(f"{path} does not have the RULE_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(RULE_COLUMNS)].copy()
    for column in BOOL_COLUMNS:
        frame[column] = as_bool(frame[column])
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype(float)  # a column of whole numbers stays float
    return frame


def check_rule(frame, versions=load.VERSIONS):
    """ValueError naming the problem unless the table is usable: RULE_VERSION on every row, every version with all four thresholds,
    every separation check passed and no provisional row. Called before any verdict is read from the table."""
    other = sorted(set(frame["rule_version"]) - {RULE_VERSION})
    if other:
        raise ValueError(f"fitness_rule has rule_version {other}, this code reads {RULE_VERSION!r}")
    for version in versions:
        rows = frame[frame["version"] == version]
        if rows.empty:
            raise ValueError(f"fitness_rule has no rows for version {version}")
        absent = [name for name in THRESHOLDS if name not in set(rows["threshold"])]
        if absent:
            raise ValueError(f"fitness_rule has no threshold {absent} for version {version}")
    if frame.duplicated(["version", "threshold"]).any():
        raise ValueError("fitness_rule has a (version, threshold) pair twice")
    failed = frame[~as_bool(frame["separated"])]
    if len(failed):
        names = ", ".join(f"{v}/{t}" for v, t in zip(failed["version"], failed["threshold"]))
        raise ValueError(f"fitness_rule separation check failed for {names}; it is reported, never retuned")
    if as_bool(frame["provisional"]).any():
        raise ValueError("fitness_rule has provisional rows; rerun the stages without --provisional")


def thresholds_for(frame, version):
    """{threshold: value} of one version, in THRESHOLDS order (ValueError when a threshold is missing)."""
    rows = frame[frame["version"] == version].set_index("threshold")["value"]
    absent = [name for name in THRESHOLDS if name not in rows.index]
    if absent:
        raise ValueError(f"fitness_rule has no threshold {absent} for version {version}")
    return {name: float(rows[name]) for name in THRESHOLDS}
