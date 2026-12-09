"""The pre-registered fitness decision rule (D-07, D-08): thresholds from calibration values, the classifier and the rule table.

The 2x2 recovery matrix (plan 06-07) and the real-data fitness verdict (plans 06-08 and 06-09) read every cell with one rule, which
is written here, as code, before any band or real number exists. The rule asks two questions with two different signals:

    fitness = yes   when  phi > T_phi  AND  gain > T_gain  AND  gain > gain_shuffle
                    (phi: NB2 overdispersion beyond the kernel, not the spread of fitness itself; gain: held-out Poisson
                    log-likelihood gain per hit of kernel x eta over the kernel alone, the shuffle control being the same gain
                    with eta shuffled within cohort)
    PA = yes        with fitness = no:   kernel_beta_lo > T_kernel_beta
                    with fitness = yes:  fe_beta > T_fe_beta
    label (PA, fitness):  (no, no) M0,  (yes, no) M1,  (no, yes) fitness_only,  (yes, yes) M2

Why the kernel beta is not used once fitness is found: a Poisson process with a gamma rate is, given its own history, a birth
process with intensity (k + s) / (b + t) (Polya-Lundberg), so gamma fitness without PA looks like linear PA plus hyperbolic aging
and the pooled kernel shows beta near 1 in the fitness-only cell. The within-node FE statistic (Phase 5, D-14) compares each node with
itself and does not carry that confusion, so it decides PA there; the point is reported, not asserted.

Why the no-fitness branch reads the lower limit of the kernel beta interval and not the point: D-07 names "the kernel beta CI", and
every verdict of this project reads a dependence-aware interval (the two-way parent x uploader cluster bootstrap) rather than a
point. On the real data kernel_beta_lo is the Phase 5 primary row's beta_lo (1,000 replicates); on simulated nets it is the same
bootstrap with 200 replicates. The threshold itself is still placed between the calibration POINTS of M0 and M1, as the test
reads the lower limit against a line that sits between the two point clouds.

Thresholds come only from calibration values (D-08): the null seeds of fitness_null (M1) and the calibration seeds of
fitness_recovery, which are disjoint from the seeds the matrix asserts with. Nothing here sees a test seed or a real number.

    T_phi, T_gain   = null_edge of the version's M1 null seeds: max(null maximum, null mean + MARGIN_SD sd), the project's 4-sd
                      tolerance, so a test seed is not above a threshold set by twenty null seeds only by chance
    T_kernel_beta   = midpoint of max M0 and min M1 calibration kernel beta point estimates
    T_fe_beta       = midpoint of max fitness-only and min M2 calibration FE beta

The FE threshold is a midpoint and not "the fitness-only maximum plus its sd" (RESEARCH open question 3): the fitness-only
calibration FE betas sit on the lower bound -1, so that sd is about 0 and the threshold would collapse onto the bound and label any
off-bound value PA. The midpoint uses the edges of both classes and its separation check fails loudly on overlap.

Every threshold carries a separation check: all no-fitness cells at or below T_phi and T_gain and all fitness cells above (for the
two midpoint thresholds, the maximum of the lower class below the minimum of the upper class). A failed check is stored as
separated False and reported; check_rule refuses such a table. A threshold is never retuned to make a check pass. The dedupe
columns of D-19 and the per-family null rows of D-20 never enter the rule.

The rule table (fitness_rule.csv, one row per version x threshold, RULE_COLUMNS) stores the thresholds with RULE_VERSION, the D-05
cutoff and score and the D-06 statistics, so the pre-registration is one committed file. It is written through load.save_table
and read through read_rule, which refuses a missing or unknown column.

    thresholds = {row["threshold"]: row["value"] for row in build_thresholds(m1, m0, fitness_only, m2)}
    result = classify(dict(kernel_beta_lo=0.9, fe_beta=-0.5, phi=2e-5, gain=0.0, gain_shuffle=0.0), thresholds)   # label "M1"
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import params
from rq2lib.numbers import as_bool

RQ = "rq2"
RULE_VERSION = "fitness-rule-1"
CUTOFF = "2026-05-01T00:00:00Z"  # D-05: eta is fitted before this date and scored on the six months after it (holdout.py imports it)
SCORE = "heldout_loglik_gain_per_hit"  # D-05: held-out Poisson log-likelihood gain per hit, kernel x eta against the kernel alone
STATISTICS = ("phi_nb2", "sd_log_eta_min10hits")  # D-06: NB2 phi and the sd of log eta over nodes with at least 10 hits
MIN_HITS = 10  # FIT-04: nodes below this have no free eta in the headline set
MARGIN_SD = 4.0  # the project's tolerance in sd of a calibration band
SIGNALS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle")  # what a cell is read from
CELLS = ("M0", "M1", "fitness_only", "M2")
THRESHOLDS = ("phi", "gain", "kernel_beta", "fe_beta")
UNDETERMINED = "undetermined"
LABELS = {(False, False): "M0", (True, False): "M1", (False, True): "fitness_only", (True, True): "M2"}  # (PA, fitness)

RULE_TEXT = (
    "Fitness is found when the NB2 overdispersion phi beyond the kernel exceeds its threshold T_phi, the held-out gain per hit "
    "(Poisson log-likelihood of kernel x eta against the kernel alone, eta fitted before 2026-05-01 and scored on the months "
    "after it) exceeds its threshold T_gain, and the gain beats the same gain with eta shuffled within cohort; T_phi and T_gain "
    "are the larger of the maximum and the mean plus 4 sd of the M1 null seeds of the version. With no fitness, preferential "
    "attachment is found when the lower limit of the kernel beta interval (two-way parent x uploader cluster bootstrap) exceeds "
    "T_kernel_beta, the midpoint between the largest M0 and the smallest M1 calibration kernel beta. With fitness, the kernel "
    "beta is not used (gamma fitness without attachment mimics beta near 1) and preferential attachment is found when the "
    "within-node FE beta exceeds T_fe_beta, the midpoint between the largest fitness-only and the smallest M2 calibration FE beta. "
    "The label is (PA, fitness): (no, no) M0, (yes, no) M1, (no, yes) fitness_only, (yes, yes) M2; a needed signal that is not "
    "finite gives the label undetermined. Every threshold comes from calibration seeds only and carries a separation check that "
    "is reported when it fails and never retuned.")

RULE_COLUMNS = ("version", "rule_version", "threshold", "value", "lower_classes", "upper_classes", "lower_edge", "upper_edge",
                "separated", "n_lower", "n_upper", "cutoff", "score", "statistics", "min_hits", "calibration_seeds", "test_seeds",
                "null_md5", "provisional")
TEXT_COLUMNS = ("version", "rule_version", "threshold", "lower_classes", "upper_classes", "cutoff", "score", "statistics", "null_md5")
BOOL_COLUMNS = ("separated", "provisional")
INT_COLUMNS = ("n_lower", "n_upper", "min_hits", "calibration_seeds", "test_seeds")
FLOAT_COLUMNS = ("value", "lower_edge", "upper_edge")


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


def _threshold_row(threshold, value, lower, upper, lower_classes, upper_classes, inside):
    """One threshold row: the value, the edges of the two classes it separates and the check (inside the gap, or not)."""
    lower_edge = float(lower.max()) if lower.size else float("nan")
    upper_edge = float(upper.min()) if upper.size else float("nan")
    return {"threshold": threshold, "value": float(value), "lower_classes": lower_classes, "upper_classes": upper_classes,
            "lower_edge": lower_edge, "upper_edge": upper_edge, "separated": bool(inside(value, lower_edge, upper_edge)),
            "n_lower": int(lower.size), "n_upper": int(upper.size)}


def build_thresholds(m1, m0, fitness_only, m2):
    """The four thresholds (THRESHOLDS order) from calibration values; each argument is {signal: array of values} for one cell.

    phi and gain: value = null_edge of the M1 values; the no-fitness cells (M0, M1) must lie at or below it and the fitness cells
    (fitness_only, M2) above. kernel_beta: midpoint of max M0 and min M1; fe_beta: midpoint of max fitness_only and min M2.
    Each row carries lower_edge, upper_edge and separated; a failed check is reported in the row and the value is not moved.
    """
    rows = []
    for signal in ("phi", "gain"):
        lower, upper = _pooled([m0, m1], signal), _pooled([fitness_only, m2], signal)
        rows.append(_threshold_row(signal, null_edge(_pooled([m1], signal)), lower, upper, "M0;M1", "fitness_only;M2",
                                   lambda v, lo, up: lo <= v < up))
    for signal, lower_cell, upper_cell, lower_name, upper_name in (("kernel_beta", m0, m1, "M0", "M1"),
                                                                    ("fe_beta", fitness_only, m2, "fitness_only", "M2")):
        lower, upper = _pooled([lower_cell], signal), _pooled([upper_cell], signal)
        midpoint = (lower.max() + upper.min()) / 2 if lower.size and upper.size else float("nan")
        rows.append(_threshold_row(signal, midpoint, lower, upper, lower_name, upper_name, lambda v, lo, up: lo < up))
    return rows


# ---------------------------------------------------------------- classifier
def _fmt(value):
    return format(float(value), ".4g")


def classify(signals, thresholds):
    """{fitness, pa, label, reason} of one cell from its signals ({name: number}, SIGNALS) and the thresholds ({name: value}).

    fitness = phi > T_phi and gain > T_gain and gain > gain_shuffle. PA reads kernel_beta_lo against T_kernel_beta when fitness is
    False and fe_beta against T_fe_beta when it is True (the kernel beta is not used then). A needed signal that is not finite
    gives label UNDETERMINED with the signal named in reason (fitness and pa are then None, or pa is None when only the PA signal is
    missing). ValueError for a threshold that is missing or not finite.
    """
    for name in THRESHOLDS:
        if name not in thresholds or not np.isfinite(thresholds[name]):
            raise ValueError(f"the rule needs a finite threshold {name!r}, got {thresholds.get(name)!r}")
    for name in ("phi", "gain", "gain_shuffle"):
        if not np.isfinite(signals.get(name, np.nan)):
            return {"fitness": None, "pa": None, "label": UNDETERMINED, "reason": f"{name} is not finite, fitness cannot be read"}
    phi, gain, shuffle = float(signals["phi"]), float(signals["gain"]), float(signals["gain_shuffle"])
    fitness = bool(phi > thresholds["phi"] and gain > thresholds["gain"] and gain > shuffle)
    fitness_reason = (f"fitness {'yes' if fitness else 'no'}: phi {_fmt(phi)} vs T_phi {_fmt(thresholds['phi'])}, gain {_fmt(gain)} "
                      f"vs T_gain {_fmt(thresholds['gain'])} and shuffle {_fmt(shuffle)}")
    signal, threshold = ("fe_beta", "fe_beta") if fitness else ("kernel_beta_lo", "kernel_beta")
    if not np.isfinite(signals.get(signal, np.nan)):
        return {"fitness": fitness, "pa": None, "label": UNDETERMINED,
                "reason": f"{fitness_reason}; {signal} is not finite, PA cannot be read"}
    value = float(signals[signal])
    pa = bool(value > thresholds[threshold])
    pa_reason = f"PA {'yes' if pa else 'no'}: {signal} {_fmt(value)} vs T_{threshold} {_fmt(thresholds[threshold])}"
    return {"fitness": fitness, "pa": pa, "label": LABELS[(pa, fitness)], "reason": f"{fitness_reason}; {pa_reason}"}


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
