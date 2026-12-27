"""The parameters that belong to a beta held fixed: those of M1 and M2 at beta 1, and those of the optional rung M1' at its upper limit (MODEL-01; D-03, plan 08-18).

M1 and M2 grow with weight k + a, that is with beta 1. The offset a of the headline kernel row was fitted together with a free beta, and the two move together, so that a does
not belong to a kernel with beta 1. Until the correction of 2026-12-27 (finding CR-02 of the Phase 8 review, made after the first score) both rungs grew with it. They now
take the a that maximises the same likelihood on the same hits with beta held at 1 (refit.fit_a_at_beta), and M2 the fitness spread that is read under that kernel
(refit.spread_under). No statistic of a validation table enters either.

The rung M1p grows with the measured headline beta of each group. The rung M1p_upper is the same rule at the largest exponent that the data allow: beta is the upper 95% limit of the group's
measured headline beta (column beta_hi of its kernel row in params_{version}.csv) and a is fitted again with beta held fixed there (refit.fit_a_at_beta), because a and
beta move together. rq2_growth/ladder_fixed_beta.py writes the file; ladder.settings reads it for M1, M2 and M1p_upper.

results/rq2/ladder_params.csv, one row per version, group (GROUPS) and row, COLUMNS in this order:

    version, group, row        row is "m1_m2" (required) or "m1p_upper" (the rows of the optional rung: all of them or none, has_upper); rows for the ends of the interval of the
                               joint fit (D-10) belong to a check that the owner cut (plan 08-19)
    beta, a, a_at_bound        the beta that is held (1, or the limit), the a fitted at it, and whether that a lies on a bound of the kernel fit
    beta_source                what the beta is, for the limit its file and column
    n_hits, k_trunc            the hits in the fit and the largest fitted degree, those of the headline fit
    phi, sigma                 of m1_m2: the overdispersion of the node counts under the kernel (a, 1), read as fitness_params_{version}.csv was, and sqrt(log(1 + phi));
                               empty for m1p_upper, which has no fitness
    note, sigma_note           "" when a, or the spread, is an estimate, else why it is not; such a row stays in the file and the rungs that need it are refused for its group
    provisional                True for a test run

The reader refuses, with a ValueError that names the file and the cell: a missing or unknown column, an unknown version, group or row, a row that is missing or there
twice, a provisional row, an estimate without a finite a > 0, a sigma that is not that of its phi, a beta of m1_m2 other than 1, and a beta of m1p_upper that is not above the
measured beta of its group or is not its upper limit. The last rule keeps the
joint-fit beta (about 1.31) out: it belongs to an age curve and is never used without it (D-03). A missing file raises FileNotFoundError naming the stage.

    ladder_params.write_ladder_params(rows)                 # a list of dicts with the keys COLUMNS
    frame = ladder_params.read_ladder_params()
    row = ladder_params.row_of(frame, "no_swarm", "Qwen", "m1p_upper")
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import params
from rq2lib.numbers import as_bool

RQ = "rq2"
NAME = "ladder_params"
STAGE = "rq2_growth/ladder_fixed_beta.py"
GROUPS = ("pooled",) + params.FAMILIES
ONE_ROW = "m1_m2"
UPPER_ROW = "m1p_upper"
ROWS = (ONE_ROW, UPPER_ROW)
REQUIRED_ROWS = (ONE_ROW,)
TYPES = {"version": "text", "group": "text", "row": "text", "beta": "float", "a": "float", "a_at_bound": "bool", "beta_source": "text", "n_hits": "int",
         "k_trunc": "int", "phi": "float", "sigma": "float", "note": "text", "sigma_note": "text", "provisional": "bool"}
COLUMNS = tuple(TYPES)
LIMIT_RTOL = 1e-7   # both files hold 8 significant digits
SIGMA_RTOL = 1e-6   # sigma is that of phi, both with 8 significant digits


def kernel_row(version, group):
    """(row, where) of the free-beta headline kernel row of a group: the primary row (pooled) or the (group, all, headline, family) row."""
    if group == "pooled":
        return params.primary_row(version), f"params_{version}.csv, the primary row"
    frame = params.read_params(version)
    rows = frame[(frame["group"] == group) & (frame["series"] == "all") & (frame["fit"] == "headline") & (frame["window"] == "family")]
    if len(rows) != 1:
        raise ValueError(f"params_{version}.csv has {len(rows)} rows for {group}/all/headline/family, expected exactly 1")
    return rows.iloc[0], f"params_{version}.csv, row {group}/all/headline/family"


def write_ladder_params(rows):
    """Write ladder_params.csv from one dict per row, sorted by version, group and row, 8 significant digits; returns the path."""
    frame = pd.DataFrame(list(rows))
    if set(frame.columns) != set(COLUMNS):
        raise ValueError(f"a row has exactly the keys {COLUMNS}, not {sorted(frame.columns)}")
    order = pd.DataFrame({"v": frame["version"].map(load.VERSIONS.index), "g": frame["group"].map(GROUPS.index), "r": frame["row"].map(ROWS.index)})
    frame = frame.loc[order.sort_values(["v", "g", "r"], kind="stable").index, list(COLUMNS)]
    return load.save_table(frame, NAME, RQ, float_format=params.FLOAT_FORMAT)


def path_of_file():
    """results/rq2/ladder_params.csv (HFG_RESULTS applies), whether it is there or not."""
    return load.results_dir(RQ) / f"{NAME}.csv"


def has_upper():
    """True when the file holds rows of the optional rung M1p_upper. The file alone does not say so: it is a parameter file of M1 and M2 as well."""
    path = path_of_file()
    if not path.is_file():
        return False
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    return "row" in frame.columns and bool((frame["row"] == UPPER_ROW).any())


def read_ladder_params(path=None):
    """The file as a typed DataFrame, sorted as it was written; path None means results/rq2/ladder_params.csv (HFG_RESULTS applies). Refusals: see the module docstring."""
    path = path_of_file() if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run {STAGE} (the rungs M1, M2 and M1p_upper are grown from it)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing, extra = [c for c in COLUMNS if c not in frame.columns], [c for c in frame.columns if c not in COLUMNS]
    if missing or extra:
        raise ValueError(f"{path} does not have the expected columns: missing {missing}, unknown {extra}")
    frame = frame[list(COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "bool":
            frame[column] = as_bool(frame[column])
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif kind == "float":
            frame[column] = pd.to_numeric(frame[column]).astype(float)
    if frame["provisional"].any():
        raise ValueError(f"{path} holds provisional rows; run {STAGE} without --provisional")
    have = list(zip(frame["version"], frame["group"], frame["row"]))
    want = [(v, g, r) for v in load.VERSIONS for g in GROUPS for r in ROWS if r in REQUIRED_ROWS or (frame["row"] == r).any()]
    for what, keys in (("unknown rows", [k for k in have if k not in want]), ("no row for", [k for k in want if k not in have]),
                       ("twice", [k for k in want if have.count(k) > 1])):
        if keys:
            raise ValueError(f"{path}: {what}: " + ", ".join(" ".join(k) for k in keys))
    for row in frame.itertuples(index=False):
        _check(row, f"{path}: {row.version} {row.group} {row.row}")
    return frame


def _check(row, where):
    """ValueError when a row holds no usable a although it has no note, or a beta or a spread that is not the one of its row."""
    if not row.note and not (np.isfinite(row.a) and row.a > 0):
        raise ValueError(f"{where}: a = {row.a:g} must be finite and above 0")
    if row.row == ONE_ROW:
        if row.beta != 1.0:
            raise ValueError(f"{where}: beta = {row.beta:g} is not 1, the beta that M1 and M2 grow with")
        if not row.sigma_note and not (np.isfinite(row.phi) and row.phi > 0 and np.isclose(row.sigma, np.sqrt(np.log1p(row.phi)), rtol=SIGMA_RTOL, atol=0.0)):
            raise ValueError(f"{where}: sigma = {row.sigma:g} is not that of phi = {row.phi:g}")
        return
    kernel, source = kernel_row(row.version, row.group)
    measured, limit = float(kernel["beta"]), float(kernel["beta_hi"])
    if not row.beta > measured:
        raise ValueError(f"{where}: beta = {row.beta:g} is not above the measured beta {measured:g} ({source})")
    if not np.isclose(row.beta, limit, rtol=LIMIT_RTOL, atol=0.0):
        raise ValueError(f"{where}: beta = {row.beta:g} is not the upper limit {limit:g} of the measured beta ({source}); the beta of the joint fit belongs to an age curve "
                         "and is never used without it (D-03)")


def row_of(frame, version, group, row):
    """The one row of a frame of read_ladder_params as a Series; ValueError when it is not there."""
    found = frame[(frame["version"] == version) & (frame["group"] == group) & (frame["row"] == row)]
    if len(found) != 1:
        raise ValueError(f"{NAME}.csv has {len(found)} rows for {version} {group} {row}, expected exactly 1")
    return found.iloc[0]


def upper_row(version, group):
    """(a, beta, where) of the rung M1p_upper; ValueError when the refit of the group is not an estimate (its note says why)."""
    row = row_of(read_ladder_params(), version, group, UPPER_ROW)
    where = f"{NAME}.csv, row {version} {group} {UPPER_ROW}"
    if row["note"]:
        raise ValueError(f"{where}: no estimate: {row['note']}")
    return float(row["a"]), float(row["beta"]), where


def one_row(version, group):
    """(a, where) of M1 and M2: the offset fitted with beta held at 1; ValueError when it is not an estimate."""
    row = row_of(read_ladder_params(), version, group, ONE_ROW)
    where = f"{NAME}.csv, row {version} {group} {ONE_ROW}"
    if row["note"]:
        raise ValueError(f"{where}: no estimate: {row['note']}")
    return float(row["a"]), where


def one_sigma(version, group):
    """(sigma, where) of M2: the lognormal spread of fitness read under the kernel of one_row; ValueError when it is not an estimate."""
    row = row_of(read_ladder_params(), version, group, ONE_ROW)
    where = f"{NAME}.csv, row {version} {group} {ONE_ROW}"
    if row["note"] or row["sigma_note"]:
        raise ValueError(f"{where}: no estimate of the spread: {row['note'] or row['sigma_note']}")
    return float(row["sigma"]), where
