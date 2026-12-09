"""Partial Spearman correlation and its residualising parent bootstrap (OUT-03, D-12), as pure functions on arrays.

The method is the rank-residual recipe of covariate-adjusted Spearman correlation (the basis is Liu et al. 2018, Biometrics
74(2):595): rank both variables over the pairs where both are finite, regress each rank on an intercept plus indicator columns for
the entry month and the family (np.linalg.lstsq, one level of each factor dropped), and take the Pearson correlation of the two
residual vectors. A factor with a single level contributes no indicator column, so a design inside one family (a matched base unit)
residualises on entry month alone. Ranks are average ranks (scipy.stats.rankdata), so a strictly increasing transform of either
variable leaves the result unchanged.

The interval resamples parents (the rows of the arrays) with replacement and repeats the ranking and the residualisation in every
replicate, on the resampled arrays, with the same function that gives the point estimate: bootstrap_partial calls partial_spearman
and nothing else. Resampling the residuals of the original data would ignore that the ranks and the fit move with the sample and
would give too narrow an interval. The replicate r of a stream labelled `labels` draws its indices from load.rng_for(*labels, r), so
the result does not depend on how many replicates are asked for, and several measures can share one stream (the same parents are
drawn for every measure of a set).

    rho, n = partial_spearman(x, y, entry_month, family_code)
    reps = bootstrap_partial(x, y, entry_month, family_code, ("fitness_outside", "no_swarm", "headline"), 1000)
    lo, hi = interval(reps)

The OUT-03 stage builds its inputs with measure_arrays (the five outside measures of D-12 per node) and its rows with set_rows (one
row per node set and measure, one resample stream per set shared by every measure of the set), so the matched-base rows of plan
06-12 come from the very same code.
"""
import numpy as np
import pandas as pd
from scipy import stats

import load

MIN_PAIRS = 3          # fewer pairs than this have no correlation
MIN_RESIDUAL_DF = 3    # fewer residual degrees of freedom (pairs minus the rank of the design) than this give NaN, not a spurious rho
MEASURES = (("downloads_per_day", "primary"), ("downloads_30d", "secondary"), ("likes", "secondary"), ("log_params", "primary"),
            ("official", "control"))  # D-12 measures and their roles; downloads_all_time per day is the pre-registered primary (P4 D-06)
SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------- method
def ranks(x):
    """Average ranks (ties share the mean rank) of a 1-D array, as float64."""
    return stats.rankdata(np.asarray(x, np.float64), method="average")


def _indicators(levels):
    """Indicator columns of every level but the first (sorted) one; no column for a factor with a single level."""
    values = np.unique(levels)
    return [(levels == value).astype(np.float64) for value in values[1:]]


def design(entry_month, family_code):
    """Design matrix (n, p): an intercept, then indicator columns for the entry month and for the family, one level dropped per factor."""
    entry_month, family_code = np.asarray(entry_month), np.asarray(family_code)
    if len(entry_month) != len(family_code):
        raise ValueError(f"entry_month has {len(entry_month)} entries and family_code {len(family_code)}")
    columns = [np.ones(len(entry_month), np.float64)] + _indicators(entry_month) + _indicators(family_code)
    return np.column_stack(columns)


def _residuals_and_rank(r, X):
    r = np.asarray(r, np.float64)
    coef, _, rank, _ = np.linalg.lstsq(X, r, rcond=None)
    return r - X @ coef, int(rank)


def residualise(r, X):
    """The residuals of r (a vector or the columns of a matrix) after least squares on the columns of X (np.linalg.lstsq)."""
    return _residuals_and_rank(r, X)[0]


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / scale) if scale > 0 else float("nan")


def partial_spearman(x, y, entry_month, family_code):
    """(rho, n_used): the partial Spearman of x and y given entry month and family, over the pairs with both x and y finite.

    The ranks are taken over those pairs, the design is built from the levels present in them, and rho is NaN for fewer than
    MIN_PAIRS pairs, for fewer than MIN_RESIDUAL_DF residual degrees of freedom (a design that nearly saturates the pairs leaves
    residuals that are rounding noise) or when a residual vector is constant.
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if not (len(x) == len(y) == len(entry_month) == len(family_code)):
        raise ValueError("x, y, entry_month and family_code must have the same length")
    keep = np.isfinite(x) & np.isfinite(y)
    n = int(keep.sum())
    if n < MIN_PAIRS:
        return float("nan"), n
    both = np.column_stack([ranks(x[keep]), ranks(y[keep])])
    resid, rank = _residuals_and_rank(both, design(np.asarray(entry_month)[keep], np.asarray(family_code)[keep]))
    if n - rank < MIN_RESIDUAL_DF:
        return float("nan"), n
    return _pearson(resid[:, 0], resid[:, 1]), n


def unadjusted(x, y):
    """Spearman rho (scipy.stats.spearmanr) over the pairs with both finite; NaN for fewer than MIN_PAIRS pairs or a constant variable."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < MIN_PAIRS or np.ptp(x[keep]) == 0 or np.ptp(y[keep]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[keep], y[keep])[0])


# ---------------------------------------------------------------- bootstrap
def resample_index(n, labels, r):
    """The n parent indices of replicate r of the stream `labels`: draws with replacement from load.rng_for(*labels, r)."""
    return load.rng_for(*labels, r).integers(0, n, n)


def bootstrap_partial(x, y, entry_month, family_code, labels, reps):
    """The replicate partial Spearman rhos (float array of length reps): each replicate resamples the parents and recomputes everything."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    entry_month, family_code = np.asarray(entry_month), np.asarray(family_code)
    out = np.full(int(reps), np.nan)
    for r in range(int(reps)):
        idx = resample_index(len(x), labels, r)
        out[r] = partial_spearman(x[idx], y[idx], entry_month[idx], family_code[idx])[0]
    return out


def interval(values):
    """(2.5th, 97.5th percentile) of the finite values, linear interpolation; (NaN, NaN) when none is finite."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5], method="linear")
    return float(lo), float(hi)


# ---------------------------------------------------------------- OUT-03 inputs and rows (D-12)
def _aligned(frame, ids, values):
    """float array per id: values (one per row of frame) joined by the frame's id column; NaN for an id the frame lacks."""
    position = pd.Index(frame["id"].to_numpy(object)).get_indexer(np.asarray(ids, dtype=object))
    out = np.full(len(position), np.nan)
    found = position >= 0
    out[found] = np.asarray(values, np.float64)[position[found]]
    return out


def _numeric(column):
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def measure_arrays(ids, created_sec, family_node, outside_frame, size_frame, official):
    """{measure: (role, float array per node)} for the five MEASURES, NaN outside a measure's domain or where a value is missing.

    ids and created_sec are per node (created_sec with load.NO_TIME for an undated node); family_node is a bool per node;
    outside_frame (id, downloads_all_time, downloads_30d, likes, fetched_at) and size_frame (id, params) are joined by id; official
    is a bool per node that the caller computes after eta exists. downloads_per_day is downloads_all_time divided by the days from
    the node's creation to the fetch date of its row (D-12, age-normalised); an undated node, a missing count or a creation date at
    or after the fetch date gives NaN. log_params is the natural log of the total parameter count (ranks only, so the base does not
    matter); official is 1.0 or 0.0 on family nodes and NaN elsewhere (the positive control runs on family nodes, P4 D-07).
    """
    created_sec, family_node, official = np.asarray(created_sec, np.int64), np.asarray(family_node, bool), np.asarray(official, bool)
    n = len(created_sec)
    if not (len(ids) == len(family_node) == len(official) == n):
        raise ValueError("ids, created_sec, family_node and official must have the same length")
    fetched = pd.to_datetime(outside_frame["fetched_at"], utc=True, format="ISO8601", errors="coerce")
    fetched_sec = _aligned(outside_frame, ids, (fetched - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(np.float64))
    days = np.where(created_sec == load.NO_TIME, np.nan, (fetched_sec - created_sec) / SECONDS_PER_DAY)
    days[~(days > 0)] = np.nan
    total = _aligned(outside_frame, ids, _numeric(outside_frame["downloads_all_time"]))
    params = _aligned(size_frame, ids, _numeric(size_frame["params"]))
    log_params = np.full(n, np.nan)
    log_params[params > 0] = np.log(params[params > 0])
    flag = np.full(n, np.nan)
    flag[family_node] = official[family_node].astype(np.float64)
    arrays = {"downloads_per_day": total / days, "downloads_30d": _aligned(outside_frame, ids, _numeric(outside_frame["downloads_30d"])),
              "likes": _aligned(outside_frame, ids, _numeric(outside_frame["likes"])), "log_params": log_params, "official": flag}
    return {name: (role, arrays[name]) for name, role in MEASURES}


def set_rows(sets, measures, entry_month, family_code, labels, reps):
    """One dict per (set, measure), sets outer and measures inner, in input order.

    sets is {set name: eta array per node, NaN outside the set}; measures is the measure_arrays result; entry_month and
    family_code are the control arrays per node; labels is the stream prefix: the replicates of a set draw from
    rng_for(*labels, set name, r), the same parents for every measure of the set. Row keys: set, measure, role, n (pairs used),
    n_dropped (set nodes without a value of the measure, so n + n_dropped is the set size), rho (partial Spearman), rho_lo and
    rho_hi (percentile interval of the residualising parent bootstrap), rho_unadjusted (plain Spearman of the same pairs) and reps.
    """
    entry_month, family_code = np.asarray(entry_month), np.asarray(family_code)
    rows = []
    for name, eta in sets.items():
        eta = np.asarray(eta, np.float64)
        members = np.flatnonzero(np.isfinite(eta))
        eta_set, month_set, family_set = eta[members], entry_month[members], family_code[members]
        for measure, (role, values) in measures.items():
            values = np.asarray(values, np.float64)[members]
            rho, n = partial_spearman(eta_set, values, month_set, family_set)
            lo, hi = interval(bootstrap_partial(eta_set, values, month_set, family_set, tuple(labels) + (name,), reps))
            rows.append({"set": name, "measure": measure, "role": role, "n": n, "n_dropped": int(len(members)) - n, "rho": rho,
                         "rho_lo": lo, "rho_hi": hi, "rho_unadjusted": unadjusted(eta_set, values), "reps": int(reps)})
    return rows
