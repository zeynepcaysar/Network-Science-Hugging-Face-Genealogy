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
"""
import numpy as np
from scipy import stats

import load

MIN_PAIRS = 3  # fewer pairs than this have no correlation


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


def residualise(r, X):
    """The residuals of r (a vector or the columns of a matrix) after least squares on the columns of X (np.linalg.lstsq)."""
    r = np.asarray(r, np.float64)
    coef = np.linalg.lstsq(X, r, rcond=None)[0]
    return r - X @ coef


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / scale) if scale > 0 else float("nan")


def partial_spearman(x, y, entry_month, family_code):
    """(rho, n_used): the partial Spearman of x and y given entry month and family, over the pairs with both x and y finite.

    The ranks are taken over those pairs, the design is built from the levels present in them, and rho is NaN for fewer than
    MIN_PAIRS pairs or when a residual vector is constant.
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if not (len(x) == len(y) == len(entry_month) == len(family_code)):
        raise ValueError("x, y, entry_month and family_code must have the same length")
    keep = np.isfinite(x) & np.isfinite(y)
    n = int(keep.sum())
    if n < MIN_PAIRS:
        return float("nan"), n
    both = np.column_stack([ranks(x[keep]), ranks(y[keep])])
    resid = residualise(both, design(np.asarray(entry_month)[keep], np.asarray(family_code)[keep]))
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
