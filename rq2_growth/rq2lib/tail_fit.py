"""The tail slope of the children counts, RQ1's fixed-x_min fit (MODEL-03, MODEL-05; D-14, D-15, D-17).

A discrete power law is fitted to the counts of children of at least 1 with x_min fixed (powerlaw.Fit(k, discrete=True, xmin=xmin), no search for
x_min), as rq1_structure/xmin_sensitivity.py does, and the exponent, its standard error and the number of models in the tail (k >= x_min, so a count
equal to x_min is in it) are returned. A tail of fewer than MIN_TAIL models gives NaN and the tail size, never a number (RQ1's rule, so the fits are
the same set). powerlaw looks for the exponent between 1 and 3 and no further: a steeper tail comes back as 3 with a finite standard error (WR-02 of the
Phase 8 review), and the notes say so (score_table.TAIL_BOUND). The stored slopes were not computed again, because the slope is a diagnostic. tests/test_tail_fit.py reproduces RQ1's committed exponents at x_min 5 and 20 to six digits.

The slope is a diagnostic row of the validation table (D-15): it is stored with every network and has no part in the rule that scores a rung, no
fail and no vote. The label of the shared fit stays AGREEMENT until Person A has agreed to it (D-17); the notes read that one constant.

    alpha, se, n_tail = tail_fit.tail_alpha(counts, 5)          # counts of children of each model, zeros allowed
    alpha, se, n_tail = tail_fit.alpha_of_hist((k, n), 5)       # the histogram of validation.degree_hist
"""
import warnings

import numpy as np
import powerlaw

XMIN = 5                              # D-14: the x_min of the comparison with Wei et al. (RQ1's choice)
MIN_TAIL = 50                         # fewer models at or above x_min give no fit (the same minimum as RQ1)
AGREEMENT = "proposed, not agreed"    # D-17: the label of the shared fit until Person A has agreed to it


def tail_alpha(counts, xmin=XMIN):
    """(alpha, se, n_tail) of the counts of children of at least 1 with x_min fixed; (NaN, NaN, n_tail) when n_tail < MIN_TAIL.

    ValueError for an x_min below 1. se is powerlaw's sigma of the exponent, (alpha - 1) / sqrt(n_tail).
    """
    xmin = int(xmin)
    if xmin < 1:
        raise ValueError(f"xmin must be at least 1, got {xmin}")
    k = np.asarray(counts, np.int64).ravel()
    k = k[k >= 1]
    n_tail = int((k >= xmin).sum())
    if n_tail < MIN_TAIL:
        return float("nan"), float("nan"), n_tail
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        fit = powerlaw.Fit(k, discrete=True, xmin=xmin, verbose=False)
        alpha, se = fit.power_law.alpha, fit.power_law.sigma
    return float(alpha), float(se), n_tail


def alpha_of_hist(hist, xmin=XMIN):
    """tail_alpha of a histogram (k, n): the child counts that occur and the number of models with each (validation.degree_hist)."""
    k, n = hist
    return tail_alpha(np.repeat(np.asarray(k, np.int64), np.asarray(n, np.int64)), xmin)
