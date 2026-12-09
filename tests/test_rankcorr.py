"""Tests for rq2lib/rankcorr.py: partial Spearman by rank residuals and its residualising parent bootstrap (OUT-03, D-12).

The method is the rank-residual recipe: rank both variables, regress each rank on the entry-month and family indicators, take the
Pearson correlation of the residuals (the idea of Liu et al. 2018, Biometrics 74(2):595). The bootstrap resamples parents with
replacement and repeats ranking and residualisation in every replicate, so its interval and the point estimate use one function.
All data here are generated in the tests with known answers; nothing is read from disk.

Run from the repo root after activating the venv:  python -m pytest tests/test_rankcorr.py
"""
import numpy as np
import pytest


def confounded(n=5000, months=20, seed=1, link=0.0):
    """Entry month drives both variables; within a month they share only `link` times a common signal."""
    rng = np.random.default_rng(seed)
    month = rng.integers(0, months, n)
    common = rng.normal(size=n)
    x = month + 3.0 * (rng.normal(size=n) + link * common)
    y = month + 3.0 * (rng.normal(size=n) + link * common)
    family = rng.integers(0, 3, n)
    return x, y, month, family


def test_confounded_pair():
    """Both variables rise with entry month and are independent within a month: unadjusted rho above 0.5, partial rho near 0."""
    from rq2lib import rankcorr
    x, y, month, family = confounded()
    assert rankcorr.unadjusted(x, y) > 0.5
    rho, n = rankcorr.partial_spearman(x, y, month, family)
    assert n == len(x)
    assert abs(rho) < 0.05


def test_true_association():
    """y = x + noise within months: a partial rho above 0.5 whose bootstrap interval excludes 0."""
    from rq2lib import rankcorr
    rng = np.random.default_rng(2)
    n = 3000
    month = rng.integers(0, 12, n)
    family = rng.integers(0, 4, n)
    x = month + rng.normal(size=n) * 2.0
    y = x + rng.normal(size=n)
    rho, _ = rankcorr.partial_spearman(x, y, month, family)
    assert rho > 0.5
    reps = rankcorr.bootstrap_partial(x, y, month, family, ("test_rankcorr", "true"), 40)
    lo, hi = rankcorr.interval(reps)
    assert lo > 0 and lo <= rho <= hi


def test_monotone_invariance():
    """A strictly increasing transform of either variable leaves the partial Spearman unchanged (ranks only)."""
    from rq2lib import rankcorr
    x, y, month, family = confounded(n=1500, link=1.0)
    base, _ = rankcorr.partial_spearman(x, y, month, family)
    moved, _ = rankcorr.partial_spearman(np.exp(x / 10.0), y, month, family)
    both, _ = rankcorr.partial_spearman(np.exp(x / 10.0), y ** 3 + 1e4, month, family)
    assert moved == pytest.approx(base, abs=1e-12)
    assert both == pytest.approx(base, abs=1e-12)


def test_nan_pairs_dropped():
    """A NaN in either variable drops that pair; n used is the number of pairs with both finite."""
    from rq2lib import rankcorr
    x, y, month, family = confounded(n=800, link=1.0)
    x2, y2 = x.copy(), y.copy()
    x2[:30] = np.nan
    y2[25:60] = np.nan
    keep = np.isfinite(x2) & np.isfinite(y2)
    rho, n = rankcorr.partial_spearman(x2, y2, month, family)
    assert n == int(keep.sum()) == 800 - 60
    want, n_want = rankcorr.partial_spearman(x[keep], y[keep], month[keep], family[keep])
    assert n_want == n and rho == pytest.approx(want, abs=1e-12)
    assert rankcorr.unadjusted(x2, y2) == pytest.approx(rankcorr.unadjusted(x[keep], y[keep]), abs=1e-12)


def test_bootstrap_repeats_residualisation():
    """The replicate rho of one resample is partial_spearman on the resampled arrays (re-ranked and re-residualised), not the point
    residuals resampled."""
    from rq2lib import rankcorr
    x, y, month, family = confounded(n=600, months=8, link=1.0, seed=5)
    labels = ("test_rankcorr", "repeat")
    reps = rankcorr.bootstrap_partial(x, y, month, family, labels, 4)
    assert reps.shape == (4,)
    for r in range(4):
        idx = rankcorr.resample_index(len(x), labels, r)
        want, _ = rankcorr.partial_spearman(x[idx], y[idx], month[idx], family[idx])
        assert reps[r] == pytest.approx(want, abs=1e-12)
        # the shortcut a wrong implementation would take: residualise once on the original data, then resample the residuals
        design = rankcorr.design(month, family)
        rx = rankcorr.residualise(rankcorr.ranks(x), design)
        ry = rankcorr.residualise(rankcorr.ranks(y), design)
        shortcut = float(np.corrcoef(rx[idx], ry[idx])[0, 1])
        assert abs(shortcut - want) > 1e-6


def test_bootstrap_deterministic():
    """The same labels give the same replicate rhos, other labels give other ones, and the stream of replicate r does not depend on reps."""
    from rq2lib import rankcorr
    x, y, month, family = confounded(n=400, link=1.0, seed=7)
    a = rankcorr.bootstrap_partial(x, y, month, family, ("test_rankcorr", "a"), 6)
    b = rankcorr.bootstrap_partial(x, y, month, family, ("test_rankcorr", "a"), 6)
    c = rankcorr.bootstrap_partial(x, y, month, family, ("test_rankcorr", "b"), 6)
    longer = rankcorr.bootstrap_partial(x, y, month, family, ("test_rankcorr", "a"), 9)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_array_equal(longer[:6], a)


def test_single_family_design():
    """One family level (a matched base unit) adds no family column: the design is an intercept plus month indicators, and the
    partial Spearman equals the one that controls for month alone."""
    from rq2lib import rankcorr
    x, y, month, _ = confounded(n=900, months=6, link=1.0, seed=9)
    family = np.zeros(len(x), np.int64)
    design = rankcorr.design(month, family)
    assert design.shape == (len(x), 1 + 5)
    assert np.all(design[:, 0] == 1.0)
    rho, n = rankcorr.partial_spearman(x, y, month, family)
    dummies = np.column_stack([np.ones(len(x))] + [(month == m).astype(float) for m in range(1, 6)])
    rx = rankcorr.ranks(x) - dummies @ np.linalg.lstsq(dummies, rankcorr.ranks(x), rcond=None)[0]
    ry = rankcorr.ranks(y) - dummies @ np.linalg.lstsq(dummies, rankcorr.ranks(y), rcond=None)[0]
    assert n == len(x)
    assert rho == pytest.approx(float(np.corrcoef(rx, ry)[0, 1]), abs=1e-10)
    both = rankcorr.design(month, np.arange(len(x)) % 3)
    assert both.shape == (len(x), 1 + 5 + 2)  # one level dropped per factor
