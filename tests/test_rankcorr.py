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


def test_no_residual_degrees_of_freedom():
    """A design that leaves no residual degrees of freedom (every pair in its own month) gives NaN, not a spurious rho."""
    from rq2lib import rankcorr
    rng = np.random.default_rng(11)
    x, y = rng.normal(size=30), rng.normal(size=30)
    rho, n = rankcorr.partial_spearman(x, y, np.arange(30), np.zeros(30, np.int64))
    assert n == 30 and np.isnan(rho)
    rho_ok, _ = rankcorr.partial_spearman(x, y, np.arange(30) % 5, np.zeros(30, np.int64))
    assert np.isfinite(rho_ok)


# ---------------------------------------------------------------- plan 06-05 Task 3: the OUT-03 measure arrays and rows
def test_measure_arrays_domains():
    """downloads_per_day is all-time downloads over days from creation to the fetch date; a node without a creation date or with a
    missing value gives NaN; official is 0/1 on family nodes and NaN elsewhere; frames are joined by id, in any order."""
    import pandas as pd
    import load
    from rq2lib import rankcorr
    fetched = "2026-11-05T12:00:00+00:00"
    fetch_sec = int(pd.Timestamp(fetched).timestamp())
    ids = np.array(["a", "b", "c"], dtype=object)
    created = np.array([fetch_sec - 10 * 86400, load.NO_TIME, fetch_sec - 5 * 86400], np.int64)
    family_node = np.array([True, True, False])
    outside = pd.DataFrame({"id": ["c", "a", "b"], "downloads_all_time": pd.array([pd.NA, 100, 70], dtype="Int64"),
                            "downloads_30d": pd.array([3, 30, 20], dtype="Int64"), "likes": pd.array([3, pd.NA, 2], dtype="Int64"),
                            "fetched_at": [fetched] * 3})
    size = pd.DataFrame({"id": ["b", "c", "a"], "params": pd.array([pd.NA, 10 ** 9, 7 * 10 ** 9], dtype="Int64")})
    out = rankcorr.measure_arrays(ids, created, family_node, outside, size, np.array([True, False, True]))
    assert [(name, role) for name, (role, _) in out.items()] == [
        ("downloads_per_day", "primary"), ("downloads_30d", "secondary"), ("likes", "secondary"), ("log_params", "primary"),
        ("official", "control")]
    per_day = out["downloads_per_day"][1]
    assert per_day[0] == pytest.approx(10.0) and np.isnan(per_day[1]) and np.isnan(per_day[2])
    np.testing.assert_array_equal(out["downloads_30d"][1], [30.0, 20.0, 3.0])
    np.testing.assert_array_equal(out["likes"][1], [np.nan, 2.0, 3.0])
    np.testing.assert_allclose(out["log_params"][1], [np.log(7e9), np.nan, np.log(1e9)])
    np.testing.assert_array_equal(out["official"][1], [1.0, 0.0, np.nan])
    for _, values in out.values():
        assert values.shape == (3,) and values.dtype == np.float64


def test_set_rows_order():
    """set_rows gives one row per (set, measure) in input order, n + n_dropped is the set size, and every measure of a set shares
    one replicate stream (labels + (set,))."""
    from rq2lib import rankcorr
    rng = np.random.default_rng(3)
    n = 300
    month, family = rng.integers(0, 6, n), rng.integers(0, 2, n)
    base = rng.normal(size=n)
    eta_a = np.where(np.arange(n) < 200, base, np.nan)
    eta_b = np.where(np.arange(n) >= 100, base, np.nan)
    first = base + rng.normal(size=n)
    first[::10] = np.nan
    measures = {"first": ("primary", first), "copy": ("secondary", first.copy())}
    labels = ("test_rankcorr", "rows")
    rows = rankcorr.set_rows({"A": eta_a, "B": eta_b}, measures, month, family, labels, 12)
    assert [(r["set"], r["measure"]) for r in rows] == [("A", "first"), ("A", "copy"), ("B", "first"), ("B", "copy")]
    assert [r["role"] for r in rows] == ["primary", "secondary", "primary", "secondary"]
    assert all(r["n"] + r["n_dropped"] == 200 and r["reps"] == 12 for r in rows)
    assert rows[0]["n_dropped"] == int(np.isnan(first[:200]).sum())
    assert (rows[0]["rho"], rows[0]["rho_lo"], rows[0]["rho_hi"]) == (rows[1]["rho"], rows[1]["rho_lo"], rows[1]["rho_hi"])
    members = np.isfinite(eta_a)
    boot = rankcorr.bootstrap_partial(eta_a[members], first[members], month[members], family[members], labels + ("A",), 12)
    lo, hi = rankcorr.interval(boot)
    assert (rows[0]["rho_lo"], rows[0]["rho_hi"]) == pytest.approx((lo, hi), abs=1e-12)
    want, _ = rankcorr.partial_spearman(eta_a[members], first[members], month[members], family[members])
    assert rows[0]["rho"] == pytest.approx(want, abs=1e-12)
    assert rows[0]["rho_unadjusted"] == pytest.approx(rankcorr.unadjusted(eta_a, first), abs=1e-12)
    assert rows[0]["rho_lo"] != rows[2]["rho_lo"]  # another set draws another stream
