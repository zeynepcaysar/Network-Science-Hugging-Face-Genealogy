"""Tests for the fitness estimator rq2_growth/rq2lib/fitness.py (FIT-01, FIT-03, FIT-04; D-01 to D-04, D-06), plan 06-02.

The module has no I/O, so the tests build small contexts by hand (the keys estimate_eta reads: n_nodes, months, bounds, entry_sec,
pieces with node, month, k and seconds, and the hit arrays) and a planted Poisson panel written here from scratch. Nothing is
imported from the stage scripts and nothing is written.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness.py
"""
import numpy as np
import pytest

MONTH_SEC = 2_600_000


# ---------------------------------------------------------------- helpers
def panel(seed, n_nodes, n_months, a=1.0, beta=1.0, sigma=0.0, rate=0.02, spread=True):
    """A ctx of a planted Poisson panel and its truth: (ctx, eta, c).

    Node factors eta are lognormal(0, sigma) (all 1 for sigma 0), month factors c lognormal(0, 0.3), entry months spread over the
    window, the degree path of every node an exogenous non-decreasing walk drawn before the hits, and the hits per (node, month)
    Poisson(rate eta c (k + a)^beta seconds / MONTH_SEC) with the seconds of the month the node was in the pool.
    """
    rng = np.random.default_rng(seed)
    bounds = np.arange(n_months + 1, dtype=np.int64) * MONTH_SEC
    entry_month = rng.integers(0, n_months, n_nodes) if spread else np.zeros(n_nodes, np.int64)
    entry_sec = bounds[entry_month] + rng.integers(0, MONTH_SEC // 2, n_nodes)
    eta = np.exp(rng.normal(0.0, sigma, n_nodes)) if sigma > 0 else np.ones(n_nodes)
    c = np.exp(rng.normal(0.0, 0.3, n_months))
    k0 = rng.integers(0, 5, n_nodes)
    steps = rng.integers(0, 3, (n_nodes, n_months))
    k_grid = k0[:, None] + np.cumsum(steps, axis=1) - steps
    node = np.repeat(np.arange(n_nodes), n_months)
    month = np.tile(np.arange(n_months), n_nodes)
    keep = month >= entry_month[node]
    node, month = node[keep], month[keep]
    k = k_grid[node, month].astype(np.int64)
    seconds = (bounds[month + 1] - np.maximum(bounds[month], entry_sec[node])).astype(np.int64)
    lam = rate * eta[node] * c[month] * (k + a) ** beta * seconds / MONTH_SEC
    counts = rng.poisson(lam)
    take = np.repeat(np.arange(len(node)), counts)
    ctx = {"n_nodes": n_nodes, "months": np.arange(n_months), "bounds": bounds, "entry_sec": entry_sec,
           "pieces": {"node": node, "month": month, "k": k, "seconds": seconds},
           "hit_parent": node[take], "hit_month": month[take], "hit_k": k[take]}
    return ctx, eta, c


# ---------------------------------------------------------------- tracer
def test_cohort_sums():
    """D-01: within every cohort the sum of n equals the sum of mu to 1e-9 relative; eta is NaN outside the pool."""
    from rq2lib import fitness
    ctx, _, _ = panel(5, 400, 6, sigma=0.8, rate=0.5)
    in_mask = np.ones(400, bool)
    in_mask[::7] = False  # nodes the caller leaves out of the pool
    est = fitness.estimate_eta(ctx, 1.0, 1.0, node_mask=in_mask, min_cohort=5)
    assert not est["in_pool"][~in_mask].any()
    assert np.isnan(est["eta"][~est["in_pool"]]).all()
    assert (est["cohort"][~est["in_pool"]] == -1).all()
    assert est["in_pool"].sum() > 300
    for j in range(len(est["cohorts"])):
        members = est["cohort"] == j
        assert members.any()
        total_n, total_mu = est["n"][members].sum(), est["mu"][members].sum()
        assert total_n > 0
        assert total_mu == pytest.approx(total_n, rel=1e-9)
    assert (est["mu"][~est["in_pool"]] == 0).all()
