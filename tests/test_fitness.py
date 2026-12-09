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


# ---------------------------------------------------------------- more helpers
def month_ctx(counts, families=None):
    """A ctx with one entry cohort per month: counts[m] nodes enter in month m with one piece (month m, k 0, 1000 s) and one hit,
    plus one node per month with a piece and no hit. Returns (ctx, entry month of every node, node has a hit)."""
    n_months = len(counts)
    bounds = np.arange(n_months + 1, dtype=np.int64) * MONTH_SEC
    entry_month = np.concatenate([np.full(c + 1, m) for m, c in enumerate(counts)])
    has_hit = np.concatenate([np.r_[np.ones(c, bool), False] for c in counts])
    n = len(entry_month)
    hit_nodes = np.flatnonzero(has_hit)
    ctx = {"n_nodes": n, "months": np.arange(n_months), "bounds": bounds, "entry_sec": bounds[entry_month] + 10,
           "pieces": {"node": np.arange(n), "month": entry_month, "k": np.zeros(n, np.int64), "seconds": np.full(n, 1000)},
           "hit_parent": hit_nodes, "hit_month": entry_month[hit_nodes], "hit_k": np.zeros(len(hit_nodes), np.int64)}
    return ctx, entry_month, has_hit


ALLOWED = ("ctx", "a", "beta", "node_mask", "month_mask", "hit_mask", "cohort_family", "span_months", "min_cohort")
FORBIDDEN_PARTS = ("official", "flag", "root")


# ---------------------------------------------------------------- FIT-01
def test_signature_whitelist():
    """FIT-01: the parameters of estimate_eta are a subset of the whitelist and none can carry the official flag."""
    import inspect
    from rq2lib import fitness
    names = list(inspect.signature(fitness.estimate_eta).parameters)
    assert set(names) <= set(ALLOWED), sorted(set(names) - set(ALLOWED))
    assert not [n for n in names if any(part in n.lower() for part in FORBIDDEN_PARTS)]


def test_module_never_touches_official():
    """FIT-01: an AST walk of rq2lib/fitness.py finds no import of an official module and no official name, flag or series mask."""
    import ast
    import inspect
    from rq2lib import fitness
    tree = ast.parse(inspect.getsource(fitness))
    banned = {"official_flags", "series_mask", "read_official"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any("official" in name.lower() for name in names), names
        if isinstance(node, ast.Name):
            assert node.id not in banned and "official" not in node.id.lower(), node.id
        if isinstance(node, ast.Attribute):
            assert node.attr not in banned and "official" not in node.attr.lower(), node.attr
        if isinstance(node, ast.arg):
            assert "official" not in node.arg.lower(), node.arg


def test_ctx_extra_key_ignored():
    """FIT-01: an extra official key in ctx leaves every output unchanged (the function cannot see it)."""
    from rq2lib import fitness
    ctx, _, _ = panel(11, 600, 8, sigma=1.0, rate=0.3)
    base = fitness.estimate_eta(ctx, 1.0, 1.0, min_cohort=10)
    rng = np.random.default_rng(0)
    other = fitness.estimate_eta({**ctx, "is_official": rng.random(600) < 0.1}, 1.0, 1.0, min_cohort=10)
    for key in ("n", "expected", "mu", "eta", "in_pool", "cohort", "c"):
        np.testing.assert_array_equal(base[key], other[key], err_msg=key)


# ---------------------------------------------------------------- D-03 cohorts
def test_cohort_merge_forward_and_tail():
    """D-03: months merge forward to 30 nodes with a hit; the short tail merges backward; the merged list says so."""
    from rq2lib import fitness
    ctx, entry_month, has_hit = month_ctx((5, 10, 20, 40, 12))
    est = fitness.estimate_eta(ctx, 1.0, 1.0, min_cohort=30)
    cohorts = est["cohorts"]
    assert [(c["month_first"], c["month_last"]) for c in cohorts] == [(0, 2), (3, 4)]
    assert [c["n_with_hit"] for c in cohorts] == [35, 52]
    assert [c["merged"] for c in cohorts] == [True, True]
    assert [c["n_nodes"] for c in cohorts] == [38, 54]  # every month also has a node without a hit
    np.testing.assert_array_equal(est["cohort"], (entry_month >= 3).astype(int))
    unmerged = fitness.estimate_eta(month_ctx((40, 40))[0], 1.0, 1.0, min_cohort=30)["cohorts"]
    assert [(c["month_first"], c["month_last"], c["merged"]) for c in unmerged] == [(0, 0, False), (1, 1, False)]


def test_single_cohort_family():
    """D-03: a family with fewer than min_cohort nodes with a hit in total is one cohort, whatever its months."""
    from rq2lib import fitness
    ctx, entry_month, has_hit = month_ctx((40, 8, 7, 5))
    family = np.where(entry_month == 0, 0, 1)  # family 0: 40 nodes with a hit in month 0; family 1: 20 nodes with a hit in months 1-3
    est = fitness.estimate_eta(ctx, 1.0, 1.0, cohort_family=family, min_cohort=30)
    by_family = {c["family"]: c for c in est["cohorts"]}
    assert len(est["cohorts"]) == 2
    assert (by_family[1]["month_first"], by_family[1]["month_last"], by_family[1]["n_with_hit"]) == (1, 3, 20)
    assert by_family[1]["merged"] and not by_family[0]["merged"]


def test_multi_family_first():
    """D-03: a node in two families takes the first of params.FAMILIES; a node with no family gets its own code; n_multi counts."""
    from types import SimpleNamespace
    import pandas as pd
    from rq2lib import fitness, params
    net = SimpleNamespace(n_nodes=4, nodes=pd.DataFrame({"families": ["Mistral;Llama", "Qwen", "", "Gemma"]}))
    codes, n_multi = fitness.family_codes(net)
    assert list(codes) == [params.FAMILIES.index("Llama"), params.FAMILIES.index("Qwen"), len(params.FAMILIES),
                           params.FAMILIES.index("Gemma")]
    assert n_multi == 1


# ---------------------------------------------------------------- D-02 and D-04 hooks
def test_span_months():
    """D-02: span_months 2 drops pieces and hits after the second month since entry and nodes that entered in the last month."""
    from rq2lib import fitness
    ctx, _, _ = panel(21, 500, 8, rate=0.4)
    est = fitness.estimate_eta(ctx, 1.0, 1.0, span_months=2, min_cohort=5)
    bounds = ctx["bounds"]
    entry = np.clip(np.searchsorted(bounds, ctx["entry_sec"], side="right") - 1, 0, 7)
    p = ctx["pieces"]
    keep = (p["month"] - entry[p["node"]]) < 2
    np.testing.assert_array_equal(est["piece_keep"], keep)
    assert not est["in_pool"][entry == 7].any()
    assert est["in_pool"][(entry <= 6) & np.isin(np.arange(500), p["node"][keep])].all()
    hit_keep = (ctx["hit_month"] - entry[ctx["hit_parent"]]) < 2
    want = np.bincount(ctx["hit_parent"][hit_keep], minlength=500) * est["in_pool"]
    np.testing.assert_array_equal(est["n"], want)


def test_above_trunc_share():
    """D-04: the share of a node's expected hits from pieces above k_trunc, by hand: pieces at k 5 and 50, k_trunc 10."""
    from rq2lib import fitness
    ctx = {"n_nodes": 3, "months": np.arange(1), "bounds": np.array([0, MONTH_SEC], np.int64), "entry_sec": np.array([0, 0, 0]),
           "pieces": {"node": np.array([0, 0, 1]), "month": np.zeros(3, np.int64), "k": np.array([5, 50, 7]),
                      "seconds": np.array([100, 200, 300])},
           "hit_parent": np.array([0, 0, 1]), "hit_month": np.zeros(3, np.int64), "hit_k": np.array([5, 50, 7])}
    est = fitness.estimate_eta(ctx, 1.0, 1.0)
    share = fitness.above_trunc_share(ctx, est, 10)
    assert share[0] == pytest.approx((51 * 200) / (6 * 100 + 51 * 200))
    assert share[1] == 0.0
    assert np.isnan(share[2])  # node 2 has no piece: outside the pool


def test_extrapolation_every_degree():
    """D-04: E of a node with pieces up to k 1000 is the hand sum of c_m (k + a)^beta seconds over all its pieces, no truncation."""
    from rq2lib import fitness
    a, beta = 0.5, 0.9
    node = np.array([0, 0, 0, 1, 1, 1])
    month = np.array([0, 1, 2, 0, 1, 2])
    k = np.array([3, 40, 1000, 0, 2, 5])
    seconds = np.array([500, 700, 900, 400, 600, 800])
    hit_parent, hit_month = np.array([0, 0, 1, 1, 1, 0]), np.array([0, 2, 0, 1, 2, 2])
    ctx = {"n_nodes": 2, "months": np.arange(3), "bounds": np.arange(4, dtype=np.int64) * MONTH_SEC, "entry_sec": np.array([0, 0]),
           "pieces": {"node": node, "month": month, "k": k, "seconds": seconds},
           "hit_parent": hit_parent, "hit_month": hit_month, "hit_k": k[[0, 2, 3, 4, 5, 2]]}
    est = fitness.estimate_eta(ctx, a, beta)
    w = (k + a) ** beta * seconds
    S = np.array([w[month == m].sum() for m in range(3)])
    H = np.bincount(hit_month, minlength=3)
    c = H / S
    for i in (0, 1):
        assert est["expected"][i] == pytest.approx(float((c[month[node == i]] * w[node == i]).sum()), rel=1e-12)
    np.testing.assert_allclose(est["c"], c, rtol=1e-12)


# ---------------------------------------------------------------- known answers
# Measured once on calibration seeds 1 to 3 (8,000-node panel, sigma 1, rate 0.05, true a and beta): the Spearman rank correlation of
# eta-hat with the planted eta over the nodes with at least 10 hits was 0.941, 0.946 and 0.941; the 0.9 floor is the plan's, the
# asserted seeds below are disjoint from those.
PANEL_SEEDS = (101, 102, 103)


@pytest.mark.parametrize("seed", PANEL_SEEDS)
def test_planted_panel(seed):
    """D-01: a planted panel (lognormal eta sigma 1, exogenous degree path, 24 months, entries spread) estimated with the true (a, beta)
    gives a Spearman correlation of eta-hat with eta above 0.9 over the nodes with at least 10 hits."""
    from scipy import stats
    from rq2lib import fitness
    ctx, eta, _ = panel(seed, 8000, 24, a=1.0, beta=1.0, sigma=1.0, rate=0.05)
    est = fitness.estimate_eta(ctx, 1.0, 1.0)
    chosen = fitness.select_nodes(est["n"]) & est["in_pool"]
    assert chosen.sum() > 3000
    assert stats.spearmanr(est["eta"][chosen], eta[chosen]).statistic > 0.9


def test_panel_without_fitness_has_no_overdispersion():
    """D-06: a planted panel with no fitness gives a phi at the lower bound of the search (the null is about 0)."""
    from rq2lib import fitness
    ctx, _, _ = panel(7, 2000, 24, sigma=0.0, rate=0.1)
    est = fitness.estimate_eta(ctx, 1.0, 1.0)
    pool = est["in_pool"]
    phi = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    assert phi["converged"] and phi["phi"] < 0.01


def nb2_counts(rng, mu, phi):
    """NB2 counts with mean mu and variance mu + phi mu^2: Poisson of a gamma-mixed mean (mean 1, variance phi)."""
    return rng.poisson(mu * rng.gamma(1.0 / phi, phi, len(mu)))


def test_phi_recovery():
    """D-06: 20,000 NB2 counts with phi 0.5 around known mu give fit_phi within 10% of 0.5; Poisson counts give phi below 0.01."""
    from rq2lib import fitness
    rng = np.random.default_rng(3)
    mu = rng.uniform(1.0, 20.0, 20000)
    nb = fitness.fit_phi(nb2_counts(rng, mu, 0.5), mu)
    assert nb["converged"] and not nb["at_bound"]
    assert nb["phi"] == pytest.approx(0.5, rel=0.1)
    poisson = fitness.fit_phi(rng.poisson(mu), mu)
    assert poisson["converged"] and poisson["phi"] < 0.01


def test_phi_uses_zero_hit_nodes():
    """D-06: zero-count nodes are part of the likelihood (dropping them would bias phi), and nodes with mu 0 are left out."""
    from rq2lib import fitness
    rng = np.random.default_rng(4)
    mu = rng.uniform(0.2, 2.0, 20000)
    n = nb2_counts(rng, mu, 0.5)
    assert (n == 0).mean() > 0.3
    assert fitness.fit_phi(n, mu)["phi"] == pytest.approx(0.5, rel=0.1)
    with_empty = fitness.fit_phi(np.r_[n, np.zeros(50)], np.r_[mu, np.zeros(50)])
    assert with_empty["phi"] == fitness.fit_phi(n, mu)["phi"]


# ---------------------------------------------------------------- shrinkage, selection, rank p
def test_shrink():
    """D-05: the gamma-prior posterior mean (n + s) / (mu + s), s = 1 / phi: 1 without exposure, between n / mu and 1 otherwise."""
    from rq2lib import fitness
    assert fitness.shrink(0, 0, 0.5) == 1.0
    n, mu = np.array([0.0, 3.0, 12.0, 7.0]), np.array([4.0, 1.0, 5.0, 7.0])
    out = fitness.shrink(n, mu, 0.5)
    raw = n / mu
    assert (np.minimum(raw, 1.0) <= out + 1e-12).all() and (out <= np.maximum(raw, 1.0) + 1e-12).all()
    np.testing.assert_allclose(out, (n + 2.0) / (mu + 2.0))
    assert out[3] == pytest.approx(1.0)


def test_selection_boundary():
    """FIT-04: a node with exactly 10 hits is selected, one with 9 is not; coverage gives the nodes and their share of the hits."""
    from rq2lib import fitness
    n = np.array([9, 10, 11])
    selected = fitness.select_nodes(n)
    assert list(selected) == [False, True, True]
    cover = fitness.coverage(n, selected, np.ones(3, bool))
    assert cover["n_selected"] == 2 and cover["n_pool"] == 3 and cover["n_hits"] == 30
    assert cover["hit_share"] == pytest.approx(21 / 30) and cover["node_share"] == pytest.approx(2 / 3)
    assert fitness.MIN_HITS == 10


def test_selection_is_not_used_inside_the_estimator():
    """FIT-04: zero-hit nodes stay in the pool, in the cohort sums and in mu (selection is for reporting only)."""
    from rq2lib import fitness
    ctx, _, _ = panel(9, 300, 6, sigma=1.0, rate=0.1)
    est = fitness.estimate_eta(ctx, 1.0, 1.0, min_cohort=5)
    assert (est["n"][est["in_pool"]] == 0).any() and (est["n"][est["in_pool"]] < 10).sum() > (est["n"] >= 10).sum()
    assert est["mu"][est["in_pool"] & (est["n"] == 0)].min() > 0


def test_rank_p_ties():
    """FIT-04: rank p = (1 + #null >= observed) / (1 + n finite null); ties count against the observed; NaN without a null."""
    from rq2lib import fitness
    assert fitness.rank_p([1, 2, 3], 3) == pytest.approx(2 / 4)
    assert fitness.rank_p([1, 2, 3], 4) == pytest.approx(1 / 4)
    assert np.isnan(fitness.rank_p([], 1))
    assert np.isnan(fitness.rank_p([1, 2], float("nan")))
    assert fitness.rank_p([1, float("nan"), 3], 2) == pytest.approx(2 / 3)


def test_band_and_ccdf():
    """band summarises the finite values (ddof 1 sd); ccdf is the share at or above each grid point."""
    from rq2lib import fitness
    b = fitness.band([1.0, 2.0, 3.0, 4.0, float("nan")])
    assert b["n"] == 4 and b["mean"] == 2.5 and b["sd"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1)) and b["min"] == 1 and b["max"] == 4
    assert fitness.band([])["n"] == 0
    np.testing.assert_allclose(fitness.ccdf([0.5, 1.0, 2.0, 4.0], [0.1, 1.0, 3.0, 10.0]), [1.0, 0.75, 0.25, 0.0])
    assert np.isnan(fitness.ccdf([], [1.0])).all()
