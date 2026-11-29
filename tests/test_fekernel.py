"""Tests of the within-node (fixed-effect) kernel in rq2lib.fekernel: the Poisson model with a factor per node and a factor per month,
estimated by the conditional likelihood in which the node factors cancel (KERN-07, D-14).

The model: a node's hits in a (month, degree) piece are Poisson with mean eta_node * c_month * (k + a)^beta * seconds. Conditional on
the node's number of hits, they are multinomial over the node's pieces with probabilities proportional to c_month (k + a)^beta *
seconds, so the node factor eta (the fitness) drops out. What each group of tests proves:

- known answer: on a planted panel whose degree path is exogenous (drawn before and independent of the hits), the estimator recovers
  beta; the tolerance is measured on calibration seeds that are never asserted (rule below);
- the threshold: a node with exactly FE_MIN_HITS hits enters, one with one hit fewer does not; the edge-use denominator n_edges_pool
  counts the edges of every node of the node mask, selected or not, and equals bootstrap.row_data's;
- identification: the likelihood is invariant to a common scale of the month factors, and the fitted factors start with 1.0;
- the analytic gradient equals central finite differences;
- flags: a fit that runs to BETA_MIN says so, a fit with a above A_WEAK is flagged weak, and converged is the projected-gradient rule
  of kernel.GRAD_OK, not the optimiser's status;
- the chain (slow): a simulated M1 network goes through replay, net_context and fit_fe. The value is recorded, not asserted: the
  estimator is biased when the degree is fed back by the node's own hits (Wooldridge 1997), which kernel_fe.py documents by
  simulation.

Random numbers come only from np.random.default_rng with explicit integer seeds.

Run from the repo root after activating the venv:  python -m pytest tests/test_fekernel.py   (add -m slow for the chain case)
"""
import numpy as np
import pytest

from rq2lib import bootstrap, fekernel, kernel
from test_bootstrap import context, pa_net

# Tolerance rule, fixed here before any estimator existed: TOL_FE_BETA = 4 x the standard deviation of the fitted beta over
# TOL_SEEDS = range(1, 21), rounded up to two significant digits; the asserted seeds are disjoint from the calibration seeds.
# Measured over TOL_SEEDS on the 8,000-node panel of planted_ctx (20 fits, all converged, none on a bound): planted beta 1.0 has
# mean 1.0051 and sd 0.0377, so 4 x sd = 0.151 -> 0.16; planted beta 0.7 has mean 0.6963 and sd 0.0232, so 4 x sd = 0.093 -> 0.10;
# the larger of the two is used. Neither mean differs from the planted value by more than 1.4 standard errors of the mean, so
# there is no sign of bias on an exogenous path. (The RED commit carried the provisional 0.1 and a 400-node panel; on 400 nodes
# the sd is 0.15 to 0.17, a tolerance of 0.7 that would pass a beta of 0.4, so the panel was enlarged with the measurement.)
TOL_FE_BETA = 0.16
FE_SEEDS = (101, 102, 103)
TOL_SEEDS = tuple(range(1, 21))
SECONDS = 2_600_000.0


# ---------------------------------------------------------------- helpers
def planted_ctx(seed, beta, a=1.0, n_nodes=8000, n_months=24, mean_hits=30.0):
    """A minimal net_context (the keys fe_data reads) of a planted panel, and the true month factors.

    Node factors are lognormal, month factors lognormal, the degree path of every node is drawn first (a random non-decreasing
    walk), then the hits per (node, month) are Poisson(eta c (k + a)^beta seconds), scaled so that a node has mean_hits hits on
    average. The path is exogenous: it does not depend on the hits.
    """
    rng = np.random.default_rng(seed)
    eta = rng.lognormal(0.0, 1.0, n_nodes)
    c = np.exp(rng.normal(0.0, 0.3, n_months))
    k0 = rng.integers(0, 20, n_nodes)
    steps = rng.integers(0, 3, (n_nodes, n_months))
    k = k0[:, None] + np.cumsum(steps, axis=1) - steps  # the degree at the start of the month, non-decreasing
    weight = eta[:, None] * c[None, :] * (k + a) ** beta
    mean = weight * (mean_hits * n_nodes / weight.sum())
    counts = rng.poisson(mean)
    node = np.repeat(np.arange(n_nodes), n_months)
    month = np.tile(np.arange(n_months), n_nodes)
    pieces = {"node": node, "month": month, "k": k.ravel().astype(np.int64), "seconds": np.full(len(node), SECONDS)}
    take = np.repeat(np.arange(len(node)), counts.ravel())
    hit_parent = node[take]
    ctx = {"n_nodes": n_nodes, "months": np.arange(n_months), "pieces": pieces, "hit_parent": hit_parent,
           "hit_month": month[take], "hit_k": pieces["k"][take],
           "edges_per_node": np.bincount(hit_parent, minlength=n_nodes) + 3}  # every node also has 3 edges that were no hits
    return ctx, c


def hand_ctx(hits_per_node, n_months=3):
    """A ctx with one piece per (node, month) at degree month and the given number of hits per node, all in month 0 and 1 alternately."""
    n = len(hits_per_node)
    node = np.repeat(np.arange(n), n_months)
    month = np.tile(np.arange(n_months), n)
    k = month.astype(np.int64)
    hit_parent = np.repeat(np.arange(n), hits_per_node)
    hit_month = np.concatenate([np.arange(h) % 2 for h in hits_per_node]).astype(np.int64)
    return {"n_nodes": n, "months": np.arange(n_months), "pieces": {"node": node, "month": month, "k": k, "seconds": np.full(len(node), 1000.0)},
            "hit_parent": hit_parent, "hit_month": hit_month, "hit_k": hit_month.copy(),
            "edges_per_node": np.asarray(hits_per_node) + 5}


# ---------------------------------------------------------------- known answer
@pytest.mark.parametrize("beta", (1.0, 0.7))
@pytest.mark.parametrize("seed", FE_SEEDS)
def test_fe_recovers_exogenous(beta, seed):
    """Planted beta with an exogenous degree path: the conditional likelihood recovers it within TOL_FE_BETA, converged, off the bounds."""
    ctx, _ = planted_ctx(seed, beta)
    fit = fekernel.fit_fe(fekernel.fe_data(ctx))
    assert fit["converged"] and not fit["beta_at_bound"] and fit["fit_note"] == ""
    assert abs(fit["beta"] - beta) < TOL_FE_BETA, fit


def test_fit_is_bit_identical():
    """Fixed start point and tolerances: two runs on the same data return the same numbers."""
    ctx, _ = planted_ctx(5, 1.0)
    first, second = (fekernel.fit_fe(fekernel.fe_data(ctx)) for _ in range(2))
    assert first["beta"] == second["beta"] and first["a"] == second["a"] and first["loglik"] == second["loglik"]
    assert np.array_equal(first["month_factors"], second["month_factors"])


# ---------------------------------------------------------------- the threshold and the denominator
def test_min_hits_boundary():
    """A node with exactly FE_MIN_HITS hits is in, one with one fewer is out; the node and month masks act on the hits first."""
    assert fekernel.FE_MIN_HITS == 10
    ctx = hand_ctx([10, 9, 14])
    fd = fekernel.fe_data(ctx)
    assert list(fd["node_id"]) == [0, 2] and fd["n_nodes"] == 2 and fd["n_hits"] == 24
    assert list(fd["n_node"]) == [10.0, 14.0]
    only = fekernel.fe_data(ctx, node_mask=np.array([True, True, False]))
    assert list(only["node_id"]) == [0] and only["n_hits"] == 10
    thin = fekernel.fe_data(ctx, month_mask=np.array([True, False, False]))  # the odd hits of month 1 are removed: 5 and 7 hits are left
    assert thin["n_nodes"] == 0 and thin["n_hits"] == 0
    assert fekernel.fe_data(ctx, min_hits=9)["n_nodes"] == 3


def test_edge_pool_counts_every_node_of_the_mask():
    """n_edges_pool is the edge count of every node of the node mask, selected or not, any date; n_hits never exceeds it (SC4)."""
    ctx = hand_ctx([10, 9, 14])
    assert fekernel.fe_data(ctx)["n_edges_pool"] == (10 + 5) + (9 + 5) + (14 + 5)
    masked = fekernel.fe_data(ctx, node_mask=np.array([True, False, True]))
    assert masked["n_edges_pool"] == (10 + 5) + (14 + 5) and masked["n_hits"] <= masked["n_edges_pool"]


def test_edge_pool_equals_row_data_on_a_real_context():
    """On a context built by bootstrap.net_context, n_edges_pool is row_data's for the same node mask, and fe_data keeps counted hits only."""
    net = pa_net(3)
    _, _, _, ctx = context(net)
    for mask in (None, np.arange(net.n_nodes) % 2 == 0):
        fd = fekernel.fe_data(ctx, node_mask=mask)
        rd = bootstrap.row_data(ctx, node_mask=mask)
        assert fd["n_edges_pool"] == rd["n_edges_pool"]
        assert 0 < fd["n_hits"] <= fd["n_edges_pool"] and fd["n_edges_pool"] == int(ctx["edges_per_node"][mask].sum() if mask is not None else ctx["edges_per_node"].sum())
        assert fd["n_hits"] == int(fd["h"].sum())


# ---------------------------------------------------------------- identification and gradient
def test_month_factor_identification():
    """A common scale of the month factors leaves the log-likelihood unchanged; the fitted factors start with 1.0."""
    ctx, _ = planted_ctx(7, 1.0, n_nodes=120)
    fd = fekernel.fe_data(ctx)
    rng = np.random.default_rng(11)
    factors = np.exp(rng.normal(0.0, 0.4, fd["n_months"]))
    base = fekernel.fe_loglik(fd, 1.3, 0.8, factors)
    for scale in (0.01, 7.0, 1e4):
        assert fekernel.fe_loglik(fd, 1.3, 0.8, factors * scale) == pytest.approx(base, rel=1e-9)
    fit = fekernel.fit_fe(fd)
    assert fit["month_factors"][0] == 1.0 and len(fit["month_factors"]) == fd["n_months"]
    assert fit["loglik"] == pytest.approx(fekernel.fe_loglik(fd, fit["a"], fit["beta"], fit["month_factors"]), rel=1e-12)


def test_months_without_selected_hits_are_left_out():
    """A month in which no selected node has a hit has no factor: it is not part of the compact month index."""
    ctx, _ = planted_ctx(8, 1.0, n_nodes=120, n_months=12)
    drop = ctx["hit_month"] != 5
    for name in ("hit_parent", "hit_month", "hit_k"):
        ctx[name] = ctx[name][drop]
    fd = fekernel.fe_data(ctx)
    assert fd["n_months"] == 11 and 5 not in set(fd["month_id"])
    assert int(fd["month"].max()) == 10


def test_gradient_matches_finite_differences():
    """The analytic gradient of the per-hit objective equals central finite differences within 1e-6 relative, at three random points."""
    ctx, _ = planted_ctx(9, 1.0, n_nodes=80, n_months=8)
    fd = fekernel.fe_data(ctx)
    rng = np.random.default_rng(13)
    for _ in range(3):
        x = np.concatenate([[rng.uniform(-1.0, 2.0), rng.uniform(-0.5, 2.0)], rng.normal(0.0, 0.3, fd["n_months"] - 1)])
        _, grad = fekernel._objective(fd, x)
        numeric = np.empty_like(x)
        for i in range(len(x)):
            step = np.zeros(len(x))
            step[i] = 1e-5
            numeric[i] = (fekernel._objective(fd, x + step)[0] - fekernel._objective(fd, x - step)[0]) / 2e-5
        assert np.max(np.abs(grad - numeric)) <= 1e-6 * np.max(np.abs(grad))


# ---------------------------------------------------------------- flags
def exact_fd(ctx, a, beta, total=2000.0):
    """The fe_data of ctx with its hit counts replaced by the exact expected multinomial counts of (a, beta): noise-free, so the MLE is the planted point."""
    fd = fekernel.fe_data(ctx)
    w = (fd["k"] + a) ** beta * fd["sec"]
    d = np.bincount(fd["node"], weights=w, minlength=fd["n_nodes"])
    fd["n_node"] = np.full(fd["n_nodes"], total)
    fd["h"] = total * w / d[fd["node"]]
    fd["n_hits"] = int(round(fd["h"].sum()))
    return fd


def test_beta_at_bound_is_flagged():
    """Hits that fall steeply with the degree (planted beta -3) put the fit on BETA_MIN, and the fit says so instead of reading it as interior."""
    ctx, _ = planted_ctx(21, -3.0)
    fit = fekernel.fit_fe(fekernel.fe_data(ctx))
    assert fit["beta_at_bound"] is True and fit["beta"] == pytest.approx(kernel.BETA_MIN, abs=1e-9)


def test_a_weak_is_flagged():
    """A planted a of 300 (a flat kernel over the observed degrees) comes back above A_WEAK and is flagged a_weak; the fit is interior in beta."""
    ctx, _ = planted_ctx(22, 1.5, a=300.0, n_nodes=100)
    fit = fekernel.fit_fe(exact_fd(ctx, 300.0, 1.5))
    assert fit["a"] > fekernel.A_WEAK and fit["a_weak"] is True and not fit["beta_at_bound"]
    assert fit["beta"] == pytest.approx(1.5, abs=1e-3) and fit["a"] == pytest.approx(300.0, rel=0.02)
    plain = fekernel.fit_fe(exact_fd(ctx, 1.0, 1.0))
    assert plain["a_weak"] is False and plain["a"] == pytest.approx(1.0, rel=0.02)


def test_converged_is_the_projected_gradient_rule():
    """converged reads max |projected gradient| < kernel.GRAD_OK at the returned point, never the optimiser's status."""
    ctx, _ = planted_ctx(23, 1.0, n_nodes=120)
    fd = fekernel.fe_data(ctx)
    good = fekernel.fit_fe(fd)
    assert good["converged"] is True and kernel.GRAD_OK == 1e-6
    x = np.concatenate([[np.log(good["a"]), good["beta"]], np.log(good["month_factors"][1:])])
    bounds = fekernel.bounds_of(fd)
    assert np.max(np.abs(kernel._projected_gradient(x, fekernel._objective(fd, x)[1], bounds))) < kernel.GRAD_OK
    assert fekernel.fit_fe(fd, maxiter=1)["converged"] is False


def test_no_qualifying_node_has_no_fit():
    """No node with enough hits: empty estimates (NaN), the reason in fit_note, n_nodes 0, never an exception."""
    fit = fekernel.fit_fe(fekernel.fe_data(hand_ctx([4, 5])))
    assert fit["n_nodes"] == 0 and fit["n_hits"] == 0 and np.isnan(fit["beta"]) and np.isnan(fit["a"])
    assert fit["fit_note"] and fit["converged"] is False and not fit["beta_at_bound"] and not fit["a_weak"]


# ---------------------------------------------------------------- the chain on a simulated network
@pytest.mark.slow
def test_fe_on_simulated_m1_runs():
    """A simulated M1 network (beta = 1 planted) goes through the real chain: finite FE beta, qualifying nodes.

    The value is recorded in the comment, not asserted: the estimator is biased on M1 because the degree is fed back by the node's
    own hits (research Pitfall 1: the prototype returned the lower bound on the no_swarm schedule). kernel_fe.py reads it against its
    simulated distribution. Recorded at the GREEN commit: 320 qualifying nodes, 6,254 hits in one month, FE (a, beta) = (0.029, -1.0 on
    the bound), the research flag reproduced.
    """
    import load
    from rq2lib import events, exposure
    sim = load.simulate(load.synthetic_arrivals(20000, n_roots=50, m=1), "M1", a=1.0, seed=("test_fekernel", 1))
    start, end = events.family_window(sim, end="1970-02-01T00:00:00Z")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)
    ctx = bootstrap.net_context(sim, rep, bounds, months, "sim", "test_fekernel")
    fit = fekernel.fit_fe(fekernel.fe_data(ctx))
    assert fit["n_nodes"] > 0 and np.isfinite(fit["beta"]) and np.isfinite(fit["a"])
