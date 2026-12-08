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
- two peaks: the profile over log a can have two peaks (a small a with beta near 0, a large a with a large beta). On planted Poisson
  panels where the descent from START ends on the lower peak, the fit is at least as good as every point of the test's own exact
  profile (within kernel.PROFILE_TOL), converged, with the flags of the higher peak; where it ends on the highest peak (one peak, or
  the higher of two), L-BFGS-B over the full parameter vector runs once and the fit is its end point bit for bit; a restart that
  maxiter stops short of the higher peak is put through the gradient test again (not converged when no restart is left, else
  restarted from its own end), and a descent that fails the gradient test is never profile-checked: it is restarted from its own end
  (not converged when no restart is left), whatever the profile check would say;
- gradient-failure restart: a descent that fails the gradient test is restarted from its own end point and both tests run again at
  the better point (a warm start that stops short reaches the maximum of the exact profile, converged);
- the chain (slow): a simulated M1 network goes through replay, net_context and fit_fe. The value is recorded, not asserted: the
  estimator is biased when the degree is fed back by the node's own hits (Wooldridge 1997), which kernel_fe.py documents by
  simulation.

Random numbers come only from np.random.default_rng with explicit integer seeds.

Run from the repo root after activating the venv:  python -m pytest tests/test_fekernel.py   (add -m slow for the chain case)
"""
import numpy as np
import pytest
from scipy import optimize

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


# ---------------------------------------------------------------- two peaks of the profile over a
# Planted Poisson panels (planted_ctx with mean_hits 40) whose profile over log a has two peaks. Key: (seed, beta, a, nodes, months).
# Measured at e5af63a (debug session fe-bound-no-profile-check), the descent from START and the best point of the exact profile:
#   bound_to_large_a     (3, 4.0, 750, 60, 6)   (A_MIN, -0.0955) converged -> (83.6, BETA_MAX), 1.134 higher
#   interior_to_large_a  (1, 1.5, 100, 60, 12)  (0.32, -0.0184) converged  -> (168, BETA_MAX), 0.695 higher
#   large_a_to_bound     (2, 1.5, 300, 30, 12)  (17.1, 0.687) converged    -> (A_MIN, 0.0516), 0.125 higher (the reverse direction)
#   bound_to_interior    (3, 2.5, 300, 30, 12)  (A_MIN, 0.0548) converged  -> (62.7, BETA_MIN), 0.114 higher
#   interior_to_interior (2, 2.5, 300, 60, 6)   (0.150, -0.0633) converged -> (61.4, 2.384), 0.372 higher
# The last two have the higher peak inside [A_MIN, A_MAX], not at its ends: a profile check on 6 or fewer values of a (2: the bounds
# alone) misses the first, on 5 or fewer the second. The expected flags (a_at_bound, a_weak, beta_at_bound) are those of the higher
# peak; the lower peak has others.
LOWER_PEAK = {"bound_to_large_a": ((3, 4.0, 750.0, 60, 6), (False, False, True)),
              "interior_to_large_a": ((1, 1.5, 100.0, 60, 12), (False, True, True)),
              "large_a_to_bound": ((2, 1.5, 300.0, 30, 12), (True, False, False)),
              "bound_to_interior": ((3, 2.5, 300.0, 30, 12), (False, False, True)),
              "interior_to_interior": ((2, 2.5, 300.0, 60, 6), (False, False, False))}
# Panels on which the descent from START already ends on the highest peak: one peak (a fit on A_MIN), and two peaks with the fit on the
# higher one, on the bound (second peak at a = 110, 1.78 lower) and at a large a (second peak on A_MIN, 0.69 lower).
HIGHEST_PEAK = {"single_peak": (23, 1.0, 1.0, 120, 24, 30.0), "higher_on_bound": (1, 4.0, 100.0, 60, 6, 40.0),
                "higher_at_large_a": (1, 4.0, 300.0, 60, 12, 40.0)}
PROFILE_GRID = 29  # log a points of the test's own exact profile (every 0.32 decades over [A_MIN, A_MAX])


def peak_fd(seed, beta, a, n_nodes, n_months, mean_hits=40.0):
    ctx, _ = planted_ctx(seed, beta, a=a, n_nodes=n_nodes, n_months=n_months, mean_hits=mean_hits)
    return fekernel.fe_data(ctx)


def exact_profile(fd, n_grid=PROFILE_GRID):
    """(log a grid, profile): the conditional log-likelihood maximised over beta and the month factors at each log a of the grid.

    At a fixed a the log-likelihood is concave in (beta, log c) (linear terms minus N_i times a log-sum-exp of linear functions), so one
    L-BFGS-B run from any start reaches the maximum. The grid and the inner fits are this test's own, not fit_fe's profile check.
    """
    grid = np.linspace(np.log(kernel.A_MIN), np.log(kernel.A_MAX), n_grid)
    profile = np.empty(n_grid)
    for i, log_a in enumerate(grid):
        bounds = fekernel.bounds_of(fd)
        bounds[0] = (log_a, log_a)
        x0 = np.concatenate([[log_a, 1.0], np.zeros(fd["n_months"] - 1)])
        res = optimize.minimize(lambda x: fekernel._objective(fd, x), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"ftol": kernel.LBFGS_FTOL, "gtol": kernel.LBFGS_GTOL, "maxiter": fekernel.FE_MAXITER})
        profile[i] = fekernel._loglik_at(fd, *fekernel._point(fd, res.x))
    return grid, profile


@pytest.mark.parametrize("panel, flags", LOWER_PEAK.values(), ids=LOWER_PEAK.keys())
def test_fit_leaves_the_lower_peak(panel, flags):
    """A descent from START that ends on the lower of two peaks is not returned: the fit is at least as good as every point of the exact
    profile (within kernel.PROFILE_TOL), converged by the projected-gradient rule, with the flags of the higher peak."""
    fd = peak_fd(*panel)
    fit = fekernel.fit_fe(fd)
    grid, profile = exact_profile(fd)
    gap = profile.max() - fit["loglik"]
    assert fit["converged"] is True
    assert gap <= kernel.PROFILE_TOL, f"fit (a {fit['a']:.4g}, beta {fit['beta']:.4f}) is {gap:.4g} below the profile at a {np.exp(grid[profile.argmax()]):.3g}"
    assert (fit["a_at_bound"], fit["a_weak"], fit["beta_at_bound"]) == flags


@pytest.mark.parametrize("panel", HIGHEST_PEAK.values(), ids=HIGHEST_PEAK.keys())
def test_fit_on_the_highest_peak_is_one_descent(panel, monkeypatch):
    """A descent from START that ends on the highest peak is the fit: L-BFGS-B over the full parameter vector (log a free) runs once and
    the fit is its end point bit for bit, so a fit that passes the profile check keeps the numbers it had before the check existed."""
    fd = peak_fd(*panel)
    minimize, descents = optimize.minimize, []

    def spy(fun, x0, *args, **kwargs):
        res = minimize(fun, x0, *args, **kwargs)
        if tuple(kwargs["bounds"][0]) == (np.log(kernel.A_MIN), np.log(kernel.A_MAX)):
            descents.append(res.x.copy())
        return res

    monkeypatch.setattr(optimize, "minimize", spy)
    fit = fekernel.fit_fe(fd)
    monkeypatch.undo()
    assert len(descents) == 1
    x = descents[0]
    assert fit["beta"] == float(x[1]) and fit["a"] == (kernel.A_MIN if fit["a_at_bound"] else float(np.exp(x[0])))
    assert np.array_equal(fit["month_factors"], np.exp(np.concatenate([[0.0], x[2:]])))
    _, profile = exact_profile(fd)
    assert fit["converged"] is True and profile.max() - fit["loglik"] <= kernel.PROFILE_TOL


def spy_fit_fe(monkeypatch):
    """Record, in order, every full-bounds L-BFGS-B descent of fit_fe as ("descent", start, end) and every profile check as
    ("profile",); the calls themselves are unchanged (the profile check's own runs hold log a fixed, so they are not descents)."""
    minimize, profile_best, events = optimize.minimize, fekernel._profile_best, []

    def descent(fun, x0, *args, **kwargs):
        res = minimize(fun, x0, *args, **kwargs)
        if tuple(kwargs["bounds"][0]) == (np.log(kernel.A_MIN), np.log(kernel.A_MAX)):
            events.append(("descent", np.array(x0, np.float64), res.x.copy()))
        return res

    def profile(*args, **kwargs):
        events.append(("profile",))
        return profile_best(*args, **kwargs)

    monkeypatch.setattr(optimize, "minimize", descent)
    monkeypatch.setattr(fekernel, "_profile_best", profile)
    return events


def test_restart_stopped_short_is_tested_again(monkeypatch):
    """A restart that maxiter stops short of the higher peak is kept (it is better) and put through the gradient test again. Panel
    (3, 2.5, 100, 60, 12): the descent from START converges on the lower peak, a = 0.84, in 35 iterations; the restart from the grid
    needs 50 to reach (225, BETA_MAX), so with maxiter 42 it stops on the way (measured at a 224). With that one restart only
    (RESTARTS = 1) the stopped point is returned, converged False; with the default RESTARTS it fails the gradient test and is
    restarted from its own end, which reaches the higher peak, converged, the fit of the full budget."""
    fd = peak_fd(3, 2.5, 100.0, 60, 12)
    full = fekernel.fit_fe(fd)
    assert full["converged"] is True
    events = spy_fit_fe(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(kernel, "RESTARTS", 1)
        short = fekernel.fit_fe(fd, maxiter=42)
    assert short["converged"] is False and short["a"] > fekernel.A_WEAK
    assert [e[0] for e in events] == ["descent", "profile", "descent"]
    events.clear()
    again = fekernel.fit_fe(fd, maxiter=42)
    assert [e[0] for e in events] == ["descent", "profile", "descent", "descent", "profile"]
    assert np.array_equal(events[3][1], events[2][2])  # the third descent starts where the stopped restart ended
    assert again["converged"] is True and again["loglik"] > short["loglik"]
    assert again["loglik"] == pytest.approx(full["loglik"], abs=1e-6)


def test_gradient_test_comes_before_the_profile_check(monkeypatch):
    """A descent stopped a few iterations short of an interior optimum fails the gradient test, although no value of the profile check
    beats it: the profile check runs only on a point that passes the gradient test, so the stopped point is restarted from its own
    end, not from a grid point. Panel higher_at_large_a: the descent from START takes 64 iterations to (170, BETA_MAX); after 52 its
    projected gradient is about 1e-4 (100 x GRAD_OK) and the grid is 0.07 below it. Without restarts (RESTARTS = 0) it is returned,
    converged False, and the profile check never runs; with them the restart from the stopped point reaches (170, BETA_MAX), and only
    that point goes through the profile check, converged, the fit of the full budget."""
    fd = peak_fd(*HIGHEST_PEAK["higher_at_large_a"])
    full = fekernel.fit_fe(fd)
    events = spy_fit_fe(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(kernel, "RESTARTS", 0)
        stopped = fekernel.fit_fe(fd, maxiter=52)
    assert stopped["converged"] is False and [e[0] for e in events] == ["descent"]
    events.clear()
    fit = fekernel.fit_fe(fd, maxiter=52)
    assert [e[0] for e in events] == ["descent", "descent", "profile"]
    assert np.array_equal(events[1][1], events[0][2])  # the restart starts where the stopped descent ended
    assert fit["converged"] is True
    assert fit["loglik"] == pytest.approx(full["loglik"], abs=1e-6)


def test_gradient_failure_is_restarted_from_its_own_point(monkeypatch):
    """A descent that fails the gradient test is restarted from its own end point, the better point is kept and both tests run again
    at it, as for a point on the lower peak. Panel (2, 0.5, 1, 30, 12) from the warm start (log 30, 2.5, factors 1): the descent
    stops on A_MAX with beta -0.99 and a projected gradient of 1.3e-5 (13 x GRAD_OK), 1.96 below the exact profile, and before the
    restart covered gradient failures it was returned there, converged False. The restart reaches the maximum of the exact profile,
    on A_MIN with beta 0.203, the value of the fit from START. (No production fit_fe fit fails the gradient test; this is the
    same gap as in kernel.fit_prepared, closed the same way.)"""
    fd = peak_fd(2, 0.5, 1.0, 30, 12)
    warm = np.concatenate([[np.log(30.0), 2.5], np.zeros(fd["n_months"] - 1)])
    minimize, descents = optimize.minimize, []

    def spy(fun, x0, *args, **kwargs):
        res = minimize(fun, x0, *args, **kwargs)
        if tuple(kwargs["bounds"][0]) == (np.log(kernel.A_MIN), np.log(kernel.A_MAX)):
            descents.append((np.array(x0, np.float64), res.x.copy()))
        return res

    monkeypatch.setattr(optimize, "minimize", spy)
    fit = fekernel.fit_fe(fd, start=warm)
    monkeypatch.undo()
    assert fit["converged"] is True
    assert len(descents) >= 2 and np.array_equal(descents[1][0], descents[0][1])  # the second descent starts where the first ended
    _, profile = exact_profile(fd)
    assert profile.max() - fit["loglik"] <= kernel.PROFILE_TOL
    assert fit["loglik"] == pytest.approx(fekernel.fit_fe(fd)["loglik"], abs=1e-6)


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
