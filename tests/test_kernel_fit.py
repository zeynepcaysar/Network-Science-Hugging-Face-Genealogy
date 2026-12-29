"""Tests of the kernel estimators in rq2lib.kernel: the nonparametric Pi(k)/Pi(1) by IPF, the parametric (k + a)^beta fit by
Poisson maximum likelihood with one profiled factor per month, and the naive profile-likelihood CI (KERN-09; D-01, D-13, D-14,
D-20).

The model is hits[m, c] ~ Poisson(c_m * A_c * exposure[m, c]) on (month x degree-class) cells. What each group proves:

- known answers: IPF recovers the planted A_k / A_1 from exact expected-count tables; fit_power recovers the planted (a, beta)
  from exact tables, also through geometric degree classes (exact within-class weights, never a class midpoint);
- likelihood equivalence: the profiled likelihood gives the same maximum as the full likelihood over (log a, beta, log c_m),
  checked against an independent scipy optimisation written in this file;
- boundary: when the MLE of a sits on the lower bound A_MIN, fit_power says so (a_at_bound), returns the constant A_MIN and the
  CI's lower a limit is the bound (the profile is nearly flat in log a there, so a plain L-BFGS-B stops short of the bound);
- stalled plateau restart: a fit started on A_MIN without k = 0 cells (the bootstrap warm start of a bound point estimate) stalls
  on the plateau, on the bound or a hair above it; the profile check, which runs on every point that passes the gradient test,
  catches it and the restart reaches the planted optimum, repeated while the point improves (a small interior a needs several
  restarts, within RESTARTS); a restart that does not improve ends the restarts and leaves the fit flagged; a fit that passes
  the converged rule on its own runs L-BFGS-B once, so its numbers do not change;
- gradient-failure restart: a point that fails the gradient test (an L-BFGS-B stop on "relative reduction of f" short of the
  optimum, or the bound candidate kept over a warm descent while its log a gradient points inward) is restarted from its own
  (log a, beta) and both tests run again at the better point: the starts that stopped short reach the planted optimum, a
  descent that the test cuts short is restarted from its own end point, more than three times while the point improves and at
  most RESTARTS times, and the bound point reaches the interior maximum, converged;
- coverage and deviance: the naive CI covers the planted values in at least 17 of 20 seeded Poisson tables, and at each
  finite limit twice the log-likelihood drop equals the chi-square(1) 95% quantile;
- determinism: the same cells give bit-identical numbers (fixed start point, tolerances and caps);
- chain recovery: a seeded linear preferential-attachment network (a = 1, beta = 1) goes through the real chain, load.Net ->
  events.replay -> exposure.kernel_cells -> bins.degree_classes -> fit, and the estimator finds what was planted.

Random numbers come only from np.random.default_rng with explicit integer seeds.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_fit.py
"""
import calendar

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

CI_LABEL = "naive: events treated as independent; cluster bootstrap in Phase 5"

# Chain recovery. The asserted seeds and the seeds that set the tolerance are disjoint, so the seeds that set the tolerance
# never test it. Tolerance rule, fixed here before any estimator exists: TOL = 4 x the standard deviation of the fitted value
# over TOL_SEEDS = range(1, 21), rounded up to two significant digits. Measured over TOL_SEEDS (sample standard deviation, 20
# fits through the real chain, all converged, none on the bound): a has mean 1.0386 and sd 0.1284, so TOL_A = 4 x 0.1284 =
# 0.5137 -> 0.52; beta has mean 1.0069 and sd 0.0412, so TOL_BETA = 4 x 0.0412 = 0.1648 -> 0.17. (The RED commit carried the
# provisional 0.5 and 0.1.) Neither mean differs from 1 by more than 1.4 standard errors of the mean, so there is no sign of
# estimator or chain bias.
CHAIN_SEEDS = (101, 102, 103)
TOL_SEEDS = tuple(range(1, 21))
TOL_A = 0.52
TOL_BETA = 0.17
PI_21_TOL = 0.3  # Pi(2)/Pi(1) against the planted 1.5: about 3 standard errors at this size
CHAIN_START = calendar.timegm((2025, 1, 1, 0, 0, 0))
CHAIN_END = calendar.timegm((2025, 6, 1, 0, 0, 0))
CHAIN_ROOTS, CHAIN_ARRIVALS = 20, 4000


# ---------------------------------------------------------------- helpers
def expected_cells(months, kmax, a, beta, seed, total=20000.0):
    """Cells (month, k, hits, exposure_s) with seeded exposures and month factors and the exact expected hits of (a, beta)."""
    rng = np.random.default_rng(seed)
    month = np.repeat(np.arange(100, 100 + months, dtype=np.int64), kmax + 1)
    k = np.tile(np.arange(kmax + 1, dtype=np.int64), months)
    exposure_s = rng.integers(200_000, 2_000_000, size=len(k)).astype(np.int64)
    factor = rng.uniform(0.5, 2.0, size=months)
    mean = factor[month - 100] * (k + float(a)) ** beta * exposure_s
    return pd.DataFrame({"month": month, "k": k, "hits": mean * (total / mean.sum()), "exposure_s": exposure_s})


def poisson_cells(months, kmax, a, beta, seed, total=20000.0):
    """The same cells with integer hits drawn from Poisson(expected hits), seeded."""
    cells = expected_cells(months, kmax, a, beta, seed, total)
    cells["hits"] = np.random.default_rng((seed, 1)).poisson(cells["hits"].to_numpy()).astype(np.int64)
    return cells


def two_regime_cells(months, kmax, a, beta, c0, seed, total=500.0):
    """Cells with integer Poisson hits, seeded: the rate is (k + a)^beta for k >= 1, and at k = 0 it is c0 times the k = 1 rate.

    Not a (k + a)^beta table when c0 is small: the k >= 1 cells follow a large planted a, the few k = 0 hits pull a down, so the
    profile over log a has a local maximum at a large a and the maximum at a small a (the shape of the replicates warm-started at
    a point estimate with a large a and beta).
    """
    cells = expected_cells(months, kmax, a, beta, seed, total)
    mean = cells["hits"].to_numpy() * np.where(cells["k"].to_numpy() == 0, c0 * (1 + a) ** beta / a ** beta, 1.0)
    cells["hits"] = np.random.default_rng((seed, 1)).poisson(mean * (total / mean.sum())).astype(np.int64)
    return cells


def identity_classes(kmax):
    return np.arange(kmax + 1, dtype=np.int64)


def pa_network(seed, n_roots, n_arrivals, start, end):
    """(node_sec, parent, child): n_roots roots dated before the window, then n_arrivals nodes at distinct increasing seconds,
    each attaching to one existing node with probability proportional to (k + 1), that is a = 1 and beta = 1.

    The arrival rate follows the total weight S = nodes + edges (mean gap proportional to ln(S_next / S)), so the per-node
    hazard rate / S is constant in time and the month factors of the model are well defined; gaps are exponential, so the
    arrivals are a genuine random process. The arrivals fill about 80% of the window.
    """
    rng = np.random.default_rng(seed)
    n = n_roots + n_arrivals
    node_sec = np.empty(n, np.int64)
    node_sec[:n_roots] = start - 86400 * (1 + np.arange(n_roots))
    weight = n_roots + 2 * np.arange(n_arrivals + 1)  # S before arrival i: nodes + edges
    scale = 0.8 * (end - start) / np.log(weight[-1] / weight[0])
    gaps = np.maximum(1, np.rint(scale * np.log(weight[1:] / weight[:-1]) * rng.exponential(size=n_arrivals))).astype(np.int64)
    node_sec[n_roots:] = start + np.cumsum(gaps)
    if node_sec[-1] >= end - 1:
        raise ValueError("the arrivals do not fit in the window")
    urn = list(range(n_roots))  # a node appears once per (k + 1)
    parent = np.empty(n_arrivals, np.int64)
    for j in range(n_arrivals):
        parent[j] = urn[int(rng.integers(len(urn)))]
        urn.append(int(parent[j]))
        urn.append(n_roots + j)
    return node_sec, parent, n_roots + np.arange(n_arrivals, dtype=np.int64)


def chain_cells(seed):
    """(cells, cls_of_k) of the seeded linear-PA network through the real chain."""
    import load
    from rq2lib import bins, events, exposure
    node_sec, parent, child = pa_network(seed, CHAIN_ROOTS, CHAIN_ARRIVALS, CHAIN_START, CHAIN_END)
    ids = np.array([f"n{i:05d}" for i in range(len(node_sec))], dtype=object)
    net = load.Net(ids, node_sec, parent, child)
    rep = events.replay(net, CHAIN_START, CHAIN_END)
    months, bounds = exposure.month_bounds(CHAIN_START, CHAIN_END)
    cells, node_k = exposure.kernel_cells(net, rep, bounds, months)
    cls_of_k, classes = bins.degree_classes(int(cells["k"].max()))
    return cells, cls_of_k


def chain_fit(seed):
    """(fit, ipf result) of the seeded linear-PA network through the real chain."""
    from rq2lib import kernel
    cells, cls_of_k = chain_cells(seed)
    return kernel.fit_power(cells, cls_of_k), kernel.ipf(cells, cls_of_k)


def full_likelihood_fit(cells):
    """(a, beta) maximising the full Poisson log-likelihood over (log a, beta, log c_m), by BFGS with the analytic gradient.

    Independent of rq2lib.kernel: the month factors are free parameters here, not profiled out.
    """
    month_ids, mi = np.unique(cells["month"].to_numpy(), return_inverse=True)
    n_months = len(month_ids)
    k = cells["k"].to_numpy(np.float64)
    e = cells["exposure_s"].to_numpy(np.float64)
    h = cells["hits"].to_numpy(np.float64)

    def neg(x):
        la, beta, lc = x[0], x[1], x[2:]
        a = np.exp(la)
        mu = np.exp(lc[mi] + beta * np.log(k + a)) * e
        r = h - mu
        grad = np.concatenate([[(r * beta * a / (k + a)).sum(), (r * np.log(k + a)).sum()], np.bincount(mi, r, minlength=n_months)])
        return -(h * np.log(mu) - mu).sum(), -grad

    lc0 = np.log(np.bincount(mi, h, minlength=n_months) / np.bincount(mi, e, minlength=n_months))
    res = optimize.minimize(neg, np.concatenate([[0.0, 1.0], lc0]), jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 5000})
    return float(np.exp(res.x[0])), float(res.x[1])


# ---------------------------------------------------------------- label
def test_ci_label_verbatim():
    from rq2lib import kernel
    assert kernel.CI_LABEL == CI_LABEL


# ---------------------------------------------------------------- IPF
def test_ipf_recovers_known_kernel():
    from rq2lib import kernel
    cells = expected_cells(6, 20, 0.5, 1.1, seed=3)
    out = kernel.ipf(cells, identity_classes(20))
    want = (np.arange(21) + 0.5) ** 1.1
    np.testing.assert_allclose(out["pi"], want / want[1], rtol=1e-8)
    assert out["converged"] is True and out["pi"][1] == 1.0
    assert len(out["month_factor"]) == 6


def test_ipf_is_deterministic():
    from rq2lib import kernel
    cells = poisson_cells(5, 12, 1.0, 1.0, seed=4)
    one, two = kernel.ipf(cells, identity_classes(12)), kernel.ipf(cells, identity_classes(12))
    assert one["pi"].tobytes() == two["pi"].tobytes() and one["month_factor"].tobytes() == two["month_factor"].tobytes()
    assert one["n_iter"] == two["n_iter"] and 0 < one["n_iter"] <= kernel.IPF_MAX_ITER


def test_ipf_needs_k1_hits():
    from rq2lib import kernel
    cells = expected_cells(4, 8, 1.0, 1.0, seed=5)
    cells.loc[cells["k"] == 1, "hits"] = 0.0
    with pytest.raises(ValueError):
        kernel.ipf(cells, identity_classes(8))


def test_ipf_class_without_exposure_is_nan():
    from rq2lib import kernel
    cells = expected_cells(3, 6, 1.0, 1.0, seed=6)
    cells = cells[cells["k"] != 4].reset_index(drop=True)
    out = kernel.ipf(cells, identity_classes(8))  # k = 7 and 8 never appear either
    assert np.isnan(out["pi"][[4, 7, 8]]).all() and np.isfinite(out["pi"][[0, 1, 2, 3, 5, 6]]).all()


# ---------------------------------------------------------------- the parametric fit
def test_profile_equals_full_likelihood():
    from rq2lib import kernel
    cells = poisson_cells(4, 8, 1.0, 1.0, seed=7, total=6000.0)
    fit = kernel.fit_power(cells, identity_classes(8))
    a, beta = full_likelihood_fit(cells)
    assert fit["a_at_bound"] is False
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4
    assert abs(kernel.profile_loglik(cells, identity_classes(8), fit["a"], fit["beta"]) - fit["loglik"]) < 1e-8


def test_fit_power_exact_tables():
    from rq2lib import kernel
    cells = expected_cells(5, 8, 0.7, 1.2, seed=8)
    fit = kernel.fit_power(cells, identity_classes(8))
    assert abs(fit["a"] - 0.7) < 1e-4 and abs(fit["beta"] - 1.2) < 1e-4
    assert fit["a_at_bound"] is False and fit["converged"] is True
    assert fit["n_hits"] == pytest.approx(20000.0)


def test_class_aggregation_uses_exact_weights():
    from rq2lib import bins, kernel
    cells = expected_cells(4, 60, 0.7, 1.2, seed=9)
    cls_of_k, classes = bins.degree_classes(60)
    assert len(classes) < 61  # k = 10..60 really are merged
    pooled = kernel.fit_power(cells, cls_of_k)
    exact = kernel.fit_power(cells, identity_classes(60))
    for fit in (pooled, exact):
        assert abs(fit["a"] - 0.7) < 1e-4 and abs(fit["beta"] - 1.2) < 1e-4


def test_fit_power_ci_coverage():  # [CUT-3]
    from rq2lib import kernel
    covered_a = covered_beta = 0
    for seed in range(200, 220):
        cells = poisson_cells(4, 8, 0.7, 1.2, seed=seed, total=20000.0)
        fit = kernel.fit_power(cells, identity_classes(8))
        ci = kernel.profile_ci(cells, identity_classes(8), fit)
        covered_a += ci["a_lo"] <= 0.7 <= ci["a_hi"]
        covered_beta += ci["beta_lo"] <= 1.2 <= ci["beta_hi"]
    assert covered_a >= 17 and covered_beta >= 17


def test_a_at_bound():
    from rq2lib import kernel
    cells = expected_cells(5, 8, 0.0, 1.2, seed=10)  # A_0 = 0: k = 0 has exposure and no expected hits
    cls_of_k = identity_classes(8)
    fit = kernel.fit_power(cells, cls_of_k)
    assert fit["a_at_bound"] is True and fit["a"] == kernel.A_MIN
    assert abs(fit["beta"] - 1.2) < 1e-3
    ci = kernel.profile_ci(cells, cls_of_k, fit)
    assert ci["a_lo"] == kernel.A_MIN and ci["ci_hit_bound"] is True


def test_profile_ci_brackets_and_deviance():
    from rq2lib import kernel
    cells = poisson_cells(4, 8, 1.0, 1.0, seed=11, total=20000.0)
    cls_of_k = identity_classes(8)
    fit = kernel.fit_power(cells, cls_of_k)
    ci = kernel.profile_ci(cells, cls_of_k, fit)
    assert ci["a_lo"] < fit["a"] < ci["a_hi"] and ci["beta_lo"] < fit["beta"] < ci["beta_hi"]
    assert ci["ci_hit_bound"] is False
    want = stats.chi2.ppf(0.95, 1)

    def drop_at_beta(beta):
        res = optimize.minimize_scalar(lambda la: -kernel.profile_loglik(cells, cls_of_k, np.exp(la), beta),
                                       bounds=(np.log(kernel.A_MIN), np.log(kernel.A_MAX)), method="bounded", options={"xatol": 1e-10})
        return 2 * (fit["loglik"] + res.fun)

    def drop_at_a(a):
        res = optimize.minimize_scalar(lambda b: -kernel.profile_loglik(cells, cls_of_k, a, b),
                                       bounds=(kernel.BETA_MIN, kernel.BETA_MAX), method="bounded", options={"xatol": 1e-10})
        return 2 * (fit["loglik"] + res.fun)

    for beta in (ci["beta_lo"], ci["beta_hi"]):
        assert abs(drop_at_beta(beta) - want) < 1e-3
    for a in (ci["a_lo"], ci["a_hi"]):
        assert abs(drop_at_a(a) - want) < 1e-3


def test_k_ge_1_subset_fits():
    from rq2lib import kernel
    cells = poisson_cells(4, 8, 0.7, 1.2, seed=12, total=20000.0)
    sub = cells[cells["k"] >= 1].reset_index(drop=True)
    fit = kernel.fit_power(sub, identity_classes(8))
    assert np.isfinite(fit["a"]) and np.isfinite(fit["beta"]) and fit["converged"] is True


def test_fit_is_deterministic():
    from rq2lib import kernel
    cells = poisson_cells(4, 8, 0.7, 1.2, seed=13, total=15000.0)
    cls_of_k = identity_classes(8)
    one = kernel.fit_power(cells, cls_of_k)
    two = kernel.fit_power(cells, cls_of_k)
    assert one == two
    assert kernel.profile_ci(cells, cls_of_k, one) == kernel.profile_ci(cells, cls_of_k, two)


# ---------------------------------------------------------------- WR-01
def flag_false_minimize(monkeypatch, kernel):
    """Make every kernel.optimize.minimize call report the optimiser as failed (success False, status 2) after a real run."""
    real = optimize.minimize

    def wrapper(*args, **kwargs):
        res = real(*args, **kwargs)
        res.success, res.status = False, 2
        return res

    monkeypatch.setattr(kernel.optimize, "minimize", wrapper)


def test_converged_ignores_optimizer_status(monkeypatch):
    """converged is the projected-gradient test at the returned point: a forced L-BFGS failure flag changes nothing (WR-01)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, 0.7, 1.2, seed=8)
    want = kernel.fit_power(cells, identity_classes(8))
    flag_false_minimize(monkeypatch, kernel)
    fit = kernel.fit_power(cells, identity_classes(8))
    assert fit["converged"] is True
    assert (fit["a"], fit["beta"], fit["loglik"]) == (want["a"], want["beta"], want["loglik"])


def test_converged_false_when_stopped_short(monkeypatch):
    """One L-BFGS iteration leaves a large projected gradient, so converged is False even though a is interior (WR-01)."""
    from rq2lib import kernel
    monkeypatch.setattr(kernel, "LBFGS_MAXITER", 1)
    fit = kernel.fit_power(expected_cells(6, 10, 2.0, 0.8, seed=3), identity_classes(10))
    assert fit["a_at_bound"] is False and fit["converged"] is False


def test_bound_path_does_not_inherit_flag(monkeypatch):
    """A bound candidate kept at a true bound optimum reads converged True whatever the L-BFGS status flag says (WR-01)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, 0.0, 1.2, seed=10)  # the table of test_a_at_bound
    flag_false_minimize(monkeypatch, kernel)
    fit = kernel.fit_power(cells, identity_classes(8))
    assert fit["a_at_bound"] is True and fit["a"] == kernel.A_MIN
    assert fit["converged"] is True


def test_bound_path_not_converged_when_optimum_is_interior(monkeypatch):
    """A stalled L-BFGS point replaced by a bound point while the true optimum has a = 5 is not reported converged (WR-01): before
    any restart (RESTARTS = 0) the kept point is on A_MIN, converged False, because its log a gradient points inward. That point is
    restarted from itself, but with a one-iteration budget each restart improves it a little and none reaches the optimum, so after
    RESTARTS of them the fit still reads converged False: a gradient failure the restarts cannot repair stays flagged."""
    from rq2lib import kernel
    p = kernel.prepare(expected_cells(5, 8, 5.0, 0.8, seed=10), identity_classes(8))
    good = kernel.fit_prepared(p)
    monkeypatch.setattr(kernel, "LBFGS_MAXITER", 1)
    stalled = stalled_point(monkeypatch, kernel, p, kernel.START)
    assert stalled["a_at_bound"] is True and stalled["a"] == kernel.A_MIN
    assert stalled["converged"] is False
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p)
    assert len(starts) == kernel.RESTARTS + 1  # every restart improved the point and none passed the gradient test
    assert fit["converged"] is False
    assert stalled["loglik"] < fit["loglik"] < good["loglik"] - 1.0


@pytest.mark.parametrize("a, beta", [(5.0, 0.8), (0.3, 1.0)])
def test_bound_point_without_k0_hits_is_not_converged_when_optimum_is_interior(monkeypatch, a, beta):
    """With the k = 0 cells removed the log a gradient at A_MIN is O(A_MIN), so only the profile can show that the bound point
    is not the optimum: a stalled bound point is caught by the profile, which restarts L-BFGS-B from the profile's best a, and the
    restarted point is put through the gradient test again. With a one-iteration budget and a single restart (RESTARTS = 1) the
    restart cannot reach the optimum, so the fit reads converged False; a planted interior optimum is found with the full budget
    (WR-01)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, a, beta, seed=10)
    cells = cells[cells["k"] >= 1]
    p = kernel.prepare(cells, identity_classes(8))
    good = kernel.fit_prepared(p)
    assert good["a_at_bound"] is False and good["converged"] is True
    monkeypatch.setattr(kernel, "LBFGS_MAXITER", 1)
    monkeypatch.setattr(kernel, "RESTARTS", 1)
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p)
    # the first run stalled on A_MIN, passed the gradient test and failed the profile: one restart, from the profile's best a
    assert len(starts) == 2 and starts[1][0] > np.log(kernel.A_MIN) + 1.0
    assert fit["loglik"] < good["loglik"] - 1.0  # the one-iteration restart is still well below the optimum
    assert fit["converged"] is False


def test_bound_point_without_k0_hits_is_converged_at_a_true_bound_optimum(monkeypatch):
    """A true bound optimum with no k = 0 cells still reads converged True, whatever the L-BFGS status flag says (WR-01)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, 0.0, 1.2, seed=10)
    cells = cells[cells["k"] >= 1]
    flag_false_minimize(monkeypatch, kernel)
    fit = kernel.fit_power(cells, identity_classes(8))
    assert fit["a_at_bound"] is True and fit["a"] == kernel.A_MIN
    assert fit["converged"] is True


def count_minimize(monkeypatch, kernel):
    """Record the start point of every kernel.optimize.minimize call (one per L-BFGS-B run); the calls themselves are unchanged."""
    real = optimize.minimize
    starts = []

    def wrapper(fun, x0, *args, **kwargs):
        starts.append(np.array(x0, dtype=np.float64))
        return real(fun, x0, *args, **kwargs)

    monkeypatch.setattr(kernel.optimize, "minimize", wrapper)
    return starts


def cut_minimize(monkeypatch, kernel, cut):
    """Record (start, end) of every L-BFGS-B run and stop the first `cut` of them after two iterations: those runs end short of the
    optimum with any maths library, so the restarts that follow can be asserted on every system."""
    real = optimize.minimize
    runs = []

    def wrapper(fun, x0, *args, **kwargs):
        start = np.array(x0, dtype=np.float64)
        if len(runs) < cut:
            kwargs["options"] = dict(kwargs["options"], maxiter=2)
        res = real(fun, x0, *args, **kwargs)
        runs.append((start, np.array(res.x, dtype=np.float64)))
        return res

    monkeypatch.setattr(kernel.optimize, "minimize", wrapper)
    return runs


@pytest.mark.parametrize("a, beta", [(5.0, 0.8), (0.3, 1.0)])
def test_bound_start_stall_is_restarted(monkeypatch, a, beta):
    """A fit started on the a bound (the bootstrap warm start of a point estimate on the bound) with no k = 0 cells stalls there:
    the log a gradient is O(A_MIN), so the gradient test passes and only the profile shows that the point is not the optimum.
    fit_prepared then restarts L-BFGS-B once from the profile's best a at the stalled beta and keeps the better point, which is
    the planted interior optimum, converged (WR-01 follow-up: before the restart this fit came back on A_MIN, converged False)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, a, beta, seed=10)
    p = kernel.prepare(cells[cells["k"] >= 1], identity_classes(8))
    good = kernel.fit_prepared(p)
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p, start=(float(np.log(kernel.A_MIN)), beta))
    assert len(starts) == 2 and starts[1][0] > np.log(kernel.A_MIN) + 1.0  # the stall was caught and the restart left the bound
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)


@pytest.mark.parametrize("a, beta, seed, nudge", [(5.0, 0.8, 10, 1e-8), (0.3, 1.0, 10, 1e-8), (1.0, 1.0, 11, 0.0)])
def test_stall_just_above_the_bound_is_restarted(monkeypatch, a, beta, seed, nudge):
    """The second form of the plateau stall: L-BFGS-B stops with a a hair above A_MIN, outside BOUND_RTOL, so the point is not
    on the bound, and the log a gradient there is O(a), so it passes the gradient test. Only the profile at its beta shows that
    the point is far below the optimum (gaps 0.2 to 1.1 on these tables), so the profile check runs on every point that passes
    the gradient test, and the restart from the profile's best a reaches the planted optimum. The starts are a hair above the
    bound and, in the last case, exactly on it (the bootstrap warm start), from where L-BFGS-B also ends a hair above it."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, a, beta, seed=seed)
    p = kernel.prepare(cells[cells["k"] >= 1], identity_classes(8))
    good = kernel.fit_prepared(p)
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p, start=(float(np.log(kernel.A_MIN * (1 + nudge))), beta))
    assert len(starts) >= 2 and starts[1][0] > np.log(kernel.A_MIN) + 1.0  # the stall was caught and the restart left the plateau
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert kernel._best_over_log_a(p, fit["beta"]) <= fit["loglik"] + kernel.PROFILE_TOL
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)


@pytest.mark.parametrize("kmax, seed", [(8, 12), (10, 10)])
def test_stall_needing_several_restarts_converges(monkeypatch, kmax, seed):
    """On a small interior a (0.003) the plateau is a long ridge in (log a, beta): each restart moves a to the profile's best value,
    L-BFGS-B then moves beta and stops, and the profile at the new beta finds a better a again. From the bootstrap warm start on
    the bound these tables need more than one restart and reach the planted optimum. How many they need depends on the last digits
    of log and exp, which differ between systems (2 to 8 restarts in the variants tried), so no higher count is asserted here; the
    cap is tested in test_restarts_go_on_while_the_point_improves_up_to_the_cap."""
    from rq2lib import kernel
    cells = expected_cells(5, kmax, 0.003, 0.8, seed=seed)
    p = kernel.prepare(cells[cells["k"] >= 1], identity_classes(kmax))
    good = kernel.fit_prepared(p)
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p, start=(float(np.log(kernel.A_MIN)), 0.8))
    assert len(starts) > 2  # the profile check sends the search back more than once
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert kernel._best_over_log_a(p, fit["beta"]) <= fit["loglik"] + kernel.PROFILE_TOL
    assert fit["a"] == pytest.approx(0.003, rel=1e-3) and fit["beta"] == pytest.approx(0.8, abs=1e-6)
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)


def test_restart_that_does_not_improve_ends_the_restarts(monkeypatch):
    """The restarts run only while the point improves: when a restart ends no higher than the stalled point (forced here by
    returning the stalled point from the second L-BFGS-B run), fit_prepared keeps the stalled point, stops restarting and
    reports converged False, so a stall that the restart cannot repair stays flagged. The stalled point is on A_MIN or a hair
    above it (which of the two depends on the last digits of log and exp)."""
    from rq2lib import kernel
    cells = expected_cells(5, 8, 5.0, 0.8, seed=10)
    p = kernel.prepare(cells[cells["k"] >= 1], identity_classes(8))
    stalled = stalled_point(monkeypatch, kernel, p, (float(np.log(kernel.A_MIN)), 0.8))
    real = optimize.minimize
    runs = []

    def stuck(fun, x0, *args, **kwargs):
        res = real(fun, x0, *args, **kwargs)
        if runs:
            res.x = runs[0].x.copy()  # every restart ends where the first run stalled
        runs.append(res)
        return res

    monkeypatch.setattr(kernel.optimize, "minimize", stuck)
    fit = kernel.fit_prepared(p, start=(float(np.log(kernel.A_MIN)), 0.8))
    assert len(runs) == 2  # the first run and one restart that did not improve
    assert fit["converged"] is False
    for key in ("a", "beta", "loglik", "a_at_bound"):
        assert fit[key] == stalled[key], key  # the stalled point is the one that is kept
    assert fit["a"] == pytest.approx(kernel.A_MIN, rel=1e-6)
    assert kernel._best_over_log_a(p, fit["beta"]) > fit["loglik"] + kernel.PROFILE_TOL


def test_restart_only_runs_for_a_stalled_point(monkeypatch):
    """A fit that passes the converged rule (gradient test and profile check) on its own runs L-BFGS-B once, so its numbers are
    those it had before the restarts existed: interior optima from the default start (an exact table, a Poisson table and the
    seeded linear-PA chain) and true bound optima reached from the bound start, with and without k = 0 cells. A bound point that
    fails the gradient test (one iteration, k = 0 present) has stalled too: it is restarted, from the bound point itself."""
    from rq2lib import kernel
    on_bound = (float(np.log(kernel.A_MIN)), 1.2)
    bound_table = expected_cells(5, 8, 0.0, 1.2, seed=10)
    chain, chain_cls = chain_cells(101)
    starts = count_minimize(monkeypatch, kernel)
    for cells, cls_of_k, start in ((expected_cells(5, 8, 0.7, 1.2, seed=8), identity_classes(8), kernel.START),
                                   (poisson_cells(4, 8, 0.7, 1.2, seed=13, total=15000.0), identity_classes(8), kernel.START),
                                   (chain, chain_cls, kernel.START), (bound_table, identity_classes(8), on_bound),
                                   (bound_table[bound_table["k"] >= 1], identity_classes(8), on_bound)):
        starts.clear()
        fit = kernel.fit_prepared(kernel.prepare(cells, cls_of_k), start=start)
        assert fit["converged"] is True and len(starts) == 1
    monkeypatch.setattr(kernel, "LBFGS_MAXITER", 1)
    p = kernel.prepare(expected_cells(5, 8, 5.0, 0.8, seed=10), identity_classes(8))
    stalled = stalled_point(monkeypatch, kernel, p, kernel.START)
    assert stalled["a_at_bound"] is True and stalled["converged"] is False
    starts.clear()
    kernel.fit_prepared(p)
    assert len(starts) > 1
    np.testing.assert_allclose(starts[1], [np.log(kernel.A_MIN), stalled["beta"]], rtol=0, atol=1e-12)  # from the bound point


def test_projected_gradient_zeroes_outward_components():
    """A gradient component that pushes against an active bound is zeroed; an interior component is kept (WR-01)."""
    from rq2lib import kernel
    bounds = [(-5.0, 5.0), (-1.0, 4.0)]
    pg = kernel._projected_gradient(np.array([-5.0, 4.0]), np.array([0.3, -0.2]), bounds)
    assert pg.tolist() == [0.0, 0.0]  # lower bound with a positive component, upper bound with a negative one
    pg = kernel._projected_gradient(np.array([-5.0, 4.0]), np.array([-0.3, 0.2]), bounds)
    assert pg.tolist() == [-0.3, 0.2]  # the same bounds, components pointing inward are kept
    pg = kernel._projected_gradient(np.array([0.0, 1.0]), np.array([0.3, -0.2]), bounds)
    assert pg.tolist() == [0.3, -0.2]  # interior


# ---------------------------------------------------------------- gradient-failure restart
def stalled_point(monkeypatch, kernel, p, start):
    """The point fit_prepared(p, start) keeps before any restart (RESTARTS = 0): the end of the first descent or the bound candidate."""
    with monkeypatch.context() as m:
        m.setattr(kernel, "RESTARTS", 0)
        return kernel.fit_prepared(p, start=start)


@pytest.mark.parametrize("months, kmax, a, beta, seed, keep_k0, start_a, start_beta",
                         [(12, 30, 1.0, 1.5, 10, False, None, 1.5), (12, 30, 5.0, 0.9, 10, False, None, 0.9),
                          (5, 8, 1.0, 0.3, 11, True, 30.0, 2.5)])
def test_gradient_failure_is_restarted_from_its_own_point(monkeypatch, months, kmax, a, beta, seed, keep_k0, start_a, start_beta):
    """L-BFGS-B can stop on "relative reduction of f" short of the optimum, in the interior and above the bound candidate: the
    projected gradient there is 4e-4 to 2.3e-3, so the point fails the gradient test and the profile check never runs on it.
    Whether a given descent stops like that depends on the last digits of log and exp, which differ between systems, so the test
    has two parts. The answer: exact tables, from the bootstrap warm start on A_MIN without k = 0 cells (a 1 and 5) and from
    (log 30, 2.5) with them (a 1, beta 0.3), the starts that stopped short, reach the planted optimum, converged. The route: the
    first descent from START is cut after two iterations, so it stops short in the interior on every system; fit_prepared restarts
    L-BFGS-B from that point itself (fresh quasi-Newton memory) and reaches the planted optimum. Before the restart covered
    gradient failures the natural stops came back converged False, 5.1 to 27.5 below the optimum (the 13 interior stalls of the
    Mistral quant_collapsed replicates and the 23 of full whole/community)."""
    from rq2lib import kernel
    cells = expected_cells(months, kmax, a, beta, seed=seed)
    if not keep_k0:
        cells = cells[cells["k"] >= 1]
    p = kernel.prepare(cells, identity_classes(kmax))
    good = kernel.fit_prepared(p)
    start = (float(np.log(kernel.A_MIN if start_a is None else start_a)), start_beta)
    fit = kernel.fit_prepared(p, start=start)
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)

    with monkeypatch.context() as m:
        cut_minimize(m, kernel, cut=1)
        stalled = stalled_point(m, kernel, p, kernel.START)
    assert stalled["converged"] is False and stalled["a_at_bound"] is False  # the cut descent stopped short in the interior
    runs = cut_minimize(monkeypatch, kernel, cut=1)
    fit = kernel.fit_prepared(p)
    assert len(runs) >= 2  # the cut descent and a restart
    np.testing.assert_allclose(runs[1][0], [np.log(stalled["a"]), stalled["beta"]], rtol=0, atol=1e-12)  # from the stalled point
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4
    assert fit["loglik"] > stalled["loglik"] + 1.0
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)


@pytest.mark.parametrize("months, kmax, a, beta, seed, keep_k0",
                         [(12, 30, 1.0, 1.5, 10, False), (12, 30, 5.0, 0.9, 10, False), (5, 8, 1.0, 0.3, 11, True)])
def test_restarts_go_on_while_the_point_improves_up_to_the_cap(monkeypatch, months, kmax, a, beta, seed, keep_k0):
    """Descents cut after two iterations stop short on every system. With every run of L-BFGS-B cut, each restart starts where the
    run before it ended, they go on while the point improves and end after RESTARTS with the fit flagged. With the first five runs
    cut, the restarts go past three and the fit reaches the planted optimum, converged."""
    from rq2lib import kernel
    cells = expected_cells(months, kmax, a, beta, seed=seed)
    if not keep_k0:
        cells = cells[cells["k"] >= 1]
    p = kernel.prepare(cells, identity_classes(kmax))
    with monkeypatch.context() as m:
        runs = cut_minimize(m, kernel, cut=np.inf)
        fit = kernel.fit_prepared(p)
    assert len(runs) == 1 + kernel.RESTARTS  # the first descent and as many restarts as the cap allows
    for (_, end), (start, _) in zip(runs, runs[1:]):
        np.testing.assert_allclose(start, end, rtol=0, atol=1e-12)
    assert fit["converged"] is False
    runs = cut_minimize(monkeypatch, kernel, cut=5)
    fit = kernel.fit_prepared(p)
    assert len(runs) > 5  # more than three restarts
    for (_, end), (start, _) in zip(runs[:5], runs[1:6]):
        np.testing.assert_allclose(start, end, rtol=0, atol=1e-12)
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert abs(fit["a"] - a) < 1e-4 and abs(fit["beta"] - beta) < 1e-4


def test_failing_bound_candidate_is_restarted_from_the_bound(monkeypatch):
    """The bound candidate can beat a warm descent and still fail the gradient test. On two_regime_cells(12, 22, 50, 2.5, 0.05,
    seed 4), about 500 hits, from the planted (log 50, 2.5) the descent converges on a local maximum at (76.7, BETA_MAX), the beta
    search on A_MIN beats it by 0.40, and there the log a gradient points inward (-5.8e-4 per hit), so the kept bound point is not
    converged; the maximum is interior at a small a (0.0054, beta 0.299), 1.90 higher. fit_prepared restarts L-BFGS-B once from
    the bound point (log A_MIN, its beta), keeps the better point and runs both tests again: it reaches that maximum, the cold
    fit's, converged. Before the restart covered gradient failures it came back on A_MIN, converged False (the 47 bound points
    of the Mistral quant_collapsed replicates warm-started at the point estimate (33.6, 2.55))."""
    from rq2lib import kernel
    p = kernel.prepare(two_regime_cells(12, 22, 50.0, 2.5, 0.05, seed=4), identity_classes(22))
    good = kernel.fit_prepared(p)
    start = (float(np.log(50.0)), 2.5)
    stalled = stalled_point(monkeypatch, kernel, p, start)
    assert stalled["converged"] is False and stalled["a_at_bound"] is True and stalled["a"] == kernel.A_MIN
    starts = count_minimize(monkeypatch, kernel)
    fit = kernel.fit_prepared(p, start=start)
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert len(starts) == 2  # the first descent and one restart
    np.testing.assert_allclose(starts[1], [np.log(kernel.A_MIN), stalled["beta"]], rtol=0, atol=1e-12)  # from the bound point
    assert kernel._best_over_log_a(p, fit["beta"]) <= fit["loglik"] + kernel.PROFILE_TOL
    assert fit["a"] == pytest.approx(good["a"], rel=1e-4) and fit["beta"] == pytest.approx(good["beta"], abs=1e-5)
    assert fit["loglik"] > stalled["loglik"] + 1.0
    assert fit["loglik"] == pytest.approx(good["loglik"], abs=1e-6)


# ---------------------------------------------------------------- WR-02 and the prepared API
# The four limits below were measured from the unchanged bb76b30 profile_ci (before WR-02 touched it), 10 significant digits.
PIN_LIMITS = {"a_lo": 0.5601926966, "a_hi": 0.8738434030, "beta_lo": 1.137478862, "beta_hi": 1.271019675}


def test_fit_prepared_equals_fit_power():
    """fit_prepared(prepare(cells, cls)) is fit_power(cells, cls) bit for bit; fit_power keeps an int n_hits for integer hits."""
    from rq2lib import kernel
    tables = [(poisson_cells(6, 12, 0.5, 1.1, seed=5), identity_classes(12)), chain_cells(101)]
    for cells, cls_of_k in tables:
        want = kernel.fit_power(cells, cls_of_k)
        got = kernel.fit_prepared(kernel.prepare(cells, cls_of_k))
        for key in ("a", "beta", "loglik", "a_at_bound", "converged"):
            assert got[key] == want[key], key
        assert got["n_hits"] == want["n_hits"] and isinstance(got["n_hits"], float)
    assert isinstance(kernel.fit_power(*tables[0])["n_hits"], int)


def test_reweight_unit_and_scaled():
    """reweight with the cells' own hits and exposure rebuilds the prepared arrays exactly; scaling both leaves (a, beta) alone."""
    from rq2lib import kernel
    cells, cls_of_k = expected_cells(5, 8, 0.7, 1.2, seed=8), identity_classes(8)
    p = kernel.prepare(cells, cls_of_k)
    hits, expo = cells["hits"].to_numpy(), cells["exposure_s"].to_numpy()
    q = kernel.reweight(p, hits, expo)
    for key in ("h_mc", "h_m", "pos_mc", "pos_m", "expo"):
        assert np.array_equal(q[key], p[key]), key
    assert q["n_hits"] == p["n_hits"] and q["expo"].dtype == np.float64
    want, got = kernel.fit_prepared(p), kernel.fit_prepared(kernel.reweight(p, 2 * hits, 2.0 * expo))
    # the doubled table rounds differently in the last digits of log and exp, which differ between systems, and L-BFGS-B then ends
    # a little apart (largest seen: 3.4e-7 of a); results are printed with 3 digits
    assert got["a"] == pytest.approx(want["a"], rel=1e-6) and got["beta"] == pytest.approx(want["beta"], rel=1e-6)
    emptied = hits.copy()
    emptied[0] = 0.0
    r = kernel.reweight(p, emptied, expo)
    assert p["pos_mc"][p["flat"][0]] and not r["pos_mc"][p["flat"][0]]


def test_ipf_prepared_equals_ipf():
    """ipf_prepared(prepare(cells, cls)) is ipf(cells, cls) bit for bit."""
    from rq2lib import kernel
    cells = poisson_cells(5, 12, 1.0, 1.0, seed=4)
    want = kernel.ipf(cells, identity_classes(12))
    got = kernel.ipf_prepared(kernel.prepare(cells, identity_classes(12)))
    assert got["pi"].tobytes() == want["pi"].tobytes() and got["month_factor"].tobytes() == want["month_factor"].tobytes()
    assert got["n_iter"] == want["n_iter"] and got["converged"] == want["converged"]


def test_ipf_prepared_not_strict():
    """Without a hit in the class of k = 1, strict=False returns an all-NaN pi and converged False; strict=True and ipf raise."""
    from rq2lib import kernel
    cells = expected_cells(4, 8, 1.0, 1.0, seed=5)
    cells.loc[cells["k"] == 1, "hits"] = 0.0
    p = kernel.prepare(cells, identity_classes(8))
    out = kernel.ipf_prepared(p, strict=False)
    assert np.isnan(out["pi"]).all() and out["converged"] is False
    with pytest.raises(ValueError):
        kernel.ipf_prepared(p, strict=True)
    with pytest.raises(ValueError):
        kernel.ipf_prepared(p)
    with pytest.raises(ValueError):
        kernel.ipf(cells, identity_classes(8))


def test_profile_ci_refuses_non_maximum():
    """profile_ci raises when the profile at the fit's own parameters beats the fit's loglik (WR-02); the MLE keeps its limits."""
    from rq2lib import kernel
    cells, cls_of_k = expected_cells(5, 8, 0.7, 1.2, seed=8), identity_classes(8)
    fit = kernel.fit_power(cells, cls_of_k)
    ci = kernel.profile_ci(cells, cls_of_k, fit)
    for key, value in PIN_LIMITS.items():
        assert ci[key] == pytest.approx(value, rel=1e-9), key
    off = dict(fit, beta=fit["beta"] + 0.05)
    off["loglik"] = kernel.profile_loglik(cells, cls_of_k, off["a"], off["beta"])
    with pytest.raises(ValueError, match="not the profile maximum"):
        kernel.profile_ci(cells, cls_of_k, off)


def test_profile_var_beta():
    """The curvature variance of beta matches the profile CI's half-width within 5%; NaN next to the beta bound."""
    from rq2lib import kernel
    cells, cls_of_k = poisson_cells(8, 15, 0.6, 1.0, seed=11, total=200000.0), identity_classes(15)
    fit = kernel.fit_power(cells, cls_of_k)
    ci = kernel.profile_ci(cells, cls_of_k, fit)
    var = kernel.profile_var_beta(kernel.prepare(cells, cls_of_k), fit)
    assert var > 0
    assert 1.959964 * np.sqrt(var) == pytest.approx((ci["beta_hi"] - ci["beta_lo"]) / 2, rel=0.05)
    near = dict(fit, beta=kernel.BETA_MAX - kernel.PROFILE_STEP / 10)
    assert np.isnan(kernel.profile_var_beta(kernel.prepare(cells, cls_of_k), near))


def test_lr_beta():
    """The naive LR of beta = 1 is 0 on a table planted at 1, large on one planted at 1.3, and is twice the loglik gap."""
    from rq2lib import kernel
    cls_of_k = identity_classes(8)
    cells = expected_cells(5, 8, 0.7, 1.0, seed=8)
    p = kernel.prepare(cells, cls_of_k)
    lr, p_value = kernel.lr_beta(p, kernel.fit_prepared(p))
    assert lr < 1e-6 and p_value > 0.999
    cells, cls_of_k = poisson_cells(8, 15, 0.6, 1.3, seed=11, total=200000.0), identity_classes(15)
    p = kernel.prepare(cells, cls_of_k)
    fit = kernel.fit_prepared(p)
    lr, p_value = kernel.lr_beta(p, fit)
    assert lr > 100 and p_value < 1e-10
    res = optimize.minimize_scalar(lambda la: -kernel.profile_loglik(cells, cls_of_k, np.exp(la), 1.0),
                                   bounds=(np.log(kernel.A_MIN), np.log(kernel.A_MAX)), method="bounded", options={"xatol": 1e-10})
    assert lr == pytest.approx(2 * (fit["loglik"] + res.fun), abs=1e-6)


# ---------------------------------------------------------------- end to end
@pytest.mark.parametrize("seed", CHAIN_SEEDS)
def test_chain_recovery_linear_pa(seed):
    fit, ipf = chain_fit(seed)
    assert fit["converged"] is True and fit["a_at_bound"] is False
    assert abs(fit["a"] - 1.0) <= TOL_A, fit
    assert abs(fit["beta"] - 1.0) <= TOL_BETA, fit
    assert abs(ipf["pi"][2] / ipf["pi"][1] - 1.5) <= PI_21_TOL


# ---------------------------------------------------------------- WR-05: the profile scan over a
LOWER_START = (float(np.log(1e-3)), 0.3)  # a start that lands on the lower of the two peaks of two_peak_cells


def two_peak_cells():
    """Exact expected counts of (a, beta) = (60, 2.2) with the k = 0 cells at three times their rate, 5 months x 26 degrees.

    The profile has two peaks: one on the lower bound of a with beta about 0 (loglik -9420.195) and one at a large a with beta on
    its upper bound 4 (-9414.206). From LOWER_START the descent ends on the lower one and passes both the gradient test and the
    profile check at its own beta, which holds beta fixed (the failure mode of the 16 quant_collapsed Mistral replicates)."""
    cells = expected_cells(5, 25, 60.0, 2.2, 3, 3000.0)
    mean = cells["hits"].to_numpy() * np.where(cells["k"].to_numpy() == 0, 3.0, 1.0)
    cells["hits"] = mean * (3000.0 / mean.sum())
    return kernel_prepare(cells, identity_classes(25))


def kernel_prepare(cells, cls_of_k):
    from rq2lib import kernel
    return kernel.prepare(cells, cls_of_k)


def test_scan_moves_a_fit_on_the_lower_peak_to_the_higher_one():
    """Without the scan the fit stays on the lower peak and reports converged; with it the fit restarts from the grid point that beats
    it and ends on the higher peak, converged, the same point as the fit from the default start (WR-05)."""
    from rq2lib import kernel
    p = two_peak_cells()
    low = kernel.fit_prepared(p, start=LOWER_START, scan=False)
    assert low["converged"] is True and low["loglik"] == pytest.approx(-9420.195, abs=1e-3) and low["beta"] < 0.1
    high = kernel.fit_prepared(p, start=LOWER_START)
    assert high["converged"] is True and high["loglik"] == pytest.approx(-9414.206, abs=1e-3)
    assert high["loglik"] > low["loglik"] + 5 and high["a"] > 100 and high["beta"] == pytest.approx(kernel.BETA_MAX, abs=1e-6)
    default = kernel.fit_prepared(p)
    assert default["a"] == pytest.approx(high["a"], rel=1e-5) and default["beta"] == pytest.approx(high["beta"], abs=1e-6)  # the same peak
    assert default["loglik"] == pytest.approx(high["loglik"], abs=1e-6)


def test_scan_value_never_exceeds_the_maximum_and_sees_the_higher_peak():
    """Every scan value is a log-likelihood at a real point: below the global maximum on a single-peaked table, above the lower peak
    on the two-peaked one."""
    from rq2lib import kernel
    p = two_peak_cells()
    value, log_a, beta = kernel._scan_profile(p)
    assert value > -9420.195 + 1.0 and value <= -9414.206 + 1e-9 and np.log(kernel.A_MIN) <= log_a <= np.log(kernel.A_MAX)
    assert value == pytest.approx(kernel._loglik(p, np.exp(log_a), beta), abs=1e-8)
    single = kernel.prepare(expected_cells(5, 8, 0.7, 1.2, seed=8), identity_classes(8))
    fit = kernel.fit_prepared(single, scan=False)
    assert kernel._scan_profile(single)[0] <= fit["loglik"] + 1e-9


def test_scan_leaves_a_fit_on_the_global_maximum_unchanged(monkeypatch):
    """A fit that already sits on the global profile maximum keeps exactly its (a, beta, loglik, flags) with and without the scan, and
    runs L-BFGS-B once: interior optima, true bound optima from the bound start, Poisson tables and the seeded linear-PA chain (WR-05)."""
    from rq2lib import kernel
    on_bound = (float(np.log(kernel.A_MIN)), 1.2)
    bound_table = expected_cells(5, 8, 0.0, 1.2, seed=10)
    chain, chain_cls = chain_cells(101)
    starts = count_minimize(monkeypatch, kernel)
    cases = [(expected_cells(5, 8, 0.7, 1.2, seed=8), identity_classes(8), kernel.START),
             (poisson_cells(4, 8, 0.7, 1.2, seed=13, total=15000.0), identity_classes(8), kernel.START),
             (poisson_cells(6, 12, 0.5, 1.1, seed=5), identity_classes(12), kernel.START),
             (chain, chain_cls, kernel.START), (bound_table, identity_classes(8), on_bound),
             (bound_table[bound_table["k"] >= 1], identity_classes(8), on_bound)]
    for seed in range(20, 30):
        cases.append((poisson_cells(5, 10, 1.0 + seed % 3, 0.8 + 0.1 * (seed % 5), seed), identity_classes(10), kernel.START))
    for cells, cls_of_k, start in cases:
        p = kernel.prepare(cells, cls_of_k)
        starts.clear()
        without = kernel.fit_prepared(p, start=start, scan=False)
        starts.clear()
        with_scan = kernel.fit_prepared(p, start=start)
        assert len(starts) == 1 and with_scan == without
        assert with_scan["converged"] is True


def test_converged_requires_the_final_point_to_pass_the_scan(monkeypatch):
    """With no restart allowed the lower-peak fit stays where it is and is flagged not converged; the scan, not the other tests, flags it."""
    from rq2lib import kernel
    p = two_peak_cells()
    monkeypatch.setattr(kernel, "RESTARTS", 0)
    assert kernel.fit_prepared(p, start=LOWER_START, scan=False)["converged"] is True
    fit = kernel.fit_prepared(p, start=LOWER_START)
    assert fit["converged"] is False and fit["loglik"] == pytest.approx(-9420.195, abs=1e-3)


def test_scan_shares_its_sparse_sums_across_reweighted_tables():
    """reweight passes the cached sparse sums of prepare on, so a bootstrap run builds them once per row (cost only)."""
    from rq2lib import kernel
    p = two_peak_cells()
    kernel._scan_profile(p)
    q = kernel.reweight(p, p["h_mc"][p["flat"]] * 0 + 1.0, p["expo"])
    assert q["scan_cache"] is p["scan_cache"] and set(p["scan_cache"]) == {"s_mc", "s_m"}
