"""Tests of the joint group fits in rq2lib.kernel and of the design-effect-adjusted group tests in rq2lib.bootstrap (KERN-04,
KERN-05; D-06, D-10, D-12).

The model of a group comparison: every group g has its own cells and its own profiled month factors; the shape parameters
(log a_g, beta_g) are free per group ('none'), share beta ('beta': one beta, one a per group) or share both ('both': one
(a, beta)). The naive LRs follow D-10's order, first equal beta (none against beta, a free per group), then equal a given a
shared beta (beta against both). The Rao-Scott step divides the naive LR by the mean eigenvalue of (C V_naive C')^-1
(C V_boot C') (assumption A2) and a bootstrap Wald statistic is the cross-check. What each group of tests proves:

- fit_joint: 'none' is exactly the separate fits; equal truths give LRs of zero, different betas or different a give a large LR
  in the right test only; share 'beta' and 'both' converge, and a group planted at a = 0 reports a_at_bound; a joint fit
  that stalls on the plateau (on the bound or a hair above it, cold or warm-started on the bound) is restarted from the
  profile's best a and converges, again when a still-held group fails at the moved beta (G rounds on top of RESTARTS), and on a
  small interior a it reaches the log-likelihood of the planted values; a restart that does not improve is discarded and the fit stays
  flagged; a joint fit that passes the converged rule on its own makes the same searches as before the restart existed; fits
  whose searches stopped short reach the profile maximum, and a search that the test cuts short is restarted from its own end
  point with the same held groups, more than three times while the point improves and at most G + RESTARTS times;
- joint_info: its inverse reproduces the naive profile variance of beta of one group, and parameters on a bound are left out;
- rao_scott: one degree of freedom gives delta = var_boot / var_naive, more degrees of freedom the mean eigenvalue, the Wald
  form is the numpy quadratic form, a singular matrix gives NaN;
- run_joint: all groups of one net are fitted on the same replicate weights (research Pitfall 3), so a heavy uploader shared by
  two groups correlates their beta replicates, and weights from separate streams would not;
- joint_test: the fields for two and for four groups, df = G - 1, and the 'a on bound' branch.

Random numbers come only from np.random.default_rng with explicit integer seeds.

Run from the repo root after activating the venv:  python -m pytest tests/test_joint_fit.py
"""
import calendar

import numpy as np
import pandas as pd
import pytest
from scipy import stats

START = calendar.timegm((2026, 1, 1, 0, 0, 0))
END = calendar.timegm((2026, 4, 1, 0, 0, 0))
DAY = 86400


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


def prepared(cells):
    """kernel.prepare on identity classes (one class per degree)."""
    from rq2lib import kernel
    return kernel.prepare(cells, np.arange(int(cells["k"].max()) + 1, dtype=np.int64))


def net_from(node_secs, authors, edges):
    """load.Net from node seconds, one author per node and (parent, child) pairs; ids n00000, n00001, ... in index order."""
    import load
    ids = np.array([f"n{i:05d}" for i in range(len(node_secs))], dtype=object)
    nodes = pd.DataFrame({"id": ids, "author": authors, "families": "Qwen", "is_swarm": False})
    return load.Net(ids, np.array(node_secs, dtype=np.int64), [p for p, _ in edges], [c for _, c in edges], nodes=nodes)


def shared_uploader_net(seed, n_groups=2, per_group=40, n_children=2000):
    """(net, group of every node): roots in n_groups blocks, children attach with probability proportional to k + 1.

    A child that picks a parent of degree 3 or more is uploaded by the one account "bulk", the others by 15 small accounts: the
    bulk account makes the high-degree hits of every group, so its replicate weight moves every group's beta the same way.
    """
    rng = np.random.default_rng(seed)
    n_roots = n_groups * per_group
    secs = np.sort(rng.choice(np.arange(START + 10, END - 10), n_children, replace=False))
    node_secs = [START - DAY * (i + 1) for i in range(n_roots)]
    authors = [f"root{i}" for i in range(n_roots)]
    group = [i // per_group for i in range(n_roots)]
    degree, edges = [0] * n_roots, []
    for t in secs.tolist():
        weight = np.array(degree, dtype=float) + 1
        parent = int(rng.choice(n_roots, p=weight / weight.sum()))
        node_secs.append(t)
        authors.append("bulk" if degree[parent] >= 3 else f"u{int(rng.integers(15))}")
        group.append(group[parent])
        edges.append((parent, len(node_secs) - 1))
        degree[parent] += 1
    return net_from(node_secs, authors, edges), np.array(group)


def zero_floor_net(seed, n_groups=2, per_group=25, n_children=2000):
    """(net, group of every node): every root has one child before the window and arrivals attach with probability proportional
    to the root's degree (a = 0); the children never get a child of their own but sit in the pool at k = 0, so the maximum-likelihood
    a of every group is on its lower bound."""
    rng = np.random.default_rng(seed)
    n_roots = n_groups * per_group
    secs = np.sort(rng.choice(np.arange(START + 10, END - 10), n_children, replace=False))
    node_secs = [START - DAY * (i + 10) for i in range(n_roots)]
    authors = [f"root{i}" for i in range(n_roots)]
    group = [i // per_group for i in range(n_roots)]
    degree, edges = [0] * n_roots, []
    for r in range(n_roots):
        node_secs.append(START - 3 * DAY)
        authors.append(f"u{int(rng.integers(15))}")
        group.append(group[r])
        edges.append((r, len(node_secs) - 1))
        degree[r] += 1
    for t in secs.tolist():
        weight = np.array(degree, dtype=float)
        parent = int(rng.choice(n_roots, p=weight / weight.sum()))
        node_secs.append(t)
        authors.append(f"u{int(rng.integers(15))}")
        group.append(group[parent])
        edges.append((parent, len(node_secs) - 1))
        degree[parent] += 1
    return net_from(node_secs, authors, edges), np.array(group)


def group_rows(net, group, n_groups, min_parents=5):
    """(ctx, rds): the net's context and one row_data per group of parents."""
    from rq2lib import bootstrap, events, exposure
    rep = events.replay(net, START, END)
    months, bounds = exposure.month_bounds(START, END)
    ctx = bootstrap.net_context(net, rep, bounds, months, "v", "k")
    return ctx, [bootstrap.row_data(ctx, group == g, min_parents=min_parents) for g in range(n_groups)]


def corr(x, y):
    """Pearson correlation over the replicates where both values are finite."""
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


# ---------------------------------------------------------------- fit_joint and joint_lr
def test_fit_joint_none_equals_separate():
    """share 'none' is the per-group fit_prepared fits: a and beta equal, loglik summed."""
    from rq2lib import kernel
    specs = [(3, 12, 0.8, 1.1, 1), (5, 15, 1.5, 0.9, 2), (4, 10, 0.3, 1.3, 3)]
    ps = [prepared(poisson_cells(*spec)) for spec in specs]
    joint = kernel.fit_joint(ps, share="none")
    separate = [kernel.fit_prepared(p) for p in ps]
    assert joint["share"] == "none" and joint["converged"]
    np.testing.assert_array_equal(joint["a"], [f["a"] for f in separate])
    np.testing.assert_array_equal(joint["beta"], [f["beta"] for f in separate])
    np.testing.assert_array_equal(joint["a_at_bound"], [f["a_at_bound"] for f in separate])
    assert joint["loglik"] == pytest.approx(sum(f["loglik"] for f in separate), rel=1e-12)
    assert joint["a"].shape == (3,) and joint["beta"].shape == (3,)


def test_equal_truth_small_lr():
    """Four exact tables of one (a, beta) = (0.8, 1.1) with different seeds and month counts: both LRs are zero."""
    from rq2lib import kernel
    ps = [prepared(expected_cells(months, 12, 0.8, 1.1, seed)) for months, seed in ((3, 11), (4, 12), (5, 13), (6, 14))]
    out = kernel.joint_lr(ps)
    assert out["lr_beta"] < 1e-6 and out["lr_a"] < 1e-6, out
    assert out["df_beta"] == 3 and out["df_a"] == 3
    assert out["p_beta_naive"] > 0.999 and out["p_a_naive"] > 0.999
    assert set(out["fits"]) == {"none", "beta", "both"}
    for fit in (out["fits"]["beta"], out["fits"]["both"]):
        np.testing.assert_allclose(fit["beta"], 1.1, atol=1e-5)
        np.testing.assert_allclose(fit["a"], 0.8, atol=1e-4)


def test_negative_lr_is_a_failed_fit_not_zero(monkeypatch):
    """A larger model with a worse log-likelihood than the nested smaller one beyond PROFILE_TOL gives NaN and a note, not lr = 0 (WR-04);
    a shortfall within PROFILE_TOL is optimiser noise and stays 0."""
    from rq2lib import kernel
    ps = [prepared(expected_cells(months, 12, 0.8, 1.1, seed)) for months, seed in ((3, 11), (4, 12))]
    real = kernel.fit_joint

    def worse(share, by):
        def fake(ps_, share_, **kw):
            fit = real(ps_, share_, **kw)
            return {**fit, "loglik": fit["loglik"] - by} if share_ == share else fit
        return fake

    monkeypatch.setattr(kernel, "fit_joint", worse("none", 1.0))  # the free fit (more parameters) is 1 log-likelihood unit worse than the nested one
    out = kernel.joint_lr(ps)
    assert np.isnan(out["lr_beta"]) and np.isnan(out["p_beta_naive"]) and "negative LR of beta" in out["note_beta"]
    assert np.isfinite(out["lr_a"]) and out["note_a"] == ""
    monkeypatch.setattr(kernel, "fit_joint", worse("beta", 1.0))  # now the a test: share 'beta' is the larger model
    out = kernel.joint_lr(ps)
    assert np.isfinite(out["lr_beta"]) and out["note_beta"] == "" and np.isnan(out["lr_a"]) and "negative LR of a" in out["note_a"]
    monkeypatch.setattr(kernel, "fit_joint", worse("none", 1e-8))  # within PROFILE_TOL: noise, clipped to 0 as before
    out = kernel.joint_lr(ps)
    assert np.isfinite(out["lr_beta"]) and out["lr_beta"] >= 0 and out["note_beta"] == ""


# ---------------------------------------------------------------- WR-03: the shared fits scan like the free ones
def boosted_group(a, beta, boost, seed, total=3000.0):
    """A group of exact expected counts of (a, beta) whose k = 0 cells run at `boost` times their rate (the profile gets two peaks)."""
    cells = expected_cells(5, 25, a, beta, seed, total)
    mean = cells["hits"].to_numpy() * np.where(cells["k"].to_numpy() == 0, boost, 1.0)
    cells["hits"] = mean * (total / mean.sum())
    return prepared(cells)


def two_peaked_groups():
    """Two groups, (a, beta) = (5, 1) and (300, 3.5) with a boosted k = 0: the shared-beta search from the default start, without
    the scan, settles on a lower peak than the best shared beta (about 227 log-likelihood units below it)."""
    return [boosted_group(5.0, 1.0, 1.0, 3), boosted_group(300.0, 3.5, 3.0, 5)]


def two_peaked_both_groups():
    """Two groups, (a, beta) = (5, 1) and (60, 2.2) with a boosted k = 0: the shared (a, beta) search from the default start, without
    the scan, settles on a lower peak than the best common grid point (about 150 log-likelihood units below it)."""
    return [boosted_group(5.0, 1.0, 1.0, 3), boosted_group(60.0, 2.2, 6.0, 5)]


def brute_shared_beta(ps):
    """Largest summed log-likelihood of the groups at one common beta, each group at its own best a: a fine beta grid, then a bounded search."""
    from scipy import optimize
    from rq2lib import kernel
    def f(beta):
        return -sum(kernel._best_over_log_a(p, beta) for p in ps)
    grid = np.linspace(kernel.BETA_MIN, kernel.BETA_MAX, 161)
    values = [f(b) for b in grid]
    i = int(np.argmin(values))
    res = optimize.minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded", options={"xatol": 1e-9})
    return -min(res.fun, values[i])


def no_scan(monkeypatch, kernel):
    """The joint fits as they were before WR-03: a scan that never finds a better grid point."""
    monkeypatch.setattr(kernel, "_joint_scan", lambda mats, share: (-np.inf, np.zeros(len(mats)), 0.0))


def test_shared_beta_fit_reaches_the_best_shared_beta_on_two_peaked_groups(monkeypatch):
    """Without the scan the shared-beta fit passes every test on the lower peak; with it the fit is the brute-force shared-beta optimum, and
    the LR of equal beta is the gain of the free fit over that optimum, not over a fit that sat on the lower peak (WR-03)."""
    from rq2lib import kernel
    ps = two_peaked_groups()
    best = brute_shared_beta(ps)
    no_scan(monkeypatch, kernel)
    low = kernel.fit_joint(ps, "beta")
    low_lr = kernel.joint_lr(ps)
    monkeypatch.undo()
    assert low["converged"] and low["loglik"] < best - 100  # nothing flagged it
    fit = kernel.fit_joint(ps, "beta")
    assert fit["converged"] and fit["loglik"] == pytest.approx(best, abs=1e-3)
    out = kernel.joint_lr(ps)
    free = kernel.fit_joint(ps, "none")["loglik"]
    assert out["lr_beta"] == pytest.approx(2 * (free - best), abs=0.02) and out["fits"]["beta"]["converged"]
    assert low_lr["lr_beta"] > out["lr_beta"] + 100  # the inflated LR of the unscanned shared fit
    assert out["lr_a"] >= 0 and out["fits"]["both"]["converged"]


def test_shared_both_fit_scans_a_common_a_and_beta(monkeypatch):
    """share 'both' restarts from the best common grid (a, beta) in the same way, and the three fits stay nested by their log-likelihoods."""
    from rq2lib import kernel
    ps = two_peaked_both_groups()
    no_scan(monkeypatch, kernel)
    low = kernel.fit_joint(ps, "both")
    monkeypatch.undo()
    fit = kernel.fit_joint(ps, "both")
    assert low["converged"] and fit["loglik"] > low["loglik"] + 100 and fit["converged"]
    fits = kernel.joint_lr(ps)["fits"]
    assert fits["none"]["loglik"] >= fits["beta"]["loglik"] - kernel.PROFILE_TOL >= fits["both"]["loglik"] - 2 * kernel.PROFILE_TOL


def test_converged_requires_the_shared_fit_to_pass_the_scan(monkeypatch):
    """With no restart allowed a shared fit left on the lower peak is flagged not converged (the scan, not the other tests, flags it)."""
    from rq2lib import kernel
    ps = [boosted_group(60.0, 2.2, 3.0, 3)] * 2  # the two-peaked table of the WR-05 scan tests, twice
    start = {"a": [1e-3, 1e-3], "beta": [0.3, 0.3]}  # a start on the lower peak
    grids = [kernel._scan_matrix(p) for p in ps]
    assert kernel.fit_joint(ps, "beta", start=start)["converged"] is True  # without the scan the point passes
    monkeypatch.setattr(kernel, "RESTARTS", 0)
    assert kernel.fit_joint(ps, "beta", start=start, grids=grids)["converged"] is False
    monkeypatch.undo()
    assert kernel.fit_joint(ps, "beta", start=start, grids=grids)["converged"] is True


def test_warm_started_replicate_fits_do_not_scan(monkeypatch):
    """A fit_joint with a start (a bootstrap replicate) builds no scan grids: the cost of the replicates is unchanged (WR-03)."""
    from rq2lib import kernel
    ps = two_peaked_groups()
    point = kernel.fit_joint(ps, "beta")

    def refuse(p):
        raise AssertionError("a warm-started fit must not scan")
    monkeypatch.setattr(kernel, "_scan_matrix", refuse)
    again = kernel.fit_joint(ps, "beta", start=point)
    assert again["loglik"] == pytest.approx(point["loglik"], abs=1e-6)


def test_joint_scan_values_are_real_points_of_the_shared_model():
    """The best grid value of a shared model is the summed log-likelihood at a real point of it, so it never exceeds the best shared value."""
    from rq2lib import kernel
    ps = two_peaked_groups()
    mats = [kernel._scan_matrix(p) for p in ps]
    value, log_a, beta = kernel._joint_scan(mats, "beta")
    assert value == pytest.approx(sum(kernel._loglik(p, np.exp(la), beta) for p, la in zip(ps, log_a)), abs=1e-6)
    assert value <= brute_shared_beta(ps) + 1e-6
    value_both, log_a_both, beta_both = kernel._joint_scan(mats, "both")
    assert value_both == pytest.approx(sum(kernel._loglik(p, np.exp(log_a_both[0]), beta_both) for p in ps), abs=1e-6)
    assert value_both <= value + 1e-9  # a common a is a restriction of an a per group


def test_different_beta_large_lr():
    """Different beta gives a large LR of equal beta; equal beta with different a does not, and gives a large LR of equal a."""
    from rq2lib import kernel
    ps = [prepared(poisson_cells(4, 15, 1.0, 0.8, 21, total=200_000.0)), prepared(poisson_cells(4, 15, 1.0, 1.2, 22, total=200_000.0))]
    out = kernel.joint_lr(ps)
    assert out["lr_beta"] > 50 and out["p_beta_naive"] < 1e-10 and out["df_beta"] == 1
    ps = [prepared(poisson_cells(4, 15, 0.2, 1.0, 23, total=200_000.0)), prepared(poisson_cells(4, 15, 3.0, 1.0, 24, total=200_000.0))]
    out = kernel.joint_lr(ps)
    assert out["lr_beta"] < stats.chi2.ppf(0.999, 1), out
    assert out["lr_a"] > 50 and out["p_a_naive"] < 1e-10 and out["df_a"] == 1


def test_fit_joint_converged_and_bounds():
    """share 'beta' and 'both' converge on tables of one truth; a group planted at a = 0 reports a_at_bound in share 'beta'."""
    from rq2lib import kernel
    ps = [prepared(expected_cells(months, 12, 0.8, 1.1, seed)) for months, seed in ((3, 31), (4, 32), (5, 33))]
    for share in ("beta", "both"):
        fit = kernel.fit_joint(ps, share=share)
        assert fit["converged"] and fit["share"] == share and not fit["a_at_bound"].any(), (share, fit)
    np.testing.assert_allclose(kernel.fit_joint(ps, "beta")["beta"], 1.1, atol=1e-5)
    both = kernel.fit_joint(ps, "both")
    assert len(set(both["a"])) == 1 and len(set(both["beta"])) == 1

    ps = [prepared(expected_cells(4, 12, 0.0, 1.0, 34)), prepared(expected_cells(4, 12, 1.0, 1.0, 35))]
    fit = kernel.fit_joint(ps, "beta")
    assert fit["a_at_bound"].tolist() == [True, False] and fit["a"][0] == kernel.A_MIN
    assert fit["converged"] and fit["beta"][0] == fit["beta"][1]
    assert fit["a"][1] == pytest.approx(1.0, rel=0.05)


def test_joint_search_checks_fixed_groups_against_the_profile():
    """With no k = 0 cells the log a gradient of a group held at A_MIN is O(A_MIN), so the shared fit is converged only when
    the profile agrees that the group has no better a: a group planted at a = 5 held on the bound is not converged, one
    planted at a = 0 is, in share 'beta' and in share 'both' with every group held (WR-01)."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    interior = [no_k0(expected_cells(4, 10, 5.0, 0.9, 51)), no_k0(expected_cells(4, 10, 0.0, 0.9, 52))]
    edge = [no_k0(expected_cells(4, 10, 0.0, 0.9, 53)), no_k0(expected_cells(4, 10, 0.0, 0.9, 54))]
    start = [0.0, 0.9]  # log a of the one free group, beta
    held = np.array([True, False])
    fit = kernel._joint_search(interior, "beta", held, start)
    assert fit["a_at_bound"][0] and not fit["converged"]
    fit = kernel._joint_search(edge, "beta", held, start)
    assert fit["a_at_bound"][0] and fit["converged"]
    fit = kernel._joint_search(interior, "both", np.array([True, True]), [0.9])
    assert fit["a_at_bound"].all() and not fit["converged"]
    fit = kernel._joint_search(edge, "both", np.array([True, True]), [0.9])
    assert fit["a_at_bound"].all() and fit["converged"]


def count_joint_searches(monkeypatch, kernel, cut_first=False):
    """Record the (share, held groups) of every kernel._joint_search call. With cut_first the first one runs L-BFGS-B for one
    iteration only; otherwise the calls are unchanged."""
    real = kernel._joint_search
    calls = []

    def wrapper(ps, share, fixed, x0):
        with monkeypatch.context() as m:
            if cut_first and not calls:
                m.setattr(kernel, "LBFGS_MAXITER", 1)
            calls.append((share, np.asarray(fixed, bool).tolist()))
            return real(ps, share, fixed, x0)

    monkeypatch.setattr(kernel, "_joint_search", wrapper)
    return calls


@pytest.mark.parametrize("share", ["beta", "both"])
def test_fit_joint_restarts_a_stalled_bound_group(monkeypatch, share):
    """fit_joint warm-started with every a on the bound (a bootstrap replicate of a point joint fit on the bound) on tables without
    k = 0 cells planted at a = 2: the free search stalls on the plateau and the held candidate fails the profile. fit_joint then
    restarts the free search once from the profile's best a at the stalled beta and keeps the better point, which is the planted
    optimum, converged (WR-01 follow-up: before the restart both shares came back on A_MIN, converged False)."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    ps = [no_k0(expected_cells(4, 10, 2.0, 0.9, 55)), no_k0(expected_cells(4, 10, 2.0, 0.9, 56))]
    start = {"a": np.full(2, kernel.A_MIN), "beta": np.full(2, 0.9), "a_at_bound": np.ones(2, bool)}
    calls = count_joint_searches(monkeypatch, kernel)
    fit = kernel.fit_joint(ps, share, start=start)
    assert len(calls) == 3 and calls[-1] == (share, [False, False])  # free search, held candidate, restart with every a free
    assert fit["converged"] and not fit["a_at_bound"].any() and fit["share"] == share
    assert set(fit) == {"a", "beta", "loglik", "a_at_bound", "converged", "share"}
    np.testing.assert_allclose(fit["a"], 2.0, rtol=1e-4)
    np.testing.assert_allclose(fit["beta"], 0.9, atol=1e-5)


def test_fit_joint_restart_repeats_when_a_held_group_fails_at_the_new_beta(monkeypatch):
    """A cold share 'beta' fit of three tables without k = 0 cells whose single fits all sit on the bound. The free search is cut
    after one iteration, so the held candidate is clearly the better of the two (uncut, they tie to round-off, and which one is
    kept depends on the last digits of log and exp). The held candidate fails the profile for the second group. Restarting with
    that group free moves the shared beta, and at the new beta the first group, still held, fails too, so a second restart frees
    it. The result passes the profile check for every group."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    ps = [no_k0(poisson_cells(5, 8, 0.0, 1.0, 10)), no_k0(poisson_cells(5, 8, 0.05, 0.8, 12)),
          no_k0(poisson_cells(5, 8, 0.05, 1.2, 10))]
    calls = count_joint_searches(monkeypatch, kernel, cut_first=True)
    fit = kernel.fit_joint(ps, "beta")
    assert [held for _, held in calls] == [[False] * 3, [True] * 3, [True, False, True], [False, False, True]]
    assert fit["converged"] and fit["a_at_bound"].tolist() == [False, False, True]
    beta = float(fit["beta"][0])
    for p, a in zip(ps, fit["a"]):
        assert kernel._best_over_log_a(p, beta) <= kernel._loglik(p, a, beta) + kernel.PROFILE_TOL


def test_fit_joint_restarts_a_group_stalled_just_above_the_bound():
    """The second form of the plateau stall in the joint fits: a group whose a ends a hair above A_MIN (not on the bound) passes
    the gradient test although its profile at the shared beta is better, so the profile check runs for every group. A cold share
    'beta' fit whose first group's single fit sits on the bound, and warm starts a hair above the bound in shares 'beta' and
    'both', each came back converged with a profile gap of 0.16 to 3.9 before the check covered every group; now they pass it."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    def profile_ok(ps, fit, share):
        beta = float(fit["beta"][0])
        if share == "both":
            return kernel._best_over_log_a_shared(ps, beta) <= fit["loglik"] + kernel.PROFILE_TOL
        return all(kernel._best_over_log_a(p, beta) <= kernel._loglik(p, a, beta) + kernel.PROFILE_TOL
                   for p, a in zip(ps, fit["a"]))

    ps = [no_k0(expected_cells(4, 10, 0.0, 0.8, 63)), no_k0(expected_cells(4, 10, 2.0, 1.0, 64))]
    fit = kernel.fit_joint(ps, "beta")
    assert fit["converged"] and profile_ok(ps, fit, "beta")
    ps = [no_k0(expected_cells(4, 10, 2.0, 0.9, 55)), no_k0(expected_cells(4, 10, 2.0, 0.9, 56))]
    start = {"a": np.full(2, kernel.A_MIN * (1 + 1e-8)), "beta": np.full(2, 0.9), "a_at_bound": np.zeros(2, bool)}
    for share in ("beta", "both"):
        fit = kernel.fit_joint(ps, share, start=start)
        assert fit["converged"] and profile_ok(ps, fit, share) and not fit["a_at_bound"].any(), share
        np.testing.assert_allclose(fit["a"], 2.0, rtol=1e-4)
        np.testing.assert_allclose(fit["beta"], 0.9, atol=1e-5)


@pytest.mark.parametrize("share, a, seeds, a_rtol, beta_atol", [("beta", (0.003, 0.006), (65, 66), 0.25, 1e-3),
                                                               ("beta", (0.003, 0.006), (57, 58), 0.25, 1e-3),
                                                               ("both", (0.003, 0.003), (61, 62), 1e-3, 1e-6)])
def test_fit_joint_small_a_from_the_bound_start_reaches_the_planted_likelihood(share, a, seeds, a_rtol, beta_atol):
    """Small interior a (0.003, 0.006) from the bootstrap warm start on the bound, on tables without k = 0 cells: the held groups
    are released, the plateau is followed over several restarts and the fit converges at the log-likelihood of the planted values.
    On tables without degree-0 cells the likelihood is nearly flat in a very small a, so a is known only roughly there: with one a
    per group the fit can stop with a off by 16% and beta by 1e-4, at a log-likelihood within 1e-5 of the planted one. Those two
    cases therefore ask for a within 25% and beta within 1e-3; with one common a (share 'both') a stays within 0.1% and beta within
    1e-6. The likelihood is asked for within 1e-4 in all three. How many restarts the fit takes depends on the last digits of log
    and exp, so no count is asserted; the restarts are tested on cut searches below."""
    from rq2lib import kernel
    ps = [prepared(c[c["k"] >= 1]) for c in (expected_cells(4, 10, a[0], 1.0, seeds[0]), expected_cells(4, 10, a[1], 1.0, seeds[1]))]
    fit = kernel.fit_joint(ps, share, start={"a": np.full(2, kernel.A_MIN), "beta": np.full(2, 1.0)})
    assert fit["converged"] and not fit["a_at_bound"].any()
    beta = float(fit["beta"][0])
    if share == "both":
        assert kernel._best_over_log_a_shared(ps, beta) <= fit["loglik"] + kernel.PROFILE_TOL
    else:
        for p, a_g in zip(ps, fit["a"]):
            assert kernel._best_over_log_a(p, beta) <= kernel._loglik(p, a_g, beta) + kernel.PROFILE_TOL
    planted = sum(kernel._loglik(p, a_g, 1.0) for p, a_g in zip(ps, a))
    assert fit["loglik"] == pytest.approx(planted, abs=1e-4)
    np.testing.assert_allclose(fit["a"], a, rtol=a_rtol)
    np.testing.assert_allclose(fit["beta"], 1.0, atol=beta_atol)


def test_fit_joint_held_group_rounds_do_not_count_against_restarts(monkeypatch):
    """fit_joint allows G rounds for releasing held groups on top of RESTARTS: with RESTARTS = 0 the cold three-group share
    'beta' fit of test_fit_joint_restart_repeats_when_a_held_group_fails_at_the_new_beta (free search cut as there) still frees
    the two held groups that fail the profile, one per round, and converges."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    ps = [no_k0(poisson_cells(5, 8, 0.0, 1.0, 10)), no_k0(poisson_cells(5, 8, 0.05, 0.8, 12)),
          no_k0(poisson_cells(5, 8, 0.05, 1.2, 10))]
    monkeypatch.setattr(kernel, "RESTARTS", 0)
    calls = count_joint_searches(monkeypatch, kernel, cut_first=True)
    fit = kernel.fit_joint(ps, "beta")
    assert [held for _, held in calls] == [[False] * 3, [True] * 3, [True, False, True], [False, False, True]]
    assert fit["converged"] and fit["a_at_bound"].tolist() == [False, False, True]
    beta = float(fit["beta"][0])
    for p, a in zip(ps, fit["a"]):
        assert kernel._best_over_log_a(p, beta) <= kernel._loglik(p, a, beta) + kernel.PROFILE_TOL


@pytest.mark.parametrize("share", ["beta", "both"])
def test_fit_joint_discards_a_restart_that_does_not_improve(monkeypatch, share):
    """The joint restarts also run only while the point improves: when the restart search ends no higher than the stalled point
    (forced here by giving it the stalled loglik), fit_joint keeps the stalled point with converged False and stops."""
    from rq2lib import kernel

    def no_k0(cells):
        return prepared(cells[cells["k"] >= 1])

    ps = [no_k0(expected_cells(4, 10, 2.0, 0.9, 55)), no_k0(expected_cells(4, 10, 2.0, 0.9, 56))]
    start = {"a": np.full(2, kernel.A_MIN), "beta": np.full(2, 0.9), "a_at_bound": np.ones(2, bool)}
    real = kernel._joint_search
    found = []

    def no_better(ps_, share_, fixed, x0):
        fit = real(ps_, share_, fixed, x0)
        if len(found) >= 2:  # a restart: no higher than the stalled point the first two searches kept
            fit = dict(fit, loglik=max(f["loglik"] for f in found[:2]))
        found.append(fit)
        return fit

    monkeypatch.setattr(kernel, "_joint_search", no_better)
    fit = kernel.fit_joint(ps, share, start=start)
    assert len(found) == 3  # free search, held candidate, one restart that did not improve
    assert fit["converged"] is False and fit["loglik"] == max(f["loglik"] for f in found[:2])
    assert set(fit) == {"a", "beta", "loglik", "a_at_bound", "converged", "share"}


def test_fit_joint_restart_only_runs_for_a_stalled_group(monkeypatch):
    """A joint fit that passes the converged rule (gradient test and every group's profile check) on its own makes the
    _joint_search calls it made before the restart existed: one for share 'beta' without a group near the bound, two for share
    'beta' with a group on its true bound optimum (the held candidate) and two for share 'both' (free and all held), so its
    numbers are unchanged."""
    from rq2lib import kernel
    calls = count_joint_searches(monkeypatch, kernel)
    interior = [prepared(expected_cells(months, 12, 0.8, 1.1, seed)) for months, seed in ((3, 31), (4, 32), (5, 33))]
    bounded = [prepared(expected_cells(4, 12, 0.0, 1.0, 34)), prepared(expected_cells(4, 12, 1.0, 1.0, 35))]
    for ps, share, want in ((interior, "beta", 1), (interior, "both", 2), (bounded, "beta", 2)):
        calls.clear()
        fit = kernel.fit_joint(ps, share)
        assert fit["converged"] and len(calls) == want, (share, calls)


def record_joint_searches(monkeypatch, kernel, cut):
    """Record (held groups, start, end point in the same free parameters) of every share 'beta' kernel._joint_search call, and stop
    L-BFGS-B after two iterations in the first `cut` of them: those searches end short of the optimum with any maths library."""
    real = kernel._joint_search
    calls = []

    def wrapper(ps, share, fixed, x0):
        with monkeypatch.context() as m:
            if len(calls) < cut:
                m.setattr(kernel, "LBFGS_MAXITER", 2)
            fit = real(ps, share, fixed, x0)
        held = np.asarray(fixed, bool)
        calls.append((held.tolist(), np.array(x0, np.float64), np.append(np.log(fit["a"])[~held], fit["beta"][0])))
        return fit

    monkeypatch.setattr(kernel, "_joint_search", wrapper)
    return calls


@pytest.mark.parametrize("months, kmax, a, beta, seeds, cold", [(12, 10, 0.3, 0.3, (56, 57), True),
                                                              (12, 10, 1.0, 0.3, (55, 56), False),
                                                              (12, 10, 5.0, 1.5, (56, 57), False)])
def test_fit_joint_restarts_a_search_that_fails_the_gradient_test(months, kmax, a, beta, seeds, cold):
    """A joint search can stop short of the optimum (L-BFGS-B's relative-reduction stop) and fail the gradient test, and the
    profile check never runs on it. Share 'beta' on Poisson pairs without k = 0 cells: a cold fit, and two fits warm-started with
    every a on the bound (a bootstrap replicate of a point joint fit on the bound). The result passes the gradient test and every
    group's profile check at the shared beta, and no beta of a grid over [BETA_MIN, BETA_MAX] has a better profile. Before the
    restart covered gradient failures these fits came back converged False, 0.24 to 60 below that profile (the 7 to 19 unconverged
    joint replicates per setup on the Mistral quant_collapsed tables). Which of their searches stops short depends on the last
    digits of log and exp, which differ between systems, so the restart itself is asserted on cut searches in the two tests below."""
    from rq2lib import kernel
    ps = [prepared(c[c["k"] >= 1]) for c in (poisson_cells(months, kmax, a, beta, seed) for seed in seeds)]
    start = None if cold else {"a": np.full(2, kernel.A_MIN), "beta": np.full(2, beta), "a_at_bound": np.ones(2, bool)}
    assert_at_the_profile_maximum(kernel, ps, kernel.fit_joint(ps, "beta", start=start))


def assert_at_the_profile_maximum(kernel, ps, fit):
    """A converged share 'beta' fit: every group's a is the best one at the shared beta and no beta of a grid does better."""
    assert fit["converged"] is True
    shared = float(fit["beta"][0])
    for p, a_g in zip(ps, fit["a"]):
        assert kernel._best_over_log_a(p, shared) <= kernel._loglik(p, a_g, shared) + kernel.PROFILE_TOL
    profile = [sum(kernel._best_over_log_a(p, b) for p in ps) for b in np.linspace(kernel.BETA_MIN, kernel.BETA_MAX, 51)]
    assert max(profile) <= fit["loglik"] + kernel.PROFILE_TOL


def assert_resumes(calls, first, last):
    """Every search of calls[first:last] starts where the search before it ended, with the same held groups."""
    for i in range(first, last):
        assert calls[i][0] == calls[i - 1][0], (i, calls[i][0], calls[i - 1][0])
        np.testing.assert_allclose(calls[i][1], calls[i - 1][2], rtol=0, atol=1e-12, err_msg=str(i))


@pytest.mark.parametrize("a, beta, seeds", [(0.3, 0.3, (56, 57)), (1.0, 0.3, (55, 56)), (5.0, 1.5, (56, 57))])
def test_fit_joint_restarts_a_cut_search_from_its_own_end_point(monkeypatch, a, beta, seeds):
    """A search stopped after two iterations fails the gradient test on every system (warm start away from the bound, so the fit
    begins with one search and no held candidate). With every search cut, fit_joint restarts each one from its own end point, goes
    on while the point improves and ends after G + RESTARTS restarts with the fit flagged. With the first five cut, the restarts go
    past three and the fit reaches the profile maximum, converged."""
    from rq2lib import kernel
    ps = [prepared(c[c["k"] >= 1]) for c in (poisson_cells(12, 10, a, beta, seed) for seed in seeds)]
    start = {"a": np.full(2, 30.0), "beta": np.full(2, 2.5), "a_at_bound": np.zeros(2, bool)}
    with monkeypatch.context() as m:
        calls = record_joint_searches(m, kernel, cut=np.inf)
        fit = kernel.fit_joint(ps, "beta", start=start)
    assert len(calls) == 1 + len(ps) + kernel.RESTARTS
    assert_resumes(calls, 1, len(calls))
    assert fit["converged"] is False
    calls = record_joint_searches(monkeypatch, kernel, cut=5)
    fit = kernel.fit_joint(ps, "beta", start=start)
    assert len(calls) > 5  # more than three restarts
    assert_resumes(calls, 1, 6)
    assert_at_the_profile_maximum(kernel, ps, fit)


def test_fit_joint_gradient_restart_keeps_the_held_groups(monkeypatch):
    """The restart after a failed gradient test holds the same groups on A_MIN. The first group is planted at a = 0: the free
    search (cut) is followed by the held candidate (cut), which is kept, and every restart of it keeps the first group held and
    starts where the search before it ended. With all searches cut the fit ends after G + RESTARTS restarts, flagged; with the
    first six cut it goes on to the planted values, converged."""
    from rq2lib import kernel
    ps = [prepared(expected_cells(4, 12, 0.0, 1.0, 34)), prepared(expected_cells(4, 12, 1.0, 1.0, 35))]
    start = {"a": np.array([kernel.A_MIN, 5.0]), "beta": np.full(2, 0.5), "a_at_bound": np.array([True, False])}
    with monkeypatch.context() as m:
        calls = record_joint_searches(m, kernel, cut=np.inf)
        fit = kernel.fit_joint(ps, "beta", start=start)
    assert [c[0] for c in calls[:2]] == [[False, False], [True, False]]  # the free search, then the held candidate
    assert len(calls) == 2 + len(ps) + kernel.RESTARTS
    assert_resumes(calls, 2, len(calls))
    assert fit["converged"] is False and fit["a_at_bound"].tolist() == [True, False]
    calls = record_joint_searches(monkeypatch, kernel, cut=6)
    fit = kernel.fit_joint(ps, "beta", start=start)
    assert len(calls) > 6 and calls[2][0] == [True, False]
    assert_resumes(calls, 2, 7)
    assert fit["converged"] is True and fit["a_at_bound"].tolist() == [True, False]
    np.testing.assert_allclose(fit["a"][1], 1.0, rtol=1e-4)
    np.testing.assert_allclose(fit["beta"], 1.0, atol=1e-5)


def test_fit_joint_rejects_bad_input():
    from rq2lib import kernel
    p = prepared(poisson_cells(3, 8, 1.0, 1.0, 41))
    with pytest.raises(ValueError):
        kernel.fit_joint([], "none")
    with pytest.raises(ValueError):
        kernel.fit_joint([p, p], "gamma")
    empty = kernel.reweight(p, np.zeros(len(p["k"])), p["expo"])
    with pytest.raises(ValueError):
        kernel.fit_joint([p, empty], "beta")


# ---------------------------------------------------------------- joint_info
def test_joint_info_matches_profile_var():
    """For one interior group, the inverse observed information has the naive profile variance of beta on its beta diagonal."""
    from rq2lib import kernel
    p = prepared(poisson_cells(4, 20, 1.5, 1.2, 51, total=50_000.0))
    fit = kernel.fit_joint([p], share="none")
    assert not fit["a_at_bound"].any()
    names, info = kernel.joint_info([p], fit, "none")
    assert names == ["log_a[0]", "beta[0]"] and info.shape == (2, 2)
    np.testing.assert_allclose(info, info.T, rtol=1e-6)
    var_beta = np.linalg.inv(info)[names.index("beta[0]"), names.index("beta[0]")]
    assert var_beta == pytest.approx(kernel.profile_var_beta(p, kernel.fit_prepared(p)), rel=0.05)


def test_joint_info_leaves_bound_out():
    """A group whose a sits on its bound drops its log a from the information and from the returned names."""
    from rq2lib import kernel
    ps = [prepared(expected_cells(4, 12, 0.0, 1.0, 52)), prepared(expected_cells(4, 12, 1.0, 1.0, 53))]
    fit = kernel.fit_joint(ps, "beta")
    names, info = kernel.joint_info(ps, fit, "beta")
    assert names == ["log_a[1]", "beta"] and info.shape == (2, 2)
    names, info = kernel.joint_info(ps[1:], kernel.fit_joint(ps[1:], "both"), "both")
    assert names == ["log_a", "beta"]


# ---------------------------------------------------------------- rao_scott
def test_rao_scott_one_df():
    """With one degree of freedom delta = v_boot / v_naive; the Wald form is theta^2 / v_boot."""
    from rq2lib import bootstrap
    out = bootstrap.rao_scott(8.0, np.array([0.3]), np.array([[1.0]]), np.array([[0.01]]), np.array([[0.04]]))
    assert out["df"] == 1 and out["delta"] == pytest.approx(4.0) and out["delta_spread"] == pytest.approx(1.0)
    assert out["lr_adj"] == pytest.approx(2.0) and out["p_adj"] == pytest.approx(stats.chi2.sf(2.0, 1))
    assert out["wald_boot"] == pytest.approx(0.09 / 0.04) and out["p_wald"] == pytest.approx(stats.chi2.sf(2.25, 1))


def test_rao_scott_multi_df():
    """v_boot = 2.5 x v_naive on a three-df contrast space gives delta 2.5; the Wald statistic is the numpy quadratic form."""
    from rq2lib import bootstrap
    rng = np.random.default_rng(61)
    root = rng.normal(size=(4, 4))
    v_naive = root @ root.T + 4 * np.eye(4)
    v_boot = 2.5 * v_naive
    contrast = np.hstack([np.eye(3), -np.ones((3, 1))])
    theta = np.array([0.4, 0.1, -0.2, 0.3])
    out = bootstrap.rao_scott(12.0, theta, contrast, v_naive, v_boot)
    assert out["df"] == 3 and out["delta"] == pytest.approx(2.5) and out["delta_spread"] == pytest.approx(1.0)  # all eigenvalues 2.5
    assert out["lr_adj"] == pytest.approx(12.0 / 2.5) and out["p_adj"] == pytest.approx(stats.chi2.sf(12.0 / 2.5, 3))
    ct = contrast @ theta
    want = float(ct @ np.linalg.inv(contrast @ v_boot @ contrast.T) @ ct)
    assert out["wald_boot"] == pytest.approx(want) and out["p_wald"] == pytest.approx(stats.chi2.sf(want, 3))

    different = np.diag([1.0, 2.0, 3.0, 4.0])  # unequal ratios: delta is the mean eigenvalue, not the largest
    out = bootstrap.rao_scott(6.0, theta, np.eye(4), np.eye(4), different)
    assert out["delta"] == pytest.approx(2.5) and out["delta_spread"] == pytest.approx(4.0)  # eigenvalues 1 to 4 (WR-06)

    indefinite = bootstrap.rao_scott(6.0, theta[:2], np.eye(2), np.diag([1.0, -1.0]), np.diag([3.0, 1.0]))  # eigenvalues 3 and -1
    assert indefinite["delta"] == pytest.approx(1.0) and indefinite["delta_spread"] == float("inf")  # the row stands out (IN-02)
    assert np.isfinite(indefinite["lr_adj"]) and np.isfinite(indefinite["p_wald"])

    singular = bootstrap.rao_scott(12.0, theta, contrast, v_naive, np.ones((4, 4)))
    assert all(np.isnan(singular[key]) for key in ("delta", "delta_spread", "lr_adj", "p_adj", "wald_boot", "p_wald")) and singular["df"] == 3


# ---------------------------------------------------------------- run_joint and joint_test
def test_run_joint_shared_weights():
    """Every group of a net is fitted on the weights of one replicate: replicate 4 equals a manual recomputation, a heavy
    uploader shared by two groups correlates their beta replicates, and weights from separate streams would not."""
    from rq2lib import bootstrap, kernel
    net, group = shared_uploader_net(1)
    ctx, rds = group_rows(net, group, 2)
    assert [rd["fit_note"] for rd in rds] == ["", ""]
    points = [bootstrap.point_estimate(rd) for rd in rds]
    out = bootstrap.run_joint(ctx, rds, 100)
    assert out["beta_free"].shape == (100, 2) and out["log_a_free"].shape == (100, 2)
    assert out["beta_shared"].shape == (100,) and out["log_a_shared"].shape == (100, 2)

    wp, wu = bootstrap.draw_weights(ctx, 4)
    reweighted = []
    for rd, point in zip(rds, points):
        hits = np.bincount(rd["hit_cell"], weights=wp[rd["hit_parent"]] * wu[rd["hit_uploader"]], minlength=len(rd["cells"]))
        reweighted.append(kernel.reweight(rd["p_fit"], hits[rd["kept_idx"]], (rd["xt"] @ wp)[rd["kept_idx"]]))
    free = [kernel.fit_prepared(p) for p in reweighted]
    shared = kernel.fit_joint(reweighted, "beta")
    np.testing.assert_allclose(out["beta_free"][4], [f["beta"] for f in free], rtol=1e-4)
    np.testing.assert_allclose(out["log_a_free"][4], np.log([f["a"] for f in free]), rtol=1e-3, atol=1e-4)
    assert out["beta_shared"][4] == pytest.approx(shared["beta"][0], rel=1e-4)

    assert corr(out["beta_free"][:, 0], out["beta_free"][:, 1]) > 0.2
    separate = np.full((100, 2), np.nan)
    for r in range(100):
        wp2, wu2 = bootstrap.draw_weights(ctx, r + 10_000)  # the second group gets the weights of another replicate stream
        wp1, wu1 = bootstrap.draw_weights(ctx, r)
        for g, (w_p, w_u) in enumerate(((wp1, wu1), (wp2, wu2))):
            separate[r, g] = bootstrap._replicate(rds[g], points[g], w_p, w_u)[1]
    assert corr(separate[:, 0], separate[:, 1]) < 0.1


def test_run_joint_split_run_and_failures(monkeypatch):
    """A run can be split at start_rep; a replicate with all weights zero is a NaN row, never an exception."""
    from rq2lib import bootstrap
    net, group = shared_uploader_net(2, per_group=20, n_children=900)
    ctx, rds = group_rows(net, group, 2)
    whole = bootstrap.run_joint(ctx, rds, 6)
    first, second = bootstrap.run_joint(ctx, rds, 3), bootstrap.run_joint(ctx, rds, 3, start_rep=3)
    for key in ("beta_free", "log_a_free", "log_a_shared"):
        np.testing.assert_array_equal(np.concatenate([first[key], second[key]]), whole[key])
    np.testing.assert_array_equal(np.concatenate([first["beta_shared"], second["beta_shared"]]), whole["beta_shared"])
    monkeypatch.setattr(bootstrap, "draw_weights", lambda c, r, mode="two_way": (np.zeros(c["n_nodes"]), np.ones(c["n_uploaders"])))
    out = bootstrap.run_joint(ctx, rds, 3)
    assert np.isnan(out["beta_free"]).all() and np.isnan(out["beta_shared"]).all() and out["failed"].all()


@pytest.mark.parametrize("n_groups", [2, 4])
def test_joint_test_fields(n_groups):
    """joint_test on two or four rows: finite beta-test fields, df = G - 1, labels as given, one shared weight draw per replicate."""
    from rq2lib import bootstrap
    net, group = shared_uploader_net(3, n_groups=n_groups, per_group=40 if n_groups == 2 else 20)
    ctx, rds = group_rows(net, group, n_groups)
    labels = [f"g{i}" for i in range(n_groups)]
    out = bootstrap.joint_test(ctx, rds, 30, labels=labels)
    assert out["g"] == n_groups and out["labels"] == labels
    assert out["df_beta"] == n_groups - 1 and out["df_a"] == n_groups - 1
    for key in ("lr_beta", "delta_beta", "lr_adj_beta", "p_adj_beta", "wald_boot_beta", "p_wald_beta", "p_beta_naive"):
        assert np.isfinite(out[key]), (key, out)
    assert out["delta_beta"] > 0 and out["lr_adj_beta"] == pytest.approx(out["lr_beta"] / out["delta_beta"])
    assert out["p_adj_beta"] == pytest.approx(stats.chi2.sf(out["lr_adj_beta"], n_groups - 1))
    assert out["n_boot"] == 30 and 0 <= out["n_boot_failed"] < 30 and out["note_a"] == "" and out["note_beta"] == ""
    assert out["point_converged"] is True and out["point_converged_beta"] is True and out["point_converged_a"] is True
    assert 0 <= out["n_boot_unconverged"] <= out["n_boot"] - out["n_boot_failed"]
    for key in ("lr_a", "delta_a", "lr_adj_a", "p_adj_a", "wald_boot_a", "p_wald_a", "p_a_naive"):
        assert np.isfinite(out[key]), (key, out)


def test_joint_test_a_on_bound():
    """When a group's a sits on A_MIN in the beta-shared fit the a test keeps the naive LR and the Wald check but not lr_adj."""
    from rq2lib import bootstrap
    net, group = zero_floor_net(1)
    ctx, rds = group_rows(net, group, 2)
    out = bootstrap.joint_test(ctx, rds, 20)
    assert out["note_a"] == "a on bound" and np.isnan(out["lr_adj_a"]) and np.isnan(out["p_adj_a"]) and np.isnan(out["delta_a"])
    assert np.isfinite(out["lr_a"]) and out["lr_a"] >= 0 and out["df_a"] == 1
    assert np.isfinite(out["lr_beta"]) and np.isfinite(out["lr_adj_beta"])


def test_joint_test_refuses_unfitted_row():
    """A row without a fit has no point estimate to test: ValueError naming the row, not a NaN table."""
    from rq2lib import bootstrap
    net, group = shared_uploader_net(4, per_group=20, n_children=900)
    ctx, rds = group_rows(net, group, 2)
    rds[1]["fit_note"] = "no hits"
    with pytest.raises(ValueError, match="no hits"):
        bootstrap.joint_test(ctx, rds, 5)
