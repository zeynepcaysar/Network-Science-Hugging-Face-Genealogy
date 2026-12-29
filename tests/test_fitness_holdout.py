"""Tests for the D-05 hold-out rq2_growth/rq2lib/holdout.py (FIT-02, D-05), plan 06-04.

Two kinds of context are built here, nothing is imported from the stage scripts and nothing is written:
- a planted Poisson panel on calendar months (24 months from 2024-01, node factors lognormal, month factors lognormal), written
  from scratch below, for the closed-form score against a piece-by-piece brute force and for the control and the bootstrap;
- a small M1 net grown by load.simulate on the synthetic bursty schedule of tests/sim_helpers.py and run through the real chain
  (events.replay, bootstrap.net_context), for the pieces that need a real context: the pre-cutoff kernel refit and eta (leakage
  test), the late entrants and the bootstrap weights.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_holdout.py
"""
import numpy as np
import pytest

SIM_CUTOFF = "1970-08-01T00:00:00Z"  # a month bound of the simulated net's window (12 months from 1970-01): 7 months before, 5 after
SIM_END = "1971-01-01T00:00:00Z"
MONTH_SEC = 2_600_000


# ---------------------------------------------------------------- helpers
def calendar_bounds(n_months, first="2024-01"):
    """The n_months + 1 month-start seconds from the month `first` on."""
    months = np.datetime64(first, "M") + np.arange(n_months + 1)
    return months.astype("datetime64[s]").astype(np.int64)


def iso(second):
    return str(np.datetime64(int(second), "s")) + "Z"


def panel(seed, n_nodes=2500, n_months=24, a=1.0, beta=1.0, sigma=1.0, rate=0.05):
    """A ctx of a planted Poisson panel and its truth (ctx, eta, c).

    One exposure piece per (node, month) from the entry month on, the degree path an exogenous non-decreasing walk, and the hits per
    piece Poisson(rate eta c_m (k + a)^beta seconds / MONTH_SEC). The ctx has the keys of a net context that the hold-out reads
    (n_nodes, n_uploaders, version, net_key, months, bounds, entry_sec, pieces, hit_parent, hit_month).
    """
    rng = np.random.default_rng(seed)
    bounds = calendar_bounds(n_months)
    entry_month = rng.integers(0, n_months, n_nodes)
    entry_sec = bounds[entry_month] + rng.integers(0, MONTH_SEC // 2, n_nodes)
    eta = np.exp(rng.normal(0.0, sigma, n_nodes))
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
    counts = rng.poisson(rate * eta[node] * c[month] * (k + a) ** beta * seconds / MONTH_SEC)
    take = np.repeat(np.arange(len(node)), counts)
    ctx = {"version": "panel", "net_key": f"panel:{seed}", "n_nodes": n_nodes, "n_uploaders": 1, "months": np.arange(n_months),
           "bounds": bounds, "entry_sec": entry_sec, "pieces": {"node": node, "month": month, "k": k, "seconds": seconds},
           "hit_parent": node[take], "hit_month": month[take]}
    return ctx, eta, c


_SIM = {}


def sim_ctx():
    """(ctx, net) of a 4,000-node M1 net on the bursty schedule, through replay and net_context (built once per run)."""
    if "ctx" not in _SIM:
        import load
        from rq2lib import bootstrap, events, exposure
        from sim_helpers import bursty_schedule
        sim = load.simulate(bursty_schedule(4000, n_roots=5, months=12, burst_share=0.2), "M1", a=1.0, seed=("holdout_test", 1))
        start, stop = events.family_window(sim, SIM_END)
        months, bounds = exposure.month_bounds(start, stop)
        rep = events.replay(sim, start, stop)
        _SIM["ctx"], _SIM["net"] = bootstrap.net_context(sim, rep, bounds, months, "holdout_test", "sim"), sim
    return _SIM["ctx"], _SIM["net"]


def without_post_hits(ctx, post):
    """A copy of a net context with every counted hit of a held-out month removed from every hit array (pieces keep the exposure)."""
    keep = ~post[ctx["pieces"]["hit_month"]]
    pieces = {key: (value[keep] if key.startswith("hit_") else value) for key, value in ctx["pieces"].items()}
    out = {key: (value[keep] if key.startswith("hit_") and len(value) == len(keep) else value) for key, value in ctx.items()}
    out["pieces"] = pieces
    out["hit_month"] = pieces["hit_month"]
    return out


# ---------------------------------------------------------------- cutoff
def test_cutoff_masks():
    """24 monthly bounds with the cutoff at bound 18 give 18 pre and 6 post months; a cutoff between bounds raises ValueError."""
    from rq2lib import holdout
    bounds = calendar_bounds(24)
    ctx = {"months": np.arange(24), "bounds": bounds}
    pre, post = holdout.cutoff_masks(ctx, iso(bounds[18]))
    assert pre.sum() == 18 and post.sum() == 6
    assert pre[:18].all() and post[18:].all() and not (pre & post).any()
    with pytest.raises(ValueError):
        holdout.cutoff_masks(ctx, iso(bounds[18] + 86400))
    with pytest.raises(ValueError):  # the window start leaves no month before the cutoff
        holdout.cutoff_masks(ctx, iso(bounds[0]))
    with pytest.raises(ValueError):  # the window end leaves no month after it
        holdout.cutoff_masks(ctx, iso(bounds[-1]))


def test_cutoff_is_the_pre_registered_constant():
    """The default cutoff is fitness_rule.CUTOFF: one home for the pre-registered value."""
    from rq2lib import fitness_rule, holdout
    assert holdout.CUTOFF is fitness_rule.CUTOFF == "2026-05-01T00:00:00Z"


# ---------------------------------------------------------------- the score
def test_gain_zero_without_fitness():
    """With eta 1 everywhere the two models are the same model, so the gain is exactly 0.0."""
    from rq2lib import holdout
    ctx, _, _ = panel(3, n_nodes=800)
    pre, post = holdout.cutoff_masks(ctx, iso(ctx["bounds"][18]))
    table = holdout.holdout_table(ctx, 1.0, 1.0, post)
    assert table["n_hits"] > 0
    assert holdout.gain(table, np.ones(ctx["n_nodes"])) == 0.0


def test_gain_matches_brute_force():
    """gain equals the two profiled Poisson log-likelihoods computed piece by piece, difference per held-out hit, to 1e-10."""
    from rq2lib import holdout
    ctx, _, _ = panel(7, n_nodes=600, sigma=1.0, rate=0.1)
    pre, post = holdout.cutoff_masks(ctx, iso(ctx["bounds"][18]))
    eta = holdout.eta_pre(ctx, 1.0, 1.0, pre)["eta"]
    assert np.ptp(eta) > 0.5  # a non-trivial eta
    table = holdout.holdout_table(ctx, 1.0, 1.0, post)

    pieces = ctx["pieces"]
    hits = {}
    for node, month in zip(ctx["hit_parent"].tolist(), ctx["hit_month"].tolist()):
        if post[month]:
            hits[(node, month)] = hits.get((node, month), 0) + 1
    total = sum(hits.values())
    assert total == table["n_hits"] > 100
    loglik = {"with": 0.0, "without": 0.0}
    for month in np.flatnonzero(post).tolist():
        rows = [(int(node), float((k + 1.0) ** 1.0 * sec)) for node, m, k, sec in
                zip(pieces["node"].tolist(), pieces["month"].tolist(), pieces["k"].tolist(), pieces["seconds"].tolist()) if m == month]
        h_month = sum(count for (node, m), count in hits.items() if m == month)
        if h_month == 0:
            continue
        s_without = sum(w for _, w in rows)
        s_with = sum(eta[node] * w for node, w in rows)
        for node, w in rows:
            count = hits.get((node, month), 0)
            if count:
                loglik["without"] += count * np.log(h_month / s_without * w) - h_month / s_without * w
                loglik["with"] += count * np.log(h_month / s_with * eta[node] * w) - h_month / s_with * eta[node] * w
            else:
                loglik["without"] -= h_month / s_without * w
                loglik["with"] -= h_month / s_with * eta[node] * w
    expected = (loglik["with"] - loglik["without"]) / total
    assert holdout.gain(table, eta) == pytest.approx(expected, abs=1e-10)


def test_gain_positive_and_shuffle_lower():
    """With planted lognormal fitness (sigma 1) estimated before the cutoff, the held-out gain is positive and the shuffle is lower."""
    from rq2lib import holdout
    ctx, _, _ = panel(11, n_nodes=3000, sigma=1.0, rate=0.05)
    pre, post = holdout.cutoff_masks(ctx, iso(ctx["bounds"][18]))
    est = holdout.eta_pre(ctx, 1.0, 1.0, pre)
    table = holdout.holdout_table(ctx, 1.0, 1.0, post)
    real = holdout.gain(table, est["eta"])
    shuffled = holdout.shuffle_within(est["eta"], est["estimate"]["cohort"], np.random.default_rng(0))
    control = holdout.gain(table, shuffled)
    assert real > 0.02
    assert control < real - 0.02


def test_shuffle_within_cohort():
    """The shuffle permutes eta inside each cohort, leaves nodes outside every cohort alone and is the same for the same stream."""
    from rq2lib import holdout
    eta = np.arange(1.0, 13.0)
    cohort = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, 2])
    out = holdout.shuffle_within(eta, cohort, np.random.default_rng(5))
    assert (out[cohort == -1] == eta[cohort == -1]).all() and out[11] == eta[11]
    for j in (0, 1):
        assert sorted(out[cohort == j]) == sorted(eta[cohort == j])
    assert not (out == eta).all()
    again = holdout.shuffle_within(eta, cohort, np.random.default_rng(5))
    np.testing.assert_array_equal(out, again)
    assert (eta == np.arange(1.0, 13.0)).all()  # the input is not changed


def test_shuffle_gains_helper():
    """shuffle_gains scores N_SHUFFLES within-cohort shuffles from one named stream: reproducible, one gain each, below the real gain (U-4)."""
    from rq2lib import holdout
    assert holdout.N_SHUFFLES == 200
    ctx, _, _ = panel(11, n_nodes=3000, sigma=1.0, rate=0.05)
    pre, post = holdout.cutoff_masks(ctx, iso(ctx["bounds"][18]))
    est = holdout.eta_pre(ctx, 1.0, 1.0, pre)
    table = holdout.holdout_table(ctx, 1.0, 1.0, post)
    cohort = est["estimate"]["cohort"]
    labels = ("shuffle_helper_test", 1)
    gains = holdout.shuffle_gains(table, est["eta"], cohort, labels, n=12)
    assert gains.shape == (12,) and np.isfinite(gains).all()
    np.testing.assert_array_equal(gains, holdout.shuffle_gains(table, est["eta"], cohort, labels, n=12))  # the same stream, the same gains
    other = holdout.shuffle_gains(table, est["eta"], cohort, ("shuffle_helper_test", 2), n=12)
    assert not np.array_equal(gains, other)
    assert len(set(gains.tolist())) > 1  # the shuffles differ from each other
    real = holdout.gain(table, est["eta"])
    assert np.percentile(gains, 95) < real - 0.02
    # each entry is exactly the gain of one shuffle_within draw of the named stream
    import load
    rng = load.rng_for(*labels)
    first = holdout.gain(table, holdout.shuffle_within(est["eta"], cohort, rng))
    assert gains[0] == first
    default = holdout.shuffle_gains(table, est["eta"], cohort, labels)
    assert default.shape == (200,) and default[:12].tolist() == gains.tolist()  # a longer run extends the same stream
    assert (est["eta"] == holdout.eta_pre(ctx, 1.0, 1.0, pre)["eta"]).all()  # eta is not changed


# ---------------------------------------------------------------- no leakage
def test_pre_only():
    """Removing every hit of the held-out months changes neither the pre-cutoff kernel refit nor eta and phi (D-05, T-06-10)."""
    from rq2lib import holdout
    ctx, _ = sim_ctx()
    pre, post = holdout.cutoff_masks(ctx, SIM_CUTOFF)
    assert pre.sum() == 7 and post.sum() == 5
    assert post[ctx["hit_month"]].sum() > 50  # there are held-out hits to remove
    cut = without_post_hits(ctx, post)
    assert post[cut["hit_month"]].sum() == 0
    kernel_a, kernel_b = holdout.pre_kernel(ctx, None, pre), holdout.pre_kernel(cut, None, pre)
    assert kernel_a["fit_note"] == "" and kernel_a["a"] == kernel_b["a"] and kernel_a["beta"] == kernel_b["beta"]
    assert kernel_a["n_hits"] == kernel_b["n_hits"] > 0
    est_a = holdout.eta_pre(ctx, kernel_a["a"], kernel_a["beta"], pre)
    est_b = holdout.eta_pre(cut, kernel_b["a"], kernel_b["beta"], pre)
    np.testing.assert_array_equal(est_a["eta"], est_b["eta"])
    assert est_a["phi"] == est_b["phi"]
    assert holdout.holdout_table(ctx, kernel_a["a"], kernel_a["beta"], post)["n_hits"] > holdout.holdout_table(
        cut, kernel_a["a"], kernel_a["beta"], post)["n_hits"] == 0


def test_late_entrants_kept():
    """Nodes entering after the cutoff get eta 1 and their held-out hits stay in the score's denominator (Pitfall 7)."""
    from rq2lib import holdout
    ctx, _ = sim_ctx()
    pre, post = holdout.cutoff_masks(ctx, SIM_CUTOFF)
    kernel = holdout.pre_kernel(ctx, None, pre)
    est = holdout.eta_pre(ctx, kernel["a"], kernel["beta"], pre)
    cut_sec = int(ctx["bounds"][np.flatnonzero(post)[0]])
    late = np.asarray(ctx["entry_sec"]) >= cut_sec
    assert late.sum() > 100
    assert (est["eta"][late] == 1.0).all()
    table = holdout.holdout_table(ctx, kernel["a"], kernel["beta"], post)
    assert table["n_hits"] == int(post[ctx["hit_month"]].sum())  # every held-out hit of a parent is in the denominator
    assert np.isin(table["hit_node"], np.flatnonzero(late)).any()  # and some of them belong to late entrants
    assert np.isfinite(holdout.gain(table, est["eta"]))


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_ones_weight():
    """node_weight of ones gives the point gain; bootstrap_gain returns finite replicates, identical on a second call (same streams)."""
    from rq2lib import holdout
    ctx, _ = sim_ctx()
    pre, post = holdout.cutoff_masks(ctx, SIM_CUTOFF)
    kernel = holdout.pre_kernel(ctx, None, pre)
    eta = holdout.eta_pre(ctx, kernel["a"], kernel["beta"], pre)["eta"]
    table = holdout.holdout_table(ctx, kernel["a"], kernel["beta"], post)
    point = holdout.gain(table, eta)
    assert holdout.gain(table, eta, node_weight=np.ones(ctx["n_nodes"])) == pytest.approx(point, abs=1e-14)
    first = holdout.bootstrap_gain(table, eta, ctx, 6)
    assert first.shape == (6,) and np.isfinite(first).all()
    np.testing.assert_array_equal(first, holdout.bootstrap_gain(table, eta, ctx, 6))
    assert first.std() > 0  # the replicates differ from each other
    lo, hi = holdout.interval(first)
    assert lo <= np.median(first) <= hi
    lo_nan, hi_nan = holdout.interval(np.array([np.nan, np.nan]))
    assert np.isnan(lo_nan) and np.isnan(hi_nan)


def test_bootstrap_gain_node_weight():
    """plan 06-12: bootstrap_gain(node_weight=None) is the 06-04 definition (the gain with the parent weights of every replicate); node
    weights of ones give the same bytes; a 0/1 mask gives, per replicate, the gain with weight = parent weight x mask."""
    import inspect

    from rq2lib import bootstrap, holdout
    ctx, _ = sim_ctx()
    pre, post = holdout.cutoff_masks(ctx, SIM_CUTOFF)
    kernel = holdout.pre_kernel(ctx, None, pre)
    eta = holdout.eta_pre(ctx, kernel["a"], kernel["beta"], pre)["eta"]
    table = holdout.holdout_table(ctx, kernel["a"], kernel["beta"], post)
    reps = 5
    assert inspect.signature(holdout.bootstrap_gain).parameters["node_weight"].default is None
    old = np.array([holdout.gain(table, eta, node_weight=bootstrap.draw_weights(ctx, r, mode="parent")[0]) for r in range(reps)])
    np.testing.assert_array_equal(holdout.bootstrap_gain(table, eta, ctx, reps), old)  # the default path is the 06-04 one, byte for byte
    np.testing.assert_array_equal(holdout.bootstrap_gain(table, eta, ctx, reps, node_weight=None), old)
    np.testing.assert_array_equal(holdout.bootstrap_gain(table, eta, ctx, reps, node_weight=np.ones(ctx["n_nodes"])), old)
    mask = np.random.default_rng(7).random(ctx["n_nodes"]) < 0.4
    got = holdout.bootstrap_gain(table, eta, ctx, reps, node_weight=mask.astype(np.float64))
    want = np.array([holdout.gain(table, eta, node_weight=bootstrap.draw_weights(ctx, r, mode="parent")[0] * mask) for r in range(reps)])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)
    assert np.isfinite(got).all() and not np.allclose(got, old)
    np.testing.assert_array_equal(holdout.bootstrap_gain(table, eta, ctx, 3, start_rep=2, node_weight=mask.astype(np.float64)), got[2:5])
