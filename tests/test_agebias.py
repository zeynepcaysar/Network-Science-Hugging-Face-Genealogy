"""Tests of the no-noise target of the step estimator, rq2_growth/rq2lib/agebias.py (AGE-01; D-02), plan 07-17.

The target is what the month-factor estimator of rq2lib.agefit returns on the planted model with no noise: the expected hits of
every age piece (the compensator of the planted kernel and aging curve, on the network's own arrivals and degrees) summed into
the estimator's own cells and fitted with agefit.fit. Each group below proves one thing about it:

- identity: the expected hits of all pieces add up to the counted hits, for a step table, the exponential and the power law
- hand: a hand-built pool of two parents and three hits, with the expected hits worked out here from (k + a)^beta x A(age) / W
- direct sum: the expansion of the power law into decaying exponentials gives the same expected hits as a sum over every
  candidate parent at every hit, to 1e-6 (the expansion's own error is at most 1e-8)
- refusals: a step table whose edges are not the piece edges, a kind the target does not know, a node mask that changes the cells
- slow: on networks grown with exact draws (load.simulate step=0) the estimate minus the target has mean zero for all three
  curves, under the family-wise rule of the recovery check (Bonferroni over the tested bins at family level 0.05, t with n - 1 df),
  while the old target (the weighted bin average) fails that rule

Run from the repo root after activating the venv:  python -m pytest tests/test_agebias.py            (quick tests)
                                                    python -m pytest tests/test_agebias.py -m slow   (the exact-draw test, 5 to 15 min)
"""
import functools

import numpy as np
import pytest

SECONDS_PER_DAY = 86400
T_BASE = 1_700_000_000     # second of the first slot of a synthetic network (roots enter at second 0)
STRETCH = 4000             # seconds between two arrivals of a synthetic network
EDGES_DAYS = (1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730)  # written here, not read from agefit
STEP_VALUES = (6.0, 3.5, 2.2, 1.6, 1.25, 1.0, 0.8, 0.65, 0.5, 0.42, 0.35, 0.3)
STEP_SPEC = ("piecewise", (0.0,) + tuple(float(e) for e in EDGES_DAYS), STEP_VALUES)
CONSTANT_SPEC = ("piecewise", STEP_SPEC[1], (1.0,) * 12)
EXP_SPEC = ("exp", 120.0)
POWER_SPEC = ("power", 1.0)
PIECE_KEYS = ("node", "k", "lo", "seconds", "age_bin")  # the per-piece arrays of an ages dict


# ---------------------------------------------------------------- networks
def synthetic_schedule(n, n_roots=20):
    """A schedule of n nodes: n_roots roots at second 0, then one arrival every STRETCH seconds from T_BASE on, one parent each."""
    import load
    base = load.synthetic_arrivals(n, n_roots=n_roots, m=1)
    return load.Schedule(base.root_sec, base.slot_sec * STRETCH + T_BASE, base.slot_m, meta=base.meta)


@functools.lru_cache(maxsize=None)
def grown(n, aging, seed, a=1.0, beta=1.0):
    """(sim, ctx, ages, rd, table) of a network grown with exact draws (step=0) and read the way the recovery stage reads it."""
    import load
    from rq2lib import agefit, events, exposure
    schedule = synthetic_schedule(n)
    end = int(load.month_start_sec(load.month_of(int(schedule.slot_sec.max())) + 1))
    sim = load.simulate(schedule, None, a=a, beta=beta, aging=aging, step=0, seed=("agebias_test", seed))
    start, _ = events.family_window(sim)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)
    ctx, ages = agefit.age_context(sim, rep, bounds, months, "synthetic", f"agebias_test:{seed}")
    rd = agefit.age_row(ctx, ages, node_mask=None)
    table = None if rd["fit_note"] else agefit.prepare(rd, ages["n_bins"])
    return sim, ctx, ages, rd, table


def expected_of(net_parts, aging, a=1.0, beta=1.0):
    """The expected hits of every piece of a grown network under the planted model."""
    from rq2lib import agebias
    sim, ctx, ages, rd, table = net_parts
    return agebias.expected_piece_hits(ages, ctx["hit_t"], ctx["entry_sec"], a, beta, aging, t0=int(ages["bounds"][0]))


# ---------------------------------------------------------------- a hand-built pool
def hand_pool():
    """(ages, hit_t, entry_sec) of two parents and three hits, cut into age pieces by hand (days x 86,400 seconds).

    Parent 0 enters at day 0 and parent 1 at day 1.5. The hits are at 2 d, 4 d and 6 d after the start (the event second is one
    later than these: the estimator places a hit at the second before it); the first and third hit parent 0 and the second hits
    parent 1, so the degrees change one second after each. Pieces are [lo, lo + seconds) with the parent's degree k and age bin.
    """
    d = SECONDS_PER_DAY
    # parent 0: hit 1 at 2 d (its degree becomes 1 at 2 d + 1 s), hit 3 at 6 d (degree 2 at 6 d + 1 s); parent 1: hit 2 at 4 d (degree 1)
    pieces = [  # (node, k, lo, hi, age_bin)
        (0, 0, 0 * d, 1 * d, 0), (0, 0, 1 * d, 2 * d + 1, 1), (0, 1, 2 * d + 1, 3 * d, 1), (0, 1, 3 * d, 6 * d + 1, 2),
        (0, 2, 6 * d + 1, 7 * d, 2), (0, 2, 7 * d, 10 * d, 3),
        (1, 0, 1.5 * d, 2.5 * d, 0), (1, 0, 2.5 * d, 4 * d + 1, 1), (1, 1, 4 * d + 1, 4.5 * d, 1), (1, 1, 4.5 * d, 8.5 * d, 2),
        (1, 1, 8.5 * d, 10 * d, 3)]
    node, k, lo, hi, age_bin = (np.array(column) for column in zip(*pieces))
    lo, hi = lo.astype(np.int64), hi.astype(np.int64)
    ages = {"node": node.astype(np.int64), "k": k.astype(np.int64), "lo": lo, "seconds": hi - lo, "age_bin": age_bin.astype(np.int64),
            "bounds": np.array([0, 10 * d], np.int64), "edges_seconds": np.array(EDGES_DAYS, np.int64) * d, "n_bins": 12}
    hit_t = np.array([2 * d + 1, 4 * d + 1, 6 * d + 1], np.int64)
    entry_sec = np.array([0, int(1.5 * d)], np.int64)
    return ages, hit_t, entry_sec


def test_expected_hits_hand():
    """Two parents and three hits: the expected hits are the fractions (k + a)^beta A(age) / W at the second before each hit."""
    from rq2lib import agebias
    ages, hit_t, entry_sec = hand_pool()
    a, beta = 0.5, 2.0
    w = lambda k: (k + a) ** beta
    v = STEP_VALUES
    # step table: hit 1 (parent 0 in bin 1, parent 1 in bin 0, both degree 0), hit 2 (parent 0 degree 1 in bin 2, parent 1 degree 0 in
    # bin 1), hit 3 (parent 0 degree 1 and parent 1 degree 1, both in bin 2)
    f1 = w(0) * v[1] / (w(0) * v[1] + w(0) * v[0])
    f2 = w(1) * v[2] / (w(1) * v[2] + w(0) * v[1])
    f3 = 0.5
    want = np.zeros(len(ages["node"]))
    want[1], want[6] = f1, 1 - f1       # hit 1: the pieces of parent 0 [1 d, 2 d + 1 s) and of parent 1 [1.5 d, 2.5 d)
    want[3], want[7] = f2 + f3, 1 - f2  # hit 2 and 3: parent 0 [3 d, 6 d + 1 s) (degree 1, bin 2); hit 2: parent 1 [2.5 d, 4 d + 1 s)
    want[9] = f3                        # hit 3: parent 1 [4.5 d, 8.5 d) (degree 1, bin 2)
    got = agebias.expected_piece_hits(ages, hit_t, entry_sec, a, beta, STEP_SPEC, t0=0)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
    assert got.sum() == pytest.approx(3.0, rel=1e-12)
    # exponential, tau 3 days: the weight of a candidate is (k + a)^beta exp(-age / tau), ages from each parent's entry
    tau = 3.0
    s1, s2, s3 = 2.0, 4.0, 6.0
    e0, e1 = 0.0, 1.5
    x1, y1 = w(0) * np.exp(-(s1 - e0) / tau), w(0) * np.exp(-(s1 - e1) / tau)
    x2, y2 = w(1) * np.exp(-(s2 - e0) / tau), w(0) * np.exp(-(s2 - e1) / tau)
    x3, y3 = w(1) * np.exp(-(s3 - e0) / tau), w(1) * np.exp(-(s3 - e1) / tau)
    want = np.zeros(len(ages["node"]))
    want[1], want[6] = x1 / (x1 + y1), y1 / (x1 + y1)
    want[3], want[7] = x2 / (x2 + y2) + x3 / (x3 + y3), y2 / (x2 + y2)
    want[9] = y3 / (x3 + y3)
    got = agebias.expected_piece_hits(ages, hit_t, entry_sec, a, beta, ("exp", tau), t0=0)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
    # the order of the pieces does not matter
    order = np.random.default_rng(3).permutation(len(want))
    shuffled = dict(ages, **{name: ages[name][order] for name in PIECE_KEYS})
    again = agebias.expected_piece_hits(shuffled, hit_t, entry_sec, a, beta, ("exp", tau), t0=0)
    np.testing.assert_allclose(again, want[order], rtol=1e-12, atol=1e-15)


def test_step_edges_must_match():
    """A piecewise curve whose edges are not the age edges of the pieces is refused, naming the edges."""
    from rq2lib import agebias
    ages, hit_t, entry_sec = hand_pool()
    wrong = ("piecewise", (0.0, 2.0, 5.0) + STEP_SPEC[1][3:], STEP_VALUES)
    with pytest.raises(ValueError, match="edges"):
        agebias.expected_piece_hits(ages, hit_t, entry_sec, 0.5, 2.0, wrong, t0=0)
    short = ("piecewise", STEP_SPEC[1][:-1], STEP_VALUES[:-1])
    with pytest.raises(ValueError, match="edges"):
        agebias.expected_piece_hits(ages, hit_t, entry_sec, 0.5, 2.0, short, t0=0)


def test_unknown_curve_refused():
    """A curve kind the target does not know (lognormal, or none) raises ValueError naming it."""
    from rq2lib import agebias
    ages, hit_t, entry_sec = hand_pool()
    with pytest.raises(ValueError, match="lognormal"):
        agebias.expected_piece_hits(ages, hit_t, entry_sec, 0.5, 2.0, ("lognormal", 1.0, 1.0), t0=0)
    with pytest.raises(ValueError, match="aging"):
        agebias.expected_piece_hits(ages, hit_t, entry_sec, 0.5, 2.0, None, t0=0)


def test_hit_without_candidate_refused():
    """A hit at a second where no piece is alive raises ValueError instead of returning NaN."""
    from rq2lib import agebias
    ages, hit_t, entry_sec = hand_pool()
    late = dict(ages, **{name: ages[name][ages["node"] == 1] for name in PIECE_KEYS})  # only parent 1, which enters at 1.5 d
    with pytest.raises(ValueError, match="candidate"):
        agebias.expected_piece_hits(late, np.array([SECONDS_PER_DAY + 1], np.int64), entry_sec, 0.5, 2.0, STEP_SPEC, t0=0)
    for outside in (0, 11 * SECONDS_PER_DAY):
        with pytest.raises(ValueError, match="window"):
            agebias.expected_piece_hits(ages, np.array([outside], np.int64), entry_sec, 0.5, 2.0, STEP_SPEC, t0=0)


# ---------------------------------------------------------------- identity on a grown network
@pytest.mark.parametrize("aging", [STEP_SPEC, EXP_SPEC, POWER_SPEC], ids=["step", "exp", "power"])
def test_expected_hits_identity(aging):
    """On a small synthetic network the expected hits of all pieces sum to the counted hits to 1e-9 relative, for all three curves."""
    parts = grown(3000, aging, 1)
    got = expected_of(parts, aging)
    n_hits = len(parts[1]["hit_t"])
    assert n_hits > 2000
    assert np.isfinite(got).all() and (got >= 0).all()
    assert got.sum() == pytest.approx(n_hits, rel=1e-9)


def direct_sum(net_parts, a, beta, weight_of_age):
    """Expected hits of every piece by the definition: for every hit, every piece alive at the second before it, weighted by
    (k + a)^beta x weight_of_age(age in days at the event second), normalised over the candidates (log scale, so old parents do not underflow)."""
    sim, ctx, ages, rd, table = net_parts
    lo, hi = ages["lo"], ages["lo"] + ages["seconds"]
    entry = ctx["entry_sec"][ages["node"]]
    log_c = beta * np.log(ages["k"] + a)
    out = np.zeros(len(lo))
    for t in np.sort(ctx["hit_t"]):
        alive = np.flatnonzero((lo <= t - 1) & (t - 1 < hi))
        log_w = log_c[alive] + weight_of_age((t - entry[alive]) / SECONDS_PER_DAY)
        log_w -= log_w.max()
        w = np.exp(log_w)
        out[alive] += w / w.sum()
    return out


@pytest.mark.parametrize("tau", [120.0, 2.0])
def test_exp_direct_sum(tau):
    """The exponential's expected hits equal a direct sum over every candidate at every hit, also for a short tau (many blocks)."""
    aging = ("exp", tau)
    parts = grown(2500, aging, 5)
    got = expected_of(parts, aging)
    want = direct_sum(parts, 1.0, 1.0, lambda days: -days / tau)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-11)


def test_step_direct_sum():
    """A step table's expected hits equal a direct sum, with the bin read at the second before the hit (the estimator's own clock)."""
    parts = grown(2500, STEP_SPEC, 6)
    sim, ctx, ages, rd, table = parts
    values = np.array(STEP_VALUES)
    edges = np.array(EDGES_DAYS) * SECONDS_PER_DAY
    entry = ctx["entry_sec"]

    def step_age(days):  # the direct sum passes the age at the event second; the step reads one second earlier
        return np.log(values[np.searchsorted(edges, np.round(days * SECONDS_PER_DAY) - 1, side="right")])

    got = expected_of(parts, STEP_SPEC)
    want = direct_sum(parts, 1.0, 1.0, step_age)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-11)


# ---------------------------------------------------------------- the power law
@pytest.mark.parametrize("nu", [0.5, 1.0, 2.0])
def test_power_terms_accuracy(nu):
    """The terms of power_terms add up to (1 + days)^-nu within 1e-8 relative on a dense grid from 0 to the largest age."""
    from rq2lib import agebias
    max_days = 25000.0
    weights, rates = agebias.power_terms(nu, max_days)
    assert len(weights) == len(rates) and 20 <= len(weights) <= 400 and (weights > 0).all() and (rates > 0).all()
    days = np.concatenate([[0.0], np.geomspace(1e-6, max_days, 20000), np.linspace(0, max_days, 20000)])
    approx = np.exp(-np.outer(days, rates)) @ weights
    exact = (1.0 + days) ** -nu
    assert np.max(np.abs(approx - exact) / exact) < 1e-8


def test_power_terms_refuse_what_the_grid_cannot_reach():
    """A tolerance that float64 cannot reach raises ValueError naming the tolerance and the error reached; nu = 0 is one constant term."""
    from rq2lib import agebias
    with pytest.raises(ValueError, match="tolerance 1e-20"):
        agebias.power_terms(1.0, 5000.0, tol=1e-20)
    weights, rates = agebias.power_terms(0.0, 5000.0)
    assert list(weights) == [1.0] and list(rates) == [0.0]
    with pytest.raises(ValueError, match="nu"):
        agebias.power_terms(-0.5, 5000.0)


@pytest.mark.parametrize("nu", [1.0, 0.5])
def test_power_hits_direct(nu):
    """The expected hits of the power law equal a direct sum over every candidate at every hit to 1e-6 relative (ages from the roots too)."""
    aging = ("power", nu)
    parts = grown(3000, aging, 7)
    got = expected_of(parts, aging)
    want = direct_sum(parts, 1.0, 1.0, lambda days: -nu * np.log1p(days))
    big = want > 1e-9
    np.testing.assert_allclose(got[big], want[big], rtol=1e-6)
    assert np.abs(got - want).max() < 1e-6


def test_power_constant_limit():
    """nu = 0 is the constant curve: its expected hits equal those of a step table of ones to 1e-9."""
    parts = grown(3000, None, 8)
    flat = expected_of(parts, ("power", 0.0))
    ones = expected_of(parts, CONSTANT_SPEC)
    np.testing.assert_allclose(flat, ones, rtol=1e-9, atol=1e-12)


def test_expected_hits_follow_the_hits():
    """Per node, the expected hits track the realised hits: no piece far from its count on exact draws (a coarse sanity bound)."""
    parts = grown(3000, EXP_SPEC, 2)
    sim, ctx, ages, rd, table = parts
    got = expected_of(parts, EXP_SPEC)
    realised = np.bincount(ctx["hit_parent"], minlength=ctx["n_nodes"]).astype(float)
    expected = np.bincount(ages["node"], weights=got, minlength=ctx["n_nodes"])
    assert expected.sum() == pytest.approx(realised.sum(), rel=1e-9)
    big = expected > 20
    assert big.any()
    assert np.all(np.abs(realised[big] - expected[big]) < 6 * np.sqrt(expected[big]) + 5)


# ---------------------------------------------------------------- the target
def test_no_noise_cells_match():
    """The cells built for the expected hits are rd["cells"] row for row; a node mask that changes them is refused."""
    from rq2lib import agebias
    sim, ctx, ages, rd, table = grown(6000, CONSTANT_SPEC, 3)
    assert table is not None, rd["fit_note"]
    planted = {"a": 1.0, "beta": 1.0, "aging": CONSTANT_SPEC}
    out = agebias.no_noise_fit(ctx, ages, rd, table, planted, 1.0, t0=int(ages["bounds"][0]))
    assert out["fit_note"] == ""
    mask = np.ones(ctx["n_nodes"], bool)
    mask[ages["node"][: len(ages["node"]) // 2]] = False
    with pytest.raises(ValueError, match="cells"):
        agebias.no_noise_fit(ctx, ages, rd, table, planted, 1.0, t0=int(ages["bounds"][0]), node_mask=mask)
    with pytest.raises(ValueError, match="window"):
        agebias.no_noise_fit(ctx, ages, rd, table, planted, 1.0, t0=int(ages["bounds"][0]) + 1)


def test_target_constant_curve():
    """On a network grown with no aging at beta = 1 the target is the agefit fit dict: converged, finite positive values, none far from 1."""
    from rq2lib import agebias
    sim, ctx, ages, rd, table = grown(6000, None, 4)
    assert table is not None, rd["fit_note"]
    planted = {"a": 1.0, "beta": 1.0, "aging": CONSTANT_SPEC}
    out = agebias.no_noise_fit(ctx, ages, rd, table, planted, 1.0, t0=int(ages["bounds"][0]))
    assert set(("values", "a", "beta", "converged", "fit_note")) <= set(out)
    assert out["converged"] and out["fit_note"] == "" and out["beta"] == 1.0
    values = out["values"]
    seen = values[np.isfinite(values) & (rd["hits_bin"] >= 100)]  # bins with a few hits sit where a month factor says little
    assert len(seen) >= 6 and (seen > 0).all()
    assert np.max(np.abs(seen - 1.0)) < 0.5, values  # the month factor moves the young bins of a growing pool, no bin is far from 1
    assert values[5] == 1.0


# ---------------------------------------------------------------- unbiased on exact draws (slow)
SLOW_ARRIVALS = 20000           # the schedule of test_small_recovery in tests/test_aging_recovery.py
SLOW_SEEDS = tuple(range(1, 11))
FAMILY_LEVEL = 0.05             # the family-wise level of the recovery check (Bonferroni over the tested bins)
MIN_BIN_HITS = 100              # a bin is tested when every seed has at least this many hits in it


def step_table_spec():
    """The step table of the step_beta1 setting (no_swarm): the committed beta = 1 curve on the 12 age bins, as load.simulate takes it."""
    from rq2lib import aging_params
    return aging_params.aging_spec(aging_params.fit_rows(aging_params.read_aging_params("no_swarm"), "beta1"))


def old_target(parts, point, aging):
    """The weighted bin average of the planted exponential, the target the recovery check used before (ageparam.bin_average)."""
    from rq2lib import ageparam
    sim, ctx, ages, rd, table = parts
    factor = ageparam.month_factors(rd, table, point, ages)
    keep = ages["k"] <= rd["k_trunc"]
    weights = ageparam.piece_weights(ages["k"], ages["seconds"], ages["calendar_month"], factor, 1.0, 1.0) * keep
    return ageparam.bin_average("exp", (float(aging[1]),), ages, weights, ctx["entry_sec"])


@pytest.mark.slow
def test_target_unbiased_exact():
    """Ten exact-draw networks per curve: estimate minus target has mean zero in every tested bin (family-wise), the old bin average does not."""
    from scipy import stats
    from rq2lib import agebias, agefit
    curves = {"exp": EXP_SPEC, "power": POWER_SPEC, "step": step_table_spec()}
    errors, old_errors, hits = {}, {}, {}
    for name, aging in curves.items():
        for seed in SLOW_SEEDS:
            parts = grown(SLOW_ARRIVALS, aging, seed)
            sim, ctx, ages, rd, table = parts
            assert table is not None, (name, seed, rd["fit_note"])
            point = agefit.fit(table, beta=1.0)
            target = agebias.no_noise_fit(ctx, ages, rd, table, {"a": 1.0, "beta": 1.0, "aging": aging}, 1.0, t0=int(ages["bounds"][0]))
            assert point["fit_note"] == "" and target["fit_note"] == "", (name, seed, point["fit_note"], target["fit_note"])
            errors.setdefault(name, []).append(point["values"] - target["values"])
            hits.setdefault(name, []).append(rd["hits_bin"])
            if name == "exp":
                old_errors.setdefault(name, []).append(point["values"] - old_target(parts, point, aging))
            grown.cache_clear()  # twenty thousand arrivals: keep one network in memory at a time
    tested = {name: [b for b in range(12) if b != 5 and min(h[b] for h in hits[name]) >= MIN_BIN_HITS and
                     np.isfinite(np.array(errors[name])[:, b]).all()] for name in curves}
    k_tests = sum(len(bins_) for bins_ in tested.values())
    assert k_tests >= 20, tested
    crit = stats.t(len(SLOW_SEEDS) - 1).isf(FAMILY_LEVEL / (2 * k_tests))

    def standardised(table, name, b):
        e = np.array(table[name])[:, b]
        mean, se = float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e)))
        return mean, se, abs(mean) / se

    off = [f"{name} bin {b}: mean error {m:+.4f}, se {se:.4f}, |t| {t:.2f} > c {crit:.2f} (K = {k_tests})"
           for name in curves for b in tested[name] for m, se, t in [standardised(errors, name, b)] if t > crit]
    assert not off, "estimate minus target is not mean zero:\n" + "\n".join(off)
    old_off = [b for b in tested["exp"] if standardised(old_errors, "exp", b)[2] > crit]
    assert old_off, "the old bin average passes the same rule in every bin of the exponential, so the test cannot tell a biased target"
    print(f"K = {k_tests}, c = {crit:.3f}; largest |t| of the target "
          f"{max(standardised(errors, n, b)[2] for n in curves for b in tested[n]):.2f}; old target fails exp bins {old_off}")
