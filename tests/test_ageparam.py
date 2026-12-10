"""Tests for the exact-integral aging profiles rq2_growth/rq2lib/ageparam.py (AGE-01, DELIV-04; D-02), plan 07-04.

What each group proves:

- integrals: piece_integrals of the three shapes of load.simulate (exponential, power law, lognormal; plus the planted step table)
  equal scipy.integrate.quad piece by piece, add up over a split of a piece, and keep their accuracy at nu = 1 and nu = 1 + 1e-9.
- profile: on a noise-free table (the expected hits of a planted tau or nu, real numbers) the profile maximum is the planted value
  and the offset a and the exponent beta come back with it; splitting every piece at other age edges does not move it (the fit sees
  exact integrals, not bins); a bootstrap replicate with all weights one equals the point.
- bin average: the curve the step estimator can see is the weighted average of the planted curve over a bin, not the curve at the
  bin midpoint, and agefit.fit on a noise-free table returns exactly that average bin by bin.

Run from the repo root after activating the venv:  python -m pytest tests/test_ageparam.py
"""
import numpy as np
import pytest
from scipy import integrate

import load
from rq2lib import agefit, ageparam, bins

DAY = 86400.0
A_TRUE, BETA_TRUE = 0.6, 1.1


# ---------------------------------------------------------------- helpers
def curve(kind, params, dt):
    """The aging function of load.simulate (the presets), by load's own function, for the quadrature oracle."""
    return float(load._aging_weights((kind, *params), np.array([dt]))[0])


def hand_pieces(seed, n_nodes=120, n_months=8, edges=agefit.AGE_EDGES_DAYS_FINE):
    """Pieces of a toy pool as arrays: (node, calendar month, k, lo days, hi days) cut at the age edges, then their age bin.

    Nodes enter between 300 days before the window and 120 days into it, a month is 30 days, the degree of a node grows with time
    and is drawn independently of its age, so degree and age are not confounded and the planted tau can be seen.
    """
    rng = np.random.default_rng(seed)
    entry = rng.uniform(-300, 120, n_nodes)
    base = np.minimum(rng.pareto(1.2, n_nodes) * 3, 60).astype(int)
    rows = []
    for node in range(n_nodes):
        for m in range(n_months):
            start, stop = max(30 * m, entry[node]), 30 * (m + 1)
            if start >= stop:
                continue
            k = int(base[node] + rng.integers(0, 3) + m // 3)
            lo, hi = start - entry[node], stop - entry[node]
            cuts = [e for e in edges if lo < e < hi]
            for a, b in zip([lo] + cuts, cuts + [hi]):
                rows.append((node, m, k, a, b))
    node, month, k, lo, hi = (np.array(col) for col in zip(*rows))
    return node.astype(np.int64), month.astype(np.int64), k.astype(np.int64), lo, hi


def noise_free(kind, params, seed=1, edges=agefit.AGE_EDGES_DAYS_FINE, a=A_TRUE, beta=BETA_TRUE):
    """A pp (ageparam.build_pieces) whose hits are the expected hits of a planted aging curve: one fractional hit record per piece."""
    node, month, k, lo, hi = hand_pieces(seed, edges=edges)
    rng = np.random.default_rng(seed + 100)
    factor = rng.uniform(0.5, 2.0, int(month.max()) + 1)  # a free factor per calendar month
    age_bin = np.searchsorted(np.asarray(edges, float), lo, side="right")
    expected = factor[month] * (k + a) ** beta * ageparam.piece_integrals(kind, params, lo, hi) * 0.2
    piece = {"node": node, "calendar_month": month, "k": k, "lo_days": lo, "hi_days": hi, "age_bin": age_bin,
             "seconds": (hi - lo) * DAY}
    hit = {"parent": node, "uploader": node, "calendar_month": month, "k": k, "age_bin": age_bin, "weight": expected}
    return ageparam.build_pieces(piece, hit, n_bins=len(edges) + 1), (piece, hit)


# ---------------------------------------------------------------- integrals
def random_pieces(rng, n=200):
    lo = rng.uniform(0, 800, n)
    return lo, lo + rng.uniform(1e-3, 30, n)


@pytest.mark.parametrize("kind,params,rtol", [("exp", (45.0,), 1e-6), ("exp", (3.0,), 1e-6), ("power", (0.4,), 1e-6),
                                              ("power", (1.0,), 1e-6), ("power", (1.0 + 1e-9,), 1e-6), ("power", (2.3,), 1e-6),
                                              ("lognormal", (3.0, 1.2), 1e-4), ("lognormal", (0.5, 0.6), 1e-4)])
def test_integrals_match_quadrature(kind, params, rtol):
    """piece_integrals equals scipy quad on 200 random pieces (relative 1e-6; the lognormal 1e-4), also at nu = 1 and 1 + 1e-9."""
    lo, hi = random_pieces(np.random.default_rng(7))
    mine = ageparam.piece_integrals(kind, params, lo, hi)
    oracle = np.array([integrate.quad(lambda dt: curve(kind, params, dt), a, b, epsabs=0, epsrel=1e-12, limit=200)[0]
                       for a, b in zip(lo, hi)])
    np.testing.assert_allclose(mine, oracle, rtol=rtol, atol=0)


@pytest.mark.parametrize("kind,params", [("exp", (60.0,)), ("power", (1.0,)), ("power", (0.7,)), ("lognormal", (3.0, 1.0))])
def test_integrals_additive(kind, params):
    """The integral over a piece equals the sum over its two halves, for a split at a random inner point."""
    rng = np.random.default_rng(8)
    lo, hi = random_pieces(rng, 100)
    mid = lo + (hi - lo) * rng.uniform(0.05, 0.95, len(lo))
    whole = ageparam.piece_integrals(kind, params, lo, hi)
    halves = ageparam.piece_integrals(kind, params, lo, mid) + ageparam.piece_integrals(kind, params, mid, hi)
    np.testing.assert_allclose(whole, halves, rtol=1e-11, atol=0)


def test_integral_of_a_step_table():
    """The planted step table integrates exactly: value times the overlap of the piece with every step, the last step open."""
    edges, values = (0.0, 1.0, 3.0, 7.0), (4.0, 2.0, 1.0, 0.5)
    out = ageparam.piece_integrals("piecewise", (edges, values), np.array([0.0, 0.5, 2.0, 6.0, 9.0]), np.array([1.0, 2.0, 8.0, 7.5, 12.0]))
    by_hand = [4.0 * 1.0, 4.0 * 0.5 + 2.0 * 1.0, 2.0 * 1.0 + 1.0 * 4.0 + 0.5 * 1.0, 1.0 * 1.0 + 0.5 * 0.5, 0.5 * 3.0]
    np.testing.assert_allclose(out, by_hand, rtol=1e-12)


def test_unknown_kind_refused():
    with pytest.raises(ValueError, match="kind"):
        ageparam.piece_integrals("gauss", (1.0,), np.array([0.0]), np.array([1.0]))


# ---------------------------------------------------------------- profiles
@pytest.mark.parametrize("kind,params,beta", [("exp", (90.0,), 1.1), ("power", (1.3,), 1.1), ("exp", (25.0,), 0.8)])
def test_profile_finds_planted_value(kind, params, beta):
    """On a noise-free table the profile maximum is the planted tau or nu to 1e-3 relative, with a and beta back as well."""
    pp, _ = noise_free(kind, params, beta=beta)
    out = ageparam.profile_prepared(pp, kind)
    assert out["converged"] and not out["at_bound"]
    assert out["params"][0] == pytest.approx(params[0], rel=1e-3)
    assert out["a"] == pytest.approx(A_TRUE, rel=2e-2)
    assert out["beta"] == pytest.approx(beta, rel=1e-3)


def test_profile_finds_planted_lognormal():
    """The two-parameter shape is found too (noise-free): mu and sigma to 1e-2 relative."""
    pp, _ = noise_free("lognormal", (3.0, 1.5))
    out = ageparam.profile_prepared(pp, "lognormal")
    assert out["params"][0] == pytest.approx(3.0, rel=1e-2) and out["params"][1] == pytest.approx(1.5, rel=1e-2)


def test_profile_with_beta_fixed():
    """beta given: only a and the aging parameter are fitted; the noise-free table with beta = 1 gives tau back."""
    pp, _ = noise_free("exp", (90.0,), beta=1.0)
    out = ageparam.profile_prepared(pp, "exp", beta=1.0)
    assert out["beta"] == 1.0 and out["params"][0] == pytest.approx(90.0, rel=1e-3)
    assert out["a"] == pytest.approx(A_TRUE, rel=1e-2)


def test_profile_is_edge_free():
    """Splitting every piece at other age edges gives the same tau to 1e-6 relative: the fit uses exact integrals, not bins."""
    one, _ = noise_free("exp", (90.0,), edges=agefit.AGE_EDGES_DAYS_FINE)
    other, _ = noise_free("exp", (90.0,), edges=(2, 5, 20, 100, 400))
    first, second = ageparam.profile_prepared(one, "exp"), ageparam.profile_prepared(other, "exp")
    assert first["params"][0] == pytest.approx(second["params"][0], rel=1e-6)
    assert first["loglik"] == pytest.approx(second["loglik"], rel=1e-9)


def test_replicate_with_unit_weights_equals_the_point():
    """A replicate whose node and uploader weights are all one is the point fit (within the search tolerance)."""
    pp, _ = noise_free("exp", (90.0,))
    point = ageparam.profile_prepared(pp, "exp")
    ones = np.ones(int(pp["n_nodes"]))
    rep = ageparam.replicate_profile(pp, "exp", point, ones, ones)
    assert rep["params"][0] == pytest.approx(point["params"][0], rel=1e-3)


def test_profile_reports_a_deviance_against_the_step_model():
    """The point profile carries the log-likelihood and a finite deviance against the step model on the same fine table."""
    pp, _ = noise_free("exp", (90.0,))
    out = ageparam.profile_prepared(pp, "exp", with_deviance=True)
    assert np.isfinite(out["loglik"]) and np.isfinite(out["deviance_step"])


def test_param_table_has_the_integral_as_exposure():
    """param_table: one row per (calendar month, k) cell, hits as counted, exposure = the sum of the piece integrals of the cell."""
    pp, (piece, hit) = noise_free("exp", (90.0,))
    cells = ageparam.table_at(pp, "exp", (90.0,))
    assert list(cells.columns) == ["month", "k", "hits", "exposure_s"]
    integral = ageparam.piece_integrals("exp", (90.0,), piece["lo_days"], piece["hi_days"])
    assert cells["exposure_s"].sum() == pytest.approx(integral.sum(), rel=1e-12)
    assert cells["hits"].sum() == pytest.approx(hit["weight"].sum(), rel=1e-12)
    assert len(cells) == len(set(zip(piece["calendar_month"].tolist(), piece["k"].tolist())))


def test_estimator_is_named():
    assert ageparam.ESTIMATOR == "ageparam-1" and ageparam.KINDS == ("exp", "power", "lognormal")


# ---------------------------------------------------------------- bin averages
def test_bin_average_is_weighted():
    """The bin average of a hand table is the weighted mean of the piece means, relative to the reference bin, not the midpoint value."""
    tau = 2.0
    # three bins (0-1, 1-3, 3-9 days; unequal widths, so an exponential average differs from its midpoint value); bin 0 holds two pieces of weight 3 and 1, the others one piece each
    lo = np.array([0.0, 0.5, 1.0, 3.0])
    hi = np.array([0.5, 1.0, 3.0, 9.0])
    ages = {"node": np.zeros(4, np.int64), "lo": lo * DAY, "seconds": (hi - lo) * DAY, "age_bin": np.array([0, 0, 1, 2]), "n_bins": 3}
    weights = np.array([3.0, 1.0, 2.0, 5.0]) * (hi - lo) * DAY
    out = ageparam.bin_average("exp", (tau,), ages, weights, entry_sec=np.zeros(1, np.int64), ref_bin=1)
    mean = lambda a, b: tau * (np.exp(-a / tau) - np.exp(-b / tau)) / (b - a)
    avg0 = (3 * 0.5 * mean(0, 0.5) + 1 * 0.5 * mean(0.5, 1)) / (3 * 0.5 + 1 * 0.5)
    avg1, avg2 = mean(1, 3), mean(3, 9)
    np.testing.assert_allclose(out, [avg0 / avg1, 1.0, avg2 / avg1], rtol=1e-12)
    midpoint = np.exp(-np.array([0.5, 2.0, 6.0]) / tau)
    assert abs(out[0] - midpoint[0] / midpoint[1]) > 1e-3 * out[0]  # the average is not the curve at the midpoint
    assert abs(out[2] - midpoint[2] / midpoint[1]) > 1e-3 * out[2]


@pytest.mark.parametrize("kind,params", [("exp", (30.0,)), ("power", (1.0,))])
def test_step_fit_gives_the_bin_average(kind, params):
    """On a noise-free table with the same ages and degrees in every month, agefit.fit returns the planted bin average in every bin (1e-3)."""
    edges = (1.0, 3.0, 7.0)
    n_bins, n_months, k_max = 4, 4, 30
    spans = [(0.0, 0.4), (0.4, 1.0), (1.0, 2.2), (2.2, 3.0), (3.0, 5.0), (5.0, 7.0), (7.0, 20.0), (20.0, 60.0)]  # two pieces in each bin
    rng = np.random.default_rng(5)
    factor = rng.uniform(0.5, 2.0, n_months)
    label, k, hits, expo, node, month, lo, hi, age_bin = [], [], [], [], [], [], [], [], []
    for m in range(n_months):
        for lo_i, hi_i in spans:
            b = int(np.searchsorted(edges, lo_i, side="right"))
            for deg in range(k_max + 1):
                label.append((10 + m) * n_bins + b)
                k.append(deg)
                hits.append(factor[m] * (deg + A_TRUE) ** BETA_TRUE * float(ageparam.piece_integrals(kind, params, np.array([lo_i]), np.array([hi_i]))[0]))
                expo.append((hi_i - lo_i) * DAY)
                node.append(0)
                month.append(10 + m)
                lo.append(lo_i)
                hi.append(hi_i)
                age_bin.append(b)
    # cells of one (month, bin, k) hold two pieces: sum them into one cell each, as the estimator's table does
    frame = {}
    for row in zip(label, k, hits, expo):
        key = (row[0], row[1])
        frame[key] = frame.get(key, (0.0, 0.0))
        frame[key] = (frame[key][0] + row[2], frame[key][1] + row[3])
    keys = sorted(frame)
    cls_of_k, _ = bins.degree_classes(k_max)
    p = agefit.prepare_arrays([x[0] for x in keys], [x[1] for x in keys], [frame[x][0] for x in keys], [frame[x][1] for x in keys],
                              cls_of_k, n_bins)
    point = agefit.fit(p, ref_bin=1)
    assert point["fit_note"] == "" and point["converged"]
    ages = {"node": np.zeros(len(lo), np.int64), "lo": np.array(lo) * DAY, "seconds": (np.array(hi) - np.array(lo)) * DAY,
            "age_bin": np.array(age_bin), "n_bins": n_bins, "k": np.array(k), "calendar_month": np.array(month) - 10}
    weights = ageparam.piece_weights(ages["k"], ages["seconds"], ages["calendar_month"], factor, A_TRUE, BETA_TRUE)
    average = ageparam.bin_average(kind, params, ages, weights, entry_sec=np.zeros(1, np.int64), ref_bin=1)
    np.testing.assert_allclose(point["values"], average, rtol=1e-3)
