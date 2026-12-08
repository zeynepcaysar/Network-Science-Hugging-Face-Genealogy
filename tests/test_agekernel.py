"""Tests of the age-split kernel in rq2lib.agekernel: exposure and hits split by the parent's age since pool entry, the
Pi(k, age) table, the age-only multinomial null and the separability share (KERN-06, D-13).

Age is the time since the parent's own pool entry (rep["entry_sec"]): a delayed parent (undated, or created after its first
child) enters at its first child's second and its age counts from there. A hit at second t is placed by the second before it,
t - 1, exactly as the month of a hit is (rq2lib.exposure), so every hit sits in a (calendar month, age bin, degree) cell with
exposure. The oracle below walks every second of a window and never calls the code under test; its age edges are given in
seconds (seconds_per_day=1), so tiny hand nets cross every edge. What each group of tests proves:

- age_pieces splits the pieces of exposure.kernel_pieces and nothing else: seconds are conserved per (node, month, degree),
  every piece lies inside its bin, and the cells equal the unit-second oracle (hand nets, then a property test with ties,
  merge children and delayed parents);
- the hit boundary: t = entry + 30 days is in 0-30d, t = entry + 30 days + 1 second in 30-90d;
- strata_mask and bootstrap.net_context: a stratum is month x n_bins + age bin, and a row on one bin's strata counts that
  bin's hits only;
- age_table: a planted rank-1 table gives Pi(k) equal to f in every bin and an age profile equal to g;
- separability: share 1 on a rank-1 table, below 0.9 with a class x bin interaction;
- null_hits: every stratum keeps its hit total, the class shares follow the exposure shares, and a null draw of a table
  planted with beta = 1 fits to about 0.

Run from the repo root after activating the venv:  python -m pytest tests/test_agekernel.py
"""
import calendar

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from test_bootstrap import pa_net, context, START, END, DAY
from test_exposure import (BIG_BOUNDS, BIG_MONTHS, BIG_PAIRS, BIG_SECS, NO_TIME, big_net, exposure_cases, hit_at_window_start,
                           make_net)

EDGES_S = (2, 5, 8)  # age edges in seconds for the hand nets (seconds_per_day=1)


# ---------------------------------------------------------------- the oracle
def brute_age(secs, pairs, start, end, bounds, months, edges):
    """{(month, k, age bin): [hits, exposure_s]} from the definitions: one pass over every second of the window."""
    n = len(secs)
    kids = {p: [secs[c] for q, c in pairs if q == p] for p in range(n)}
    first = {p: min(kids[p], default=NO_TIME) for p in range(n)}
    entry = {p: first[p] if (first[p] != NO_TIME and secs[p] > first[p]) else secs[p] for p in range(n)}

    def month_index(u):
        return max(i for i in range(len(months)) if bounds[i] <= u)

    def age_bin(age):
        return sum(1 for e in edges if age >= e)

    cells = {}
    for u in range(start, end):
        mi = month_index(u)
        for p in range(n):
            if entry[p] <= u:
                k = sum(1 for t in kids[p] if t <= u)
                cells.setdefault((months[mi], k, age_bin(u - entry[p])), [0, 0])[1] += 1
    for p, c in pairs:
        t = secs[c]
        if t != NO_TIME and start <= t < end and t > entry[p]:
            k = sum(1 for s in kids[p] if s < t)
            cells.setdefault((months[month_index(t - 1)], k, age_bin(t - 1 - entry[p])), [0, 0])[0] += 1
    return cells


def age_cells(pieces):
    """{(calendar month label, k, age bin): [hits, exposure_s]} of an age pieces dict (summed over parents)."""
    cal = np.asarray(pieces["calendar_months"])
    out = {}
    for m, k, b, s in zip(pieces["calendar_month"], pieces["k"], pieces["age_bin"], pieces["seconds"]):
        out.setdefault((int(cal[m]), int(k), int(b)), [0, 0])[1] += int(s)
    for m, k, b in zip(pieces["hit_calendar_month"], pieces["hit_k"], pieces["hit_age_bin"]):
        out.setdefault((int(cal[m]), int(k), int(b)), [0, 0])[0] += 1
    return out


def age_for(net, start, end, bounds, months, edges_days=EDGES_S):
    """(rep, pieces) of a net on a window with the age edges given in seconds."""
    from rq2lib import agekernel, events
    rep = events.replay(net, start, end)
    return rep, agekernel.age_pieces(net, rep, np.array(bounds, np.int64), np.array(months, np.int32), edges_days=edges_days,
                                     seconds_per_day=1)


# ---------------------------------------------------------------- constants and strata
def test_constants():
    from rq2lib import agekernel
    assert agekernel.AGE_EDGES_DAYS == (30, 90, 180, 365)
    assert agekernel.AGE_BINS == ("0-30d", "30-90d", "90-180d", "180-365d", "365d+")


def test_strata_mask():
    from rq2lib import agekernel
    got = agekernel.strata_mask(3, 5, month_mask=[True, False, True], bins=[1, 3])
    want = np.zeros(15, bool)
    want[[0 * 5 + 1, 0 * 5 + 3, 2 * 5 + 1, 2 * 5 + 3]] = True
    assert got.dtype == bool and got.tolist() == want.tolist()
    assert agekernel.strata_mask(2, 5).tolist() == [True] * 10
    assert agekernel.strata_mask(2, 5, bins=[4]).tolist() == [False] * 4 + [True] + [False] * 4 + [True]
    with pytest.raises(ValueError):
        agekernel.strata_mask(3, 5, month_mask=[True, False])
    with pytest.raises(ValueError):
        agekernel.strata_mask(3, 5, bins=[5])


# ---------------------------------------------------------------- the split
def test_age_split_conserves_exposure():
    """Seconds summed over the age bins equal kernel_pieces' seconds per (node, month, degree); every piece lies in its bin."""
    from rq2lib import events, exposure
    net = big_net()
    rep = events.replay(net, 2, 18)
    bounds, months = np.array(BIG_BOUNDS, np.int64), np.array(BIG_MONTHS, np.int32)
    plain = exposure.kernel_pieces(net, rep, bounds, months)
    _, ages = age_for(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    key = ["node", "month", "k"]
    before = pd.DataFrame({"node": plain["node"], "month": plain["month"], "k": plain["k"], "s": plain["seconds"]}).groupby(key).s.sum()
    after = pd.DataFrame({"node": ages["node"], "month": ages["calendar_month"], "k": ages["k"], "s": ages["seconds"]}).groupby(key).s.sum()
    pd.testing.assert_series_equal(before, after)
    assert len(ages["seconds"]) > len(plain["seconds"])  # the edges 2, 5 and 8 really split pieces
    assert set(np.unique(ages["age_bin"]).tolist()) >= {0, 1, 2, 3}
    edges = np.array([-(1 << 60), *EDGES_S, 1 << 60])
    entry = rep["entry_sec"][ages["node"]]
    assert (ages["lo"] - entry >= edges[ages["age_bin"]]).all()
    assert (ages["lo"] + ages["seconds"] - entry <= edges[ages["age_bin"] + 1]).all()
    assert (ages["seconds"] > 0).all()
    assert len(ages["months"]) == 3 * 4 and ages["n_bins"] == 4
    assert (ages["month"] == ages["calendar_month"] * 4 + ages["age_bin"]).all()
    assert (ages["hit_month"] == ages["hit_calendar_month"] * 4 + ages["hit_age_bin"]).all()
    assert len(np.unique(ages["months"])) == len(ages["months"])  # one label per stratum


def test_age_cells_match_unit_second_brute_force():
    secs = [BIG_SECS[i] for i in range(len(BIG_SECS))]
    _, ages = age_for(big_net(), 2, 18, BIG_BOUNDS, BIG_MONTHS)
    want = brute_age(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS, EDGES_S)
    assert age_cells(ages) == want
    assert sum(h for h, _ in want.values()) > 0 and len({b for _, _, b in want}) >= 3  # real hits in several bins


@settings(deadline=None, derandomize=True, max_examples=200)
@given(exposure_cases())
def test_property_age_cells(case):
    """Ties, merge children and delayed parents: the age cells equal the oracle, and every hit has exposure."""
    from rq2lib import exposure
    secs, pairs, start, end, cuts, _ = case
    net = make_net(secs, pairs)
    bounds = [start] + cuts + [end]
    months = list(range(300, 300 + len(bounds) - 1))
    if hit_at_window_start(secs, pairs, start, [True] * len(secs)):
        return
    _, ages = age_for(net, start, end, bounds, months)
    got = age_cells(ages)
    assert got == brute_age(secs, pairs, start, end, bounds, months, EDGES_S)
    assert all(e > 0 for h, e in got.values() if h > 0)
    exposure.aggregate_pieces(ages)  # raises when a hit sits in a stratum cell without exposure


def test_hit_age_bins():
    """t - 1 decides the bin: a child at entry + 30 days is in 0-30d, one second later in 30-90d; every hit cell has exposure."""
    from rq2lib import agekernel, events, exposure
    created = calendar.timegm((2026, 1, 5, 0, 0, 0))
    t1 = created + 30 * DAY
    net = make_net([created, t1, t1 + 1], [(0, 1), (0, 2)])
    start, end = calendar.timegm((2026, 1, 1, 0, 0, 0)), calendar.timegm((2026, 4, 1, 0, 0, 0))
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    ages = agekernel.age_pieces(net, rep, bounds, months)
    assert ages["hit_edge"].tolist() == [0, 1] and ages["hit_k"].tolist() == [0, 1]
    assert ages["hit_age_bin"].tolist() == [0, 1]
    assert ages["hit_calendar_month"].tolist() == [1, 1]  # February: the second before 2026-02-04
    cells, _, _, hit_cell = exposure.aggregate_pieces(ages)
    assert (cells["exposure_s"].to_numpy()[hit_cell] > 0).all()
    assert int(cells["exposure_s"].sum()) == int(ages["seconds"].sum())


def test_delayed_parent_ages_from_entry():
    """An undated parent enters at its first child's second: its age bins count from there, and its hits are flagged by the net."""
    from rq2lib import agekernel, events, exposure
    first = calendar.timegm((2026, 1, 10, 0, 0, 0))
    later = first + 45 * DAY
    net = make_net([NO_TIME, first, later], [(0, 1), (0, 2)])
    start, end = calendar.timegm((2026, 1, 1, 0, 0, 0)), calendar.timegm((2026, 4, 1, 0, 0, 0))
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    assert bool(rep["delayed"][0]) and int(rep["entry_sec"][0]) == first
    ages = agekernel.age_pieces(net, rep, bounds, months)
    assert ages["hit_age_bin"].tolist() == [1]  # the hit at first + 45 days: age 45 days - 1 s
    assert int(ages["seconds"][ages["node"] == 0].sum()) == end - first
    assert int(ages["lo"][ages["node"] == 0].min()) == first


# ---------------------------------------------------------------- strata and the bootstrap context
def test_strata_and_context():
    """net_context accepts the age pieces; row_data on one bin's strata counts that bin's hits, and the bins add up."""
    from rq2lib import agekernel, bootstrap, events, exposure
    net = pa_net(3, n_children=600)
    rep = events.replay(net, START, END)
    months, bounds = exposure.month_bounds(START, END)
    ages = agekernel.age_pieces(net, rep, bounds, months)
    n_bins = len(agekernel.AGE_BINS)
    assert ages["n_bins"] == n_bins and len(ages["months"]) == len(months) * n_bins
    ctx = bootstrap.net_context(net, rep, bounds, months, "v", "k", pieces=ages)
    plain = bootstrap.row_data(context(net)[3])
    total = 0
    for b in range(n_bins):
        rd = bootstrap.row_data(ctx, month_mask=agekernel.strata_mask(len(months), n_bins, bins=[b]))
        assert int(rd["cells"]["hits"].sum()) == int((ages["hit_age_bin"] == b).sum())
        assert set((rd["cells"]["month"].to_numpy() % n_bins).tolist()) <= {b}
        total += int(rd["cells"]["hits"].sum())
    assert total == int(plain["cells"]["hits"].sum())
    assert int(bootstrap.row_data(ctx)["cells"]["exposure_s"].sum()) == int(plain["cells"]["exposure_s"].sum())
    by_month = bootstrap.row_data(ctx, month_mask=agekernel.strata_mask(len(months), n_bins, month_mask=[True, False, False]))
    assert set((by_month["cells"]["month"].to_numpy() // n_bins).tolist()) <= {int(months[0])}


# ---------------------------------------------------------------- Pi(k, age) and separability
def planted(f, g, c, expo, extra=None):
    """Expected hits c_m f_c g_b h_cb E (real valued) on a dense (month, class, bin) table."""
    h = c[:, None, None] * f[None, :, None] * g[None, None, :] * expo
    return h if extra is None else h * extra[None, :, :]


def dense_inputs(seed=7, n_months=4, n_classes=6, n_bins=5):
    rng = np.random.default_rng(seed)
    expo = rng.uniform(1e5, 5e5, size=(n_months, n_classes, n_bins)) * np.array([1.0, 0.8, 0.5, 0.3, 0.15, 0.05])[None, :, None]
    c = rng.uniform(0.5, 2.0, size=n_months) * 1e-5
    f = (np.arange(n_classes) + 1.0) ** 1.3
    g = np.array([1.0, 0.6, 0.4, 0.3, 0.2])[:n_bins]
    return expo, c, f, g


def test_age_table_planted():
    """pi_given_age is f_c / f_1 in every bin and age_profile is g_b / g_0, within 1e-8, on a planted (month, class, bin) table."""
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    hits = planted(f, g, c, expo)
    got = agekernel.age_table(hits, expo, *hits.shape)
    assert set(got) >= {"pi_given_age", "age_profile", "a", "month_factor", "converged"} and got["converged"]
    assert got["pi_given_age"].shape == (6, 5) and got["age_profile"].shape == (6, 5)
    for b in range(5):
        np.testing.assert_allclose(got["pi_given_age"][:, b], f / f[1], rtol=1e-8)
    for cls in range(6):
        np.testing.assert_allclose(got["age_profile"][cls, :], g / g[0], rtol=1e-8)
    assert (got["pi_given_age"][1, :] == 1).all() and (got["age_profile"][:, 0] == 1).all()


def test_age_table_undefined_cells_are_nan():
    """A class without exposure in a bin has no value there; a bin without a hit at k = 1 has no Pi(k | bin)."""
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    expo[:, 5, 4] = 0.0
    hits = planted(f, g, c, expo)
    hits[:, 1, 3] = 0.0  # no hit at k = 1 in bin 3
    got = agekernel.age_table(hits, expo, *hits.shape)
    assert np.isnan(got["pi_given_age"][5, 4]) and np.isnan(got["pi_given_age"][:, 3]).all()
    assert np.isfinite(got["pi_given_age"][:, 0]).all()


def test_separability():
    """Share 1 on an exactly separable table (D_rank1 = 0 = D_sat), below 1 with a planted class x bin interaction (WR-03).

    The deviances are ordered null >= degree >= rank-1 >= saturated, and the share is 1 - (D_rank1 - D_sat) / (D_degree - D_sat).
    """
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    hits = planted(f, g, c, expo)
    sep = agekernel.separability(hits, expo, *hits.shape)
    assert sep["share"] == pytest.approx(1.0, abs=1e-8) and sep["d_null"] > sep["d_degree"] > 0
    assert sep["d_rank1"] == pytest.approx(0.0, abs=1e-6 * sep["d_null"]) and sep["d_sat"] == pytest.approx(0.0, abs=1e-6 * sep["d_null"])
    interaction = np.exp(1.2 * np.where((np.arange(6)[:, None] + np.arange(5)[None, :]) % 2 == 0, 1.0, -1.0))
    hits = planted(f, g, c, expo, extra=interaction)
    sep = agekernel.separability(hits, expo, *hits.shape)
    assert sep["d_null"] >= sep["d_degree"] >= sep["d_rank1"] > sep["d_sat"] >= -1e-9
    assert sep["d_sat"] == pytest.approx(0.0, abs=1e-6 * sep["d_null"])
    assert 0 < sep["share"] < 0.9
    assert sep["share"] == pytest.approx(1 - (sep["d_rank1"] - sep["d_sat"]) / (sep["d_degree"] - sep["d_sat"]))
    assert agekernel.separability(hits, expo, *hits.shape, tol=1e-9)["share"] == pytest.approx(sep["share"], abs=1e-6)  # the tolerance is a parameter, not a second definition


def test_separability_share_does_not_hide_the_interaction_behind_the_degree_effect():
    """A strong degree effect with a small interaction keeps the old share near 1 and the new one clearly below it (WR-03)."""
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    wiggle = np.exp(0.15 * np.where((np.arange(6)[:, None] + np.arange(5)[None, :]) % 2 == 0, 1.0, -1.0))
    hits = planted(f ** 2.5, g, c, expo, extra=wiggle)
    sep = agekernel.separability(hits, expo, *hits.shape)
    old_share = (sep["d_null"] - sep["d_rank1"]) / (sep["d_null"] - sep["d_sat"])
    assert old_share > 0.99 > sep["share"] + 0.01  # the degree main effect fills the old denominator


def test_separability_degenerate_is_nan():
    """A table with no structure at all (the month-factor model fits it) has no share to report."""
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    hits = c[:, None, None] * expo
    assert np.isnan(agekernel.separability(hits, expo, *hits.shape)["share"])


def test_interaction_df_counts_the_support():
    """df = cells - (classes + bins - connected pieces) on the (class, bin) support; a full 6 x 5 table has 5 x 4 = 20."""
    from rq2lib import agekernel
    expo, _, _, _ = dense_inputs()
    assert agekernel.interaction_df(expo, *expo.shape)[0] == 20
    cut = expo.copy()
    cut[:, 5, :4] = 0  # the top class has exposure in the last bin only: still one connected piece
    assert agekernel.interaction_df(cut, *cut.shape)[0] == 20 - 4
    split = np.zeros_like(expo)  # two disconnected blocks: classes 0-2 x bins 0-1 and classes 3-5 x bins 2-4
    split[:, :3, :2] = expo[:, :3, :2]
    split[:, 3:, 2:] = expo[:, 3:, 2:]
    df, df_sat = agekernel.interaction_df(split, *split.shape)
    assert df == (6 + 9) - ((6 + 5) - 2) and df_sat == 4 * (6 + 9) - (4 + 15 - 1)


def test_scaled_interaction_uses_the_design_effect_then_the_dispersion():
    """The statistic is (D_rank1 - D_sat) / deff on df degrees of freedom; a missing deff falls back to D_sat / df_sat; both missing is NaN."""
    from scipy import stats
    from rq2lib import agekernel
    got = agekernel.scaled_interaction(130.0, 30.0, 20, 4.0, 50)
    assert got["scale_source"] == "design effect" and got["stat"] == pytest.approx(25.0)
    assert got["p"] == pytest.approx(stats.chi2.sf(25.0, 20))
    for bad in (float("nan"), 0.0, -1.0):
        got = agekernel.scaled_interaction(130.0, 30.0, 20, bad, 50)
        assert got["scale_source"] == "dispersion" and got["scale"] == pytest.approx(30.0 / 50) and got["stat"] == pytest.approx(100.0 / 0.6)
    got = agekernel.scaled_interaction(130.0, 30.0, 20, float("nan"), 0)
    assert got["scale_source"] == "none" and np.isnan(got["stat"]) and np.isnan(got["p"])


def test_scaled_test_accepts_a_separable_table_and_rejects_a_planted_interaction():
    """On Poisson counts drawn around a separable mean the scaled test is not rejected; around a planted interaction it is (WR-03)."""
    from rq2lib import agekernel
    expo, c, f, g = dense_inputs()
    rng = np.random.default_rng(11)
    df, df_sat = agekernel.interaction_df(expo, *expo.shape)
    scale = 2e3  # more hits per cell, so the deviance is close to its chi-square limit
    separable = rng.poisson(planted(f, g, c * scale, expo)).astype(float)
    sep = agekernel.separability(separable, expo, *expo.shape)
    test = agekernel.scaled_interaction(sep["d_rank1"], sep["d_sat"], df, 1.0, df_sat)
    assert test["p"] > 0.01 and sep["share"] > 0.97
    interaction = np.exp(0.8 * np.where((np.arange(6)[:, None] + np.arange(5)[None, :]) % 2 == 0, 1.0, -1.0))
    planted_hits = rng.poisson(planted(f, g, c * scale, expo, extra=interaction)).astype(float)
    sep = agekernel.separability(planted_hits, expo, *expo.shape)
    test = agekernel.scaled_interaction(sep["d_rank1"], sep["d_sat"], df, 1.0, df_sat)
    assert test["p"] < 1e-6 and sep["share"] < 0.9


# ---------------------------------------------------------------- the age-only null
def null_rd(seed=11, n_strata=12, kmax=40, total=200000):
    """A fake row_data with only the cells: hits planted at beta = 1 in every stratum, exposure falling with the degree."""
    rng = np.random.default_rng(seed)
    stratum = np.repeat(np.arange(n_strata, dtype=np.int64) + 700, kmax + 1)
    k = np.tile(np.arange(kmax + 1, dtype=np.int64), n_strata)
    expo = (rng.uniform(5e5, 2e6, size=len(k)) * 0.85 ** k).astype(np.int64) + 1
    mean = (k + 1.0) * expo
    for s in range(n_strata):
        sel = stratum == 700 + s
        mean[sel] *= total * rng.uniform(0.5, 1.5) / mean[sel].sum()
    hits = np.rint(mean).astype(np.int64)
    return {"cells": pd.DataFrame({"month": stratum, "k": k, "hits": hits, "exposure_s": expo})}


def test_null_conserves_and_flattens():
    """Every stratum keeps its hit total; the class shares follow the exposure shares; a draw of a beta = 1 table fits to about 0."""
    from rq2lib import agekernel, bins, kernel
    rd = null_rd()
    cells = rd["cells"]
    cls_of_k, classes = bins.degree_classes(int(cells["k"].max()))
    rng = np.random.default_rng(5)
    stratum_total = cells.groupby("month").hits.sum()
    class_of_cell = cls_of_k[cells["k"].to_numpy()]
    draws = np.array([agekernel.null_hits(rd, rng) for _ in range(200)])
    assert draws.shape == (200, len(cells)) and np.issubdtype(draws.dtype, np.integer) and (draws >= 0).all()
    for d in draws[:5]:
        pd.testing.assert_series_equal(pd.Series(d, index=cells["month"]).groupby(level=0).sum().rename("hits").rename_axis("month"),
                                       stratum_total)
    share = cells["exposure_s"] / cells.groupby("month").exposure_s.transform("sum")
    per = pd.DataFrame({"month": cells["month"], "cls": class_of_cell, "p": share, "total": cells["month"].map(stratum_total)})
    per = per.groupby(["month", "cls"]).agg(p=("p", "sum"), total=("total", "first")).reset_index()  # multinomial over (stratum, class)
    want = np.bincount(per["cls"], weights=(per["p"] * per["total"]).to_numpy(), minlength=len(classes))
    var = np.bincount(per["cls"], weights=(per["total"] * per["p"] * (1 - per["p"])).to_numpy(), minlength=len(classes))
    got = np.array([np.bincount(class_of_cell, weights=d, minlength=len(classes)) for d in draws]).mean(axis=0)
    se = np.sqrt(var / 200)
    assert (np.abs(got - want) <= 3 * np.maximum(se, 1e-9)).all()
    real = kernel.fit_prepared(kernel.prepare(cells, cls_of_k))
    assert real["beta"] == pytest.approx(1.0, abs=0.05)  # the planted table has beta = 1, the null draw below does not
    null_cells = cells.assign(hits=draws[0])
    null_fit = kernel.fit_prepared(kernel.prepare(null_cells, cls_of_k))
    assert abs(null_fit["beta"]) < 0.15


def test_null_is_a_labelled_stream():
    """The same generator state gives the same draw; the next draw differs."""
    from rq2lib import agekernel
    rd = null_rd(n_strata=3, kmax=10)
    a = agekernel.null_hits(rd, np.random.default_rng(1))
    b = agekernel.null_hits(rd, np.random.default_rng(1))
    c = agekernel.null_hits(rd, np.random.default_rng(2))
    assert (a == b).all() and not (a == c).all()


def test_null_stratum_without_hits_or_exposure():
    """A stratum without hits stays empty and the hits never land in a cell without exposure."""
    from rq2lib import agekernel
    rd = null_rd(n_strata=3, kmax=10)
    cells = rd["cells"].copy()
    cells.loc[cells["month"] == 701, "hits"] = 0
    cells.loc[(cells["month"] == 700) & (cells["k"] == 3), "exposure_s"] = 0
    cells.loc[(cells["month"] == 700) & (cells["k"] == 3), "hits"] = 0
    out = agekernel.null_hits({"cells": cells}, np.random.default_rng(4))
    assert out[(cells["month"] == 701).to_numpy()].sum() == 0
    assert out[((cells["month"] == 700) & (cells["k"] == 3)).to_numpy()].sum() == 0
    assert out[(cells["month"] == 700).to_numpy()].sum() == cells.loc[cells["month"] == 700, "hits"].sum()
