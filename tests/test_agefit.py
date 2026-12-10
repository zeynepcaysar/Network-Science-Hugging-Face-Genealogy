"""Tests for the joint aging estimator rq2_growth/rq2lib/agefit.py (AGE-01; D-01, D-02, D-03), plan 07-01.

Hand tables: the log-likelihood differences against a nested-loop Poisson oracle written here (agefit's likelihood is not
imported into the oracle), the analytic gradient against central differences, the known answer on a noise-free table (a, beta and
every bin factor come back), the reference bin as a pure rescaling, and the empty-bin rules (no exposure NaN, exposure without a
hit 0, no hit in the reference bin a note and no estimate). On the generated four-family dataset of tests/kernel_fixture.py: the
dated-parent mask removes the delayed parents' hits and exposure and nothing else, and the replicates use the shared weights
bootstrap.draw_weights(ctx, r), are deterministic, and equal the point when every weight is one.

Run from the repo root after activating the venv:  python -m pytest tests/test_agefit.py
"""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture
import load
from rq2lib import agefit, bins, bootstrap, events, exposure, params

N_BINS = 4
CLS_OF_K, _ = bins.degree_classes(40)


def table(rng, planted=None, noise=False, n_months=4, k_max=30, skip_bins=()):
    """(label, k, hits, expo, planted) of a hand table: every (calendar month, bin, k) cell with its exposure and expected hits.

    planted = (a, beta, g, c_m) gives hits = c_m g_b (k + a)^beta expo (real numbers: a noise-free table); noise draws Poisson
    counts around them. Bins in skip_bins have no cell at all.
    """
    a, beta, g, c = planted if planted is not None else (0.7, 1.3, np.array([3.0, 1.0, 0.5, 0.2]), rng.uniform(0.5, 2.0, n_months))
    label, k, hits, expo = [], [], [], []
    for m in range(n_months):
        for b in range(N_BINS):
            if b in skip_bins:
                continue
            for deg in range(0, k_max + 1):
                e = float(rng.integers(50, 400)) if deg < 12 else float(rng.integers(5, 40))
                label.append((100 + m) * N_BINS + b)
                k.append(deg)
                expo.append(e)
                hits.append(c[m] * g[b] * (deg + a) ** beta * e * 1e-3)
    hits = np.array(hits)
    if noise:
        hits = rng.poisson(hits).astype(float)
    return np.array(label), np.array(k), hits, np.array(expo), (a, beta, g, c)


def prepared(label, k, hits, expo):
    return agefit.prepare_arrays(label, k, hits, expo, CLS_OF_K, N_BINS)


def oracle(label, k, hits, expo, a, beta, g):
    """Poisson log-likelihood (without log h!) of the (month, class, bin) table with the month factors at their maximum, by loops."""
    ll = 0.0
    for m in sorted({int(x) // N_BINS for x in label}):
        in_m = [i for i in range(len(label)) if int(label[i]) // N_BINS == m]
        h_m = sum(hits[i] for i in in_m)
        s = sum(g[int(label[i]) % N_BINS] * (k[i] + a) ** beta * expo[i] for i in in_m)
        c_m = h_m / s
        for cls in sorted({int(CLS_OF_K[k[i]]) for i in in_m}):
            for b in range(N_BINS):
                part = [i for i in in_m if int(CLS_OF_K[k[i]]) == cls and int(label[i]) % N_BINS == b]
                e = sum((k[i] + a) ** beta * expo[i] for i in part)
                h = sum(hits[i] for i in part)
                mu = c_m * g[b] * e
                if h > 0:
                    ll += h * math.log(mu)
                ll -= mu
    return ll


# ---------------------------------------------------------------- likelihood
def test_loglik_matches_oracle():
    """Differences of the estimator's log-likelihood between parameter points equal those of the loop oracle to 1e-9."""
    rng = np.random.default_rng(1)
    label, k, hits, expo, _ = table(rng, noise=True, n_months=3, k_max=25)
    p = prepared(label, k, hits, expo)
    points = [(0.7, 1.3, np.array([3.0, 1.0, 0.5, 0.2])), (0.2, 0.9, np.array([1.0, 2.0, 0.4, 0.9])), (2.5, 1.7, np.array([0.3, 1.0, 1.5, 2.2]))]
    mine = [agefit.loglik(p, a, beta, g) for a, beta, g in points]
    theirs = [oracle(label, k, hits, expo, a, beta, g) for a, beta, g in points]
    for i in (1, 2):
        assert (mine[i] - mine[0]) == pytest.approx(theirs[i] - theirs[0], abs=1e-9, rel=1e-12)


def test_gradient():
    """The analytic gradient in (log a, beta, log g_b) equals central differences, relative error below 1e-5 at three points."""
    rng = np.random.default_rng(2)
    label, k, hits, expo, _ = table(rng, noise=True, n_months=3, k_max=25)
    p = prepared(label, k, hits, expo)
    for la, beta, g in [(np.log(0.7), 1.3, np.array([3.0, 1.0, 0.5, 0.2])), (np.log(0.2), 0.9, np.array([1.0, 2.0, 0.4, 0.9])),
                        (np.log(2.5), 1.7, np.array([0.3, 1.0, 1.5, 2.2]))]:
        _, d_la, d_beta, d_bin = agefit.loglik_grad(p, la, beta, g)
        h = 1e-6
        f = lambda la_, b_, g_: agefit.loglik_grad(p, la_, b_, g_)[0]
        numeric = [(f(la + h, beta, g) - f(la - h, beta, g)) / (2 * h), (f(la, beta + h, g) - f(la, beta - h, g)) / (2 * h)]
        for b in range(N_BINS):
            up, down = g.copy(), g.copy()
            up[b] *= np.exp(h)
            down[b] *= np.exp(-h)
            numeric.append((f(la, beta, up) - f(la, beta, down)) / (2 * h))
        analytic = [d_la, d_beta, *d_bin]
        for x, y in zip(analytic, numeric):
            assert x == pytest.approx(y, rel=1e-5, abs=1e-6)


# ---------------------------------------------------------------- fits
def test_noise_free_recovers():
    """Expected hits built from a planted (a, beta, g) come back with a, beta and every g_b within 1e-4 relative; the beta = 1 fit recovers a and g."""
    rng = np.random.default_rng(3)
    c = rng.uniform(0.5, 2.0, 4)
    g = np.array([3.0, 1.0, 0.5, 0.2])
    label, k, hits, expo, _ = table(rng, planted=(0.7, 1.3, g, c))
    out = agefit.fit(prepared(label, k, hits, expo), ref_bin=1)
    assert out["fit_note"] == "" and out["converged"]
    assert out["a"] == pytest.approx(0.7, rel=1e-4) and out["beta"] == pytest.approx(1.3, rel=1e-4)
    assert out["values"] == pytest.approx(g, rel=1e-4)
    assert out["values"][1] == 1.0
    label, k, hits, expo, _ = table(rng, planted=(0.4, 1.0, g, c))
    one = agefit.fit(prepared(label, k, hits, expo), beta=1.0, ref_bin=1)
    assert one["converged"] and one["beta"] == 1.0
    assert one["a"] == pytest.approx(0.4, rel=1e-4)
    assert one["values"] == pytest.approx(g, rel=1e-4)


def test_reference_bin():
    """Changing ref_bin rescales the values by one factor and leaves a and beta unchanged to 1e-6."""
    rng = np.random.default_rng(4)
    label, k, hits, expo, _ = table(rng, noise=True)
    p = prepared(label, k, hits, expo)
    first, second = agefit.fit(p, ref_bin=1), agefit.fit(p, ref_bin=2)
    assert first["a"] == pytest.approx(second["a"], rel=1e-6) and first["beta"] == pytest.approx(second["beta"], abs=1e-6)
    factor = first["values"] / second["values"]
    assert factor == pytest.approx(np.full(N_BINS, factor[0]), rel=1e-6)
    assert first["values"][1] == 1.0 and second["values"][2] == 1.0


def test_empty_bins():
    """A bin without exposure gives NaN, one with exposure and no hit gives 0, and no hit in the reference bin a note and no estimate."""
    rng = np.random.default_rng(5)
    label, k, hits, expo, _ = table(rng, noise=True, skip_bins=(3,))
    hits[(label % N_BINS) == 2] = 0.0
    p = prepared(label, k, hits, expo)
    out = agefit.fit(p, ref_bin=1)
    assert out["fit_note"] == "" and np.isfinite(out["a"])
    assert np.isnan(out["values"][3]) and out["values"][2] == 0.0 and out["values"][1] == 1.0 and out["values"][0] > 0
    none = agefit.fit(p, ref_bin=2)  # the reference bin has exposure and no hit
    assert none["fit_note"] and np.isnan(none["a"]) and np.isnan(none["values"]).all()
    gone = agefit.fit(p, ref_bin=3)  # the reference bin has no exposure
    assert gone["fit_note"] and np.isnan(gone["beta"])
    empty = agefit.fit(prepared(label, k, np.zeros_like(hits), expo), ref_bin=1)
    assert empty["fit_note"] == "no hits"


# ---------------------------------------------------------------- the fixture net
@pytest.fixture(scope="module")
def net_row(tmp_path_factory):
    """The context, age pieces and row of the no_swarm pooled net of the generated dataset, with the replay and the dated mask."""
    base = tmp_path_factory.mktemp("agefit")
    data, _ = kernel_fixture.build(base)
    saved = load.DATA
    load.DATA = Path(data)
    try:
        start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
        net = load.load_net("no_swarm", families=params.FAMILIES)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    finally:
        load.DATA = saved
    ctx, ages = agefit.age_context(net, rep, bounds, months, "no_swarm", "pooled4")
    return SimpleNamespace(net=net, rep=rep, ctx=ctx, ages=ages, dated=agefit.dated_mask(rep))


def groupby_cells(ctx, keep_node, keep_hit):
    """(month, k) -> (exposure seconds, hits) of the pieces and hits kept by the masks, by pandas groupby (independent of row_data)."""
    pieces = ctx["pieces"]
    e = pd.DataFrame({"month": pieces["months"][pieces["month"]][keep_node[pieces["node"]]],
                      "k": pieces["k"][keep_node[pieces["node"]]], "s": pieces["seconds"][keep_node[pieces["node"]]]})
    h = pd.DataFrame({"month": pieces["months"][pieces["hit_month"]][keep_hit], "k": pieces["hit_k"][keep_hit], "n": 1})
    return e.groupby(["month", "k"])["s"].sum(), h.groupby(["month", "k"])["n"].sum()


def test_dated_mask_removes_hits_and_exposure(net_row):
    """The delayed parents' hits and exposure seconds leave the row; every other cell is the same as an independent regrouping of the pieces."""
    ctx, rep = net_row.ctx, net_row.rep
    delayed = np.asarray(rep["delayed"], bool)
    assert delayed.any() and not net_row.dated[delayed].any()
    full = agefit.age_row(ctx, net_row.ages)
    dated = agefit.age_row(ctx, net_row.ages, node_mask=net_row.dated)
    delayed_hits = int(delayed[ctx["hit_parent"]].sum())
    assert delayed_hits > 0
    assert full["n_hits_all"] - dated["n_hits_all"] == delayed_hits
    pieces = ctx["pieces"]
    assert full["cells"]["exposure_s"].sum() - dated["cells"]["exposure_s"].sum() == int(pieces["seconds"][delayed[pieces["node"]]].sum())
    expo, hits = groupby_cells(ctx, net_row.dated, net_row.dated[ctx["hit_parent"]])
    cells = dated["cells"].set_index(["month", "k"])
    assert cells["exposure_s"].to_dict() == expo.to_dict()
    assert {key: int(v) for key, v in cells["hits"].items() if v} == hits.to_dict()
    assert dated["hits_bin"].sum() == dated["n_hits"] and dated["n_edges_pool"] < full["n_edges_pool"]
    assert 0 < dated["hit_share"] <= 1


def test_dated_mask_keeps_every_node_of_a_net_without_delay():
    """A simulated net has no delayed parent, so the mask keeps every node."""
    assert agefit.dated_mask({"delayed": np.zeros(7, bool)}).all()


def test_replicates_shared_and_deterministic(net_row):
    """Replicates twice are identical, replicate r uses draw_weights(ctx, r), equal weights give the point, and the replicates are numbered."""
    ctx = net_row.ctx
    rd = agefit.age_row(ctx, net_row.ages, node_mask=net_row.dated)
    n_bins = net_row.ages["n_bins"]
    p = agefit.prepare(rd, n_bins)
    point = agefit.fit(p)
    assert point["fit_note"] == "" and point["converged"]
    first = agefit.replicates(ctx, rd, n_bins, point, 3)
    second = agefit.replicates(ctx, rd, n_bins, point, 3)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    for r in range(3):
        wp, wu = bootstrap.draw_weights(ctx, r)
        by_hand = agefit.replicate_fit(p, rd, wp, wu, point)
        assert by_hand["a"] == first["a"][r] and by_hand["beta"] == first["beta"][r]
        np.testing.assert_array_equal(by_hand["values"], first["values"][r])
    ones = agefit.replicate_fit(p, rd, np.ones(ctx["n_nodes"]), np.ones(ctx["n_uploaders"]), point)
    assert ones["a"] == pytest.approx(point["a"], rel=1e-6) and ones["beta"] == pytest.approx(point["beta"], abs=1e-6)
    np.testing.assert_allclose(ones["values"], point["values"], rtol=1e-6, equal_nan=True)
    both = agefit.replicates(ctx, rd, n_bins, point, 2, start_rep=1)
    np.testing.assert_array_equal(both["a"], first["a"][1:3])
    one = agefit.replicates(ctx, rd, n_bins, agefit.fit(p, beta=1.0), 2, beta=1.0)
    assert (one["beta"] == 1.0).all()


def test_summarise():
    """The limits are percentiles of the finite replicates, failed ones are counted, and no replicate gives NaN limits."""
    point = {"a": 1.0, "beta": 1.0, "values": np.array([1.0, 2.0, np.nan])}
    boot = {"a": np.array([1.0, 2.0, 3.0, np.nan]), "beta": np.array([1.0, 1.2, 1.4, np.nan]),
            "values": np.array([[1.0, 2.0, np.nan], [1.0, 3.0, np.nan], [1.0, 4.0, np.nan], [np.nan] * 3])}
    out = agefit.summarise(point, boot)
    assert out["n_boot"] == 4 and out["n_boot_failed"] == 1
    assert out["a_lo"] == pytest.approx(np.percentile([1, 2, 3], 2.5)) and out["a_hi"] == pytest.approx(np.percentile([1, 2, 3], 97.5))
    assert out["values_lo"][1] == pytest.approx(np.percentile([2, 3, 4], 2.5)) and np.isnan(out["values_lo"][2])
    empty = agefit.summarise(point, {"a": np.zeros(0), "beta": np.zeros(0), "values": np.zeros((0, 3))})
    assert empty["n_boot"] == 0 and np.isnan(empty["a_lo"]) and np.isnan(empty["values_hi"]).all()
