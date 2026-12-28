"""Tests for the second fitness reading rq2_growth/rq2lib/aging_fitness.py (AGE-01; D-05, T-07-08, T-07-09), plan 07-05.

The reading is the Phase 6 chain (fitness.estimate_eta, fitness.fit_phi, holdout.eta_pre, holdout.holdout_table, holdout.gain) on a
context whose exposure seconds are multiplied by the aging value of the piece's age bin. It is tested on the generated four-family
dataset of tests/kernel_fixture.py: with every value equal to one it must give the plain reading (eta, phi and the held-out gain
of the committed Phase 6 estimator, which is computed here by calling those modules directly), a value of one half in a bin must
lower the expected hits of a node that lives entirely in that bin while every cohort keeps its total, and the matched-base
restriction must change the pool and nothing else. The typed spread file (aging_fitness.csv) is written and read from plain
numbers: the reader refuses every damaged copy, a column that names a label, and a reading other than "secondary", and a row of
the file goes through fitness_params.eta_spec into load.simulate.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_fitness.py
"""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture
import load
from rq2lib import agefit, agekernel, bootstrap, events, exposure, fitness, fitness_params, holdout, params

N_BINS = 12
# written independently of the module under test
SPREAD_COLUMNS = ["version", "group", "kernel_fit", "a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool",
                  "n_hits", "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95",
                  "phi_null_p97_5", "phi_null_max", "gain_null_max", "phi_rank_p", "phi_plain", "gain_plain", "reading", "cutoff",
                  "aging_point_id", "provisional"]
POINT = {"a": 0.6, "beta": 1.1}
PRE_POINT = {"a": 0.8, "beta": 1.0}


# ---------------------------------------------------------------- the fixture net
@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """The plain context, age pieces, family codes and replay of the no_swarm pooled net of the generated dataset."""
    base = tmp_path_factory.mktemp("aging_fitness")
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
    ctx = bootstrap.net_context(net, rep, bounds, months, "no_swarm", "aging_fitness_test")
    ages = agekernel.age_pieces(net, rep, bounds, months, edges_days=agefit.AGE_EDGES_DAYS_FINE)
    codes, _ = fitness.family_codes(net)
    return SimpleNamespace(net=net, rep=rep, ctx=ctx, ages=ages, codes=codes, bounds=bounds)


def point_of(values, base=POINT):
    return {**base, "values": np.asarray(values, float)}


def plain_reading(ctx, codes):
    """The Phase 6 chain by calling its modules directly: (estimate, phi fit, held-out gain, pre-cutoff eta)."""
    est = fitness.estimate_eta(ctx, POINT["a"], POINT["beta"], cohort_family=codes)
    pool = est["in_pool"]
    phi = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    pre, post = holdout.cutoff_masks(ctx)
    pe = holdout.eta_pre(ctx, PRE_POINT["a"], PRE_POINT["beta"], pre, None, None, codes)
    table = holdout.holdout_table(ctx, PRE_POINT["a"], PRE_POINT["beta"], post)
    return est, phi, holdout.gain(table, pe["eta"]), pe["eta"]


# ---------------------------------------------------------------- aged_ctx
def test_aged_ctx_hits_are_the_same(inputs):
    """The hits of the aged context are those of the plain one, in the same order; the pieces are the age pieces with their seconds."""
    from rq2lib import aging_fitness
    aged = aging_fitness.aged_ctx(inputs.ctx, inputs.ages, np.ones(N_BINS))
    for key in ("hit_parent", "hit_month", "hit_k", "n_nodes", "version", "net_key"):
        np.testing.assert_array_equal(aged[key], inputs.ctx[key])
    pieces = aged["pieces"]
    np.testing.assert_array_equal(pieces["node"], inputs.ages["node"])
    np.testing.assert_array_equal(pieces["month"], inputs.ages["calendar_month"])
    assert int(pieces["seconds"].sum()) == int(inputs.ctx["pieces"]["seconds"].sum())
    assert pieces is not inputs.ctx["pieces"] and len(inputs.ctx["pieces"]["seconds"]) < len(pieces["seconds"])  # the plain context is not edited


def test_aged_ctx_with_ones_is_the_plain_reading(inputs):
    """Values all 1: eta, phi and the held-out gain equal those of fitness.estimate_eta, fit_phi and the holdout chain."""
    from rq2lib import aging_fitness
    ctx, codes = inputs.ctx, inputs.codes
    est, phi, gain, eta_pre = plain_reading(ctx, codes)
    aged = aging_fitness.aged_ctx(ctx, inputs.ages, np.ones(N_BINS))
    got = fitness.estimate_eta(aged, POINT["a"], POINT["beta"], cohort_family=codes)
    np.testing.assert_array_equal(got["n"], est["n"])
    np.testing.assert_array_equal(got["in_pool"], est["in_pool"])
    np.testing.assert_allclose(got["expected"], est["expected"], rtol=1e-10, atol=0)
    np.testing.assert_allclose(got["eta"], est["eta"], rtol=1e-10, atol=0, equal_nan=True)
    chain = aging_fitness.second_reading({"ctx": ctx, "cohort_family": codes}, inputs.ages, point_of(np.ones(N_BINS)),
                                         point_of(np.ones(N_BINS), PRE_POINT))
    # the fixture's counts are Poisson, so phi sits at its lower bound where the likelihood is flat: a rounding-sized change of mu moves
    # it by 1e-9 in absolute terms; the log-likelihood at the optimum is the sharper comparison. At that bound it is a difference of
    # gammaln values near 1.3e7, and the last digits of log and exp, which differ between systems, show in it at 3e-9 relative
    assert chain["phi"] == pytest.approx(phi["phi"], abs=1e-7)
    pool = got["in_pool"]
    assert fitness.fit_phi(got["n"][pool], got["mu"][pool])["loglik"] == pytest.approx(phi["loglik"], rel=1e-7)
    assert chain["phi_converged"] == phi["converged"]
    assert np.isfinite(chain["phi"]) and np.isfinite(chain["gain"])
    # the same flat phi moves the shrunk eta by a rounding-sized amount, so the gain of the whole chain agrees to 1e-9 in absolute terms,
    # and the held-out table of the aged chain scores the plain eta exactly like the plain table does
    assert chain["gain"] == pytest.approx(gain, abs=1e-8)
    hold = aging_fitness.read_chain({"ctx": ctx, "cohort_family": codes}, inputs.ages, point_of(np.ones(N_BINS)),
                                    point_of(np.ones(N_BINS), PRE_POINT))["hold"]
    pre, post = holdout.cutoff_masks(ctx)
    plain_table = holdout.holdout_table(ctx, PRE_POINT["a"], PRE_POINT["beta"], post)
    assert holdout.gain(hold["table"], eta_pre) == pytest.approx(holdout.gain(plain_table, eta_pre), rel=1e-9, abs=1e-15)


def test_aged_ctx_shifts_expectation(inputs):
    """A value of 0.5 in one bin lowers the expected hits of a node the more of its exposure lies in that bin; cohorts keep their totals."""
    from scipy import stats
    from rq2lib import aging_fitness
    ctx, ages = inputs.ctx, inputs.ages
    node, bin_of = ages["node"], ages["age_bin"]
    weight = (np.asarray(ages["k"], float) + POINT["a"]) ** POINT["beta"] * np.asarray(ages["seconds"], float)
    plain = fitness.estimate_eta(ctx, POINT["a"], POINT["beta"], cohort_family=inputs.codes)
    total = np.bincount(node, weights=weight, minlength=ctx["n_nodes"])
    per_bin = [np.bincount(node, weights=weight * (bin_of == b), minlength=ctx["n_nodes"]) for b in range(N_BINS)]
    b = int(np.argmax([x.sum() for x in per_bin]))  # the bin that holds most of the exposure
    values = np.ones(N_BINS)
    values[b] = 0.5
    aged = fitness.estimate_eta(aging_fitness.aged_ctx(ctx, ages, values), POINT["a"], POINT["beta"], cohort_family=inputs.codes)
    use = (plain["expected"] > 0) & (aged["expected"] > 0)
    share = per_bin[b][use] / total[use]
    ratio = aged["expected"][use] / plain["expected"][use]
    assert use.sum() > 50 and 0.0 < share.max() and share.min() < share.max()
    assert stats.spearmanr(share, ratio).statistic < -0.5
    full = share > 0.999
    if full.any():
        assert (ratio[full] <= 1 + 1e-9).all()  # a node that lives entirely in the halved bin cannot gain
    for j in range(len(aged["cohorts"])):
        members = aged["cohort"] == j
        assert float(aged["mu"][members].sum()) == pytest.approx(float(aged["n"][members].sum()), rel=1e-9)


def test_aged_ctx_fills_and_refuses(inputs):
    """A NaN bin takes the next younger bin's value (as aging_spec); a NaN first bin, a wrong length and a negative value raise ValueError."""
    from rq2lib import aging_fitness
    values = np.arange(1.0, N_BINS + 1)
    holes = values.copy()
    holes[[3, 7]] = np.nan
    expected = values.copy()
    expected[3], expected[7] = values[2], values[6]
    np.testing.assert_array_equal(aging_fitness.fill_values(holes), expected)
    with pytest.raises(ValueError, match="first"):
        aging_fitness.aged_ctx(inputs.ctx, inputs.ages, np.r_[np.nan, values[1:]])
    with pytest.raises(ValueError, match="12"):
        aging_fitness.aged_ctx(inputs.ctx, inputs.ages, values[:5])
    with pytest.raises(ValueError, match="negative"):
        aging_fitness.aged_ctx(inputs.ctx, inputs.ages, np.r_[-1.0, values[1:]])


# ---------------------------------------------------------------- second_reading
def test_second_reading_keys_and_restriction(inputs):
    """The reading has the keys of the spread file; a node mask restricts the pool, the phi and the gain to those nodes only."""
    from rq2lib import aging_fitness
    inp = {"ctx": inputs.ctx, "cohort_family": inputs.codes}
    values = np.linspace(2.0, 0.5, N_BINS)
    whole = aging_fitness.second_reading(inp, inputs.ages, point_of(values), point_of(values, PRE_POINT), n_shuffles=5, gain_reps=5)
    for key in ("phi", "phi_converged", "lognormal_sigma", "gamma_shape", "n_pool", "n_hits", "n_selected", "hit_coverage", "sd_log_eta",
                "gain", "gain_lo", "gain_hi", "gain_shuffle_p95"):
        assert key in whole, key
    assert whole["lognormal_sigma"] == pytest.approx(math.sqrt(math.log1p(whole["phi"])), rel=1e-9)
    assert whole["gamma_shape"] == pytest.approx(1.0 / whole["phi"], rel=1e-9)
    assert whole["gain_lo"] <= whole["gain_hi"]
    mask = inputs.codes == 0
    part = aging_fitness.second_reading(inp, inputs.ages, point_of(values), point_of(values, PRE_POINT), node_mask=mask, n_shuffles=5,
                                        gain_reps=5)
    assert 0 < part["n_pool"] < whole["n_pool"] and part["n_hits"] <= whole["n_hits"]
    everyone = aging_fitness.second_reading(inp, inputs.ages, point_of(values), point_of(values, PRE_POINT),
                                            node_mask=np.ones(inputs.ctx["n_nodes"], bool), n_shuffles=5, gain_reps=5)
    for key in ("phi", "n_pool", "n_hits", "gain", "gain_shuffle_p95"):
        assert everyone[key] == pytest.approx(whole[key], rel=1e-9, abs=1e-12), key


def test_second_reading_without_a_pre_cutoff_fit(inputs):
    """A pre-cutoff point without an estimate gives a NaN gain and leaves phi alone."""
    from rq2lib import aging_fitness
    inp = {"ctx": inputs.ctx, "cohort_family": inputs.codes}
    values = np.ones(N_BINS)
    none = {"a": float("nan"), "beta": float("nan"), "values": np.full(N_BINS, np.nan)}
    out = aging_fitness.second_reading(inp, inputs.ages, point_of(values), none, n_shuffles=3, gain_reps=3)
    assert np.isfinite(out["phi"]) and np.isnan(out["gain"]) and np.isnan(out["gain_lo"]) and np.isnan(out["gain_shuffle_p95"])


# ---------------------------------------------------------------- the spread file
def make_row(version="no_swarm", group="pooled", fit="beta1", phi=0.09, **over):
    """One spread row dict (moment columns are computed by the module)."""
    row = {"version": version, "group": group, "kernel_fit": fit, "a": 0.03, "beta": 1.0, "phi": phi, "phi_converged": True,
           "n_pool": 300000, "n_hits": 320000, "n_selected": 2000, "hit_coverage": 0.84, "sd_log_eta_selected": 0.39, "gain": 0.05,
           "gain_lo": 0.04, "gain_hi": 0.06, "gain_shuffle_p95": 0.004, "phi_null_p97_5": 0.0004, "phi_null_max": 0.0005,
           "gain_null_max": 0.001, "phi_rank_p": 0.047619048, "phi_plain": 0.0503, "gain_plain": 0.0738, "reading": "secondary",
           "cutoff": "2026-05-01T00:00:00Z", "aging_point_id": "a" * 32, "provisional": False}
    row.update(over)
    return row


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder: write_spread and read_spread resolve results/rq2/aging_fitness.csv inside it."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    return tmp_path / "rq2"


def valid_rows():
    rows = []
    for version in ("full", "no_swarm"):
        for fit in ("joint", "beta1"):
            rows.append(make_row(version, "pooled", fit))
            rows.append(make_row(version, "base:Llama-3.1-8B", fit, phi_null_p97_5=float("nan"), phi_null_max=float("nan"),
                                 gain_null_max=float("nan"), phi_rank_p=float("nan")))
    return rows


def test_spread_roundtrip(results):
    """The written file has the plan's columns in order, moments computed from phi, rows by version, fit and group; it reads back typed."""
    from rq2lib import aging_fitness
    assert list(aging_fitness.SPREAD_COLUMNS) == SPREAD_COLUMNS
    frame = aging_fitness.spread_frame(list(reversed(valid_rows())))
    assert list(frame.columns) == SPREAD_COLUMNS
    assert list(frame["version"]) == ["full"] * 4 + ["no_swarm"] * 4
    assert list(frame["kernel_fit"][:4]) == ["joint", "joint", "beta1", "beta1"] and list(frame["group"][:2]) == ["pooled", "base:Llama-3.1-8B"]
    path = aging_fitness.write_spread(frame)
    assert path.name == "aging_fitness.csv" and path.parent == results
    back = aging_fitness.read_spread()
    assert len(back) == 8 and back["phi_converged"].all() and not back["provisional"].any()
    row = aging_fitness.spread_row(back, "no_swarm", "beta1")
    assert row["lognormal_sigma"] == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-7)
    assert row["gamma_shape"] == pytest.approx(1 / 0.09, rel=1e-7)
    assert math.isnan(aging_fitness.spread_row(back, "no_swarm", "beta1", "base:Llama-3.1-8B")["phi_null_max"])
    with pytest.raises(ValueError):
        aging_fitness.spread_row(back, "no_swarm", "beta1", "base:Mistral-7B")


def test_spread_row_feeds_the_simulator(results):
    """A row of the file goes through fitness_params.eta_spec into load.simulate (the spread Phase 8's M3 and plans 07-07, 07-08 read)."""
    from rq2lib import aging_fitness
    from sim_helpers import bursty_schedule
    aging_fitness.write_spread(aging_fitness.spread_frame(valid_rows()))
    row = aging_fitness.spread_row(aging_fitness.read_spread(), "no_swarm", "beta1")
    spec = fitness_params.eta_spec(row)
    assert spec[0] == "lognormal" and spec[1] == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-7)
    net = load.simulate(bursty_schedule(400, n_roots=5, months=12), "M2", a=float(row["a"]), eta=spec, seed=("aging_fitness_test", 1))
    assert net.meta["eta"] == spec and "eta" in net.nodes.columns


def damaged(results, edit):
    """Write a valid file, let edit(frame of strings) change it, write it back and return the path."""
    from rq2lib import aging_fitness
    path = aging_fitness.write_spread(aging_fitness.spread_frame(valid_rows()))
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw = edit(raw)
    raw.to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.mark.parametrize("name,edit,match", [
    ("unknown column", lambda r: r.assign(note="x"), "unknown"),
    ("missing column", lambda r: r.drop(columns=["gain"]), "missing"),
    ("a column that names a label", lambda r: r.rename(columns={"phi_plain": "rule_label"}), "label"),
    ("kernel_fit outside joint and beta1", lambda r: r.assign(kernel_fit="gamma"), "kernel_fit"),
    ("a reading other than secondary", lambda r: r.assign(reading="primary"), "reading"),
    ("a group outside the pool and the bases", lambda r: r.assign(group="Llama"), "group"),
    ("a version outside the three", lambda r: r.assign(version="other"), "version"),
    ("a row twice", lambda r: pd.concat([r, r.iloc[[0]]], ignore_index=True), "twice"),
    ("moments that do not follow from phi", lambda r: r.assign(lognormal_sigma="0.5"), "lognormal_sigma"),
])
def test_spread_reader_refuses(results, name, edit, match):
    """The typed reader refuses a damaged copy of a valid file and says what is wrong."""
    from rq2lib import aging_fitness
    path = damaged(results, edit)
    with pytest.raises(ValueError, match=match):
        aging_fitness.read_spread(path)


def test_spread_reader_missing_file_names_the_stage(results):
    """A missing file raises FileNotFoundError that names the stage that writes it."""
    from rq2lib import aging_fitness
    with pytest.raises(FileNotFoundError, match="aging_spread"):
        aging_fitness.read_spread()


def test_spread_frame_refuses_a_label_and_the_computed_moments():
    """The writer takes no label key and no moment column of its own (they are computed from phi)."""
    from rq2lib import aging_fitness
    with pytest.raises(ValueError):
        aging_fitness.spread_frame([dict(make_row(), rule_label="M2")])
    with pytest.raises(ValueError, match="computed"):
        aging_fitness.spread_frame([dict(make_row(), lognormal_sigma=0.3)])
    with pytest.raises(ValueError, match="reading"):
        aging_fitness.spread_frame([make_row(reading="M2")])
