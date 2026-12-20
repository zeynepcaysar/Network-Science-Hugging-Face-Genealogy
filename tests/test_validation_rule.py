"""Tests of the fail rule and of the verdict between M3 and the joint fit (MODEL-03; D-06, D-07, D-08, D-09, D-15), plan 08-03.

rq2lib/validation_rule.py is pure: arrays in, outcome out. These tests write the rule out again on synthetic ensembles, so that the rule
stands, tested, before the first network with aging is scored. No network, no file and no simulator is used here; the only random numbers
are the synthetic ensembles of the self test, drawn from fixed seeds.

Run from the repo root after activating the venv:  python -m pytest tests/test_validation_rule.py -m "not data and not slow"
"""
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / "rq2_growth" / "rq2lib" / "validation_rule.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SENTENCE = "the held-out data do not separate them"
KMAX = 200


# ---------------------------------------------------------------- synthetic ensembles
def ccdf_of(counts, kmax=KMAX):
    """P(K >= x | K >= 1) for x = 1..kmax from child counts (the curve of plan 08-02, written out again here)."""
    counts = np.asarray(counts)
    counts = counts[counts >= 1]
    tally = np.bincount(np.minimum(counts, kmax + 1), minlength=kmax + 2)
    return np.cumsum(tally[::-1])[::-1][1:kmax + 1] / len(counts)


def heavy(rng, n=400):
    """Child counts of a heavy-tailed (zeta, exponent 1.9) network."""
    return rng.zipf(1.9, n)


def light(rng, n=400):
    """Child counts of a light-tailed (geometric) network."""
    return rng.geometric(0.6, n)


def ensemble(rng, draw, n=100):
    return np.array([ccdf_of(draw(rng)) for _ in range(n)])


# ---------------------------------------------------------------- score: the central 95%
VALUES = np.arange(1.0, 101.0)            # 100 simulated values
LO, HI = (float(x) for x in np.percentile(VALUES, (2.5, 97.5)))
MEDIAN = float(np.median(VALUES))


@pytest.mark.parametrize("real, direction, fails", [
    (50.0, "inside", False),
    (LO, "inside", False),                 # on the lower limit: no fail (MODEL-03 adjacency)
    (HI, "inside", False),                 # on the upper limit: no fail
    (HI + 1e-9, "above", True),
    (HI + 20.0, "above", True),
    (LO - 1e-9, "below", True),
    (LO - 20.0, "below", True),
])
def test_score_band(real, direction, fails):
    """A real value fails outside the central 95%; the result carries the direction, the miss against the median and its size relative to the real value."""
    from rq2lib import validation_rule
    got = validation_rule.score(real, VALUES)
    assert got["direction"] == direction and got["fails"] is fails
    assert got["miss"] == pytest.approx(real - MEDIAN) and got["miss_rel"] == pytest.approx((real - MEDIAN) / abs(real))


def test_score_counts_nan_out_and_gives_no_estimate_for_none():
    """NaN is counted out; no finite value gives "no estimate": neither a pass nor a fail."""
    from rq2lib import validation_rule
    got = validation_rule.score(HI, np.concatenate([VALUES, [np.nan, np.nan]]))
    assert got["n_valid"] == 100 and got["n_nan"] == 2 and got["fails"] is False
    none = validation_rule.score(5.0, [np.nan, np.nan])
    assert none["fails"] is None and none["direction"] == "none" and none["n_valid"] == 0


def test_score_a_real_value_of_zero_has_no_relative_miss():
    """For a real value of 0 the relative miss is undefined (NaN); the absolute miss stays."""
    from rq2lib import validation_rule
    got = validation_rule.score(0.0, VALUES)
    assert got["fails"] is True and got["miss"] == pytest.approx(-MEDIAN) and np.isnan(got["miss_rel"])


# ---------------------------------------------------------------- degree shape
def test_shape_rule_can_fail():
    """Light-tailed networks against a heavy-tailed real one fail with "real tail heavier"; the reversed pair fails with "lighter"."""
    from rq2lib import validation_rule
    rng = np.random.default_rng(11)
    got = validation_rule.score_shape(ccdf_of(heavy(rng)), ensemble(rng, light))
    assert got["fails"] is True and got["direction"] == "real tail heavier" and got["x"] >= 1
    assert got["closeness"] == got["d_real"] > got["limit"]
    back = validation_rule.score_shape(ccdf_of(light(rng)), ensemble(rng, heavy))
    assert back["fails"] is True and back["direction"] == "real tail lighter"


def test_shape_rule_passes_its_own():
    """Over 400 ensembles of 100 where the real curve comes from the same law, a few fail by chance: the share lies between 2% and 9%."""
    from rq2lib import validation_rule
    rng = np.random.default_rng(2026)
    fails = 0
    for _ in range(400):
        curves = np.array([ccdf_of(heavy(rng, 300)) for _ in range(101)])
        fails += bool(validation_rule.score_shape(curves[0], curves[1:])["fails"])
    assert 0.02 <= fails / 400 <= 0.09, fails / 400


def test_shape_leave_one_out():
    """Each simulated network is measured against the median of the others, so an outlier does not pull its own reference; identical networks give 0."""
    from rq2lib import validation_rule
    curves = np.array([[1.0, 0.5], [1.0, 0.75], [1.0, 1.0]])
    got = validation_rule.score_shape([1.0, 0.75], curves)
    assert got["d_sim"] == pytest.approx([0.375, 0.0, 0.375])        # with the network left in, the first two would read 0.25 and 0.0
    same = np.tile([1.0, 0.6, 0.2], (5, 1))
    ident = validation_rule.score_shape([1.0, 0.6, 0.2], same)
    assert list(ident["d_sim"]) == [0.0] * 5 and ident["d_real"] == 0.0 and ident["fails"] is False and ident["direction"] == "equal"


def test_shape_distances_equal_the_plain_loop():
    """d_sim and d_real equal the definition written out as a loop (median of the others, per network), for an even and an odd count with ties."""
    from rq2lib import validation_rule
    rng = np.random.default_rng(8)
    for n in (2, 3, 6, 7, 20):
        curves = np.round(rng.random((n, 9)), 1)                       # rounded, so that ties occur
        real = np.round(rng.random(9), 1)
        got = validation_rule.score_shape(real, curves)
        plain = [np.abs(curves[s] - np.median(np.delete(curves, s, axis=0), axis=0)).max() for s in range(n)]
        assert got["d_sim"] == pytest.approx(plain, abs=1e-12) and got["d_real"] == pytest.approx(np.abs(real - np.median(curves, axis=0)).max())


def test_shape_threshold_is_strict():
    """A distance equal to the 95th percentile is no fail; a larger one is."""
    from rq2lib import validation_rule
    curves = np.array([[1.0, 0.5], [1.0, 0.75], [1.0, 1.0]])
    on = validation_rule.score_shape([1.0, 0.375], curves)           # reference 0.75, distance 0.375 = the limit
    assert on["d_real"] == on["limit"] == 0.375 and on["fails"] is False
    off = validation_rule.score_shape([1.0, 0.37], curves)
    assert off["d_real"] > off["limit"] and off["fails"] is True and off["direction"] == "real tail lighter" and off["x"] == 2


def test_shape_pads_curves_and_counts_nan_out():
    """Curves of different length are padded with 0 (no mass beyond the last x); a curve with a NaN is counted out; fewer than two is no estimate."""
    from rq2lib import validation_rule
    got = validation_rule.score_shape([1.0, 0.5, 0.25], [[1.0, 0.5], [1.0, 0.5, 0.25], [1.0, 0.5, np.nan], [1.0, 0.4, 0.1]])
    assert got["n_valid"] == 3 and got["n_nan"] == 1
    one = validation_rule.score_shape([1.0, 0.5], [[1.0, 0.5]])
    assert one["fails"] is None and one["direction"] == "none" and np.isnan(one["closeness"])
    with pytest.raises(ValueError, match="real"):
        validation_rule.score_shape([1.0, np.nan], [[1.0, 0.5], [1.0, 0.4]])


def test_negative_control():
    """Light-tailed rungs against a heavy-tailed real network fail degree shape, top-10 share and overlap together: the rule can fail a rung."""
    from rq2lib import validation_rule
    rng = np.random.default_rng(5)
    shape = validation_rule.score_shape(ccdf_of(heavy(rng)), ensemble(rng, light))
    top10 = validation_rule.score(0.45, rng.normal(0.20, 0.01, 100))
    overlap = validation_rule.score(0.70, rng.normal(0.30, 0.05, 100))
    assert shape["fails"] and top10["fails"] and overlap["fails"]
    assert top10["direction"] == "above" and overlap["direction"] == "above"


def test_diagnostic_has_no_outcome():
    """D-15: the tail slope returns median, band and direction; it carries no fail, no closeness and no vote."""
    from rq2lib import validation_rule
    assert "tail_slope" in validation_rule.DIAGNOSTIC and "tail_slope" not in validation_rule.COUNTED
    got = validation_rule.diagnostic(1.95, np.linspace(1.7, 1.8, 50))
    assert got["role"] == "diagnostic" and got["direction"] == "above"
    assert {"median", "lo", "hi"} <= set(got)
    assert not {"fails", "closeness", "winner", "vote"} & set(got)
    assert validation_rule.diagnostic(1.75, np.linspace(1.7, 1.8, 50))["direction"] == "inside"


def test_the_constants():
    """The statistics that count, those that are shown and the one diagnostic, as D-08 and D-15 name them."""
    from rq2lib import validation_rule as rule
    assert rule.COUNTED == COUNTED
    assert rule.SHOWN == ("young_share", "depth:Llama", "depth:Mistral", "depth:Qwen", "depth:Gemma")
    assert rule.DIAGNOSTIC == ("tail_slope",)
    assert rule.BAND == (2.5, 97.5) and rule.MIN_WINS == 3 and rule.TIE_DIGITS == 3
    assert rule.SHAPE_PCT == 95.0 and rule.SHAPE_REFERENCE == "median of the rung's own networks"
    assert rule.NOT_SEPARATED == SENTENCE and rule.VERSIONS == VERSIONS
