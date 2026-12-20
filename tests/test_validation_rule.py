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


# ---------------------------------------------------------------- closeness and votes
def test_closeness():
    """Relative to the real value; absolute (and flagged) when it is 0; NaN in gives NaN out; the spread of the ensemble does not enter."""
    from rq2lib import validation_rule
    assert validation_rule.closeness(0.5, 0.4) == pytest.approx(0.2)
    assert validation_rule.closeness(0.5, 0.6) == pytest.approx(0.2)
    assert validation_rule.closeness(-2.0, -1.0) == pytest.approx(0.5)
    assert validation_rule.closeness(0.0, 0.3) == pytest.approx(0.3)
    assert validation_rule.closeness_basis(0.0) == "absolute (the real value is 0)" and validation_rule.closeness_basis(0.5) == "relative"
    assert np.isnan(validation_rule.closeness(0.5, float("nan"))) and np.isnan(validation_rule.closeness(float("nan"), 0.5))
    rng = np.random.default_rng(3)
    tight = rng.normal(10.0, 0.1, 101)
    wide = np.median(tight) + 2.0 * (tight - np.median(tight))   # twice the spread, the same median
    a = validation_rule.score(11.0, tight)["median"]
    b = validation_rule.score(11.0, wide)["median"]
    assert validation_rule.closeness(11.0, a) == pytest.approx(validation_rule.closeness(11.0, b))


@pytest.mark.parametrize("m3, joint, expect", [
    (0.10, 0.20, "M3"),
    (0.30, 0.20, "joint"),
    (0.1234, 0.1231, "tie"),        # equal to 3 significant digits (0.123)
    (0.1234, 0.1250, "M3"),         # 0.123 against 0.125: they differ
    (0.0, 0.0, "tie"),
    (float("nan"), 0.2, "tie"),
    (0.2, float("nan"), "tie"),
    (float("nan"), float("nan"), "tie"),
])
def test_vote_ties(m3, joint, expect):
    """The closer one gets the vote; values equal to 3 significant digits and a NaN on either side give no vote."""
    from rq2lib import validation_rule
    assert validation_rule.vote(m3, joint) == expect


def test_vote_refuses_a_negative_distance():
    from rq2lib import validation_rule
    with pytest.raises(ValueError, match="closeness"):
        validation_rule.vote(-0.1, 0.2)


# ---------------------------------------------------------------- the verdict
def votes_of(per_version):
    """{version: {statistic: vote}} from three lists of five votes."""
    return {v: dict(zip(COUNTED, row)) for v, row in zip(VERSIONS, per_version)}


M, J, T = "M3", "joint", "tie"


@pytest.mark.parametrize("rows, winner", [
    (([M, M, M, M, M],) * 3, "M3"),
    (([M, M, M, J, J], [M, M, M, M, T], [J, M, M, M, J]), "M3"),
    (([J, J, J, J, M],) * 3, "joint"),
    (([J, T, J, T, J], [J, J, J, J, J], [T, J, J, J, T]), "joint"),
])
def test_verdict_clear_winner(rows, winner):
    """Three, four or five wins on every version name the rung, in a text that is not the fixed sentence."""
    from rq2lib import validation_rule
    got = validation_rule.verdict(votes_of(rows))
    assert got["winner"] == winner and got["text"] != SENTENCE and set(got["wins"]) == set(VERSIONS)
    other = "joint" if winner == "M3" else "M3"
    assert all(w[winner] >= 3 and w[winner] > w[other] for w in got["wins"].values())


@pytest.mark.parametrize("rows", [
    ([M, M, M, J, J], [M, M, M, M, M], [M, M, J, J, J]),                  # a winner on two versions only
    ([M, M, M, M, M], [J, J, J, J, J], [M, M, M, J, J]),                  # a split between versions
    ([M, M, T, T, J], [M, M, T, T, J], [M, M, T, T, J]),                  # 2 to 1 with two ties
    ([T, T, T, T, T], [T, T, T, T, T], [T, T, T, T, T]),                  # all ties
])
def test_verdict_not_separated(rows):
    """No winner on all three versions gives exactly the fixed sentence and no winner."""
    from rq2lib import validation_rule
    got = validation_rule.verdict(votes_of(rows))
    assert got["winner"] is None and got["text"] == SENTENCE


def test_verdict_needs_everything():
    """A missing version or statistic, a statistic that does not count, an unknown vote and a vote that was not scored all refuse."""
    from rq2lib import validation_rule
    full = votes_of(([M] * 5,) * 3)
    for version in VERSIONS:
        short = {v: s for v, s in full.items() if v != version}
        with pytest.raises(ValueError, match=version):
            validation_rule.verdict(short)
    for statistic in COUNTED:
        gap = {v: {s: x for s, x in row.items() if s != statistic} for v, row in full.items()}
        with pytest.raises(ValueError, match=statistic):
            validation_rule.verdict(gap)
    for extra in ("tail_slope", "young_share", "depth:Llama"):
        more = {v: dict(row, **{extra: M}) for v, row in full.items()}
        with pytest.raises(ValueError, match=extra):
            validation_rule.verdict(more)
    for bad in ("not scored", "both", None):
        odd = {v: dict(row) for v, row in full.items()}
        odd["no_swarm"]["leaf_share"] = bad
        with pytest.raises(ValueError, match="vote"):
            validation_rule.verdict(odd)
    with pytest.raises(ValueError, match="version"):
        validation_rule.verdict(dict(full, other=full["full"]))


def test_verdict_never_counts_a_missing_statistic_as_a_tie():
    """Dropping a statistic cannot turn a split into the fixed sentence by a back door: it raises instead."""
    from rq2lib import validation_rule
    rows = votes_of(([M, M, M, J, J],) * 3)
    del rows["full"]["depth"]
    with pytest.raises(ValueError):
        validation_rule.verdict(rows)


# ---------------------------------------------------------------- the second reading (the forecast)
NS = "not scored"


def reasons_for(votes):
    return {v: {s: "no post-cutoff pairs" for s, x in row.items() if x == NS} for v, row in votes.items()}


def test_second_reading_equals_verdict_when_all_are_scored():
    """With all five scored it gives the winner and the text of verdict for the same votes, with nothing left out."""
    from rq2lib import validation_rule
    for rows in ((([M, M, M, J, J],) * 3), ([M, M, T, T, J],) * 3, ([J, J, J, M, T],) * 3):
        votes = votes_of(rows)
        a, b = validation_rule.verdict(votes), validation_rule.second_reading(votes, {})
        assert (b["winner"], b["text"], b["wins"]) == (a["winner"], a["text"], a["wins"])
        assert b["n_scored"] == {v: 5 for v in VERSIONS} and b["not_scored"] == [] and b["comparable"] is True


def test_second_reading_three_of_four_names_the_rung():
    """Three wins of four scored statistics on every version name the rung; the text ends with what was not scored and why."""
    from rq2lib import validation_rule
    votes = votes_of(([M, M, M, J, NS],) * 3)
    got = validation_rule.second_reading(votes, reasons_for(votes))
    assert got["winner"] == "M3" and got["n_scored"] == {v: 4 for v in VERSIONS} and got["comparable"] is True
    assert len(got["not_scored"]) == 3
    for version in VERSIONS:
        assert any(e["version"] == version and e["statistic"] == "depth" and e["reason"] == "no post-cutoff pairs" for e in got["not_scored"])
        assert re.search(rf"{version}.*depth.*no post-cutoff pairs", got["text"])
    assert got["text"].index("not scored") > got["text"].index("M3")


def test_second_reading_two_wins_of_three_do_not_name_one():
    """Two wins of three scored statistics are most of what was scored, and still not three: a missing statistic never makes a win easier."""
    from rq2lib import validation_rule
    votes = votes_of(([M, M, J, NS, NS],) * 3)
    got = validation_rule.second_reading(votes, reasons_for(votes))
    assert got["winner"] is None and got["comparable"] is True and got["wins"]["full"]["M3"] == 2
    assert got["text"].startswith(SENTENCE)


def test_second_reading_fewer_than_three_scored_is_not_comparable():
    """A version with two scored statistics reads as not comparable, names that version and the number, and gives no winner."""
    from rq2lib import validation_rule
    rows = ([M, M, M, M, M], [M, M, NS, NS, NS], [M, M, M, M, M])
    votes = votes_of(rows)
    got = validation_rule.second_reading(votes, reasons_for(votes))
    assert got["winner"] is None and got["comparable"] is False and got["n_scored"]["no_swarm"] == 2
    assert got["text"].startswith(validation_rule.NOT_COMPARABLE) and "no_swarm" in got["text"] and "2" in got["text"]


def test_second_reading_refuses_a_missing_reason_and_unknown_votes():
    """A statistic that was not scored must say why; a missing statistic or an unknown vote refuses."""
    from rq2lib import validation_rule
    votes = votes_of(([M, M, M, M, NS],) * 3)
    for reasons in ({}, {v: {"depth": ""} for v in VERSIONS}, {v: {} for v in VERSIONS}, reasons_for(votes) | {"full": {"depth": None}}):
        with pytest.raises(ValueError, match="reason"):
            validation_rule.second_reading(votes, reasons)
    gap = {v: {s: x for s, x in row.items() if s != "leaf_share"} for v, row in votes.items()}
    with pytest.raises(ValueError, match="leaf_share"):
        validation_rule.second_reading(gap, reasons_for(votes))
    odd = {v: dict(row) for v, row in votes.items()}
    odd["full"]["depth"] = "maybe"
    with pytest.raises(ValueError, match="vote"):
        validation_rule.second_reading(odd, reasons_for(votes))


# ---------------------------------------------------------------- the stamp, the gate and the purity
def test_rule_stamp():
    """The stamp is stable, changes with a constant or a line of code, and is unchanged by a docstring or a comment."""
    from rq2lib import validation_rule as rule
    assert rule.rule_stamp() == rule.rule_stamp() and re.fullmatch(r"[0-9a-f]{32}", rule.rule_stamp())
    source = RULE.read_text(encoding="utf-8")
    assert rule.rule_stamp(source) == rule.rule_stamp()
    assert rule.rule_stamp(source.replace("MIN_WINS = 3", "MIN_WINS = 2", 1)) != rule.rule_stamp()
    assert rule.rule_stamp(source.replace("SHAPE_PCT = 95.0", "SHAPE_PCT = 97.5", 1)) != rule.rule_stamp()
    assert rule.rule_stamp(source.replace("gap = abs(real - median)", "gap = abs(real - median) * 2", 1)) != rule.rule_stamp()
    redocumented = source.replace('"""The verdict of one real value', '"""A reworded sentence about the verdict of one real value', 1)
    assert redocumented != source and rule.rule_stamp(redocumented) == rule.rule_stamp()
    assert rule.rule_stamp(source + "\n# a comment\n") == rule.rule_stamp()


def test_gate(monkeypatch):
    """With SHAPE_DECISION empty require_decision refuses a network with aging and no network; with a text set it passes (the file's own state is not relied on)."""
    from rq2lib import validation_rule
    aged = SimpleNamespace(meta={"aging": ("piecewise", (0.0, 30.0), (1.0, 0.5))})
    plain = SimpleNamespace(meta={"aging": None})
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    for net in (aged, None):
        with pytest.raises(ValueError, match="D-07"):
            validation_rule.require_decision(net)
    validation_rule.require_decision(plain)
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "a decision text")
    validation_rule.require_decision(aged)
    validation_rule.require_decision(None)


def test_decision_is_recorded():
    """The owner's answer on degree shape stands in SHAPE_DECISION (D-06, D-07, D-09): dated, and naming the reference and the percentile of the constants."""
    from rq2lib import validation_rule as rule
    text = rule.SHAPE_DECISION
    assert text.strip(), "plan 08-05 has not recorded the decision"
    assert re.search(r"\b20\d\d-\d\d-\d\d\b", text), "the decision carries no date of the form YYYY-MM-DD"
    assert rule.SHAPE_REFERENCE in text, "the decision does not name the reference curve that the constant holds"
    assert f"{rule.SHAPE_PCT:g}" in text, "the decision does not name the percentile that the constant holds"
    assert "fail" in text.lower()
    module_text = RULE.read_text(encoding="utf-8")
    assert "working assumption" not in module_text.lower() and "not confirmed" not in module_text.lower(), "the rule still calls itself an assumption"


def test_gate_opens_only_with_the_decision(monkeypatch):
    """With the recorded text a net with aging passes require_decision; with the text emptied by monkeypatch it raises."""
    from rq2lib import validation_rule as rule
    aged = SimpleNamespace(meta={"aging": ("piecewise", (0.0, 30.0), (1.0, 0.5))})
    assert rule.SHAPE_DECISION, "the file's own state must hold the decision"
    rule.require_decision(aged)
    rule.require_decision(None)
    monkeypatch.setattr(rule, "SHAPE_DECISION", "")
    with pytest.raises(ValueError, match="D-07"):
        rule.require_decision(aged)


def test_rule_is_pure():
    """validation_rule imports numpy and the standard library only: no validation, ladder, load, simulator or tail fit."""
    names = set()
    tree = ast.parse(RULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names <= {"numpy", "ast", "hashlib", "pathlib"}, sorted(names)


def test_the_rule_does_not_use_the_width_of_a_band():
    """Closeness takes the real value and a median only: a wide band cannot look close (the width of a rung's own band never enters)."""
    import inspect
    from rq2lib import validation_rule
    assert list(inspect.signature(validation_rule.closeness).parameters) == ["real", "median"]
    assert list(inspect.signature(validation_rule.vote).parameters) == ["c_m3", "c_joint"]


def test_the_rule_commits_no_planning_files():
    """The prohibition list of the plan: nothing under .planning/, .claude/ or CLAUDE.md is tracked in the repo (a test of the tree, read from git)."""
    import subprocess
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    assert not [p for p in out if p.startswith((".planning/", ".claude/")) or p == "CLAUDE.md"]
