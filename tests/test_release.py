"""Tests for rq2_growth/rq2lib/release.py, the release study of plan 07-06 (AGE-04; D-10, D-11).

Task 1 part, written before any share or gap exists: the generation table, the rule that picks the release pairs, the frozen list
RELEASE_PAIRS and the event definition. The constants of the rule and the eleven pairs are written out here independently of the
module, so a change of either one fails a test and the change is a logged deviation (T-07-10). Names are matched by anchored
patterns; the parametrised lookalike tests (T-07-11) cover the names that must stay out of a generation.

Run from the repo root after activating the venv:  python -m pytest tests/test_release.py -m "not data and not slow"
"""
import re

import numpy as np
import pandas as pd
import pytest

import sim_helpers

SECOND = {"2023-07": 1688169600, "2024-04": 1711929600, "2024-06": 1717200000, "2024-07": 1719792000, "2024-09": 1725148800}

FROZEN_PAIRS = (
    ("Llama", "Llama 2", "Llama 3"), ("Llama", "Llama 3", "Llama 3.1"),
    ("Qwen", "Qwen 1.5", "Qwen 2"), ("Qwen", "Qwen 2", "Qwen 2.5"), ("Qwen", "Qwen 2.5", "Qwen 3"), ("Qwen", "Qwen 3", "Qwen 3.5"),
    ("Gemma", "Gemma 1", "Gemma 2"), ("Gemma", "Gemma 2", "Gemma 3"), ("Gemma", "Gemma 3", "Gemma 4"),
    ("Mistral", "Mistral 7B v0.1", "Mistral 7B v0.2"), ("Mistral", "Mistral 7B v0.2", "Mistral 7B v0.3"),
)


# ---------------------------------------------------------------- the generation of a name
@pytest.mark.parametrize("name,label", [
    ("Meta-Llama-3-8B", "Llama 3"),
    ("Llama-3-8B", "Llama 3"),
    ("Llama-3.1-8B-Instruct", "Llama 3.1"),
    ("Meta-Llama-3.1-8B", "Llama 3.1"),
    ("Llama-3.2-1B", "Llama 3.2"),
    ("Llama-3.3-70B-Instruct", "Llama 3.3"),
    ("Llama-4-Scout-17B-16E", "Llama 4"),
    ("Llama-2-7b-chat-hf", "Llama 2"),
    ("Qwen2.5-7B", "Qwen 2.5"),
    ("Qwen2-7B-Instruct", "Qwen 2"),
    ("Qwen1.5-7B-Chat", "Qwen 1.5"),
    ("Qwen-7B-Chat", "Qwen 1"),
    ("Qwen-1_8B", "Qwen 1"),
    ("Qwen3-8B", "Qwen 3"),
    ("Qwen3.5-9B", "Qwen 3.5"),
    ("gemma-2b", "Gemma 1"),
    ("gemma-1.1-7b-it", "Gemma 1"),
    ("gemma-2-9b", "Gemma 2"),
    ("gemma-3-12b-it", "Gemma 3"),
    ("gemma-4-31B-it", "Gemma 4"),
    ("Mistral-7B-v0.1", "Mistral 7B v0.1"),
    ("Mistral-7B-Instruct-v0.2", "Mistral 7B v0.2"),
    ("Mistral-7B-Instruct-v0.3", "Mistral 7B v0.3"),
    ("Mixtral-8x7B-v0.1", "Mistral Mixtral"),
    ("Mistral-Nemo-Instruct-2407", "Mistral Nemo"),
    ("Mistral-Small-3.1-24B-Instruct-2503", "Mistral Small 3"),
    ("Ministral-3-8B-Instruct-2512", "Mistral Ministral 3"),
])
def test_generation_of(name, label):
    """A repo name (without the account) of a general line gives its generation label."""
    from rq2lib import release
    assert release.generation_of(name) == label


@pytest.mark.parametrize("name", [
    "Llama-3.2-11B-Vision", "Llama-3.2-90B-Vision-Instruct", "Qwen2.5-Coder-7B", "Qwen2-VL-7B", "Qwen2.5-Math-7B", "Qwen2-Audio-7B",
    "Qwen2.5-Omni-7B", "Qwen3-Embedding-4B", "Qwen3-Reranker-8B", "Qwen3-ASR-1.7B", "Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-Next-80B-A3B-Instruct",
    "Qwen3-ForcedAligner-0.6B", "Qwen3-VL-8B-Instruct", "Qwen3-Coder-Next", "gemma-3n-E4B", "gemma-3n-E2B-it",
])
def test_specialised_names_are_in_no_generation(name):
    """Coder, Math, VL, Vision, Audio, Omni, Embedding, Reranker, Guard, Image, ASR, TTS, Forced, Next and 3n names are in no generation."""
    from rq2lib import release
    assert release.generation_of(name) is None


@pytest.mark.parametrize("name", [
    "CodeLlama-7b-hf", "Llama-Guard-3-8B", "LlamaGuard-7b", "Meta-Llama-Guard-2-8B", "Prompt-Guard-86M", "CodeQwen1.5-7B", "QwQ-32B",
    "Qwen-Image-Edit", "Qwen-VL-Chat", "Qwen3Guard-Gen-8B", "Qwen3___5-4B", "SAE-Res-Qwen3-8B-Base-W64K-L0_100", "WorldPM-72B",
    "datagemma-rag-27b-it", "medgemma-4b-it", "shieldgemma-2-4b-it", "Mistral-Large-Instruct-2407", "Codestral-22B-v0.1", "Mathstral-7B-v0.1",
    "Pixtral-12B-2409", "Mistral-Small-Instruct-2409", "Mistral-7B-v0.1-extra-suffix-mistral-7b-v0.1", "xLlama-3.1-8B", "my-Qwen2.5-7B",
])
def test_lookalike_names_are_in_no_generation(name):
    """Anchored patterns: a name that only contains or resembles a general-line name is in no generation (T-07-11)."""
    from rq2lib import release
    assert release.generation_of(name) is None


def test_every_official_name_has_at_most_one_generation():
    """On the frozen official list no repo name matches two patterns of the table, and a matched name belongs to its own family."""
    from rq2lib import official, release
    frame, _ = official.read_official()
    frame = frame[frame["official"]]
    for _, row in frame.iterrows():
        name = row["id"].split("/", 1)[1]
        hits = [(f, g) for f, g, pattern in release.GENERATIONS if re.search(pattern, name) and not release.SPECIALISED.search(name)]
        assert len(hits) <= 1, (row["id"], hits)
        label = release.generation_of(name)
        assert (label is None) == (not hits), row["id"]
        assert label is None or label.split(" ", 1)[0] == row["family"], row["id"]


# ---------------------------------------------------------------- the rule and the frozen list
def test_rule_constants():
    """The thresholds, the eleven pairs, the two detailed pairs and the four matched-base pairs are the values of the design."""
    from rq2lib import release
    assert release.MIN_CHILDREN == 1000
    assert release.MIN_MONTHS_APART == 3
    assert release.WINDOW_MONTHS == 6
    assert tuple(release.RELEASE_PAIRS) == FROZEN_PAIRS
    assert len(set(release.RELEASE_PAIRS)) == 11
    assert tuple(release.DETAIL_PAIRS) == (("Llama", "Llama 3", "Llama 3.1"), ("Qwen", "Qwen 2", "Qwen 2.5"))
    assert dict(release.BASE_RELEASE) == {
        "Llama-3.1-8B": ("Llama", "Llama 3", "Llama 3.1"), "Qwen2.5-7B": ("Qwen", "Qwen 2", "Qwen 2.5"),
        "Gemma-2-9B": ("Gemma", "Gemma 1", "Gemma 2"), "Mistral-7B": ("Mistral", "Mistral 7B v0.1", "Mistral 7B v0.2")}
    assert len(release.BASE_RELEASE) == 4
    for pair in release.DETAIL_PAIRS:
        assert pair in release.RELEASE_PAIRS
    for _, pair in release.BASE_RELEASE:
        assert pair in release.RELEASE_PAIRS
    assert release.LAST_MONTH == "2026-10"  # the last complete month of the window (events.WINDOW_END is 2026-11-01)


def test_generation_table_is_ordered_by_family():
    """GENERATIONS lists Llama, Qwen, Gemma and Mistral in that order, each family's generations in release order."""
    from rq2lib import release
    by_family = {}
    for family, generation, pattern in release.GENERATIONS:
        by_family.setdefault(family, []).append(generation)
        re.compile(pattern)
    assert list(by_family) == ["Llama", "Qwen", "Gemma", "Mistral"]
    assert by_family["Llama"] == ["2", "3", "3.1", "3.2", "3.3", "4"]
    assert by_family["Qwen"] == ["1", "1.5", "2", "2.5", "3", "3.5", "3.6", "3.8"]
    assert by_family["Gemma"] == ["1", "2", "3", "4"]
    assert by_family["Mistral"] == ["7B v0.1", "7B v0.2", "7B v0.3", "Mixtral", "Nemo", "Small 3", "Ministral 3"]


def table(rows):
    """A generation table from (family, generation label, children, event month text) tuples."""
    return pd.DataFrame(rows, columns=["family", "generation", "children", "event_month"])


def test_release_pairs_rule():
    """Too small a generation is skipped, a successor 2 months later and one 5 months before the window end give no pair."""
    from rq2lib import release
    hand = table([
        ("Llama", "Llama 2", 5000, "2023-07"), ("Llama", "Llama 3", 3000, "2024-04"), ("Llama", "Llama 3.1", 200, "2024-07"),
        ("Llama", "Llama 3.2", 2000, "2024-06"),                                  # 2 months after Llama 3: no pair
        ("Qwen", "Qwen 2", 2000, "2024-06"), ("Qwen", "Qwen 2.5", 3000, "2024-09"),  # 3 months apart: a pair
        ("Qwen", "Qwen 3", 4000, "2025-01"),                                       # 4 months after 2.5, 6 months before the end
        ("Qwen", "Qwen 3.5", 4000, "2025-12"),                                     # inside the last 6 months: no pair
        ("Gemma", "Gemma 1", 2500, "2024-02"), ("Gemma", "Gemma 2", 2500, "2024-06"),   # 4 apart, 12 months before the end
        ("Mistral", "Mistral 7B v0.1", 9000, "2023-09"),                            # alone in its family: no pair
    ])
    pairs = release.release_pairs(hand, last_month="2025-12")
    assert pairs == [("Llama", "Llama 2", "Llama 3"), ("Qwen", "Qwen 2", "Qwen 2.5"), ("Qwen", "Qwen 2.5", "Qwen 3"),
                     ("Gemma", "Gemma 1", "Gemma 2")]
    # the window rule alone: an event exactly 6 months before the last complete month passes, 5 months before does not
    edge = table([("Gemma", "Gemma 1", 2000, "2024-01"), ("Gemma", "Gemma 2", 2000, "2025-06")])
    assert release.release_pairs(edge, last_month="2025-12") == [("Gemma", "Gemma 1", "Gemma 2")]
    assert release.release_pairs(edge, last_month="2025-11") == []
    # the size rule alone: 999 children is too small, 1000 is enough
    size = table([("Gemma", "Gemma 1", 999, "2024-01"), ("Gemma", "Gemma 2", 5000, "2024-08")])
    assert release.release_pairs(size, last_month="2026-10") == []
    size.loc[0, "children"] = 1000
    assert release.release_pairs(size, last_month="2026-10") == [("Gemma", "Gemma 1", "Gemma 2")]
    # the distance rule alone: 2 months is too close, 3 is enough
    near = table([("Gemma", "Gemma 1", 5000, "2024-01"), ("Gemma", "Gemma 2", 5000, "2024-03")])
    assert release.release_pairs(near, last_month="2026-10") == []
    near.loc[1, "event_month"] = "2024-04"
    assert release.release_pairs(near, last_month="2026-10") == [("Gemma", "Gemma 1", "Gemma 2")]


def test_release_pairs_ignores_a_generation_without_an_event():
    """A generation without a child from another account (empty event month) cannot be paired."""
    from rq2lib import release
    hand = table([("Gemma", "Gemma 1", 5000, "2024-01"), ("Gemma", "Gemma 2", 5000, "")])
    assert release.release_pairs(hand, last_month="2026-10") == []


def test_generation_ids_use_official_models_only():
    """generation_ids groups the official ids of the table by generation; a community model of a general name stays out."""
    from rq2lib import release
    frame = pd.DataFrame({
        "id": ["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-Coder-7B", "someone/Qwen2.5-7B", "Qwen/Qwen2-7B", "meta-llama/Llama-3.1-8B"],
        "family": ["Qwen", "Qwen", "Qwen", "Qwen", "Llama"], "org": ["Qwen", "Qwen", "Qwen", "Qwen", "meta-llama"],
        "official": [True, True, False, True, True], "is_root": [True, True, False, True, True], "mirror_of": ["", "", "Qwen/Qwen2.5-7B", "", ""]})
    ids = release.generation_ids(frame)
    assert ids["Qwen 2.5"] == ["Qwen/Qwen2.5-7B"] and ids["Qwen 2"] == ["Qwen/Qwen2-7B"] and ids["Llama 3.1"] == ["meta-llama/Llama-3.1-8B"]
    assert all("Coder" not in i for group in ids.values() for i in group)
    assert all(group for group in ids.values())  # a generation without a model has no key


# ---------------------------------------------------------------- the event
def event_net():
    """A tiny net: a generation of two Qwen models, children of the publisher's own account first, an outside child later."""
    nodes = [("Qwen/a", SECOND["2023-07"], "Qwen", "Qwen", False), ("Qwen/b", SECOND["2023-07"], "Qwen", "Qwen", False),
             ("Qwen/own1", SECOND["2024-04"], "Qwen", "Qwen", False), ("Qwen/own2", SECOND["2024-06"], "Qwen", "Qwen", False),
             ("user/c1", SECOND["2024-07"], "Qwen", "user", False), ("user/c2", SECOND["2024-09"], "Qwen", "other", False),
             ("user/undated", None, "Qwen", "undated-user", False), ("Qwen/elsewhere", SECOND["2023-07"], "Qwen", "Qwen", False),
             ("user/early", SECOND["2024-04"], "Qwen", "early-user", False)]
    edges = [("Qwen/a", "Qwen/own1", "finetune"), ("Qwen/b", "Qwen/own2", "finetune"), ("Qwen/a", "user/c1", "finetune"),
             ("Qwen/b", "user/c2", "finetune"), ("Qwen/a", "user/undated", "finetune"), ("Qwen/elsewhere", "user/early", "finetune")]
    return sim_helpers.make_net(nodes, edges)


def test_event_month_needs_another_account():
    """A child of the publisher's own account does not start the event; the first outside child does, and a model outside the generation does not count."""
    from rq2lib import release
    net = event_net()
    nodes = net.index_of(np.array(["Qwen/a", "Qwen/b"], dtype=object))
    got = release.event_month(net, nodes, "Qwen")
    assert got == 2024 * 12 - 1970 * 12 + 6   # 2024-07: the own children of 2024-04 and 2024-06 are skipped
    assert release.month_text(got) == "2024-07"
    # the same models with another publisher name: their own children are now outside children
    assert release.month_text(release.event_month(net, nodes, "someone-else")) == "2024-04"
    # a generation without any outside child has no event
    own_only = net.index_of(np.array(["Qwen/b"], dtype=object))
    assert release.month_text(release.event_month(net, own_only, "Qwen")) == "2024-09"
    assert release.event_month(net, np.array([], dtype=np.int64), "Qwen") is None
    only_own = net.index_of(np.array(["Qwen/elsewhere"], dtype=object))
    assert release.month_text(release.event_month(net, only_own, "Qwen")) == "2024-04"


def test_event_month_ignores_undated_children_and_gives_none_without_an_outside_child():
    """An undated child cannot start the event; a generation whose children are all the publisher's own has none."""
    from rq2lib import release
    nodes = [("Qwen/a", SECOND["2023-07"], "Qwen", "Qwen", False), ("Qwen/own", SECOND["2024-04"], "Qwen", "Qwen", False),
             ("user/undated", None, "Qwen", "undated-user", False)]
    net = sim_helpers.make_net(nodes, [("Qwen/a", "Qwen/own", "finetune"), ("Qwen/a", "user/undated", "finetune")])
    assert release.event_month(net, net.index_of(np.array(["Qwen/a"], dtype=object)), "Qwen") is None


# ================================================================ Task 2: observed and predicted shares, the gap (D-11)
# The helpers below build the arrays that release.study_data reads (the age pieces and counted hits of one net) by hand, so that a
# test can compute the prediction with a pencil. SPEC is a two-bin curve: 1 for the first 30 days, 0.25 after.
SPEC = ("piecewise", (0.0, 30.0), (1.0, 0.25))
MONTHS = [650, 651, 652, 653]            # four calendar months (months since 1970-01); the last one has no exposure at all


def hand_study(a=0.5, beta=1.0):
    """study_data of a hand family of four nodes (node 3 is a delayed parent) in four calendar months, and the pieces by hand."""
    from rq2lib import release
    ages = {"node": np.array([0, 0, 0, 1, 1, 1, 2, 2, 3]), "calendar_month": np.array([0, 0, 1, 0, 1, 1, 1, 2, 0]),
            "age_bin": np.array([0, 1, 1, 0, 0, 1, 0, 0, 0]), "k": np.array([0, 0, 2, 3, 3, 4, 0, 1, 0]),
            "seconds": np.array([100, 50, 200, 150, 100, 100, 300, 100, 999]), "n_bins": 2, "calendar_months": np.array(MONTHS),
            "hit_calendar_month": np.array([0, 0, 1, 1, 2, 0])}
    ctx = {"hit_parent": np.array([0, 1, 1, 2, 2, 3]), "hit_uploader": np.array([0, 1, 1, 2, 2, 3]), "n_nodes": 4}
    rep = {"delayed": np.array([False, False, False, True])}
    point = {"a": a, "beta": beta, "spec": SPEC}
    return release.study_data(ages, ctx, rep, point, np.ones(4, bool)), ages


def test_predicted_shares_sum_to_one():
    """Over all models of a family the predicted shares sum to 1 in every month with exposure; a month without exposure gives NaN."""
    from rq2lib import release
    study, _ = hand_study()
    total = np.zeros(4)
    for node in range(3):
        mask = np.zeros(4, bool)
        mask[node] = True
        total = total + release.point_series(study, mask)["predicted"]
    assert np.allclose(total[:3], 1.0, atol=1e-12)
    assert np.isnan(total[3])
    one = np.zeros(4, bool)
    one[0] = True
    assert np.isnan(release.point_series(study, one)["observed"][3])  # no hit in the month: the observed share is undefined too


def test_delayed_parents_leave_the_prediction_and_the_hits():
    """The delayed parent's exposure and hit are not in the shares; coverage is the dated share of the family's hits."""
    from rq2lib import release
    study, _ = hand_study()
    assert 3 not in set(study["node"].tolist()) and 3 not in set(study["hit_parent"].tolist())
    series = release.point_series(study, np.array([True, True, True, False]))
    assert series["n_hits_family"].tolist() == [2.0, 2.0, 1.0, 0.0]
    assert series["coverage"][0] == pytest.approx(2 / 3) and series["coverage"][1] == 1.0   # month 0 holds the delayed parent's hit
    assert np.isnan(series["coverage"][3])


@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_share_hand_example(beta):
    """Two models of hand-set age and child count: the predicted share is the pencil value, each piece with the value of its own age bin."""
    from rq2lib import release
    a = 0.5
    study, _ = hand_study(a=a, beta=beta)
    w0 = (0 + a) ** beta * 1.0 * 100 + (0 + a) ** beta * 0.25 * 50        # node 0 in month 0: bins 0 and 1
    w1 = (3 + a) ** beta * 1.0 * 150                                       # node 1 in month 0: bin 0
    mask = np.array([True, False, False, False])
    got = release.point_series(study, mask)
    assert got["predicted"][0] == pytest.approx(w0 / (w0 + w1), rel=1e-12)
    month1 = (0.5 + 0) ** 0  # month 1 holds node 0 (bin 1, k 2), node 1 (bin 0, k 3 and bin 1, k 4) and node 2 (bin 0, k 0)
    w0m = (2 + a) ** beta * 0.25 * 200
    w1m = (3 + a) ** beta * 1.0 * 100 + (4 + a) ** beta * 0.25 * 100
    w2m = (0 + a) ** beta * 1.0 * 300
    assert got["predicted"][1] == pytest.approx(w0m / (w0m + w1m + w2m), rel=1e-12)
    assert got["observed"][0] == pytest.approx(1 / 2) and got["observed"][1] == pytest.approx(0 / 2) and month1 == 1
    assert got["gap"][0] == pytest.approx(got["observed"][0] - got["predicted"][0])


def test_effect_is_relative_to_before():
    """The pre-event mean effect is 0 by construction; a NaN month stays NaN; no finite month before the event gives no effect."""
    from rq2lib import release
    rng = np.random.default_rng(3)
    gap = rng.normal(0.02, 0.05, release.N_REL)
    gap[2] = np.nan
    effect = release.relative_effect(gap)
    assert abs(np.nanmean(effect[:release.WINDOW_MONTHS])) < 1e-15
    assert np.isnan(effect[2])
    assert np.allclose(effect[release.WINDOW_MONTHS:] - gap[release.WINDOW_MONTHS:], -np.nanmean(gap[:release.WINDOW_MONTHS]))
    gap[:release.WINDOW_MONTHS] = np.nan
    assert np.isnan(release.relative_effect(gap)).all()


def test_rel_slice_cuts_thirteen_months_and_pads_outside_the_window():
    """rel_slice reads months -6..+6 around the event index and gives NaN for a month outside the series."""
    from rq2lib import release
    series = np.arange(10, dtype=float)
    got = release.rel_slice(series, 3)
    assert len(got) == 13 and np.isnan(got[:3]).all() and got[3:10].tolist() == [0, 1, 2, 3, 4, 5, 6] and got[10:].tolist() == [7, 8, 9]
    assert np.isnan(release.rel_slice(series, 40)).all()


def test_replicates_with_unit_weights_give_the_point_and_none_gives_nan_limits():
    """A replicate with every weight 1 reproduces the point effect; with no replicate the limits are NaN."""
    from rq2lib import release
    study, _ = hand_study()
    side = {"mask": np.array([True, False, False, False]), "event_index": 2}
    ones = [(np.ones(4), np.ones(4)) for _ in range(3)]
    got = release.run_sides(study, [side], ones)[0]
    assert np.allclose(got["lo"], got["effect"], equal_nan=True) and np.allclose(got["hi"], got["effect"], equal_nan=True)
    assert np.allclose(got["gap"][release.WINDOW_MONTHS:release.WINDOW_MONTHS + 2], release.point_series(study, side["mask"])["gap"][2:4], equal_nan=True)
    none = release.run_sides(study, [side], [])[0]
    assert np.isnan(none["lo"]).all() and np.isnan(none["hi"]).all() and np.isfinite(none["observed"]).any()


# ---------------------------------------------------------------- a network grown from the prediction's own rule
def chain(net, start, end, edges_days, point, family=None):
    """The study data of a net: replay, age pieces at edges_days, counted hits; the whole net is one family unless a mask is given."""
    from rq2lib import agekernel, bootstrap, events, exposure, release
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    ages = agekernel.age_pieces(net, rep, bounds, months, edges_days=edges_days)
    ctx = bootstrap.net_context(net, rep, bounds, months, "no_swarm", "release_test", pieces=ages)
    in_family = np.ones(net.n_nodes, bool) if family is None else family
    return release.study_data(ages, ctx, rep, point, in_family), months, rep, ages, ctx


NULL_EDGES, NULL_VALUES = (0.0, 7.0, 30.0, 90.0), (1.0, 0.6, 0.3, 0.1)  # the aging the prediction assumes
CALIBRATION_SEEDS = tuple(range(11, 21))  # ten networks grown from the prediction's own rule, none of them the seed that is tested


def grown_post_gaps(truth_values, seed):
    """{generation: mean gap over the post-event months} of a network grown with aging `truth_values` and predicted with NULL_VALUES.

    The generations are chosen without looking at the attachments: the old one is every node that entered before the event month, the new
    one every node that entered from it on, and a third of all nodes is a control. truth_values == NULL_VALUES grows the network from the
    very (a, beta, aging) the prediction uses, so there is no effect; another aging plants one.
    """
    import load
    from rq2lib import aging_sim, release
    point = {"a": 0.5, "beta": 1.0, "spec": ("piecewise", NULL_EDGES, NULL_VALUES)}
    truth = dict(point, spec=("piecewise", NULL_EDGES, truth_values))
    n_roots, n_slots, span = 5, 24000, 20 * 30 * 86400
    sec = 1 + (np.arange(n_slots, dtype=np.int64) * span) // n_slots
    schedule = load.Schedule(np.zeros(n_roots, np.int64), sec, meta={"source": "test"})
    net = aging_sim.simulate_aged(schedule, truth, None, ("release_no_effect", seed))
    start = int(load.month_start_sec(int(load.month_of(1))))
    end = int(load.month_start_sec(int(load.month_of(span)) + 1))
    study, months, rep, ages, ctx = chain(net, start, end, NULL_EDGES[1:], point)
    event = 9                                    # calendar index of the event month (the tenth month of the window)
    cut = int(ages["calendar_months"][event])
    old = np.asarray(rep["entry_sec"], np.int64) < int(load.month_start_sec(cut))
    out = {}
    for name, mask in (("old", old), ("new", ~old), ("third", (np.arange(net.n_nodes) % 3) == 0)):
        series = release.point_series(study, mask)
        post = release.rel_slice(series["gap"], event)[release.WINDOW_MONTHS:]
        post = post[np.isfinite(post)]
        assert len(post) >= 6, name
        out[name] = float(post.mean())
    return out


@pytest.fixture(scope="module")
def no_effect_band():
    """3 x the standard deviation of the mean gap over ten networks grown with no effect, per generation.

    The mean is not taken to be 0, so a bias of the estimator (the same in every network) is not absorbed into the band: it moves the
    mean of the tested network away from 0 and out of the band. The monthly gaps of one network are not independent (they share one
    history), so the standard error of one network's own months understates the spread of its mean; the spread over independent
    networks does not.
    """
    means = [grown_post_gaps(NULL_VALUES, seed) for seed in CALIBRATION_SEEDS]
    return {name: 3 * float(np.std([m[name] for m in means], ddof=1)) for name in ("old", "new", "third")}


def test_no_effect_gives_no_gap(no_effect_band):
    """On a network grown from the very (a, beta, aging) the prediction uses, the mean gap of each generation after the event is inside the
    band that ten other such networks give (3 x the standard deviation of their mean gaps, about 0.02 in share)."""
    got = grown_post_gaps(NULL_VALUES, 1)
    for name, mean in got.items():
        assert 0 < no_effect_band[name] and abs(mean) <= no_effect_band[name], (name, mean, no_effect_band[name])


MIN_PLANTED_GAP = 0.1  # the planted agings below give gaps of about 0.17 to 0.18 in share; a gap under 0.1 would be a missed effect


@pytest.mark.parametrize("truth, sign", [((1.0, 0.3, 0.1, 0.02), 1), ((1.0, 0.6, 0.3, 0.5), -1)], ids=["steeper_aging", "flatter_oldest_bin"])
def test_a_planted_effect_gives_a_gap(no_effect_band, truth, sign):
    """Positive control: a network grown with another aging than the prediction assumes has a gap of the right sign, far outside the band.

    sign is the sign of the gap of the new generation: steeper aging gives it more of the attachments than predicted (and the old one
    fewer); an oldest bin that does not fall gives the old generation more. The gap has to be outside the no-effect band (three times
    it) and at least MIN_PLANTED_GAP, so an estimator that returns 0 whatever the data are cannot pass with a band of 0 either.
    """
    got = grown_post_gaps(truth, 1)
    least = {name: max(3 * no_effect_band[name], MIN_PLANTED_GAP) for name in ("old", "new")}
    assert sign * got["new"] >= least["new"], (got, no_effect_band)
    assert -sign * got["old"] >= least["old"], (got, no_effect_band)
    assert abs(got["third"]) <= no_effect_band["third"], got  # a third of all nodes is not a generation: its gap stays small


# ---------------------------------------------------------------- the sides of a study, on a hand network
IDS = {"Llama 3": ["meta-llama/Llama-3-8B"], "Llama 3.1": ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"]}


def day(month, d):
    import datetime
    return int(datetime.datetime(2024, month, d, tzinfo=datetime.timezone.utc).timestamp())


def llama_net():
    """Llama 3 (January), the Llama 3.1 base (April) and its instruct model (April, the base's own child), and ten outside children."""
    nodes = [("meta-llama/Llama-3-8B", day(1, 10), "Llama", "meta-llama", False),
             ("meta-llama/Llama-3.1-8B", day(4, 5), "Llama", "meta-llama", False),
             ("meta-llama/Llama-3.1-8B-Instruct", day(4, 20), "Llama", "meta-llama", False)]
    edges = [("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", "finetune")]
    plan = [("meta-llama/Llama-3-8B", 2, 3), ("meta-llama/Llama-3-8B", 2, 20), ("meta-llama/Llama-3-8B", 3, 5),
            ("meta-llama/Llama-3-8B", 3, 25), ("meta-llama/Llama-3.1-8B", 5, 2), ("meta-llama/Llama-3.1-8B", 5, 9),
            ("meta-llama/Llama-3.1-8B-Instruct", 5, 15), ("meta-llama/Llama-3.1-8B-Instruct", 6, 1),
            ("meta-llama/Llama-3-8B", 6, 10), ("meta-llama/Llama-3-8B", 6, 12)]
    for i, (parent, month, d) in enumerate(plan):
        nodes.append((f"user{i}/child", day(month, d), "Llama", f"user{i}", False))
        edges.append((parent, f"user{i}/child", "finetune"))
    return sim_helpers.make_net(nodes, edges)


def test_base_rows():
    """A base side counts the children of the base and the instruct model only, predicts 0 before either is in the pool, and a base
    of a pair outside DETAIL_PAIRS gets base rows and no old or new rows."""
    import load
    from rq2lib import release
    net = llama_net()
    pair = release.DETAIL_PAIRS[0]
    got = release.sides_for(net, IDS, {"Llama 3": 3, "Llama 3.1": 1}, [pair], base_release=(release.BASE_RELEASE[0],))
    assert [(s["pair"], s["side"]) for s in got] == [(pair, "old"), (pair, "new"), (pair, "base:Llama-3.1-8B")]
    old, new, base = got
    assert net.ids[old["mask"]].tolist() == ["meta-llama/Llama-3-8B"]
    assert sorted(net.ids[new["mask"]].tolist()) == sorted(IDS["Llama 3.1"])
    assert sorted(net.ids[base["mask"]].tolist()) == sorted(IDS["Llama 3.1"])   # the base and its paired instruct model
    assert old["event"] == new["event"] == base["event"] == 1                   # the event of the newer generation
    start = int(load.month_start_sec(2024 * 12 - 1970 * 12))
    end = int(load.month_start_sec(2024 * 12 - 1970 * 12 + 7))
    study, months, rep, ages, ctx = chain(net, start, end, (30.0,), {"a": 1.0, "beta": 1.0, "spec": SPEC})
    series = release.point_series(study, base["mask"])
    assert series["predicted"][:3].tolist() == [0.0, 0.0, 0.0]                  # January to March: neither model is in the pool yet
    assert series["observed"][1:3].tolist() == [0.0, 0.0] and np.isnan(series["observed"][0])   # no hit at all in January
    assert series["n_hits"].sum() == 5 and series["n_hits_family"].sum() == 11   # five children of the two models, eleven edges in the family
    assert (series["predicted"][3:] > 0).all()
    gemma = sim_helpers.make_net([("google/gemma-7b", day(1, 1), "Gemma", "google", False), ("google/gemma-2-9b", day(3, 1), "Gemma", "google", False),
                                  ("google/gemma-2-9b-it", day(3, 2), "Gemma", "google", False)], [])
    only = release.sides_for(gemma, {}, {"Gemma 2": 5}, [], base_release=(release.BASE_RELEASE[2],))
    assert [(s["pair"], s["side"]) for s in only] == [(release.BASE_RELEASE[2][1], "base:Gemma-2-9B")]   # base rows, no old or new rows


def test_sides_name_a_missing_base():
    """A matched base that is not in the net stops the study with a message naming it."""
    from rq2lib import release
    with pytest.raises(ValueError, match="gemma-2-9b"):
        release.sides_for(llama_net(), {}, {"Gemma 2": 5}, [], base_release=(release.BASE_RELEASE[2],))


def test_generation_rows_count_children_and_events():
    """One row per generation of the table: models in the net, children (out-degree), the event month text and whether it qualifies."""
    from rq2lib import release
    rows = release.generation_rows(llama_net(), IDS, "no_swarm")
    frame = pd.DataFrame(rows)
    assert list(frame.columns) == ["version", "family", "generation", "n_models", "children", "event_month", "qualifies"]
    assert len(frame) == len(release.GENERATIONS)
    llama3 = frame[frame["generation"] == "Llama 3"].iloc[0]
    assert (llama3["n_models"], llama3["children"], llama3["event_month"], llama3["qualifies"]) == (1, 6, "2024-02", False)
    llama31 = frame[frame["generation"] == "Llama 3.1"].iloc[0]
    assert (llama31["n_models"], llama31["children"], llama31["event_month"]) == (2, 5, "2024-05")   # the base's child instruct is the publisher's own
    qwen = frame[frame["generation"] == "Qwen 2"].iloc[0]
    assert (qwen["n_models"], qwen["children"], qwen["event_month"]) == (0, 0, "")
    assert (frame["version"] == "no_swarm").all() and set(frame["family"]) == {"Llama", "Qwen", "Gemma", "Mistral"}
