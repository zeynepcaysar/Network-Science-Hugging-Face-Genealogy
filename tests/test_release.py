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
