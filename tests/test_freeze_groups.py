"""Tests of the frozen group table (FIT-05, D-10, D-11, U-1): the rules in rq2lib.groupsfreeze and the freeze script.

The rule tests call the pure functions on hand-made arrays and frames and pin every boundary: licence classes under both
licence schemes, uploader types at 100 uploads and at a quantized share of 0.5, the name rule under both line schemes,
the merge-node definition, the U-1 line rule (a merge node whose official ancestors carry two lines reads mixed whatever
the distances; any other node takes its nearest official ancestor's line, equal distances read mixed, none reads unknown),
the size-class edges and the column contract of build_groups.

Run from the repo root after activating the venv:  python -m pytest tests/test_freeze_groups.py
"""
import numpy as np
import pandas as pd
import pytest

from rq2lib import groupsfreeze as gf


# ---------------------------------------------------------------- licence
LITERAL = {
    "apache-2.0": "permissive", "mit": "permissive", "bsd-3-clause": "permissive", "cc-by-4.0": "permissive",
    "llama3.1": "family", "gemma": "family", "qwen": "family", "other": "family",
    "cc-by-nc-4.0": "non_commercial", "cc-by-nc-sa-4.0": "non_commercial",
    "cc-by-sa-4.0": "rest", "cc-by-nd-4.0": "rest", "openrail": "rest", "gpl-3.0": "rest", "cc0-1.0": "rest",
    "unlicense": "rest",
}


def test_licence_classes():
    assert gf.DEFAULT_LICENCE_SCHEME == "literal"
    for raw, want in LITERAL.items():
        assert gf.licence_class(raw, "tag") == want, raw
        assert gf.licence_class(raw, "tag", "literal") == want, raw
    assert gf.licence_class("Apache-2.0", "tag") == "permissive"  # the raw tag is matched lower-cased
    assert gf.licence_class("", "no_tag") == "none"
    assert gf.licence_class("", "no_record") == "none"


def test_licence_wide():
    wide = {"cc-by-sa-4.0": "permissive", "cc0-1.0": "permissive", "unlicense": "permissive", "cc-by-nd-4.0": "rest",
            "openrail": "rest", "cc-by-nc-sa-4.0": "non_commercial"}
    for raw, want in wide.items():
        assert gf.licence_class(raw, "tag", "wide") == want, raw
    for raw, want in LITERAL.items():
        if raw not in wide:
            assert gf.licence_class(raw, "tag", "wide") == want, raw
    assert gf.licence_class("", "no_tag", "wide") == "none"
    with pytest.raises(ValueError):
        gf.licence_class("mit", "tag", "narrow")


# ---------------------------------------------------------------- uploader type
def test_uploader_boundaries():
    authors, quant = [], []

    def add(name, n, n_quant):
        authors.extend([name] * n)
        quant.extend([True] * n_quant + [False] * (n - n_quant))

    add("bulk100", 100, 0)
    add("regular99", 99, 0)
    add("single", 1, 0)
    add("half", 2, 1)  # share exactly 0.5
    add("almost", 1000, 499)  # share 0.499 is not a quantiser; 1,000 uploads make it bulk
    add("official", 1000, 1000)
    add("two", 2, 0)
    kinds, n_uploads, share = gf.uploader_types(np.array(authors, dtype=object), np.array(quant, bool), {"official"})
    first = {a: authors.index(a) for a in set(authors)}
    got = {a: (kinds[i], int(n_uploads[i])) for a, i in first.items()}
    assert got["bulk100"] == ("bulk", 100)
    assert got["regular99"] == ("regular", 99)
    assert got["single"] == ("single", 1)
    assert got["half"] == ("quantiser", 2)
    assert got["almost"] == ("bulk", 1000)
    assert got["official"] == ("official", 1000)
    assert got["two"] == ("regular", 2)
    assert share[first["half"]] == 0.5 and share[first["almost"]] == 0.499
    assert gf.BULK_MIN == 100 and gf.QUANT_SHARE_MIN == 0.5
    assert set(kinds) <= set(gf.UPLOADER_TYPES)


# ---------------------------------------------------------------- name rule
@pytest.mark.parametrize("model_id, want", [
    ("meta-llama/Llama-3.1-8B-Instruct", "instruct"), ("google/gemma-2-9b-it", "instruct"),
    ("mistralai/Mistral-7B-Instruct-v0.2", "instruct"), ("Qwen/Qwen3-8B-thinking", "instruct"),
    ("meta-llama/Llama-3.1-8B", "base"), ("google/gemma-3-27b-pt", "base"), ("Qwen/Qwen3-Embedding-0.6B", "base")])
def test_name_rule_two(model_id, want):
    assert gf.name_class(model_id, "two") == want


@pytest.mark.parametrize("model_id, want", [
    ("Qwen/Qwen3-Embedding-0.6B", "other"), ("meta-llama/Llama-Guard-3-8B", "other"), ("Qwen/Qwen3-8B", "other"),
    ("Qwen/Qwen3.5-35B-A3B", "other"), ("Qwen/Qwen3-8B-Base", "base"), ("google/gemma-3-27b-pt", "base"),
    ("Qwen/Qwen2.5-7B-Instruct-GGUF", "instruct"), ("meta-llama/Llama-3.1-8B", "base"), ("Qwen/Qwen2.5-7B", "base")])
def test_name_rule_three(model_id, want):
    assert gf.name_class(model_id, "three") == want


# ---------------------------------------------------------------- merge nodes
def test_merge_nodes():
    # 0 -> 1 merge edge; 0 -> 2 and 3 -> 2 finetune (two parents); 0 -> 3 finetune; 0 -> 4 twice (a duplicate pair)
    parent = np.array([0, 0, 3, 0, 0, 0])
    child = np.array([1, 2, 2, 3, 4, 4])
    is_merge_edge = np.array([True, False, False, False, False, False])
    is_merge, by_rel, by_parents = gf.merge_nodes(5, parent, child, is_merge_edge)
    assert is_merge.tolist() == [False, True, True, False, False]
    assert by_rel.tolist() == [False, True, False, False, False]
    assert by_parents.tolist() == [False, False, True, False, False]


# ---------------------------------------------------------------- the U-1 line rule
def graph(edges, seeds):
    """names, parent, child, merge-edge flags and the seed labels of a small graph; edges are (parent, child[, rel])."""
    names = []
    for e in edges:
        for n in e[:2]:
            if n not in names:
                names.append(n)
    for n in seeds:
        if n not in names:
            names.append(n)
    pos = {n: i for i, n in enumerate(names)}
    parent = np.array([pos[e[0]] for e in edges], dtype=np.int64)
    child = np.array([pos[e[1]] for e in edges], dtype=np.int64)
    merge = np.array([len(e) > 2 and e[2] == "merge" for e in edges], dtype=bool)
    label = np.full(len(names), "", dtype=object)
    for n, cls in seeds.items():
        label[pos[n]] = cls
    return names, pos, parent, child, merge, label


def run_lines(edges, seeds):
    names, pos, parent, child, merge, label = graph(edges, seeds)
    line, dist, counts = gf.nearest_lines(len(names), parent, child, merge, label)
    return {n: (line[i], int(dist[i])) for n, i in pos.items()}, counts


def test_nearest_lines():
    edges = [
        ("A0", "A1"), ("A1", "A2"),                                       # a chain below a base seed
        ("B0", "B1"), ("B1", "B2"),                                       # an instruct seed below a base seed
        ("C0", "CM"), ("C1", "CM"), ("CM", "T"),                          # a merge of two seeds at distance 1 and its child
        ("D0", "DM"), ("D1", "Dy"), ("Dy", "Dx"), ("Dx", "DM"), ("DM", "DC"),  # a merge at distances 1 and 3, and its child
        ("E0", "E1"), ("E1", "E2"), ("E2", "E3", "merge"),                # one merge edge from below an instruct seed
        ("F0", "Fp1"), ("F0", "Fp2"), ("Fp1", "FM"), ("Fp2", "FM"),       # a merge whose parents only descend from a base seed
        ("H1", "H2"), ("H2", "H1"),                                       # a cycle with no seed above it
    ]
    seeds = {"A0": "base", "B0": "base", "B1": "instruct", "C0": "base", "C1": "instruct", "D0": "base", "D1": "instruct",
             "E0": "base", "E1": "instruct", "F0": "base"}
    got, counts = run_lines(edges + [("U", "U2")], seeds)
    assert got["A0"] == ("base", 0) and got["A1"] == ("base", 1) and got["A2"] == ("base", 2)
    assert got["B0"] == ("base", 0)
    assert got["B1"] == ("instruct", 0)  # a seed keeps its own label although a base seed sits above it
    assert got["B2"] == ("instruct", 1)  # non-merge: the nearest official ancestor wins (instruct at 1, base at 2)
    assert got["CM"] == ("mixed", 1) and got["T"] == ("mixed", 2)
    assert got["DM"] == ("mixed", 1)  # merge: mixed whatever the distances (base 1, instruct 3)
    assert got["DC"] == ("base", 2)   # non-merge below a mixed merge: nearest official ancestor (base 2, instruct 4)
    assert got["E3"] == ("mixed", 2)  # a merge edge from the instruct seed's child: the base seed sits above the seed
    assert got["FM"] == ("base", 2)
    assert got["U"] == ("unknown", -1) and got["U2"] == ("unknown", -1)
    assert got["H1"] == ("unknown", -1) and got["H2"] == ("unknown", -1)
    assert counts["n_merge"] == 4 and counts["n_merge_by_rel"] == 1 and counts["n_merge_by_parents"] == 3
    assert counts["n_mixed_merge"] == 3        # CM, DM, E3
    assert counts["n_merge_one_line"] == 1     # FM
    assert counts["n_mixed_merge_same_parent_line"] == 1  # E3: its only parent E2 reads instruct
    assert counts["n_mixed_tie"] == 1          # T
    assert counts["n_below_mixed"] == 1        # DC
    for key in gf.LINE_CLASSES:
        assert key in counts
    assert counts["unknown"] == 4  # U, U2, H1, H2
    assert counts["mixed"] == 4    # CM, DM, E3 and the tie T
    assert "merge_resolved" not in counts


def test_nearest_lines_mixed_counts_include_the_tie():
    edges = [("C0", "CM"), ("C1", "CM"), ("CM", "T")]
    got, counts = run_lines(edges, {"C0": "base", "C1": "instruct"})
    assert got["T"] == ("mixed", 2)
    assert counts["mixed"] == 2 and counts["n_mixed_merge"] == 1 and counts["n_mixed_tie"] == 1


def test_nearest_lines_scheme_three():
    edges = [("P0", "PM"), ("O0", "PM"), ("O0", "O1"), ("O0", "QM"), ("O1", "QM"), ("I0", "I1")]
    got, counts = run_lines(edges, {"P0": "base", "O0": "other", "I0": "instruct"})
    assert got["O0"] == ("other", 0) and got["O1"] == ("other", 1)
    assert got["PM"] == ("mixed", 1)  # a merge reached by base and other
    assert got["QM"] == ("other", 1)  # both parents carry only the other line
    assert got["I1"] == ("instruct", 1)
    assert counts["n_mixed_merge"] == 1 and counts["n_merge_one_line"] == 1


def test_nearest_lines_tie_below_a_scheme_three_merge():
    edges = [("P0", "PM"), ("O0", "PM"), ("PM", "Z")]
    got, counts = run_lines(edges, {"P0": "base", "O0": "other"})
    assert got["PM"] == ("mixed", 1) and got["Z"] == ("mixed", 2)  # base and other equally near: a tie reads mixed
    assert counts["n_mixed_tie"] == 1


# ---------------------------------------------------------------- size class
def test_size_edges():
    params = np.array([999_999_999, 1e9, 2_999_999_999, 3e9, 9e9, 2e10, 4e10, np.nan], dtype=float)
    want = ["<1B", "1-3B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown"]
    assert gf.size_class(params).tolist() == want
    assert gf.SIZE_EDGES == (1e9, 3e9, 9e9, 20e9, 40e9)
    assert gf.SIZE_CLASSES == ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown")


# ---------------------------------------------------------------- build_groups
def small_inputs():
    nodes = pd.DataFrame({
        "id": ["org/Base-7B", "org/Base-7B-Instruct", "u1/child", "u1/merge", "None", "u2/lonely", "u3/moe"],
        "author": ["org", "org", "u1", "u1", "NA", "u2", "u3"],
        "families": ["Llama", "Llama", "Llama", "Llama", "", "", ""]})
    edges = pd.DataFrame({"parent": ["org/Base-7B", "org/Base-7B-Instruct", "org/Base-7B", "org/Base-7B-Instruct"],
                          "child": ["org/Base-7B-Instruct", "u1/child", "u1/merge", "u1/merge"],
                          "rel": ["finetune", "finetune", "finetune", "finetune"]})
    licences = {"org/Base-7B": "apache-2.0", "org/Base-7B-Instruct": "llama3.1", "u1/child": "", "None": "cc-by-sa-4.0",
                "u3/moe": "cc-by-nc-4.0"}
    official_df = pd.DataFrame({"id": ["org/Base-7B", "org/Base-7B-Instruct"], "family": ["Llama", "Llama"], "org": ["org", "org"],
                                "official": [True, True], "is_root": [True, False], "mirror_of": ["", ""]})
    size = pd.DataFrame({"id": ["u3/moe", "org/Base-7B", "u1/child"], "params": pd.array([30_000_000_000, 7_000_000_000, 999_999_999], dtype="Int64"),
                         "params_active": pd.array([3_000_000_000, pd.NA, pd.NA], dtype="Int64"), "is_moe": [True, False, False]})
    return nodes, edges, licences, official_df, size


def test_build_groups_columns():
    nodes, edges, licences, official_df, size = small_inputs()
    frame, counts = gf.build_groups(nodes, edges, licences, official_df, size, "two", "literal")
    assert tuple(frame.columns) == gf.GROUP_COLUMNS
    assert frame["id"].tolist() == nodes["id"].tolist()
    by_id = frame.set_index("id")
    assert by_id.loc["org/Base-7B", ["licence_class", "line", "line_seed", "line_distance", "uploader_type"]].tolist() == [
        "permissive", "base", True, 0, "official"]
    assert by_id.loc["org/Base-7B-Instruct", "line"] == "instruct"
    assert by_id.loc["u1/child", "line"] == "instruct" and by_id.loc["u1/child", "licence_source"] == "no_tag"
    assert by_id.loc["u1/merge", "line"] == "mixed"
    assert by_id.loc["None", "licence_source"] == "tag" and by_id.loc["None", "licence_class"] == "rest"
    assert by_id.loc["u2/lonely", "licence_source"] == "no_record" and by_id.loc["u2/lonely", "licence_class"] == "none"
    assert by_id.loc["u2/lonely", "line"] == "unknown" and by_id.loc["u2/lonely", "line_distance"] == -1
    assert by_id.loc["u2/lonely", "size_class"] == "unknown"
    assert by_id.loc["u1/child", "size_class"] == "<1B"
    assert by_id.loc["u3/moe", "size_class"] == "20-40B" and by_id.loc["u3/moe", "size_class_active"] == "3-9B"
    assert bool(by_id.loc["u3/moe", "is_moe"]) is True
    assert by_id.loc["org/Base-7B", "size_class_active"] == "3-9B"
    wide, _ = gf.build_groups(nodes, edges, licences, official_df, size, "two", "wide")
    assert wide.set_index("id").loc["None", "licence_class"] == "permissive"
    for group, keys in (("licence_class", gf.LICENCE_CLASSES), ("licence_source", gf.LICENCE_SOURCES),
                        ("uploader_type", gf.UPLOADER_TYPES), ("line", gf.LINE_CLASSES), ("size_class", gf.SIZE_CLASSES)):
        assert set(counts[group]) == set(keys)  # every class key is present, zero counts included
        assert sum(counts[group].values()) == len(nodes)
    assert counts["lines"]["n_merge"] == 1
