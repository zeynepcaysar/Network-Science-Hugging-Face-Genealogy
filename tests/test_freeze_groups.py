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


# Scheme three after the change-rules answer of 2026-12-09: every official Qwen3.x release without an instruct, base or
# other token is a post-trained hybrid (other), quantised and format copies included; QwQ, Magistral and Devstral are
# post-trained named releases (instruct). Scheme two stays D-10 as locked.
QWEN3_OTHER = [
    "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8", "Qwen/Qwen3-8B-GGUF", "Qwen/Qwen3-32B-AWQ", "Qwen/Qwen3-8B-MLX-4bit",
    "Qwen/Qwen3-235B-A22B-GPTQ-Int4", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.6-27B-FP8", "Qwen/Qwen3.6-27B-MTP", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8",
    "Qwen/Qwen3.12-7B"]
POST_TRAINED_INSTRUCT = [
    "Qwen/QwQ-32B", "Qwen/QwQ-32B-GGUF", "Qwen/QwQ-32B-AWQ", "Qwen/QwQ-32B-Preview", "mistralai/Magistral-Small-2506",
    "mistralai/Magistral-Small-2506_gguf", "mistralai/Magistral-Small-2509-GGUF", "mistralai/Devstral-Small-2505",
    "mistralai/Devstral-Small-2507_gguf"]
SCHEME_THREE_UNCHANGED = {
    "Qwen/Qwen3-8B-Base": "base", "Qwen/Qwen3.5-9B-Base": "base", "Qwen/Qwen3-Coder-Next-Base": "base",
    "Qwen/Qwen3-8B-Instruct": "instruct", "Qwen/Qwen3-4B-Thinking-2507": "instruct", "Qwen/Qwen3-Embedding-0.6B": "other",
    "Qwen/Qwen3-Reranker-4B": "other", "Qwen/Qwen3-ASR-1.7B": "other", "Qwen/Qwen3-TTS-12Hz-1.7B-Base": "base",
    "mistralai/Devstral-Small-2-24B-Instruct-2512": "instruct", "Qwen/Qwen2.5-7B": "base", "Qwen/Qwen2.5-7B-Instruct": "instruct",
    "Qwen/Qwen1.5-0.5B": "base", "Qwen/Qwen2-VL-7B": "base", "google/gemma-2b": "base", "google/gemma-2-9b-it": "instruct",
    "mistralai/Mistral-7B-v0.1": "base", "mistralai/Mistral-7B-Instruct-v0.2": "instruct", "meta-llama/Llama-3.1-8B": "base",
    "meta-llama/Llama-Guard-3-8B": "other"}


@pytest.mark.parametrize("model_id", QWEN3_OTHER)
def test_scheme_three_qwen3_releases_are_other(model_id):
    assert gf.name_class(model_id, "three") == "other", model_id
    assert gf.name_match(model_id, "three")[0] == "other"


@pytest.mark.parametrize("model_id", POST_TRAINED_INSTRUCT)
def test_scheme_three_post_trained_named_releases_are_instruct(model_id):
    assert gf.name_class(model_id, "three") == "instruct", model_id


@pytest.mark.parametrize("model_id, want", sorted(SCHEME_THREE_UNCHANGED.items()))
def test_scheme_three_other_labels_unchanged(model_id, want):
    assert gf.name_class(model_id, "three") == want, model_id


def test_scheme_three_precedence_is_instruct_then_base_then_other_then_post_trained_then_qwen3():
    assert gf.POST_TRAINED_TOKENS == ("qwq", "magistral", "devstral")
    assert gf.name_match("Qwen/Qwen3-8B-Instruct", "three") == ("instruct", "instruct")
    assert gf.name_match("Qwen/Qwen3-8B-Base", "three") == ("base", "base")
    assert gf.name_match("Qwen/Qwen3-Embedding-0.6B", "three") == ("other", "embedding")
    assert gf.name_match("Qwen/QwQ-32B", "three") == ("instruct", "qwq")
    assert gf.name_match("mistralai/Magistral-Small-2506", "three") == ("instruct", "magistral")
    assert gf.name_match("Qwen/Qwen3.6-27B", "three")[0] == "other"
    assert gf.name_match("Qwen/Qwen2.5-7B", "three") == ("base", "")


@pytest.mark.parametrize("model_id", QWEN3_OTHER + POST_TRAINED_INSTRUCT + sorted(SCHEME_THREE_UNCHANGED))
def test_scheme_two_is_unchanged_by_the_scheme_three_fix(model_id):
    repo = model_id.split("/", 1)[-1].lower()
    tokens = [t for t in re.split(r"[-_.\s]+", repo) if t]
    want = "instruct" if set(tokens) & {"instruct", "it", "chat", "thinking", "reasoning", "assistant"} else "base"
    assert gf.name_class(model_id, "two") == want, model_id
    assert gf.name_match(model_id, "two")[0] == want


def test_scheme_two_token_lists_are_as_locked():
    assert gf.INSTRUCT_TOKENS == ("instruct", "it", "chat", "thinking", "reasoning", "assistant")
    assert gf.BASE_TOKENS == ("base", "pt")
    for model_id in ("Qwen/QwQ-32B", "mistralai/Magistral-Small-2506", "mistralai/Devstral-Small-2505", "Qwen/Qwen3-8B"):
        assert gf.name_class(model_id, "two") == "base", model_id


def test_scheme_three_rule_text_states_the_new_rule():
    text = gf.LINE_RULE["three"]
    for needle in ("Qwen3", "QwQ", "Magistral", "Devstral", "other", "instruct"):
        assert needle in text, needle
    assert gf.LINE_RULE["three"] == gf.line_rule("three")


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


# ================================================================ the freeze script (Task 2)
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "rq2_growth" / "freeze_groups.py"


@pytest.fixture(scope="module")
def base_root(tmp_path_factory):
    import groups_fixture
    root = tmp_path_factory.mktemp("groups_base")
    data, external, expected = groups_fixture.build(root)
    return root, expected


@pytest.fixture
def work(base_root, tmp_path):
    """A private copy of the generated dataset: (data folder, external folder, out folder, expected)."""
    root, expected = base_root
    shutil.copytree(root, tmp_path / "w")
    base = tmp_path / "w"
    return base / "data", base / "external", tmp_path / "out", expected


def run_freeze(work_dirs, *args, out=None):
    """Run freeze_groups.py in a subprocess on the generated data; return (returncode, stdout + stderr)."""
    data, external, out_dir, _ = work_dirs
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "HFG_CACHE")}
    env.update(HFG_DATA=str(data), PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", HFG_CACHE="off")
    cmd = [sys.executable, str(SCRIPT), "--out", str(out or out_dir), "--official", str(external / "official_list.csv"),
           "--size", str(external / "model_size.parquet"), *args]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=data.parent, env=env)
    return done.returncode, done.stdout + done.stderr


def read_table(out):
    from rq2lib import outside
    frame, md5 = outside.read_frozen(out / "groups.parquet", gf.GROUP_COLUMNS)
    return frame, md5, json.loads((out / "groups.provenance.json").read_text(encoding="utf-8"))


def test_read_licences_keeps_none_and_na(tmp_path):
    import freeze_groups
    path = tmp_path / "models.jsonl"
    path.write_text("\n".join([
        json.dumps({"id": "None", "tags": ["x", "license:mit"]}),
        json.dumps({"id": "NA", "tags": ["license:apache-2.0", "license:mit"]}),
        "{this is not json",
        json.dumps([1, 2]),
        "",
        json.dumps({"id": "plain", "tags": ["transformers"]}),
        json.dumps({"id": "no-tags"}),
    ]) + "\n", encoding="utf-8")
    licences, n_lines, n_rejected, n_multi = freeze_groups.read_licences(path)
    assert licences == {"None": "mit", "NA": "apache-2.0", "plain": "", "no-tags": ""}
    assert all(isinstance(k, str) for k in licences)
    assert (n_lines, n_rejected, n_multi) == (6, 2, 1)


def test_freeze_on_fixture(work):
    data, external, out, expected = work
    rc, text = run_freeze(work)
    assert rc == 0, text
    frame, md5, prov = read_table(out)
    assert frame["id"].tolist() == expected["ids"]  # one row per node, nodes.csv order
    assert prov["parquet_md5"] == md5
    import hashlib
    assert prov["models_jsonl_md5"] == hashlib.md5((data / "models.jsonl").read_bytes()).hexdigest()
    assert prov["line_scheme"] == "two" and prov["licence_scheme"] == "literal"
    assert prov["LINE_RULE"] == gf.LINE_RULE["two"] and prov["LICENCE_RULE"] == gf.LICENCE_RULE["literal"]
    assert prov["counts"]["n_nodes"] == expected["n_nodes"]
    assert prov["counts"]["lines"]["n_merge"] >= 3
    assert set(prov["counts"]["licence_source"]) == set(gf.LICENCE_SOURCES)
    assert prov["counts"]["licence_source"]["no_record"] == len(expected["no_record"])
    wide_out = out.parent / "out_wide"
    rc, text = run_freeze(work, "--licence-scheme", "wide", "--line-scheme", "three", out=wide_out)
    assert rc == 0, text
    wide, _, wprov = read_table(wide_out)
    assert wprov["licence_scheme"] == "wide" and wprov["line_scheme"] == "three"
    assert wprov["LINE_RULE"] == gf.LINE_RULE["three"]
    sa = wide.set_index("id").loc["merge-lab/llama-mistral-merge"]
    assert sa["licence_class"] == "permissive" and sa["licence_raw"] == "cc-by-sa-4.0"
    assert frame.set_index("id").loc["merge-lab/llama-mistral-merge", "licence_class"] == "rest"


def test_fixture_expected(work):
    data, external, out, expected = work
    rc, text = run_freeze(work)
    assert rc == 0, text
    frame, _, _ = read_table(out)
    by_id = frame.set_index("id")
    rc, text = run_freeze(work, "--licence-scheme", "wide", out=out.parent / "out_wide")
    assert rc == 0, text
    wide = read_table(out.parent / "out_wide")[0].set_index("id")
    for node_id, (literal, wide_class) in expected["licence"].items():
        assert by_id.loc[node_id, "licence_class"] == literal, node_id
        assert wide.loc[node_id, "licence_class"] == wide_class, node_id
    for node_id, source in expected["licence_source"].items():
        assert by_id.loc[node_id, "licence_source"] == source, node_id
    for node_id, kind in expected["uploader"].items():
        assert by_id.loc[node_id, "uploader_type"] == kind, node_id
    for node_id, (size, active) in expected["size"].items():
        assert by_id.loc[node_id, "size_class"] == size, node_id
        assert by_id.loc[node_id, "size_class_active"] == active, node_id
    for node_id, (line, distance) in expected["line"].items():
        assert (by_id.loc[node_id, "line"], int(by_id.loc[node_id, "line_distance"])) == (line, distance), node_id
    assert by_id.loc["merge-lab/qwen25-merge", "licence_raw"] == "cc-by-nd-4.0"  # the first of two license tags
    assert bool(by_id.loc["lateuser/qwen-late", "is_moe"]) and not bool(by_id.loc["Qwen/Qwen1.5-0.5B", "is_moe"])


def test_refuses_overwrite(work):
    data, external, out, expected = work
    assert run_freeze(work)[0] == 0
    before = {name: (out / name).read_bytes() for name in ("groups.parquet", "groups.provenance.json")}
    rc, text = run_freeze(work)
    assert rc == 1 and "refusing to overwrite" in text
    assert {name: (out / name).read_bytes() for name in before} == before


def rewrite_manifest_md5(data, name):
    lines = (data / "MANIFEST.txt").read_text(encoding="utf-8").splitlines()
    import hashlib
    new = hashlib.md5((data / name).read_bytes()).hexdigest()
    lines = [re.sub(r"^[0-9a-f]{32}", new, line) if line.endswith(f"data/{name}") else line for line in lines]
    (data / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_check_passes_and_detects(work):
    data, external, out, expected = work
    assert run_freeze(work)[0] == 0
    rc, text = run_freeze(work, "--check")
    assert rc == 0 and "ALL CHECKS PASSED" in text, text
    wide_out = out.parent / "out_wide"
    assert run_freeze(work, "--licence-scheme", "wide", "--line-scheme", "three", out=wide_out)[0] == 0
    rc, text = run_freeze(work, "--check", out=wide_out)
    assert rc == 0, text  # re-derived with the schemes stored in the sidecar, not the defaults
    lines = (data / "models.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("license:", "license:x-")
    (data / "models.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rewrite_manifest_md5(data, "models.jsonl")
    rc, text = run_freeze(work, "--check")
    assert rc == 1 and "models_jsonl_md5" in text and "SOME CHECKS FAILED" in text, text


def test_manifest_mismatch_refused(work):
    data, external, out, expected = work
    (data / "models.jsonl").write_text((data / "models.jsonl").read_text(encoding="utf-8") + "\n{}\n", encoding="utf-8")
    rc, text = run_freeze(work)
    assert rc == 1 and "MANIFEST" in text
    assert not out.exists() or not any(out.iterdir())


def test_review_writes_nothing(work):
    data, external, out, expected = work
    rc, text = run_freeze(work, "--review")
    assert rc == 0, text
    assert not out.exists() or not any(out.iterdir())
    assert gf.LINE_RULE["two"] in text  # LINE_RULE verbatim, on one line
    assert "meta-llama/Llama-3.1-8B-Instruct" in text and "Qwen/Qwen2.5-7B" in text  # the official-node list
    departure = [line for line in text.splitlines() if line.startswith("Licence departure")]
    assert len(departure) == 1
    for prefix in ("cc-by-sa", "cc-by-nd", "cc0", "unlicense"):
        assert re.search(rf"{prefix}\*: [\d,]+ nodes, \w+ \(literal\), \w+ \(wide\)", departure[0]), departure[0]
    assert "cc-by-sa*: 1 nodes, rest (literal), permissive (wide)" in departure[0]  # one fixture node carries cc-by-sa-4.0
    for key in ("n_merge", "n_mixed_merge", "n_mixed_merge_same_parent_line", "n_mixed_tie", "n_below_mixed", "n_merge_one_line"):
        assert key in text, key
    rc, three = run_freeze(work, "--review", "--line-scheme", "three")
    assert rc == 0 and gf.LINE_RULE["three"] in three


def test_only_freeze_reads_models_jsonl():
    found = set()
    for path in sorted((ROOT / "rq2_growth").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    docstrings.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings \
                    and "models.jsonl" in node.value:
                found.add(path.name)
    assert found == {"freeze_groups.py"}  # D-11: no analysis stage and no other helper reads the model records
