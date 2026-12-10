"""Tests for the Unsloth case study rq2_growth/unsloth.py: the top-20 hubs of full against quant_collapsed (CASE-01; D-12), plan 07-03.

The functions are tested on a hand network in which a quantised copy of a model holds most of its children in `full` and hands them
to the source model in `quant_collapsed`; the stage is run in a subprocess on the generated four-family dataset of
tests/kernel_fixture.py through tests/hubs_fixture.py (data and the params files that the stage quotes), from a folder that is neither
the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_unsloth.py -m "not data and not slow"
"""
import ast
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import hubs_fixture
import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "unsloth.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
OUTPUTS = ("unsloth_top20.csv", "numbers_unsloth.csv", "unsloth_top20.png", "unsloth.md")
INPUTS = tuple(f"{kind}_{v}.csv" for kind in ("params", "fitness_params") for v in VERSIONS)
TYPES = ("finetune", "adapter", "quantized", "merge", "unknown")
COLUMNS = (["version", "rank", "id", "author", "children"] + list(TYPES) + ["in_top20", "rank_in_other", "rank_change", "other_children"]
           + [f"other_{t}" for t in TYPES] + ["is_unsloth", "base"])
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof|because|caused by)\b", re.IGNORECASE)


# ---------------------------------------------------------------- the hand network
def hand_nets():
    """(full, quant_collapsed): S has the child s1 and the quantised copy Q (author unsloth) of four children; A and B are other hubs.

    Full children: Q 4 (3 finetune, 1 adapter), A 3 (2 finetune, 1 adapter), B 2 and S 2 (a tie; B is earlier in the node order),
    so the ranks are Q 1, A 2, B 3, S 4. In quant_collapsed Q is gone and its four children belong to S: S 5 (4 finetune, 1
    adapter), A 3, B 2, so S 1, A 2, B 3.
    """
    def node(name, author="org"):
        return (name, 1000 + len(seen), "Llama", author, False)

    seen = []
    nodes = []
    for name, author in (("A", "org"), ("B", "org"), ("S", "org"), ("Q", "unsloth"), ("a1", "x"), ("a2", "x"), ("a3", "x"), ("b1", "x"),
                         ("b2", "x"), ("s1", "x"), ("q1", "x"), ("q2", "x"), ("q3", "x"), ("q4", "x")):
        nodes.append(node(name, author))
        seen.append(name)
    shared = [("A", "a1", "finetune"), ("A", "a2", "finetune"), ("A", "a3", "adapter"), ("B", "b1", "merge"), ("B", "b2", "unknown"),
              ("S", "s1", "finetune")]
    full = sim_helpers.make_net(nodes, shared + [("S", "Q", "quantized"), ("Q", "q1", "finetune"), ("Q", "q2", "finetune"),
                                                  ("Q", "q3", "finetune"), ("Q", "q4", "adapter")])
    collapsed = sim_helpers.make_net([n for n in nodes if n[0] != "Q"], shared + [("S", "q1", "finetune"), ("S", "q2", "finetune"),
                                                                                   ("S", "q3", "finetune"), ("S", "q4", "adapter")])
    return full, collapsed


def cell(value):
    """A frame cell as plain Python: None for a missing value."""
    return None if pd.isna(value) else (value.item() if hasattr(value, "item") else value)


def rows_of(frame, version):
    """The rows of one version as a list of dicts with None for empty cells."""
    part = frame[frame["version"] == version]
    return [{k: cell(v) for k, v in row.items()} for row in part.to_dict("records")]


# ---------------------------------------------------------------- functions on the hand network
def test_hub_order_ties_by_node_index():
    """Children are counted from the edges and ties are broken by node index: B (index 1) before S (index 2) at two children each."""
    import unsloth
    full, collapsed = hand_nets()
    order, children = unsloth.hub_order(full)
    assert [str(full.ids[i]) for i in order[:4]] == ["Q", "A", "B", "S"]
    assert [int(children[i]) for i in order[:4]] == [4, 3, 2, 2]
    order, children = unsloth.hub_order(collapsed)
    assert [str(collapsed.ids[i]) for i in order[:3]] == ["S", "A", "B"]
    assert int(children[order[0]]) == 5


def test_hub_rows_hand_net():
    """Ranks, rank change, edge-type counts, the other version's counts and the matched-base row are exactly as worked out by hand."""
    import unsloth
    full, collapsed = hand_nets()
    frame = unsloth.hub_rows({"full": full, "quant_collapsed": collapsed}, top=3, bases=(("base-S", "S"),))
    assert list(frame.columns) == COLUMNS

    def row(rank, id_, children, counts, in_top, other_rank, change, other_children, other_counts, unsloth_flag=False, base=""):
        out = {"rank": rank, "id": id_, "children": children, "in_top20": in_top, "rank_in_other": other_rank, "rank_change": change,
               "other_children": other_children, "is_unsloth": unsloth_flag, "base": base}
        for t in TYPES:
            out[t] = counts.get(t, 0)
            out[f"other_{t}"] = None if other_counts is None else other_counts.get(t, 0)
        return out

    want = {
        "full": [row(1, "Q", 4, {"finetune": 3, "adapter": 1}, True, None, None, None, None, True),
                 row(2, "A", 3, {"finetune": 2, "adapter": 1}, True, 2, 0, 3, {"finetune": 2, "adapter": 1}),
                 row(3, "B", 2, {"merge": 1, "unknown": 1}, True, 3, 0, 2, {"merge": 1, "unknown": 1}),
                 row(4, "S", 2, {"finetune": 1, "quantized": 1}, False, 1, 3, 5, {"finetune": 4, "adapter": 1}, base="base-S")],
        "quant_collapsed": [row(1, "S", 5, {"finetune": 4, "adapter": 1}, True, 4, 3, 2, {"finetune": 1, "quantized": 1}, base="base-S"),
                            row(2, "A", 3, {"finetune": 2, "adapter": 1}, True, 2, 0, 3, {"finetune": 2, "adapter": 1}),
                            row(3, "B", 2, {"merge": 1, "unknown": 1}, True, 3, 0, 2, {"merge": 1, "unknown": 1})]}
    for version, expected in want.items():
        got = rows_of(frame, version)
        assert len(got) == len(expected), version
        for have, wanted in zip(got, expected):
            for key, value in wanted.items():
                assert have[key] == value, (version, wanted["id"], key, have[key], value)
            assert have["author"] == ("unsloth" if wanted["id"] == "Q" else "org")
            assert sum(have[t] for t in TYPES) == have["children"], (version, wanted["id"])  # the edge-type columns sum to the children
    assert set(frame["version"]) == {"full", "quant_collapsed"}


def test_entering_and_leaving():
    """A model only in the full list has an empty rank in quant_collapsed (never 0); one that enters the list shows its full rank."""
    import unsloth
    full, collapsed = hand_nets()
    frame = unsloth.hub_rows({"full": full, "quant_collapsed": collapsed}, top=3, bases=())
    leaving = frame[(frame["version"] == "full") & (frame["id"] == "Q")].iloc[0]
    assert pd.isna(leaving["rank_in_other"]) and pd.isna(leaving["rank_change"]) and pd.isna(leaving["other_children"])
    entering = frame[(frame["version"] == "quant_collapsed") & (frame["id"] == "S")].iloc[0]
    assert int(entering["rank_in_other"]) == 4 and int(entering["rank"]) == 1 and bool(entering["in_top20"])
    assert not (frame["rank_in_other"].dropna() <= 0).any()


def test_missing_base_stops():
    """A matched base model that is not in a network is an error that names it."""
    import unsloth
    full, collapsed = hand_nets()
    with pytest.raises(ValueError, match="ghost"):
        unsloth.hub_rows({"full": full, "quant_collapsed": collapsed}, top=3, bases=(("ghost-base", "ghost/none"),))


def test_version_numbers_and_unsloth_share():
    """Nodes, edges, models of the unsloth account, their children and the share of all edges, per version."""
    import unsloth
    full, collapsed = hand_nets()
    got = unsloth.version_numbers(full)
    assert (got["n_nodes"], got["n_edges"], got["unsloth_models"], got["unsloth_children"]) == (14, 11, 1, 4)
    assert got["unsloth_share"] == pytest.approx(4 / 11)
    got = unsloth.version_numbers(collapsed)
    assert (got["n_nodes"], got["n_edges"], got["unsloth_models"], got["unsloth_children"]) == (13, 10, 0, 0)
    assert got["unsloth_share"] == 0.0


def test_module_does_not_refit():
    """The stage quotes the committed kernel: it imports neither the kernel fit nor the bootstrap."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[-1] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.update(alias.name for alias in node.names)
            imported.add((node.module or "").split(".")[-1])
    assert not imported & {"kernel", "bootstrap", "kernel_families", "kernel_age"}, sorted(imported)
    assert "primary_row(" in STAGE.read_text(encoding="utf-8")


# ---------------------------------------------------------------- the stage on the fixture
def listing(folder):
    """Sorted (relative path, size, mtime) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


def rq2_files(results):
    folder = Path(results) / "rq2"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """The fixture dataset with its params files and two runs of the stage into separate copies of the results folder."""
    base = tmp_path_factory.mktemp("unsloth")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    runs = {}
    for name in ("one", "two"):
        res = base / f"res_{name}"
        shutil.copytree(results, res)
        runs[name] = (res, fitness_fixture.run(STAGE, data=data, results=res, cwd=elsewhere))
    return SimpleNamespace(base=base, data=data, results=results, expected=expected, elsewhere=elsewhere, runs=runs, before=before,
                           after=listing(REPO_RESULTS))


def test_unsloth_end_to_end(staged):
    """The stage exits 0 and writes exactly the four outputs; two runs give identical bytes; the repo's results are untouched."""
    (one, done_one), (two, done_two) = staged.runs["one"], staged.runs["two"]
    assert done_one.returncode == 0, done_one.stderr
    assert done_two.returncode == 0, done_two.stderr
    assert sorted(set(rq2_files(one)) - set(INPUTS)) == sorted(OUTPUTS)
    for name in OUTPUTS:
        assert (one / "rq2" / name).read_bytes() == (two / "rq2" / name).read_bytes(), name
    assert list(read(one, "unsloth_top20.csv").columns) == COLUMNS
    assert (one / "rq2" / "unsloth_top20.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert staged.after == staged.before


def test_top20_lists_of_the_fixture(staged):
    """Every version lists ranks 1 to 20 in order with children from large to small; the edge types sum to the children."""
    res, done = staged.runs["one"]
    assert done.returncode == 0, done.stderr
    frame = read(res, "unsloth_top20.csv")
    assert set(frame["version"]) == set(VERSIONS)
    for version in VERSIONS:
        part = frame[(frame["version"] == version) & (frame["in_top20"] == "True")]
        assert list(part["rank"].astype(int)) == list(range(1, 21)), version
        assert (part["children"].astype(int).diff().dropna() <= 0).all(), version
    types = frame[list(TYPES)].astype(int)
    assert (types.sum(axis=1) == frame["children"].astype(int)).all()
    other = frame[["other_children"] + [f"other_{t}" for t in TYPES]]
    has = other["other_children"] != ""
    assert (other[has][[f"other_{t}" for t in TYPES]].astype(int).sum(axis=1) == other[has]["other_children"].astype(int)).all()


def test_bases_and_versions(staged):
    """Every version has the four matched-base rows with a rank and a child count, also outside the top 20."""
    res, done = staged.runs["one"]
    assert done.returncode == 0, done.stderr
    frame = read(res, "unsloth_top20.csv")
    for version in VERSIONS:
        part = frame[(frame["version"] == version) & (frame["base"] != "")]
        assert sorted(part["base"]) == sorted(BASE_LABELS), version
        assert (part["rank"] != "").all() and (part["children"] != "").all()
        ids = dict(zip(part["base"], part["id"]))
        assert ids == hubs_fixture.BASE_IDS
    numbers = read(res, "numbers_unsloth.csv")
    for version in VERSIONS:
        rows = numbers[numbers["version"] == version]
        assert {"n_nodes", "n_edges", "unsloth_models", "unsloth_children", "unsloth_share"} <= set(rows["name"])


def test_kernel_is_quoted(staged):
    """The note shows a and beta (with their intervals) of the primary rows of params_full.csv and params_quant_collapsed.csv, names
    both files, and the numbers file holds them; nothing is refitted."""
    res, done = staged.runs["one"]
    assert done.returncode == 0, done.stderr
    from rq2lib import params
    text = (res / "rq2" / "unsloth.md").read_text(encoding="utf-8")
    numbers = read(res, "numbers_unsloth.csv")
    for version in ("full", "quant_collapsed"):
        assert f"results/rq2/params_{version}.csv" in text
        row = params.primary_row(version, res / "rq2" / f"params_{version}.csv")
        for column in ("a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi"):
            assert format(float(row[column]), ".3g") in text, (version, column)
            held = numbers[(numbers["version"] == version) & (numbers["name"] == f"kernel_{column}")]
            assert len(held) == 1 and float(held["value"].iloc[0]) == pytest.approx(float(row[column]), rel=1e-7), (version, column)
    assert staged.expected["primary_a"]["full"] != staged.expected["primary_a"]["quant_collapsed"]


def test_note_sections_numbers_and_wording(staged):
    """The note has its sections, names the three versions, uses no causal wording, and every number in it is in the two tables."""
    res, done = staged.runs["one"]
    assert done.returncode == 0, done.stderr
    text = (res / "rq2" / "unsloth.md").read_text(encoding="utf-8")
    for heading in ("## The two versions", "## The two lists", "## Models that move", "## The four matched base models",
                    "## The kernel on both versions", "## Coverage"):
        assert heading in text, heading
    for version in VERSIONS:
        assert version in text
    assert not FORBIDDEN.search(text)
    assert "mirror" in text  # the labelled third count is named as a possible extra and not computed
    allowed = set()
    for name, column in (("numbers_unsloth.csv", "value"), ("unsloth_top20.csv", None)):
        frame = read(res, name)
        values = frame[column] if column else pd.concat([frame[c] for c in frame.columns if c not in ("id", "author", "base", "version")])
        for value in values:
            try:
                v = float(value)
            except ValueError:
                continue
            allowed.update({v, float(format(v, ".3g")), round(v * 100, 1), float(format(v * 100, ".3g")), float(format(v * 100, ".2g"))})
    body = re.sub(r"`[^`]*`", " ", text)
    body = re.sub(r"\]\([^)]*\)", "]", body)
    body = re.sub(r"\b\d{4}-\d{2}(-\d{2})?\b", " ", body)
    for label in BASE_LABELS:
        body = body.replace(label, " ")
    body = re.sub(r"\b(D|CASE|T|Phase|Task|Plan)[- ]?\d+(-\d+)?\b", " ", body)
    tokens = [float(t.replace(",", "")) for t in re.findall(r"(?<![\w.-])\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?", body)]
    stray = [t for t in tokens if t not in allowed]
    assert not stray, f"numbers in the note that the tables do not hold: {stray[:10]}"


def test_missing_params_exits_1(staged):
    """Without a params file the stage exits 1, names the file and writes nothing."""
    res = staged.base / "res_broken"
    shutil.copytree(staged.results, res)
    (res / "rq2" / "params_quant_collapsed.csv").unlink()
    done = fitness_fixture.run(STAGE, data=staged.data, results=res, cwd=staged.elsewhere)
    assert done.returncode == 1 and "params_quant_collapsed" in done.stderr, done.stderr
    assert sorted(rq2_files(res)) == sorted(n for n in INPUTS if n != "params_quant_collapsed.csv")
