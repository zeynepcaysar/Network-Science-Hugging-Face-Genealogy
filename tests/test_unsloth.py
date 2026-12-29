"""Tests for the Unsloth case study rq2_growth/unsloth.py: the top-20 hubs of full against quant_collapsed (CASE-01; D-12), plan 07-03.

The functions are tested on a hand network in which a quantised copy of a model holds most of its children in `full` and hands them
to the source model in `quant_collapsed`; the stage is run in a subprocess on the generated four-family dataset of
tests/kernel_fixture.py through tests/hubs_fixture.py (data and the params files that the stage quotes), from a folder that is neither
the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_unsloth.py -m "not data and not slow"
"""
import ast
import io
import re
import shutil
import subprocess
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


def committed_bytes(name):
    """results/rq2/<name> as committed at HEAD (list-form arguments, no shell); the working tree is not read."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed_ctx():
    """The note context of the committed run: the typed rows of unsloth_top20.csv and the text frame of numbers_unsloth.csv."""
    import unsloth
    top = pd.read_csv(io.BytesIO(committed_bytes("unsloth_top20.csv")))
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in top.to_dict("records")]
    numbers = pd.read_csv(io.BytesIO(committed_bytes("numbers_unsloth.csv")), dtype=str, keep_default_na=False)
    return {"top": unsloth.typed_rows(rows), "numbers": numbers, "versions": list(VERSIONS), "top_n": 20}


def test_overlap_of_intervals_is_none_when_a_limit_is_missing():
    """Two intervals either share a point or do not; a missing limit (NaN) is neither, and gives None."""
    import unsloth
    nan = float("nan")
    assert unsloth.overlap(1.0, 2.0, 1.5, 3.0) is True and unsloth.overlap(1.0, 2.0, 2.0, 3.0) is True
    assert unsloth.overlap(1.0, 2.0, 2.5, 3.0) is False
    for limits in ((nan, 2.0, 1.5, 3.0), (1.0, nan, 1.5, 3.0), (1.0, 2.0, nan, 3.0), (1.0, 2.0, 1.5, nan)):
        assert unsloth.overlap(*limits) is None, limits


def test_note_says_cannot_be_compared_for_a_missing_interval():
    """The overlap sentence follows the numbers file: overlap, do not overlap, or cannot be compared where a limit is missing; the committed
    values (a: False, beta: True) give the committed note word for word."""
    import unsloth
    ctx = committed_ctx()
    text = unsloth.render_note(ctx)
    assert text.encode("utf-8") == committed_bytes("unsloth.md")
    assert "The intervals of a of `full` and `quant_collapsed` do not overlap; the intervals of beta overlap." in text

    def with_overlaps(a, beta):
        numbers = ctx["numbers"].copy()
        numbers.loc[numbers["name"] == "kernel_a_intervals_overlap", "value"] = a
        numbers.loc[numbers["name"] == "kernel_beta_intervals_overlap", "value"] = beta
        return unsloth.render_note({**ctx, "numbers": numbers})

    unknown = with_overlaps("", "True")
    assert "The intervals of a of `full` and `quant_collapsed` cannot be compared (an interval limit is missing); the intervals of beta overlap." in unknown
    assert "do not overlap" not in unknown
    both = with_overlaps("True", "")
    assert "of `full` and `quant_collapsed` overlap; the intervals of beta cannot be compared (an interval limit is missing)." in both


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


# ---------------------------------------------------------------- plan 07-11: the third count, mirrors added to their original (D-12)
MIRROR_COLUMNS = ["version", "rank", "id", "author", "children_with_mirrors", "children_own", "mirror_children", "n_mirrors",
                  "children_after_window", "in_top20", "rank_plain", "rank_change", "base"]
MIRROR_OUTPUTS = ("unsloth_mirrors.csv", "unsloth_mirrors.md")
MIRROR_LABEL = "third count, mirrors added to their original"


def mirror_net():
    """(net, mirror_of): O has 2 children, its mirror M1 has 3 and M1's own mirror M2 has 1 (a chain ending at O); P has 2 children and
    a mirror_of that is not in the network; R has 4 and no mirror.

    Plain ranks: R 1 (4), M1 2 (3), O 3 and P 4 (2 each, O is earlier in the node order), M2 5 (1). With the mirrors added to their original
    O has 2 + 3 + 1 = 6 children, M1 and M2 leave the list, and the ranks are O 1, R 2, P 3.
    """
    people = (("O", "org"), ("M1", "unsloth"), ("M2", "unsloth"), ("P", "org"), ("R", "org"))
    leaves = ["o1", "o2", "m1a", "m1b", "m1c", "m2a", "p1", "p2", "r1", "r2", "r3", "r4"]
    nodes = [(name, 1000 + i, "Llama", author, False) for i, (name, author) in enumerate(people)]
    nodes += [(name, 2000 + i, "Llama", "x", False) for i, name in enumerate(leaves)]
    edges = [("O", "o1", "finetune"), ("O", "o2", "finetune"), ("M1", "m1a", "finetune"), ("M1", "m1b", "adapter"), ("M1", "m1c", "adapter"),
             ("M2", "m2a", "finetune"), ("P", "p1", "finetune"), ("P", "p2", "finetune")] + [("R", f"r{i}", "finetune") for i in (1, 2, 3, 4)]
    net = sim_helpers.make_net(nodes, edges)
    original = {"M1": "O", "M2": "M1", "P": "ghost/none"}
    mirror_of = np.array([original.get(str(i), "") for i in net.ids], dtype=object)
    return net, mirror_of


def test_mirror_count_hand_net():
    """A mirror's children are added to its original and the mirror leaves the list; a chain of two mirrors ends at the last original;
    an original that is not in the network keeps the mirror as it is."""
    import unsloth
    net, mirror_of = mirror_net()
    target = unsloth.mirror_targets(net, mirror_of)
    assert [str(net.ids[t]) for t in target[:5]] == ["O", "O", "O", "P", "R"]
    frame = unsloth.mirror_rows({"full": net}, {"full": mirror_of}, top=3, bases=())
    assert list(frame.columns) == MIRROR_COLUMNS
    rows = rows_of(frame, "full")
    assert [r["id"] for r in rows] == ["O", "R", "P"]   # M1 and M2 left the list
    want = [("O", 1, 6, 2, 4, 2, 3, 2, "org"), ("R", 2, 4, 4, 0, 0, 1, -1, "org"), ("P", 3, 2, 2, 0, 0, 4, 1, "org")]
    for row, (ident, rank, with_mirrors, own, added, n_mirrors, rank_plain, change, author) in zip(rows, want):
        assert (row["rank"], row["children_with_mirrors"], row["children_own"], row["mirror_children"], row["n_mirrors"]) == (
            rank, with_mirrors, own, added, n_mirrors), ident
        assert (row["rank_plain"], row["rank_change"], row["author"], row["in_top20"], row["base"]) == (rank_plain, change, author, True, ""), ident
        assert row["children_after_window"] == 0, ident   # the hand net is dated in 1970: no child falls after the hub window


def test_mirror_cycle_stops():
    """Two models that name each other as their original are an error, not an endless loop."""
    import unsloth
    net, _ = mirror_net()
    loop = np.array([""] * net.n_nodes, dtype=object)
    loop[0], loop[3] = "P", "O"
    with pytest.raises(ValueError, match="cycle"):
        unsloth.mirror_targets(net, loop)


def test_total_is_unchanged():
    """The sum of children over all models is the same with and without the merge; a mirror holds none, and without any mirror the
    counts are the plain ones."""
    import unsloth
    net, mirror_of = mirror_net()
    plain = np.bincount(net.parent, minlength=net.n_nodes)
    merged = unsloth.mirror_children(net, mirror_of)
    assert int(merged.sum()) == int(plain.sum()) == net.n_edges == 12
    assert [int(merged[i]) for i in (1, 2)] == [0, 0]
    assert int(merged[0]) == 6
    none = np.full(net.n_nodes, "", dtype=object)
    assert (unsloth.mirror_children(net, none) == plain).all()


def test_base_rows_kept():
    """The matched bases are in the mirror table on every version with children with and without mirrors and their rank, also outside
    the top list; a base that is itself a mirror stops the run."""
    import unsloth
    net, mirror_of = mirror_net()
    nets, mirrors = {"full": net, "no_swarm": net}, {"full": mirror_of, "no_swarm": mirror_of}
    frame = unsloth.mirror_rows(nets, mirrors, top=1, bases=(("base-P", "P"), ("base-O", "O")))
    for version in ("full", "no_swarm"):
        part = rows_of(frame, version)
        assert [r["id"] for r in part] == ["O", "P"]
        listed, outside = part
        assert listed["base"] == "base-O" and listed["in_top20"] is True and listed["rank"] == 1   # a base inside the top list keeps one row
        assert outside["base"] == "base-P" and outside["in_top20"] is False
        assert (outside["rank"], outside["children_with_mirrors"], outside["children_own"], outside["rank_plain"]) == (3, 2, 2, 4)
    with pytest.raises(ValueError, match="M1"):
        unsloth.mirror_rows(nets, mirrors, top=1, bases=(("base-M", "M1"),))


# ---------------------------------------------------------------- the stage with --mirrors on the fixture
@pytest.fixture(scope="module")
def mirrored(staged):
    """An official list of the fixture with a mirror of the Qwen2.5-7B base and one mirror whose original is not in the network, and two
    runs of `--mirrors` into copies of the folder of the plain run."""
    import pandas as pd
    from rq2lib import official
    one, done = staged.runs["one"]
    assert done.returncode == 0, done.stderr
    plain = read(one, "unsloth_top20.csv")
    listed = plain[(plain["version"] == "full") & (plain["in_top20"] == "True")]
    candidates = [i for i in listed["id"] if not i.startswith("Qwen/") and i not in hubs_fixture.BASE_IDS.values()]
    assert len(candidates) >= 2
    mirror, lonely = candidates[:2]
    external = staged.base / "mirror_external"
    frozen = fitness_fixture.run(fitness_fixture.FREEZE, "--out", external / "frozen", data=staged.data, results=staged.base / "res_freeze",
                                 cwd=staged.elsewhere)
    assert frozen.returncode == 0, frozen.stderr
    frame, _ = official.read_official(external / "frozen" / "official_list.csv")
    extra = pd.DataFrame([{"id": mirror, "family": "Qwen", "org": "Qwen", "official": False, "is_root": False,
                           "mirror_of": hubs_fixture.BASE_IDS["Qwen2.5-7B"]},
                          {"id": lonely, "family": "Qwen", "org": "Qwen", "official": False, "is_root": False, "mirror_of": "ghost/none"}])
    both = pd.concat([frame, extra], ignore_index=True)
    path = external / "official_list.csv"
    official.write_official(both, official.provenance(both, staged.data, "2026-12-01"), path)
    runs = {}
    for name in ("one", "two"):
        res = staged.base / f"res_mirrors_{name}"
        shutil.copytree(one, res)
        runs[name] = (res, fitness_fixture.run(STAGE, "--mirrors", "--official", path, data=staged.data, results=res, cwd=staged.elsewhere))
    return SimpleNamespace(plain=plain, mirror=mirror, lonely=lonely, runs=runs, one=one)


def test_mirrors_flag_writes_own_files(staged, mirrored):
    """`--mirrors` adds unsloth_mirrors.csv and unsloth_mirrors.md and leaves the four files of the plain run byte-identical; two runs
    give identical bytes; the repo's results are untouched."""
    (res, done), (res_two, done_two) = mirrored.runs["one"], mirrored.runs["two"]
    assert done.returncode == 0, done.stderr
    assert done_two.returncode == 0, done_two.stderr
    assert sorted(set(rq2_files(res)) - set(INPUTS)) == sorted(OUTPUTS + MIRROR_OUTPUTS)
    for name in OUTPUTS:
        assert (res / "rq2" / name).read_bytes() == (mirrored.one / "rq2" / name).read_bytes(), name
    for name in MIRROR_OUTPUTS:
        assert (res / "rq2" / name).read_bytes() == (res_two / "rq2" / name).read_bytes(), name
    assert list(read(res, "unsloth_mirrors.csv").columns) == MIRROR_COLUMNS
    assert listing(REPO_RESULTS) == staged.before


def test_mirror_rows_of_the_fixture(mirrored):
    """The mirror leaves the full list and its children join the Qwen2.5-7B base row; the model whose original is not in the network
    stays with its own children; the four bases are on every version."""
    res, done = mirrored.runs["one"]
    assert done.returncode == 0, done.stderr
    table = read(res, "unsloth_mirrors.csv")
    plain = mirrored.plain.set_index(["version", "id"])
    full = table[table["version"] == "full"].set_index("id")
    assert mirrored.mirror not in full.index
    base = hubs_fixture.BASE_IDS["Qwen2.5-7B"]
    assert int(full.loc[base, "children_own"]) == int(plain.loc[("full", base), "children"])
    assert int(full.loc[base, "mirror_children"]) == int(plain.loc[("full", mirrored.mirror), "children"]) > 0
    assert int(full.loc[base, "children_with_mirrors"]) == int(full.loc[base, "children_own"]) + int(full.loc[base, "mirror_children"])
    assert int(full.loc[base, "n_mirrors"]) == 1
    assert mirrored.lonely in full.index
    assert int(full.loc[mirrored.lonely, "children_with_mirrors"]) == int(full.loc[mirrored.lonely, "children_own"]) and int(
        full.loc[mirrored.lonely, "n_mirrors"]) == 0
    assert (table["children_with_mirrors"].astype(int) >= table["children_own"].astype(int)).all()
    for version in VERSIONS:
        part = table[(table["version"] == version) & (table["base"] != "")]
        assert sorted(part["base"]) == sorted(BASE_LABELS), version
        assert (part["rank"] != "").all() and (part["rank_plain"] != "").all()
        assert dict(zip(part["base"], part["id"])) == hubs_fixture.BASE_IDS
        listed = table[(table["version"] == version) & (table["in_top20"] == "True")]
        assert list(listed["rank"].astype(int)) == list(range(1, 21)), version
        assert (listed["children_with_mirrors"].astype(int).diff().dropna() <= 0).all(), version


def test_mirror_note(mirrored):
    """The note carries the label of the third count, says that no kernel is fitted on it and why the two child counts of the case
    study and the hub stage differ, names the three versions and the four bases, and uses no causal wording."""
    res, done = mirrored.runs["one"]
    assert done.returncode == 0, done.stderr
    text = (res / "rq2" / "unsloth_mirrors.md").read_text(encoding="utf-8")
    assert MIRROR_LABEL in text
    for phrase in ("hub table only", "no kernel is fitted", "dated after October 2026", "hubs.md", "unsloth.md", "## The four matched base models"):
        assert phrase in text, phrase
    for version in VERSIONS:
        assert version in text
    for label in BASE_LABELS:
        assert label in text, label
    assert not FORBIDDEN.search(text), FORBIDDEN.search(text)
    assert "\r" not in text and text.endswith("\n")
