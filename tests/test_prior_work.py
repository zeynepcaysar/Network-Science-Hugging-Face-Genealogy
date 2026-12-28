"""Tests of the comparison with Wei et al. 2026 and Chen et al. 2026 (MODEL-07; D-14, D-17), plan 08-15.

rq2_growth/prior_work.py puts our exponent, components and trees beside the figures of the two papers. The figures of the papers are typed again here from the
research of the phase (Wei et al.: arXiv 2604.11618, section 4.1; Chen et al.: ICSE 2026, section 4.3.1 and Table 5), so a slip in the constants of the stage
shows. The stage runs on a hand-made network; its trees and components are counted again here with plain dictionaries.

The tests marked `data` read what the real run committed as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree) and count the real network again.

Run from the repo root after activating the venv:  python -m pytest tests/test_prior_work.py -m "not data and not slow"
                                                   python -m pytest tests/test_prior_work.py -m data -q -rs
"""
import csv
import functools
import re
import subprocess
import sys
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = {"Llama-3.1-8B": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", "Llama"),
         "Mistral-7B": ("mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2", "Mistral"),
         "Qwen2.5-7B": ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", "Qwen"),
         "Gemma-2-9B": ("google/gemma-2-9b", "google/gemma-2-9b-it", "Gemma")}
FILES = ("prior_work.csv", "numbers_prior_work.csv", "prior_work.md")
COLUMNS = ["quantity", "definition", "source", "version", "population", "x_min", "value", "unit", "snapshot", "note"]
OURS, RQ1, WEI, CHEN = "this study", "RQ1", "Wei et al. 2026", "Chen et al. 2026"
WHOLE, LABEL = "whole network", "agreed within the team"
MIN_TAIL = 50
TREES = ("trees", "tree_mean", "tree_largest", "trees_at_most_5", "trees_at_most_5_share", "trees_at_most_10", "trees_at_most_10_share", "trees_above_1000")
COMPONENTS = ("components", "largest_component", "largest_component_share")
WEI_FIGURES = {"models": 685_139, "links": 682_785, "average_degree": 1.99, "components": 29_362, "largest_component": 299_490, "largest_component_share": 0.4370,
               "alpha": 1.92, "goodness_of_fit_d": 0.0198}
CHEN_FIGURES = {"trees": 25_184, "tree_mean": 29, "tree_largest": 32_554, "trees_at_most_5": 20_208, "trees_at_most_5_share": 0.802, "trees_at_most_10": 22_271,
                "trees_at_most_10_share": 0.884, "trees_above_1000": 117}
LEFT_OUT = ("173,593", "173593", "173 593")   # the total that the text of Chen et al. gives for its ten largest clusters: it is not the sum of the paper's own table
LEFT_OUT_SHARE = ("30.7%", "30.7 %", "0.307")   # and the percentage that goes with it
TABLE5 = (32_554, 32_325, 30_617, 23_872, 13_725, 11_187, 9_932, 9_871, 9_510, 9_261)   # the ten rows of Table 5 of Chen et al., read in the paper


def lazy():
    """The stage under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import prior_work
    return prior_work


# ---------------------------------------------------------------- the hand-made network
@functools.lru_cache(maxsize=None)
def world(version):
    """(nodes, edges) of a small whole network: four families with a heavy tail and models outside them.

    Every family has 60, 56 or 52 parents (Gemma 40, so it has no fit), the j-th with 300 / (j + 1) children: enough for a fit at x_min 5, too few in a family at 20. The first
    parent is the matched base model and holds every third parent; the second is its instruct model, a child of the base except for Mistral, where it is a root. One tree
    of Qwen has more than 1,000 models. Outside the families: two pairs, one more root with ten models, and three models without a link.
    """
    nodes, edges = [], []

    def add(name, family, *parents):
        nodes.append((name, 0, family, "user", False))
        edges.extend((p, name, "merge" if len(parents) > 1 else "finetune") for p in parents)
    count = {"full": 60, "no_swarm": 56, "quant_collapsed": 52}[version]
    for base, instruct, family in BASES.values():
        names = [base, instruct] + [f"{family}/p{j:02d}" for j in range(2, 40 if family == "Gemma" else count)]
        for j, name in enumerate(names):
            add(name, family, *([base] if (j == 1 and family != "Mistral") or (j > 1 and j % 3 == 0) else []))
            for i in range(1100 if j == 0 and family == "Qwen" else 300 // (j + 1)):
                add(f"{name}-c{i:04d}", family, name)
    add("merge/both", "Llama;Mistral", "Llama/p10", "Mistral/p10")   # below two roots, and so is its child
    add("merge/child", "Llama;Mistral", "merge/both")
    for pair in ("other/b", "other/a"):
        add(pair, "")
        add(f"{pair}-c", "", pair)
    add("other/ten", "")
    for i in range(9):
        add(f"other/ten-c{i}", "", "other/ten")
    for i in range(3):
        add(f"other/alone{i}", "")
    return nodes, edges


def fake_load_net(version="full", aliases=False, families=None):
    assert families is None, "the comparison is about the whole network"
    return sim_helpers.make_net(*world(version))


def walk_trees(names, edges):
    """({root: number of models below it, itself included}, number of distinct models in these trees), by a walk from every model that has a child and no parent."""
    children, has_parent, sizes, seen_ever = defaultdict(list), {c for _, c in edges}, {}, set()
    for p, c in edges:
        children[p].append(c)
    for name in names:
        if name in has_parent or name not in children:
            continue
        seen, todo = {name}, [name]
        while todo:
            for c in children.get(todo.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
        sizes[name] = len(seen)
        seen_ever |= seen
    return sizes, len(seen_ever)


def join_components(names, edges):
    """The sizes of the connected components, largest first (links read without direction)."""
    up = {name: name for name in names}

    def top(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    for p, c in edges:
        up[top(p)] = top(c)
    return sorted(Counter(top(name) for name in names).values(), reverse=True)


def bare(version):
    """(names, [(parent, child)]) of the hand-made network."""
    nodes, edges = world(version)
    return [n[0] for n in nodes], [e[:2] for e in edges]


@functools.lru_cache(maxsize=None)
def tree_sizes(version):
    return walk_trees(*bare(version))


@functools.lru_cache(maxsize=None)
def components(version):
    return join_components(*bare(version))


def child_counts(version, family=None):
    nodes, edges = world(version)
    counts = Counter(p for p, _, _ in edges)
    return np.array([counts[n[0]] for n in nodes if family is None or family in n[2].split(";")])


class Out:
    """What one run of the stage on the hand-made network gave."""


def run_stage(root, label=None):
    """One run in a temporary results folder, every network the hand-made one."""
    result = Out()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(root / "results"))
        try:
            stage = lazy()
        except ImportError as e:   # before the stage exists every test fails in its own body, not in the fixture
            result.code = str(e)
            return result
        import load
        from rq2lib import tail_fit
        mp.setattr(load, "load_net", fake_load_net)
        if label:
            mp.setattr(tail_fit, "AGREEMENT", label)
        result.code = stage.main([])
    folder = root / "results" / "rq2"
    result.files = sorted(p.name for p in folder.iterdir())
    result.bytes = {name: (folder / name).read_bytes() for name in FILES}
    result.table = pd.read_csv(folder / "prior_work.csv", dtype=str, keep_default_na=False)
    result.numbers = pd.read_csv(folder / "numbers_prior_work.csv", dtype=str, keep_default_na=False)
    result.text = (folder / "prior_work.md").read_text(encoding="utf-8")
    return result


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    return run_stage(tmp_path_factory.mktemp("prior_work"))


def done(out):
    """The module's run, which has to have ended well."""
    assert out.code == 0
    return out


def cell(table, quantity, source, version="", population=WHOLE, x_min=""):
    """The one row of a quantity, source, version, population and x_min."""
    got = table[(table["quantity"] == quantity) & (table["source"] == source) & (table["version"] == version) & (table["population"] == population) & (table["x_min"] == str(x_min))]
    assert len(got) == 1, (quantity, source, version, population, x_min, len(got))
    return got.iloc[0]


def row_of(text, start):
    """The cells of the one markdown row that begins with `start`."""
    got = [line for line in text.splitlines() if line.startswith(f"| {start} |")]
    assert len(got) == 1, (start, len(got))
    return [c.strip() for c in got[0].strip("|").split("|")]


def markdown_tables(text):
    """[(header cells, [row cells])] of every table of a note."""
    out, lines = [], text.splitlines()
    for i, line in enumerate(lines):
        if re.fullmatch(r"\|[-:|]+\|", line):
            rows = []
            for row in lines[i + 1:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            out.append(([c.strip() for c in lines[i - 1].strip("|").split("|")], rows))
    return out


# ---------------------------------------------------------------- the figures of the papers
def test_wei_figures(out):
    """Every figure of Wei et al. stands in the table as the paper gives it, with its section and the date of its snapshot, and in the note."""
    ran = done(out)
    for quantity, value in WEI_FIGURES.items():
        got = cell(ran.table, quantity, WEI, x_min=5 if quantity in ("alpha", "goodness_of_fit_d") else "")
        assert float(got["value"]) == value and "section 4.1" in got["note"] and got["snapshot"] == "3 February 2026", quantity
    for text in ("685,139", "682,785", "1.92", "43.70%", "29,362", "299,490", "0.0198", "3 February 2026", "section 4.1", "https://arxiv.org/abs/2604.11618"):
        assert text in ran.text, text


def test_chen_figures(out):
    """The clusters of Chen et al. are the trees below a root: every figure of the paper with its section and snapshot date."""
    ran = done(out)
    for quantity, value in CHEN_FIGURES.items():
        got = cell(ran.table, quantity, CHEN)
        assert float(got["value"]) == value and "section 4.3.1" in got["note"] and got["snapshot"] == "25 June 2025", quantity
    for text in ("25,184", "20,208", "80.2%", "22,271", "88.4%", "117", "32,554", "25 June 2025", "https://chenbihuan.github.io/paper/icse26-chen-model-supply-chain.pdf"):
        assert text in ran.text, text


def test_chen_inconsistent_total_is_left_out(out):
    """The total and the percentage that the paper's text gives for its ten largest clusters stand nowhere; the note says that text and table disagree, with the sum of the table."""
    ran = done(out)
    for name, content in ran.bytes.items():
        text = content.decode("utf-8")
        assert not [x for x in LEFT_OUT if x in text], name
    assert not [x for x in LEFT_OUT_SHARE if x in ran.text]
    chen = ran.table[ran.table["source"] == CHEN]
    assert not [v for v in chen["value"] if v.startswith("0.307") or v.startswith("30.7")]
    paragraph = [p for p in ran.text.split("\n\n") if "182,854" in p]
    assert len(paragraph) == 1 and "disagree" in paragraph[0] and "Table 5" in paragraph[0] and "left out" in paragraph[0]
    assert sum(TABLE5) == lazy().TABLE5_SUM and f"{sum(TABLE5[:9]):,}" == LEFT_OUT[0]   # the total of the text is the sum of nine rows, not of ten
    assert "first nine rows" in paragraph[0] and "cannot be told" not in paragraph[0]
    source = (ROOT / "rq2_growth" / "prior_work.py").read_text(encoding="utf-8")
    assert not [x for x in ("173,593", "173593", "173_593", "30.7") if x in source]


def test_not_reported(out):
    """A figure that a paper does not report reads "not reported", never 0, empty or a guess; a figure that has another definition reads "not compared" and the note says why."""
    ran = done(out)
    for quantity in TREES:
        assert cell(ran.table, quantity, WEI)["value"] == "not reported", quantity
    for quantity in COMPONENTS:
        assert cell(ran.table, quantity, CHEN)["value"] == "not reported", quantity
    for quantity in ("models", "links", "average_degree"):
        assert cell(ran.table, quantity, CHEN)["value"] == "not compared", quantity
    alpha = ran.table[(ran.table["quantity"] == "alpha") & (ran.table["source"] == CHEN)]
    assert alpha["value"].tolist() == ["not reported"]
    papers = ran.table[ran.table["source"].isin([WEI, CHEN])]
    assert not set(papers["value"]) & {"", "0", "nan", "n/a"}
    header, rows = [t for t in markdown_tables(ran.text) if WEI in t[0]][0]
    by_name = {r[0]: r for r in rows}
    assert by_name["trees"][header.index(WEI)] == "not reported" and by_name["connected components"][header.index(CHEN)] == "not reported"
    assert "\"not compared\"" in ran.text and "\"not reported\"" in ran.text
    assert "names no fitting library" in ran.text


# ---------------------------------------------------------------- the exponent
def test_every_alpha_has_xmin_and_population(out):
    """No exponent stands without its x_min and its population, neither in the table nor in the note."""
    ran = done(out)
    alphas = ran.table[ran.table["quantity"].isin(["alpha", "alpha_se", "alpha_tail"])]
    assert len(alphas) and (alphas["x_min"] != "").all() and (alphas["population"] != "").all()
    assert set(alphas["x_min"][alphas["source"].isin([OURS, RQ1])]) == {"5", "20"}
    seen = 0
    for header, rows in markdown_tables(ran.text):
        if any("alpha" in name for name in header):
            assert "x_min" in header and "population" in header and "version" in header
            for row in rows:
                assert row[header.index("x_min")] and row[header.index("population")]
                seen += 1
    assert seen == 2 + 6 + 24   # the two papers, the whole network at two x_min, the families at two x_min


def test_own_alphas(out):
    """Our exponents are RQ1's fit on the children counts of the whole network and of the models of each family; fewer than 50 models in the tail give n/a and the tail size."""
    ran = done(out)
    from rq2lib import tail_fit
    for version in VERSIONS:
        for population in (WHOLE,) + FAMILIES:
            counts = child_counts(version, None if population == WHOLE else population)
            for x in (5, 20):
                alpha, se, n_tail = tail_fit.tail_alpha(counts, x)
                assert n_tail == int((counts >= x).sum()) == int(cell(ran.table, "alpha_tail", OURS, version, population, x)["value"])   # a count of exactly x_min is in the tail
                got = [cell(ran.table, name, OURS, version, population, x) for name in ("alpha", "alpha_se")]
                if n_tail < MIN_TAIL:
                    assert [g["value"] for g in got] == ["n/a", "n/a"] and "fewer than 50" in got[0]["note"]
                else:
                    assert [float(g["value"]) for g in got] == pytest.approx([alpha, se], rel=1e-7)
    assert cell(ran.table, "alpha", OURS, "full", "Gemma", 5)["value"] == "n/a" and cell(ran.table, "alpha", OURS, "full", "Qwen", 5)["value"] != "n/a"
    assert (child_counts("full") == 5).any() and (child_counts("full") == 20).any()


def test_rq1_constants(out):
    """The rows of RQ1 equal the frozen copy of its committed table, for every version, family and x_min, and name its commit."""
    ran = done(out)
    check_rq1(ran.table)


def check_rq1(table):
    with open(ROOT / "tests" / "fixtures" / "rq1_alpha.csv", encoding="utf-8") as handle:
        real = [r for r in csv.DictReader(line for line in handle if not line.startswith("#")) if r["source"] == "real"]
    assert len(real) == 24 and len(table[table["source"] == RQ1]) == 3 * 24
    for r in real:
        for quantity, column in (("alpha", "alpha"), ("alpha_se", "alpha_se"), ("alpha_tail", "n_tail")):
            got = cell(table, quantity, RQ1, r["version"], r["family"], r["xmin"])
            assert float(got["value"]) == pytest.approx(float(r[column]), rel=1e-7) and "7faadf3" in got["note"]


def test_agreement_label(out, tmp_path):
    """The shared fit carries the label of tail_fit.AGREEMENT in the caption of each table of exponents; the word agreed stands in the note only inside the label."""
    ran = done(out)
    captions = [line for line in ran.text.splitlines() if line.startswith("Table") and "exponent" in line.lower()]
    assert len(captions) == 2 and all(LABEL in line for line in captions)
    assert not re.search(r"\bagreed\b", ran.text.replace(LABEL, "")) and "Person A" not in ran.text
    assert LABEL not in (ROOT / "rq2_growth" / "prior_work.py").read_text(encoding="utf-8")   # one constant, in tail_fit
    other = run_stage(tmp_path, label="some other label")
    assert other.code == 0 and LABEL not in other.text and other.text == ran.text.replace(LABEL, "some other label")


# ---------------------------------------------------------------- trees and components
def test_trees_and_components(out):
    """Models, links, components and trees of every version equal the counts of plain walks over the hand-made network."""
    ran = done(out)
    for version in VERSIONS:
        def value(quantity):
            return float(cell(ran.table, quantity, OURS, version)["value"])
        nodes, edges = world(version)
        sizes, distinct = tree_sizes(version)
        parts, all_sizes = components(version), np.array(list(sizes.values()))
        linked = len({x for e in edges for x in e[:2]})
        want = {"models": len(nodes), "links": len(edges), "average_degree": 2 * len(edges) / len(nodes), "components": len(parts), "largest_component": parts[0],
                "largest_component_share": parts[0] / len(nodes), "largest_component_share_linked": parts[0] / linked, "models_without_link": len(nodes) - linked,
                "trees": len(sizes), "tree_mean": all_sizes.mean(), "tree_largest": all_sizes.max(), "trees_at_most_5": (all_sizes <= 5).sum(),
                "trees_at_most_5_share": (all_sizes <= 5).mean(), "trees_at_most_10": (all_sizes <= 10).sum(), "trees_at_most_10_share": (all_sizes <= 10).mean(),
                "trees_above_1000": (all_sizes > 1000).sum(), "tree_models_summed": all_sizes.sum(), "tree_models_distinct": distinct}
        assert cell(ran.table, "tree_largest_root", OURS, version)["value"] == "Qwen/Qwen2.5-7B" and sizes["Qwen/Qwen2.5-7B"] == all_sizes.max()
        for quantity, expected in want.items():
            assert value(quantity) == pytest.approx(expected, rel=1e-7), (version, quantity)
        assert want["trees_above_1000"] >= 1 and want["tree_models_summed"] > distinct and want["models_without_link"] == 3
        assert 10 in all_sizes and 2 in all_sizes   # a tree of exactly ten models is among those of at most ten


def test_base_rows(out):
    """The four matched base models have the size and rank of their own tree on every version, and the note says whether the instruct model is in it."""
    ran = done(out)
    for version in VERSIONS:
        sizes, _ = tree_sizes(version)
        order = sorted(sizes, key=lambda name: (-sizes[name], name))
        for label, (base, _, family) in BASES.items():
            assert int(cell(ran.table, "base_tree_size", OURS, version, f"base:{label}")["value"]) == sizes[base]
            assert int(cell(ran.table, "base_tree_rank", OURS, version, f"base:{label}")["value"]) == order.index(base) + 1
            assert cell(ran.table, "base_tree_holds_instruct", OURS, version, f"base:{label}")["value"] == str(family != "Mistral")
            assert row_of(ran.text, f"{version} | {label}")[2:4] == [f"{sizes[base]:,}", f"{order.index(base) + 1:,}"]


def test_a_base_model_below_another_root():
    """A base model with a parent has no tree of its own: its size is what lies below it, and the rank reads that it is not a root."""
    stage = lazy()
    nodes, edges = world("full")
    net = sim_helpers.make_net(nodes, edges + [("other/ten", BASES["Llama-3.1-8B"][0], "finetune")])
    got = {(q, p): v for q, p, _, v in stage.base_rows(net, *stage.root_trees.tree_sizes(net))}
    assert got[("base_tree_rank", "base:Llama-3.1-8B")] == "not a root" and got[("base_tree_size", "base:Llama-3.1-8B")] == tree_sizes("full")[0][BASES["Llama-3.1-8B"][0]]
    assert got[("base_tree_rank", "base:Qwen2.5-7B")] == 1 and got[("base_tree_rank", "base:Gemma-2-9B")] == 3   # the tree of other/ten, which holds Llama's, is second


# ---------------------------------------------------------------- the note and the run
def test_note_caveats(out):
    """The note names the three snapshots, what else can explain a difference, the double counting below two roots, the population of each exponent, and the two notes beside it."""
    text = done(out).text
    for part in ("25 June 2025", "3 February 2026", "5 November 2026", "growth", "cleaning", "method", "counts in both trees", "never with the exponent of a family",
                 "a root without a child is no tree", "[alpha_diag.md](alpha_diag.md)", "[condensation.md](condensation.md)", "from the child to the parent"):
        assert part in text, part
    assert not re.search(r"\b(nan|None|inf)\b", text) and "\r" not in text and text.endswith("\n")
    assert not re.search(r"\b(proves?|causes?|because of popularity)\b", text)
    order = [text.index(x) for x in ("## Tail exponent", "## Components and trees", "## What can explain a difference", "## The matched base models")]
    assert order == sorted(order)


def test_table_shape(out):
    """The columns of the plan, a definition and a unit in every row, one row per key, and the numbers file with the same values."""
    ran = done(out)
    table = ran.table
    assert list(table.columns) == COLUMNS and set(table["source"]) == {OURS, RQ1, WEI, CHEN}
    assert (table[["quantity", "definition", "population", "value", "snapshot"]] != "").all().all()
    assert not table.duplicated(["quantity", "source", "version", "population", "x_min"]).any()
    assert set(table["version"][table["source"].isin([OURS, RQ1])]) == set(VERSIONS) and set(table["version"][table["source"].isin([WEI, CHEN])]) == {""}
    numbers = {(r.version, r.family, r.series, r.name_): r.value for r in ran.numbers.rename(columns={"name": "name_"}).itertuples()}
    for r in table.itertuples():
        assert numbers[(r.version, r.population, r.source, r.quantity + (f"_x{r.x_min}" if r.x_min.isdigit() else ""))] == r.value
    assert numbers[("", "", "", "fit_label")] == LABEL


def test_stage_fixture(out, tmp_path):
    """The stage takes no argument, writes its three files and nothing else, and a second run gives the same bytes."""
    ran = done(out)
    again = run_stage(tmp_path)
    assert again.code == 0 and ran.files == again.files == sorted(FILES)
    assert again.bytes == ran.bytes
    assert all(b"\r" not in content for content in ran.bytes.values())


def test_stops_before_writing(tmp_path, monkeypatch, capsys):
    """An unknown argument exits 2; missing data end the run with 1 and a message; neither writes a file."""
    stage = lazy()
    import load
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "results"))
    with pytest.raises(SystemExit) as stop:
        stage.main(["--versions", "full"])
    assert stop.value.code == 2
    monkeypatch.setattr(load, "DATA", tmp_path / "nothing")
    assert stage.main([]) == 1 and "not found" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


# ---------------------------------------------------------------- what the real run committed
@functools.lru_cache(maxsize=None)
def blob(name):
    """Text of results/rq2/<name> at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout.decode("utf-8")


@functools.lru_cache(maxsize=None)
def committed():
    return pd.read_csv(StringIO(blob("prior_work.csv")), dtype=str, keep_default_na=False)


@functools.lru_cache(maxsize=None)
def real_network(version):
    """(model ids, [(parent, child)] as node positions) of the whole network of a version."""
    import load
    net = load.load_net(version)
    return net.ids.tolist(), list(zip(net.parent.tolist(), net.child.tolist()))


@functools.lru_cache(maxsize=None)
def real_trees(version):
    """({root id: size}, distinct models) of the whole network, by a walk from every root."""
    ids, edges = real_network(version)
    sizes, distinct = walk_trees(range(len(ids)), edges)
    return {ids[root]: size for root, size in sizes.items()}, distinct


def real_value(quantity, version, population=WHOLE, x_min=""):
    return cell(committed(), quantity, OURS, version, population, x_min)["value"]


@pytest.mark.data
def test_real_alpha_equals_alpha_diag():
    """The exponents of the whole network and of the families are those of the exponent diagnostic, with the same standard errors and tails."""
    diag = pd.read_csv(StringIO(blob("alpha_diag.csv")), dtype=str, keep_default_na=False)
    diag = diag[diag["source"] == "real"].set_index(["version", "population", "x_min"])
    for version in VERSIONS:
        for population in (WHOLE,) + FAMILIES:
            for x in ("5", "20"):
                row = diag.loc[(version, population, x)]
                got = [float(real_value(q, version, population, x)) for q in ("alpha", "alpha_se", "alpha_tail")]
                assert got == pytest.approx([float(row["alpha"]), float(row["se"]), float(row["n_tail"])], rel=1e-7), (version, population, x)


@pytest.mark.data
def test_rq1_rows_equal_the_fixture():
    """RQ1's rows equal the frozen copy of its table, and our exponents of the families reproduce them to six digits."""
    check_rq1(committed())
    for version in VERSIONS:
        for family in FAMILIES:
            for x in (5, 20):
                rq1 = float(cell(committed(), "alpha", RQ1, version, family, x)["value"])
                assert float(real_value("alpha", version, family, x)) == pytest.approx(rq1, abs=5e-7), (version, family, x)


@pytest.mark.data
@pytest.mark.parametrize("version", VERSIONS)
def test_tree_counts_recomputed(version):
    """Every tree figure equals a walk from every root of the real network, and the sizes count the merged models more than once."""
    sizes, distinct = real_trees(version)
    all_sizes = np.array(list(sizes.values()))
    want = {"trees": len(sizes), "tree_mean": all_sizes.mean(), "tree_largest": all_sizes.max(), "trees_at_most_5": (all_sizes <= 5).sum(), "trees_at_most_5_share": (all_sizes <= 5).mean(),
            "trees_at_most_10": (all_sizes <= 10).sum(), "trees_at_most_10_share": (all_sizes <= 10).mean(), "trees_above_1000": (all_sizes > 1000).sum(),
            "tree_models_summed": all_sizes.sum(), "tree_models_distinct": distinct}
    for quantity, expected in want.items():
        assert float(real_value(quantity, version)) == pytest.approx(expected, rel=1e-7), quantity
    assert all_sizes.sum() > distinct and real_value("tree_largest_root", version) == min(sizes, key=lambda name: (-sizes[name], name))


@pytest.mark.data
@pytest.mark.parametrize("version", VERSIONS)
def test_component_share_recomputed(version):
    """Models, links, components and the share of the largest one equal a union of the links written here."""
    ids, edges = real_network(version)
    parts, linked = join_components(range(len(ids)), edges), len({x for e in edges for x in e})
    want = {"models": len(ids), "links": len(edges), "average_degree": 2 * len(edges) / len(ids), "components": len(parts), "largest_component": parts[0],
            "largest_component_share": parts[0] / len(ids), "largest_component_share_linked": parts[0] / linked, "models_without_link": len(ids) - linked}
    for quantity, expected in want.items():
        assert float(real_value(quantity, version)) == pytest.approx(expected, rel=1e-7), quantity
    assert len(ids) == {"full": 968_595, "no_swarm": 865_960, "quant_collapsed": 770_303}[version]


@pytest.mark.data
@pytest.mark.parametrize("version", VERSIONS)
def test_base_rows_recomputed(version):
    """Size and rank of the tree of each matched base model equal the walks, and the instruct model is in it exactly when it is no root and lies below."""
    sizes, _ = real_trees(version)
    order = {name: i + 1 for i, name in enumerate(sorted(sizes, key=lambda name: (-sizes[name], name)))}
    ids, edges = real_network(version)
    parents = defaultdict(list)
    for p, c in edges:
        parents[ids[c]].append(ids[p])
    for label, (base, instruct, _) in BASES.items():
        above, todo = set(), [instruct]
        while todo:   # everything above the instruct model
            fresh = [p for p in parents.get(todo.pop(), ()) if p not in above]
            above.update(fresh)
            todo += fresh
        assert [int(real_value(q, version, f"base:{label}")) for q in ("base_tree_size", "base_tree_rank")] == [sizes[base], order[base]], label
        assert real_value("base_tree_holds_instruct", version, f"base:{label}") == str(base in above), label


@pytest.mark.data
def test_committed_note():
    """The committed note has the label of the fit and the figures of the papers, and neither figure of Chen et al. that disagrees with the paper's own table."""
    text = blob("prior_work.md")
    assert LABEL in text and not re.search(r"\bagreed\b", text.replace(LABEL, ""))
    for name in FILES:
        assert not [x for x in LEFT_OUT if x in blob(name)], name
    for part in ("685,139", "682,785", "43.70%", "25,184", "32,554", "182,854", "disagree"):
        assert part in text, part
    papers = committed()[committed()["source"].isin([WEI, CHEN])]
    assert set(papers["value"][~papers["value"].isin(["not reported", "not compared"])].astype(float)) == set(WEI_FIGURES.values()) | set(CHEN_FIGURES.values())
    for version in VERSIONS:
        assert f"{int(real_value('trees', version)):,} on {version}" in text and f"{float(real_value('alpha', version, x_min=5)):.3f} on {version}" in text
