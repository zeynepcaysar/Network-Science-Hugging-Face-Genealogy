"""Tests of the condensation stage (MODEL-06), plan 08-14: which share of a month's links goes to that month's top model and top 10 models.

rq2_growth/condensation.py reads the replicate files of the ladder (rq2lib.ladder_runs.measure stored the monthly counts) and the real networks, and writes
one table, one numbers file, one note and one figure. It grows nothing. The shares themselves are rq2lib.validation.concentration, tested in
tests/test_validation.py; here the expected values are counted again from plain lists of links.

The tests build their own small world: a hand-made network of the four families (with the matched base models, a merge of two families, a family that starts
late and has a month without links), and replicate files with known numbers under the stamp of hand-made tasks in a temporary data folder.

Run from the repo root after activating the venv:  python -m pytest tests/test_condensation.py -m "not data and not slow"
"""
import functools
import hashlib
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
AGED = ("M3", "joint")
BASES = {"Llama-3.1-8B": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", "Llama"),
         "Mistral-7B": ("mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2", "Mistral"),
         "Qwen2.5-7B": ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", "Qwen"),
         "Gemma-2-9B": ("google/gemma-2-9b", "google/gemma-2-9b-it", "Gemma")}
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)][:34]   # 2024-01 to 2026-10
FILES = ("condensation.csv", "numbers_condensation.csv", "condensation.md", "condensation.png")
COLUMNS = ["version", "group", "network", "reading", "top", "month", "share", "lo", "hi", "links", "n_networks", "provisional"]
N_SEEDS = 5
RULE_STAMP = "stamp-of-the-closed-rule"


def add_paths():
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def lazy():
    """The stage under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    add_paths()
    import condensation
    return condensation


def rng_of(*key):
    """A numpy generator whose stream is the md5 of the key, so every value of the world is fixed and independent of the code under test."""
    return np.random.default_rng(int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:12], 16))


# ---------------------------------------------------------------- the hand-made real network
def sec(month, day=1, hour=0):
    return int(datetime(int(month[:4]), int(month[5:]), day, hour, tzinfo=timezone.utc).timestamp())


def make_world():
    """(nodes, edges): lists of (id, second, families, author, swarm) and (parent, child, rel) of a network of the four families, fixed by hand rules.

    Every family has its matched base and instruct model and 11 more parents dated 2023-11. Links per month are skewed towards the base model. Gemma has no
    link in 2024-01 and 2024-02 (it starts late) nor in 2025-05; Llama has links in 2023-12, before the window; three merges belong to Llama and Mistral.
    """
    nodes, edges = [], []
    for label, (base, instruct, family) in BASES.items():
        parents = [base, instruct] + [f"{family}/p{i:02d}" for i in range(11)]
        nodes += [(p, sec("2023-11"), family, "org", False) for p in parents]
        edges.append((base, instruct, "finetune"))
        weight = np.array([12.0, 6.0] + [1.0] * 11)
        for month in (["2023-12"] if family == "Llama" else []) + MONTHS:
            if family == "Gemma" and month in ("2024-01", "2024-02", "2025-05"):
                continue
            rng = rng_of("world", family, month)
            n = int(rng.integers(3, 40))
            for j, p in enumerate(rng.choice(len(parents), size=n, p=weight / weight.sum())):
                name = f"{family}/c{month}-{j:02d}"
                nodes.append((name, sec(month, 1 + j % 28, j % 24), family, "user", False))
                edges.append((parents[int(p)], name, "adapter"))
    for j in range(3):   # a model of two families counts in the network of each
        name = f"merge/m{j}"
        nodes.append((name, sec("2024-03", 5 + j), "Llama;Mistral", "user", False))
        edges += [("Llama/p00", name, "merge"), ("Mistral/p00", name, "merge")]
    return nodes, edges


NODES, EDGES = make_world()


def world_of(families):
    """The lists of the network of some families: their models and the links between them, as load_net(families=...) gives them."""
    want = set(families)
    nodes = [n for n in NODES if want & set(n[2].split(";"))]
    kept = {n[0] for n in nodes}
    return nodes, [e for e in EDGES if e[0] in kept and e[1] in kept]


def fake_load_net(version="full", aliases=False, families=None):
    return sim_helpers.make_net(*world_of(families or FAMILIES))


@functools.lru_cache(maxsize=None)
def links_of(group):
    """[(parent, month of the child)] of a group: pooled, a family, or base:<label> (the models below the base and its instruct model)."""
    if group.startswith("base:"):
        base, instruct, _ = BASES[group[5:]]
        inside = {base, instruct}
        inside |= {c for p, c, _ in EDGES if p in inside}   # the children of the hand network have no children, so one step is the subtree
        nodes, edges = [n for n in NODES if n[0] in inside], [e for e in EDGES if e[0] in inside and e[1] in inside]
    else:
        nodes, edges = world_of(FAMILIES if group == "pooled" else (group,))
    when = {n[0]: datetime.fromtimestamp(n[1], timezone.utc).strftime("%Y-%m") for n in nodes}
    return [(p, when[c]) for p, c, _ in edges], len(nodes)


def counted(group, reading, top, month):
    """(share, links) of one month counted from the list of links; (NaN, 0) when there is no link."""
    links, _ = links_of(group)
    mine = Counter(p for p, m in links if (m == month if reading == "month" else m <= month))
    total = sum(mine.values())
    return (sum(n for _, n in mine.most_common(top)) / total if total else float("nan")), total


# ---------------------------------------------------------------- the hand-made replicate files
@functools.lru_cache(maxsize=None)
def monthly_links(group):
    return np.array([counted(group, "month", 1, m)[1] for m in MONTHS])


def arrays_of(version, group, rung, index):
    """The monthly arrays of one simulated network, the names of ladder_runs.measure: the links of the real group, and drawn counts for the tops."""
    rng = rng_of("net", version, group, rung, index)
    links = monthly_links(group)
    top1 = np.maximum(np.minimum(links, 1), np.floor(links * rng.uniform(0.1, 0.5, 34)).astype(np.int64))   # a month with a link has a top model
    top10 = np.floor(top1 + (links - top1) * rng.uniform(0.3, 0.9, 34)).astype(np.int64)
    so_far = rng.uniform(0.05, 0.4, 34)
    begun = np.array([counted(group, "so_far", 1, m)[1] for m in MONTHS]) > 0
    return {"links": links, "top1_new": top1, "top10_new": top10, "top1_so_far": np.where(begun, so_far, np.nan),
            "top10_so_far": np.where(begun, so_far + 0.3, np.nan), "kmax_over_n": np.array(0.02 + 0.05 * rng.random())}


def steps_of(rung):
    return 0.000625 if rung in AGED else 0.00015625


def fake_task_of(version, group, rung):
    """A task of the hand-made world: the key of a real task with N_SEEDS seeds and a spec that is aging for M3 and the joint fit."""
    from rq2lib import ladder
    seeds = (ladder.POOLED_SEEDS if group == "pooled" else ladder.FAMILY_SEEDS)[:N_SEEDS]
    spec = {"rung": rung, "rule": None, "a": 0.05, "beta": 1.0, "eta": None, "aging": ({"bins": [0, 30], "factors": [1.0, 0.5]} if rung in AGED else None),
            "sigma": None, "source": {}}
    return {"block": "ladder", "version": version, "group": group, "rung": rung, "seeds": tuple(seeds), "spec": spec, "step": steps_of(rung)}


def write_world(skip=(), rule_stamp=RULE_STAMP, versions=VERSIONS):
    """Replicate files of the hand-made world under load.DATA; skip is a set of (version, group, rung, index) left out."""
    from rq2lib import ladder_runs
    for v in versions:
        for g in GROUPS:
            for r in RUNGS:
                task = fake_task_of(v, g, r)
                for i, seed in enumerate(task["seeds"]):
                    if (v, g, r, i) in skip:
                        continue
                    arrays = arrays_of(v, g, r, i)
                    if r in AGED:
                        arrays["rule_stamp"] = np.array(rule_stamp)
                    ladder_runs.write(ladder_runs.path_for(task, seed), arrays, ladder_runs.stamp_for(task, seed))


def setup_world(monkeypatch, root):
    """Point the loader and the results at root, give the stage the hand network, the hand-made tasks and the closed rule's stamp; growing a network raises."""
    add_paths()
    import ladder_table
    import load
    from rq2lib import ladder, validation_rule

    def refuse(*args, **kwargs):
        raise AssertionError("a network was grown")
    monkeypatch.setattr(load, "DATA", root / "data")
    monkeypatch.setattr(load, "load_net", fake_load_net)
    monkeypatch.setattr(load, "simulate", refuse)
    monkeypatch.setattr(ladder, "grow", refuse)
    monkeypatch.setenv("HFG_RESULTS", str(root / "results"))
    monkeypatch.setattr(ladder_table, "task_of", fake_task_of)
    monkeypatch.setattr(validation_rule, "rule_stamp", lambda source=None: RULE_STAMP)
    folder = root / "results" / "rq2"
    folder.mkdir(parents=True)
    pd.DataFrame([("ladder_step", "", "", "", "checked_on_aged", "no_swarm, full, quant_collapsed"), ("ladder_step", "", "", "", "checked_on_aging_free", "not checked: the finest step that was run"),
                  ("ladder_step", "", "", "", "chosen_divisor_aged", "1"), ("ladder_step", "", "", "", "chosen_divisor_aging_free", "4"),
                  ("ladder_step", "", "", "", "chosen_step_aged", "0.000625"), ("ladder_step", "", "", "", "chosen_step_aging_free", "0.00015625")],
                 columns=["stage", "version", "family", "series", "name", "value"]).to_csv(folder / "numbers_ladder_step.csv", index=False)
    return folder


@pytest.fixture
def world(tmp_path, monkeypatch):
    return setup_world(monkeypatch, tmp_path)


class Out:
    """What one run of the stage on the hand-made world gave (the patches are gone when it is read)."""


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    result = Out()
    with pytest.MonkeyPatch.context() as mp:
        root = tmp_path_factory.mktemp("condensation")
        result.folder = setup_world(mp, root)
        write_world()
        try:
            result.code = lazy().main([])
        except ImportError as e:   # before the stage exists every test fails in its own body, not in this fixture
            result.code = str(e)
        if result.code == 0:
            result.table = pd.read_csv(result.folder / "condensation.csv", dtype={"month": str, "provisional": str}, keep_default_na=False, na_values={"share": [""], "lo": [""], "hi": [""]})
            result.numbers = pd.read_csv(result.folder / "numbers_condensation.csv", dtype=str, keep_default_na=False)
            result.text = (result.folder / "condensation.md").read_text(encoding="utf-8")
        result.bytes = {name: (result.folder / name).read_bytes() for name in FILES if (result.folder / name).is_file()}
    return result


def done(out):
    """The module's run, which has to have ended well."""
    assert out.code == 0
    return out


def pick(table, version, group, network, reading, top):
    got = table[(table["version"] == version) & (table["group"] == group) & (table["network"] == network) & (table["reading"] == reading) & (table["top"] == top)]
    return got.set_index("month")


def number(numbers, version, group, network, name):
    got = numbers[(numbers["version"] == version) & (numbers["family"] == group) & (numbers["series"] == network) & (numbers["name"] == name)]
    assert len(got) == 1, (version, group, network, name, len(got))
    return got["value"].iloc[0]


# ---------------------------------------------------------------- the tables
def test_rows_complete(out):
    """Three versions; pooled and four families with the real network and seven rungs; the four bases with the real network only; 34 months, two readings, two tops, one k_max row."""
    ran = done(out)
    table = ran.table
    assert list(table.columns) == COLUMNS and set(table["provisional"]) == {"False"}
    want = [(v, g, n) for v in VERSIONS for g in GROUPS + tuple(f"base:{b}" for b in BASES) for n in (("real",) if g.startswith("base:") else ("real",) + RUNGS)]
    cells = table.groupby(["version", "group", "network"], sort=False)
    assert list(cells.groups) == want or [k for k, _ in cells] == want
    for _, part in cells:
        got = list(zip(part["reading"], part["top"], part["month"]))
        assert got == [(r, t, m) for r in ("month", "so_far") for t in (1, 10) for m in MONTHS] + [("kmax_over_n", 1, "")]
    assert set(table["n_networks"][table["network"] == "real"]) == {0}


def test_real_series(out):
    """Monthly and cumulative shares of the real rows equal the shares counted from the list of links; a month without links is empty, never 0, and counted."""
    ran = done(out)
    for version in ("full", "quant_collapsed"):
        for group in GROUPS + tuple(f"base:{b}" for b in BASES):
            for reading in ("month", "so_far"):
                for top in (1, 10):
                    rows = pick(ran.table, version, group, "real", reading, top)
                    want = [counted(group, reading, top, m) for m in MONTHS]
                    np.testing.assert_allclose(rows["share"].to_numpy(float), [w[0] for w in want], rtol=1e-7, equal_nan=True)
                    assert rows["links"].tolist() == [w[1] for w in want] and rows["lo"].isna().all() and rows["hi"].isna().all()
    gemma = pick(ran.table, "full", "Gemma", "real", "month", 1)
    empty = gemma.index[gemma["share"].isna()].tolist()
    assert empty == ["2024-01", "2024-02", "2025-05"] and gemma.loc[empty, "links"].tolist() == [0, 0, 0] and (gemma["share"].dropna() > 0).all()
    assert number(ran.numbers, "full", "Gemma", "real", "months_without_links") == "3" and number(ran.numbers, "full", "Llama", "real", "months_without_links") == "0"
    few = sum(0 < counted("Gemma", "month", 1, m)[1] <= 10 for m in MONTHS)
    assert few > 0 and number(ran.numbers, "full", "Gemma", "real", "months_at_most_10_links") == str(few)
    assert "early months of a small family say little" in ran.text


def test_small_families_are_named_only_where_there_are_some(out):
    """The clause on small families stands only when a family has a month with one to ten links (IN-07 of the Phase 8 review)."""
    condensation = sys.modules["condensation"]
    ran = done(out)
    numbers = ran.numbers.copy()
    numbers.loc[(numbers["name"] == "months_at_most_10_links") & numbers["family"].isin(FAMILIES), "value"] = "0"
    text = "\n".join(condensation.gap_lines(condensation.lookup(numbers), VERSIONS))
    assert "small family" not in text and "In a month with at most ten links the top 10 share is 1 whatever the rule" in text


def test_first_and_last_year(out):
    """The 12-month means of the real series are over the months with links, and the word of the change follows the fixed limit of five percentage points."""
    ran = done(out)
    condensation = lazy()
    assert condensation.LEVEL == 0.05
    seen = set()
    for group in GROUPS:
        for reading in ("month", "so_far"):
            for top in (1, 10):
                series = np.array([counted(group, reading, top, m)[0] for m in MONTHS])
                first, last = np.nanmean(series[:12]), np.nanmean(series[-12:])
                name = f"{reading}_top{top}"
                assert float(number(ran.numbers, "full", group, "real", f"{name}_first12")) == pytest.approx(first, rel=1e-7)
                assert float(number(ran.numbers, "full", group, "real", f"{name}_last12")) == pytest.approx(last, rel=1e-7)
                assert float(number(ran.numbers, "full", group, "real", f"{name}_change")) == pytest.approx(last - first, rel=1e-6)
                word = "stays level" if abs(last - first) < 0.05 else "rises" if last > first else "falls"
                assert number(ran.numbers, "full", group, "real", f"{name}_word") == word
                seen.add(word)
    assert len(seen) > 1
    assert number(ran.numbers, "full", "Gemma", "real", "first12_months") == "10" and number(ran.numbers, "full", "Gemma", "real", "last12_months") == "12"
    assert condensation.word_of(0.05) == "rises" and condensation.word_of(-0.05) == "falls" and condensation.word_of(0.0499) == "stays level" and condensation.word_of(float("nan")) == "n/a"


def test_bands_from_replicates(out):
    """The share, lo and hi of a rung are the median and the 2.5 and 97.5 percentiles over its networks, month by month; so are the 12-month means and k_max over N."""
    ran = done(out)
    for version, group, rung in (("full", "pooled", "M1"), ("no_swarm", "Gemma", "M3"), ("quant_collapsed", "Qwen", "gamma")):
        nets = [arrays_of(version, group, rung, i) for i in range(N_SEEDS)]
        has = nets[0]["links"] > 0
        for reading in ("month", "so_far"):
            for top in (1, 10):
                if reading == "month":
                    matrix = np.array([[a[f"top{top}_new"][j] / a["links"][j] if a["links"][j] else np.nan for j in range(34)] for a in nets])
                    there = has
                else:
                    matrix = np.array([a[f"top{top}_so_far"] for a in nets])
                    there = np.isfinite(matrix[0])
                rows = pick(ran.table, version, group, rung, reading, top)
                real = np.array([counted(group, reading, top, m)[0] for m in MONTHS])   # not the written share, which is cut to 8 digits: a share on a limit is inside
                for column, wanted in (("share", np.median(matrix[:, there], axis=0)), ("lo", np.percentile(matrix[:, there], 2.5, axis=0)), ("hi", np.percentile(matrix[:, there], 97.5, axis=0))):
                    np.testing.assert_allclose(rows[column].to_numpy(float)[there], wanted, rtol=1e-7)
                    assert rows[column][~there].isna().all()
                assert rows["n_networks"].tolist() == [N_SEEDS if t else 0 for t in there]
                assert rows["links"].tolist() == pick(ran.table, version, group, "real", reading, top)["links"].tolist()
                last = np.nanmean(matrix[:, -12:], axis=1)
                name = f"{reading}_top{top}"
                assert float(number(ran.numbers, version, group, rung, f"{name}_last12")) == pytest.approx(np.median(last), rel=1e-7)
                lo, hi = np.percentile(last, [2.5, 97.5])
                assert float(number(ran.numbers, version, group, rung, f"{name}_last12_lo")) == pytest.approx(lo, rel=1e-7)
                assert float(number(ran.numbers, version, group, rung, f"{name}_last12_hi")) == pytest.approx(hi, rel=1e-7)
                truth = np.nanmean(real[-12:])
                assert number(ran.numbers, version, group, rung, f"{name}_last12_real") == ("above" if truth > hi else "below" if truth < lo else "inside")
                low, high = np.percentile(matrix[:, there], [2.5, 97.5], axis=0)
                months = {"above": int((real[there] > high).sum()), "below": int((real[there] < low).sum())}
                assert {k: int(number(ran.numbers, version, group, rung, f"{name}_months_{k}")) for k in months} == months
                assert int(number(ran.numbers, version, group, rung, f"{name}_months_inside")) == int(there.sum()) - sum(months.values())
        k = [float(a["kmax_over_n"]) for a in nets]
        row = pick(ran.table, version, group, rung, "kmax_over_n", 1).iloc[0]
        assert row["share"] == pytest.approx(np.median(k), rel=1e-7) and row["lo"] == pytest.approx(np.percentile(k, 2.5), rel=1e-7) and row["hi"] == pytest.approx(np.percentile(k, 97.5), rel=1e-7)


@pytest.mark.parametrize("case", ["missing", "other_rule"])
def test_a_bad_replicate_stops_the_stage(world, capsys, case):
    """A missing file of one seed, or a network with aging read under another rule, ends the stage with exit 1 before anything is written, also with --provisional."""
    condensation = lazy()
    if case == "missing":
        write_world(skip={("no_swarm", "Qwen", "M1", 3)}, versions=("no_swarm",))
    else:
        write_world(rule_stamp="another rule", versions=("no_swarm",))
    assert condensation.main(["--versions", "no_swarm", "--provisional"]) == 1
    err = capsys.readouterr().err
    assert ("ladder_run.py" in err and "no_swarm Qwen M1" in err) if case == "missing" else "rule" in err
    assert not [name for name in FILES if (world / name).exists()]


def test_universe_is_the_family(mini, monkeypatch):
    """Through the real loader on the fixture data: a family's shares are read on its own network, and the pooled network gives other numbers."""
    condensation = lazy()
    from rq2lib import groups
    monkeypatch.setattr(groups, "BASE_PAIRS", tuple((label, base, base) for label, base, _ in groups.BASE_PAIRS))   # the fixture has no instruct models
    got = condensation.real_side("full")
    assert list(got) == list(GROUPS) + [f"base:{b}" for b in BASES]
    nodes, edges = mini.load_tables("full", families=("Llama",))
    when = dict(zip(nodes["id"], nodes["created_at"].dt.strftime("%Y-%m")))
    august = Counter(p for p, c in zip(edges["parent"], edges["child"]) if when[c] == "2024-08")
    at = MONTHS.index("2024-08")
    assert got["Llama"]["links"][at] == sum(august.values()) and got["Llama"]["shares"][("month", 1)][at] == pytest.approx(max(august.values()) / sum(august.values()))
    assert got["pooled"]["links"][at] > got["Llama"]["links"][at] and got["pooled"]["shares"][("month", 1)][at] != got["Llama"]["shares"][("month", 1)][at]
    assert got["Llama"]["n_nodes"] == len(nodes) < got["pooled"]["n_nodes"]


def test_kmax_row(out):
    """The k_max row of a group is the child count of its largest model over its number of models, with all its links behind it."""
    ran = done(out)
    for group in GROUPS + tuple(f"base:{b}" for b in BASES):
        links, n = links_of(group)
        row = pick(ran.table, "no_swarm", group, "real", "kmax_over_n", 1).iloc[0]
        assert row["share"] == pytest.approx(max(Counter(p for p, _ in links).values()) / n, rel=1e-7) and row["links"] == len(links) and row["n_networks"] == 0
        assert number(ran.numbers, "no_swarm", group, "real", "models") == str(n)


# ---------------------------------------------------------------- the note
def test_note(out):
    """Both definitions, the universe, the months skipped, the steps, the base table with n/a, the declaration word for word; no condensed network, no ranking of rungs, no vote."""
    ran = done(out)
    condensation = lazy()
    from rq2lib import heldout, score_table
    text, low = ran.text, ran.text.lower()
    for sentence in (condensation.MONTH_TEXT, condensation.SO_FAR_TEXT, condensation.UNIVERSE_TEXT, condensation.KMAX_TEXT, condensation.READING_TEXT, condensation.TIES_TEXT):
        assert sentence in text
    assert "top-1 and top-10 share of new edges over time" in condensation.READING_TEXT and "most new children in that month" in condensation.MONTH_TEXT
    assert "own network" in condensation.UNIVERSE_TEXT and "node index" in condensation.TIES_TEXT
    assert "Gemma 3" in text.split("## Months without links")[1].split("\n## ")[0]
    assert all(line in text for line in score_table.step_section(out.folder / "numbers_ladder_step.csv") if line) and "0.000625" in text and "0.00015625" in text
    assert heldout.HELD_OUT_DECLARATION in text and score_table.PHASE8_KNEW in text
    base = text.split("## The matched base models")[1].split("\n## ")[0]
    rows = [l for l in base.split("\n") if l.startswith("| ") and "base model" not in l]
    assert len(rows) == 12 and all(l.endswith("| n/a |") for l in rows) and score_table.BASE_REASON in base
    assert "No network is called condensed" in text and "is condensed" not in low
    assert "adds no vote" in low
    for word in ("winner", "best model", "best rung", "causes", "caused by", "proves", "fails"):
        assert word not in low, word
    first = text.split("\n\n")[0].split("\n")
    for version in VERSIONS:
        for group in GROUPS:
            line = [l for l in first if l.startswith(f"On {version}, {condensation.GROUP_TEXT[group]}:")]
            assert len(line) == 1, (version, group)
            for top in (1, 10):
                for part in ("first12", "last12"):
                    assert format(float(number(ran.numbers, version, group, "real", f"month_top{top}_{part}")), ".3g") in line[0]
                assert number(ran.numbers, version, group, "real", f"month_top{top}_word") in line[0]
                holding = [condensation.SHORT[r] for r in RUNGS if number(ran.numbers, version, group, r, f"month_top{top}_last12_real") == "inside"]
                clause = line[0].split("inside the band of ")[1 if top == 1 else 2]
                assert all(re.search(rf"\b{re.escape(s)}(?!\w)", clause) for s in holding) if holding else clause.startswith("no rung")


def test_run_and_correction(out, monkeypatch):
    """The Run section forms the numbers of networks from the rungs, and with the frozen readings the note shows what the correction changed in the reading."""
    ran = done(out)
    condensation = lazy()
    from rq2lib import correction, ladder
    monkeypatch.setattr(ladder, "default_rungs", lambda: RUNGS + ("M1p_upper",))
    monkeypatch.setattr(correction, "read", lambda table: None)
    steps = {"provisional": False, "n_networks": N_SEEDS, "steps": []}
    text = condensation.render_note(ran.numbers, VERSIONS, steps)
    assert "(all 12,000 networks of the 8 rungs of its request; this note reads the 10,500 of the 7 rungs above)" in text.split("## Run")[1]
    assert "## Corrected after the first score" not in text
    now = correction.share_rows(ran.numbers[ran.numbers["version"] != ""])
    old = now.assign(**{c: pd.to_numeric(now[c]) for c in ("real", "median", "lo", "hi")})
    first = (old["version"] == "full") & (old["group"] == "Llama") & (old["rung"] == "M1") & (old["statistic"] == "month_top1_last12")
    old.loc[first, "direction"] = "elsewhere"
    monkeypatch.setattr(correction, "read", lambda table: old)
    text = condensation.render_note(ran.numbers, VERSIONS, steps)
    section = text.split("## Corrected after the first score")[1].split("\n## ")[0]
    assert "1 of 210 readings of M1 and M2" in section and "1 of 210 readings of M1 and M2" in text.split("\n\n")[0].split("\n")[-1]
    assert "| full | Llama | M1 | of the month, top 1, mean of the last 12 months |" in section and "| elsewhere |" in section


def test_every_number_is_traced(out):
    """Each number in the tables of the note is, to three digits, a number of the numbers file."""
    ran = done(out)
    known = set()
    for value in ran.numbers["value"]:
        try:
            known.add(format(float(value), ".3g"))
        except ValueError:
            pass
    token = r"-?\d[\d,]*\.?\d*(?:e[+-]?\d+)?"
    checked = 0
    for line in [l for l in ran.text.split("\n") if l.startswith("| ") and "---" not in l]:
        for cell in line.strip("| ").split(" | "):
            if re.fullmatch(rf"{token}( \({token} to {token}\)( \w+)?| / {token} / {token})?", cell.strip()):
                for found in re.findall(token, cell):
                    checked += 1
                    assert format(float(found.replace(",", "")), ".3g") in known, (line, found)
    assert checked > 1000


# ---------------------------------------------------------------- the run
def test_same_bytes(out, tmp_path, monkeypatch):
    """Two runs give the same csv, numbers, note and figure."""
    ran = done(out)
    folder = setup_world(monkeypatch, tmp_path)
    write_world()
    assert lazy().main([]) == 0
    assert sorted(ran.bytes) == sorted(FILES)
    for name in FILES:
        assert (folder / name).read_bytes() == ran.bytes[name], name
    assert ran.bytes["condensation.png"][:8] == b"\x89PNG\r\n\x1a\n" and b"Software" not in ran.bytes["condensation.png"] and b"\r" not in ran.bytes["condensation.md"]


def test_no_network_is_grown(world):
    """With ladder.grow and load.simulate patched to raise (setup_world) the stage still runs; the patch does raise."""
    import load
    from rq2lib import ladder
    write_world(versions=("no_swarm",))
    with pytest.raises(AssertionError, match="grown"):
        ladder.grow(None, None, None)
    with pytest.raises(AssertionError, match="grown"):
        load.simulate(None)
    assert lazy().main(["--versions", "no_swarm", "--provisional"]) == 0
    table = pd.read_csv(world / "condensation.csv", dtype=str, keep_default_na=False)
    assert set(table["version"]) == {"no_swarm"} and set(table["provisional"]) == {"True"}
    assert (world / "condensation.md").read_text(encoding="utf-8").startswith("Provisional run")


def test_arguments(world, capsys):
    """A subset of versions needs --provisional (exit 2, nothing written); no argument can move a parameter, and no parameter file is one of this stage."""
    condensation = lazy()
    from rq2lib import ladder
    assert condensation.main(["--versions", "full"]) == 2 and "--provisional" in capsys.readouterr().err
    assert not [name for name in FILES if (world / name).exists()]
    options = {o for action in condensation.build_parser()._actions for o in action.option_strings}
    assert options == {"-h", "--help", "--versions", "--provisional"}
    assert not [name for name in ladder.PARAM_FILES if "condensation" in name]


def test_figure_axes(out):
    """Pooled and the four families label the rows, the versions the columns, with one k_max panel per row; the real top-1 line is thinner than the top-10 line."""
    ran = done(out)
    condensation = lazy()
    import matplotlib.pyplot as plt
    fig = condensation.figure(ran.table, list(VERSIONS))
    try:
        assert len(fig.axes) == 5 * 4
        assert [fig.axes[4 * i].get_ylabel().split("\n")[0] for i in range(5)] == [condensation.GROUP_TEXT[g] for g in GROUPS]
        assert [ax.get_title() for ax in fig.axes[:3]] == list(VERSIONS)
        lines = {l.get_label(): l for l in fig.axes[0].lines}
        top1, top10 = lines["real network, top 1"], lines["real network, top 10"]
        assert top1.get_linewidth() < top10.get_linewidth() and top1.get_color() == top10.get_color() == "black"
        np.testing.assert_allclose(top1.get_ydata(), pick(ran.table, "full", "pooled", "real", "month", 1)["share"].to_numpy(float))
    finally:
        plt.close(fig)
