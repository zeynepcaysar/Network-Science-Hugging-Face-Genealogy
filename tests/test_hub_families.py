"""Tests for the family rows of the hub tables, rq2_growth/hub_families.py (AGE-02, AGE-03; D-07, D-08, D-09, D-15), plan 07-14.

Three parts. (1) The cut-offs: MIN_OVERLAPS, MIN_MONTH_HITS and MIN_MODELS are constants of the stage, and a cell one below its
cut-off has no value but keeps its count and is marked too thin; hand networks fix each boundary. (2) A model of two families is
counted in both family rows (the Phase 5 rule of groups.family_mask). (3) The stage on the generated four-family dataset of
tests/kernel_fixture.py: it runs in a subprocess from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the
dataset and HFG_RESULTS at a temporary folder (list-form arguments, no PYTHONPATH), after the stages of plans 07-02 and 07-12 have
written the two numbers files that the pooled rows quote. It writes exactly three files, gives the same bytes twice, refuses a
version subset without --provisional, leaves every file of the earlier plans as it was, and its note holds the held-out
declaration, the pooled row above the family rows, "described and not tested" and the pointer to the four matched bases, and only
numbers that are in its numbers file or in one of the two quoted ones. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_hub_families.py
"""
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hubs_fixture
import sim_helpers
from test_hubs_stage import listing, numeric_tokens, read, rq2_files, run

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "hub_families.py"
HUBS = ROOT / "rq2_growth" / "hubs.py"
MOVERS = ROOT / "rq2_growth" / "first_movers.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BLOCKS = ("turnover", "young", "first_movers")
COLUMNS = ["version", "family", "block", "measure", "month", "value", "n", "too_thin"]
OUTPUTS = ("hub_families.csv", "numbers_hub_families.csv", "hub_families.md")
EARLIER = ("hub_turnover.csv", "hub_top20.csv", "numbers_hubs.csv", "hub_young.csv", "hub_first_movers.csv", "hub_trajectories.csv",
           "hub_bases.csv", "numbers_first_movers.csv", "hubs.md", "first_movers.md")  # the files of plans 07-02 and 07-12
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof|because|caused by)\b", re.IGNORECASE)
DAY = 86400


def sec(year, month, day=1, hour=0):
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp())


def family_net(parents, edges, families=None):
    """A net from {parent: second} and [(parent, second of the child)]; one fresh child node per edge, in the family of the parent."""
    families = families or {}
    nodes = [(name, second, families.get(name, "Llama"), "u", False) for name, second in parents.items()]
    links = []
    for i, (parent, second) in enumerate(edges):
        nodes.append((f"k{i:04d}", second, families.get(parent, "Llama"), "u", False))
        links.append((parent, f"k{i:04d}", "finetune"))
    return sim_helpers.make_net(nodes, links)


def replayed(net):
    from rq2lib import events
    return events.replay(net, sec(2022, 1), sec(2027, 1))


def rows_of(rows, **where):
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


# ---------------------------------------------------------------- the cut-offs
def test_cutoff_constants():
    """The three cut-offs are the numbers the plan fixed before any family row was computed."""
    import hub_families
    assert hub_families.MIN_OVERLAPS == 12 and hub_families.MIN_MONTH_HITS == 100 and hub_families.MIN_MODELS == 30


def test_cell_boundary():
    """cell: a count below the cut-off gives no value and too_thin, at the cut-off the value; the count is always there."""
    import hub_families
    for minimum in (hub_families.MIN_OVERLAPS, hub_families.MIN_MONTH_HITS, hub_families.MIN_MODELS):
        value, n, thin = hub_families.cell(0.5, minimum - 1, minimum)
        assert np.isnan(value) and n == minimum - 1 and thin is True
        value, n, thin = hub_families.cell(0.5, minimum, minimum)
        assert value == 0.5 and n == minimum and thin is False
    value, n, thin = hub_families.cell(float("nan"), 500, 100)  # a value that does not exist is not too thin, it is missing
    assert np.isnan(value) and n == 500 and thin is False


def twenty_parent_net(n_months):
    """Twenty parents, each with one child in each of the first n_months months of 2024: a list of 20 in each of those months."""
    parents = {f"P{i:02d}": sec(2023, 6) for i in range(20)}
    edges = [(p, sec(2024 + (m // 12), 1 + m % 12, 3 + (i % 5))) for m in range(n_months) for i, p in enumerate(parents)]
    return family_net(parents, edges)


def test_overlap_cutoff():
    """Thirteen consecutive lists give 12 overlaps, a value; twelve lists give 11 overlaps, no value but the count and too_thin."""
    import hub_families
    net = twenty_parent_net(13)
    mask = np.ones(net.n_nodes, bool)
    rows = hub_families.turnover_rows(net, "v", "Llama", mask)
    one = rows_of(rows, measure="median_overlap_new")[0]
    assert one["n"] == 12 and one["too_thin"] is False and one["value"] == pytest.approx(1.0)
    net = twenty_parent_net(12)
    one = rows_of(hub_families.turnover_rows(net, "v", "Llama", np.ones(net.n_nodes, bool)), measure="median_overlap_new")[0]
    assert one["n"] == 11 and one["too_thin"] is True and np.isnan(one["value"])
    assert set(one) >= {"version", "family", "block", "measure", "month", "value", "n", "too_thin"}
    assert one["block"] == "turnover" and one["month"] == ""


def test_turnover_counts_models_ever_listed():
    """models ever in the top 20 is a count over the lists of the family; n is the number of months with a list."""
    import hub_families
    net = twenty_parent_net(13)
    rows = hub_families.turnover_rows(net, "v", "Llama", np.ones(net.n_nodes, bool))
    for mode in ("new", "total"):
        one = rows_of(rows, measure=f"ever_in_top_{mode}")[0]
        assert one["value"] == 20 and one["too_thin"] is False
    assert rows_of(rows, measure="ever_in_top_new")[0]["n"] == 13


def test_young_cutoff():
    """A month with 99 hits of the family has a share (n = 99) hidden as too thin; with 100 hits the share is there."""
    import hub_families
    for hits, thin in ((99, True), (100, False)):
        parents = {"P": sec(2024, 1, 5)}
        edges = [("P", sec(2024, 3, 10) + i) for i in range(hits)]
        net = family_net(parents, edges)
        rows = hub_families.young_rows(net, replayed(net), "v", "Llama", np.ones(net.n_nodes, bool))
        month = rows_of(rows, measure="young_share_90d", month="2024-03")[0]
        assert month["n"] == hits and month["too_thin"] is thin
        assert np.isnan(month["value"]) == thin
        if not thin:
            assert month["value"] == 1.0  # a child 65 days after the parent is under 90 days
        other = rows_of(rows, measure="young_share_90d", month="2024-04")[0]  # a month without hits: n 0, too thin, no value
        assert other["n"] == 0 and other["too_thin"] is True and np.isnan(other["value"])


def test_young_summary_pools_the_last_twelve_months():
    """The summary row young_share_recent_{days}d pools the hits of the last 12 months of the window; its n is those hits."""
    import hub_families
    parents = {"P": sec(2024, 1, 5), "Q": sec(2026, 4, 20)}
    edges = [("P", sec(2026, 5, 10) + i) for i in range(60)] + [("Q", sec(2026, 6, 2) + i) for i in range(40)] + [("P", sec(2024, 5, 1))]
    net = family_net(parents, edges)
    rows = hub_families.young_rows(net, replayed(net), "v", "Llama", np.ones(net.n_nodes, bool))
    for days, share in ((90, 0.4), (365, 0.4), (30, 0.0)):  # Q was 43 days old in June; P was over two years old
        one = rows_of(rows, measure=f"young_share_recent_{days}d")[0]
        assert one["month"] == "" and one["n"] == 100 and one["too_thin"] is False, days  # the 2024 hit is outside the last 12 months
        assert one["value"] == pytest.approx(share), days
    assert rows_of(rows, measure="young_share_recent_90d")[0]["block"] == "young"


def mover_frame(n, months=(650, 651)):
    """A turnover.first_movers-shaped frame of n models alternating between two upload months, with final and first-year children."""
    node = np.arange(n, dtype=np.int64)
    return pd.DataFrame({"node": node, "upload_month": np.array([months[i % 2] for i in range(n)], np.int64),
                         "final_children": (node % 7 + 1 + node // 3).astype(np.int64),
                         "first_year_children": (node % 5 + 1 + node // 4).astype(float)})


def test_models_cutoff():
    """An upload month with 29 models has no mean, one with 30 has; the Spearman correlation needs 30 models with a child. n is always there."""
    import hub_families
    for n_models in (59, 60):  # two upload months: the second has n // 2 models, 29 or 30
        rows = hub_families.mover_summary_rows(mover_frame(n_models), np.ones(n_models, bool), "v", "Llama")
        for measure in ("mean_final_children", "mean_first_year_children"):
            month = rows_of(rows, measure=measure, month=hub_families.month_text(651))[0]
            assert month["n"] == n_models // 2 and month["block"] == "first_movers"
            assert month["too_thin"] is (n_models // 2 < 30) and np.isnan(month["value"]) == (n_models // 2 < 30), (n_models, measure)
    for n_models, thin in ((29, True), (30, False)):
        rows = hub_families.mover_summary_rows(mover_frame(n_models), np.ones(n_models, bool), "v", "Llama")
        for measure in ("spearman_final_children", "spearman_first_year_children"):
            one = rows_of(rows, measure=measure)[0]
            assert one["n"] == n_models and one["too_thin"] is thin and np.isnan(one["value"]) == thin, (n_models, measure)
            assert one["month"] == "" and one["block"] == "first_movers"


def test_mover_rows_use_the_family_models_only():
    """A mask cuts the frame to the family's models before anything is counted."""
    import hub_families
    frame = mover_frame(80)
    mask = np.zeros(80, bool)
    mask[:35] = True
    rows = hub_families.mover_summary_rows(frame, mask, "v", "Llama")
    assert rows_of(rows, measure="spearman_final_children")[0]["n"] == 35


# ---------------------------------------------------------------- a model of two families
def test_model_of_two_families_counts_in_both():
    """A parent of the families Llama and Qwen adds its hits to both family rows (groups.family_mask, as in Phase 5)."""
    import hub_families
    from rq2lib import groups
    parents = {"X": sec(2024, 1, 5), "L": sec(2024, 1, 6), "Q": sec(2024, 1, 7)}
    families = {"X": "Llama;Qwen", "L": "Llama", "Q": "Qwen"}
    edges = [("X", sec(2024, 3, 10) + i) for i in range(30)] + [("L", sec(2024, 3, 11) + i) for i in range(20)] \
        + [("Q", sec(2024, 3, 12) + i) for i in range(10)]
    net = family_net(parents, edges, families)
    rep = replayed(net)
    masks = hub_families.family_masks(net)
    assert list(masks) == list(FAMILIES)
    assert masks["Llama"][0] and masks["Qwen"][0] and not masks["Mistral"][0]  # X is in both
    assert (masks["Llama"] == groups.family_mask(net, "Llama")).all()
    counts = {f: rows_of(hub_families.young_rows(net, rep, "v", f, masks[f]), measure="young_share_90d", month="2024-03")[0]["n"]
              for f in ("Llama", "Qwen", "Mistral")}
    assert counts == {"Llama": 50, "Qwen": 40, "Mistral": 0}
    assert hub_families.n_in_two_families(masks) == 31  # X and its 30 children (the helper gives a child its parent's families)


# ---------------------------------------------------------------- the models left out
def test_left_out_names_delayed_parents_by_children():
    """The delayed parents of a family (dated after their first child, or undated) are counted, their children summed, those with enough children named."""
    import hub_families
    from rq2lib import events
    parents = {"A": sec(2024, 1, 5), "D1": sec(2024, 6, 1), "D2": None, "D3": sec(2024, 8, 1), "OK": sec(2024, 2, 1)}
    edges = [("D1", sec(2024, 3, 1)), ("D1", sec(2024, 4, 1)), ("D1", sec(2024, 5, 1)), ("D2", sec(2024, 4, 4)), ("D3", sec(2024, 5, 5)),
             ("D3", sec(2024, 5, 6)), ("OK", sec(2024, 3, 3)), ("A", sec(2024, 2, 2))]
    net = family_net(parents, edges)
    rep = events.replay(net, sec(2022, 1), sec(2027, 1))
    mask = np.ones(net.n_nodes, bool)
    got = hub_families.left_out(net, rep, sec(2027, 1), mask, named_min=1)
    assert got["n"] == 3 and got["children"] == 6
    assert [(i, c) for i, c in got["named"]] == [("D1", 3), ("D3", 2), ("D2", 1)]
    assert hub_families.left_out(net, rep, sec(2027, 1), mask, named_min=3)["named"] == [("D1", 3)]  # named: at least this many children
    assert hub_families.left_out(net, rep, sec(2027, 1), mask)["named"] == [] and hub_families.NAME_MIN_CHILDREN == 100
    only = np.zeros(net.n_nodes, bool)
    only[net.index_of(np.array(["D3", "OK"], dtype=object))] = True
    got = hub_families.left_out(net, rep, sec(2027, 1), only, named_min=1)
    assert got["n"] == 1 and got["named"] == [("D3", 2)]


# ---------------------------------------------------------------- the stage on the generated dataset
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The dataset, the two numbers files of plans 07-02 and 07-12 (real network only), and four runs of the stage."""
    base = tmp_path_factory.mktemp("hub_families")
    before = listing(REPO_RESULTS)
    data, results, _ = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    for script in (HUBS, MOVERS):
        made = run(script, "--seeds", 0, "--provisional", data=data, results=results, cwd=elsewhere)
        assert made.returncode == 0, made.stderr
    folders = {}
    for name in ("one", "two", "subset", "partial", "missing"):
        folders[name] = base / f"res_{name}"
        shutil.copytree(results, folders[name])
    (folders["missing"] / "rq2" / "numbers_hubs.csv").unlink()
    snapshot = {p.name: p.read_bytes() for p in (folders["one"] / "rq2").iterdir()}
    done = {"one": run(STAGE, data=data, results=folders["one"], cwd=elsewhere),
            "two": run(STAGE, data=data, results=folders["two"], cwd=elsewhere),
            "subset": run(STAGE, "--versions", "no_swarm", data=data, results=folders["subset"], cwd=elsewhere),
            "partial": run(STAGE, "--versions", "no_swarm", "--provisional", data=data, results=folders["partial"], cwd=elsewhere),
            "missing": run(STAGE, data=data, results=folders["missing"], cwd=elsewhere)}
    return SimpleNamespace(base=base, data=data, snapshot=snapshot, before=before, after=listing(REPO_RESULTS), **folders, done=done)


def test_stage_writes_exactly_its_three_files(runs):
    """A complete run exits 0 and adds the table, the numbers file and the note, with four families on three versions in all three blocks."""
    done = runs.done["one"]
    assert done.returncode == 0, done.stderr
    assert sorted(set(rq2_files(runs.one)) - set(runs.snapshot)) == sorted(OUTPUTS)
    table = read(runs.one, "hub_families.csv")
    assert list(table.columns) == COLUMNS
    for version in VERSIONS:
        for family in FAMILIES:
            part = table[(table["version"] == version) & (table["family"] == family)]
            assert set(part["block"]) == set(BLOCKS), (version, family)
    assert set(table["too_thin"]) <= {"True", "False"}
    thin = table[table["too_thin"] == "True"]
    assert (thin["value"] == "").all() and (thin["n"] != "").all()  # a thin cell has its count and no value
    shown = table[table["too_thin"] == "False"]
    # a cell with an adequate count has a value. (The stage would write an empty value without too_thin only for a measure that does
    # not exist at an adequate count, such as a Spearman correlation of one point; the fixture has no such cell, so none is allowed here.)
    assert len(shown) > 0 and (shown["value"] != "").all(), shown[shown["value"] == ""]
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_second_run_gives_the_same_bytes(runs):
    for name in OUTPUTS:
        assert runs.done["one"].returncode == 0 and runs.done["two"].returncode == 0, runs.done["two"].stderr
        assert (runs.one / "rq2" / name).read_bytes() == (runs.two / "rq2" / name).read_bytes(), name


def test_subset_needs_provisional(runs):
    """A version subset without --provisional exits 2 and writes nothing; with --provisional it writes the two tables and no note."""
    done = runs.done["subset"]
    assert done.returncode == 2 and "--provisional" in done.stderr
    assert not (set(rq2_files(runs.subset)) - set(runs.snapshot))
    done = runs.done["partial"]
    assert done.returncode == 0, done.stderr
    written = set(rq2_files(runs.partial)) - set(runs.snapshot)
    assert written == {"hub_families.csv", "numbers_hub_families.csv"}  # the note is for a complete run only
    assert set(read(runs.partial, "hub_families.csv")["version"]) == {"no_swarm"}
    numbers = read(runs.partial, "numbers_hub_families.csv")
    assert numbers[(numbers["name"] == "provisional")]["value"].iloc[0] == "True"


def test_missing_quoted_input_exits_1(runs):
    """Without numbers_hubs.csv (plan 07-02) the stage exits 1, names the plan, and writes nothing."""
    done = runs.done["missing"]
    assert done.returncode == 1 and "07-02" in done.stderr
    assert not (set(rq2_files(runs.missing)) - set(runs.snapshot))


def test_pooled_files_untouched(runs):
    """A run leaves the bytes of every file of plans 07-02 and 07-12 (and the other inputs) unchanged."""
    assert runs.done["one"].returncode == 0, runs.done["one"].stderr
    for name, data in runs.snapshot.items():
        assert (runs.one / "rq2" / name).read_bytes() == data, name


LIBRARY = """
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "rq2_growth")]
import numpy as np
from scipy import stats
import load
from rq2lib import events, fitness_real, params, turnover
start, end = fitness_real.window()
months = turnover.window_months()
labels = {}
with open(Path(sys.argv[2]) / "nodes.csv", newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        labels[row["id"]] = set(row["families"].split(";"))
out = {}
for version in ("full", "no_swarm", "quant_collapsed"):
    net = load.load_net(version, families=params.FAMILIES)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    frame = turnover.first_movers(net, rep, end)
    masks = {f: np.array([f in labels[i] for i in net.ids], bool) for f in params.FAMILIES}  # from the labels of the fixture, not groups.family_mask
    here = {"_in_a_family": bool(np.logical_or.reduce(list(masks.values())).all()),
            "_membership_max": int(np.sum([m.astype(int) for m in masks.values()], axis=0).max())}
    total = {str(d): turnover.young_share_by_month(net, rep, months, d)["hits"].tolist() for d in turnover.YOUNG_DAYS}
    two = np.sum([m.astype(int) for m in masks.values()], axis=0) >= 2
    here["_total_hits"] = total
    here["_hits_of_two_family_parents"] = {str(d): turnover.young_share_by_month(net, rep, months, d, node_mask=two)["hits"].tolist()
                                           for d in turnover.YOUNG_DAYS}
    for family, mask in masks.items():
        one = {"turnover": {}, "young": {}, "movers": {}}
        for mode in turnover.MODES:
            tops = turnover.monthly_top(net, months, mode, node_mask=mask)
            overlaps = turnover.overlap_series(tops, months)
            nodes, _ = turnover.time_in_top(tops)
            median = turnover.median_overlap(overlaps)
            one["turnover"][mode] = {"pairs": int(np.isfinite(overlaps).sum()), "median": None if np.isnan(median) else median,
                                     "listed": sum(t is not None for t in tops), "ever": int(len(nodes))}
        for d in turnover.YOUNG_DAYS:
            got = turnover.young_share_by_month(net, rep, months, d, node_mask=mask)
            one["young"][str(d)] = {"share": [None if np.isnan(x) else float(x) for x in got["share"]], "hits": got["hits"].tolist(),
                                    "young": got["young"].tolist()}
        part = frame[mask[frame["node"].to_numpy(np.int64)]]
        for m in np.unique(part["upload_month"]):
            sub = part[part["upload_month"] == m]
            old = sub[np.isfinite(sub["first_year_children"])]
            one["movers"][turnover.month_label(int(m))] = {
                "n_final": int(len(sub)), "mean_final": float(sub["final_children"].mean()),
                "n_first": int(len(old)), "mean_first": float(old["first_year_children"].mean()) if len(old) else None}
        for name, column in (("final", "final_children"), ("first", "first_year_children")):
            has = part[np.isfinite(part[column]) & (part[column] > 0)]
            rho = float(stats.spearmanr(has["upload_month"], has[column])[0]) if len(has) >= 3 else None
            one["movers"]["_spearman_" + name] = {"n": int(len(has)), "rho": None if rho is None or np.isnan(rho) else rho}
        here[family] = one
    out[version] = here
print(json.dumps(out))
"""


def library_values(runs):
    """What turnover.* gives for every version and family mask, computed in a second process from the fixture's own labels."""
    import json
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env["HFG_DATA"] = str(runs.data)
    done = subprocess.run([sys.executable, "-c", LIBRARY, str(ROOT), str(runs.data)], capture_output=True, text=True, encoding="utf-8",
                          cwd=runs.base / "elsewhere", env=env)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_rows_equal_the_library(runs):
    """Every family row equals turnover.* applied to that family's mask (built from the fixture labels), cut-offs 12, 100 and 30 included.

    The rows are compared cell by cell for the three versions and four families: median overlap and models ever listed, the young
    share and its count in every month, the models per upload month with their means, and the Spearman correlations. A family
    that is cut by a wrong mask, or a row that leaks across families, differs from the library. The hits of the four family rows add up
    to the hits of the whole network plus the hits of parents that are in two families, month by month.
    """
    assert runs.done["one"].returncode == 0, runs.done["one"].stderr
    want = library_values(runs)
    table = read(runs.one, "hub_families.csv")
    numbers = read(runs.one, "numbers_hub_families.csv")

    def check(rows, n, value, minimum, what):
        assert len(rows) == 1, what
        row = rows.iloc[0]
        assert int(row["n"]) == n, (what, row["n"], n)
        thin = n < minimum
        assert row["too_thin"] == str(thin), (what, row["too_thin"], n)
        if thin or value is None:
            assert row["value"] == "", (what, row["value"])
        else:
            assert float(row["value"]) == pytest.approx(value, rel=1e-7, abs=1e-12), (what, row["value"], value)

    def pick(version, family, measure, month=""):
        return table[(table["version"] == version) & (table["family"] == family) & (table["measure"] == measure) & (table["month"] == month)]

    for version in VERSIONS:
        lib = want[version]
        assert lib["_in_a_family"] and lib["_membership_max"] <= 2, version  # the fixture: a node is in one or two families
        for family in FAMILIES:
            one = lib[family]
            for mode in ("new", "total"):
                got = one["turnover"][mode]
                check(pick(version, family, f"median_overlap_{mode}"), got["pairs"], got["median"], 12, (version, family, mode))
                check(pick(version, family, f"ever_in_top_{mode}"), got["listed"], float(got["ever"]), 0, (version, family, mode, "ever"))
                series = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == mode)]
                assert int(series[series["name"] == "n_months_listed"]["value"].iloc[0]) == got["listed"]
            for days in (30, 90, 365):
                got = one["young"][str(days)]
                for j, month in enumerate(sorted(set(table[table["measure"] == f"young_share_{days}d"]["month"]))):
                    check(pick(version, family, f"young_share_{days}d", month), got["hits"][j], got["share"][j], 100, (version, family, days, month))
                hits, young = sum(got["hits"][-12:]), sum(got["young"][-12:])
                check(pick(version, family, f"young_share_recent_{days}d"), hits, young / hits if hits else None, 100, (version, family, days))
            labels = set(table[(table["version"] == version) & (table["family"] == family) & (table["measure"] == "mean_final_children")]["month"])
            assert labels == {m for m in one["movers"] if not m.startswith("_")}, (version, family)  # no model of another family, none lost
            for month, got in ((m, g) for m, g in one["movers"].items() if not m.startswith("_")):
                check(pick(version, family, "mean_final_children", month), got["n_final"], got["mean_final"], 30, (version, family, month))
                check(pick(version, family, "mean_first_year_children", month), got["n_first"], got["mean_first"], 30, (version, family, month, "first"))
            for name, measure in (("final", "spearman_final_children"), ("first", "spearman_first_year_children")):
                got = one["movers"]["_spearman_" + name]
                check(pick(version, family, measure), got["n"], got["rho"], 30, (version, family, measure))
        for days in (30, 90, 365):  # the family hits add up to the network's hits plus the hits of parents of two families
            months = sorted(set(table[table["measure"] == f"young_share_{days}d"]["month"]))
            summed = [sum(int(pick(version, f, f"young_share_{days}d", m)["n"].iloc[0]) for f in FAMILIES) for m in months]
            expected = [t + x for t, x in zip(lib["_total_hits"][str(days)], lib["_hits_of_two_family_parents"][str(days)])]
            assert summed == expected, (version, days)
            assert sum(expected) > 0, (version, days)  # (no fixture parent of two families has a hit, so here the family hits add up to the total)


def _g8(text):
    return "" if text == "" else format(float(text), ".8g")


def test_numbers_hold_the_cutoffs_and_the_left_out(runs):
    """The numbers file records the three cut-offs, the number of models in two families and, per family, the models left out."""
    numbers = read(runs.one, "numbers_hub_families.csv")
    assert set(numbers["stage"]) == {"hub_families"}
    run_wide = numbers[(numbers["version"] == "") & (numbers["family"] == "")].set_index("name")["value"]
    assert (run_wide["min_overlaps"], run_wide["min_month_hits"], run_wide["min_models"]) == ("12", "100", "30")
    for version in VERSIONS:
        for family in FAMILIES:
            part = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == "")]
            assert {"n_left_out", "children_left_out", "n_models_first_movers"} <= set(part["name"])
        one = numbers[(numbers["version"] == version) & (numbers["family"] == "") & (numbers["name"] == "n_in_two_families")]
        assert len(one) == 1


def test_hub_family_note(runs):
    """The note quotes the held-out declaration, puts the pooled row above the families, says a family is described and not tested,
    points at the four matched bases and holds only numbers of its own numbers file or of the two quoted ones."""
    from rq2lib import heldout
    assert runs.done["one"].returncode == 0, runs.done["one"].stderr
    text = (runs.one / "rq2" / "hub_families.md").read_text(encoding="utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    assert "## Held-out data" in text and "## Coverage" in text and "## Models left out" in text
    assert "described and not tested" in text
    for pointer in ("hubs.md", "first_movers.md", "aging_spread.md"):
        assert pointer in text, pointer
    assert "no Phase 8 parameter may be chosen from" in text
    assert not FORBIDDEN.search(text)
    for version in VERSIONS:
        assert version in text
    tables = 0
    for block in re.split(r"\n\*\*", text)[1:]:  # every per-version table starts with the pooled row, then the four families
        rows = [line for line in block.splitlines() if line.startswith("| ") and "|---" not in line]
        if len(rows) > 1:
            labels = [line.split("|")[1].strip() for line in rows[1:]]  # rows[0] is the header
            assert labels[0].startswith("pooled") and labels[1:5] == list(FAMILIES), labels
            tables += 1
    assert tables >= 9  # three tables (turnover, young share, first movers) on each of three versions
    quoted = pd.concat([read(runs.one, "numbers_hubs.csv"), read(runs.one, "numbers_first_movers.csv"), read(runs.one, "numbers_hub_families.csv")])
    allowed = set()
    for value in quoted["value"]:
        try:
            v = float(value)
        except ValueError:
            continue
        allowed.update({v, float(format(v, ".3g"))})
    body = text.replace(heldout.HELD_OUT_DECLARATION, " ")
    stray = [t for t in numeric_tokens(body) if t not in allowed]
    assert not stray, f"numbers in the note that no numbers file holds: {stray[:10]}"


def test_no_label_and_no_aging_network(runs):
    """No column or number names a label or an aging network; the table has the real network only (D-15)."""
    table = read(runs.one, "hub_families.csv")
    assert not [c for c in table.columns if "label" in c.lower() or "aging" in c.lower()]
    numbers = read(runs.one, "numbers_hub_families.csv")
    assert not [n for n in numbers["name"] if "label" in n.lower() or "aging" in n.lower()]
    text = (runs.one / "rq2" / "hub_families.md").read_text(encoding="utf-8")
    assert "null" in text.lower() and "n/a" in text  # the null columns are empty and read n/a, and the note says so
