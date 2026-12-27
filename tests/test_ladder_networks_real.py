"""Checks of the committed ladder networks (marked `data`; MODEL-01, MODEL-02; D-03, D-04, D-05, D-07), plan 08-07.

rq2_growth/ladder_run.py is tested on a fixture in tests/test_ladder_stage.py; this module reads what the real run committed
(results/rq2/ladder_networks.csv and numbers_ladder_run.csv) as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree). It checks that
every cell has its 100 networks under the seeds of its group, that each network has the step committed for its class and the size of its arrivals less the
counted shortfalls, that two networks regrown from their keys give their rows, that real and simulated networks are read over the same months (the window of the
young share), and that the commit that added the table follows the commits of the degree-shape decision and of the step file. Nothing is judged about a rung.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_networks_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
OPTIONAL = "M1p_upper"   # plan 08-18, on the cut list of D-02: the table holds it when the run was made
AGED = ("M3", "joint")
NETWORKS = 100
COLUMNS = ["version", "group", "rung", "seed", "step", "n_nodes", "n_edges", "leaf_share", "top10_share", "overlap_new_median", "overlap_total_median",
           "young_share", "mean_depth", "kmax_over_n", "alpha5", "alpha5_tail", "n_m_capped", "n_edges_short", "n_fallback_slots", "stamp", "provisional"]
STEP = 0.000625   # load.SIM_STEP, written here


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def table():
    return frame("ladder_networks.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_ladder_run.csv")


def rungs_of(table):
    """The seven required rungs, and the optional one when the committed table has it."""
    return RUNGS + ((OPTIONAL,) if OPTIONAL in set(table["rung"]) else ())


def seeds_of(group):
    return range(1001, 1001 + NETWORKS) if group == "pooled" else range(1101, 1101 + NETWORKS)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)


def test_all_cells(table, numbers):
    """105 cells (120 with the optional rung) of 100 networks: seeds 1001 to 1100 pooled and 1101 to 1200 per family; every row final, in the order of the table, no real value column."""
    rungs = rungs_of(table)
    n_cells = 15 * len(rungs)
    assert list(table.columns) == COLUMNS and len(table) == n_cells * NETWORKS
    assert set(table["provisional"]) == {"False"}
    for (version, group, rung), cell in table.groupby(["version", "group", "rung"]):
        assert version in VERSIONS and group in GROUPS and rung in rungs
        assert sorted(cell["seed"].astype(int)) == list(seeds_of(group)), (version, group, rung)
    assert len(table.groupby(["version", "group", "rung"])) == n_cells
    order = [(VERSIONS.index(v), GROUPS.index(g), rungs.index(r), int(s)) for v, g, r, s in zip(table["version"], table["group"], table["rung"], table["seed"])]
    assert order == sorted(order)
    assert table["stamp"].str.fullmatch(r"[0-9a-f]{32}").all() and not table["stamp"].duplicated().any()
    value = dict(zip(numbers[numbers["version"] == ""]["name"], numbers[numbers["version"] == ""]["value"]))
    assert value["n_rows"] == str(len(table)) and value["n_cells"] == str(n_cells) and value["provisional"] == "False"
    cells = numbers[numbers["name"] == "n_networks"]
    assert len(cells) == n_cells and set(cells["value"]) == {str(NETWORKS)} and set(numbers["stage"]) == {"ladder_run"}
    from rq2lib import validation_rule
    assert value["rule_stamp"] == validation_rule.rule_stamp() == "e5bf8b025724d101df98add20c3e38f0"
    assert not [n for n in numbers["name"] if "real" in n]
    totals = table.groupby(["version", "group", "rung"])[["n_m_capped", "n_edges_short", "n_fallback_slots"]].agg(lambda s: s.astype(int).sum())
    for name in ("n_m_capped", "n_edges_short", "n_fallback_slots"):
        mine = numbers[numbers["name"] == name].set_index(["version", "family", "series"])["value"].astype(int)
        assert (mine.reindex(totals.index).to_numpy() == totals[name].to_numpy()).all(), name


def test_steps(table, numbers):
    """Each network has the committed step of its class: the rungs with aging the step of the aged class, the others that of the aging-free class."""
    chosen = frame("numbers_ladder_step.csv")
    chosen = dict(zip(chosen["name"], chosen["value"]))
    want = {"aged": STEP / int(chosen["chosen_divisor_aged"]), "aging_free": STEP / int(chosen["chosen_divisor_aging_free"])}
    steps = table["step"].astype(float)
    for rung in rungs_of(table):
        mine = steps[table["rung"] == rung]
        assert len(mine) == 3 * 5 * NETWORKS and np.allclose(mine, want["aged" if rung in AGED else "aging_free"], rtol=1e-6, atol=0), rung
    cells = numbers[numbers["name"] == "step"]
    assert np.allclose(cells["value"].astype(float), [want["aged" if r in AGED else "aging_free"] for r in cells["series"]], rtol=1e-6, atol=0)


@lru_cache(maxsize=None)
def schedule(version, group):
    from rq2lib import ladder
    return ladder.schedule_of(version, group)


def test_sizes(table):
    """Nodes of a network are the roots and the slots of its arrivals; its edges are the requested parents less the counted shortfalls."""
    for (version, group), cells in table.groupby(["version", "group"]):
        sched = schedule(version, group)
        nodes = len(sched.root_sec) + len(sched.slot_m)
        edges = int(np.asarray(sched.slot_m).sum())
        assert (cells["n_nodes"].astype(int) == nodes).all(), (version, group)
        assert (cells["n_edges"].astype(int) == edges - cells["n_edges_short"].astype(int)).all(), (version, group)
        assert (cells["n_edges_short"].astype(int) >= 0).all() and (cells["n_m_capped"].astype(int) >= 0).all()


@pytest.mark.parametrize("rung", ["M1", "M2"])
def test_one_network_again(table, rung):
    """One M1 and one M2 pooled no_swarm network regrown from its key gives its row, to the 8 digits that were written."""
    import ladder_run
    from rq2lib import ladder, ladder_runs
    seed = 1001
    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", rung, (seed,), step=ladder_runs.chosen_step(rung))
    net = ladder.grow(schedule("no_swarm", "pooled"), task["spec"], ladder_runs.labels_of(task, seed), task["step"])
    row = ladder_run.row_of(task, seed, ladder_runs.measure(net))
    got = table[(table["version"] == "no_swarm") & (table["group"] == "pooled") & (table["rung"] == rung) & (table["seed"] == str(seed))]
    assert len(got) == 1
    got = got.iloc[0]
    assert row["stamp"] == got["stamp"] and float(got["step"]) == pytest.approx(row["step"], rel=1e-7)
    for name in ("n_nodes", "n_edges", "n_m_capped", "n_edges_short", "n_fallback_slots"):
        assert int(got[name]) == row[name], name
    for name in ("leaf_share", "top10_share", "overlap_new_median", "overlap_total_median", "young_share", "mean_depth", "kmax_over_n", "alpha5", "alpha5_tail"):
        if np.isnan(row[name]):
            assert got[name] == "", name
        else:
            assert float(got[name]) == pytest.approx(row[name], rel=1e-7, abs=1e-12), name


def test_one_window():
    """For each version, one M0 pooled network regrown from its key has the window of the real network, start and end: both are read over the same months."""
    from rq2lib import events, fitness_real, ladder, ladder_runs
    real = fitness_real.window()
    for version in VERSIONS:
        task = ladder_runs.make_task("ladder", version, "pooled", "M0", (1001,), step=ladder_runs.chosen_step("M0"))
        net = ladder.grow(schedule(version, "pooled"), task["spec"], ladder_runs.labels_of(task, 1001), task["step"])
        assert tuple(int(x) for x in events.family_window(net)) == real, version


def test_aged_rows_after_the_gates():
    """The commit that added ladder_networks.csv follows the commit that wrote the owner's decision and the commit that added the step file."""
    added = git("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/ladder_networks.csv")
    closed = git("log", "--reverse", "--format=%H", "-S2026-12-20, the owner", "--", "rq2_growth/rq2lib/validation_rule.py")
    steps = git("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/numbers_ladder_step.csv")
    assert added.returncode == closed.returncode == steps.returncode == 0
    table_commit, decision, step_file = added.stdout.split()[-1], closed.stdout.split()[0], steps.stdout.split()[-1]
    assert len({table_commit, decision, step_file}) == 3
    for earlier in (decision, step_file):
        assert git("merge-base", "--is-ancestor", earlier, table_commit).returncode == 0, earlier
    assert git("log", "-1", "--format=%s", table_commit).stdout.startswith("feat(08-07)")
