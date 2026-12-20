"""Tests of the content of a replicate file and of the held-out guard of Phase 7 around the new statistics (MODEL-03, MODEL-06; D-07, D-15), plan 08-02.

ladder_runs.measure(net) keeps, for every network, what the table, the diagnostics and the figures of the later plans read, so no network is grown
twice: the histogram of the child counts, the scalars (leaf share, top-10 share, young share, depth, k_max over N, the tail slope and the three
counters of the simulator) and the monthly arrays (the overlap of the top-20 lists in both rankings and the concentration series). One function
reads a real and a simulated network. The guard of Phase 7 stays whole: validation.py is the explicit way past it, so no module of
heldout.GUARDED may import it, it takes only the array functions of turnover.py, measure refuses a network with aging until the rule of
plan 08-05 is closed, and no stage that uses these modules is named like an aging stage (tests/test_aging_guard.py reads the numbers files of
those by name).

Run from the repo root after activating the venv:  python -m pytest tests/test_validation_guard.py -m "not data and not slow"
"""
import ast
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "rq2_growth" / "rq2lib"
PHASE8 = ("ladder", "ladder_runs", "validation", "validation_rule", "tail_fit")      # the modules of this phase that a stage imports
FORBIDDEN = {"validation", "validation_rule", "ladder_runs", "tail_fit"}            # what a module of heldout.GUARDED must not import
KEYS = ("hist_k", "hist_n", "n_nodes", "n_edges", "leaf_share", "top10_share", "overlap_new", "overlap_total", "young", "young_hits", "mean_depth",
        "kmax_over_n", "links", "top1_new", "top10_new", "top1_so_far", "top10_so_far", "alpha5", "alpha5_se", "alpha5_tail", "n_m_capped",
        "n_edges_short", "n_fallback_slots")
MONTHLY = ("overlap_new", "overlap_total", "links", "top1_new", "top10_new", "top1_so_far", "top10_so_far")
COUNTERS = ("n_m_capped", "n_edges_short", "n_fallback_slots")


def sec(year, month, day=1):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


def imported_names(path):
    """Every module-name part and imported name of the import statements of a file."""
    names = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
    return names


@pytest.fixture(scope="module")
def sim():
    """A simulated net without aging: 6 roots in December 2023, 4,000 slots with one to two parents over 2024-01 to 2026-10, rule M1 at a = 1."""
    import load
    rng = np.random.default_rng(21)
    slot_sec = np.sort(rng.integers(sec(2024, 1), sec(2026, 11), size=4000))
    schedule = load.Schedule([sec(2023, 12, 1)] * 6, slot_sec, rng.integers(1, 3, size=4000))
    return load.simulate(schedule, "M1", a=1.0, seed=("test_validation_guard", 1))


def as_data_net(net):
    """The same network as a loaded one (source "data"): its nodes and links through make_net."""
    import load
    nodes = [(str(i), None if s == load.NO_TIME else int(s), "Llama", "u", False) for i, s in zip(net.ids, net.node_sec)]
    edges = [(str(net.ids[p]), str(net.ids[c]), "finetune") for p, c in zip(net.parent, net.child)]
    return sim_helpers.make_net(nodes, edges)


# ---------------------------------------------------------------- the replicate
def test_measure_round_trip(sim, tmp_path):
    """measure gives every array of the design; written and read back they are equal; overlap and top share recomputed from the stored parts match."""
    from rq2lib import events, ladder_runs, sim_stats, tail_fit, turnover
    arrays = ladder_runs.measure(sim)
    assert set(KEYS) <= set(arrays)
    assert all(np.asarray(a).dtype != object for a in arrays.values())
    for name in MONTHLY:
        assert arrays[name].shape == (34,), name
    path = tmp_path / "rep.npz"
    ladder_runs.write(path, arrays, "s1")
    back = ladder_runs.read(path, "s1")
    assert set(back) == set(arrays)
    for name, value in arrays.items():
        np.testing.assert_array_equal(back[name], value, err_msg=name)
        assert back[name].dtype == np.asarray(value).dtype, name
    # the histogram carries the scalars
    k, n = back["hist_k"], back["hist_n"]
    assert int((k * n).sum()) == int(back["n_edges"]) == sim.n_edges and int(n.sum()) == int(back["n_nodes"]) == sim.n_nodes
    counts = np.repeat(k, n)
    assert float(back["top10_share"]) == pytest.approx(np.sort(counts)[-10:].sum() / counts.sum())
    assert float(back["leaf_share"]) == pytest.approx(n[k == 0].sum() / n.sum())
    assert float(back["kmax_over_n"]) == pytest.approx(k.max() / n.sum())
    assert float(back["leaf_share"]) == sim_stats.leaf_share(sim) and float(back["top10_share"]) == sim_stats.top_share(sim, 10)
    assert float(back["mean_depth"]) == pytest.approx(sim_stats.mean_depth(sim))
    got = tail_fit.alpha_of_hist((k, n), 5)
    assert (float(back["alpha5"]), float(back["alpha5_se"]), int(back["alpha5_tail"])) == pytest.approx(got, nan_ok=True)
    # the series carry the medians of Phase 7
    for mode in ("new", "total"):
        want = turnover.turnover_of(sim, mode)
        np.testing.assert_array_equal(back[f"overlap_{mode}"], want["overlaps"])
        assert turnover.median_overlap(back[f"overlap_{mode}"]) == want["median_overlap"]
    assert np.isfinite(back["overlap_new"]).sum() > 5                         # the fixture has months with a list, so this is not NaN against NaN
    # the young share is the sum of Phase 7's months
    rep = events.replay(sim, *events.family_window(sim))
    months = turnover.window_months()[-12:]
    want = turnover.young_share_by_month(sim, rep, months, 90)
    assert int(back["young_hits"]) == int(want["hits"].sum()) > 50 and int(back["young"]) == int(want["young"].sum())
    # the concentration series
    links = back["links"]
    assert (back["top1_new"] <= back["top10_new"]).all() and (back["top10_new"] <= links).all()
    first = int(turnover.window_months()[0])
    assert links.sum() == int(((sim.month >= first) & (sim.month <= first + 33)).sum())
    ok = np.isfinite(back["top1_so_far"])
    assert ok.all() and (back["top1_so_far"] <= back["top10_so_far"]).all() and (back["top10_so_far"] <= 1).all()
    for name in COUNTERS:
        assert int(back[name]) == int(sim.meta[name])


def test_measure_is_one_code_path(sim, monkeypatch):
    """A loaded-style net and a simulated one go through the same function and give the same arrays; a net with aging set by hand is refused."""
    from rq2lib import ladder_runs, validation_rule
    real = as_data_net(sim)
    assert real.meta["source"] == "data" and sim.meta["source"] == "sim"
    a, b = ladder_runs.measure(real), ladder_runs.measure(sim)
    assert set(a) == set(b)
    for name in a:
        if name in COUNTERS:
            assert int(a[name]) == 0                       # a loaded net carries none of the simulator's counters
        else:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    aged = as_data_net(sim)
    aged.meta["aging"] = ("exp", 30.0)
    with pytest.raises(ValueError, match="D-07"):
        ladder_runs.measure(aged)
    aged.meta["aging"] = None
    ladder_runs.measure(aged)
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "closed in plan 08-05")        # the gate opens only by writing the decision
    aged.meta["aging"] = ("exp", 30.0)
    ladder_runs.measure(aged)


def test_measure_since_window_and_node_sec(sim):
    """since moves the histogram and the shares to the later part, window and node_sec reach the young share, the call of plan 08-01 still works."""
    from rq2lib import events, ladder_runs, validation
    plain = ladder_runs.measure(sim)
    cut = sec(2025, 11, 1)
    late = ladder_runs.measure(sim, since=cut)
    counts = validation.child_counts(sim, cut)
    assert int((late["hist_k"] * late["hist_n"]).sum()) == int(counts.sum()) < sim.n_edges
    assert float(late["leaf_share"]) == validation.leaf_share(sim, cut) != float(plain["leaf_share"])
    assert float(late["top10_share"]) == validation.top_share(sim, 10, cut)
    assert float(late["mean_depth"]) == validation.mean_depth(sim, cut)
    np.testing.assert_array_equal(late["overlap_new"], plain["overlap_new"])               # the monthly arrays always cover the 34 months of the window
    start, end = events.family_window(sim)
    narrow = ladder_runs.measure(sim, window=(start, sec(2026, 5, 1)))
    assert int(narrow["young_hits"]) < int(plain["young_hits"])
    same = ladder_runs.measure(sim, window=(start, end), node_sec=sim.node_sec)
    for name in same:
        np.testing.assert_array_equal(same[name], plain[name], err_msg=name)
    undated = sim_helpers.make_net([("a", None, "Llama", "u", False), ("b", None, "Llama", "u", False)], [("a", "b", "finetune")])
    assert int(ladder_runs.measure(undated)["young_hits"]) == 0                           # no dated link, no window: no hit, not an error


# ---------------------------------------------------------------- the guard of Phase 7
def test_no_guarded_module_imports_validation():
    """No module of heldout.GUARDED imports validation, validation_rule, ladder_runs or tail_fit (the walk of test_aging_guard, written out here)."""
    from rq2lib import heldout
    seen = 0
    for rel in heldout.GUARDED:
        path = ROOT / rel
        if not path.is_file():
            continue                                       # a module that is not written yet
        seen += 1
        found = imported_names(path) & FORBIDDEN
        assert not found, f"{rel} imports {sorted(found)}"
    assert seen >= 8


def test_validation_uses_array_functions_only():
    """The names validation.py takes from turnover are ranking, overlap_series, median_overlap and the month helpers, and it does not touch heldout."""
    path = LIB / "validation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    taken = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "turnover"}
    assert {"ranking", "overlap_series", "median_overlap"} <= taken
    assert taken <= {"ranking", "overlap_series", "median_overlap", "window_months", "month_index", "month_label"}, sorted(taken)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.endswith("turnover") and not node.module.endswith("heldout"), node.module
    assert "heldout" not in imported_names(path)


def test_ladder_does_not_see_a_score():
    """The module that grows the rungs imports no statistic, rule, replicate or tail-fit module (a rung cannot be chosen from a score)."""
    names = imported_names(LIB / "ladder.py")
    assert not names & {"validation", "validation_rule", "ladder_runs", "tail_fit", "turnover", "sim_stats", "heldout"}


def test_stage_names_do_not_start_with_aging():
    """No stage or numbers file of Phase 8 is named like an aging stage: every script that uses these modules, and every ladder file in results/rq2."""
    stages = []
    for path in sorted((ROOT / "rq2_growth").glob("*.py")):
        if imported_names(path) & set(PHASE8):
            stages.append(path.stem)
    assert {"ladder_run", "ladder_table"} <= set(stages)
    results = [p.name for p in sorted((ROOT / "results" / "rq2").glob("*ladder*"))] if (ROOT / "results" / "rq2").is_dir() else []
    for name in stages + results:
        bare = name[len("numbers_"):] if name.startswith("numbers_") else name
        assert not bare.lower().startswith("aging"), name
