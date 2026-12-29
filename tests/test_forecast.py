"""The temporal hold-out: the observed network at the cutoff grown twelve months forward (MODEL-04; D-04, D-11, D-12), plan 08-11.

rq2_growth/forecast.py refits kernel, age curves and fitness spreads on the links before 2025-11-01, grows the network as it was at that second on the
arrivals that were observed afterwards and compares the links after the cutoff. The tests run the stage on a simulated four-family network of its own
(11,000 models from 2023 to the end of 2026, merges of two families, parents dated after their first child, undated parents and children, and models that
get their own parent after the cutoff), written to the CSV files that load.py reads, with eight of its first models renamed to the matched base models.
The refits are the real ones of rq2lib.refit. Two seeds stand in for the 100 of ladder.FORECAST_SEEDS. Nothing here reads the real data.

Every test makes what it needs or takes it from the module fixtures, so the tests can be split over processes (the fixture `base`, one complete request,
is then built once in each process that asks for it).

Run from the repo root:  .venv/Scripts/python.exe -m pytest tests/test_forecast.py -q -m "not data and not slow"
"""
import contextlib
import functools
import re
import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import kernel_fixture
import load
import sim_helpers
import test_family_holdout
import test_ladder_params
import test_ladder_stage

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "rq2_growth" / "forecast.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
WORK_ORDER = ("no_swarm", "full", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M2", "M3", "joint")
AGED = ("M3", "joint")
STATISTICS = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth", "young_share", "tail_slope")
COUNTED = STATISTICS[:5]
SEEDS = (1201, 1202)
IN_USE = {"M2": 1, "M3": 1}   # the reading of the fitness that the fixture's forecasts take, as if it had been accepted; the committed check accepted none
DIVISORS = test_family_holdout.DIVISORS  # aged 2, aging_free 4: both differ from load.SIM_STEP
FILES = ("forecast_params.csv", "forecast_networks.csv", "forecast.csv", "numbers_forecast.csv", "forecast.md", "forecast.png")
BASE_IDS = test_family_holdout.BASE_IDS


def sec(year, month, day=1):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


START, CUT, END, LAST = sec(2023, 1), sec(2025, 11), sec(2026, 11), sec(2027, 1)


def lazy():
    """The modules under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import forecast
    from rq2lib import refit
    return forecast, refit


# ---------------------------------------------------------------- the simulated network
@functools.lru_cache(maxsize=None)
def network():
    """(node_sec, families, parent, child) of 11,000 models from January 2023 to December 2026.

    A new model is parentless or takes a parent of one family with weight (k + 1) x fitness x a decay in the parent's age, one in ten also one of a
    second family. Then the dates are bent as the data have them: parents without a parent dated after their first child (before the cutoff, and 25 of
    them after it, so that they enter at their first child's second) or undated; 60 childless models without a date (their links are left out); and 3
    models with a child before the cutoff that are themselves dated in December 2025, so that their own parent link comes after the cutoff.
    """
    rng = np.random.default_rng(811)
    n, n_first = 11_000, 40
    when = np.sort(START + ((LAST - START) * rng.random(n - n_first) ** 0.65).astype(np.int64))
    node_sec = np.concatenate([START + np.arange(n_first) * 3600, np.maximum(when, START + n_first * 3600)])
    fam = np.zeros((n, 4), bool)
    fam[np.arange(n_first), np.arange(n_first) % 4] = True
    eta = np.exp(0.7 * rng.standard_normal(n))
    degree = np.zeros(n)
    parent, child = [], []

    def pick(c, family):
        single = fam[:c, family] & (fam[:c].sum(axis=1) == 1)
        share = np.where(single, 1.0, np.where(fam[:c, family], 0.15, 0.0))
        w = share * (degree[:c] + 1.0) * eta[:c] * np.exp(-(node_sec[c] - node_sec[:c]) / (500 * 86400.0))
        return int(np.searchsorted(np.cumsum(w), rng.random() * w.sum(), side="right"))

    for c in range(n_first, n):
        first = int(rng.integers(4))
        if rng.random() < 0.08:  # a new model without a parent
            fam[c, first] = True
            continue
        picked = [pick(c, first)]
        if rng.random() < 0.10:
            other = pick(c, int((first + 1 + rng.integers(3)) % 4))
            if other != picked[0]:
                picked.append(other)
        for p in picked:
            parent.append(p)
            child.append(c)
            degree[p] += 1
            fam[c] |= fam[p]
    parent, child = np.array(parent), np.array(child)
    true_sec, node_sec = node_sec, node_sec.copy()
    first_child = np.full(n, load.NO_TIME)
    np.minimum.at(first_child, parent, true_sec[child])
    indeg = np.bincount(child, minlength=n)
    roots = np.flatnonzero((indeg == 0) & (first_child != load.NO_TIME) & (np.arange(n) >= 8))
    early, later = roots[first_child[roots] < CUT], roots[(first_child[roots] >= CUT) & (first_child[roots] < END - 10 * 86400)]
    bent = rng.choice(early, size=len(early) // 20, replace=False)
    late = np.concatenate([bent, rng.choice(later, size=25, replace=False)])
    node_sec[late] = first_child[late] + 5 * 86400
    undated = rng.choice(np.setdiff1d(early, bent), size=len(early) // 50, replace=False)
    node_sec[undated] = load.NO_TIME
    leaves = np.flatnonzero((np.bincount(parent, minlength=n) == 0) & (indeg > 0) & (true_sec < END))
    node_sec[rng.choice(leaves, size=60, replace=False)] = load.NO_TIME
    moved = np.flatnonzero((indeg > 0) & (first_child < CUT) & (np.arange(n) >= 8))
    node_sec[rng.choice(moved, size=3, replace=False)] = sec(2025, 12)
    return node_sec, fam, parent, child


def model_ids():
    return [BASE_IDS.get(i, f"m{i:05d}") for i in range(len(network()[0]))]


def write_data(folder):
    """nodes.csv and the edge files of the simulated network."""
    node_sec, fam, parent, child = network()
    ids = model_ids()
    nodes = [[ids[i], ";".join(f for j, f in enumerate(FAMILIES) if fam[i, j]), 0, 0,
              kernel_fixture.stamp(None if node_sec[i] == load.NO_TIME else int(node_sec[i])), "False", "False", "False", "True", "False", 0, 0, "", "",
              f"u{i % 40}", "", ""] for i in range(len(ids))]
    edges = [(ids[p], ids[c], "finetune", "finetune") for p, c in zip(parent, child)]
    Path(folder).mkdir(parents=True, exist_ok=True)
    kernel_fixture.write_csv(Path(folder) / "nodes.csv", kernel_fixture.NODE_COLUMNS, nodes)
    for name in ("edges.csv", "edges_quant_collapsed.csv"):
        kernel_fixture.write_csv(Path(folder) / name, kernel_fixture.EDGE_COLUMNS, edges)
    kernel_fixture.write_csv(Path(folder) / "edges_aliases.csv", kernel_fixture.EDGE_COLUMNS, [])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(data, results): the network as CSV files, the parameter files (for a family's age grid) and the step file; no run has been made in it."""
    folder = tmp_path_factory.mktemp("forecast")
    data, results = folder / "data", folder / "results"
    write_data(data)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(results))
        test_ladder_params.write_results(results)
        test_family_holdout.put_steps(results)
        put_check(results)
    return data, results


def put_check(results, **accepted):
    """The numbers file of forecast_check.py as far as the forecast reads it; both rungs with fitness are accepted unless the call says otherwise."""
    rows = [("", "", "", "provisional", "False")]
    for rung, attempt in [(rung, attempt) for rung in ("M2", "M3") for attempt in (1, 2)]:   # both, because a stage in its own process reads the attempts that are in use
        ok = accepted.get(rung, True)
        rows += [("no_swarm", f"attempt {attempt}", rung, name, value) for name, value in (("fails", "3" if ok else "30"), ("trials", "60"), ("limit", "7"), ("top10_error", "0.01"),
                                                                                  ("accepted", str(ok)), ("why", "" if ok else "30 fails are more than 7"))]
    rows += [("no_swarm", "attempt 1", rung, name, value) for rung, fails in (("M1", "4"), ("joint", "13")) for name, value in (("fails", fails), ("trials", "60"))]
    pd.DataFrame([("forecast_check", *row) for row in rows], columns=["stage", "version", "family", "series", "name", "value"]).to_csv(
        Path(results) / "rq2" / "numbers_forecast_check.csv", index=False, lineterminator="\n")


def copy_of(source, folder, cache=False):
    data, results = Path(folder) / "data", Path(folder) / "results"
    shutil.copytree(source[0], data, ignore=None if cache else shutil.ignore_patterns(".cache"))
    shutil.copytree(source[1], results)
    return data, results


@contextlib.contextmanager
def pointed(data, results, run=None, seeds=SEEDS):
    """This process reads `data` and writes `results`, `seeds` count as the full request and no worker process is started."""
    lazy()
    from rq2lib import acceptance, ladder, ladder_runs
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(load, "DATA", Path(data))
        mp.setenv("HFG_DATA", str(data))
        mp.setenv("HFG_RESULTS", str(results))
        if seeds is not None:
            mp.setattr(ladder, "FORECAST_SEEDS", seeds)
        mp.setattr(acceptance, "IN_USE", IN_USE)
        mp.setattr(ladder_runs, "run", test_ladder_stage.serial_run() if run is None else run)
        yield mp


def read(results, name):
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


def note_of(results):
    return (Path(results) / "rq2" / "forecast.md").read_text(encoding="utf-8")


def number(results, version, family, name, series=""):
    frame = read(results, "numbers_forecast.csv")
    found = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["series"] == series) & (frame["name"] == name)]["value"]
    assert len(found) == 1, (version, family, series, name, len(found))
    return found.iloc[0]


def files_of(data, *parts):
    return sorted((Path(data) / ".cache" / "ladder").glob("_".join(("rep_forecast",) + parts) + "_*.npz"))


def refits_on(versions=VERSIONS, groups=GROUPS):
    forecast, _ = lazy()
    return forecast.refits_of(versions, groups)


def broken(mp, group, change, version=None):
    """rq2lib.refit.pre_cutoff with one group's bundle changed (of every version, or of one)."""
    _, refit = lazy()
    real = refit.pre_cutoff

    def pre_cutoff(inp, name):
        got = {part: dict(value) for part, value in real(inp, name).items()}
        if name == group and version in (None, inp["version"]):
            change(got)
        return got

    mp.setattr(refit, "pre_cutoff", pre_cutoff)


def no_kernel(got):
    got["kernel1"].update(note="no hits", a=float("nan"))
    got["m2"].update(note="no kernel: no hits", sigma=float("nan"), phi=float("nan"))


def no_joint(got):
    got["joint"].update(note="fit did not converge", spec=None, a=float("nan"), beta=float("nan"))


def no_beta1(got):
    got["beta1"].update(note="fit did not converge", spec=None, a=float("nan"), sigma=float("nan"), phi=float("nan"))


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    """One complete request (75 cells, two seeds), and what it asked of the simulator."""
    forecast, _ = lazy()
    from rq2lib import forward_sim
    data, results = copy_of(world, tmp_path_factory.mktemp("base"))
    grown = []
    with pointed(data, results) as mp:
        real = forward_sim.simulate_forward

        @functools.wraps(real)   # a spy, not another simulator: the origin of the files reads the function behind it
        def simulate_forward(schedule, rule=None, **kwargs):
            net = real(schedule, rule, **kwargs)
            _, _, version, group, rung, seed = kwargs["seed"]
            grown.append({"version": version, "group": group, "rung": rung, "seed": seed, "step": kwargs["step"], "meta_step": net.meta["step"]})
            return net

        mp.setattr(forward_sim, "simulate_forward", simulate_forward)
        assert forecast.main([]) == 0
    return {"data": data, "results": results, "grown": grown}


# ---------------------------------------------------------------- the request
def test_required_request(world, tmp_path):
    """75 cells, no_swarm first and its pooled network first, seeds 1201 to 1300 in every cell and another stream in every group."""
    forecast, _ = lazy()
    from rq2lib import ladder_runs
    data, results = copy_of(world, tmp_path)
    assert forecast.CELLS == tuple((v, g, r) for v in WORK_ORDER for g in GROUPS for r in RUNGS)
    with pointed(data, results, seeds=None):
        tasks, absent = forecast.request(refits_on())
    assert absent == {} and [(t["version"], t["group"], t["rung"]) for t in tasks] == list(forecast.CELLS) and len(tasks) == 75
    assert {t["block"] for t in tasks} == {"forecast"} and all(t["seeds"] == tuple(range(1201, 1301)) for t in tasks)
    keys = [(t["version"], t["group"], t["rung"], s) for t in tasks for s in t["seeds"]]
    assert len(keys) == len(set(keys)) == 7500
    first = {t["group"]: t for t in tasks if t["version"] == "no_swarm" and t["rung"] == "M1"}
    labels = [ladder_runs.labels_of(first[g], 1201) for g in GROUPS]
    assert [l[1:] for l in labels] == [("forecast", "no_swarm", g, "M1", 1201) for g in GROUPS]
    draws = {tuple(load.rng_for(*l, "eta").random(5)) for l in labels}
    assert len(draws) == len(GROUPS)
    assert len({first[g]["spec"]["a"] for g in GROUPS}) == len(GROUPS)  # each group has its own refit


# ---------------------------------------------------------------- fitness (D-12)
@pytest.mark.parametrize("group", ["pooled", "Llama"])
def test_fitness_of_a_run(world, tmp_path, group):
    """History models carry the refitted value (by model id), new models draw with mean 1 and the refitted spread; M1 and the joint fit have none."""
    forecast, refit = lazy()
    from rq2lib import acceptance, forward_sim, history, history_slots
    data, results = copy_of(world, tmp_path)
    seen = {}
    with pointed(data, results) as mp:
        real = forward_sim.simulate_forward

        def simulate_forward(schedule, rule=None, **kwargs):
            seen[kwargs["seed"][4]] = (schedule, kwargs.get("eta"))
            return real(schedule, rule, **kwargs)

        mp.setattr(forward_sim, "simulate_forward", simulate_forward)
        tasks = {t["rung"]: t for t in forecast.request(refits_on(("no_swarm",), (group,)))[0]}
        for rung in ("M1", "M2", "M3", "joint"):
            forecast.grown_net(tasks[rung], SEEDS[0])
        inp = refit.inputs("no_swarm")
        got = refit.pre_cutoff(inp, group)
        for rung in ("M2", "M3"):
            mine = (history_slots if acceptance.IN_USE[rung] == 2 else history).read(inp, got, rung, group)
            value = dict(zip(inp["net"].ids, mine["eta"]))
            schedule, eta = seen[rung]
            start = forecast.start_of("no_swarm", group)[1]
            n_history, sigma = start["counts"]["history_models"], tasks[rung]["spec"]["sigma"]
            assert eta.shape == (schedule.n_nodes,) and np.array_equal(eta[:n_history], [value[i] for i in schedule.root_ids[:n_history]])
            assert len(np.unique(eta[:n_history])) > 100  # they are the refitted values, not a constant
            new = eta[n_history:]
            n = len(new)
            assert n > 500 and abs(new.mean() - 1) < 4 * np.sqrt(np.expm1(sigma ** 2) / n)
            assert abs(np.log(new).std() - sigma) < 4 * sigma / np.sqrt(2 * n)
            assert sigma == mine["sigma"] and tasks[rung]["spec"]["a"] == mine["a"]   # the spread and a belong to the values of the old models
            assert (mine["a"] == got["beta1"]["a"]) == (rung == "M3" and acceptance.IN_USE[rung] == 1)
    assert seen["M1"][1] is None and seen["joint"][1] is None


# ---------------------------------------------------------------- the real side
@pytest.mark.parametrize("group", ["pooled", "Gemma"])
def test_same_slots_on_both_sides(world, tmp_path, group):
    """The real counterpart and a grown network hold the same models, the same history and the same number of links of every new model."""
    forecast, _ = lazy()
    data, results = copy_of(world, tmp_path)
    with pointed(data, results):
        tasks = {t["rung"]: t for t in forecast.request(refits_on(("no_swarm",), (group,)))[0]}
        net, start = forecast.start_of("no_swarm", group)
        real = forecast.real_counterpart(net, start)
        counts = start["counts"]
        assert counts["later_links"] > 0 and counts["undated_links"] > 0 and counts["new_roots_at_first_child"] > 0
        if group == "pooled":
            assert counts["history_child_later_links"] >= 3
        assert real.n_edges == counts["history_links"] + counts["slot_links"] < net.n_edges
        observed = set(zip(net.ids[net.parent], net.ids[net.child]))
        assert set(zip(real.ids[real.parent], real.ids[real.child])) <= observed
        for rung in ("M1", "M3"):
            sim = forecast.grown_net(tasks[rung], SEEDS[0])
            n_roots = start["schedule"].n_roots  # the real side keeps the observed ids of the slots, a grown network names them sim:NNNNNNN
            assert real.n_nodes == sim.n_nodes and np.array_equal(real.ids[:n_roots], sim.ids[:n_roots]) and np.array_equal(real.node_sec, sim.node_sec)
            old_real, old_sim = real.t < CUT, sim.t < CUT
            for name in ("parent", "child", "t"):
                assert np.array_equal(getattr(real, name)[old_real], getattr(sim, name)[old_sim]), name
            short = np.bincount(real.child, minlength=real.n_nodes) - np.bincount(sim.child, minlength=sim.n_nodes)
            assert (short >= 0).all() and short.sum() == sim.meta["n_edges_short"]


def test_statistics_after_the_cutoff(world):
    """A hand case: a child at the cutoff second counts and one a second earlier does not; November is compared with the observed October list."""
    forecast, _ = lazy()
    from rq2lib import forward_sim, score_table
    parents = [f"P{i:02d}" for i in range(25)]
    nodes = [(p, sec(2025, 1) + i, "Llama", "u", False) for i, p in enumerate(parents)]
    links = []

    def add(parent, name, when):
        nodes.append((name, when, "Llama", "u", False))
        links.append((parent, name, "finetune"))

    for i in range(20):
        add(parents[i], f"sep{i:02d}", sec(2025, 9, 10))
        add(parents[i], f"oct{i:02d}", sec(2025, 10, 10))
    add("P00", "before", CUT - 1)
    add("P01", "at", CUT)
    for i in range(5, 25):
        add(parents[i], f"nov{i:02d}", sec(2025, 11, 10))
    add("nov05", "grandchild", sec(2025, 12, 10))
    add("P02", "too late", sec(2026, 11, 5))
    add("P03", "undated", None)
    net = sim_helpers.make_net(nodes, links)
    start = forward_sim.start_state(net, CUT, END)
    assert forecast.cutoff_sec() == CUT and forecast.end_sec() == END
    counts = start["counts"]
    assert (counts["history_links"], counts["slot_links"], counts["later_links"], counts["undated_links"]) == (41, 22, 1, 1)
    real = forecast.real_counterpart(net, start)
    assert set(real.ids) == set(net.ids) - {"too late", "undated"}
    got = forecast.forecast_statistics(real, CUT)

    n_after = 22  # "at", twenty in November and one grandchild
    assert dict(zip(got["hist_k"].tolist(), got["hist_n"].tolist())) == {0: real.n_nodes - n_after, 1: n_after}
    assert float(got["top10_share"]) == pytest.approx(10 / n_after)
    assert float(got["leaf_share"]) == pytest.approx(21 / n_after)  # of the models that arrived after the cutoff; nov05 has a child
    assert float(got["mean_depth"]) == pytest.approx(23 / n_after)
    assert (int(got["young"]), int(got["young_hits"])) == (1, n_after)
    # October's list is P00 to P19; November's is P01 and P05 to P23 (21 parents with one child each, the node index breaks the tie)
    from rq2lib import turnover
    months = turnover.window_months()
    november = turnover.month_index("2025-11")
    finite = np.flatnonzero(np.isfinite(got["overlap_new"]))
    assert months[finite].tolist() == [november] and float(got["overlap_new"][finite[0]]) == pytest.approx(16 / 20)
    assert score_table.value_of(got, "top20_overlap") == pytest.approx(16 / 20)  # September to October, before the cutoff, is not in it
    assert not np.isfinite(got["overlap_total"][months < november]).any()
    assert forecast.forecast_months() == [turnover.month_label(m) for m in range(november, november + 12)]


# ---------------------------------------------------------------- the check on planted networks comes first (CR-01)
def test_a_rung_that_was_not_accepted_is_not_forecast(world, tmp_path, capsys):
    """Without the check nothing is grown; a rung that did not pass it reads no estimate with its figures in every group, and the other rungs are as they were."""
    forecast, _ = lazy()
    data, results = copy_of(world, tmp_path)
    args = ["--versions", "no_swarm", "--groups", "pooled", "Llama"]
    with pointed(data, results):
        (results / "rq2" / "numbers_forecast_check.csv").unlink()
        assert forecast.main(args) == 1 and "forecast_check.py" in capsys.readouterr().err and not files_of(data)
        put_check(results, M3=False)
        tasks, absent = forecast.request(refits_on(("no_swarm",), ("pooled", "Llama")))
        assert {t["rung"] for t in tasks} == {"M0", "M1", "M2", "joint"} and set(absent) == {("no_swarm", g, "M3") for g in ("pooled", "Llama")}
        assert all(why.startswith("no estimate: ") and "30 of 60" in why and "at most 7" in why and "forecast_check.md" in why for why in absent.values())
        frame = pd.read_csv(results / "rq2" / "numbers_forecast_check.csv", dtype=str, keep_default_na=False)
        frame.loc[frame["name"] == "provisional", "value"] = "True"
        frame.to_csv(results / "rq2" / "numbers_forecast_check.csv", index=False)
        with pytest.raises(ValueError, match="test run"):
            forecast.request(refits_on(("no_swarm",), ("Llama",)))


def test_note_without_the_rungs_with_fitness(base, tmp_path):
    """With neither rung accepted the table keeps the other three as they are, M2 and M3 read no estimate everywhere, no second reading is formed and the note says all of it."""
    forecast, _ = lazy()
    data, results = copy_of((base["data"], base["results"]), tmp_path, cache=True)
    put_check(results, M2=False, M3=False)
    before = read(results, "forecast.csv")
    with pointed(data, results):
        assert forecast.main([]) == 0
    table, params, note = read(results, "forecast.csv"), read(results, "forecast_params.csv"), note_of(results)
    kept = lambda frame: frame[~frame["rung"].isin(("M2", "M3"))].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(kept(table), kept(before))
    gone = table[table["rung"].isin(("M2", "M3"))]
    assert len(gone) and set(gone["median"]) == {""} and set(gone["status"]) <= {"no estimate", "not scored"}
    assert set(params[params["rung"].isin(("M2", "M3"))]["status"]) == {"no estimate"} and not set(read(results, "forecast_networks.csv")["rung"]) & {"M2", "M3"}
    first = note.split("\n\n")[0]
    assert "Not grown on" not in first and first.count("was grown on no version and for no family") == 2
    said = [line for line in first.split("\n") if "has no score on any counted statistic" in line]
    assert len(said) == 2 * len(VERSIONS) and all(line.endswith("it was not grown, for the reason at the end of this paragraph.") for line in said)
    assert first.count("did not pass the check on planted networks") == 2   # the reason once for each rung, not at every cell
    fitness = note.split("## Fitness")[1].split("\n## ")[0]
    assert "M3 has no forecast although its revised reading was tried" in fitness and "could not have been used in any case" in fitness and "a test of the method only" in fitness
    assert "M0, M1 and the joint fit; M2 and M3 did not pass the check on planted networks and are not grown" in note
    reading = note.split("## M3 against the joint fit")[1].split("\n## ")[0]
    assert "Not formed" in reading and "held-out data" not in reading
    assert "M2 grows with beta 1" not in note and all(note.count(f"{rung}, attempt 1: 30 of 60") == 1 for rung in ("M2", "M3")) and "attempt 2: 30 of 60" in note


# ---------------------------------------------------------------- refits that are not usable
@pytest.mark.parametrize("change, rungs, words", [
    (no_kernel, ("M1", "M2"), "no hits"),
    (no_joint, ("joint",), "fit did not converge"),
    (no_beta1, ("M3",), "fit did not converge"),
], ids=["no kernel", "joint fit not converged", "no age fit"])
def test_no_substitute_for_a_family(world, tmp_path, change, rungs, words):
    """The rungs that need the refit have no network and no number of anyone else's; the other rungs of the family, M0 among them, are grown."""
    forecast, _ = lazy()
    data, results = copy_of(world, tmp_path)
    with pointed(data, results) as mp:
        broken(mp, "Llama", change)
        assert forecast.main(["--versions", "no_swarm", "--provisional"]) == 0
    params = read(results, "forecast_params.csv").set_index(["group", "rung"])
    assert list(read(results, "forecast_params.csv").columns) == ["version", "group", "rung", "a", "beta", "sigma", "curve_id", "status", "reason"]
    for rung in RUNGS:
        row = params.loc[("Llama", rung)]
        lost = rung in rungs
        assert row["status"] == ("no estimate" if lost else "estimate") and (words in row["reason"]) == lost, rung
        assert bool(files_of(data, "no_swarm", "Llama", rung)) != lost, rung
        if lost:
            assert (row["a"], row["beta"], row["sigma"], row["curve_id"]) == ("", "", "", "") and row["reason"].startswith("no estimate: ")
    assert set(params.drop([("Llama", r) for r in rungs])["status"]) == {"estimate"} and len(params) == 25
    table = read(results, "forecast.csv")
    for rung in rungs:
        mine = table[(table["rung"] == rung) & (table["statistic"] == "depth:Llama")]
        assert list(mine["status"]) == ["no estimate"] and list(mine["median"]) == [""] and words in mine["note"].iloc[0]
    networks = read(results, "forecast_networks.csv")
    gone = (networks["group"] == "Llama") & networks["rung"].isin(rungs)
    assert not gone.any() and len(networks) == len(SEEDS) * (25 - len(rungs))


def test_depth_needs_four_families(base, tmp_path):
    """One family without a refit: the counted depth of that rung and version is not scored, with family and reason, and no mean of three appears."""
    forecast, _ = lazy()
    data, results = copy_of((base["data"], base["results"]), tmp_path, cache=True)
    for path in files_of(data, "no_swarm", "Llama", "M3"):
        path.unlink()
    figures = []
    with pointed(data, results) as mp:
        broken(mp, "Llama", no_beta1, version="no_swarm")
        real = forecast.stats_figure

        def stats_figure(*args):
            figures.append(real(*args))
            return figures[-1]

        mp.setattr(forecast, "stats_figure", stats_figure)
        assert forecast.main([]) == 0
    table = read(results, "forecast.csv")
    depth = table[table["statistic"] == "depth"].set_index(["version", "rung"])
    row = depth.loc[("no_swarm", "M3")]
    assert row["status"] == "not scored" and (row["median"], row["lo"], row["hi"], row["fails"], row["closeness"]) == ("", "", "", "", "")
    assert "Llama" in row["note"] and "fit did not converge" in row["note"]
    assert set(depth.drop([("no_swarm", "M3")])["status"]) == {"scored"} and len(depth) == 3 * len(RUNGS)
    mine = table[(table["version"] == "no_swarm") & (table["rung"] == "M3")].set_index("statistic")
    assert [mine.loc[f"depth:{f}", "status"] for f in FAMILIES] == ["no estimate", "scored", "scored", "scored"]
    assert number(results, "no_swarm", "families", "depth_status", "M3") == "not scored"
    assert "Llama" in number(results, "no_swarm", "families", "depth_reason", "M3")
    assert number(results, "no_swarm", "families", "depth_sim_median", "M3") == ""
    note = note_of(results)
    first = note.split("\n\n")[0]
    line = [l for l in first.split("\n") if l.startswith("On no_swarm, M3 ")]
    assert len(line) == 1 and "no score on depth (mean over the four families)" in line[0] and "Llama" in line[0] and "fit did not converge" in line[0]
    assert "no counted statistic." not in line[0]
    assert any(l.startswith("Not grown on no_swarm: Llama, M3 fitness + aging: ") for l in first.split("\n"))
    texts = " ".join(t.get_text() for t in figures[-1].findobj(match=lambda a: hasattr(a, "get_text"))).replace("\n", " ")
    assert "not scored" in texts and "Llama" in texts and "fit did not converge" in texts
    import matplotlib.pyplot as plt
    plt.close("all")


def test_only_documented_absences(base, tmp_path, capsys):
    """--status and the table accept a cell listed as "no estimate"; a missing file of a usable cell is not accepted, nor a listing of a usable cell."""
    forecast, _ = lazy()
    source = (base["data"], base["results"])
    # a documented absence
    data, results = copy_of(source, tmp_path / "a", cache=True)
    for path in files_of(data, "no_swarm", "Llama", "joint"):
        path.unlink()
    with pointed(data, results) as mp:
        broken(mp, "Llama", no_joint, version="no_swarm")
        assert forecast.main(["--status"]) == 1  # the listing still says estimate: the file and the refits disagree
        assert "forecast_params.csv" in capsys.readouterr().err
        assert forecast.main([]) == 0
        capsys.readouterr()
        assert forecast.main(["--status"]) == 0
        out = capsys.readouterr().out
        assert "no_swarm Llama joint: no estimate" in out and "148 of 148 networks complete" in out
    assert not files_of(data, "no_swarm", "Llama", "joint")

    # a missing file of a usable cell
    data, results = copy_of(source, tmp_path / "b", cache=True)
    files_of(data, "no_swarm", "pooled", "M1")[1].unlink()
    before = {name: (results / "rq2" / name).read_bytes() for name in FILES}
    with pointed(data, results, run=lambda tasks, max_workers, replicate=None, chunk=None: {"grown": 0, "complete": 0}):
        assert forecast.main(["--status"]) == 3
        capsys.readouterr()
        assert forecast.main([]) == 1
        assert "no_swarm pooled M1" in capsys.readouterr().err
    assert {name: (results / "rq2" / name).read_bytes() for name in FILES} == before

    # a cell listed as "no estimate" although its refit is usable
    data, results = copy_of(source, tmp_path / "c", cache=True)
    params = read(results, "forecast_params.csv")
    cell = (params["version"] == "full") & (params["group"] == "Qwen") & (params["rung"] == "M2")
    params.loc[cell, ["status", "reason"]] = ["no estimate", "no estimate: kernel with beta held at 1: no hits"]
    params.to_csv(results / "rq2" / "forecast_params.csv", index=False, lineterminator="\n")
    with pointed(data, results):
        assert forecast.main(["--status"]) == 1
    err = capsys.readouterr().err
    assert "full Qwen M2" in err and "usable" in err


# ---------------------------------------------------------------- the second reading
def reading_rows(wins_on_no_swarm):
    """Counted rows of M3 and the joint fit: M3 closer everywhere, except that on no_swarm depth is not scored and M3 wins so many of the other four."""
    rows = []
    for version in VERSIONS:
        for i, statistic in enumerate(COUNTED):
            for rung in AGED:
                closer = rung == ("M3" if version != "no_swarm" or i < wins_on_no_swarm else "joint")
                row = {"version": version, "rung": rung, "statistic": statistic, "role": "counted", "status": "scored", "closeness": 0.1 if closer else 0.2,
                       "note": ""}
                if version == "no_swarm" and statistic == "depth":
                    row.update(status="not scored", closeness=None, note="the mean over the four families needs all four; Llama: no estimate: joint fit: x")
                rows.append(row)
    return rows


def test_second_reading(base):
    """The sentence is that of validation_rule.second_reading: three wins of the other four are still needed where depth is not scored."""
    forecast, _ = lazy()
    from rq2lib import validation_rule
    won = forecast.reading_of(reading_rows(3))
    lost = forecast.reading_of(reading_rows(2))
    assert won["winner"] == "M3" and won["n_scored"]["no_swarm"] == 4 and lost["winner"] is None
    for reading in (won, lost):
        assert "no_swarm depth" in reading["text"] and "Llama" in reading["text"]
    assert lost["text"].startswith(validation_rule.NOT_SEPARATED)

    table = read(base["results"], "forecast.csv")
    by = {(r["version"], r["rung"], r["statistic"]): float(r["closeness"]) for r in table.to_dict("records") if r["rung"] in AGED and r["closeness"]}
    votes = {v: {s: validation_rule.vote(by[(v, "M3", s)], by[(v, "joint", s)]) for s in COUNTED} for v in VERSIONS}
    want = validation_rule.second_reading(votes, {})["text"]
    note = note_of(base["results"])
    section = note.split("## M3 against the joint fit: a second reading")[1].split("\n## ")[0]
    assert want in section and "verdict of D-07 is the one of the validation table" in section
    assert number(base["results"], "", "", "text", "second reading") == want


def test_depth_comes_from_the_family_forecasts(base, world, tmp_path, capsys):
    """The counted depth is the mean over the four family networks of one seed; the pooled network's depth takes no part."""
    forecast, _ = lazy()
    from rq2lib import ladder_runs, validation
    networks, table = read(base["results"], "forecast_networks.csv"), read(base["results"], "forecast.csv")
    differs = 0
    for version in VERSIONS:
        for rung in RUNGS:
            mine = networks[(networks["version"] == version) & (networks["rung"] == rung)]
            per = {f: mine[mine["group"] == f].sort_values("seed")["mean_depth"].astype(float).to_numpy() for f in FAMILIES}
            mean = np.mean([per[f] for f in FAMILIES], axis=0)
            row = table[(table["version"] == version) & (table["rung"] == rung) & (table["statistic"] == "depth")].iloc[0]
            assert row["group"] == "families" and float(row["median"]) == pytest.approx(np.median(mean), rel=1e-6)
            pooled = mine[mine["group"] == "pooled"]["mean_depth"].astype(float)
            differs += abs(np.median(pooled) - np.median(mean)) > 1e-4
    assert differs
    with pointed(base["data"], base["results"]):
        real = []
        for family in FAMILIES:
            net, start = forecast.start_of("no_swarm", family)
            real.append(validation.mean_depth(forecast.real_counterpart(net, start), CUT))
    shown = table[(table["version"] == "no_swarm") & (table["rung"] == "M0") & (table["statistic"] == "depth")]["real"]
    assert float(shown.iloc[0]) == pytest.approx(np.mean(real), rel=1e-7)

    data, results = copy_of(world, tmp_path)

    def short_run(tasks, max_workers, replicate=None, chunk=None):
        for task in tasks:
            for seed in ladder_runs.missing_seeds(task):
                if (task["group"], task["rung"], seed) != ("Gemma", "M0", SEEDS[-1]):
                    ladder_runs._work(task, (seed,), replicate)
        return {"grown": 0, "complete": 0}

    with pointed(data, results, run=short_run):
        assert forecast.main(["--versions", "no_swarm", "--provisional"]) == 1
    assert "no_swarm Gemma M0" in capsys.readouterr().err
    assert not [name for name in FILES if (results / "rq2" / name).exists()]


# ---------------------------------------------------------------- the steps
@pytest.mark.parametrize("rung", RUNGS)
def test_step_of_each_rung(base, rung):
    """Every network, pooled or of a family, is grown at the committed step of its class; the note names both steps and what each was checked on."""
    want = load.SIM_STEP / DIVISORS["aged" if rung in AGED else "aging_free"]
    assert want != load.SIM_STEP
    mine = [g for g in base["grown"] if g["rung"] == rung]
    assert {(g["version"], g["group"], g["seed"]) for g in mine} == {(v, g, s) for v in VERSIONS for g in GROUPS for s in SEEDS}
    assert {(g["step"], g["meta_step"]) for g in mine} == {(want, want)}
    for name in ("forecast_networks.csv", "forecast.csv"):
        frame = read(base["results"], name)
        assert frame[frame["rung"] == rung]["step"].astype(float).to_numpy() == pytest.approx(want, rel=1e-7)
    note = note_of(base["results"])
    assert f"{load.SIM_STEP / DIVISORS['aged']:g}" in note and f"{load.SIM_STEP / DIVISORS['aging_free']:g}" in note
    assert "no_swarm, full, quant_collapsed" in note and "the step is not checked against a finer one" in note
    assert "The steps were not checked on forecast networks" in note


# ---------------------------------------------------------------- the stage as a program
def test_stage_fixture(world, tmp_path):
    """End to end in processes of its own: a partial run needs --provisional, a failed network is grown by the next run, one or two workers give
    the same bytes. Each of the five runs starts its own Python and its own workers, which is where the time of this test goes."""
    first, second = copy_of(world, tmp_path / "a"), copy_of(world, tmp_path / "b")

    def stage(where, *args):
        return fitness_fixture.run(RUN, "--versions", "no_swarm", "--seeds", 2, *args, data=where[0], results=where[1], cwd=tmp_path)

    wall = first[0] / ".cache" / "ladder" / "rep_forecast_no_swarm_Gemma_joint_1202.npz"
    wall.mkdir(parents=True)  # nothing can be written over a folder: this network fails
    done = stage(first, "--max-workers", 2)
    assert done.returncode == 1 and "forecast no_swarm Gemma joint" in done.stderr, done.stdout + done.stderr
    assert not [name for name in FILES if (first[1] / "rq2" / name).exists()]
    wall.rmdir()
    done = stage(first, "--max-workers", 2)
    assert done.returncode == 0 and "no table written" in done.stdout, done.stdout + done.stderr
    assert not [name for name in FILES if (first[1] / "rq2" / name).exists()]  # one version and 2 of 100 seeds
    done = stage(first, "--max-workers", 2, "--provisional")
    assert done.returncode == 0 and re.search(r"0 networks to grow \((4[4-9]|50) complete\)", done.stdout), done.stdout + done.stderr   # 50 less the cells without an estimate
    wrote = {name: (first[1] / "rq2" / name).read_bytes() for name in FILES}
    table = read(first[1], "forecast.csv")
    assert set(table["provisional"]) == {"True"}
    assert note_of(first[1]).startswith("Provisional run: 2 of 100 networks per rung; without the versions full and quant_collapsed")
    other = stage(second, "--max-workers", 1, "--provisional")
    assert other.returncode == 0, other.stderr
    for name in FILES:
        assert (second[1] / "rq2" / name).read_bytes() == wrote[name], name


def test_status_and_a_part_of_the_groups(world, tmp_path, capsys):
    """A request without all five groups is grown and writes no table, also with --provisional; --status counts it (exit 3 while one is missing)."""
    forecast, _ = lazy()
    data, results = copy_of(world, tmp_path)
    part = ["--versions", "no_swarm", "--groups", "Qwen", "--seeds", "2"]
    with pointed(data, results):
        assert forecast.main(part + ["--status"]) == 3 and "0 of 10 networks complete" in capsys.readouterr().out
        assert forecast.main(part + ["--provisional"]) == 0 and "no table written" in capsys.readouterr().out
        assert forecast.main(part + ["--status"]) == 0 and "10 of 10 networks complete" in capsys.readouterr().out
        before = {path.name: path.read_bytes() for path in files_of(data)}
        assert forecast.main(part + ["--pilot"]) == 0
        out = capsys.readouterr().out
        assert out.count("note: pilot no_swarm Qwen ") == len(RUNGS) and "(5 networks timed)" in out
        assert {path.name: path.read_bytes() for path in files_of(data)} == before  # the pilot writes no replicate
    assert len(files_of(data, "no_swarm", "Qwen")) == 10 and not [name for name in FILES if (results / "rq2" / name).exists()]


def test_gates(world, tmp_path, capsys):
    """An aged rung without the step file or without the recorded decision: exit 1 and nothing is grown."""
    forecast, _ = lazy()
    from rq2lib import validation_rule
    data, results = copy_of(world, tmp_path / "a")
    with pointed(data, results) as mp:
        mp.setattr(validation_rule, "SHAPE_DECISION", "")
        assert forecast.main([]) == 1
    assert "D-07" in capsys.readouterr().err
    (results / "rq2" / "numbers_ladder_step.csv").unlink()
    with pointed(data, results):
        assert forecast.main([]) == 1
    assert "ladder_step.py" in capsys.readouterr().err
    assert not (data / ".cache" / "ladder").exists()
    for bad in (["--seeds", "101"], ["--seeds", "0"], ["--max-workers", "21"], ["--pilot", "--status"]):
        with pytest.raises(SystemExit) as stop:
            forecast.main(bad)
        assert stop.value.code == 2, bad


def test_no_tuning_arguments():
    """No option sets a cutoff, a window, a parameter, a step or a scale."""
    forecast, refit = lazy()
    options = {o for action in forecast.build_parser()._actions for o in action.option_strings}
    assert options == {"-h", "--help", "--versions", "--groups", "--seeds", "--max-workers", "--pilot", "--status", "--provisional"}
    assert refit.FORECAST_CUTOFF == "2025-11-01T00:00:00Z" and forecast.cutoff_sec() == CUT and forecast.end_sec() == END


# ---------------------------------------------------------------- the note
def test_note(base):
    """What the note must say, with its counts read from the numbers of the run."""
    forecast, _ = lazy()
    from rq2lib import heldout, ladder, score_table
    results = base["results"]
    note = note_of(results)
    n = lambda version, group, name: int(float(number(results, version, group, name)))  # noqa: E731
    assert "2025-11-01" in note and "refitted on the links before" in note
    weak = "those grown by the joint fit in 13 of 60 and those grown by M1 in 4 of 60"   # the controls of the check on planted networks, from its numbers file
    assert weak in note.split("\n\n")[0].split("\n")[1] and "weak evidence" in note.split("\n\n")[0].split("\n")[1]
    assert weak in note.split("## What the bands leave out")[1].split("\n## ")[0]
    assert "before any forecast of the real network was grown with the corrected reading" in note and "had been scored before (commit 45be1d0)" in note
    assert "`rq2lib/history_slots.py` for M2; for M3 `rq2lib/history.py`" in note and "has no forecast although" not in note   # both rungs are accepted here
    assert "it is not a prediction of the future of the Hub" in note
    assert forecast.D12_TEXT in note and "not circular" in forecast.D12_TEXT and "mean 1" in forecast.D12_TEXT
    assert "M1′ is not run here" in note and "M0, M1, M2, M3 and the joint fit" in note.split("M1′ is not run here")[1].split("\n")[0]   # CR-01: the real reason
    assert "all but name" not in note and "ladder_table.md" in note.split("M1′ is not run here")[1].split("\n")[0]
    assert "the fallback of forward_sim.simulate_forward" in note and "the spread of two networks" in note
    assert "The columns models and k_max over N are those of the whole subtree, history included" in note
    assert "read together from one likelihood" in note and "the held-out months included" in note and "month factors from all four families" not in note
    assert "forecast_check.md" in note and "M2, attempt 1: 3 of 60 comparisons fail, at most 7 may: accepted" in note and "that old and new models are on one scale" not in note
    with pointed(base["data"], results):
        for version in VERSIONS:
            counts = forecast.start_of(version, "pooled")[1]["counts"]
            for family, got in forecast.late_labels(version).items():
                assert f"{version}, {family}: {got['models']} model{'' if got['models'] == 1 else 's'} with {got['links']:,} of the {got['family_links']:,} links of the family before the cutoff" in note
            for name in ("slot_links", "later_links", "history_child_later_links", "undated_links", "new_roots", "new_roots_at_first_child"):
                assert n(version, "pooled", name) == counts[name] and counts[name] > 0, name
                assert f"{counts[name]:,}" in note, (version, name)
    assert "from 2026-11-01 on" in note and "its own parent after the cutoff" in note
    assert "enter at their first child's second" in note and "observed arrivals" in note
    assert heldout.HELD_OUT_DECLARATION in note
    assert note.count("## What the bands leave out") == 1 and "The bands leave out parameter uncertainty (D-10)" in note
    for label in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert any(line.startswith(f"| no_swarm | {label} |") and line.endswith("| n/a |") for line in note.split("\n"))
    assert score_table.BASE_REASON in note
    table = read(results, "forecast.csv")
    assert list(table.columns) == list(score_table.SCORE_COLUMNS) and set(table["provisional"]) == {"False"}
    first = note.split("\n\n")[0].split("\n")
    failed = table[table["fails"] == "True"]
    assert len(failed)
    for row in failed.to_dict("records"):
        said = [s for s in first if s.startswith(f"On {row['version']}, {ladder.RUNG_LABELS[row['rung']]} ")]
        label = "depth (mean over the four families)" if row["statistic"] == "depth" else row["statistic"].split("_")[0].replace("top10", "top-10")
        assert len(said) == 1 and (row["statistic"] == "top20_overlap" or label in said[0]), (row["version"], row["rung"], row["statistic"])
    png = (results / "rq2" / "forecast.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and b"Software" not in png and len(png) > 5000
    month = forecast.forecast_months()[-1]
    for rung in RUNGS + ("real",):
        assert number(results, "full", "pooled", f"top10_so_far_{month}" + ("" if rung == "real" else "_median"), rung) != ""


def toy_rows(rung, statistic, **over):
    row = {"version": "no_swarm", "group": "families" if statistic == "depth" else "pooled", "rung": rung, "statistic": statistic, "role": "counted",
           "status": "scored", "fails": False, "real": 0.5, "median": 0.4, "lo": 0.3, "hi": 0.45, "direction": "above", "miss": 0.1, "note": ""}
    row.update(over)
    return row


def test_late_labels(world, tmp_path):
    """Models that were in the network at the cutoff and got their own parent after it have their label from that link alone: counted again from plain lists, per family."""
    forecast, _ = lazy()
    node_sec, fam, parent, child = network()
    data, results = copy_of(world, tmp_path)
    links = [(p, c) for p, c in zip(parent.tolist(), child.tolist()) if node_sec[c] != load.NO_TIME]
    old = {c for _, c in links if node_sec[c] < CUT} | {p for p, c in links if node_sec[c] < CUT}
    late = {c for _, c in links if CUT <= node_sec[c] < END and c in old}
    assert len(late) >= 3
    want = {}
    for j, family in enumerate(FAMILIES):
        mine = [(p, c) for p, c in links if fam[p, j] and fam[c, j] and node_sec[c] < CUT]
        models = [c for c in late if fam[c, j]]
        if models:
            want[family] = {"models": len(models), "links": sum(p in models for p, _ in mine), "family_links": len(mine)}
    with pointed(data, results):
        got = forecast.late_labels("no_swarm")
    assert got == want and want and all(value["links"] > 0 for value in want.values())
    said = forecast.label_lines({"no_swarm": got}, ("no_swarm",))
    assert "only from that later link" in said[0] and all(f"{value['links']:,} of the {value['family_links']:,} links" in said[0] for value in want.values())
    assert forecast.label_lines({"no_swarm": {}}, ("no_swarm",)) == []


def test_first_paragraph_names_every_fail_and_every_gap():
    """A rung with a gap is never said to have no fail without the gap, and every gap comes with its reason."""
    forecast, _ = lazy()
    rows = []
    for rung in RUNGS:
        for statistic in COUNTED:
            over = {}
            if rung == "M1" and statistic in ("top10_share", "depth"):
                over = {"fails": True}
            if rung == "M2" and statistic == "top20_overlap":
                over = {"status": "no estimate", "fails": None, "note": "none of the 100 networks has a finite value"}
            if rung == "M3" and statistic == "depth":
                over = {"status": "not scored", "fails": None, "note": "the mean over the four families needs all four; Qwen: no estimate: x"}
            if rung == "joint":
                over = {"status": "no estimate", "fails": None, "note": "no estimate: joint fit: fit did not converge"}
            rows.append(toy_rows(rung, statistic, **over))
    absent = {("no_swarm", "Qwen", "M3"): "no estimate: beta = 1 age fit: x"}
    text = forecast.finding(pd.DataFrame(rows), ("no_swarm",), absent, provisional=False).split("\n")
    assert "\n\n" not in "\n".join(text) and text[0].startswith("Of 25 comparisons") and "2 fail" in text[0] and "7 have no score" in text[0]
    line = {r: [l for l in text if l.startswith(f"On no_swarm, {label} ")][0] for r, label in
            (("M0", "M0 uniform"), ("M1", "M1 Price"), ("M2", "M2 fitness"), ("M3", "M3 fitness + aging"), ("joint", "joint fit (popularity + aging)"))}
    assert line["M0"] == "On no_swarm, M0 uniform fails no counted statistic."
    assert "fails two of five counted statistics" in line["M1"] and "top-10 edge share" in line["M1"]
    assert "depth (mean over the four families)" in line["M1"] and "real 0.5, simulated median 0.4" in line["M1"]
    for rung, label, reason in (("M2", "month-to-month top-20 overlap", "none of the 100 networks"),
                                ("M3", "depth (mean over the four families)", "Qwen: no estimate: x")):
        assert "fails no counted statistic among the four that have a score" in line[rung]
        assert f"has no score on {label}" in line[rung] and reason in line[rung]
    assert "has no score on any counted statistic" in line["joint"] and "fit did not converge" in line["joint"]
    assert "Not grown on no_swarm: Qwen, M3 fitness + aging: no estimate: beta = 1 age fit: x." in text
    assert "weak evidence" not in "\n".join(text)
    text = forecast.finding(pd.DataFrame(rows), ("no_swarm",), absent, provisional=False, controls="X").split("\n")
    assert "weak evidence" in text[1] and "X" in text[1] and text[0].startswith("Of 25 comparisons")


# ---------------------------------------------------------------- the figure
def test_stats_figure_marks_each_rungs_own_distance():
    """Degree shape: one short mark of the real network per rung; the other statistics one line; a cell without a score is marked in its place."""
    forecast, _ = lazy()
    rows = [toy_rows(r, s, version=v, real=(0.3 + 0.1 * i if s == "degree_shape" else 0.7), median=0.1, lo=0.05, hi=0.2)
            for v in ("full", "no_swarm") for s in COUNTED for i, r in enumerate(RUNGS)]
    for row in rows:
        if (row["version"], row["rung"], row["statistic"]) == ("full", "M3", "depth"):
            row.update(status="not scored", median=np.nan, lo=np.nan, hi=np.nan, note="Llama: no estimate: joint fit: x")
    band = (np.full(12, 0.2), np.full(12, 0.1), np.full(12, 0.3))
    monthly = {v: {"real": np.linspace(0.1, 0.2, 12), **{r: band for r in RUNGS}} for v in ("full", "no_swarm")}
    fig = forecast.stats_figure(pd.DataFrame(rows), monthly, ("full", "no_swarm"))
    try:
        axes = np.array(fig.axes).reshape(len(COUNTED) + 1, 2)
        assert [ax.get_title() for ax in axes[0]] == ["full", "no_swarm"]
        for i, statistic in enumerate(COUNTED):
            for j, ax in enumerate(axes[i]):
                marks = [seg for c in ax.collections if c.get_label() == "real network" for seg in c.get_segments()]
                lines = [float(line.get_ydata()[0]) for line in ax.lines if line.get_label() == "real network"]
                if statistic == "degree_shape":
                    found = sorted((float(seg[:, 0].mean()), float(seg[0, 1])) for seg in marks)
                    assert found == [pytest.approx((x, 0.3 + 0.1 * x)) for x in range(len(RUNGS))] and not lines
                else:
                    assert not marks and lines == [0.7]
                words = [(t.get_position()[0], t.get_text()) for t in ax.texts]
                assert words == ([(RUNGS.index("M3"), "not scored")] if (statistic, j) == ("depth", 0) else [])
        for ax in axes[len(COUNTED)]:
            real = [line for line in ax.lines if line.get_label() == "real network"]
            assert len(real) == 1 and len(real[0].get_ydata()) == 12 and len(ax.lines) == 1 + len(RUNGS) and len(ax.collections) == len(RUNGS)
            assert "2025-11" in ax.get_xlabel() and "2026-10" in ax.get_xlabel() and "links so far" in axes[len(COUNTED)][0].get_ylabel()
        assert any("Llama: no estimate: joint fit: x" in t.get_text().replace("\n", " ") for t in fig.texts)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_labels_of_a_missing_rung_keep_clear_of_the_real_line():
    """"no estimate" stands at the bottom of a panel, and at the top where the line of the real network lies in that part."""
    forecast, _ = lazy()
    import matplotlib.pyplot as plt
    rows = [toy_rows(r, s, version=v, real=0.12 if v == "full" else 0.5, median=m, lo=m, hi=m) for v in ("full", "no_swarm") for s in COUNTED for r, m in zip(RUNGS, (0.1, 0.9, 0.5, 0.5, 0.4))]
    for row in rows:
        if row["rung"] in ("M2", "M3"):
            row.update(status="no estimate", median=np.nan, lo=np.nan, hi=np.nan, note="no estimate: x")
    band = (np.full(12, 0.2), np.full(12, 0.1), np.full(12, 0.3))
    fig = forecast.stats_figure(pd.DataFrame(rows), {v: {"real": np.full(12, 0.1), **{r: band for r in ("M0", "M1", "joint")}} for v in ("full", "no_swarm")}, ("full", "no_swarm"))
    try:
        fig.canvas.draw()
        axes = np.array(fig.axes).reshape(len(COUNTED) + 1, 2)
        for i, statistic in enumerate(COUNTED):
            for ax in axes[i]:
                assert len(ax.texts) == 2
                for text in ax.texts:
                    box = text.get_window_extent().transformed(ax.transAxes.inverted())
                    assert 0 <= box.y0 < box.y1 <= 1, statistic
                    for line in [line for line in ax.lines if line.get_label() == "real network"]:
                        at = ax.transAxes.inverted().transform(ax.transData.transform((0, line.get_ydata()[0])))[1]
                        assert not box.y0 - 0.01 <= at <= box.y1 + 0.01, (statistic, at, box.y0, box.y1)
    finally:
        plt.close(fig)


def test_replicates_follow_the_start_state(world, tmp_path):
    """The stamp of a replicate file covers the start state and the history's fitness: a file grown from another one counts as missing."""
    forecast, _ = lazy()
    from rq2lib import ladder_runs
    data, results = copy_of(world, tmp_path)
    with pointed(data, results):
        tasks = {t["rung"]: t for t in forecast.request(refits_on(("no_swarm",), ("Mistral",)))[0]}
        source = {rung: tasks[rung]["spec"]["source"] for rung in RUNGS}
        net, start = forecast.start_of("no_swarm", "Mistral")
        digest = forecast.digest_of(start)
        assert all(digest in source[rung]["start"] for rung in RUNGS)
        assert all(hashlib.md5(tasks[r]["eta_history"].tobytes()).hexdigest() in source[r]["history fitness"] for r in ("M2", "M3"))
        assert all(tasks[r]["eta_history"] is None and "history fitness" not in source[r] for r in ("M0", "M1", "joint"))
        other = dict(start, degree=start["degree"] + 1)
        assert forecast.digest_of(other) != digest
        stale = dict(tasks["M2"], spec=dict(tasks["M2"]["spec"], source=dict(source["M2"], start="start state x")))
        assert ladder_runs.stamp_for(stale, SEEDS[0]) != ladder_runs.stamp_for(tasks["M2"], SEEDS[0])
        with pytest.raises(RuntimeError, match="start state"):
            forecast.grown_net(stale, SEEDS[0])
