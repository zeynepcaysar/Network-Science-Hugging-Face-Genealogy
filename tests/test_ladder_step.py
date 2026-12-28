"""Tests of the choice of the simulator step for the ladder (MODEL-03; D-07, D-08), plan 08-06.

rq2_growth/ladder_step.py grows every rung at a series of steps (load.SIM_STEP divided by 1, 2, 4, ...), reads the replicate files, and picks, for
the rungs with aging and for those without, the coarsest step whose statistics stay within a quarter of the 2.5 to 97.5% band of the next finer
step and of the finest one. It never reads the real network and prints shifts and ratios of simulated statistics only. rq2lib/ladder_runs.py
gains chosen_step, check_step (a run refuses a step that is not the committed one of its class), pilot (timing without a statistic) and the
rule stamp in the replicates of networks with aging.

The choice rule is tested on hand tables (no network is grown), the statistics on synthetic replicates, the stage on the fixture of
tests/hubs_fixture.py with the parameter files of tests/test_ladder_params.py. Nothing here reads a value of the real network.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_step.py -m "not data and not slow"
"""
import ast
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import hubs_fixture
import test_ladder_params

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "ladder_step.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
AGED = ("M3", "joint")
FREE = ("M0", "M1", "M1p", "M2", "gamma")
CLASS_RUNGS = {"aged": AGED, "aging_free": FREE}
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
UNCOUNTED = ("top20_overlap_median", "young_share", "kmax_over_n")
COLUMNS = ["version", "class", "rung", "statistic", "counted", "divisor", "against", "shift", "band", "ratio", "tolerance", "passes"]
SEEDS = tuple(range(1401, 1431))


# ---------------------------------------------------------------- fixture
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The four-family fixture data with every parameter file of the ladder (params, fitness, aging, family curves)."""
    base = tmp_path_factory.mktemp("ladder_step")
    data, results, expected = hubs_fixture.build(base)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(results))
        test_ladder_params.write_results(results)
    return base, data, results, expected


@pytest.fixture
def env(built, monkeypatch, tmp_path):
    """The loader at a private copy of the fixture (so no test sees another's replicate files or numbers file), in this process and its workers."""
    import load
    base, data, results, expected = built
    mine_data, mine_results = tmp_path / "data", tmp_path / "results"
    shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(results, mine_results)
    monkeypatch.setattr(load, "DATA", mine_data)
    monkeypatch.setenv("HFG_DATA", str(mine_data))
    monkeypatch.setenv("HFG_RESULTS", str(mine_results))
    return mine_data, mine_results


def write_numbers(aged=None, free=None):
    """results/rq2/numbers_ladder_step.csv with the chosen divisors of the two classes (HFG_RESULTS must point at a results folder)."""
    import load
    from rq2lib.numbers import numbers_frame
    rows = []
    for cls, divisor in (("aged", aged), ("aging_free", free)):
        if divisor is not None:
            rows += [("ladder_step", "", "", "", f"chosen_divisor_{cls}", divisor), ("ladder_step", "", "", "", f"chosen_step_{cls}", load.SIM_STEP / divisor)]
    load.save_table(numbers_frame(rows), "numbers_ladder_step", "rq2", float_format="%.8g")


def serial_run(tasks, max_workers, replicate=None):
    """ladder_runs.run without processes (so a patch of this process holds): grows the missing networks in order and prints the counts only."""
    from rq2lib import ladder_runs
    todo = [(task, ladder_runs.missing_seeds(task)) for task in tasks]
    total = sum(len(seeds) for _, seeds in todo)
    print(f"note: {total} networks to grow ({sum(len(t['seeds']) for t in tasks) - total} complete)", flush=True)
    for task, seeds in todo:
        if seeds:
            ladder_runs._work(task, tuple(seeds), replicate)
    return {"grown": total, "complete": 0}


# ---------------------------------------------------------------- hand tables for the choice rule
def hand_table(divisors=None, bad=None, checks=True):
    """A convergence table without any network: ratio 0.1 (passes) everywhere except where bad(version, cls, rung, statistic, divisor, against) is true.

    no_swarm holds, for every class, the shift of each step to the next finer one and to the finest one; the other two versions hold the shift to the
    next finer one only (the check), and nothing at all when checks is False.
    """
    divisors = divisors or {"aged": (1, 2, 4, 8), "aging_free": (1, 2, 4)}
    bad = bad or (lambda *args: False)
    rows = []
    for cls, ds in divisors.items():
        for version in VERSIONS:
            if version != "no_swarm" and not checks:
                continue
            pairs = []
            for i, d in enumerate(ds[:-1]):
                pairs.append((d, ds[i + 1]))
                if version == "no_swarm" and ds[i + 1] != ds[-1]:
                    pairs.append((d, ds[-1]))
            for d, against in pairs:
                for rung in CLASS_RUNGS[cls]:
                    for statistic in COUNTED + UNCOUNTED:
                        failed = bool(bad(version, cls, rung, statistic, d, against))
                        ratio = 0.4 if failed else 0.1
                        rows.append({"version": version, "class": cls, "rung": rung, "statistic": statistic, "counted": statistic in COUNTED,
                                     "divisor": d, "against": against, "shift": ratio, "band": 1.0, "ratio": ratio, "tolerance": 0.25, "passes": not failed})
    return pd.DataFrame(rows, columns=COLUMNS)


CASES = [
    ("all pass", None, 1, "no_swarm, full, quant_collapsed"),
    ("one counted statistic of one rung fails at 1 and 2",
     lambda v, c, r, s, d, a: c == "aged" and r == "M3" and s == "degree_shape" and d in (1, 2), 4, "no_swarm, full, quant_collapsed"),
    ("shift to the finest step fails although the next step passes",
     lambda v, c, r, s, d, a: c == "aged" and d == 1 and a == 8, 2, "no_swarm, full, quant_collapsed"),
    ("nothing passes", lambda v, c, r, s, d, a: c == "aged" and v == "no_swarm" and d in (1, 2, 4), 8, "not checked: the finest step that was run"),
    ("an uncounted statistic fails everywhere", lambda v, c, r, s, d, a: s in UNCOUNTED, 1, "no_swarm, full, quant_collapsed"),
    ("passes on no_swarm, fails against the next finer step on full",
     lambda v, c, r, s, d, a: c == "aged" and v == "full" and d == 1, 2, "no_swarm, full, quant_collapsed"),
    ("passes on no_swarm, fails against the next finer step on quant_collapsed",
     lambda v, c, r, s, d, a: c == "aged" and v == "quant_collapsed" and r == "joint" and s == "depth" and d == 1, 2, "no_swarm, full, quant_collapsed"),
    ("fails the check at every candidate",
     lambda v, c, r, s, d, a: c == "aged" and v != "no_swarm" and d in (1, 2, 4), 8, "not checked: the finest step that was run"),
    ("coarse steps fail on no_swarm and a middle one fails the check",
     lambda v, c, r, s, d, a: c == "aged" and ((v == "no_swarm" and d == 1) or (v == "full" and d == 2)), 4, "no_swarm, full, quant_collapsed"),
]


@pytest.mark.parametrize("name,bad,want,checked", CASES, ids=[c[0] for c in CASES])
def test_choose(name, bad, want, checked):
    """The coarsest step whose shifts to the next finer and the finest step pass (and the next finer one on the other versions) is chosen."""
    import ladder_step
    table = hand_table(bad=bad)
    got = ladder_step.choose(table)
    assert got == {"aged": want, "aging_free": 1}, name
    decided = ladder_step.decide(table)
    assert decided["aged"]["divisor"] == want and decided["aged"]["checked_on"] == checked
    assert decided["aging_free"] == {"divisor": 1, "checked_on": "no_swarm, full, quant_collapsed"}


def test_classes_are_chosen_apart():
    """A failure of a rung with aging does not move the step of the rungs without it, and the other way round."""
    import ladder_step
    only_free = hand_table(bad=lambda v, c, r, s, d, a: c == "aging_free" and v == "no_swarm" and d in (1, 2))
    assert ladder_step.choose(only_free) == {"aged": 1, "aging_free": 4}
    only_aged = hand_table(bad=lambda v, c, r, s, d, a: c == "aged" and v == "no_swarm" and d == 1)
    assert ladder_step.choose(only_aged) == {"aged": 2, "aging_free": 1}


def test_a_ratio_of_exactly_a_quarter_fails():
    """The rule is strict (D-06): a ratio equal to the tolerance fails, and a ratio that is not a number fails too."""
    import ladder_step
    for value in (0.25, float("nan"), float("inf")):
        table = hand_table()
        hit = (table["class"] == "aged") & (table["divisor"] == 1) & (table["rung"] == "M3") & (table["statistic"] == "leaf_share") & (table["version"] == "no_swarm")
        table.loc[hit, "ratio"] = value
        assert ladder_step.choose(table)["aged"] == 2, value
    table = hand_table()
    hit = (table["class"] == "aged") & (table["divisor"] == 1) & (table["statistic"] == "leaf_share") & (table["version"] == "no_swarm")
    table.loc[hit, "ratio"] = 0.2499999
    assert ladder_step.choose(table)["aged"] == 1


def test_candidates_end_with_the_finest_step():
    """candidates() lists the steps that pass on no_swarm, coarsest first, and the finest one last whether or not it was compared with anything."""
    import ladder_step
    assert ladder_step.candidates(hand_table(), "aged") == [1, 2, 4, 8]
    table = hand_table(bad=lambda v, c, r, s, d, a: c == "aged" and d in (1, 4))
    assert ladder_step.candidates(table, "aged") == [2, 8]
    assert ladder_step.candidates(hand_table(bad=lambda v, c, r, s, d, a: c == "aged" and v == "no_swarm"), "aged") == [8]
    assert ladder_step.candidates(hand_table(), "aging_free") == [1, 2, 4]


def test_choose_needs_the_check_rows():
    """Without rows on full and quant_collapsed for the candidate, choose() refuses and resolve() names the step that is to be grown."""
    import ladder_step
    table = hand_table(checks=False)
    with pytest.raises(ValueError, match="full"):
        ladder_step.choose(table)
    assert ladder_step.resolve(table, "aged") == ("check", 1, 2)
    assert ladder_step.resolve(table, "aging_free") == ("check", 1, 2)
    partial = hand_table(checks=False, bad=lambda v, c, r, s, d, a: c == "aged" and d == 1)
    assert ladder_step.resolve(partial, "aged") == ("check", 2, 4)
    # a table with the check rows of the first candidate only: it passes there, so nothing more is asked for
    full = hand_table()
    assert ladder_step.resolve(full, "aged")[0] == "chosen"
    only_finest = hand_table(checks=False, bad=lambda v, c, r, s, d, a: c == "aged" and d in (1, 2, 4))
    assert ladder_step.resolve(only_finest, "aged") == ("chosen", 8, "not checked: the finest step that was run")


def test_choose_refuses_a_table_that_is_not_complete():
    """A missing rung or counted statistic on no_swarm is an error, never a pass."""
    import ladder_step
    table = hand_table()
    thin = table[~((table["rung"] == "joint") & (table["statistic"] == "depth") & (table["divisor"] == 1) & (table["version"] == "no_swarm"))]
    with pytest.raises(ValueError, match="joint"):
        ladder_step.choose(thin)


# ---------------------------------------------------------------- the statistics of a step
def replicate(rng, n_nodes=1000, young=(40, 100), depth=3.0, hist=None):
    """The arrays of one network as ladder_runs.measure writes them, from a seeded generator (only the names that the stage reads)."""
    if hist is None:
        k = np.arange(0, 12)
        n = np.maximum((n_nodes * 0.5 ** (k + 1)).astype(np.int64) + rng.integers(0, 3, len(k)), 1)
        hist = (k.astype(np.int64), n.astype(np.int64))
    overlap = np.clip(0.4 + 0.05 * rng.standard_normal(34), 0, 1)
    overlap[:2] = np.nan
    return {"hist_k": hist[0], "hist_n": hist[1], "leaf_share": np.array(0.5 + 0.01 * rng.standard_normal()),
            "top10_share": np.array(0.2 + 0.01 * rng.standard_normal()), "overlap_new": overlap, "overlap_total": overlap.copy(),
            "young": np.array(young[0]), "young_hits": np.array(young[1]), "mean_depth": np.array(depth + 0.01 * rng.standard_normal()),
            "kmax_over_n": np.array(0.01 + 0.001 * rng.standard_normal())}


def synthetic(seed, n=12, shift=0.0, depth=3.0):
    """(pooled replicates, {family: replicates}) of n networks."""
    rng = np.random.default_rng(seed)
    pooled = [replicate(rng, depth=depth) for _ in range(n)]
    for rep in pooled:
        rep["leaf_share"] = rep["leaf_share"] + shift
    families = {f: [replicate(rng, depth=depth + 0.1 * i) for _ in range(n)] for i, f in enumerate(FAMILIES)}
    return pooled, families


def test_ensemble_definitions():
    """The five counted statistics and the three shown ones, from the replicate arrays: overlap and depth as the Design says."""
    import ladder_step
    pooled, families = synthetic(1, n=6)
    got = ladder_step.ensemble(pooled, families)
    assert set(got) == (set(COUNTED) - {"degree_shape"}) | set(UNCOUNTED) | {"curves"}   # degree shape comes from the curves
    assert np.allclose(got["leaf_share"], [float(p["leaf_share"]) for p in pooled])
    want_overlap = [np.nanmean(p["overlap_new"]) for p in pooled]
    assert np.allclose(got["top20_overlap"], want_overlap)
    assert np.allclose(got["top20_overlap_median"], [np.nanmedian(p["overlap_new"]) for p in pooled])
    want_depth = [np.mean([float(families[f][i]["mean_depth"]) for f in FAMILIES]) for i in range(6)]
    assert np.allclose(got["depth"], want_depth)
    assert np.allclose(got["young_share"], [0.4] * 6) and np.allclose(got["kmax_over_n"], [float(p["kmax_over_n"]) for p in pooled])
    assert got["curves"].shape[0] == 6
    assert np.allclose(got["curves"][:, 0], 1.0)  # P(K >= 1 | K >= 1)


def test_ensemble_without_a_young_hit_or_an_overlap_has_no_value():
    """No hit in the last year gives NaN for the young share, and a network without a monthly list gives NaN for the overlap, never 0."""
    import ladder_step
    pooled, families = synthetic(2, n=3)
    pooled[0]["young"], pooled[0]["young_hits"] = np.array(0), np.array(0)
    pooled[1]["overlap_new"] = np.full(34, np.nan)
    got = ladder_step.ensemble(pooled, families)
    assert np.isnan(got["young_share"][0]) and not np.isnan(got["young_share"][1])
    assert np.isnan(got["top20_overlap"][1]) and np.isnan(got["top20_overlap_median"][1]) and not np.isnan(got["top20_overlap"][0])


def test_compare_gives_one_row_per_statistic():
    """compare() returns the eight statistics in a fixed order, five counted; an ensemble against itself shifts by 0 and passes."""
    import ladder_step
    from rq2lib import sim_stats
    ens = ladder_step.ensemble(*synthetic(3))
    rows = ladder_step.compare(ens, ens)
    assert [r["statistic"] for r in rows] == list(COUNTED + UNCOUNTED)
    assert [r["counted"] for r in rows] == [True] * 5 + [False] * 3
    assert all(r["shift"] == 0.0 and r["ratio"] == 0.0 and r["passes"] for r in rows if r["statistic"] != "degree_shape")
    shape = rows[0]   # the one exception: a network of the coarse ensemble is measured against the median of all, one of the finer against the others
    assert shape["statistic"] == "degree_shape" and shape["ratio"] < sim_stats.TOLERANCE and shape["passes"]
    assert all(r["band"] > 0 for r in rows if r["statistic"] not in ("young_share",))
    moved = ladder_step.ensemble(*synthetic(3, shift=1.0))
    leaf = next(r for r in ladder_step.compare(moved, ens) if r["statistic"] == "leaf_share")
    assert leaf["shift"] == pytest.approx(1.0, abs=0.01) and not leaf["passes"] and leaf["ratio"] > sim_stats.TOLERANCE


def test_degree_shape_is_the_distance_to_the_median_curve_of_the_finer_ensemble():
    """Each network of the finer ensemble against the median of the others, each of the coarser one against the median of the finer ones."""
    import ladder_step
    from rq2lib import validation
    common = np.array([1.0, 0.5, 0.25, 0.1])
    fine = np.array([common] * 5)
    coarse_d, fine_d = ladder_step.shape_distances(fine, fine)
    assert np.allclose(coarse_d, 0.0) and np.allclose(fine_d, 0.0) and len(coarse_d) == len(fine_d) == 5
    heavier = np.array([[1.0, 0.7, 0.5, 0.3, 0.2]] * 4)
    coarse_d, fine_d = ladder_step.shape_distances(heavier, fine)
    assert len(coarse_d) == 4 and np.allclose(coarse_d, 0.25) and np.allclose(fine_d, 0.0)   # the shorter curve is padded with 0; the largest gap is 0.5 - 0.25
    # leave-one-out: one odd fine network is measured against the median of the other four, not against a median that holds itself
    odd = np.array([common] * 4 + [[1.0, 0.9, 0.8, 0.7]])
    coarse_d, fine_d = ladder_step.shape_distances(fine, odd)
    assert np.allclose(fine_d[:4], 0.0) and fine_d[4] == pytest.approx(0.6)   # |0.7 - 0.1| against the median of the other four
    assert np.allclose(coarse_d, 0.0)                                          # the median of all five is still the common curve
    # the curves come from the histograms of the replicates (validation.tail_curve), padded with 0
    pooled, families = synthetic(4, n=3)
    ens = ladder_step.ensemble(pooled, families)
    assert np.allclose(ens["curves"][0], validation.tail_curve((pooled[0]["hist_k"], pooled[0]["hist_n"]), ens["curves"].shape[1]))


def test_class_of():
    """M3 and the joint fit are grown with an age curve, the other five rungs are not."""
    import ladder_step
    assert [ladder_step.class_of(r) for r in AGED] == ["aged"] * 2 and [ladder_step.class_of(r) for r in FREE] == ["aging_free"] * 5
    with pytest.raises(ValueError, match="M9"):
        ladder_step.class_of("M9")
    assert ladder_step.AGED_DIVISORS == (1, 2, 4, 8, 16, 32) and ladder_step.FREE_DIVISORS == (1, 2, 4)


# ---------------------------------------------------------------- tasks, steps and files
def test_steps_share_random_numbers(env):
    """The labels of a rung and a seed are the same at every divisor; the file names, stamps and steps differ (Design, plan 08-01)."""
    import ladder_step
    import load
    from rq2lib import ladder_runs
    tasks = ladder_step.step_tasks("no_swarm", ("M3",), (1, 2, 8), SEEDS[:3], groups=("pooled",))
    assert len(tasks) == 3
    for seed in SEEDS[:3]:
        labels = {ladder_runs.labels_of(t, seed) for t in tasks}
        assert labels == {("ladder", "step", "no_swarm", "pooled", "M3", seed)}
    assert [t["rung"] for t in tasks] == ["M3-d1", "M3-d2", "M3-d8"] and {t["spec"]["rung"] for t in tasks} == {"M3"}
    assert [t["step"] for t in tasks] == [load.SIM_STEP, load.SIM_STEP / 2, load.SIM_STEP / 8] and {t["block"] for t in tasks} == {"step"}
    names = {ladder_runs.path_for(t, SEEDS[0]).name for t in tasks}
    assert names == {f"rep_step_no_swarm_pooled_M3-d{d}_{SEEDS[0]}.npz" for d in (1, 2, 8)}
    assert len({ladder_runs.stamp_for(t, SEEDS[0]) for t in tasks}) == 3


def test_only_needed_steps_are_grown(env):
    """After the no_swarm rows, the request for the two other versions holds the candidate and its next finer step, and nothing else."""
    import ladder_step
    import load
    table = hand_table(checks=False)
    for cls, rungs in CLASS_RUNGS.items():
        status, divisor, finer = ladder_step.resolve(table, cls)
        assert status == "check"
        tasks = ladder_step.check_tasks(cls, divisor, finer, SEEDS)
        assert {t["version"] for t in tasks} == {"full", "quant_collapsed"}
        assert {t["rung"] for t in tasks} == {f"{r}-d{d}" for r in rungs for d in (divisor, finer)}
        assert {t["group"] for t in tasks} == set(GROUPS) and {t["block"] for t in tasks} == {"step"}
        assert {t["step"] for t in tasks} == {load.SIM_STEP / divisor, load.SIM_STEP / finer} and all(t["seeds"] == SEEDS for t in tasks)
        assert len(tasks) == 2 * len(rungs) * 5 * 2


def test_first_pass_grows_the_whole_ladder_on_no_swarm_only(env):
    """The first request holds every rung, group and divisor of both classes on no_swarm at the steps asked for, and no other version."""
    import ladder_step
    tasks = ladder_step.first_tasks(SEEDS, {"aged": (1, 2, 4, 8, 16, 32), "aging_free": (1, 2, 4)})
    assert {t["version"] for t in tasks} == {"no_swarm"} and {t["group"] for t in tasks} == set(GROUPS)
    assert len(tasks) == 5 * (2 * 6 + 5 * 3)
    assert {t["rung"] for t in tasks if t["spec"]["rung"] in AGED} == {f"{r}-d{d}" for r in AGED for d in (1, 2, 4, 8, 16, 32)}
    assert {t["rung"] for t in tasks if t["spec"]["rung"] in FREE} == {f"{r}-d{d}" for r in FREE for d in (1, 2, 4)}


def test_run_refuses_another_step(env, monkeypatch):
    """Outside block "step" a task whose step is not the committed one of its class raises before a network is grown, with and without aging."""
    import load
    from rq2lib import ladder, ladder_runs
    write_numbers(aged=2, free=1)

    def boom(*args, **kwargs):
        raise AssertionError("a network was grown")

    monkeypatch.setattr(ladder, "grow", boom)
    monkeypatch.setattr(ladder_runs, "ProcessPoolExecutor", boom)
    wrong_free = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M2", SEEDS[:1], step=load.SIM_STEP / 2)
    wrong_aged = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M3", SEEDS[:1], step=load.SIM_STEP)
    wrong_joint = ladder_runs.make_task("ladder", "no_swarm", "pooled", "joint", SEEDS[:1], step=load.SIM_STEP / 4)
    for task in (wrong_free, wrong_aged, wrong_joint):
        with pytest.raises(ValueError, match="ladder_step"):
            ladder_runs.run([task], 1)
    right_aged = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M3", SEEDS[:1], step=load.SIM_STEP / 2)
    right_free = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1p", SEEDS[:1], step=load.SIM_STEP)
    other_block = ladder_runs.make_task("step", "no_swarm", "pooled", "M3-d16", SEEDS[:1], spec=ladder.settings("no_swarm", "pooled", "M3"),
                                        step=load.SIM_STEP / 16)
    for task in (right_aged, right_free, other_block):
        assert ladder_runs.check_step(task) is None
    with pytest.raises(ValueError, match="ladder_step"):
        ladder_runs.check_step(wrong_free)


def test_chosen_step(env, capsys, monkeypatch):
    """chosen_step reads the numbers file per class; without the file it raises for M3 and the joint fit and gives the default step for the others."""
    import load
    from rq2lib import ladder_runs
    monkeypatch.setattr(ladder_runs, "_noted", set())  # the note is printed once per process: an earlier test must not have used it up
    for rung in AGED:
        with pytest.raises(FileNotFoundError, match="ladder_step.py"):
            ladder_runs.chosen_step(rung)
    for rung in FREE:
        assert ladder_runs.chosen_step(rung) == load.SIM_STEP
    assert "ladder_step" in capsys.readouterr().out    # the note that the default is used
    write_numbers(aged=8, free=2)
    assert [ladder_runs.chosen_step(r) for r in AGED] == [load.SIM_STEP / 8] * 2
    assert [ladder_runs.chosen_step(r) for r in FREE] == [load.SIM_STEP / 2] * 5
    with pytest.raises(ValueError, match="M9"):
        ladder_runs.chosen_step("M9")


def test_aged_replicates_carry_the_rule_stamp(env):
    """A replicate with aging stores rule_stamp(), the md5 of the closed rule; one without aging stores none."""
    from rq2lib import ladder_runs, validation_rule
    for rung, has in (("M3", True), ("M2", False)):
        task = ladder_runs.make_task("ladder", "no_swarm", "pooled", rung, (1001,))
        ladder_runs._work(task, (1001,), None)
        got = ladder_runs.read(ladder_runs.path_for(task, 1001), ladder_runs.stamp_for(task, 1001))
        assert got is not None and ("rule_stamp" in got) is has
        if has:
            assert str(got["rule_stamp"]) == validation_rule.rule_stamp()


def test_the_rule_is_still_closed():
    """Plan 08-06 never touches the rule: its stamp is the one of plan 08-05."""
    from rq2lib import validation_rule
    assert validation_rule.rule_stamp() == "e5bf8b025724d101df98add20c3e38f0"


# ---------------------------------------------------------------- no real value, no statistic in the log
def names_in(path):
    """(names of imported modules, every attribute and variable name used) in a source file."""
    imported, used = set(), set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            imported.update((node.module or "").split("."))
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Name):
            used.add(node.id)
    return imported, used


def test_stage_has_no_way_to_read_a_real_value():
    """ladder_step.py imports no module of the scores or the real network and uses no function that scores, votes or loads the real network."""
    imported, used = names_in(STAGE)
    assert not imported & {"ladder_table", "heldout", "hubs", "first_movers", "fitness_real", "turnover", "holdout"}, sorted(imported)
    assert not used & {"load_net", "load_tables", "real_values", "score", "score_shape", "closeness", "vote", "verdict", "second_reading", "diagnostic",
                       "statistics", "supplement_sec"}, sorted(used)
    assert "require_decision" in used and "rule_stamp" in used


def run_in_process(args, monkeypatch, refuse_data=True):
    """ladder_step.main(args) in this process: networks grown serially, measure refusing a network that is the real one (meta source "data")."""
    import ladder_step
    from rq2lib import ladder_runs
    original = ladder_runs.measure

    def measure(net, *rest, **named):
        if net.meta.get("source") == "data":
            raise AssertionError("the stage measured the real network")
        return original(net, *rest, **named)

    monkeypatch.setattr(ladder_runs, "run", serial_run)
    if refuse_data:
        monkeypatch.setattr(ladder_runs, "measure", measure)
    return ladder_step.main(args)


def test_no_real_value(env, monkeypatch):
    """The stage runs with a measure that refuses the real network; its table has the columns of the Design and the numbers file names no real value."""
    import load
    from rq2lib import validation_rule
    data, results = env
    assert run_in_process(["--seeds", "3", "--divisors", "1", "2", "--provisional"], monkeypatch) == 0
    table = pd.read_csv(results / "rq2" / "ladder_step.csv", dtype=str, keep_default_na=False)
    numbers = pd.read_csv(results / "rq2" / "numbers_ladder_step.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == COLUMNS
    assert not any(("real" in n or "median" in n) for n in numbers["name"]), sorted(numbers["name"])
    names = set(numbers["name"])
    assert {"chosen_step_aged", "chosen_step_aging_free", "chosen_divisor_aged", "chosen_divisor_aging_free", "checked_on_aged", "checked_on_aging_free",
            "n_seeds", "rule_stamp", "provisional"} <= names
    value = dict(zip(numbers["name"], numbers["value"]))
    assert value["rule_stamp"] == validation_rule.rule_stamp() and value["n_seeds"] == "3" and value["provisional"] == "True"
    for cls in ("aged", "aging_free"):
        assert float(value[f"chosen_step_{cls}"]) == pytest.approx(load.SIM_STEP / int(value[f"chosen_divisor_{cls}"]), rel=1e-7)
    assert set(table["class"]) == {"aged", "aging_free"} and set(table["version"]) <= set(VERSIONS) and "no_swarm" in set(table["version"])
    assert set(table["statistic"]) == set(COUNTED + UNCOUNTED) and set(table["against"]) == {"2"} and set(table["divisor"]) == {"1"}
    assert set(table[table["version"] == "no_swarm"]["rung"]) == set(AGED + FREE) and (table["tolerance"].astype(float) == 0.25).all()


def test_log_has_no_statistic(env, monkeypatch, capsys):
    """Stdout holds shifts, ratios, seconds and counts; the medians of the replicates, computed here, do not appear in it."""
    import load
    from rq2lib import ladder_runs
    data, results = env
    assert run_in_process(["--seeds", "3", "--divisors", "1", "2", "--provisional"], monkeypatch) == 0
    out = capsys.readouterr().out
    assert "ratio" in out or "shift" in out
    texts = set()
    for path in sorted((ladder_runs.cache_root()).glob("rep_step_*.npz")):
        with np.load(path, allow_pickle=False) as found:
            for name in ("leaf_share", "top10_share", "mean_depth", "kmax_over_n", "alpha5"):
                value = float(found[name])
                if np.isfinite(value):
                    texts.add(f"{value:.6g}")
            nonzero = found["overlap_new"][np.isfinite(found["overlap_new"])]
            if len(nonzero):
                texts.add(f"{float(np.median(nonzero)):.6g}")
    texts = {t for t in texts if len(t) >= 6}
    assert texts, "the test must have something to look for"
    assert not [t for t in texts if t in out], [t for t in texts if t in out][:5]
    assert "median" not in out.lower()


def test_missing_replicate_stops_the_stage_before_a_file_is_written(env, monkeypatch, capsys):
    """When a replicate file is missing after the run, the stage exits 1 and none of its three outputs is written."""
    import ladder_step
    from rq2lib import ladder_runs
    data, results = env
    monkeypatch.setattr(ladder_runs, "run", lambda tasks, max_workers, replicate=None: {"grown": 0, "complete": 0})
    assert ladder_step.main(["--seeds", "3", "--divisors", "1", "2", "--provisional"]) == 1
    assert "missing" in capsys.readouterr().err
    assert not any((results / "rq2" / name).exists() for name in ("ladder_step.csv", "numbers_ladder_step.csv", "ladder_step.md"))


def test_refuses_without_decision(env, monkeypatch, capsys):
    """With SHAPE_DECISION emptied the stage exits 1 and names D-07 before it grows a network."""
    import ladder_step
    from rq2lib import ladder_runs, validation_rule

    def boom(*args, **kwargs):
        raise AssertionError("a network was grown")

    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    monkeypatch.setattr(ladder_runs, "run", boom)
    assert ladder_step.main(["--seeds", "3", "--divisors", "1", "2", "--provisional"]) == 1
    assert "D-07" in capsys.readouterr().err


def test_partial_run_needs_provisional(env, monkeypatch, capsys):
    """Fewer than 30 seeds or other divisors than the defaults, without --provisional, exit 2 and grow nothing; so does a bad argument."""
    import ladder_step
    from rq2lib import ladder_runs
    monkeypatch.setattr(ladder_runs, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("grown")))
    assert ladder_step.main(["--seeds", "3"]) == 2 and "--provisional" in capsys.readouterr().err
    assert ladder_step.main(["--divisors", "1", "2"]) == 2
    with pytest.raises(SystemExit) as stop:
        ladder_step.main(["--seeds", "0", "--provisional"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit) as stop:
        ladder_step.main(["--divisors", "1", "--provisional"])      # one step has nothing to compare with
    assert stop.value.code == 2


# ---------------------------------------------------------------- the pilot
def test_pilot_measures_nothing(env, monkeypatch, capsys):
    """pilot() grows one network per task on the pilot seeds, never calls measure, writes no file, and prints seconds, MB and projected hours."""
    import ladder_step
    from rq2lib import ladder, ladder_runs
    data, results = env

    def boom(*args, **kwargs):
        raise AssertionError("pilot measured a network")

    monkeypatch.setattr(ladder_runs, "measure", boom)
    tasks = ladder_step.step_tasks("no_swarm", ("M3", "M2"), (1, 2), SEEDS, groups=("pooled",))
    got = ladder_runs.pilot(tasks, 1)
    out = capsys.readouterr().out
    assert len(got["kinds"]) == 4 and all(k["seconds"] > 0 for k in got["kinds"])
    assert got["cpu_hours"] > 0 and got["wall_hours"] > 0 and re.search(r"\d+(\.\d+)? s", out) and "MB" in out and "hours" in out
    assert not list(ladder_runs.cache_root().glob("*")) if ladder_runs.cache_root().exists() else True
    assert all(t["seeds"] == SEEDS for t in tasks) and ladder.PILOT_SEEDS[0] not in SEEDS
    source = (ROOT / "rq2_growth" / "rq2lib" / "ladder_runs.py").read_text(encoding="utf-8")
    pilot_source = ast.get_source_segment(source, next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "pilot"))
    assert "measure(" not in pilot_source and "write(" not in pilot_source


# ---------------------------------------------------------------- the stage on the fixture
@pytest.fixture(scope="module")
def staged(built, tmp_path_factory):
    """The stage run twice in subprocesses on private copies of the fixture, with 1 and with 2 workers."""
    base, data, results, expected = built
    out = {}
    for workers in (1, 2):
        mine = tmp_path_factory.mktemp(f"stage_w{workers}")
        mine_data, mine_results, elsewhere = mine / "data", mine / "results", mine / "elsewhere"
        shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
        shutil.copytree(results, mine_results)
        elsewhere.mkdir()
        done = fitness_fixture.run(STAGE, "--seeds", 3, "--divisors", 1, 2, "--provisional", "--max-workers", workers,
                                   data=mine_data, results=mine_results, cwd=elsewhere)
        out[workers] = (done, mine_data, mine_results, elsewhere)
    return out


def test_stage_fixture(staged):
    """3 seeds, divisors 1 and 2, the three versions of the fixture, --provisional: exit 0, the three outputs, the same bytes for 1 and 2 workers."""
    one, two = staged[1], staged[2]
    assert one[0].returncode == 0, one[0].stdout + one[0].stderr
    assert two[0].returncode == 0, two[0].stdout + two[0].stderr
    for name in ("ladder_step.csv", "numbers_ladder_step.csv", "ladder_step.md"):
        assert (one[2] / "rq2" / name).read_bytes() == (two[2] / "rq2" / name).read_bytes(), name
    table = pd.read_csv(one[2] / "rq2" / "ladder_step.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == COLUMNS
    swarm = table[table["version"] == "no_swarm"]
    assert len(swarm) == 7 * 8 and set(swarm["divisor"]) == {"1"} and set(swarm["against"]) == {"2"}
    rank = list(table["version"].map({v: i for i, v in enumerate(VERSIONS)}))
    assert rank == sorted(rank)     # rows come in the order of load.VERSIONS
    assert "provisional" in one[0].stdout.lower()


def test_stage_note_names_the_matched_bases_and_the_caveats(staged):
    """The note states the 30 seeds, the four matched base models and why there are no rows for them, the finest-step caveat, and no real value."""
    text = (staged[1][2] / "rq2" / "ladder_step.md").read_text(encoding="utf-8")
    for base in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert base in text
    assert "never reads the real network" in text and "base subtrees" in text
    assert "30 seeds" in text and "no finer" in text and "provisional" in text.lower()
    assert re.search(r"largest ratio", text, re.IGNORECASE)


def test_partial_stage_without_flag_exits_2(staged, built, tmp_path):
    """The same partial run without --provisional exits 2 and writes nothing."""
    base, data, results, expected = built
    mine_data, mine_results, elsewhere = tmp_path / "data", tmp_path / "results", tmp_path / "elsewhere"
    shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(results, mine_results)
    elsewhere.mkdir()
    done = fitness_fixture.run(STAGE, "--seeds", 3, "--divisors", 1, 2, data=mine_data, results=mine_results, cwd=elsewhere)
    assert done.returncode == 2 and "--provisional" in done.stderr
    assert not (mine_results / "rq2" / "ladder_step.csv").exists() and not (mine_data / ".cache" / "ladder").exists()


def test_pilot_stage(built, tmp_path):
    """--pilot grows one network per kind, prints seconds, MB and projected hours, and writes no table and no replicate file."""
    base, data, results, expected = built
    mine_data, mine_results, elsewhere = tmp_path / "data", tmp_path / "results", tmp_path / "elsewhere"
    shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(results, mine_results)
    elsewhere.mkdir()
    done = fitness_fixture.run(STAGE, "--pilot", "--seeds", 3, "--divisors", 1, 2, "--max-workers", 2, data=mine_data, results=mine_results, cwd=elsewhere)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "MB" in done.stdout and "hours" in done.stdout and "CPU-hours" in done.stdout
    assert not (mine_results / "rq2" / "ladder_step.csv").exists() and not (mine_data / ".cache" / "ladder").exists()


def test_stage_resumes_from_the_finished_files(staged, tmp_path):
    """A killed run continues from its replicate files: with some files gone and a stray temp file left, a rerun grows exactly the gone ones, same bytes."""
    done, data, results, elsewhere = staged[1]
    mine_data, mine_results, mine_elsewhere = tmp_path / "data", tmp_path / "results", tmp_path / "elsewhere"
    shutil.copytree(data, mine_data)
    shutil.copytree(results, mine_results)
    mine_elsewhere.mkdir()
    folder = mine_data / ".cache" / "ladder"
    gone = sorted(folder.glob("rep_step_no_swarm_*.npz"))[::13]
    assert len(gone) >= 5
    for path in gone:
        path.unlink()
    (folder / "rep_step_no_swarm_pooled_M3-d2_1401.npz.4242.tmp").write_bytes(b"half a file")   # what a kill leaves behind
    before = {name: (mine_results / "rq2" / name).read_bytes() for name in ("ladder_step.csv", "numbers_ladder_step.csv", "ladder_step.md")}
    again = fitness_fixture.run(STAGE, "--seeds", 3, "--divisors", 1, 2, "--provisional", data=mine_data, results=mine_results, cwd=mine_elsewhere)
    assert again.returncode == 0, again.stdout + again.stderr
    first = re.search(r"note: (\d+) networks to grow \((\d+) complete\)", again.stdout)
    assert first and int(first.group(1)) == len(gone), again.stdout
    assert all(path.is_file() for path in gone)
    assert {name: (mine_results / "rq2" / name).read_bytes() for name in before} == before


# ---------------------------------------------------------------- the note lists what failed, the result line reads plainly
def failing_table():
    """Hand table in which the aging-free class passes on no_swarm and fails one counted statistic on full (2 against 4) and on quant_collapsed (1 against 2)."""
    def bad(version, cls, rung, statistic, divisor, against):
        return cls == "aging_free" and rung == "M0" and statistic == "top20_overlap" and (version, divisor, against) in (("full", 2, 4), ("quant_collapsed", 1, 2))
    return hand_table(bad=bad)


def test_note_lists_the_rows_that_failed():
    """After the sentence that no coarser step passed, the note lists the failed counted rows from the table and the largest ratio of all other rows."""
    import ladder_step
    table = failing_table()
    decided = ladder_step.decide(table)
    assert decided["aging_free"] == {"divisor": 4, "checked_on": "not checked: the finest step that was run"}
    text = ladder_step.render_note(table, decided, 30, False)
    first = "- full M0 top20_overlap: step 1/2 against 1/4, ratio 0.4"
    second = "- quant_collapsed M0 top20_overlap: step 1/1 against 1/2, ratio 0.4"
    assert first in text and second in text and text.index(first) < text.index(second)
    sentence = text.index("no step passed")
    assert sentence < text.index(first) < text.index("Largest counted ratio among all other rows of the class: 0.1")
    assert text.count("step 1/") >= 2 and "M0 top20_overlap" in text
    # the class that passed at the default step has no failed row to list
    aged = text[text.index("rungs with aging (M3 and the joint fit): step 1/1"):]
    assert aged.split("\n")[1].startswith("- rungs without aging")    # nothing is listed under the class that passed at the default step


def test_note_listing_is_a_plain_listing():
    """The listing carries no verdict word and no value other than the ratio; the note stays free of medians."""
    import ladder_step
    table = failing_table()
    text = ladder_step.render_note(table, ladder_step.decide(table), 30, False)
    part = text[text.index("Rows that failed"):text.index("## Largest ratio")]
    assert "median" not in part.lower() and "because" not in part.lower() and "grid" not in part.lower()


def test_result_line_reads_plainly():
    """A step that was not checked is not 'checked on not checked'."""
    import ladder_step
    line = ladder_step.result_line("aging_free", {"divisor": 4, "checked_on": ladder_step.NOT_CHECKED}, False)
    assert "checked on not checked" not in line and line.startswith("result: aging_free: step 1/4 of the default")
    assert line.endswith("not checked: the finest step that was run")
    other = ladder_step.result_line("aged", {"divisor": 1, "checked_on": ladder_step.CHECKED}, True)
    assert "checked on no_swarm, full, quant_collapsed" in other and other.endswith("(provisional)")


def test_note_says_which_overlap_the_check_took():
    """The criterion reads the mean of the monthly overlaps and the scores their median: the note says so and lists the rows of the median that do not pass (WR-02)."""
    import ladder_step
    def bad(version, cls, rung, statistic, divisor, against):
        return cls == "aged" and rung == "M3" and statistic == "top20_overlap_median" and version == "no_swarm" and (divisor, against) in ((1, 2), (2, 4))
    table = hand_table(bad=bad)
    decided = ladder_step.decide(table)
    assert decided["aged"]["divisor"] == 1   # a shown row has no part in the choice
    text = ladder_step.render_note(table, decided, 30, False)
    part = text.split("## The overlap", 1)[1].split("\n## ", 1)[0]
    assert "the mean of the monthly overlaps" in part and "score the median" in part
    for line in ("- no_swarm M3: step 1/1 against 1/2, ratio 0.4", "- no_swarm M3: step 1/2 against 1/4, ratio 0.4"):
        assert line in part
    assert "tolerance 0.25" in part and "the rungs with aging would not have passed at the committed step 1/1" in part and "was not changed" in part
    clean = ladder_step.render_note(hand_table(), ladder_step.decide(hand_table()), 30, False).split("## The overlap", 1)[1].split("\n## ", 1)[0]
    assert "- none" in clean and "would not have passed" not in clean
