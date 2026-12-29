"""Tests that the ladder cannot see what it is validated against (MODEL-01; T-08-09), plan 08-04.

A rung is grown from parameter files and from the arrival schedule of a network, nothing else. Three layers, each with a test that fails when the layer
is removed: (1) the transitive closure of the imports of rq2lib/ladder.py holds none of the modules that measure, score or list the validation targets
(validation, validation_rule, ladder_runs, turnover, sim_stats, heldout, hubs, first_movers) and does hold the modules the rungs are built from; the walk
is written here, independently of the library, and has its own self test; (2) while settings() runs for every version, group and rung, the only files
opened are the six of the seven required rungs and, for the optional rung alone, ladder_params.csv (plan 08-18), which are the seven names of ladder.PARAM_FILES; (3) two networks with the same arrivals and labels and different parents give the same arrays for all
seven rungs. Networks with aging are compared by arrays only: no validation statistic is computed for them (D-07).

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_guard.py -q -rs
"""
import ast
import builtins
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sim_helpers
from test_ladder_params import RUNGS, VERSIONS, GROUPS, env, results  # noqa: F401  (the fixtures that write the parameter files)

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "rq2_growth" / "rq2lib"
FORBIDDEN = ("validation", "validation_rule", "ladder_runs", "turnover", "sim_stats", "heldout", "hubs", "first_movers")
REQUIRED = ("control_nets", "aging_sim", "holdout", "age_group_params")   # holdout is allowed: the refit helpers need it
SIX = ("params_{version}.csv", "fitness_params_{version}.csv", "aging_params_{version}.csv", "aging_fitness.csv", "aging_groups.csv",
       "aging_spread_families.csv")
OPTIONAL = "ladder_params.csv"   # the file of M1 and M2 (a and the spread at beta 1) and of the optional rung M1p_upper


# ---------------------------------------------------------------- layer 1: the import walk
def imported_names(path):
    """Every module-name part and imported name of the import statements of a file (also those inside functions)."""
    names = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
    return names


def closure(start, folder=LIB):
    """The modules of `folder` that `start` reaches through any chain of imports (a name that is also a module counts: over-inclusive on purpose)."""
    modules = {p.stem for p in Path(folder).glob("*.py")}
    seen, todo = set(), [start]
    while todo:
        for name in imported_names(Path(folder) / f"{todo.pop()}.py") & modules:
            if name not in seen:
                seen.add(name)
                todo.append(name)
    return seen


def test_ladder_reaches_no_validation_module():
    """The closure of ladder.py holds control_nets, aging_sim, holdout and age_group_params and none of the forbidden modules."""
    reached = closure("ladder")
    assert set(REQUIRED) <= reached, sorted(set(REQUIRED) - reached)
    assert not reached & set(FORBIDDEN), sorted(reached & set(FORBIDDEN))
    source = (LIB / "ladder.py").read_text(encoding="utf-8")
    assert "import_module" not in source and "__import__" not in source and "exec(" not in source   # no way around the walk
    assert not reached & {"validation", "validation_rule"} and "heldout" not in reached


def test_the_walk_sees_every_form_of_import(tmp_path):
    """The walk itself finds a forbidden module behind two hops, in each form of import, and lazily inside a function (it cannot pass by looking in the wrong place)."""
    forms = ("import turnover", "from rq2lib import turnover", "from rq2lib.turnover import ranking", "from rq2lib import sim_stats as s",
             "import rq2lib.sim_stats", "def f():\n    import hubs")
    for i, line in enumerate(forms):
        folder = tmp_path / f"case{i}"
        folder.mkdir()
        for name in ("top", "middle", "turnover", "sim_stats", "hubs"):
            (folder / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
        (folder / "top.py").write_text("from rq2lib import middle\n", encoding="utf-8")
        (folder / "middle.py").write_text(line + "\n", encoding="utf-8")
        assert closure("top", folder) & set(FORBIDDEN), line
    (tmp_path / "case0" / "middle.py").write_text("import json\n", encoding="utf-8")
    assert not closure("top", tmp_path / "case0") & set(FORBIDDEN)


def test_ladder_module_docstring_states_what_it_may_know():
    """The docstring says what the ladder may know (arrivals, roots, parameter files), what it may not, and the one thing a schedule takes from the links."""
    text = (LIB / "ladder.py").read_text(encoding="utf-8")
    doc = ast.get_docstring(ast.parse(text))
    for phrase in ("arrival", "parameter file", "delayed root", "first child", "may not"):
        assert phrase in doc, phrase


# ---------------------------------------------------------------- layer 2: the files that are opened
class Recorder:
    """A context that records the file name of every open() and pandas.read_csv() inside it."""

    def __init__(self):
        self.names = []
        self.patch = pytest.MonkeyPatch()

    def __enter__(self):
        real_open, real_io_open, real_read_csv = builtins.open, io.open, pd.read_csv

        def note(target):
            if isinstance(target, (str, bytes, os.PathLike)):
                self.names.append(Path(os.fsdecode(target)).name)

        def opened(target, *args, **kwargs):
            note(target)
            return real_open(target, *args, **kwargs)

        def io_opened(target, *args, **kwargs):
            note(target)
            return real_io_open(target, *args, **kwargs)

        def read_csv(target, *args, **kwargs):
            note(target)
            return real_read_csv(target, *args, **kwargs)

        def path_open(path, *args, **kwargs):
            note(path)
            return real_open(path, *args, **kwargs)

        self.patch.setattr(builtins, "open", opened)
        self.patch.setattr(io, "open", io_opened)
        self.patch.setattr(pd, "read_csv", read_csv)
        self.patch.setattr(Path, "open", path_open)
        return self

    def __exit__(self, *exc):
        self.patch.undo()


def allowed_names():
    return {name.format(version=v) for name in SIX + (OPTIONAL,) for v in VERSIONS}


def test_param_files_are_the_six_and_the_optional_one():
    from rq2lib import ladder
    assert tuple(ladder.PARAM_FILES) == SIX + (OPTIONAL,) and tuple(ladder.OPTIONAL_RUNGS) == ("M1p_upper",)


def test_the_recorder_sees_a_stray_open(tmp_path):
    """Self test: a read of any other file, by open, Path.open or read_csv, shows up in the record."""
    other = tmp_path / "nodes.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    with Recorder() as rec:
        pd.read_csv(other)
        with open(other, encoding="utf-8"):
            pass
        with other.open(encoding="utf-8"):
            pass
    assert rec.names.count("nodes.csv") >= 3


def test_ladder_opens_only_parameter_files(env):
    """settings() for all versions, groups and required rungs opens the parameter files only, and every one of the seven is used; fitness_params only for the settings
    that the step check ran with (earlier_settings)."""
    from rq2lib import ladder
    with Recorder() as rec:
        for version in VERSIONS:
            for group in GROUPS:
                for rung in RUNGS:
                    ladder.settings(version, group, rung)
    assert not [name for name in rec.names if name.startswith("fitness_params")]
    with Recorder() as earlier:
        for version in VERSIONS:
            ladder.earlier_settings(version, "pooled", "M2")
    assert set(earlier.names) <= allowed_names()
    seen = set(rec.names) | set(earlier.names)
    assert seen and seen <= allowed_names(), sorted(seen - allowed_names())
    for template in SIX + (OPTIONAL,):
        assert any(name in seen for name in {template.format(version=v) for v in VERSIONS}), template


def test_guard_follows(env, tmp_path, monkeypatch):
    """The optional rung opens ladder_params.csv and the kernel files it is checked against, nothing else; without its rows it is refused and the seven work."""
    import shutil
    import test_ladder_fixed_beta as fixed
    from rq2lib import ladder, ladder_params
    mine = tmp_path / "results"
    shutil.copytree(env, mine)
    monkeypatch.setenv("HFG_RESULTS", str(mine))
    with pytest.raises(ValueError, match="m1p_upper"):
        ladder.settings("no_swarm", "pooled", "M1p_upper")
    for rung in RUNGS:
        ladder.settings("no_swarm", "pooled", rung)
    fixed.write_limits(mine)
    ladder_params.write_ladder_params(fixed.param_rows())
    with Recorder() as rec:
        for version in VERSIONS:
            for group in GROUPS:
                ladder.settings(version, group, "M1p_upper")
    assert set(rec.names) == {OPTIONAL} | {f"params_{v}.csv" for v in VERSIONS}


def test_grow_opens_nothing(env):
    """grow() reads nothing at all: a spec, a schedule and a label tuple are everything it has."""
    from rq2lib import ladder
    schedule = sim_helpers.bursty_schedule(100)
    spec = ladder.settings("no_swarm", "pooled", "M3")
    with Recorder() as rec:
        ladder.grow(schedule, spec, ladder.labels("ladder", "no_swarm", "pooled", "M3", 1001))
    assert rec.names == []


# ---------------------------------------------------------------- layer 3: the parents are not an input
T0 = 1_700_000_000
DAY = 86400


def hand_net(parents):
    """Three roots and six children (the fifth with two parents); `parents` lists each child's parents. Arrivals, types and authors are fixed."""
    nodes = [(f"r{i}", T0 + i * DAY, "Llama", "org", False) for i in (1, 2, 3)]
    nodes += [(f"c{i}", T0 + (3 + i) * DAY, "Llama", "u" if i % 2 else "v", i == 4) for i in range(1, 7)]
    rels = {1: ["finetune"], 2: ["adapter"], 3: ["finetune"], 4: ["quantized"], 5: ["finetune", "merge"], 6: ["finetune"]}
    edges = [(p, f"c{i}", r) for i in range(1, 7) for p, r in zip(parents[i], rels[i])]
    return sim_helpers.make_net(nodes, edges)


PARENTS_A = {1: ["r1"], 2: ["r1"], 3: ["r1"], 4: ["r1"], 5: ["r1", "r2"], 6: ["r1"]}
PARENTS_B = {1: ["r2"], 2: ["c1"], 3: ["r3"], 4: ["c2"], 5: ["r2", "r3"], 6: ["c5"]}   # c5: lower parent first, as in A (edges sort by time, then parent)


def test_parents_do_not_matter(env):
    """Two networks with equal arrivals, parent counts, types and authors and different parents give identical arrays for all seven rungs."""
    import load
    from rq2lib import ladder
    net_a, net_b = hand_net(PARENTS_A), hand_net(PARENTS_B)
    assert not np.array_equal(net_a.parent, net_b.parent)   # the real links do differ
    sched_a, sched_b = load.arrivals_like(net_a), load.arrivals_like(net_b)
    assert not sched_a.root_delayed.any() and not sched_b.root_delayed.any()   # no delayed root: the one thing that would read a link
    for name in ("root_sec", "slot_sec", "slot_m", "slot_rel", "slot_author", "slot_is_swarm"):
        assert np.array_equal(getattr(sched_a, name), getattr(sched_b, name)), name
    for rung in RUNGS:
        spec = ladder.settings("no_swarm", "pooled", rung)
        labels = ladder.labels("ladder", "no_swarm", "pooled", rung, 1001)
        a, b = ladder.grow(sched_a, spec, labels), ladder.grow(sched_b, spec, labels)
        assert sim_helpers.arrays_digest(a) == sim_helpers.arrays_digest(b), rung


def test_a_delayed_root_is_the_one_thing_taken_from_the_links(env):
    """A root created after its first child enters at that child's second: the schedule reads that one link, and the docstring says so."""
    import load
    nodes = [("r1", T0 + 5 * DAY, "Llama", "org", False), ("r2", T0, "Llama", "org", False), ("c1", T0 + 2 * DAY, "Llama", "u", False)]
    early = sim_helpers.make_net(nodes, [("r2", "c1", "finetune")])
    late = sim_helpers.make_net(nodes, [("r1", "c1", "finetune")])
    entry = lambda net: sorted(load.arrivals_like(net).root_sec.tolist())
    assert entry(early) != entry(late)   # r1's own date is later than c1, so a link to it moves that root's entry second to c1's
    assert not load.arrivals_like(early).root_delayed.any() and load.arrivals_like(late).root_delayed.any()
