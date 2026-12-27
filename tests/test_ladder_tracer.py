"""Tests of the first path of the growth-model ladder, from a parameter file to a scored table (MODEL-01 to MODEL-03; D-01, D-04, D-06), plan 08-01.

rq2lib/ladder.py grows M0, M1 and M2 from the committed parameter files, rq2lib/validation.py reads the two statistics (leaf share and
top-10 edge share) on a real or a simulated network, rq2lib/validation_rule.py holds the central-95% rule (D-06) and the gate for networks
with aging (D-07), rq2lib/ladder_runs.py keeps one replicate file per network and runs the missing ones, rq2_growth/ladder_run.py fills the
files and rq2_growth/ladder_table.py scores them against the real network.

The module fixture builds the dataset of tests/kernel_fixture.py with the params and fitness_params files of the three versions
(tests/hubs_fixture.py). The stages run in subprocesses on that data, as the stages of the earlier phases are tested; the rule, the
replicate files and the settings are tested in the process.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_tracer.py -m "not data and not slow"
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
import sim_helpers
import test_ladder_params

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "rq2_growth" / "ladder_run.py"
TABLE = ROOT / "rq2_growth" / "ladder_table.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
RUNGS = ("M0", "M1", "M2")
STATISTICS = ("leaf_share", "top10_share")
COLUMNS = ["version", "group", "rung", "statistic", "role", "status", "step", "n_networks", "real", "median", "lo", "hi", "fails", "direction",
           "miss", "miss_rel", "closeness", "note", "provisional"]   # plan 08-08: the rows of score_table.SCORE_COLUMNS
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
OTHER_STAGE_SEEDS = (set(range(1, 21)) | set(range(101, 111)) | set(range(201, 211)) | set(range(301, 311)) | set(range(401, 411))
                     | set(range(501, 521)) | set(range(601, 611)) | set(range(701, 721)))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("ladder_tracer")
    data, results, expected = hubs_fixture.build(base)
    pd.DataFrame(test_ladder_params.beta_one_rows()).to_csv(Path(results) / "rq2" / "ladder_params.csv", index=False, lineterminator="\n")
    return base, data, results, expected


@pytest.fixture
def env(built, monkeypatch):
    """The loader at the fixture data and the results folder at the fixture's params files, in this process."""
    import load
    base, data, results, expected = built
    monkeypatch.setattr(load, "DATA", data)
    monkeypatch.setenv("HFG_RESULTS", str(results))
    return expected


def own_copy(built, tmp_path):
    """A private copy (data, results) of the fixture, so a test can change the replicate files or the tables."""
    base, data, results, expected = built
    mine_data, mine_results = tmp_path / "data", tmp_path / "results"
    shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(results, mine_results)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    return mine_data, mine_results, elsewhere


def stage(script, *args, data, results, cwd):
    return fitness_fixture.run(script, *args, data=data, results=results, cwd=cwd)


def grown_count(out):
    """(networks to grow, networks complete) from the stage's own line "note: N networks to grow (M complete)"."""
    found = re.search(r"note: (\d+) networks to grow \((\d+) complete\)", out.stdout)
    assert found, out.stdout + out.stderr
    return int(found.group(1)), int(found.group(2))


def rep_files(data):
    folder = Path(data) / ".cache" / "ladder"
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


# ---------------------------------------------------------------- the rule (D-06)
VALUES = np.arange(1.0, 101.0)
LO, HI = (float(x) for x in np.percentile(VALUES, [2.5, 97.5]))
MEDIAN = float(np.median(VALUES))


@pytest.mark.parametrize("real,direction,fails", [
    (MEDIAN, "inside", False),
    (LO, "inside", False),            # exactly on the 2.5 percentile: inside
    (HI, "inside", False),            # exactly on the 97.5 percentile: inside
    (LO + 1e-9, "inside", False),
    (HI + 1e-9, "above", True),
    (HI + 20.0, "above", True),
    (LO - 1e-9, "below", True),
    (LO - 20.0, "below", True),
])
def test_score_rule(real, direction, fails):
    """The real value fails when it lies outside the central 95% of the simulated values; the table gives direction and miss."""
    from rq2lib import validation_rule
    got = validation_rule.score(real, VALUES)
    assert validation_rule.BAND == (2.5, 97.5)
    assert got["n_valid"] == 100 and got["n_nan"] == 0
    assert got["lo"] == pytest.approx(LO) and got["hi"] == pytest.approx(HI) and got["median"] == pytest.approx(MEDIAN)
    assert got["direction"] == direction and got["fails"] is fails
    assert got["miss"] == pytest.approx(real - MEDIAN) and got["miss_rel"] == pytest.approx((real - MEDIAN) / abs(real))


def test_score_counts_nan_out_and_refuses_what_it_cannot_judge():
    """A NaN is counted out and the band comes from the finite values; none finite gives no estimate and never a pass; a real NaN raises."""
    from rq2lib import validation_rule
    mixed = np.concatenate([VALUES, [np.nan, np.nan, np.inf]])
    got = validation_rule.score(HI, mixed)
    assert got["n_valid"] == 100 and got["n_nan"] == 3 and got["fails"] is False and got["hi"] == pytest.approx(HI)
    none = validation_rule.score(0.5, np.array([np.nan, np.inf]))
    assert none["n_valid"] == 0 and none["n_nan"] == 2 and none["fails"] is None and none["direction"] == "none"
    assert np.isnan(none["median"]) and np.isnan(none["lo"]) and np.isnan(none["hi"]) and np.isnan(none["miss"])
    empty = validation_rule.score(0.5, np.array([]))
    assert empty["fails"] is None and empty["n_valid"] == 0
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="real"):
            validation_rule.score(bad, VALUES)


def test_gate_refuses_aging(monkeypatch):
    """Until the rule of D-07 is closed (SHAPE_DECISION empty), measure refuses a network with aging and reads one without."""
    from rq2lib import ladder_runs, validation_rule
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    plain = sim_helpers.make_net([("a", 100, "Llama", "u", False), ("b", 200, "Llama", "u", False), ("c", 300, "Llama", "u", False)],
                                 [("a", "b", "finetune"), ("a", "c", "finetune")])
    plain.meta["aging"] = None
    got = ladder_runs.measure(plain)
    assert set(STATISTICS) <= set(got) and float(got["leaf_share"]) == pytest.approx(2 / 3) and float(got["top10_share"]) == 1.0  # plan 08-02 adds the other arrays
    aged = sim_helpers.make_net([("a", 100, "Llama", "u", False), ("b", 200, "Llama", "u", False)], [("a", "b", "finetune")])
    aged.meta["aging"] = ("piecewise", (0.0, 30.0), (1.0, 0.5))
    with pytest.raises(ValueError, match="D-07"):
        ladder_runs.measure(aged)
    with pytest.raises(ValueError, match="D-07"):
        validation_rule.require_decision(None)
    with pytest.raises(ValueError, match="D-07"):
        validation_rule.require_decision(aged)
    validation_rule.require_decision(plain)
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "closed in plan 08-05")  # the gate opens only by writing the decision
    validation_rule.require_decision(aged)
    validation_rule.require_decision(None)
    assert validation_rule.SHAPE_DECISION == "closed in plan 08-05"


# ---------------------------------------------------------------- the rungs
def test_constants_and_seeds():
    """The tracer rungs M0 to M2 (the stages' default) are three of the seven in the table, the pooled group the first of five (plan 08-04 extended both)."""
    from rq2lib import ladder
    assert tuple(ladder.TRACER_RUNGS) == RUNGS and set(RUNGS) < set(ladder.RUNGS) and ladder.TRACER_GROUPS == ("pooled",) == ladder.GROUPS[:1]
    assert ladder.POOLED_SEEDS == tuple(range(1001, 1101)) and not OTHER_STAGE_SEEDS & set(ladder.POOLED_SEEDS)
    got = ladder.labels("ladder", "no_swarm", "pooled", "M1", 1005)
    assert isinstance(got, tuple) and got[0] not in ("aging_control", "aging_beta", "aging_rule")
    assert got == ladder.labels("ladder", "no_swarm", "pooled", "M1", np.int64(1005))
    for other in (ladder.labels("step", "no_swarm", "pooled", "M1", 1005), ladder.labels("ladder", "full", "pooled", "M1", 1005),
                  ladder.labels("ladder", "no_swarm", "pooled", "M2", 1005), ladder.labels("ladder", "no_swarm", "pooled", "M1", 1006)):
        assert other != got


@pytest.mark.parametrize("rung,control", [("M0", "M0"), ("M1", "M1"), ("M2", "M2_measured")])
def test_rungs_match_the_phase7_controls(env, rung, control):
    """With the labels of control_nets, ladder.grow gives the arrays of simulate_control, so a rung is the Phase 7 control (D-04).
    The controls of Phase 7 took the a of the free-beta kernel row at beta 1, as M1 and M2 did before their correction, hence earlier_settings."""
    import load
    from rq2lib import control_nets, ladder, params
    schedule = load.arrivals_like(load.load_net("no_swarm", families=params.FAMILIES))
    spec = ladder.earlier_settings("no_swarm", "pooled", rung)
    labels = ("aging_control", "no_swarm", control, 701)
    got = ladder.grow(schedule, spec, labels)
    want = control_nets.simulate_control(schedule, control, "no_swarm", 701)
    assert sim_helpers.arrays_digest(got) == sim_helpers.arrays_digest(want)
    assert got.meta["aging"] is None
    again = ladder.grow(ladder.schedule_of("no_swarm", "pooled"), spec, labels)
    assert sim_helpers.arrays_digest(again) == sim_helpers.arrays_digest(want)


def test_settings_come_from_the_parameter_files(env):
    """M0 has no parameter, M1 and M2 the a that was fitted at beta 1, M2 the spread under that kernel; each value says where it came from."""
    from rq2lib import ladder
    a, phi = test_ladder_params.beta_one_value("no_swarm", "pooled")
    sigma = float(np.sqrt(np.log1p(phi)))
    assert a != env["primary_a"]["no_swarm"] and sigma != env["sigma"]["no_swarm"]
    m0, m1, m2 = (ladder.settings("no_swarm", "pooled", rung) for rung in RUNGS)
    keys = {"rung", "rule", "a", "beta", "eta", "aging", "sigma", "source"}
    assert set(m0) == set(m1) == set(m2) == keys
    assert (m0["rule"], m1["rule"], m2["rule"]) == RUNGS
    assert m0["a"] is None and m0["eta"] is None and m0["sigma"] is None and m0["aging"] is None
    assert m1["a"] == pytest.approx(a, rel=1e-7) and m1["beta"] == 1.0 and m1["eta"] is None and m1["aging"] is None
    assert m2["a"] == pytest.approx(a, rel=1e-7) and m2["beta"] == 1.0 and m2["aging"] is None
    assert m2["sigma"] == pytest.approx(sigma, rel=1e-6) and m2["eta"][0] == "lognormal" and m2["eta"][1] == m2["sigma"]
    assert all("ladder_params.csv" in str(m["source"]) and "no_swarm pooled m1_m2" in str(m["source"]) for m in (m1, m2))
    for bad in (("no_swarm", "pooled", "M9"), ("no_swarm", "Falcon", "M1"), ("everything", "pooled", "M1")):
        with pytest.raises(ValueError):
            ladder.settings(*bad)
    with pytest.raises(ValueError, match="M9"):
        ladder.settings("no_swarm", "pooled", "M9")


def test_ladder_imports_no_validation_module():
    """ladder.py knows no statistic, rule, replicate or turnover module: a rung cannot be chosen from a score."""
    path = ROOT / "rq2_growth" / "rq2lib" / "ladder.py"
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
    forbidden = {"validation", "validation_rule", "ladder_runs", "turnover", "sim_stats", "hubs", "first_movers"}
    assert not names & forbidden, sorted(names & forbidden)


# ---------------------------------------------------------------- the statistics
def test_statistics_are_the_sim_stats_definitions(env):
    """validation.leaf_share and top_share are sim_stats' definitions, one code path for a real and a simulated network."""
    import load
    from rq2lib import ladder, params, sim_stats, validation
    real = load.load_net("no_swarm", families=params.FAMILIES)
    assert validation.STATS_VERSION
    assert validation.leaf_share(real) == sim_stats.leaf_share(real) and validation.top_share(real) == sim_stats.top_share(real, 10)
    assert tuple(validation.statistics(real)) == STATISTICS
    net = ladder.grow(ladder.schedule_of("no_swarm", "pooled"), ladder.settings("no_swarm", "pooled", "M1"),
                      ladder.labels("ladder", "no_swarm", "pooled", "M1", 1001))
    assert validation.statistics(net) == {"leaf_share": sim_stats.leaf_share(net), "top10_share": sim_stats.top_share(net, 10)}


# ---------------------------------------------------------------- replicate files
def test_replicate_file_roundtrip_and_refusals(tmp_path):
    """A file reads back under its stamp; another stamp, a truncated file, an unreadable file and a pickled one count as absent."""
    from rq2lib import ladder_runs
    path = ladder_runs.path_of(tmp_path, "ladder", "no_swarm", "pooled", "M1", 1001)
    assert path.name == "rep_ladder_no_swarm_pooled_M1_1001.npz" and path.parent == tmp_path
    assert ladder_runs.read(path, "s1") is None  # absent
    arrays = {"leaf_share": np.array(0.25), "top10_share": np.array(0.5)}
    ladder_runs.write(path, arrays, "s1")
    got = ladder_runs.read(path, "s1")
    assert set(got) == set(arrays) and float(got["leaf_share"]) == 0.25 and float(got["top10_share"]) == 0.5
    assert ladder_runs.read(path, "s2") is None  # another stamp
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2])
    assert ladder_runs.read(path, "s1") is None  # truncated
    path.write_bytes(b"")
    assert ladder_runs.read(path, "s1") is None  # empty
    path.write_bytes(b"not a zip file at all")
    assert ladder_runs.read(path, "s1") is None  # unreadable
    with open(path, "wb") as handle:
        np.savez(handle, leaf_share=np.array([{"a": 1}], dtype=object), stamp=np.array("s1"))
    assert ladder_runs.read(path, "s1") is None  # an object array is never unpickled (T-01)
    assert not [p for p in tmp_path.iterdir() if p.suffix != ".npz"]


def test_write_is_atomic(tmp_path, monkeypatch):
    """A write that dies half way leaves no final file and no temp file; one that works leaves only the final file."""
    from rq2lib import ladder_runs
    path = ladder_runs.path_of(tmp_path, "ladder", "no_swarm", "pooled", "M1", 1001)

    def broken(handle, **arrays):
        handle.write(b"half a file")
        raise OSError("the disk went away")
    monkeypatch.setattr(np, "savez", broken)
    with pytest.raises(OSError):
        ladder_runs.write(path, {"leaf_share": np.array(0.25)}, "s1")
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    ladder_runs.write(path, {"leaf_share": np.array(0.25)}, "s1")
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_path_names_are_checked(tmp_path):
    """File names are built from checked keys: a separator, a dot or a space in a key is refused, a seed must be an integer."""
    from rq2lib import ladder_runs
    for bad in ("../x", "a/b", "a b", "a.b", "", "a\\b"):
        with pytest.raises(ValueError):
            ladder_runs.path_of(tmp_path, bad, "no_swarm", "pooled", "M1", 1001)
        with pytest.raises(ValueError):
            ladder_runs.path_of(tmp_path, "ladder", "no_swarm", "pooled", bad, 1001)
    with pytest.raises(ValueError):
        ladder_runs.path_of(tmp_path, "ladder", "no_swarm", "pooled", "M1", "1001; rm")
    assert ladder_runs.path_of(tmp_path, "ladder", "no_swarm", "pooled", "M1", np.int64(1001)).name.endswith("_1001.npz")


# ---------------------------------------------------------------- tasks
def test_task_settings(env):
    """A task without a spec grows the settings of its rung; with a spec it grows that spec under the task's name; the stamp follows the spec."""
    from rq2lib import ladder, ladder_runs
    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1", (1001, 1002))
    assert task["spec"] == ladder.settings("no_swarm", "pooled", "M1") and task["rung"] == "M1" and tuple(task["seeds"]) == (1001, 1002)
    assert ladder_runs.labels_of(task, 1001) == ladder.labels("ladder", "no_swarm", "pooled", "M1", 1001)
    with pytest.raises(ValueError, match="M9"):
        ladder_runs.make_task("ladder", "no_swarm", "pooled", "M9", (1001,))
    with pytest.raises(ValueError):
        ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1", (1001,), spec=ladder.settings("no_swarm", "pooled", "M1"))  # the block ladder refuses a spec
    other = dict(ladder.settings("no_swarm", "pooled", "M1"), a=1.5, rung="M1")
    renamed = ladder_runs.make_task("alpha", "no_swarm", "pooled", "M1_a1", (1001,), spec=dict(other, rung="M1_a1"))
    assert renamed["spec"]["a"] == 1.5 and renamed["rung"] == "M1_a1"
    assert ladder_runs.labels_of(renamed, 1001) == ladder.labels("alpha", "no_swarm", "pooled", "M1_a1", 1001)
    assert ladder_runs.path_for(renamed, 1001).name == "rep_alpha_no_swarm_pooled_M1_a1_1001.npz"
    shared = ladder_runs.make_task("alpha", "no_swarm", "pooled", "M2_wide", (1001,), spec=dict(ladder.settings("no_swarm", "pooled", "M2"), rung="M2"))
    assert ladder_runs.labels_of(shared, 1001) == ladder.labels("alpha", "no_swarm", "pooled", "M2", 1001)  # the streams follow spec["rung"]
    assert ladder_runs.path_for(shared, 1001).name == "rep_alpha_no_swarm_pooled_M2_wide_1001.npz"  # the file name follows the task
    changed = ladder_runs.make_task("alpha", "no_swarm", "pooled", "M1_a1", (1001,), spec=dict(other, rung="M1_a1", a=1.6))
    assert ladder_runs.stamp_for(renamed, 1001) != ladder_runs.stamp_for(changed, 1001)
    assert ladder_runs.stamp_for(renamed, 1001) == ladder_runs.stamp_for(renamed, 1001)
    assert ladder_runs.stamp_for(renamed, 1001) != ladder_runs.stamp_for(renamed, 1002)
    finer = ladder_runs.make_task("alpha", "no_swarm", "pooled", "M1_a1", (1001,), spec=dict(other, rung="M1_a1"), step=0.0003125)
    assert ladder_runs.stamp_for(renamed, 1001) != ladder_runs.stamp_for(finer, 1001)
    for bad in ("M 1", "M1/x", "", "M1.5"):
        with pytest.raises(ValueError):
            ladder_runs.make_task("alpha", "no_swarm", "pooled", bad, (1001,), spec=dict(other, rung="M1"))
    with pytest.raises(ValueError):
        ladder_runs.make_task("alpha", "no_swarm", "pooled", "M1_a1", (1001,), spec={"rung": "M1", "a": 1.0})  # not the keys of ladder.settings


def test_stamp_follows_the_statistics_code(env, monkeypatch):
    """A replicate whose statistics code changed counts as missing: the stamp holds validation.STATS_VERSION."""
    from rq2lib import ladder_runs, validation
    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M0", (1001,))
    before = ladder_runs.stamp_for(task, 1001)
    monkeypatch.setattr(validation, "STATS_VERSION", validation.STATS_VERSION + "-next")
    assert ladder_runs.stamp_for(task, 1001) != before


# ---------------------------------------------------------------- the stages
def test_no_tuning_arguments():
    """The two parsers have exactly the options of the Design: nothing sets a parameter, a step or a rule (T-08-02)."""
    import ladder_run
    import ladder_table
    run_options = sorted(o for a in ladder_run.build_parser()._actions for o in a.option_strings if o not in ("-h", "--help"))
    table_options = sorted(o for a in ladder_table.build_parser()._actions for o in a.option_strings if o not in ("-h", "--help"))
    assert run_options == ["--groups", "--max-workers", "--pilot", "--provisional", "--rungs", "--seeds", "--status", "--versions"]   # plan 08-07 added three
    assert table_options == ["--provisional", "--rungs", "--versions"]
    for script, count in ((RUN, 8), (TABLE, 3)):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"]
        assert len(calls) == count, script.name
        docstring = ast.get_docstring(tree)
        assert docstring and any(line.startswith("Run:") for line in docstring.splitlines())


@pytest.fixture(scope="module")
def grown(built, tmp_path_factory):
    """ladder_run.py on the fixture for all versions and rungs with 4 seeds, two workers; read-only for the tests that use it."""
    base, data, results, expected = built
    elsewhere = tmp_path_factory.mktemp("ladder_elsewhere")
    out = stage(RUN, "--groups", "pooled", *FAMILIES, "--rungs", *RUNGS, "--seeds", 4, "--max-workers", 2, data=data, results=results, cwd=elsewhere)   # the default request is the whole ladder since plan 08-07; the table needs the families (plan 08-08)
    return out, elsewhere


def test_tracer_end_to_end(built, env, grown, tmp_path):
    """One command grows the networks, one scores them: a row per rung and statistic whose real value is computed here by hand."""
    import load
    from rq2lib import params
    base, data, results, expected = built
    out, elsewhere = grown
    assert out.returncode == 0, out.stderr
    assert grown_count(out) == (180, 0)
    assert len(rep_files(data)) == 180 and rep_files(data)[0].startswith("rep_ladder_") and not [n for n in rep_files(data) if not n.endswith(".npz")]
    assert not re.search(r"share|top10|leaf", out.stdout + out.stderr), "the run prints a statistic"
    assert re.search(r"\d+s", out.stdout)  # seconds
    mine = tmp_path / "results"
    shutil.copytree(results, mine)
    done = stage(TABLE, "--versions", "no_swarm", "--rungs", *RUNGS, "--provisional", data=data, results=mine, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(mine / "rq2" / "ladder_table.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == COLUMNS
    scored = table[~table["group"].str.startswith("base:")]
    assert len(scored) == 3 * 11 and len(table) == 3 * 11 + 4 * 6   # three rungs of eleven rows, and the four matched bases with real values only
    assert list(zip(scored["rung"], scored["statistic"]))[:5] == [("M0", s) for s in ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")]
    assert set(scored["version"]) == {"no_swarm"} and set(scored["group"]) == {"pooled", "families", *FAMILIES} and set(scored["role"]) == {"counted", "shown", "diagnostic"}
    assert set(scored["n_networks"]) == {"4"} and set(table["provisional"]) == {"True"} and set(scored["step"]) == {"0.000625"}
    assert set(scored["direction"]) <= {"above", "below", "inside", "none", "real tail heavier", "real tail lighter", "equal"} and set(scored["fails"]) <= {"True", "False", ""}
    for name in ("ladder_shape.csv", "ladder_table.md", "ladder_stats.png", "ladder_ccdf.png"):
        assert (mine / "rq2" / name).is_file(), name
    nodes, edges = load.load_tables("no_swarm", families=params.FAMILIES)  # the real values by hand, with pandas only
    children = edges.groupby("parent").size()
    leaf = (len(nodes) - len(children)) / len(nodes)
    top10 = children.nlargest(10).sum() / len(edges)
    for _, row in scored[scored["statistic"].isin(["leaf_share", "top10_share"])].iterrows():
        assert float(row["real"]) == pytest.approx({"leaf_share": leaf, "top10_share": top10}[row["statistic"]], rel=1e-7)
        assert float(row["lo"]) <= float(row["median"]) <= float(row["hi"])
    numbers = pd.read_csv(mine / "rq2" / "numbers_ladder_table.csv", dtype=str, keep_default_na=False)
    assert set(numbers["stage"]) == {"ladder_table"} and len(numbers) > 0
    assert not [p for p in mine.rglob("*") if p.name.startswith("numbers_aging")]


def test_replicates_resume(built, tmp_path, monkeypatch):
    """A second run grows nothing; a deleted, a truncated and a stale file are regrown and nothing else; no temp file stays."""
    from rq2lib import ladder_runs
    data, results, elsewhere = own_copy(built, tmp_path)
    args = ("--versions", "no_swarm", "--groups", "pooled", "--rungs", *RUNGS, "--seeds", 4, "--max-workers", 2)
    first = stage(RUN, *args, data=data, results=results, cwd=elsewhere)
    assert first.returncode == 0, first.stderr
    assert grown_count(first) == (12, 0)
    names = rep_files(data)
    assert names == sorted(f"rep_ladder_no_swarm_pooled_{r}_{s}.npz" for r in RUNGS for s in range(1001, 1005))
    folder = Path(data) / ".cache" / "ladder"
    stamps = {n: (folder / n).stat().st_mtime_ns for n in names}
    second = stage(RUN, *args, data=data, results=results, cwd=elsewhere)
    assert second.returncode == 0 and grown_count(second) == (0, 12)
    assert {n: (folder / n).stat().st_mtime_ns for n in names} == stamps
    (folder / "rep_ladder_no_swarm_pooled_M1_1002.npz").unlink()
    third = stage(RUN, *args, data=data, results=results, cwd=elsewhere)
    assert third.returncode == 0 and grown_count(third) == (1, 11) and rep_files(data) == names
    cut = folder / "rep_ladder_no_swarm_pooled_M0_1003.npz"
    cut.write_bytes(cut.read_bytes()[:50])
    stale = folder / "rep_ladder_no_swarm_pooled_M2_1001.npz"
    ladder_runs.write(stale, {"leaf_share": np.array(0.5), "top10_share": np.array(0.5)}, "another stamp")
    fourth = stage(RUN, *args, data=data, results=results, cwd=elsewhere)
    assert fourth.returncode == 0 and grown_count(fourth) == (2, 10) and rep_files(data) == names
    import load
    monkeypatch.setattr(load, "DATA", Path(data))
    monkeypatch.setenv("HFG_RESULTS", str(results))
    for rung, seed in (("M0", 1003), ("M2", 1001)):  # both read back under the stamp of the settings that the run uses now
        task = ladder_runs.make_task("ladder", "no_swarm", "pooled", rung, (seed,))
        assert ladder_runs.read(ladder_runs.path_for(task, seed), ladder_runs.stamp_for(task, seed)) is not None
    assert "leaf" not in fourth.stdout


def test_same_bytes_for_any_worker_count(built, tmp_path):
    """--max-workers 1 and 2 give the same table bytes, whatever order the workers finish in."""
    out = {}
    for workers in (1, 2):
        data, results, elsewhere = own_copy(built, tmp_path / f"w{workers}")
        made = stage(RUN, "--versions", "no_swarm", "--groups", "pooled", *FAMILIES, "--rungs", *RUNGS, "--seeds", 4, "--max-workers", workers, data=data, results=results, cwd=elsewhere)
        assert made.returncode == 0, made.stderr
        done = stage(TABLE, "--versions", "no_swarm", "--rungs", *RUNGS, "--provisional", data=data, results=results, cwd=elsewhere)
        assert done.returncode == 0, done.stderr
        out[workers] = [(Path(results) / "rq2" / name).read_bytes() for name in ("ladder_table.csv", "ladder_shape.csv", "numbers_ladder_table.csv", "ladder_table.md",
                                                                                    "ladder_stats.png", "ladder_ccdf.png")]
    assert out[1] == out[2] and len(out[1][0]) > 100


def test_partial_needs_provisional(built, env, grown, tmp_path):
    """A subset of versions or of rungs is refused without --provisional (exit 2, nothing written); the full ladder cannot be scored without its aged rungs (exit 1)."""
    base, data, results, expected = built
    out, elsewhere = grown
    assert out.returncode == 0, out.stderr
    for extra in (("--versions", "no_swarm", "full", "quant_collapsed", "--rungs", "M0", "M1", "M2"), ("--rungs", "M0", "M1", "M2"), ("--versions", "no_swarm"), ("--rungs", "M0", "M1")):
        mine = tmp_path / ("res_" + "_".join(extra).replace("-", ""))
        shutil.copytree(results, mine)
        done = stage(TABLE, *extra, data=data, results=mine, cwd=elsewhere)
        assert done.returncode == 2, (extra, done.stdout, done.stderr)
        assert "--provisional" in done.stderr
        assert not (mine / "rq2" / "ladder_table.csv").exists() and not (mine / "rq2" / "numbers_ladder_table.csv").exists()
    whole = tmp_path / "res_whole"
    shutil.copytree(results, whole)
    done = stage(TABLE, data=data, results=whole, cwd=elsewhere)
    assert done.returncode == 1 and "error:" in done.stderr   # the fixture has no parameter files for the rungs with aging
    assert not (whole / "rq2" / "ladder_table.csv").exists()
    allv = tmp_path / "res_all"
    shutil.copytree(results, allv)
    done = stage(TABLE, "--versions", *VERSIONS, "--rungs", "M0", "M1", "M2", "--provisional", data=data, results=allv, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(allv / "rq2" / "ladder_table.csv", dtype=str, keep_default_na=False)
    scored = table[~table["group"].str.startswith("base:")]
    assert len(scored) == 3 * 3 * 11 and set(table["provisional"]) == {"True"} and set(scored["n_networks"]) == {"4"}
    assert list(scored["version"].unique()) == list(VERSIONS)


def test_missing_input_stops_the_stage(built, tmp_path):
    """A table with no replicate files, and a run without the parameter files, stop with exit 1 and say what to run."""
    data, results, elsewhere = own_copy(built, tmp_path)
    done = stage(TABLE, "--versions", "no_swarm", "--rungs", *RUNGS, "--provisional", data=data, results=results, cwd=elsewhere)
    assert done.returncode == 1 and "ladder_run.py" in done.stderr
    assert not (Path(results) / "rq2" / "ladder_table.csv").exists()
    empty = tmp_path / "empty_results"
    empty.mkdir()
    made = stage(RUN, "--versions", "no_swarm", "--seeds", 2, data=data, results=empty, cwd=elsewhere)
    assert made.returncode == 1 and "error:" in made.stderr
    assert rep_files(data) == []
