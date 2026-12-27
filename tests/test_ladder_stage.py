"""Tests of the full ensemble run of the ladder: the request, the two gates, status, collection and resumption (MODEL-01, MODEL-02; D-03, D-04, D-05, D-07), plan 08-07.

rq2_growth/ladder_run.py grows 100 networks for each of 7 rungs, 5 groups and 3 versions (10,500 keys), no_swarm first, one replicate file per
network, and collects them into results/rq2/ladder_networks.csv once every requested file is there. A rung with aging is refused until both gates
are in the repository (the recorded degree-shape decision and the committed step file). The tests use the small fixture of tests/hubs_fixture.py
with every parameter file of the ladder (tests/test_ladder_params.py) and 2 or 3 networks per cell; a number of the statistics columns is never
compared with a real value, and the log is checked for the absence of any such number.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_stage.py -q -m "not data and not slow"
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
RUN = ROOT / "rq2_growth" / "ladder_run.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
AGED = ("M3", "joint")
COLUMNS = ["version", "group", "rung", "seed", "step", "n_nodes", "n_edges", "leaf_share", "top10_share", "overlap_new_median", "overlap_total_median",
           "young_share", "mean_depth", "kmax_over_n", "alpha5", "alpha5_tail", "n_m_capped", "n_edges_short", "n_fallback_slots", "stamp", "provisional"]
STATISTIC_COLUMNS = ["leaf_share", "top10_share", "overlap_new_median", "overlap_total_median", "young_share", "mean_depth", "kmax_over_n", "alpha5"]
SMALL = ("--versions", "no_swarm", "--groups", "pooled", "Llama", "--rungs", "M0", "M2", "M3", "--seeds", 2)   # 6 networks per group, 12 in all
DIVISORS = {"aged": 1, "aging_free": 2}


# ---------------------------------------------------------------- fixture
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The four-family fixture data with every parameter file of the ladder, and no step file."""
    base = tmp_path_factory.mktemp("ladder_stage")
    data, results, expected = hubs_fixture.build(base)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(results))
        test_ladder_params.write_results(results)
    return base, data, results


def put_steps(results, aged=DIVISORS["aged"], free=DIVISORS["aging_free"]):
    """results/rq2/numbers_ladder_step.csv with the chosen divisors and what they were checked on, written as rq2_growth/ladder_step.py writes them."""
    import load
    from rq2lib.numbers import numbers_frame
    rows, checked = [], {"aged": "no_swarm, full, quant_collapsed", "aging_free": "not checked: the finest step that was run"}
    for cls, divisor in (("aged", aged), ("aging_free", free)):
        rows += [("ladder_step", "", "", "", f"chosen_divisor_{cls}", divisor), ("ladder_step", "", "", "", f"chosen_step_{cls}", load.SIM_STEP / divisor),
                 ("ladder_step", "", "", "", f"checked_on_{cls}", checked[cls])]
    frame = numbers_frame(rows)
    frame.to_csv(Path(results) / "rq2" / "numbers_ladder_step.csv", index=False, lineterminator="\n")


def own(built, tmp_path, steps=True):
    """A private copy (data, results, a working folder); the committed step file is written into it unless steps is False."""
    base, data, results = built
    mine_data, mine_results = tmp_path / "data", tmp_path / "results"
    shutil.copytree(data, mine_data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(results, mine_results)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if steps:
        put_steps(mine_results)
    return mine_data, mine_results, elsewhere


@pytest.fixture
def inproc(built, tmp_path, monkeypatch):
    """A private copy that this process and its workers read: the loader and the results folder point at it."""
    import load
    data, results, elsewhere = own(built, tmp_path)
    monkeypatch.setattr(load, "DATA", data)
    monkeypatch.setenv("HFG_DATA", str(data))
    monkeypatch.setenv("HFG_RESULTS", str(results))
    return data, results


def stage(*args, data, results, cwd):
    return fitness_fixture.run(RUN, *args, data=data, results=results, cwd=cwd)


def rep_files(data):
    folder = Path(data) / ".cache" / "ladder"
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def read_table(results):
    return pd.read_csv(Path(results) / "rq2" / "ladder_networks.csv", dtype=str, keep_default_na=False)


def serial_run(counter=None, fail_after=None):
    """A stand-in for ladder_runs.run without processes: grows the missing networks one by one, in order; raises TaskFailed after `fail_after` networks."""
    from rq2lib import ladder_runs

    def run(tasks, max_workers, replicate=None, chunk=None):
        todo = [(task, ladder_runs.missing_seeds(task)) for task in tasks]
        print(f"note: {sum(len(s) for _, s in todo)} networks to grow", flush=True)
        grown = 0
        for task, seeds in todo:
            for seed in seeds:
                if fail_after is not None and grown >= fail_after:
                    raise ladder_runs.TaskFailed(f"{ladder_runs.key_text(task, [seed])} failed: RuntimeError: killed for the test")
                ladder_runs._work(task, (seed,), replicate)
                grown += 1
                if counter is not None:
                    counter.append((task["version"], task["group"], task["rung"], seed))
        return {"grown": grown, "complete": 0}
    return run


# ---------------------------------------------------------------- the request
def test_required_request():
    """10,500 keys in the order no_swarm (pooled, then the families), full, quant_collapsed; pooled seeds 1001 to 1100, family seeds 1101 to 1200."""
    import ladder_run
    keys = list(ladder_run.REQUIRED)
    assert len(keys) == 3 * 5 * 7 * 100 == 10500 and len(set(keys)) == 10500
    assert [k[0] for k in keys[:3500]] == ["no_swarm"] * 3500
    assert [k[1] for k in keys[:700]] == ["pooled"] * 700 and keys[0] == ("no_swarm", "pooled", "M0", 1001) and keys[699] == ("no_swarm", "pooled", "gamma", 1100)
    assert keys[700] == ("no_swarm", "Llama", "M0", 1101)
    assert [k[0] for k in keys[3500:7000]] == ["full"] * 3500 and [k[0] for k in keys[7000:]] == ["quant_collapsed"] * 3500
    for version, group, rung, seed in keys:
        assert seed in (range(1001, 1101) if group == "pooled" else range(1101, 1201))
    assert {k[2] for k in keys} == set(RUNGS) and {k[1] for k in keys} == set(GROUPS) and {k[0] for k in keys} == set(VERSIONS)
    assert ladder_run.request_keys(("no_swarm",), ("pooled",), ("M0",), 3) == [("no_swarm", "pooled", "M0", s) for s in (1001, 1002, 1003)]


def test_chunks_are_ten_without_aging_and_two_with():
    from rq2lib import ladder_runs
    free = {"aging": None}
    aged = {"aging": object()}
    assert ladder_runs.ladder_chunk({"spec": free}) == 10 and ladder_runs.ladder_chunk({"spec": aged}) == 2


def test_no_tuning_arguments():
    """The parser has exactly the options of the Design: nothing sets a parameter, a step, a seed range or a rule."""
    import ladder_run
    options = sorted(o for a in ladder_run.build_parser()._actions for o in a.option_strings if o not in ("-h", "--help"))
    assert options == ["--groups", "--max-workers", "--pilot", "--provisional", "--rungs", "--seeds", "--status", "--versions"]
    tree = ast.parse(RUN.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"]
    assert len(calls) == 8
    assert 'STAGE = "ladder_run"' in RUN.read_text(encoding="utf-8")
    docstring = ast.get_docstring(tree)
    assert docstring and any(line.startswith("Run:") for line in docstring.splitlines())
    defaults = ladder_run.build_parser().parse_args([])
    assert tuple(defaults.versions) == VERSIONS and tuple(defaults.groups) == GROUPS and defaults.rungs is None and defaults.seeds == 100   # None: ladder.default_rungs()


def test_optional_rung_is_in_the_default_request_and_not_dropped(inproc, monkeypatch, capsys):
    """Without --rungs the request holds the optional rung as soon as its parameter file is there; a request without it does not replace a table that holds it (WR-03)."""
    import ladder_run
    import test_ladder_fixed_beta
    from rq2lib import ladder_params, ladder_runs
    data, results = inproc
    monkeypatch.setattr(ladder_runs, "run", serial_run())
    small = ["--versions", "no_swarm", "--groups", "pooled", "--seeds", "2"]
    ladder_run.main([*small, "--status"])
    assert "M1p_upper" not in capsys.readouterr().out
    test_ladder_fixed_beta.write_limits(results)
    ladder_params.write_ladder_params(test_ladder_fixed_beta.param_rows())
    ladder_run.main([*small, "--status"])
    assert "no_swarm pooled M1p_upper: 0 complete, 2 missing" in capsys.readouterr().out
    monkeypatch.setattr(ladder_run, "REQUIRED", tuple(ladder_run.request_keys(("no_swarm",), ("pooled",), ("M0", "M1p"), 2)))
    assert ladder_run.main([*small, "--rungs", "M0", "M1p", "M1p_upper"]) == 0
    table = Path(results) / "rq2" / "ladder_networks.csv"
    held = table.read_bytes()
    capsys.readouterr()
    for more in ([], ["--provisional"]):
        assert ladder_run.main([*small, "--rungs", "M0", "M1p", *more]) == 2
        assert "M1p_upper" in capsys.readouterr().err and table.read_bytes() == held
    assert ladder_run.main([*small, "--rungs", "M0", "M1p", "--status"]) == 0 and ladder_run.main([*small, "--rungs", "M1p"]) == 0   # neither writes a table
    assert table.read_bytes() == held


# ---------------------------------------------------------------- the gates
@pytest.mark.parametrize("rung", AGED)
def test_gates_step_file(built, tmp_path, rung):
    """A rung with aging without the committed step file exits 1, names ladder_step.py and grows nothing; the rungs without aging still run."""
    data, results, elsewhere = own(built, tmp_path, steps=False)
    out = stage("--versions", "no_swarm", "--groups", "pooled", "--rungs", "M0", rung, "--seeds", 2, data=data, results=results, cwd=elsewhere)
    assert out.returncode == 1 and "ladder_step.py" in out.stderr, out.stderr
    assert rep_files(data) == [] and not (Path(results) / "rq2" / "ladder_networks.csv").exists()
    free = stage("--versions", "no_swarm", "--groups", "pooled", "--rungs", "M0", "M1", "M2", "--seeds", 2, "--max-workers", 2,
                 data=data, results=results, cwd=elsewhere)
    assert free.returncode == 0, free.stderr
    assert len(rep_files(data)) == 6


@pytest.mark.parametrize("rungs", [("M3",), ("M0", "joint")])
def test_gates_decision(inproc, monkeypatch, capsys, rungs):
    """With the degree-shape decision emptied a request with an aged rung exits 1, names the decision and grows nothing (not even the rungs without aging)."""
    import ladder_run
    from rq2lib import ladder_runs, validation_rule
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    monkeypatch.setattr(ladder_runs, "run", serial_run())
    code = ladder_run.main(["--versions", "no_swarm", "--groups", "pooled", "--rungs", *rungs, "--seeds", "2"])
    err = capsys.readouterr().err
    assert code == 1 and "SHAPE_DECISION" in err and "D-07" in err, err
    data, results = inproc
    assert rep_files(data) == []


# ---------------------------------------------------------------- resumption and collection
def test_killed_run_resumes(inproc, tmp_path_factory, monkeypatch, capsys):
    """A run that stops after some files exits 1, keeps them and writes no table; the rerun grows exactly the missing keys and gives the bytes of an uninterrupted run."""
    import ladder_run
    from rq2lib import ladder_runs
    data, results = inproc
    args = [str(a) for a in (*SMALL, "--provisional")]
    monkeypatch.setattr(ladder_runs, "run", serial_run(fail_after=5))
    assert ladder_run.main(args) == 1
    assert "killed for the test" in capsys.readouterr().err
    kept = rep_files(data)
    assert len(kept) == 5 and not [n for n in kept if not n.endswith(".npz")]
    assert not (Path(results) / "rq2" / "ladder_networks.csv").exists() and not (Path(results) / "rq2" / "numbers_ladder_run.csv").exists()
    grown = []
    monkeypatch.setattr(ladder_runs, "run", serial_run(counter=grown))
    assert ladder_run.main(args) == 0
    assert len(grown) == 12 - 5 and len(rep_files(data)) == 12
    assert len(set(grown)) == len(grown)   # nothing was grown twice
    first = [(Path(results) / "rq2" / n).read_bytes() for n in ("ladder_networks.csv", "numbers_ladder_run.csv")]
    # an uninterrupted run on a second copy gives the same bytes
    other_data = tmp_path_factory.mktemp("uninterrupted")
    shutil.copytree(Path(data), other_data / "data", ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(Path(results), other_data / "results")
    (other_data / "results" / "rq2" / "ladder_networks.csv").unlink()
    (other_data / "results" / "rq2" / "numbers_ladder_run.csv").unlink()
    import load
    monkeypatch.setattr(load, "DATA", other_data / "data")
    monkeypatch.setenv("HFG_DATA", str(other_data / "data"))
    monkeypatch.setenv("HFG_RESULTS", str(other_data / "results"))
    assert ladder_run.main(args) == 0
    second = [(other_data / "results" / "rq2" / n).read_bytes() for n in ("ladder_networks.csv", "numbers_ladder_run.csv")]
    assert first == second and len(first[0]) > 500


def test_collect_needs_all(inproc, monkeypatch, capsys):
    """One missing replicate means no table; a smaller request than the required one needs --provisional and says so in every row."""
    import ladder_run
    from rq2lib import ladder_runs
    data, results = inproc
    monkeypatch.setattr(ladder_runs, "run", serial_run())
    table = Path(results) / "rq2" / "ladder_networks.csv"
    plain = [str(a) for a in SMALL]
    assert ladder_run.main(plain) == 0
    assert not table.exists() and "--provisional" in capsys.readouterr().out    # grown, but a smaller request writes no table
    assert ladder_run.main([*plain, "--provisional"]) == 0
    frame = read_table(results)
    assert len(frame) == 12 and set(frame["provisional"]) == {"True"}
    keys = ladder_run.request_keys(("no_swarm",), ("pooled", "Llama"), ("M0", "M2", "M3"), 2)
    victim = next(Path(data).glob(".cache/ladder/rep_ladder_no_swarm_Llama_M2_1101.npz"))
    victim.unlink()
    table.unlink()
    with pytest.raises(ladder_run.Missing, match="1 of 12"):
        ladder_run.collect(keys)
    assert not table.exists()
    monkeypatch.setattr(ladder_run, "REQUIRED", tuple(keys))     # a request that is the required one is final
    assert ladder_run.main(plain) == 0
    final = read_table(results)
    assert len(final) == 12 and set(final["provisional"]) == {"False"}
    assert (final.drop(columns="provisional").to_numpy() == frame.drop(columns="provisional").to_numpy()).all()


def test_worker_count_does_not_matter(built, tmp_path):
    """1 and 2 workers give the same bytes in both committed files, whatever order the workers finish in."""
    out = {}
    for workers in (1, 2):
        data, results, elsewhere = own(built, tmp_path / f"w{workers}")
        made = stage(*SMALL, "--provisional", "--max-workers", workers, data=data, results=results, cwd=elsewhere)
        assert made.returncode == 0, made.stderr
        out[workers] = [(Path(results) / "rq2" / n).read_bytes() for n in ("ladder_networks.csv", "numbers_ladder_run.csv")]
    assert out[1] == out[2] and len(out[1][0]) > 500


def test_status(built, tmp_path):
    """--status counts the complete and the missing networks without growing any, exits 3 while some are missing and 0 when none is."""
    data, results, elsewhere = own(built, tmp_path)
    empty = stage(*SMALL, "--status", data=data, results=results, cwd=elsewhere)
    assert empty.returncode == 3, empty.stderr
    assert re.search(r"no_swarm pooled M3: 0 complete, 2 missing", empty.stdout) and re.search(r"0 of 12 networks complete, 12 missing", empty.stdout)
    assert rep_files(data) == []
    made = stage(*SMALL, "--provisional", "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert made.returncode == 0, made.stderr
    names = rep_files(data)
    full = stage(*SMALL, "--status", data=data, results=results, cwd=elsewhere)
    assert full.returncode == 0 and re.search(r"12 of 12 networks complete, 0 missing", full.stdout), full.stdout
    (Path(data) / ".cache" / "ladder" / "rep_ladder_no_swarm_pooled_M0_1001.npz").unlink()
    part = stage(*SMALL, "--status", data=data, results=results, cwd=elsewhere)
    assert part.returncode == 3 and re.search(r"no_swarm pooled M0: 1 complete, 1 missing", part.stdout) and re.search(r"11 of 12", part.stdout)
    assert len(rep_files(data)) == len(names) - 1   # a status never grows anything


def test_log_has_no_statistic_and_table_has_no_real_value(built, tmp_path):
    """The log holds seconds, counts and memory; the table has exactly the columns of the Design, one row per network, steps of the committed file."""
    import load
    data, results, elsewhere = own(built, tmp_path)
    out = stage(*SMALL, "--provisional", "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert out.returncode == 0, out.stderr
    log = out.stdout + out.stderr
    assert re.search(r"\d+s", log) and re.search(r"networks", log)
    frame = read_table(results)
    assert list(frame.columns) == COLUMNS
    shown = {text for column in STATISTIC_COLUMNS for text in frame[column] if len(text) >= 6 and "." in text}
    assert shown and not [text for text in shown if text in log], "the run prints a statistic"
    assert not re.search(r"leaf|top10|share|alpha", log)
    order = [(VERSIONS.index(v), GROUPS.index(g), RUNGS.index(r), int(s)) for v, g, r, s in zip(frame["version"], frame["group"], frame["rung"], frame["seed"])]
    assert order == sorted(order) and len(set(order)) == 12
    assert set(frame["stamp"].str.fullmatch(r"[0-9a-f]{32}")) == {True}
    steps = {rung: float(step) for rung, step in zip(frame["rung"], frame["step"])}
    assert steps["M3"] == pytest.approx(load.SIM_STEP / DIVISORS["aged"]) and steps["M0"] == pytest.approx(load.SIM_STEP / DIVISORS["aging_free"])
    assert steps["M2"] == steps["M0"]
    assert (frame["n_nodes"].astype(int) > 0).all() and (frame["n_edges"].astype(int) > 0).all()
    numbers = pd.read_csv(Path(results) / "rq2" / "numbers_ladder_run.csv", dtype=str, keep_default_na=False)
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"] and set(numbers["stage"]) == {"ladder_run"}
    names = set(numbers["name"])
    assert {"n_networks", "step", "n_m_capped", "n_edges_short", "n_fallback_slots", "rule_stamp", "provisional"} <= names
    cell = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "Llama") & (numbers["series"] == "M3")]
    assert dict(zip(cell["name"], cell["value"]))["n_networks"] == "2"
    assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}", (Path(results) / "rq2" / "numbers_ladder_run.csv").read_text(encoding="utf-8"))
    assert not [n for n in numbers["name"] if re.search(r"real|leaf|top10", n)]


def test_pilot_grows_and_writes_nothing(built, tmp_path):
    """--pilot times one network per cell, projects the run, and leaves no replicate file and no table."""
    data, results, elsewhere = own(built, tmp_path)
    out = stage(*SMALL, "--pilot", "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert out.returncode == 0, out.stderr
    assert re.search(r"pilot projects [\d.]+ CPU-hours", out.stdout)
    assert rep_files(data) == [] and not (Path(results) / "rq2" / "ladder_networks.csv").exists()
    assert not re.search(r"leaf|top10|share", out.stdout)


def test_bad_arguments_exit_2(built, tmp_path):
    data, results, elsewhere = own(built, tmp_path)
    for args in (("--seeds", 0), ("--seeds", 101), ("--max-workers", 0), ("--max-workers", 21), ("--rungs", "M9")):
        out = stage(*args, data=data, results=results, cwd=elsewhere)
        assert out.returncode == 2, (args, out.stderr)
    assert rep_files(data) == []


# ---------------------------------------------------------------- what the stamp leaves out (WR-04) and the order of ties (WR-03)
def test_a_file_of_another_code_or_schedule_is_missing(inproc, monkeypatch):
    """A file names the code and the arrivals it was grown with: when either differs it counts as missing; a file from before the guard, without that name, is read as it is, and
    the stamp of no file is touched."""
    import load
    from rq2lib import ladder_runs
    ladder_runs._code.clear(), ladder_runs._arrivals.clear()
    task = ladder_runs.make_task("ladder", "no_swarm", "pooled", "M1", (1001, 1002))
    serial_run()([task], 1)
    path, stamp = ladder_runs.path_for(task, 1001), ladder_runs.stamp_for(task, 1001)
    got = ladder_runs.read(path, stamp)
    assert str(got[ladder_runs.ORIGIN]) == ladder_runs.origin_of(task) and ladder_runs.missing_seeds(task) == []
    real = load.simulate

    def simulate(*args, **kwargs):   # another simulator with the same settings
        return real(*args, **kwargs)

    monkeypatch.setattr(load, "simulate", simulate)
    assert ladder_runs.missing_seeds(task) == [1001, 1002] and ladder_runs.stamp_for(task, 1001) == stamp
    monkeypatch.setattr(load, "simulate", real)
    assert ladder_runs.missing_seeds(task) == []
    schedule = ladder_runs.ladder.schedule_of("no_swarm", "pooled")
    schedule.slot_sec[0] -= 1
    monkeypatch.setattr(ladder_runs.ladder, "schedule_of", lambda version, group: schedule)
    ladder_runs._arrivals.clear()
    assert ladder_runs.missing_seeds(task) == [1001, 1002]
    ladder_runs.write(path, {name: value for name, value in got.items() if name != ladder_runs.ORIGIN}, stamp)
    assert ladder_runs.missing_seeds(task) == [1002]   # written before the guard: nothing says that it is another one
    ladder_runs._code.clear(), ladder_runs._arrivals.clear()


def test_the_origin_sees_code_and_not_words(monkeypatch):
    """The md5 of the code covers what measure calls in other modules and the constants it reads, and is the same whatever a docstring or a comment says."""
    from rq2lib import ladder_runs, validation
    ladder_runs._code.clear()
    first = ladder_runs.code_md5(ladder_runs.measure)
    real = validation.leaf_share

    def leaf_share(net, since=None, node_sec=None):
        return real(net, since, node_sec) + 0.0

    monkeypatch.setattr(validation, "leaf_share", leaf_share)
    ladder_runs._code.clear()
    assert ladder_runs.code_md5(ladder_runs.measure) != first
    monkeypatch.setattr(validation, "leaf_share", real)
    monkeypatch.setattr(validation, "TOP_LIST", 21)
    ladder_runs._code.clear()
    assert ladder_runs.code_md5(ladder_runs.measure) != first
    monkeypatch.undo()
    ladder_runs._code.clear()
    assert ladder_runs.code_md5(ladder_runs.measure) == first
    monkeypatch.setattr(ladder_runs.measure, "__module__", "__mp_main__")   # what the module of a stage is called in a worker process
    ladder_runs._code.clear()
    assert ladder_runs.code_md5(ladder_runs.measure) == first


def test_the_real_side_is_in_the_order_of_a_grown_network():
    """Two models tied at the last place of a monthly list: the older one is in it, as in a grown network, whatever the ids are; every other statistic stays the same (WR-03)."""
    import load
    import sim_helpers
    from rq2lib import ladder_runs, turnover, validation
    month = [int(s) for s in load.month_start_sec(np.array([turnover.month_index("2024-01"), turnover.month_index("2024-02")]))]
    ids = [f"m{i:02d}" for i in range(20)]   # the tied pair: the id order and the age order of the tied pair are opposite
    nodes = [(name, 1000 + i, "Llama", "u", False) for i, name in enumerate(ids)] + [("aa-young", 3000, "Llama", "u", False), ("zz-old", 2000, "Llama", "u", False)]
    links = []
    for m, start in enumerate(month):
        tied = ("zz-old", "aa-young") if m == 0 else ("zz-old",)
        for name in [*ids[:19] * 2, *tied]:
            child = f"c{m}-{len(links):03d}"
            nodes.append((child, start + 100 + len(links), "Llama", "u", False))
            links.append((name, child, "finetune"))
    net = sim_helpers.make_net(nodes, links)
    sec = net.node_sec.copy()
    ordered, moved = ladder_runs.in_arrival_order(net, sec)
    schedule = load.arrivals_like(net)
    assert list(ordered.ids[:schedule.n_roots]) == list(schedule.root_ids) and np.array_equal(moved, ordered.node_sec)
    assert {(a, b) for a, b in zip(net.ids[net.parent], net.ids[net.child])} == {(a, b) for a, b in zip(ordered.ids[ordered.parent], ordered.ids[ordered.child])}
    months = np.array([turnover.month_index("2024-01"), turnover.month_index("2024-02")])
    assert validation.top20_overlap(ordered, months)["median"] > validation.top20_overlap(net, months)["median"]   # the older one stays in the list
    one, two = ladder_runs.measure(net), ladder_runs.measure(ordered)
    for name in set(one) - {"overlap_new", "overlap_total"}:
        assert np.array_equal(one[name], two[name], equal_nan=True), name
