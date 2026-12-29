"""Tests for the 2x2 recovery stage rq2_growth/fitness_recovery.py on the generated four-family dataset (DELIV-04 matrix part, FIT-03;
D-07, D-08, D-09, U-5), plan 06-07.

The recovery stage runs the rule fitness-rule-3 (U-5, on top of U-4): the calibration cells are M0, M1, fitness-only lognormal sigma 1, M2
and the two sigma 0.25 cells (the phi floor), M0 and M1 calibration seeds carry the kernel interval, the asserted and power seeds also
carry the 200-shuffle control (gain_shuffle_p95), the test seeds are 301 to 310, and an asserted seed is wrong when its label is neither
its plant nor an undetermined caused by the two fitness signals disagreeing (a seed undetermined because a signal is not finite is
wrong): the matrix passes when no asserted seed is wrong, and there is no 80% mark for M2 any more.

The module fixture builds the dataset of tests/fitness_fixture.py, runs the M1 null stage on it (provisional, no_swarm, 2 seeds: the
committed M1 calibration of the real run is replaced by this one), copies the result folder and runs the recovery stage in
subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a copy:
`--versions no_swarm --n-calib 2 --test-seeds 101 102 --reps 10 --provisional` with 1 and with 2 workers, the same with a fake null
whose phi band sits above every fitness cell (the separation check of T_phi must fail), a run without any null file, and a run whose
test seed is a calibration seed. The tests read the written files: the table layout, the rows per role, the interval columns, the
numbers file, the byte identity across worker counts, the refusals and the note.

The rule table itself is tested on synthetic rows through the stage's own `finish` function (imported from the file): a provisional
run writes a table that rq2lib.fitness_rule.check_rule refuses, a full run writes one that passes it with the md5 of the null it read,
and a failed separation writes none. The fixture is too small to promise that every cell is labelled as planted, so the end-to-end
tests accept exit 0 or 3 and check that the rule table exists exactly when the exit code is 0. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_recovery.py
"""
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_recovery.py"
NULL_STAGE = ROOT / "rq2_growth" / "fitness_null.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
TABLE_COLUMNS = ["version", "cell", "seed", "role", "plant", "kernel_a", "kernel_beta", "kernel_beta_lo", "kernel_beta_hi",
                 "kernel_n_boot", "fe_beta", "fe_converged", "fe_at_bound", "phi", "sd_log_eta", "n_selected", "hit_share", "gain",
                 "gain_shuffle", "gain_shuffle_p95", "phi_dedupe", "gain_dedupe", "spearman_planted", "label", "cause", "fitness", "pa", "passed", "wrong",
                 "provisional"]
OUTPUT_NAMES = ("fitness_recovery.csv", "fitness_rule.csv", "numbers_fitness_recovery.csv", "fitness_recovery.md")
CALIB = ("M0", "M1", "fitness_only_lognormal", "M2", "fitness_only_lognormal_s0.25", "M2_s0.25")
INTERVAL_CALIB = ("M0", "M1")  # the calibration cells that carry the kernel interval (their lower limits set T_kernel_beta)
ASSERTED = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2")
POWER = ("fitness_only_lognormal_s0.5", "fitness_only_lognormal_s0.25", "M2_s0.5", "M2_s0.25")
PLANT = {"M0": "M0", "M1": "M1", "fitness_only_lognormal": "fitness_only", "fitness_only_gamma2": "fitness_only", "M2": "M2",
         "fitness_only_lognormal_s0.5": "fitness_only", "fitness_only_lognormal_s0.25": "fitness_only", "M2_s0.5": "M2",
         "M2_s0.25": "M2"}
THRESHOLDS = ("phi", "gain", "kernel_beta", "fe_beta")
ARGS = ("--versions", "no_swarm", "--n-calib", 2, "--test-seeds", 101, 102, "--reps", 10, "--provisional")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")


def calibration_cause_empty(table):
    return table.loc[table["role"] == "calibration", "cause"] == ""


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(Path(folder) / "rq2" / name, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, run the null, then the recovery stage in its variants (see the module docstring)."""
    base = tmp_path_factory.mktemp("fitness_recovery")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    elsewhere = base / "elsewhere"
    folders = {name: base / name for name in ("res1", "res2", "res_fake", "res_nonull", "res_overlap")}
    shutil.copytree(results, folders["res1"])
    null = fitness_fixture.run(NULL_STAGE, "--versions", "no_swarm", "--seeds", 2, "--provisional", data=data, results=folders["res1"],
                               cwd=elsewhere)
    assert null.returncode == 0, null.stderr
    for name in ("res2", "res_fake", "res_overlap"):
        shutil.copytree(folders["res1"], folders[name])
    shutil.copytree(results, folders["res_nonull"])  # the params files only: no fitness_null.csv
    fake = pd.read_csv(folders["res_fake"] / "rq2" / "fitness_null.csv", dtype=str, keep_default_na=False)
    fake.loc[fake["reading"] == "pooled", "phi"] = "5.0"
    fake.to_csv(folders["res_fake"] / "rq2" / "fitness_null.csv", index=False, lineterminator="\n")
    out = {}
    for key, folder, args, workers in (("first", "res1", ARGS, 1), ("second", "res2", ARGS, 2), ("fake", "res_fake", ARGS, 1),
                                       ("nonull", "res_nonull", ARGS, 1)):
        out[key] = fitness_fixture.run(STAGE, *args, "--max-workers", workers, data=data, results=folders[folder], cwd=elsewhere)
    out["overlap"] = fitness_fixture.run(STAGE, "--versions", "no_swarm", "--n-calib", 2, "--test-seeds", 1, "--reps", 10, "--provisional",
                                         data=data, results=folders["res_overlap"], cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, before=before, after=listing(REPO_RESULTS), **folders, **out)


def stage_module():
    """The stage file imported as a module (its functions finish, label_row and so on), without running main."""
    spec = importlib.util.spec_from_file_location("fitness_recovery_under_test", STAGE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fitness_recovery_under_test"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the stage end to end
def test_recovery_fixture_run(runs):
    """Calibration rows for the three calibration cells, asserted rows for five cells, power rows for four, with labels and intervals."""
    assert runs.first.returncode in (0, 3), runs.first.stderr
    table = read(runs.res1, "fitness_recovery.csv")
    assert list(table.columns) == TABLE_COLUMNS
    assert set(table["provisional"]) == {"True"} and set(table["version"]) == {"no_swarm"}
    for role, cells in (("calibration", CALIB), ("asserted", ASSERTED), ("power", POWER)):
        part = table[table["role"] == role]
        assert sorted(set(part["cell"])) == sorted(cells), role
        assert len(part) == 2 * len(cells), role
        assert (part["plant"] == part["cell"].map(PLANT)).all(), role
    assert sorted(set(table.loc[table["role"] == "calibration", "seed"])) == ["1", "2"]
    assert sorted(set(table.loc[table["role"] != "calibration", "seed"])) == ["101", "102"]
    assert set(table["fe_at_bound"]) <= {"True", "False", ""}
    checked = table[table["role"] != "calibration"]
    assert (checked["label"] != "").all() and set(checked["label"]) <= {"M0", "M1", "fitness_only", "M2", "undetermined"}
    asserted = table[table["role"] == "asserted"]
    assert set(asserted["passed"]) <= {"True", "False"} and (asserted["passed"] != "").all()
    assert set(asserted["wrong"]) <= {"True", "False"} and (asserted["wrong"] != "").all()  # the U-5 flag, set on asserted rows only
    assert set(checked["cause"]) <= {"", "signals_disagree", "not_finite"} and (calibration_cause_empty(table)).all()
    assert (table.loc[table["role"] != "asserted", "wrong"] == "").all()
    fitted = checked[checked["kernel_beta"] != ""]
    assert len(fitted) > 0
    assert (fitted["kernel_n_boot"] == "10").all()  # asserted and power rows carry the two-way interval
    assert np.isfinite(pd.to_numeric(fitted["kernel_beta_lo"])).all() and np.isfinite(pd.to_numeric(fitted["kernel_beta_hi"])).all()
    calibration = table[table["role"] == "calibration"]
    with_interval = calibration[calibration["cell"].isin(INTERVAL_CALIB)]  # M0 and M1 calibration seeds: the lower limits set T_kernel_beta
    point_only = calibration[~calibration["cell"].isin(INTERVAL_CALIB)]
    assert (with_interval["kernel_n_boot"] == "10").all()
    fitted_calibration = with_interval[with_interval["kernel_beta"] != ""]
    assert len(fitted_calibration) > 0 and np.isfinite(pd.to_numeric(fitted_calibration["kernel_beta_lo"])).all()
    assert (point_only["kernel_n_boot"] == "0").all() and (point_only["kernel_beta_lo"] == "").all()  # point fits only
    assert (calibration["label"] == "").all() and (calibration["gain_shuffle_p95"] == "").all()  # calibration rows are not read by the rule
    # the 200 shuffles run for the asserted and power seeds: finite exactly where the gain is
    assert ((checked["gain_shuffle_p95"] != "") == (checked["gain"] != "")).all()
    assert (runs.res1 / "rq2" / "fitness_rule.csv").exists() == (runs.first.returncode == 0)
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_recovery_numbers(runs):
    """Four threshold rows (and separation rows) per version, fe_at_bound_share per (cell, role) and n_passed per asserted cell."""
    assert runs.first.returncode in (0, 3), runs.first.stderr
    numbers = read(runs.res1, "numbers_fitness_recovery.csv")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert set(numbers["stage"]) == {"fitness_recovery"}
    names = set(numbers.loc[numbers["version"] == "no_swarm", "name"])
    for threshold in THRESHOLDS:
        assert f"threshold_{threshold}" in names and f"separated_{threshold}" in names, threshold
        assert f"upper_share_{threshold}" in names and f"set_by_{threshold}" in names, threshold
    for role, cells in (("calibration", CALIB), ("asserted", ASSERTED), ("power", POWER)):
        for cell in cells:
            mine = numbers[(numbers["family"] == cell) & (numbers["series"] == role)]
            assert "fe_at_bound_share" in set(mine["name"]), (role, cell)
            assert float(mine.loc[mine["name"] == "n_seeds", "value"].iloc[0]) == 2.0
    for cell in ASSERTED:
        assert len(numbers[(numbers["family"] == cell) & (numbers["series"] == "asserted") & (numbers["name"] == "n_passed")]) == 1, cell
    for cell in POWER:
        assert len(numbers[(numbers["family"] == cell) & (numbers["series"] == "power") & (numbers["name"] == "share_fitness")]) == 1, cell
    run = numbers[numbers["version"] == ""].set_index("name")["value"]
    assert run["n_calib"] == "2" and run["test_seeds"] == "101;102" and run["n_boot"] == "10" and run["provisional"] == "True"
    assert run["rule_version"] == "fitness-rule-3" and run["rule_written"] in ("True", "False")
    for cell in ASSERTED:  # right / undetermined (signals disagree) / wrong per asserted cell
        mine = numbers[(numbers["family"] == cell) & (numbers["series"] == "asserted")].set_index("name")["value"]
        assert {"n_passed", "n_undetermined", "n_wrong", "pass_mark_met"} <= set(mine.index), cell
        assert int(mine["n_passed"]) + int(mine["n_undetermined"]) + int(mine["n_wrong"]) == 2, cell
        assert mine["pass_mark_met"] == str(int(mine["n_wrong"]) == 0), cell


def test_rule_written_only_on_success(runs):
    """A null whose phi band sits above the fitness cells fails the separation check: exit 3, the other tables, no rule table."""
    assert runs.fake.returncode == 3, runs.fake.stdout + runs.fake.stderr
    assert "separation" in runs.fake.stdout or "FAIL" in runs.fake.stderr
    assert not (runs.res_fake / "rq2" / "fitness_rule.csv").exists()
    for name in ("fitness_recovery.csv", "numbers_fitness_recovery.csv", "fitness_recovery.md"):
        assert (runs.res_fake / "rq2" / name).exists(), name
    numbers = read(runs.res_fake, "numbers_fitness_recovery.csv")
    row = numbers[(numbers["name"] == "separated_phi") & (numbers["version"] == "no_swarm")]
    assert list(row["value"]) == ["False"]
    assert list(numbers.loc[numbers["name"] == "rule_written", "value"]) == ["False"]


def test_seed_overlap_refused(runs):
    """A test seed that is a calibration seed exits 1 and names the seeds, and writes nothing."""
    assert runs.overlap.returncode == 1, runs.overlap.stdout + runs.overlap.stderr
    assert "disjoint" in runs.overlap.stderr
    assert not any((runs.res_overlap / "rq2" / name).exists() for name in ("fitness_recovery.csv", "fitness_rule.csv"))


def test_missing_null_refused(runs):
    """Without fitness_null.csv the stage exits 1 naming it, and writes nothing."""
    assert runs.nonull.returncode == 1, runs.nonull.stdout + runs.nonull.stderr
    assert "fitness_null.csv" in runs.nonull.stderr
    assert not any((runs.res_nonull / "rq2" / name).exists() for name in OUTPUT_NAMES)


def test_recovery_needs_provisional(runs):
    """A subset of versions without --provisional exits 2 and writes nothing (run in a copy of the null folder)."""
    work = runs.base / "partial"
    shutil.copytree(runs.res1, work, dirs_exist_ok=True)
    for name in OUTPUT_NAMES:
        (work / "rq2" / name).unlink(missing_ok=True)
    result = fitness_fixture.run(STAGE, "--versions", "no_swarm", data=runs.data, results=work, cwd=runs.base / "elsewhere")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "--provisional" in result.stderr
    assert not any((work / "rq2" / name).exists() for name in OUTPUT_NAMES)


def test_recovery_byte_identical(runs):
    """1 worker and 2 workers write the same bytes in every output (the output does not depend on the worker count)."""
    assert runs.first.returncode in (0, 3) and runs.second.returncode == runs.first.returncode, runs.second.stderr
    for name in OUTPUT_NAMES:
        one, two = runs.res1 / "rq2" / name, runs.res2 / "rq2" / name
        assert one.exists() == two.exists(), name
        if one.exists():
            assert one.read_bytes() == two.read_bytes(), name


def test_recovery_note(runs):
    """The note carries the rule text, the spurious kernel beta of the fitness-only cells, the DELIV-04 hand-off and the matched-base sentence."""
    assert runs.first.returncode in (0, 3), runs.first.stderr
    from rq2lib import fitness_rule
    text = (runs.res1 / "rq2" / "fitness_recovery.md").read_text(encoding="utf-8")
    assert fitness_rule.RULE_TEXT in text
    assert "spurious" in text and "kernel beta" in text
    assert "Phase 7" in text and "AGE-01" in text and "2×2 part of DELIV-04" in text
    assert "not applicable" in text and all(base in text for base in BASES)
    assert "fe_at_bound_share" in text or "FE bound" in text
    assert "Provisional run" in text
    assert "proves" not in text
    assert "before any real fitness number" not in text  # the research look saw real numbers earlier (D-18)
    # the amendment section of U-4 and U-5 (disclosure)
    assert "## Amendment" in text
    for part in ("fitness-rule-1", "fitness-rule-2", "fitness-rule-3", "amended twice", "ec040d3", "85455d5", "46 of 50", "8 of 12",
                 "47 of 50", "12 of 12", "7 of 10", "before the first real fitness run", "D-18", "loosens the pass mark", "not blind", "0.92 to 0.95",
                 "42% to 96%", "on the calibration networks", "one parent", "201 to 210", "301 to 310", "after seeing the misses",
                 "undetermined", "signals disagree", "fitness that was planted and not found", "power"):
        assert part in text, part


# ---------------------------------------------------------------- the rule table, on synthetic rows
SIGNAL_SETS = {  # planted label -> (kernel_beta, kernel_beta_lo, fe_beta, phi, gain, gain_shuffle_p95) of a well-behaved seed
    "M0": (0.0, -0.3, -1.0, 1e-6, 0.0, -0.001),
    "M1": (1.0, 0.9, -1.0, 1e-6, 0.0, 0.0),
    "fitness_only": (0.8, 0.6, -0.9, 0.2, 0.02, -0.01),
    "M2": (1.3, 1.1, 0.8, 0.2, 0.05, -0.02),
    "phi_only": (1.3, 1.1, 0.8, 0.2, 0.0, 0.0),                 # phi test yes, hold-out test no (the gain is below T_gain)
    "holdout_only": (1.0, 0.9, -1.0, 1e-6, 0.05, -0.02),       # hold-out test yes, phi test no
    "not_finite": (1.3, 1.1, 0.8, 0.2, float("nan"), 0.0),     # the gain is not finite: undetermined for another reason
}
WEAK_PHI = 0.05  # phi of the sigma 0.25 calibration cells: the phi floor sits here, well above the null edge and below the sigma 1 cells


def synthetic_rows(versions, calib_seeds, test_seeds, wrong=(), low_phi=(), disagree=(), holdout_only=(), not_finite=()):
    """Rows of the stage for every version (calibration) and the matrix version (asserted, power), each seed jittered a little.

    wrong is a collection of (cell, seed): that asserted seed gets the signals of an M0 net, or of an M1 net for the M0 cell (a mislabelled cell). low_phi is a collection of
    (cell, seed) of calibration rows whose phi is set to the M1 level (a fitness seed that the phi threshold misses). disagree, holdout_only
    and not_finite are collections of (cell, seed): that asserted seed gets phi yes with a hold-out no, the opposite, or a gain that is not finite.
    """
    rows = []

    def row(version, cell, role, seed, plant, with_interval, shuffled, phi=None):
        kernel_beta, kernel_lo, fe_beta, phi0, gain, shuffle = SIGNAL_SETS[plant]
        phi = phi0 if phi is None else phi
        jitter = 1 + 0.01 * (seed % 7)
        return {"version": version, "cell": cell, "seed": seed, "role": role, "plant": PLANT[cell], "kernel_a": 1.0,
                "kernel_beta": kernel_beta * jitter, "kernel_beta_lo": kernel_lo * jitter if with_interval else float("nan"),
                "kernel_beta_hi": kernel_lo * jitter + 0.2 if with_interval else float("nan"), "kernel_n_boot": 10 if with_interval else 0,
                "fe_beta": fe_beta * jitter, "fe_converged": True, "fe_at_bound": fe_beta == -1.0, "phi": phi * jitter,
                "sd_log_eta": 0.3, "n_selected": 40, "hit_share": 0.5, "gain": gain * jitter, "gain_shuffle": shuffle * jitter * 2,
                "gain_shuffle_p95": shuffle * jitter if shuffled else float("nan"),
                "phi_dedupe": phi, "gain_dedupe": gain, "spearman_planted": 0.5}

    for version in versions:
        for cell in CALIB:
            weak = cell.endswith("_s0.25")
            for s in calib_seeds:
                phi = 1e-6 if (cell, s) in low_phi else (WEAK_PHI if weak else None)
                rows.append(row(version, cell, "calibration", s, PLANT[cell], cell in INTERVAL_CALIB, False, phi))
    for role, cells in (("asserted", ASSERTED), ("power", POWER)):
        for cell in cells:
            for s in test_seeds:
                plant = ("M1" if cell == "M0" else "M0") if (cell, s) in set(wrong) else PLANT[cell]
                for kind, chosen in (("phi_only", disagree), ("holdout_only", holdout_only), ("not_finite", not_finite)):
                    if (cell, s) in set(chosen):
                        plant = kind
                rows.append(row("no_swarm", cell, role, s, plant, True, True))
    return rows


def null_frame(n=6):
    """The pooled rows of a null file as finish reads them: M1 with beta near 1 and no fitness."""
    return pd.DataFrame({"seed": np.arange(1, n + 1, dtype=float), "kernel_beta": 1.0 + 0.002 * np.arange(n), "phi": 1e-6 * (1 + 0.1 * np.arange(n)),
                         "gain": 1e-7 * np.arange(n) - 2e-7, "gain_shuffle": -1e-7 * np.arange(n)})


def args_of(provisional, n_calib=4, test_seeds=(101, 102, 103)):
    return SimpleNamespace(n_calib=n_calib, test_seeds=list(test_seeds), reps=200, provisional=provisional)


def finish(monkeypatch, tmp_path, rows, provisional, md5="0123456789abcdef0123456789abcdef", n_calib=4, test_seeds=(101, 102, 103)):
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    module = stage_module()
    code = module.finish(rows, {"no_swarm": null_frame()}, md5, ["no_swarm"], args_of(provisional, n_calib, test_seeds))
    return code, tmp_path / "rq2"


TEN = tuple(range(201, 211))


def test_stage_constants():
    """The default seeds and calibration cells of fitness-rule-3: test seeds 301 to 310, six calibration cells, and no M2 pass share."""
    from rq2lib import fitness_rule
    module = stage_module()
    assert module.TEST_SEEDS == tuple(range(301, 311)) and module.N_CALIB == 10
    assert module.CALIB_CELLS == CALIB
    assert module.ASSERTED_CELLS == ASSERTED and module.POWER_CELLS == POWER
    assert not hasattr(module, "ASSERT_SHARE")  # U-5: the M2 mark of 8 of 10 is gone; the matrix passes when no asserted seed is wrong
    assert fitness_rule.PASS_SHARE == 0.8  # the separation checks of T_phi and T_gain keep their 80%
    assert module.COLUMNS == tuple(TABLE_COLUMNS)


def test_bound_lines():
    """The note names a kernel beta threshold whose lower edge is the bound of the kernel fit (WR-04), and only that one."""
    from rq2lib import kernel
    module = stage_module()
    rows = {"full": [{"threshold": "kernel_beta", "lower_edge": -0.0047}],
            "no_swarm": [{"threshold": "kernel_beta", "lower_edge": kernel.BETA_MIN}, {"threshold": "fe_beta", "lower_edge": kernel.BETA_MIN}]}
    lines = module.bound_lines(rows)
    assert len(lines) == 2 and "no_swarm" in lines[0] and "full" not in lines[0] and lines[1] == ""
    assert "only when fitness is not found" in lines[0] and "not comparable" in lines[0]
    assert module.bound_lines({"full": rows["full"]}) == []


def test_rule_table_on_success(monkeypatch, tmp_path):
    """A full run on well-separated rows exits 0 and writes a rule table that check_rule accepts, with the null md5 and the seed counts."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, md5="a" * 32)
    assert code == 0
    rule = fitness_rule.read_rule(folder / "fitness_rule.csv")
    fitness_rule.check_rule(rule, versions=["no_swarm"])
    assert list(rule["threshold"]) == list(THRESHOLDS)
    assert set(rule["null_md5"]) == {"a" * 32} and set(rule["rule_version"]) == {"fitness-rule-3"}
    assert set(rule["cutoff"]) == {fitness_rule.CUTOFF} and set(rule["score"]) == {fitness_rule.SCORE}
    assert set(rule["min_hits"]) == {10} and set(rule["calibration_seeds"]) == {4} and set(rule["test_seeds"]) == {3}
    assert not rule["provisional"].any() and rule["separated"].all()
    phi = rule[rule["threshold"] == "phi"].iloc[0]
    assert phi["set_by"].startswith("phi_floor:") and phi["upper_share"] == 1.0
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    assert (asserted["passed"] == "True").all() and (asserted["label"] == asserted["plant"]).all()
    power = table[table["role"] == "power"]
    assert (power["passed"] == "").all() and (power["label"] != "").all()
    numbers = read(tmp_path, "numbers_fitness_recovery.csv")
    values = numbers[numbers["version"] == "no_swarm"].set_index("name")["value"]
    assert values["set_by_phi"].startswith("phi_floor:") and float(values["upper_share_phi"]) == 1.0
    assert values["set_by_gain"] == "null_edge" and values["set_by_kernel_beta"] == "midpoint"


def test_provisional_rule_refused(monkeypatch, tmp_path):
    """A provisional run that succeeds writes a rule table with provisional True, which check_rule refuses."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=True)
    assert code == 0
    rule = fitness_rule.read_rule(folder / "fitness_rule.csv")
    assert rule["provisional"].all()
    with pytest.raises(ValueError, match="provisional"):
        fitness_rule.check_rule(rule, versions=["no_swarm"])


def test_mislabelled_cell_writes_no_rule(monkeypatch, tmp_path):
    """One asserted M1 seed that reads as M0: exit 3 (M1 needs every seed), the tables, no rule table, passed False on that row only."""
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, wrong={("M1", 202)})
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 3
    assert not (folder / "fitness_rule.csv").exists()
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    failed = asserted[asserted["passed"] == "False"]
    assert list(zip(failed["cell"], failed["seed"], failed["label"])) == [("M1", "202", "M0")]
    assert list(read(tmp_path, "numbers_fitness_recovery.csv").query("name == 'rule_written'")["value"]) == ["False"]


@pytest.mark.parametrize("cell", ["M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2"])
def test_one_wrong_seed_in_any_cell_writes_no_rule(monkeypatch, tmp_path, cell):
    """No cell may have a wrong seed any more, M2 included: one wrong seed in ten is exit 3 and no rule table."""
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, wrong={(cell, 205)})
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 3 and not (folder / "fitness_rule.csv").exists()
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    assert list(zip(asserted[asserted["wrong"] == "True"]["cell"], asserted[asserted["wrong"] == "True"]["seed"])) == [(cell, "205")]


@pytest.mark.parametrize("direction", ["disagree", "holdout_only"])
def test_undetermined_m2_seeds_pass_and_write_the_rule(monkeypatch, tmp_path, direction):
    """Three of ten M2 seeds undetermined because the two fitness signals disagree (either direction): exit 0, the rule table is written,
    passed is False and wrong is False on those seeds, and the numbers file counts 7 right, 3 undetermined, 0 wrong."""
    from rq2lib import fitness_rule
    chosen = {("M2", 203), ("M2", 207), ("M2", 209)}
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, **{direction: chosen})
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 0
    fitness_rule.check_rule(fitness_rule.read_rule(folder / "fitness_rule.csv"), versions=["no_swarm"])
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    undetermined = asserted[asserted["label"] == "undetermined"]
    assert sorted(zip(undetermined["cell"], undetermined["seed"])) == [("M2", "203"), ("M2", "207"), ("M2", "209")]
    assert set(undetermined["cause"]) == {"signals_disagree"} and set(undetermined["passed"]) == {"False"} and set(undetermined["wrong"]) == {"False"}
    assert set(undetermined["fitness"]) == {""} and set(undetermined["pa"]) == {""}
    rest = asserted[asserted["label"] != "undetermined"]
    assert set(rest["passed"]) == {"True"} and set(rest["wrong"]) == {"False"} and set(rest["cause"]) == {""}
    numbers = read(tmp_path, "numbers_fitness_recovery.csv")
    mine = numbers[(numbers["series"] == "asserted") & (numbers["family"] == "M2")].set_index("name")["value"]
    assert (mine["n_passed"], mine["n_undetermined"], mine["n_wrong"], mine["pass_mark_met"]) == ("7", "3", "0", "True")
    assert list(numbers.query("name == 'rule_written'")["value"]) == ["True"]


def test_undetermined_seeds_in_every_asserted_cell_are_not_wrong(monkeypatch, tmp_path):
    """A disagreement is not a wrong label in the PA cells and the fitness-only cells either (it is a miss of the plant, not a false claim)."""
    cells = {(cell, 204) for cell in ASSERTED}
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, disagree=cells)
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 0 and (folder / "fitness_rule.csv").exists()


def test_a_not_finite_undetermined_seed_is_wrong(monkeypatch, tmp_path):
    """A seed that is undetermined because a signal is not finite is wrong: exit 3, no rule table, cause not_finite, wrong True."""
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, not_finite={("M2", 206)})
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 3 and not (folder / "fitness_rule.csv").exists()
    table = read(tmp_path, "fitness_recovery.csv")
    bad = table[(table["role"] == "asserted") & (table["wrong"] == "True")]
    assert list(zip(bad["cell"], bad["seed"], bad["label"], bad["cause"])) == [("M2", "206", "undetermined", "not_finite")]
    mine = read(tmp_path, "numbers_fitness_recovery.csv")
    mine = mine[(mine["series"] == "asserted") & (mine["family"] == "M2")].set_index("name")["value"]
    assert (mine["n_passed"], mine["n_undetermined"], mine["n_wrong"], mine["pass_mark_met"]) == ("9", "0", "1", "False")


def test_note_counts_right_undetermined_and_wrong_per_cell(monkeypatch, tmp_path):
    """The asserted-matrix table of the note shows right, undetermined (signals disagree) and wrong per cell, and says that an undetermined
    M2 seed is fitness that was planted and not found, so the M2 right-count is the power of the rule at sigma 1."""
    rows = synthetic_rows(["no_swarm"], range(1, 5), TEN, disagree={("M2", 203), ("M2", 207)}, wrong={("M1", 202)})
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, test_seeds=TEN)
    assert code == 3
    text = (folder / "fitness_recovery.md").read_text(encoding="utf-8")
    header = next(line for line in text.splitlines() if line.startswith("| cell | planted |"))
    for part in ("right", "undetermined", "wrong"):
        assert part in header, part
    m2 = next(line for line in text.splitlines() if line.startswith("| M2 | M2 |"))
    m1 = next(line for line in text.splitlines() if line.startswith("| M1 | M1 |"))
    assert "| 8 | 2 | 0 |" in m2 and "| 9 | 0 | 1 |" in m1, (m2, m1)
    assert "fitness that was planted and not found" in text and "the power of the rule at sigma 1" in text


def test_fitness_seeds_below_threshold_pass_mark(monkeypatch, tmp_path):
    """Two of ten sigma 1 fitness-only calibration seeds below T_phi still separate (80% above); three of ten do not (exit 3, no table)."""
    from rq2lib import fitness_rule
    two = synthetic_rows(["no_swarm"], range(1, 11), TEN, low_phi={("fitness_only_lognormal", 1), ("fitness_only_lognormal", 2)})
    code, folder = finish(monkeypatch, tmp_path / "two", two, provisional=False, n_calib=10, test_seeds=TEN)
    assert code == 0
    rule = fitness_rule.read_rule(folder / "fitness_rule.csv")
    assert rule.loc[rule["threshold"] == "phi", "upper_share"].iloc[0] == pytest.approx(0.8)
    three = synthetic_rows(["no_swarm"], range(1, 11), TEN, low_phi={("fitness_only_lognormal", s) for s in (1, 2, 3)})
    code, folder = finish(monkeypatch, tmp_path / "three", three, provisional=False, n_calib=10, test_seeds=TEN)
    assert code == 3 and not (folder / "fitness_rule.csv").exists()
    numbers = read(tmp_path / "three", "numbers_fitness_recovery.csv").set_index("name")["value"]
    assert numbers["separated_phi"] == "False" and float(numbers["upper_share_phi"]) == pytest.approx(0.7)


def test_threshold_not_moved_after_failed_separation(monkeypatch, tmp_path):
    """M0 calibration seeds with a gain above the M1 null edge fail the gain check: the stored threshold is still the null edge (D-08)."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    for r in rows:
        if r["role"] == "calibration" and r["cell"] == "M0":
            r["gain"] = 0.01
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False)
    assert code == 3 and not (folder / "fitness_rule.csv").exists()
    numbers = read(tmp_path, "numbers_fitness_recovery.csv").set_index("name")["value"]
    expected = fitness_rule.null_edge(null_frame()["gain"].to_numpy())
    assert float(numbers["threshold_gain"]) == pytest.approx(expected, rel=1e-7)
    assert numbers["separated_gain"] == "False" and numbers["separated_kernel_beta"] == "True"


def test_noisy_m0_phi_lifts_the_phi_threshold(monkeypatch, tmp_path):
    """T_phi is the null edge of the M0 calibration and the M1 null seeds pooled (or the phi floor, whichever is larger): a noisy M0 phi moves it."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    for r in rows:
        if r["role"] == "calibration" and r["cell"] == "M0":
            r["phi"] = 0.06  # above the floor (0.05), below the sigma 1 fitness cells (0.2)
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False)
    numbers = read(tmp_path, "numbers_fitness_recovery.csv").set_index("name")["value"]
    m0 = np.array([r["phi"] for r in rows if r["role"] == "calibration" and r["cell"] == "M0"])
    expected = fitness_rule.null_edge(np.concatenate([m0, null_frame()["phi"].to_numpy()]))
    assert float(numbers["threshold_phi"]) == pytest.approx(expected, rel=1e-7) and expected > 0.06
    assert numbers["set_by_phi"] == "null_edge" and numbers["separated_phi"] == "True"
    assert code == 0
