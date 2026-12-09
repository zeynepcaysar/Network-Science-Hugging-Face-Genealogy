"""Tests for the 2x2 recovery stage rq2_growth/fitness_recovery.py on the generated four-family dataset (DELIV-04 matrix part, FIT-03;
D-07, D-08, D-09), plan 06-07.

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
                 "gain_shuffle", "phi_dedupe", "gain_dedupe", "spearman_planted", "label", "fitness", "pa", "passed", "provisional"]
OUTPUT_NAMES = ("fitness_recovery.csv", "fitness_rule.csv", "numbers_fitness_recovery.csv", "fitness_recovery.md")
CALIB = ("M0", "fitness_only_lognormal", "M2")
ASSERTED = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2")
POWER = ("fitness_only_lognormal_s0.5", "fitness_only_lognormal_s0.25", "M2_s0.5", "M2_s0.25")
PLANT = {"M0": "M0", "M1": "M1", "fitness_only_lognormal": "fitness_only", "fitness_only_gamma2": "fitness_only", "M2": "M2",
         "fitness_only_lognormal_s0.5": "fitness_only", "fitness_only_lognormal_s0.25": "fitness_only", "M2_s0.5": "M2",
         "M2_s0.25": "M2"}
THRESHOLDS = ("phi", "gain", "kernel_beta", "fe_beta")
ARGS = ("--versions", "no_swarm", "--n-calib", 2, "--test-seeds", 101, 102, "--reps", 10, "--provisional")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")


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
    fitted = checked[checked["kernel_beta"] != ""]
    assert len(fitted) > 0
    assert (fitted["kernel_n_boot"] == "10").all()  # asserted and power rows carry the two-way interval
    assert np.isfinite(pd.to_numeric(fitted["kernel_beta_lo"])).all() and np.isfinite(pd.to_numeric(fitted["kernel_beta_hi"])).all()
    calibration = table[table["role"] == "calibration"]
    assert (calibration["kernel_n_boot"] == "0").all() and (calibration["kernel_beta_lo"] == "").all()  # point fits only
    assert (calibration["label"] == "").all()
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
    assert run["rule_version"] == "fitness-rule-1" and run["rule_written"] in ("True", "False")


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


# ---------------------------------------------------------------- the rule table, on synthetic rows
SIGNAL_SETS = {  # planted label -> (kernel_beta, kernel_beta_lo, fe_beta, phi, gain, gain_shuffle) of a well-behaved seed
    "M0": (0.0, -0.3, -1.0, 1e-6, 0.0, -0.001),
    "M1": (1.0, 0.9, -1.0, 1e-6, 0.0, 0.0),
    "fitness_only": (0.8, 0.6, -0.9, 0.2, 0.02, -0.01),
    "M2": (1.3, 1.1, 0.8, 0.2, 0.05, -0.02),
}


def synthetic_rows(versions, calib_seeds, test_seeds, wrong=None):
    """Rows of the stage for every version (calibration) and the matrix version (asserted, power), each seed jittered a little.

    wrong = (cell, seed) gives that asserted seed the signals of an M0 net (a mislabelled cell).
    """
    rows = []

    def row(version, cell, role, seed, plant, with_interval):
        kernel_beta, kernel_lo, fe_beta, phi, gain, shuffle = SIGNAL_SETS[plant]
        jitter = 1 + 0.01 * (seed % 7)
        return {"version": version, "cell": cell, "seed": seed, "role": role, "plant": PLANT[cell], "kernel_a": 1.0,
                "kernel_beta": kernel_beta * jitter, "kernel_beta_lo": kernel_lo * jitter if with_interval else float("nan"),
                "kernel_beta_hi": kernel_lo * jitter + 0.2 if with_interval else float("nan"), "kernel_n_boot": 10 if with_interval else 0,
                "fe_beta": fe_beta * jitter, "fe_converged": True, "fe_at_bound": fe_beta == -1.0, "phi": phi * jitter,
                "sd_log_eta": 0.3, "n_selected": 40, "hit_share": 0.5, "gain": gain * jitter, "gain_shuffle": shuffle * jitter,
                "phi_dedupe": phi, "gain_dedupe": gain, "spearman_planted": 0.5}

    for version in versions:
        for cell in CALIB:
            rows += [row(version, cell, "calibration", s, PLANT[cell], False) for s in calib_seeds]
    for role, cells in (("asserted", ASSERTED), ("power", POWER)):
        for cell in cells:
            for s in test_seeds:
                plant = "M0" if wrong == (cell, s) else PLANT[cell]
                rows.append(row("no_swarm", cell, role, s, plant, True))
    return rows


def null_frame(n=6):
    """The pooled rows of a null file as finish reads them: M1 with beta near 1 and no fitness."""
    return pd.DataFrame({"seed": np.arange(1, n + 1, dtype=float), "kernel_beta": 1.0 + 0.002 * np.arange(n), "phi": 1e-6 * (1 + 0.1 * np.arange(n)),
                         "gain": 1e-7 * np.arange(n) - 2e-7, "gain_shuffle": -1e-7 * np.arange(n)})


def args_of(provisional, n_calib=4, test_seeds=(101, 102, 103)):
    return SimpleNamespace(n_calib=n_calib, test_seeds=list(test_seeds), reps=200, provisional=provisional)


def finish(monkeypatch, tmp_path, rows, provisional, md5="0123456789abcdef0123456789abcdef"):
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    module = stage_module()
    code = module.finish(rows, {"no_swarm": null_frame()}, md5, ["no_swarm"], args_of(provisional))
    return code, tmp_path / "rq2"


def test_rule_table_on_success(monkeypatch, tmp_path):
    """A full run on well-separated rows exits 0 and writes a rule table that check_rule accepts, with the null md5 and the seed counts."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False, md5="a" * 32)
    assert code == 0
    rule = fitness_rule.read_rule(folder / "fitness_rule.csv")
    fitness_rule.check_rule(rule, versions=["no_swarm"])
    assert list(rule["threshold"]) == list(THRESHOLDS)
    assert set(rule["null_md5"]) == {"a" * 32} and set(rule["rule_version"]) == {fitness_rule.RULE_VERSION}
    assert set(rule["cutoff"]) == {fitness_rule.CUTOFF} and set(rule["score"]) == {fitness_rule.SCORE}
    assert set(rule["min_hits"]) == {10} and set(rule["calibration_seeds"]) == {4} and set(rule["test_seeds"]) == {3}
    assert not rule["provisional"].any() and rule["separated"].all()
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    assert (asserted["passed"] == "True").all() and (asserted["label"] == asserted["plant"]).all()
    power = table[table["role"] == "power"]
    assert (power["passed"] == "").all() and (power["label"] != "").all()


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
    """One asserted seed that reads as M0 although M1 was planted: exit 3, the tables, no rule table, passed False on that row only."""
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103), wrong=("M1", 102))
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False)
    assert code == 3
    assert not (folder / "fitness_rule.csv").exists()
    table = read(tmp_path, "fitness_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    failed = asserted[asserted["passed"] == "False"]
    assert list(zip(failed["cell"], failed["seed"], failed["label"])) == [("M1", "102", "M0")]
    assert list(read(tmp_path, "numbers_fitness_recovery.csv").query("name == 'rule_written'")["value"]) == ["False"]


def test_threshold_not_moved_after_failed_separation(monkeypatch, tmp_path):
    """M0 calibration seeds with phi above the M1 null edge fail the phi check: the stored threshold is still the null edge (D-08)."""
    from rq2lib import fitness_rule
    rows = synthetic_rows(["no_swarm"], range(1, 5), (101, 102, 103))
    for r in rows:
        if r["role"] == "calibration" and r["cell"] == "M0":
            r["phi"] = 0.01
    code, folder = finish(monkeypatch, tmp_path, rows, provisional=False)
    assert code == 3 and not (folder / "fitness_rule.csv").exists()
    numbers = read(tmp_path, "numbers_fitness_recovery.csv").set_index("name")["value"]
    expected = fitness_rule.null_edge(null_frame()["phi"].to_numpy())
    assert float(numbers["threshold_phi"]) == pytest.approx(expected, rel=1e-7)
    assert numbers["separated_phi"] == "False" and numbers["separated_kernel_beta"] == "True"
