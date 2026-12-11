"""Tests of the aging recovery stage rq2_growth/aging_recovery.py and of the rules it applies (DELIV-04, AGE-01; D-02), plan 07-04.

The stage plants a known aging curve in networks grown by load.simulate on an observed arrival schedule and asks whether the two
estimators of the phase find it: rq2lib.ageparam.profile (tau of an exponential, nu of a power law, ESTIMATOR ageparam-1) and
rq2lib.agefit.fit (the 12-step curve of the real data, ESTIMATOR agefit-1) bin by bin. A quantity passes on an asserted seed only
when the planted value lies inside its bootstrap interval and the estimate is within TOL of it, TOL = 4 x the sample standard
deviation of the error over the calibration seeds 1 to 10, rounded up to two significant digits; the asserted seeds 101 to 103 never
set a tolerance. Bins: every asserted bin must be within its tolerance and at most one may miss its interval.

What each group proves:

- rule tests on hand rows (no simulation): the bin rule, the minimum hits per bin, the mean error and its standard error that a
  tolerance would hide, and the wording of the note.
- stage tests: the stage on the generated four-family dataset of tests/kernel_fixture.py (subprocess, HFG_DATA and HFG_RESULTS, run
  from a folder that is not the repo root): the four outputs, their layout, byte identity for one and two workers, the refusals
  (partial run without --provisional, asserted seed that is a calibration seed) and exit 3 when a tolerance is forced to zero.
- a slow recovery on a synthetic schedule of 20,000 arrivals with a planted tau and nu.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_recovery.py
"""
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hubs_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_recovery.py"
AGING = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
OUTPUTS = ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", "aging_recovery.md")
RECOVERY_COLUMNS = ["version", "setting", "seed", "role", "sim_step", "quantity", "fit", "bin", "estimator", "planted", "estimate", "lo",
                    "hi", "hits", "k_trunc", "converged", "fit_note", "n_boot", "n_boot_failed", "aging_point_id", "tol", "covered",
                    "within_tol", "passed", "setting_passed", "provisional"]
TOLERANCE_COLUMNS = ["version", "setting", "quantity", "fit", "bin", "estimator", "asserted", "reason", "n_calib", "min_hits",
                     "mean_error", "se_error", "sd_error", "tol"]
NUMBER_COLUMNS = ["stage", "version", "family", "series", "name", "value"]
FIXTURE_ARGS = ("--versions", "no_swarm", "--settings", "exp_tau120", "step_beta1", "--n-calib", "2", "--assert-seeds", "101",
                "--reps", "5")
FORBIDDEN = ("top1", "top10", "top20", "turnover", "young_share", "kmax")  # numbers names of an aging stage (D-15)


def round_up_2sf(x):
    """x rounded up to two significant digits (0.8091 -> 0.81)."""
    exponent = int(np.floor(np.log10(x))) - 1
    return float(f"{int(np.ceil(round(x / 10.0 ** exponent, 9)))}e{exponent}")


def stage_module():
    """The stage file imported as a module (no code runs: main() is behind the __main__ guard); rq2_growth is on sys.path (pytest config)."""
    import aging_recovery
    return aging_recovery


def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- hand rows
def hand_row(seed, role, quantity="tau", fit="param", bin=None, planted=120.0, estimate=120.0, lo=float("nan"), hi=float("nan"), hits=1000,
             setting="exp_tau120", estimator="ageparam-1"):
    """One raw row of the stage (the keys network_rows returns)."""
    return {"version": "no_swarm", "setting": setting, "seed": seed, "role": role, "sim_step": 0.000625, "quantity": quantity, "fit": fit,
            "bin": bin, "estimator": estimator, "planted": planted, "estimate": estimate, "lo": lo, "hi": hi, "hits": hits, "k_trunc": 100,
            "converged": True, "fit_note": "", "n_boot": 0 if role == "calibration" else 200, "n_boot_failed": 0, "aging_point_id": ""}


def judged(rows):
    mod = stage_module()
    tolerances = mod.tolerance_rows(rows)
    return mod.judge(rows, tolerances), tolerances


def expected_exit(results):
    """The exit code the written rows call for: 3 when a setting check on an asserted seed failed, else 0.

    The verdict of every (version, setting, seed) is re-derived here from the estimate, planted value, interval and tol of its asserted
    rows (the rule of the module docstring, not the stage's setting_passes), and has to agree with the setting_passed column and with
    n_checks and n_checks_passed of numbers_aging_recovery.csv. So a stage that fails (or passes) every setting regardless of its rows
    breaks the agreement.
    """
    table = read(results, "aging_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    verdicts = {}
    for key, rows in asserted.groupby(["version", "setting", "seed"]):
        within = (rows["estimate"].astype(float) - rows["planted"].astype(float)).abs() <= rows["tol"].astype(float)
        covered = (rows["lo"].astype(float) <= rows["planted"].astype(float)) & (rows["planted"].astype(float) <= rows["hi"].astype(float))
        is_bin = rows["quantity"] == "bin"
        verdicts[key] = bool(within.all() and covered[~is_bin].all() and (~covered[is_bin]).sum() <= 1)
        assert set(rows["setting_passed"]) == {str(verdicts[key])}, (key, set(rows["setting_passed"]), verdicts[key])
    numbers = read(results, "numbers_aging_recovery.csv")
    value = lambda name: int(float(numbers.loc[numbers["name"] == name, "value"].iloc[0]))
    n_passed = sum(verdicts.values())
    assert value("n_checks") == len(verdicts) > 0 and value("n_checks_passed") == n_passed, (value("n_checks"), value("n_checks_passed"), verdicts)
    return 3 if n_passed < len(verdicts) else 0


def test_step_rule_constant():
    """A setting passes with one asserted bin outside its interval, fails with two, fails with one tolerance miss."""
    mod = stage_module()
    row = lambda quantity, covered, within, role="asserted": {"quantity": quantity, "role": role, "covered": covered, "within_tol": within,
                                                                "passed": bool(within and (covered or quantity == "bin"))}
    param = row("tau", True, True)
    bins_ok = [row("bin", True, True) for _ in range(9)]
    assert mod.setting_passes([param, *bins_ok, row("bin", False, True)]) is True        # one interval miss: allowed
    assert mod.setting_passes([param, *bins_ok, row("bin", False, True), row("bin", False, True)]) is False  # two: not
    assert mod.setting_passes([param, *bins_ok, row("bin", True, False)]) is False        # a tolerance miss: never
    assert mod.setting_passes([row("tau", False, True), *bins_ok]) is False               # the parameter must be covered
    assert mod.setting_passes([row("tau", True, False), *bins_ok]) is False
    assert mod.setting_passes([param, row("bin", False, False, role="reported"), *bins_ok]) is True  # a reported row cannot fail it
    assert mod.MAX_BIN_MISSES == 1 and mod.MIN_BIN_HITS == 30


def test_thin_bin_is_reported():
    """A bin with fewer than MIN_BIN_HITS hits on one calibration seed is reported: its asserted-seed row cannot fail the setting."""
    rows = []
    for seed in (1, 2, 3, 4):
        rows.append(hand_row(seed, "calibration", "tau", "param", estimate=120.0 + (-1) ** seed))
        for b, hits in ((0, 100), (1, 100 if seed != 3 else 29)):
            rows.append(hand_row(seed, "calibration", "bin", "beta1", bin=b, planted=1.0, estimate=1.0 + 0.01 * (-1) ** seed, hits=hits,
                                 setting="exp_tau120", estimator="agefit-1"))
    rows.append(hand_row(101, "assert", "tau", "param", estimate=120.5, lo=100.0, hi=140.0))
    rows.append(hand_row(101, "assert", "bin", "beta1", bin=0, planted=1.0, estimate=1.0, lo=0.9, hi=1.1, hits=100, estimator="agefit-1"))
    rows.append(hand_row(101, "assert", "bin", "beta1", bin=1, planted=1.0, estimate=5.0, lo=0.0, hi=0.5, hits=100, estimator="agefit-1"))
    out, tolerances = judged(rows)
    by = {(r["quantity"], r["bin"], r["seed"]): r for r in out}
    assert by[("bin", 0, 101)]["role"] == "asserted" and by[("bin", 1, 101)]["role"] == "reported"
    assert by[("bin", 1, 101)]["covered"] is False and by[("bin", 1, 101)]["passed"] is None  # wildly off, reported, nothing passed or failed
    assert all(r["setting_passed"] is True for r in out if r["role"] == "asserted")
    tol = {(t["quantity"], t["bin"]): t for t in tolerances}
    assert tol[("bin", 0)]["asserted"] is True and tol[("bin", 1)]["asserted"] is False
    assert "30" in tol[("bin", 1)]["reason"] and tol[("bin", 1)]["min_hits"] == 29


def test_mean_error():
    """mean_error and se_error are the hand values; a bias below the tolerance leaves the row passed and the tolerance unchanged, and the note names it."""
    mod = stage_module()
    errors = [0.3, 0.1] * 5
    rows = [hand_row(seed, "calibration", estimate=120.0 + e) for seed, e in zip(range(1, 11), errors)]
    rows.append(hand_row(101, "assert", estimate=120.2, lo=100.0, hi=140.0))
    out, tolerances = judged(rows)
    sd = float(np.std(errors, ddof=1))
    (tol,) = [t for t in tolerances if t["quantity"] == "tau"]
    assert tol["mean_error"] == pytest.approx(0.2) and tol["sd_error"] == pytest.approx(sd)
    assert tol["se_error"] == pytest.approx(sd / math.sqrt(10)) and tol["n_calib"] == 10
    assert tol["tol"] == round_up_2sf(4 * sd) == 0.43 and tol["mean_error"] < tol["tol"]  # a bias the tolerance would hide
    (asserted,) = [r for r in out if r["role"] == "asserted"]
    assert asserted["passed"] is True and asserted["tol"] == tol["tol"] and asserted["setting_passed"] is True
    table = mod.typed_frame(out, mod.RECOVERY_COLUMNS, provisional=False)
    frame = mod.typed_frame(tolerances, mod.TOLERANCE_COLUMNS)
    args = SimpleNamespace(provisional=False, reps=200, n_calib=10, assert_seeds=[101])
    text = mod.render_note(table, frame, args)
    assert "beyond two standard errors" in text and "tau" in text and "0.6" in text and "8 in 100" in text
    assert "DELIV-04" in text and "Mistral-7B" in text and "aging_groups.csv" in text


def test_round_up_2sf_is_the_kernel_recovery_one():
    """The rounding is the one of the Phase 5 recovery (imported, not copied)."""
    import kernel_recovery
    assert stage_module().round_up_2sf is kernel_recovery.round_up_2sf
    assert stage_module().round_up_2sf(0.8091) == 0.81 and stage_module().round_up_2sf(1.1356) == 1.2


def test_fixed_settings():
    """The design constants: four settings, seeds 1 to 10 against 101 to 103, 200 replicates, a simulator called once, both estimators used."""
    mod = stage_module()
    assert mod.SETTING_NAMES == ("exp_tau120", "power_nu1", "step_beta1", "step_joint")
    assert mod.N_CALIB == 10 and mod.ASSERT_SEEDS == (101, 102, 103) and mod.TOL_SD_MULTIPLE == 4
    assert not set(mod.ASSERT_SEEDS) & set(range(1, mod.N_CALIB + 1))
    assert mod.STAGE == "aging_recovery" and mod.MIN_BIN_HITS == 30
    assert mod.PLANTED_TAU_DAYS == 120.0 and mod.PLANTED_NU == 1.0
    source = STAGE.read_text(encoding="utf-8")
    assert source.count("load.simulate(") == 1 and "load.arrivals_like(" in source
    assert "agefit.fit(" in source and "ageparam.profile(" in source and "read_aging_params(" in source
    assert "import turnover" not in source and "import sim_stats" not in source  # D-15 (tests/test_aging_guard.py walks the imports)


def test_asserted_kinds():
    """Which quantities are asserted: the planted parameter, the beta = 1 bins of the beta = 1 plants, the joint beta and bins of the joint plant."""
    mod = stage_module()
    assert mod.is_asserted_kind("exp_tau120", "param", "tau") and mod.is_asserted_kind("power_nu1", "param", "nu")
    assert mod.is_asserted_kind("exp_tau120", "beta1", "bin") and mod.is_asserted_kind("step_beta1", "beta1", "bin")
    assert mod.is_asserted_kind("step_joint", "joint", "bin") and mod.is_asserted_kind("step_joint", "joint", "beta")
    for kind in (("power_nu1", "beta1", "bin"), ("power_nu1", "joint", "bin"), ("exp_tau120", "joint", "bin"), ("exp_tau120", "joint", "beta"),
                 ("step_beta1", "joint", "bin"), ("step_joint", "beta1", "bin")):
        assert not mod.is_asserted_kind(*kind), kind


# ---------------------------------------------------------------- the stage on the generated dataset
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and the parameter files, run the aging stage for the planted step tables, then the recovery stage several ways."""
    base = tmp_path_factory.mktemp("aging_recovery")
    before = listing(REPO_RESULTS)
    data, results, _ = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    made = run(AGING, "--versions", "no_swarm", "--reps", 0, "--seeds", 0, "--provisional", data=data, results=results, cwd=elsewhere)
    assert made.returncode == 0, made.stderr
    folders = {}
    for name in ("res1", "res2", "res3", "res4", "res5"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    out = {}
    out["first"] = run(STAGE, *FIXTURE_ARGS, "--max-workers", 1, "--provisional", data=data, results=folders["res1"], cwd=elsewhere)
    out["second"] = run(STAGE, *FIXTURE_ARGS, "--max-workers", 2, "--provisional", data=data, results=folders["res2"], cwd=elsewhere)
    out["refused"] = run(STAGE, *FIXTURE_ARGS, data=data, results=folders["res3"], cwd=elsewhere)
    out["overlap"] = run(STAGE, "--versions", "no_swarm", "--n-calib", "2", "--assert-seeds", "1", "--provisional", data=data,
                         results=folders["res4"], cwd=elsewhere)
    driver = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import aging_recovery as m; m.TOL_SD_MULTIPLE = 0; "
              "sys.exit(m.main())")
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(folders["res5"]))
    out["zero"] = subprocess.run([sys.executable, "-c", driver, str(STAGE.parent), *FIXTURE_ARGS, "--max-workers", "1", "--provisional"],
                                 capture_output=True, text=True, encoding="utf-8", cwd=elsewhere, env=env)
    return SimpleNamespace(base=base, before=before, after=listing(REPO_RESULTS), data=data, **folders, **out)


def test_recovery_fixture_run(runs):
    """The provisional subset run writes the four files with calibration and asserted rows; its exit code is the one its numbers call for.

    The fixture is small, so the run may pass or fail; the exit code must be 0 exactly when every setting check passed in the numbers it
    wrote (3 otherwise). Each quantity names its estimator and the step plants carry the point id of the parameter rows they planted.
    """
    assert runs.first.returncode in (0, 3), runs.first.stderr
    assert runs.first.returncode == expected_exit(runs.res1), (runs.first.stdout, runs.first.stderr)
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).is_file(), name
    table = read(runs.res1, "aging_recovery.csv")
    assert list(table.columns) == RECOVERY_COLUMNS
    assert set(table["setting"]) == {"exp_tau120", "step_beta1"} and set(table["version"]) == {"no_swarm"}
    assert {"calibration", "asserted", "reported"} <= set(table["role"]) and set(table["role"]) <= {"calibration", "asserted", "reported"}
    assert sorted(table.loc[table["role"] == "calibration", "seed"].unique()) == ["1", "2"]
    tau = table[(table["setting"] == "exp_tau120") & (table["quantity"] == "tau")]
    assert len(tau) > 0 and set(tau["estimator"]) == {"ageparam-1"} and set(tau["planted"]) == {"120"}
    bins = table[(table["setting"] == "exp_tau120") & (table["quantity"] == "bin")]
    assert len(bins) > 0 and set(bins["estimator"]) == {"agefit-1"} and set(bins["fit"]) == {"beta1", "joint"}
    assert (table.loc[table["setting"] == "exp_tau120", "aging_point_id"] == "").all()
    step = table[table["setting"] == "step_beta1"]
    assert len(step["aging_point_id"].unique()) == 1 and step["aging_point_id"].iloc[0] != ""
    assert set(table["provisional"]) == {"True"}
    assert ((table["quantity"] == "bin") == (table["bin"] != "")).all()  # a bin index on the bin rows only
    half = table[table["sim_step"].astype(float) < 0.000625]
    assert len(half) > 0 and set(half["role"]) == {"reported"} and set(half["setting"]) == {"step_beta1"}  # the half-step rows, reported
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_tolerance_and_numbers_files(runs):
    """The tolerance table has its columns and one row per checked quantity; the numbers file is clean of the held-out names."""
    assert runs.first.returncode == expected_exit(runs.res1), runs.first.stderr
    tolerances = read(runs.res1, "aging_recovery_tolerances.csv")
    assert list(tolerances.columns) == TOLERANCE_COLUMNS and len(tolerances) > 0
    assert set(tolerances["asserted"]) <= {"True", "False"}
    numbers = read(runs.res1, "numbers_aging_recovery.csv")
    assert list(numbers.columns) == NUMBER_COLUMNS and set(numbers["stage"]) == {"aging_recovery"} and len(numbers) > 0
    for name in numbers["name"]:
        assert not any(part in name.lower() for part in FORBIDDEN), name
    text = (runs.res1 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8")
    assert "DELIV-04" in text and "provisional" in text.lower() and "\r" not in text


def test_byte_identical(runs):
    """--max-workers 1 and 2 give the same bytes in every output."""
    assert runs.first.returncode == expected_exit(runs.res1), runs.first.stderr
    assert runs.second.returncode == runs.first.returncode == expected_exit(runs.res2), runs.second.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name


def test_partial_needs_provisional(runs):
    """A subset of settings without --provisional exits 2 and writes none of the four outputs."""
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert not any((runs.res3 / "rq2" / name).exists() for name in OUTPUTS)


def test_seed_overlap_refused(runs):
    """An asserted seed that is a calibration seed (seed 1 with --n-calib 2) exits 1, naming the disjointness, and writes nothing."""
    assert runs.overlap.returncode == 1, runs.overlap.stderr
    assert "disjoint" in runs.overlap.stderr
    assert not any((runs.res4 / "rq2" / name).exists() for name in OUTPUTS)


def test_failed_row_exits_3(runs):
    """With the tolerance forced to zero through the module constant the stage writes its tables, names the failed rows and exits 3."""
    assert runs.zero.returncode == 3, runs.zero.stderr + runs.zero.stdout
    for name in OUTPUTS:
        assert (runs.res5 / "rq2" / name).is_file(), name
    assert "FAIL" in runs.zero.stdout
    table = read(runs.res5, "aging_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    assert len(asserted) > 0 and (asserted["setting_passed"] == "False").any()
    assert "failed" in (runs.res5 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8").lower()


# ---------------------------------------------------------------- recovery on a synthetic schedule
SYN_ARRIVALS, SYN_ROOTS, SYN_STRETCH = 20000, 20, 4000  # 20,000 slots one per 4,000 s span about 2.5 years
SYN_CALIB, SYN_ASSERT = (1, 2, 3, 4, 5, 6), (101,)


@pytest.mark.slow
def test_small_recovery():
    """A planted tau and nu come back within the tolerance of six calibration networks on an asserted seed; all but one of the asserted bins too."""
    import load
    from rq2lib import events
    mod = stage_module()
    base = load.synthetic_arrivals(SYN_ARRIVALS, n_roots=SYN_ROOTS, m=1)
    schedule = load.Schedule(base.root_sec, base.slot_sec * SYN_STRETCH + 1_700_000_000, base.slot_m, meta=base.meta)
    last = int(schedule.slot_sec.max())
    end = int(load.month_start_sec(load.month_of(last) + 1))
    for setting in ("exp_tau120", "power_nu1"):
        planted = {"a": 1.0, "beta": 1.0, "aging": ("exp", 120.0) if setting == "exp_tau120" else ("power", 1.0), "point_id": ""}
        rows = []
        for role, seeds in (("calibration", SYN_CALIB), ("assert", SYN_ASSERT)):
            for seed in seeds:
                spec = {"version": "synthetic", "setting": setting, "seed": seed, "role": role, "reps": 20, "step": load.SIM_STEP, "end_sec": end}
                rows += mod.network_rows(spec, schedule, planted)
        out, tolerances = judged(rows)
        asserted = [r for r in out if r["role"] == "asserted"]
        assert asserted, setting
        for r in asserted:  # the parameter is within its tolerance; the bins (tolerances from six networks are rough) all but one
            if r["quantity"] != "bin":
                assert r["within_tol"] is True, (setting, r["quantity"], r["fit"], r["bin"], r["estimate"], r["planted"], r["tol"])
        outside = [r for r in asserted if r["quantity"] == "bin" and r["within_tol"] is not True]
        assert len(outside) <= 1, [(r["bin"], r["estimate"], r["planted"], r["tol"]) for r in outside]
