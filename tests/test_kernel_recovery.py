"""Tests of the simulator-recovery stage rq2_growth/kernel_recovery.py and of the rule it applies (SC2, KERN-04; research flag 4).

SC2 asks whether the exact estimator of the headline (truncated Poisson MLE at k_trunc plus the two-way Poisson(1) pigeonhole
bootstrap) finds the planted (a, beta) on networks that load.simulate grows on an observed arrival schedule. A recovery passes only
when two checks both hold: the planted value lies inside the bootstrap CI, and the point estimate lies within TOL of the planted
value. The CI check alone is not enough: in a world without real dependence the bootstrap CI is about 2.5 times conservative, so a
wide CI would pass a biased estimate. The point check is the sharp one. TOL is 4 x the sample standard deviation (ddof 1) of the
estimate over the calibration seeds 1..N, rounded up to two significant digits, and the asserted seeds (101, 102, 103) are disjoint
from the calibration seeds, so a seed that sets a tolerance never tests it.

What each group proves:

- test_synthetic_recovery: the same chain (net_context, row_data, fit_prepared, run, summarise) recovers M1 (a = 1) and M1' (a = 1,
  beta = 1.2) on load.synthetic_arrivals (spread over 31 months, see the constants), with both checks, on asserted seeds disjoint from the calibration seeds of the constants
  below. No real data is read.
- stage tests: the stage on the generated Qwen dataset of tests/pilot_fixture.py (subprocess, HFG_DATA and HFG_RESULTS, run from a
  folder that is not the repo root): exact outputs, byte identity of two runs, the table layouts, the numbers file and the note,
  the rule that partial runs need --provisional and that asserted seeds may not overlap the calibration seeds, and the fixed
  settings (beta inside [0.7, 1.3], one simulator).
- data tests (marked data): the committed real recovery tables hold 45 asserted rows that all passed, and one asserted row is
  reproduced exactly by a rerun.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_recovery.py
"""
import importlib.util
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pilot_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_recovery.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# Synthetic recovery. Tolerance rule: TOL = 4 x the sample standard deviation (ddof 1) of the fitted value over the calibration
# seeds SYN_TOL_SEEDS = 1..20, rounded up to two significant digits, per rule. Measured once through the chain below (load.simulate on
# the schedule of synthetic_schedule(), seed ("test_kernel_recovery", rule, seed), window from family_window(sim) to the first month
# start after the last event, truncated fit at k_trunc, all 40 fits converged and none on the bound):
#   M1  (a = 1, beta = 1):    a mean 0.9498, sd 0.1266 -> 4 sd = 0.5065 -> 0.51;  beta mean 0.9755, sd 0.0528 -> 0.2112 -> 0.22
#   M1p (a = 1, beta = 1.2):  a mean 1.0247, sd 0.1632 -> 4 sd = 0.6528 -> 0.66;  beta mean 1.2043, sd 0.0763 -> 0.3053 -> 0.31
# Neither beta mean differs from the planted value by more than 1.5 standard errors of the mean. The constants are measured, never
# tuned. Why the schedule is stretched: load.synthetic_arrivals puts every arrival one second apart, so all 4000 fall in one calendar
# month and the per-node hazard falls by a factor of 200 inside the single month factor of the model. Measured on that schedule, M1p
# beta had mean 1.304 over the same 20 seeds (planted 1.2) and the CI of a missed the planted a = 1 at seed 101 of M1 ([0.33, 0.93]).
# Spreading the same slots over 31 months (every second times 20000) lets the month factors absorb the falling hazard, as they do on
# the real schedules, and removes the bias.
SYN_ASSERT_SEEDS = (101, 102, 103)
SYN_TOL_SEEDS = tuple(range(1, 21))
SYN_SETTINGS = (("M1", 1.0, 1.0), ("M1p", 1.0, 1.2))  # (rule, a, beta)
TOL_A_SYN = {"M1": 0.51, "M1p": 0.66}
TOL_BETA_SYN = {"M1": 0.22, "M1p": 0.31}
SYN_REPS = 50
SYN_ARRIVALS, SYN_ROOTS = 4000, 20
SYN_STRETCH = 20000  # seconds per synthetic second: 3,980 slots one per 20,000 s span 31 calendar months

# written independently of the stage (not imported from it)
EXPECTED_OUTPUTS = ("kernel_recovery.csv", "kernel_recovery.md", "kernel_recovery_tolerances.csv", "numbers_kernel_recovery.csv")
RECOVERY_COLUMNS = [
    "version", "setting", "rule", "seed", "role", "a_true", "beta_true", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi",
    "k_trunc", "n_hits", "a_at_bound", "converged", "fit_note", "n_boot", "n_boot_failed", "tol_a", "tol_beta", "covered_a",
    "covered_beta", "within_tol_a", "within_tol_beta", "passed", "provisional"]
TOLERANCE_COLUMNS = ["version", "setting", "rule", "a_true", "beta_true", "n_calib", "a_mean", "a_sd", "tol_a", "beta_mean",
                     "beta_sd", "tol_beta"]
NUMBER_COLUMNS = ["stage", "version", "family", "series", "name", "value"]
FIXTURE_ARGS = ("--versions", "full", "no_swarm", "--settings", "M1_a1", "M1p_b13", "--n-calib", "3", "--assert-seeds", "101",
                "--reps", "10", "--provisional")


# ---------------------------------------------------------------- helpers
def round_up_2sf(x):
    """x rounded up to two significant digits (0.8091 -> 0.81, 1.1356 -> 1.2)."""
    exponent = int(np.floor(np.log10(x))) - 1
    return float(f"{int(np.ceil(round(x / 10.0 ** exponent, 9)))}e{exponent}")  # decimal text, so 12e-1 is exactly 1.2


def synthetic_schedule():
    """load.synthetic_arrivals(4000, n_roots=20) with every arrival second times SYN_STRETCH, so the slots span 31 months."""
    import load
    base = load.synthetic_arrivals(SYN_ARRIVALS, n_roots=SYN_ROOTS, m=1)
    return load.Schedule(base.root_sec, base.slot_sec * SYN_STRETCH, base.slot_m, meta=base.meta)


def synthetic_fit(rule, a, beta, seed, reps=0):
    """(point fit dict, summary dict or None) of one simulated synthetic network through the chain of the stage."""
    import load
    from rq2lib import bootstrap, events, exposure
    schedule = synthetic_schedule()
    options = {"a": a} if rule == "M1" else {"a": a, "beta": beta}
    sim = load.simulate(schedule, rule, seed=("test_kernel_recovery", rule, seed), **options)
    start, _ = events.family_window(sim)
    last = int(sim.t[sim.t != load.NO_TIME].max())
    end = int(load.month_start_sec(load.month_of(last) + 1))
    rep = events.replay(sim, start, end)
    months, bounds = exposure.month_bounds(start, end)
    ctx = bootstrap.net_context(sim, rep, bounds, months, "synthetic", f"recovery:{rule}:{seed}")
    rd = bootstrap.row_data(ctx)
    assert rd["fit_note"] == "", (rule, seed, rd["fit_note"])
    point = bootstrap.point_estimate(rd)
    summary = None
    if reps:
        summary = bootstrap.summarise(rd, point, bootstrap.run(ctx, [rd], reps)[0])
    return point["fit"], summary


def run(*args, data, results, cwd):
    """Run the stage in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(STAGE), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                          cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size, mtime) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


def read(path):
    """A stage table as text cells (no NA conversion, like every table of this project)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def stage_module():
    """The stage file imported as a module, for its constants (no code runs: main() is behind the __main__ guard)."""
    spec = importlib.util.spec_from_file_location("kernel_recovery_under_test", STAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- synthetic known answers
@pytest.mark.parametrize("rule,a,beta", SYN_SETTINGS)
def test_synthetic_recovery(rule, a, beta):
    """SC2 on a synthetic schedule: the planted a and beta lie in the bootstrap CIs and the points are within the measured TOL."""
    assert not set(SYN_ASSERT_SEEDS) & set(SYN_TOL_SEEDS)  # the seeds that set the tolerances never test them
    for seed in SYN_ASSERT_SEEDS:
        fit, summary = synthetic_fit(rule, a, beta, seed, reps=SYN_REPS)
        assert fit["converged"] and not fit["a_at_bound"], (rule, seed)
        assert summary["a_lo"] <= a <= summary["a_hi"], (rule, seed, "a", a, summary["a_lo"], summary["a_hi"])
        assert summary["beta_lo"] <= beta <= summary["beta_hi"], (rule, seed, "beta", beta, summary["beta_lo"], summary["beta_hi"])
        assert abs(fit["a"] - a) <= TOL_A_SYN[rule], (rule, seed, "a", fit["a"])
        assert abs(fit["beta"] - beta) <= TOL_BETA_SYN[rule], (rule, seed, "beta", fit["beta"])


def test_round_up_2sf():
    """The rounding rule of the tolerances: up, never to nearest, to two significant digits."""
    assert round_up_2sf(0.8091) == 0.81 and round_up_2sf(1.1356) == 1.2 and round_up_2sf(0.3917) == 0.40
    assert round_up_2sf(0.0023 * 4) == 0.0092 and round_up_2sf(0.5) == 0.5 and round_up_2sf(0.0123) == 0.013
    assert TOL_A_SYN == {"M1": round_up_2sf(4 * 0.126625), "M1p": round_up_2sf(4 * 0.163210)}  # the constants follow the rule
    assert TOL_BETA_SYN == {"M1": round_up_2sf(4 * 0.052812), "M1p": round_up_2sf(4 * 0.076337)}


# ---------------------------------------------------------------- the stage on the generated Qwen dataset
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the Qwen dataset and run the stage twice (same settings) from a folder that is not the repo root."""
    base = tmp_path_factory.mktemp("kernel_recovery")
    before = listing(REPO_RESULTS)
    data, expected = pilot_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res1, res2 = base / "res1", base / "res2"
    first = run(*FIXTURE_ARGS, data=data, results=res1, cwd=elsewhere)
    second = run(*FIXTURE_ARGS, data=data, results=res2, cwd=elsewhere)
    return type("Runs", (), {"base": base, "data": data, "first": first, "second": second, "res1": res1, "res2": res2,
                             "elsewhere": elsewhere, "before": before, "after": listing(REPO_RESULTS)})


def test_outputs_and_byte_identity(runs):
    """Exactly the four outputs, each byte for byte the same in two runs; nothing is written to the repo's results."""
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    for res in (runs.res1, runs.res2):
        assert sorted(p.name for p in (res / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)
    for name in EXPECTED_OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before


def test_recovery_table_layout(runs):
    """One row per (version, setting, seed, role): 2 versions x 2 settings x (3 calibration + 1 asserted); booleans are text."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1 / "rq2" / "kernel_recovery.csv")
    assert list(table.columns) == RECOVERY_COLUMNS
    assert len(table) == 2 * 2 * 4
    keys = list(zip(table.version, table.setting, table.seed, table.role))
    assert len(keys) == len(set(keys))
    assert set(table.version) == {"full", "no_swarm"} and set(table.setting) == {"M1_a1", "M1p_b13"}
    assert sorted(set(table.role)) == ["assert", "calibration"]
    assert sorted(table[table.role == "calibration"].seed.unique()) == ["1", "2", "3"]
    assert sorted(table[table.role == "assert"].seed.unique()) == ["101"]
    assert set(table.provisional) == {"True"}
    planted = {"M1_a1": ("M1", "1", "1"), "M1p_b13": ("M1p", "1", "1.3")}
    for setting, (rule, a, beta) in planted.items():
        rows = table[table.setting == setting]
        assert set(rows.rule) == {rule} and set(rows.a_true) == {a} and set(rows.beta_true) == {beta}
    asserted = table[table.role == "assert"]
    for column in ("covered_a", "covered_beta", "within_tol_a", "within_tol_beta", "passed"):
        assert set(asserted[column]) <= {"True", "False"}, column
    for column in ("a_at_bound", "converged"):
        assert set(table[column]) <= {"True", "False"}, column
    # the 600-arrival fixture is too small for M1' with beta 1.3 (the network condenses, fewer than 5 non-thin classes): such a row is
    # kept with its fit_note, no estimate and no replicates, and cannot pass; M1 with a = 1 is fitted in every run
    fitted = asserted.fit_note == ""
    assert fitted.any() and (asserted[fitted].n_boot == "10").all() and (asserted[~fitted].n_boot == "0").all()
    assert (asserted[~fitted].passed == "False").all() and (asserted[~fitted].a == "").all()
    assert (table[table.setting == "M1_a1"].fit_note == "").all()
    assert (table[table.role == "calibration"].n_boot == "0").all()
    expected_pass = (asserted.covered_a == "True") & (asserted.covered_beta == "True") & (asserted.within_tol_a == "True") & (
        asserted.within_tol_beta == "True")
    assert ((asserted.passed == "True") == expected_pass).all()  # passed is exactly the four checks together
    calibration = table[table.role == "calibration"]
    for column in ("a_lo", "a_hi", "beta_lo", "beta_hi", "covered_a", "covered_beta", "within_tol_a", "within_tol_beta", "passed"):
        assert set(calibration[column]) == {""}, column  # calibration seeds run the point fit only and assert nothing


def test_tolerance_table(runs):
    """One row per (version, setting): the calibration mean, sd and TOL = 4 sd rounded up to two significant digits."""
    assert runs.first.returncode == 0, runs.first.stderr
    tolerances = read(runs.res1 / "rq2" / "kernel_recovery_tolerances.csv")
    table = read(runs.res1 / "rq2" / "kernel_recovery.csv")
    assert list(tolerances.columns) == TOLERANCE_COLUMNS
    assert len(tolerances) == 4
    assert sorted(zip(tolerances.version, tolerances.setting)) == sorted(
        (v, s) for v in ("full", "no_swarm") for s in ("M1_a1", "M1p_b13"))
    for _, row in tolerances.iterrows():
        mine = table[(table.version == row.version) & (table.setting == row.setting) & (table.role == "calibration")]
        for name in ("a", "beta"):
            values = pd.to_numeric(mine[name]).dropna().to_numpy()
            assert int(row.n_calib) == len(values)
            if len(values) < 2:  # no tolerance without two calibration estimates (M1' with beta 1.3 on the small fixture)
                assert row.setting == "M1p_b13" and row[f"{name}_sd"] == "" and row[f"tol_{name}"] == ""
                continue
            assert len(values) == 3
            sd = float(np.std(values, ddof=1))
            assert float(row[f"{name}_sd"]) == pytest.approx(sd, rel=1e-6)
            assert float(row[f"{name}_mean"]) == pytest.approx(float(np.mean(values)), rel=1e-6)
            assert float(row[f"tol_{name}"]) == pytest.approx(round_up_2sf(4 * sd), rel=1e-6)
        asserted = table[(table.version == row.version) & (table.setting == row.setting) & (table.role == "assert")]
        assert (asserted.tol_a == row.tol_a).all() and (asserted.tol_beta == row.tol_beta).all()


def test_numbers_and_note(runs):
    """The numbers file counts asserted and passed rows per version and setting; the note states SC2 in words."""
    assert runs.first.returncode == 0, runs.first.stderr
    numbers = read(runs.res1 / "rq2" / "numbers_kernel_recovery.csv")
    table = read(runs.res1 / "rq2" / "kernel_recovery.csv")
    assert list(numbers.columns) == NUMBER_COLUMNS and (numbers.stage == "kernel_recovery").all()
    for version in ("full", "no_swarm"):
        for setting in ("M1_a1", "M1p_b13"):
            mine = table[(table.version == version) & (table.setting == setting) & (table.role == "assert")]
            rows = numbers[(numbers.version == version) & (numbers.series == setting)].set_index("name").value
            assert rows["n_assert"] == str(len(mine)) == "1"
            assert rows["n_passed"] == str(int((mine.passed == "True").sum()))
        total = numbers[(numbers.version == version) & (numbers.series == "")].set_index("name").value
        mine = table[(table.version == version) & (table.role == "assert")]
        assert total["n_assert"] == str(len(mine)) and total["n_passed"] == str(int((mine.passed == "True").sum()))
    text = (runs.res1 / "rq2" / "kernel_recovery.md").read_text(encoding="utf-8")
    assert "observed arrival" in text and "not under real dependence" in text
    assert "[0.7, 1.3]" in text and "101" in text and "provisional" in text.lower()
    assert "\r" not in text


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a subset of settings or fewer replicates without --provisional exit 2 and write nothing."""
    for extra in (("--settings", "M1_a1"), ("--versions", "full"), ("--n-calib", "3"), ("--assert-seeds", "101"), ("--reps", "10")):
        results = tmp_path / ("res_" + "_".join(extra))
        done = run(*extra, data=runs.data, results=results, cwd=runs.elsewhere)
        assert done.returncode == 2, (extra, done.stderr)
        assert "error:" in done.stderr and "--provisional" in done.stderr and "usage:" not in done.stderr
        assert not any(p.is_file() for p in results.rglob("*"))


def test_asserted_seeds_must_be_disjoint(runs, tmp_path):
    """Research flag 4: a seed that sets a tolerance is never asserted; an overlap stops the run before anything is written."""
    results = tmp_path / "res"
    done = run("--n-calib", "3", "--assert-seeds", "2", "--provisional", data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode != 0
    assert "disjoint" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


def test_fixed_settings():
    """The settings of the design: five of them, beta inside [0.7, 1.3] (beta >= 1.5 condenses the network), asserted seeds 101..103
    disjoint from the calibration seeds 1..10, and one simulator (load.simulate on load.arrivals_like) in the stage source."""
    stage = stage_module()
    assert [s[0] for s in stage.RECOVERY_SETTINGS] == ["M1_a1", "M1_a3", "M1p_b07", "M1p_b13", "M1p_a02"]
    for setting, rule, a, beta in stage.RECOVERY_SETTINGS:
        assert rule in ("M1", "M1p") and a > 0 and 0.7 <= beta <= 1.3, setting
        assert rule == "M1p" or beta == 1.0
    assert dict((s[0], (s[2], s[3])) for s in stage.RECOVERY_SETTINGS) == {
        "M1_a1": (1.0, 1.0), "M1_a3": (3.0, 1.0), "M1p_b07": (1.0, 0.7), "M1p_b13": (1.0, 1.3), "M1p_a02": (0.2, 1.0)}
    assert stage.ASSERT_SEEDS == (101, 102, 103) and stage.N_CALIB == 10 and stage.TOL_SD_MULTIPLE == 4
    assert not set(stage.ASSERT_SEEDS) & set(range(1, stage.N_CALIB + 1))
    source = STAGE.read_text(encoding="utf-8")
    assert source.count("load.simulate(") == 1 and "load.arrivals_like(" in source
    assert "def simulate(" not in source and "random_recursive_tree" not in source and "price_tree" not in source


# ---------------------------------------------------------------- the committed real recovery results
def committed(name):
    """The text of results/rq2/<name> as committed at HEAD, read as a git blob (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout.decode("utf-8")


def committed_frame(name):
    """A committed table as text cells (no NA conversion)."""
    return pd.read_csv(StringIO(committed(name)), dtype=str, keep_default_na=False)


@pytest.mark.data
def test_committed_recovery_passes():
    """SC2 on the real arrival schedules: 3 versions x 5 settings x 3 asserted seeds, every one passed both checks; 15 tolerances."""
    table = committed_frame("kernel_recovery.csv")
    assert list(table.columns) == RECOVERY_COLUMNS
    assert set(table.provisional) == {"False"}
    asserted = table[table.role == "assert"]
    assert len(asserted) == 45
    expected = {(v, s, seed) for v in ("full", "no_swarm", "quant_collapsed")
                for s in ("M1_a1", "M1_a3", "M1p_b07", "M1p_b13", "M1p_a02") for seed in ("101", "102", "103")}
    assert set(zip(asserted.version, asserted.setting, asserted.seed)) == expected
    assert (asserted.passed == "True").all(), asserted.loc[asserted.passed != "True", ["version", "setting", "seed"]].values.tolist()
    for column in ("covered_a", "covered_beta", "within_tol_a", "within_tol_beta"):
        assert (asserted[column] == "True").all(), column
    calibration = table[table.role == "calibration"]
    assert len(calibration) == 150 and sorted(calibration.seed.unique(), key=int) == [str(i) for i in range(1, 11)]
    assert not set(asserted.seed) & set(calibration.seed)  # research flag 4: disjoint seeds
    assert (pd.to_numeric(table.beta_true).between(0.7, 1.3)).all()
    tolerances = committed_frame("kernel_recovery_tolerances.csv")
    assert list(tolerances.columns) == TOLERANCE_COLUMNS and len(tolerances) == 15
    assert (pd.to_numeric(tolerances.tol_a) > 0).all() and (pd.to_numeric(tolerances.tol_beta) > 0).all()
    assert (tolerances.n_calib == "10").all()
    text = committed("kernel_recovery.md")
    assert "observed arrival" in text and "45 of 45" in text


@pytest.mark.data
@pytest.mark.slow
def test_recovery_reproduces_one(tmp_path):
    """T-05-17: one asserted run (no_swarm, M1_a1, seed 101) rerun alone gives the committed estimates, limits and k_trunc."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    done = subprocess.run([sys.executable, str(STAGE), "--versions", "no_swarm", "--settings", "M1_a1", "--n-calib", "2",
                           "--assert-seeds", "101", "--provisional"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                          env={**env, "HFG_RESULTS": str(tmp_path)})
    assert done.returncode == 0, done.stderr
    fresh = read(tmp_path / "rq2" / "kernel_recovery.csv")
    old = committed_frame("kernel_recovery.csv")
    key = lambda t: t[(t.version == "no_swarm") & (t.setting == "M1_a1") & (t.seed == "101") & (t.role == "assert")]
    new_row, old_row = key(fresh).iloc[0], key(old).iloc[0]
    for column in ("a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi"):
        assert np.isclose(float(new_row[column]), float(old_row[column]), rtol=1e-9, atol=0), column
    assert new_row.k_trunc == old_row.k_trunc and new_row.n_hits == old_row.n_hits
