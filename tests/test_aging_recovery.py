"""Tests of the aging recovery stage rq2_growth/aging_recovery.py and of the rules it applies (DELIV-04, AGE-01; D-02), plan 07-04.

The stage plants a known aging curve in networks grown by load.simulate on an observed arrival schedule and asks whether the two
estimators of the phase find it: rq2lib.ageparam.profile (tau of an exponential, nu of a power law, ESTIMATOR ageparam-1) and
rq2lib.agefit.fit (the 12-step curve of the real data, ESTIMATOR agefit-1) bin by bin. A quantity passes on an asserted seed only
when the planted value lies inside its bootstrap interval and the estimate is within TOL of it, TOL = 4 x the sample standard
deviation of the error over the calibration seeds 1 to 10, rounded up to two significant digits; the asserted seeds 101 to 103 never
set a tolerance. The stage is judged on counts: no quantity flagged by the family-wise bias guard, tolerance misses and interval misses
each at most the 97.5% binomial bound of their number of checks.

What each group proves:

- rule tests on hand rows (no simulation): the exact target of every step bin, the minimum hits per bin, the bias guard and its
  critical value, the count bounds, the row verdicts that follow the stage's verdict, and the wording of the note.
- stage tests: the stage on the generated four-family dataset of tests/kernel_fixture.py (subprocess, HFG_DATA and HFG_RESULTS, run
  from a folder that is not the repo root): the four outputs, their layout, byte identity for one and two workers, the refusals
  (partial run without --provisional, asserted seed that is a calibration seed) and exit 3 when a tolerance is forced to zero.
- a slow recovery on a synthetic schedule of 20,000 arrivals with a planted tau and nu, grown with exact draws and judged by the stage's own
  count rule (TWR-01), with the old target as the negative control.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_recovery.py
"""
import importlib.util
import math
import os
import re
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
                    "within_tol", "passed", "stage_passed", "provisional", "bin_average"]
TOLERANCE_COLUMNS = ["version", "setting", "quantity", "fit", "bin", "estimator", "asserted", "reason", "n_calib", "min_hits",
                     "mean_error", "se_error", "sd_error", "tol", "bias_t", "bias_crit", "bias_ok"]
NUMBER_COLUMNS = ["stage", "version", "family", "series", "name", "value"]
FIXTURE_ARGS = ("--versions", "no_swarm", "--settings", "exp_tau120", "step_beta1", "--n-calib", "2", "--assert-seeds", "101",
                "--reps", "5")
FORBIDDEN = ("top1", "top10", "top20", "turnover", "young_share", "kmax")  # numbers names of an aging stage (D-15)
MONTH_BIAS_FILE = "numbers_aging_month_bias.csv"
# sentinel values of the month-bias file of the fixture: none of them is a value of the committed file (largest committed shift 6.6%,
# largest share of the half-width 22%), so a note that quotes them read the fixture's file and not the repo's
MONTH_BIAS = {("no_swarm", "joint"): {"max_abs_shift_young": 0.0733, "max_abs_shift": 0.0733, "max_shift_over_half_width": 0.3141,
                                      "a_rel_shift": -0.0123, "beta_shift": 0.0456},
              ("no_swarm", "beta1"): {"max_abs_shift_young": 0.0644, "max_abs_shift": 0.0644, "max_shift_over_half_width": 0.2718,
                                      "a_rel_shift": -0.0321, "beta_shift": 0.0}}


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
             setting="exp_tau120", estimator="ageparam-1", sim_step=0.000625, bin_average=float("nan")):
    """One raw row of the stage (the keys network_rows returns)."""
    return {"version": "no_swarm", "setting": setting, "seed": seed, "role": role, "sim_step": sim_step, "quantity": quantity, "fit": fit,
            "bin": bin, "estimator": estimator, "planted": planted, "estimate": estimate, "lo": lo, "hi": hi, "hits": hits, "k_trunc": 100,
            "converged": True, "fit_note": "", "n_boot": 0 if role in ("calibration", "default_step") else 200, "n_boot_failed": 0,
            "aging_point_id": "", "bin_average": bin_average}


def judged(rows):
    mod = stage_module()
    tolerances = mod.tolerance_rows(rows)
    return mod.judge(rows, tolerances), tolerances


def month_bias_frame(provisional=False):
    """The numbers file of the month-bias stage as text columns: the sentinel values for no_swarm, a neighbour for the other versions."""
    rows = [("aging_month_bias", "", "", "", name, value) for name, value in (("estimator", "monthbias-1"), ("n_bins", 12), ("n_young_bins", 3),
                                                                           ("provisional", provisional), ("ref_bin", 5))]
    for version in ("full", "no_swarm", "quant_collapsed"):
        for fit in ("beta1", "joint"):
            values = MONTH_BIAS.get((version, fit)) or {name: 0.1111 for name in MONTH_BIAS[("no_swarm", fit)]}
            rows += [("aging_month_bias", version, fit, "headline", name, value) for name, value in values.items()]
    from rq2lib.numbers import numbers_frame
    return numbers_frame(rows)


def write_month_bias(results):
    """Write the month-bias numbers of the fixture into rq2/ of a results root (HFG_RESULTS of the runs), the way its stage writes them."""
    folder = Path(results) / "rq2"
    folder.mkdir(parents=True, exist_ok=True)
    month_bias_frame().to_csv(folder / MONTH_BIAS_FILE, index=False, lineterminator="\n")


def smallest_count(n, p, level=0.975):
    """The smallest m with P(Binomial(n, p) <= m) >= level, found by walking up (written here, not imported from the stage)."""
    from scipy import stats
    m = 0
    while m < n and stats.binom.cdf(m, n, p) < level:
        m += 1
    return m


def expected_exit(results, tol_level=0.975):
    """The exit code the written rows call for: 3 when the stage failed on its counts, else 0.

    The verdict is re-derived here from the estimate, planted value, interval and tol of the asserted rows and from the mean error and
    standard error of the tolerance table (the rule of the module docstring, not the stage's stage_verdict): no asserted quantity beyond
    the Bonferroni limit of the guard, tolerance misses and interval misses at most their 97.5% binomial bounds. It has to agree with the
    stage_passed column, with the bias_ok column of the tolerance table, with n_checks and n_checks_passed of
    numbers_aging_recovery.csv, and with the row verdicts: a row's passed is False only for a reason the stage fails on.
    """
    from scipy import stats
    table = read(results, "aging_recovery.csv")
    tolerances = read(results, "aging_recovery_tolerances.csv")
    asserted = table[table["role"] == "asserted"]
    quantities = tolerances[tolerances["asserted"] == "True"]
    k = len(quantities)
    n_calib = int(quantities["n_calib"].astype(int).max())
    flagged = set()
    for _, t in quantities.iterrows():
        n = int(t["n_calib"])
        limit = stats.t(n - 1).isf(0.05 / (2 * k))
        se = float(t["se_error"])
        flag = not (abs(float(t["mean_error"])) <= limit * se)
        flagged |= {(t["version"], t["setting"], t["fit"], t["quantity"], t["bin"])} if flag else set()
        assert t["bias_ok"] == str(not flag), (dict(t), flag)
    within = (asserted["estimate"].astype(float) - asserted["planted"].astype(float)).abs() <= asserted["tol"].astype(float)
    covered = (asserted["lo"].astype(float) <= asserted["planted"].astype(float)) & (asserted["planted"].astype(float) <= asserted["hi"].astype(float))
    n_checks = len(asserted)
    p_tol = 2 * stats.t(n_calib - 1).sf(4)
    tol_bound = smallest_count(n_checks, p_tol, tol_level)
    interval_bound = smallest_count(n_checks, 0.05)
    passes = not flagged and int((~within).sum()) <= tol_bound and int((~covered).sum()) <= interval_bound
    assert n_checks > 0 and set(asserted["stage_passed"]) == {str(passes)}, (set(asserted["stage_passed"]), passes)
    keys = list(zip(asserted["version"], asserted["setting"], asserted["fit"], asserted["quantity"], asserted["bin"]))
    for key, w, c, passed in zip(keys, within, covered, asserted["passed"]):
        owed = key in flagged or (not w and int((~within).sum()) > tol_bound) or (not c and int((~covered).sum()) > interval_bound)
        assert passed == str(not owed), (key, w, c, passed)
    numbers = read(results, "numbers_aging_recovery.csv")
    value = lambda name: int(float(numbers.loc[numbers["name"] == name, "value"].iloc[0]))
    groups = asserted.groupby(["version", "setting", "seed"])["passed"].apply(lambda s: bool((s == "True").all()))  # a setting on one seed
    assert value("n_checks") == len(groups) and value("n_checks_passed") == int(groups.sum()), (value("n_checks"), value("n_checks_passed"))
    return 0 if passes else 3


def hand_tolerance(b, mean_error=0.0, se_error=0.1, n_calib=10, asserted=True, tol=0.2, bias_ok=True, setting="step_beta1", quantity="bin",
                   fit="beta1"):
    """One row of the tolerance table (the keys tolerance_rows returns before the guard, plus bias_ok as the guard sets it)."""
    return {"version": "no_swarm", "setting": setting, "quantity": quantity, "fit": fit, "bin": b, "estimator": "agefit-1",
            "asserted": asserted, "reason": "" if asserted else "reported: hand", "n_calib": n_calib, "min_hits": 100,
            "mean_error": mean_error, "se_error": se_error, "sd_error": se_error * math.sqrt(n_calib),
            "tol": tol if asserted else float("nan"), "bias_ok": bias_ok if asserted else None}


def assert_row(b, seed, estimate=1.0, planted=1.0, lo=0.9, hi=1.1, setting="step_beta1", quantity="bin", fit="beta1"):
    """One raw row of an asserted seed (role assert); the defaults are inside the tolerance 0.2 and the interval."""
    return hand_row(seed, "assert", quantity, fit, bin=b, planted=planted, estimate=estimate, lo=lo, hi=hi, setting=setting,
                    estimator="agefit-1")


def verdict_inputs(n_quantities, n_seeds=3, tol_misses=0, interval_misses=0, flagged=0, reported=2):
    """(rows, tolerances) for stage_verdict: n_quantities asserted quantities x n_seeds asserted seeds, the first tol_misses rows outside
    their tolerance, the last interval_misses rows outside their interval (different rows), the first `flagged` quantities flagged by the
    guard, and `reported` reported rows that are outside both (they count in nothing)."""
    tolerances = [hand_tolerance(b, bias_ok=b >= flagged) for b in range(n_quantities)]
    rows = [{"role": "asserted", "within_tol": True, "covered": True} for _ in range(n_quantities * n_seeds)]
    for r in rows[:tol_misses]:
        r["within_tol"] = False
    for r in (rows[len(rows) - interval_misses:] if interval_misses else []):
        r["covered"] = False
    rows += [{"role": "reported", "within_tol": False, "covered": False} for _ in range(reported)]
    return rows, tolerances


def syn_schedule(n_arrivals):
    """(schedule, end second) of a synthetic network: n_arrivals slots one per 4,000 s from 2023 on, 20 roots, one parent per slot."""
    import load
    base = load.synthetic_arrivals(n_arrivals, n_roots=SYN_ROOTS, m=1)
    schedule = load.Schedule(base.root_sec, base.slot_sec * SYN_STRETCH + 1_700_000_000, base.slot_m, meta=base.meta)
    return schedule, int(load.month_start_sec(load.month_of(int(schedule.slot_sec.max())) + 1))


STEP_EDGES = (0.0, 1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.0, 730.0)  # written here, the 12 age bins of the fine edges
STEP_SPEC = ("piecewise", STEP_EDGES, (6.0, 3.5, 2.2, 1.6, 1.25, 1.0, 0.8, 0.65, 0.5, 0.42, 0.35, 0.3))
SPECS = (("step_beta1", STEP_SPEC, None), ("exp_tau120", ("exp", 120.0), "tau"), ("power_nu1", ("power", 1.0), "nu"))


def calibration_spec(setting, end, seed=1, step=0):
    return {"version": "synthetic", "setting": setting, "seed": seed, "role": "calibration", "reps": 0, "step": step, "end_sec": end}


def test_bin_target_is_no_noise_fit(monkeypatch):
    """Every bin row of a step, an exponential and a power-law network has the planted value of agebias.no_noise_fit (called with the
    fit's beta, 1 or None for the joint fit, and the window start) and the old weighted bin average in bin_average; the parameter rows
    keep their planted value and have no bin_average. A target with a fit note leaves the bin rows without a planted value, with the note."""
    mod = stage_module()
    n_bins = 12
    calls = []

    def target(ctx, ages, rd, table, planted, beta, t0=None, node_mask=None):
        calls.append({"beta": beta, "t0": t0, "aging": planted["aging"], "start": int(ages["bounds"][0]), "node_mask": node_mask})
        return {"values": 100.5 + np.arange(n_bins, dtype=float), "fit_note": "", "converged": True}

    monkeypatch.setattr(mod.agebias, "no_noise_fit", target)
    monkeypatch.setattr(mod.ageparam, "bin_average", lambda kind, params, ages, weights, entry_sec, **k: 7.25 + np.arange(n_bins, dtype=float))
    schedule, end = syn_schedule(3000)
    for setting, aging, name in SPECS:
        calls.clear()
        rows = mod.network_rows(calibration_spec(setting, end), schedule, {"a": 1.0, "beta": 1.0, "aging": aging, "point_id": ""})
        assert sorted(str(c["beta"]) for c in calls) == ["1.0", "None"], (setting, calls)
        assert all(c["t0"] == c["start"] and c["aging"] == aging for c in calls)
        bins_ = [r for r in rows if r["quantity"] == "bin"]
        assert len(bins_) == 2 * 11 and all(np.isfinite(r["estimate"]) for r in bins_ if r["hits"] > 0), setting  # a bin without hits has none
        for r in bins_:
            assert r["planted"] == 100.5 + r["bin"] and r["bin_average"] == 7.25 + r["bin"], (setting, r["fit"], r["bin"])
        for r in rows:
            if r["quantity"] != "bin":
                assert np.isnan(r["bin_average"]) and r["planted"] == (120.0 if r["quantity"] == "tau" else 1.0), (setting, r["quantity"])
    monkeypatch.setattr(mod.agebias, "no_noise_fit",
                        lambda *a, **k: {"values": np.full(n_bins, np.nan), "fit_note": "the target did not converge", "converged": False})
    rows = mod.network_rows(calibration_spec("step_beta1", end), schedule, {"a": 1.0, "beta": 1.0, "aging": STEP_SPEC, "point_id": ""})
    bins_ = [r for r in rows if r["quantity"] == "bin"]
    assert bins_ and all(np.isnan(r["planted"]) and "the target did not converge" in r["fit_note"] for r in bins_)


def test_target_on_real_networks():
    """With nothing patched, the three curves on exact-draw networks give a finite target for every bin that was fitted, and the target
    differs from the weighted bin average (the month-factor bias and the wide-bin shape of the curve are in it)."""
    mod = stage_module()
    schedule, end = syn_schedule(4000)
    for setting, aging, name in SPECS:
        rows = mod.network_rows(calibration_spec(setting, end), schedule, {"a": 1.0, "beta": 1.0, "aging": aging, "point_id": ""})
        bins_ = [r for r in rows if r["quantity"] == "bin" and r["fit"] == "beta1" and r["hits"] >= 100]
        assert len(bins_) >= 4, setting
        assert all(np.isfinite(r["planted"]) and r["planted"] > 0 and np.isfinite(r["bin_average"]) for r in bins_), setting
        assert any(abs(r["planted"] / r["bin_average"] - 1) > 1e-4 for r in bins_), setting


def test_power_bins_asserted():
    """The power-law bins of the beta = 1 fit are asserted (judged against the exact target); the other six kinds are unchanged, and a
    power-law bin that is reported says why: too few hits, or the joint fit."""
    mod = stage_module()
    assert mod.ASSERTED_KINDS == frozenset({("exp_tau120", "param", "tau"), ("power_nu1", "param", "nu"), ("exp_tau120", "beta1", "bin"),
                                            ("power_nu1", "beta1", "bin"), ("step_beta1", "beta1", "bin"), ("step_joint", "joint", "beta"),
                                            ("step_joint", "joint", "bin")})
    assert mod.is_asserted_kind("power_nu1", "beta1", "bin") and not mod.is_asserted_kind("power_nu1", "joint", "bin")
    rows = []
    for seed in (1, 2, 3, 4):
        for b, hits in ((0, 100), (1, 100 if seed != 3 else 29)):
            rows.append(hand_row(seed, "calibration", "bin", "beta1", bin=b, planted=1.0, estimate=1.0 + 0.01 * (-1) ** seed, hits=hits,
                                 setting="power_nu1", estimator="agefit-1"))
            rows.append(hand_row(seed, "calibration", "bin", "joint", bin=b, planted=1.0, estimate=1.0 + 0.01 * (-1) ** seed, hits=100,
                                 setting="power_nu1", estimator="agefit-1"))
    tol = {(t["fit"], t["bin"]): t for t in mod.tolerance_rows(rows)}
    assert tol[("beta1", 0)]["asserted"] is True and tol[("beta1", 1)]["asserted"] is False and tol[("joint", 0)]["asserted"] is False
    assert "30" in tol[("beta1", 1)]["reason"] and "batch" not in tol[("beta1", 1)]["reason"]
    assert "joint" in tol[("joint", 0)]["reason"] and "batch" not in tol[("joint", 0)]["reason"]
    assert "batch" not in mod._reason("power_nu1", "joint", "bin", False) and "joint fit" in mod._reason("power_nu1", "joint", "bin", False)


def test_bias_crit_formula():
    """The critical value is t(n - 1).isf(alpha / (2 K)): 5.554 for K = 141 and 4.210 for K = 22 at n = 10; a quantity with fewer
    calibration errors uses its own degrees of freedom; a reported quantity has no bias statistic."""
    from scipy import stats
    mod = stage_module()
    assert mod.BIAS_FAMILY_ALPHA == 0.05
    for k, want in ((141, 5.554), (22, 4.210)):
        out = mod.bias_guard([hand_tolerance(b) for b in range(k)])
        assert round(out[0]["bias_crit"], 3) == want and {round(t["bias_crit"], 6) for t in out} == {round(out[0]["bias_crit"], 6)}, k
    rows = [hand_tolerance(b) for b in range(22)] + [hand_tolerance(22, n_calib=5), hand_tolerance(23, asserted=False)]
    out = mod.bias_guard(rows)  # K counts the 23 asserted rows
    assert out[22]["bias_crit"] == pytest.approx(stats.t(4).isf(0.05 / (2 * 23)))
    assert out[0]["bias_crit"] == pytest.approx(stats.t(9).isf(0.05 / (2 * 23)))
    assert out[23]["bias_ok"] is None and np.isnan(out[23]["bias_t"]) and np.isnan(out[23]["bias_crit"])
    assert mod.bias_guard([hand_tolerance(0, mean_error=0.3, se_error=0.1)], alpha=0.5)[0]["bias_t"] == pytest.approx(3.0)


def test_bias_guard_hand_rows():
    """A quantity with |mean error| at c + 0.01 standard errors is flagged (bias_ok False), at c - 0.01 it is not; a flagged quantity's rows
    all fail and so does the stage; a reported quantity has empty bias_t, bias_crit and bias_ok."""
    mod = stage_module()
    c = mod.bias_guard([hand_tolerance(b) for b in range(22)])[0]["bias_crit"]  # K = 22
    for off, flagged in ((0.01, True), (-0.01, False)):
        for sign in (1, -1):
            tolerances = [hand_tolerance(b) for b in range(21)] + [hand_tolerance(21, mean_error=sign * (c + off) * 0.1, se_error=0.1)]
            out = mod.bias_guard(tolerances)
            assert [t["bias_ok"] for t in out[:21]] == [True] * 21 and out[21]["bias_ok"] is not flagged, (off, sign)
            assert out[21]["bias_t"] == pytest.approx(sign * (c + off))
            rows = [assert_row(b, seed) for b in range(22) for seed in (101, 102, 103)]
            verdict_rows = mod.judge(rows, out)
            mine = [r for r in verdict_rows if r["bin"] == 21]
            assert [r["passed"] for r in mine] == ([False] * 3 if flagged else [True] * 3)
            assert all(r["passed"] is True for r in verdict_rows if r["bin"] != 21)  # only the flagged quantity's rows fail
            assert all(r["stage_passed"] is (not flagged) for r in verdict_rows)
            assert mod.stage_verdict(verdict_rows, out)["passes"] is (not flagged)
    reported = mod.bias_guard([hand_tolerance(0), hand_tolerance(1, mean_error=5.0, asserted=False)])[1]
    assert reported["bias_ok"] is None and np.isnan(reported["bias_t"]) and np.isnan(reported["bias_crit"])


def test_count_bound_formula():
    """count_bound(n, p) is the smallest m with P(Binomial(n, p) <= m) >= 0.975; the stage's two chances are the 4-sd tolerance's and 5%."""
    from scipy import stats
    mod = stage_module()
    p_tol = 2 * stats.t(9).sf(4)
    assert mod.tol_miss_chance() == pytest.approx(p_tol) and round(p_tol, 5) == 0.00311
    assert mod.TOL_MISS_LEVEL == 0.975 and mod.INTERVAL_MISS_LEVEL == 0.975 and mod.INTERVAL_MISS_CHANCE == 0.05
    assert (mod.count_bound(423, p_tol), mod.count_bound(423, 0.05)) == (4, 30)
    assert (mod.count_bound(22, p_tol), mod.count_bound(22, 0.05), mod.count_bound(23, 0.05), mod.count_bound(23, p_tol)) == (1, 3, 4, 1)
    assert mod.count_bound(0, 0.05) == 0
    for n, p in ((423, p_tol), (423, 0.05), (36, 0.05), (7, 0.3)):
        m = mod.count_bound(n, p, 0.975)
        assert stats.binom.cdf(m, n, p) >= 0.975 and (m == 0 or stats.binom.cdf(m - 1, n, p) < 0.975), (n, p, m)
    assert mod.count_bound(100, 0.05, 0.0) == 0 and mod.count_bound(100, 0.05, 0.5) < mod.count_bound(100, 0.05, 0.99)


def test_stage_verdict_counts():
    """141 quantities x 3 seeds: 4 tolerance misses pass and 5 fail, 30 interval misses pass and 31 fail, one guard flag fails with no
    miss; the dict names every count; a reported row counts in nothing."""
    mod = stage_module()
    want_keys = {"n_tol_checks", "n_tol_misses", "tol_miss_bound", "n_interval_checks", "n_interval_misses", "interval_miss_bound",
                 "n_asserted", "n_bias_flags", "passes"}
    for kwargs, passes in (({}, True), ({"tol_misses": 4}, True), ({"tol_misses": 5}, False), ({"interval_misses": 30}, True),
                           ({"interval_misses": 31}, False), ({"tol_misses": 4, "interval_misses": 30}, True), ({"flagged": 1}, False)):
        rows, tolerances = verdict_inputs(141, **kwargs)
        out = mod.stage_verdict(rows, tolerances)
        assert want_keys <= set(out), set(out)
        assert out["passes"] is passes, (kwargs, out)
        assert (out["n_tol_checks"], out["n_interval_checks"], out["n_asserted"]) == (423, 423, 141)
        assert (out["tol_miss_bound"], out["interval_miss_bound"]) == (4, 30)
        assert (out["n_tol_misses"], out["n_interval_misses"], out["n_bias_flags"]) == (kwargs.get("tol_misses", 0), kwargs.get("interval_misses", 0),
                                                                                       kwargs.get("flagged", 0))
    rows, tolerances = verdict_inputs(141, reported=50)
    assert mod.stage_verdict(rows, tolerances)["n_tol_checks"] == 423 and mod.stage_verdict(rows, tolerances)["passes"] is True


def test_row_passed_follows_stage():
    """judge: when the stage passes every asserted row has passed True and stage_passed True while within_tol and covered keep the misses;
    over the tolerance bound exactly the rows outside their tolerance fail (likewise for the interval); a flagged quantity's rows fail."""
    mod = stage_module()
    n_q, seeds = 12, (101, 102, 103)  # 36 checks of each kind
    tol_bound, interval_bound = smallest_count(36, 0.003110428), smallest_count(36, 0.05)
    assert (tol_bound, interval_bound) == (1, 5) and mod.count_bound(36, mod.tol_miss_chance()) == tol_bound

    def run_with(out_tol=(), out_interval=(), flagged=()):
        tolerances = [hand_tolerance(b, bias_ok=b not in flagged) for b in range(n_q)]
        rows = []
        for b in range(n_q):
            for seed in seeds:
                kw = {}
                if (b, seed) in out_tol:
                    kw["estimate"] = 2.0
                if (b, seed) in out_interval:
                    kw.update(lo=1.5, hi=2.0)
                rows.append(assert_row(b, seed, **kw))
        return mod.judge(rows, tolerances)

    keys = [(b, s) for b in range(n_q) for s in seeds]
    out = run_with(out_tol=keys[:tol_bound], out_interval=keys[-interval_bound:])  # at both bounds: the stage passes
    assert all(r["stage_passed"] is True and r["passed"] is True for r in out)
    assert sum(r["within_tol"] is False for r in out) == tol_bound and sum(r["covered"] is False for r in out) == interval_bound
    out = run_with(out_tol=keys[:tol_bound + 1])  # one over the tolerance bound
    assert all(r["stage_passed"] is False for r in out)
    assert {(r["bin"], r["seed"]) for r in out if r["passed"] is False} == set(keys[:tol_bound + 1])
    out = run_with(out_interval=keys[-(interval_bound + 1):])  # one over the interval bound
    assert all(r["stage_passed"] is False for r in out)
    assert {(r["bin"], r["seed"]) for r in out if r["passed"] is False} == set(keys[-(interval_bound + 1):])
    out = run_with(flagged=(3,))  # a flagged quantity and nothing else
    assert all(r["stage_passed"] is False for r in out)
    assert {r["bin"] for r in out if r["passed"] is False} == {3} and sum(r["passed"] is False for r in out) == 3


def test_thin_bin_is_reported():
    """A bin with fewer than MIN_BIN_HITS hits on one calibration seed is reported: its asserted-seed row cannot fail the stage."""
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
    assert all(r["stage_passed"] is True for r in out if r["role"] == "asserted")
    tol = {(t["quantity"], t["bin"]): t for t in tolerances}
    assert tol[("bin", 0)]["asserted"] is True and tol[("bin", 1)]["asserted"] is False
    assert "30" in tol[("bin", 1)]["reason"] and tol[("bin", 1)]["min_hits"] == 29
    assert tol[("bin", 1)]["bias_ok"] is None and np.isnan(tol[("bin", 1)]["bias_crit"])


# ---------------------------------------------------------------- a network without a usable estimate
def dead(row, note="no estimate: too few hits"):
    """The row of a network that gave no estimate, as network_rows writes it: planted and estimate NaN, no hits, not converged, a fit_note."""
    return {**row, "planted": float("nan"), "estimate": float("nan"), "hits": 0, "converged": False, "fit_note": note}


def exp_bin_rows(seeds, role, dead_at=(), bins=(0, 1)):
    """Raw rows of exp_tau120 bins of the beta = 1 fit (an asserted kind), one per seed and bin; the (bin, seed) in dead_at gave no estimate."""
    rows = []
    for seed in seeds:
        for b in bins:
            row = hand_row(seed, role, "bin", "beta1", bin=b, planted=1.0, estimate=1.0 + 0.01 * (-1) ** seed, lo=0.9, hi=1.1, hits=100,
                           setting="exp_tau120", estimator="agefit-1")
            rows.append(dead(row) if (b, seed) in dead_at else row)
    return rows


def test_failed_calibration_network_keeps_its_quantity_asserted():
    """A calibration network without an estimate writes bin rows with no hits and no estimate. The hits of the quantity are those of the
    rows that have an estimate: the bin stays asserted (n_calib 9, the hits of the other seeds), not reported for too few hits. A bin whose
    every calibration row failed is asserted by its kind too (its n_calib 0 is flagged by the guard), not demoted."""
    mod = stage_module()
    rows = exp_bin_rows(range(1, 11), "calibration", dead_at={(1, 4)})
    tolerances = {t["bin"]: t for t in mod.tolerance_rows(rows)}
    assert tolerances[0]["asserted"] is True and tolerances[0]["n_calib"] == 10
    assert tolerances[1]["asserted"] is True and tolerances[1]["reason"] == "" and tolerances[1]["n_calib"] == 9
    assert tolerances[1]["min_hits"] == 100 and tolerances[1]["bias_ok"] is True
    rows = exp_bin_rows(range(1, 11), "calibration", dead_at={(1, s) for s in range(1, 11)})
    bin1 = {t["bin"]: t for t in mod.tolerance_rows(rows)}[1]
    assert bin1["asserted"] is True and bin1["n_calib"] == 0 and bin1["bias_ok"] is False
    thin = exp_bin_rows(range(1, 11), "calibration")  # a thin bin among rows that have estimates is still reported
    thin[3]["hits"] = 29
    assert {t["bin"]: t for t in mod.tolerance_rows(thin)}[1]["asserted"] is False


def failing_run(role_dead="calibration", dead_at=None, n_assert=3):
    """(judged rows, tolerances) of the eleven free bins of exp_tau120 with ten calibration seeds and asserted seeds 101 to 103 (n_assert of
    them; 33 checks, so the count rule allows one tolerance miss), the (bin, seed) in dead_at without an estimate, and one reported-kind row (the joint fit of the exponential) and one default-step row,
    both without an estimate."""
    free = tuple(b for b in range(12) if b != 5)
    if dead_at is None:
        dead_at = ((1, 4),) if role_dead == "calibration" else ((1, 101),)
    rows = exp_bin_rows(range(1, 11), "calibration", dead_at if role_dead == "calibration" else (), free)
    rows += exp_bin_rows(range(101, 101 + n_assert), "assert", dead_at if role_dead == "assert" else (), free)
    rows += [dead(hand_row(1, "calibration", "bin", "joint", bin=0, setting="exp_tau120", estimator="agefit-1", hits=100)),
             dead(hand_row(1, "default_step", "bin", "beta1", bin=0, setting="exp_tau120", estimator="agefit-1", hits=100))]
    return judged(rows)


def test_a_failed_network_fails_the_stage():
    """A calibration or an asserted network without an estimate fails the stage whatever the counts say: n_unusable counts the rows of an
    asserted kind (calibration or asserted seeds, raw role assert or judged asserted and reported), passes is False, stage_passed is False
    on every asserted row and the failed asserted row itself has passed False. A reported kind and a default-step row do not count."""
    mod = stage_module()
    for role_dead in ("calibration", "assert"):
        out, tolerances = failing_run(role_dead)
        verdict = mod.stage_verdict(out, tolerances)
        assert verdict["passes"] is False, (role_dead, verdict)
        assert verdict["n_unusable"] == 1, (role_dead, verdict)
        assert (verdict["n_bias_flags"], verdict["n_tol_misses"]) == (0, 1 if role_dead == "assert" else 0), verdict
        assert {r["stage_passed"] for r in out if r["role"] == "asserted"} == {False}
        if role_dead == "assert":
            (failed,) = [r for r in out if r["role"] == "asserted" and r["seed"] == 101 and r["bin"] == 1]
            assert failed["passed"] is False
            assert all(r["passed"] is True for r in out if r["role"] == "asserted" and (r["bin"], r["seed"]) != (1, 101))
        raw = [{**r, "role": "assert" if r["role"] in ("asserted", "reported") else r["role"]} for r in out]  # the filter must match raw roles too
        assert mod.stage_verdict(raw, tolerances)["n_unusable"] == 1
    clean, tolerances = failing_run(dead_at=())
    ok = mod.stage_verdict(clean, tolerances)
    assert ok["passes"] is True and ok["n_unusable"] == 0 and ok["n_missing"] == 0


def test_a_failed_network_among_many_checks_still_fails():
    """With 141 quantities and 3 seeds a count rule that allows 4 tolerance misses and 30 interval misses must not let a failed asserted
    network through: its rows are not misses to be counted away."""
    mod = stage_module()
    rows, tolerances = verdict_inputs(141)
    for r in rows[:2]:
        r.update({"setting": "step_beta1", "fit": "beta1", "quantity": "bin", "estimate": float("nan"), "fit_note": "no estimate", "within_tol": False,
                  "covered": False, "converged": False})
    verdict = mod.stage_verdict(rows, tolerances)
    assert verdict["n_tol_misses"] == 2 <= verdict["tol_miss_bound"] and verdict["n_interval_misses"] == 2 <= verdict["interval_miss_bound"]
    assert verdict["passes"] is False and verdict["n_unusable"] == 2


def test_the_design_has_every_quantity():
    """design_keys is the asserted-kind quantities a run must have: 47 per version (tau and 11 bins, nu and 11 bins, 11 bins, the joint beta
    and 11 bins), 141 for three versions; a quantity missing from the tolerance table is counted in n_missing and fails the stage."""
    mod = stage_module()
    design = mod.design_keys(("full", "no_swarm", "quant_collapsed"), mod.SETTING_NAMES)
    assert len(design) == 141 and len({k[0] for k in design}) == 3
    assert len(mod.design_keys(("no_swarm",), ("exp_tau120",))) == 12 and len(mod.design_keys(("no_swarm",), ("step_beta1",))) == 11
    assert all(k[3] != "bin" or k[4] != 5 for k in design)  # the reference bin (30-60 days) is not a quantity
    one = mod.design_keys(("no_swarm",), ("exp_tau120",))
    tolerances = [hand_tolerance(b, setting="exp_tau120") for b in range(12) if b != 5]
    tolerances = [{**t, "quantity": "bin", "fit": "beta1"} for t in tolerances][:-1]  # eleven bins is the design minus tau; one bin less
    rows = [{"role": "asserted", "within_tol": True, "covered": True}] * 3
    verdict = mod.stage_verdict(rows, tolerances, one)
    assert verdict["n_missing"] == len(one) - len(tolerances) and verdict["passes"] is False
    full = [{"version": k[0], "setting": k[1], "fit": k[2], "quantity": k[3], "bin": None if k[4] < 0 else k[4], "asserted": True, "n_calib": 10,
             "bias_ok": True} for k in one]
    assert mod.stage_verdict(rows, full, one)["n_missing"] == 0 and mod.stage_verdict(rows, full, one)["passes"] is True


def test_note_states_the_rows_without_an_estimate():
    """The note of a run with a calibration network that gave no estimate fails the stage in its first paragraph and says how many rows had no
    usable estimate; a clean run has no such sentence."""
    mod = stage_module()
    table, tolerances, args = hand_run()
    clean = mod.render_note(table, tolerances, args, month_bias_frame())
    assert "no usable estimate" not in clean and "**Failed.**" not in clean
    table = table.copy()
    mine = table.index[(table["role"] == "calibration") & (table["setting"] == "step_beta1") & (table["seed"] == 4)]
    for name, value in (("estimate", float("nan")), ("planted", float("nan")), ("hits", 0), ("converged", False), ("fit_note", "no estimate")):
        table.loc[mine, name] = value
    text = mod.render_note(table, tolerances, args, month_bias_frame())
    assert "**Failed.**" in text and "the stage fails" in text
    assert f"{len(mine)} rows had no usable estimate" in text and "no_swarm step_beta1 seed 4" in text


def test_main_writes_the_tables_and_exits_3_for_a_network_without_an_estimate(tmp_path, monkeypatch, capsys):
    """A run in which one calibration network gave no estimate writes the four outputs (the evidence of a long run is kept), exits 3, and says
    on stderr how many rows had no usable estimate and which were the first; the note and numbers_aging_recovery.csv say the stage failed."""
    mod = stage_module()
    free = [b for b in range(12) if b != 5]
    errors = {1: 0.01, 3: -0.01}  # the two live calibration seeds: a mean error of zero, so nothing is flagged

    def fake_task(spec):
        rows = []
        for b in free:
            row = hand_row(spec["seed"], spec["role"], "bin", "beta1", bin=b, planted=1.0, estimate=1.0 + errors.get(spec["seed"], 0.0),
                           lo=0.9, hi=1.1, hits=100, setting=spec["setting"], estimator="agefit-1")
            row["version"], row["sim_step"] = spec["version"], spec["step"]
            rows.append(dead(row) if (spec["role"], spec["seed"]) == ("calibration", 2) else row)
        return rows, 0.0

    class Inline:
        """A process pool that runs the task in this process."""
        def __init__(self, max_workers=1):
            pass

        def submit(self, fn, spec):
            return SimpleNamespace(result=lambda: fake_task(spec))

        def shutdown(self, wait=True, cancel_futures=False):
            pass

    monkeypatch.setattr(mod, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(mod, "read_month_bias", lambda versions: month_bias_frame())
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["aging_recovery.py", "--versions", "no_swarm", "--settings", "step_beta1", "--n-calib", "3",
                                      "--assert-seeds", "101", "--reps", "5", "--provisional"])
    assert mod.main() == 3
    for name in OUTPUTS:
        assert (tmp_path / "rq2" / name).is_file(), name
    err = capsys.readouterr().err
    assert f"{len(free)} rows" in err and "no usable estimate" in err and "step_beta1 seed 2" in err
    numbers = read(tmp_path, "numbers_aging_recovery.csv")
    assert numbers.loc[numbers["name"] == "stage_passes", "value"].iloc[0] == "0"
    note = (tmp_path / "rq2" / "aging_recovery.md").read_text(encoding="utf-8")
    assert "**Failed.**" in note and f"{len(free)} rows had no usable estimate" in note


# ---------------------------------------------------------------- a fit or a target that did not converge
def test_target_that_did_not_converge_is_written_in_fit_note(monkeypatch):
    """agebias.no_noise_fit can return converged False with an empty fit_note (agefit.fit does so): the bin rows of that network then have
    no planted value and say "target: not converged" in fit_note, as a target that could not be fitted does. No column is added."""
    mod = stage_module()
    n_bins = 12
    monkeypatch.setattr(mod.agebias, "no_noise_fit", lambda *a, **k: {"values": 1.5 + np.arange(n_bins, dtype=float), "fit_note": "", "converged": False})
    schedule, end = syn_schedule(3000)
    rows = mod.network_rows(calibration_spec("step_beta1", end), schedule, {"a": 1.0, "beta": 1.0, "aging": STEP_SPEC, "point_id": ""})
    bins_ = [r for r in rows if r["quantity"] == "bin"]
    assert bins_ and all(np.isnan(r["planted"]) and r["fit_note"] == "target: not converged" for r in bins_)
    assert set(rows[0]) == {c for c in RECOVERY_COLUMNS if c not in ("tol", "covered", "within_tol", "passed", "stage_passed", "provisional")}
    assert not any(mod.is_usable(r) for r in bins_)
    assert mod.unusable_rows(bins_) == [r for r in bins_ if r["fit"] == "beta1"]  # step_beta1 asserts the beta = 1 fit only


def test_a_fit_that_did_not_converge_fails_the_stage():
    """converged False is recorded and gates the row: a calibration or an asserted-seed row with an estimate on the target but a fit that
    did not converge is not usable, so the stage fails (it passed before, with every asserted row on target), the asserted row has passed
    False, and the note says the fit did not converge."""
    mod = stage_module()
    free = tuple(b for b in range(12) if b != 5)
    for role, seeds, seed in (("calibration", range(1, 11), 4), ("assert", range(101, 104), 101)):
        rows = exp_bin_rows(range(1, 11), "calibration", bins=free) + exp_bin_rows(range(101, 104), "assert", bins=free)
        (target,) = [r for r in rows if r["role"] == role and r["seed"] == seed and r["bin"] == 1]
        target["converged"] = False
        out, tolerances = judged(rows)
        verdict = mod.stage_verdict(out, tolerances)
        assert verdict["count_rule_holds"] is True and verdict["n_tol_misses"] == 0 and verdict["n_interval_misses"] == 0
        assert verdict["passes"] is False and verdict["n_unusable"] == 1, (role, verdict)
        assert {r["stage_passed"] for r in out if r["role"] == "asserted"} == {False}
        if role == "assert":
            (failed,) = [r for r in out if r["role"] == "asserted" and r["seed"] == 101 and r["bin"] == 1]
            assert failed["within_tol"] is True and failed["covered"] is True and failed["passed"] is False
        (unusable,) = mod.unusable_rows(out)
        assert "did not converge" in mod.row_text(unusable)
    rows = exp_bin_rows(range(1, 11), "calibration", bins=free) + exp_bin_rows(range(101, 104), "assert", bins=free)
    out, tolerances = judged(rows)
    assert mod.stage_verdict(out, tolerances)["passes"] is True and mod.unusable_rows(out) == []
    six = [{**r, "converged": False} for r in rows if r["role"] == "assert" and r["bin"] in (0, 1)]  # six asserted rows, all on target
    assert len(six) == 6
    rows = [r for r in rows if not (r["role"] == "assert" and r["bin"] in (0, 1))] + six
    out, tolerances = judged(rows)
    assert mod.stage_verdict(out, tolerances)["passes"] is False


def test_mean_error():
    """mean_error and se_error are the hand values; a bias below the tolerance is caught by the guard, which leaves the tolerance unchanged
    and fails the row; a bias inside the guard's limit leaves the row passed."""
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
    assert tol["bias_t"] == pytest.approx(0.2 / (sd / math.sqrt(10))) and tol["bias_ok"] is False  # 6 standard errors, K = 1: limit 2.26
    (asserted,) = [r for r in out if r["role"] == "asserted"]
    assert asserted["within_tol"] is True and asserted["covered"] is True and asserted["passed"] is False and asserted["stage_passed"] is False
    rows = [hand_row(seed, "calibration", estimate=120.0 + e) for seed, e in zip(range(1, 11), [0.3, -0.1] * 5)]  # mean 0.1, se 0.0667
    rows.append(hand_row(101, "assert", estimate=120.2, lo=100.0, hi=140.0))
    out, tolerances = judged(rows)
    assert tolerances[0]["bias_ok"] is True and [r["passed"] for r in out if r["role"] == "asserted"] == [True]


def test_round_up_2sf_is_the_kernel_recovery_one():
    """The rounding is the one of the Phase 5 recovery (imported, not copied)."""
    import kernel_recovery
    assert stage_module().round_up_2sf is kernel_recovery.round_up_2sf
    assert stage_module().round_up_2sf(0.8091) == 0.81 and stage_module().round_up_2sf(1.1356) == 1.2


def test_fixed_settings():
    """The design constants: four settings, seeds 1 to 10 against 101 to 103, 200 replicates, a simulator called once, both estimators and
    the exact target used, and the rule's constants fixed in code."""
    mod = stage_module()
    assert mod.SETTING_NAMES == ("exp_tau120", "power_nu1", "step_beta1", "step_joint")
    assert mod.N_CALIB == 10 and mod.ASSERT_SEEDS == (101, 102, 103) and mod.TOL_SD_MULTIPLE == 4
    assert not set(mod.ASSERT_SEEDS) & set(range(1, mod.N_CALIB + 1))
    assert mod.STAGE == "aging_recovery" and mod.MIN_BIN_HITS == 30
    assert mod.PLANTED_TAU_DAYS == 120.0 and mod.PLANTED_NU == 1.0
    assert mod.BIAS_FAMILY_ALPHA == 0.05 and mod.TOL_MISS_LEVEL == 0.975 and mod.INTERVAL_MISS_LEVEL == 0.975
    assert not hasattr(mod, "MAX_BIN_MISSES") and not hasattr(mod, "setting_passes")
    source = STAGE.read_text(encoding="utf-8")
    assert source.count("load.simulate(") == 1 and "load.arrivals_like(" in source
    assert "agefit.fit(" in source and "ageparam.profile(" in source and "read_aging_params(" in source and "agebias.no_noise_fit(" in source
    assert "import turnover" not in source and "import sim_stats" not in source  # D-15 (tests/test_aging_guard.py walks the imports)


def test_asserted_kinds():
    """Which quantities are asserted: the planted parameter, the beta = 1 bins of the beta = 1 plants (the power law included), the joint
    beta and bins of the joint plant."""
    mod = stage_module()
    assert mod.is_asserted_kind("exp_tau120", "param", "tau") and mod.is_asserted_kind("power_nu1", "param", "nu")
    assert mod.is_asserted_kind("exp_tau120", "beta1", "bin") and mod.is_asserted_kind("step_beta1", "beta1", "bin")
    assert mod.is_asserted_kind("power_nu1", "beta1", "bin")
    assert mod.is_asserted_kind("step_joint", "joint", "bin") and mod.is_asserted_kind("step_joint", "joint", "beta")
    for kind in (("power_nu1", "joint", "bin"), ("exp_tau120", "joint", "bin"), ("exp_tau120", "joint", "beta"),
                 ("step_beta1", "joint", "bin"), ("step_joint", "beta1", "bin")):
        assert not mod.is_asserted_kind(*kind), kind


FIRST_RUN_FILES = ROOT / "tests" / "fixtures"  # the tolerance table and the asserted rows of the first recovery run, stored with a line on their source


def first_run(name):
    """A stored table of the first recovery run (tests/fixtures/first_recovery_<name>.csv) as text columns; its first lines are comments."""
    return pd.read_csv(FIRST_RUN_FILES / f"first_recovery_{name}.csv", comment="#", dtype=str, keep_default_na=False)


def test_old_target_fails_count_rule():
    """The guard and the count rule applied to the first recovery run (target: the weighted bin average) fail: the guard flags 40 of its 108
    asserted quantities, at least one in each of exp_tau120, step_beta1 and step_joint (the old target is the negative control).

    The run's tables are stored under tests/fixtures (the two files say where they come from), so the test does not need the commit."""
    mod = stage_module()
    tolerances, table = first_run("tolerances"), first_run("asserted")
    number = lambda text: float(text) if text != "" else float("nan")
    rows = [{"version": t["version"], "setting": t["setting"], "quantity": t["quantity"], "fit": t["fit"], "bin": int(t["bin"]) if t["bin"] else None,
             "asserted": t["asserted"] == "True", "n_calib": int(t["n_calib"]), "mean_error": number(t["mean_error"]),
             "se_error": number(t["se_error"]), "sd_error": number(t["sd_error"]), "tol": number(t["tol"])} for _, t in tolerances.iterrows()]
    guarded = mod.bias_guard(rows)
    flagged = [t for t in guarded if t["asserted"] and t["bias_ok"] is False]
    assert sum(t["asserted"] for t in guarded) == 108
    assert {t["setting"] for t in flagged} >= {"exp_tau120", "step_beta1", "step_joint"}
    assert len(flagged) == 40, len(flagged)
    judged_rows = [{"role": "asserted", "within_tol": w == "True", "covered": c == "True"} for w, c in zip(table["within_tol"], table["covered"])]
    verdict = mod.stage_verdict(judged_rows, guarded)
    assert verdict["passes"] is False and verdict["n_bias_flags"] == 40 and verdict["n_asserted"] == 108 and verdict["n_tol_checks"] == 324


def test_first_run_check_count():
    """The note states the tolerance part of the first rule for the first run's own checks: FIRST_RUN_TOL_CHECKS is the number of asserted
    rows of the stored first-run table (108 asserted quantities on 3 asserted seeds), one tolerance check each; the first run's commit and
    date are the constants the note names."""
    mod = stage_module()
    table, tolerances = first_run("asserted"), first_run("tolerances")
    assert len(table) == 324 == mod.FIRST_RUN_TOL_CHECKS
    assert int((tolerances["asserted"] == "True").sum()) * len(set(table["seed"])) == 324 == len(table)
    assert set(table["seed"]) == {"101", "102", "103"} and set(table["within_tol"]) <= {"True", "False"}
    assert (mod.FIRST_RUN_COMMIT, mod.FIRST_RUN_DATE) == ("46dacde", "10 Dec 2026")
    assert (1 - mod.tol_miss_chance()) ** mod.FIRST_RUN_TOL_CHECKS == pytest.approx(0.3645, abs=5e-5)  # 36%; over 423 checks it is 27%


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
    write_month_bias(results)  # the stage reads the real-data month-factor bias from its results root; the fixture writes its own
    folders = {}
    for name in ("res1", "res2", "res3", "res4", "res5", "res6", "res7"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res6"] / "rq2" / MONTH_BIAS_FILE).unlink()  # the copy without the file
    out = {}
    out["first"] = run(STAGE, *FIXTURE_ARGS, "--max-workers", 1, "--provisional", data=data, results=folders["res1"], cwd=elsewhere)
    out["second"] = run(STAGE, *FIXTURE_ARGS, "--max-workers", 2, "--provisional", data=data, results=folders["res2"], cwd=elsewhere)
    out["refused"] = run(STAGE, *FIXTURE_ARGS, data=data, results=folders["res3"], cwd=elsewhere)
    out["overlap"] = run(STAGE, "--versions", "no_swarm", "--n-calib", "2", "--assert-seeds", "1", "--provisional", data=data,
                         results=folders["res4"], cwd=elsewhere)
    out["nobias"] = run(STAGE, *FIXTURE_ARGS, "--provisional", data=data, results=folders["res6"], cwd=elsewhere)
    out["stepdiv"] = run(STAGE, "--step-divisor", 4, data=data, results=folders["res7"], cwd=elsewhere)  # every default but the step: refused
    driver = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import aging_recovery as m; m.TOL_SD_MULTIPLE = 0; m.TOL_MISS_LEVEL = 0.0; "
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
    assert {"calibration", "asserted", "reported"} <= set(table["role"]) and set(table["role"]) <= {"calibration", "asserted", "reported", "default_step"}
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
    is_bin = table["quantity"] == "bin"  # the weighted bin average sits beside the target on every bin row and only there
    assert (table.loc[is_bin, "bin_average"] != "").all() and (table.loc[~is_bin, "bin_average"] == "").all()
    asserted = table[table["role"] == "asserted"]
    assert len(asserted) > 0 and set(asserted["stage_passed"]) <= {"True", "False"} and (table.loc[table["role"] != "asserted", "stage_passed"] == "").all()
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_tolerance_and_numbers_files(runs):
    """The tolerance table has its columns and one row per checked quantity; the numbers file is clean of the held-out names."""
    assert runs.first.returncode == expected_exit(runs.res1), runs.first.stderr
    tolerances = read(runs.res1, "aging_recovery_tolerances.csv")
    assert list(tolerances.columns) == TOLERANCE_COLUMNS and len(tolerances) > 0
    assert set(tolerances["asserted"]) <= {"True", "False"}
    on, off = tolerances[tolerances["asserted"] == "True"], tolerances[tolerances["asserted"] == "False"]
    assert len(on) > 0 and set(on["bias_ok"]) <= {"True", "False"} and (on["bias_t"] != "").all() and (on["bias_crit"] != "").all()
    assert (off["bias_ok"] == "").all() and (off["bias_t"] == "").all() and (off["bias_crit"] == "").all()  # a reported quantity has no guard
    assert len(set(on["bias_crit"])) == 1  # one n_calib, so one critical value for the whole family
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
    """With the tolerance and the tolerance count bound forced to zero through the module constants the stage writes its tables, names the
    failed rows and exits 3."""
    assert runs.zero.returncode == 3, runs.zero.stderr + runs.zero.stdout
    for name in OUTPUTS:
        assert (runs.res5 / "rq2" / name).is_file(), name
    assert "FAIL" in runs.zero.stdout
    table = read(runs.res5, "aging_recovery.csv")
    asserted = table[table["role"] == "asserted"]
    assert len(asserted) > 0 and (asserted["stage_passed"] == "False").all() and (asserted["passed"] == "False").any()
    assert "failed" in (runs.res5 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8").lower()


# ---------------------------------------------------------------- --note: the note from the written tables, nothing grown
PROVISIONAL_PARAGRAPH = ("Provisional run: a subset of versions or settings, another seed split, fewer than 200 replicates or another step; the "
                         "counts below are not the committed result.\n\n")


def final_copy(runs, root, changes=None):
    """A results root with the tables of the fixture run (runs.res1) as a full run would have written them: the provisional marks switched
    to False in the table and in the numbers file; changes {numbers name: new value} edits stage-wide numbers. Returns the rq2 folder."""
    folder = Path(root) / "rq2"
    shutil.copytree(runs.res1 / "rq2", folder)
    table = read(root, "aging_recovery.csv")
    table["provisional"] = "False"
    table.to_csv(folder / "aging_recovery.csv", index=False, lineterminator="\n")
    numbers = read(root, "numbers_aging_recovery.csv")
    numbers.loc[numbers["name"] == "provisional", "value"] = "False"
    for name, value in (changes or {}).items():
        numbers.loc[(numbers["name"] == name) & (numbers["version"] == ""), "value"] = value
    numbers.to_csv(folder / "numbers_aging_recovery.csv", index=False, lineterminator="\n")
    return folder


def run_note_mode(results_root, *args):
    """aging_recovery.py --note in a subprocess with no data folder (HFG_DATA does not exist), from a folder that is not the repo root."""
    elsewhere = Path(results_root) / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    return run(STAGE, "--note", *args, data=Path(results_root) / "no-such-data", results=results_root, cwd=elsewhere)


def test_note_mode_renders_the_note_of_the_tables(runs, tmp_path):
    """--note writes aging_recovery.md from the three tables and the month-bias numbers, grows no network (no data folder) and writes nothing
    else; for the tables of a run it gives the note that run wrote, minus the paragraph that says the run was provisional. The run's
    settings are those of the numbers file: another n_boot or n_calib there is the one the note states."""
    assert runs.first.returncode in (0, 3), runs.first.stderr
    root = tmp_path / "root"
    final_copy(runs, root)
    before = listing(root)
    done = run_note_mode(root)
    assert done.returncode == 0, done.stderr
    after = listing(root)
    assert {name for name, _ in after} == {name for name, _ in before}  # no file was added or removed
    changed = [name for name, size in after if (name, size) not in before]
    assert changed == [str(Path("rq2") / "aging_recovery.md")], changed
    written = (root / "rq2" / "aging_recovery.md").read_bytes()
    original = (runs.res1 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8")
    assert PROVISIONAL_PARAGRAPH in original
    assert written == original.replace(PROVISIONAL_PARAGRAPH, "").encode("utf-8") and b"\r" not in written
    other = tmp_path / "other"
    final_copy(runs, other, {"n_boot": "777", "n_calib": "2"})
    assert run_note_mode(other).returncode == 0
    text = (other / "rq2" / "aging_recovery.md").read_text(encoding="utf-8")
    assert "bootstrap of 777 replicates" in text and "calibration seeds 1 to 2" in text
    assert "bootstrap of 5 replicates" in original


def test_note_mode_refuses_what_it_cannot_render(runs, tmp_path):
    """--note takes no other argument (exit 2); a missing table, a provisional table or numbers file, a missing month-bias file, or a numbers
    file whose stage_passes is not the verdict of the tables stops it with exit 1, names the file and writes no note."""
    root = tmp_path / "root"
    final_copy(runs, root)
    (root / "rq2" / "aging_recovery.md").unlink()
    refused = run_note_mode(root, "--reps", "3")
    assert refused.returncode == 2 and "--note" in refused.stderr and not (root / "rq2" / "aging_recovery.md").exists()
    for name in ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", MONTH_BIAS_FILE):
        folder = tmp_path / ("no_" + name)
        final_copy(runs, folder)
        (folder / "rq2" / name).unlink()
        (folder / "rq2" / "aging_recovery.md").unlink()
        done = run_note_mode(folder)
        assert done.returncode == 1 and name in done.stderr, (name, done.stderr)
        assert not (folder / "rq2" / "aging_recovery.md").exists()
    for label, name in (("table", "aging_recovery.csv"), ("numbers", "numbers_aging_recovery.csv")):
        folder = tmp_path / ("provisional_" + label)
        final_copy(runs, folder)
        (folder / "rq2" / "aging_recovery.md").unlink()
        if label == "table":
            table = read(folder, name)
            table["provisional"] = "True"
            table.to_csv(folder / "rq2" / name, index=False, lineterminator="\n")
        else:
            numbers = read(folder, name)
            numbers.loc[numbers["name"] == "provisional", "value"] = "True"
            numbers.to_csv(folder / "rq2" / name, index=False, lineterminator="\n")
        done = run_note_mode(folder)
        assert done.returncode == 1 and name in done.stderr and "provisional" in done.stderr, (label, done.stderr)
        assert not (folder / "rq2" / "aging_recovery.md").exists()
    folder = tmp_path / "disagree"
    final_copy(runs, folder, {"stage_passes": "0" if runs.first.returncode == 0 else "1"})
    (folder / "rq2" / "aging_recovery.md").unlink()
    done = run_note_mode(folder)
    assert done.returncode == 1 and "stage_passes" in done.stderr and not (folder / "rq2" / "aging_recovery.md").exists()


# ---------------------------------------------------------------- the recovery step, the default-step rows, the numbers and the note
DEFAULT_STEP = 0.000625   # written here, not read from load
FIT_OF = {"exp_tau120": "beta1", "power_nu1": "beta1", "step_beta1": "beta1", "step_joint": "joint"}  # the fit of the planted kernel
BIN_AVERAGE_SCALE = 1 / 1.05   # hand tables: the weighted bin average is the target over 1.05, so the target is 5.0% above it


def as_text(frame):
    """A typed frame as the text columns the files are read with."""
    import io
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype=str, keep_default_na=False)


def nan_if_empty(text):
    return float(text) if text != "" else float("nan")


def hand_run(nu_recovery_worse=False, average_scale=BIN_AVERAGE_SCALE, thin_bin=False):
    """(table, tolerances, args) of a hand-built run: step_beta1 (bins 0 to 2) and power_nu1 (nu and bins 0 to 2) on no_swarm, ten calibration
    seeds at the recovery step with errors of mean zero, asserted seeds 101 to 103 right on the target, three seeds at the default step.

    Calibration errors of the bins are plus and minus 0.02 (so against the weighted bin average, which is 5% below the target, they are
    biased); the default step is 10% too high; nu errors are 0.002 at the recovery step (0.05 when nu_recovery_worse) and 0.01 at the default.
    With thin_bin, bin 2 of step_beta1 has 29 hits on calibration seed 3, so it is reported and not asserted.
    """
    mod = stage_module()
    recovery_step = DEFAULT_STEP / 32
    rows = []
    for setting in ("step_beta1", "power_nu1"):
        for seed in range(1, 11):
            sign = (-1) ** seed
            for b in range(3):
                target = 1.0 + 0.1 * b
                thin = thin_bin and setting == "step_beta1" and b == 2 and seed == 3
                rows.append(hand_row(seed, "calibration", "bin", "beta1", bin=b, planted=target, estimate=target + 0.02 * sign, hits=29 if thin else 500,
                                     setting=setting, estimator="agefit-1", sim_step=recovery_step, bin_average=target * average_scale))
            if setting == "power_nu1":
                rows.append(hand_row(seed, "calibration", "nu", "param", planted=1.0, estimate=1.0 + (0.05 if nu_recovery_worse else 0.002) * sign,
                                     setting=setting, estimator="ageparam-1", sim_step=recovery_step))
        for seed in (101, 102, 103):
            for b in range(3):
                target = 1.0 + 0.1 * b
                rows.append(hand_row(seed, "assert", "bin", "beta1", bin=b, planted=target, estimate=target, lo=target - 0.1, hi=target + 0.1,
                                     hits=500, setting=setting, estimator="agefit-1", sim_step=recovery_step, bin_average=target * average_scale))
            if setting == "power_nu1":
                rows.append(hand_row(seed, "assert", "nu", "param", planted=1.0, estimate=1.0, lo=0.5, hi=1.5, setting=setting,
                                     estimator="ageparam-1", sim_step=recovery_step))
        for seed in (1, 2, 3):
            for b in range(3):
                target = 1.0 + 0.1 * b
                rows.append(hand_row(seed, "default_step", "bin", "beta1", bin=b, planted=target, estimate=target * 1.1, hits=500,
                                     setting=setting, estimator="agefit-1", sim_step=DEFAULT_STEP, bin_average=target * average_scale))
            if setting == "power_nu1":
                rows.append(hand_row(seed, "default_step", "nu", "param", planted=1.0, estimate=1.01, setting=setting,
                                     estimator="ageparam-1", sim_step=DEFAULT_STEP))
    out, tolerances = judged(rows)
    table = mod.typed_frame(out, mod.RECOVERY_COLUMNS, provisional=False)
    frame = mod.typed_frame(tolerances, mod.TOLERANCE_COLUMNS)
    args = SimpleNamespace(provisional=False, reps=200, n_calib=10, assert_seeds=[101, 102, 103], step_divisor=32)
    return table, frame, args


def expected_chances(table, tolerances, use_average=False):
    """The rule and chance numbers of a run, recomputed from the written tables as text (independent of chance_rows).

    With use_average the bin rows are judged against bin_average instead of the target: the errors of the calibration seeds, the tolerance
    (4 sd, rounded up to two significant digits), the interval and the guard are all re-derived with it.
    """
    from scipy import stats
    quantities = tolerances[tolerances["asserted"] == "True"]
    k = len(quantities)
    cal, asserted = table[table["role"] == "calibration"], table[table["role"] == "asserted"]

    def target(frame):
        planted = frame["planted"].astype(float)
        average = frame["bin_average"].map(nan_if_empty)
        return average.where((frame["quantity"] == "bin") & average.notna(), planted) if use_average else planted

    flags = tol_misses = interval_misses = 0
    n_calib = int(quantities["n_calib"].astype(int).max())
    for _, t in quantities.iterrows():
        same = lambda f: f[(f["version"] == t["version"]) & (f["setting"] == t["setting"]) & (f["fit"] == t["fit"]) & (f["quantity"] == t["quantity"])
                           & (f["bin"] == t["bin"])]
        mine = same(cal)
        errors = (mine["estimate"].astype(float) - target(mine)).to_numpy()
        errors = errors[np.isfinite(errors)]
        sd = np.std(errors, ddof=1)
        flags += not (abs(errors.mean()) <= stats.t(len(errors) - 1).isf(0.05 / (2 * k)) * sd / math.sqrt(len(errors)))
        tol = float(t["tol"]) if not use_average else round_up_2sf(4 * sd)
        rows = same(asserted)
        goal = target(rows)
        tol_misses += int((~((rows["estimate"].astype(float) - goal).abs() <= tol)).sum())
        interval_misses += int((~((rows["lo"].astype(float) <= goal) & (goal <= rows["hi"].astype(float)))).sum())
    n_checks = len(asserted)
    p_tol = 2 * stats.t(n_calib - 1).sf(4)
    tol_bound, interval_bound = smallest_count(n_checks, p_tol), smallest_count(n_checks, 0.05)
    passes = flags == 0 and tol_misses <= tol_bound and interval_misses <= interval_bound
    out = {"n_asserted": k, "n_bias_flags": flags, "n_tol_checks": n_checks, "n_tol_misses": tol_misses, "tol_miss_bound": tol_bound,
           "n_interval_checks": n_checks, "n_interval_misses": interval_misses, "interval_miss_bound": interval_bound, "stage_passes": int(passes)}
    if not use_average:
        p_guard = 1 - (1 - 0.05 / k) ** k
        p_in_tol, p_in_interval = stats.binom.cdf(tol_bound, n_checks, p_tol), stats.binom.cdf(interval_bound, n_checks, 0.05)
        out.update({"bias_crit": stats.t(n_calib - 1).isf(0.05 / (2 * k)), "p_guard_false_flag": p_guard, "tol_chance_per_check": p_tol,
                    "p_tol_within_bound": p_in_tol, "interval_chance_per_check": 0.05, "p_interval_within_bound": p_in_interval,
                    "p_pass_unbiased": (1 - p_guard) * p_in_tol * p_in_interval, "p_old_rule_tol_part": (1 - p_tol) ** n_checks,
                    "tol_miss_level": 0.975, "interval_miss_level": 0.975, "bias_family_alpha": 0.05})
    return out


def expected_error_corr(table, tolerances):
    """The mean pairwise correlation of the standardized calibration errors of the asserted quantities of one version and setting,
    averaged over the groups with at least two quantities and three calibration seeds (NaN when there is none)."""
    cal = table[table["role"] == "calibration"]
    means = []
    for _, group in tolerances[tolerances["asserted"] == "True"].groupby(["version", "setting"]):
        errors = []
        for _, t in group.iterrows():
            mine = cal[(cal["version"] == t["version"]) & (cal["setting"] == t["setting"]) & (cal["fit"] == t["fit"])
                       & (cal["quantity"] == t["quantity"]) & (cal["bin"] == t["bin"])].sort_values("seed", key=lambda s: s.astype(int))
            errors.append((mine["estimate"].astype(float) - mine["planted"].astype(float)).to_numpy() / float(t["sd_error"]))
        errors = np.array(errors)
        if len(errors) >= 2 and errors.shape[1] >= 3:
            with np.errstate(invalid="ignore"):
                c = np.corrcoef(errors)
            means.append(np.nanmean(c[~np.eye(len(c), dtype=bool)]))
    return float(np.mean(means)) if means else float("nan")


def test_recovery_step_constant(runs):
    """The recovery step is the default step over 32, passed to load.simulate's step argument for the calibration and asserted networks; the
    comparison networks use the default step; another divisor needs --provisional (exit 2, nothing written)."""
    import load
    mod = stage_module()
    assert mod.RECOVERY_STEP_DIVISOR == 32 and mod.RECOVERY_STEP == load.SIM_STEP / 32 and load.SIM_STEP == DEFAULT_STEP
    args = SimpleNamespace(n_calib=2, assert_seeds=[101], reps=5, step_divisor=32)
    specs = mod.build_specs(["no_swarm"], ["step_beta1", "power_nu1", "exp_tau120"], args)
    assert {s["step"] for s in specs if s["role"] in ("calibration", "assert")} == {mod.RECOVERY_STEP}
    default = [s for s in specs if s["role"] == "default_step"]
    assert {s["step"] for s in default} == {load.SIM_STEP} and all(s["reps"] == 0 for s in default)
    assert {(s["setting"], s["seed"]) for s in default} == {(setting, seed) for setting in ("step_beta1", "power_nu1") for seed in (1, 2, 3)}
    assert mod.DEFAULT_STEP_SETTINGS == ("step_beta1", "step_joint", "power_nu1") and mod.DEFAULT_STEP_SEEDS == (1, 2, 3)
    assert {s["step"] for s in mod.build_specs(["no_swarm"], ["step_beta1"], SimpleNamespace(n_calib=2, assert_seeds=[101], reps=5,
                                                                                        step_divisor=2)) if s["role"] == "calibration"} == {load.SIM_STEP / 2}
    assert runs.stepdiv.returncode == 2 and "--provisional" in runs.stepdiv.stderr, runs.stepdiv.stderr
    assert not any((runs.res7 / "rq2" / name).exists() for name in OUTPUTS)
    source = STAGE.read_text(encoding="utf-8")
    assert "HALF_STEP" not in source and "half_step" not in source and '("default_step",)' in source


def test_default_step_rows(runs):
    """The fixture run has role default_step rows for step_beta1 (the only one of the three settings it runs), seeds 1 to 3, at the default
    step, without bootstrap, tolerance or verdict; every row is at the recovery step or the default step; the half-step rows are gone."""
    table = read(runs.res1, "aging_recovery.csv")
    default = table[table["role"] == "default_step"]
    assert set(default["setting"]) == {"step_beta1"} and set(default["version"]) == {"no_swarm"}
    assert sorted(default["seed"].unique()) == ["1", "2", "3"]
    assert set(default["sim_step"].astype(float)) == {DEFAULT_STEP}
    assert (default["n_boot"] == "0").all() and (default["tol"] == "").all() and (default["lo"] == "").all()
    for column in ("covered", "within_tol", "passed", "stage_passed"):
        assert (default[column] == "").all(), column
    steps = {round(x, 12) for x in table["sim_step"].astype(float)}
    recovery = {round(x, 12) for x in table.loc[table["role"] != "default_step", "sim_step"].astype(float)}
    assert recovery == {round(DEFAULT_STEP / 32, 12)} and steps == recovery | {round(DEFAULT_STEP, 12)}
    assert set(table["role"]) <= {"calibration", "asserted", "reported", "default_step"}


def test_step_numbers(runs):
    """numbers_aging_recovery.csv: per version, setting and bin (with enough hits) the mean relative error against the target at the default
    and at the recovery step, the mean absolute errors, and the target against the weighted bin average on the asserted seeds."""
    table, tolerances = read(runs.res1, "aging_recovery.csv"), read(runs.res1, "aging_recovery_tolerances.csv")
    numbers = read(runs.res1, "numbers_aging_recovery.csv")
    got = {(r["version"], r["family"], r["series"], r["name"]): r["value"] for _, r in numbers.iterrows()}
    assert not any("half" in name for _, _, _, name in got)  # the old half-step names are gone
    version, setting, fit = "no_swarm", "step_beta1", "beta1"
    bins_ok = sorted(int(b) for b in tolerances.loc[(tolerances["setting"] == setting) & (tolerances["fit"] == fit) & (tolerances["quantity"] == "bin")
                                                    & (tolerances["min_hits"].astype(int) >= 30), "bin"])
    assert bins_ok
    pick = lambda role: table[(table["role"] == role) & (table["setting"] == setting) & (table["fit"] == fit) & (table["quantity"] == "bin")
                              & (table["bin"].isin([str(b) for b in bins_ok]))]
    default = pick("default_step")
    recovery = pick("calibration")
    recovery = recovery[recovery["seed"].isin(["1", "2", "3"])]
    for b in bins_ok:
        for name, frame in (("default", default), ("recovery", recovery)):
            f = frame[frame["bin"] == str(b)]
            want = np.nanmean((f["estimate"].astype(float) - f["planted"].astype(float)) / f["planted"].astype(float))
            assert float(got[(version, "pooled", setting, f"bin{b}_{name}_rel_error")]) == pytest.approx(want, rel=1e-6, abs=1e-7), (b, name)
        a = table[(table["role"] == "asserted") & (table["setting"] == setting) & (table["fit"] == fit) & (table["quantity"] == "bin") & (table["bin"] == str(b))]
        if len(a):
            want = np.mean(a["planted"].astype(float) / a["bin_average"].astype(float) - 1)
            assert float(got[(version, "pooled", setting, f"bin{b}_target_vs_average")]) == pytest.approx(want, rel=1e-6, abs=1e-7), b
    for name, frame in (("default", default), ("recovery", recovery)):
        want = np.nanmean((frame["estimate"].astype(float) - frame["planted"].astype(float)).abs())
        assert float(got[(version, "pooled", setting, f"bin_{name}_abs_error")]) == pytest.approx(want, rel=1e-6, abs=1e-7), name
    assert not any(name.startswith("nu_") for _, _, _, name in got)  # no power_nu1 in the fixture run


def test_step_rows_hand():
    """step_rows on a hand run: the bins' relative errors at both steps (default +10%, recovery about -0.7% over seeds 1 to 3 ... computed
    here), the nu errors for power_nu1, and the target against the weighted bin average (5.0% above it)."""
    mod = stage_module()
    table, tolerances, _ = hand_run()
    got = {(v, g, s, n): float(x) for v, g, s, n, x in mod.step_rows(table, tolerances)}
    for setting in ("step_beta1", "power_nu1"):
        for b in range(3):
            target = 1.0 + 0.1 * b
            assert got[("no_swarm", "pooled", setting, f"bin{b}_default_rel_error")] == pytest.approx(0.1)
            assert got[("no_swarm", "pooled", setting, f"bin{b}_recovery_rel_error")] == pytest.approx(-0.02 / target / 3)  # seeds 1 to 3: -, +, -
            assert got[("no_swarm", "pooled", setting, f"bin{b}_target_vs_average")] == pytest.approx(0.05)
        assert got[("no_swarm", "pooled", setting, "bin_default_abs_error")] == pytest.approx(np.mean([0.1, 0.11, 0.12]))
        assert got[("no_swarm", "pooled", setting, "bin_recovery_abs_error")] == pytest.approx(0.02)
    assert got[("no_swarm", "pooled", "power_nu1", "nu_default_error")] == pytest.approx(0.01)
    assert got[("no_swarm", "pooled", "power_nu1", "nu_recovery_error")] == pytest.approx(-0.002 / 3)
    assert ("no_swarm", "pooled", "step_beta1", "nu_default_error") not in got


CHANCE_NAMES = ("recovery_step", "default_step", "bias_family_alpha", "n_asserted", "bias_crit", "n_bias_flags", "p_guard_false_flag",
                "n_tol_checks", "tol_chance_per_check", "tol_miss_level", "tol_miss_bound", "p_tol_within_bound", "n_tol_misses",
                "n_interval_checks", "interval_chance_per_check", "interval_miss_level", "interval_miss_bound", "p_interval_within_bound",
                "n_interval_misses", "p_pass_unbiased", "p_old_rule_tol_part", "mean_error_corr", "stage_passes", "n_bias_flags_bin_average",
                "old_target_passes")


def test_chance_numbers(runs):
    """The rule and chance numbers of the numbers file are recomputed here from the written tables (fixture run) and from a hand run."""
    from scipy import stats
    mod = stage_module()
    numbers = read(runs.res1, "numbers_aging_recovery.csv")
    stage_wide = numbers[(numbers["version"] == "") & (numbers["family"] == "") & (numbers["series"] == "")]
    got = {r["name"]: nan_if_empty(r["value"]) for _, r in stage_wide.iterrows() if r["name"] not in ("provisional", "assert_seeds")}
    assert set(CHANCE_NAMES) <= set(got) and not {"expected_bias_flags", "bias_flags_q95", "max_bin_misses"} & set(got)
    table, tolerances = read(runs.res1, "aging_recovery.csv"), read(runs.res1, "aging_recovery_tolerances.csv")
    want = expected_chances(table, tolerances)
    for name, value in want.items():
        assert got[name] == pytest.approx(value, rel=1e-6, abs=1e-7), name
    assert got["recovery_step"] == pytest.approx(DEFAULT_STEP / 32) and got["default_step"] == pytest.approx(DEFAULT_STEP)
    old = expected_chances(table, tolerances, use_average=True)
    assert got["n_bias_flags_bin_average"] == old["n_bias_flags"] and got["old_target_passes"] == old["stage_passes"]
    corr = expected_error_corr(table, tolerances)
    assert (np.isnan(got["mean_error_corr"]) and np.isnan(corr)) or got["mean_error_corr"] == pytest.approx(corr, abs=1e-6)
    assert got["stage_passes"] == (1 if runs.first.returncode == 0 else 0)
    # a hand run with ten calibration seeds: every number again, and the stage's own dict
    table, tolerances, args = hand_run()
    rows = dict(mod.chance_rows(table, tolerances))
    assert set(CHANCE_NAMES) <= set(rows)
    text_table, text_tolerances = as_text(table), as_text(tolerances)
    want = expected_chances(text_table, text_tolerances)
    assert (want["n_asserted"], want["n_tol_checks"], want["n_bias_flags"]) == (7, 21, 0)
    for name, value in want.items():
        assert rows[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name
    assert rows["bias_crit"] == pytest.approx(stats.t(9).isf(0.05 / 14))
    assert rows["mean_error_corr"] == pytest.approx(expected_error_corr(text_table, text_tolerances)) == pytest.approx(1.0)
    old = expected_chances(text_table, text_tolerances, use_average=True)
    assert old["n_bias_flags"] > 0 and old["stage_passes"] == 0  # the bin average is 5% off: the same rule fails it
    assert rows["n_bias_flags_bin_average"] == old["n_bias_flags"] and rows["old_target_passes"] == 0 and rows["stage_passes"] == 1


def hand_note(nu_recovery_worse=False, average_scale=BIN_AVERAGE_SCALE, earlier=(), thin_bin=False):
    mod = stage_module()
    table, tolerances, args = hand_run(nu_recovery_worse, average_scale, thin_bin)
    saved = mod.EARLIER_RUNS
    mod.EARLIER_RUNS = tuple(earlier)
    try:
        return mod.render_note(table, tolerances, args, month_bias_frame()), (table, tolerances, args)
    finally:
        mod.EARLIER_RUNS = saved


def test_note_sections():
    """The note of a hand run: the target (month-factor bias on the simulated networks and on the real data, wide-bin shape of the curve),
    the guard, the pass rule with its derivation and the figures said to be accepted before the run, the step and the simulator finding."""
    from rq2lib import note as notelib
    mod = stage_module()
    text, (table, tolerances, args) = hand_note()
    for phrase in ("month-factor bias", "wide-bin shape of the curve", "in-batch lag", "Bias guard.", "Pass rule.", "Simulator step.",
                   "## Simulator finding for load.py and Phase 8", "bin_average", "numbers_aging_month_bias.csv"):
        assert phrase in text, phrase
    rules = dict(mod.chance_rows(table, tolerances))
    assert "K = 7" in text and f"{rules['bias_crit']:.2f}" in text and "family level" in text and "flagged" in text
    assert "accepted before this run" in text and "independent" in text
    assert f"{round(100 * rules['p_old_rule_tol_part'])}%" in text and f"{round(100 * rules['p_pass_unbiased'])}%" in text
    assert f"{rules['mean_error_corr']:.2f}" in text
    assert str(rules["tol_miss_bound"]) in text and str(rules["interval_miss_bound"]) in text and "97.5%" in text
    assert "0.95" not in text and "0.951" not in text
    assert re.search(r"\bplan 07|07-\d\d|\.planning|\b[ABC]2\b|\bW[14]\b|decision [B]\b", text) is None, "a planning id or label in the note"
    assert "\r" not in text and text.endswith("\n")
    # the same rule with the weighted bin average as target: fails here (the average is 5% off), and the note says so
    assert rules["n_bias_flags_bin_average"] > 0 and rules["old_target_passes"] == 0
    assert re.search(r"bin average[^.]*\b" + str(int(rules["n_bias_flags_bin_average"])) + r"\b[^.]*flag", text) and "fails" in text
    # the month-factor bias on the simulated networks (target 5.0% above the average) and on the real data (the file's values)
    assert "5.0%" in text
    for value in (0.0733, 0.3141, 0.0644, 0.2718):
        assert notelib.percent(value) in text, value
    same, _ = hand_note(average_scale=1.0)  # a bin average equal to the target: nothing flagged, with either target
    assert "Flagged:" not in same


def paragraph_starting(text, start):
    found = [p for p in text.split("\n\n") if p.startswith(start)]
    assert len(found) == 1, (start, len(found))
    return found[0]


def test_note_says_which_run_the_first_rule_belongs_to():
    """The pass rule paragraph describes the first run's rule (every tau, nu and beta inside its interval and tolerance, every bin inside its
    tolerance, at most one bin per setting and seed outside its interval), names its commit and date, and gives the chance of passing the
    tolerance part of it for each count: about 36% over the first run's 324 tolerance checks and, for this hand run, 94% over its 21. The
    clause that said the rule was changed twice is gone."""
    from scipy import stats
    text, (table, tolerances, args) = hand_note()
    para = paragraph_starting(text, "Pass rule.")
    p = 2 * stats.t(9).sf(4)  # written here: the chance that an unbiased estimate misses its 4-sd tolerance
    first, here = (1 - p) ** 324, (1 - p) ** 21
    assert (round(100 * first), round(100 * here), round(100 * (1 - first))) == (36, 94, 64)
    assert para.startswith(
        "Pass rule. The first recovery run of this check (commit 46dacde, 10 Dec 2026) asked every tau, nu and beta to lie inside its interval "
        "and its tolerance, every bin to lie inside its tolerance, and at most one bin per setting and seed to lie outside its interval. It had "
        "324 tolerance checks; this run has 21. An unbiased estimate passes the tolerance part of that rule alone with probability about 36% "
        "over 324 checks and about 94% over 21 checks, so that rule failed a correct estimator by chance in about 64% of runs of 324 checks. "
        "That run failed, and the rule was changed after it: it now counts misses (the owner's choice of 13 Dec 2026, fixed in code before "
        "this run). The stage passes when ")
    assert text.count("changed after") == 1 and "after the first recovery run failed" not in text
    assert "failed, and after that run" not in text


def test_note_says_whether_a_bin_was_reported_for_too_few_hits():
    """The note says from the tolerance table whether any bin was reported for too few hits and the smallest hit count of an asserted bin;
    the parenthetical about an exponential that leaves almost no hits after two years is gone."""
    clean, (table, tolerances, args) = hand_note()
    assert "almost no hits" not in clean
    asserted_bins = tolerances[tolerances["asserted"].eq(True) & (tolerances["quantity"] == "bin")]
    assert int(asserted_bins["min_hits"].min()) == 500 and not tolerances["reason"].str.contains("fewer than").any()
    assert ("A bin is asserted when every calibration seed has at least 30 hits in it, otherwise it is reported (no bin was reported for too few "
            "hits: the smallest hit count of an asserted bin on a calibration seed was 500). The bootstrap") in clean
    thin, (table, tolerances, args) = hand_note(thin_bin=True)
    assert tolerances["reason"].str.contains("fewer than 30 hits").sum() == 1  # bin 2 of step_beta1
    assert ("otherwise it is reported (1 bin was reported for too few hits, counted among the reported quantities below the table; the smallest hit count of an asserted "
            "bin on a calibration seed was 500). The bootstrap") in thin
    assert "almost no hits" not in thin


def test_note_says_what_the_share_of_the_half_width_is_the_largest_of():
    """The month-bias sentence on the real data gives the largest shift in the youngest three bins and, apart from it, the largest share of
    the half-width of the real interval in any bin (the numbers file takes the maximum over all bins); the sentinel values of the fixture
    are 7.3% and 31.4% for no_swarm with the joint fit and 6.4% and 27.2% with the beta1 fit."""
    text, _ = hand_note()
    assert ("no_swarm, joint fit: the largest shift in the youngest three bins is 7.3% and the largest share of the half-width of its real "
            "95% interval, in any bin, is 31.4%; no_swarm, beta1 fit: the largest shift in the youngest three bins is 6.4% and the largest "
            "share of the half-width of its real 95% interval, in any bin, is 27.2%") in text
    assert "at most 31.4%" not in text and ", at most " not in text.split("UTC day instead of one per calendar month", 1)[1].split("\n\n", 1)[0]


def test_note_names_the_groups_it_counts():
    """The first paragraph counts setting-and-seed groups (version, setting and asserted seed), the word the table above it uses for them,
    and not checks, which stay the tolerance checks and the interval checks of the rule."""
    text, (table, tolerances, args) = hand_note()
    asserted = table[table["role"] == "asserted"]
    groups = asserted.groupby(["version", "setting", "seed"], sort=False)["passed"].apply(lambda s: bool(s.eq(True).all()))
    assert (len(groups), int(groups.sum())) == (6, 6)
    assert (f"the stage passes its count rule ({int(groups.sum())} of {len(groups)} setting-and-seed groups on the asserted seeds have every "
            "row passed).") in text
    assert "setting checks" not in text


def test_note_says_who_chose_the_step_and_when():
    """One sentence says that the owner chose 1/32 of the default step on 19 Dec 2026 after a probe of coarser steps suggested they would
    probably leave too much of the in-batch lag for the check to pass, and that the pass rule was fixed on 13 Dec 2026, before the probe.
    It gives no number of the probe and does not say that the probe showed the chosen step would pass."""
    text, _ = hand_note()
    sentence = ("The owner chose 1/32 of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably "
                "leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe.")
    assert text.count(sentence) == 1 and text.count("probe") == 2
    paragraph = paragraph_starting(text, "Simulator step.")
    assert sentence in paragraph and paragraph.index("in-batch lag is the reason") < paragraph.index(sentence) < paragraph.index("Mean relative error")
    assert not re.search(r"probe[^.;]*(showed|found|measured|\d+(?:\.\d+)?%)", text)


def nu_errors(table, tolerances):
    """(per version (default, recovery) mean |error of nu| over seeds 1 to 3, the mean of those over the versions, the sd of the calibration
    errors of nu per version), worked out from the tables here and not by the stage."""
    out, sds = {}, []
    for version in sorted(set(table["version"])):
        nu = table[(table["version"] == version) & (table["quantity"] == "nu")]
        error = lambda role: (nu[(nu["role"] == role) & nu["seed"].isin([1, 2, 3])]["estimate"] - nu[(nu["role"] == role) & nu["seed"].isin([1, 2, 3])]["planted"])
        out[version] = (abs(error("default_step").mean()), abs(error("calibration").mean()))
        every = nu[nu["role"] == "calibration"]
        sds.append(float(np.std(every["estimate"] - every["planted"], ddof=1)))
    mean = tuple(float(np.mean([v[i] for v in out.values()])) for i in (0, 1))
    return out, mean, sds


def test_note_nu_comparison_has_no_direction_within_the_spread():
    """When the difference of the two steps, averaged over the versions, is smaller than the sd of the error of nu between calibration seeds,
    the sentence says the error is about the same at both steps with no direction, gives each version's pair, the averages, the difference
    and the spread; nothing else of the note changes (hand run with nu 0.05 off at the recovery step)."""
    text, (table, tolerances, args) = hand_note(nu_recovery_worse=True)
    per_version, (default, recovery), sds = nu_errors(table, tolerances)
    assert abs(recovery - default) < min(sds)
    (d, r), = per_version.values()
    line = next(line for line in text.split("\n") if line.startswith("Step comparison, power_nu1, nu"))
    assert line == ("Step comparison, power_nu1, nu: the error of nu, in absolute value, is about the same at the two steps, with no direction "
                    "that three seeds can show. Per version, at the recovery step against the default step, it is "
                    f"{'larger' if r > d else 'smaller'} on no_swarm ({r:.3g} against {d:.3g}). Averaged over no_swarm it is "
                    f"{'larger' if recovery > default else 'smaller'} at the recovery step ({recovery:.3g} against {default:.3g}), and the difference of "
                    f"{abs(recovery - default):.3g} is within the spread between seeds: the standard deviation of the error of nu over the "
                    f"calibration seeds is {sds[0]:.3g}.")
    assert (r, d) == pytest.approx((0.05 / 3, 0.01)) and "no direction" in line


def test_note_nu_comparison_keeps_its_direction_outside_the_spread():
    """When the difference is larger than the spread between seeds, the sentence says smaller or larger as the numbers do and says that the
    difference is larger than the spread (hand run with nu 0.002 off at the recovery step: a difference of 0.0093 over a spread of 0.0021)."""
    text, (table, tolerances, args) = hand_note(nu_recovery_worse=False)
    per_version, (default, recovery), sds = nu_errors(table, tolerances)
    assert abs(recovery - default) > max(sds)
    line = next(line for line in text.split("\n") if line.startswith("Step comparison, power_nu1, nu"))
    assert line == (f"Step comparison, power_nu1, nu: the error of nu, in absolute value, is smaller at the recovery step ({recovery:.3g}) than at "
                    f"the default step ({default:.3g}) (mean over no_swarm); the difference of {abs(recovery - default):.3g} is larger than the "
                    f"spread between seeds (the standard deviation of the error of nu over the calibration seeds is {sds[0]:.3g}).")


def test_note_names_flagged_quantities():
    """A flagged quantity is named in the note with its mean error and standard error, and the stage is said to fail."""
    mod = stage_module()
    table, tolerances, args = hand_run()
    rows = [{k: (None if v is pd.NA else v) for k, v in r.items()} for r in table.to_dict("records")]
    for r in rows:
        if r["role"] == "calibration" and r["quantity"] == "nu":  # the nu estimates sit 0.01 too high on every seed: 14 standard errors
            r["estimate"] = r["estimate"] + 0.01
    raw = [{**r, "role": {"asserted": "assert", "reported": "assert"}.get(r["role"], r["role"])} for r in rows]
    out, tol = judged(raw)
    text = mod.render_note(mod.typed_frame(out, mod.RECOVERY_COLUMNS, provisional=False), mod.typed_frame(tol, mod.TOLERANCE_COLUMNS), args,
                           month_bias_frame())
    assert "Flagged:" in text and "power_nu1 nu" in text and "mean error" in text and "standard errors" in text
    assert "**Failed.**" in text or "fails" in text
    assert [t for t in tol if t["quantity"] == "nu"][0]["bias_ok"] is False


def test_note_no_bare_cause_letters(runs):
    """The note of the fixture run, the note of a hand run and the module docstring name the causes in words, never by a bare letter."""
    mod = stage_module()
    texts = {"fixture note": (runs.res1 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8"), "hand note": hand_note()[0],
             "docstring": mod.__doc__}
    label = re.compile(r"(Table|Panel|Figure|Group|Person) $")
    for name, text in texts.items():
        assert not re.search(r"\((A|B|C)\)", text), name
        for m in re.finditer(r"(?<![\w'])([ABC])(?![\w'])", text):
            before, after = text[:m.start()], text[m.end():]
            if label.search(before):
                continue
            if m.group(1) == "A" and (re.search(r"(^|\n)[ \t]*$", before) or before.endswith((". ", ": ", "| "))) and not re.match(r" [A-Z](?![\w'])", after):
                continue
            raise AssertionError(f"{name}: bare cause letter {m.group(1)!r} in ...{text[max(0, m.start() - 40):m.end() + 40]!r}...")
    for words in ("month-factor bias", "wide-bin shape of the curve", "in-batch lag"):
        assert words in texts["hand note"] and words in texts["docstring"], words


def test_month_bias_read_from_fixture(runs):
    """The fixture writes its own month-bias numbers into the results root of the run; the note quotes those sentinel values, a root
    without the file stops the run before any network is grown, and the repo's own results/rq2 is neither read nor written."""
    from rq2lib import note as notelib
    text = (runs.res1 / "rq2" / "aging_recovery.md").read_text(encoding="utf-8")
    for value in (0.0733, 0.3141, 0.0644, 0.2718):
        assert notelib.percent(value) in text, value
    assert runs.nobias.returncode == 1, runs.nobias.stderr
    assert MONTH_BIAS_FILE in runs.nobias.stderr and "aging_month_bias.py" in runs.nobias.stderr
    assert not any((runs.res6 / "rq2" / name).exists() for name in OUTPUTS) and "networks" not in runs.nobias.stdout
    source = STAGE.read_text(encoding="utf-8")
    assert source.count("results_dir(") >= 1 and MONTH_BIAS_FILE in source
    assert not re.search(r"(?<![A-Z_])RESULTS\b", source), "the stage must not build a results path itself"
    assert runs.after == runs.before  # the repo's results listing is unchanged by the fixture runs


def test_note_earlier_runs():
    """With EARLIER_RUNS empty the note has no sentence on earlier runs; with an entry it says that an earlier full run at 1/8 of the default
    step failed with its counts and that the step was made smaller after it."""
    mod = stage_module()
    assert mod.EARLIER_RUNS == ()
    text, _ = hand_note()
    assert "earlier full run" not in text
    entry = {"divisor": 8, "commit": "abc1234", "n_bias_flags": 3, "n_tol_misses": 9, "n_interval_misses": 41}
    saved = mod.EARLIER_RUNS
    table, tolerances, args = hand_run()
    args.step_divisor = 16
    try:
        mod.EARLIER_RUNS = (entry,)
        text = mod.render_note(table, tolerances, args, month_bias_frame())
    finally:
        mod.EARLIER_RUNS = saved
    sentence = next(line for line in text.split("\n") if "earlier full run" in line)
    for fragment in ("1/8 of the default step", "abc1234", "3 flagged", "9 tolerance misses", "41 interval misses", "smaller"):
        assert fragment in sentence, (fragment, sentence)


def test_note_direction_from_data():
    """The sentences that compare the two steps for the bins say smaller or larger from the numbers (the bins improve at the recovery step
    here, whether or not nu does); nu has its own sentence, tested above."""
    for worse in (True, False):
        text, _ = hand_note(nu_recovery_worse=worse)
        for setting in ("step_beta1", "power_nu1"):
            line = next(line for line in text.split("\n") if line.startswith(f"Step comparison, {setting}, bins"))
            assert "smaller" in line and "larger" not in line, line


# ---------------------------------------------------------------- recovery on a synthetic schedule
SYN_ARRIVALS, SYN_ROOTS, SYN_STRETCH = 20000, 20, 4000  # 20,000 slots one per 4,000 s span about 2.5 years
SYN_CALIB, SYN_ASSERT, SYN_REPS = tuple(range(1, 11)), (101,), 100  # the stage's ten calibration seeds, one asserted seed, 100 replicates
# The asserted quantities of the synthetic recovery test, derived before the run from the design and not from any result of it: agefit
# fixes the reference bin (30-60 days, bin 5) at 1, so each setting has 11 free bins (0 to 4 and 6 to 11); a bin is asserted when every
# calibration seed has at least MIN_BIN_HITS = 30 hits in it. In an exact-draw replay of this schedule (six seeds) exp_tau120 had mean hits
# 184, 342, 626, 1021, 2095 in bins 0 to 4 and 2725, 5176, 2404, 1090, 693 in bins 6 to 10 (the smallest seed 178) but 11 in bin 11, and
# power_nu1 had at least 146 in every free bin. So exp_tau120 asserts tau and 10 bins (bin 11 is below the threshold) and power_nu1 asserts
# nu and 11 bins: 11 + 12 = 23. The margins (the smallest asserted bin about six times the threshold, the excluded bin below half of it)
# leave the count unchanged by four more calibration seeds. A run that finds another count stops the test: the number is not adjusted.
TWR_ASSERTED = 23
TWR_REF_BIN = 5  # the reference bin of the step curve (30-60 days), written here and not read from agefit


@pytest.mark.slow
def test_small_recovery():
    """TWR-01: a planted tau and nu on a synthetic schedule come back under the stage's own count rule, on exact draws.

    The networks are grown with step 0 (one arrival per batch, the reference mode of load.simulate: no in-batch lag), so the test checks
    the estimator and its target only. Calibration seeds 1 to 10 and asserted seed 101 with 100 bootstrap replicates, for exp_tau120 and
    power_nu1; the tolerance rows come from the stage's own tolerance_rows, so the guard's K is the test's asserted count and the verdict is
    the stage's own stage_verdict.

    The test's own figures (named apart from the stage's, which has 141 quantities and 423 checks of each kind; all of them independence
    approximations, because checks of one fit on one network share that network and its bootstrap draws): TWR_ASSERTED = 23 asserted
    quantities on one asserted seed, so 23 tolerance checks and 23 interval checks. The guard has family level 0.05 (at most that chance of
    any false flag) and c = t(9).isf(0.05 / 46), about 4.24. The tolerance bound is count_bound(23, 0.00311, 0.975) = 1, which an unbiased
    estimate stays within with probability 0.998; the interval bound is count_bound(23, 0.05, 0.975) = 4, within it with probability 0.995.
    An unbiased estimate passes with probability about 0.94, the level the owner accepted before the run (it is not 0.95). The old target,
    the weighted bin average of the planted curve, fails the same rule (negative control below).
    """
    from scipy import stats
    mod = stage_module()
    schedule, end = syn_schedule(SYN_ARRIVALS)
    rows = []
    for setting in ("exp_tau120", "power_nu1"):
        planted = {"a": 1.0, "beta": 1.0, "aging": ("exp", 120.0) if setting == "exp_tau120" else ("power", 1.0), "point_id": ""}
        for role, seeds in (("calibration", SYN_CALIB), ("assert", SYN_ASSERT)):
            for seed in seeds:
                spec = {"version": "synthetic", "setting": setting, "seed": seed, "role": role, "reps": SYN_REPS, "step": 0, "end_sec": end}
                rows += mod.network_rows(spec, schedule, planted)
    # the count, derived from the calibration hit counts without the stage's verdict code
    smallest = {}
    for setting in ("exp_tau120", "power_nu1"):
        hits = [r for r in rows if r["setting"] == setting and r["role"] == "calibration" and r["quantity"] == "bin" and r["fit"] == "beta1"]
        for b in range(12):
            if b != TWR_REF_BIN:
                smallest[(setting, b)] = min(r["hits"] for r in hits if r["bin"] == b)
    counted = 2 + sum(h >= 30 for h in smallest.values())  # one parameter per setting, plus the free bins with enough hits
    assert counted == TWR_ASSERTED, f"the free bins with at least 30 hits on every calibration seed number {counted - 2}, not {TWR_ASSERTED - 2}: {smallest}"
    tolerances = mod.tolerance_rows(rows)
    out = mod.judge(rows, tolerances)
    verdict = mod.stage_verdict(out, tolerances)
    assert verdict["n_asserted"] == verdict["n_tol_checks"] == verdict["n_interval_checks"] == TWR_ASSERTED, verdict
    assert (verdict["tol_miss_bound"], verdict["interval_miss_bound"]) == (1, 4) == (mod.count_bound(TWR_ASSERTED, mod.tol_miss_chance()),
                                                                                    mod.count_bound(TWR_ASSERTED, 0.05)), verdict
    crit = {round(t["bias_crit"], 6) for t in tolerances if t["asserted"]}
    assert crit == {round(stats.t(9).isf(0.05 / (2 * TWR_ASSERTED)), 6)} and round(crit.pop(), 2) == 4.24
    missed = [(r["setting"], r["quantity"], r["fit"], r["bin"], r["seed"], r["estimate"], r["planted"], r["tol"], r["lo"], r["hi"], r["within_tol"], r["covered"])
              for r in out if r["role"] == "asserted" and (r["within_tol"] is not True or r["covered"] is not True)]
    flagged = [(t["setting"], t["quantity"], t["bin"], t["mean_error"], t["se_error"], t["bias_t"], t["bias_crit"], verdict["n_asserted"])
               for t in tolerances if t["asserted"] and t["bias_ok"] is False]
    assert verdict["passes"], f"the count rule fails: {verdict}; flagged (setting, quantity, bin, mean error, se, t, crit, K): {flagged}; missed rows: {missed}"
    # negative control: the weighted bin average as the target fails the same rule; the exponential's youngest bins carry the month-factor bias
    old = mod.old_target_verdict(rows)
    assert old["n_bias_flags"] >= 1 and old["passes"] is False, old
    average = [{**r, "planted": r["bin_average"] if r["quantity"] == "bin" else r["planted"]} for r in rows if r["setting"] == "exp_tau120"]
    old_tolerances = {(t["quantity"], t["bin"]): t for t in mod.tolerance_rows(average) if t["asserted"]}
    assert ("bin", 0) in old_tolerances and abs(old_tolerances[("bin", 0)]["bias_t"]) > old_tolerances[("bin", 0)]["bias_crit"], old_tolerances.get(("bin", 0))
