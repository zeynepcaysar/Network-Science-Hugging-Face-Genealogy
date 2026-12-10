"""Checks of the committed real-data aging recovery (marked `data`; AGE-01, DELIV-04, D-02, T-07-07), plan 07-04.

rq2_growth/aging_recovery.py is tested on a fixture in tests/test_aging_recovery.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that every version x setting has its calibration and asserted seeds, that a failed asserted row is written and named in the note
(the committed run exited 3; no tolerance, seed, bin or planted value was changed afterwards), that the calibration and asserted seeds
are disjoint, that each row carries the estimator and the aging point id it should, that the mean errors of the tolerance table are the
mean of the calibration rows of the csv, and that the note carries the DELIV-04 hand-over and the matched-base sentence. No recovered
value is asserted here beyond what the stage wrote (D-16): the values are whatever the committed run measured.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_recovery_real.py -m data -q -rs
"""
import functools
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import aging_params, ageparam, agefit

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("exp_tau120", "power_nu1", "step_beta1", "step_joint")
CALIB = tuple(range(1, 11))
ASSERTED = (101, 102, 103)
HALF_SEEDS = (1, 2, 3)
N_BINS = 12
REF_BIN = 5
PARAM_QUANTITY = {"exp_tau120": "tau", "power_nu1": "nu"}


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    """A committed results/rq2 csv as text columns (empty cells stay empty)."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def committed():
    """The recovery table, the tolerance table, the numbers table and the note, all as committed at HEAD."""
    return {"table": frame("aging_recovery.csv"), "tolerances": frame("aging_recovery_tolerances.csv"),
            "numbers": frame("numbers_aging_recovery.csv"),
            "note": blob("results/rq2/aging_recovery.md").decode("utf-8")}


def test_all_settings_and_versions(committed):
    """Every version x setting has calibration seeds 1 to 10 and asserted seeds 101 to 103; the half-step rows are on no_swarm only."""
    table = committed["table"]
    for version in load.VERSIONS:
        for setting in SETTINGS:
            mine = table[(table["version"] == version) & (table["setting"] == setting)]
            calibration = sorted(set(mine[mine["role"] == "calibration"]["seed"].astype(int)))
            judged = sorted(set(mine[mine["role"].isin(["asserted", "reported"]) & (mine["seed"].astype(int) > 100)]["seed"].astype(int)))
            assert calibration == list(CALIB), (version, setting)
            assert judged == list(ASSERTED), (version, setting)
    half = table[table["sim_step"].astype(float) < load.SIM_STEP]
    assert set(half["version"]) == {"no_swarm"} and set(half["setting"]) == {"power_nu1", "step_beta1"}
    assert sorted(set(half["seed"].astype(int))) == list(HALF_SEEDS)
    assert (half["role"] == "reported").all()
    tolerances = committed["tolerances"]
    assert set(tolerances["version"]) == set(load.VERSIONS) and set(tolerances["setting"]) == set(SETTINGS)
    for version in load.VERSIONS:
        for setting in SETTINGS:
            assert ((tolerances["version"] == version) & (tolerances["setting"] == setting) & (tolerances["asserted"] == "True")).any()


def test_failed_rows_are_reported(committed):
    """The committed run exited 3: every asserted row that failed and every failed setting check is named in the note, none was dropped."""
    table, note = committed["table"], committed["note"]
    asserted = table[table["role"] == "asserted"]
    assert len(asserted) > 0
    groups = asserted.groupby(["version", "setting", "seed"], sort=False)["setting_passed"].first()
    assert set(groups) <= {"True", "False"}
    failed = [key for key, ok in groups.items() if ok == "False"]
    assert failed, "the committed run is the exit 3 run: at least one setting check failed"
    assert "**Failed.**" in note and f"{len(failed)} of {len(groups)} (version, setting, seed) checks" in note
    for version, setting, seed in failed:
        assert f"{version} {setting} seed {seed}" in note, (version, setting, seed)
    bad = asserted[asserted["passed"] == "False"]
    assert len(bad) > 0
    for _, r in bad.iterrows():
        cell = "" if r["bin"] == "" else str(int(r["bin"]))
        assert f"| {r['version']} | {r['setting']} | {r['seed']} | {r['quantity']} | {r['fit']} | {cell} |" in note, dict(r)
    # a passed row never carries a failed verdict of its own: a parameter passes on interval and tolerance, a bin on tolerance
    parameters = asserted[asserted["quantity"] != "bin"]
    assert (parameters["passed"] == ((parameters["covered"] == "True") & (parameters["within_tol"] == "True")).map({True: "True", False: "False"})).all()
    bins = asserted[asserted["quantity"] == "bin"]
    assert (bins["passed"] == bins["within_tol"]).all()


def test_seeds_disjoint(committed):
    """The calibration seeds (1 to 10) and the asserted seeds (101 to 103) share no seed, and the numbers file says so."""
    table, numbers = committed["table"], committed["numbers"]
    calibration = set(table[table["role"] == "calibration"]["seed"].astype(int))
    asserted = set(table[table["role"] == "asserted"]["seed"].astype(int))
    assert calibration == set(CALIB) and asserted == set(ASSERTED)
    assert not calibration & asserted
    values = dict(zip(numbers["name"], numbers["value"]))
    assert int(float(values["n_calib"])) == len(CALIB) and values["assert_seeds"] == ";".join(map(str, ASSERTED))
    assert int(float(values["n_boot"])) == 200 and values["provisional"] == "False"


def test_estimators_and_stamps(committed):
    """No provisional row; tau and nu rows come from ageparam-1, bins and the joint beta from agefit-1, asserted bins for exp_tau120 on every version.

    The step rows carry the point id of the committed aging parameter rows of their fit, and the planted a and beta of those rows.
    """
    table, tolerances = committed["table"], committed["tolerances"]
    assert (table["provisional"] == "False").all()
    for setting, name in PARAM_QUANTITY.items():
        rows = table[(table["setting"] == setting) & (table["quantity"] == name)]
        assert len(rows) and (rows["estimator"] == ageparam.ESTIMATOR).all() and (rows["fit"] == "param").all()
    steps = table[table["quantity"].isin(["bin", "beta"])]
    assert len(steps) and (steps["estimator"] == agefit.ESTIMATOR).all()
    assert not ((table["quantity"] == "bin") & (table["bin"] == str(REF_BIN))).any()  # the reference bin is fixed at 1, not a quantity
    for version in load.VERSIONS:
        mine = tolerances[(tolerances["version"] == version) & (tolerances["setting"] == "exp_tau120") & (tolerances["quantity"] == "bin")
                          & (tolerances["fit"] == "beta1") & (tolerances["asserted"] == "True")]
        assert len(mine) >= 1, version
    asserted = tolerances[tolerances["asserted"] == "True"]
    assert (asserted["tol"] != "").all() and (asserted["tol"].astype(float) > 0).all()
    assert (tolerances[tolerances["asserted"] != "True"]["tol"] == "").all()
    with tempfile.TemporaryDirectory() as tmp:
        for version in load.VERSIONS:
            path = Path(tmp) / f"aging_params_{version}.csv"
            path.write_bytes(blob(f"results/rq2/aging_params_{version}.csv"))
            frame_v = aging_params.read_aging_params(version, path=path)
            for setting, fit in (("step_beta1", "beta1"), ("step_joint", "joint")):
                rows = aging_params.fit_rows(frame_v, fit)
                mine = table[(table["version"] == version) & (table["setting"] == setting)]
                assert set(mine["aging_point_id"]) == {aging_params.point_id(rows)}, (version, setting)
                kernel = aging_params.kernel_point(rows)
                if setting == "step_joint":
                    beta_rows = mine[mine["quantity"] == "beta"]
                    np.testing.assert_allclose(beta_rows["planted"].astype(float).to_numpy(), kernel["beta"], rtol=1e-6)
            for setting in ("exp_tau120", "power_nu1"):
                assert set(table[(table["version"] == version) & (table["setting"] == setting)]["aging_point_id"]) == {""}


def test_mean_errors_recomputed(committed):
    """mean_error, se_error and sd_error of the tolerance table are the mean, sd / sqrt(n) and sd (ddof 1) of the calibration rows of the csv."""
    table, tolerances = committed["table"], committed["tolerances"]
    calibration = table[table["role"] == "calibration"].copy()
    calibration["error"] = calibration["estimate"].replace("", "nan").astype(float) - calibration["planted"].replace("", "nan").astype(float)
    n_checked = 0
    for _, t in tolerances.iterrows():
        mine = calibration[(calibration["version"] == t["version"]) & (calibration["setting"] == t["setting"])
                           & (calibration["fit"] == t["fit"]) & (calibration["quantity"] == t["quantity"]) & (calibration["bin"] == t["bin"])]
        errors = mine["error"].to_numpy(float)
        errors = errors[np.isfinite(errors)]
        assert len(errors) == int(t["n_calib"]), dict(t)
        if len(errors) < 2:
            continue
        sd = float(np.std(errors, ddof=1))
        slack = 1e-7 * float(mine["planted"].astype(float).abs().max())  # the csv holds estimate and planted to 8 significant digits
        np.testing.assert_allclose(float(t["mean_error"]), float(errors.mean()), rtol=1e-4, atol=slack)
        np.testing.assert_allclose(float(t["sd_error"]), sd, rtol=1e-4, atol=slack)
        np.testing.assert_allclose(float(t["se_error"]), sd / np.sqrt(len(errors)), rtol=1e-4, atol=slack)
        if t["asserted"] == "True":  # TOL = 4 sd rounded up to two significant digits
            assert float(t["tol"]) >= 4 * sd * (1 - 1e-6) and float(t["tol"]) <= 4 * sd * 1.11 + 1e-12, dict(t)
        n_checked += 1
    assert n_checked == len(tolerances)
    asserted = tolerances[tolerances["asserted"] == "True"]
    se = asserted["se_error"].astype(float)
    beyond = int(((asserted["mean_error"].astype(float).abs() > 2 * se) & (se > 0)).sum())
    note = committed["note"]
    assert f"{beyond} of {len(asserted)} asserted quantities have a mean error beyond two standard errors" in note
    assert "8 in 100" in note and "0.6 of one network's sd" in note


def test_handoff_sentence(committed):
    """The note names DELIV-04 and fitness_recovery.md, the four matched bases and the reason they are undefined here."""
    note = committed["note"]
    assert "DELIV-04" in note and "fitness_recovery.md" in note
    for base in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert base in note, base
    assert "carries no matched-base subtrees" in note and "aging_groups.csv" in note
