"""Checks of the committed 2x2 recovery matrix and the pre-registered rule table (marked `data`; DELIV-04 matrix part, FIT-03; D-07, D-08,
D-09, U-4, U-5), plan 06-07.

rq2_growth/fitness_recovery.py is tested on a fixture in tests/test_fitness_recovery.py; this module reads what the real run committed
under results/rq2 as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree, as tests/test_fitness_null_real.py does, so a
local rerun stays invisible until it is committed). It checks that the rule table (fitness-rule-3) passes check_rule and was built from
the committed null, that the asserted matrix has no wrong seed (a seed is right when its label is the plant, undetermined when the two
fitness signals disagree, wrong otherwise; the M2 mark of 8 of 10 is gone) and that the three counts add up, that
calibration and test seeds are disjoint and complete, that the power rows are there, that the fitness-only cells report their spurious
kernel beta, that every asserted and power seed carries its 200-replicate kernel interval and its 200-shuffle control, that the M0 and
M1 calibration seeds carry the interval their threshold is placed on, and that the note carries the amendment disclosure. No fitness
number of the real network is read or written here (D-08): the matrix is simulated.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_recovery_real.py -m data -q
"""
import functools
import hashlib
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
CALIB_SEEDS = tuple(range(1, 11))
TEST_SEEDS = tuple(range(301, 311))
CALIB_CELLS = ("M0", "M1", "fitness_only_lognormal", "M2", "fitness_only_lognormal_s0.25", "M2_s0.25")
INTERVAL_CALIB = ("M0", "M1")
ASSERTED = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2")
POWER = ("fitness_only_lognormal_s0.5", "fitness_only_lognormal_s0.25", "M2_s0.5", "M2_s0.25")
N_BOOT = 200
AMENDED = ("fitness-rule-1", "fitness-rule-2", "fitness-rule-3", "amended twice", "ec040d3", "85455d5", "46 of 50", "47 of 50", "12 of 12",
           "loosens the pass mark", "not blind", "301 to 310", "after seeing the misses", "signals disagree",
           "fitness that was planted and not found")


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats; an empty cell is NaN."""
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


def rule_table(tmp_path):
    from rq2lib import fitness_rule
    path = tmp_path / "fitness_rule.csv"
    path.write_bytes(committed("fitness_rule.csv"))
    return fitness_rule.read_rule(path)


# ---------------------------------------------------------------- tests
def test_rule_committed_and_valid(tmp_path):
    """The committed rule table reads through read_rule, passes check_rule for all three versions and has the code's RULE_VERSION."""
    from rq2lib import fitness_rule
    rule = rule_table(tmp_path)
    fitness_rule.check_rule(rule)
    assert set(rule["rule_version"]) == {fitness_rule.RULE_VERSION} == {"fitness-rule-3"}
    assert len(rule) == len(load.VERSIONS) * len(fitness_rule.THRESHOLDS)
    assert set(rule["cutoff"]) == {fitness_rule.CUTOFF} and set(rule["score"]) == {fitness_rule.SCORE}
    assert set(rule["min_hits"]) == {fitness_rule.MIN_HITS}
    assert set(rule["calibration_seeds"]) == {len(CALIB_SEEDS)} and set(rule["test_seeds"]) == {len(TEST_SEEDS)}
    assert not rule["provisional"].any() and rule["separated"].all()


def test_rule_thresholds_and_provenance(tmp_path):
    """Every threshold is finite with its share of fitness seeds above at the pass mark; the phi value says what set it."""
    from rq2lib import fitness_rule
    rule = rule_table(tmp_path)
    assert np.isfinite(rule["value"]).all()
    assert (rule["upper_share"] >= fitness_rule.PASS_SHARE).all()
    phi = rule[rule["threshold"] == "phi"]
    assert all(v == "null_edge" or v.startswith("phi_floor:") for v in phi["set_by"])
    assert set(rule.loc[rule["threshold"] == "gain", "set_by"]) == {"null_edge"}
    assert set(rule.loc[rule["threshold"].isin(["kernel_beta", "fe_beta"]), "set_by"]) == {"midpoint"}
    numbers = frame("numbers_fitness_recovery.csv")
    for version in load.VERSIONS:
        for threshold in fitness_rule.THRESHOLDS:
            row = numbers[(numbers["version"] == version) & (numbers["name"] == f"threshold_{threshold}")]
            stored = rule[(rule["version"] == version) & (rule["threshold"] == threshold)]["value"].iloc[0]
            assert len(row) == 1 and float(row["value"].iloc[0]) == pytest.approx(stored, rel=1e-6), (version, threshold)


def test_rule_null_md5(tmp_path):
    """null_md5 of every rule row is the md5 of the committed fitness_null.csv blob."""
    rule = rule_table(tmp_path)
    assert set(rule["null_md5"]) == {hashlib.md5(committed("fitness_null.csv")).hexdigest()}


def test_matrix_passed():
    """No asserted seed is wrong (U-5); right, undetermined (signals disagree) and wrong add up per cell; calibration seeds 1..10 and test
    seeds 301..310 are disjoint and complete."""
    table = frame("fitness_recovery.csv")
    assert set(table["provisional"]) == {"False"}
    asserted = table[table["role"] == "asserted"]
    assert len(asserted) == len(ASSERTED) * len(TEST_SEEDS)
    assert set(asserted["version"]) == {"no_swarm"}
    for cell in ASSERTED:
        part = asserted[asserted["cell"] == cell]
        assert sorted(part["seed"].astype(int)) == list(TEST_SEEDS), cell
        right = part["label"] == part["plant"]
        disagree = (part["label"] == "undetermined") & (part["cause"] == "signals_disagree")
        assert ((part["passed"] == "True") == right).all(), cell
        assert ((part["wrong"] == "True") == ~(right | disagree)).all(), cell
        assert (part["wrong"] == "False").all(), cell  # the pass criterion of U-5: not one wrong seed
        assert int(right.sum()) + int(disagree.sum()) == len(TEST_SEEDS), cell
    numbers = frame("numbers_fitness_recovery.csv")
    for cell in ASSERTED:
        mine = numbers[(numbers["family"] == cell) & (numbers["series"] == "asserted")].set_index("name")["value"]
        assert int(mine["n_wrong"]) == 0 and mine["pass_mark_met"] == "True", cell
        assert int(mine["n_passed"]) + int(mine["n_undetermined"]) == len(TEST_SEEDS), cell
    calibration = table[table["role"] == "calibration"]
    assert len(calibration) == len(load.VERSIONS) * len(CALIB_CELLS) * len(CALIB_SEEDS)
    for version in load.VERSIONS:
        for cell in CALIB_CELLS:
            part = calibration[(calibration["version"] == version) & (calibration["cell"] == cell)]
            assert sorted(part["seed"].astype(int)) == list(CALIB_SEEDS), (version, cell)
    assert not set(calibration["seed"].astype(int)) & set(table.loc[table["role"] != "calibration", "seed"].astype(int))
    assert min(TEST_SEEDS) > 210  # 101 to 110 and 201 to 210 were read in the failed runs of fitness-rule-1 and fitness-rule-2


def test_power_rows_present():
    """Four power cells x 10 test seeds on no_swarm, each with a label; the share labelled fitness is in the numbers file."""
    table = frame("fitness_recovery.csv")
    power = table[table["role"] == "power"]
    assert len(power) == len(POWER) * len(TEST_SEEDS) and set(power["version"]) == {"no_swarm"}
    assert (power["label"] != "").all() and (power["passed"] == "").all() and (power["wrong"] == "").all()
    numbers = frame("numbers_fitness_recovery.csv")
    for cell in POWER:
        assert len(numbers[(numbers["family"] == cell) & (numbers["series"] == "power") & (numbers["name"] == "share_fitness")]) == 1, cell


def test_spurious_beta_reported():
    """The fitness-only asserted rows carry a finite kernel beta (reported, not asserted) and the note says it is spurious."""
    table = frame("fitness_recovery.csv")
    rows = table[(table["role"] == "asserted") & table["cell"].isin(["fitness_only_lognormal", "fitness_only_gamma2"])]
    assert len(rows) == 2 * len(TEST_SEEDS)
    assert np.isfinite(floats(rows["kernel_beta"])).all()
    assert "spurious" in committed("fitness_recovery.md").decode("utf-8")


def test_kernel_interval_rows():
    """Asserted and power rows have 200 replicates and kernel_beta_lo <= kernel_beta <= kernel_beta_hi; the M0 and M1 calibration rows carry the
    interval their threshold is placed on; the other calibration rows are point fits; fe_at_bound_share is reported."""
    table = frame("fitness_recovery.csv")
    rows = table[table["role"].isin(["asserted", "power"])]
    assert (rows["kernel_n_boot"] == str(N_BOOT)).all()
    beta, lo, hi = floats(rows["kernel_beta"]), floats(rows["kernel_beta_lo"]), floats(rows["kernel_beta_hi"])
    assert np.isfinite(beta).all() and np.isfinite(lo).all() and np.isfinite(hi).all()
    assert ((lo <= beta + 1e-9) & (beta <= hi + 1e-9)).all()
    calibration = table[table["role"] == "calibration"]
    with_interval = calibration[calibration["cell"].isin(INTERVAL_CALIB)]
    assert len(with_interval) == len(load.VERSIONS) * len(INTERVAL_CALIB) * len(CALIB_SEEDS)
    assert (with_interval["kernel_n_boot"] == str(N_BOOT)).all() and np.isfinite(floats(with_interval["kernel_beta_lo"])).all()
    point_only = calibration[~calibration["cell"].isin(INTERVAL_CALIB)]
    assert (point_only["kernel_n_boot"] == "0").all() and (point_only["kernel_beta_lo"] == "").all()
    numbers = frame("numbers_fitness_recovery.csv")
    share = numbers[numbers["name"] == "fe_at_bound_share"]
    for version in load.VERSIONS:
        for cell in CALIB_CELLS:
            mine = share[(share["version"] == version) & (share["family"] == cell) & (share["series"] == "calibration")]
            assert len(mine) == 1, (version, cell)
    for cell in ASSERTED:
        assert len(share[(share["version"] == "no_swarm") & (share["family"] == cell) & (share["series"] == "asserted")]) == 1, cell


def test_shuffle_control_rows():
    """Every asserted and power row with a gain carries the 200-shuffle control gain_shuffle_p95; calibration rows do not."""
    table = frame("fitness_recovery.csv")
    rows = table[table["role"].isin(["asserted", "power"])]
    assert (rows["gain"] != "").all() and np.isfinite(floats(rows["gain_shuffle_p95"])).all()
    assert (table.loc[table["role"] == "calibration", "gain_shuffle_p95"] == "").all()


def test_note_discloses_the_amendment():
    """The committed note carries the disclosure of both amendments and the full rule text, and no real-network number."""
    from rq2lib import fitness_rule
    text = committed("fitness_recovery.md").decode("utf-8")
    assert fitness_rule.RULE_TEXT in text
    assert "## Amendment" in text
    for part in AMENDED:
        assert part in text, part
