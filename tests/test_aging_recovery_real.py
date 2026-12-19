"""Checks of the committed real-data aging recovery (marked `data`; AGE-01, DELIV-04, D-02, T-07-07).

rq2_growth/aging_recovery.py is tested on a fixture in tests/test_aging_recovery.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). The tests
follow the committed outcome instead of assuming one: every number of the rule (guard flags, tolerance and interval misses, their bounds,
the chance figures) is recomputed from the tables, the stated verdict must equal the recomputed one, and the note, the numbers file and
the README must say what the tables say, whether the run passed or failed. They also check that every version x setting has its
calibration and asserted seeds at the recovery step, that the default-step comparison rows are there, that the calibration and asserted
seeds are disjoint, that each row carries the estimator and the aging point id it should, that the mean errors of the tolerance table are
the mean of the calibration rows of the csv, and that the note carries the DELIV-04 hand-over and the matched-base sentence. No recovered
value is asserted beyond what the stage wrote (D-16): the values are whatever the committed run measured.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_recovery_real.py -m data -q -rs
"""
import functools
import io
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import load
from rq2lib import aging_params, ageparam, agefit

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("exp_tau120", "power_nu1", "step_beta1", "step_joint")
DEFAULT_STEP_SETTINGS = ("step_beta1", "step_joint", "power_nu1")
FIT_OF = {"exp_tau120": "beta1", "power_nu1": "beta1", "step_beta1": "beta1", "step_joint": "joint"}
CALIB = tuple(range(1, 11))
ASSERTED = (101, 102, 103)
DEFAULT_SEEDS = (1, 2, 3)
N_BINS = 12
REF_BIN = 5
PARAM_QUANTITY = {"exp_tau120": "tau", "power_nu1": "nu"}
FAMILY_ALPHA = 0.05
LEVEL = 0.975
TOL_SD_MULTIPLE = 4
MIN_BIN_HITS = 30


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name, ref="HEAD"):
    """A committed results/rq2 csv as text columns (empty cells stay empty)."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}", ref)), dtype=str, keep_default_na=False)


def stage_module():
    """The stage file as a module (rq2_growth is on sys.path by the pytest config); only constants are read from it."""
    import aging_recovery
    return aging_recovery


def numbers_of(committed):
    """The stage-wide numbers of the committed numbers file as floats (the text values stay for assert_seeds and provisional)."""
    n = committed["numbers"]
    wide = n[(n["version"] == "") & (n["family"] == "") & (n["series"] == "")]
    return dict(zip(wide["name"], wide["value"]))


def smallest_count(n, p, level=LEVEL):
    """The smallest m with P(Binomial(n, p) <= m) >= level, found by walking up (written here, not imported from the stage)."""
    m = 0
    while m < n and stats.binom.cdf(m, n, p) < level:
        m += 1
    return m


def first_run_table(name):
    """A stored table of the first recovery run (tests/fixtures/first_recovery_<name>.csv; its first lines say where it comes from)."""
    return pd.read_csv(ROOT / "tests" / "fixtures" / f"first_recovery_{name}.csv", comment="#", dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats (empty cell: NaN)."""
    return series.replace("", "nan").astype(float).to_numpy()


def asserted_rows(table):
    """The asserted rows (asserted quantities on the asserted seeds) with float columns for the checks."""
    rows = table[table["role"] == "asserted"].copy()
    for column in ("planted", "estimate", "lo", "hi", "tol", "bin_average"):
        rows[column + "_f"] = floats(rows[column])
    return rows


def rule_from_tables(table, tolerances):
    """The rule of the stage recomputed from the two tables, written here and independent of the stage's own functions."""
    rows = asserted_rows(table)
    quantities = tolerances[tolerances["asserted"] == "True"]
    k = len(quantities)
    n_calib = int(quantities["n_calib"].astype(int).max())
    within = (rows["estimate_f"] - rows["planted_f"]).abs() <= rows["tol_f"] * (1 + 1e-6)
    covered = (rows["lo_f"] <= rows["planted_f"]) & (rows["planted_f"] <= rows["hi_f"])
    t_stat = floats(quantities["mean_error"]) / floats(quantities["se_error"])
    crit = float(stats.t(n_calib - 1).isf(FAMILY_ALPHA / (2 * k)))
    p_tol = float(2 * stats.t(n_calib - 1).sf(TOL_SD_MULTIPLE))
    n_checks = len(rows)
    tol_bound = smallest_count(n_checks, p_tol)
    interval_bound = smallest_count(n_checks, 0.05)
    flags = int((np.abs(t_stat) > crit).sum())
    p_guard = 1 - (1 - FAMILY_ALPHA / k) ** k
    p_in_tol = float(stats.binom.cdf(tol_bound, n_checks, p_tol))
    p_in_interval = float(stats.binom.cdf(interval_bound, n_checks, 0.05))
    out = {"rows": rows, "n_asserted": k, "n_calib": n_calib, "bias_crit": crit, "n_bias_flags": flags, "n_tol_checks": n_checks,
           "n_interval_checks": n_checks, "tol_chance_per_check": p_tol, "tol_miss_bound": tol_bound, "interval_miss_bound": interval_bound,
           "n_tol_misses": int((~within).sum()), "n_interval_misses": int((~covered).sum()), "p_guard_false_flag": p_guard,
           "p_tol_within_bound": p_in_tol, "p_interval_within_bound": p_in_interval,
           "p_pass_unbiased": (1 - p_guard) * p_in_tol * p_in_interval, "p_old_rule_tol_part": (1 - p_tol) ** n_checks}
    out["stage_passes"] = int(flags == 0 and out["n_tol_misses"] <= tol_bound and out["n_interval_misses"] <= interval_bound)
    return out


def old_target_from_tables(table, tolerances, rule):
    """(n_bias_flags, passes) of the same rule with the weighted bin average as the target of every bin (written here)."""
    calibration = table[(table["role"] == "calibration") & (table["quantity"] == "bin")].copy()
    calibration["error"] = floats(calibration["estimate"]) - floats(calibration["bin_average"])
    quantities = tolerances[tolerances["asserted"] == "True"]
    flags = 0
    for _, t in quantities.iterrows():
        if t["quantity"] != "bin":
            continue
        mine = calibration[(calibration["version"] == t["version"]) & (calibration["setting"] == t["setting"])
                           & (calibration["fit"] == t["fit"]) & (calibration["bin"] == t["bin"])]
        errors = mine["error"].to_numpy(float)
        errors = errors[np.isfinite(errors)]
        sd = float(np.std(errors, ddof=1))
        flags += int(abs(errors.mean() / (sd / math.sqrt(len(errors)))) > rule["bias_crit"]) if sd > 0 else int(errors.mean() != 0)
    # the parameter quantities and the guard's other inputs are unchanged by the target of the bins
    parameter_flags = int((np.abs(floats(quantities[quantities["quantity"] != "bin"]["mean_error"])
                                  / floats(quantities[quantities["quantity"] != "bin"]["se_error"])) > rule["bias_crit"]).sum())
    flags += parameter_flags
    rows = rule["rows"]
    is_bin = (rows["quantity"] == "bin").to_numpy()
    target = np.where(is_bin, rows["bin_average_f"], rows["planted_f"])
    tol_misses = int((~((rows["estimate_f"] - target).abs() <= rows["tol_f"] * (1 + 1e-6))).sum())
    interval_misses = int((~((rows["lo_f"] <= target) & (target <= rows["hi_f"]))).sum())
    passes = flags == 0 and tol_misses <= rule["tol_miss_bound"] and interval_misses <= rule["interval_miss_bound"]
    return flags, int(passes)


@pytest.fixture(scope="module")
def committed():
    """The recovery table, the tolerance table, the numbers table, the note and the README, all as committed at HEAD."""
    return {"table": frame("aging_recovery.csv"), "tolerances": frame("aging_recovery_tolerances.csv"),
            "numbers": frame("numbers_aging_recovery.csv"),
            "note": blob("results/rq2/aging_recovery.md").decode("utf-8"),
            "readme": blob("rq2_growth/README.md").decode("utf-8")}


@pytest.fixture(scope="module")
def rule(committed):
    """The rule recomputed from the committed tables, with its row counts pinned first so that a recount over no rows cannot pass."""
    r = rule_from_tables(committed["table"], committed["tolerances"])
    assert r["n_asserted"] == 141 and r["n_tol_checks"] == 423 and r["n_interval_checks"] == 423, (r["n_asserted"], r["n_tol_checks"])
    assert len(r["rows"]) == 3 * r["n_asserted"]
    return r


def test_all_settings_and_versions(committed):
    """Every version x setting has calibration seeds 1 to 10 and asserted seeds 101 to 103 at the recovery step, and default-step rows for
    step_beta1, step_joint and power_nu1 on every version with seeds 1 to 3 at the default step; no other step occurs."""
    table, numbers = committed["table"], numbers_of(committed)
    mod = stage_module()
    recovery_step = load.SIM_STEP / mod.RECOVERY_STEP_DIVISOR
    steps = table["sim_step"].astype(float)
    for version in load.VERSIONS:
        for setting in SETTINGS:
            mine = table[(table["version"] == version) & (table["setting"] == setting)]
            calibration = mine[mine["role"] == "calibration"]
            judged = mine[mine["role"].isin(["asserted", "reported"])]
            assert sorted(set(calibration["seed"].astype(int))) == list(CALIB), (version, setting)
            assert sorted(set(judged["seed"].astype(int))) == list(ASSERTED), (version, setting)
            for part in (calibration, judged):
                np.testing.assert_allclose(part["sim_step"].astype(float).to_numpy(), recovery_step, rtol=1e-6)
            default = mine[mine["role"] == "default_step"]
            if setting in DEFAULT_STEP_SETTINGS:
                assert sorted(set(default["seed"].astype(int))) == list(DEFAULT_SEEDS), (version, setting)
                np.testing.assert_allclose(default["sim_step"].astype(float).to_numpy(), load.SIM_STEP, rtol=1e-6)
            else:
                assert default.empty, (version, setting)
    assert {round(x, 12) for x in steps} == {round(recovery_step, 12), round(load.SIM_STEP, 12)}
    assert set(table["role"]) == {"calibration", "asserted", "reported", "default_step"}
    assert float(numbers["recovery_step"]) == pytest.approx(load.SIM_STEP / mod.RECOVERY_STEP_DIVISOR, rel=1e-6)
    assert float(numbers["default_step"]) == pytest.approx(load.SIM_STEP)
    tolerances = committed["tolerances"]
    assert set(tolerances["version"]) == set(load.VERSIONS) and set(tolerances["setting"]) == set(SETTINGS)
    for version in load.VERSIONS:
        for setting in SETTINGS:
            assert ((tolerances["version"] == version) & (tolerances["setting"] == setting) & (tolerances["asserted"] == "True")).any()


def test_outcome_is_stated(committed, rule):
    """stage_passes is the count rule recomputed from the tables (no guard flag, tolerance and interval misses within their bounds) and
    stage_passed says the same on every asserted row; the note, the numbers and the README state the outcome the tables show."""
    table, note, readme = committed["table"], committed["note"], committed["readme"]
    numbers = numbers_of(committed)
    rows = rule["rows"]
    assert int(float(numbers["stage_passes"])) == rule["stage_passes"]
    assert set(rows["stage_passed"]) == {"True" if rule["stage_passes"] else "False"}
    # the flags of the rows are the recomputed ones, so every single miss stays visible
    assert int((rows["within_tol"] != "True").sum()) == rule["n_tol_misses"]
    assert int((rows["covered"] != "True").sum()) == rule["n_interval_misses"]
    assert set(rows["within_tol"]) <= {"True", "False"} and set(rows["covered"]) <= {"True", "False"}
    counts = (f"{rule['n_bias_flags']} of {rule['n_asserted']} asserted quantities flagged by the guard, {rule['n_tol_misses']} of "
              f"{rule['n_tol_checks']} tolerance checks missed (bound {rule['tol_miss_bound']}), {rule['n_interval_misses']} of "
              f"{rule['n_interval_checks']} interval checks missed (bound {rule['interval_miss_bound']})")
    assert counts in note, counts
    divisor = stage_module().RECOVERY_STEP_DIVISOR
    readme_row = next(line for line in readme.splitlines() if line.startswith("| `aging_recovery.py`"))
    run_line = next(line for line in readme.splitlines() if line.startswith("python rq2_growth/aging_recovery.py"))
    assert f"1/{divisor:g} of the default simulator step" in readme_row
    assert "without a usable estimate" in readme_row and "a network gave no usable estimate" in run_line  # exit 3 also covers a network without an estimate
    if rule["stage_passes"]:
        assert "so the stage passed" in note and "**Failed.**" not in note
        assert "exits 0" in readme_row and "exits 0" in run_line
        assert set(rows["passed"]) == {"True"}
    else:
        failed = rows[rows["passed"] == "False"]
        assert "**Failed.**" in note and len(failed) > 0
        groups = rows.groupby(["version", "setting", "seed"], sort=False)["passed"].apply(lambda s: bool((s == "True").all()))
        assert f"{int(groups.sum())} of {len(groups)} setting-and-seed groups on the asserted seeds have every row passed" in note
        for _, r in failed.iterrows():
            cell = "" if r["bin"] == "" else str(int(r["bin"]))
            assert f"| {r['version']} | {r['setting']} | {r['seed']} | {r['quantity']} | {r['fit']} | {cell} |" in note, dict(r)
        assert "exits 3" in run_line and "the committed run exits 0" not in readme_row
    # the stage-wide setting counts of the numbers file are the groups whose asserted rows all passed
    groups = rows.groupby(["version", "setting", "seed"], sort=False)["passed"].apply(lambda s: bool((s == "True").all()))
    assert int(float(numbers["n_checks"])) == len(groups) == 36
    assert int(float(numbers["n_checks_passed"])) == int(groups.sum())
    assert f"({int(groups.sum())} of {len(groups)} setting-and-seed groups on the asserted seeds have every row passed)" in note
    assert "setting checks" not in note
    # a parameter row passes on interval and tolerance, a bin row on tolerance, when the stage passed
    assert table[table["role"] == "asserted"]["setting"].nunique() == 4


def test_targets_and_averages(committed):
    """Every calibration and asserted bin row with hits has a finite target (planted) and bin_average; bin{b}_target_vs_average and the
    default-step and recovery-step relative errors of the numbers file are recomputed from the table."""
    table, numbers = committed["table"], committed["numbers"]
    bins = table[(table["quantity"] == "bin") & table["role"].isin(["calibration", "asserted"]) & (floats(table["hits"]) > 0)]
    assert len(bins) > 1000
    assert np.isfinite(floats(bins["planted"])).all() and np.isfinite(floats(bins["bin_average"])).all()
    assert (floats(bins["planted"]) > 0).all() and (floats(bins["bin_average"]) > 0).all()
    pooled = numbers[(numbers["family"] == "pooled") & numbers["name"].str.match(r"bin\d+_")]
    got = {(r["version"], r["series"], r["name"]): float(r["value"]) for _, r in pooled.iterrows()}
    n_target = n_default = n_recovery = 0
    for version in load.VERSIONS:
        for setting in SETTINGS:
            fit = FIT_OF[setting]
            mine = table[(table["version"] == version) & (table["setting"] == setting) & (table["fit"] == fit) & (table["quantity"] == "bin")]
            asserted = mine[mine["role"] == "asserted"]
            for b in sorted(set(asserted["bin"].astype(int))):
                a = asserted[asserted["bin"] == str(b)]
                want = float(np.mean(floats(a["planted"]) / floats(a["bin_average"]) - 1))
                assert got[(version, setting, f"bin{b}_target_vs_average")] == pytest.approx(want, rel=1e-5, abs=1e-7), (version, setting, b)
                n_target += 1
                if setting not in DEFAULT_STEP_SETTINGS:
                    continue
                for name, frame_ in (("default", mine[mine["role"] == "default_step"]),
                                     ("recovery", mine[(mine["role"] == "calibration") & mine["seed"].astype(int).isin(DEFAULT_SEEDS)])):
                    f = frame_[frame_["bin"] == str(b)]
                    if f.empty:
                        continue
                    planted = floats(f["planted"])
                    want = float(np.mean((floats(f["estimate"]) - planted) / planted))
                    assert got[(version, setting, f"bin{b}_{name}_rel_error")] == pytest.approx(want, rel=1e-5, abs=1e-7), (version, setting, b, name)
                    n_default += name == "default"
                    n_recovery += name == "recovery"
    assert n_target == sum(k[2].endswith("_target_vs_average") for k in got) > 100
    assert n_default == sum(k[2].endswith("_default_rel_error") for k in got) > 50
    assert n_recovery == sum(k[2].endswith("_recovery_rel_error") for k in got) > 50


def test_guard_and_chance_recomputed(committed, rule):
    """n_bias_flags is the count of asserted tolerance rows with bias_ok False and equals the recomputed guard; bias_crit is the formula for
    n_asserted; every flagged quantity is named in the note; the bounds, the chance figures and the old-rule part are recomputed."""
    tolerances, note = committed["tolerances"], committed["note"]
    numbers = numbers_of(committed)
    asserted = tolerances[tolerances["asserted"] == "True"]
    assert len(asserted) == rule["n_asserted"] == int(float(numbers["n_asserted"]))
    flagged = asserted[asserted["bias_ok"] == "False"]
    assert len(flagged) == rule["n_bias_flags"] == int(float(numbers["n_bias_flags"]))
    t_stat = floats(asserted["mean_error"]) / floats(asserted["se_error"])
    np.testing.assert_allclose(floats(asserted["bias_t"]), t_stat, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(floats(asserted["bias_crit"]), rule["bias_crit"], rtol=1e-6)
    assert ((np.abs(t_stat) <= rule["bias_crit"]) == (asserted["bias_ok"] == "True").to_numpy()).all()
    assert (tolerances[tolerances["asserted"] != "True"]["bias_ok"] == "").all()
    assert f"{len(flagged)} of {len(asserted)} asserted quantities are flagged" in note
    assert f"c = {rule['bias_crit']:.2f}" in note
    for _, t in flagged.iterrows():
        name = f"{t['setting']} {t['quantity']}" + ("" if t["bin"] == "" else f" {int(t['bin'])}") + ("" if t["fit"] == "param" else f" ({t['fit']})")
        assert name in note, name
    if len(flagged) == 0:
        assert "Flagged:" not in note
    for name in ("n_asserted", "n_bias_flags", "n_tol_checks", "n_interval_checks", "tol_miss_bound", "interval_miss_bound", "n_tol_misses",
                 "n_interval_misses"):
        assert float(numbers[name]) == rule[name], name
    for name in ("bias_crit", "tol_chance_per_check", "p_guard_false_flag", "p_tol_within_bound", "p_interval_within_bound",
                 "p_pass_unbiased", "p_old_rule_tol_part"):
        assert float(numbers[name]) == pytest.approx(rule[name], rel=1e-6, abs=1e-9), name
    assert float(numbers["tol_miss_level"]) == float(numbers["interval_miss_level"]) == LEVEL
    assert float(numbers["bias_family_alpha"]) == FAMILY_ALPHA and float(numbers["interval_chance_per_check"]) == 0.05
    assert float(numbers["tol_sd_multiple"]) == TOL_SD_MULTIPLE and int(float(numbers["n_calib"])) == len(CALIB)
    assert 0.9 < rule["p_pass_unbiased"] < 0.95  # the figure the owner accepted before the run; the note never says it meets 0.95
    assert "0.95" not in note.replace("0.05", "")


def test_pass_rule_paragraph(committed, rule):
    """The note says the pass rule was changed after the first recovery run failed and gives the chance of the old rule as the reason, the
    two bounds with their derivation, this run's counts against them, and the result of the same rule with the bin average as target."""
    note = committed["note"]
    numbers = numbers_of(committed)
    paragraph = next(p for p in note.split("\n\n") if p.startswith("Pass rule."))
    first_checks = len(first_run_table("asserted"))  # the first run's own asserted rows: one tolerance check each, read from the stored table
    assert first_checks == 324
    first_part = (1 - rule["tol_chance_per_check"]) ** first_checks
    old_part = round(100 * rule["p_old_rule_tol_part"])
    assert (f"Pass rule. The first recovery run of this check (commit 46dacde, 10 Dec 2026) asked every tau, nu and beta to lie inside its interval "
            "and its tolerance, every bin to lie inside its tolerance, and at most one bin per setting and seed to lie outside its interval. "
            f"It had {first_checks} tolerance checks; this run has {rule['n_tol_checks']}. An unbiased estimate passes the tolerance part of that "
            f"rule alone with probability about {round(100 * first_part)}% over {first_checks} checks and about {old_part}% over "
            f"{rule['n_tol_checks']} checks, so that rule failed a correct estimator by chance in about {round(100 * (1 - first_part))}% of runs of "
            f"{first_checks} checks. That run failed, and the rule was changed after it: it now counts misses (the owner's choice of 13 Dec 2026, "
            "fixed in code before this run). The stage passes when ") in paragraph
    assert (round(100 * first_part), old_part, round(100 * (1 - first_part))) == (36, 27, 64)
    assert note.count("changed after") == 1 and "after the first recovery run failed" not in note
    assert f"at most {rule['tol_miss_bound']} of the {rule['n_tol_checks']} checks miss their {TOL_SD_MULTIPLE}-sd tolerance" in paragraph
    assert f"at most {rule['interval_miss_bound']} of the {rule['n_interval_checks']} intervals miss" in paragraph
    assert "97.5% point of a binomial count" in paragraph
    assert f"{rule['tol_chance_per_check']:.5f} for a tolerance (twice the upper tail of t at {TOL_SD_MULTIPLE} with {rule['n_calib'] - 1} degrees of freedom)" in paragraph
    assert "5% for a 95% interval" in paragraph
    assert f"passes with probability about {round(100 * rule['p_pass_unbiased'])}%" in paragraph
    assert "The owner accepted before this run this pass probability" in paragraph
    assert (f"This run: {rule['n_bias_flags']} of {rule['n_asserted']} asserted quantities flagged by the guard, {rule['n_tol_misses']} of "
            f"{rule['n_tol_checks']} tolerance checks missed (bound {rule['tol_miss_bound']}), {rule['n_interval_misses']} of "
            f"{rule['n_interval_checks']} interval checks missed (bound {rule['interval_miss_bound']})") in paragraph
    flags, passes = old_target_from_tables(committed["table"], committed["tolerances"], rule)
    assert int(float(numbers["n_bias_flags_bin_average"])) == flags and int(float(numbers["old_target_passes"])) == passes
    ending = "passes" if passes else "fails"
    assert f"With the planted bin average as the target the same rule gives {flags} flags and {ending}." in paragraph
    assert not re.search(r"\b(?:[ABCW][0-9]|G-07-\d|07-\d{2}|decision [A-D])\b", note), "a planning label is in the note"


def test_no_bare_cause_letters_real(committed):
    """The committed note names the causes in words, never by a bare letter: no "(A)", "(B)" or "(C)", and no whole-word capital A, B or C
    except "Person A", the article "A" at the start of a line, sentence or table cell, and Table, Panel, Figure and Group labels."""
    note = committed["note"]
    label = re.compile(r"(Table|Panel|Figure|Group|Person) $")
    assert not re.search(r"\((A|B|C)\)", note)
    for m in re.finditer(r"(?<![\w'])([ABC])(?![\w'])", note):
        before, after = note[:m.start()], note[m.end():]
        if label.search(before):
            continue
        if m.group(1) == "A" and (re.search(r"(^|\n)[ \t]*$", before) or before.endswith((". ", ": ", "| "))) and not re.match(r" [A-Z](?![\w'])", after):
            continue
        raise AssertionError(f"bare cause letter {m.group(1)!r} in ...{note[max(0, m.start() - 40):m.end() + 40]!r}...")
    for words in ("month-factor bias", "wide-bin shape of the curve", "in-batch lag"):
        assert words in note, words


def test_earlier_runs_stated(committed):
    """Every EARLIER_RUNS entry names a commit that exists whose numbers file has the entry's step and counts, and the note states it; with
    EARLIER_RUNS empty the note has no earlier-run sentence."""
    mod = stage_module()
    note = committed["note"]
    if not mod.EARLIER_RUNS:
        assert "earlier full run" not in note
        return
    for entry in mod.EARLIER_RUNS:
        done = subprocess.run(["git", "cat-file", "-e", f"{entry['commit']}^{{commit}}"], capture_output=True, cwd=ROOT)
        if done.returncode != 0:
            pytest.skip(f"the commit {entry['commit']} of an earlier run is not in the history of HEAD (a shallow clone, a squash merge or a rebase "
                        "takes it away): its numbers cannot be checked here")
        old = frame("numbers_aging_recovery.csv", ref=entry["commit"])
        wide = old[(old["version"] == "") & (old["family"] == "") & (old["series"] == "")]
        values = dict(zip(wide["name"], wide["value"]))
        assert float(values["recovery_step"]) == pytest.approx(load.SIM_STEP / entry["divisor"], rel=1e-6)
        assert int(float(values["n_bias_flags"])) == entry["n_bias_flags"]
        assert int(float(values["n_tol_misses"])) == entry["n_tol_misses"]
        assert int(float(values["n_interval_misses"])) == entry["n_interval_misses"]
        assert f"1/{entry['divisor']:g} of the default step (commit {entry['commit']})" in note
        assert f"{entry['n_bias_flags']} flagged" in note and f"{entry['n_tol_misses']} tolerance misses" in note


def test_seeds_disjoint(committed):
    """The calibration seeds (1 to 10) and the asserted seeds (101 to 103) share no seed, and the numbers file says so."""
    table, numbers = committed["table"], numbers_of(committed)
    calibration = set(table[table["role"] == "calibration"]["seed"].astype(int))
    asserted = set(table[table["role"] == "asserted"]["seed"].astype(int))
    assert calibration == set(CALIB) and asserted == set(ASSERTED)
    assert not calibration & asserted
    assert int(float(numbers["n_calib"])) == len(CALIB) and numbers["assert_seeds"] == ";".join(map(str, ASSERTED))
    assert int(float(numbers["n_boot"])) == 200 and numbers["provisional"] == "False"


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
        powers = tolerances[(tolerances["version"] == version) & (tolerances["setting"] == "power_nu1") & (tolerances["quantity"] == "bin")
                            & (tolerances["asserted"] == "True")]
        assert len(powers) >= 1, version  # the power-law bins are judged against their exact target too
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
    """mean_error, se_error and sd_error of the tolerance table are the mean, sd / sqrt(n) and sd (ddof 1) of the calibration rows of the csv.

    A calibration error is the estimate minus the planted value of the row (for a bin, the exact target of that network).
    """
    table, tolerances = committed["table"], committed["tolerances"]
    calibration = table[table["role"] == "calibration"].copy()
    calibration["error"] = floats(calibration["estimate"]) - floats(calibration["planted"])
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
    assert n_checked == len(tolerances) == 282
    asserted = tolerances[tolerances["asserted"] == "True"]
    asserted_bins = asserted[asserted["quantity"] == "bin"]
    assert len(asserted_bins) > 100 and (asserted_bins["min_hits"].astype(float) >= MIN_BIN_HITS).all()  # a thin bin is reported, not asserted


def test_handoff_sentence(committed):
    """The note names DELIV-04 and fitness_recovery.md, the four matched bases and the reason they are undefined here."""
    note = committed["note"]
    assert "DELIV-04" in note and "fitness_recovery.md" in note
    for base in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert base in note, base
    assert "carries no matched-base subtrees" in note and "aging_groups.csv" in note


def test_thin_bins_stated_from_the_data(committed):
    """No bin of the committed run was reported for too few hits and the smallest asserted bin has 192 hits on a calibration seed; the note says
    so and no longer carries the parenthetical about an exponential that leaves almost no hits."""
    tolerances, note = committed["tolerances"], committed["note"]
    assert not tolerances["reason"].str.contains("fewer than").any()
    bins = tolerances[(tolerances["asserted"] == "True") & (tolerances["quantity"] == "bin")]
    smallest = int(bins["min_hits"].astype(int).min())
    assert smallest == 192 and len(bins) > 100
    assert (f"otherwise it is reported (no bin was reported for too few hits: the smallest hit count of an asserted bin on a calibration seed "
            f"was {smallest:,}). The bootstrap") in note
    assert "almost no hits" not in note
    calibration = committed["table"]
    calibration = calibration[(calibration["role"] == "calibration") & (calibration["quantity"] == "bin")]
    hits = calibration.merge(bins[["version", "setting", "fit", "bin"]], on=["version", "setting", "fit", "bin"])["hits"].astype(int)
    assert int(hits.min()) == smallest  # the same figure from the rows of the calibration seeds


def test_month_bias_sentence_names_what_the_share_is_the_largest_of(committed):
    """The note quotes, for each version and fit of numbers_aging_month_bias.csv, the largest shift in the youngest three bins and the
    largest share of the half-width of the real interval in any bin, and does not say 'at most' of the quoted bins."""
    note = committed["note"]
    bias = frame("numbers_aging_month_bias.csv")
    one = lambda version, fit, name: float(bias[(bias["version"] == version) & (bias["family"] == fit) & (bias["series"] == "headline")
                                              & (bias["name"] == name)]["value"].iloc[0])
    parts = [f"{version}, {fit} fit: the largest shift in the youngest three bins is {one(version, fit, 'max_abs_shift_young'):.1%} and the largest "
             f"share of the half-width of its real 95% interval, in any bin, is {one(version, fit, 'max_shift_over_half_width'):.1%}"
             for version in load.VERSIONS for fit in ("joint", "beta1")]
    assert len(parts) == 6 and "; ".join(parts) + "." in note
    assert "of the half-width of its real 95% interval;" not in note and ", at most " not in note.split("UTC day instead of one", 1)[1].split("\n\n", 1)[0]


def test_step_choice_sentence_real(committed):
    """The note says, once, who chose 1/32 and when, and that the pass rule was fixed before the probe, with no number of the probe."""
    note = committed["note"]
    sentence = ("The owner chose 1/32 of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably leave "
                "too much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe.")
    assert note.count(sentence) == 1 and note.count("probe") == 2
    assert not re.search(r"probe[^.;]*(showed|found|measured|\d+(?:\.\d+)?%)", note)


def test_nu_step_comparison_real(committed):
    """The nu line of the step comparison is built here from aging_recovery.csv: the error of nu has no direction between the two steps (smaller
    on no_swarm, larger on average over the versions: 0.00766 against 0.00599), and the difference of the averages is within the spread of
    the error of nu between the calibration seeds."""
    note, table, numbers = committed["note"], committed["table"], numbers_of(committed)
    nu = table[(table["quantity"] == "nu") & (table["setting"] == "power_nu1")].copy()
    nu["error"] = floats(nu["estimate"]) - floats(nu["planted"])
    pair = {}
    for version in load.VERSIONS:
        part = nu[nu["version"] == version]
        pick = lambda role: part[(part["role"] == role) & part["seed"].astype(int).isin(DEFAULT_SEEDS)]["error"].mean()
        pair[version] = (abs(pick("default_step")), abs(pick("calibration")))
    spread = [float(np.std(nu[(nu["version"] == v) & (nu["role"] == "calibration")]["error"], ddof=1)) for v in load.VERSIONS]
    default, recovery = (float(np.mean([pair[v][i] for v in load.VERSIONS])) for i in (0, 1))
    assert (round(default, 5), round(recovery, 5)) == (0.00599, 0.00766)
    assert pair["no_swarm"][1] < pair["no_swarm"][0] and recovery > default and abs(recovery - default) < min(spread)
    word = lambda v: "larger" if pair[v][1] > pair[v][0] else "smaller"
    per_version = ", ".join(f"{word(v)} on {v} ({pair[v][1]:.3g} against {pair[v][0]:.3g})" for v in load.VERSIONS[:-1]) \
        + f" and {word(load.VERSIONS[-1])} on {load.VERSIONS[-1]} ({pair[load.VERSIONS[-1]][1]:.3g} against {pair[load.VERSIONS[-1]][0]:.3g})"
    line = ("Step comparison, power_nu1, nu: the error of nu, in absolute value, is about the same at the two steps, with no direction that three "
            f"seeds can show. Per version, at the recovery step against the default step, it is {per_version}. Averaged over "
            f"{', '.join(load.VERSIONS)} it is larger at the recovery step ({recovery:.3g} against {default:.3g}), and the difference of "
            f"{recovery - default:.3g} is within the spread between seeds: the standard deviation of the error of nu over the calibration seeds "
            f"is {min(spread):.3g} to {max(spread):.3g}.")
    assert line in note.split("\n")
    mean_abs = lambda name: np.mean([abs(float(numbers_by_version(committed, v, name))) for v in load.VERSIONS])
    assert (mean_abs("nu_default_error"), mean_abs("nu_recovery_error")) == pytest.approx((default, recovery), rel=1e-4)  # the numbers file agrees (the table holds 8 digits)


def numbers_by_version(committed, version, name):
    n = committed["numbers"]
    part = n[(n["version"] == version) & (n["family"] == "pooled") & (n["series"] == "power_nu1") & (n["name"] == name)]
    assert len(part) == 1, (version, name)
    return part["value"].iloc[0]


def committed_raw_rows(table):
    """The committed recovery table as the raw rows of the stage (python values; an asserted or reported row back to its raw role assert)."""
    def number(text):
        return float("nan") if text == "" else float(text)

    flags = {"True": True, "False": False, "": None}
    rows = []
    for r in table.to_dict("records"):
        d = dict(r)
        for name in ("sim_step", "planted", "estimate", "lo", "hi", "tol", "bin_average"):
            d[name] = number(r[name])
        d["bin"] = None if r["bin"] == "" else int(r["bin"])
        for name in ("seed", "hits", "k_trunc", "n_boot", "n_boot_failed"):
            d[name] = int(r[name])
        for name in ("converged", "covered", "within_tol", "passed", "stage_passed", "provisional"):
            d[name] = flags[r[name]]
        if d["role"] in ("asserted", "reported"):
            d["role"] = "assert"
        rows.append(d)
    return rows


def test_rule_functions_give_the_committed_verdict_and_rows(committed):
    """tolerance_rows, judge and stage_verdict over the committed calibration and asserted rows give back the committed tolerance table,
    the committed role, tol, within_tol, covered, passed and stage_passed of every row, and the committed counts and verdict.

    The rows are read from the committed csv text (8 significant digits), so the floats are compared to 1e-3 relative; the flags, the
    roles, the asserted set, the reasons and the counts must be equal."""
    mod = stage_module()
    table, tolerances, numbers = committed["table"], committed["tolerances"], numbers_of(committed)
    raw = committed_raw_rows(table)
    computed = mod.tolerance_rows(raw)
    assert len(computed) == len(tolerances) == 282
    flags = {"True": True, "False": False, "": None}
    for got, want in zip(computed, tolerances.to_dict("records")):
        assert (got["version"], got["setting"], got["quantity"], got["fit"]) == (want["version"], want["setting"], want["quantity"], want["fit"])
        assert (got["bin"] is None and want["bin"] == "") or got["bin"] == int(want["bin"]), (got, want)
        assert got["asserted"] is flags[want["asserted"]] and got["reason"] == want["reason"], (got, want)
        assert (got["n_calib"], got["min_hits"]) == (int(want["n_calib"]), int(want["min_hits"])), (got, want)
        assert got["bias_ok"] is flags[want["bias_ok"]], (got, want)
        for name in ("mean_error", "se_error", "sd_error", "tol", "bias_t", "bias_crit"):
            if want[name] == "":
                assert math.isnan(got[name]), (name, got, want)
            else:
                assert got[name] == pytest.approx(float(want[name]), rel=1e-3, abs=1e-6), (name, got, want)
    judged_rows = mod.judge(raw, computed)
    assert len(judged_rows) == len(table)
    for got, want in zip(judged_rows, table.to_dict("records")):
        assert got["role"] == want["role"], (got, want)
        for name in ("covered", "within_tol", "passed", "stage_passed"):
            assert got[name] is flags[want[name]], (name, got, want)
        if want["tol"] == "":
            assert math.isnan(got["tol"])
        else:
            assert got["tol"] == pytest.approx(float(want["tol"]), rel=1e-6)
    verdict = mod.stage_verdict(judged_rows, computed)
    for name in ("n_tol_checks", "n_tol_misses", "tol_miss_bound", "n_interval_checks", "n_interval_misses", "interval_miss_bound",
                 "n_asserted", "n_bias_flags"):
        assert verdict[name] == int(float(numbers[name])), name
    assert verdict["passes"] is True and int(float(numbers["stage_passes"])) == 1
    design = mod.design_keys(load.VERSIONS, mod.SETTING_NAMES)  # no network failed and no quantity of the design is missing in the committed run
    assert len(design) == 141
    full = mod.stage_verdict(judged_rows, computed, design)
    assert (full["n_unusable"], full["n_missing"], full["passes"]) == (0, 0, True)
    assert {k for k in design if (k[0], k[1], k[2], k[3], k[4]) in {mod._key(t) for t in computed if t["asserted"]}} == set(design)
    assert (verdict["n_asserted"], verdict["n_tol_checks"], verdict["n_tol_misses"], verdict["n_interval_misses"], verdict["n_bias_flags"]) == (141, 423, 0, 0, 0)


def test_note_mode_reproduces_the_committed_note(committed, tmp_path):
    """aging_recovery.py --note on the committed tables (and the committed month-bias numbers) writes aging_recovery.md byte for byte as
    committed: no run setting is a constant of the stage that could have drifted from the run, and no network is grown (no data folder)."""
    import os
    import sys

    results = tmp_path / "results"
    folder = results / "rq2"
    folder.mkdir(parents=True)
    for name in ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", "numbers_aging_month_bias.csv"):
        (folder / name).write_bytes(blob(f"results/rq2/{name}"))
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(tmp_path / "no-such-data"), HFG_RESULTS=str(results))
    done = subprocess.run([sys.executable, str(ROOT / "rq2_growth" / "aging_recovery.py"), "--note"], capture_output=True, text=True,
                          encoding="utf-8", cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    assert (folder / "aging_recovery.md").read_bytes() == blob("results/rq2/aging_recovery.md")
