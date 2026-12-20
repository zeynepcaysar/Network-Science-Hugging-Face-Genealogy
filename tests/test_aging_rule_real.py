"""Checks of the committed rule test on networks that age (marked `data`; AGE-01; D-06), plan 07-07.

rq2_growth/aging_rule.py is tested on a fixture in tests/test_aging_rule.py; this module reads what the real run committed
(results/rq2/aging_rule.csv, numbers_aging_rule.csv and aging_rule.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the working
tree, so a local rerun stays invisible until it is committed). It checks that all sixty networks have a label (three versions, two cells,
ten seeds 401 to 410), that the counts of the numbers file are the counts of the rows, that the first line of the note is the verdict that
the agreed trigger gives on those rows (recomputed here from the csv, with the trigger written out independently of the module), that
the pre-registered rule table is the bytes it had before this plan, and that nothing is provisional.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_rule_real.py -m data -q -rs
"""
import hashlib
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import git_history

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
CELLS = ("pop_aging", "pop_fitness_aging")
SEEDS = tuple(range(401, 411))
LABELS = ("M0", "M1", "fitness_only", "M2", "undetermined")
RULE_MD5 = "ca7d420c2f226c3592f18f7863d37dd4"  # md5 of fitness_rule.csv as committed before this phase: the rule is pre-registered and never changed
# written here, independently of rq2lib.aging_verdict (D-06, user, 2026-12-10)
AGREED = "popularity, plus fitness or aging that we cannot separate"
CALLED = ("M2", "fitness_only")


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def table():
    return frame("aging_rule.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_aging_rule.csv")


def test_sixty_labels(table):
    """Three versions, two cells and ten seeds each, one row per network, every one with a label of the rule and the rule's id."""
    assert len(table) == 60
    keys = set(zip(table["version"], table["cell"], table["seed"].astype(int)))
    assert keys == {(v, c, s) for v in VERSIONS for c in CELLS for s in SEEDS}
    assert set(table["label"]) <= set(LABELS) and (table["label"] != "").all()
    assert set(table["rule_version"]) == {"fitness-rule-3"}
    with_fitness = table[table["cell"] == "pop_fitness_aging"]
    assert (with_fitness["sigma"] != "").all() and set(with_fitness["sigma_source"]) <= {"aging_fitness", "fitness_params"}
    without = table[table["cell"] == "pop_aging"]
    assert (without["sigma"] == "").all() and set(without["sigma_source"]) == {"none"}
    for version in VERSIONS:  # one sigma per version, from the second reading unless it was too small to plant
        assert with_fitness[with_fitness["version"] == version]["sigma"].nunique() == 1


def test_counts_match_rows(table, numbers):
    """Every count of numbers_aging_rule.csv is the count of the rows of aging_rule.csv, and the no-fitness totals are their sums."""
    def number(version, cell, name):
        row = numbers[(numbers["version"] == version) & (numbers["family"] == cell) & (numbers["name"] == name)]
        assert len(row) == 1, (version, cell, name)
        return int(row["value"].iloc[0])

    for version in VERSIONS:
        for cell in CELLS:
            part = table[(table["version"] == version) & (table["cell"] == cell)]
            assert number(version, cell, "n_networks") == len(part) == 10
            for label in LABELS:
                column = "n_undetermined" if label == "undetermined" else f"n_label_{label}"
                assert number(version, cell, column) == int((part["label"] == label).sum()), (version, cell, label)
            assert number(version, cell, "n_called_fitness") == int(part["label"].isin(CALLED).sum())
    without = table[table["cell"] == "pop_aging"]
    assert number("", "", "n_nofitness_networks") == len(without) == 30
    assert number("", "", "n_nofitness_called") == int(without["label"].isin(CALLED).sum())
    assert number("", "", "n_nofitness_undetermined") == int((without["label"] == "undetermined").sum())
    assert number("", "", "verdict_triggered") == int(without["label"].isin(CALLED).any())


def test_note_matches_verdict(table):
    """The note starts with the sentence exactly when one network without fitness, on any version, is labelled M2 or fitness_only; otherwise with the counts."""
    note = blob("aging_rule.md").decode("utf-8")
    without = table[table["cell"] == "pop_aging"]
    triggered = bool(without["label"].isin(CALLED).any())
    undetermined = int((without["label"] == "undetermined").sum())
    if triggered:
        assert note.startswith(AGREED + "\n")
    else:
        assert note.startswith(f"The rule read fitness in none of the 30 simulated networks with popularity and aging but without fitness; "
                               f"{undetermined} of them were undetermined.\n")
        assert AGREED not in note
    for version in VERSIONS:  # the committed label of the real pooled network is quoted beside the simulated ones, unchanged
        real = frame(f"fitness_{version}.csv").query("reading == 'pooled'")["label"].iloc[0]
        rows = [x for x in note.splitlines() if x.startswith(f"| {version} | pop")]
        assert len(rows) == 2 and all(x.rstrip(" |").endswith(real) for x in rows), version
    for base in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert base in note


def test_rule_and_thresholds_unchanged(table):
    """fitness_rule.csv at HEAD has the md5 it had before this phase, and the thresholds in aging_rule.csv are the ones of that table."""
    assert hashlib.md5(blob("fitness_rule.csv")).hexdigest() == RULE_MD5
    rule = frame("fitness_rule.csv")
    assert set(rule["rule_version"]) == {"fitness-rule-3"}
    for version in VERSIONS:
        for name in ("phi", "gain", "kernel_beta", "fe_beta"):
            value = float(rule[(rule["version"] == version) & (rule["threshold"] == name)]["value"].iloc[0])
            used = table[table["version"] == version][f"t_{name}"].astype(float)
            assert ((used - value).abs() <= 1e-6 * abs(value)).all(), (version, name)


def test_no_provisional(table, numbers):
    """No row of the table and no number of the file is provisional, and the note says nothing of a provisional run."""
    assert set(table["provisional"]) == {"False"}
    flag = numbers[(numbers["version"] == "") & (numbers["name"] == "provisional")]
    assert list(flag["value"]) == ["False"]
    assert "Provisional run" not in blob("aging_rule.md").decode("utf-8")


# ================================================================ plan 07-25: the note says which step shift the networks carry
NOTE_COMMIT_SUBJECT = "docs(07-25): aging_rule.md states the simulator step of its networks"
TABLES = ("aging_rule.csv", "numbers_aging_rule.csv")
STEP_SETTINGS = ("step_beta1", "step_joint")  # the settings of the recovery check that grow networks from the step curve
OLD_STEP_SENTENCE = "first second of a batch"


def one_value(numbers_frame, version, family, name, series=""):
    """The one value of a numbers row; the assert says which row is missing or doubled."""
    part = numbers_frame[(numbers_frame["version"] == version) & (numbers_frame["family"] == family) & (numbers_frame["name"] == name)
                         & (numbers_frame["series"] == series)]
    assert len(part) == 1, (version, family, name, series, len(part))
    return float(part["value"].iloc[0])


def percent_range(values):
    """'low to high' of the printed percents ('low' alone when they print equal)."""
    low, high = f"{min(values):.1%}", f"{max(values):.1%}"
    return low if low == high else f"{low} to {high}"


def test_rule_note_step_sentence_real():
    """The committed note holds the step sentence (the default step, the recovery step and the youngest-bin errors of the committed
    numbers_aging_recovery.csv) once, in the paragraph on the networks, and not the fixed batch-start sentence it replaced."""
    note = blob("aging_rule.md").decode("utf-8")
    recovery = frame("numbers_aging_recovery.csv")
    assert len(recovery) > 0  # the rows the sentence is built from exist before anything is compared
    default = one_value(recovery, "", "", "default_step")
    recovery_step = one_value(recovery, "", "", "recovery_step")
    assert recovery_step < default
    errors = {b: [one_value(recovery, v, "pooled", f"bin{b}_default_rel_error", s) for v in VERSIONS for s in STEP_SETTINGS] for b in (0, 1)}
    assert all(len(values) == 6 for values in errors.values())
    step = (f"Networks grown for the decision rule test of this note with the 12-step curve at the simulator's default step ({default:g}) carry "
            f"the shift of the youngest age bins that the recovery check measures there: the mean relative error of the step value against the "
            f"no-noise target is {percent_range(errors[0])} in age bin 0 and {percent_range(errors[1])} in age bin 1 over {', '.join(VERSIONS)} "
            f"and the settings {' and '.join(STEP_SETTINGS)}. The recovery check grows its networks at a step of {recovery_step:g}, and "
            f"`results/rq2/aging_recovery.md` gives the exact in-batch draws.")
    assert note.count(step) == 1
    paragraph = [p for p in note.split("\n\n") if step in p]
    assert len(paragraph) == 1 and "Their aging is separable" in paragraph[0]
    assert "whether the shift changes any label has not been tested" in paragraph[0] and "not rerun at the finer step" in paragraph[0]
    assert "limit on an aging curve that differs by degree stands" in paragraph[0]
    assert "These are limits of the test, not reasons to read the labels differently." not in note
    assert OLD_STEP_SENTENCE not in note


def test_rule_tables_unchanged_by_note_rerun():
    """aging_rule.csv and numbers_aging_rule.csv are byte-identical in the commit that regenerated the note and in its parent, and that commit
    changed only the note. The fact is the commit's own (it is compared with its parent, never with HEAD), so a later rerun of the stage
    cannot break it; the test skips with a reason when the history does not have the commit."""
    commit = git_history.require_commit(NOTE_COMMIT_SUBJECT)
    parent = git_history.parent_of(commit)
    assert git_history.files_changed(commit) == ["results/rq2/aging_rule.md"]
    for name in TABLES:
        before = git_history.blob_at(parent, f"results/rq2/{name}")
        assert len(before) > 0, name
        assert git_history.blob_at(commit, f"results/rq2/{name}") == before, name
