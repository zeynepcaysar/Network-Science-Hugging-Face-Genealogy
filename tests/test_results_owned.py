"""Every committed file of results/rq2 has one script behind it, and every script its numbers file (D-02, DELIV-03).

The names and the bytes are those of HEAD (tests/git_history.py), so the module needs git and no data. The table is in
rq2_growth/rq2lib/steps.py; a stage that has an OUTPUTS constant is read from its source without being imported.

Run from the repo root after activating the venv:  python -m pytest tests/test_results_owned.py
"""
import ast
import csv
import importlib
import io
from pathlib import Path

import pytest

import git_history
import load

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "rq2_growth"
NUMBERS_HEADER = ["stage", "version", "family", "series", "name", "value"]
NO_NUMBERS_FILE = {"freeze_official.py", "freeze_groups.py", "freeze_before_correction.py", "checkpoint_pack.py"}
# files that a script writes beside its OUTPUTS constant: its docstring names them, no constant does
BESIDE_THE_CONSTANT = {"aging_spread.py": {"aging_spread_families.csv", "numbers_aging_spread_families.csv", "aging_spread_families.md"}}


def table():
    steps = importlib.import_module("rq2lib.steps")
    assert hasattr(steps, "OUTPUTS"), "rq2lib/steps.py has no OUTPUTS table"
    return steps


def committed():
    """The names of the files of results/rq2 at HEAD, sorted."""
    listed = git_history.text_of("ls-tree", "--name-only", "HEAD", "results/rq2/").splitlines()
    return sorted(path.removeprefix("results/rq2/") for path in listed)


def constants(script):
    """The names in the top-level *OUTPUTS constants of a script, or None when it has none."""
    found = None
    for node in ast.parse((STAGE_DIR / script).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.endswith("OUTPUTS") for t in node.targets):
            code = compile(ast.Expression(node.value), script, "eval")
            found = (found or set()) | set(eval(code, {"__builtins__": {"tuple": tuple}, "load": load}))
    return found


def scripts(steps):
    """Every script of rq2_growth/ that the lists name."""
    return sorted({step.script for step in steps.STEPS} | set(steps.NOT_RUN))


def test_every_file_has_one_owner():
    steps = table()
    owners = {name: [] for name in committed()}
    assert owners, "HEAD has no file in results/rq2/"
    for script in scripts(steps):
        for name in steps.outputs_of(script):
            if name in owners:
                owners[name].append(script)
    for name in steps.BY_HAND:
        if name in owners:
            owners[name].append("by hand")
    nobody = [name for name, found in owners.items() if not found]
    several = {name: found for name, found in owners.items() if len(found) > 1}
    assert not nobody and not several, f"no script writes: {nobody}; more than one owner: {several}"


def test_every_declared_output_is_committed():
    steps = table()
    there = set(committed())
    declared = {name for script in scripts(steps) for name in steps.outputs_of(script)} | set(steps.BY_HAND)
    assert sorted(declared - there) == []


def test_declared_outputs_equal_the_stage_constants():
    steps = table()
    checked = 0
    for script in scripts(steps):
        named = constants(script)
        if named is None:
            continue
        checked += 1
        declared = set(steps.outputs_of(script))
        assert declared == named | BESIDE_THE_CONSTANT.get(script, set()), script
    assert checked >= 20, "the constants of the stages were not found"


def test_every_stage_has_its_numbers_file():
    steps = table()
    without = set()
    for script in scripts(steps):
        numbers = {name for name in steps.outputs_of(script) if name.startswith("numbers_")}
        own = f"numbers_{Path(script).stem}.csv"
        if not numbers:
            without.add(script)
        if own not in numbers or len(numbers) > 1:
            assert steps.NUMBERS_EXCEPTIONS.get(script, "").strip(), f"{script} writes {sorted(numbers)} and is not in NUMBERS_EXCEPTIONS"
        else:
            assert script not in steps.NUMBERS_EXCEPTIONS, f"{script} has one numbers file of its own name: no exception is needed"
    assert without == NO_NUMBERS_FILE
    assert set(steps.NUMBERS_EXCEPTIONS) <= set(scripts(steps))


def test_every_committed_numbers_file_has_the_six_columns_and_one_stage():
    files = [name for name in committed() if name.startswith("numbers_") and name.endswith(".csv")]
    assert len(files) >= 40
    for name in files:
        text = git_history.blob_at("HEAD", f"results/rq2/{name}").decode("utf-8")
        header, *rows = list(csv.reader(io.StringIO(text, newline="")))
        assert header == NUMBERS_HEADER, name
        assert rows, name
        assert len({row[0] for row in rows}) == 1, name


def test_owner_of():
    steps = table()
    assert steps.owner_of("numbers_release_small.csv") == "releases.py"
    assert steps.owner_of("params_quant_collapsed.csv") == "kernel_families.py"
    assert steps.owner_of("before_correction.csv") == "freeze_before_correction.py"
    assert steps.owner_of("checkpoint2_qa.md").startswith("written by hand")
    for unknown in ("no_such_file.csv", "params_{version}.csv"):
        with pytest.raises(KeyError):
            steps.owner_of(unknown)
    with pytest.raises(KeyError):
        steps.outputs_of("no_such_script.py")
    assert steps.outputs_of("freeze_official.py") == ()
