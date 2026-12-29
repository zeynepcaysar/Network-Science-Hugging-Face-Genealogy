"""Tests for the OUT-03 stage rq2_growth/fitness_outside.py on the generated four-family dataset (OUT-03; D-08, D-12; plan 06-05).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files, a frozen official list),
the outside and size tables (downloads planted to rise with a node's child count, with missing values) and the stage inputs of the
D-08 order (a small null, a passing rule table tied to it, a stub group table). It copies the results folder three times and runs
the stage in subprocesses from a folder that is neither the repo root nor rq2_growth/: a no_swarm run with 1 worker and again with
2 workers (both --provisional, 20 replicates), the same run in a results folder whose rule table was deleted (the preflight refuses,
exit 4), and the subset run without --provisional (exit 2). The tests read the written files. The numbers are fixture numbers, a
wiring check; the real OUT-03 run is in plan 06-09, after the rule has been shown to the user (D-08). Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_outside.py
"""
import ast
import importlib
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_outside.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
TABLE_COLUMNS = ["version", "set", "measure", "role", "n", "n_dropped", "rho", "rho_lo", "rho_hi", "rho_unadjusted", "reps", "provisional"]
OUTPUT_NAMES = ("fitness_outside.csv", "numbers_fitness_outside.csv", "fitness_outside.md", "fitness_outside_forest.png")
SETS = ("headline", "shrunk_all_parents")
MEASURES = (("downloads_per_day", "primary"), ("downloads_30d", "secondary"), ("likes", "secondary"), ("log_params", "primary"),
            ("official", "control"))
REPS = 20


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(folder / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build everything and run the stage: 1 worker, 2 workers, without the rule table, and without --provisional."""
    base = tmp_path_factory.mktemp("fitness_outside")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    fitness_fixture.write_outside(external, data)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    folders = {}
    for name in ("res1", "res2", "res3", "res4"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res3"] / "rq2" / "fitness_rule.csv").unlink()
    paths = ("--groups", external / "groups.parquet", "--outside", external / "outside_measures.parquet", "--size",
             external / "model_size.parquet", "--official", external / "official_list.csv")
    common = ("--versions", "no_swarm", "--reps", REPS) + paths
    out = {}
    for key, folder, workers, extra in (("first", "res1", 1, ("--provisional",)), ("second", "res2", 2, ("--provisional",)),
                                        ("norule", "res3", 1, ("--provisional",)), ("third", "res4", 1, ())):
        out[key] = fitness_fixture.run(STAGE, *common, "--max-workers", workers, *extra, data=data, results=folders[folder],
                                       cwd=base / "elsewhere")
    return SimpleNamespace(base=base, data=data, external=external, expected=expected, inputs=inputs, before=before,
                           after=listing(REPO_RESULTS), **folders, **out)


def test_outside_refused_without_rule(runs):
    """Without fitness_rule.csv the stage exits 4, names the rule table, and writes none of its four files."""
    assert runs.norule.returncode == 4, runs.norule.stderr
    assert "fitness_rule" in runs.norule.stderr
    for name in OUTPUT_NAMES:
        assert not (runs.res3 / "rq2" / name).exists(), name


def test_outside_table(runs):
    """2 sets x 5 measures rows for no_swarm; finite rho on the downloads rows; counts add up; the planted downloads relation shows."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_outside")
    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == len(SETS) * len(MEASURES) and set(table["version"]) == {"no_swarm"} and set(table["provisional"]) == {"True"}
    assert [(r.set, r.measure, r.role) for r in table.itertuples()] == [(s, m, role) for s in SETS for m, role in MEASURES]
    assert set(table["reps"]) == {str(REPS)}
    sizes = {}
    for (name,), part in table.groupby(["set"]):
        sizes[name] = {int(n) + int(d) for n, d in zip(part["n"], part["n_dropped"])}
        assert len(sizes[name]) == 1, name  # n + n_dropped is the set size for every measure of the set
    assert min(next(iter(s)) for s in sizes.values()) > 20
    shrunk = table[table["set"] == "shrunk_all_parents"].set_index("measure")
    for measure in ("downloads_per_day", "downloads_30d"):
        row = shrunk.loc[measure]
        rho, lo, hi = float(row["rho"]), float(row["rho_lo"]), float(row["rho_hi"])
        assert np.isfinite([rho, lo, hi, float(row["rho_unadjusted"])]).all(), measure
        assert lo <= rho <= hi, measure
        assert int(row["n"]) > 0 and int(row["n_dropped"]) >= 0
    assert float(shrunk.loc["downloads_30d", "rho"]) > 0  # the fixture plants downloads that rise with a node's child count
    assert int(shrunk.loc["likes", "n_dropped"]) > 0 and int(shrunk.loc["log_params", "n_dropped"]) > 0  # missing values are counted
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_outside_official_family_only(runs):
    """The official rows are labelled control, and the numbers file records the family nodes the control ran on."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_outside")
    official = table[table["measure"] == "official"]
    assert len(official) == 2 and set(official["role"]) == {"control"}
    numbers = read(runs.res1, "numbers_fitness_outside")
    assert set(numbers["stage"]) == {"fitness_outside"}
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "n_official_family_nodes")]
    assert len(row) == 1 and int(row["value"].iloc[0]) > 0
    for column in ("rho", "rho_lo", "rho_hi"):
        assert len(numbers[(numbers["family"] == "downloads_per_day") & (numbers["series"] == "headline") & (numbers["name"] == column)]) == 1


def test_outside_byte_identical(runs):
    """1 worker and 2 workers write the same bytes in every output, the figure included."""
    assert runs.first.returncode == 0 and runs.second.returncode == 0, runs.second.stderr
    for name in OUTPUT_NAMES:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name


def test_outside_needs_provisional(runs):
    """The subset run without --provisional exits 2 and writes none of the four files."""
    assert runs.third.returncode == 2, runs.third.stderr
    assert "--provisional" in runs.third.stderr
    for name in OUTPUT_NAMES:
        assert not (runs.res4 / "rq2" / name).exists(), name


def test_outside_note_wording(runs):
    """The note says correlation, names downloads_all_time per day as the primary measure, points the four matched bases to
    fitness_sensitivity.md with no due date or plan number in that section, carries no preliminary label (nor does the figure caption)
    and uses none of the forbidden claims."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness_outside.md").read_text(encoding="utf-8")
    low = text.lower()
    assert "correlation" in low
    assert "downloads_all_time" in text and "per day" in low and "primary" in low
    bases = text.split("## Matched base models", 1)[1].split("\n## ", 1)[0]
    for label in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert label in bases, label
    assert "fitness_sensitivity.md" in bases
    assert "Thu 17 Dec" not in text and not re.search(r"\bdue\b|\bDec\b|\b\d\d-\d\d\b", bases)
    assert "preliminary" not in low and "family nodes" in low
    assert "preliminary" not in importlib.import_module("fitness_outside").FIGURE_CAPTION.lower()
    for word in ("proves", "causes", "ground truth"):
        assert word not in low, word


def test_outside_reading_calls_clean():
    """An AST walk finds no argument of a reading or standard_readings call that names an official variable (FIT-01, D-01)."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
             (getattr(n.func, "id", None) or getattr(n.func, "attr", None)) in ("reading", "standard_readings")]
    assert calls, "the stage must call standard_readings"
    for call in calls:
        for part in list(call.args) + [k.value for k in call.keywords]:
            names = {n.id for n in ast.walk(part) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(part) if isinstance(n, ast.Attribute)}
            assert not any("official" in name.lower() for name in names), names
        assert not any("official" in (k.arg or "").lower() for k in call.keywords)
