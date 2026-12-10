"""Tests for the D-02 / D-04 sensitivity stage rq2_growth/fitness_sensitivity.py on the generated four-family dataset (FIT-01 to FIT-04,
OUT-03; D-02, D-04, D-05, D-08, D-15; plan 06-12).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files with headline and all_k rows,
a frozen official list), the outside and size tables and the stage inputs of the D-08 order (a small null, a passing rule table tied
to it, a stub group table). The stage runs in subprocesses from a folder that is neither the repo root nor rq2_growth/, always with
HFG_DATA and HFG_RESULTS at the fixture and with every input path given explicitly, so no run can fall back to a real file. The tests
read the written files. The numbers are fixture numbers, a wiring check; the fixture's families are small, so only the pooled
reading and Mistral have hits after the cutoff (plan 06-08): a hold-out column is asserted finite only where such hits exist and is
an empty cell elsewhere. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_sensitivity.py
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_sensitivity.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSION = "no_swarm"
REPS = 20
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
BASE_FAMILY = dict(zip(BASE_LABELS, FAMILIES))
RUNS = ("primary", "span12", "all_k")
SPAN = 12


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(folder / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def floats(series):
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build everything and run the stage in the fixture's own folders (never the real ones)."""
    base = tmp_path_factory.mktemp("fitness_sensitivity")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    fitness_fixture.write_outside(external, data)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    folders = {}
    for name in ("res1", "res2"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res2"] / "rq2" / "fitness_rule.csv").unlink()

    def run(folder, *extra, workers=1):
        res = folders[folder]
        paths = ("--rule", res / "rq2" / "fitness_rule.csv", "--groups", external / "groups.parquet", "--null", res / "rq2" / "fitness_null.csv",
                 "--outside", external / "outside_measures.parquet", "--size", external / "model_size.parquet", "--official",
                 external / "official_list.csv")
        return fitness_fixture.run(STAGE, "--versions", VERSION, "--reps", REPS, *paths, "--max-workers", workers, *extra,
                                   data=data, results=res, cwd=base / "elsewhere")

    out = {"first": run("res1", "--provisional"), "norule": run("res2", "--provisional")}
    return SimpleNamespace(base=base, data=data, results=results, external=external, expected=expected, inputs=inputs, before=before,
                           after=listing(REPO_RESULTS), run=run, folders=folders, **folders, **out)


# ---------------------------------------------------------------- refusal
def test_sensitivity_refused_without_rule(runs):
    """Without fitness_rule.csv the stage exits 4, names the rule table, and writes none of its files."""
    assert runs.norule.returncode == 4, runs.norule.stderr
    assert "fitness_rule" in runs.norule.stderr
    written = {p.name for p in (runs.res2 / "rq2").iterdir()}
    for name in ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv", "numbers_fitness_sensitivity.csv", "fitness_sensitivity.md",
                 "fitness_sensitivity.png"):
        assert name not in written, name


# ---------------------------------------------------------------- the tracer: the D-02 12-month run
def test_span12_tracer(runs):
    """The family readings have primary and span12 rows; a span12 row has a pool no larger than its primary row's, a finite rank
    correlation in [-1, 1] wherever at least three nodes are selected in both runs, and n_both_selected at most the smaller n_selected."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_sensitivity")
    primary = table[(table["run"] == "primary") & table["reading"].isin(FAMILIES)].set_index("reading")
    span = table[(table["run"] == "span12") & table["reading"].isin(FAMILIES)].set_index("reading")
    assert list(primary.index) == list(FAMILIES) and list(span.index) == list(FAMILIES)
    assert (span["span_months"] == str(SPAN)).all() and (primary["span_months"] == "").all()
    assert (span["n_pool"].astype(int) <= primary["n_pool"].astype(int)).all()
    assert (span["n_pool"].astype(int) < primary["n_pool"].astype(int)).any()  # the 12-month rule drops the young cohorts somewhere
    both = span["n_both_selected"].astype(int)
    assert (both <= np.minimum(span["n_selected"].astype(int), primary["n_selected"].astype(int))).all()
    rho = floats(span["rho_selected"])
    enough = both >= 3
    assert enough.any()
    assert np.isfinite(rho[enough]).all() and ((rho[enough] >= -1) & (rho[enough] <= 1)).all()
    assert rho[~enough].isna().all()


def test_span12_pool_rule(runs, monkeypatch):
    """The pool of a span12 reading holds only nodes that entered at least 12 months before the window end (D-02)."""
    import load
    monkeypatch.setattr(load, "DATA", runs.data)
    monkeypatch.setenv("HFG_RESULTS", str(runs.results))
    from rq2lib import fitness_real

    start, end = fitness_real.window()
    inp = fitness_real.real_inputs(VERSION, start, end)
    n_months = len(inp["months"])
    whole = fitness_real.standard_readings(inp)
    span = fitness_real.standard_readings(inp, span_months=SPAN)
    for name in ("pooled",) + FAMILIES:
        pool = span[name]["estimate"]["in_pool"]
        assert (inp["entry_month_index"][pool] <= n_months - SPAN).all(), name
        assert pool.sum() <= whole[name]["estimate"]["in_pool"].sum(), name
    assert span["pooled"]["estimate"]["in_pool"].sum() < whole["pooled"]["estimate"]["in_pool"].sum()
