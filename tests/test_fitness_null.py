"""Tests for the M1 null stage rq2_growth/fitness_null.py on the generated four-family dataset (FIT-03; D-06), plan 06-02 (tracer).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files, a frozen official list),
copies the params files into three result folders and runs the stage in subprocesses from a folder that is neither the repo root nor
rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at one of the copies: a subset run (no_swarm, 2 seeds, --provisional) with
1 worker and again with 2 workers, and the same subset without --provisional. The tests read the written files: the table layout,
the numbers file, byte identity across worker counts, the refusal of an unmarked partial run, and the planted a of the null (read
back from the numbers file) against the primary row of the params file. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_null.py
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_null.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
TABLE_COLUMNS = ["version", "seed", "reading", "kernel_a", "kernel_beta", "kernel_fit_note", "phi", "phi_converged", "sd_log_eta",
                 "n_pool", "n_selected", "node_share", "n_hits", "hit_share", "n_multi_family", "n_cohorts", "n_merged_cohorts",
                 "provisional"]
SEEDS = 2
ARGS = ("--versions", "no_swarm", "--seeds", SEEDS)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(runs, key, name):
    return pd.read_csv(getattr(runs, key) / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and run the stage: 1 worker, 2 workers (both --provisional) and 1 worker without --provisional."""
    base = tmp_path_factory.mktemp("fitness_null")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    folders = {}
    for name in ("res1", "res2", "res3"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    out = {}
    for key, workers, provisional in (("first", 1, True), ("second", 2, True), ("third", 1, False)):
        extra = ("--provisional",) if provisional else ()
        res = folders[{"first": "res1", "second": "res2", "third": "res3"}[key]]
        out[key] = fitness_fixture.run(STAGE, *ARGS, "--max-workers", workers, *extra, data=data, results=res, cwd=base / "elsewhere")
    return SimpleNamespace(base=base, data=data, expected=expected, before=before, after=listing(REPO_RESULTS), **folders, **out)


def test_null_stage_end_to_end(runs):
    """The subset run exits 0 and writes the table (2 pooled M1 rows, finite kernel beta, phi on or above its bound) and the numbers."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs, "res1", "fitness_null")
    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == SEEDS
    assert list(table["seed"]) == ["1", "2"]
    assert set(table["version"]) == {"no_swarm"} and set(table["reading"]) == {"pooled"} and set(table["provisional"]) == {"True"}
    assert np.isfinite(table["kernel_beta"].astype(float)).all()
    assert (table["phi"].astype(float) >= 1e-6).all()
    assert (table["n_pool"].astype(int) > 0).all()
    assert (table["n_hits"].astype(int) > 0).all()
    numbers = read(runs, "res1", "numbers_fitness_null")
    assert set(numbers["stage"]) == {"fitness_null"}
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "n_seeds")]
    assert list(row["value"]) == [str(SEEDS)]
    resolution = numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "rank_p_resolution")]
    assert float(resolution["value"].iloc[0]) == pytest.approx(1 / (1 + SEEDS), rel=1e-7)
    assert {"phi_mean", "phi_p97_5", "sd_log_eta_n"} <= set(numbers.loc[numbers["version"] == "no_swarm", "name"])
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_null_needs_provisional(runs):
    """The same subset without --provisional exits 2 and writes neither file."""
    assert runs.third.returncode == 2, runs.third.stderr
    assert "--provisional" in runs.third.stderr
    for name in ("fitness_null.csv", "numbers_fitness_null.csv"):
        assert not (runs.res3 / "rq2" / name).exists()


def test_null_byte_identical(runs):
    """1 worker and 2 workers write the same bytes (the output does not depend on the worker count)."""
    assert runs.first.returncode == 0 and runs.second.returncode == 0, runs.second.stderr
    for name in ("fitness_null.csv", "numbers_fitness_null.csv"):
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name


def test_null_m1_a_from_primary_row(runs):
    """The a of the simulated M1 net is the primary row's a of the version's params file (read back from the numbers file)."""
    numbers = read(runs, "res1", "numbers_fitness_null")
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "a_planted")]
    assert len(row) == 1
    assert float(row["value"].iloc[0]) == pytest.approx(runs.expected["primary_a"]["no_swarm"], rel=1e-7)
    assert runs.expected["primary_a"]["no_swarm"] != 1.0  # the fixture's primary a is not the simulator's default
