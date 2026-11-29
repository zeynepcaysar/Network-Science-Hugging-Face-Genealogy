"""Tests for the headline kernel stage rq2_growth/kernel_families.py on a generated dataset (KERN-02, KERN-03, KERN-04; D-01, D-04
to D-07), pooled four-family group of plan 05-03.

The module fixture builds the Qwen dataset of tests/pilot_fixture.py (plus its Llama root and child, so the pooled net holds two
families), freezes an official list for it and runs the stage twice in subprocesses from a folder that is neither the repo root
nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder, 20 provisional replicates. The tests then
read the written files: the exact file names, byte identity of the two runs, the D-04 layout of the parameter files (44 columns
in a fixed order, exactly one primary row per version), the pooled row numbers, the rule that fewer than 1,000 replicates need
--provisional, and the refusal of data the frozen list does not belong to. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_stage.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import pilot_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_families.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
EXPECTED_OUTPUTS = ("numbers_kernel_families.csv", "params_full.csv", "params_no_swarm.csv", "params_quant_collapsed.csv")
VERSIONS = ("full", "no_swarm", "quant_collapsed")
EXPECTED_COLUMNS = [
    "version", "group", "series", "fit", "window", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "pi0", "pi0_lo", "pi0_hi",
    "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit", "thin_event_share",
    "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "n_boot", "n_boot_failed", "ci_type", "beta_mean_boot",
    "beta_sd_boot", "point_outside_iqr", "lr_naive", "p_naive", "deff_beta", "lr_adj", "p_adj", "window_start", "window_end",
    "dates", "official_md5", "supplement_md5", "provisional", "is_primary"]
REPS = 20


# ---------------------------------------------------------------- helpers
def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size, mtime) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


def table(runs, name):
    """A stage table as strings (the same read the team would do: no NA conversion)."""
    assert runs.first.returncode == 0, runs.first.stderr
    return pd.read_csv(runs.res1 / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def primary(runs, version):
    params = table(runs, f"params_{version}")
    rows = params[params.is_primary == "True"]
    assert len(rows) == 1, (version, len(rows))
    return rows.iloc[0]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the stage twice. Keeps results only: each test asserts for itself."""
    base = tmp_path_factory.mktemp("kernel_stage")
    before = listing(REPO_RESULTS)
    data, expected = pilot_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    args = ("--official", official_csv, "--reps", REPS, "--provisional")
    res1, res2 = base / "res1", base / "res2"
    first = run(STAGE, *args, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, data=data, results=res2, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, official_csv=official_csv, first=first,
                           second=second, res1=res1, res2=res2, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the stage
def test_stage_end_to_end_and_byte_identical(runs):
    assert runs.freeze.returncode == 0, runs.freeze.stderr
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in (runs.res1 / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)
    assert sorted(p.name for p in (runs.res2 / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)
    for name in EXPECTED_OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_params_contract(runs):
    """D-04: the 44 columns in a fixed order, one primary row (pooled, all, headline, family), the stamps of the run."""
    sidecar = json.loads((runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8"))
    for version in VERSIONS:
        params = table(runs, f"params_{version}")
        assert list(params.columns) == EXPECTED_COLUMNS
        assert (params.version == version).all()
        rows = params[params.is_primary == "True"]
        assert len(rows) == 1
        row = rows.iloc[0]
        assert (row.group, row.series, row.fit, row.window) == ("pooled", "all", "headline", "family")
        assert set(params.provisional) == {"True"}
        assert set(params.n_boot) == {str(REPS)}
        assert set(params.official_md5) == {sidecar["csv_md5"]}
        assert set(params.ci_type) == {"percentile_two_way"}
        assert set(params.dates) == {"supplement"}
        assert len(set(params.supplement_md5)) == 1 and len(params.supplement_md5.iloc[0]) == 32
        assert set(params.is_primary) <= {"True", "False"}
    expected = runs.expected
    assert primary(runs, "full").window_start == expected["window_start"]
    assert primary(runs, "full").window_end == "2026-11-01T00:00:00Z"


def test_pooled_row_numbers(runs):
    for version in ("full", "no_swarm"):
        row = primary(runs, version)
        a, beta, lo, hi = (float(row[c]) for c in ("a", "beta", "beta_lo", "beta_hi"))
        assert np.isfinite(a) and np.isfinite(beta), version
        assert lo <= beta <= hi, (version, lo, beta, hi)
        assert int(row.k_trunc) >= 1
        assert 0.0 <= float(row.thin_event_share) <= 1.0
        assert 0.0 < float(row.edge_use_share) <= 1.0
        assert int(row.n_hits) <= int(row.n_edges_pool)
        assert row.fit_note == ""
        assert int(row.min_parents) == 30
    row = primary(runs, "quant_collapsed")  # the fixture's quant_collapsed edge file is empty: nothing to fit
    assert row.fit_note == "no hits"
    assert row.a == "" and row.beta == ""
    assert int(row.n_hits) == 0


def test_numbers_file(runs):
    numbers = table(runs, "numbers_kernel_families")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert (numbers.stage == "kernel_families").all()
    whole = numbers[numbers.version == ""].set_index("name").value
    sidecar = json.loads((runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8"))
    assert whole["official_md5"] == sidecar["csv_md5"]
    assert whole["n_boot"] == str(REPS) and whole["provisional"] == "True" and whole["min_parents"] == "30"
    assert whole["ci_type"] == "percentile_two_way"
    assert whole["window_start"] == runs.expected["window_start"]


def test_provisional_required(runs, tmp_path):
    """D-07: fewer than 1,000 replicates without --provisional exit 2 before anything is loaded or written."""
    results = tmp_path / "res"
    done = run(STAGE, "--official", runs.official_csv, "--reps", REPS, data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 2, done.stderr
    assert "error:" in done.stderr and "--provisional" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


def test_refuses_foreign_data(runs, tmp_path):
    """WR-03: the frozen list was made from other data than HFG_DATA holds, so the stage stops before it loads or writes."""
    data = tmp_path / "data"
    shutil.copytree(runs.data, data)
    with open(data / "nodes.csv", "ab") as handle:
        handle.write(b"x")  # one changed byte, so the md5 recorded in the sidecar no longer matches
    results = tmp_path / "res"
    done = run(STAGE, "--official", runs.official_csv, "--reps", REPS, "--provisional", data=data, results=results,
               cwd=runs.elsewhere)
    assert done.returncode == 1, done.stderr
    assert "error:" in done.stderr and "nodes.csv" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))
