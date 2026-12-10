"""Tests for the hub stage rq2_growth/hubs.py on the generated four-family dataset (AGE-02; D-07, D-15), plan 07-02.

The tracer fixture builds the dataset of tests/kernel_fixture.py and runs the stage in a subprocess from a folder that is neither the
repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder (list-form arguments, no PYTHONPATH).
It runs the real-network part only (--seeds 0 --provisional: no control network, so no parameter file is needed) and reads what the
stage wrote. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_hubs_stage.py
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "hubs.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
MODES = ("new", "total")
TURNOVER_COLUMNS = ["version", "network", "mode", "month", "overlap", "lo", "hi", "n_seeds", "n_skipped"]
TOP20_COLUMNS = ["version", "mode", "month", "rank", "id", "new", "total"]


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


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def tracer(tmp_path_factory):
    """Build the dataset and run the real-network part of the stage for no_swarm."""
    base = tmp_path_factory.mktemp("hubs_tracer")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res = base / "res"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, "--provisional", data=data, results=res, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, done=done, res=res, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the tracer
def test_hubs_end_to_end(tracer):
    """The stage exits 0 and writes the turnover table and the numbers file with real rows for both rankings."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    turnover = read(tracer.res, "hub_turnover.csv")
    assert list(turnover.columns) == TURNOVER_COLUMNS
    real = turnover[turnover["network"] == "real"]
    assert set(real["mode"]) == set(MODES) and set(real["version"]) == {"no_swarm"}
    assert not (turnover["network"] != "real").any()  # no control network without seeds
    numbers = read(tracer.res, "numbers_hubs.csv")
    for mode in MODES:
        row = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "real") & (numbers["series"] == mode)
                      & (numbers["name"] == "median_overlap")]
        assert len(row) == 1 and row["value"].iloc[0] != "", mode
    assert tracer.after == tracer.before  # nothing written to the repo's own results/rq2


def test_hub_lists_are_written_with_both_counts(tracer):
    """hub_top20.csv has the lists of the real network: rank 1 to 20 per listed month, both counts, no tie in rank."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    top = read(tracer.res, "hub_top20.csv")
    assert list(top.columns) == TOP20_COLUMNS
    assert set(top["mode"]) == set(MODES)
    for (mode, month), part in top.groupby(["mode", "month"]):
        assert sorted(part["rank"].astype(int)) == list(range(1, 21)), (mode, month)
        key = part["new"].astype(int) if mode == "new" else part["total"].astype(int)
        assert (key.diff().dropna() <= 0).all(), (mode, month)  # ranked by the count of the mode, largest first
    assert top["month"].min() >= "2024-01" and top["month"].max() <= "2026-10"


def test_overlap_rows_cover_february_2024_to_october_2026(tracer):
    """Overlaps are between consecutive months: one row per month from 2024-02 to 2026-10 and ranking, empty where a list is missing."""
    turnover = read(tracer.res, "hub_turnover.csv")
    real = turnover[turnover["network"] == "real"]
    for mode in MODES:
        rows = real[real["mode"] == mode]
        assert list(rows["month"]) == [f"{y}-{m:02d}" for y, m in
                                       [(2024, m) for m in range(2, 13)] + [(2025, m) for m in range(1, 13)]
                                       + [(2026, m) for m in range(1, 11)]]
        assert (rows["n_skipped"].astype(int) == (rows["overlap"] == "").astype(int)).all()
    finite = real[real["overlap"] != ""]["overlap"].astype(float)
    assert len(finite) > 0 and ((finite >= 0) & (finite <= 1)).all()
    assert real[real["mode"] == "total"]["overlap"].replace("", np.nan).astype(float).notna().sum() > 0


def test_partial_run_needs_provisional(tracer):
    """A --versions subset or fewer than 20 seeds without --provisional exits 2 and writes nothing."""
    res = tracer.base / "res_refused"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, data=tracer.data, results=res, cwd=tracer.elsewhere)
    assert done.returncode == 2 and "--provisional" in done.stderr
    assert not res.exists() or not any(res.rglob("*.*"))
