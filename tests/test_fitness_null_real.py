"""Checks of the committed M1 null of the fitness statistics (marked `data`; FIT-02, FIT-03; D-05, D-06, D-19, D-20), plan 06-04.

rq2_growth/fitness_null.py is tested on a fixture in tests/test_fitness_null.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree, as tests/test_kernel_phase_real.py does, so a local
rerun stays invisible until it is committed). It checks that the 20-seed null is complete for the three versions and all five readings,
finite where the rule reads it, that its CCDF and numbers files agree with it, and that the planted a of every row is the primary row
of the committed params file. No fitness number of the real network is read or written here (D-08): the null is simulated.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_null_real.py -m data -q
"""
import functools
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
N_SEEDS = 20
READINGS = ("pooled", "Llama", "Mistral", "Qwen", "Gemma")
ETA_POINTS = 61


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


# ---------------------------------------------------------------- tests
def test_null_complete():
    """Per version, the seeds 1 to 20 for the pooled reading and each family; no row is provisional; roles follow D-20."""
    table = frame("fitness_null.csv")
    assert set(table["version"]) == set(load.VERSIONS)
    assert set(table["provisional"]) == {"False"}
    assert len(table) == len(load.VERSIONS) * len(READINGS) * N_SEEDS
    for version in load.VERSIONS:
        for reading in READINGS:
            part = table[(table["version"] == version) & (table["reading"] == reading)]
            assert sorted(part["seed"].astype(int)) == list(range(1, N_SEEDS + 1)), (version, reading)
            assert set(part["role"]) == {"headline" if reading == "pooled" else "secondary"}, (version, reading)


def test_null_pooled_finite():
    """The statistics the rule reads (phi, gain, gain_shuffle, kernel_beta) are finite on every pooled row, with held-out hits."""
    table = frame("fitness_null.csv")
    pooled = table[table["reading"] == "pooled"]
    assert len(pooled) == len(load.VERSIONS) * N_SEEDS
    for column in ("phi", "gain", "gain_shuffle", "kernel_beta", "sd_log_eta", "pre_kernel_beta"):
        assert np.isfinite(floats(pooled[column])).all(), column
    assert (pooled["n_post_hits"].astype(int) > 0).all()
    assert (pooled["kernel_fit_note"] == "").all()


def test_null_numbers():
    """rank_p_resolution is 1/21 to 8 significant digits per version and reading; the pooled phi and gain bands are there and agree with the table."""
    numbers, table = frame("numbers_fitness_null.csv"), frame("fitness_null.csv")
    for version in load.VERSIONS:
        for reading in READINGS:
            part = numbers[(numbers["version"] == version) & (numbers["family"] == reading)]
            by_name = dict(zip(part["name"], part["value"]))
            assert by_name["n_seeds"] == str(N_SEEDS), (version, reading)
            assert float(by_name["rank_p_resolution"]) == pytest.approx(1 / 21, abs=0, rel=1e-8), (version, reading)
            assert by_name["rank_p_resolution"] == format(1 / 21, ".8g")
            for statistic in ("phi", "gain"):
                for suffix in ("n", "mean", "sd", "p2_5", "p50", "p97_5", "min", "max"):
                    assert f"{statistic}_{suffix}" in by_name, (version, reading, statistic, suffix)
    for version in load.VERSIONS:
        rows = table[(table["version"] == version) & (table["reading"] == "pooled")]
        for statistic in ("phi", "gain", "gain_shuffle"):
            band = numbers[(numbers["version"] == version) & (numbers["family"] == "pooled") & (numbers["name"] == f"{statistic}_max")]
            assert len(band) == 1
            assert float(band["value"].iloc[0]) == pytest.approx(floats(rows[statistic]).max(), rel=1e-7)


def test_null_ccdf_rows():
    """61 rows per version and seed, the pooled reading only, shares between 0 and 1 and non-increasing in eta."""
    ccdf = frame("fitness_null_ccdf.csv")
    assert set(ccdf["reading"]) == {"pooled"}
    assert len(ccdf) == len(load.VERSIONS) * N_SEEDS * ETA_POINTS
    for (version, seed), part in ccdf.groupby(["version", "seed"]):
        assert len(part) == ETA_POINTS, (version, seed)
        share = floats(part["share"]).to_numpy()
        assert np.isfinite(share).all() and (share >= 0).all() and (share <= 1).all() and (np.diff(share) <= 1e-12).all(), (version, seed)


def test_null_m1_a():
    """kernel_a_planted of every row is the primary row's a of the committed params file of its version."""
    table = frame("fitness_null.csv")
    for version in load.VERSIONS:
        params = frame(f"params_{version}.csv")
        primary = params[params["is_primary"] == "True"]
        assert len(primary) == 1, version
        planted = floats(table.loc[table["version"] == version, "kernel_a_planted"])
        np.testing.assert_allclose(planted, float(primary["a"].iloc[0]), rtol=1e-7)
