"""Checks of the committed real-data sensitivity outputs (marked `data`; D-02, D-04, D-05, D-15, OUT-03), plan 06-12.

rq2_growth/fitness_sensitivity.py is tested on a fixture in tests/test_fitness_sensitivity.py; this module reads what the real run
committed under results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is
committed). It checks that the three versions carry the nine readings in the three runs and the four bases carry their OUT-03 rows, that
none is provisional and all use 1,000 replicates, that the primary pooled and family rows equal the committed fitness_{version}.csv of the
headline stage, that every base row carries a hold-out gain inside its interval and a finite shuffle control, and that the rank
correlations lie in [-1, 1]. It asserts no particular value of fitness or of a correlation: the numbers are whatever the approved rule's
estimators returned (D-08). No number is quoted here.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_sensitivity_real.py -m data -q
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
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
READINGS = ("pooled",) + FAMILIES + tuple("base:" + b for b in BASE_LABELS)
RUNS = ("primary", "span12", "all_k")
SETS = ("headline", "shrunk_all_parents")
MEASURES = ("downloads_per_day", "downloads_30d", "likes", "log_params", "official")
MAIN, OUTSIDE = "fitness_sensitivity.csv", "fitness_sensitivity_outside.csv"


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def blob(path):
    """Bytes of a repo path as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    """A committed results/rq2 csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(blob(f"results/rq2/{name}").decode("utf-8")), dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats; an empty cell is NaN."""
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


# ---------------------------------------------------------------- tests
def test_sensitivity_complete():
    """Three versions x nine readings x three runs, none provisional, 1,000 replicates, the roles and the runs in order, the md5 stamps
    of the committed kernel parameter files, and a note that names the four bases and carries no preliminary label."""
    table = frame(MAIN)
    assert list(table["version"].unique()) == list(load.VERSIONS)
    assert len(table) == len(load.VERSIONS) * len(READINGS) * len(RUNS)
    assert set(table["provisional"]) == {"False"} and set(table["reps"]) == {"1000"}
    for version in load.VERSIONS:
        part = table[table["version"] == version]
        assert list(part["reading"]) == [r for r in READINGS for _ in RUNS], version
        assert list(part["run"]) == list(RUNS) * len(READINGS), version
        assert len(set(part["params_md5"])) == 1 and len(set(part["groups_md5"])) == 1, version
        assert (part[part["run"] == "all_k"]["fit"] == "all_k").all() and (part[part["run"] == "span12"]["span_months"] == "12").all()
        assert (part[part["run"] == "span12"]["n_pool"].astype(int) <= part[part["run"] == "primary"]["n_pool"].astype(int).to_numpy()).all()
    text = blob("results/rq2/fitness_sensitivity.md").decode("utf-8")
    assert "preliminary" not in text.lower() and all(label in text for label in BASE_LABELS) and "no base reading" in text
    assert len(frame("numbers_fitness_sensitivity.csv")) > 0


def test_primary_matches_committed_fitness():
    """The primary pooled and family rows equal the committed fitness_{version}.csv in n_selected, hit_share, sd_log_eta, phi and
    share_above_ktrunc (relative 1e-12) and carry its params and groups md5, so the two committed tables never disagree."""
    table = frame(MAIN)
    for version in load.VERSIONS:
        head = frame(f"fitness_{version}.csv").set_index("reading")
        primary = table[(table["version"] == version) & (table["run"] == "primary") & table["reading"].isin(("pooled",) + FAMILIES)]
        primary = primary.set_index("reading").loc[list(head.index)]
        assert (primary["n_selected"] == head["n_selected"]).all() and (primary["n_pool"] == head["n_pool"]).all(), version
        for column in ("hit_share", "sd_log_eta", "phi", "share_above_ktrunc", "a", "beta"):
            got, want = floats(primary[column]), floats(head[column])
            assert (got.isna() == want.isna()).all(), (version, column)
            np.testing.assert_allclose(got.dropna().to_numpy(), want.dropna().to_numpy(), rtol=1e-12, atol=0, err_msg=f"{version} {column}")
        for column in ("params_md5", "groups_md5"):
            assert (primary[column] == head[column]).all(), (version, column)


def test_base_holdout_rows():
    """Every base primary row has a held-out gain inside its interval and a finite shuffle control over 200 shuffles; the other rows have
    no hold-out cell (the hold-out of the pooled and family readings is in the headline table)."""
    table = frame(MAIN)
    holdout = ["n_post_hits", "gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_shuffle_p95", "n_shuffles"]
    bases = table[(table["role"] == "base") & (table["run"] == "primary")]
    assert len(bases) == len(load.VERSIONS) * len(BASE_LABELS)
    for row in bases.to_dict("records"):
        where = (row["version"], row["reading"])
        gain, lo, hi = (float(row[c]) for c in ("gain", "gain_lo", "gain_hi"))
        assert lo <= gain <= hi, where
        assert np.isfinite(float(row["gain_shuffle"])) and np.isfinite(float(row["gain_shuffle_p95"])), where
        assert int(row["n_post_hits"]) > 0 and int(row["n_shuffles"]) > 0, where
    rest = table.drop(index=bases.index)
    assert (rest[holdout] == "").all().all()


def test_base_outside_complete():
    """Three versions x four bases x two sets x five measures, 1,000 replicates, none provisional, rho inside its interval and in [-1, 1]
    wherever finite, the official row a control, and n plus n_dropped the set size (the same for the five measures of a set)."""
    out = frame(OUTSIDE)
    assert len(out) == len(load.VERSIONS) * len(BASE_LABELS) * len(SETS) * len(MEASURES)
    assert list(zip(out["version"], out["base"], out["set"], out["measure"])) == [
        (v, b, s, m) for v in load.VERSIONS for b in BASE_LABELS for s in SETS for m in MEASURES]
    assert set(out["reps"]) == {"1000"} and set(out["provisional"]) == {"False"}
    rho, lo, hi = (floats(out[c]) for c in ("rho", "rho_lo", "rho_hi"))
    use = np.isfinite(rho) & np.isfinite(lo) & np.isfinite(hi)
    assert use.any() and ((lo[use] <= rho[use]) & (rho[use] <= hi[use])).all()
    finite = np.isfinite(rho)
    assert ((rho[finite] >= -1) & (rho[finite] <= 1)).all()
    assert set(out[out["measure"] == "official"]["role"]) == {"control"}
    size = out["n"].astype(int) + out["n_dropped"].astype(int)
    for _, part in out.assign(size=size).groupby(["version", "base", "set"]):
        assert part["size"].nunique() == 1


def test_rank_correlations():
    """On every span12 and all_k row the rank correlations of the selected nodes and of the shrunk eta lie in [-1, 1], finite wherever
    at least three nodes are in both runs, and the node counts are positive for the pooled and family readings (D-02, D-04)."""
    table = frame(MAIN)
    part = table[table["run"].isin(("span12", "all_k"))]
    assert len(part) == len(load.VERSIONS) * len(READINGS) * 2
    for rho_column, n_column in (("rho_selected", "n_both_selected"), ("rho_shrunk", "n_both_pool")):
        rho, n = floats(part[rho_column]), part[n_column].astype(int)
        assert ((rho[np.isfinite(rho)] >= -1) & (rho[np.isfinite(rho)] <= 1)).all(), rho_column
        assert np.isfinite(rho[n >= 3]).all(), rho_column
        assert rho[n < 3].isna().all(), rho_column
    wide = part[part["role"].isin(("pooled", "family"))]
    assert (wide["n_both_selected"].astype(int) > 0).all() and (wide["n_both_pool"].astype(int) > 0).all()
