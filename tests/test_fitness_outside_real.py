"""Checks of the committed real-data OUT-03 outputs (marked `data`; OUT-03; D-08, D-12), plan 06-09.

rq2_growth/fitness_outside.py is tested on a fixture in tests/test_fitness_outside.py; this module reads what the real run committed
under results/rq2 as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree, so a local rerun stays invisible until it is
committed). It checks that the three versions carry two node sets x five measures with 1,000 replicates and no provisional row, that
every correlation and its limits lie in [-1, 1] and are ordered where finite, that the official control uses family nodes only, and
that the note names downloads_all_time per day as the primary measure. It asserts no sign and no size of any correlation: those are
whatever the approved pipeline returned (D-08).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_outside_real.py -m data -q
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
SETS = ("headline", "shrunk_all_parents")
MEASURES = ("downloads_per_day", "downloads_30d", "likes", "log_params", "official")
ROLES = {"downloads_per_day": "primary", "downloads_30d": "secondary", "likes": "secondary", "log_params": "primary",
         "official": "control"}
TOLERANCE = 1e-9  # the files hold 8 significant digits, so a limit that equals rho can differ from it in the last digit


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


def outside():
    """fitness_outside.csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed("fitness_outside.csv").decode("utf-8")), dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats; an empty cell is NaN."""
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


# ---------------------------------------------------------------- tests
def test_outside_complete():
    """Three versions x two sets x five measures, each once, with 1,000 replicates, none provisional, and the D-12 roles."""
    table = outside()
    assert len(table) == len(load.VERSIONS) * len(SETS) * len(MEASURES)
    assert not table.duplicated(["version", "set", "measure"]).any()
    assert set(table["version"]) == set(load.VERSIONS)
    assert set(table["set"]) == set(SETS)
    assert set(table["measure"]) == set(MEASURES)
    assert set(table["reps"]) == {"1000"}
    assert set(table["provisional"]) == {"False"}
    for measure, role in ROLES.items():
        assert set(table[table["measure"] == measure]["role"]) == {role}, measure
    assert (table["n"].astype(int) > 0).all()
    assert (table["n_dropped"].astype(int) >= 0).all()


def test_outside_ranges():
    """rho, its limits and the unadjusted rho lie in [-1, 1]; rho_lo <= rho <= rho_hi where finite."""
    table = outside()
    for column in ("rho", "rho_lo", "rho_hi", "rho_unadjusted"):
        values = floats(table[column])
        finite = values[np.isfinite(values)]
        assert (finite.abs() <= 1 + TOLERANCE).all(), column
    rho, lo, hi = floats(table["rho"]), floats(table["rho_lo"]), floats(table["rho_hi"])
    both = np.isfinite(rho) & np.isfinite(lo) & np.isfinite(hi)
    assert both.sum() > 0
    assert (lo[both] <= rho[both] + TOLERANCE).all()
    assert (rho[both] <= hi[both] + TOLERANCE).all()
    assert (lo[both] <= hi[both] + TOLERANCE).all()


def test_outside_control_family_only():
    """The official control has no more pairs than the version has family nodes (it runs on family nodes only, P4 D-07)."""
    table = outside()
    for version in load.VERSIONS:
        nodes, _ = load.load_tables(version)
        n_family = int((nodes["families"] != "").sum())
        rows = table[(table["version"] == version) & (table["measure"] == "official")]
        assert len(rows) == len(SETS), version
        assert (rows["n"].astype(int) <= n_family).all(), (version, n_family)


def test_outside_note():
    """The generated note names downloads_all_time per day as the primary measure and says its numbers are preliminary."""
    text = committed("fitness_outside.md").decode("utf-8")
    assert "downloads_all_time" in text and "per day" in text and "primary" in text
    assert "preliminary" in text.lower()
