"""Checks of the committed real-data FIT-05 outputs (marked `data`; D-13, D-10, D-11, D-08), plan 06-11.

rq2_growth/fitness_groups.py is tested on a fixture in tests/test_fitness_groups.py; this module reads what the real run committed
under results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed).
It checks that the three versions carry the nine readings, the five variables and every class, none provisional, with 1,000
bootstrap replicates; that every row carries the md5 of the committed frozen group table and of the committed kernel params of its
version; that the intervals are ordered and "different" is exactly "both intervals exclude 1"; that the number of nodes reclassed by
the mixture-of-experts sensitivity is positive and at most the frozen table's count; and that the note names the four matched bases
and the sensitivity. It asserts no particular result and quotes no number.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_groups_real.py -m data -q
"""
import functools
import hashlib
import subprocess
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
READINGS = ("pooled",) + FAMILIES + tuple("base:" + b for b in BASES)
CLASSES = {  # written independently of the stage
    "licence_class": ("permissive", "family", "non_commercial", "none", "rest"),
    "uploader_type": ("official", "quantiser", "bulk", "regular", "single"),
    "line": ("base", "instruct", "other", "mixed", "unknown"),
    "size_class": ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown"),
    "size_class_active": ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown")}
ROLES = {"licence_class": "primary", "uploader_type": "primary", "line": "primary", "size_class": "primary", "size_class_active": "sensitivity"}
GROUPS_PATH = "rq2_growth/external/groups.parquet"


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


def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD."""
    return blob(f"results/rq2/{name}")


def frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats; an empty cell is NaN."""
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


def md5(data):
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------- tests
def test_groups_complete():
    """Three versions x nine readings x five variables x every class, 1,000 replicates, none provisional, in a fixed order."""
    table = frame("fitness_groups.csv")
    expected = [(v, r, var, c) for v in VERSIONS for r in READINGS for var in CLASSES for c in CLASSES[var]]
    assert list(zip(table["version"], table["reading"], table["variable"], table["class"])) == expected
    assert set(table["n_boot"]) == {"1000"} and set(table["provisional"]) == {"False"}
    for (variable, role), part in table.groupby(["variable", "variable_role"]):
        assert role == ROLES[variable], variable
    roles = dict(zip(table["reading"], table["role"]))
    assert {r: roles[r] for r in READINGS} == {"pooled": "pooled", **{f: "family" for f in FAMILIES}, **{"base:" + b: "base" for b in BASES}}
    # every class the frozen table uses is a class of the table, and the nodes of a reading add up the same for every variable
    groups = pd.read_parquet(BytesIO(blob(GROUPS_PATH)))
    for variable, classes in CLASSES.items():
        assert set(groups[variable]) <= set(classes), variable
    nodes = table.assign(n=table["n_nodes"].astype(int)).groupby(["version", "reading", "variable"])["n"].sum().unstack("variable")
    assert (nodes.nunique(axis=1) == 1).all()
    for version in VERSIONS:
        pooled = int(nodes.loc[(version, "pooled")].iloc[0])
        assert pooled > 0 and sum(int(nodes.loc[(version, f)].iloc[0]) for f in FAMILIES) <= pooled
        for family, base in zip(FAMILIES, BASES):
            assert 0 < int(nodes.loc[(version, "base:" + base)].iloc[0]) <= int(nodes.loc[(version, family)].iloc[0])
    assert np.isfinite(floats(table["tau"])).all() and np.isfinite(floats(table["phi"])).all()


def test_groups_md5():
    """groups_md5 is the md5 of the committed group table and params_md5 the md5 of the committed params file of the version."""
    table = frame("fitness_groups.csv")
    assert set(table["groups_md5"]) == {md5(blob(GROUPS_PATH))}
    sidecar = blob("rq2_growth/external/groups.provenance.json").decode("utf-8")
    assert md5(blob(GROUPS_PATH)) in sidecar
    for version in VERSIONS:
        assert set(table[table["version"] == version]["params_md5"]) == {md5(committed(f"params_{version}.csv"))}
    numbers = frame("numbers_fitness_groups.csv")
    stamp = numbers[(numbers["version"] == "") & (numbers["name"] == "groups_md5")]
    assert list(stamp["value"]) == [md5(blob(GROUPS_PATH))]


def test_groups_intervals():
    """Intervals are ordered, an empty class has no bootstrap, and different is exactly both intervals excluding 1."""
    table = frame("fitness_groups.csv")
    lo, mid, hi = (floats(table[c]) for c in ("cri_lo", "post_median", "cri_hi"))
    assert np.isfinite(mid).all() and ((lo <= mid) & (mid <= hi)).all()
    assert ((lo > 0) & (hi < 21)).all()  # inside the grid
    blo, bhi = floats(table["boot_lo"]), floats(table["boot_hi"])
    both = blo.notna() & bhi.notna()
    assert both.any() and (blo[both] <= bhi[both]).all()
    nodes = table["n_nodes"].astype(int)
    assert blo[nodes == 0].isna().all() and (table.loc[nodes == 0, "different"] == "False").all()
    assert (table["n_boot_nan"].astype(int) <= table["n_boot"].astype(int)).all()
    excludes = lambda a, b: (a > 1) | (b < 1)  # noqa: E731
    want = excludes(lo, hi) & excludes(blo, bhi) & both & (table["n_hits"].astype(int) > 0)
    assert list(table["different"] == "True") == list(want)
    edge = table[table["at_grid_edge"] == "True"]
    assert (edge["n_nodes"].astype(int) > 0).all()


def test_groups_reading_mean():
    """Each class is measured against its own reading's NB2 mean: one value per version and reading, and the pooled classes no longer
    sit below their reference together (D-13 as changed on 2026-12-10)."""
    table = frame("fitness_groups.csv")
    for key, part in table.groupby(["version", "reading"]):
        assert part["reading_mean"].nunique() == 1 and part["reading_ratio"].nunique() == 1, key
    mean, ratio = floats(table["reading_mean"]), floats(table["reading_ratio"])
    assert ((mean > 0.2) & (mean < 5)).all() and ((ratio > 0.2) & (ratio < 5)).all()
    whole = table["role"] != "base"
    assert np.allclose(ratio[whole], 1.0, atol=0.01)  # the cohort normalisation: hits and expected hits of a whole reading agree
    for version in VERSIONS:
        part = table[(table["version"] == version) & (table["reading"] == "pooled") & (table["n_nodes"].astype(int) > 1000)]
        lo, hi = floats(part["cri_lo"]), floats(part["cri_hi"])
        assert (lo > 1).any() and (hi < 1).any(), version  # classes lie on both sides of the average model


def test_groups_pooled_bootstrap_unchanged():
    """The change of 2026-12-10 moves the credible intervals only: on the pooled and family rows the bootstrap limits are those of the first
    run (commit e6fc7e8) up to the reading's ratio of 1."""
    table = frame("fitness_groups.csv")
    first = subprocess.run(["git", "show", "e6fc7e8:results/rq2/fitness_groups.csv"], cwd=ROOT, capture_output=True)
    if first.returncode:
        pytest.skip("the first run's commit is not in this clone")
    old = pd.read_csv(BytesIO(first.stdout), dtype=str, keep_default_na=False)
    keys = ["version", "reading", "variable", "class"]
    assert (old[keys].to_numpy() == table[keys].to_numpy()).all()
    for column in ("n_nodes", "n_hits", "sum_mu", "ratio_raw", "phi"):
        assert list(old[column]) == list(table[column]), column
    whole = (table["role"] != "base").to_numpy()
    for column in ("boot_lo", "boot_hi"):
        assert np.allclose(floats(old[column])[whole], floats(table[column])[whole], rtol=1e-6, equal_nan=True), column


def test_groups_moe_count():
    """n_moe_reclassed is positive for every version and at most the frozen table's rows whose two size classes differ."""
    groups = pd.read_parquet(BytesIO(blob(GROUPS_PATH)))
    frozen = int((groups["size_class"] != groups["size_class_active"]).sum())
    numbers = frame("numbers_fitness_groups.csv")
    for version in VERSIONS:
        row = numbers[(numbers["version"] == version) & (numbers["family"] == "") & (numbers["name"] == "n_moe_reclassed")]
        assert len(row) == 1, version
        assert 0 < int(row["value"].iloc[0]) <= frozen, version
    table = frame("fitness_groups.csv")
    assert set(table[table["variable"] == "size_class_active"]["variable_role"]) == {"sensitivity"}


def test_groups_note():
    """The note names the four matched bases, the MoE sensitivity and the wording the plan asks for, carries no preliminary label,
    and none of the forbidden words."""
    text = committed("fitness_groups.md").decode("utf-8")
    low = text.lower()
    for label in BASES:
        assert label in text, label
    for phrase in ("sensitivity", "size_class_active", "both intervals exclude 1", "conditional on", "consistent with",
                   "gamma-poisson", "grid edge", "official-blind", "average model of its reading",
                   "changed after the first results were seen", "no hits is never called different",
                   "## robustness of the calls", "re-estimated in every replicate"):
        assert phrase in low, phrase
    assert "preliminary" not in low
    for variable in CLASSES:
        assert variable in text, variable
    for word in ("proves", "causes", "ground truth"):
        assert word not in low, word
    for version in VERSIONS:
        assert f"## {version}" in text
    assert "fitness_groups.png" in text and "fitness_groups_bases.png" in text
