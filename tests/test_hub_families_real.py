"""Checks of the committed real-data family rows of the hub tables (marked `data`; AGE-02, AGE-03; D-07 to D-09, D-15), plan 07-14.

rq2_growth/hub_families.py is tested on a fixture in tests/test_hub_families.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that every version has every family in all three blocks with every measure, that a value is empty exactly where its count is
below the cut-off of its block (the cut-offs are written here again, independently of the stage), and that the median overlap of one
family on no_swarm equals a recomputation with numpy only from the frozen network. No number of the table is asserted (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_hub_families_real.py -m data -q -rs
"""
import functools
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
MIN_OVERLAPS, MIN_MONTH_HITS, MIN_MODELS = 12, 100, 30  # written independently of the stage
SUMMARY = {"turnover": ("median_overlap_new", "median_overlap_total", "ever_in_top_new", "ever_in_top_total"),
           "young": tuple(f"young_share_recent_{d}d" for d in (90, 30, 365)),
           "first_movers": ("spearman_final_children", "spearman_first_year_children")}
MONTHLY = {"young": tuple(f"young_share_{d}d" for d in (90, 30, 365)), "first_movers": ("mean_final_children", "mean_first_year_children")}


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


@pytest.fixture(scope="module")
def table():
    """hub_families.csv as committed, all text."""
    return pd.read_csv(io.BytesIO(blob("results/rq2/hub_families.csv")), dtype=str, keep_default_na=False)


def cutoff_of(measure):
    """The cut-off of the count behind a measure, or None for a count that is never thin."""
    if measure.startswith("median_overlap"):
        return MIN_OVERLAPS
    if measure.startswith("young_share"):
        return MIN_MONTH_HITS
    if measure.startswith(("mean_", "spearman_")):
        return MIN_MODELS
    return None


def test_family_rows_complete(table):
    """Three versions x four families x three blocks: every summary measure once, every young measure once per month of the window."""
    assert list(table.columns) == ["version", "family", "block", "measure", "month", "value", "n", "too_thin"]
    assert set(table["version"]) == set(VERSIONS) and set(table["family"]) == set(FAMILIES)
    months = [str(m) for m in np.arange(np.datetime64("2024-01"), np.datetime64("2026-11"))]
    assert len(months) == 34
    for version in VERSIONS:
        for family in FAMILIES:
            part = table[(table["version"] == version) & (table["family"] == family)]
            assert set(part["block"]) == set(SUMMARY), (version, family)
            for block, measures in SUMMARY.items():
                one = part[(part["block"] == block) & (part["month"] == "")]
                assert sorted(one["measure"]) == sorted(measures), (version, family, block)
            for measure in MONTHLY["young"]:
                rows = part[(part["measure"] == measure) & (part["block"] == "young")]
                assert list(rows["month"]) == months, (version, family, measure)
            for measure in MONTHLY["first_movers"]:
                rows = part[(part["measure"] == measure) & (part["month"] != "")]
                assert len(rows) > 0 and list(rows["month"]) == sorted(rows["month"]), (version, family, measure)
    assert (table["n"] != "").all() and set(table["too_thin"]) <= {"True", "False"}


def test_thin_rows_have_no_value(table):
    """A value is empty exactly where its count is below the cut-off of its block; a count that is never thin always has its value."""
    for measure, rows in table.groupby("measure"):
        cut = cutoff_of(measure)
        n = rows["n"].astype(int)
        if cut is None:
            assert (rows["too_thin"] == "False").all() and (rows["value"] != "").all(), measure
            continue
        thin = n < cut
        assert ((rows["too_thin"] == "True") == thin).all(), measure
        assert (rows.loc[thin, "value"] == "").all(), measure
    assert (table.loc[table["too_thin"] == "True", "n"] != "").all()


def test_one_family_recomputed(table):
    """The median overlap of Mistral on no_swarm, both rankings, recomputed here with numpy only from the frozen network and the family column."""
    net = load.load_net("no_swarm", families=("Llama", "Mistral", "Qwen", "Gemma"))
    member = np.array(["Mistral" in str(f).split(";") for f in net.nodes["families"]], bool)
    months = np.arange(np.datetime64("2024-01"), np.datetime64("2026-11"))
    start = months.astype("datetime64[s]").astype(np.int64)
    stop = (months + np.timedelta64(1, "M")).astype("datetime64[s]").astype(np.int64)
    parent, when = np.asarray(net.parent), np.asarray(net.t)
    lists = {"new": [], "total": []}
    for lo, hi in zip(start, stop):
        counts = {"new": np.bincount(parent[(when >= lo) & (when < hi)], minlength=net.n_nodes),
                  "total": np.bincount(parent[when < lo], minlength=net.n_nodes)}
        for mode, c in counts.items():
            c = np.where(member, c, 0)
            lists[mode].append(None if (c > 0).sum() < 20 else set(np.lexsort((np.arange(len(c)), -c))[:20].tolist()))
    for mode in ("new", "total"):
        overlaps = [len(a & b) / 20 for a, b in zip(lists[mode][:-1], lists[mode][1:]) if a is not None and b is not None]
        row = table[(table["version"] == "no_swarm") & (table["family"] == "Mistral") & (table["measure"] == f"median_overlap_{mode}")]
        assert len(row) == 1 and int(row["n"].iloc[0]) == len(overlaps)
        assert len(overlaps) >= MIN_OVERLAPS and row["value"].iloc[0] != ""
        np.testing.assert_allclose(float(row["value"].iloc[0]), float(np.median(overlaps)), atol=1e-7)
