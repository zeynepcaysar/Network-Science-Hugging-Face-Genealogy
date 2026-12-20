"""Checks of the committed first scored table of the ladder (marked `data`; MODEL-02, MODEL-03; D-06), plan 08-01.

rq2_growth/ladder_run.py and ladder_table.py are tested on a fixture in tests/test_ladder_tracer.py; this module reads what the real run
committed (results/rq2/ladder_table.csv and numbers_ladder_table.csv) as git blobs (`git show HEAD:results/rq2/<file>`, not the working
tree, so a local rerun stays invisible until it is committed). It checks that every row has 100 networks, the three rungs and the two
statistics and is marked provisional, that the real values are the leaf share and the top-10 edge share of the frozen pooled network
recomputed here with numpy only, and that the verdict, the direction and the miss of every row follow from its own median and limits by the
rule of D-06 written out again here. When the replicate files of the run are still in data/.cache/ladder, the median and the limits are
recomputed from them too. Nothing is judged about whether a rung fails: that is a result.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_table_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSION = "no_swarm"
RUNGS = ("M0", "M1", "M2")
STATISTICS = ("leaf_share", "top10_share")
SEEDS = tuple(range(1001, 1101))
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def table():
    return frame("ladder_table.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_ladder_table.csv")


@pytest.fixture(scope="module")
def real_values():
    """Leaf share and top-10 share of the frozen pooled four-family network, by numpy on the edge arrays only."""
    import load
    net = load.load_net(VERSION, families=FAMILIES)
    children = np.bincount(net.parent, minlength=net.n_nodes)
    return {"leaf_share": float(np.mean(children == 0)), "top10_share": float(np.sort(children)[-10:].sum() / len(net.parent))}


def test_tracer_rows(table, numbers):
    """One row per rung and statistic of no_swarm, 100 networks each, role counted, every row provisional, the numbers file the same cells."""
    assert list(table.columns) == ["version", "group", "rung", "statistic", "role", "step", "n_networks", "real", "median", "lo", "hi", "fails",
                                   "direction", "miss", "miss_rel", "provisional"]
    assert list(zip(table["rung"], table["statistic"])) == [(r, s) for r in RUNGS for s in STATISTICS]
    assert set(table["version"]) == {VERSION} and set(table["group"]) == {"pooled"} and set(table["role"]) == {"counted"}
    assert set(table["n_networks"]) == {"100"} and set(table["provisional"]) == {"True"} and set(table["step"]) == {"0.000625"}
    assert (table[["real", "median", "lo", "hi", "miss", "miss_rel"]] != "").all().all()
    mine = numbers[numbers["version"] == VERSION]
    assert set(numbers["stage"]) == {"ladder_table"} and set(numbers[numbers["version"] == ""]["name"]) >= {"provisional", "n_rows", "step"}
    for _, row in table.iterrows():
        cell = mine[(mine["series"] == row["rung"]) & (mine["family"] == row["group"])].set_index("name")["value"]
        stat = row["statistic"]
        assert float(cell[f"{stat}_real"]) == pytest.approx(float(row["real"]), rel=1e-7)
        assert float(cell[f"{stat}_sim_median"]) == pytest.approx(float(row["median"]), rel=1e-7)
        assert cell[f"{stat}_n_networks"] == row["n_networks"] and int(cell[f"{stat}_fails"]) == (row["fails"] == "True")


def test_real_values_recomputed(table, real_values):
    """The real value of every row is the leaf share or the top-10 edge share of the frozen pooled network, recomputed with numpy only."""
    for _, row in table.iterrows():
        assert float(row["real"]) == pytest.approx(real_values[row["statistic"]], rel=1e-7), (row["rung"], row["statistic"])


def test_outcomes_recomputed(table):
    """The verdict, the direction and the miss of every row follow from its median and limits by D-06, written out again here."""
    for _, row in table.iterrows():
        real, median, lo, hi = (float(row[c]) for c in ("real", "median", "lo", "hi"))
        assert lo <= median <= hi
        outside = real < lo or real > hi
        assert row["fails"] == str(bool(outside)), (row["rung"], row["statistic"])
        assert row["direction"] == ("above" if real > hi else "below" if real < lo else "inside")
        assert float(row["miss"]) == pytest.approx(real - median, rel=1e-6, abs=1e-12)
        assert float(row["miss_rel"]) == pytest.approx((real - median) / abs(real), rel=1e-6, abs=1e-12)


def test_band_recomputed_from_the_replicate_files(table):
    """The median and the 2.5 and 97.5 percentiles of every row are those of its 100 replicate files, read here with np.load and no library code."""
    import load
    folder = load.DATA / ".cache" / "ladder"
    names = [f"rep_ladder_{VERSION}_pooled_{rung}_{seed}.npz" for rung in RUNGS for seed in SEEDS]
    if not all((folder / n).is_file() for n in names):
        pytest.skip("the replicate files of the run are not in data/.cache/ladder (git-ignored): run rq2_growth/ladder_run.py to check the band")
    for _, row in table.iterrows():
        values = []
        for seed in SEEDS:
            with np.load(folder / f"rep_ladder_{VERSION}_pooled_{row['rung']}_{seed}.npz", allow_pickle=False) as found:
                values.append(float(found[row["statistic"]]))
        lo, hi = np.percentile(values, [2.5, 97.5])
        assert float(row["median"]) == pytest.approx(float(np.median(values)), rel=1e-7)
        assert float(row["lo"]) == pytest.approx(float(lo), rel=1e-7) and float(row["hi"]) == pytest.approx(float(hi), rel=1e-7)
