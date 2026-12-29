"""Checks of the committed real-data hub results (marked `data`; AGE-02; D-04, D-07, D-15), plan 07-02.

rq2_growth/hubs.py is tested on a fixture in tests/test_hubs_stage.py; this module reads what the real run committed under results/rq2
as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It checks that the
three versions carry the real network and the four controls, that the window ends in 2026-10, that the no_swarm top-20 lists of three
named months equal a recomputation from the frozen data written here with numpy only, that the four matched base models have their
rows on all three versions, that the note quotes the held-out declaration word for word and carries no provisional mark, and that no
network of the tables was grown with aging. It asserts no particular overlap or count: those are the stage's results (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_hubs_real.py -m data -q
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
VERSIONS = ("full", "no_swarm", "quant_collapsed")
MODES = ("new", "total")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
CONTROLS = ("M0", "M1", "M2_measured", "gamma")  # written independently of rq2lib.control_nets
NAMED_MONTHS = ("2024-06", "2025-03", "2026-10")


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


def value(numbers, version, family, series, name):
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == series) & (numbers["name"] == name)]
    assert len(rows) == 1, (version, family, series, name, len(rows))
    return rows["value"].iloc[0]


# ---------------------------------------------------------------- the tests
def test_versions_networks_and_months():
    """Three versions, the real network and the four controls, both rankings, 20 seeds, and the last month is 2026-10."""
    table = frame("hub_turnover.csv")
    assert list(table.columns) == ["version", "network", "mode", "month", "overlap", "lo", "hi", "n_seeds", "n_skipped"]
    assert set(table["version"]) == set(VERSIONS)
    for version in VERSIONS:
        part = table[table["version"] == version]
        assert set(part["network"]) == {"real", *CONTROLS}
        assert set(part["mode"]) == set(MODES)
        assert part["month"].min() == "2024-02" and part["month"].max() == "2026-10"
    assert set(table[table["network"] != "real"]["n_seeds"]) == {"20"}
    assert set(table[table["network"] == "real"]["n_seeds"]) == {"1"}
    finite = table[table["overlap"] != ""]["overlap"].astype(float)
    assert ((finite >= 0) & (finite <= 1)).all()


def test_top20_recomputed():
    """The no_swarm lists of three named months equal a numpy recomputation from the frozen data (both rankings, counts included)."""
    top = frame("hub_top20.csv")
    net = load.load_net("no_swarm", families=FAMILIES)
    for month in NAMED_MONTHS:
        start = int(np.datetime64(month, "M").astype("datetime64[s]").astype(np.int64))
        end = int((np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[s]").astype(np.int64))
        total = np.bincount(net.parent[net.t < start], minlength=net.n_nodes)
        new = np.bincount(net.parent[(net.t >= start) & (net.t < end)], minlength=net.n_nodes)
        for mode, counts in (("new", new), ("total", total)):
            order = np.lexsort((np.arange(net.n_nodes), -counts))
            order = order[counts[order] > 0][:20]
            assert len(order) == 20, (month, mode)
            rows = top[(top["version"] == "no_swarm") & (top["mode"] == mode) & (top["month"] == month)].sort_values("rank", key=lambda s: s.astype(int))
            assert list(rows["id"]) == [str(net.ids[i]) for i in order], (month, mode)
            assert list(rows["new"].astype(int)) == [int(new[i]) for i in order], (month, mode)
            assert list(rows["total"].astype(int)) == [int(total[i]) for i in order], (month, mode)


def test_bases_present():
    """The four matched base models have their rows on all three versions, both rankings."""
    numbers = frame("numbers_hubs.csv")
    for version in VERSIONS:
        for label in BASE_LABELS:
            group = "base:" + label
            assert int(value(numbers, version, group, "", "children_end")) > 0
            for mode in MODES:
                for name in ("count_last_month", "rank_last_month", "months_in_top"):
                    value(numbers, version, group, mode, name)  # the row exists (a rank is empty for a base without a child that month)
                assert 0 <= int(value(numbers, version, group, mode, "months_in_top")) <= 34


def test_note_declares_held_out():
    """The note quotes the declaration word for word, and neither the numbers file nor the note carries a provisional mark."""
    from rq2lib import heldout
    text = committed("hubs.md").decode("utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    assert "provisional" not in text.lower()
    numbers = frame("numbers_hubs.csv")
    assert value(numbers, "", "", "", "provisional") == "False"
    assert value(numbers, "", "", "", "n_seeds") == "20"
    for phrase in ("new children in the month", "all children so far", "no Phase 8 parameter may be chosen from"):
        assert phrase in text, phrase


def test_no_aging_network():
    """Every network named in the committed tables is the real one or one of the four aging-free controls."""
    from rq2lib import control_nets
    allowed = {"real", *control_nets.CONTROLS}
    assert set(frame("hub_turnover.csv")["network"]) == allowed
    numbers = frame("numbers_hubs.csv")
    networks = {f for f in numbers["family"] if f and not f.startswith("base:")}
    assert networks == allowed
    assert not any("aging" in name for name in numbers["name"])
