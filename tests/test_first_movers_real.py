"""Checks of the committed real-data young-share and first-mover results (marked `data`; AGE-02, AGE-03; D-04, D-08, D-09, D-15), plan 07-12.

rq2_growth/first_movers.py is tested on a fixture in tests/test_first_movers_stage.py; this module reads what the real run committed
under results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed).
It checks that the three versions carry the real network and the four controls at the three age limits, that the window ends in
2026-10, that the models per upload month, their mean final children and their mean first-year children on no_swarm, the top-20 list
and the first-year children of the four matched base models equal a recomputation from the frozen data written here with numpy and
pandas date arithmetic only, that the four matched base models have their rows on all three versions, that the note quotes the
held-out declaration word for word and carries no provisional mark, and that no network of the tables was grown with aging. It
asserts no particular share or correlation: those are the stage's results (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_first_movers_real.py -m data -q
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
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
BASE_IDS = ("meta-llama/Llama-3.1-8B", "mistralai/Mistral-7B-v0.1", "Qwen/Qwen2.5-7B", "google/gemma-2-9b")
CONTROLS = ("M0", "M1", "M2_measured", "gamma")  # written independently of rq2lib.control_nets
END = int(np.datetime64("2026-11-01").astype("datetime64[s]").astype(np.int64))  # the end of the window: complete months only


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


def plus_a_year(seconds):
    """Epoch seconds 12 calendar months later (pandas DateOffset: the same time of day, a missing day clipped to the month's end)."""
    stamp = pd.to_datetime(np.asarray(seconds, np.int64), unit="s", utc=True) + pd.DateOffset(months=12)
    return np.asarray((stamp - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1), np.int64)


@functools.lru_cache(maxsize=None)
def counts(version):
    """(net, entry, ok, final, first_year, old): numpy counts of one version, from the frozen data and the date supplement."""
    net = load.load_net(version, families=FAMILIES)
    entry, delayed = load.pool_entry(net, node_sec=load.supplement_sec(net))
    ok = (entry != load.NO_TIME) & ~delayed & (entry < END)
    final = np.bincount(net.parent[net.t < END], minlength=net.n_nodes)
    cut = np.full(net.n_nodes, -1, np.int64)
    cut[ok] = plus_a_year(entry[ok])
    first_year = np.bincount(net.parent[net.t < cut[net.parent]], minlength=net.n_nodes)
    return net, entry, ok, final, first_year, ok & (cut <= END)


# ---------------------------------------------------------------- the tests
def test_versions_networks_and_limits():
    """Three versions, the real network and the four controls, days 30, 90 and 365, 20 seeds, and the last month is 2026-10."""
    table = frame("hub_young.csv")
    assert list(table.columns) == ["version", "network", "days", "month", "share", "lo", "hi", "n_seeds"]
    assert set(table["version"]) == set(VERSIONS)
    for version in VERSIONS:
        part = table[table["version"] == version]
        assert set(part["network"]) == {"real", *CONTROLS}
        assert set(part["days"]) == {"30", "90", "365"}
        assert part["month"].min() == "2024-01" and part["month"].max() == "2026-10"
    assert set(table[table["network"] != "real"]["n_seeds"]) == {"20"}
    assert set(table[table["network"] == "real"]["n_seeds"]) == {"1"}
    finite = table[table["share"] != ""]["share"].astype(float)
    assert ((finite >= 0) & (finite <= 1)).all()
    movers = frame("hub_first_movers.csv")
    for version in VERSIONS:
        assert set(movers[movers["version"] == version]["network"]) == {"real", "M1"}


def test_first_year_recomputed():
    """no_swarm: the models, mean final children and mean first-year children per upload month, the top 20 and its final children, and the first-year children of the matched bases equal a numpy recomputation."""
    net, entry, ok, final, first_year, old = counts("no_swarm")
    month = np.full(net.n_nodes, -1, np.int64)
    month[ok] = load.month_of(entry[ok])
    table = frame("hub_first_movers.csv")
    rows = table[(table["version"] == "no_swarm") & (table["network"] == "real")]
    for _, row in rows.iterrows():
        m = int(np.datetime64(row["upload_month"], "M").astype(np.int64))
        here = ok & (month == m)
        assert int(row["n_models"]) == int(here.sum()), row["upload_month"]
        assert float(row["mean_final_children"]) == pytest.approx(final[here].mean(), rel=1e-6, abs=1e-9), row["upload_month"]
        grown = here & old
        if grown.any():
            assert float(row["mean_first_year_children"]) == pytest.approx(first_year[grown].mean(), rel=1e-6, abs=1e-9), row["upload_month"]
        else:
            assert row["mean_first_year_children"] == ""
    assert int(rows["n_models"].astype(int).sum()) == int(ok.sum())  # every model with an upload month is in exactly one cohort
    # the top 20 by final children over all models (ties by node index) and their last trajectory value
    order = np.lexsort((np.arange(net.n_nodes), -final))[:20]
    trajectories = frame("hub_trajectories.csv")
    part = trajectories[trajectories["version"] == "no_swarm"]
    assert set(part["id"]) == {str(net.ids[i]) for i in order}
    last = part[part["month"] == "2026-10"].set_index("id")["children"].astype(int)
    for i in order:
        assert int(last[str(net.ids[i])]) == int(final[i])
    # the matched bases of every version
    bases = frame("hub_bases.csv")
    for version in VERSIONS:
        v_net, v_entry, v_ok, v_final, v_first, v_old = counts(version)
        for label, base_id in zip(BASE_LABELS, BASE_IDS):
            node = int(v_net.index_of(np.array([base_id], dtype=object))[0])
            row = bases[(bases["version"] == version) & (bases["base"] == label)].iloc[0]
            assert int(row["children"]) == int(v_final[node]), (version, label)
            assert (row["first_year_children"] == "") == (not v_old[node]), (version, label)
            if v_old[node]:
                assert int(row["first_year_children"]) == int(v_first[node]), (version, label)


def test_bases_present():
    """The four matched base models have their rows on all three versions."""
    bases = frame("hub_bases.csv")
    assert list(bases.columns) == ["version", "base", "upload_month", "children", "rank", "months_in_top_new", "months_in_top_total",
                                   "first_year_children"]
    numbers = frame("numbers_first_movers.csv")
    for version in VERSIONS:
        assert list(bases[bases["version"] == version]["base"]) == list(BASE_LABELS)
        for label in BASE_LABELS:
            row = bases[(bases["version"] == version) & (bases["base"] == label)].iloc[0]
            assert int(row["children"]) > 0 and int(row["rank"]) >= 1
            assert 0 <= int(row["months_in_top_new"]) <= 34 and 0 <= int(row["months_in_top_total"]) <= 34
            assert value(numbers, version, "base:" + label, "", "children") == row["children"]


def test_note_declares_held_out():
    """The note quotes the declaration word for word, and neither the numbers file nor the note carries a provisional mark."""
    from rq2lib import heldout
    text = committed("first_movers.md").decode("utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    assert "provisional" not in text.lower()
    numbers = frame("numbers_first_movers.csv")
    assert value(numbers, "", "", "", "provisional") == "False"
    assert value(numbers, "", "", "", "n_seeds") == "20"
    for phrase in ("no Phase 8 parameter may be chosen from", "does not correct", "equal-age", "30 days", "90 days", "365 days"):
        assert phrase in text, phrase


def test_no_aging_network():
    """Every network named in the committed tables is the real one or one of the four aging-free controls."""
    from rq2lib import control_nets
    allowed = {"real", *control_nets.CONTROLS}
    assert set(frame("hub_young.csv")["network"]) == allowed
    assert set(frame("hub_first_movers.csv")["network"]) == {"real", control_nets.POPULARITY_ONLY}
    numbers = frame("numbers_first_movers.csv")
    networks = {f for f in numbers["family"] if f and not f.startswith("base:")}
    assert networks == allowed
    assert not any("aging" in name for name in numbers["name"])
