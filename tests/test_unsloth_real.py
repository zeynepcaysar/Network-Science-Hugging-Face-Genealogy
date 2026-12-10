"""Checks of the committed real-data Unsloth case study (marked `data`; CASE-01; D-12), plan 07-03.

rq2_growth/unsloth.py is tested on a hand network and a fixture in tests/test_unsloth.py; this module reads what the real run committed
under results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed).
It recomputes the top-20 lists of the three versions and the four matched base models from the frozen data with numpy only (children
from the edge arrays, ties by node index), checks that the children by edge type add up to the children of every row, that the quoted
kernel equals the primary rows of the committed params files, and that every version carries its nodes, its edges and the four bases.
It asserts no particular rank or count: those are the stage's results (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_unsloth_real.py -m data -q -rs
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
BASE_IDS = {"Llama-3.1-8B": "meta-llama/Llama-3.1-8B", "Mistral-7B": "mistralai/Mistral-7B-v0.1", "Qwen2.5-7B": "Qwen/Qwen2.5-7B",
            "Gemma-2-9B": "google/gemma-2-9b"}  # written here, not imported from the stage
TYPES = ("finetune", "adapter", "quantized", "merge", "unknown")
KERNEL = ("a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi")
OTHER = {"full": "quant_collapsed", "no_swarm": "full", "quant_collapsed": "full"}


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


@pytest.fixture(scope="module")
def nets():
    """The three pooled four-family networks of the frozen data, loaded once."""
    return {version: load.load_net(version, families=FAMILIES) for version in VERSIONS}


def ranking(net):
    """(children, rank) recomputed with numpy only: children from the parent array, rank 1 = most children, ties by node index."""
    children = np.bincount(net.parent, minlength=net.n_nodes)
    order = np.lexsort((np.arange(net.n_nodes), -children))
    rank = np.empty(net.n_nodes, np.int64)
    rank[order] = np.arange(1, net.n_nodes + 1)
    return children, rank


# ---------------------------------------------------------------- the tests
def test_top20_recomputed(nets):
    """Both lists (and the no_swarm list) equal a numpy recomputation from the frozen data: ids, children, children by edge type and
    the rank and children in the other version; the four bases have their rank and children recomputed too."""
    table = frame("unsloth_top20.csv")
    rank = {}
    children = {}
    for version, net in nets.items():
        children[version], rank[version] = ranking(net)
    for version, net in nets.items():
        rows = table[table["version"] == version]
        listed = rows[rows["in_top20"] == "True"].sort_values("rank", key=lambda s: s.astype(int))
        order = np.lexsort((np.arange(net.n_nodes), -children[version]))[:20]
        assert list(listed["id"]) == [str(net.ids[i]) for i in order], version
        assert list(listed["rank"].astype(int)) == list(range(1, 21)), version
        other = nets[OTHER[version]]
        for row in rows.to_dict("records"):
            node = int(net.index_of(np.array([row["id"]], dtype=object))[0])
            assert node >= 0 and int(row["rank"]) == int(rank[version][node]), (version, row["id"])
            assert int(row["children"]) == int(children[version][node]), (version, row["id"])
            counts = np.bincount(net.rel[net.parent == node], minlength=len(load.REL_CODES))
            assert [int(row[t]) for t in TYPES] == [int(c) for c in counts[:5]], (version, row["id"])
            assert str(row["author"]) == str(net.nodes["author"].iloc[node]), (version, row["id"])
            at = int(other.index_of(np.array([row["id"]], dtype=object))[0])
            if at < 0:
                assert row["rank_in_other"] == "" and row["rank_change"] == "" and row["other_children"] == "", (version, row["id"])
            else:
                assert int(row["rank_in_other"]) == int(rank[OTHER[version]][at]), (version, row["id"])
                assert int(row["other_children"]) == int(children[OTHER[version]][at]), (version, row["id"])
                assert int(row["rank_change"]) == (int(row["rank"]) - int(row["rank_in_other"]) if version == "full"
                                                   else int(row["rank_in_other"]) - int(row["rank"])), (version, row["id"])
    for version, net in nets.items():
        for label, ident in BASE_IDS.items():
            row = table[(table["version"] == version) & (table["base"] == label)]
            assert len(row) == 1 and row["id"].iloc[0] == ident, (version, label)
            node = int(net.index_of(np.array([ident], dtype=object))[0])
            assert int(row["rank"].iloc[0]) == int(rank[version][node]) and int(row["children"].iloc[0]) == int(children[version][node])


def test_edge_types_sum():
    """The children by edge type add up to the children of every row, in the version of the row and in the other version."""
    table = frame("unsloth_top20.csv")
    assert len(table) > 60
    own = table[list(TYPES)].astype(int).sum(axis=1)
    assert (own == table["children"].astype(int)).all()
    has = table["other_children"] != ""
    assert has.any()
    other = table[has][[f"other_{t}" for t in TYPES]].astype(int).sum(axis=1)
    assert (other == table[has]["other_children"].astype(int)).all()
    assert (table[~has][[f"other_{t}" for t in TYPES]] == "").all().all()
    assert "reupload" not in table.columns  # the networks are read without aliases: five edge types


def test_kernel_quoted_matches():
    """The quoted a, beta and intervals of every version equal the primary row of the committed params file, and the note shows them."""
    numbers = frame("numbers_unsloth.csv")
    text = committed("unsloth.md").decode("utf-8")
    for version in VERSIONS:
        params = pd.read_csv(StringIO(blob(f"results/rq2/params_{version}.csv").decode("utf-8")), dtype=str, keep_default_na=False)
        primary = params[params["is_primary"] == "True"]
        assert len(primary) == 1, version
        for column in KERNEL:
            quoted = float(value(numbers, version, "pooled", "all", f"kernel_{column}"))
            assert quoted == pytest.approx(float(primary[column].iloc[0]), rel=1e-7), (version, column)
            assert format(float(primary[column].iloc[0]), ".3g") in text, (version, column)
        assert f"`results/rq2/params_{version}.csv`" in text
        assert value(numbers, version, "pooled", "all", "kernel_provisional") == primary["provisional"].iloc[0]


def test_versions_and_bases(nets):
    """Three versions with their nodes, edges and unsloth share recomputed, the four bases in each, and no provisional wording."""
    table = frame("unsloth_top20.csv")
    numbers = frame("numbers_unsloth.csv")
    assert set(table["version"]) == set(VERSIONS)
    for version, net in nets.items():
        assert int(value(numbers, version, "", "", "n_nodes")) == net.n_nodes
        assert int(value(numbers, version, "", "", "n_edges")) == net.n_edges
        mine = net.nodes["author"].to_numpy(object) == "unsloth"
        held = int(np.bincount(net.parent, minlength=net.n_nodes)[mine].sum())
        assert int(value(numbers, version, "", "", "unsloth_children")) == held
        assert int(value(numbers, version, "", "", "unsloth_models")) == int(mine.sum())
        assert float(value(numbers, version, "", "", "unsloth_share")) == pytest.approx(held / net.n_edges, rel=1e-7)
        assert sorted(table[(table["version"] == version) & (table["base"] != "")]["base"]) == sorted(BASE_LABELS)
    assert "provisional" not in committed("unsloth.md").decode("utf-8").lower()
