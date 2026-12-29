"""Tests of the group masks of the Phase 5 kernel stage, rq2lib.groups (KERN-02, KERN-03; D-03, D-08, D-09).

A group is a boolean mask over the nodes of one pooled four-family net: a family, the pooled group, a matched base unit (the
descendant subtrees of the base model and its paired instruct model, D-08), the official or community series of any of these, and
(on the whole net) the parentless non-family roots whose v1 date stays missing (D-03). The tests run on the generated four-family
dataset of tests/kernel_fixture.py (module-scoped, load.DATA pointed at it) and check: the family masks, the subtree masks and
overlap, the D-09 windows (25 calendar months from the first of the release month of the earlier seed entry, release month
included), the union of the official flags, the D-03 reset, and that a family mask on the pooled net gives the same (month, k) cells
as the net loaded for that family alone. The three `data` tests repeat the subtree, window and pooled-versus-family checks on the
frozen real files.

Run from the repo root after activating the venv:  python -m pytest tests/test_groups.py
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture
import load

REAL_DATA = load.DATA  # the frozen data folder, read at import time, before the fx fixture repoints load.DATA
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
VERSIONS = ("full", "no_swarm", "quant_collapsed")


# ---------------------------------------------------------------- fixture
@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    """The generated dataset with load.DATA pointing at it for the whole module."""
    import load
    base = tmp_path_factory.mktemp("groups")
    data, expected = kernel_fixture.build(base)
    patch = pytest.MonkeyPatch()
    patch.setattr(load, "DATA", data)
    patch.delenv("HFG_CACHE", raising=False)
    nets = {v: load.load_net(v, families=FAMILIES) for v in VERSIONS}
    nodes_full = load.load_tables("full")[0]
    yield SimpleNamespace(data=data, expected=expected, nets=nets, nodes_full=nodes_full)
    patch.undo()


def window_of(net):
    """(start, end, months, bounds, rep) of the net's own family window with the v1 dates (no supplement, no network)."""
    from rq2lib import events, exposure
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    return start, end, months, bounds, events.replay(net, start, end)


# ---------------------------------------------------------------- the fixture itself
def test_fixture_shape(fx):
    import load
    for name in kernel_fixture.FILES + ("MANIFEST.txt",):
        assert (fx.data / name).is_file(), name
    for version in VERSIONS:
        net = load.load_net(version)
        assert (net.n_nodes, net.n_edges) == fx.expected["counts"][version], version
    assert fx.expected["overlap"]["full"] == 1
    assert fx.expected["n_reset"] == 1


# ---------------------------------------------------------------- families and units
def test_family_masks(fx):
    from rq2lib import groups
    net = fx.nets["full"]
    text = net.nodes["families"].to_numpy(object)
    total = np.zeros(net.n_nodes, int)
    for family in FAMILIES:
        mask = groups.family_mask(net, family)
        assert mask.dtype == bool and len(mask) == net.n_nodes
        assert (mask == np.array([family in t.split(";") for t in text])).all(), family
        total += mask
    merge = net.index_of([fx.expected["merge_child"]])[0]
    assert groups.family_mask(net, "Llama")[merge] and groups.family_mask(net, "Mistral")[merge]
    assert (total >= 1).all()  # the pooled net holds family nodes only: every node is in a family
    assert int((total == 2).sum()) == 1 and total.sum() == net.n_nodes + 1  # the merge child is in two families, once in pooled
    with pytest.raises(ValueError, match="Narnia"):
        groups.family_mask(net, "Narnia")


def test_module_invariants_are_not_asserts():
    """The BASE_PAIRS / BASE_LABELS guard survives python -O: no module-level assert statement, a ValueError instead (IN-10)."""
    import ast
    from rq2lib import groups
    tree = ast.parse(Path(groups.__file__).read_text(encoding="utf-8"))
    assert not [node for node in tree.body if isinstance(node, ast.Assert)]
    assert [node for node in tree.body if isinstance(node, ast.If) and any(isinstance(n, ast.Raise) for n in node.body)]


def test_subtree_masks(fx):
    from rq2lib import groups
    assert tuple((label, base, instruct) for label, (base, instruct) in fx.expected["seeds"].items()) == groups.BASE_PAIRS
    for version in VERSIONS:
        net = fx.nets[version]
        masks = groups.base_masks(net)
        assert list(masks) == [label for label, _, _ in groups.BASE_PAIRS]
        for label, mask in masks.items():
            assert sorted(net.ids[mask].tolist()) == fx.expected["units"][version][label], (version, label)
        assert groups.overlap_count(masks.values()) == fx.expected["overlap"][version]
    net = fx.nets["full"]
    masks = groups.base_masks(net)
    gemma = net.ids[masks["Gemma-2-9B"]]
    assert "google/gemma-2-9b" in gemma and "google/gemma-2-9b-it" in gemma
    mistral = net.ids[masks["Mistral-7B"]]  # the unit joins two roots
    assert "mistralai/Mistral-7B-v0.1" in mistral and "mistralai/Mistral-7B-Instruct-v0.2" in mistral
    assert fx.expected["swarm_hub"] not in net.ids[np.logical_or.reduce(list(masks.values()))]
    with pytest.raises(ValueError, match="nope/missing"):
        groups.subtree_mask(net, ["nope/missing", "Qwen/Qwen2.5-7B"])


def test_missing_seed_names_the_seed(fx):
    from rq2lib import groups
    import load
    net = load.load_net("full", families=["Llama"])  # the other three families' seeds are not in this net
    with pytest.raises(ValueError, match="Mistral-7B-v0.1"):
        groups.base_masks(net)


# ---------------------------------------------------------------- windows
def test_base_window(fx):
    import load
    from rq2lib import groups
    net = fx.nets["full"]
    start, end, months, bounds, rep = window_of(net)
    sec = kernel_fixture.sec
    want = {"Llama-3.1-8B": (sec(2024, 7, 1), sec(2026, 8, 1)), "Mistral-7B": (sec(2023, 9, 1), sec(2025, 10, 1)),
            "Qwen2.5-7B": (sec(2024, 9, 1), sec(2026, 10, 1)), "Gemma-2-9B": (sec(2024, 6, 1), sec(2026, 7, 1))}
    for pair in groups.BASE_PAIRS:
        windows = groups.base_window(rep["entry_sec"], net, pair, (start, end))
        assert windows["base_25m"] == want[pair[0]], pair[0]
        assert windows["lifetime"] == (want[pair[0]][0], end)
        mask = groups.month_mask(months, bounds, *windows["base_25m"])
        assert int(mask.sum()) == 25 and mask.dtype == bool
        assert int(groups.month_mask(months, bounds, *windows["lifetime"]).sum()) == len(months) - int(np.flatnonzero(mask)[0])
    gemma = next(p for p in groups.BASE_PAIRS if p[0] == "Gemma-2-9B")
    base, instruct = net.index_of([gemma[1], gemma[2]])
    assert rep["entry_sec"][instruct] <= rep["entry_sec"][base]  # the instruct model is five minutes older: the unit's entry month is June
    assert int(load.month_of(rep["entry_sec"][base])) == int(load.month_of(rep["entry_sec"][instruct]))
    short = groups.base_window(rep["entry_sec"], net, groups.BASE_PAIRS[1], (start, sec(2025, 1, 1)))  # capped at the window end
    assert short["base_25m"] == (sec(2023, 9, 1), sec(2025, 1, 1))
    with pytest.raises(ValueError):
        groups.base_window(rep["entry_sec"], net, ("x", "nope/a", "nope/b"), (start, end))


# ---------------------------------------------------------------- official series
def test_official_union(fx):
    from rq2lib import groups, official
    net = fx.nets["full"]
    frame = official.build_official(fx.nodes_full)
    flags = groups.official_flags(net, frame)
    assert set(flags) == {"is_official", "is_root", "mirror_of"}
    for family in FAMILIES:
        per_family = official.node_flags(net, frame, family)["is_official"]
        assert int(per_family.sum()) == fx.expected["official_by_family"][family], family
        assert not (per_family & ~flags["is_official"]).any()
    assert int(flags["is_official"].sum()) == sum(fx.expected["official_by_family"].values())  # each official node once
    assert flags["is_root"][flags["is_official"]].any() and not flags["is_root"][~flags["is_official"]].any()
    for label, mask in groups.base_masks(net).items():
        everything = groups.series_mask(flags, "all", mask)
        community = groups.series_mask(flags, "community", mask)
        officials = groups.series_mask(flags, "official", mask)
        assert (everything == mask).all()
        assert not (community & officials).any() and ((community | officials) == mask).all(), label
        assert not (community & flags["is_official"]).any()
    assert (groups.series_mask(flags, "all") == np.ones(net.n_nodes, bool)).all()
    with pytest.raises(ValueError):
        groups.series_mask(flags, "quantised")


# ---------------------------------------------------------------- D-03
def test_whole_node_sec(fx):
    import load
    from rq2lib import groups
    net = load.load_net("full")
    supplied = net.node_sec.copy()
    orphan = net.index_of([fx.expected["nonfamily_undated_root"]])[0]
    assert supplied[orphan] == load.NO_TIME
    supplied[orphan] = kernel_fixture.sec(2023, 10, 1)  # the date supplement would date the root
    before = supplied.copy()
    out, n_reset = groups.whole_node_sec(net, supplied)
    assert (supplied == before).all()  # the input is not changed
    assert out[orphan] == load.NO_TIME
    assert n_reset == fx.expected["n_reset"]
    changed = np.flatnonzero(out != supplied)
    assert changed.tolist() == [orphan]
    for name in (fx.expected["undated_parent"], fx.expected["nonfamily_dated_root"], "meta-llama/Llama-3.1-8B"):
        i = net.index_of([name])[0]
        assert out[i] == supplied[i], name  # family nodes and dated nodes keep their seconds
    undated_family = net.index_of([fx.expected["undated_parent"]])[0]
    stamped = supplied.copy()
    stamped[undated_family] = kernel_fixture.sec(2024, 1, 1)  # an undated node with a parent is not reset either
    assert groups.whole_node_sec(net, stamped)[0][undated_family] == stamped[undated_family]
    with pytest.raises(ValueError):
        groups.whole_node_sec(load.Net(net.ids, net.node_sec, net.parent, net.child), supplied)  # no nodes table


# ---------------------------------------------------------------- pooled mask against the family net
def cells_after(cells, month):
    return cells[cells["month"] >= month].reset_index(drop=True)


@pytest.mark.parametrize("version", ("full", "no_swarm"))
def test_pooled_mask_equals_family_net_cells(fx, version):
    import load
    from rq2lib import events, exposure, groups
    pooled = fx.nets[version]
    start, end, months, bounds, rep = window_of(pooled)
    for family in FAMILIES:
        mask = groups.family_mask(pooled, family)
        cells_pooled, _ = exposure.kernel_cells(pooled, rep, bounds, months, mask)
        alone = load.load_net(version, families=[family])
        f_start, f_end = events.family_window(alone)
        f_months, f_bounds = exposure.month_bounds(f_start, f_end)
        cells_alone, _ = exposure.kernel_cells(alone, events.replay(alone, f_start, f_end), f_bounds, f_months)
        got = cells_after(cells_pooled, int(f_months[0]))
        assert len(cells_alone) > 0 and len(got) == len(cells_alone), family
        pd.testing.assert_frame_equal(got, cells_alone, check_dtype=True)


# ---------------------------------------------------------------- real data
@pytest.fixture
def real_data(monkeypatch):
    """load.DATA back on the frozen files: the module-scoped fx fixture keeps load.DATA on the generated dataset until the module ends."""
    monkeypatch.setattr(load, "DATA", REAL_DATA)
    monkeypatch.delenv("HFG_CACHE", raising=False)


@pytest.mark.data
def test_real_base_subtrees(real_data):
    import load
    from rq2lib import groups, params
    want = {"full": (21946, 15107, 23266, 5189), "quant_collapsed": (16841, 12782, 19756, 3515)}
    want["no_swarm"] = want["full"]
    overlap = {"full": 10, "no_swarm": 10, "quant_collapsed": 7}
    for version in VERSIONS:
        net = load.load_net(version, families=params.FAMILIES)
        masks = groups.base_masks(net)
        assert tuple(int(m.sum()) for m in masks.values()) == want[version], version
        assert groups.overlap_count(masks.values()) == overlap[version], version


@pytest.mark.data
def test_real_base_windows(real_data):
    import load
    from rq2lib import events, exposure, groups, params
    net = load.load_net("full", families=params.FAMILIES)
    start, end = events.family_window(net)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    sec = kernel_fixture.sec
    want = {"Qwen2.5-7B": (sec(2024, 9, 1), sec(2026, 10, 1)), "Gemma-2-9B": (sec(2024, 6, 1), sec(2026, 7, 1)),
            "Mistral-7B": (sec(2023, 9, 1), sec(2025, 10, 1)), "Llama-3.1-8B": (sec(2024, 7, 1), sec(2026, 8, 1))}
    for pair in groups.BASE_PAIRS:
        windows = groups.base_window(rep["entry_sec"], net, pair, (start, end))
        assert windows["base_25m"] == want[pair[0]], pair[0]
        assert windows["lifetime"] == (want[pair[0]][0], sec(2026, 11, 1))


@pytest.mark.data
def test_real_qwen_pooled_equals_family(real_data):
    import load
    from rq2lib import events, exposure, groups, params
    pooled = load.load_net("full", families=params.FAMILIES)
    start, end = events.family_window(pooled)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(pooled, start, end)
    cells_pooled, _ = exposure.kernel_cells(pooled, rep, bounds, months, groups.family_mask(pooled, "Qwen"))
    alone = load.load_net("full", families=["Qwen"])
    f_start, f_end = events.family_window(alone)
    f_months, f_bounds = exposure.month_bounds(f_start, f_end)
    cells_alone, _ = exposure.kernel_cells(alone, events.replay(alone, f_start, f_end), f_bounds, f_months)
    got = cells_after(cells_pooled, int(f_months[0]))
    assert len(got) == len(cells_alone) == 95223
    pd.testing.assert_frame_equal(got, cells_alone, check_dtype=True)
