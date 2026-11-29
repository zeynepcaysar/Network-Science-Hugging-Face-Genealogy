"""Groups of the Phase 5 kernel stage as node masks on one net: families, matched base units, official series, base windows, the
whole-network reset (D-03, D-08, D-09).

A group is never a net of its own. The stage loads one pooled four-family net per version (multi-family nodes counted once) and
every row is a boolean mask over its nodes: the parent pool of the row (rq2lib.bootstrap.row_data node_mask). All groups of one net
therefore share the replicate weights of the bootstrap, so a later joint test sees the true covariance between groups.

- family_mask: nodes that list the family in their ";"-joined families text. A merge child of two families is in both masks and in
  the pooled group once.
- subtree_mask / base_masks (D-08): the unit of a matched base model is the union of the descendant subtrees of the base model and
  its paired instruct model, found by a breadth-first search over the parent -> child matrix (scipy.sparse.csgraph, no networkx).
  Mistral-7B-Instruct-v0.2 is a separate root, so the Mistral unit joins two roots. A seed that is not in the net raises ValueError
  naming it; nodes below two seeds (merge children) are in both units, overlap_count counts them.
- official_flags / series_mask: the frozen official list (rq2lib.official) as flags over all four families, a node official in any of
  its families being official once; the series are all, community (official parents removed) and official.
- base_window / month_mask (D-09, assumption A8): the headline base comparison covers each unit's first 25 calendar months, counted
  from 00:00 UTC on the first of the release month of the earlier pool entry of base and instruct, the release month included (it
  holds the launch), capped at the window end; the lifetime window runs from the same start to the window end. Both give a start
  and an end second; month_mask turns them into a bool per calendar month of the net's window for bootstrap.row_data.
- whole_node_sec (D-03): the whole network holds nodes outside the four families. A parentless non-family node that has no date in
  v1 is a model whose childless peers are missing from the snapshot, so a supplement date for it would bias Pi(0) upward; it keeps
  its delayed entry (its second is NO_TIME again, so the pool rule enters it at its first child). The count of such nodes is
  reported in the numbers file.

    masks = groups.base_masks(net)                           # label -> bool per node
    flags = groups.official_flags(net, official_df)
    rows = groups.series_mask(flags, "community", masks["Qwen2.5-7B"])
    windows = groups.base_window(rep["entry_sec"], net, groups.BASE_PAIRS[2], (start, end))
    use = groups.month_mask(months, bounds, *windows["base_25m"])
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph

import load
from rq2lib import official, params

# the eight matched seeds, copied from checks/family_counts.py BASES (not imported: scripts and checks do not import each other):
# label, base model, paired instruct model, in params.BASE_LABELS order (D-08)
BASE_PAIRS = (
    ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
    ("Mistral-7B", "mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2"),
    ("Qwen2.5-7B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
    ("Gemma-2-9B", "google/gemma-2-9b", "google/gemma-2-9b-it"),
)
assert tuple(pair[0] for pair in BASE_PAIRS) == params.BASE_LABELS, "BASE_PAIRS must follow params.BASE_LABELS"
BASE_HORIZON_MONTHS = 25  # D-09, assumption A8: calendar months from the first of the release month (the release month included)
SERIES_RULES = ("all", "community", "official")


def _need_nodes(net, what):
    if net.nodes is None or "families" not in net.nodes.columns:
        raise ValueError(f"{what} needs a net with a nodes table that has a families column")


# ---------------------------------------------------------------- families
def family_mask(net, family):
    """Bool per node: the family is one of the node's ";"-joined families. ValueError for a family outside params.FAMILIES."""
    if family not in params.FAMILIES:
        raise ValueError(f"family must be one of {params.FAMILIES}, not {family!r}")
    _need_nodes(net, "family_mask")
    text = net.nodes["families"]
    has = {value: family in str(value).split(";") for value in pd.unique(text)}  # few distinct strings: map once per string
    return text.map(has).to_numpy(bool)


# ---------------------------------------------------------------- official series
def official_flags(net, official_df):
    """{is_official, is_root, mirror_of}: the official.node_flags of every family combined, a node official in any family once.

    is_official and is_root are the OR over the families, mirror_of takes the first family (params.FAMILIES order) that sets it.
    """
    out = {"is_official": np.zeros(net.n_nodes, bool), "is_root": np.zeros(net.n_nodes, bool),
           "mirror_of": np.full(net.n_nodes, "", dtype=object)}
    for family in params.FAMILIES:
        flags = official.node_flags(net, official_df, family)
        out["is_official"] |= flags["is_official"]
        out["is_root"] |= flags["is_root"]
        unset = out["mirror_of"] == ""
        out["mirror_of"][unset] = flags["mirror_of"][unset]
    return out


def series_mask(flags, series, base_mask=None):
    """The parents of a series inside base_mask (default: every node): all, community (not official) or official."""
    if series not in SERIES_RULES:
        raise ValueError(f"series must be one of {SERIES_RULES}, not {series!r}")
    official_mask = np.asarray(flags["is_official"], bool)
    base = np.ones(len(official_mask), bool) if base_mask is None else np.asarray(base_mask, bool)
    if len(base) != len(official_mask):
        raise ValueError(f"base_mask has {len(base)} entries for {len(official_mask)} nodes")
    if series == "all":
        return base.copy()
    return base & ~official_mask if series == "community" else base & official_mask


# ---------------------------------------------------------------- base units
def _children_matrix(net):
    """CSR parent -> child matrix of the net (n x n, int8 ones)."""
    return sparse.csr_matrix((np.ones(net.n_edges, np.int8), (net.parent, net.child)), shape=(net.n_nodes, net.n_nodes))


def subtree_mask(net, seed_ids, graph=None):
    """Bool per node: the seeds and every node below them (union over seeds). ValueError listing the seeds that are not in the net.

    graph may carry a precomputed _children_matrix(net).
    """
    seed_ids = [str(s) for s in seed_ids]
    where = net.index_of(np.asarray(seed_ids, dtype=object))
    missing = [s for s, i in zip(seed_ids, where) if i < 0]
    if missing:
        raise ValueError(f"seed model(s) not in the net: {', '.join(missing)}")
    graph = _children_matrix(net) if graph is None else graph
    mask = np.zeros(net.n_nodes, bool)
    for seed in where.tolist():
        mask[csgraph.breadth_first_order(graph, seed, directed=True, return_predecessors=False)] = True
    return mask


def base_masks(net):
    """{label: bool per node}: the unit of every matched base model (base and paired instruct subtrees), in BASE_PAIRS order."""
    graph = _children_matrix(net)
    return {label: subtree_mask(net, (base, instruct), graph) for label, base, instruct in BASE_PAIRS}


def overlap_count(masks):
    """Number of nodes that are in more than one of the masks."""
    masks = [np.asarray(m, bool) for m in masks]
    if not masks:
        return 0
    return int((np.sum(masks, axis=0) > 1).sum())


# ---------------------------------------------------------------- windows
def base_window(entry_sec, net, pair, window, horizon=BASE_HORIZON_MONTHS):
    """{"base_25m": (start, end), "lifetime": (start, window_end)} in epoch seconds for one unit (D-09, assumption A8).

    start is 00:00 UTC on the first of the month of the earlier pool entry of the base and the instruct model of pair (a
    BASE_PAIRS entry), the release month included; base_25m ends horizon calendar months later or at the window end, whichever
    is earlier; lifetime ends at the window end. window is the (start, end) of the net's window; a start before the window start
    is moved to it. entry_sec is the per-node pool entry of the replay.
    """
    where = net.index_of(np.asarray(pair[1:], dtype=object))
    missing = [s for s, i in zip(pair[1:], where) if i < 0]
    if missing:
        raise ValueError(f"seed model(s) not in the net: {', '.join(missing)}")
    first = int(np.min(np.asarray(entry_sec, np.int64)[where]))
    window_start, window_end = int(window[0]), int(window[1])
    if first == load.NO_TIME or first >= window_end:
        raise ValueError(f"{pair[0]} enters the pool at {first}, not before the window end {window_end}")
    month = int(load.month_of(first))
    start = max(int(load.month_start_sec(month)), window_start)
    end = min(int(load.month_start_sec(month + int(horizon))), window_end)
    return {"base_25m": (start, end), "lifetime": (start, window_end)}


def month_mask(months, bounds, start, end):
    """Bool per calendar month of the window: the month lies completely inside [start, end)."""
    bounds = np.asarray(bounds, np.int64)
    if len(bounds) != len(months) + 1:
        raise ValueError("bounds must have one more entry than months")
    return (bounds[:-1] >= int(start)) & (bounds[1:] <= int(end))


# ---------------------------------------------------------------- whole network (D-03)
def whole_node_sec(net, node_sec):
    """(copy, n_reset): node_sec with the second of every parentless non-family node that is undated in v1 set back to NO_TIME.

    The rule selects nodes of in-degree 0 whose families text is empty and whose v1 second net.node_sec is NO_TIME; the date
    supplement (node_sec) may have dated them, and the reset keeps their delayed entry. n_reset is the number of such nodes,
    whether or not node_sec dated them. node_sec is not changed.
    """
    _need_nodes(net, "whole_node_sec")
    in_degree = np.bincount(net.child, minlength=net.n_nodes)
    rule = (in_degree == 0) & (net.nodes["families"].to_numpy(object) == "") & (net.node_sec == load.NO_TIME)
    out = np.asarray(node_sec, np.int64).copy()
    out[rule] = load.NO_TIME
    return out, int(rule.sum())
