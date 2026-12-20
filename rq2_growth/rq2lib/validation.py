"""The statistics that a rung is scored on, each defined once and read on a real or a simulated network by one code path (MODEL-03,
MODEL-06; D-06, D-08, D-09).

Definitions (k = number of children of a model, from the edge arrays; a child counts in the month and the second of its own date):

    leaf_share         share of models with k = 0 (sim_stats.leaf_share); with `since`, among the models that entered at or after that second
    top_share          the links that the `top` models with most children hold, over all links (sim_stats.top_share; TOP_N = 10 is the top-10 edge
                       share); with `since`, children dated at or after the second, over the links so counted
    degree_shape_gap   the largest gap between the CCDFs P(K >= x | K >= 1) of two networks, x = 1 to the larger kmax (D-09); it equals
                       scipy.stats.ks_2samp on the models with a child, and childless models do not enter, so it is not the leaf-share gap
    top20_overlap      the month-to-month overlap of the monthly top-20 lists, ranked by the children received in the month ("new", the
                       headline of Phase 7) or by all children so far ("total"); ties by node index; a month with fewer than 20 models that
                       gained a child has no list (skipped and counted); no list at all gives NaN, never 0
    young_share        share of the counted hits whose parent entered the pool less than `days` days before the child (90, the last 12 months of
                       the window); a parent of exactly `days` days is not young
    node_depth         breadth-first distance to the nearest node without a parent, from the edges, the same code for a real and a simulated
                       network (the depth column of load.simulate and the generation column of the data give the same numbers)
    concentration      per month the links, the links to the month's top 1 and top 10 (ranked by new children) and the top-1 and top-10 share
                       of all links so far (MODEL-06)
    kmax_over_n        the largest k over the node count (sim_stats.kmax_over_n)

Why the older distance of rq2lib.sim_stats is not used for the degree shape (D-09): sim_stats.ks_ccdf compares P(K >= x) over all models, and
at x = 1 that is one minus the leaf share, so it always equals the gap in leaf share (Phase 3 review) and would count it twice. The new gap
conditions on K >= 1. ks_ccdf stays as it is: the committed convergence outputs use it.

The monthly lists and the young share are the definitions of rq2lib.turnover, computed here from the same array functions (ranking,
overlap_series, median_overlap, window_months), because the functions of turnover that take a Net refuse a network grown with aging (the
guard of Phase 7, D-15). This module is the explicit way past that guard, and it is itself guarded: every function that reads a network starts
with validation_rule.require_decision, which refuses a network with aging until the rule of plan 08-05 is closed (D-07). On a network without
aging the lists, the overlap and the young share equal those of turnover.py (tests/test_validation.py).

STATS_VERSION goes into the stamp of every replicate file (rq2lib.ladder_runs): when a definition here changes, the version changes and the
files written under the old one count as missing. This module is not imported by rq2lib.ladder (a rung cannot see a score) and no module of
heldout.GUARDED imports it (tests/test_validation_guard.py).

    counts = validation.child_counts(net)                      # int64 array, one count per node; since= second for a later part
    hist = validation.degree_hist(counts)                      # (k, n): the counts that occur and how many models have each
    gap = validation.degree_shape_gap(real_counts, sim_hist)   # counts or histograms; ValueError when no model has a child
    got = validation.top20_overlap(net)                        # {"median", "series", "n_skipped"} over turnover.window_months()
"""
import numpy as np

import load
from rq2lib import sim_stats, turnover, validation_rule

STATS_VERSION = "2"                    # raise it when a definition below changes ("2": the full set of plan 08-02; "1" held two statistics)
STATISTICS = ("leaf_share", "top10_share")
TOP_N = 10                             # top10_share: the ten largest out-degrees over the edge count
TOP_LIST = 20                          # the size of the monthly hub list (D-07 of Phase 7)
MODES = ("new", "total")               # the two rankings of a month: children received in it, children received before it
YOUNG_DAYS = 90                        # young_share: a parent is young when it entered less than this many days before the child (D-08 of Phase 7)
RECENT_MONTHS = 12                     # the months of the young share: the last 12 of the window


def _gate(net):
    """The gate of D-07: ValueError for a network grown with aging until validation_rule.SHAPE_DECISION is written."""
    validation_rule.require_decision(net)


# ---------------------------------------------------------------- child counts and the degree shape
def child_counts(net, since=None):
    """int64 array with the number of children of every node; with `since` (epoch second) only children dated at or after it, undated ones left out."""
    _gate(net)
    if since is None:
        return np.bincount(net.parent, minlength=net.n_nodes)
    keep = (net.t >= since) & (net.t != load.NO_TIME)
    return np.bincount(net.parent[keep], minlength=net.n_nodes)


def degree_hist(counts):
    """(k, n): the child counts that occur, ascending, and how many models have each (both int64); counts of 0 are included."""
    counts = np.asarray(counts, np.int64).ravel()
    if len(counts) and counts.min() < 0:
        raise ValueError("a child count cannot be negative")
    k, n = np.unique(counts, return_counts=True)
    return k.astype(np.int64), n.astype(np.int64)


def _as_hist(x):
    """A histogram (k, n) as two int64 arrays; an array of child counts is turned into one."""
    if isinstance(x, tuple) and len(x) == 2 and all(np.ndim(part) == 1 for part in x):
        k, n = np.asarray(x[0], np.int64), np.asarray(x[1], np.int64)
        if len(k) != len(n) or (n < 0).any() or (k < 0).any() or (np.diff(k) <= 0).any():
            raise ValueError("a histogram is (k, n): the counts that occur ascending and a number of models for each")
        return k, n
    return degree_hist(x)


def _with_a_child(hist):
    """(k, n) of the counts of at least 1; ValueError when no model has a child."""
    k, n = _as_hist(hist)
    keep = k >= 1
    k, n = k[keep], n[keep]
    if n.sum() == 0:
        raise ValueError("no model has a child: the degree shape of a network without a child is undefined")
    return k, n


def tail_curve(hist, kmax=None):
    """P(K >= x | K >= 1) for x = 1 to kmax, as floats; kmax defaults to the largest count and a larger one pads with 0 (hist: (k, n) or counts)."""
    k, n = _with_a_child(hist)
    kmax = int(k.max()) if kmax is None else int(kmax)
    if kmax < 1:
        raise ValueError(f"kmax must be at least 1, got {kmax}")
    at = np.zeros(max(kmax, int(k.max())) + 1, np.float64)
    at[k] = n
    return at[::-1].cumsum()[::-1][1:kmax + 1] / n.sum()


def tail_curves(hists):
    """Array with one tail_curve per histogram, every row padded with 0 to the largest kmax of all."""
    prepared = [_with_a_child(h) for h in hists]
    kmax = max(int(k.max()) for k, _ in prepared)
    return np.vstack([tail_curve(h, kmax) for h in prepared])


def degree_shape_gap(a, b):
    """The largest gap between the two tail curves (D-09): scipy.stats.ks_2samp on the models with a child; a and b are counts or histograms.

    ValueError when either network has no model with a child. Childless models are not part of it.
    """
    ka, kb = _with_a_child(a), _with_a_child(b)
    kmax = max(int(ka[0].max()), int(kb[0].max()))
    return float(np.abs(tail_curve(ka, kmax) - tail_curve(kb, kmax)).max())


# ---------------------------------------------------------------- shares of one network
def _entered(net, since, node_sec):
    """Bool per node: dated and entered at or after `since` (node_sec replaces net.node_sec, as for a date supplement)."""
    sec = net.node_sec if node_sec is None else np.asarray(node_sec, np.int64)
    if sec.shape != (net.n_nodes,):
        raise ValueError(f"node_sec has shape {sec.shape} for {net.n_nodes} nodes")
    return (sec >= since) & (sec != load.NO_TIME)


def leaf_share(net, since=None, node_sec=None):
    """Share of the models without a child (sim_stats.leaf_share); with `since`, among the models that entered at or after that second.

    A model is a leaf when it has no child at all; NaN when no model entered at or after `since`.
    """
    _gate(net)
    if since is None:
        return sim_stats.leaf_share(net)
    entered = _entered(net, since, node_sec)
    if not entered.any():
        return float("nan")
    return float(np.mean(np.bincount(net.parent, minlength=net.n_nodes)[entered] == 0))


def top_share(net, top=TOP_N, since=None):
    """Share of the links that the `top` models with most children hold (sim_stats.top_share); with `since`, of the links dated at or after it.

    NaN when `since` is given and no link is dated at or after it.
    """
    _gate(net)
    if since is None:
        return sim_stats.top_share(net, top)
    counts = child_counts(net, since)
    links = int(counts.sum())
    if links == 0:
        return float("nan")
    return float(np.sort(counts)[-top:].sum() / links)


def kmax_over_n(net):
    """Largest number of children over the number of nodes (sim_stats.kmax_over_n; above 0.1 a network counts as condensed)."""
    _gate(net)
    return sim_stats.kmax_over_n(net)


def statistics(net, since=None):
    """{"leaf_share", "top10_share"} of a Net, keys in STATISTICS order."""
    return {"leaf_share": leaf_share(net, since), "top10_share": top_share(net, TOP_N, since)}


# ---------------------------------------------------------------- depth
def node_depth(net):
    """int64 array: the breadth-first distance of every node to the nearest node without a parent, from the edges.

    The same code for a real and a simulated network. On a simulated net it equals the depth column of load.simulate (roots and a slot without
    a parent are 0, otherwise 1 + the smallest parent depth); on the data it equals the generation column. ValueError for a node that no
    parentless node reaches (a cycle). The depth column of a sub-network from subnet() is not recomputed; this function is.
    """
    _gate(net)
    n = net.n_nodes
    depth = np.full(n, -1, np.int64)
    parentless = np.ones(n, bool)
    parentless[net.child] = False
    depth[parentless] = 0
    frontier, level = parentless, 0
    while frontier.any():
        reached = np.zeros(n, bool)
        reached[net.child[frontier[net.parent]]] = True
        reached &= depth < 0
        level += 1
        depth[reached] = level
        frontier = reached
    if (depth < 0).any():
        raise ValueError(f"{int((depth < 0).sum())} nodes are not reached from any node without a parent (a cycle of links)")
    return depth


def mean_depth(net, since=None, node_sec=None):
    """Mean of node_depth over the nodes; with `since`, over the models that entered at or after that second (NaN when there is none)."""
    depth = node_depth(net)
    if since is None:
        return float(depth.mean())
    entered = _entered(net, since, node_sec)
    return float(depth[entered].mean()) if entered.any() else float("nan")


# ---------------------------------------------------------------- months: lists, overlap, young share, concentration
def _month_counts(net, month, mode):
    """int64 array per node: the children received in the month (mode "new") or before its first second ("total")."""
    lo = int(np.searchsorted(net.t, int(load.month_start_sec(month)), side="left"))
    if mode == "total":
        return np.bincount(net.parent[:lo], minlength=net.n_nodes)
    hi = int(np.searchsorted(net.t, int(load.month_start_sec(month + 1)), side="left"))
    return np.bincount(net.parent[lo:hi], minlength=net.n_nodes)


def _ranking(counts, top):
    """turnover.ranking of the nodes with a positive count only (the same list, the node index breaks ties), None with fewer than `top` of them."""
    nodes = np.flatnonzero(counts > 0)
    got = turnover.ranking(counts[nodes], top)
    return None if got is None else nodes[got]


def top20_overlap(net, months=None, mode="new"):
    """{"median", "series", "n_skipped"}: the month-to-month overlap of the monthly top-20 lists over `months`.

    months defaults to turnover.window_months() (2024-01 to 2026-10); mode is "new" (children received in the month, the headline) or "total"
    (all children received before the month). series has one value per month: NaN for the first month, for a month without a list and for the
    month after one; median is the median of the values that exist, NaN when none exists. n_skipped counts the months without a list.
    A child dated at the first second of a month belongs to that month.
    """
    _gate(net)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    months = turnover.window_months() if months is None else np.asarray(months, np.int64)
    tops = [_ranking(_month_counts(net, int(m), mode), TOP_LIST) for m in months]
    series = turnover.overlap_series(tops, months, TOP_LIST)
    return {"median": turnover.median_overlap(series), "series": series, "n_skipped": sum(t is None for t in tops)}


def young_share(net, rep, months=None, days=YOUNG_DAYS):
    """{"share", "young", "hits"} pooled over `months`: the counted hits (rep = events.replay) whose parent entered the pool less than `days` days before.

    months defaults to the last 12 of turnover.window_months(). The age of a parent is the child's second minus the parent's entry second, so a
    hit at exactly `days` days is not young. share is NaN when no hit falls in the months, never 0.
    """
    _gate(net)
    if days <= 0:
        raise ValueError(f"days must be positive, got {days}")
    months = turnover.window_months()[-RECENT_MONTHS:] if months is None else np.asarray(months, np.int64)
    hit = np.asarray(rep["hit"], bool)
    if len(hit) != net.n_edges:
        raise ValueError("rep does not belong to this net (its edge count differs)")
    inside = hit & np.isin(net.month, months)
    age = net.t[inside] - np.asarray(rep["entry_sec"], np.int64)[net.parent[inside]]
    hits, young = int(inside.sum()), int((age < days * 86400).sum())
    return {"share": young / hits if hits else float("nan"), "young": young, "hits": hits}


def _top_sum(counts, top):
    """Sum of the `top` largest of the positive entries of a count array (0 when there are none)."""
    positive = counts[counts > 0]
    if len(positive) <= top:
        return int(positive.sum())
    return int(np.partition(positive, len(positive) - top)[-top:].sum())


def concentration(net, months):
    """Dict of arrays, one value per month (consecutive month numbers): links, top1_new, top10_new, share1_new, share10_new, top1_so_far, top10_so_far.

    links is the number of links dated in the month; top1_new and top10_new the links of the month that go to the one and to the ten models with most
    new children in it, and share1_new and share10_new those over links (NaN for a month without links, with links 0). top1_so_far and top10_so_far
    are the shares of all links dated before the end of the month that the one and the ten models with most children by then hold (NaN while
    there is no link). A child dated at the first second of a month belongs to it.
    """
    _gate(net)
    months = np.asarray(months, np.int64)
    if len(months) == 0:
        raise ValueError("months is empty")
    if (np.diff(months) != 1).any():
        raise ValueError("months must be consecutive month numbers")
    bounds = np.searchsorted(net.t, load.month_start_sec(np.append(months, months[-1] + 1)), side="left")
    cum = np.bincount(net.parent[:bounds[0]], minlength=net.n_nodes)
    size = len(months)
    out = {name: np.zeros(size, np.int64) for name in ("links", "top1_new", "top10_new")}
    out.update({name: np.full(size, np.nan) for name in ("share1_new", "share10_new", "top1_so_far", "top10_so_far")})
    for i in range(size):
        new = np.bincount(net.parent[bounds[i]:bounds[i + 1]], minlength=net.n_nodes)
        cum += new
        links, so_far = int(bounds[i + 1] - bounds[i]), int(bounds[i + 1])
        out["links"][i] = links
        out["top1_new"][i], out["top10_new"][i] = _top_sum(new, 1), _top_sum(new, 10)
        if links:
            out["share1_new"][i], out["share10_new"][i] = out["top1_new"][i] / links, out["top10_new"][i] / links
        if so_far:
            out["top1_so_far"][i], out["top10_so_far"][i] = _top_sum(cum, 1) / so_far, _top_sum(cum, 10) / so_far
    return out


# ---------------------------------------------------------------- sub-networks
def subnet(net, mask):
    """The Net of the nodes where `mask` (bool per node) is true and the links between them, in the order of the original.

    For the matched base models and other parts of a network. meta is carried over (a net with aging stays one); the depth column of
    a simulated net is not recomputed, use node_depth. ValueError for a mask of the wrong size or without a true entry.
    """
    mask = np.asarray(mask, bool)
    if mask.shape != (net.n_nodes,):
        raise ValueError(f"mask has shape {mask.shape} for {net.n_nodes} nodes")
    if not mask.any():
        raise ValueError("the mask selects no node")
    place = np.cumsum(mask) - 1
    keep = mask[net.parent] & mask[net.child]
    nodes = None if net.nodes is None else net.nodes.loc[mask].reset_index(drop=True)
    return load.Net(net.ids[mask], net.node_sec[mask], place[net.parent[keep]], place[net.child[keep]], net.rel[keep], nodes, net.meta)
