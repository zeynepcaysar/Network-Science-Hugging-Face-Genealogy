"""Hub turnover: the monthly top-20 lists of a network, their month-to-month overlap and the months models spend in them (AGE-02;
D-07, D-15).

Integer arrays only (no networkx). The universe is whatever Net is given; the stages pass the pooled four-family net of a version
(or a simulated net grown on its arrival schedule). A month is a calendar month (months since 1970-01, load.month_of); it starts
at its first UTC second, and a child dated in that second belongs to the new month.

Two rankings of the same month (D-07, MODES):

    new     children received IN the month; the headline, who is winning now
    total   children received BEFORE the month's first second (all children so far, the start-of-month degree of
            load.outdeg_before, as sim_stats.top_overlap ranks it); sits beside the headline

Both rank the nodes with a positive count, largest first, ties by node index (the rule of sim_stats.top_overlap). A month with
fewer than `top` positive nodes has no list (None): it is skipped and counted, never padded with zero counts. The overlap of
month m is |list(m - 1) & list(m)| / top and exists only when both months are consecutive calendar months and both have a list;
an overlap that does not exist is NaN, and the median of no overlap is NaN, never 0.

    from rq2lib import turnover
    months = turnover.window_months()                           # 2024-01 to 2026-10, 34 consecutive months
    tops = turnover.monthly_top(net, months, "new")             # list of index arrays, None where a month has no list
    overlaps = turnover.overlap_series(tops, months)            # NaN at the first month and wherever a list is missing
    nodes, spent = turnover.time_in_top(tops)                   # months each listed node spent in the lists
    summary = turnover.turnover_of(net, "new")                  # all of the above in one dict

Young share and first movers (plan 07-12; AGE-02, AGE-03; D-08, D-09), on the counted hits of events.replay so that the real and the
simulated networks are read with the one definition the kernel uses:

    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))           # a simulated net: replay(sim, start, end)
    got = turnover.young_share_by_month(net, rep, months, 90)    # dict: share, young, hits per month; NaN share without hits
    frame = turnover.first_movers(net, rep, end)                 # node, upload_month, final_children, first_year_children
    k_t = turnover.trajectories(net, nodes, months)              # (nodes, months) cumulative children at each month's end

A link goes to a young model when the parent entered the pool strictly less than `days` days before the child: a child at exactly the
limit is not young, one second less is (D-08: 90 days is the headline, 30 and 365 days sit beside it). An upload month is the
month of a model's pool entry (the date supplement is applied by the caller through rep); a delayed parent (undated, or dated after
its first child) has none and is left out of first_movers and counted in frame.attrs.

D-15: the Phase 8 validation targets include the top-20 overlap and the young share, so every function that takes a net starts with
heldout.refuse_aging(net) and raises ValueError for a network grown with aging.
"""
import numpy as np
import pandas as pd

import load
from rq2lib import heldout

TOP = 20                      # D-07: the size of the monthly hub list
MODES = ("new", "total")      # D-07: the headline ranks by new children in the month, "total" is the ranking by all children so far
FIRST_MONTH = "2024-01"       # the window of the turnover: the first months of the family window hold too few models for a top 20
LAST_MONTH = "2026-10"        # the last complete month of the data (events.WINDOW_END is 2026-11-01)
YOUNG_DAYS = (90, 30, 365)    # D-08: a model is young under 90 days in the headline (first), with 30 and 365 days beside it
FIRST_YEAR_MONTHS = 12        # D-09: children in each model's first 12 months, for models at least that old at the window end


# ---------------------------------------------------------------- months
def month_index(text):
    """Months since 1970-01 of a 'YYYY-MM' text, as an int."""
    return int(np.datetime64(text, "M").astype(np.int64))


def month_label(month):
    """'YYYY-MM' of a month number (months since 1970-01)."""
    return str(np.datetime64(int(month), "M"))


def window_months(first=FIRST_MONTH, last=LAST_MONTH):
    """The consecutive month numbers from `first` to `last` (both 'YYYY-MM', both included) as an int64 array."""
    return np.arange(month_index(first), month_index(last) + 1, dtype=np.int64)


# ---------------------------------------------------------------- counts and lists
def monthly_counts(net, month):
    """(new, total): int64 arrays with one entry per node, the children received in the month and those received before it.

    A child counts in `total` when it is dated strictly before the month's first second, and in `new` when it is dated from that
    second up to, not including, the first second of the next month.
    """
    heldout.refuse_aging(net)
    start = load.outdeg_before(net, load.month_start_sec(month))
    end = load.outdeg_before(net, load.month_start_sec(month + 1))
    return (end - start).astype(np.int64), start.astype(np.int64)


def ranking(counts, top=TOP):
    """Index array of the `top` nodes with the largest positive count (ties by node index), or None with fewer than `top` positive."""
    counts = np.asarray(counts)
    if int((counts > 0).sum()) < top:
        return None
    return np.lexsort((np.arange(len(counts)), -counts))[:top]


def _check_node_mask(net, node_mask):
    """The mask as a bool array, or None; ValueError unless it has one entry per node of the net."""
    if node_mask is None:
        return None
    node_mask = np.asarray(node_mask, bool)
    if node_mask.shape != (net.n_nodes,):
        raise ValueError(f"node_mask has shape {node_mask.shape} for {net.n_nodes} nodes")
    return node_mask


def monthly_top(net, months, mode, top=TOP, node_mask=None):
    """One entry per month of `months`: the index array of its top list in `mode`, or None when the month has no list.

    node_mask (bool per node, default every node) ranks the masked nodes only, as in a family's own top list: the count of a node
    outside the mask is 0, so a month with fewer than `top` positive masked nodes has no list.
    """
    heldout.refuse_aging(net)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    node_mask = _check_node_mask(net, node_mask)
    tops = []
    for month in months:
        new, total = monthly_counts(net, int(month))
        counts = new if mode == "new" else total
        tops.append(ranking(counts if node_mask is None else np.where(node_mask, counts, 0), top))
    return tops


# ---------------------------------------------------------------- overlap and time in the top
def overlap_series(tops, months=None, top=TOP):
    """Float array with one overlap per month: |list(m - 1) & list(m)| / top, NaN where it does not exist.

    The first month has none. With `months` (the month numbers of the lists), an overlap exists only when the previous entry is the
    previous calendar month; without it the lists are taken to be consecutive months.
    """
    out = np.full(len(tops), np.nan)
    for i in range(1, len(tops)):
        if tops[i] is None or tops[i - 1] is None:
            continue
        if months is not None and int(months[i]) - int(months[i - 1]) != 1:
            continue
        out[i] = len(np.intersect1d(tops[i], tops[i - 1])) / top
    return out


def median_overlap(overlaps):
    """Median of the overlaps that exist; NaN (not 0) when none exists."""
    finite = np.asarray(overlaps, float)
    finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if len(finite) else float("nan")


def time_in_top(tops):
    """(nodes, months): the nodes that were in at least one list, sorted by index, and the number of lists each was in."""
    listed = [np.asarray(t) for t in tops if t is not None]
    if not listed:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    nodes, spent = np.unique(np.concatenate(listed), return_counts=True)
    return nodes.astype(np.int64), spent.astype(np.int64)


# ---------------------------------------------------------------- one ranking of one net
def turnover_of(net, mode, months=None, top=TOP):
    """Dict of one ranking of one net over a window: months, tops, overlaps, n_months, n_skipped, in_top, median_overlap.

    months defaults to window_months(). n_skipped counts the months without a list; in_top is time_in_top(tops).
    """
    heldout.refuse_aging(net)
    months = window_months() if months is None else np.asarray(months, np.int64)
    tops = monthly_top(net, months, mode, top)
    overlaps = overlap_series(tops, months, top)
    return {"months": months, "tops": tops, "overlaps": overlaps, "n_months": len(months),
            "n_skipped": sum(t is None for t in tops), "in_top": time_in_top(tops), "median_overlap": median_overlap(overlaps)}


def rank_of(net, nodes, month, mode):
    """{count, rank} of the given nodes in one month and mode: their count and their rank among all nodes (ties by index).

    rank is 1 for the first and 0 for a node without a child in the ranking's count, which has no rank worth stating. Unlike a
    list, it exists for every node and every month, so a model outside the top list still has its position.
    """
    heldout.refuse_aging(net)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    new, total = monthly_counts(net, int(month))
    counts = new if mode == "new" else total
    nodes = np.asarray(nodes, np.int64)
    own = counts[nodes]
    index = np.arange(len(counts))
    rank = np.array([1 + int((counts > c).sum()) + int(((counts == c) & (index < n)).sum()) for c, n in zip(own, nodes)], np.int64)
    return {"count": own, "rank": np.where(own > 0, rank, 0)}


# ---------------------------------------------------------------- young share (D-08)
def young_share_by_month(net, rep, months, days, node_mask=None):
    """Per month of `months` (consecutive month numbers) the share of counted hits whose parent is strictly younger than `days` days.

    rep is events.replay(net, ...); a hit is a dated child inside the window after its parent's pool entry, and the parent's age is
    the child's second minus the parent's entry second, so a hit at exactly `days` days is not young. node_mask (bool per node,
    default every node) keeps the hits whose parent is in it (the hits of one family). Returns a dict of arrays, one entry per
    month: share (NaN for a month without hits, never 0), young and hits (int64).
    """
    heldout.refuse_aging(net)
    node_mask = _check_node_mask(net, node_mask)
    months = np.asarray(months, np.int64)
    if days <= 0:
        raise ValueError(f"days must be positive, got {days}")
    if len(months) > 1 and (np.diff(months) != 1).any():
        raise ValueError("months must be consecutive month numbers")
    hit = np.asarray(rep["hit"], bool)
    if len(hit) != net.n_edges:
        raise ValueError("rep does not belong to this net (its edge count differs)")
    if node_mask is not None:
        hit = hit & node_mask[net.parent]
    slot = net.month[hit].astype(np.int64) - (months[0] if len(months) else 0)
    age = net.t[hit] - np.asarray(rep["entry_sec"], np.int64)[net.parent[hit]]
    inside = (slot >= 0) & (slot < len(months))
    hits = np.bincount(slot[inside], minlength=len(months)).astype(np.int64)
    young = np.bincount(slot[inside & (age < days * 86400)], minlength=len(months)).astype(np.int64)
    share = np.where(hits > 0, young / np.maximum(hits, 1), np.nan)
    return {"share": share, "young": young, "hits": hits}


# ---------------------------------------------------------------- first movers (D-09)
def _plus_months(sec, months):
    """Epoch seconds of the same day and time of day `months` calendar months later; a day the target month lacks gives that month's last day."""
    moment = np.asarray(sec, np.int64).astype("datetime64[s]")
    first = moment.astype("datetime64[M]")
    since = (moment - first.astype("datetime64[s]")).astype(np.int64)  # seconds since the first second of the month
    target = first + np.timedelta64(months, "M")
    in_target = ((target + np.timedelta64(1, "M")).astype("datetime64[D]") - target.astype("datetime64[D]")).astype(np.int64)
    return target.astype("datetime64[s]").astype(np.int64) + np.minimum(since // 86400, in_target - 1) * 86400 + since % 86400


def first_movers(net, rep, end):
    """DataFrame with one row per model that has an upload month: node, upload_month, final_children, first_year_children.

    The upload month is the month of the pool entry (rep["entry_sec"]) of a model that is dated, not delayed and entered before `end`.
    final_children counts the children dated before `end`; first_year_children those dated before the same moment 12 calendar months
    after the entry, NaN for a model that is not yet 12 months old at `end`. Delayed parents and undated models are left out and
    counted in frame.attrs["n_delayed"] (parents with a child but no usable date) and frame.attrs["n_undated"] (the other undated models).
    """
    heldout.refuse_aging(net)
    entry = np.asarray(rep["entry_sec"], np.int64)
    delayed = np.asarray(rep["delayed"], bool)
    dated = entry != load.NO_TIME
    keep = dated & ~delayed & (entry < end)
    nodes = np.flatnonzero(keep)
    final = np.bincount(net.parent[net.t < end], minlength=net.n_nodes)
    plus = np.full(net.n_nodes, -1, np.int64)
    old_enough = np.zeros(net.n_nodes, bool)
    plus[nodes] = _plus_months(entry[nodes], FIRST_YEAR_MONTHS)
    old_enough[nodes] = plus[nodes] <= end
    first_year = np.bincount(net.parent[net.t < plus[net.parent]], minlength=net.n_nodes)
    frame = pd.DataFrame({"node": nodes.astype(np.int64), "upload_month": load.month_of(entry[nodes]).astype(np.int64),
                          "final_children": final[nodes].astype(np.int64),
                          "first_year_children": np.where(old_enough[nodes], first_year[nodes], np.nan)})
    frame.attrs["n_delayed"] = int(delayed.sum())
    frame.attrs["n_undated"] = int((~dated & ~delayed).sum())
    return frame


def trajectories(net, nodes, months):
    """int64 array (nodes x months): the children each node had received by the end of each month, k_i(t), non-decreasing in t.

    A child counts in month m when it is dated before the first second of month m + 1. `nodes` must be distinct node indices.
    """
    heldout.refuse_aging(net)
    nodes = np.asarray(nodes, np.int64)
    months = np.asarray(months, np.int64)
    if len(np.unique(nodes)) != len(nodes):
        raise ValueError("nodes must be distinct")
    row = np.full(net.n_nodes, -1, np.int64)
    row[nodes] = np.arange(len(nodes))
    chosen = row[net.parent] >= 0
    when, who = net.t[chosen], row[net.parent[chosen]]  # net.t is sorted, so are the chosen seconds
    out = np.zeros((len(nodes), len(months)), np.int64)
    for j, stop in enumerate(load.month_start_sec(months + 1)):
        out[:, j] = np.bincount(who[:np.searchsorted(when, stop, side="left")], minlength=len(nodes))
    return out
