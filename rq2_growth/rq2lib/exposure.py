"""Exact node-time exposure and hits per (calendar month, degree): the sufficient statistics of the Poisson kernel model (D-01).

A node in the candidate pool holds degree j from the second of its j-th child until the second of its next child, or the
window end, and the time it spends at degree k in a calendar month of the window is its exposure there, in integer
seconds (exact: no float arithmetic on times, and float64 sums of integers stay exact below 2**53). A node enters the pool
at its entry second (load.pool_entry); a delayed parent (undated, or created after its first child) enters at that child's
second with the number of children in that second as entry degree (D-19), so it has no exposure at lower degrees.

A hit is an event with use code "used" (a child attached strictly after its parent's entry, inside the window). It is
counted in the month that contains the second before it: that second is the last one its parent was at risk at the event
degree k, so every hit sits in a cell with positive exposure. This equals the calendar month of the event except for events
at exactly 00:00:00 UTC on the first of a month, which belong to the month before. A hit exactly at the window start has no
exposure before it inside the window and raises; family_window starts the window early enough that this cannot happen.

pool_mask restricts exposure and hits to the selected parents alike: the community series (D-12) removes the official
parents from both. skip_sec (kernel_pieces only) drops the first seconds of each node's own pool time from its exposure and
its hits while its degree still counts the children of those seconds: the launch-window runs of the official series (D-11).

    months, bounds = exposure.month_bounds(start, end)
    cells, node_k = exposure.kernel_cells(net, rep, bounds, months, pool_mask)

kernel_pieces is the step below kernel_cells: it keeps every exposure piece (one parent at one degree inside one month, with its
seconds) and every counted hit with its edge position, before anything is summed over parents. The cluster bootstrap needs
exactly that: it reweights parents and uploaders, so it must know which parent each exposure second and each hit belongs to
(rq2lib.bootstrap). kernel_cells is kernel_pieces followed by aggregate_pieces and returns what it always did.
"""
import numpy as np
import pandas as pd

import load


# ---------------------------------------------------------------- months
def month_bounds(start, end):
    """(months int32[M], bounds int64[M+1]): the calendar months touching [start, end) and the second at which each begins, clipped to the window."""
    start, end = int(start), int(end)
    if start >= end:
        raise ValueError(f"window start {start} is not before the window end {end}")
    months = np.arange(int(load.month_of(start)), int(load.month_of(end - 1)) + 1, dtype=np.int32)
    bounds = np.empty(len(months) + 1, np.int64)
    bounds[0], bounds[-1] = start, end
    bounds[1:-1] = load.month_start_sec(months[1:])
    return months, bounds


# ---------------------------------------------------------------- intervals
def _degree_intervals(net, rep, in_pool):
    """Arrays (node, lo, hi, k) of the intervals [lo, hi) a pool node spends at degree k, clipped to the window, empty ones dropped."""
    start, end = rep["start"], rep["end"]
    entry = rep["entry_sec"]
    dated = (net.t != load.NO_TIME) & in_pool[net.parent]
    p, t = net.parent[dated].astype(np.int64), net.t[dated]
    o = np.lexsort((t, p))
    p, t = p[o], t[o]
    first_row = np.r_[True, (p[1:] != p[:-1]) | (t[1:] != t[:-1])] if len(p) else np.zeros(0, bool)
    at = np.flatnonzero(first_row)  # first row of every (parent, second) group
    gp, gt = p[at], t[at]
    size = np.diff(np.r_[at, len(p)])
    cum = np.cumsum(size)
    new_parent = np.r_[True, gp[1:] != gp[:-1]] if len(gp) else np.zeros(0, bool)
    last_of_parent = np.r_[gp[1:] != gp[:-1], True] if len(gp) else np.zeros(0, bool)
    base = np.maximum.accumulate(np.where(new_parent, cum - size, 0)) if len(gp) else cum
    degree = cum - base  # children of the parent with t <= the group's second
    until = np.where(last_of_parent, end, np.r_[gt[1:], end] if len(gt) else gt)
    first_t = np.full(net.n_nodes, end, np.int64)
    first_t[gp[new_parent]] = gt[new_parent]
    nodes = np.flatnonzero(in_pool)
    node = np.concatenate([nodes, gp])
    lo = np.concatenate([entry[nodes], gt])
    hi = np.concatenate([first_t[nodes], until])
    k = np.concatenate([np.zeros(len(nodes), np.int64), degree])
    lo, hi = np.maximum(lo, start), np.minimum(hi, end)
    keep = hi > lo
    return node[keep], lo[keep], hi[keep], k[keep]


def _split_at_bounds(lo, hi, bounds):
    """Split every interval at the month bounds: (interval index, month index, seconds) of every piece."""
    first = np.searchsorted(bounds, lo, side="right") - 1
    last = np.searchsorted(bounds, hi - 1, side="right") - 1
    pieces = last - first + 1
    which = np.repeat(np.arange(len(lo)), pieces)
    month = first[which] + (np.arange(len(which)) - np.repeat(np.cumsum(pieces) - pieces, pieces))
    seconds = np.minimum(hi[which], bounds[month + 1]) - np.maximum(lo[which], bounds[month])
    return which, month, seconds


# ---------------------------------------------------------------- pieces
def kernel_pieces(net, rep, bounds, months, pool_mask=None, skip_sec=None):
    """Dict of int64 arrays, one entry per exposure piece and one per counted hit, before any summing over parents.

    Per piece (a pool node at degree k inside one month): node, month (index into months), k, seconds, lo (the second the
    piece starts). Per counted hit: hit_edge (position in the net's edge order), hit_month (index into months), hit_k. Also
    months and bounds as int64 arrays. bounds and months come from month_bounds and must match the replay window; pool_mask
    (bool per node, default all) selects the parents whose exposure and hits are counted. ValueError for a window that does
    not match, a mask of the wrong length, or a hit exactly at the window start (it has no exposure before it inside the window).

    skip_sec (D-11, the launch-window runs) is None or one non-negative integer number of seconds per node: a node with skip d is at
    risk only from entry_sec + d on, so its exposure starts exactly there, and a hit counts only when t - 1 >= entry_sec + d (a
    hit at entry + d is dropped, one at entry + d + 1 is kept). Its degree path is untouched: the children of the skipped days
    still raise k, so the first kept piece has the degree the node had by then. ValueError for a wrong length, a negative value or
    a non-integer array. A skip that ends after the window removes the node from exposure and hits; None changes nothing.
    """
    bounds, months = np.asarray(bounds, np.int64), np.asarray(months, np.int64)
    start, end = rep["start"], rep["end"]
    if len(bounds) != len(months) + 1 or bounds[0] != start or bounds[-1] != end:
        raise ValueError("bounds must run from the replay window start to its end, with one more entry than months")
    pool = np.ones(net.n_nodes, bool) if pool_mask is None else np.asarray(pool_mask, bool)
    if len(pool) != net.n_nodes:
        raise ValueError(f"pool_mask has {len(pool)} entries for {net.n_nodes} nodes")
    in_pool = pool & (rep["entry_sec"] < end)

    floor = None
    if skip_sec is not None:
        skip = np.asarray(skip_sec)
        if skip.shape != (net.n_nodes,) or skip.dtype.kind not in "iu":
            raise ValueError(f"skip_sec must be an integer array with one entry per node ({net.n_nodes})")
        if (skip < 0).any():
            raise ValueError("skip_sec must not be negative")
        entry = np.asarray(rep["entry_sec"], np.int64)  # capped at the window end first, so entry + skip cannot overflow
        floor = entry + np.minimum(skip.astype(np.int64), np.where(entry < end, end - entry, 0))

    node, lo, hi, k = _degree_intervals(net, rep, in_pool)
    if floor is not None:
        lo = np.maximum(lo, floor[node])
        keep = hi > lo
        node, lo, hi, k = node[keep], lo[keep], hi[keep], k[keep]
    which, month, seconds = _split_at_bounds(lo, hi, bounds)

    hit_edge = np.flatnonzero(rep["hit"] & pool[net.parent])
    if floor is not None:
        hit_edge = hit_edge[net.t[hit_edge] - 1 >= floor[net.parent[hit_edge]]]
    hit_t = net.t[hit_edge]
    if (hit_t == start).any():
        raise ValueError("a hit at the window start has no exposure before it inside the window - start the window earlier")
    hit_month = np.searchsorted(bounds, hit_t - 1, side="right") - 1
    hit_k = rep["k"][hit_edge].astype(np.int64)
    return {"node": node[which], "month": month, "k": k[which], "seconds": seconds,
            "lo": np.maximum(lo[which], bounds[month]),
            "hit_edge": hit_edge, "hit_month": hit_month, "hit_k": hit_k, "months": months, "bounds": bounds}


# ---------------------------------------------------------------- cells
def aggregate_pieces(pieces, piece_keep=None, hit_keep=None):
    """(cells, node_k, piece_cell, hit_cell): the pieces summed into (month, k) cells.

    cells and node_k are what kernel_cells returns. piece_cell and hit_cell give the row of cells of every kept piece and every
    kept hit. piece_keep and hit_keep (bool per piece, bool per hit; default all) select the pieces and hits to count, so a
    caller can take the cells of a subset of parents from the pieces of the whole pool. The month of a piece or hit is only
    a label of the cell: the labels in pieces["months"] are never checked against bounds.
    """
    node, month, k, seconds = (pieces[name] if piece_keep is None else pieces[name][piece_keep]
                               for name in ("node", "month", "k", "seconds"))
    hit_month, hit_k = (pieces[name] if hit_keep is None else pieces[name][hit_keep] for name in ("hit_month", "hit_k"))
    kmax = max(int(k.max()) if len(k) else 0, int(hit_k.max()) if len(hit_k) else 0)
    width = kmax + 1
    expo_key = month.astype(np.int64) * width + k
    hit_key = hit_month.astype(np.int64) * width + hit_k
    keys, inverse = np.unique(np.concatenate([expo_key, hit_key]), return_inverse=True)
    exposure_s = np.rint(np.bincount(inverse[:len(expo_key)], weights=seconds, minlength=len(keys))).astype(np.int64)
    hits = np.bincount(inverse[len(expo_key):], minlength=len(keys)).astype(np.int64)
    if ((hits > 0) & (exposure_s == 0)).any():
        raise ValueError("hit in a cell without exposure - exposure and hit rules disagree")
    cells = pd.DataFrame({"month": pieces["months"][keys // width].astype(np.int64), "k": (keys % width).astype(np.int64),
                          "hits": hits, "exposure_s": exposure_s})
    pair = np.unique(node.astype(np.int64) * width + k)
    node_k = pd.DataFrame({"node": pair // width, "k": pair % width}).astype(np.int64)
    return cells, node_k, inverse[:len(expo_key)], inverse[len(expo_key):]


def kernel_cells(net, rep, bounds, months, pool_mask=None):
    """(cells, node_k): cells has month, k, hits, exposure_s (int64, sorted, no empty rows); node_k lists the (node, k) pairs with exposure.

    bounds and months come from month_bounds and must match the replay window. pool_mask (bool per node, default all) selects
    the parents whose exposure and hits are counted. kernel_pieces followed by aggregate_pieces.
    """
    cells, node_k, _, _ = aggregate_pieces(kernel_pieces(net, rep, bounds, months, pool_mask))
    return cells, node_k
