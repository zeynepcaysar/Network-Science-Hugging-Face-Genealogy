"""Tests of the sensitivity masks and context builders of plan 05-11 (KERN-08; D-15 to D-19): rq2lib.groups (swarm months, late
window, undated parents, dedupe, merges) and rq2lib.exposure (half-month and quarter periods, start-of-month degrees).

Every mask is a boolean over the months, the nodes or the counted hits of one context, so a run can be switched on in
bootstrap.row_data without touching the degree k: the dedupe and merges runs remove hits only (D-17, D-19), the month masks remove
a month from hits and exposure alike, the undated mask removes parents from both. The dedupe order is the documented event key
(t, child id, parent id) of P2 D-03; the tests check that the net of load.load_net follows it and that dedupe_hit_mask sorts each
group explicitly, also on a hand net whose ids are not in index order. The start-of-month pieces are compared with a unit-second
brute force on hand nets that never calls the code under test.

Run from the repo root after activating the venv:  python -m pytest tests/test_sensitivity_masks.py
"""
import calendar
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture
from test_exposure import BIG_BOUNDS, BIG_MONTHS, BIG_PAIRS, BIG_SECS, NO_TIME, big_net

VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")


def utc(year, month, day, hour=0, minute=0, second=0):
    return calendar.timegm((year, month, day, hour, minute, second))


# ---------------------------------------------------------------- fixtures and helpers
@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    """The generated four-family dataset with load.DATA pointing at it for the whole module."""
    import load
    base = tmp_path_factory.mktemp("sensitivity_masks")
    data, expected = kernel_fixture.build(base)
    patch = pytest.MonkeyPatch()
    patch.setattr(load, "DATA", data)
    patch.delenv("HFG_CACHE", raising=False)
    nets = {v: load.load_net(v, families=FAMILIES) for v in VERSIONS}
    yield SimpleNamespace(data=data, expected=expected, nets=nets, base=base)
    patch.undo()


def context_of(net, version="full", node_sec=None, kind="month"):
    """(ctx, rep, start, end): the bootstrap context of a net on its own family window, v1 dates unless node_sec is given."""
    from rq2lib import bootstrap, events, exposure
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=node_sec)
    return bootstrap.net_context(net, rep, bounds, months, version, "pooled4"), rep, start, end


def hand_net(parent_sec, children, rel=None):
    """Net with ids n00, n01, ... (string order = index order), an author per node and edges (parent, child index) in children.

    parent_sec: node_sec per node; children: list of (parent index, child index); the author of node i is f"u{i}" unless the
    caller overwrites net.nodes["author"].
    """
    import load
    n = len(parent_sec)
    ids = np.array([f"n{i:02d}" for i in range(n)], dtype=object)
    nodes = pd.DataFrame({"id": ids, "author": [f"u{i}" for i in range(n)]})
    codes = None if rel is None else np.array([load.REL_CODES.index(r) for r in rel], np.int8)
    return load.Net(ids, np.array(parent_sec, np.int64), [p for p, _ in children], [c for _, c in children], codes, nodes)


def named_net(ids, node_sec, children, authors):
    """Net with the given ids (any order), node seconds, edges (parent index, child index) and one author per node."""
    import load
    nodes = pd.DataFrame({"id": np.array(ids, dtype=object), "author": list(authors)})
    return load.Net(np.array(ids, dtype=object), np.array(node_sec, np.int64), [p for p, _ in children], [c for _, c in children],
                    None, nodes)


# ---------------------------------------------------------------- the documented event order
def test_net_order_is_event_key(fx):
    """P2 D-03: edges are ordered by (t, child id, parent id); load_net assigns node indices in sorted id order, so the key on the
    indices is the key on the ids; the counted-hit edge positions of a context are therefore increasing."""
    for version in VERSIONS:
        net = fx.nets[version]
        ids = net.ids.tolist()
        assert all(a < b for a, b in zip(ids, ids[1:])), version  # strictly increasing: index order is id order
        assert (np.lexsort((net.parent, net.child, net.t)) == np.arange(net.n_edges)).all(), version
        ctx, _, _, _ = context_of(net, version)
        assert len(ctx["hit_edge"]) > 0
        assert (np.diff(ctx["hit_edge"]) > 0).all(), version


def test_dedupe_keeps_first_in_event_order():
    """D-17: of every (uploader, parent, UTC day) group of counted hits the one first in (t, child id) is kept; k is unchanged."""
    from rq2lib import bootstrap, groups
    start, end = utc(2024, 1, 1), utc(2024, 6, 1)
    # parent n00 (author u0); children by uploader uA on 2024-03-05 at 09:00, 11:30, 17:45, on 03-06 at 08:00, and uB on 03-05 at 10:00
    when = {1: utc(2024, 3, 5, 9), 2: utc(2024, 3, 5, 11, 30), 3: utc(2024, 3, 5, 17, 45), 4: utc(2024, 3, 6, 8),
            5: utc(2024, 3, 5, 10)}
    net = hand_net([start] + [when[i] for i in range(1, 6)], [(0, i) for i in range(1, 6)])
    net.nodes["author"] = ["u0", "uA", "uA", "uA", "uA", "uB"]
    ctx, rep, _, _ = context_of(net)
    assert len(ctx["hit_edge"]) == 5
    mask = groups.dedupe_hit_mask(ctx, net)
    assert mask.dtype == bool and len(mask) == 5
    kept_children = net.ids[net.child[ctx["hit_edge"]][mask]].tolist()
    assert kept_children == ["n01", "n05", "n04"]  # uA's 09:00 child, uB's own child (other uploader), uA's next-day child
    assert ctx["hit_k"][mask].tolist() == [0, 1, 4]  # k counts all children (D-17): the 10:00 child saw one earlier child, 03-06 saw four
    rd_all = bootstrap.row_data(ctx, truncate=False)
    rd = bootstrap.row_data(ctx, truncate=False, hit_mask=mask)
    assert int(rd["cells"]["hits"].sum()) == 3 and int(rd_all["cells"]["hits"].sum()) == 5
    assert sorted(rd["cells"].loc[rd["cells"]["hits"] > 0, "k"].tolist()) == [0, 1, 4]
    assert int(rd["cells"]["exposure_s"].sum()) == int(rd_all["cells"]["exposure_s"].sum())  # exposure is unchanged


def test_dedupe_tie_in_one_second_keeps_smaller_child_id():
    """Two same-uploader children of one parent in the same second: the smaller child id is first in the key and is kept."""
    from rq2lib import groups
    start, end = utc(2024, 1, 1), utc(2024, 6, 1)
    same = utc(2024, 4, 2, 10)
    net = hand_net([start, same, same, utc(2024, 4, 2, 12)], [(0, 1), (0, 2), (0, 3)])
    net.nodes["author"] = ["u0", "uA", "uA", "uA"]
    ctx, _, _, _ = context_of(net)
    mask = groups.dedupe_hit_mask(ctx, net)
    kept = net.ids[net.child[ctx["hit_edge"]][mask]].tolist()
    assert kept == ["n01"]


def test_dedupe_follows_ids_not_array_order():
    """A net whose ids are not in index order: the kept hit is the smallest (t, child id), never just the first array position."""
    from rq2lib import groups
    start = utc(2024, 1, 1)
    same = utc(2024, 4, 2, 10)
    # index 1 holds the larger id "z-child", index 2 the smaller id "a-child": the net orders the same-second edges by index
    net = named_net(["m-parent", "z-child", "a-child", "b-child"], [start, same, same, utc(2024, 4, 2, 9)],
                    [(0, 1), (0, 2), (0, 3)], ["p", "uA", "uA", "uA"])
    ctx, _, _, _ = context_of(net)
    children = net.ids[net.child[ctx["hit_edge"]]].tolist()
    assert children[0] == "b-child"  # the 09:00 child is first by time
    mask = groups.dedupe_hit_mask(ctx, net)
    assert net.ids[net.child[ctx["hit_edge"]][mask]].tolist() == ["b-child"]
    # without the 09:00 child the tie decides: a-child (index 2) is kept although z-child comes first in the array
    net2 = named_net(["m-parent", "z-child", "a-child"], [start, same, same], [(0, 1), (0, 2)], ["p", "uA", "uA"])
    ctx2, _, _, _ = context_of(net2)
    assert net2.ids[net2.child[ctx2["hit_edge"]]].tolist() == ["z-child", "a-child"]  # array order is by index
    mask2 = groups.dedupe_hit_mask(ctx2, net2)
    assert net2.ids[net2.child[ctx2["hit_edge"]][mask2]].tolist() == ["a-child"]


def test_dedupe_on_the_fixture_matches_the_builder(fx):
    """The number of removed hits on the fixture's full net equals the builder's own count of same-day duplicates among counted hits."""
    from rq2lib import groups
    net = fx.nets["full"]
    ctx, rep, _, _ = context_of(net, "full")
    mask = groups.dedupe_hit_mask(ctx, net)
    removed = int((~mask).sum())
    keys = set()
    n_keys = 0
    for edge, uploader, parent, day in zip(ctx["hit_edge"], ctx["hit_uploader"], ctx["hit_parent"], ctx["hit_day"]):
        key = (int(uploader), int(parent), int(day))
        n_keys += key not in keys
        keys.add(key)
    assert removed == len(ctx["hit_edge"]) - n_keys > 0  # one hit per group stays; the fixture has same-day groups
    assert fx.expected["same_day_duplicate_edges"] > 0
    # every group keeps exactly one hit
    kept = mask.sum()
    assert int(kept) == n_keys


# ---------------------------------------------------------------- merges, swarm months, late window
def test_merge_hit_mask():
    """D-19: merge-edge hits are False and the rest True; k stays, and exposure with the mask equals exposure without it."""
    from rq2lib import bootstrap, groups
    start = utc(2024, 1, 1)
    secs = [start, start, utc(2024, 3, 10), utc(2024, 3, 12), utc(2024, 4, 3)]
    # n00 and n01 are parents; n02 a finetune child of n00, n03 a merge child of n00 and n01, n04 a finetune child of n00
    net = hand_net(secs, [(0, 2), (0, 3), (1, 3), (0, 4)], rel=["finetune", "merge", "merge", "finetune"])
    ctx, _, _, _ = context_of(net)
    mask = groups.merge_hit_mask(ctx)
    assert mask.dtype == bool and len(mask) == len(ctx["hit_edge"]) == 4
    import load
    merge = load.REL_CODES.index("merge")
    assert (mask == (ctx["hit_rel"] != merge)).all() and int((~mask).sum()) == 2
    rd_all = bootstrap.row_data(ctx, truncate=False)
    rd = bootstrap.row_data(ctx, truncate=False, hit_mask=mask)
    assert int(rd_all["cells"]["hits"].sum()) == 4 and int(rd["cells"]["hits"].sum()) == 2
    cols = ["month", "k", "exposure_s"]
    assert rd["cells"][cols].equals(rd_all["cells"][cols])  # the exposure of every cell is unchanged


def test_swarm_and_window_masks():
    """KERN-08, D-16: the swarm mask drops exactly 2024-08, 2024-09 and 2024-10; the window mask keeps months from 2024-01 on; a month
    mask removes the month from hits and exposure alike."""
    import load
    from rq2lib import bootstrap, groups
    assert groups.SWARM_MONTHS == ("2024-08", "2024-09", "2024-10") and groups.WINDOW_START_LATE == "2024-01"
    first = int(load.month_of(utc(2023, 9, 1)))
    months = np.arange(first, first + 26, dtype=np.int32)  # 2023-09 to 2025-10
    labels = [str(np.datetime64(int(m), "M")) for m in months]
    swarm = groups.swarm_month_mask(months)
    assert swarm.dtype == bool and len(swarm) == len(months)
    assert [labels[i] for i in np.flatnonzero(~swarm)] == ["2024-08", "2024-09", "2024-10"]
    window = groups.window_start_mask(months)
    assert [labels[i] for i in np.flatnonzero(window)][0] == "2024-01" and window.sum() == int((months >= int(load.month_of(utc(2024, 1, 1)))).sum())
    assert not window[labels.index("2023-12")] and window[labels.index("2024-01")]
    assert groups.window_start_mask(months, "2025-01").sum() == 10  # 2025-01 to 2025-10
    # row_data: children in 2024-07, 2024-09 and 2024-12 of one parent; the swarm mask removes the 2024-09 hit and its month's exposure
    start = utc(2024, 1, 1)
    net = hand_net([start, utc(2024, 7, 10), utc(2024, 9, 10), utc(2024, 12, 10)], [(0, 1), (0, 2), (0, 3)])
    ctx, _, _, end = context_of(net)
    keep = groups.swarm_month_mask(ctx["months"])
    rd_all = bootstrap.row_data(ctx, truncate=False)
    rd = bootstrap.row_data(ctx, truncate=False, month_mask=keep)
    removed = set(int(m) for m in ctx["months"][~keep])
    assert removed == {int(load.month_of(utc(2024, m, 1))) for m in (8, 9, 10)}
    assert int(rd_all["cells"]["hits"].sum()) == 3 and int(rd["cells"]["hits"].sum()) == 2
    assert not set(rd["cells"]["month"].tolist()) & removed
    gone = rd_all["cells"][rd_all["cells"]["month"].isin(removed)]["exposure_s"].sum()
    assert int(rd_all["cells"]["exposure_s"].sum()) - int(rd["cells"]["exposure_s"].sum()) == int(gone) > 0
    late = bootstrap.row_data(ctx, truncate=False, month_mask=groups.window_start_mask(ctx["months"], "2024-09"))
    assert int(late["cells"]["month"].min()) == int(load.month_of(utc(2024, 9, 1)))
    assert int(late["cells"]["hits"].sum()) == 2  # the 2024-09 and the 2024-12 hit; the 2024-07 hit is in an earlier month


# ---------------------------------------------------------------- undated parents
def write_supplement(path, rows):
    """A date supplement CSV (id, created_at, date_is_placeholder) with its provenance sidecar (csv_md5)."""
    frame = pd.DataFrame(rows, columns=["id", "created_at", "date_is_placeholder"])
    frame.to_csv(path, index=False, lineterminator="\n")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    path.with_name(path.stem + ".provenance.json").write_text(json.dumps({"csv_md5": md5}), encoding="utf-8")
    return path


def test_undated_node_mask(fx, tmp_path):
    """KERN-08: a node with no second after the supplement is False; one dated only by the supplement is True; a whole-network root
    that whole_node_sec resets to NO_TIME is still True when the supplemented seconds are passed (the reset is a pool rule)."""
    import load
    from rq2lib import groups
    assert groups.undated_node_mask(np.array([5, NO_TIME, 7], np.int64)).tolist() == [True, False, True]
    net = load.load_net("full")  # the whole net: the fixture's undated parent and undated parentless non-family root
    undated_parent, orphan = fx.expected["undated_parent"], fx.expected["nonfamily_undated_root"]
    i_parent, i_orphan = net.index_of([undated_parent, orphan])
    assert net.node_sec[i_parent] == load.NO_TIME and net.node_sec[i_orphan] == load.NO_TIME
    supplement = write_supplement(tmp_path / "supp.csv", [(orphan, "2023-05-01T00:00:00+00:00", "False")])
    supplied = load.supplement_sec(net, path=supplement)
    mask = groups.undated_node_mask(supplied)
    assert mask.dtype == bool and len(mask) == net.n_nodes
    assert mask[i_orphan] and not mask[i_parent]  # dated by the supplement only / still undated
    assert not groups.undated_node_mask(net.node_sec)[i_orphan]
    reset, n_reset = groups.whole_node_sec(net, supplied)
    assert reset[i_orphan] == load.NO_TIME and n_reset >= 1  # the D-03 reset undates the root for the pool ...
    assert groups.undated_node_mask(supplied)[i_orphan]      # ... but the mask on the supplemented seconds still counts it as dated
    assert int((~mask).sum()) == int((supplied == load.NO_TIME).sum())


# ---------------------------------------------------------------- periods
def test_period_bounds():
    """D-18, research Open Question 3: half_month splits every month at 00:00 UTC on day 16 (label month x 2 + half); quarters are
    calendar quarters (label year x 4 + quarter, quarter 0 to 3); month equals month_bounds."""
    import load
    from rq2lib import exposure
    start, end = utc(2024, 3, 1), utc(2024, 6, 1)
    labels, bounds = exposure.period_bounds(start, end, "half_month")
    m3 = int(load.month_of(start))
    assert bounds.tolist() == [utc(2024, 3, 1), utc(2024, 3, 16), utc(2024, 4, 1), utc(2024, 4, 16), utc(2024, 5, 1),
                               utc(2024, 5, 16), utc(2024, 6, 1)]
    assert labels.tolist() == [m3 * 2, m3 * 2 + 1, (m3 + 1) * 2, (m3 + 1) * 2 + 1, (m3 + 2) * 2, (m3 + 2) * 2 + 1]
    assert labels.dtype == np.int64 and bounds.dtype == np.int64
    # a window that starts inside a month and ends inside one is clipped; a start after day 16 drops the first half
    labels, bounds = exposure.period_bounds(utc(2024, 3, 20), utc(2024, 4, 10), "half_month")
    assert bounds.tolist() == [utc(2024, 3, 20), utc(2024, 4, 1), utc(2024, 4, 10)] and labels.tolist() == [m3 * 2 + 1, (m3 + 1) * 2]
    labels, bounds = exposure.period_bounds(utc(2024, 2, 1), utc(2025, 1, 1), "quarter")
    assert bounds.tolist() == [utc(2024, 2, 1), utc(2024, 4, 1), utc(2024, 7, 1), utc(2024, 10, 1), utc(2025, 1, 1)]
    assert labels.tolist() == [2024 * 4 + q for q in range(4)]
    months, month_bounds = exposure.month_bounds(utc(2024, 3, 10), utc(2024, 6, 1))
    labels, bounds = exposure.period_bounds(utc(2024, 3, 10), utc(2024, 6, 1), "month")
    assert labels.tolist() == months.tolist() and bounds.tolist() == month_bounds.tolist()
    with pytest.raises(ValueError):
        exposure.period_bounds(start, end, "fortnight")
    with pytest.raises(ValueError):
        exposure.period_bounds(end, start, "quarter")


def test_period_pieces_keep_exposure_and_hits(fx):
    """kernel_pieces on half-month and quarter bounds has the same total exposure and the same hits as on month bounds, per node."""
    from rq2lib import events, exposure
    net = fx.nets["full"]
    start, end = events.family_window(net)
    rep = events.replay(net, start, end)
    months, bounds = exposure.month_bounds(start, end)
    base = exposure.kernel_pieces(net, rep, bounds, months)

    def per_node(pieces):
        seconds = np.bincount(pieces["node"], weights=pieces["seconds"], minlength=net.n_nodes)
        hits = np.bincount(net.parent[pieces["hit_edge"]], minlength=net.n_nodes)
        return seconds, hits

    want_seconds, want_hits = per_node(base)
    for kind in ("half_month", "quarter"):
        labels, period = exposure.period_bounds(start, end, kind)
        assert period[0] == start and period[-1] == end and len(period) == len(labels) + 1
        pieces = exposure.kernel_pieces(net, rep, period, labels)
        seconds, hits = per_node(pieces)
        assert (seconds == want_seconds).all() and (hits == want_hits).all(), kind
        cells, _ = exposure.kernel_cells(net, rep, period, labels)
        assert int(cells["hits"].sum()) == int(base["hit_edge"].size)


# ---------------------------------------------------------------- start-of-month degrees
def brute_start_of_month(secs, pairs, rep, bounds, pool=None):
    """Unit-second oracle of start_of_month_pieces: ({(node, month): (k, seconds)}, [(edge, hit_month, k)]); never calls the code under test."""
    n = len(secs)
    pool = [True] * n if pool is None else list(pool)
    entry = [int(rep["entry_sec"][p]) for p in range(n)]
    kids = {p: [secs[c] for q, c in pairs if q == p] for p in range(n)}
    end = int(bounds[-1])
    pieces = {}
    for m in range(len(bounds) - 1):
        for p in range(n):
            if not pool[p] or entry[p] >= end:
                continue
            seconds = sum(1 for u in range(int(bounds[m]), int(bounds[m + 1])) if entry[p] <= u)
            if seconds:
                pieces[(p, m)] = (sum(1 for t in kids[p] if t < bounds[m]), seconds)
    return pieces


def hit_months(net, rep, bounds, pool):
    """[(edge position, month index of the second before the event, parent)] of the counted hits of the pool, by brute force."""
    out = []
    for e in range(net.n_edges):
        p, t = int(net.parent[e]), int(net.t[e])
        if rep["hit"][e] and pool[p]:
            out.append((e, max(i for i in range(len(bounds) - 1) if bounds[i] <= t - 1), p))
    return out


@pytest.mark.parametrize("masked", [False, True])
def test_start_of_month_pieces_brute_force(masked):
    """D-16: one piece per (pool node, month); k = children strictly before the month start; seconds = pool time in the month; a hit
    takes its parent's start-of-month degree and sits in a cell with exposure; total exposure equals kernel_pieces'."""
    from rq2lib import events, exposure
    secs = [BIG_SECS[i] for i in range(len(BIG_SECS))]
    net = big_net()
    start, end = 2, 18
    rep = events.replay(net, start, end)
    bounds, months = np.array(BIG_BOUNDS, np.int64), np.array(BIG_MONTHS, np.int32)
    pool = np.ones(net.n_nodes, bool)
    if masked:
        pool[0] = False
    pieces = exposure.start_of_month_pieces(net, rep, bounds, months, pool if masked else None)
    for name in ("node", "month", "k", "seconds", "lo", "hit_edge", "hit_month", "hit_k", "months", "bounds"):
        assert name in pieces, name
    want = brute_start_of_month(secs, BIG_PAIRS, rep, bounds, pool)
    got = {(int(p), int(m)): (int(k), int(s)) for p, m, k, s in zip(pieces["node"], pieces["month"], pieces["k"], pieces["seconds"])}
    assert len(got) == len(pieces["node"])  # one piece per (node, month)
    assert got == want
    for node, month, lo in zip(pieces["node"], pieces["month"], pieces["lo"]):
        assert int(lo) == max(int(rep["entry_sec"][node]), int(bounds[month]))
    # hits: the same counted hits as kernel_pieces, in the month of the second before, with the parent's start-of-month degree
    base = exposure.kernel_pieces(net, rep, bounds, months, pool if masked else None)
    assert pieces["hit_edge"].tolist() == base["hit_edge"].tolist() == [e for e, _, _ in hit_months(net, rep, bounds, pool)]
    assert pieces["hit_month"].tolist() == base["hit_month"].tolist()
    for edge, month, k in zip(pieces["hit_edge"], pieces["hit_month"], pieces["hit_k"]):
        parent = int(net.parent[edge])
        assert (parent, int(month)) in got and int(k) == got[(parent, int(month))][0]  # a cell with exposure, parent's degree
    assert int(pieces["seconds"].sum()) == int(base["seconds"].sum())  # the same node time as the event-time pieces
    cells, node_k, _, _ = exposure.aggregate_pieces(pieces)  # no hit in a cell without exposure
    assert int(cells["hits"].sum()) == len(pieces["hit_edge"])
    assert int(cells["exposure_s"].sum()) == int(base["seconds"].sum())
    assert pieces["months"].tolist() == months.tolist() and pieces["bounds"].tolist() == bounds.tolist()


def test_start_of_month_pieces_refuse_a_hit_at_the_window_start():
    """As kernel_pieces: a hit exactly at the window start has no exposure before it inside the window."""
    from rq2lib import events, exposure
    net = big_net()
    rep = events.replay(net, 3, 18)  # the edges of n00 at t = 3 are hits at the window start
    with pytest.raises(ValueError, match="window start"):
        exposure.start_of_month_pieces(net, rep, np.array([3, 7, 13, 18], np.int64), np.array(BIG_MONTHS, np.int32))
    with pytest.raises(ValueError):
        exposure.start_of_month_pieces(net, rep, np.array([3, 7, 18], np.int64), np.array(BIG_MONTHS, np.int32))


def test_start_of_month_differs_from_event_time_on_a_calendar_net():
    """The point of the figure (Pitfall 2): a parent with several children in one month has the same start-of-month k for all of
    them, while the event-time k rises with every child."""
    from rq2lib import events, exposure
    start = utc(2024, 1, 1)
    net = hand_net([start, utc(2024, 3, 2), utc(2024, 3, 3), utc(2024, 3, 4), utc(2024, 4, 2)], [(0, 1), (0, 2), (0, 3), (0, 4)])
    end = utc(2024, 6, 1)
    rep = events.replay(net, start, end)
    months, bounds = exposure.month_bounds(start, end)
    event_time = exposure.kernel_pieces(net, rep, bounds, months)
    start_of_month = exposure.start_of_month_pieces(net, rep, bounds, months)
    assert event_time["hit_k"].tolist() == [0, 1, 2, 3]
    assert start_of_month["hit_k"].tolist() == [0, 0, 0, 3]  # the three March children all saw 0 at the start of March
