"""Tests of exact node-time exposure and hits per (month, degree) in rq2lib.exposure, and of the degree classes in
rq2lib.bins (KERN-09 core statistics, D-01, D-12, D-14, D-19).

A pool node holds degree j from its j-th child's second until the next child's second or the window end; exposure is the
number of integer seconds a node spends at degree k inside one calendar month of the window. A hit is counted in the
month holding the second before it (the last second its parent was at risk at degree k), so every hit sits in a cell
with positive exposure. Delayed parents (undated, or created after their first child) enter at their first child's
second with the number of children in that second as entry degree (D-19).

The oracle below is a unit-second brute force in plain Python: it walks every second of the window and never calls the
functions under test. Hand-built nets (load.Net from raw arrays, no CSVs) and a hypothesis property test with ties,
merge children and delayed parents are checked against it.

Run from the repo root after activating the venv:  python -m pytest tests/test_exposure.py
"""
import calendar

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

NO_TIME = np.iinfo(np.int64).max  # independent copy of load.NO_TIME


def make_net(secs, pairs):
    """Net from raw arrays; ids n00, n01, ... so string order equals index order."""
    import load
    ids = np.array([f"n{i:02d}" for i in range(len(secs))], dtype=object)
    return load.Net(ids, np.array(secs, dtype=np.int64), [p for p, _ in pairs], [c for _, c in pairs])


def brute(secs, pairs, start, end, bounds, months, mask=None, skip=None):
    """Unit-second oracle: ({(month, k): [hits, exposure_s]}, {(node, k)}) from the definitions, never from the code under test.

    skip (seconds per node, default none): a node is at risk from entry + skip and its hits need t - 1 >= entry + skip (D-11).
    """
    n = len(secs)
    mask = [True] * n if mask is None else list(mask)
    skip = [0] * n if skip is None else list(skip)
    kids = {p: [secs[c] for q, c in pairs if q == p] for p in range(n)}
    first = {p: min(kids[p], default=NO_TIME) for p in range(n)}
    entry = {p: first[p] if (first[p] != NO_TIME and secs[p] > first[p]) else secs[p] for p in range(n)}

    def month_index(u):
        return max(i for i in range(len(months)) if bounds[i] <= u)

    cells, node_k = {}, set()
    for u in range(start, end):
        mi = month_index(u)
        for p in range(n):
            if mask[p] and entry[p] + skip[p] <= u:
                k = sum(1 for t in kids[p] if t <= u)
                cells.setdefault((months[mi], k), [0, 0])[1] += 1
                node_k.add((p, k))
    for p, c in pairs:
        t = secs[c]
        if mask[p] and t != NO_TIME and start <= t < end and t > entry[p] + skip[p]:
            k = sum(1 for s in kids[p] if s < t)
            cells.setdefault((months[month_index(t - 1)], k), [0, 0])[0] += 1
    return cells, node_k


def cell_dict(cells):
    """{(month, k): [hits, exposure_s]} of a kernel_cells DataFrame."""
    return {(int(m), int(k)): [int(h), int(e)] for m, k, h, e in zip(cells["month"], cells["k"], cells["hits"], cells["exposure_s"])}


def run(net, start, end, bounds, months, mask=None):
    """(cells, node_k) of kernel_cells for a net and a window."""
    from rq2lib import events, exposure
    rep = events.replay(net, start, end)
    return exposure.kernel_cells(net, rep, np.array(bounds, np.int64), np.array(months, np.int32), mask)


# n00 official-like parent before the window, n01 undated parent with a three-child entry second, n02 contradicted parent,
# n03 dated parent with a same-second child, n20/n21 a pool node that enters after the window end.
BIG_SECS = {0: 1, 1: NO_TIME, 2: 10, 3: 4, 4: 3, 5: 3, 6: 8, 7: 12, 8: 19, 9: 5, 10: 5, 11: 5, 12: 9, 13: 15,
            14: 6, 15: 11, 16: 14, 17: 4, 18: 8, 19: 1, 20: 30, 21: 31}
BIG_PAIRS = [(0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 19), (1, 9), (1, 10), (1, 11), (1, 12), (1, 13),
             (2, 14), (2, 15), (2, 16), (0, 16), (3, 17), (3, 18), (20, 21)]
BIG_BOUNDS, BIG_MONTHS = [2, 7, 13, 18], [500, 501, 502]


def big_net():
    return make_net([BIG_SECS[i] for i in range(len(BIG_SECS))], BIG_PAIRS)


# ---------------------------------------------------------------- month bounds
def test_month_bounds():
    import load
    from rq2lib import exposure
    start, end = calendar.timegm((2024, 3, 10, 5, 0, 0)), calendar.timegm((2024, 6, 1, 0, 0, 0))
    months, bounds = exposure.month_bounds(start, end)
    march = int(load.month_of(start))
    assert months.tolist() == [march, march + 1, march + 2] and months.dtype == np.int32
    assert bounds.tolist() == [start, calendar.timegm((2024, 4, 1, 0, 0, 0)), calendar.timegm((2024, 5, 1, 0, 0, 0)), end]
    assert bounds.dtype == np.int64
    with pytest.raises(ValueError):
        exposure.month_bounds(start, start)
    with pytest.raises(ValueError):
        exposure.month_bounds(end, start)


def test_month_bounds_inside_one_month():
    from rq2lib import exposure
    start, end = calendar.timegm((2024, 3, 10, 0, 0, 0)), calendar.timegm((2024, 3, 20, 0, 0, 0))
    months, bounds = exposure.month_bounds(start, end)
    assert len(months) == 1 and bounds.tolist() == [start, end]


# ---------------------------------------------------------------- exposure and hits against the oracle
def test_exposure_matches_unit_second_brute_force():
    net = big_net()
    cells, node_k = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    want_cells, want_nk = brute([BIG_SECS[i] for i in range(len(BIG_SECS))], BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    assert cell_dict(cells) == want_cells
    assert sum(h for h, _ in want_cells.values()) > 0 and any(k >= 3 for _, k in want_cells)  # the case has real hits and tie degrees


def test_pool_mask_community():
    from rq2lib import events
    net = big_net()
    secs = [BIG_SECS[i] for i in range(len(BIG_SECS))]
    mask = np.ones(net.n_nodes, bool)
    mask[0] = False  # the "official" parent
    cells, node_k = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, mask)
    want_cells, want_nk = brute(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS, mask)
    assert cell_dict(cells) == want_cells
    rep = events.replay(net, 2, 18)
    assert int(cells["hits"].sum()) == int((rep["hit"] & mask[net.parent]).sum())  # hits equal the used events of masked-in parents (D-12)
    full, _ = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    assert int(full["hits"].sum()) > int(cells["hits"].sum())
    assert int(full["exposure_s"].sum()) - int(cells["exposure_s"].sum()) == 16  # n00 is in the pool for the whole window [2, 18)


def test_node_k_pairs():
    net = big_net()
    secs = [BIG_SECS[i] for i in range(len(BIG_SECS))]
    _, node_k = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    _, want = brute(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    assert list(node_k.columns) == ["node", "k"]
    assert [tuple(r) for r in node_k.itertuples(index=False)] == sorted(want)
    assert node_k["node"].dtype == np.int64 and node_k["k"].dtype == np.int64


def test_hit_at_boundary_goes_to_previous_month():
    net = make_net([0, 7], [(0, 1)])
    cells, _ = run(net, 2, 13, [2, 7, 13], [10, 11])
    got = cell_dict(cells)
    assert got[(10, 0)] == [1, 5]  # the hit at second 7 sits in month 10: second 6 is the last one the parent was at risk at k = 0
    assert got[(11, 1)] == [0, 6] and got[(11, 0)] == [0, 6]


def test_hit_at_window_start_raises():
    net = make_net([0, 2], [(0, 1)])
    with pytest.raises(ValueError, match="window start"):
        run(net, 2, 10, [2, 10], [7])


def test_hit_in_zero_exposure_cell_raises():
    from rq2lib import events, exposure
    net = make_net([0, 4, 6], [(0, 1), (0, 2)])  # the hit at second 6 has k = 1, a degree only the parent can hold
    rep = events.replay(net, 2, 10)
    rep["entry_sec"] = np.array([10, 4, 6], np.int64)  # the parent is moved out of the pool although its hits stay
    with pytest.raises(ValueError, match="without exposure"):
        exposure.kernel_cells(net, rep, np.array([2, 10], np.int64), np.array([7], np.int32))


def test_bounds_must_match_the_replay_window():
    from rq2lib import events, exposure
    net = make_net([0, 5], [(0, 1)])
    rep = events.replay(net, 2, 10)
    with pytest.raises(ValueError):
        exposure.kernel_cells(net, rep, np.array([3, 10], np.int64), np.array([7], np.int32))
    with pytest.raises(ValueError):
        exposure.kernel_cells(net, rep, np.array([2, 11], np.int64), np.array([7], np.int32))


def test_delayed_parent_zero_degree_zero_exposure():
    # undated parent with three children in its first second (5) and one at 9: it enters at k = 3 (D-19)
    net = make_net([NO_TIME, 5, 5, 5, 9], [(0, 1), (0, 2), (0, 3), (0, 4)])
    mask = np.array([True, False, False, False, False])
    cells, node_k = run(net, 2, 12, [2, 12], [7], mask)
    assert cell_dict(cells) == {(7, 3): [1, 4], (7, 4): [0, 3]}
    assert [tuple(r) for r in node_k.itertuples(index=False)] == [(0, 3), (0, 4)]


def test_contradicted_parent_enters_at_first_child():
    net = make_net([20, 5, 8], [(0, 1), (0, 2)])  # parent created at 20 after its children at 5 and 8
    mask = np.array([True, False, False])
    cells, _ = run(net, 2, 30, [2, 30], [7], mask)
    assert cell_dict(cells) == {(7, 1): [1, 3], (7, 2): [0, 22]}  # entry 5 with one child, a hit at 8 (k = 1)


def test_cells_dtypes_and_order():
    net = big_net()
    cells, _ = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    assert tuple(cells.columns) == ("month", "k", "hits", "exposure_s")
    assert all(cells[c].dtype == np.int64 for c in cells.columns)
    keys = list(zip(cells["month"], cells["k"]))
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert not ((cells["hits"] == 0) & (cells["exposure_s"] == 0)).any()
    assert (cells["exposure_s"] > 0).all()


def test_net_without_edges():
    cells, node_k = run(make_net([2, 5], []), 2, 10, [2, 10], [7])
    assert cell_dict(cells) == {(7, 0): [0, 8 + 5]}
    assert len(node_k) == 2


def test_pool_node_before_window_start_is_clipped():
    # n00 enters at 0 and has one child at 1, both before the window [4, 10): it is at degree 1 for the whole window
    cells, node_k = run(make_net([0, 1, 20], [(0, 1)]), 4, 10, [4, 10], [7])
    assert cell_dict(cells)[(7, 1)] == [0, 6]


@st.composite
def exposure_cases(draw):
    """(node seconds, pairs, window start, end, interior cuts, pool mask) with ties, merges and delayed parents."""
    n = draw(st.integers(1, 8))
    secs = draw(st.lists(st.sampled_from(list(range(0, 11)) + [NO_TIME]), min_size=n, max_size=n))
    candidates = [(p, c) for p in range(n) for c in range(n) if p != c]
    pairs = draw(st.lists(st.sampled_from(candidates), unique=True, max_size=20)) if candidates else []
    start = draw(st.integers(1, 5))
    end = draw(st.integers(start + 1, 9))
    cuts = sorted({c for c in draw(st.lists(st.integers(0, 12), max_size=4)) if start < c < end})
    mask = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    return secs, pairs, start, end, cuts, mask


def hit_at_window_start(secs, pairs, start, mask):
    """True when some hit of a masked-in parent sits exactly at the window start (computed from the definitions)."""
    for p, c in pairs:
        first = min((secs[d] for q, d in pairs if q == p), default=NO_TIME)
        entry = first if (first != NO_TIME and secs[p] > first) else secs[p]
        if mask[p] and secs[c] != NO_TIME and secs[c] == start and secs[c] > entry:
            return True
    return False


def property_run(case):
    """(got cells dict, want cells dict) for a generated case, or None when a hit sits at the window start (then kernel_cells must raise)."""
    secs, pairs, start, end, cuts, mask = case
    net = make_net(secs, pairs)
    bounds = [start] + cuts + [end]
    months = list(range(300, 300 + len(bounds) - 1))
    try:
        cells, _ = run(net, start, end, bounds, months, np.array(mask))
    except ValueError:
        assert hit_at_window_start(secs, pairs, start, mask)
        return None
    assert not hit_at_window_start(secs, pairs, start, mask)
    want, _ = brute(secs, pairs, start, end, bounds, months, mask)
    return cell_dict(cells), want


@settings(deadline=None, derandomize=True, max_examples=200)
@given(exposure_cases())
def test_property_exposure(case):
    out = property_run(case)
    if out is not None:
        assert out[0] == out[1]


@settings(deadline=None, derandomize=True, max_examples=200)
@given(exposure_cases())
def test_every_hit_has_exposure(case):
    out = property_run(case)
    if out is not None:
        assert all(e > 0 for h, e in out[0].values() if h > 0)


# ---------------------------------------------------------------- degree classes
def test_constants():
    from rq2lib import bins
    assert bins.EXACT_UPTO == 9 and bins.RATIO == 1.5 and bins.MIN_PARENTS == 30


def test_degree_classes():
    from rq2lib import bins
    cls_of_k, classes = bins.degree_classes(500)
    assert list(classes.columns) == ["class", "k_lo", "k_hi"]
    assert len(cls_of_k) == 501 and cls_of_k.dtype == np.int64
    exact = classes.iloc[:10]
    assert (exact["k_lo"] == exact["k_hi"]).all() and exact["k_lo"].tolist() == list(range(10))
    rest = classes.iloc[10:]
    assert rest["k_lo"].iloc[0] == 10 and rest["k_hi"].iloc[-1] == 500
    assert (rest["k_lo"].to_numpy()[1:] == rest["k_hi"].to_numpy()[:-1] + 1).all()
    assert (rest["k_hi"] >= rest["k_lo"]).all()
    assert classes["class"].tolist() == list(range(len(classes)))
    for k in range(501):  # every k maps once, into the class whose range holds it
        c = classes.iloc[int(cls_of_k[k])]
        assert c["k_lo"] <= k <= c["k_hi"]
    widths = (rest["k_hi"] - rest["k_lo"] + 1).to_numpy()
    assert widths[0] == 5 and (np.diff(widths[:-1]) >= 0).all()  # 10-14 then widening geometrically; the last class may be cut short


def test_degree_classes_small():
    from rq2lib import bins
    cls_of_k, classes = bins.degree_classes(3)
    assert len(classes) == 4 and classes["k_lo"].tolist() == [0, 1, 2, 3] and classes["k_hi"].tolist() == [0, 1, 2, 3]
    assert cls_of_k.tolist() == [0, 1, 2, 3]
    cls_of_k, classes = bins.degree_classes(0)
    assert len(classes) == 1 and cls_of_k.tolist() == [0]
    cls_of_k, classes = bins.degree_classes(12)
    assert classes["k_lo"].iloc[-1] == 10 and classes["k_hi"].iloc[-1] == 12


def test_class_table():
    from rq2lib import bins
    cls_of_k, classes = bins.degree_classes(12)
    cells = pd.DataFrame({"month": [1, 1, 1, 1, 2], "k": [0, 1, 10, 12, 10], "hits": [1, 2, 3, 1, 0],
                          "exposure_s": [100, 50, 30, 10, 20]}).astype(np.int64)
    nodes = list(range(40)) + [0, 5]
    ks = [0] * 40 + [1, 1]
    node_k = pd.DataFrame({"node": nodes + [2, 3, 2], "k": ks + [10, 12, 12]}).astype(np.int64)
    table = bins.class_table(cells, node_k, cls_of_k, classes)
    assert list(table.columns) == ["class", "k_lo", "k_hi", "k_rep", "events", "exposure_s", "n_parents", "thin"]
    assert table["class"].tolist() == [0, 1, 10]  # only classes with exposure, sorted
    top = table[table["class"] == 10].iloc[0]
    assert top["k_lo"] == 10 and top["k_hi"] == 12
    assert top["k_rep"] == pytest.approx((10 * 30 + 12 * 10 + 10 * 20) / 60)
    assert top["events"] == 4 and top["exposure_s"] == 60
    assert top["n_parents"] == 2 and bool(top["thin"])
    zero = table[table["class"] == 0].iloc[0]
    assert zero["n_parents"] == 40 and not bool(zero["thin"]) and zero["k_rep"] == 0
    assert (table["thin"] == (table["n_parents"] < bins.MIN_PARENTS)).all()


# ---------------------------------------------------------------- kernel_pieces and skip_sec (D-11)
# skip_sec[node] seconds are dropped from a node's own start: it is at risk from entry + skip and its hits need t - 1 >= entry + skip,
# while its degree path still counts the children of the skipped days. The unit-second oracle (brute with its skip argument) and a
# day-scale numpy oracle (brute_days) never call the code under test.
DAY = 86400


def pieces_of(net, start, end, bounds, months, mask=None, skip=None):
    """(rep, pieces) of kernel_pieces for a net and a window; skip is None or a list of seconds per node."""
    from rq2lib import events, exposure
    rep = events.replay(net, start, end)
    extra = {} if skip is None else {"skip_sec": np.array(skip, np.int64)}
    pieces = exposure.kernel_pieces(net, rep, np.array(bounds, np.int64), np.array(months, np.int32), mask, **extra)
    return rep, pieces


def cells_of_pieces(pieces):
    """{(month, k): [hits, exposure_s]} summed from pieces with pandas, independently of aggregate_pieces."""
    out = {}
    months = pieces["months"]
    for m, k, s in zip(pieces["month"], pieces["k"], pieces["seconds"]):
        out.setdefault((int(months[m]), int(k)), [0, 0])[1] += int(s)
    for m, k in zip(pieces["hit_month"], pieces["hit_k"]):
        out.setdefault((int(months[m]), int(k)), [0, 0])[0] += 1
    return out


def check_piece_invariants(pieces, rep, n, start, end, mask=None, skip=None):
    """Every piece lies inside its month bounds, and per node the seconds sum to the node's pool time inside the window."""
    bounds, month, seconds, lo = pieces["bounds"], pieces["month"], pieces["seconds"], pieces["lo"]
    assert (seconds > 0).all()
    assert (bounds[month] <= lo).all() and (lo + seconds <= bounds[month + 1]).all()
    skip = [0] * n if skip is None else list(skip)
    for p in range(n):
        entry = int(rep["entry_sec"][p])
        in_pool = (mask is None or bool(mask[p])) and entry < end
        want = max(0, end - max(start, entry + skip[p])) if in_pool else 0
        assert int(seconds[pieces["node"] == p].sum()) == want, p


def test_pieces_aggregate_to_cells():
    """kernel_pieces summed by (month, k) equal kernel_cells; every piece sits inside its month; per node the seconds add up."""
    net = big_net()
    n = len(BIG_SECS)
    rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    cells, _ = run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    assert cells_of_pieces(pieces) == cell_dict(cells)
    check_piece_invariants(pieces, rep, n, 2, 18)
    mask = np.ones(n, bool)
    mask[[0, 3]] = False
    rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, mask)
    assert cells_of_pieces(pieces) == cell_dict(run(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, mask)[0])
    check_piece_invariants(pieces, rep, n, 2, 18, mask)
    assert not np.isin(pieces["node"], [0, 3]).any()


@settings(deadline=None, derandomize=True, max_examples=200)
@given(exposure_cases())
def test_pieces_aggregate_property(case):
    secs, pairs, start, end, cuts, mask = case
    net = make_net(secs, pairs)
    bounds = [start] + cuts + [end]
    months = list(range(300, 300 + len(bounds) - 1))
    try:
        rep, pieces = pieces_of(net, start, end, bounds, months, np.array(mask))
    except ValueError:
        assert hit_at_window_start(secs, pairs, start, mask)
        return
    cells, _ = run(net, start, end, bounds, months, np.array(mask))
    assert cells_of_pieces(pieces) == cell_dict(cells)
    check_piece_invariants(pieces, rep, len(secs), start, end, mask)


def test_skip_sec_none_identical():
    """skip_sec of all zeros gives array for array what skip_sec None gives, with and without a pool mask."""
    from rq2lib import events, exposure
    net = big_net()
    rep = events.replay(net, 2, 18)
    bounds, months = np.array(BIG_BOUNDS, np.int64), np.array(BIG_MONTHS, np.int32)
    random_mask = np.random.default_rng(7).random(net.n_nodes) < 0.6
    for mask in (None, random_mask):
        base = exposure.kernel_pieces(net, rep, bounds, months, mask)
        zero = exposure.kernel_pieces(net, rep, bounds, months, mask, skip_sec=np.zeros(net.n_nodes, np.int64))
        assert base.keys() == zero.keys()
        for key in base:
            np.testing.assert_array_equal(base[key], zero[key])


def test_skip_sec_validation():
    from rq2lib import events, exposure
    net = make_net([0, 5], [(0, 1)])
    rep = events.replay(net, 2, 10)
    bounds, months = np.array([2, 10], np.int64), np.array([7], np.int32)
    for bad in (np.zeros(3, np.int64), np.array([0, -1], np.int64), np.array([0.5, 0.0])):
        with pytest.raises(ValueError):
            exposure.kernel_pieces(net, rep, bounds, months, skip_sec=bad)


def test_skip_sec_matches_brute_force():
    """Unit-second oracle: a node is at risk from entry + d and its hits need t - 1 >= entry + d, for d of 0, 1, 3 and 7 seconds."""
    net = big_net()
    secs = [BIG_SECS[i] for i in range(len(BIG_SECS))]
    n = len(secs)
    for d in (0, 1, 3, 7):
        rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=[d] * n)
        want, _ = brute(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=[d] * n)
        assert cells_of_pieces(pieces) == want, d
        check_piece_invariants(pieces, rep, n, 2, 18, skip=[d] * n)
    skip = [(0, 3, 0, 7, 1)[i % 5] for i in range(n)]  # a different skip per node
    rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=skip)
    want, _ = brute(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=skip)
    assert cells_of_pieces(pieces) == want
    assert sum(h for h, _ in want.values()) > 0
    none_hits = sum(h for h, _ in brute(secs, BIG_PAIRS, 2, 18, BIG_BOUNDS, BIG_MONTHS)[0].values())
    assert sum(h for h, _ in want.values()) < none_hits  # the skip really drops hits on this case


@st.composite
def skip_cases(draw):
    """An exposure case plus a skip in seconds per node."""
    secs, pairs, start, end, cuts, mask = draw(exposure_cases())
    skip = draw(st.lists(st.sampled_from([0, 0, 1, 2, 4]), min_size=len(secs), max_size=len(secs)))
    return secs, pairs, start, end, cuts, mask, skip


@settings(deadline=None, derandomize=True, max_examples=200)
@given(skip_cases())
def test_skip_sec_property(case):
    secs, pairs, start, end, cuts, mask, skip = case
    net = make_net(secs, pairs)
    bounds = [start] + cuts + [end]
    months = list(range(300, 300 + len(bounds) - 1))
    kept_at_start = False  # a hit exactly at the window start that survives the skip is the one that must raise
    for p, c in pairs:
        first = min((secs[d] for q, d in pairs if q == p), default=NO_TIME)
        entry = first if (first != NO_TIME and secs[p] > first) else secs[p]
        kept_at_start |= bool(mask[p]) and secs[c] != NO_TIME and secs[c] == start and secs[c] > entry + skip[p]
    try:
        rep, pieces = pieces_of(net, start, end, bounds, months, np.array(mask), skip)
    except ValueError:
        assert kept_at_start
        return
    assert not kept_at_start
    want, _ = brute(secs, pairs, start, end, bounds, months, mask, skip)
    assert cells_of_pieces(pieces) == want
    check_piece_invariants(pieces, rep, len(secs), start, end, mask, skip)


def brute_days(secs, pairs, start, end, bounds, months, skip):
    """Second-by-second oracle in numpy for day-scale windows: {(month, k): [hits, exposure_s]} with the node-specific skip."""
    n = len(secs)
    out = {}
    for p in range(n):
        kids = np.sort(np.array([secs[c] for q, c in pairs if q == p], dtype=np.int64))
        first = int(kids[0]) if len(kids) else NO_TIME
        entry = first if (first != NO_TIME and secs[p] > first) else secs[p]
        lo = max(start, entry + skip[p])
        if entry >= end or lo >= end:
            continue
        u = np.arange(lo, end, dtype=np.int64)
        month = np.searchsorted(np.array(bounds), u, side="right") - 1
        k = np.searchsorted(kids, u, side="right")
        keys, counts = np.unique(np.stack([month, k]), axis=1, return_counts=True)
        for (mi, ki), cnt in zip(keys.T, counts):
            out.setdefault((months[mi], int(ki)), [0, 0])[1] += int(cnt)
        for t in kids:
            if start <= t < end and t > entry + skip[p]:
                mi = int(np.searchsorted(np.array(bounds), t - 1, side="right") - 1)
                out.setdefault((months[mi], int(np.searchsorted(kids, t, side="left"))), [0, 0])[0] += 1
    return out


def test_skip_sec_days_match_oracle():
    """Skips of 0, 1 and 7 days on a day-scale net with two months, ties and a delayed parent equal the second-by-second oracle."""
    e = DAY
    secs = [e, 2 * e, NO_TIME, e + 5 * DAY, e + 5 * DAY, e + 9 * DAY, e + 9 * DAY + 1, e + 12 * DAY, 3 * DAY, e + 12 * DAY]
    pairs = [(0, 3), (0, 4), (0, 5), (0, 7), (1, 6), (1, 7), (2, 8), (2, 9), (3, 5)]
    start, end = 0, 18 * DAY
    bounds, months = [start, 8 * DAY, end], [610, 611]
    net = make_net(secs, pairs)
    for d in (0, DAY, 7 * DAY):
        skip = [d] * len(secs)
        rep, pieces = pieces_of(net, start, end, bounds, months, skip=skip)
        want = brute_days(secs, pairs, start, end, bounds, months, skip)
        assert cells_of_pieces(pieces) == want, d
        check_piece_invariants(pieces, rep, len(secs), start, end, skip=skip)


def test_skip_sec_boundary():
    """Edge probe KERN-05 adjacency: with skip d a hit at entry + d is dropped, one at entry + d + 1 is kept, exposure starts at entry + d."""
    d = 7 * DAY
    entry = DAY
    child_secs = [entry + 3 * DAY, entry + d, entry + d + 1, entry + d + 50]  # inside the skipped days, at the boundary, one after, later
    secs = [entry] + child_secs
    pairs = [(0, c) for c in range(1, 5)]
    net = make_net(secs, pairs)
    start, end = 0, 30 * DAY
    for skip_node, kept_k in ((d, [2, 3]), (d - 1, [1, 2, 3]), (d + 1, [3]), (0, [0, 1, 2, 3])):
        skip = [skip_node] + [0] * 4
        rep, pieces = pieces_of(net, start, end, [start, end], [900], skip=skip)
        assert int(rep["entry_sec"][0]) == entry
        mine = pieces["node"] == 0
        hits_of_parent = net.parent[pieces["hit_edge"]] == 0
        assert pieces["hit_k"][hits_of_parent].tolist() == kept_k, skip_node
        assert int(pieces["lo"][mine].min()) == entry + skip_node  # exposure starts exactly at entry + d
        assert int(pieces["seconds"][mine].sum()) == end - (entry + skip_node)
    skip = [d, 0, 0, 0, 0]
    rep, pieces = pieces_of(net, start, end, [start, end], [900], skip=skip)
    first = pieces["node"] == 0
    assert pieces["k"][first][np.argmin(pieces["lo"][first])] == 2  # the children of the skipped days still count in k
    times = net.t[pieces["hit_edge"]]
    assert (entry + d) not in times.tolist() and (entry + d + 1) in times.tolist()


def test_skip_longer_than_window():
    """A skip that ends after the window gives that node no exposure and no hit, raises nothing, and leaves the other nodes alone."""
    net = big_net()
    n = len(BIG_SECS)
    rep, base = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS)
    skip = [0] * n
    skip[0] = 10 ** 6
    rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=skip)
    assert not (pieces["node"] == 0).any() and not (net.parent[pieces["hit_edge"]] == 0).any()
    other = pieces["node"] != 0
    assert (base["node"] != 0).sum() == other.sum()
    huge = np.full(n, 2 ** 62, np.int64)  # no overflow for a node whose entry is NO_TIME or after the window
    for secs, pairs in (([5, NO_TIME, 8], [(0, 2)]), ([20, NO_TIME], [])):
        small = make_net(secs, pairs)
        rep, pieces = pieces_of(small, 2, 12, [2, 12], [7], skip=[2 ** 62] * len(secs))
        assert len(pieces["node"]) == 0 and len(pieces["hit_edge"]) == 0
    rep, pieces = pieces_of(net, 2, 18, BIG_BOUNDS, BIG_MONTHS, skip=huge.tolist())
    assert len(pieces["node"]) == 0 and len(pieces["hit_edge"]) == 0
