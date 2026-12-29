"""Tests of the validation statistics of the growth-model ladder, each defined once in rq2lib/validation.py (MODEL-03, MODEL-06; D-08, D-09),
plan 08-02.

Every statistic is checked against an independent definition: the degree-shape gap against scipy.stats.ks_2samp on the models with a child,
the monthly top-20 lists, the overlap and the young share against the Phase 7 functions of rq2lib.turnover on networks without aging, the
depth from the edges against the depth column that load.simulate writes, and the concentration series, the `since` argument and the
sub-network against hand networks whose answers are written out here. Edge cases: a month with fewer than 20 models that gained a child
(no list, skipped and counted), a network without any list (NaN, never 0), a network in which no model has a child (ValueError for the
degree shape), a child dated exactly at a month start or at the `since` second (it belongs to the later side), a parent of exactly 90 days
(not young), a node without a parent and a node with several.

No network grown with aging is read here: where a test needs one, meta["aging"] is set by hand on a hand-built net.

Run from the repo root after activating the venv:  python -m pytest tests/test_validation.py -m "not data and not slow"
"""
from datetime import datetime, timezone

import numpy as np
import pytest
from scipy import stats

import sim_helpers


def sec(year, month, day=1, hour=0, minute=0, second=0):
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp())


def node(name, when, author="u"):
    return (name, when, "Llama", author, False)


def build(nodes, edges):
    """A Net from (id, second) pairs and (parent, child) pairs."""
    return sim_helpers.make_net([node(*n) for n in nodes], [(p, c, "finetune") for p, c in edges])


def months_of(first, last):
    from rq2lib import turnover
    return turnover.window_months(first, last)


def random_net(seed, n_parents=80, n_children=4000, first=sec(2024, 1), last=sec(2024, 10)):
    """80 parents dated 2023-11-01, 4000 children dated at random seconds between `first` and `last`, parents drawn with skewed weights."""
    rng = np.random.default_rng(seed)
    weight = rng.pareto(1.2, n_parents) + 0.2
    parents = rng.choice(n_parents, size=n_children, p=weight / weight.sum())
    when = np.sort(rng.integers(first, last, size=n_children))
    nodes = [(f"p{i:03d}", sec(2023, 11, 1)) for i in range(n_parents)] + [(f"c{i:05d}", int(w)) for i, w in enumerate(when)]
    edges = [(f"p{int(p):03d}", f"c{i:05d}") for i, p in enumerate(parents)]
    return build(nodes, edges)


def sim_net(seed, rule="M1", n_slots=1500, multi=True):
    """A simulated net (no aging) on a hand schedule of 4 roots and slots with one to three parents, dated over 2024 to 2026."""
    import load
    rng = np.random.default_rng(seed)
    slot_sec = np.sort(rng.integers(sec(2024, 1), sec(2026, 11), size=n_slots))
    slot_m = rng.integers(1, 4, size=n_slots) if multi else None
    schedule = load.Schedule([sec(2023, 12, 1)] * 4, slot_sec, slot_m)
    kwargs = {"a": 1.0}
    if rule == "M2":
        kwargs["eta"] = ("lognormal", 0.5)
    if rule == "M0":
        kwargs = {}
    return load.simulate(schedule, rule, seed=("test_validation", rule, int(seed)), **kwargs)


def as_data_net(net):
    """The same network as a loaded one (source "data"): the nodes and links of a Net through make_net."""
    import load
    nodes = [node(str(i), None if s == load.NO_TIME else int(s)) for i, s in zip(net.ids, net.node_sec)]
    edges = [(str(net.ids[p]), str(net.ids[c])) for p, c in zip(net.parent, net.child)]
    return build(nodes, edges)


def oracle_lists(net, months, mode, top=20):
    """Top lists from the plain edge list: sorted by (-count, node index) among the positive counts, None when fewer than `top` are positive."""
    import load
    out = []
    for month in months:
        lo, hi = int(load.month_start_sec(int(month))), int(load.month_start_sec(int(month) + 1))
        counts = {}
        for p, t in zip(net.parent.tolist(), net.t.tolist()):
            if (lo <= t < hi) if mode == "new" else (t < lo):
                counts[p] = counts.get(p, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        out.append(None if len(ranked) < top else [p for p, _ in ranked[:top]])
    return out


# ---------------------------------------------------------------- degree shape (D-09)
def test_shape_gap_equals_ks_2samp():
    """On 50 random pairs of child counts the gap is scipy's two-sample statistic of the counts of at least 1; symmetric; 0 for identical counts."""
    from rq2lib import validation
    rng = np.random.default_rng(1)
    for _ in range(50):
        a = np.minimum(rng.zipf(rng.uniform(1.6, 2.6), size=int(rng.integers(30, 500))) - rng.integers(0, 2, size=1), 400)
        b = np.minimum(rng.zipf(rng.uniform(1.6, 2.6), size=int(rng.integers(30, 500))) - rng.integers(0, 2, size=1), 400)
        a = np.concatenate([a, np.zeros(int(rng.integers(0, 300)), np.int64)])
        b = np.concatenate([b, np.zeros(int(rng.integers(0, 300)), np.int64)])
        want = stats.ks_2samp(a[a >= 1], b[b >= 1]).statistic
        assert abs(validation.degree_shape_gap(a, b) - want) < 1e-12
        assert validation.degree_shape_gap(a, b) == validation.degree_shape_gap(b, a)
        assert validation.degree_shape_gap(validation.degree_hist(a), validation.degree_hist(b)) == validation.degree_shape_gap(a, b)
    same = np.array([0, 0, 1, 1, 2, 5, 9])
    assert validation.degree_shape_gap(same, same.copy()) == 0.0


def test_shape_gap_ignores_leaves():
    """1,000 childless models change nothing, while sim_stats.ks_ccdf moves; on a constructed pair the gap is not the leaf-share gap."""
    from rq2lib import sim_stats, validation
    a = np.array([0] * 50 + [1] * 40 + [2] * 10)
    b = np.array([0] * 20 + [1] * 60 + [2] * 20)
    base = validation.degree_shape_gap(a, b)
    assert base == pytest.approx(0.05)                               # 20% against 25% of the models with a child have two or more
    assert sim_stats.ks_ccdf(a, b) == pytest.approx(0.3)             # the leaf-share gap, which is what the older distance equals
    padded = np.concatenate([a, np.zeros(1000, np.int64)])
    assert validation.degree_shape_gap(padded, b) == base
    assert sim_stats.ks_ccdf(padded, b) != sim_stats.ks_ccdf(a, b)


def test_shape_gap_empty():
    """A network in which no model has a child has no degree shape: ValueError, for counts, a histogram and a Net without links."""
    from rq2lib import validation
    some = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="child"):
        validation.degree_shape_gap(np.zeros(10, np.int64), some)
    with pytest.raises(ValueError, match="child"):
        validation.degree_shape_gap(some, validation.degree_hist(np.zeros(4, np.int64)))
    with pytest.raises(ValueError, match="child"):
        validation.degree_shape_gap(some, np.zeros(0, np.int64))
    bare = build([("a", 100), ("b", 200)], [])
    with pytest.raises(ValueError, match="child"):
        validation.degree_shape_gap(validation.child_counts(bare), some)
    with pytest.raises(ValueError, match="child"):
        validation.tail_curve(validation.degree_hist(validation.child_counts(bare)))


def test_degree_hist_and_tail_curves():
    """The histogram holds each count that occurs once (k ascending, models per count); the curve is P(K >= x | K >= 1) for x = 1 to kmax."""
    from rq2lib import validation
    counts = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 5])
    k, n = validation.degree_hist(counts)
    assert k.tolist() == [0, 1, 2, 5] and n.tolist() == [3, 4, 2, 1]
    assert k.dtype == np.int64 and n.dtype == np.int64
    curve = validation.tail_curve((k, n))
    assert curve.tolist() == pytest.approx([1.0, 3 / 7, 1 / 7, 1 / 7, 1 / 7])
    assert validation.tail_curve((k, n), kmax=2).tolist() == pytest.approx([1.0, 3 / 7])
    assert validation.tail_curve((k, n), kmax=7).tolist() == pytest.approx([1.0, 3 / 7, 1 / 7, 1 / 7, 1 / 7, 0.0, 0.0])
    other = validation.degree_hist(np.array([1, 1, 3]))
    rows = validation.tail_curves([(k, n), other])
    assert rows.shape == (2, 5)
    assert rows[0].tolist() == pytest.approx(curve.tolist())
    assert rows[1].tolist() == pytest.approx([1.0, 1 / 3, 1 / 3, 0.0, 0.0])
    # the curves and the gap agree: the gap is the largest difference of two rows
    assert validation.degree_shape_gap((k, n), other) == pytest.approx(np.abs(rows[0] - rows[1]).max())


# ---------------------------------------------------------------- the monthly lists and their overlap
@pytest.mark.parametrize("mode", ["new", "total"])
def test_overlap_matches_phase7(mode):
    """On a net without aging the monthly series, the median and the number of skipped months equal those of turnover.turnover_of."""
    from rq2lib import turnover, validation
    net = random_net(3)
    want = turnover.turnover_of(net, mode)
    got = validation.top20_overlap(net, mode=mode)
    assert want["n_skipped"] > 0 and np.isfinite(want["overlaps"]).sum() > 3     # the window has months with and without a list
    np.testing.assert_array_equal(got["series"], want["overlaps"])
    assert got["median"] == want["median_overlap"]
    assert got["n_skipped"] == want["n_skipped"]
    months = months_of("2024-02", "2024-06")
    again = validation.top20_overlap(net, months=months, mode=mode)
    np.testing.assert_array_equal(again["series"], turnover.turnover_of(net, mode, months)["overlaps"])


def test_overlap_edge_cases():
    """19 models with a child: the month has no list, is skipped and counted; a tie at rank 20 takes the smaller node index; no list gives NaN."""
    from rq2lib import validation
    nodes = [(f"p{i:02d}", sec(2023, 11, 1)) for i in range(30)]
    edges, n = [], 0

    def add(parent, when):
        nonlocal n
        name = f"c{n:03d}"
        n += 1
        nodes.append((name, when))
        edges.append((f"p{parent:02d}", name))

    for p in range(25):                       # January: 25 models with one child each, a 5-way tie for the last 5 places
        add(p, sec(2024, 1, 10))
    for p in range(19):                       # February: 19 models, no list
        add(p, sec(2024, 2, 10))
    for p in range(5, 30):                    # March: 25 models, the tie at rank 20 keeps the smaller indices 5 to 24
        add(p, sec(2024, 3, 10))
    for p in range(5, 25):                    # April: exactly 20 models, the same list as March
        add(p, sec(2024, 4, 10))
    net = build(nodes, edges)
    months = months_of("2024-01", "2024-05")
    got = validation.top20_overlap(net, months=months)
    want = oracle_lists(net, months, "new")
    assert [w is None for w in want] == [False, True, False, False, True]
    assert want[0] == list(range(20)) and want[2] == list(range(5, 25))
    assert got["n_skipped"] == 2
    np.testing.assert_array_equal(got["series"], [np.nan, np.nan, np.nan, 1.0, np.nan])
    assert got["median"] == 1.0
    only_february = validation.top20_overlap(net, months=months_of("2024-02", "2024-02"))
    assert np.isnan(only_february["median"]) and only_february["n_skipped"] == 1 and np.isnan(only_february["series"]).all()
    few = build([(f"p{i}", 100) for i in range(5)] + [("c", sec(2024, 1, 5))], [("p0", "c")])
    nothing = validation.top20_overlap(few)
    assert np.isnan(nothing["median"]) and np.isnan(nothing["series"]).all() and nothing["n_skipped"] == len(nothing["series"])


def test_month_boundary_belongs_to_the_later_month():
    """A child dated at the first second of a month counts in that month, one second earlier in the month before."""
    from rq2lib import validation
    nodes = [(f"p{i:02d}", sec(2023, 11, 1)) for i in range(21)]
    edges, n = [], 0

    def add(parent, when):
        nonlocal n
        name = f"c{n:03d}"
        n += 1
        nodes.append((name, when))
        edges.append((f"p{parent:02d}", name))

    for p in range(20):
        add(p, sec(2024, 1, 10))
    add(20, sec(2024, 1, 31, 23, 59, 59))     # last second of January: January has 21 models, its list is 0 to 19 (tie, smaller index)
    for p in range(1, 20):
        add(p, sec(2024, 2, 10))
    add(20, sec(2024, 2, 1, 0, 0, 0))         # first second of February: February has exactly 20 models, 1 to 20
    net = build(nodes, edges)
    got = validation.top20_overlap(net, months=months_of("2024-01", "2024-02"))
    assert got["n_skipped"] == 0
    assert got["series"][1] == pytest.approx(19 / 20)
    # the ranking by all children so far: the child at the first second of February is not in February's list (0 to 19, ties by index)
    # but is in March's (1 to 20, every one of them with two children), so the overlap of March is again 19 of 20
    both = months_of("2024-02", "2024-03")
    assert oracle_lists(net, both, "total") == [list(range(20)), list(range(1, 21))]
    total = validation.top20_overlap(net, months=both, mode="total")
    assert total["n_skipped"] == 0 and total["series"][1] == pytest.approx(19 / 20)


# ---------------------------------------------------------------- young share
@pytest.mark.parametrize("days", [90, 30, 365])
def test_young_share_matches_phase7(days):
    """validation.young_share equals turnover.young_share_by_month summed over the last 12 months of the window."""
    import load
    from rq2lib import events, turnover, validation
    rng = np.random.default_rng(days)
    n_parents, n_children = 60, 3000
    parent_sec = np.sort(rng.integers(sec(2025, 6), sec(2026, 10), size=n_parents))
    child_sec = np.sort(rng.integers(sec(2025, 10), sec(2026, 11), size=n_children))
    nodes = [(f"p{i:02d}", int(s)) for i, s in enumerate(parent_sec)] + [(f"c{i:04d}", int(s)) for i, s in enumerate(child_sec)]
    edges = []
    for i, s in enumerate(child_sec):
        eligible = int(np.searchsorted(parent_sec, s, side="left"))
        edges.append((f"p{int(rng.integers(0, max(eligible, 1))):02d}", f"c{i:04d}"))
    net = build(nodes, edges)
    rep = events.replay(net, sec(2022, 1, 1), sec(2026, 11, 1))
    last = turnover.window_months()[-12:]
    want = turnover.young_share_by_month(net, rep, last, days)
    got = validation.young_share(net, rep, days=days)
    assert got["hits"] == int(want["hits"].sum()) > 100 and got["young"] == int(want["young"].sum())
    assert 0 < got["young"] < got["hits"]
    assert got["share"] == got["young"] / got["hits"]
    pick = validation.young_share(net, rep, months=last[:3], days=days)
    assert pick["hits"] == int(want["hits"][:3].sum()) and pick["young"] == int(want["young"][:3].sum())


def test_young_share_limit_is_not_young():
    """A parent of exactly 90 days is not young, one second less is; a window without hits has no share (NaN, never 0)."""
    from rq2lib import events, validation
    born = sec(2026, 1, 1)
    net = build([("p", born), ("exact", born + 90 * 86400), ("early", born + 90 * 86400 - 1), ("x", born + 10 * 86400)],
                [("p", "exact"), ("p", "early"), ("p", "x")])
    rep = events.replay(net, sec(2022, 1, 1), sec(2026, 11, 1))
    got = validation.young_share(net, rep, days=90)
    assert got["hits"] == 3 and got["young"] == 2
    assert validation.young_share(net, rep, days=89)["young"] == 1
    assert validation.young_share(net, rep, days=91)["young"] == 3
    empty = validation.young_share(net, rep, months=months_of("2024-01", "2024-03"))
    assert empty["hits"] == 0 and empty["young"] == 0 and np.isnan(empty["share"])
    with pytest.raises(ValueError):
        validation.young_share(net, rep, days=0)


# ---------------------------------------------------------------- depth
@pytest.mark.parametrize("rule", ["M0", "M1", "M2"])
def test_depth_from_edges(rule):
    """The depth from the edges equals the depth column of a simulated net, with slots of one to three parents."""
    from rq2lib import validation
    net = sim_net(5, rule)
    assert (np.bincount(net.child, minlength=net.n_nodes) > 1).any()                  # a multi-parent slot is in the test
    depth = validation.node_depth(net)
    np.testing.assert_array_equal(depth, net.nodes["depth"].to_numpy())
    assert validation.mean_depth(net) == pytest.approx(float(net.nodes["depth"].mean()))


def test_depth_hand_nets():
    """The nearest parentless node counts: two roots, a node with two parents, a parentless node that is not a root, a parent dated after its child."""
    from rq2lib import validation
    net = build([("r1", 10), ("r2", 20), ("a", 30), ("b", 40), ("c", 50), ("x", 60), ("y", 70), ("late", 500), ("d", 100)],
                [("r1", "a"), ("a", "b"), ("b", "c"), ("r2", "c"), ("x", "y"), ("late", "d")])
    depth = dict(zip(net.ids.tolist(), validation.node_depth(net).tolist()))
    assert depth == {"r1": 0, "r2": 0, "a": 1, "b": 2, "c": 1, "x": 0, "y": 1, "late": 0, "d": 1}
    assert validation.mean_depth(net) == pytest.approx(6 / 9)


# ---------------------------------------------------------------- the since argument
def since_net():
    """R has five children (A dated 500, B at 1000, C 1001, D 999, U undated); B has E (1000) and F (2000); A has G (999)."""
    nodes = [("R", 10), ("A", 500), ("B", 1000), ("C", 1001), ("D", 999), ("U", None), ("E", 1000), ("F", 2000), ("G", 999)]
    edges = [("R", "A"), ("R", "B"), ("R", "C"), ("R", "D"), ("R", "U"), ("B", "E"), ("B", "F"), ("A", "G")]
    return build(nodes, edges)


def test_since_argument():
    """Only children at or after the second count (undated ones do not); leaf share is over models that entered at or after it; a child at the second counts."""
    from rq2lib import sim_stats, validation
    net = since_net()
    names = net.ids.tolist()
    by_name = lambda counts: {n: int(c) for n, c in zip(names, counts) if c}
    assert by_name(validation.child_counts(net)) == {"R": 5, "B": 2, "A": 1}
    assert by_name(validation.child_counts(net, since=1000)) == {"R": 2, "B": 2}          # B and C at or after 1000; E and F; not D, A, G, U
    assert by_name(validation.child_counts(net, since=1001)) == {"R": 1, "B": 1}
    assert validation.leaf_share(net) == sim_stats.leaf_share(net) == pytest.approx(6 / 9)
    assert validation.leaf_share(net, since=1000) == pytest.approx(3 / 4)                  # B, C, E, F entered at or after 1000; B has children
    moved = net.node_sec.copy()
    moved[names.index("D")] = 1000                                                         # a date supplement: D enters at the second
    assert validation.leaf_share(net, since=1000, node_sec=moved) == pytest.approx(4 / 5)
    assert validation.top_share(net, 1) == sim_stats.top_share(net, 1) == pytest.approx(5 / 8)
    assert validation.top_share(net, 1, since=1000) == pytest.approx(2 / 4)
    assert validation.top_share(net, 10, since=1000) == pytest.approx(1.0)
    assert validation.mean_depth(net) == pytest.approx(11 / 9)
    assert validation.mean_depth(net, since=1000) == pytest.approx(6 / 4)
    nobody = validation.child_counts(net, since=10 ** 6)
    assert nobody.sum() == 0
    assert np.isnan(validation.leaf_share(net, since=10 ** 6)) and np.isnan(validation.mean_depth(net, since=10 ** 6))
    assert np.isnan(validation.top_share(net, 10, since=10 ** 6))                          # no link counted: no share, never 0


def test_definitions_match_sim_stats():
    """Without `since`, leaf share, top share and k_max over N are the sim_stats definitions, the depth is the sim_stats depth on a simulated net."""
    from rq2lib import sim_stats, validation
    net = sim_net(8, "M1")
    assert validation.leaf_share(net) == sim_stats.leaf_share(net)
    assert validation.top_share(net) == sim_stats.top_share(net, 10)
    assert validation.top_share(net, 3) == sim_stats.top_share(net, 3)
    assert validation.kmax_over_n(net) == sim_stats.kmax_over_n(net)
    assert validation.mean_depth(net) == pytest.approx(sim_stats.mean_depth(net))
    np.testing.assert_array_equal(validation.child_counts(net), sim_stats.outdegree(net))
    assert validation.statistics(net) == {"leaf_share": sim_stats.leaf_share(net), "top10_share": sim_stats.top_share(net, 10)}
    assert validation.STATS_VERSION == "2"


# ---------------------------------------------------------------- concentration
def test_concentration_series():
    """Links of a month, the links to its top 1 and top 10, and the shares of all links so far, on a hand net; a month without links has NaN shares."""
    from rq2lib import validation
    nodes = [(f"p{i:02d}", sec(2023, 10, 1)) for i in range(12)]
    edges, n = [], 0

    def add(parent, when):
        nonlocal n
        name = f"c{n:03d}"
        n += 1
        nodes.append((name, when))
        edges.append((f"p{parent:02d}", name))

    add(0, sec(2023, 12, 20))                                    # before the window: counts in the shares so far
    for _ in range(3):
        add(0, sec(2024, 1, 5))                                  # January: p00 three links, p01 one
    add(1, sec(2024, 1, 6))
    for p, times in ((1, 2), (2, 2)) + tuple((p, 1) for p in range(3, 12)):
        for _ in range(times):
            add(p, sec(2024, 3, 7))                              # March: 13 links, two models with 2, nine with 1
    net = build(nodes, edges)
    got = validation.concentration(net, months_of("2024-01", "2024-03"))
    assert got["links"].tolist() == [4, 0, 13]
    assert got["top1_new"].tolist() == [3, 0, 2]
    assert got["top10_new"].tolist() == [4, 0, 12]
    np.testing.assert_allclose(got["share1_new"], [3 / 4, np.nan, 2 / 13], equal_nan=True)
    np.testing.assert_allclose(got["share10_new"], [1.0, np.nan, 12 / 13], equal_nan=True)
    np.testing.assert_allclose(got["top1_so_far"], [4 / 5, 4 / 5, 4 / 18])
    np.testing.assert_allclose(got["top10_so_far"], [1.0, 1.0, 16 / 18])
    again = validation.concentration(net, months_of("2024-01", "2024-03"))
    for name in got:
        np.testing.assert_array_equal(got[name], again[name])
    with pytest.raises(ValueError):
        validation.concentration(net, np.array([648, 650]))
    nothing = validation.concentration(build([("a", 1), ("b", 2)], []), months_of("2024-01", "2024-02"))
    assert nothing["links"].tolist() == [0, 0] and np.isnan(nothing["top1_so_far"]).all() and np.isnan(nothing["share1_new"]).all()


# ---------------------------------------------------------------- sub-network
def test_subnet():
    """The nodes of a mask and the links between them; an empty mask or a mask of the wrong size raises; the aging key is carried over."""
    from rq2lib import validation
    net = build([("a", 100), ("b", 200), ("c", 300), ("d", 400)], [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
    net.meta["aging"] = ("exp", 30.0)
    sub = validation.subnet(net, np.array([True, True, False, True]))
    assert sub.ids.tolist() == ["a", "b", "d"] and sub.n_nodes == 3 and sub.n_edges == 2
    assert sorted(zip(sub.ids[sub.parent].tolist(), sub.ids[sub.child].tolist())) == [("a", "b"), ("b", "d")]
    assert sub.node_sec.tolist() == [100, 200, 400] and sub.nodes["id"].tolist() == ["a", "b", "d"]
    assert sub.meta["aging"] == ("exp", 30.0)
    assert net.n_nodes == 4 and net.n_edges == 4                                      # the original is untouched
    whole = validation.subnet(net, np.ones(4, bool))
    np.testing.assert_array_equal(whole.parent, net.parent)
    np.testing.assert_array_equal(whole.t, net.t)
    with pytest.raises(ValueError):
        validation.subnet(net, np.zeros(4, bool))
    with pytest.raises(ValueError):
        validation.subnet(net, np.ones(3, bool))


# ---------------------------------------------------------------- the gate of D-07
def test_net_functions_refuse_aging(monkeypatch):
    """While SHAPE_DECISION is empty, no function that reads a network reads one with aging set by hand; a net without aging is read."""
    from rq2lib import events, validation, validation_rule
    monkeypatch.setattr(validation_rule, "SHAPE_DECISION", "")
    net = since_net()
    net.meta["aging"] = ("exp", 30.0)
    rep = events.replay(net, 0, sec(2026, 11, 1))
    months = months_of("2024-01", "2024-03")
    calls = {"child_counts": lambda: validation.child_counts(net), "leaf_share": lambda: validation.leaf_share(net),
             "top_share": lambda: validation.top_share(net), "top20_overlap": lambda: validation.top20_overlap(net),
             "node_depth": lambda: validation.node_depth(net), "mean_depth": lambda: validation.mean_depth(net),
             "young_share": lambda: validation.young_share(net, rep), "concentration": lambda: validation.concentration(net, months),
             "kmax_over_n": lambda: validation.kmax_over_n(net), "statistics": lambda: validation.statistics(net)}
    for name, call in calls.items():
        with pytest.raises(ValueError, match="D-07"):
            call()
    net.meta["aging"] = None
    for call in calls.values():
        call()
