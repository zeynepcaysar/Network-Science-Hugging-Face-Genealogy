"""Tests of rq2lib.turnover, the monthly top-20 lists, their month-to-month overlap and the months models spend in them (AGE-02,
D-07, D-15), plan 07-02; and, from plan 07-12, the young share of new links at three age limits, the first movers and the
trajectories of single models (AGE-02, AGE-03; D-08, D-09).

Every test builds a hand network (tests/sim_helpers.make_net) and compares the numpy functions with an oracle written in this file
from the plain edge list (a dictionary of counts, python sorting): the two rankings (new children in the month, all children
before the month), the tie order (node index), the first second of a month (a child in that second belongs to the new month and is
not yet in the total of the start-of-month list), a month with too few hubs (skipped, no overlap across it, NaN and never 0 when
no month has a list), and the refusal of a network grown with aging. The plan 07-12 functions are checked against per-edge python
oracles on hand networks: a hit at exactly the age limit is not young and one second less is, the three limits nest, the
children in a model's first 12 months, the cumulative trajectory.

Run from the repo root after activating the venv:  python -m pytest tests/test_turnover.py
"""
import inspect
import math
from datetime import datetime, timezone

import numpy as np
import pytest

import load
import sim_helpers

from rq2lib import events


def sec(year, month, day=1, hour=0, minute=0, second=0):
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp())


END = sec(2025, 1, 1)  # the end of the windows of the plan 07-12 tests
NODES = ("A", "B", "C", "D", "E")
# (parent, second of the child): the children are fresh nodes dated at the edge second
EDGES = (
    [("A", sec(2024, 1, d)) for d in (5, 6, 7)] + [("A", sec(2024, 1, 31, 23, 59, 59))]
    + [("B", sec(2024, 1, 8)), ("B", sec(2024, 1, 9)), ("C", sec(2024, 1, 10))]
    + [("D", sec(2024, 2, 1, 0, 0, 0)), ("B", sec(2024, 2, 3)), ("B", sec(2024, 2, 4)), ("C", sec(2024, 2, 5)), ("C", sec(2024, 2, 6)),
       ("A", sec(2024, 2, 7))]
    + [("A", sec(2024, 3, 2)), ("D", sec(2024, 3, 3)), ("E", sec(2024, 3, 4))]
    + [("A", sec(2024, 4, 2)), ("A", sec(2024, 4, 3)), ("B", sec(2024, 4, 4))]
    + [("A", sec(2024, 5, 2)), ("B", sec(2024, 5, 3)), ("C", sec(2024, 5, 4)), ("D", sec(2024, 5, 5))])
MONTH_STARTS = [sec(2024, m) for m in range(1, 6)] + [sec(2024, 6)]


def build(aging=None):
    """The hand net: five parents dated 2023-12-01, one child node per edge. meta['aging'] is set to the argument."""
    nodes = [(name, sec(2023, 12, 1), "Llama", "u", False) for name in NODES]
    edges = []
    for i, (parent, when) in enumerate(EDGES):
        nodes.append((f"c{i:02d}", when, "Llama", "u", False))
        edges.append((parent, f"c{i:02d}", "finetune"))
    net = sim_helpers.make_net(nodes, edges)
    net.meta["aging"] = aging
    return net


def months():
    return np.asarray(load.month_of(np.array(MONTH_STARTS[:-1], np.int64)), np.int64)


def oracle_counts(index):
    """(new, total) dictionaries {parent: count} of month number `index` (0 = 2024-01) from the plain edge list."""
    lo, hi = MONTH_STARTS[index], MONTH_STARTS[index + 1]
    new = {n: sum(1 for p, t in EDGES if p == n and lo <= t < hi) for n in NODES}
    total = {n: sum(1 for p, t in EDGES if p == n and t < lo) for n in NODES}
    return new, total


def oracle_top(counts, top):
    """Index list of the top by (-count, node index) among the positive counts, or None when fewer than `top` are positive."""
    positive = [(-c, NODES.index(n)) for n, c in counts.items() if c > 0]
    return None if len(positive) < top else [i for _, i in sorted(positive)[:top]]


def lists_of(tops):
    return [None if t is None else [int(i) for i in t] for t in tops]


# ---------------------------------------------------------------- the two rankings against the oracle
@pytest.mark.parametrize("top", (2, 3))
def test_monthly_top_matches_oracle(top):
    """Both rankings, the tie order and the lists of five months equal the dictionary oracle."""
    from rq2lib import turnover
    net = build()
    for mode, which in (("new", 0), ("total", 1)):
        got = lists_of(turnover.monthly_top(net, months(), mode, top=top))
        want = [oracle_top(oracle_counts(i)[which], top) for i in range(5)]
        assert got == want, (mode, top)


def test_known_lists_and_overlaps():
    """Hand-derived values for top 2: the tie at the cut-off goes to the lower index, and the overlaps follow."""
    from rq2lib import turnover
    net = build()
    new = lists_of(turnover.monthly_top(net, months(), "new", top=2))
    assert new == [[0, 1], [1, 2], [0, 3], [0, 1], [0, 1]]  # Mar: A, D and E have one each, E (index 4) is cut
    np.testing.assert_allclose(turnover.overlap_series(turnover.monthly_top(net, months(), "new", top=2), top=2),
                               [np.nan, 0.5, 0.0, 0.5, 1.0])
    total = lists_of(turnover.monthly_top(net, months(), "total", top=2))
    assert total == [None, [0, 1], [0, 1], [0, 1], [0, 1]]  # nobody has a child before January
    np.testing.assert_allclose(turnover.overlap_series(turnover.monthly_top(net, months(), "total", top=2), top=2),
                               [np.nan, np.nan, 1.0, 1.0, 1.0])


def test_first_second_of_a_month_belongs_to_the_new_month():
    """A child dated exactly 2024-02-01 00:00:00 counts as new in February and is not in the total of the February list."""
    from rq2lib import turnover
    net = build()
    new, total = turnover.monthly_counts(net, int(months()[1]))
    assert int(new[3]) == 1 and int(total[3]) == 0  # D
    new_jan, _ = turnover.monthly_counts(net, int(months()[0]))
    assert int(new_jan[0]) == 4  # A: the child at 23:59:59 on 31 January is January's
    oracle_new, oracle_total = oracle_counts(1)
    assert [int(x) for x in new[:5]] == [oracle_new[n] for n in NODES]
    assert [int(x) for x in total[:5]] == [oracle_total[n] for n in NODES]


def test_ranking_ties_by_node_index_and_positive_only():
    """ranking: largest count first, equal counts by lower index, zero counts never listed, None below the size."""
    from rq2lib import turnover
    counts = np.array([0, 3, 3, 1, 3, 0, 2])
    assert list(turnover.ranking(counts, top=3)) == [1, 2, 4]
    assert list(turnover.ranking(counts, top=5)) == [1, 2, 4, 6, 3]
    assert turnover.ranking(counts, top=6) is None  # five positive counts only


# ---------------------------------------------------------------- empty and skipped months
def test_month_with_few_hubs_is_skipped():
    """April has two positive nodes: for top 3 it has no list, no overlap is computed across it, and the skip is counted."""
    from rq2lib import turnover
    net = build()
    tops = turnover.monthly_top(net, months(), "new", top=3)
    assert lists_of(tops) == [[0, 1, 2], [1, 2, 0], [0, 3, 4], None, [0, 1, 2]]
    overlaps = turnover.overlap_series(tops, top=3)
    np.testing.assert_allclose(overlaps, [np.nan, 1.0, 1 / 3, np.nan, np.nan])
    summary = turnover.turnover_of(net, "new", months=months(), top=3)
    assert summary["n_skipped"] == 1 and summary["n_months"] == 5


def test_no_list_at_all_gives_nan_not_zero():
    """With a top size no month reaches, every overlap is NaN and the median is NaN (never 0.0)."""
    from rq2lib import turnover
    net = build()
    tops = turnover.monthly_top(net, months(), "new", top=30)
    assert all(t is None for t in tops)
    overlaps = turnover.overlap_series(tops, top=30)
    assert np.isnan(overlaps).all()
    assert math.isnan(turnover.median_overlap(overlaps))
    assert turnover.turnover_of(net, "new", months=months(), top=30)["n_skipped"] == 5


def test_overlap_only_between_consecutive_months():
    """Two months with lists that are not neighbours in the calendar have no overlap."""
    from rq2lib import turnover
    net = build()
    chosen = months()[[0, 2, 3]]  # January, March, April: January and March are two months apart
    tops = turnover.monthly_top(net, chosen, "new", top=2)
    overlaps = turnover.overlap_series(tops, months=chosen, top=2)
    assert np.isnan(overlaps[0]) and np.isnan(overlaps[1]) and overlaps[2] == pytest.approx(0.5)  # March vs April: {A,D} & {A,B}
    assert math.isnan(turnover.median_overlap(overlaps[:2]))


def test_median_overlap_ignores_nan():
    from rq2lib import turnover
    assert turnover.median_overlap(np.array([np.nan, 0.5, 1.0, np.nan])) == pytest.approx(0.75)


# ---------------------------------------------------------------- time in the top
def test_time_in_top():
    """Months each node spent in the lists: nodes sorted by index, counts from the oracle lists."""
    from rq2lib import turnover
    net = build()
    tops = turnover.monthly_top(net, months(), "new", top=2)
    nodes, spent = turnover.time_in_top(tops)
    assert [int(n) for n in nodes] == [0, 1, 2, 3] and [int(s) for s in spent] == [4, 4, 1, 1]
    nodes, spent = turnover.time_in_top(turnover.monthly_top(net, months(), "total", top=2))  # January has no list
    assert [int(n) for n in nodes] == [0, 1] and [int(s) for s in spent] == [4, 4]
    nodes, spent = turnover.time_in_top([None, None])
    assert len(nodes) == 0 and len(spent) == 0


def test_turnover_of_summary():
    """The summary dict carries the lists, the overlaps, the skipped count and the months per node of one ranking."""
    from rq2lib import turnover
    net = build()
    summary = turnover.turnover_of(net, "new", months=months(), top=2)
    assert lists_of(summary["tops"]) == [[0, 1], [1, 2], [0, 3], [0, 1], [0, 1]]
    assert summary["n_skipped"] == 0 and summary["n_months"] == 5
    assert summary["overlaps"].shape == (5,) and np.isnan(summary["overlaps"][0])
    assert [int(x) for x in summary["in_top"][1]] == [4, 4, 1, 1]
    assert summary["median_overlap"] == pytest.approx(0.5)


def test_rank_of_a_node_outside_the_top():
    """rank_of: the count of the ranking and the rank among all nodes (ties by index); 0 when the node has no count."""
    from rq2lib import turnover
    net = build()
    month = int(months()[1])  # February: new B2 C2 A1 D1
    got = turnover.rank_of(net, np.array([0, 1, 3, 4]), month, "new")
    assert [int(c) for c in got["count"]] == [1, 2, 1, 0]
    assert [int(r) for r in got["rank"]] == [3, 1, 4, 0]  # A is third (before D by index), E has no child that month
    got = turnover.rank_of(net, np.array([0]), month, "total")  # before February: A4 B2 C1
    assert int(got["count"][0]) == 4 and int(got["rank"][0]) == 1


def test_default_window_is_2024_01_to_2026_10():
    """The month window of the headline: January 2024 to the last complete month, 34 consecutive months."""
    from rq2lib import turnover
    window = turnover.window_months()
    assert len(window) == 34 and (np.diff(window) == 1).all()
    assert turnover.month_label(window[0]) == "2024-01" and turnover.month_label(window[-1]) == "2026-10"
    assert turnover.TOP == 20 and turnover.MODES == ("new", "total")


# ---------------------------------------------------------------- D-15
def test_refuse_aging():
    """Every public function of turnover.py that takes a network raises ValueError (D-15) on a net grown with aging."""
    from rq2lib import turnover
    net = build(aging=("exp", 30.0))
    rep = events.replay(net, sec(2023, 1, 1), END)
    calls = {
        "monthly_counts": lambda: turnover.monthly_counts(net, int(months()[0])),
        "monthly_top": lambda: turnover.monthly_top(net, months(), "new", top=2),
        "turnover_of": lambda: turnover.turnover_of(net, "new", months=months(), top=2),
        "rank_of": lambda: turnover.rank_of(net, np.array([0]), int(months()[0]), "new"),
        "young_share_by_month": lambda: turnover.young_share_by_month(net, rep, months(), 90),
        "first_movers": lambda: turnover.first_movers(net, rep, END),
        "trajectories": lambda: turnover.trajectories(net, np.array([0]), months()),
        # plan 07-14: the same two functions with a node mask (the family rows) refuse as well
        "monthly_top[node_mask]": lambda: turnover.monthly_top(net, months(), "new", top=2, node_mask=np.ones(net.n_nodes, bool)),
        "young_share_by_month[node_mask]": lambda: turnover.young_share_by_month(net, rep, months(), 90, node_mask=np.ones(net.n_nodes, bool)),
    }
    public = [name for name, fn in inspect.getmembers(turnover, inspect.isfunction)
              if not name.startswith("_") and fn.__module__ == turnover.__name__
              and list(inspect.signature(fn).parameters)[:1] == ["net"]]
    assert sorted(public) == sorted({name.split("[")[0] for name in calls}), \
        "add a refusal call here for every function of turnover.py that takes a net"
    for name, call in calls.items():
        with pytest.raises(ValueError, match="D-15"):
            call()
    ok = build(aging=None)  # the same calls on an aging-free network run
    turnover.monthly_top(ok, months(), "new", top=2)


def test_refuse_aging_family_stage():
    """The family functions of rq2_growth/hub_families.py (plan 07-14) refuse a net grown with aging too, whatever they are given."""
    import hub_families
    net = build(aging=("exp", 30.0))
    rep = events.replay(net, sec(2023, 1, 1), END)
    mask = np.ones(net.n_nodes, bool)
    calls = {
        "turnover_rows": lambda: hub_families.turnover_rows(net, "v", "Llama", mask),
        "young_rows": lambda: hub_families.young_rows(net, rep, "v", "Llama", mask),
        "mover_rows": lambda: hub_families.mover_rows(net, rep, END, "v", "Llama", mask),
        "left_out": lambda: hub_families.left_out(net, rep, END, mask),
        "family_masks": lambda: hub_families.family_masks(net),
    }
    public = [name for name, fn in inspect.getmembers(hub_families, inspect.isfunction)
              if not name.startswith("_") and fn.__module__ == hub_families.__name__
              and list(inspect.signature(fn).parameters)[:1] == ["net"]]
    assert sorted(public) == sorted(calls), "add a refusal call here for every function of hub_families.py that takes a net"
    for name, call in calls.items():
        with pytest.raises(ValueError, match="D-15"):
            call()


# ================================================================ plan 07-12: young share, first movers, trajectories
DAY = 86400


def hit_net(parent_dates, edges):
    """A net from {parent: second} and [(parent, second of the child)]: one fresh child node per edge, dated at the edge second."""
    nodes = [(name, second, "Llama", "u", False) for name, second in parent_dates.items()]
    links = []
    for i, (parent, second) in enumerate(edges):
        nodes.append((f"k{i:02d}", second, "Llama", "u", False))
        links.append((parent, f"k{i:02d}", "finetune"))
    return sim_helpers.make_net(nodes, links)


def replayed(net):
    """The replay of a hand net over 2022 to the end of 2025 (a child outside it is not a hit)."""
    return events.replay(net, sec(2022, 1, 1), sec(2026, 1, 1))


LIMITS = (30, 90, 365)


@pytest.mark.parametrize("days", LIMITS)
@pytest.mark.parametrize("offset, young", ((0, False), (-1, True), (1, False)))
def test_young_share_boundary(days, offset, young):
    """A child at exactly `days` days after the parent is not a link to a young model, one second less is (AGE-02 adjacency)."""
    from rq2lib import turnover
    born = sec(2024, 1, 5)
    child = born + days * DAY + offset
    net = hit_net({"P": born}, [("P", child)])
    window = turnover.window_months("2024-01", "2025-03")
    got = turnover.young_share_by_month(net, replayed(net), window, days)
    month = int(np.flatnonzero(window == int(load.month_of(child)))[0])
    assert got["share"][month] == (1.0 if young else 0.0), (days, offset)
    assert got["hits"][month] == 1 and got["young"][month] == int(young)
    rest = np.delete(np.arange(len(window)), month)
    assert np.isnan(got["share"][rest]).all() and (got["hits"][rest] == 0).all()  # a month without hits has no share, never 0


def test_young_share_limits_nest():
    """In every month the share at 30 days is at most that at 90 days, which is at most that at 365; all equal the per-edge oracle."""
    from rq2lib import turnover
    parents = {"A": sec(2024, 1, 1), "B": sec(2024, 2, 20), "C": sec(2022, 12, 1), "D": sec(2023, 6, 1)}
    edges = [("B", sec(2024, 3, 11)), ("A", sec(2024, 3, 11)), ("D", sec(2024, 3, 13)), ("C", sec(2024, 3, 12)),
             ("A", sec(2024, 1, 20)), ("A", sec(2024, 5, 2)), ("D", sec(2024, 5, 3))]
    net = hit_net(parents, edges)
    window = turnover.window_months("2024-01", "2024-08")
    rep = replayed(net)
    previous = None
    for days in LIMITS:
        got = turnover.young_share_by_month(net, rep, window, days)
        for i, month in enumerate(window):
            lo = int(load.month_start_sec(int(month)))
            hi = int(load.month_start_sec(int(month) + 1))
            ages = [t - parents[p] for p, t in edges if lo <= t < hi and t > parents[p]]
            want = float(np.mean([a < days * DAY for a in ages])) if ages else float("nan")
            assert got["hits"][i] == len(ages)
            np.testing.assert_allclose(got["share"][i], want, equal_nan=True)
        if previous is not None:
            both = np.isfinite(previous) & np.isfinite(got["share"])
            assert (previous[both] <= got["share"][both] + 1e-12).all()
        previous = got["share"]
    march = turnover.young_share_by_month(net, rep, window, 30)["share"][2]
    assert march == pytest.approx(0.25)  # B (20 days) only of four hits


def test_young_share_counts_hits_only():
    """A child dated in the parent's own second is not a hit (the pool rule), so it is not counted as young or old."""
    from rq2lib import turnover
    born = sec(2024, 3, 5)
    net = hit_net({"P": born}, [("P", born), ("P", born + 10)])
    window = turnover.window_months("2024-03", "2024-03")
    got = turnover.young_share_by_month(net, replayed(net), window, 30)
    assert got["hits"][0] == 1 and got["young"][0] == 1


def test_young_share_months_must_be_consecutive():
    from rq2lib import turnover
    net = hit_net({"P": sec(2024, 1, 5)}, [("P", sec(2024, 2, 5))])
    with pytest.raises(ValueError, match="consecutive"):
        turnover.young_share_by_month(net, replayed(net), np.array([648, 650]), 30)
    with pytest.raises(ValueError, match="days"):
        turnover.young_share_by_month(net, replayed(net), turnover.window_months("2024-01", "2024-03"), 0)


# ---------------------------------------------------------------- first movers
FM_PARENTS = {"P1": sec(2023, 1, 15, 12), "P2": sec(2024, 6, 10), "P3": sec(2024, 3, 1), "P4": None, "P5": sec(2023, 2, 1),
              "U": None, "P6": sec(2024, 1, 1)}
FM_EDGES = [("P1", sec(2023, 6, 1)), ("P1", sec(2024, 1, 15, 11, 59, 59)), ("P1", sec(2024, 1, 15, 12)), ("P1", sec(2024, 9, 1)),
            ("P1", sec(2025, 2, 1)),
            ("P2", sec(2024, 7, 1)), ("P2", sec(2024, 8, 1)),
            ("P3", sec(2024, 2, 1)), ("P3", sec(2024, 4, 1)),  # P3 is dated after its first child: delayed, no upload month
            ("P4", sec(2024, 5, 1)),  # P4 is undated and has a child: delayed too
            ("P6", sec(2024, 12, 31, 23, 59, 59)), ("P6", sec(2025, 1, 1))]  # P6 turns 12 months old exactly at the window end


def fm_net():
    nodes = [(name, second, "Llama", "u", False) for name, second in FM_PARENTS.items()]
    links = []
    for i, (parent, second) in enumerate(FM_EDGES):
        nodes.append((f"k{i:02d}", second, "Llama", "u", False))
        links.append((parent, f"k{i:02d}", "finetune"))
    return sim_helpers.make_net(nodes, links)


def plus_twelve(second):
    """The same moment one calendar year later (python datetime, written here independently of the library)."""
    moment = datetime.fromtimestamp(second, timezone.utc)
    return int(moment.replace(year=moment.year + 1).timestamp())


def fm_oracle(net):
    """{node id: (upload month, final children, first-12-month children or None)} of every node with an upload month."""
    names = [f"k{i:02d}" for i in range(len(FM_EDGES))]
    when = {**{n: s for n, s in FM_PARENTS.items()}, **{n: e[1] for n, e in zip(names, FM_EDGES)}}
    first_child = {}
    for parent, second in FM_EDGES:
        first_child[parent] = min(first_child.get(parent, second), second)
    out = {}
    for name, second in when.items():
        if second is None or (name in first_child and second > first_child[name]) or second >= END:
            continue
        kids = [t for p, t in FM_EDGES if p == name]
        last = plus_twelve(second)
        out[name] = (int(load.month_of(second)), sum(1 for t in kids if t < END),
                     None if last > END else sum(1 for t in kids if t < last))
    return out


def test_first_twelve_months():
    """Children in the first 12 months and the final children equal a per-edge oracle; a model younger than 12 months gives NaN; delayed parents are absent and counted."""
    from rq2lib import turnover
    net = fm_net()
    frame = turnover.first_movers(net, replayed(net), END)
    assert list(frame.columns) == ["node", "upload_month", "final_children", "first_year_children"]
    want = fm_oracle(net)
    got = {str(net.ids[n]): (int(m), int(f), None if np.isnan(y) else int(y))
           for n, m, f, y in zip(frame["node"], frame["upload_month"], frame["final_children"], frame["first_year_children"])}
    assert got == want
    assert "P3" not in got and "P4" not in got and "U" not in got  # delayed or undated: no upload month
    assert got["P1"][1:] == (4, 2)  # the child at 12:00:00 sharp is not in the first 12 months, the one a second earlier is
    assert got["P2"][1] == 2 and got["P2"][2] is None  # born 2024-06: not yet 12 months old at the end
    assert got["P6"][1:] == (1, 1)  # exactly 12 months old at the end: old enough; the child at the end second is not counted
    assert got["P5"][1:] == (0, 0)
    assert frame.attrs["n_delayed"] == 2 and frame.attrs["n_undated"] == 1


def test_first_movers_leap_day_does_not_overflow():
    """A model uploaded on 29 February 12:00 has its 12 months end on 28 February 12:00 of the next year, not in March."""
    from rq2lib import turnover
    born = sec(2024, 2, 29, 12)
    net = hit_net({"P": born}, [("P", sec(2025, 2, 28, 11, 59, 59)), ("P", sec(2025, 2, 28, 12)), ("P", sec(2025, 3, 1))])
    frame = turnover.first_movers(net, events.replay(net, sec(2022, 1, 1), sec(2026, 1, 1)), sec(2026, 1, 1))
    row = frame[frame["node"] == int(net.index_of(np.array(["P"], dtype=object))[0])].iloc[0]
    assert row["final_children"] == 3 and row["first_year_children"] == 1
    plus = lambda start, months: int(turnover._plus_months(np.array([start]), months)[0])
    assert plus(sec(2023, 1, 31, 5), 1) == sec(2023, 2, 28, 5)  # 31 January plus a month: 28 February, same time of day
    assert plus(sec(2023, 11, 30, 7), 3) == sec(2024, 2, 29, 7)  # into a leap year: 29 February
    assert plus(sec(2024, 12, 31, 23, 59, 59), 12) == sec(2025, 12, 31, 23, 59, 59)


def test_trajectory_is_cumulative():
    """k_i(t) is non-decreasing, equals the oracle count at every month end, and its last value is the final children."""
    from rq2lib import turnover
    net = fm_net()
    nodes = net.index_of(np.array(["P1", "P2", "P6"], dtype=object))
    window = turnover.window_months("2023-01", "2024-12")
    traj = turnover.trajectories(net, nodes, window)
    assert traj.shape == (3, len(window))
    assert (np.diff(traj, axis=1) >= 0).all()
    for row, name in zip(traj, ("P1", "P2", "P6")):
        for j, month in enumerate(window):
            stop = int(load.month_start_sec(int(month) + 1))
            assert row[j] == sum(1 for p, t in FM_EDGES if p == name and t < stop), (name, int(month))
    frame = turnover.first_movers(net, replayed(net), END)
    final = dict(zip(frame["node"], frame["final_children"]))
    assert [int(r[-1]) for r in traj] == [int(final[n]) for n in nodes]
    with pytest.raises(ValueError, match="distinct"):
        turnover.trajectories(net, np.array([nodes[0], nodes[0]]), window)


# ================================================================ plan 07-14: a node mask for the family rows
def mask_of(net, names):
    """Bool per node of the net: True for the nodes whose id is in names."""
    return np.array([str(i) in names for i in net.ids], bool)


def test_node_mask_default_and_full_mask_change_nothing():
    """Without a mask, and with a mask of every node, monthly_top and young_share_by_month return what the pooled call returns."""
    from rq2lib import turnover
    net = build()
    full = np.ones(net.n_nodes, bool)
    for mode in turnover.MODES:
        want = lists_of(turnover.monthly_top(net, months(), mode, top=2))
        assert lists_of(turnover.monthly_top(net, months(), mode, top=2, node_mask=None)) == want
        assert lists_of(turnover.monthly_top(net, months(), mode, top=2, node_mask=full)) == want
    hits = hit_net({"P": sec(2024, 1, 5), "Q": sec(2023, 6, 1)}, [("P", sec(2024, 2, 5)), ("Q", sec(2024, 2, 6)), ("P", sec(2024, 3, 9))])
    rep = replayed(hits)
    window = turnover.window_months("2024-01", "2024-06")
    for days in LIMITS:
        base = turnover.young_share_by_month(hits, rep, window, days)
        for mask in (None, np.ones(hits.n_nodes, bool)):
            got = turnover.young_share_by_month(hits, rep, window, days, node_mask=mask)
            for key in base:
                np.testing.assert_array_equal(got[key], base[key])


@pytest.mark.parametrize("top", (1, 2))
def test_node_mask_top_equals_a_per_edge_oracle(top):
    """With a mask the list is the top among the masked nodes only: counts of the other nodes are not ranked, a month with fewer
    positive masked nodes than the list size has no list, and ties still go to the lower node index."""
    from rq2lib import turnover
    net = build()
    names = ("A", "C", "D", "E")
    mask = mask_of(net, names)
    for mode, which in (("new", 0), ("total", 1)):
        got = lists_of(turnover.monthly_top(net, months(), mode, top=top, node_mask=mask))
        want = []
        for i in range(5):
            counts = {n: c for n, c in oracle_counts(i)[which].items() if n in names}
            want.append(oracle_top(counts, top))
        assert got == want, (mode, top)
    # B is never listed under the mask, although it has the most children in several months
    assert all(t is None or 1 not in list(t) for t in turnover.monthly_top(net, months(), "new", top=2, node_mask=mask))


def test_node_mask_young_share_equals_a_per_edge_oracle():
    """The young share of a masked set of parents equals the per-edge python count over those parents' edges."""
    from rq2lib import turnover
    parents = {"A": sec(2024, 1, 1), "B": sec(2024, 2, 20), "C": sec(2022, 12, 1), "D": sec(2023, 6, 1)}
    edges = [("B", sec(2024, 3, 11)), ("A", sec(2024, 3, 11)), ("D", sec(2024, 3, 13)), ("C", sec(2024, 3, 12)),
             ("A", sec(2024, 1, 20)), ("A", sec(2024, 5, 2)), ("D", sec(2024, 5, 3)), ("B", sec(2024, 5, 4))]
    net = hit_net(parents, edges)
    rep = replayed(net)
    window = turnover.window_months("2024-01", "2024-08")
    chosen = ("B", "C", "D")
    mask = mask_of(net, chosen)
    for days in LIMITS:
        got = turnover.young_share_by_month(net, rep, window, days, node_mask=mask)
        for i, month in enumerate(window):
            lo, hi = int(load.month_start_sec(int(month))), int(load.month_start_sec(int(month) + 1))
            ages = [t - parents[p] for p, t in edges if p in chosen and lo <= t < hi and t > parents[p]]
            assert got["hits"][i] == len(ages)
            assert got["young"][i] == sum(1 for a in ages if a < days * DAY)
            np.testing.assert_allclose(got["share"][i], float(np.mean([a < days * DAY for a in ages])) if ages else float("nan"), equal_nan=True)


def test_node_mask_must_have_one_entry_per_node():
    """A mask of the wrong length is refused by both functions."""
    from rq2lib import turnover
    net = build()
    with pytest.raises(ValueError, match="node_mask"):
        turnover.monthly_top(net, months(), "new", top=2, node_mask=np.ones(net.n_nodes - 1, bool))
    hits = hit_net({"P": sec(2024, 1, 5)}, [("P", sec(2024, 2, 5))])
    with pytest.raises(ValueError, match="node_mask"):
        turnover.young_share_by_month(hits, replayed(hits), turnover.window_months("2024-01", "2024-03"), 30, node_mask=np.ones(5, bool))
