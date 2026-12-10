"""Tests of rq2lib.turnover, the monthly top-20 lists, their month-to-month overlap and the months models spend in them (AGE-02,
D-07, D-15), plan 07-02.

Every test builds a hand network (tests/sim_helpers.make_net) and compares the numpy functions with an oracle written in this file
from the plain edge list (a dictionary of counts, python sorting): the two rankings (new children in the month, all children
before the month), the tie order (node index), the first second of a month (a child in that second belongs to the new month and is
not yet in the total of the start-of-month list), a month with too few hubs (skipped, no overlap across it, NaN and never 0 when
no month has a list), and the refusal of a network grown with aging.

Run from the repo root after activating the venv:  python -m pytest tests/test_turnover.py
"""
import inspect
import math
from datetime import datetime, timezone

import numpy as np
import pytest

import sim_helpers


def sec(year, month, day=1, hour=0, minute=0, second=0):
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp())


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
    import load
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
    calls = {
        "monthly_counts": lambda: turnover.monthly_counts(net, int(months()[0])),
        "monthly_top": lambda: turnover.monthly_top(net, months(), "new", top=2),
        "turnover_of": lambda: turnover.turnover_of(net, "new", months=months(), top=2),
        "rank_of": lambda: turnover.rank_of(net, np.array([0]), int(months()[0]), "new"),
    }
    public = [name for name, fn in inspect.getmembers(turnover, inspect.isfunction)
              if not name.startswith("_") and fn.__module__ == turnover.__name__
              and list(inspect.signature(fn).parameters)[:1] == ["net"]]
    assert sorted(public) == sorted(calls), "add a refusal call here for every function of turnover.py that takes a net"
    for name, call in calls.items():
        with pytest.raises(ValueError, match="D-15"):
            call()
    ok = build(aging=None)  # the same calls on an aging-free network run
    turnover.monthly_top(ok, months(), "new", top=2)
