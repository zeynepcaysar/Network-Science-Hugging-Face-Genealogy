"""WR-04 (marked `data`; AGE-01): the window start of the networks that aging_spread.py and aging_beta.py grow is the real reading's.

aging_spread.read_network and aging_beta.measure_network take the window of a simulated network from events.family_window(net) (the month of
its first dated event, as the real reading takes it from the full pooled network), and the real readings take it from
fitness_real.window(). The two sources are not the same call, so a change in the simulator or in the window rule could make a null
network read other months than the real network without any table showing it. This test grows the first network of aging_spread (kernel row
joint, seed 501) and the first of aging_beta (candidate M3, seed 601) on each version with the committed aging parameter files, at the
simulator's default step, and asserts that the month of events.family_window of each is the month of fitness_real.window() (month 642)
on all three versions. The window source of the stages is not changed.

Run from the repo root after activating the venv (about 3 to 5 minutes, six networks):  python -m pytest tests/test_null_window_real.py -m data -q -rA
"""
import pytest

import load
from rq2lib import aging_sim, events, fitness_real, params

pytestmark = pytest.mark.data

VERSIONS = ("full", "no_swarm", "quant_collapsed")
REAL_MONTH = 642  # the month index of the window start, measured on the real network: the same on all three versions


@pytest.fixture(scope="module")
def real_month():
    return int(load.month_of(fitness_real.window()[0]))


def test_real_window_month(real_month):
    """The reading of the real network starts in month 642."""
    assert real_month == REAL_MONTH


@pytest.mark.parametrize("version", VERSIONS)
def test_null_window_matches_real(version, real_month):
    """The first null network of aging_spread and the first network of aging_beta start in the month of the real window, month 642."""
    import aging_beta
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    point = aging_sim.aging_point(version, "joint")
    null = aging_sim.simulate_aged(schedule, point, None, (aging_sim.NULL_STREAM, version, "joint", aging_sim.NULL_SEEDS[0]))
    got = {"aging_spread null network": int(load.month_of(events.family_window(null)[0]))}
    del null
    grown, _ = aging_beta.grow_network(schedule, version, "M3", aging_beta.SEEDS[0])
    got["aging_beta network"] = int(load.month_of(events.family_window(grown)[0]))
    assert got == {"aging_spread null network": real_month, "aging_beta network": real_month}, (version, got)
    assert real_month == REAL_MONTH
