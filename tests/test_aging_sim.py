"""Tests for rq2_growth/rq2lib/aging_sim.py, the networks grown with the measured aging and the sigma rule of D-05 (plan 07-05).

The rule for a spread that is too small to plant is fixed here before the first real run and must not move afterwards: a spread is
plantable when its phi fit converged and its lognormal sigma is at least SIGMA_PLANT_MIN = 0.05 (far below the weakest fitness
that Phase 6's power rows planted, 0.25, so a smaller planted sigma would test nothing). For the D-06 networks a spread that is
not plantable falls back to the pooled Phase 6 sigma of the version with the source recorded; for the D-14 candidates there is no
fallback. The tests write small parameter files into a temporary HFG_RESULTS folder, check the constants and the three seed
ranges (disjoint from each other, from the seeds of the earlier stages and from the control seeds of plan 07-02), and grow small
networks on a synthetic bursty schedule to see what simulate_aged puts into meta and nodes.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_sim.py
"""
import math

import numpy as np
import pytest

import load
from sim_helpers import bursty_schedule
from test_aging_fitness import make_row
from test_aging_params import EDGES, VALUES, make_rows
from test_fitness_params import make_row as make_fitness_row

VERSION = "no_swarm"
EARLIER = set(range(1, 21)) | set(range(101, 111)) | set(range(201, 211)) | set(range(301, 311))  # written independently of the module
CONTROL_SEEDS = set(range(701, 721))


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder with a valid aging_params file and a fitness_params file of the version."""
    from rq2lib import aging_params, fitness_params
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    aging_params.write_aging_params(aging_params.aging_params_frame(make_rows(VERSION)), VERSION)
    rows = [make_fitness_row(group, VERSION, phi=0.05) for group in fitness_params.GROUPS]
    fitness_params.write_fitness_params(fitness_params.fitness_params_frame(rows), VERSION)
    return tmp_path


def write_spread(phi, converged=True, fit="beta1"):
    """Write an aging_fitness.csv of the version with one pooled row of the given phi and convergence for the fit."""
    from rq2lib import aging_fitness
    rows = [make_row(VERSION, "pooled", f, phi=phi if f == fit else 0.2, phi_converged=converged if f == fit else True)
            for f in ("joint", "beta1")]
    aging_fitness.write_spread(aging_fitness.spread_frame(rows))


# ---------------------------------------------------------------- constants
def test_constants_are_pinned():
    """SIGMA_PLANT_MIN is 0.05 and the three seed ranges are the ones the plan fixes."""
    from rq2lib import aging_sim
    assert aging_sim.SIGMA_PLANT_MIN == 0.05
    assert tuple(aging_sim.RULE_SEEDS) == tuple(range(401, 411))
    assert tuple(aging_sim.NULL_SEEDS) == tuple(range(501, 521))
    assert tuple(aging_sim.BETA_SEEDS) == tuple(range(601, 611))
    assert set(aging_sim.RESERVED_SEEDS) == EARLIER
    assert "0.05" in aging_sim.__doc__ and "0.25" in aging_sim.__doc__  # the module states the rule and why


def test_seed_ranges_disjoint():
    """RULE_SEEDS, NULL_SEEDS and BETA_SEEDS share no seed with each other, with RESERVED_SEEDS or with the control seeds of 07-02."""
    from rq2lib import aging_sim, control_nets
    ranges = [set(aging_sim.RULE_SEEDS), set(aging_sim.NULL_SEEDS), set(aging_sim.BETA_SEEDS)]
    for i, one in enumerate(ranges):
        assert one and not one & set(aging_sim.RESERVED_SEEDS) and not one & CONTROL_SEEDS
        assert not one & set(control_nets.CONTROL_SEEDS)
        for other in ranges[i + 1:]:
            assert not one & other
    assert len(aging_sim.NULL_SEEDS) == 20 and len(aging_sim.RULE_SEEDS) == 10 and len(aging_sim.BETA_SEEDS) == 10


# ---------------------------------------------------------------- the point of a fit
def test_aging_point_reads_the_committed_rows(results):
    """aging_point gives a, beta, the plain spec and the point id of the rows of one fit of the parameter file."""
    from rq2lib import aging_params, aging_sim
    frame = aging_params.read_aging_params(VERSION)
    for fit, a, beta in (("joint", 0.9, 1.26), ("beta1", 0.55, 1.0)):
        point = aging_sim.aging_point(VERSION, fit)
        rows = aging_params.fit_rows(frame, fit)
        assert (point["a"], point["beta"]) == (a, beta)
        assert point["spec"] == ("piecewise", EDGES, VALUES)
        assert point["point_id"] == aging_params.point_id(rows) and point["fit"] == fit and point["version"] == VERSION
    with pytest.raises(ValueError, match="fit"):
        aging_sim.aging_point(VERSION, "other")


# ---------------------------------------------------------------- the sigma rule
@pytest.mark.parametrize("phi,converged,plantable", [
    (math.expm1(0.05 ** 2) * 1.0001, True, True),    # sigma just above the limit
    (math.expm1(0.05 ** 2) * 0.9999, True, False),   # sigma just below it
    (0.0, True, False),                               # no overdispersion at all
    (0.09, False, False),                             # a phi fit that did not converge
    (0.09, True, True),
    (float("nan"), True, False),
])
def test_sigma_rule(results, phi, converged, plantable):
    """Plantable at 0.05 and above with a converged phi fit; None otherwise; rule_test_sigma then gives the Phase 6 sigma and says so."""
    from rq2lib import aging_sim
    write_spread(phi, converged)
    sigma = aging_sim.spread_sigma(VERSION, "beta1")
    if plantable:
        assert sigma == pytest.approx(math.sqrt(math.log1p(phi)), rel=1e-6) and sigma >= aging_sim.SIGMA_PLANT_MIN
        got, source = aging_sim.rule_test_sigma(VERSION)
        assert source == "aging_fitness" and got == pytest.approx(sigma, rel=1e-12)
    else:
        assert sigma is None
        got, source = aging_sim.rule_test_sigma(VERSION)
        assert source == "fitness_params" and got == pytest.approx(math.sqrt(math.log1p(0.05)), rel=1e-6)  # the pooled Phase 6 row


def test_sigma_rule_reads_the_fit_asked_for(results):
    """spread_sigma reads the row of the fit it is asked for; the D-06 rule test takes the beta = 1 row, M3's spread."""
    from rq2lib import aging_sim
    write_spread(0.09, True, fit="beta1")  # joint gets phi 0.2
    assert aging_sim.spread_sigma(VERSION, "beta1") == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-6)
    assert aging_sim.spread_sigma(VERSION, "joint") == pytest.approx(math.sqrt(math.log1p(0.2)), rel=1e-6)
    assert aging_sim.rule_test_sigma(VERSION)[0] == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-6)


def test_missing_spread_file_names_the_stage(results):
    """Without aging_fitness.csv the sigma functions raise FileNotFoundError naming the stage (nothing is guessed)."""
    from rq2lib import aging_sim
    with pytest.raises(FileNotFoundError, match="aging_spread"):
        aging_sim.spread_sigma(VERSION, "beta1")
    with pytest.raises(FileNotFoundError, match="aging_spread"):
        aging_sim.rule_test_sigma(VERSION)


# ---------------------------------------------------------------- simulate_aged
def small_schedule():
    return bursty_schedule(500, n_roots=5, months=12, burst_share=0.2)


def test_simulate_aged(results):
    """meta["aging"] holds the spec; with a sigma the nodes carry eta, without they do not; beta 1 with a sigma is rule M3; same labels, same network."""
    from rq2lib import aging_sim
    schedule = small_schedule()
    joint, beta1 = aging_sim.aging_point(VERSION, "joint"), aging_sim.aging_point(VERSION, "beta1")
    labels = ("aging_sim_test", 1)
    with_eta = aging_sim.simulate_aged(schedule, beta1, 0.3, labels)
    assert with_eta.meta["aging"] == beta1["spec"] and with_eta.meta["rule"] == "M3" and with_eta.meta["beta"] == 1.0
    assert with_eta.meta["a"] == beta1["a"] and with_eta.meta["eta"] == ("lognormal", 0.3) and "eta" in with_eta.nodes.columns
    plain = aging_sim.simulate_aged(schedule, beta1, None, labels)
    assert plain.meta["aging"] == beta1["spec"] and plain.meta["eta"] is None and "eta" not in plain.nodes.columns
    assert plain.meta["rule"] != "M3" and plain.meta["beta"] == 1.0
    general = aging_sim.simulate_aged(schedule, joint, 0.3, labels)  # beta is not 1: the general form, eta from the sigma
    assert general.meta["rule"] != "M3" and general.meta["beta"] == 1.26 and general.meta["eta"] == ("lognormal", 0.3)
    assert general.meta["aging"] == joint["spec"]
    again = aging_sim.simulate_aged(schedule, joint, 0.3, labels)
    np.testing.assert_array_equal(again.parent, general.parent)
    np.testing.assert_array_equal(again.child, general.child)
    other = aging_sim.simulate_aged(schedule, joint, 0.3, ("aging_sim_test", 2))
    assert not np.array_equal(other.parent, general.parent)


def test_simulate_aged_refuses_a_bad_sigma(results):
    """A sigma that is not a positive number is refused before anything is grown."""
    from rq2lib import aging_sim
    beta1 = aging_sim.aging_point(VERSION, "beta1")
    for bad in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="sigma"):
            aging_sim.simulate_aged(small_schedule(), beta1, bad, ("aging_sim_test", 3))
