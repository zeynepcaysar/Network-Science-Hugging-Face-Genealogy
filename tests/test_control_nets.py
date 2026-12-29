"""Tests of rq2lib.control_nets, the aging-free control networks of D-04 (M0, M1, M2 at the measured strength, gamma fitness without
attachment), plan 07-02.

The module fixture builds the dataset of tests/kernel_fixture.py with a params and a fitness_params file per version
(tests/hubs_fixture.py) and points the loader and the results folder at them. The tests check which settings each control takes from
those files (the primary kernel offset, the pooled lognormal sigma, a gamma shape equal to the offset), that no control carries
aging, that the stream label and the seed range are the ones the plan fixes and are disjoint from every other stage's seeds, and
that the same call gives the same network.

Run from the repo root after activating the venv:  python -m pytest tests/test_control_nets.py
"""
import numpy as np
import pytest

import hubs_fixture

VERSIONS = ("full", "no_swarm", "quant_collapsed")
OTHER_STAGE_SEEDS = set(range(1, 21)) | set(range(101, 111)) | set(range(201, 211)) | set(range(301, 311)) | set(range(401, 411))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data, results, expected = hubs_fixture.build(tmp_path_factory.mktemp("control_nets"))
    return data, results, expected


@pytest.fixture
def env(built, monkeypatch):
    """The loader at the fixture data and the results folder at the fixture's params files."""
    import load
    data, results, expected = built
    monkeypatch.setattr(load, "DATA", data)
    monkeypatch.setenv("HFG_RESULTS", str(results))
    return expected


def schedule_of(version):
    import load
    from rq2lib import params
    return load.arrivals_like(load.load_net(version, families=params.FAMILIES))


# ---------------------------------------------------------------- constants
def test_controls_and_seed_range():
    """Four controls, M1 is the popularity-only one, 20 seeds 701 to 720 that no other stage uses, a label no other stage uses."""
    from rq2lib import control_nets
    assert control_nets.CONTROLS == ("M0", "M1", "M2_measured", "gamma")
    assert control_nets.POPULARITY_ONLY == "M1" and control_nets.POPULARITY_ONLY in control_nets.CONTROLS
    assert control_nets.N_SEEDS == 20 and tuple(control_nets.CONTROL_SEEDS) == tuple(range(701, 721))
    assert not OTHER_STAGE_SEEDS & set(control_nets.CONTROL_SEEDS)
    assert control_nets.STREAM == "aging_control"
    assert "sigma = 1" in control_nets.__doc__ and "07-10" in control_nets.__doc__  # the sigma = 1 control is plan 07-10's (D-13)


# ---------------------------------------------------------------- settings
@pytest.mark.parametrize("version", VERSIONS)
def test_control_settings(env, version):
    """M1 uses the primary row's a, M2 the pooled lognormal sigma of fitness_params, gamma a shape equal to a (D-04)."""
    from rq2lib import control_nets
    got = control_nets.control_settings(version)
    assert got["a"] == pytest.approx(env["primary_a"][version], rel=1e-7)
    assert got["sigma"] == pytest.approx(env["sigma"][version], rel=1e-6)
    assert got["shape"] == got["a"]


def test_control_settings_missing_file_is_refused(env, monkeypatch, tmp_path):
    """No params file: the reader's FileNotFoundError names the stage to run; nothing is guessed."""
    from rq2lib import control_nets
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError):
        control_nets.control_settings("no_swarm")


# ---------------------------------------------------------------- the networks
@pytest.mark.parametrize("name", ("M0", "M1", "M2_measured", "gamma"))
def test_control_carries_no_aging(env, name):
    """Every control is a network without aging (meta aging None), with the node and edge count of the schedule's net."""
    import load
    from rq2lib import control_nets, heldout, params
    schedule = schedule_of("no_swarm")
    net = control_nets.simulate_control(schedule, name, "no_swarm", 701)
    assert net.meta["source"] == "sim" and net.meta["aging"] is None
    heldout.refuse_aging(net)  # the guard accepts every control
    real = load.load_net("no_swarm", families=params.FAMILIES)
    assert net.n_nodes == real.n_nodes and net.n_edges == real.n_edges


def test_control_rules_and_parameters(env):
    """M0 has no parameter, M1 and M2 the primary a, M2 the lognormal sigma, gamma beta 0 with a per-node fitness of mean 1."""
    from rq2lib import control_nets
    schedule = schedule_of("no_swarm")
    a, sigma = env["primary_a"]["no_swarm"], env["sigma"]["no_swarm"]
    m0 = control_nets.simulate_control(schedule, "M0", "no_swarm", 701)
    assert m0.meta["rule"] == "M0" and m0.meta["beta"] == 0.0 and m0.meta["eta"] is None
    m1 = control_nets.simulate_control(schedule, "M1", "no_swarm", 701)
    assert m1.meta["rule"] == "M1" and m1.meta["a"] == pytest.approx(a, rel=1e-7) and m1.meta["beta"] == 1.0 and m1.meta["eta"] is None
    m2 = control_nets.simulate_control(schedule, "M2_measured", "no_swarm", 701)
    assert m2.meta["rule"] == "M2" and m2.meta["a"] == pytest.approx(a, rel=1e-7)
    assert m2.meta["eta"][0] == "lognormal" and m2.meta["eta"][1] == pytest.approx(sigma, rel=1e-6)
    gamma = control_nets.simulate_control(schedule, "gamma", "no_swarm", 701)
    assert gamma.meta["beta"] == 0.0 and gamma.meta["a"] == pytest.approx(a, rel=1e-7)
    eta = gamma.nodes["eta"].to_numpy(float)
    assert eta.min() > 0 and abs(eta.mean() - 1.0) < 0.1  # gamma with mean 1 (shape a is small, so the mean is noisy: loose bound)


def test_stream_label_and_reproducibility(env):
    """The network of a seed is the load.simulate network under the stream ('aging_control', version, name, seed); a rerun is identical."""
    import load
    from rq2lib import control_nets
    schedule = schedule_of("no_swarm")
    a = env["primary_a"]["no_swarm"]
    direct = load.simulate(schedule, "M1", a=a, seed=("aging_control", "no_swarm", "M1", 701))
    via = control_nets.simulate_control(schedule, "M1", "no_swarm", 701)
    again = control_nets.simulate_control(schedule, "M1", "no_swarm", 701)
    other = control_nets.simulate_control(schedule, "M1", "no_swarm", 702)
    np.testing.assert_array_equal(via.parent, direct.parent)
    np.testing.assert_array_equal(via.child, direct.child)
    np.testing.assert_array_equal(via.parent, again.parent)
    assert not np.array_equal(via.parent, other.parent)
    assert via.meta["seed"] == ("aging_control", "no_swarm", "M1", 701)


def test_unknown_control_is_refused(env):
    """A name outside CONTROLS raises ValueError naming the controls (the sigma = 1 control is not here: plan 07-10 adds it)."""
    from rq2lib import control_nets
    schedule = schedule_of("no_swarm")
    with pytest.raises(ValueError, match="control"):
        control_nets.simulate_control(schedule, "M3", "no_swarm", 701)
    with pytest.raises(ValueError, match="control"):
        control_nets.simulate_control(schedule, "M2_sigma1", "no_swarm", 701)


def test_gamma_draws_that_underflow_are_floored(env, monkeypatch):
    """With a tiny shape (quant_collapsed has a = 0.023) a gamma draw can underflow to exactly 0; the control floors it at the
    smallest positive float instead of failing, because a weight of 2e-308 and a weight of 0 give the same draws."""
    from rq2lib import control_nets, fitness_sim
    schedule = schedule_of("no_swarm")
    n = schedule.n_nodes
    planted = np.ones(n)
    planted[[3, 11]] = 0.0  # what a shape of 0.023 gives for about 4 in 100 million draws
    monkeypatch.setattr(fitness_sim, "gamma_eta", lambda sched, shape, labels: planted.copy())
    net = control_nets.simulate_control(schedule, "gamma", "no_swarm", 701)
    eta = net.nodes["eta"].to_numpy(float)
    assert eta.min() > 0 and (eta[planted == 1.0] == 1.0).all()
    assert net.meta["aging"] is None
