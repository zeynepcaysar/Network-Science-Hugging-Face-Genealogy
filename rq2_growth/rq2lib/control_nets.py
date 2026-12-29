"""The control networks of Phase 7 (D-04): networks grown on a version's own arrival schedule without aging, which the real data are read
against. They answer the question "what would this statistic look like if there were no aging?" for turnover (plan 07-02), for the
aging curve (plan 07-09) and for the young share and first movers (plan 07-12).

Four controls, 20 seeds each (CONTROL_SEEDS 701 to 720), each with its own stream ("aging_control", version, name, seed):

    M0           uniform attachment, no parameter
    M1           popularity only (Price: weight k + a, beta = 1), a = the offset of the version's primary kernel row; the
                 popularity-only reference of D-09 (POPULARITY_ONLY)
    M2_measured  popularity plus fitness: weight eta (k + a), eta lognormal with the sigma of the pooled row of fitness_params
    gamma        gamma fitness without attachment (beta = 0), shape = the same a, scale 1 / a (mean 1): the Polya-Lundberg process,
                 which can look like attachment with decay (rq2lib.fitness_sim.gamma_eta). A draw that underflows to 0 (about one in
                 25 million at the quant_collapsed shape 0.023) is raised to SMALLEST_ETA: a weight of 2e-308 and a weight of 0
                 give the same draws, and load.simulate refuses an eta of 0.

The fifth control of D-04, M2 at sigma = 1, is on the cut list (D-13) and was added by plan 07-10 as simulate_sigma1, not as a
member of CONTROLS: the stages of plans 07-02 and 07-09 read the four, and only rq2_growth/aging_checks.py reads the fifth
(stream name M2_sigma1, seeds 701 to 720, the version's primary a, lognormal sigma 1). None of the controls carries aging
(meta["aging"] is None), so rq2lib.turnover reads them; fitness_sim.CELL_SPECS is not touched (it orders the committed
fitness_recovery outputs).

    settings = control_nets.control_settings("no_swarm")                         # {"a": ..., "sigma": ..., "shape": ...}
    schedule = load.arrivals_like(load.load_net("no_swarm", families=params.FAMILIES))
    net = control_nets.simulate_control(schedule, "M2_measured", "no_swarm", control_nets.CONTROL_SEEDS[0])
    fifth = control_nets.simulate_sigma1(schedule, "no_swarm", control_nets.CONTROL_SEEDS[0])      # M2 at sigma = 1 (plan 07-10)
"""
import numpy as np

import load
from rq2lib import fitness_params, fitness_sim, params

CONTROLS = ("M0", "M1", "M2_measured", "gamma")
POPULARITY_ONLY = "M1"                     # D-09: the reference of the first-mover comparison
N_SEEDS = 20                               # seeds of every control (D-04)
CONTROL_SEEDS = tuple(range(701, 721))     # disjoint from the seeds of every other stage (1-20, 101-110, 201-210, 301-310, 401-410)
STREAM = "aging_control"                   # first label of every control stream; no other stage uses it
SIGMA1_NAME = "M2_sigma1"                  # the fifth control of D-04 (plan 07-10, cut list): its stream name
SIGMA1 = 1.0                               # lognormal sigma of its fitness, a strength well above the measured 0.2 to 0.25
SMALLEST_ETA = float(np.finfo(np.float64).tiny)  # floor of a gamma fitness draw: with shape 0.023 about 4 in 100 million draws underflow to 0, which load.simulate refuses


def control_settings(version):
    """{"a", "sigma", "shape"} of a version: the primary kernel row's offset a, the pooled lognormal sigma of fitness_params, and the
    gamma shape, which is the same a (D-04). FileNotFoundError (naming the stage to run) when a file is missing, ValueError for a
    value that cannot drive a network."""
    a = float(params.primary_row(version)["a"])
    pooled = fitness_params.read_fitness_params(version).query("group == 'pooled'")
    if len(pooled) != 1:
        raise ValueError(f"fitness_params_{version} has {len(pooled)} pooled rows, expected exactly 1")
    sigma = float(pooled["lognormal_sigma"].iloc[0])
    if not (np.isfinite(a) and a > 0 and np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"{version}: the controls need a > 0 and a lognormal sigma > 0, got a = {a} and sigma = {sigma}")
    return {"a": a, "sigma": sigma, "shape": a}


def simulate_control(schedule, name, version, seed, settings=None):
    """The network of one control and seed on a schedule (load.arrivals_like of the version's net), grown without aging.

    The stream is the label tuple ("aging_control", version, name, seed), so the same call gives the same network. settings is the
    dict of control_settings(version), read from the results files when not given.
    """
    if name not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, not {name!r}")
    settings = control_settings(version) if settings is None else settings
    labels = (STREAM, version, name, int(seed))
    a = settings["a"]
    if name == "M0":
        return load.simulate(schedule, "M0", seed=labels)
    if name == "M1":
        return load.simulate(schedule, "M1", a=a, seed=labels)
    if name == "M2_measured":
        return load.simulate(schedule, "M2", a=a, eta=("lognormal", settings["sigma"]), seed=labels)
    eta = np.maximum(fitness_sim.gamma_eta(schedule, settings["shape"], labels), SMALLEST_ETA)
    return load.simulate(schedule, None, a=a, beta=0.0, eta=eta, seed=labels)


def simulate_sigma1(schedule, version, seed, settings=None):
    """The network of the fifth control (M2 at lognormal sigma SIGMA1, the version's primary a) for a seed, grown without aging.

    The stream is the label tuple ("aging_control", version, "M2_sigma1", seed). settings is the dict of control_settings(version),
    read from the results files when not given; only its a is used.
    """
    settings = control_settings(version) if settings is None else settings
    return load.simulate(schedule, "M2", a=settings["a"], eta=("lognormal", SIGMA1), seed=(STREAM, version, SIGMA1_NAME, int(seed)))
