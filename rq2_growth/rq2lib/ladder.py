"""The rungs of the growth-model ladder, grown from the committed parameter files (MODEL-01, MODEL-02; D-01, D-04).

A rung is a rule of load.simulate with the parameters that were measured on the real network and no parameter chosen here. Plan 08-01
defines three; plan 08-04 adds the others to the same table (RUNGS):

    M0   uniform attachment, no parameter
    M1   popularity only (Price: weight k + a, beta = 1), a = the offset of the version's primary kernel row
    M2   popularity plus fitness: weight eta (k + a), eta lognormal with the sigma of the pooled row of fitness_params

The parameters of M1 and M2 are the ones of Phase 7's control networks (rq2lib.control_nets.control_settings), with beta fixed at 1 and the
a that was measured with beta free, as the controls do (D-04). A network is the pooled four-family network of a version, grown on the
observed arrival schedule of that network (load.arrivals_like); a schedule holds the roots and the slots, never which real node a slot
attached to, so the links of the real network do not enter a rung.

This module grows networks and knows no validation statistic, no rule that scores them and no replicate file: it imports none of
rq2lib.validation, validation_rule, ladder_runs, turnover, sim_stats, hubs or first_movers (a rung cannot be chosen from a score).

    spec = ladder.settings("no_swarm", "pooled", "M2")       # {"rung", "rule", "a", "beta", "eta", "aging", "sigma", "source"}
    schedule = ladder.schedule_of("no_swarm", "pooled")
    labels = ladder.labels("ladder", "no_swarm", "pooled", "M2", ladder.POOLED_SEEDS[0])
    net = ladder.grow(schedule, spec, labels)                  # a load.Net; the stream is its label tuple, so a rerun is identical
"""
import load
from rq2lib import control_nets, params

RUNGS = {"M0": {"rule": "M0", "beta": 0.0, "popularity": False, "fitness": False},   # the table that plan 08-04 extends
         "M1": {"rule": "M1", "beta": 1.0, "popularity": True, "fitness": False},
         "M2": {"rule": "M2", "beta": 1.0, "popularity": True, "fitness": True}}
GROUPS = ("pooled",)                               # D-04: one pooled four-family network per seed
POOLED_SEEDS = tuple(range(1001, 1101))            # 100 networks per rung and version; disjoint from every range of Phases 3 to 7 (1 to 720)
STREAM = "ladder"                                  # first label of every stream of this phase; no earlier stage uses it
SPEC_KEYS = ("rung", "rule", "a", "beta", "eta", "aging", "sigma", "source")   # the keys of settings(), and of a spec given to ladder_runs.make_task
GENERAL_RULES = (None, "M1p")                      # the rules of load.simulate that take beta as an argument


def settings(version, group, rung):
    """The dict that grow() takes for a rung on a version: SPEC_KEYS, with `source` naming the file and row each value came from.

    ValueError for a version, group or rung that is not defined here (the message names it); FileNotFoundError, naming the stage to run,
    when a parameter file is missing. M0 reads no file; M1 and M2 read params_{version}.csv and fitness_params_{version}.csv.
    """
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    if rung not in RUNGS:
        raise ValueError(f"rung {rung!r} is not defined in ladder.py; the rungs are {tuple(RUNGS)}")
    row = RUNGS[rung]
    spec = {"rung": rung, "rule": row["rule"], "a": None, "beta": row["beta"], "eta": None, "aging": None, "sigma": None, "source": {}}
    if row["popularity"]:
        got = control_nets.control_settings(version)
        spec["a"] = float(got["a"])
        spec["source"]["a"] = f"params_{version}.csv, the primary row (column a), beta fixed at 1"
        if row["fitness"]:
            spec["sigma"] = float(got["sigma"])
            spec["eta"] = ("lognormal", spec["sigma"])
            spec["source"]["sigma"] = f"fitness_params_{version}.csv, the pooled row (column lognormal_sigma)"
    return spec


def schedule_of(version, group):
    """The arrival schedule of a group on a version: load.arrivals_like of the pooled four-family network (D-04)."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    return load.arrivals_like(load.load_net(version, families=params.FAMILIES))


def labels(block, version, group, rung, seed):
    """The label tuple of one stream: (STREAM, block, version, group, rung, seed), so two keys that differ anywhere give different streams."""
    return (STREAM, str(block), str(version), str(group), str(rung), int(seed))


def grow(schedule, spec, labels, step=load.SIM_STEP):
    """The Net that one spec gives on a schedule under a label tuple: a load.simulate call, nothing else.

    spec is a dict of SPEC_KEYS (settings() or a spec of a later plan); a key that the rule does not take (a for M0, beta for a named
    rule) is not passed on, because load.simulate refuses it. The same schedule, spec, labels and step give the same arrays on every run.
    """
    kwargs = {}
    if spec["a"] is not None:
        kwargs["a"] = spec["a"]
    if spec["rule"] in GENERAL_RULES:
        kwargs["beta"] = spec["beta"]
    if spec["eta"] is not None:
        kwargs["eta"] = tuple(spec["eta"])
    if spec["aging"] is not None:
        kwargs["aging"] = spec["aging"]
    return load.simulate(schedule, spec["rule"], step=step, seed=tuple(labels), **kwargs)
