"""The rungs of the growth-model ladder, grown from the committed parameter files (MODEL-01, MODEL-02; D-01, D-03, D-04, D-05).

A rung is a rule of load.simulate with the parameters that were measured on the real network and no parameter chosen here. Seven rungs (RUNGS):

    M0      uniform attachment, no parameter
    M1      popularity only (Price: weight k + a, beta = 1), a = the offset fitted with beta held at 1
    M1p     M1' (D-03): weight (k + a)^beta at the measured headline beta of that row (about 1.01 in the pooled group, further from 1 in the families), with the row's a;
            the joint-fit beta is never used without its curve
    M2      popularity plus fitness: weight eta (k + a) with the a of M1, eta lognormal with the sigma that is read under that kernel
    M3      M2 times aging: the beta = 1 fit of the aging files (a, 12- or 5-step curve) with the lognormal sigma of its fitness spread
    joint   the joint fit: its own a and beta (about 1.31 in the pooled group) with its curve, no fitness
    gamma   fitness without popularity (D-05): beta = 0, gamma fitness of shape a (mean 1), the Polya-Lundberg process of control_nets

The a of M1 and M2 was corrected on 2026-12-27, after the first score (finding CR-02 of the Phase 8 review). Until then both took the a of the headline kernel row, which was
fitted together with a free beta (1.00 to 1.22) and does not belong to a kernel with beta 1. Both now read the row m1_m2 of ladder_params.csv. earlier_settings() still gives
the settings from before the correction; only the step check (ladder_step.py), which was made with them and was not run again, uses it. gamma was left as it was: its shape is
the a of the headline row, as in the control of Phase 7 that D-05 names. That a too was fitted with the free beta, but no kernel (k + a) is grown from it here (beta = 0).

One optional rung (OPTIONAL_RUNGS) stands beside them: M1p_upper, M1' at the upper 95% limit of the group's measured beta with a fitted again at that beta
(rows m1p_upper of ladder_params.csv, written by rq2_growth/ladder_fixed_beta.py; plan 08-18, D-03). It is on the cut list of D-02: no required rung reads its rows. ladder_run.py
and ladder_table.py take it by default as soon as those rows are there (default_rungs), and it has no part in the verdict of D-07.

Groups (GROUPS, D-04): "pooled" is the four-family network of a version with the pooled parameters; each family is grown on its own real roots and
arrivals with its own kernel row, its own fitness spread and its own age curve on the grid that was measured for it (12 bins for Llama and Qwen,
5 bins for Mistral and Gemma; the 5-bin rows are marked wide in the source text). The pooled and the family sources, row by row:

    rung    pooled                                           family
    M0      none                                             none
    M1      ladder_params row m1_m2 (a)                      ladder_params row m1_m2 (a)
    M1p     params primary row (a, beta)                     params family row (a, beta)
    M2      ladder_params row m1_m2 (a, sigma)               ladder_params row m1_m2 (a, sigma)
    M3      aging_params beta1 and aging_fitness beta1       aging_groups beta1 and aging_spread_families beta1
    joint   aging_params joint                               aging_groups joint
    gamma   primary row a, beta 0                            family row a, beta 0

What the ladder may know: the arrival schedule of a group (the entry second of each root, the second, number of parents, author, swarm flag and type
codes of each slot: load.arrivals_like) and the committed parameter files of PARAM_FILES (fitness_params is opened by earlier_settings alone). It may not know a validation statistic, a real degree,
a per-model fitness, a replicate file or a score: this module imports none of rq2lib.validation, validation_rule, ladder_runs, turnover, sim_stats,
heldout, hubs or first_movers (tests/test_ladder_guard.py walks the imports, records every file that settings() opens and checks that two networks that
differ only in who the parents are give the same networks). The one thing a schedule takes from the links is the entry second of a delayed root: a
root created after its first child enters at that child's second. (Within a slot with several parents the type codes keep the order of the net's
edges, which sorts by time and then by parent; that changes only which edge carries which type, never a structure.) Fitness is drawn, for every
simulated network, from the fitted distribution (lognormal sigma, gamma shape) in the stream of that network; no per-model value is read.

This module grows networks and knows no replicate file, so a rung cannot be chosen from a score.

    spec = ladder.settings("no_swarm", "Mistral", "M3")        # {"rung", "rule", "a", "beta", "eta", "aging", "sigma", "source"}
    schedule = ladder.schedule_of("no_swarm", "Mistral")
    labels = ladder.labels("ladder", "no_swarm", "Mistral", "M3", ladder.FAMILY_SEEDS[0])
    net = ladder.grow(schedule, spec, labels)                  # a load.Net; the stream is its label tuple, so a rerun is identical
"""
import numpy as np

import load
from rq2lib import age_group_params, aging_sim, control_nets, fitness_params, fitness_sim, ladder_params, params

RUNG_ROWS = {"M0": {"rule": "M0", "beta": 0.0, "popularity": False, "fitness": False},   # the rungs that take their rule from a named shortcut
             "M1": {"rule": "M1", "beta": 1.0, "popularity": True, "fitness": False},
             "M2": {"rule": "M2", "beta": 1.0, "popularity": True, "fitness": True}}
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
OPTIONAL_RUNGS = ("M1p_upper",)                    # plan 08-18: never required (D-02, D-03); see default_rungs()
ALL_RUNGS = RUNGS + OPTIONAL_RUNGS
AGED_RUNGS = ("M3", "joint")                       # the rungs grown with aging: they are held to the decision of plan 08-05 (D-07)
RUNG_LABELS = {"M0": "M0 uniform", "M1": "M1 Price", "M1p": "M1' superlinear", "M2": "M2 fitness", "M3": "M3 fitness + aging",
               "joint": "joint fit (popularity + aging)", "gamma": "fitness without popularity", "M1p_upper": "M1' at the upper limit of beta"}
GROUPS = ("pooled",) + params.FAMILIES            # D-04: one pooled four-family network per seed, and one run per family
TRACER_RUNGS = ("M0", "M1", "M2")                  # what the stages of plan 08-01 grow and score by default; plans 08-06 and 08-08 widen them to RUNGS
TRACER_GROUPS = ("pooled",)
PARAM_FILES = ("params_{version}.csv", "fitness_params_{version}.csv", "aging_params_{version}.csv", "aging_fitness.csv", "aging_groups.csv",
               "aging_spread_families.csv", "ladder_params.csv")   # the only files that settings() and earlier_settings() open; {version}: each of load.VERSIONS
POOLED_SEEDS = tuple(range(1001, 1101))            # 100 networks per rung and version; disjoint from every range of Phases 3 to 7 (1 to 720)
FAMILY_SEEDS = tuple(range(1101, 1201))            # the family groups
FORECAST_SEEDS = tuple(range(1201, 1301))          # the forecast of the hold-out (plan 08-11)
HOLDOUT_SEEDS = tuple(range(1301, 1401))          # the fixed-time hold-out
STEP_SEEDS = tuple(range(1401, 1431))              # the batch-size check
LIMIT_SEEDS = tuple(range(1501, 1601))             # reserved for the check at the ends of the interval of beta, which was cut (plan 08-19); M1p_upper takes the seeds of its groups
ALPHA_SEEDS = tuple(range(1601, 1701))             # the tail diagnostics
PILOT_SEEDS = tuple(range(1901, 1907))             # the pilot runs that time a stage
STREAM = "ladder"                                  # first label of every stream of this phase; no earlier stage uses it
SPEC_KEYS = ("rung", "rule", "a", "beta", "eta", "aging", "sigma", "source")   # the keys of settings(), and of a spec given to ladder_runs.make_task
GENERAL_RULES = (None, "M1p")                      # the rules of load.simulate that take beta as an argument


def default_rungs():
    """The rungs that ladder_run.py and ladder_table.py take without --rungs: the seven required ones, and the optional one as soon as its rows are in results/rq2/ladder_params.csv."""
    return RUNGS + (OPTIONAL_RUNGS if ladder_params.has_upper() else ())


def _kernel(version, group):
    """(a, beta, where) of the free-beta headline kernel row of a group: the primary row (pooled) or the (group, all, headline, family) row."""
    row, where = ladder_params.kernel_row(version, group)
    a, beta = float(row["a"]), float(row["beta"])
    if not (bool(row["converged"]) and np.isfinite(a) and a > 0 and np.isfinite(beta)):
        raise ValueError(f"{where}: the {group} kernel needs a converged fit with a > 0 and a finite beta, got a = {a}, beta = {beta}, "
                         f"converged = {bool(row['converged'])}")
    return a, beta, where


def _lognormal_sigma(version, group):
    """(sigma, where) of the group's row of fitness_params_{version}.csv; ValueError when its phi fit did not converge or sigma is not > 0."""
    rows = fitness_params.read_fitness_params(version).query("group == @group")
    where = f"fitness_params_{version}.csv, the {group} row (column lognormal_sigma)"
    if len(rows) != 1:
        raise ValueError(f"fitness_params_{version}.csv has {len(rows)} rows for group {group!r}, expected exactly 1")
    sigma = float(rows["lognormal_sigma"].iloc[0])
    if not (bool(rows["phi_converged"].iloc[0]) and np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"{where}: needs a converged phi fit and sigma > 0, got sigma = {sigma}")
    return sigma, where


def _aging(version, group, rung):
    """(point, sigma, source dict) of an aged rung: the beta1 fit with its spread for M3, the joint fit without fitness for the joint rung."""
    fit = "beta1" if rung == "M3" else "joint"
    source = {}
    if group == "pooled":
        point = aging_sim.aging_point(version, fit)
        source["a"] = source["aging"] = f"aging_params_{version}.csv, group pooled, fit {fit} (point {point['point_id'][:8]})"
        sigma = None
        if rung == "M3":
            sigma = aging_sim.spread_sigma(version, "beta1")
            if sigma is None:
                raise ValueError(f"{version} pooled: rung M3 is refused: the pooled fitness spread under beta = 1 (aging_fitness.csv) cannot be planted "
                                 f"(phi fit not converged or sigma under {aging_sim.SIGMA_PLANT_MIN}); a network without fitness is not called M3")
            source["sigma"] = f"aging_fitness.csv, {version} pooled beta1 (column lognormal_sigma)"
        return point, sigma, source
    point = age_group_params.family_point(age_group_params.read_family_aging(), version, group, fit)
    wide = ", wide grid" if point["wide"] else ""
    source["a"] = source["aging"] = (f"aging_groups.csv, {version} {group} fit {fit}, grid {point['grid']}{wide} (point {point['point_id'][:8]})")
    sigma = None
    if rung == "M3":
        sigma = age_group_params.family_sigma(age_group_params.read_family_spread(), version, group, "beta1", point=point)
        source["sigma"] = f"aging_spread_families.csv, {version} {group} beta1 (column lognormal_sigma)"
    return point, sigma, source


def settings(version, group, rung):
    """The dict that grow() takes for a rung on a version and group: SPEC_KEYS, with `source` naming the file and row each value came from.

    ValueError for a version, group or rung that is not defined here (the message names it) and for a parameter that cannot drive a network
    (no converged kernel, a spread that cannot be planted: M3 is refused, never grown without fitness under the same name); FileNotFoundError,
    naming the stage to run, when a parameter file is missing. M0 reads no file. The files that are opened are those of PARAM_FILES.
    """
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    if rung not in ALL_RUNGS:
        raise ValueError(f"rung {rung!r} is not defined in ladder.py; the rungs are {ALL_RUNGS}")
    spec = {"rung": rung, "rule": None, "a": None, "beta": None, "eta": None, "aging": None, "sigma": None, "source": {}}
    if rung in AGED_RUNGS:
        point, sigma, spec["source"] = _aging(version, group, rung)
        spec.update(rule="M3" if rung == "M3" else None, a=point["a"], beta=point["beta"], aging=point["spec"], sigma=sigma,
                    eta=None if sigma is None else ("lognormal", sigma))
        return spec
    if rung in RUNG_ROWS:
        row = RUNG_ROWS[rung]
        spec.update(rule=row["rule"], beta=row["beta"])
    if rung == "M0":
        return spec
    if rung == "M1p_upper":
        a, beta, where = ladder_params.upper_row(version, group)
        spec.update(rule="M1p", a=a, beta=beta)
        spec["source"].update(a=f"{where} (column a, fitted again at that beta)", beta=f"{where} (column beta, the upper 95% limit of the measured headline beta)")
        return spec
    if rung in ("M1", "M2"):
        spec["a"], where = ladder_params.one_row(version, group)
        spec["source"]["a"] = f"{where} (column a, fitted with beta held at 1, the beta that is grown)"
        if rung == "M2":
            spec["sigma"], where_sigma = ladder_params.one_sigma(version, group)
            spec["eta"] = ("lognormal", spec["sigma"])
            spec["source"]["sigma"] = f"{where_sigma} (column sigma, read under that kernel)"
        return spec
    a, beta, where = _kernel(version, group)
    spec["a"] = a
    if rung == "M1p":
        spec.update(rule="M1p", beta=beta)
        spec["source"].update(a=f"{where} (column a)", beta=f"{where} (column beta, the measured headline beta)")
    else:   # gamma
        spec.update(rule=None, beta=0.0, eta=("gamma", a))
        spec["source"].update(a=f"{where} (column a), beta = 0", eta=f"gamma fitness of shape a, mean 1 ({where})")
    return spec


def earlier_settings(version, group, rung):
    """The settings with which ladder_step.py checked the step: for M1 and M2 those from before the correction of 2026-12-27 (the a of the free-beta kernel row, and
    for M2 the sigma of fitness_params), word for word, so that the networks of that check stay valid; for every other rung settings(). No score is made with them."""
    spec = settings(version, group, rung)
    if rung not in ("M1", "M2"):
        return spec
    spec["a"], _, where = _kernel(version, group)
    spec["source"] = {"a": f"{where} (column a), beta fixed at 1"}
    if rung == "M2":
        spec["sigma"], spec["source"]["sigma"] = _lognormal_sigma(version, group)
        spec["eta"] = ("lognormal", spec["sigma"])
    return spec


def schedule_of(version, group):
    """The arrival schedule of a group on a version: load.arrivals_like of the pooled four-family network, or of that family's own network (D-04)."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    families = params.FAMILIES if group == "pooled" else (group,)
    return load.arrivals_like(load.load_net(version, families=families))


def labels(block, version, group, rung, seed):
    """The label tuple of one stream: (STREAM, block, version, group, rung, seed), so two keys that differ anywhere give different streams."""
    return (STREAM, str(block), str(version), str(group), str(rung), int(seed))


def grow(schedule, spec, labels, step=load.SIM_STEP):
    """The Net that one spec gives on a schedule under a label tuple: a load.simulate call, nothing else but the gamma draw.

    spec is a dict of SPEC_KEYS (settings() or a spec of a later plan); a key that the rule does not take (a for M0, beta for a named
    rule) is not passed on, because load.simulate refuses it. A gamma eta ("gamma", shape) is drawn here for this network, in the stream of its
    labels (fitness_sim.gamma_eta, a draw that underflows to 0 raised to control_nets.SMALLEST_ETA, as the Phase 7 control does). The same
    schedule, spec, labels and step give the same arrays on every run.
    """
    kwargs = {}
    if spec["a"] is not None:
        kwargs["a"] = spec["a"]
    if spec["rule"] in GENERAL_RULES:
        kwargs["beta"] = spec["beta"]
    if spec["eta"] is not None:
        eta = tuple(spec["eta"])
        if eta[0] == "gamma":
            eta = np.maximum(fitness_sim.gamma_eta(schedule, eta[1], labels), control_nets.SMALLEST_ETA)
        kwargs["eta"] = eta
    if spec["aging"] is not None:
        kwargs["aging"] = spec["aging"]
    return load.simulate(schedule, spec["rule"], step=step, seed=tuple(labels), **kwargs)
