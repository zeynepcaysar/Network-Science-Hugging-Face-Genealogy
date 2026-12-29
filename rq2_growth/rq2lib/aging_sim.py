"""Networks grown with the measured aging, their seed ranges and the rule for a spread that is too small to plant (D-05, D-06, D-14).

The aging curve and the kernel that go with it are read from the committed parameter file (aging_params_{version}.csv of plan 07-01:
two fits, "joint" with beta free and "beta1" with beta = 1, each with its own offset a and its 12-step curve). aging_point gives one
fit as a dict, simulate_aged grows a network from it on an arrival schedule, and the fitness spread of the second reading
(aging_fitness.csv of plan 07-05) decides what fitness, if any, is planted in it.

The rule for a spread too small to plant (fixed here and tested before the first real run; it must not move after it). A spread is
plantable when its phi fit converged and its lognormal sigma is at least SIGMA_PLANT_MIN = 0.05. The limit is far below the weakest
fitness that Phase 6's power rows planted (lognormal sigma 0.25), so a planted sigma under 0.05 would be a network that is
indistinguishable from one without fitness and a test on it would test nothing. spread_sigma gives the sigma of a fit's pooled row
or None when it is not plantable. For the D-06 rule test (plan 07-07) a spread that is not plantable falls back to the pooled
Phase 6 sigma of the version (fitness_params), and rule_test_sigma returns the source with the sigma ("aging_fitness" or
"fitness_params") so the finding can say which one was used; the test takes the beta = 1 row, the spread Phase 8's M3 uses. For the
D-14 candidates there is no fallback: a candidate whose spread is not plantable is grown without fitness (sigma None) and the note
says so.

Seed ranges (disjoint from each other and from every earlier stage; the control seeds 701 to 720 of plan 07-02 use their own stream):
RULE_SEEDS 401 to 410 are the D-06 networks (plan 07-07), NULL_SEEDS 501 to 520 the 20 networks per row and version without fitness of
this plan, BETA_SEEDS 601 to 610 the D-14 candidates (plan 07-08). RESERVED_SEEDS are the seeds that earlier stages used (1 to 20,
101 to 110, 201 to 210, 301 to 310). No network of this module may be given to turnover, to the young share or to a top share (D-15):
rq2lib.heldout lists the modules that hold aging networks and tests/test_aging_guard.py checks that none of them imports those.

    point = aging_point("no_swarm", "beta1")                      # a, beta, spec, point_id of the committed rows
    sigma, source = rule_test_sigma("no_swarm")                    # for the D-06 networks
    net = simulate_aged(schedule, point, sigma, ("aging_rule", "no_swarm", 401))
"""
import numpy as np

import load
from rq2lib import aging_fitness, aging_params, fitness_params

SIGMA_PLANT_MIN = 0.05
RESERVED_SEEDS = (tuple(range(1, 21)) + tuple(range(101, 111)) + tuple(range(201, 211)) + tuple(range(301, 311)))
RULE_SEEDS = tuple(range(401, 411))   # D-06: the rule test on networks with popularity and aging, with and without fitness
NULL_SEEDS = tuple(range(501, 521))   # D-05: networks with popularity and aging and no fitness, 20 per row and version
BETA_SEEDS = tuple(range(601, 611))   # D-14: the two Phase 8 candidates, beta with and without age
NULL_STREAM = "aging_null"            # first label of the streams of the D-05 null networks: (NULL_STREAM, version, kernel fit, seed)


def aging_point(version, fit, path=None):
    """{version, fit, a, beta, spec, point_id} of one fit of the committed aging parameter file.

    spec is the plain tuple ("piecewise", edges_days, values) that load.simulate takes, a and beta the kernel the curve was
    estimated under (take both from the same fit), point_id the md5 stamp of the rows. ValueError for a fit outside joint and beta1.
    """
    rows = aging_params.fit_rows(aging_params.read_aging_params(version, path), fit)
    point = aging_params.kernel_point(rows)
    return {"version": version, "fit": fit, "a": point["a"], "beta": point["beta"], "spec": aging_params.aging_spec(rows),
            "point_id": aging_params.point_id(rows)}


def simulate_aged(schedule, point, sigma, labels):
    """A network grown on a schedule with the aging of a point; fitness only when sigma is given.

    With beta = 1 and a sigma the rule is "M3" (popularity, fitness and aging). Otherwise the general form is used: beta of the
    point, the aging spec, and a lognormal fitness of that sigma if one is given (none otherwise: popularity and aging only). The
    stream is the label tuple, so the same call gives the same network. ValueError for a sigma that is not finite and > 0.
    """
    eta = None
    if sigma is not None:
        sigma = float(sigma)
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be finite and > 0 (or None for no fitness), got {sigma}")
        eta = ("lognormal", sigma)
    labels = tuple(labels)
    if point["beta"] == 1.0 and eta is not None:
        return load.simulate(schedule, "M3", a=point["a"], eta=eta, aging=point["spec"], seed=labels)
    return load.simulate(schedule, None, a=point["a"], beta=point["beta"], eta=eta, aging=point["spec"], seed=labels)


def plantable_sigma(row):
    """The lognormal sigma of a spread row when it is plantable (phi fit converged and sigma >= SIGMA_PLANT_MIN), else None."""
    sigma = float(row["lognormal_sigma"])
    return sigma if bool(row["phi_converged"]) and np.isfinite(sigma) and sigma >= SIGMA_PLANT_MIN else None


def spread_sigma(version, fit, path=None):
    """The plantable sigma of the pooled row of a version and kernel fit of aging_fitness.csv, or None (see the module docstring)."""
    return plantable_sigma(aging_fitness.spread_row(aging_fitness.read_spread(path), version, fit))


def rule_test_sigma(version, path=None):
    """(sigma, source) for the D-06 networks: the beta = 1 spread when plantable ("aging_fitness"), else the pooled Phase 6 sigma ("fitness_params")."""
    sigma = spread_sigma(version, "beta1", path)
    if sigma is not None:
        return sigma, "aging_fitness"
    pooled = fitness_params.read_fitness_params(version).query("group == 'pooled'")
    if len(pooled) != 1:
        raise ValueError(f"fitness_params_{version} has {len(pooled)} pooled rows, expected exactly 1")
    return float(pooled["lognormal_sigma"].iloc[0]), "fitness_params"
