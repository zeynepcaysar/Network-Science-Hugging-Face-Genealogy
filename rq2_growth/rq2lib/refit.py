"""Point refits of the kernel, the age curves and the fitness spreads on part of the data, for the two hold-out tests
(MODEL-04; D-11, D-12, D-13).

Forecast (D-11): everything a rung needs is fitted on the links before FORECAST_CUTOFF, pooled and per family. Family test
(D-13): everything is fitted on the training network of a left-out family. No estimator is new and none of these numbers is a
headline value: nothing here writes a file. With nothing left out, bundle() gives back the committed parameters of Phases 5 to 7
(tests/test_refit_real.py).

What bundle() fits, each as the phase that measured it did:

    kernel  (a, beta) of the truncated kernel, all parents (holdout.pre_kernel; Phase 5)
    m2      the NB2 overdispersion phi of the node counts under that kernel and its lognormal sigma (fitness; Phase 6)
    beta1   the age curve with beta fixed at 1 on the dated parents, its a, and phi and sigma under that aged kernel (Phase 7)
    joint   a, beta and the age curve together on the dated parents (Phase 7)

Masks. node_mask is the parent pool of the fits, month_mask the calendar months that may be seen. A family reads three sets, as
its committed rows do (of_group): the parents of the kernel and of the age fits are the models that list the family; its fitness is
read on the models whose first family it is (read_mask); under an age curve the month factors come from every model and the spread
is then read on read_mask. There is no hit mask: a link that only left the hits would still count in the degree of its parent.

The training network of a left-out family holds the models that do not belong to it and the links between them, replayed on their
own, so that hits, exposure, ages and degrees all come from it. A model of the left-out family is not in it, whatever its other
families are. A model of two training families keeps its links as a child and is in no parent pool.

fit_a_at_beta() is another refit, of a alone with beta held fixed, for M1' at the upper limit of the measured beta (D-03; rq2_growth/ladder_fixed_beta.py).

A refit with no estimate, one that did not converge and a spread too small to plant read "no estimate" with their reason
(usable, per rung). Nothing takes their place: not the pooled refit for a family, not another family's. settings_from() raises.

    inp = refit.inputs("no_swarm")
    got = refit.pre_cutoff(inp, "pooled")            # or a family
    got = refit.leave_out(inp, "Qwen")
    ok, reason = refit.usable(got, "M3")
    spec = refit.settings_from(got, "M3", "no_swarm pooled before 2025-11-01")   # what ladder.grow takes
    eta = refit.history_eta(inp, got, "M3", "pooled")                            # one value per model of inp["net"]

Run the tests from the repo root:  .venv/Scripts/python.exe -m pytest tests/test_refit.py  (and -m data tests/test_refit_real.py)
"""
import numpy as np
from scipy import optimize

import load
from rq2lib import (age_group_params, agefit, aging_fitness, aging_sim, bootstrap, events, exposure, fitness, fitness_real, groups,
                    holdout, kernel, ladder, params, validation)

FORECAST_CUTOFF = "2025-11-01T00:00:00Z"  # D-11, settled by the owner: it does not move, and no argument of this module sets it
FORECAST_END = events.WINDOW_END
NET_KEY = "refit"  # stream label of a context; a point refit draws nothing from it
RUNGS = ("M0", "M1", "M2", "M3", "joint")
NEEDS = {"M0": (), "M1": ("kernel",), "M2": ("kernel", "m2"), "M3": ("beta1",), "joint": ("joint",)}  # the refits a rung reads
SPREAD_PART = {"M2": "m2", "M3": "beta1"}  # the refit whose sigma a rung draws its fitness with
PART_NAMES = {"kernel": "kernel", "m2": "fitness spread under the kernel", "beta1": "beta = 1 age fit", "joint": "joint fit"}
LOG_A_BOUND_TOL = 1e-6  # an a this close to a bound of the kernel fit, in log a, is on it
LOG_A_STEP = 1e-3  # half the width of the bracket, in log a, in which fit_a_at_beta sharpens its a
BETA_BOUND_TOL = 1e-6  # a joint beta this close to a bound of the kernel fit is not an estimate (as in aging_groups.py and aging_spread.py)


# ---------------------------------------------------------------- inputs
def net_inputs(net, version, start, end, created_sec):
    """The dict the refits read for one network: replay, plain context, months, bounds, family codes and the multi-family mask.

    created_sec are the node seconds with the date supplement (load.supplement_sec); start and end the window in epoch seconds.
    """
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=created_sec)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY)
    codes, _ = fitness.family_codes(net)
    multi = np.sum([groups.family_mask(net, family) for family in params.FAMILIES], axis=0) > 1
    return {"version": version, "net": net, "rep": rep, "ctx": ctx, "months": months, "bounds": bounds, "cohort_family": codes,
            "multi": multi, "created_sec": np.asarray(created_sec, np.int64), "start": int(start), "end": int(end)}


def inputs(version):
    """net_inputs of the pooled four-family network of a version, in the window and with the date supplement of the fitness stages."""
    start, end = fitness_real.window()
    net = load.load_net(version, families=params.FAMILIES)
    return net_inputs(net, version, start, end, load.supplement_sec(net))


def training_inputs(inp, family):
    """net_inputs of the training network of a left-out family (D-13), plus "family" and "cut", the counts of what was taken out.

    cut: "models" of the left-out family, "models_multi" of them with a second family, "links" removed and, of those,
    "links_onto_training_parents". The window is that of inp, a fixed calendar range and no refitted number.
    """
    net = inp["net"]
    out = groups.family_mask(net, family)
    keep = ~out
    train = net_inputs(validation.subnet(net, keep), inp["version"], inp["start"], inp["end"], inp["created_sec"][keep])
    removed = out[net.parent] | out[net.child]
    train["family"] = family
    train["cut"] = {"models": int(out.sum()), "models_multi": int((out & inp["multi"]).sum()), "links": int(removed.sum()),
                    "links_onto_training_parents": int((removed & keep[net.parent]).sum())}
    return train


# ---------------------------------------------------------------- the fits
def fit_a_at_beta(p, beta):
    """{"a", "loglik", "a_at_bound"}: the a that maximises the Phase 5 likelihood of a prepared table (kernel.prepare) with beta held fixed.

    The month factors are profiled as in the headline fit, so at the fitted beta it gives back the fitted a. a_at_bound says that a lies on a bound of
    the kernel fit (kernel.A_MIN or kernel.A_MAX) and is no interior maximum.
    """
    def slope(log_a):
        return kernel._loglik_grad(p, log_a, beta)[1][0]

    _, log_a = kernel._best_log_a(lambda a: kernel._loglik(p, a, beta))
    at_bound = min(log_a - np.log(kernel.A_MIN), np.log(kernel.A_MAX) - log_a) <= LOG_A_BOUND_TOL
    lo, hi = log_a - LOG_A_STEP, log_a + LOG_A_STEP
    if not at_bound and slope(lo) > 0 > slope(hi):  # the likelihood is flat at its top, so the search is good to 5 digits; the root of the slope to all 8 that are written
        log_a = optimize.brentq(slope, lo, hi, xtol=kernel.BRENT_XTOL)
    a = float(np.exp(log_a))
    return {"a": a, "loglik": kernel._loglik(p, a, beta), "a_at_bound": bool(at_bound)}


def _spread(est, read_mask=None):
    """(phi, note) of the NB2 overdispersion over the pool of an estimate, or over the part of the pool in read_mask."""
    pool = est["in_pool"] if read_mask is None else est["in_pool"] & read_mask
    fit = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    if not np.isfinite(fit["phi"]):
        return float("nan"), "no model with expected hits"
    return fit["phi"], "" if fit["converged"] else "phi fit did not converge"


def _sigma(phi, note):
    """The lognormal sigma of a phi; NaN when the phi fit is not an estimate."""
    return float("nan") if note else float(np.sqrt(np.log1p(phi)))


def _age_fit(ctx_age, ages, fit, node_mask, month_mask, ref_bin):
    """(point or None, note, hits) of one age fit; the rules of a family row of Phase 7 (aging_spread.family_estimate)."""
    rd = agefit.age_row(ctx_age, ages, node_mask=node_mask, calendar_mask=month_mask)
    hits = int(rd["n_hits"])
    if rd["fit_note"]:
        return None, rd["fit_note"], hits
    point = agefit.fit(agefit.prepare(rd, ages["n_bins"]), beta=None if fit == "joint" else 1.0, ref_bin=ref_bin)
    note = point["fit_note"] or ("" if point["converged"] else "fit did not converge")
    if not note and fit == "joint" and not kernel.BETA_MIN + BETA_BOUND_TOL < point["beta"] < kernel.BETA_MAX - BETA_BOUND_TOL:
        note = f"beta {point['beta']:.4g} is on a bound of the kernel fit ({kernel.BETA_MIN:g} to {kernel.BETA_MAX:g})"
    if not note and not np.isfinite(point["values"][0]):
        note = "the first age bin has no value"
    return (None if note else point), note, hits


def bundle(inp, node_mask=None, month_mask=None, grid="12 bins", read_mask=None):
    """The point refits of one parent pool: {"kernel", "m2", "beta1", "joint"}, each with "note" ("" when it is an estimate).

    kernel: a, beta, n_hits. m2: phi, sigma. beta1: a, spec (the step curve that load.simulate takes), phi, sigma, n_hits.
    joint: a, beta, spec, n_hits. node_mask (bool per model) is the parent pool, month_mask (bool per month of inp["months"]) the
    months seen, grid a key of age_group_params.GRIDS and read_mask the models whose fitness is read (see the module docstring).
    A number that has no estimate is NaN and its spec None; a kernel that did not converge keeps a and beta under its note.
    """
    nan = float("nan")
    ctx, codes = inp["ctx"], inp["cohort_family"]
    months_seen = np.ones(len(inp["months"]), bool) if month_mask is None else month_mask
    point = holdout.pre_kernel(ctx, node_mask, months_seen)
    out = {"kernel": {"a": point["a"], "beta": point["beta"], "n_hits": point["n_hits"], "note": point["fit_note"]}}

    if out["kernel"]["note"]:
        out["m2"] = {"phi": nan, "sigma": nan, "note": "no kernel: " + out["kernel"]["note"]}
    else:
        est = fitness.estimate_eta(ctx, point["a"], point["beta"], node_mask=node_mask if read_mask is None else read_mask,
                                   month_mask=month_mask, cohort_family=codes)
        phi, note = _spread(est)
        out["m2"] = {"phi": phi, "sigma": _sigma(phi, note), "note": note}

    edges, ref_bin = age_group_params.GRIDS[grid]
    ctx_age, ages = agefit.age_context(inp["net"], inp["rep"], inp["bounds"], inp["months"], inp["version"], NET_KEY, edges_days=edges)
    dated = agefit.dated_mask(inp["rep"])
    parents = dated if node_mask is None else dated & node_mask
    for fit in ("beta1", "joint"):
        got, note, hits = _age_fit(ctx_age, ages, fit, parents, month_mask, ref_bin)
        spec = None if got is None else ("piecewise", (0.0,) + edges, tuple(float(v) for v in aging_fitness.fill_values(got["values"])))
        row = {"a": nan if got is None else got["a"], "spec": spec, "n_hits": hits, "note": note}
        if fit == "joint":
            row["beta"] = nan if got is None else got["beta"]
        else:
            row.update(phi=nan, sigma=nan)
        out[fit] = row

    spec = out["beta1"]["spec"]
    if spec is not None:  # as Phase 7: the month factors of the aged reading use node_mask only when there is no read_mask
        est = fitness.estimate_eta(aging_fitness.aged_ctx(ctx, ages, spec[2]), out["beta1"]["a"], 1.0,
                                   node_mask=node_mask if read_mask is None else None, month_mask=month_mask, cohort_family=codes)
        phi, note = _spread(est, read_mask)
        out["beta1"].update(phi=phi, sigma=_sigma(phi, note), note=note)
    return out


# ---------------------------------------------------------------- groups and the two tests
def grid_of(version, group):
    """The age grid of a group: 12 bins for the pooled four families, else the grid aging_groups.csv measured the family on."""
    if group == "pooled":
        return "12 bins"
    frame = age_group_params.read_family_aging()
    return age_group_params.family_point(frame, version, group, "beta1")["grid"]


def of_group(inp, group, month_mask=None):
    """bundle() of the pooled parents or of one family, with the parent pool, read set and grid of its committed rows."""
    if group not in ladder.GROUPS:
        raise ValueError(f"group must be one of {ladder.GROUPS}, not {group!r}")
    if group == "pooled":
        return bundle(inp, month_mask=month_mask)
    return bundle(inp, node_mask=groups.family_mask(inp["net"], group), month_mask=month_mask, grid=grid_of(inp["version"], group),
                  read_mask=inp["cohort_family"] == params.FAMILIES.index(group))


def _before_cutoff(inp):
    return holdout.cutoff_masks(inp["ctx"], FORECAST_CUTOFF)[0]


def pre_cutoff(inp, group):
    """The refits of a group ("pooled" or a family) on the links before FORECAST_CUTOFF (D-11)."""
    return of_group(inp, group, _before_cutoff(inp))


def leave_out(inp, family):
    """The refits on the training network of a left-out family (D-13); the parent pool is the models of one family only."""
    train = training_inputs(inp, family)
    return bundle(train, node_mask=~train["multi"])


# ---------------------------------------------------------------- the history's fitness (D-12)
def history_eta(inp, got, rung, group):
    """One fitness value per model of inp["net"] at the cutoff, for M2 or M3 of a group, from its own links before the cutoff.

    got is pre_cutoff(inp, group). The value is the shrunken estimate (n + 1/phi) / (mu + 1/phi) under the rung's kernel (the plain
    one for M2, the beta = 1 age curve for M3) with the phi of the same refit, and exactly 1 for a model without exposure before
    the cutoff or outside the group. A family's models are all those that list it, so that a model of two families learns from its
    own links in the network of either, and they are read as the family's spread is: for M2 the month factors come from those
    models alone, as one cohort family; for M3 from every model, with the cohorts of the pooled reading (see bundle).
    ValueError for another rung and for a refit that is not usable.
    """
    if rung not in SPREAD_PART:
        raise ValueError(f"only {tuple(SPREAD_PART)} draw a fitness, not {rung!r}")
    ok, reason = usable(got, rung)
    if not ok:
        raise ValueError(f"{inp['version']} {group}: rung {rung} has {reason}")
    ctx = inp["ctx"]
    if rung == "M2":
        a, beta = got["kernel"]["a"], got["kernel"]["beta"]
    else:
        a, beta = got["beta1"]["a"], 1.0
        spec = got["beta1"]["spec"]
        _, ages = agefit.age_context(inp["net"], inp["rep"], inp["bounds"], inp["months"], inp["version"], NET_KEY, edges_days=spec[1][1:])
        ctx = aging_fitness.aged_ctx(ctx, ages, spec[2])
    members = None if group == "pooled" else groups.family_mask(inp["net"], group)
    alone = members is not None and rung == "M2"  # the month factors of the family's own models
    est = fitness.estimate_eta(ctx, a, beta, node_mask=members if alone else None, month_mask=_before_cutoff(inp),
                               cohort_family=None if alone else inp["cohort_family"])
    eta = fitness.shrink(est["n"], est["mu"], got[SPREAD_PART[rung]]["phi"])
    return eta if members is None else np.where(members, eta, 1.0)


# ---------------------------------------------------------------- what a rung gets
def usable(got, rung):
    """(True, "") when every refit the rung reads is an estimate, else (False, "no estimate: <which refit>: <why>")."""
    if rung not in RUNGS:
        raise ValueError(f"the hold-out tests carry the rungs {RUNGS}, not {rung!r}")
    for part in NEEDS[rung]:
        if got[part]["note"]:
            return False, f"no estimate: {PART_NAMES[part]}: {got[part]['note']}"
    if rung in SPREAD_PART:
        sigma = got[SPREAD_PART[rung]]["sigma"]
        if not (np.isfinite(sigma) and sigma >= aging_sim.SIGMA_PLANT_MIN):
            return False, (f"no estimate: {PART_NAMES[SPREAD_PART[rung]]}: sigma {sigma:.4g} is under {aging_sim.SIGMA_PLANT_MIN}, "
                           "too small to plant")
    return True, ""


def settings_from(got, rung, where):
    """The dict that ladder.grow takes (ladder.SPEC_KEYS) for M0, M1, M2, M3 or joint, from the refits in got.

    where names the group and the refit, for the source texts and the message. ValueError when the rung is not usable.
    """
    ok, reason = usable(got, rung)
    if not ok:
        raise ValueError(f"{where}: rung {rung} has {reason}")
    spec = {"rung": rung, "rule": None, "a": None, "beta": None, "eta": None, "aging": None, "sigma": None,
            "source": {part: f"refit of {where}, {PART_NAMES[part]}" for part in NEEDS[rung]}}
    if rung in ladder.RUNG_ROWS:
        row = ladder.RUNG_ROWS[rung]
        spec.update(rule=row["rule"], beta=row["beta"])
    if rung in ("M1", "M2"):
        spec["a"] = got["kernel"]["a"]
    elif rung == "M3":
        spec.update(rule="M3", a=got["beta1"]["a"], beta=1.0, aging=got["beta1"]["spec"])
    elif rung == "joint":
        spec.update(a=got["joint"]["a"], beta=got["joint"]["beta"], aging=got["joint"]["spec"])
    if rung in SPREAD_PART:
        spec["sigma"] = got[SPREAD_PART[rung]]["sigma"]
        spec["eta"] = ("lognormal", spec["sigma"])
    return spec
