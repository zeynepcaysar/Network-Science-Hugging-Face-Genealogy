"""The tau and nu estimator: exponential, power-law and lognormal aging profiles with exact piece integrals (AGE-01, DELIV-04; D-02).

One named estimator, ESTIMATOR = "ageparam-1", gives the aging parameter of a parametric curve everywhere: the recovery stage
(plan 07-04, on networks with a planted tau or nu) and the aging stage on the real network (plan 07-09, same pieces, same dated-parent
mask, same truncation rule). The three shapes are the ones of load.simulate (load._aging_weights), with dt in days since the
parent's pool entry:

    exp        A(dt) = exp(-dt / tau)
    power      A(dt) = (1 + dt)^-nu
    lognormal  A(dt) = exp(-(ln(1 + dt) - mu)^2 / (2 sigma^2)) / (1 + dt)

The model is the Phase 5 kernel with the exposure of a piece replaced by the integral of the aging function over the piece: in the
cell of calendar month m and degree k, hits ~ c_m (k + a)^beta x (sum over the pieces of the cell of the integral of A over the
piece's age span), a free factor c_m per calendar month. The integral is exact (closed form for the three shapes; the lognormal is a
Gaussian integral in the clock ln(1 + dt), so it is an erf difference, not a quadrature), so the fit uses no bin midpoint and does not
depend on the age edges the pieces were cut at: splitting a piece in two leaves the (calendar month, k) table, and so the estimate,
unchanged. For one value of the aging parameter, kernel.fit_prepared (scan off) fits (a, beta) on that table, started at the
previous fit; profile maximises the log-likelihood over the aging parameter (a grid, then a bounded scalar search; Nelder-Mead
for the two lognormal parameters). The hits are the cells of the Phase 5 headline row: degrees up to k_max (the row's k_trunc),
degree classes of bins.degree_classes, the dated parents only when a node_mask says so.

    ctx, ages = agefit.age_context(net, rep, bounds, months, version, key)
    rd = agefit.age_row(ctx, ages, node_mask=mask)
    pp = ageparam.prepare_pieces(ctx, ages, node_mask=mask, k_max=rd["k_trunc"])
    point = ageparam.profile_prepared(pp, "exp")                        # params, a, beta, loglik, converged, deviance_step
    wp, wu = bootstrap.draw_weights(ctx, r)
    rep_r = ageparam.replicate_profile(pp, "exp", point, wp, wu)        # one bootstrap replicate: a local search at the point

bin_average is the other half of the proof: the step estimator (rq2lib.agefit) cannot see the planted curve at a bin midpoint, it
sees the average of the curve over the bin with the weight of a piece = month factor x (k + a)^beta x seconds, and bin_average
returns exactly that, relative to the reference bin. piece_integrals also takes the kind "piecewise" (a planted step table, for
bin_average only; it is not a profile shape). All arrays, no network access, no os.chdir.
"""
import numpy as np
import pandas as pd
from scipy import optimize, special

from rq2lib import agefit, bins, kernel

ESTIMATOR = "ageparam-1"  # stamped in every row an ageparam fit writes
KINDS = ("exp", "power", "lognormal")
SECONDS_PER_DAY = 86400.0
TAU_BOUNDS_DAYS = (2.0, 3000.0)   # search range of tau (log scale)
NU_BOUNDS = (-0.5, 4.0)           # search range of nu
MU_BOUNDS = (-3.0, 9.0)           # search range of the lognormal location (on the clock ln(1 + dt))
SIGMA_BOUNDS = (0.1, 6.0)         # search range of the lognormal width (log scale)
GRID = 9                          # starting grid of the one-parameter shapes
XTOL_POINT = 1e-7                 # tolerance of the bounded search of a point fit (log tau, nu)
XTOL_REPLICATE = 1e-4             # tolerance of a bootstrap replicate
REPLICATE_SPAN = 1.0              # a replicate searches log tau (or nu) within this distance of the point
BOUND_FRACTION = 1e-3             # an estimate within this fraction of the search range of a bound counts as on the bound
_NO_FIT = 1e30                    # objective of a parameter value without a feasible table


# ---------------------------------------------------------------- exact integrals
def piece_integrals(kind, params, lo_days, hi_days):
    """The integral of the aging function over every piece [lo_days, hi_days] (days since pool entry), as an array.

    kind exp (params (tau,)): tau (e^(-lo/tau) - e^(-hi/tau)); power ((nu,)): ((1 + hi)^(1 - nu) - (1 + lo)^(1 - nu)) / (1 - nu),
    the log of the clocks at nu = 1, written with expm1 so it is exact for nu close to 1; lognormal ((mu, sigma)): a Gaussian
    integral on the clock ln(1 + dt), so an erf difference taken on the tail where it does not cancel; piecewise ((edges_days,
    values), edges from 0): value times the overlap of the piece with each step, the last step open. ValueError for another kind.
    """
    lo = np.maximum(np.asarray(lo_days, np.float64), 0.0)
    hi = np.maximum(np.asarray(hi_days, np.float64), lo)
    if kind == "exp":
        tau = float(params[0])
        if not tau > 0:
            raise ValueError(f"exp aging needs tau > 0, got {tau}")
        return tau * np.exp(-lo / tau) * -np.expm1(-(hi - lo) / tau)
    if kind == "power":
        e = 1.0 - float(params[0])
        r = np.log1p((hi - lo) / (1.0 + lo))
        if e == 0.0:
            return r
        return np.exp(e * np.log1p(lo)) * np.expm1(e * r) / e
    if kind == "lognormal":
        mu, sigma = float(params[0]), float(params[1])
        if not sigma > 0:
            raise ValueError(f"lognormal aging needs sigma > 0, got {sigma}")
        u1 = np.log1p(lo)
        u2 = u1 + np.log1p((hi - lo) / (1.0 + lo))
        s = sigma * np.sqrt(2.0)
        z1, z2 = (u1 - mu) / s, (u2 - mu) / s
        diff = np.where(z1 >= 0, special.erfc(z1) - special.erfc(z2),
                        np.where(z2 <= 0, special.erfc(-z2) - special.erfc(-z1), special.erf(z2) - special.erf(z1)))
        return sigma * np.sqrt(np.pi / 2.0) * diff
    if kind == "piecewise":
        edges, values = np.asarray(params[0], np.float64), np.asarray(params[1], np.float64)
        cum = np.concatenate([[0.0], np.cumsum(values[:-1] * np.diff(edges))])
        total = lambda x: np.where(x <= edges[-1], np.interp(x, edges, cum), cum[-1] + values[-1] * (x - edges[-1]))
        return total(hi) - total(lo)
    raise ValueError(f"kind must be one of {KINDS} (or 'piecewise' for a planted step table), not {kind!r}")


def piece_weights(k, seconds, calendar_month, month_factor, a, beta):
    """The weight of a piece in the estimator's bin average: month factor x (k + a)^beta x seconds (arrays over the pieces)."""
    return np.asarray(month_factor, np.float64)[np.asarray(calendar_month, np.int64)] * (np.asarray(k, np.float64) + a) ** beta * np.asarray(seconds, np.float64)


def bin_average(kind, params, ages, weights, entry_sec, ref_bin=agefit.REF_BIN):
    """The planted curve as the step estimator sees it: the weighted average of the curve over each age bin, relative to ref_bin.

    ages holds per piece node, lo (epoch second of the piece start), seconds and age_bin, plus n_bins; entry_sec gives each node's
    pool entry (epoch seconds), so the piece covers [lo - entry, lo - entry + seconds] seconds of age. The average of a piece is
    the integral of the curve over it divided by its span, and the bin value is the mean of these over the pieces of the bin with
    the given weights (piece_weights for the estimator's own: month factor x (k + a)^beta x seconds, with the fitted month
    factor and the planted a and beta). A bin without weight is NaN. This, and not the curve at a bin midpoint, is what the step
    estimator returns on a noise-free table.
    """
    n_bins = int(ages["n_bins"])
    seconds = np.asarray(ages["seconds"], np.float64)
    lo = (np.asarray(ages["lo"], np.float64) - np.asarray(entry_sec, np.float64)[np.asarray(ages["node"], np.int64)]) / SECONDS_PER_DAY
    days = seconds / SECONDS_PER_DAY
    mean = piece_integrals(kind, params, lo, lo + days) / np.where(days > 0, days, 1.0)
    weights = np.asarray(weights, np.float64)
    bin_of = np.asarray(ages["age_bin"], np.int64)
    num = np.bincount(bin_of, weights=weights * mean, minlength=n_bins)
    den = np.bincount(bin_of, weights=weights, minlength=n_bins)
    avg = np.divide(num, den, out=np.full(n_bins, np.nan), where=den > 0)
    return avg / avg[int(ref_bin)]


# ---------------------------------------------------------------- the table of pieces
def build_pieces(piece, hit, k_max=None, n_bins=agefit.N_BINS, n_nodes=None, n_uploaders=None):
    """The prepared pieces of a row (pp, a dict): per-piece ages in days, the (calendar month, k) cells and the kernel table.

    piece: arrays node, calendar_month, k, lo_days, hi_days, age_bin, seconds (one per exposure piece). hit: arrays parent,
    uploader, calendar_month, k, age_bin and optionally weight (default 1; real numbers give a noise-free table). Pieces and hits
    above k_max are dropped (the row's k_trunc; None keeps all). The cells are the (calendar month, k) pairs with exposure or hits;
    pp["p0"] is the kernel.prepare table on the degree classes of bins.degree_classes(k_max), whose hits and exposure
    table_at and fit_at replace (kernel.reweight). n_nodes and n_uploaders size the bootstrap weights (default max + 1).
    """
    p_node, p_cal, p_k = (np.asarray(piece[name], np.int64) for name in ("node", "calendar_month", "k"))
    h_par, h_up, h_cal, h_k = (np.asarray(hit[name], np.int64) for name in ("parent", "uploader", "calendar_month", "k"))
    lo, hi = np.asarray(piece["lo_days"], np.float64), np.asarray(piece["hi_days"], np.float64)
    seconds = np.asarray(piece["seconds"], np.float64)
    p_bin, h_bin = np.asarray(piece["age_bin"], np.int64), np.asarray(hit["age_bin"], np.int64)
    h_w = np.ones(len(h_par)) if hit.get("weight") is None else np.asarray(hit["weight"], np.float64)
    if k_max is not None:
        keep, hkeep = p_k <= int(k_max), h_k <= int(k_max)
        p_node, p_cal, p_k, lo, hi, seconds, p_bin = (x[keep] for x in (p_node, p_cal, p_k, lo, hi, seconds, p_bin))
        h_par, h_up, h_cal, h_k, h_bin, h_w = (x[hkeep] for x in (h_par, h_up, h_cal, h_k, h_bin, h_w))
    if len(p_node) == 0 or len(h_par) == 0 or not h_w.sum() > 0:
        raise ValueError("no hits or no exposure to profile")
    k_eff = int(k_max) if k_max is not None else max(int(p_k.max()), int(h_k.max()))
    width = k_eff + 1
    keys, inverse = np.unique(np.concatenate([p_cal * width + p_k, h_cal * width + h_k]), return_inverse=True)
    inverse = np.asarray(inverse, np.int64).ravel()
    piece_cell, hit_cell = inverse[:len(p_node)], inverse[len(p_node):]
    n_cells = len(keys)
    hits0 = np.bincount(hit_cell, weights=h_w, minlength=n_cells)
    expo0 = np.bincount(piece_cell, weights=seconds, minlength=n_cells)
    if ((hits0 > 0) & ~(expo0 > 0)).any():
        raise ValueError("hit in a cell without exposure - exposure and hit rules disagree")
    cls_of_k, _ = bins.degree_classes(k_eff)
    cell_month, cell_k = keys // width, keys % width
    p0 = kernel.prepare(pd.DataFrame({"month": cell_month, "k": cell_k, "hits": hits0, "exposure_s": expo0}), cls_of_k)
    return {"lo": lo, "hi": hi, "seconds": seconds, "node": p_node, "piece_cell": piece_cell, "piece_cal": p_cal, "piece_k": p_k,
            "piece_bin": p_bin, "hit_cell": hit_cell, "hit_parent": h_par, "hit_uploader": h_up, "hit_w": h_w, "hit_cal": h_cal,
            "hit_k": h_k, "hit_bin": h_bin, "hits0": hits0, "n_cells": n_cells, "cell_month": cell_month, "cell_k": cell_k,
            "p0": p0, "cls_of_k": cls_of_k, "k_max": k_eff, "n_bins": int(n_bins), "n_hits": float(hits0.sum()),
            "n_nodes": int(n_nodes) if n_nodes is not None else int(max(p_node.max(), h_par.max())) + 1,
            "n_uploaders": int(n_uploaders) if n_uploaders is not None else int(h_up.max()) + 1}


def prepare_pieces(ctx, ages, node_mask=None, k_max=None, calendar_mask=None):
    """build_pieces of the age pieces of a net (agefit.age_context's ctx and ages): the pieces and hits of the kept parents.

    node_mask (bool per node; the dated parents of agefit.dated_mask, None for all), calendar_mask (bool per calendar month of
    ages["calendar_months"]) and k_max (the row's k_trunc) pick the same pieces and hits as agefit.age_row, so the parametric fit and
    the step fit read one table. The age of a piece in days is (lo - entry_sec[node]) / 86400.
    """
    node = np.asarray(ages["node"], np.int64)
    lo = (np.asarray(ages["lo"], np.int64) - np.asarray(ctx["entry_sec"], np.int64)[node]) / SECONDS_PER_DAY
    seconds = np.asarray(ages["seconds"], np.float64)
    keep = np.ones(len(node), bool)
    hit_parent = np.asarray(ctx["hit_parent"], np.int64)
    hit_keep = np.ones(len(hit_parent), bool)
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        keep &= node_mask[node]
        hit_keep &= node_mask[hit_parent]
    if calendar_mask is not None:
        calendar_mask = np.asarray(calendar_mask, bool)
        keep &= calendar_mask[ages["calendar_month"]]
        hit_keep &= calendar_mask[ages["hit_calendar_month"]]
    piece = {"node": node[keep], "calendar_month": np.asarray(ages["calendar_month"])[keep], "k": np.asarray(ages["k"])[keep],
             "lo_days": lo[keep], "hi_days": (lo + seconds / SECONDS_PER_DAY)[keep], "age_bin": np.asarray(ages["age_bin"])[keep],
             "seconds": seconds[keep]}
    hit = {"parent": hit_parent[hit_keep], "uploader": np.asarray(ctx["hit_uploader"])[hit_keep],
           "calendar_month": np.asarray(ages["hit_calendar_month"])[hit_keep], "k": np.asarray(ages["hit_k"])[hit_keep],
           "age_bin": np.asarray(ages["hit_age_bin"])[hit_keep]}
    return build_pieces(piece, hit, k_max=k_max, n_bins=ages["n_bins"], n_nodes=ctx["n_nodes"], n_uploaders=ctx["n_uploaders"])


def _exposure(pp, kind, params, piece_w=None):
    """The exposure of every cell under the aging curve: the sum of the piece integrals (times the piece weights, if given)."""
    integral = piece_integrals(kind, params, pp["lo"], pp["hi"])
    if piece_w is not None:
        integral = integral * piece_w
    return np.bincount(pp["piece_cell"], weights=integral, minlength=pp["n_cells"])


def table_at(pp, kind, params):
    """The (calendar month, k) table at an aging parameter: a DataFrame month, k, hits, exposure_s (the exposure is the integral)."""
    return pd.DataFrame({"month": pp["cell_month"], "k": pp["cell_k"], "hits": pp["hits0"], "exposure_s": _exposure(pp, kind, params)})


def param_table(ctx, ages, kind, params, node_mask=None, k_max=None, calendar_mask=None):
    """table_at of the pieces of a net: the (calendar month, k) table whose exposure is the integral of the aging curve."""
    return table_at(prepare_pieces(ctx, ages, node_mask, k_max, calendar_mask), kind, params)


# ---------------------------------------------------------------- fits
def fit_at(pp, kind, params, hits=None, piece_w=None, start=None, beta=None):
    """The kernel (a, beta) fitted at one value of the aging parameter: {a, beta, loglik, converged}, or None without a feasible table.

    The table is the cells of pp with the exposure of table_at (and hits/piece_w of a bootstrap replicate when given). beta None
    fits a and beta (kernel.fit_prepared from start = (log a, beta), the scan off); a number fixes beta and searches a.
    """
    expo = _exposure(pp, kind, params, piece_w)
    hits = pp["hits0"] if hits is None else hits
    if not np.isfinite(expo).all() or ((hits > 0) & ~(expo > 0)).any() or not hits.sum() > 0:
        return None
    p = kernel.reweight(pp["p0"], hits, expo)
    if beta is None:
        out = kernel.fit_prepared(p, start=kernel.START if start is None else start, scan=False)
        return {"a": out["a"], "beta": out["beta"], "loglik": out["loglik"], "converged": bool(out["converged"])}
    best, log_a = kernel._best_log_a(lambda a: kernel._loglik(p, a, float(beta)))
    return {"a": float(np.exp(log_a)), "beta": float(beta), "loglik": float(best), "converged": True}


def _scale(kind):
    """(lower, upper) bounds of the search variables: log tau, nu, or (mu, log sigma)."""
    if kind == "exp":
        return [(np.log(TAU_BOUNDS_DAYS[0]), np.log(TAU_BOUNDS_DAYS[1]))]
    if kind == "power":
        return [NU_BOUNDS]
    return [MU_BOUNDS, (np.log(SIGMA_BOUNDS[0]), np.log(SIGMA_BOUNDS[1]))]


def _params_of(kind, x):
    """The aging parameters of a search point x."""
    if kind == "exp":
        return (float(np.exp(x[0])),)
    if kind == "power":
        return (float(x[0]),)
    return (float(x[0]), float(np.exp(x[1])))


def _x_of(kind, params):
    if kind == "exp":
        return np.array([np.log(params[0])])
    if kind == "power":
        return np.array([params[0]])
    return np.array([params[0], np.log(params[1])])


def _search(objective, x_init, window, xtol, grid):
    """Minimise objective over the search variables (the caller's objective tracks the best evaluated point).

    One-parameter shapes: a grid over window first when grid is true (then a bounded search between the neighbours of the best grid
    value), or only the bounded search over window after one evaluation at x_init. Lognormal: a grid over (mu, sigma) then
    Nelder-Mead from the best point, or Nelder-Mead from x_init only.
    """
    if len(window) == 1:
        lo, hi = window[0]
        if not grid:
            objective(x_init)
        if grid:
            xs = np.linspace(lo, hi, GRID)
            values = [objective(np.array([x])) for x in xs]
            i = int(np.argmin(values))
            lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, GRID - 1)]
        optimize.minimize_scalar(lambda x: objective(np.array([x])), bounds=(lo, hi), method="bounded", options={"xatol": xtol})
        return
    if grid:
        best = None
        for mu in np.linspace(0.5, 6.5, 5):
            for sigma in (0.4, 0.8, 1.5, 3.0):
                x = np.array([mu, np.log(sigma)])
                value = objective(x)
                if best is None or value < best[0]:
                    best = (value, x)
        x_init = best[1]
    optimize.minimize(objective, x_init, method="Nelder-Mead", bounds=window,
                      options={"xatol": max(xtol, 1e-6), "fatol": 1e-12, "maxiter": 400 if grid else 120})


def _nan_result(kind, note):
    n = len(_scale(kind))
    return {"kind": kind, "params": (float("nan"),) * n, "a": float("nan"), "beta": float("nan"), "loglik": float("nan"),
            "converged": False, "at_bound": False, "n_evals": 0, "fit_note": note, "deviance_step": float("nan")}


def _run(pp, kind, beta, start_fit, window, xtol, grid, hits=None, piece_w=None, x_init=None):
    """The search: {kind, params, a, beta, loglik, converged, at_bound, n_evals, fit_note} of the best evaluated point."""
    scale = float(pp["n_hits"] if hits is None else hits.sum())
    state = {"best": None, "start": start_fit, "n": 0}

    def objective(x):
        fit = fit_at(pp, kind, _params_of(kind, x), hits=hits, piece_w=piece_w, start=state["start"], beta=beta)
        state["n"] += 1
        if fit is None or not np.isfinite(fit["loglik"]):
            return _NO_FIT
        if state["best"] is None or fit["loglik"] > state["best"][1]["loglik"]:
            state["best"] = (np.array(x, np.float64), fit)
            state["start"] = (float(np.log(fit["a"])), float(fit["beta"]))
        return -fit["loglik"] / scale

    _search(objective, x_init, window, xtol, grid)
    if state["best"] is None:
        return _nan_result(kind, "no feasible table")
    x, fit = state["best"]
    bounds = _scale(kind)
    at_bound = any(abs(xi - b[0]) <= BOUND_FRACTION * (b[1] - b[0]) or abs(xi - b[1]) <= BOUND_FRACTION * (b[1] - b[0])
                   for xi, b in zip(x, bounds))
    return {"kind": kind, "params": _params_of(kind, x), "a": fit["a"], "beta": fit["beta"], "loglik": fit["loglik"],
            "converged": bool(fit["converged"]), "at_bound": bool(at_bound), "n_evals": state["n"], "fit_note": "",
            "deviance_step": float("nan")}


def deviance_vs_step(pp, kind, params, a, beta, fixed_beta=False):
    """2 x (log-likelihood of the step model - that of the parametric curve), both on the fine (calendar month, age bin, k) table.

    The step model is agefit.fit on the table with the exposure in seconds (beta free unless fixed_beta); the parametric curve is
    evaluated at the given (a, beta) with the exposure replaced by the integral of its curve, one factor per month and no free
    factor per bin. The two are not nested (inside a bin the curve varies), so the deviance can be slightly below 0; NaN when the
    step model has no fit (no hit in its reference bin).
    """
    nb, width = pp["n_bins"], pp["k_max"] + 1
    piece_key = (pp["piece_cal"] * nb + pp["piece_bin"]) * width + pp["piece_k"]
    hit_key = (pp["hit_cal"] * nb + pp["hit_bin"]) * width + pp["hit_k"]
    keys, inverse = np.unique(np.concatenate([piece_key, hit_key]), return_inverse=True)
    inverse = np.asarray(inverse, np.int64).ravel()
    piece_cell, hit_cell = inverse[:len(piece_key)], inverse[len(piece_key):]
    hits = np.bincount(hit_cell, weights=pp["hit_w"], minlength=len(keys))
    seconds = np.bincount(piece_cell, weights=pp["seconds"], minlength=len(keys))
    integral = np.bincount(piece_cell, weights=piece_integrals(kind, params, pp["lo"], pp["hi"]), minlength=len(keys))
    label, k = keys // width, keys % width
    step = agefit.fit(agefit.prepare_arrays(label, k, hits, seconds, pp["cls_of_k"], nb), beta=beta if fixed_beta else None)
    if step["fit_note"]:
        return float("nan")
    model = agefit.loglik(agefit.prepare_arrays(label, k, hits, integral, pp["cls_of_k"], nb), a, beta, np.ones(nb))
    return float(2.0 * (step["loglik"] - model))


def profile_prepared(pp, kind, beta=None, start=None, with_deviance=False):
    """The best aging parameters of one shape on prepared pieces: a dict.

    Keys: kind, params (tau; nu; mu and sigma), a and beta (refitted at the best parameters), loglik (the profile log-likelihood
    of the (calendar month, k) table, up to the constant of kernel.fit_prepared), converged (the kernel fit at the best parameters),
    at_bound (the parameter sits within 0.1% of its search range of a bound: the estimate is a bound, not an interior value),
    n_evals, fit_note and deviance_step (NaN unless with_deviance; see deviance_vs_step). beta None fits beta, a number fixes it.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    out = _run(pp, kind, beta, start, _scale(kind), XTOL_POINT, True)
    if with_deviance and not out["fit_note"]:
        out["deviance_step"] = deviance_vs_step(pp, kind, out["params"], out["a"], out["beta"], fixed_beta=beta is not None)
    return out


def profile(ctx, ages, kind, node_mask=None, k_max=None, beta=None, calendar_mask=None, with_deviance=True):
    """profile_prepared on the pieces of a net (prepare_pieces): the one function the recovery stage and the real aging stage call."""
    return profile_prepared(prepare_pieces(ctx, ages, node_mask, k_max, calendar_mask), kind, beta=beta, with_deviance=with_deviance)


def replicate_profile(pp, kind, point, wp, wu, beta=None):
    """The estimate of one bootstrap replicate: a local search around the point on the table reweighted by (wp, wu).

    Hits weigh wp[parent] x wu[uploader], the exposure of a piece wp[node] (as agefit.replicate_fit), the search starts at the
    point's (a, beta) and looks at log tau (or nu) within REPLICATE_SPAN of the point (Nelder-Mead from the point for the
    lognormal). A point without an estimate gives NaN. The same keys as profile_prepared.
    """
    if point["fit_note"]:
        return _nan_result(kind, point["fit_note"])
    hits = np.bincount(pp["hit_cell"], weights=pp["hit_w"] * wp[pp["hit_parent"]] * wu[pp["hit_uploader"]], minlength=pp["n_cells"])
    piece_w = wp[pp["node"]]
    x0 = _x_of(kind, point["params"])
    window = [(max(x - REPLICATE_SPAN, b[0]), min(x + REPLICATE_SPAN, b[1])) for x, b in zip(x0, _scale(kind))]
    start = (float(np.log(point["a"])), float(point["beta"]))
    return _run(pp, kind, beta, start, window, XTOL_REPLICATE, False, hits=hits, piece_w=piece_w, x_init=x0)


# ---------------------------------------------------------------- the month factors of a step fit
def month_factors(rd, p, point, ages):
    """c_m of a step fit (agefit.fit on the table p of the row rd), as an array over the calendar months of ages (0 where unfitted).

    c_m = H_m / sum_b g_b S_mb with S the model exposure (k + a)^beta x seconds of the fit's own a and beta: the month factor the
    step model needs to reproduce the hits of month m. It is the c_m of piece_weights.
    """
    g = np.nan_to_num(np.asarray(point["values"], np.float64), nan=0.0)
    w = np.exp(point["beta"] * np.log(p["k"] + point["a"])) * p["expo"]
    s = np.bincount(p["flat_mb"], weights=w, minlength=p["nm"] * p["nb"]).reshape(p["nm"], p["nb"])
    den = s @ g
    c = np.divide(p["h_m"], den, out=np.zeros_like(den), where=den > 0)
    labels = np.unique(rd["cells"].iloc[rd["kept_idx"]]["month"].to_numpy(np.int64) // int(ages["n_bins"]))
    out = np.zeros(len(ages["calendar_months"]))
    out[np.searchsorted(np.asarray(ages["calendar_months"]), labels)] = c
    return out
