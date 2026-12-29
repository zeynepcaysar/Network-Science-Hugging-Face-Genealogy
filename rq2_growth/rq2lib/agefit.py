"""The joint aging estimator: the attachment kernel (k + a)^beta and a step-function aging curve fitted together (AGE-01; D-01, D-02, D-03).

The model. Expected hits of calendar month m, degree class c and age bin b are  c_m * g_b * E_mcb  with
E_mcb = sum over the (month, k) cells of the class of (k + a)^beta x exposure seconds: a free factor per calendar month (it takes
the arrival volume), one factor per age bin (the aging curve, a step function of the age since the parent's pool entry) and the
kernel. This is the Phase 5 likelihood (rq2lib.kernel) with the age-bin factors inside the month denominator; Phase 5 fitted the
kernel inside one age bin or after a free factor per (month, age bin), which absorbs the curve. Here the curve is a parameter, so beta
is re-estimated with age in the model (D-01). The month factors profile out in closed form: with S_mb = sum_c E_mcb and H_m, H_b
the hit totals of a month and of a bin,

    ll(a, beta, g) = sum_mcb h_mcb log E_mcb + sum_b H_b log g_b - sum_m H_m log(sum_b g_b S_mb)      (up to a constant)

with the analytic gradient in (log a, beta, log g_b). Parameters are (log a, beta, log g_b for every bin with hits other than
the reference bin), g_ref = 1; L-BFGS-B with the tolerances and bounds of rq2lib.kernel, log g in [-LOG_G_MAX, LOG_G_MAX], the
objective divided by the number of hits, and converged = the projected-gradient test of kernel.fit_prepared. With beta given the
parameter is left out (the beta = 1 row Phase 8's M3 reads, D-01).

The curve is a relative rate: only ratios between bins have meaning (the reference bin, REF_BIN = 30-60 days, is 1), and
load.simulate ignores the overall scale. Why not the first bin: 40% of a model's first-day children are the uploader's own
launch children, which no control network has, so a curve normalised to day 0 would fall below every control by construction. A
bin with exposure and no hit has value 0; a bin without exposure has value NaN and no parameter; no hit in the reference bin
gives a fit_note and no estimate (fit never raises on data). The step curve is an average over degrees (Phase 5's separability
share is below 1); it is not the curve of every model.

Data. The pieces are those of agekernel.age_pieces cut at AGE_EDGES_DAYS_FINE (12 bins); the rows are bootstrap.row_data with
the dated parents only (dated_mask: the rep["delayed"] parents leave hits and exposure, the degrees of the others are untouched) and
the headline k_trunc cut-off; all children count, launch activity included (D-03). A replicate reweights hits and exposure with
bootstrap.draw_weights(ctx, r) of the net key pooled4, so replicate r is the one of every Phase 5 stage, and is warm-started at
the point fit.

    ctx, ages = agefit.age_context(net, rep, bounds, months, version, "pooled4")
    rd = agefit.age_row(ctx, ages, node_mask=agefit.dated_mask(rep))
    p = agefit.prepare(rd, ages["n_bins"])
    point = agefit.fit(p)                        # a, beta, values (length 12, reference exactly 1), converged, fit_note
    boot = agefit.replicates(ctx, rd, ages["n_bins"], point, 200)
    limits = agefit.summarise(point, boot)
"""
import warnings

import numpy as np
from scipy import optimize

from rq2lib import agekernel, bootstrap, kernel

ESTIMATOR = "agefit-1"  # stamped in every row of the parameter file
AGE_EDGES_DAYS_FINE = (1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730)  # days since pool entry; 12 bins, finer in the first month (D-02)
N_BINS = len(AGE_EDGES_DAYS_FINE) + 1
REF_BIN = 5           # the 30-60 day bin: fixed in code before any real curve was looked at (see the module docstring)
LOG_G_MAX = 25.0      # bound of log g_b
RESTARTS = kernel.RESTARTS


# ---------------------------------------------------------------- data
def dated_mask(rep):
    """Bool per node: the parents with a date (not delayed); passed as node_mask it removes the delayed parents' hits and exposure."""
    return ~np.asarray(rep["delayed"], bool)


def age_context(net, rep, bounds, months, version, net_key, edges_days=AGE_EDGES_DAYS_FINE):
    """(ctx, ages): the age pieces of the net at edges_days and the bootstrap context built on them (strata = calendar month x bin)."""
    ages = agekernel.age_pieces(net, rep, bounds, months, edges_days=edges_days)
    return bootstrap.net_context(net, rep, bounds, months, version, net_key, pieces=ages), ages


def age_row(ctx, ages, node_mask=None, hit_mask=None, bins=None, calendar_mask=None, k_min=0):
    """bootstrap.row_data of the age strata plus the per-bin tallies of the fit's own hits: a dict.

    node_mask (bool per node) picks the parents, hit_mask (bool per counted hit) removes hits only, bins (age bin indices) and
    calendar_mask (bool per calendar month) pick strata, as agekernel.strata_mask. Extra keys on top of row_data's: n_bins,
    hits_bin (hits of the fit, i.e. of the kept cells, per age bin), expo_bin (exposure seconds), parents_bin (distinct parents
    with a hit of the fit, per bin) and hit_share = n_hits / n_edges_pool (the share of the pool's edges the fit uses as hits).
    """
    n_bins = int(ages["n_bins"])
    month_mask = None
    if bins is not None or calendar_mask is not None:
        month_mask = agekernel.strata_mask(len(ctx["months"]) // n_bins, n_bins, calendar_mask, bins)
    rd = bootstrap.row_data(ctx, node_mask=node_mask, truncate=True, hit_mask=hit_mask, month_mask=month_mask, k_min=k_min)
    cells = rd["cells"]
    kept = rd["cells"].iloc[rd["kept_idx"]]
    bin_kept = kept["month"].to_numpy(np.int64) % n_bins
    hits_bin = np.bincount(bin_kept, weights=kept["hits"].to_numpy(np.float64), minlength=n_bins)
    expo_bin = np.bincount(bin_kept, weights=kept["exposure_s"].to_numpy(np.float64), minlength=n_bins)
    in_fit = rd["kept"][rd["hit_cell"]]
    hit_bin = cells["month"].to_numpy(np.int64)[rd["hit_cell"]][in_fit] % n_bins
    key = np.unique(hit_bin * np.int64(ctx["n_nodes"]) + rd["hit_parent"][in_fit])
    parents_bin = np.bincount(key // ctx["n_nodes"], minlength=n_bins)
    out = dict(rd)
    out.update({"n_bins": n_bins, "hits_bin": np.rint(hits_bin).astype(np.int64), "expo_bin": expo_bin, "parents_bin": parents_bin,
                "hit_share": rd["n_hits"] / rd["n_edges_pool"] if rd["n_edges_pool"] else float("nan")})
    return out


def prepare_arrays(label, k, hits, expo, cls_of_k, n_bins):
    """The fit table of cells given as arrays: stratum label (calendar month x n_bins + bin), degree k, hits, exposure seconds.

    cls_of_k maps a degree to its class (bins.degree_classes). The table keeps the index of every cell into the dense
    (month, class, bin) and (month, bin) tables, so reweight and the likelihood are bincounts.
    """
    label = np.asarray(label, np.int64)
    k = np.asarray(k, np.int64)
    n_bins = int(n_bins)
    bin_of = label % n_bins
    _, month_index = np.unique(label // n_bins, return_inverse=True)
    month_index = np.asarray(month_index, np.int64).ravel()
    cls = np.asarray(cls_of_k, np.int64)[k] if len(k) else np.zeros(0, np.int64)
    n_months = int(month_index.max()) + 1 if len(month_index) else 0
    n_classes = int(cls.max()) + 1 if len(cls) else 0
    base = {"k": k.astype(np.float64), "mi": month_index, "bn": bin_of, "flat_mb": month_index * n_bins + bin_of,
            "flat_mcb": (month_index * n_classes + cls) * n_bins + bin_of, "nm": n_months, "nc": n_classes, "nb": n_bins}
    return reweight(base, hits, expo)


def prepare(rd, n_bins):
    """The fit table of a row (age_row): its kept cells, those with k <= k_trunc (an empty table when the row keeps none)."""
    cells = rd["cells"].iloc[rd["kept_idx"]]
    return prepare_arrays(cells["month"].to_numpy(np.int64), cells["k"].to_numpy(np.int64), cells["hits"].to_numpy(np.float64),
                          cells["exposure_s"].to_numpy(np.float64), rd["cls_of_k"], n_bins)


def reweight(p, hits, expo):
    """A new table with the cell hits and exposure replaced (same cells), for a bootstrap replicate; hits and expo per cell of p."""
    hits = np.asarray(hits, np.float64)
    expo = np.asarray(expo, np.float64)
    nm, nc, nb = p["nm"], p["nc"], p["nb"]
    h_mcb = np.bincount(p["flat_mcb"], weights=hits, minlength=nm * nc * nb)
    h_mb = np.bincount(p["flat_mb"], weights=hits, minlength=nm * nb).reshape(nm, nb)
    out = {name: p[name] for name in ("k", "mi", "bn", "flat_mb", "flat_mcb", "nm", "nc", "nb")}
    out.update({"hits": hits, "expo": expo, "h_mcb": h_mcb, "pos": h_mcb > 0, "h_mb": h_mb, "h_m": h_mb.sum(axis=1),
                "h_b": h_mb.sum(axis=0), "expo_b": np.bincount(p["bn"], weights=expo, minlength=nb), "n_hits": float(hits.sum())})
    return out


# ---------------------------------------------------------------- likelihood
def loglik_grad(p, log_a, beta, g):
    """(ll, d ll / d log a, d ll / d beta, d ll / d log g_b per bin) at the point; g is the value of every bin (0 for a bin without hits).

    ll is the log-likelihood with the month factors profiled out, up to a constant (see the module docstring). A bin with g = 0
    must have no hits (ll is -inf otherwise).
    """
    g = np.asarray(g, np.float64)
    a = float(np.exp(log_a))
    lk = np.log(p["k"] + a)
    w = np.exp(beta * lk) * p["expo"]
    e = np.bincount(p["flat_mcb"], weights=w, minlength=p["nm"] * p["nc"] * p["nb"])
    s = np.bincount(p["flat_mb"], weights=w, minlength=p["nm"] * p["nb"]).reshape(p["nm"], p["nb"])
    den = s @ g
    pos, h_m, h_b = p["pos"], p["h_m"], p["h_b"]
    live = h_m > 0
    if (h_b[g <= 0] > 0).any() or (den[live] <= 0).any() or (e[pos] <= 0).any():
        return -np.inf, 0.0, 0.0, np.zeros(p["nb"])
    log_g = np.log(g, out=np.zeros_like(g), where=g > 0)
    ll = float(np.sum(p["h_mcb"][pos] * np.log(e[pos])) + np.sum(h_b * log_g) - np.sum(h_m[live] * np.log(den[live])))
    ratio = np.divide(h_m, den, out=np.zeros_like(den), where=den > 0)
    coef = np.divide(p["h_mcb"], e, out=np.zeros_like(e), where=e > 0)[p["flat_mcb"]] - ratio[p["mi"]] * g[p["bn"]]
    gw = coef * w
    d_bin = h_b - g * (s * ratio[:, None]).sum(axis=0)
    return ll, float(np.sum(gw * beta * a / (p["k"] + a))), float(np.sum(gw * lk)), d_bin


def loglik(p, a, beta, values):
    """The profile log-likelihood at (a, beta) and the bin values (NaN counts as 0): the function fit maximises."""
    g = np.nan_to_num(np.asarray(values, np.float64), nan=0.0)
    return loglik_grad(p, float(np.log(a)), float(beta), g)[0]


# ---------------------------------------------------------------- fit
def _empty(p, note):
    nb = p["nb"]
    return {"a": float("nan"), "beta": float("nan"), "values": np.full(nb, np.nan), "loglik": float("nan"), "converged": False,
            "a_at_bound": False, "fit_note": note, "n_hits": float(p["n_hits"]), "active": np.zeros(nb, bool)}


def _initial(p, beta, active, ref, free):
    """Start point: a = 1, beta = 1 (or the given beta), and the bin factors from one closed-form sweep at that kernel."""
    b0 = 1.0 if beta is None else float(beta)
    w = np.exp(b0 * np.log(p["k"] + 1.0)) * p["expo"]
    s = np.bincount(p["flat_mb"], weights=w, minlength=p["nm"] * p["nb"]).reshape(p["nm"], p["nb"]) * active[None, :]
    tot = s.sum(axis=1)
    c_m = np.divide(p["h_m"], tot, out=np.zeros_like(tot), where=tot > 0)
    den_b = (c_m[:, None] * s).sum(axis=0)
    g = np.divide(p["h_b"], den_b, out=np.ones_like(den_b), where=den_b > 0)
    g = g / g[ref]
    return np.log(np.clip(g[free], np.exp(-LOG_G_MAX), np.exp(LOG_G_MAX)))


def fit(p, beta=None, start=None, ref_bin=REF_BIN):
    """Maximum likelihood of the joint model on a fit table: a dict.

    Keys: a, beta, values (length n_bins; the reference bin is exactly 1, a bin with exposure and no hit 0, a bin without
    exposure NaN), loglik, converged (the projected-gradient test of the per-hit objective, restarted from the point while it
    improves, as kernel.fit_prepared), a_at_bound, fit_note, n_hits and active (bins with a parameter or the reference). beta
    None fits beta; a number fixes it (1.0 is the M3 row). start is a dict of a previous fit (a, beta, values) used as the start
    point (a bootstrap replicate warm-starts at the point). fit_note is empty on a fit and else says why there is none ("no hits",
    "no hit in the reference bin"); the numbers are then NaN. Never raises on data.
    """
    nb = p["nb"]
    if not p["n_hits"] > 0:
        return _empty(p, "no hits")
    ref = int(ref_bin)
    active = (p["h_b"] > 0) & (p["expo_b"] > 0)
    if not active[ref]:
        return _empty(p, "no hit in the reference bin")
    free = np.flatnonzero(active & (np.arange(nb) != ref))
    fixed = beta is not None
    lo_log_a, hi_log_a = np.log(kernel.A_MIN), np.log(kernel.A_MAX)
    bounds = [(lo_log_a, hi_log_a)] + ([] if fixed else [(kernel.BETA_MIN, kernel.BETA_MAX)]) + [(-LOG_G_MAX, LOG_G_MAX)] * len(free)

    def values_of(x):
        g = np.zeros(nb)
        g[ref] = 1.0
        g[free] = np.exp(x[1 if fixed else 2:])
        return g

    scale = float(p["n_hits"])

    def objective(x):
        b = float(beta) if fixed else float(x[1])
        ll, d_la, d_beta, d_bin = loglik_grad(p, x[0], b, values_of(x))
        if not np.isfinite(ll):
            return 1e300, np.zeros_like(x)
        grad = np.concatenate([[d_la], [] if fixed else [d_beta], d_bin[free]])
        return -ll / scale, -grad / scale

    x0 = None
    if start is not None and np.isfinite(start["a"]):
        guess = np.asarray(start["values"], np.float64)[free]
        if (np.isfinite(guess) & (guess > 0)).all():
            x0 = np.concatenate([[np.log(start["a"])], [] if fixed else [start["beta"]], np.log(guess)])
    if x0 is None:
        x0 = np.concatenate([[0.0], [] if fixed else [1.0], _initial(p, beta, active, ref, free)])
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

    def descend(x_start):
        res = optimize.minimize(objective, x_start, jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"ftol": kernel.LBFGS_FTOL, "gtol": kernel.LBFGS_GTOL, "maxiter": kernel.LBFGS_MAXITER})
        return res.x, -float(res.fun) * scale

    def passes(x):
        return bool(np.max(np.abs(kernel._projected_gradient(x, objective(x)[1], bounds))) < kernel.GRAD_OK)

    x, ll = descend(x0)
    converged = passes(x)
    for _ in range(RESTARTS):
        if converged:
            break
        x_r, ll_r = descend(x)
        if not ll_r > ll:
            break
        x, ll, converged = x_r, ll_r, passes(x_r)
    g = values_of(x)
    values = np.full(nb, np.nan)
    values[p["expo_b"] > 0] = 0.0
    values[active] = g[active]
    values[ref] = 1.0
    return {"a": float(np.exp(x[0])), "beta": float(beta) if fixed else float(x[1]), "values": values, "loglik": float(ll),
            "converged": bool(converged), "a_at_bound": bool(np.exp(x[0]) <= kernel.A_MIN * (1 + kernel.BOUND_RTOL)),
            "fit_note": "", "n_hits": scale, "active": active}


# ---------------------------------------------------------------- bootstrap
def replicate_fit(p, rd, wp, wu, point, beta=None, ref_bin=REF_BIN):
    """The fit of one reweighted table: hits weigh w_parent x w_uploader, exposure w_parent, warm-started at the point fit."""
    hits = np.bincount(rd["hit_cell"], weights=wp[rd["hit_parent"]] * wu[rd["hit_uploader"]], minlength=len(rd["cells"]))
    expo = rd["xt"] @ wp
    kept = rd["kept_idx"]
    return fit(reweight(p, hits[kept], expo[kept]), beta=beta, start=point, ref_bin=ref_bin)


def replicates(ctx, rd, n_bins, point, reps, beta=None, start_rep=0, ref_bin=REF_BIN):
    """The estimates of replicates start_rep .. start_rep + reps - 1 on the shared weights bootstrap.draw_weights(ctx, r).

    Returns arrays a, beta (reps), values (reps x n_bins) and converged (reps), NaN for a replicate without an estimate. The
    replicates are numbered, so replicates(.., 3) then (.., 3, start_rep=3) equals (.., 6). A point without a fit gives all NaN.
    """
    n_bins = int(n_bins)
    out = {"a": np.full(reps, np.nan), "beta": np.full(reps, np.nan), "values": np.full((reps, n_bins), np.nan),
           "converged": np.zeros(reps, bool)}
    if point["fit_note"] or reps <= 0:
        return out
    p = prepare(rd, n_bins)
    for i in range(reps):
        wp, wu = bootstrap.draw_weights(ctx, start_rep + i)
        res = replicate_fit(p, rd, wp, wu, point, beta=beta, ref_bin=ref_bin)
        if not res["fit_note"]:
            out["a"][i], out["beta"][i], out["values"][i], out["converged"][i] = res["a"], res["beta"], res["values"], res["converged"]
    return out


def _limits(values, axis=0):
    """(2.5%, 97.5%) percentiles of the finite values along axis by linear interpolation; NaN where there are none."""
    values = np.asarray(values, np.float64)
    finite = np.where(np.isfinite(values), values, np.nan)
    lo, hi = 100 * (1 - bootstrap.CI_LEVEL) / 2, 100 * (1 + bootstrap.CI_LEVEL) / 2
    count = np.isfinite(values).sum(axis=axis)
    with warnings.catch_warnings():  # an all-NaN slice is a bin without any finite replicate: NaN limits, no warning
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanpercentile(finite, [lo, hi], axis=axis, method="linear") if values.shape[axis] else np.full((2,) + count.shape, np.nan)
    out = np.where(count > 0, out, np.nan)
    return out[0], out[1]


def summarise(point, boot):
    """The interval columns of a fit: percentile limits of a, beta and every bin value over the replicates, and the replicate counts.

    Keys: a_lo, a_hi, beta_lo, beta_hi, values_lo, values_hi (arrays over the bins), n_boot (replicates asked for) and
    n_boot_failed (replicates without an estimate). The limits are plain percentiles of the replicates (not bias-corrected),
    conditional on the headline cut-off k_trunc, as in rq2lib.bootstrap; NaN where there is no finite replicate.
    """
    a_lo, a_hi = _limits(boot["a"])
    b_lo, b_hi = _limits(boot["beta"])
    v_lo, v_hi = _limits(boot["values"], axis=0) if len(boot["a"]) else (np.full(len(point["values"]), np.nan),) * 2
    return {"a_lo": float(a_lo), "a_hi": float(a_hi), "beta_lo": float(b_lo), "beta_hi": float(b_hi),
            "values_lo": np.atleast_1d(v_lo), "values_hi": np.atleast_1d(v_hi), "n_boot": int(len(boot["a"])),
            "n_boot_failed": int((~np.isfinite(np.asarray(boot["a"]))).sum())}
