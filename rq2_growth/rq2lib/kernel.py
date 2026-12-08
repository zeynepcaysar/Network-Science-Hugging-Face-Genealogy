"""Attachment-kernel estimators on the (month, degree) sufficient statistics: the nonparametric Pi(k)/Pi(1) by IPF, the
parametric A_k = (k + a)^beta by Poisson maximum likelihood, and its naive profile-likelihood CI (KERN-09; D-01, D-13, D-14).

The model: the hits in month m at degree class c are Poisson with mean c_m * A_c * exposure[m, c], where exposure is the exact
node time spent at that degree (rq2lib.exposure) and c_m is a free factor per calendar month. The month factors are profiled
out, never averaged: the kernel is estimated from all months at once, not as a mean of monthly curves (D-01), so a month with
a different arrival volume moves c_m and nothing else. This is a PAFit-style estimator (a flagged assumption: the model of the
paper is the same Poisson form, but the binning and the (k + a)^beta family are this project's choice).

ipf(cells, cls_of_k) alternates the two closed-form updates A_c = sum_m h / sum_m c_m E and c_m = sum_c h / sum_c A_c E until
the relative change of A is below IPF_TOL, normalised so that the class of k = 1 is 1 (Pi(k)/Pi(1)).

fit_power(cells, cls_of_k) maximises the likelihood over (log a, beta). With the month factors profiled out (c_m = H_m /
sum_c E_mc, H_m the hits of month m) the log-likelihood is  sum_mc h_mc log E_mc - sum_m H_m log(sum_c E_mc), where E_mc =
sum_{k in c} (k + a)^beta * exposure[m, k]: the exact weights of every degree in the class, not a class midpoint. k = 0 is part
of the fit (D-14: the family pool is complete, so the k = 0 parents are all exposed). a is bounded below by A_MIN: the profile
is nearly flat in log a close to the bound, so the L-BFGS-B point is compared with the best point on the bound and the better
one is kept (Pitfall 1); a_at_bound says which happened. converged is the projected-gradient test of the per-hit objective at the
returned point (max |pg| < GRAD_OK, components that push against an active bound are zeroed), never the optimiser's status (WR-01):
L-BFGS-B can stop on round-off with the optimum already reached. Every point that passes the gradient test is also compared with
the best a at its beta (PROFILE_TOL), because the log a gradient is O(a) when k = 0 carries no hits, so on the bound or a hair
above it the gradient cannot tell a stalled point from the optimum. A point that fails that comparison has stalled on the plateau
(a start on the bound, such as the bootstrap warm start of a bound point estimate, leaves L-BFGS-B there): the fit is restarted
from the best a at that beta. A point that fails the gradient test is restarted from itself: L-BFGS-B can stop on a relative
reduction of f short of the optimum (a fresh descent resumes it), and a kept bound candidate can have its log a gradient pointing
inward. Either way the better point is kept and tested again, and this repeats while the point improves, at most RESTARTS times
(on a small interior a the plateau is a ridge in (log a, beta): each restart moves a, L-BFGS-B then moves beta and stops, so it
can take several). The joint fits do the same for every group. A point that passes both tests at once is never restarted. The
profile check holds beta fixed, so it cannot see a second peak of the profile over log a at another beta: a fit can pass both
tests on the lower of two peaks. fit_prepared therefore also scans the profile over a on SCAN_GRID log-spaced values with beta
maximised at each (as fekernel.fit_fe scans its exact profile) and restarts from a grid point that beats the fit (WR-05). The
point fits of fit_joint with a shared beta or a shared (a, beta) scan the same way (WR-03): the grid values of the groups are
summed at a common beta (or a common a and beta), which is the log-likelihood at a real point of the shared model, so the
unrestricted fit, which scans, can no longer beat a shared fit by sitting on a higher peak than the shared search found. The
warm-started replicate fits of the bootstrap (fit_joint with a start) do not scan, and a peak narrower than the grid spacing
can be missed (rq2_growth/README.md, "Bootstrap replicates").

profile_ci(cells, cls_of_k, fit) gives profile-likelihood limits (twice the log-likelihood drop equals the chi-square(1)
quantile). The CI is naive (D-13): it treats the events as independent, and the label is CI_LABEL wherever it is shown. It
recomputes the log-likelihood at the fit's own (a, beta) and raises ValueError when the profile there beats it by more than
PROFILE_TOL: a fit that is not the maximum has no meaningful CI (WR-02).

    cls_of_k, classes = bins.degree_classes(kmax)
    pi = kernel.ipf(cells, cls_of_k)["pi"]
    fit = kernel.fit_power(cells, cls_of_k)
    ci = kernel.profile_ci(cells, cls_of_k, fit)

The cluster bootstrap refits many reweighted tables without rebuilding DataFrames (D-05, D-06); fit_power and ipf are thin
wrappers over the prepared versions:

    p = kernel.prepare(cells, cls_of_k)
    fit = kernel.fit_prepared(kernel.reweight(p, hits, expo), start=...)
    lr, p_value = kernel.lr_beta(p, fit)

A group comparison fits several groups at once, each with its own cells and its own profiled month factors (the factors of one
group never borrow from another): fit_joint(ps, share) leaves a and beta free per group ('none'), shares beta ('beta') or shares
both ('both'), and joint_lr gives the naive likelihood-ratio tests of equal beta and then of equal a given a shared beta, the
D-10 order. joint_info is the observed information of a joint fit, which bootstrap.joint_test inverts into the naive covariance
that the design-effect (Rao-Scott) adjustment of the group tests needs (D-06, D-10, D-12):

    lr = kernel.joint_lr([p_llama, p_mistral, p_qwen, p_gemma])    # lr["lr_beta"], lr["lr_a"] with G - 1 degrees of freedom

Every start point, tolerance and iteration cap is fixed, so two runs on the same cells return bit-identical numbers.
"""
import numpy as np
from scipy import optimize, sparse, stats

CI_LABEL = "naive: events treated as independent; cluster bootstrap in Phase 5"  # D-13: the only wording allowed for the pilot CI; verbatim in the pilot outputs, so it names Phase 5 as the planned bootstrap
A_MIN = 1e-6        # lower bound of a (Pitfall 1: an MLE of a at or below 0 is reported as this bound, not as an interior value)
A_MAX = 1e3         # upper bound of a
BETA_MIN = -1.0     # lower bound of beta
BETA_MAX = 4.0      # upper bound of beta
IPF_TOL = 1e-10     # stop when the largest relative change of A between two sweeps is below this
IPF_MAX_ITER = 10000  # cap on IPF sweeps; converged is False when it is reached
LEVEL = 0.95        # confidence level of the profile CI
GRAD_OK = 1e-6      # converged when the projected gradient of the per-hit objective is below this (measured 1.1e-8 at a true optimum)

# L-BFGS-B tolerances on the log-likelihood per hit; the optimiser may stop on round-off, converged no longer reads its status (WR-01)
LBFGS_FTOL = 1e-15
LBFGS_GTOL = 1e-9
LBFGS_MAXITER = 500
XATOL = 1e-10       # tolerance of the bounded scalar searches (profile over one parameter, bound candidate)
BRENT_XTOL = 1e-10  # tolerance of the CI limits
START = (0.0, 1.0)  # start point of the fit: (log a, beta), that is a = 1 and beta = 1
BOUND_RTOL = 1e-9   # an L-BFGS-B a within this relative distance of A_MIN counts as on the bound
PROFILE_TOL = 1e-6  # profile_ci refuses a fit when the profile at its own parameters beats its loglik by more than this (WR-02)
RESTARTS = 10       # cap on the restarts of one fit_prepared call (after either test fails); fit_joint allows G more rounds for held groups
SCAN_GRID = 8       # log-spaced values of a in the profile scan of fit_prepared (every 1.3 decades over [A_MIN, A_MAX], as fekernel.PROFILE_GRID)
SCAN_BETAS = 11     # beta values per grid a in the scan, every 0.5 over [BETA_MIN, BETA_MAX], then one parabola vertex
PROFILE_STEP = 1e-3  # step in beta of the second central difference behind profile_var_beta
JOINT_STEP = 1e-4   # step in log a and beta of the central differences of the gradient behind joint_info
SHARES = ("none", "beta", "both")  # which shape parameters the groups of fit_joint have in common


# ---------------------------------------------------------------- arrays
def prepare(cells, cls_of_k):
    """Dense arrays of the cells: month and (month, class) index per cell, hits per (month, class) and per month, float exposure.

    The dict is what fit_prepared, ipf_prepared, reweight, profile_var_beta and lr_beta take; ValueError for no cells or degrees
    outside cls_of_k.
    """
    cls_of_k = np.asarray(cls_of_k, np.int64)
    k = cells["k"].to_numpy(np.int64)
    if len(k) == 0:
        raise ValueError("no cells")
    if k.min() < 0 or k.max() >= len(cls_of_k):
        raise ValueError(f"cell degrees run outside the {len(cls_of_k)} degrees covered by cls_of_k")
    months, month_index = np.unique(cells["month"].to_numpy(np.int64), return_inverse=True)
    n_months, n_classes = len(months), int(cls_of_k.max()) + 1
    hits = cells["hits"].to_numpy(np.float64)
    flat = month_index * n_classes + cls_of_k[k]
    h_mc = np.bincount(flat, weights=hits, minlength=n_months * n_classes)
    h_m = np.bincount(month_index, weights=hits, minlength=n_months)
    return {"k": k.astype(np.float64), "expo": cells["exposure_s"].to_numpy(np.float64), "flat": flat, "month": month_index,
            "n_months": n_months, "n_classes": n_classes, "h_mc": h_mc, "h_m": h_m, "n_hits": cells["hits"].sum(),
            "pos_mc": h_mc > 0, "pos_m": h_m > 0, "cls_of_k": cls_of_k, "scan_cache": {}}


def reweight(p, hits, expo):
    """A new prepared dict with the cell hits and exposure replaced (same cells, same classes), for a bootstrap replicate.

    hits and expo hold one value per cell, in the order of the cells given to prepare; k, flat, month and cls_of_k are shared with p.
    """
    hits = np.asarray(hits, np.float64)
    expo = np.asarray(expo, np.float64)
    h_mc = np.bincount(p["flat"], weights=hits, minlength=p["n_months"] * p["n_classes"])
    h_m = np.bincount(p["month"], weights=hits, minlength=p["n_months"])
    return {"k": p["k"], "expo": expo, "flat": p["flat"], "month": p["month"], "n_months": p["n_months"],
            "n_classes": p["n_classes"], "h_mc": h_mc, "h_m": h_m, "n_hits": hits.sum(), "pos_mc": h_mc > 0, "pos_m": h_m > 0,
            "cls_of_k": p["cls_of_k"], "scan_cache": p["scan_cache"]}


def _projected_gradient(x, grad, bounds):
    """grad with every component zeroed that pushes x against an active bound (lower bound with grad > 0, upper with grad < 0)."""
    pg = np.array(grad, dtype=np.float64)
    for i, (lo, hi) in enumerate(bounds):
        if x[i] <= lo + BOUND_RTOL * max(1.0, abs(lo)) and pg[i] > 0:
            pg[i] = 0.0
        elif x[i] >= hi - BOUND_RTOL * max(1.0, abs(hi)) and pg[i] < 0:
            pg[i] = 0.0
    return pg


def _weights(p, a, beta):
    return np.exp(beta * np.log(p["k"] + a)) * p["expo"]


def _loglik(p, a, beta):
    """Profiled log-likelihood at (a, beta): sum h_mc log E_mc - sum_m H_m log(sum_c E_mc)."""
    w = _weights(p, a, beta)
    e_mc = np.bincount(p["flat"], weights=w, minlength=p["n_months"] * p["n_classes"])
    s_m = np.bincount(p["month"], weights=w, minlength=p["n_months"])
    return float(np.sum(p["h_mc"][p["pos_mc"]] * np.log(e_mc[p["pos_mc"]])) - np.sum(p["h_m"][p["pos_m"]] * np.log(s_m[p["pos_m"]])))


def _loglik_grad(p, log_a, beta):
    """(profiled log-likelihood, gradient in (log a, beta))."""
    a = np.exp(log_a)
    lk = np.log(p["k"] + a)
    w = np.exp(beta * lk) * p["expo"]
    e_mc = np.bincount(p["flat"], weights=w, minlength=p["n_months"] * p["n_classes"])
    s_m = np.bincount(p["month"], weights=w, minlength=p["n_months"])
    ll = np.sum(p["h_mc"][p["pos_mc"]] * np.log(e_mc[p["pos_mc"]])) - np.sum(p["h_m"][p["pos_m"]] * np.log(s_m[p["pos_m"]]))
    e_cell, s_cell = e_mc[p["flat"]], s_m[p["month"]]
    coef = (np.divide(p["h_mc"][p["flat"]], e_cell, out=np.zeros_like(w), where=e_cell > 0)
            - np.divide(p["h_m"][p["month"]], s_cell, out=np.zeros_like(w), where=s_cell > 0))
    gw = coef * w
    return float(ll), np.array([np.sum(gw * beta * a / (p["k"] + a)), np.sum(gw * lk)])


# ---------------------------------------------------------------- IPF
def ipf(cells, cls_of_k):
    """Nonparametric kernel by iterative proportional fitting: {"pi", "month_factor", "n_iter", "converged"}.

    pi[c] is A_c / A_(class of k = 1) for every class of cls_of_k (NaN for a class without exposure); month_factor[m] is c_m in
    sorted month order. ValueError when the class of k = 1 has no hits (nothing to normalise by).
    """
    return ipf_prepared(prepare(cells, cls_of_k))


def ipf_prepared(p, strict=True):
    """ipf on a prepared dict (prepare or reweight): the same dict as ipf.

    With strict=False a table whose class of k = 1 has no hits returns pi and month_factor all NaN, n_iter 0 and converged False
    instead of raising (a bootstrap replicate can lose that class); cls_of_k not covering k = 1 still raises.
    """
    n_months, n_classes = p["n_months"], p["n_classes"]
    h = p["h_mc"].reshape(n_months, n_classes)
    e = np.bincount(p["flat"], weights=p["expo"], minlength=n_months * n_classes).reshape(n_months, n_classes)
    if len(p["cls_of_k"]) < 2:
        raise ValueError("cls_of_k must cover k = 1, the normalising degree")
    one = int(p["cls_of_k"][1])
    if h[:, one].sum() <= 0:
        if not strict:
            return {"pi": np.full(n_classes, np.nan), "month_factor": np.full(n_months, np.nan), "n_iter": 0, "converged": False}
        raise ValueError("no hit in the class of k = 1, so Pi(k) / Pi(1) has no normalising class")
    h_c, h_m = h.sum(axis=0), h.sum(axis=1)
    a, c_m = np.ones(n_classes), np.ones(n_months)
    converged, n_iter = False, 0
    for n_iter in range(1, IPF_MAX_ITER + 1):
        den = c_m @ e
        a_new = np.divide(h_c, den, out=np.zeros(n_classes), where=den > 0)
        a_new = a_new / a_new[one]
        den_m = e @ a_new
        c_m = np.divide(h_m, den_m, out=np.zeros(n_months), where=den_m > 0)
        top = np.maximum(a_new, a)
        change = np.max(np.divide(np.abs(a_new - a), top, out=np.zeros(n_classes), where=top > 0))
        a = a_new
        if change < IPF_TOL:
            converged = True
            break
    pi = np.where(e.sum(axis=0) > 0, a, np.nan)
    return {"pi": pi, "month_factor": c_m, "n_iter": n_iter, "converged": converged}


# ---------------------------------------------------------------- Poisson ML
def profile_loglik(cells, cls_of_k, a, beta):
    """Log-likelihood at (a, beta) with the month factors profiled out (constants dropped consistently).

    No stage calls it; it is the reference likelihood of the tests (profiles, offsets, grid checks of the fit), kept in the module
    so they evaluate the same function the fit maximises (IN-08).
    """
    return _loglik(prepare(cells, cls_of_k), float(a), float(beta))


def fit_power(cells, cls_of_k):
    """Maximum-likelihood (a, beta) of A_k = (k + a)^beta: {"a", "beta", "loglik", "a_at_bound", "converged", "n_hits"}.

    a_at_bound is True when the MLE sits on A_MIN; the returned a is then the constant A_MIN itself. converged is the projected-
    gradient test at the returned point (WR-01), also when the bound candidate is kept; a point that fails it is restarted from
    itself (see fit_prepared), so converged False means the restarts did not reach a point that passes. The gradient in log a is
    O(a) wherever k >= 1, so on the bound or a hair above it the test cannot see a stall: every point that passes it must also
    match the best a at its beta (_best_over_log_a within PROFILE_TOL), else it is restarted from that a and converged is the test
    at the better point. n_hits is an int when the cells carry integer hits.
    """
    p = prepare(cells, cls_of_k)
    fit = fit_prepared(p)
    if np.issubdtype(cells["hits"].dtype, np.integer):
        fit["n_hits"] = int(p["n_hits"])
    return fit


def fit_prepared(p, start=START, scan=True):
    """fit_power on a prepared dict (prepare or reweight), from the start point (log a, beta); n_hits is a float.

    Same dict and same meaning of every key as fit_power. ValueError when the table has no hits. A point that passes the gradient
    test but whose beta has a better a (the profile check) has stalled on the plateau, on A_MIN or a hair above it, which is
    where a start on the bound leaves L-BFGS-B (the bootstrap warm start of a point estimate on the bound): L-BFGS-B is then
    restarted from the profile's best a at that beta. A point that fails the gradient test is restarted from itself: L-BFGS-B
    stopped short of the optimum (a relative-reduction stop, which a descent with fresh quasi-Newton memory resumes), or the
    bound candidate was kept with its log a gradient pointing inward. L-BFGS-B only descends, so the restart from the point never
    trades it for a worse one (a restart from START could land on the lower of two peaks, and cannot repair a fit whose start is
    START). Either way the better point is kept and both tests run again at it, at most RESTARTS times while the point improves.
    A fit that passes both tests at once is never restarted, so its numbers are those it had before the restarts existed.

    scan (default True, WR-05) adds a third test for the point that passes the other two: the profile over a on SCAN_GRID
    log-spaced values with beta maximised at each (_scan_profile). The profile check holds beta fixed, so it cannot see a second
    peak at another beta; a grid value above the point's loglik by more than PROFILE_TOL puts it on the lower of two peaks and
    L-BFGS-B restarts from that grid point, under the same RESTARTS cap, and converged also requires that the final point passes
    the scan. A grid value is the log-likelihood at a real point, so a fit that sits on the global maximum is never flagged
    and keeps exactly the numbers it had without the scan (scan=False reproduces the fit without it, for the tests).
    """
    if not p["n_hits"] > 0:
        raise ValueError("no hits to fit")
    scale = float(p["n_hits"])

    def objective(x):
        ll, grad = _loglik_grad(p, x[0], x[1])
        return -ll / scale, -grad / scale

    bounds = [(np.log(A_MIN), np.log(A_MAX)), (BETA_MIN, BETA_MAX)]

    def descend(x0):
        """(a, beta, loglik, at_bound) of L-BFGS-B from x0 = (log a, beta); an a within BOUND_RTOL of A_MIN is set to A_MIN."""
        res = optimize.minimize(objective, np.array(x0), jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"ftol": LBFGS_FTOL, "gtol": LBFGS_GTOL, "maxiter": LBFGS_MAXITER})
        a, beta = float(np.exp(res.x[0])), float(res.x[1])
        loglik = _loglik(p, a, beta)
        at_bound = a <= A_MIN * (1 + BOUND_RTOL)
        if at_bound:
            a = A_MIN
            loglik = _loglik(p, a, beta)
        return a, beta, loglik, at_bound

    def gradient_ok(a, beta):
        """The projected-gradient test of the per-hit objective at (a, beta) (WR-01)."""
        x_hat = np.array([np.log(a), beta])
        return bool(np.max(np.abs(_projected_gradient(x_hat, objective(x_hat)[1], bounds))) < GRAD_OK)

    def passes(a, beta, loglik):
        """(converged, restart start): the gradient test, the profile check at this beta and, if scan, the profile scan over a.

        A failed test names where L-BFGS-B restarts: from the point itself after a gradient failure (it stopped short), from the
        best a at this beta after a failed profile check (stalled on the plateau), from the best grid point after a failed scan
        (the lower of two peaks). The tests run in that order and the first failure ends the check.
        """
        if not gradient_ok(a, beta):
            return False, (float(np.log(a)), beta)
        # the log a gradient is a beta / (k + a) = O(a) for every cell with k >= 1, so on A_MIN or a hair above it the test
        # cannot tell a stalled point from the optimum when k = 0 has no hits: compare with the best a at this beta, as
        # profile_ci does (WR-01)
        best, log_a_best = _best_log_a(lambda a_: _loglik(p, a_, beta))
        if not best <= loglik + PROFILE_TOL:
            return False, (log_a_best, beta)
        if scan:
            value, log_a_grid, beta_grid = _scan_profile(p)
            if not value <= loglik + PROFILE_TOL:
                return False, (log_a_grid, beta_grid)
        return True, None

    a, beta, loglik, at_bound = descend(start)
    # the profile is nearly flat in log a near the bound, so L-BFGS-B can stop short of it: try the bound itself
    on_bound = optimize.minimize_scalar(lambda b: -_loglik(p, A_MIN, b), bounds=(BETA_MIN, BETA_MAX), method="bounded",
                                        options={"xatol": XATOL})
    if -on_bound.fun >= loglik:
        # the scalar search's own flag says nothing about log a: the tests below are run at the bound point like at an interior one
        a, beta, loglik, at_bound = A_MIN, float(on_bound.x), float(-on_bound.fun), True
    converged, restart = passes(a, beta, loglik)
    for _ in range(RESTARTS):
        if converged:
            break
        # failed a test: restart from where it points (see passes), keep the better point and run the tests again at it. L-BFGS-B
        # moves mostly beta from a restart on the plateau, so a ridge in (log a, beta) takes several rounds
        a_r, beta_r, loglik_r, at_bound_r = descend(restart)
        if not loglik_r > loglik:
            break
        a, beta, loglik, at_bound = a_r, beta_r, loglik_r, at_bound_r
        converged, restart = passes(a, beta, loglik)
    return {"a": a, "beta": beta, "loglik": loglik, "a_at_bound": bool(at_bound), "converged": converged,
            "n_hits": float(p["n_hits"])}


def _scan_loglik(p):
    """loglik_of(w): the log-likelihoods of the columns of w, the cell weights (cells x betas), with the month factors profiled out.

    The sparse sums depend on the cells only, so every reweighted table of one prepare shares them (p["scan_cache"]).
    """
    n_cells = len(p["k"])
    cache = p["scan_cache"]
    if not cache:
        cell = np.arange(n_cells)
        cache["s_mc"] = sparse.csr_matrix((np.ones(n_cells), (p["flat"], cell)), shape=(p["n_months"] * p["n_classes"], n_cells))
        cache["s_m"] = sparse.csr_matrix((np.ones(n_cells), (p["month"], cell)), shape=(p["n_months"], n_cells))
    s_mc, s_m = cache["s_mc"], cache["s_m"]
    pos_mc, pos_m = p["pos_mc"], p["pos_m"]
    h_mc, h_m = p["h_mc"][pos_mc], p["h_m"][pos_m]

    def loglik_of(w):
        return h_mc @ np.log((s_mc @ w)[pos_mc]) - h_m @ np.log((s_m @ w)[pos_m])

    return loglik_of


def _scan_weights(p, log_a, grid, step):
    """(w, log_k): the cell weights exp(beta log(k + a)) x exposure for every beta of the equally spaced grid, as a betas x cells array.

    One exp per cell, then a running product by exp(step log_k).
    """
    log_k = np.log(p["k"] + np.exp(log_a))
    w = np.empty((len(grid), len(p["k"])))
    w[0] = np.exp(grid[0] * log_k) * p["expo"]
    ratio = np.exp(step * log_k)
    for j in range(1, len(grid)):
        np.multiply(w[j - 1], ratio, out=w[j])
    return w, log_k


def _scan_profile(p):
    """(largest value, log a, beta) of the profile over log a on SCAN_GRID log-spaced values of [A_MIN, A_MAX], beta maximised at each.

    At every grid a the log-likelihood is evaluated for all SCAN_BETAS values of beta in one matrix operation (the cell weights
    exp(beta log(k + a)) x exposure as a betas x cells array, summed into the (month, class) and month sums by sparse matrices),
    and the best of them is refined by the vertex of the parabola through it and its two neighbours, when that is concave. Every
    value is the log-likelihood at a real point, so none can exceed the maximum: a value above a fit's own loglik puts that fit on
    a lower peak, and no fit at the global maximum is ever flagged. A peak narrower than the grid spacing (1.3 decades of a, 0.5
    in beta) can be missed.
    """
    loglik_of = _scan_loglik(p)
    grid = np.linspace(BETA_MIN, BETA_MAX, SCAN_BETAS)
    step = grid[1] - grid[0]
    best = (-np.inf, np.log(A_MIN), BETA_MIN)
    for log_a in np.linspace(np.log(A_MIN), np.log(A_MAX), SCAN_GRID):
        w, log_k = _scan_weights(p, log_a, grid, step)
        values = loglik_of(w.T)
        i = int(np.argmax(values))
        top, beta = float(values[i]), float(grid[i])
        if 0 < i < SCAN_BETAS - 1:
            curvature = values[i - 1] - 2 * values[i] + values[i + 1]
            if curvature < 0:
                vertex = float(np.clip(grid[i] + step * (values[i - 1] - values[i + 1]) / (2 * curvature), grid[i - 1], grid[i + 1]))
                refined = float(loglik_of((np.exp(vertex * log_k) * p["expo"])[:, None])[0])
                if refined > top:
                    top, beta = refined, vertex
        if top > best[0]:
            best = (top, float(log_a), beta)
    return best


def _scan_matrix(p):
    """The log-likelihood of one group on the scan grid: a SCAN_GRID x SCAN_BETAS array (rows log a, columns beta), no refinement.

    The same values _scan_profile evaluates; the joint fits sum them over groups (_joint_scan).
    """
    loglik_of = _scan_loglik(p)
    grid = np.linspace(BETA_MIN, BETA_MAX, SCAN_BETAS)
    step = grid[1] - grid[0]
    return np.array([loglik_of(_scan_weights(p, log_a, grid, step)[0].T)
                     for log_a in np.linspace(np.log(A_MIN), np.log(A_MAX), SCAN_GRID)])


def _joint_scan(mats, share):
    """(largest value, log a per group, beta): the best grid point of a shared model, from the per-group matrices of _scan_matrix.

    share 'beta': every group takes its own best grid a at one common grid beta, and the sum is maximised over beta. share
    'both': the sum over groups is maximised over one common (a, beta) grid point. Every value is the summed log-likelihood at a
    real point of the shared model, so none can exceed the model's maximum (the nesting of WR-03).
    """
    log_a_grid = np.linspace(np.log(A_MIN), np.log(A_MAX), SCAN_GRID)
    beta_grid = np.linspace(BETA_MIN, BETA_MAX, SCAN_BETAS)
    if share == "beta":
        best_a = np.array([m.argmax(axis=0) for m in mats])  # groups x betas
        total = sum(m.max(axis=0) for m in mats)
        j = int(np.argmax(total))
        return float(total[j]), log_a_grid[best_a[:, j]], float(beta_grid[j])
    total = sum(mats)
    i, j = np.unravel_index(int(np.argmax(total)), total.shape)
    return float(total[i, j]), np.full(len(mats), log_a_grid[i]), float(beta_grid[j])


# ---------------------------------------------------------------- profiles
def _best_log_a(loglik_of_a):
    """(largest log-likelihood over a in [A_MIN, A_MAX], log a where it is): bounded search, bounds checked, first maximum kept."""
    res = optimize.minimize_scalar(lambda la: -loglik_of_a(np.exp(la)), bounds=(np.log(A_MIN), np.log(A_MAX)), method="bounded",
                                   options={"xatol": XATOL})
    return max((-res.fun, res.x), (loglik_of_a(A_MIN), np.log(A_MIN)), (loglik_of_a(A_MAX), np.log(A_MAX)), key=lambda c: c[0])


def _best_over_log_a(p, beta):
    """Largest log-likelihood over a in [A_MIN, A_MAX] at this beta (bounded search, bounds checked too)."""
    return _best_log_a(lambda a: _loglik(p, a, beta))[0]


def _best_over_log_a_shared(ps, beta):
    """Largest summed log-likelihood of the groups ps over one common a in [A_MIN, A_MAX] at this beta (bounds checked too)."""
    return _best_log_a(lambda a: sum(_loglik(p, a, beta) for p in ps))[0]


def _best_over_beta(p, log_a):
    """Largest log-likelihood over beta in [BETA_MIN, BETA_MAX] at this log a (bounded search, bounds checked too)."""
    a = np.exp(log_a)
    res = optimize.minimize_scalar(lambda b: -_loglik(p, a, b), bounds=(BETA_MIN, BETA_MAX), method="bounded",
                                   options={"xatol": XATOL})
    return max(-res.fun, _loglik(p, a, BETA_MIN), _loglik(p, a, BETA_MAX))


def profile_ci(cells, cls_of_k, fit, level=LEVEL):
    """Naive profile-likelihood CI: {"a_lo", "a_hi", "beta_lo", "beta_hi", "ci_hit_bound"}; label it with CI_LABEL (D-13).

    A limit is where twice the log-likelihood drop from the MLE equals the chi-square(1) quantile of `level`, found between the
    MLE and the parameter bound; when the drop never gets there, the limit is the bound and ci_hit_bound is True. When a is on
    its bound, a_lo is A_MIN. ValueError ("not the profile maximum") when the fit is not the maximum: the log-likelihood is
    recomputed at the fit's own (a, beta), and a profile that beats it by more than PROFILE_TOL means the fit has to be redone (WR-02).
    """
    p = prepare(cells, cls_of_k)
    threshold = stats.chi2.ppf(level, 1) / 2
    log_lo, log_hi = np.log(A_MIN), np.log(A_MAX)
    ll_hat = _loglik(p, fit["a"], fit["beta"])
    if max(_best_over_log_a(p, fit["beta"]), _best_over_beta(p, np.log(fit["a"]))) > ll_hat + PROFILE_TOL:
        raise ValueError(f"fit is not the profile maximum (converged={fit.get('converged')}): refit before computing the CI")

    def beyond_beta(beta):
        return ll_hat - _best_over_log_a(p, beta) - threshold

    def beyond_log_a(log_a):
        return ll_hat - _best_over_beta(p, log_a) - threshold

    def limit(f, hat, bound):
        """(limit, hit_bound): the root of f between the MLE and the bound, or the bound itself."""
        if hat == bound or f(bound) <= 0:
            return bound, True
        return optimize.brentq(f, hat, bound, xtol=BRENT_XTOL), False

    beta_lo, hit_beta_lo = limit(beyond_beta, fit["beta"], BETA_MIN)
    beta_hi, hit_beta_hi = limit(beyond_beta, fit["beta"], BETA_MAX)
    log_a_hat = np.log(fit["a"])
    log_a_lo, hit_a_lo = limit(beyond_log_a, log_a_hat, log_lo)
    log_a_hi, hit_a_hi = limit(beyond_log_a, log_a_hat, log_hi)
    return {"a_lo": A_MIN if hit_a_lo else float(np.exp(log_a_lo)), "a_hi": A_MAX if hit_a_hi else float(np.exp(log_a_hi)),
            "beta_lo": float(beta_lo), "beta_hi": float(beta_hi),
            "ci_hit_bound": bool(hit_a_lo or hit_a_hi or hit_beta_lo or hit_beta_hi)}


def profile_var_beta(p, fit, step=PROFILE_STEP):
    """Naive variance of beta from the curvature of the profile over a: -1 / d2, d2 the second central difference at the fit's beta.

    The three points are beta - step, beta and beta + step; NaN when beta +- step leaves [BETA_MIN, BETA_MAX] or d2 is not negative.
    """
    beta = fit["beta"]
    if beta - step < BETA_MIN or beta + step > BETA_MAX:
        return float("nan")
    d2 = (_best_over_log_a(p, beta + step) - 2 * _best_over_log_a(p, beta) + _best_over_log_a(p, beta - step)) / step ** 2
    return float(-1.0 / d2) if d2 < 0 else float("nan")


def lr_beta(p, fit, beta0=1.0):
    """Naive likelihood-ratio test of beta = beta0 (a free): (lr, p_value) with lr = max(0, 2 (loglik at the fit - best at beta0)).

    p_value is the chi-square(1) tail of lr. Naive in the sense of D-13: the cluster bootstrap divides lr by a design effect (D-06).
    """
    lr = max(0.0, 2 * (_loglik(p, fit["a"], fit["beta"]) - _best_over_log_a(p, beta0)))
    return float(lr), float(stats.chi2.sf(lr, 1))


# ---------------------------------------------------------------- joint group fits
def _check_joint(ps, share):
    """ValueError for no group, an unknown share or a group without hits."""
    if share not in SHARES:
        raise ValueError(f"share must be one of {SHARES}, not {share!r}")
    if len(ps) == 0:
        raise ValueError("no groups to fit")
    for g, p in enumerate(ps):
        if not p["n_hits"] > 0:
            raise ValueError(f"group {g} has no hits to fit")


def _joint_point(share, fixed, x, n_groups):
    """(log a per group, beta) of the free-parameter vector x of a shared model; the groups in fixed sit on log A_MIN.

    share 'beta': x = (log a of the groups not fixed, beta); share 'both': x = (log a, beta), or (beta) when fixed is all True.
    """
    log_a = np.full(n_groups, np.log(A_MIN))
    if share == "beta":
        log_a[~fixed] = x[:-1]
    elif not fixed.all():
        log_a[:] = x[0]
    return log_a, float(x[-1])


def _joint_search(ps, share, fixed, x0):
    """Maximise the summed profiled log-likelihood of a shared model over its free parameters: the fit dict of fit_joint.

    The groups in fixed (bool per group) are held at a = A_MIN. Several free parameters go to L-BFGS-B on the per-hit objective
    with the tolerances of fit_prepared, beta alone to the bounded scalar search. converged is the projected-gradient test at
    the returned point, as in fit_prepared (WR-01); when it passes, every group, held, on A_MIN or not, must also match the best a
    at the shared beta (_best_over_log_a within PROFILE_TOL; the common a of share 'both' is compared as one). The dict has one
    more key for fit_joint, _restart, the start of fit_joint's restart as (log a per group, bool per group: the groups to free):
    None when both tests pass; when the profile check fails, each failing group's a moved to its best a at this beta and those
    groups marked; when the gradient test fails, the returned point itself with no group marked (fit_joint restarts the search
    from where it stopped, the same groups held).
    """
    n_groups, scale = len(ps), float(sum(p["n_hits"] for p in ps))

    def objective(x):
        log_a, beta = _joint_point(share, fixed, x, n_groups)
        ll, grad_a, grad_b = 0.0, np.zeros(n_groups), 0.0
        for g, p in enumerate(ps):
            ll_g, grad = _loglik_grad(p, log_a[g], beta)
            ll, grad_a[g], grad_b = ll + ll_g, grad[0], grad_b + grad[1]
        if share == "beta":
            grad = np.append(grad_a[~fixed], grad_b)
        elif fixed.all():
            grad = np.array([grad_b])
        else:
            grad = np.array([grad_a.sum(), grad_b])
        return -ll / scale, -grad / scale

    x0 = np.asarray(x0, np.float64)
    bounds = [(np.log(A_MIN), np.log(A_MAX))] * (len(x0) - 1) + [(BETA_MIN, BETA_MAX)]
    if len(x0) == 1:
        res = optimize.minimize_scalar(lambda b: objective(np.array([b]))[0], bounds=(BETA_MIN, BETA_MAX), method="bounded",
                                       options={"xatol": XATOL})
        x = np.array([res.x])
    else:
        x = optimize.minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                              options={"ftol": LBFGS_FTOL, "gtol": LBFGS_GTOL, "maxiter": LBFGS_MAXITER}).x
    log_a, beta = _joint_point(share, fixed, x, n_groups)
    a = np.exp(log_a)
    at_bound = a <= A_MIN * (1 + BOUND_RTOL)
    a = np.where(at_bound, A_MIN, a)
    loglik = float(sum(_loglik(p, a[g], beta) for g, p in enumerate(ps)))
    log_a = np.log(a)
    if share == "beta":
        x_hat = np.append(log_a[~fixed], beta)
    else:
        x_hat = np.array([beta]) if fixed.all() else np.array([log_a[0], beta])
    converged = bool(np.max(np.abs(_projected_gradient(x_hat, objective(x_hat)[1], bounds))) < GRAD_OK)
    restart = None
    if converged:
        # the log a gradient of a group is O(a) wherever k >= 1, so on A_MIN or a hair above it it cannot see a stall: compare each
        # group's a with the best one at this beta (held groups too; with a shared a only the common point counts), as
        # fit_prepared does (WR-01)
        if share == "both":
            best, log_a_best = _best_log_a(lambda a_: sum(_loglik(p, a_, beta) for p in ps))
            converged = bool(best <= loglik + PROFILE_TOL)
            if not converged:
                restart = (np.full(n_groups, log_a_best), np.ones(n_groups, bool))
        else:
            stalled, log_a_restart = np.zeros(n_groups, bool), log_a.copy()
            for g, p in enumerate(ps):
                best, log_a_best = _best_log_a(lambda a_: _loglik(p, a_, beta))
                if not best <= _loglik(p, a[g], beta) + PROFILE_TOL:
                    stalled[g], log_a_restart[g] = True, log_a_best
            converged = not stalled.any()
            if stalled.any():
                restart = (log_a_restart, stalled)
    else:
        # the search stopped short of the optimum (an L-BFGS-B relative-reduction stop): restart from this point with fresh
        # quasi-Newton memory, as fit_prepared does
        restart = (log_a.copy(), np.zeros(n_groups, bool))
    return {"a": a, "beta": np.full(n_groups, beta), "loglik": loglik, "a_at_bound": at_bound, "converged": bool(converged),
            "_restart": restart}


def fit_joint(ps, share="none", start=None, grids=None):
    """Joint maximum-likelihood fit of G groups, each with its own profiled month factors: {"a", "beta", "loglik", "a_at_bound", "converged", "share"}.

    ps is a list of prepared dicts (prepare or reweight), one per group, each with its own months and degrees. The model of
    group g is hits ~ Poisson(c_gm * (k + a_g)^beta_g * exposure) with a free factor c_gm per month of that group; share says
    which shape parameters the groups have in common:

    - 'none': a and beta per group, the separate fit_prepared fits (loglik is their sum);
    - 'beta': one beta and one a per group; 'both': one (a, beta) for all groups (D-10: the test of equal beta is none against
      beta, the test of equal a given a shared beta is beta against both).

    a and beta are float64 arrays with one entry per group (equal entries when shared); a_at_bound is a bool array. Bounds,
    tolerances and the projected-gradient converged rule are those of fit_prepared. A group whose a sits on A_MIN is also
    tried at the bound with the other parameters refitted, because the profile is nearly flat in log a there (Pitfall 1), and
    the better point is kept. When the kept point passes the gradient test but a group, held, on A_MIN or a hair above it, has a
    better a at the shared beta (the profile check of _joint_search), the search has stalled on the plateau: it is restarted
    with those groups free from their best a (share 'both': the common a from the best common a), the other held groups still
    held, and the better point is kept with its own converged test, as in fit_prepared. When the kept point fails the gradient
    test, the search is restarted from that point itself with the same groups held (share 'both': with the common a free, from
    A_MIN when the kept point was the one on the bound), and the better point is kept the same way. The shared beta moves, so a
    group still held can fail at the new beta, and on a small interior a the plateau ridge takes several rounds: the restart
    repeats while the point improves, at most G + RESTARTS times. A point that passes both tests at once is never restarted.
    Start points: the hits-weighted mean of the per-group fit_prepared betas and their log a; a dict start (a fit_joint result,
    for a warm-started bootstrap replicate) replaces the per-group fits by its own a and beta. ValueError for no group, an
    unknown share, or a group without hits.

    Scan (WR-03). share 'none' is the separate fit_prepared fits, which scan the profile over a (WR-05). A shared fit that did
    not scan could sit on the lower of two peaks while the unrestricted fit sat on the higher one, which makes the likelihood
    ratio of equal beta too large and flags nothing. So a shared fit without a start also scans: the per-group scan grids
    (_scan_matrix) are summed at a common beta, or a common a and beta (_joint_scan), the best grid point is a real point of the
    shared model, and a grid point above the kept fit by more than PROFILE_TOL puts the fit on a lower peak: the search restarts
    from that grid point (all groups free, polished by the restarts above), the better point is kept, and this repeats while it
    improves, at most RESTARTS times; converged also requires that the final point passes the scan. The per-group matrices are
    computed here, or passed as grids (a list of _scan_matrix results in the order of ps, which joint_lr computes once for both
    shares). A fit with a start (a warm-started bootstrap replicate) does not scan unless grids is given, to keep the replicates
    cheap. The scan is a grid: a peak narrower than its spacing can be missed.
    """
    _check_joint(ps, share)
    n_groups = len(ps)
    if share == "none":
        fits = [fit_prepared(p) for p in ps]
        return {"a": np.array([f["a"] for f in fits]), "beta": np.array([f["beta"] for f in fits]),
                "loglik": float(sum(f["loglik"] for f in fits)), "a_at_bound": np.array([f["a_at_bound"] for f in fits], bool),
                "converged": bool(all(f["converged"] for f in fits)), "share": "none"}
    hits = np.array([p["n_hits"] for p in ps], np.float64)
    if start is None:
        singles = [fit_prepared(p) for p in ps]
        a0, beta0 = np.array([f["a"] for f in singles]), np.array([f["beta"] for f in singles])
        near = np.array([f["a_at_bound"] for f in singles], bool)
    else:
        a0 = np.broadcast_to(np.asarray(start["a"], np.float64), n_groups)
        beta0 = np.broadcast_to(np.asarray(start["beta"], np.float64), n_groups)
        near = np.broadcast_to(np.asarray(start.get("a_at_bound", a0 <= A_MIN * (1 + BOUND_RTOL)), bool), n_groups)
    log_a0 = np.clip(np.log(a0), np.log(A_MIN), np.log(A_MAX))
    beta_start = float(np.clip(np.average(beta0, weights=hits), BETA_MIN, BETA_MAX))
    none = np.zeros(n_groups, bool)
    held = none  # the groups the kept point holds on A_MIN
    if share == "beta":
        best = _joint_search(ps, "beta", none, np.append(log_a0, beta_start))
        try_fixed = near | best["a_at_bound"]
        if try_fixed.any():  # the groups at the bound, the rest refitted
            cand = _joint_search(ps, "beta", try_fixed, np.append(log_a0[~try_fixed], beta_start))
            if cand["loglik"] >= best["loglik"]:
                best, held = cand, try_fixed
    else:
        best = _joint_search(ps, "both", none, [float(np.average(log_a0, weights=hits)), beta_start])
        cand = _joint_search(ps, "both", ~none, [beta_start])
        best = cand if cand["loglik"] >= best["loglik"] else best

    def polish(best, held):
        """The restarts of the plateau and gradient tests: (the better point, the groups it holds); the _restart key is left in place."""
        for _ in range(n_groups + RESTARTS):
            # _restart is set when a group (held, on A_MIN or a hair above it) has a better a at the shared beta: the search stalled
            # on the plateau (a start on the bound leaves it there), so restart it with those groups free from their best a; or when
            # the point failed the gradient test: restart from the point itself, no group freed. Keep the better point, as
            # fit_prepared does. The shared beta moves, so a group still held can fail at the new beta, and the plateau ridge takes
            # several rounds: repeat while the point improves, at most G + RESTARTS times (up to G rounds release held groups). A
            # fit that passed both tests breaks out at once, unchanged.
            if best["_restart"] is None:
                break
            log_a_restart, stalled = best["_restart"]
            if share == "beta":
                still_held = held & ~stalled
                again = _joint_search(ps, "beta", still_held, np.append(log_a_restart[~still_held], best["beta"][0]))
            else:
                still_held = none
                again = _joint_search(ps, "both", none, [log_a_restart[0], best["beta"][0]])
            if not again["loglik"] > best["loglik"]:
                break
            best, held = again, still_held
        return best, held

    best, held = polish(best, held)
    if start is None or grids is not None:
        mats = grids if grids is not None else [_scan_matrix(p) for p in ps]
        for _ in range(RESTARTS):
            value, log_a_grid, beta_grid = _joint_scan(mats, share)
            if value <= best["loglik"] + PROFILE_TOL:
                break
            x0 = np.append(log_a_grid, beta_grid) if share == "beta" else [log_a_grid[0], beta_grid]
            again, again_held = polish(_joint_search(ps, share, none, x0), none)
            if not again["loglik"] > best["loglik"]:
                break
            best, held = again, again_held
        best["converged"] = bool(best["converged"] and _joint_scan(mats, share)[0] <= best["loglik"] + PROFILE_TOL)
    del best["_restart"]
    best["share"] = share
    return best


def joint_lr(ps):
    """Naive likelihood-ratio tests of equal shape between G groups, in the order of D-10: first beta, then a.

    Returns {"fits": {"none", "beta", "both"} (the fit_joint results), "lr_beta", "df_beta", "p_beta_naive" (none against
    beta: equal beta with a free per group), "lr_a", "df_a", "p_a_naive" (beta against both: equal a given a shared beta),
    "note_beta", "note_a"}; both LRs are twice the log-likelihood gain with G - 1 degrees of freedom. The three fits are nested,
    so a gain below zero is optimiser noise when it is within PROFILE_TOL (the LR is then 0) and else means a larger model sits at
    a worse optimum, a failed fit and not "no difference": that LR and its p are NaN and the note says so (WR-04). The notes are
    empty otherwise. Naive in the sense of D-13: the events are treated as independent, bootstrap.rao_scott divides the LR by the
    design effect (D-06). ValueError for fewer than two groups.
    """
    if len(ps) < 2:
        raise ValueError("a group comparison needs at least two groups")
    grids = [_scan_matrix(p) for p in ps]  # the scan grids of the groups, shared by the two shared fits (WR-03)
    fits = {share: fit_joint(ps, share, grids=grids) for share in SHARES}
    df = len(ps) - 1
    out = {"fits": fits, "df_beta": df, "df_a": df}
    for name, (large, small) in (("beta", ("none", "beta")), ("a", ("beta", "both"))):  # the model with more free parameters first
        raw = 2 * (fits[large]["loglik"] - fits[small]["loglik"])
        if np.isfinite(raw) and raw >= -PROFILE_TOL:
            lr, note = float(max(0.0, raw)), ""
        else:
            lr, note = float("nan"), (f"negative LR of {name}: the fit with share '{large}' has a lower log-likelihood than the nested "
                                      f"fit with share '{small}' by {-raw / 2:.3g}, so a fit failed")
        out.update({f"lr_{name}": lr, f"p_{name}_naive": float(stats.chi2.sf(lr, df)) if np.isfinite(lr) else float("nan"),
                    f"note_{name}": note})
    return out


def joint_info(ps, fit, share):
    """(names, info): the observed information of the summed profiled log-likelihood in a model's free parameters at the fit's point.

    The parameters are log a and beta, in the order of the model: share 'none' log_a[0], beta[0], log_a[1], beta[1], ...; 'beta'
    log_a[0], ..., log_a[G - 1], beta; 'both' log_a, beta. info is minus the Hessian by central differences of the analytic gradient with
    step JOINT_STEP, symmetrised, so inverse(info) is the naive covariance of the parameters. A parameter on a bound (a on A_MIN,
    beta on BETA_MIN or BETA_MAX) is left out of info and of the names: the information is that of the others given the bound.
    fit is a fit_joint result of the same share.
    """
    _check_joint(ps, share)
    n_groups = len(ps)
    log_a, beta = np.log(np.asarray(fit["a"], np.float64)), np.asarray(fit["beta"], np.float64)
    at_a = np.asarray(fit["a_at_bound"], bool)
    at_beta = (beta <= BETA_MIN + BOUND_RTOL * abs(BETA_MIN)) | (beta >= BETA_MAX - BOUND_RTOL * abs(BETA_MAX))
    if share == "none":
        names = [name for g in range(n_groups) for name in (f"log_a[{g}]", f"beta[{g}]")]
        x = np.ravel(np.column_stack([log_a, beta]))
        keep = np.ravel(np.column_stack([~at_a, ~at_beta]))

        def grad(x):
            return np.concatenate([_loglik_grad(p, x[2 * g], x[2 * g + 1])[1] for g, p in enumerate(ps)])
    else:
        shared = share == "both"
        names = ["log_a", "beta"] if shared else [f"log_a[{g}]" for g in range(n_groups)] + ["beta"]
        x = np.array([log_a[0], beta[0]]) if shared else np.append(log_a, beta[0])
        keep = np.array([not at_a[0], not at_beta[0]]) if shared else np.append(~at_a, not at_beta[0])

        def grad(x):
            la = np.full(n_groups, x[0]) if shared else x[:-1]
            parts = [_loglik_grad(p, la[g], x[-1])[1] for g, p in enumerate(ps)]
            grad_a = np.array([q[0] for q in parts])
            return np.array([grad_a.sum(), sum(q[1] for q in parts)]) if shared else np.append(grad_a, sum(q[1] for q in parts))

    index = np.flatnonzero(keep)
    hessian = np.empty((len(index), len(index)))
    for j, col in enumerate(index):
        step = np.zeros(len(x))
        step[col] = JOINT_STEP
        hessian[:, j] = (grad(x + step)[index] - grad(x - step)[index]) / (2 * JOINT_STEP)
    return [names[i] for i in index], -(hessian + hessian.T) / 2
