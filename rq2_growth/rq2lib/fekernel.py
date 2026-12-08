"""The within-node (fixed-effect) attachment kernel by conditional likelihood: node factors cancel, month factors are free (KERN-07, D-14).

The model. A node i in the pool, at degree k during a stretch of seconds inside calendar month m, collects hits that are Poisson with
mean eta_i * c_m * (k + a)^beta * seconds: eta_i is a factor of the node (its fitness, anything about the node that does not change in
time), c_m a factor of the month, (k + a)^beta the kernel. Conditional on the number N_i of hits of node i, its hits are multinomial
over its pieces (one per month and degree) with probabilities w_p / D_i, w_p = c_m (k + a)^beta seconds and D_i the sum of w over the
node's pieces. eta_i is in every w_p of the node, so it cancels, whatever its distribution: that is the point of the estimator, and the
log-likelihood is

    l = sum over hits [log c_m + beta log(k + a)]  -  sum over nodes N_i log D_i

(the log of the seconds is a constant). a is profiled jointly with beta (it is weakly identified: the real data return a above 100). The
month factors are free; the likelihood is invariant to multiplying all of them by one constant, so the first month's factor is fixed at
1 (its log at 0), and a month without any hit of the selected nodes is left out, because its factor's maximum is 0. fe_data selects the
nodes (at least FE_MIN_HITS counted hits in the row's months, the threshold the fitness work of Phase 6 uses) and lays the pieces of
the selected nodes out as arrays; fit_fe maximises over (log a, beta, log c_2 .. log c_M) with L-BFGS-B and an analytic gradient. The
convergence rule is that of kernel.fit_prepared: the projected gradient of the per-hit objective below kernel.GRAD_OK, components that
push against an active bound zeroed, and a profile check. The profile over log a can have two peaks: one at a small a with beta near 0
(there (k + a)^beta hardly depends on a, and the fit reads the contrast of k = 0 against k >= 1) and one at a large a with a large
beta (a kernel that rises slowly over the observed degrees). The descent from START can end on the lower one, and the gradient test
cannot tell it from the higher one. So a point that passes the gradient test is compared with the exact profile on PROFILE_GRID
log-spaced values of a over [A_MIN, A_MAX] (at a fixed a the log-likelihood is concave in (beta, log c), so one L-BFGS-B run per value
gives the profile there); a profile value above the point's loglik by more than kernel.PROFILE_TOL puts the point on a lower peak, and
L-BFGS-B is restarted from that grid point. A point that fails the gradient test is restarted from itself (L-BFGS-B stopped short;
fresh quasi-Newton memory resumes it), as in kernel.fit_prepared. Either way the better point is kept and both tests run again at it,
at most kernel.RESTARTS times while the point improves. A point that passes both tests at once is never restarted, so its numbers are
those it had before the restarts existed. A peak narrower than the grid spacing (1.3 decades of a) can be missed. Every start point,
grid and tolerance is fixed, so two runs on the same data return the same numbers.

    ctx = bootstrap.net_context(net, rep, bounds, months, "full", "pooled4")
    fd = fekernel.fe_data(ctx, node_mask, month_mask)
    fit = fekernel.fit_fe(fd)      # a, beta, loglik, a_at_bound, beta_at_bound, a_weak, converged, n_nodes, n_hits, month_factors

What the estimate is, and is not. The conditional likelihood is exact when the degree path of a node does not depend on its own hits
(strict exogeneity). In an attachment network the degree is the count of the node's own earlier hits, so the regressor is predetermined
but not exogenous, and the estimator is biased (Wooldridge 1997: with feedback, the conditional-likelihood score is not unbiased). On
simulated preferential attachment with beta = 1 and no fitness it returns a beta far below 1, down to the lower bound. The value is
therefore a statistic, read against the same estimator run on simulated networks of known beta (rq2_growth/kernel_fe.py), never an
estimate of beta. Aging: exponential aging is a function of age, and for a node age is the time since entry, which a node factor and
month factors absorb exactly (exp(-(t - t_i) / tau) = exp(t_i / tau) exp(-t / tau)); aging of any other shape is not absorbed and
moves the estimate.

Flags that stop an estimate from being read as interior: beta_at_bound (beta on BETA_MIN or BETA_MAX), a_weak (a above A_WEAK) and
converged False. A fit that cannot be made (no node with enough hits, or no node with more than one piece) has NaN a, beta and loglik
and the reason in fit_note: it is returned, never raised.
"""
import numpy as np
from scipy import optimize

from rq2lib import kernel

# a node enters the within-node fit with at least this many counted hits in the row's months (D-14; the Phase 6 threshold)
FE_MIN_HITS = 10
A_WEAK = 100.0     # an FE a above this is flagged weakly identified (research Pitfall 1: the real data return about 264)
FE_MAXITER = 2000  # L-BFGS-B iteration cap (kernel.LBFGS_MAXITER is 500: the month factors add parameters)
START = (0.0, 1.0)  # start point (log a, beta): a = 1, beta = 1, every month factor 1
# log a values of fit_fe's profile check, every 1.3 decades over [A_MIN, A_MAX]: on the real rows it finds all 8 two-peak fits that
# end on the lower peak (gaps 23 to 1,051), and its largest value on a fit at its highest peak is 0.018 below the fit
PROFILE_GRID = 8


# ---------------------------------------------------------------- data
def fe_data(ctx, node_mask=None, month_mask=None, min_hits=FE_MIN_HITS):
    """The arrays of the within-node fit of one row from a bootstrap.net_context (keys read: n_nodes, months, pieces, hit_parent,
    hit_month, hit_k, edges_per_node).

    The counted hits of the parents in node_mask (bool per node, default all) and in the months of month_mask (bool per month of
    ctx["months"], default all) are counted per node; the nodes with at least min_hits of them are selected. Their pieces are
    restricted to the months of the mask that hold at least one hit of a selected node, and sorted by node, month, degree. Returns
    a dict: node (compact node index per piece, 0 .. n_nodes - 1), month (compact month index, 0 .. n_months - 1), k and sec
    (float64 degree and seconds of the piece), h (float64 hits in the piece), n_node (float64 hits per selected node, N_i),
    n_nodes, n_months, n_hits (int, the hits of the selected nodes: the hits the likelihood uses), node_id and month_id (the
    original node index and month index of the compact ones), min_hits and n_edges_pool (int: the edges of every parent in
    node_mask, selected or not, any date or use code: the denominator of the edge-use share, equal to bootstrap.row_data's).
    ValueError for a mask of the wrong length, min_hits below 1, or a hit that sits in no piece.
    """
    if min_hits < 1:
        raise ValueError(f"min_hits must be at least 1, not {min_hits}")
    n_nodes, n_all = int(ctx["n_nodes"]), len(ctx["months"])
    pieces = ctx["pieces"]
    hit_parent = np.asarray(ctx["hit_parent"], np.int64)
    hit_month = np.asarray(ctx["hit_month"], np.int64)
    hit_k = np.asarray(ctx["hit_k"], np.int64)
    keep = np.ones(len(hit_parent), bool)
    n_edges_pool = int(ctx["edges_per_node"].sum())
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        if len(node_mask) != n_nodes:
            raise ValueError(f"node_mask has {len(node_mask)} entries for {n_nodes} nodes")
        keep &= node_mask[hit_parent]
        n_edges_pool = int(ctx["edges_per_node"][node_mask].sum())
    if month_mask is not None:
        month_mask = np.asarray(month_mask, bool)
        if len(month_mask) != n_all:
            raise ValueError(f"month_mask has {len(month_mask)} entries for {n_all} months")
        keep &= month_mask[hit_month]
    selected = np.bincount(hit_parent[keep], minlength=n_nodes) >= min_hits
    keep &= selected[hit_parent]
    has_hit = np.bincount(hit_month[keep], minlength=n_all) > 0
    node_id, month_id = np.flatnonzero(selected), np.flatnonzero(has_hit)
    node_of, month_of = np.cumsum(selected) - 1, np.cumsum(has_hit) - 1
    take = selected[pieces["node"]] & has_hit[pieces["month"]]
    p_node, p_month = node_of[pieces["node"][take]], month_of[pieces["month"][take]]
    p_k = np.asarray(pieces["k"], np.int64)[take]
    p_sec = np.asarray(pieces["seconds"], np.float64)[take]
    n_months = len(month_id)
    width = max(int(p_k.max()) if len(p_k) else 0, int(hit_k[keep].max()) if keep.any() else 0) + 1
    key = (p_node * max(n_months, 1) + p_month) * width + p_k
    order = np.argsort(key, kind="stable")
    key, p_node, p_month, p_k, p_sec = key[order], p_node[order], p_month[order], p_k[order], p_sec[order]
    h_key = (node_of[hit_parent[keep]] * max(n_months, 1) + month_of[hit_month[keep]]) * width + hit_k[keep]
    where = np.searchsorted(key, h_key, side="left")
    if len(h_key) and (where.max() >= len(key) or (key[np.minimum(where, len(key) - 1)] != h_key).any()):
        raise ValueError("a counted hit sits in no exposure piece of its node - exposure and hit rules disagree")
    h = np.bincount(where, minlength=len(key)).astype(np.float64)
    n_node = np.bincount(node_of[hit_parent[keep]], minlength=len(node_id)).astype(np.float64)
    return {"node": p_node, "month": p_month, "k": p_k.astype(np.float64), "sec": p_sec, "h": h, "n_node": n_node,
            "n_nodes": int(len(node_id)), "n_months": int(n_months), "n_hits": int(keep.sum()), "node_id": node_id,
            "month_id": month_id, "min_hits": int(min_hits), "n_edges_pool": n_edges_pool}


# ---------------------------------------------------------------- likelihood
def _starts(fd):
    """Index of the first piece of every node (pieces are sorted by node, and every selected node has at least one)."""
    return np.flatnonzero(np.r_[True, fd["node"][1:] != fd["node"][:-1]]) if len(fd["node"]) else np.zeros(0, np.int64)


def _log_weights(fd, log_a, beta, log_c):
    """(log of c_m (k + a)^beta per piece, log(k + a) per piece); the seconds are left out (they are a constant of the likelihood)."""
    lk = np.log(fd["k"] + np.exp(log_a))
    return log_c[fd["month"]] + beta * lk, lk


def _node_terms(fd, logw):
    """(per-node shift m_i, per-node sum S_i of exp(logw + log sec - m_i)), so that log D_i = m_i + log S_i without overflow."""
    starts = _starts(fd)
    z = logw + np.log(fd["sec"])
    shift = np.maximum.reduceat(z, starts)
    s = np.add.reduceat(np.exp(z - np.repeat(shift, np.diff(np.r_[starts, len(z)]))), starts)
    return shift, s, z


def _loglik_at(fd, log_a, beta, log_c):
    logw, _ = _log_weights(fd, log_a, beta, log_c)
    shift, s, _ = _node_terms(fd, logw)
    return float(np.sum(fd["h"] * logw) - np.sum(fd["n_node"] * (shift + np.log(s))))


def fe_loglik(fd, a, beta, month_factors):
    """The conditional log-likelihood at (a, beta) and the month factors c_m (one per compact month, all positive).

    Invariant to a common scale of month_factors. The constant sum of the hit seconds' logs is left out.
    """
    return _loglik_at(fd, float(np.log(a)), float(beta), np.log(np.asarray(month_factors, np.float64)))


def _point(fd, x):
    """(log a, beta, log c per month with the first fixed at 0) of the parameter vector x = (log a, beta, log c_2 .. log c_M)."""
    return float(x[0]), float(x[1]), np.concatenate([[0.0], np.asarray(x[2:], np.float64)])


def _objective(fd, x):
    """(f, grad) of the per-hit objective f = -l / n_hits at x = (log a, beta, log c_2 .. log c_M), with the analytic gradient.

    Per piece r_p = h_p - N_i w_p / D_i; then dl/dbeta = sum r log(k + a), dl/dlog a = sum r beta a / (k + a) and dl/dlog c_m =
    sum of r over the pieces of month m.
    """
    log_a, beta, log_c = _point(fd, x)
    a = np.exp(log_a)
    logw, lk = _log_weights(fd, log_a, beta, log_c)
    shift, s, z = _node_terms(fd, logw)
    starts = _starts(fd)
    span = np.diff(np.r_[starts, len(z)])
    ll = float(np.sum(fd["h"] * logw) - np.sum(fd["n_node"] * (shift + np.log(s))))
    share = np.exp(z - np.repeat(shift, span)) / np.repeat(s, span)  # w_p / D_i
    r = fd["h"] - np.repeat(fd["n_node"], span) * share
    grad = np.empty(len(x))
    grad[0] = np.sum(r * beta * a / (fd["k"] + a))
    grad[1] = np.sum(r * lk)
    if fd["n_months"] > 1:
        grad[2:] = np.bincount(fd["month"], weights=r, minlength=fd["n_months"])[1:]
    scale = float(fd["n_hits"])
    return -ll / scale, -grad / scale


def bounds_of(fd):
    """The L-BFGS-B bounds of x: log a and beta within the bounds of kernel.fit_prepared, the month factors free."""
    return [(np.log(kernel.A_MIN), np.log(kernel.A_MAX)), (kernel.BETA_MIN, kernel.BETA_MAX)] + [(-np.inf, np.inf)] * max(fd["n_months"] - 1, 0)


# ---------------------------------------------------------------- fit
def _no_fit(fd, note):
    nan = float("nan")
    return {"a": nan, "beta": nan, "loglik": nan, "a_at_bound": False, "beta_at_bound": False, "a_weak": False, "converged": False,
            "n_nodes": int(fd["n_nodes"]), "n_hits": int(fd["n_hits"]), "month_factors": np.zeros(0), "fit_note": note}


def _descend(fd, x0, bounds, maxiter):
    """End point of L-BFGS-B on the per-hit objective from x0 within bounds."""
    return optimize.minimize(lambda x: _objective(fd, x), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                             options={"ftol": kernel.LBFGS_FTOL, "gtol": kernel.LBFGS_GTOL, "maxiter": int(maxiter)}).x


def _estimate(fd, x, bounds):
    """The dict of fit_fe at the parameter vector x, converged by the projected-gradient test alone (no profile check)."""
    converged = bool(np.max(np.abs(kernel._projected_gradient(x, _objective(fd, x)[1], bounds))) < kernel.GRAD_OK)
    a, beta = float(np.exp(x[0])), float(x[1])
    a_at_bound = a <= kernel.A_MIN * (1 + kernel.BOUND_RTOL)
    if a_at_bound:
        a = kernel.A_MIN
    factors = np.exp(_point(fd, x)[2])
    beta_at_bound = bool(beta <= kernel.BETA_MIN + kernel.BOUND_RTOL * abs(kernel.BETA_MIN)
                         or beta >= kernel.BETA_MAX - kernel.BOUND_RTOL * abs(kernel.BETA_MAX))
    return {"a": a, "beta": beta, "loglik": fe_loglik(fd, a, beta, factors), "a_at_bound": bool(a_at_bound),
            "beta_at_bound": beta_at_bound, "a_weak": bool(a > A_WEAK), "converged": converged, "n_nodes": int(fd["n_nodes"]),
            "n_hits": int(fd["n_hits"]), "month_factors": factors, "fit_note": ""}


def _profile_best(fd, x, maxiter):
    """(largest value, its parameter vector) of the exact profile over log a on PROFILE_GRID log-spaced values of [A_MIN, A_MAX].

    At each value L-BFGS-B runs over (beta, log c) with log a held there, from x with its log a replaced; the log-likelihood is
    concave in (beta, log c) at a fixed a, so the end point is the profile value. The first maximum of the grid is kept.
    """
    best, x_best = -np.inf, None
    for log_a in np.linspace(np.log(kernel.A_MIN), np.log(kernel.A_MAX), PROFILE_GRID):
        bounds = bounds_of(fd)
        bounds[0] = (log_a, log_a)
        x0 = np.array(x, np.float64)
        x0[0] = log_a
        x_a = _descend(fd, x0, bounds, maxiter)
        value = _loglik_at(fd, *_point(fd, x_a))
        if value > best:
            best, x_best = value, x_a
    return best, x_best


def fit_fe(fd, start=None, maxiter=FE_MAXITER):
    """Maximum-likelihood (a, beta) and month factors of the conditional likelihood: a dict of the estimate, its flags and its counts.

    Keys: a, beta, loglik (fe_loglik at the estimate), a_at_bound (a on kernel.A_MIN), beta_at_bound (beta on BETA_MIN or BETA_MAX),
    a_weak (a above A_WEAK), converged, n_nodes, n_hits, month_factors (c_m per compact month, the first is 1.0) and fit_note ("" for
    a fit). converged is True when, at the returned point, max |projected gradient| of the per-hit objective is below
    kernel.GRAD_OK (never the optimiser's status) and no value of the profile check (_profile_best) beats loglik by more than
    kernel.PROFILE_TOL. A point that passes the gradient test but not the profile check sits on the lower of two peaks of the
    profile over log a: L-BFGS-B is restarted from the grid's best point. A point that fails the gradient test (L-BFGS-B stopped
    short of the optimum, or hit maxiter) is restarted from itself, as in kernel.fit_prepared. Either way the better point is kept
    and both tests run again at it, at most kernel.RESTARTS times while the point improves. A point that passes both tests at once
    is the end point of the one descent, unchanged. start is a parameter vector (log a, beta, log c_2 .. log c_M) for a warm start
    (default: a = 1, beta = 1, factors 1); maxiter caps the iterations of every L-BFGS-B run. A table with no selected node, or in
    which no node has more than one piece, has NaN estimates, empty month_factors and the reason in fit_note.
    """
    if fd["n_nodes"] == 0:
        return _no_fit(fd, f"no node with at least {fd['min_hits']} hits")
    if len(fd["node"]) == fd["n_nodes"]:
        return _no_fit(fd, "not identified: no selected node has more than one piece")
    n_par = 2 + max(fd["n_months"] - 1, 0)
    x0 = np.concatenate([START, np.zeros(n_par - 2)]) if start is None else np.asarray(start, np.float64)
    bounds = bounds_of(fd)
    x = _descend(fd, x0, bounds, maxiter)
    fit = _estimate(fd, x, bounds)
    gradient_passed = fit["converged"]
    if gradient_passed:
        # the profile over log a can have two peaks, and the gradient test cannot tell the lower from the higher: compare the point
        # with the exact profile on the grid, as kernel.fit_prepared compares its point with the best a at its beta
        best, x_best = _profile_best(fd, x, maxiter)
        fit["converged"] = bool(best <= fit["loglik"] + kernel.PROFILE_TOL)
    for _ in range(kernel.RESTARTS):
        if fit["converged"]:
            break
        # on the lower peak: restart from the grid's best point; stopped short of the gradient test: restart from the point itself
        # (fresh quasi-Newton memory), as kernel.fit_prepared does. Either way keep the better point and run both tests again at it
        x_r = _descend(fd, x_best if gradient_passed else x, bounds, maxiter)
        refit = _estimate(fd, x_r, bounds)
        if not refit["loglik"] > fit["loglik"]:
            break
        x, fit = x_r, refit
        gradient_passed = fit["converged"]
        if gradient_passed:
            best, x_best = _profile_best(fd, x, maxiter)
            fit["converged"] = bool(best <= fit["loglik"] + kernel.PROFILE_TOL)
    return fit
