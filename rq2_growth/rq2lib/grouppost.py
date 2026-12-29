"""Group fitness of FIT-05 (D-13): the exact grid posterior of a group's fitness multiplier under NB2 with an empirical-Bayes prior,
and the parent x uploader bootstrap ratio that checks it.

The model (D-13). Within one reading (pooled, a family, or a matched base) and one grouping variable, node i of group g has the
cohort-normalised expected hits mu_i of the D-01 estimator (c_m recomputed from the reading's own kernel row) and the counted hits
N_i. Fitness of a node is eta_i ~ Gamma(mean mu_g, shape 1 / phi) with N_i ~ Poisson(eta_i mu_i); mu_g is the group's fitness
multiplier relative to the average model of its reading (below). D-13's gamma-Poisson model is used in its marginal
form: integrating eta_i out gives exactly N_i ~ NB2 with mean mu_g mu_i and variance m + phi m^2, so the NB2 likelihood below IS
the gamma-Poisson likelihood D-13 names, and the between-node spread (phi, the reading's NB2 phi) widens every group's interval.
D-13's "mu_g shrunk toward the family mean" is read as a normal prior on log mu_g centred at log 1 = 0 with standard deviation tau,
where 1 is the average model of the reading
(CONTEXT discretion on the gamma prior details); tau is chosen per grouping variable by empirical Bayes (the value of TAU_GRID that
maximises the summed log marginal likelihood of the variable's classes), so a class with little data is pulled toward 1 and a
variable whose classes differ a lot is shrunk little.

The average model of a reading (D-13 as changed on 2026-12-10, after the first real run was seen: commit e6fc7e8). The cohort
normalisation of D-01 fixes sum N / sum mu at 1, and that ratio weighs a node by its expected hits, so a few hubs set it. The NB2
likelihood weighs node i by 1 / (1 + phi m_i) and so sits elsewhere for the same nodes (about 0.76 on no_swarm, pooled): a class
measured against 1 looked unfit whenever it was average. reading_mean gives the one multiplier m0 of every node of the reading under
the same NB2 likelihood; the stage passes m0 mu_i as the expected hits, so mu_g = 1 is the average model of the reading on the scale
of the estimate. m0 is a point estimate: the credible interval is conditional on it. The bootstrap limits are divided by the reading's
own sum N / sum mu for the same reason (1 for a pooled or family reading). relative=True is the robustness reading: it divides by
the reading's ratio under the weights of the same replicate, so the sampling noise of the average enters as well.

Every pool node of the group enters, the zero-hit nodes included. Selecting nodes on N >= 10 (the per-node reporting rule of FIT-04)
would drop exactly the nodes that pull a group's ratio down and bias mu_g upward. A node with mu_i = 0 has no exposure and is skipped.

The grid. The posterior of log mu_g is computed exactly on LOG_MU_GRID, 401 evenly spaced points on the log scale from log 0.05 to
log 20 (an odd number, so mu = 1 is a grid point). The summed NB2 log-likelihood of a class is evaluated at every grid point
(terms free of mu_g are dropped), the log prior is the normal density normalised over the grid, and the posterior is the
normalised product. posterior() returns the mean, the median and the 2.5 and 97.5 percent quantiles (linear interpolation of the
cumulative weights, taken at the mid-point of each grid cell, on the log scale), and at_grid_edge: True when the posterior mass of
the outer EDGE_POINTS grid points on either side exceeds EDGE_MASS, i.e. the group's fitness lies at or beyond the grid and its
interval is truncated. A class with no node returns the prior (zero log-likelihood row); its at_grid_edge is a property of the
prior and is not reported by the stage.

The check. ratio_replicates gives, per class, the ratio sum(w N) / sum(w mu) of weighted hits to weighted expected hits under the
two-way weights of replicate r (bootstrap.draw_weights, mode two_way: Poisson(1) per parent node and per uploader; a hit weighs
w_parent x w_uploader, the exposure of a parent w_parent). The ratio is conditional on mu_i: mu_i is the point estimate of the
reading and is not re-estimated inside a replicate, as the kernel row, the month factors and the cohort normalisers are not either.
A group is called different only when BOTH the credible interval and the percentile bootstrap interval exclude 1 and it has at least
one hit (different()); a class with no hit has the bootstrap interval [0, 0], which says nothing about it.

    m0 = grouppost.reading_mean(n, mu, phi)
    ll = grouppost.group_logliks(n, m0 * mu, codes, n_classes, phi)  # (n_classes x 401)
    tau, marginal = grouppost.eb_tau(ll)
    post = grouppost.posterior(ll[0], tau)                           # post_median, cri_lo, cri_hi, ...
"""
import numpy as np
from scipy import optimize, sparse, special

from rq2lib import bootstrap

LOG_MU_GRID = np.linspace(np.log(0.05), np.log(20.0), 401)  # odd, so mu = 1 (log 0) is a grid point
TAU_GRID = np.geomspace(0.02, 3.0, 50)  # sd of the normal prior on log mu_g; the smallest value is above the grid step (0.015)
EDGE_POINTS = 5     # outer grid points on each side whose posterior mass is checked
EDGE_MASS = 1e-3    # posterior mass of those points above which a group is flagged as at the grid edge
CHUNK = 20000       # nodes per block of the node x grid log-likelihood matrix (about 64 MB per block)


# ---------------------------------------------------------------- the likelihood on the grid
def _terms(n, mu, phi, grid):
    """(len(n) x len(grid)) NB2 log-likelihood terms of nodes with mu > 0 at mean exp(grid) mu; terms free of mu_g are dropped.

    With r = 1 / phi and m = exp(grid) mu: r log(r / (r + m)) + n log(m / (r + m)), written with log1p(m / r) so that a small phi
    (r large, m / r tiny) loses no digits.
    """
    r = 1.0 / phi
    log_mu = np.log(mu)[:, None]
    log_m = grid[None, :] + log_mu
    l1p = np.log1p(np.exp(log_m - np.log(r)))
    return -r * l1p + n[:, None] * (log_m - np.log(r) - l1p)


def _check_phi(phi):
    if not (np.isfinite(phi) and phi > 0):
        raise ValueError(f"phi must be finite and positive, not {phi!r}")
    return float(phi)


def nb2_loglik_grid(n, mu, phi, grid=LOG_MU_GRID):
    """Summed NB2 log-likelihood over the nodes at every grid point, an array over the grid; nodes with mu = 0 are skipped.

    Nodes are processed in blocks of CHUNK, so the memory stays at a few hundred MB whatever the pool size.
    """
    phi = _check_phi(phi)
    n, mu = np.asarray(n, np.float64), np.asarray(mu, np.float64)
    use = mu > 0
    n, mu = n[use], mu[use]
    total = np.zeros(len(grid))
    for start in range(0, len(n), CHUNK):
        total += _terms(n[start:start + CHUNK], mu[start:start + CHUNK], phi, grid).sum(axis=0)
    return total


def reading_mean(n, mu, phi):
    """The NB2 mean of a reading: the one multiplier m0 of every mu that maximises the NB2 likelihood of all its nodes.

    It solves the score equation sum (n - m0 mu) / (1 + phi m0 mu) = 0, which falls in m0, so the root is unique. Nodes with mu = 0
    are skipped; NaN without a hit or without a node that has exposure.
    """
    phi = _check_phi(phi)
    n, mu = np.asarray(n, np.float64), np.asarray(mu, np.float64)
    use = mu > 0
    n, mu = n[use], mu[use]
    if n.sum() <= 0:
        return float("nan")

    def score(log_m0):
        m = np.exp(log_m0) * mu
        return float(np.sum((n - m) / (1.0 + phi * m)))

    centre = float(np.log(n.sum() / mu.sum()))
    low, high = centre - 1.0, centre + 1.0
    while score(low) <= 0:
        low -= 2.0
    while score(high) >= 0:
        high += 2.0
    return float(np.exp(optimize.brentq(score, low, high, xtol=1e-12)))


def group_logliks_multi(n, mu, codes_list, n_classes_list, phi, grid=LOG_MU_GRID):
    """One (n_classes x grid) log-likelihood array per grouping variable, from one pass over the nodes.

    codes_list holds one int array per variable (class code per node, 0 .. n_classes - 1); a class with no node has a zero row.
    The node x grid terms of a block are computed once and summed into the classes of every variable with a sparse indicator.
    """
    phi = _check_phi(phi)
    n, mu = np.asarray(n, np.float64), np.asarray(mu, np.float64)
    use = mu > 0
    n, mu = n[use], mu[use]
    codes_list = [np.asarray(c, np.int64)[use] for c in codes_list]
    for codes, k in zip(codes_list, n_classes_list):
        if len(codes) and (codes.min() < 0 or codes.max() >= k):
            raise ValueError(f"class codes must lie in [0, {k})")
    out = [np.zeros((k, len(grid))) for k in n_classes_list]
    for start in range(0, len(n), CHUNK):
        stop = min(start + CHUNK, len(n))
        terms = _terms(n[start:stop], mu[start:stop], phi, grid)
        for codes, k, ll in zip(codes_list, n_classes_list, out):
            indicator = sparse.csr_matrix((np.ones(stop - start), (codes[start:stop], np.arange(stop - start))), shape=(k, stop - start))
            ll += indicator @ terms
    return out


def group_logliks(n, mu, codes, n_classes, phi, grid=LOG_MU_GRID):
    """(n_classes x grid) summed NB2 log-likelihood per class for one grouping variable; a class with no node has a zero row."""
    return group_logliks_multi(n, mu, [codes], [n_classes], phi, grid)[0]


# ---------------------------------------------------------------- the prior, tau and the posterior
def log_prior(tau, grid=LOG_MU_GRID):
    """Normal log density of log mu_g with mean 0 and sd tau, normalised over the grid (the weights sum to one)."""
    if not (np.isfinite(tau) and tau > 0):
        raise ValueError(f"tau must be finite and positive, not {tau!r}")
    lp = -0.5 * (np.asarray(grid) / tau) ** 2
    return lp - special.logsumexp(lp)


def eb_tau(ll, tau_grid=TAU_GRID, nonempty=None, grid=LOG_MU_GRID):
    """(tau_hat, log marginal per tau): the tau of tau_grid that maximises the summed log marginal likelihood of the classes.

    The log marginal of a class at tau is logsumexp(ll row + log prior(tau)) over the grid; classes are summed over those with at
    least one node (nonempty: a bool per class; default: a row that is not all zero). The first maximiser wins a tie. Without a
    nonempty class tau_hat is NaN and the marginal is NaN everywhere.
    """
    ll = np.asarray(ll, np.float64)
    tau_grid = np.asarray(tau_grid, np.float64)
    nonempty = np.any(ll != 0.0, axis=1) if nonempty is None else np.asarray(nonempty, bool)
    if not nonempty.any():
        return float("nan"), np.full(len(tau_grid), np.nan)
    priors = np.stack([log_prior(t, grid) for t in tau_grid])  # taus x grid
    marginal = special.logsumexp(ll[nonempty][:, None, :] + priors[None, :, :], axis=2).sum(axis=0)
    return float(tau_grid[int(np.argmax(marginal))]), marginal


def posterior(ll_row, tau, grid=LOG_MU_GRID):
    """{post_mean, post_median, cri_lo, cri_hi, at_grid_edge} of mu_g from one class's log-likelihood row and the prior sd tau.

    The weights are proportional to exp(ll_row + log prior); the quantiles (bootstrap.CI_LEVEL, 2.5 and 97.5 percent) interpolate
    the cumulative weights at the mid-point of each cell linearly on the log scale, so an empty class (zero row) gives
    median 1 and limits exp(-+1.96 tau) up to one grid step. at_grid_edge is True when the outer EDGE_POINTS points on either side
    hold more than EDGE_MASS of the posterior.
    """
    grid = np.asarray(grid, np.float64)
    lw = np.asarray(ll_row, np.float64) + log_prior(tau, grid)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mid = np.maximum.accumulate(np.cumsum(w) - 0.5 * w)
    lo_p, hi_p = (1 - bootstrap.CI_LEVEL) / 2, (1 + bootstrap.CI_LEVEL) / 2

    def quantile(p):
        return float(np.exp(np.interp(p, mid, grid)))

    return {"post_mean": float(np.sum(w * np.exp(grid))), "post_median": quantile(0.5), "cri_lo": quantile(lo_p),
            "cri_hi": quantile(hi_p), "at_grid_edge": bool(w[:EDGE_POINTS].sum() > EDGE_MASS or w[-EDGE_POINTS:].sum() > EDGE_MASS)}


# ---------------------------------------------------------------- the two-way bootstrap check
def percentile_limits(values):
    """(2.5%, 97.5%) percentiles of the finite values by linear interpolation (the limits of bootstrap.summarise); (NaN, NaN) without any."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [100 * (1 - bootstrap.CI_LEVEL) / 2, 100 * (1 + bootstrap.CI_LEVEL) / 2], method="linear")
    return float(lo), float(hi)


def ratio_from_weights(hit_node, hit_uploader, wp, wu, tables, relative=False):
    """One array of per-class ratios sum(w N) / sum(w mu) per table, under the node weights wp and uploader weights wu.

    hit_node and hit_uploader give, per counted hit, the node that was chosen as parent and the uploader of the child; a hit weighs
    wp[node] x wu[uploader] (the two-way weight of bootstrap._replicate) and the exposure of a node wp[node] mu. A table is
    (node_idx, codes, mu, n_classes): its nodes, their class code, their expected hits and the class count; a table sees only the
    hits of its own nodes. A class whose weighted exposure is 0 (no node, or every node weighted 0) is NaN. With relative=True each
    ratio is divided by the ratio of all nodes of its table under the same weights (NaN when they hold no weighted hit).
    """
    hit_node = np.asarray(hit_node, np.int64)
    weighted = np.bincount(hit_node, weights=wp[hit_node] * wu[np.asarray(hit_uploader, np.int64)], minlength=len(wp))
    cache, out = {}, []
    for idx, codes, mu, k in tables:
        key = (id(idx), id(mu))  # the five variables of a reading share idx and mu: gather them once per replicate
        if key not in cache:
            cache[key] = (weighted[idx], wp[idx] * mu)
        hits, exposure = cache[key]
        num = np.bincount(codes, weights=hits, minlength=k)
        den = np.bincount(codes, weights=exposure, minlength=k)
        ratio = np.divide(num, den, out=np.full(k, np.nan), where=den > 0)
        if relative:
            whole = num.sum() / den.sum() if den.sum() > 0 else 0.0
            ratio = ratio / whole if whole > 0 else np.full(k, np.nan)
        out.append(ratio)
    return out


def ratio_replicates(ctx, hit_keep, tables, reps, relative=False):
    """One (reps x n_classes) array per table: the class ratios of replicates 0 .. reps - 1 on the two-way weights of the net context.

    Replicate r draws bootstrap.draw_weights(ctx, r, "two_way") once and applies it to every table, so the tables of one net share
    their weights (and so their covariance), and replicate r gives the same numbers whatever was drawn before it. hit_keep is a
    bool per counted hit of ctx, or None for every hit; relative is passed on to ratio_from_weights.
    """
    hit_node, hit_uploader = np.asarray(ctx["hit_parent"]), np.asarray(ctx["hit_uploader"])
    if hit_keep is not None:
        hit_keep = np.asarray(hit_keep, bool)
        if len(hit_keep) != len(hit_node):
            raise ValueError(f"hit_keep has {len(hit_keep)} entries for {len(hit_node)} counted hits")
        hit_node, hit_uploader = hit_node[hit_keep], hit_uploader[hit_keep]
    out = [np.full((int(reps), k), np.nan) for _, _, _, k in tables]
    for r in range(int(reps)):
        wp, wu = bootstrap.draw_weights(ctx, r, "two_way")
        for slot, ratio in zip(out, ratio_from_weights(hit_node, hit_uploader, wp, wu, tables, relative)):
            slot[r] = ratio
    return out


def different(cri_lo, cri_hi, boot_lo, boot_hi, n_hits=1):
    """True only when BOTH the credible interval and the bootstrap interval exclude 1 (D-13); a NaN limit or a class with no hit gives
    False."""
    def excludes(lo, hi):
        return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 1.0 or hi < 1.0))
    return int(n_hits) > 0 and excludes(cri_lo, cri_hi) and excludes(boot_lo, boot_hi)
