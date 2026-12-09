"""The fitness estimator of RQ2 and its summary statistics (FIT-01, FIT-03, FIT-04; D-01 to D-04, D-06), as pure functions on arrays.

Fitness here is derivability, how readily a model is built upon, estimated given the attachment kernel and blind to "official".
No function in this module reads a file, a node attribute or a flag: everything arrives as arrays.

D-01 (the estimator). For node i the Poisson maximum-likelihood ratio given the kernel and the month factors is
eta_i = N_i / E_i, with N_i the node's counted hits and E_i = sum over its exposure pieces of c_m (k + a)^beta seconds. The final
value is that ratio divided by the node's cohort normaliser, the cohort's pooled ratio sum N / sum E (never a geometric mean: a
zero-hit node makes it undefined). eta = 1 therefore means "attracts as the kernel predicts for its degree path, relative to
same-age peers". This is a Kong-style same-age comparison conditional on the kernel (Kong, Sarshar and Roychowdhury 2008 is the
origin of the idea); Kong's literal estimator, an ordinary-least-squares fit of log degree on log time, assumes linear kernel and a
steady clock and is not implemented. The month factors c_m are recomputed here from (a, beta) on the pieces being read,
c_m = H_m / S_m with S_m = sum of (k + a)^beta seconds over the kept pieces of month m and H_m the kept hits of month m (the Poisson
maximum-likelihood factor given the kernel at eta = 1), because params_{version}.csv carries (a, beta) but no month factors
(research Pitfall 1). Within a cohort sum N equals sum mu by construction, with mu_i = E_i x ratio.

The signature of estimate_eta is a whitelist (FIT-01): ctx, a, beta, masks over nodes, months and hits, a cohort-family array, a
span and a minimum cohort size. It has no parameter that could carry a node attribute such as the official flag, and
tests/test_fitness.py enforces that by the parameter names, by an AST walk of this module and by an invariance test on an extra ctx
key. Official nodes stay in the pool and get an eta like any other node.

D-03 (cohorts). A cohort is family x calendar month of pool entry; a node that entered late is placed by its entry month. Months
with fewer than min_cohort nodes with a hit are merged forward until the group has that many, a short tail merges backward, and a
family with fewer than min_cohort such nodes in total is one cohort; the cohort list says which cohorts are merged. A node that is
in two families takes the first family of params.FAMILIES it belongs to (family_codes counts those nodes, research Pitfall 8).

D-02 and D-04 hooks. span_months restricts pieces and hits to the first N months after a node's entry month and drops the nodes
that entered fewer than N months before the window end. E uses (k + a)^beta at every degree, including above the row's k_trunc
(extrapolation); above_trunc_share reports each node's share of expected hits from pieces above k_trunc.

D-06 and FIT-04. fit_phi fits the NB2 overdispersion phi of Var = mu + phi mu^2 by maximum likelihood over all pool nodes (zero-hit
nodes included), shrink gives the gamma-prior posterior mean eta, and select_nodes keeps nodes with at least MIN_HITS hits for
per-node REPORTING only: the selection is never used inside phi or the cohort normaliser (it would bias both upward). phi is
overdispersion beyond the fitted kernel, not the variance of fitness itself: a gamma fitness without preferential attachment looks
like a linear kernel plus aging (the Polya-Lundberg process), so the kernel absorbs much of the planted variance (research Pitfall 3).
All arithmetic is float64.

    est = fitness.estimate_eta(ctx, a, beta, cohort_family=codes)
    phi = fitness.fit_phi(est["n"][est["in_pool"]], est["mu"][est["in_pool"]])["phi"]
"""
import numpy as np
from scipy import optimize, special

from rq2lib import fekernel, groups, params

MIN_COHORT = 30                 # D-03: nodes with a hit a cohort needs before its normaliser is used
PHI_BOUNDS = (1e-6, 1e3)        # D-06: bounds of the NB2 phi search (on log phi)
MIN_HITS = fekernel.FE_MIN_HITS  # FIT-04: hits a node needs to be reported per node
ETA_GRID = np.logspace(-3, 3, 61)  # the grid of the eta CCDF


# ---------------------------------------------------------------- families
def family_codes(net):
    """(codes int8, n_multi): per node the index in params.FAMILIES of the first family it belongs to, and the nodes in two or more.

    A node with no family gets len(params.FAMILIES), its own cohort family (it is not in the four-family pool of the real
    stages, but a simulated or whole net can hold such nodes). n_multi counts the nodes in two or more families (D-03, Pitfall 8).
    """
    codes = np.full(net.n_nodes, len(params.FAMILIES), np.int8)
    seen = np.zeros(net.n_nodes, np.int64)
    for index in range(len(params.FAMILIES) - 1, -1, -1):  # the first family wins: write it last
        member = groups.family_mask(net, params.FAMILIES[index])
        codes[member] = index
        seen += member
    return codes, int((seen >= 2).sum())


# ---------------------------------------------------------------- the estimator
def entry_month_index(ctx):
    """The index in ctx["months"] of the month of each node's entry second, clipped to the window (nodes entering later are not in the pool)."""
    bounds = np.asarray(ctx["bounds"], np.int64)
    index = np.searchsorted(bounds, np.asarray(ctx["entry_sec"], np.int64), side="right") - 1
    return np.clip(index, 0, len(ctx["months"]) - 1).astype(np.int64)


def build_cohorts(family, entry_idx, has_hit, in_pool, min_cohort):
    """(cohort int64 per node, -1 outside the pool; list of cohort dicts without the sums): family x entry month, merged (D-03).

    Per family the entry months that hold pool nodes run in order and accumulate until the group has at least min_cohort nodes with
    a hit; then a new group starts. A final group with fewer merges backward into the previous one, and a family with fewer than
    min_cohort such nodes in total is one cohort. A cohort that spans more than one entry month is marked merged.
    """
    cohort = np.full(len(in_pool), -1, np.int64)
    out = []
    for fam in np.unique(family[in_pool]):
        members = in_pool & (family == fam)
        months = np.unique(entry_idx[members])
        with_hit = np.bincount(entry_idx[members & has_hit], minlength=int(months.max()) + 1)
        done, current, count = [], [], 0
        for month in months:
            current.append(int(month))
            count += int(with_hit[month])
            if count >= min_cohort:
                done.append(current)
                current, count = [], 0
        if current:
            if done:
                done[-1] += current  # the short tail merges backward
            else:
                done.append(current)  # fewer than min_cohort nodes with a hit in total: one cohort
        for group in done:
            cohort[members & (entry_idx >= group[0]) & (entry_idx <= group[-1])] = len(out)
            out.append({"family": int(fam), "month_first": group[0], "month_last": group[-1], "merged": len(group) > 1})
    return cohort, out


def estimate_eta(ctx, a, beta, node_mask=None, month_mask=None, hit_mask=None, cohort_family=None, span_months=None,
                 min_cohort=MIN_COHORT):
    """Fitness of every node of a net context given (a, beta) and the month factors recomputed from them (D-01).

    ctx is a bootstrap.net_context dict (n_nodes, months, bounds, entry_sec, pieces, hit_parent, hit_month). node_mask (bool per
    node), month_mask (bool per month) and hit_mask (bool per counted hit) keep pieces and hits; span_months keeps only the pieces
    and hits within the first span_months months of a node's entry month and drops the nodes that entered fewer than span_months
    months before the window end (D-02). cohort_family is an int array per node (family_codes) or None for one family. min_cohort
    is the number of nodes with a hit a cohort needs (D-03).

    Returns a dict: n (int64 per node, hits of the pool nodes, 0 elsewhere), expected (E per node), mu (E x the cohort ratio, 0
    outside the pool), eta (n / mu where mu > 0, NaN elsewhere), in_pool (bool), cohort (index in cohorts, -1 outside the pool),
    cohorts (list of dicts: family, month_first, month_last, n_nodes, n_with_hit, hits, expected, ratio, merged), c (month
    factors), a, beta, piece_keep (bool per piece of ctx).
    """
    pieces = ctx["pieces"]
    n_nodes, n_months = int(ctx["n_nodes"]), len(ctx["months"])
    node, month = np.asarray(pieces["node"]), np.asarray(pieces["month"])
    hit_parent, hit_month = np.asarray(ctx["hit_parent"]), np.asarray(ctx["hit_month"])
    entry_idx = entry_month_index(ctx)
    piece_keep = np.ones(len(node), bool)
    hit_keep = np.ones(len(hit_parent), bool)
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        if len(node_mask) != n_nodes:
            raise ValueError(f"node_mask has {len(node_mask)} entries for {n_nodes} nodes")
        piece_keep &= node_mask[node]
        hit_keep &= node_mask[hit_parent]
    if month_mask is not None:
        month_mask = np.asarray(month_mask, bool)
        if len(month_mask) != n_months:
            raise ValueError(f"month_mask has {len(month_mask)} entries for {n_months} months")
        piece_keep &= month_mask[month]
        hit_keep &= month_mask[hit_month]
    if hit_mask is not None:
        hit_mask = np.asarray(hit_mask, bool)
        if len(hit_mask) != len(hit_parent):
            raise ValueError(f"hit_mask has {len(hit_mask)} entries for {len(hit_parent)} counted hits")
        hit_keep &= hit_mask
    if span_months is not None:
        piece_keep &= (month - entry_idx[node]) < span_months
        hit_keep &= (hit_month - entry_idx[hit_parent]) < span_months
    if cohort_family is None:
        family = np.zeros(n_nodes, np.int64)
    else:
        family = np.asarray(cohort_family).astype(np.int64)
        if len(family) != n_nodes:
            raise ValueError(f"cohort_family has {len(family)} entries for {n_nodes} nodes")

    weight = (np.asarray(pieces["k"], np.float64)[piece_keep] + a) ** beta * np.asarray(pieces["seconds"], np.float64)[piece_keep]
    kept_node, kept_month = node[piece_keep], month[piece_keep]
    exposure = np.bincount(kept_month, weights=weight, minlength=n_months)
    hits_by_month = np.bincount(hit_month[hit_keep], minlength=n_months).astype(np.float64)
    c = np.divide(hits_by_month, exposure, out=np.zeros(n_months), where=exposure > 0)
    expected = np.bincount(kept_node, weights=c[kept_month] * weight, minlength=n_nodes)
    in_pool = np.bincount(kept_node, minlength=n_nodes) > 0
    if span_months is not None:
        in_pool &= entry_idx <= n_months - span_months
    n = np.bincount(hit_parent[hit_keep], minlength=n_nodes).astype(np.int64)
    n[~in_pool] = 0
    expected[~in_pool] = 0.0

    cohort, cohort_list = build_cohorts(family, entry_idx, n > 0, in_pool, min_cohort)
    mu = np.zeros(n_nodes)
    for j, row in enumerate(cohort_list):
        members = cohort == j
        total_n, total_e = float(n[members].sum()), float(expected[members].sum())
        ratio = total_n / total_e if total_e > 0 else 0.0
        mu[members] = expected[members] * ratio
        row.update({"n_nodes": int(members.sum()), "n_with_hit": int((n[members] > 0).sum()), "hits": int(total_n),
                    "expected": total_e, "ratio": ratio})
    eta = np.full(n_nodes, np.nan)
    positive = mu > 0
    eta[positive] = n[positive] / mu[positive]
    return {"n": n, "expected": expected, "mu": mu, "eta": eta, "in_pool": in_pool, "cohort": cohort, "cohorts": cohort_list,
            "c": c, "a": float(a), "beta": float(beta), "piece_keep": piece_keep}


def above_trunc_share(ctx, estimate, k_trunc):
    """Per node the share of its expected hits E that comes from kept pieces at degree k > k_trunc (D-04); NaN outside the pool or at E = 0."""
    pieces = ctx["pieces"]
    node, month = np.asarray(pieces["node"]), np.asarray(pieces["month"])
    k = np.asarray(pieces["k"])
    keep = estimate["piece_keep"] & (k > k_trunc)
    weight = (k[keep].astype(np.float64) + estimate["a"]) ** estimate["beta"] * np.asarray(pieces["seconds"], np.float64)[keep]
    above = np.bincount(node[keep], weights=estimate["c"][month[keep]] * weight, minlength=int(ctx["n_nodes"]))
    share = np.full(int(ctx["n_nodes"]), np.nan)
    use = estimate["in_pool"] & (estimate["expected"] > 0)
    share[use] = above[use] / estimate["expected"][use]
    return share


# ---------------------------------------------------------------- NB2 overdispersion
def _nb2_loglik(n, mu, phi):
    """Sum of the NB2 log-pmf (Var = mu + phi mu^2, r = 1 / phi) over the counts n with means mu > 0."""
    r = 1.0 / phi
    return float(np.sum(special.gammaln(n + r) - special.gammaln(r) - special.gammaln(n + 1.0) - r * np.log1p(mu / r)
                        + n * (np.log(mu) - np.log(r + mu))))


def fit_phi(n, mu):
    """{phi, loglik, converged, at_bound}: NB2 overdispersion by maximum likelihood over the nodes with mu > 0 (D-06).

    A bounded one-dimensional search on log phi inside PHI_BOUNDS (xatol 1e-6). at_bound is True when log phi sits within 0.01 of a
    bound (Poisson counts give the lower one, which is then read as "no overdispersion").
    A set with no node of mu > 0 gives NaN phi and converged False.
    """
    n = np.asarray(n, np.float64)
    mu = np.asarray(mu, np.float64)
    use = mu > 0
    if not use.any():
        return {"phi": float("nan"), "loglik": float("nan"), "converged": False, "at_bound": False}
    n, mu = n[use], mu[use]
    lo, hi = np.log(PHI_BOUNDS[0]), np.log(PHI_BOUNDS[1])
    result = optimize.minimize_scalar(lambda lp: -_nb2_loglik(n, mu, float(np.exp(lp))), bounds=(lo, hi), method="bounded",
                                      options={"xatol": 1e-6})
    at_bound = bool(result.x - lo < 1e-2 or hi - result.x < 1e-2)
    return {"phi": float(np.exp(result.x)), "loglik": float(-result.fun), "converged": bool(result.success), "at_bound": at_bound}


def shrink(n, mu, phi):
    """Gamma-prior posterior mean of eta: (n + s) / (mu + s) with s = 1 / phi (prior mean 1, variance phi); 1 where mu is 0 (no exposure)."""
    n, mu = np.asarray(n, np.float64), np.asarray(mu, np.float64)
    s = 1.0 / phi
    return np.where(mu > 0, (n + s) / (mu + s), 1.0)


def rank_p(null_values, observed):
    """(1 + number of finite null values >= observed) / (1 + number of finite null values); ties count against the observed.

    NaN when the observed value is not finite or no null value is finite. The smallest value is 1 / (1 + n), so 20 seeds cap it at 1/21.
    """
    null_values = np.asarray(null_values, np.float64)
    null_values = null_values[np.isfinite(null_values)]
    if not np.isfinite(observed) or len(null_values) == 0:
        return float("nan")
    return float((1 + np.sum(null_values >= observed)) / (1 + len(null_values)))


# ---------------------------------------------------------------- selection and summaries (FIT-04)
def select_nodes(n, min_hits=MIN_HITS):
    """Bool per node: at least min_hits hits (per-node reporting only, FIT-04)."""
    return np.asarray(n) >= min_hits


def coverage(n, selected, in_pool):
    """{n_pool, n_selected, node_share, n_hits, hit_share}: the selected nodes and the share of the pool's hits they hold (FIT-04)."""
    n, selected, in_pool = np.asarray(n, np.int64), np.asarray(selected, bool), np.asarray(in_pool, bool)
    chosen = selected & in_pool
    n_pool, n_hits = int(in_pool.sum()), int(n[in_pool].sum())
    return {"n_pool": n_pool, "n_selected": int(chosen.sum()), "node_share": float(chosen.sum() / n_pool) if n_pool else float("nan"),
            "n_hits": n_hits, "hit_share": float(n[chosen].sum() / n_hits) if n_hits else float("nan")}


def sd_log_eta(eta, selected):
    """Sample sd (ddof 1) of log eta over the selected nodes with a finite eta > 0; NaN for fewer than two."""
    eta = np.asarray(eta, np.float64)
    use = np.asarray(selected, bool) & np.isfinite(eta) & (eta > 0)
    return float(np.log(eta[use]).std(ddof=1)) if use.sum() >= 2 else float("nan")


def band(values):
    """{n, mean, sd (ddof 1), p2_5, p50, p97_5, min, max} of the finite values; NaN where there are too few."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    nan = float("nan")
    if len(values) == 0:
        return {"n": 0, "mean": nan, "sd": nan, "p2_5": nan, "p50": nan, "p97_5": nan, "min": nan, "max": nan}
    lo, mid, hi = np.percentile(values, [2.5, 50.0, 97.5], method="linear")
    return {"n": int(len(values)), "mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) >= 2 else nan,
            "p2_5": float(lo), "p50": float(mid), "p97_5": float(hi), "min": float(values.min()), "max": float(values.max())}


def ccdf(values, grid=ETA_GRID):
    """Share of the finite values at or above each grid point; NaN everywhere when there is no finite value."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    grid = np.asarray(grid, np.float64)
    if len(values) == 0:
        return np.full(len(grid), np.nan)
    return np.array([float(np.mean(values >= g)) for g in grid])
