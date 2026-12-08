"""The attachment kernel after conditioning on the parent's age: exposure and hits split by age since pool entry, the two-way
table Pi(k, age), the age-only multinomial null and the separability share (KERN-06, D-13).

Why age. Degree and age are confounded: an old node has had more time to collect children, so a kernel that rises with degree
may only be an age effect. This module splits the node time of rq2lib.exposure by the age of the parent, so that the kernel can be
fitted inside one age bin and, with a month-and-age factor, across all bins at once: the kernel *after conditioning on age*.

Age. The age of a parent at second u is u - entry_sec[parent], the time since its own pool entry (load.pool_entry). A delayed
parent (undated, or created after its first child) enters at its first child's second, so its age counts from that entry and not
from a date it does not have or that the data contradict; the stage reports the share of hits on delayed parents per age bin
(delayed_hit_share). A hit at second t is placed by the second before it, t - 1, the second its parent was last at risk at the hit
degree (the convention of the month of a hit in rq2lib.exposure): a child at entry + 30 days is in 0-30d, one at entry + 30 days
+ 1 second in 30-90d. Bins are half-open in seconds since entry, [edge_j, edge_j+1): AGE_EDGES_DAYS = (30, 90, 180, 365) gives
0-30d, 30-90d, 90-180d, 180-365d and 365d+ (AGE_BINS). The edges are a choice of this project, not of the data.

Strata. age_pieces returns the pieces of exposure.kernel_pieces cut at the age edges, with a stratum index (calendar month index x
n_bins + age bin) in the place of the month index and a stratum label array in the place of months, so that bootstrap.net_context
and row_data take it unchanged: the month factor of the Poisson model becomes a factor per (calendar month, age bin), and a row
on the strata of one bin is the kernel inside that bin (strata_mask picks strata by calendar month and bin).

Pi(k, age). age_table fits A[class, bin] with a calendar-month factor on the (month, class, bin) table by the closed-form IPF
updates of kernel.ipf in three dimensions; pi_given_age is Pi(k) inside each bin normalised to the class of k = 1 and
age_profile is the age profile inside each degree class normalised to the 0-30 day bin.

The null. null_hits redistributes the hits of every (month, age bin) stratum over the cells of that stratum in proportion to
their exposure (one multinomial draw per stratum). The stratum totals are exactly the observed ones, so age and month are kept,
and the degree is cut loose from the hits: the null's kernel is flat by construction (the refit sees only the cells up to k_max,
see null_hits). A refit on a null draw therefore has a mean beta of about 0 whatever the data are, and the observed beta lying outside the null band is expected and says little. What the
null is for is the scale: the informative quantities are the within-bin betas with their cluster-bootstrap CIs. (A draw is made on
the cells, so a degree class keeps the within-class degree mix of its exposure; putting a whole class on one degree would move
beta for reasons that have nothing to do with age.)

Separability. separability compares four Poisson models of the (month, class, bin) table by deviance: c_m (month factors only),
c_m f(class) (degree: the kernel with no age effect), c_m f(class) g(bin) (rank 1: the degree kernel and the age profile multiply)
and c_m h(class, bin) (saturated in degree and age). The interaction deviance D_rank1 - D_sat, on interaction_df degrees of
freedom, is what a single age profile cannot absorb; scaled_interaction divides it by a design effect (or, where that is not
usable, by the quasi-Poisson dispersion D_sat / df_sat) and gives its chi-square p-value, a first-order approximation. The share
1 - (D_rank1 - D_sat) / (D_degree - D_sat) is the part of the deviance that age adds to the month-and-degree model that one age
profile accounts for: 1 means the kernel has the same shape in every age bin up to a factor per bin, 0 means all of the age
effect is interaction. (The old share (D_null - D_rank1) / (D_null - D_sat) took the month-factor model as reference, so the degree
main effect filled almost all of its denominator and it was close to 1 for any kernel with a visible degree effect, WR-03.)

    ages = agekernel.age_pieces(net, rep, bounds, months)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, "pooled4", pieces=ages)
    rd = bootstrap.row_data(ctx, month_mask=agekernel.strata_mask(len(months), ages["n_bins"], bins=[0]), k_max=60)
    hits = agekernel.null_hits(rd, load.rng_for("kernel_age_null", version, "pooled", "all", 0))
"""
import numpy as np
from scipy import sparse, stats
from scipy.sparse import csgraph

from rq2lib import exposure

SECONDS_PER_DAY = 86400
AGE_EDGES_DAYS = (30, 90, 180, 365)  # days since pool entry at which the age bins change (discretion, D-13)
AGE_BINS = ("0-30d", "30-90d", "90-180d", "180-365d", "365d+")
IPF_TOL = 1e-12       # stop when the largest relative change of the fitted values between two sweeps is below this
IPF_MAX_ITER = 20000  # cap on IPF sweeps; converged is False when it is reached
DEGENERATE = 1e-9     # a deviance gap below this times max(1, hits) has no separability share
_BIG = 1 << 60        # age bounds of the first and last bin, so that no second falls outside a bin


# ---------------------------------------------------------------- the split
def age_pieces(net, rep, bounds, months, edges_days=AGE_EDGES_DAYS, seconds_per_day=SECONDS_PER_DAY):
    """exposure.kernel_pieces with every piece cut at the age edges: the kernel_pieces keys with age strata, plus the parts of a stratum.

    Per exposure piece (a pool node at degree k inside one calendar month and one age bin): node, month (the stratum index,
    calendar month index x n_bins + age bin), k, seconds, lo, calendar_month, age_bin. Per counted hit: hit_edge, hit_month
    (stratum), hit_k, hit_calendar_month, hit_age_bin. months is the stratum label array (calendar months[m] x n_bins + bin, one
    label per stratum, length n_months x n_bins), calendar_months the calendar month labels as given, bounds as in kernel_pieces,
    n_bins and edges_seconds. The edges are given in days and cut at entry + edge x seconds_per_day (a test may pass
    seconds_per_day=1); seconds are conserved: summed over the bins a piece has the seconds it had. A hit's age is
    t - 1 - entry_sec[parent], so it sits in a stratum with exposure (ValueError from exposure.aggregate_pieces otherwise).
    ValueError for edges that are not positive and strictly increasing, and whatever kernel_pieces raises.
    """
    edges = np.rint(np.asarray(edges_days, np.float64) * seconds_per_day).astype(np.int64)
    if len(edges) == 0 or (edges <= 0).any() or (np.diff(edges) <= 0).any():
        raise ValueError(f"age edges must be positive and strictly increasing, not {list(edges_days)}")
    n_bins = len(edges) + 1
    cuts = np.concatenate([[-_BIG], edges, [_BIG]]).astype(np.int64)
    base = exposure.kernel_pieces(net, rep, bounds, months)
    entry = np.asarray(rep["entry_sec"], np.int64)

    node = base["node"]
    age_lo = base["lo"] - entry[node]
    age_hi = age_lo + base["seconds"]
    first = np.searchsorted(cuts, age_lo, side="right") - 1
    last = np.searchsorted(cuts, age_hi - 1, side="right") - 1
    count = last - first + 1
    which = np.repeat(np.arange(len(node)), count)
    age_bin = first[which] + (np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count))
    seconds = np.minimum(age_hi[which], cuts[age_bin + 1]) - np.maximum(age_lo[which], cuts[age_bin])
    node = node[which]
    calendar_month = base["month"][which]

    hit_edge = base["hit_edge"]
    hit_age = net.t[hit_edge] - 1 - entry[net.parent[hit_edge].astype(np.int64)]
    hit_age_bin = np.searchsorted(cuts, hit_age, side="right") - 1
    calendar = np.asarray(months).astype(np.int64)
    labels = (calendar[:, None] * n_bins + np.arange(n_bins, dtype=np.int64)[None, :]).ravel()
    return {"node": node, "month": calendar_month * n_bins + age_bin, "k": base["k"][which], "seconds": seconds,
            "lo": np.maximum(base["lo"][which], entry[node] + cuts[age_bin]),
            "hit_edge": hit_edge, "hit_month": base["hit_month"] * n_bins + hit_age_bin, "hit_k": base["hit_k"],
            "months": labels, "bounds": base["bounds"], "calendar_month": calendar_month, "age_bin": age_bin,
            "hit_calendar_month": base["hit_month"], "hit_age_bin": hit_age_bin, "n_bins": n_bins, "calendar_months": calendar,
            "edges_seconds": edges}


def strata_mask(n_months, n_bins, month_mask=None, bins=None):
    """Bool per stratum (index month x n_bins + bin): the strata of the chosen calendar months (default all) and age bins (default all)."""
    months = np.ones(n_months, bool) if month_mask is None else np.asarray(month_mask, bool)
    if len(months) != n_months:
        raise ValueError(f"month_mask has {len(months)} entries for {n_months} months")
    chosen = np.ones(n_bins, bool)
    if bins is not None:
        chosen = np.zeros(n_bins, bool)
        for b in bins:
            if not 0 <= int(b) < n_bins:
                raise ValueError(f"age bin {b} is outside 0..{n_bins - 1}")
            chosen[int(b)] = True
    return (months[:, None] & chosen[None, :]).ravel()


def dense_index(cells, cls_of_k, n_bins, k_max=None):
    """(flat, shape, keep): where the cells of a row sit in the dense (calendar month, class, bin) table.

    cells is a row_data cells frame whose month column holds stratum labels (calendar month x n_bins + bin); keep (bool per cell)
    selects k <= k_max (default all); flat is the index of every cell into a table of shape (n calendar months of the cells,
    n classes up to k_max, n_bins), so np.bincount(flat[keep], weights=values[keep], minlength=prod(shape)) builds the dense hits
    or exposure table of the kept cells.
    """
    label = cells["month"].to_numpy(np.int64)
    k = cells["k"].to_numpy(np.int64)
    keep = np.ones(len(k), bool) if k_max is None else k <= int(k_max)
    cls_of_k = np.asarray(cls_of_k, np.int64)
    n_classes = int(cls_of_k[min(int(k[keep].max()) if keep.any() else 0, len(cls_of_k) - 1)]) + 1
    _, month_index = np.unique(label // n_bins, return_inverse=True)
    n_months = int(month_index.max()) + 1 if len(month_index) else 0
    flat = (month_index * n_classes + cls_of_k[k]) * n_bins + label % n_bins
    return flat, (n_months, n_classes, n_bins), keep


# ---------------------------------------------------------------- IPF on a dense table
def _dense(table, shape):
    return np.asarray(table, np.float64).reshape(shape)


def _month_cell_fit(h, e, tol=IPF_TOL, max_iter=IPF_MAX_ITER):
    """(A, c, converged, n_iter): hits ~ c_m A[class, bin] exposure by the closed-form IPF updates on the dense tables h, e."""
    n_months, n_classes, n_bins = h.shape
    h_cb, h_m = h.sum(axis=0), h.sum(axis=(1, 2))
    a, c = np.ones((n_classes, n_bins)), np.ones(n_months)
    converged, n_iter = False, 0
    for n_iter in range(1, max_iter + 1):
        den = np.einsum("m,mcb->cb", c, e)
        a_new = np.divide(h_cb, den, out=np.zeros_like(h_cb), where=den > 0)
        den_m = np.einsum("cb,mcb->m", a_new, e)
        c = np.divide(h_m, den_m, out=np.zeros_like(h_m), where=den_m > 0)
        if c.sum() > 0:
            c, a_new = c * n_months / c.sum(), a_new * c.sum() / n_months
        top = np.maximum(a_new, a)
        change = np.max(np.divide(np.abs(a_new - a), top, out=np.zeros_like(top), where=top > 0)) if top.size else 0.0
        a = a_new
        if change < tol:
            converged = True
            break
    return a, c, converged, n_iter


def age_table(hits, expo, n_months, n_classes, n_bins, one=1, tol=IPF_TOL, max_iter=IPF_MAX_ITER):
    """Pi(k, age) by IPF on the (month, class, bin) table: {"a", "pi_given_age", "age_profile", "month_factor", "n_iter", "converged"}.

    hits and expo hold one value per (calendar month, class, bin), in that order (a flat array or one of that shape; hits may be
    real, as in a bootstrap replicate). The model is hits ~ c_m A[class, bin] exposure, c_m a free factor per calendar month.
    pi_given_age[c, b] = A[c, b] / A[one, b] (the kernel inside bin b normalised to the class of k = 1, `one` is its index) and
    age_profile[c, b] = A[c, b] / A[c, 0] (the profile over the bins inside class c, normalised to the first bin); both are NaN
    where the class has no exposure in the bin or the normalising value is 0.
    """
    shape = (int(n_months), int(n_classes), int(n_bins))
    h, e = _dense(hits, shape), _dense(expo, shape)
    a, c, converged, n_iter = _month_cell_fit(h, e, tol, max_iter)
    a = np.where(e.sum(axis=0) > 0, a, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        base_b = np.where(a[one, :] > 0, a[one, :], np.nan)
        base_c = np.where(a[:, 0] > 0, a[:, 0], np.nan)
        pi_given_age = a / base_b[None, :]
        age_profile = a / base_c[:, None]
    return {"a": a, "pi_given_age": pi_given_age, "age_profile": age_profile, "month_factor": c, "n_iter": n_iter,
            "converged": converged}


# ---------------------------------------------------------------- separability
def _deviance(y, mu):
    """Poisson deviance 2 sum [y log(y / mu) - (y - mu)] over the cells, y log(y / mu) = 0 at y = 0; inf when a hit sits where mu is 0."""
    pos = y > 0
    if (pos & ~(mu > 0)).any():
        return float("inf")
    term = np.zeros_like(y)
    term[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return float(2.0 * np.sum(term - (y - mu)))


def _rank1_fit(h, e, tol=IPF_TOL, max_iter=IPF_MAX_ITER):
    """The fitted values of hits ~ c_m f_c g_b exposure by IPF on the three margins of h (months, classes, bins)."""
    h_m, h_c, h_b = h.sum(axis=(1, 2)), h.sum(axis=(0, 2)), h.sum(axis=(0, 1))
    c, f, g = np.ones(h.shape[0]), np.ones(h.shape[1]), np.ones(h.shape[2])
    mu = np.einsum("m,c,b,mcb->mcb", c, f, g, e)
    for _ in range(max_iter):
        den = np.einsum("c,b,mcb->m", f, g, e)
        c = np.divide(h_m, den, out=np.zeros_like(h_m), where=den > 0)
        den = np.einsum("m,b,mcb->c", c, g, e)
        f = np.divide(h_c, den, out=np.zeros_like(h_c), where=den > 0)
        den = np.einsum("m,c,mcb->b", c, f, e)
        g = np.divide(h_b, den, out=np.zeros_like(h_b), where=den > 0)
        new = np.einsum("m,c,b,mcb->mcb", c, f, g, e)
        done = np.max(np.abs(new - mu)) <= tol * max(float(new.max()), 1e-300)
        mu = new
        if done:
            break
    return mu


def _degree_fit(h, e, tol=IPF_TOL, max_iter=IPF_MAX_ITER):
    """The fitted values of hits ~ c_m f_c exposure (no age effect) by IPF on the month and class margins of h."""
    h_m, h_c = h.sum(axis=(1, 2)), h.sum(axis=(0, 2))
    c, f = np.ones(h.shape[0]), np.ones(h.shape[1])
    mu = np.einsum("m,c,mcb->mcb", c, f, e)
    for _ in range(max_iter):
        den = np.einsum("c,mcb->m", f, e)
        c = np.divide(h_m, den, out=np.zeros_like(h_m), where=den > 0)
        den = np.einsum("m,mcb->c", c, e)
        f = np.divide(h_c, den, out=np.zeros_like(h_c), where=den > 0)
        new = np.einsum("m,c,mcb->mcb", c, f, e)
        done = np.max(np.abs(new - mu)) <= tol * max(float(new.max()), 1e-300)
        mu = new
        if done:
            break
    return mu


def separability(hits, expo, n_months, n_classes, n_bins, tol=IPF_TOL, max_iter=IPF_MAX_ITER):
    """{"d_null", "d_degree", "d_rank1", "d_sat", "share"}: Poisson deviances of c_m, c_m f(class), c_m f(class) g(bin) and c_m h(class, bin).

    hits and expo are as in age_table. share = 1 - (d_rank1 - d_sat) / (d_degree - d_sat), the part of what age adds to the
    month-and-degree model that one age profile accounts for: NaN when the saturated model explains nothing the degree model does
    not (the gap is below DEGENERATE x max(1, hits)) or a deviance is infinite. Cells without exposure carry no hits and count
    in no model. The same tolerance serves the point estimate and the bootstrap replicates (WR-03).
    """
    shape = (int(n_months), int(n_classes), int(n_bins))
    h, e = _dense(hits, shape), _dense(expo, shape)
    e_m = e.sum(axis=(1, 2))
    c0 = np.divide(h.sum(axis=(1, 2)), e_m, out=np.zeros(shape[0]), where=e_m > 0)
    mu_null = c0[:, None, None] * e
    a, c, _, _ = _month_cell_fit(h, e, tol, max_iter)
    mu_sat = c[:, None, None] * a[None, :, :] * e
    d_null, d_degree, d_rank1, d_sat = (_deviance(h, mu) for mu in (mu_null, _degree_fit(h, e, tol, max_iter),
                                                                 _rank1_fit(h, e, tol, max_iter), mu_sat))
    gap = d_degree - d_sat
    usable = np.isfinite(gap) and np.isfinite(d_rank1) and gap > DEGENERATE * max(1.0, float(h.sum()))
    share = 1.0 - (d_rank1 - d_sat) / gap if usable else float("nan")
    return {"d_null": d_null, "d_degree": d_degree, "d_rank1": d_rank1, "d_sat": d_sat, "share": share}


def interaction_df(expo, n_months, n_classes, n_bins):
    """(df, df_sat): degrees of freedom of D_rank1 - D_sat and of D_sat, counted on the cells that have exposure.

    The rank-1 model has one parameter per class and bin of the (class, bin) support minus one per connected piece of that
    support (a bipartite graph of classes and bins joined where a cell has exposure), the saturated model one per (class, bin)
    cell; df is their difference. df_sat is the number of (month, class, bin) cells with exposure minus the saturated model's
    parameters (one per month, one per (class, bin) cell, minus one).
    """
    e = _dense(expo, (int(n_months), int(n_classes), int(n_bins)))
    support = e.sum(axis=0) > 0
    cls, bin_ = np.nonzero(support)
    n_cb = len(cls)
    if n_cb == 0:
        return 0, 0
    used_c, used_b = np.unique(cls), np.unique(bin_)
    ci, bi = np.searchsorted(used_c, cls), np.searchsorted(used_b, bin_)
    graph = sparse.coo_matrix((np.ones(n_cb), (ci, len(used_c) + bi)), shape=(len(used_c) + len(used_b),) * 2)
    n_pieces = csgraph.connected_components(graph, directed=False)[0]
    df = int(n_cb - (len(used_c) + len(used_b) - n_pieces))
    n_obs, n_active_months = int((e > 0).sum()), int((e.sum(axis=(1, 2)) > 0).sum())
    return df, int(n_obs - (n_active_months + n_cb - 1))


def scaled_interaction(d_rank1, d_sat, df, deff, df_sat):
    """{"stat", "scale", "scale_source", "p"}: the interaction deviance D_rank1 - D_sat divided by its scale, with its chi-square p-value.

    The scale is the design effect deff when it is finite and positive ("design effect": the deff of beta of the conditioned
    row, applied to a statistic of df degrees of freedom, so a first-order one-parameter approximation), else the quasi-Poisson
    dispersion D_sat / df_sat ("dispersion"), else NaN ("none"). The p-value is the chi-square tail of the scaled statistic on
    df degrees of freedom; NaN when df is not positive or there is no scale.
    """
    nan = float("nan")
    raw = d_rank1 - d_sat
    dispersion = d_sat / df_sat if df_sat > 0 and np.isfinite(d_sat) else nan
    if np.isfinite(deff) and deff > 0:
        scale, source = float(deff), "design effect"
    elif np.isfinite(dispersion) and dispersion > 0:
        scale, source = float(dispersion), "dispersion"
    else:
        return {"stat": nan, "scale": nan, "scale_source": "none", "p": nan}
    stat = raw / scale if np.isfinite(raw) else nan
    p = float(stats.chi2.sf(max(stat, 0.0), df)) if np.isfinite(stat) and df > 0 else nan
    return {"stat": stat, "scale": scale, "scale_source": source, "p": p}


# ---------------------------------------------------------------- the age-only null
def null_hits(rd, rng):
    """Per-cell hits of one draw of the age-only null: every stratum's hits redistributed over its cells in proportion to exposure.

    rd is a bootstrap.row_data dict (only rd["cells"] is read: month = stratum label, k, hits, exposure_s); rng a numpy
    Generator. Per stratum one multinomial draw of the stratum's hit total over its cells with probabilities proportional to
    the exposure, so the totals are exactly the observed ones, a cell without exposure gets no hit, and the degree has no
    influence on where a hit lands: the mean fitted beta of the draws is about 0 by construction. Returns int64, one value
    per cell in the order of rd["cells"], for kernel.reweight(rd["p_fit"], null[rd["kept_idx"]], expo[rd["kept_idx"]]).

    The totals are exact over all cells of a stratum, those above the row's k_max included. The refit keeps only the cells up to
    k_max (kept_idx), so the null hits it sees are the share of each stratum's draw that lands at or below k_max, and they do not
    add up to the observed hits of the row (IN-06). That leaves the mean-zero property, but it changes the variance of the band.
    """
    cells = rd["cells"]
    stratum = cells["month"].to_numpy(np.int64)
    hits = cells["hits"].to_numpy(np.int64)
    expo = cells["exposure_s"].to_numpy(np.float64)
    out = np.zeros(len(cells), np.int64)
    order = np.argsort(stratum, kind="stable")
    sorted_label = stratum[order]
    starts = np.flatnonzero(np.r_[True, sorted_label[1:] != sorted_label[:-1]]) if len(order) else np.zeros(0, np.int64)
    for lo, hi in zip(starts, np.r_[starts[1:], len(order)]):
        idx = order[lo:hi]
        total = int(hits[idx].sum())
        if total == 0:
            continue
        weight = expo[idx]
        if weight.sum() <= 0:
            raise ValueError(f"stratum {int(stratum[idx[0]])} has hits and no exposure")
        out[idx] = rng.multinomial(total, weight / weight.sum())
    return out
