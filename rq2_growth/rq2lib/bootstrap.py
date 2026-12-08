"""Two-way cluster bootstrap of the attachment kernel on stored arrays, and the design-effect-adjusted beta = 1 test
(KERN-02, KERN-03, KERN-04; D-01, D-05, D-06, D-07).

Why a cluster bootstrap. Events are not independent draws: the children of one parent share its popularity, and the children
one account uploads are one person's decision (bulk uploads). Both clusters cross, so the resampling unit is the pair: the
two-way pigeonhole bootstrap of Owen (2007), with the independent-weight form of Owen and Eckles (2012): every replicate draws
one Poisson(1) weight per parent node and one per child uploader; a hit weighs w_parent x w_uploader (the parent that was
chosen and the account that chose it) and the exposure of a parent weighs w_parent only. Poisson(1) weights, not resampled
indices, because then the weights of one net are the same for every group (family, base model, official, community) fitted from it,
so a joint test keeps the covariance between groups; the weights of replicate r come from the stream of the label
(BOOT_LABEL, version, net_key, r), so a replicate gives the same numbers whatever was run before it, and r..r+n can be run
in separate calls.

No replicate replays an event or rebuilds a DataFrame. net_context stores the exposure pieces and the counted hits once;
row_data aggregates them into the cells of one row (a mask over parents) and a sparse parent-by-cell exposure matrix; a replicate
is then two array operations (hits = a weighted bincount, exposure = XT @ w_parent) and a warm-started fit
(kernel.fit_prepared) and IPF (kernel.ipf_prepared) on the reweighted cells.

The truncation degree k_trunc (D-01: the upper edge of the last degree class with at least MIN_PARENTS distinct parents) is
fixed from the original sample and never re-chosen inside a replicate: a replicate that chose its own cut-off would estimate a
different quantity (beta moves from about 0.99 to 1.13 as the cut moves from 6,900 to 120). The CIs are therefore conditional
on the cut-off, and rows at other cut-offs are reported next to the headline. CIs are percentile limits (CI_TYPE) of the replicate
estimates; a replicate with no hits or fewer than two classes with hits is NaN and counted in n_boot_failed. A replicate fit is
warm-started at the point fit, and kernel.fit_prepared restarts it while it improves when it fails the projected-gradient test,
the profile check or the scan of the profile over a (SCAN_GRID log-spaced values, beta maximised at each; WR-05: the profile
check holds beta fixed, so alone it cannot see a second peak at another beta, as on the 16 of 1,000 replicates of the
quant_collapsed Mistral official headline row that had converged on the lower peak); one that still fails is counted in
n_boot_unconverged and stays in the limits. A peak narrower than the scan grid can still be missed. The point fits of the group
tests (kernel.fit_joint with a shared beta or a shared a and beta) scan the sums of the groups' grids (WR-03), so the free and the
shared fits are compared on equal terms; the warm-started replicate fits of the shared beta are not scanned (rq2_growth/README.md,
"Bootstrap replicates").

D-06: the naive likelihood-ratio test of beta = 1 treats the events as independent. summarise divides it by the design effect
deff_beta = var_boot(beta) / var_naive(beta) (the naive variance is the curvature of the profile log-likelihood,
kernel.profile_var_beta) and compares the result with the chi-square distribution with one degree of freedom. D-07: the
headline uses N_BOOT = 1000 replicates (the 2.5% and 97.5% percentiles are not stable below that), sensitivity runs
N_BOOT_SENS = 200 and are labelled rough; a stage that runs fewer than N_BOOT replicates must call itself provisional.

    ctx = bootstrap.net_context(net, rep, bounds, months, "full", "pooled4")
    rd = bootstrap.row_data(ctx)
    boot = bootstrap.run(ctx, [rd], 200)[0]
    row = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)

Group differences (D-10 the four matched bases, D-12 official against community) are tested on the rows of one net with the same
replicate weights (run_joint, joint_test): the groups share uploaders and sometimes parents, and a separate weight draw per
group would make their covariance zero and every difference look more significant than it is (research Pitfall 3). The naive
joint LRs (kernel.joint_lr: equal beta, then equal a given a shared beta) are divided by the mean eigenvalue delta of
(C V_naive C')^-1 (C V_boot C'), the first-order Rao-Scott design effect of the contrast (assumption A2; with one degree of
freedom the same ratio of variances as the beta = 1 test above); rao_scott also gives the bootstrap Wald statistic
(C theta)' (C V_boot C')^-1 (C theta) as the cross-check, which is what "agrees with the bootstrap CI" means for more than one
degree of freedom. A group difference is claimed from the adjusted LR; the naive LR is reported labelled naive.
"""
import numpy as np
import pandas as pd
from scipy import sparse, stats

import load
from rq2lib import bins, exposure, kernel

N_BOOT = 1000          # D-07: replicates of a headline row
N_BOOT_SENS = 200      # D-07: replicates of a sensitivity row (rough percentile limits)
CI_LEVEL = 0.95        # level of the percentile limits
CI_TYPE = "percentile_two_way"  # written into every row of the parameter file
BOOT_LABEL = "kernel_boot"      # first label of every replicate stream, see draw_weights
MIN_FIT_CLASSES = 5    # a row needs at least this many non-thin classes with hits to be fitted
MODES = ("two_way", "parent", "uploader")  # which weights are drawn: both (D-05), or one-way diagnostics (parent only, uploader only)
SECONDS_PER_DAY = 86400


# ---------------------------------------------------------------- context
def uploader_codes(net):
    """(codes, n_uploaders): an int64 code per edge for the account that uploaded the edge's child, codes by sorted author text.

    A child with an empty or missing author, or a net without a nodes table, is its own uploader: it gets a code of its own
    after the named authors, so it is never pooled with anyone.
    """
    child = net.child.astype(np.int64)
    if net.nodes is None or "author" not in net.nodes.columns:
        author = pd.Series(np.full(net.n_nodes, None, dtype=object))
    else:
        author = pd.Series(net.nodes["author"].to_numpy(object))
    text = author.to_numpy(object)[child]
    named = pd.Series(text).notna().to_numpy() & (pd.Series(text).astype(str).to_numpy() != "")
    codes = np.empty(len(child), np.int64)
    names, inverse = np.unique(text[named].astype(str), return_inverse=True)
    codes[named] = inverse
    own, own_inverse = np.unique(child[~named], return_inverse=True)
    codes[~named] = len(names) + own_inverse
    return codes, int(len(names) + len(own))


def net_context(net, rep, bounds, months, version, net_key, pieces=None):
    """Everything about one net that the rows and replicates share: exposure pieces and, per counted hit, its edge and attributes.

    pieces default to exposure.kernel_pieces(net, rep, bounds, months). A caller may pass its own pieces (a launch-window skip,
    start-of-month degrees, age strata): they carry the kernel_pieces keys and their own "months" array, which replaces the
    months argument; the month index of a piece or hit is then only a stratum label for the month factor and is never
    checked against bounds. Hit arrays (one entry per counted hit): hit_edge, hit_parent, hit_month, hit_k, hit_t (the event
    second), hit_uploader (uploader_codes), hit_day (UTC day), hit_rel (rel code). edges_per_node counts every edge of a parent,
    whatever its date or use code (the edge-use denominator).
    """
    if pieces is None:
        pieces = exposure.kernel_pieces(net, rep, bounds, months)
    codes, n_uploaders = uploader_codes(net)
    edge = pieces["hit_edge"]
    hit_t = net.t[edge]
    return {"version": version, "net_key": net_key, "n_nodes": net.n_nodes, "months": pieces["months"],
            "bounds": np.asarray(bounds, np.int64), "entry_sec": np.asarray(rep["entry_sec"], np.int64), "pieces": pieces,
            "hit_edge": edge, "hit_parent": net.parent[edge].astype(np.int64), "hit_month": pieces["hit_month"],
            "hit_k": pieces["hit_k"], "hit_t": hit_t, "hit_uploader": codes[edge], "hit_day": hit_t // SECONDS_PER_DAY,
            "hit_rel": net.rel[edge], "n_uploaders": n_uploaders,
            "edges_per_node": np.bincount(net.parent, minlength=net.n_nodes).astype(np.int64)}


# ---------------------------------------------------------------- rows
def row_data(ctx, node_mask=None, truncate=True, hit_mask=None, month_mask=None, k_min=0, min_parents=bins.MIN_PARENTS, k_max=None):
    """The cells, class table, prepared fits and exposure matrix of one row: the parents in node_mask (default all).

    cells are exactly exposure.kernel_cells with that pool mask. Options, each changing one thing: hit_mask (bool per counted
    hit of ctx) removes hits only and leaves the exposure; month_mask (bool per month index of ctx["months"], which for
    precomputed pieces is a stratum label) removes those months from hits and exposure alike; k_min drops every cell below that
    degree (k_min = 1 leaves no Pi(0)); min_parents is the thin-class cut-off (thin means fewer distinct parents) and decides k_trunc;
    k_max caps the fitted degrees at k_max instead of k_trunc (k_trunc is still reported), so several rows can be fitted on one cut.
    k_trunc is the k_hi of the last degree class that is not thin (None when no class qualifies); truncate keeps the cells
    with k <= k_trunc for the fit, without it every cell is fitted. p_fit is the prepared fit table (kept cells), p_all the
    prepared table of every cell (for IPF, thin classes included), xt the sparse (cells x nodes) exposure matrix in seconds,
    hit_cell the cell of every counted hit of the row. fit_note is "" when the row can be fitted and else says why not: "no hits",
    "no non-thin class (every class has fewer than {min_parents} parents)", "no hit in the class of k = 1" or "fewer than 5
    non-thin classes" (the row then has no a and beta; it never raises). n_hits is the hits in the kept cells. The all-thin row
    (the pool has hits, but no degree class has min_parents distinct parents, so k_trunc is None and no cut is given) keeps no
    cell, so its n_hits is 0 and n_hits / n_edges_pool is 0: no estimate uses its hits (D-15), and fit_note gives the reason.
    n_hits_all is every counted hit of the row, whatever the cut.
    """
    pieces = ctx["pieces"]
    piece_keep = hit_keep = None
    n_edges_pool = int(ctx["edges_per_node"].sum())
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        if len(node_mask) != ctx["n_nodes"]:
            raise ValueError(f"node_mask has {len(node_mask)} entries for {ctx['n_nodes']} nodes")
        piece_keep, hit_keep = node_mask[pieces["node"]], node_mask[ctx["hit_parent"]]
        n_edges_pool = int(ctx["edges_per_node"][node_mask].sum())
    if hit_mask is not None:
        hit_mask = np.asarray(hit_mask, bool)
        if len(hit_mask) != len(ctx["hit_edge"]):
            raise ValueError(f"hit_mask has {len(hit_mask)} entries for {len(ctx['hit_edge'])} counted hits")
        hit_keep = hit_mask if hit_keep is None else hit_keep & hit_mask
    if month_mask is not None:
        month_mask = np.asarray(month_mask, bool)
        if len(month_mask) != len(ctx["months"]):
            raise ValueError(f"month_mask has {len(month_mask)} entries for {len(ctx['months'])} months")
        by_month, hit_by_month = month_mask[pieces["month"]], month_mask[pieces["hit_month"]]
        piece_keep = by_month if piece_keep is None else piece_keep & by_month
        hit_keep = hit_by_month if hit_keep is None else hit_keep & hit_by_month
    if k_min > 0:
        by_k, hit_by_k = pieces["k"] >= k_min, pieces["hit_k"] >= k_min
        piece_keep = by_k if piece_keep is None else piece_keep & by_k
        hit_keep = hit_by_k if hit_keep is None else hit_keep & hit_by_k
    hit_parent = ctx["hit_parent"] if hit_keep is None else ctx["hit_parent"][hit_keep]
    hit_uploader = ctx["hit_uploader"] if hit_keep is None else ctx["hit_uploader"][hit_keep]
    cells, node_k, piece_cell, hit_cell = exposure.aggregate_pieces(pieces, piece_keep, hit_keep)
    piece_node = pieces["node"] if piece_keep is None else pieces["node"][piece_keep]
    piece_seconds = pieces["seconds"] if piece_keep is None else pieces["seconds"][piece_keep]

    cls_of_k, classes = bins.degree_classes(int(cells["k"].max()) if len(cells) else 0)
    table = bins.class_table(cells, node_k, cls_of_k, classes)
    table["thin"] = table["n_parents"] < min_parents
    nonthin = table[~table["thin"]]
    k_trunc = int(nonthin["k_hi"].max()) if len(nonthin) else None
    events = int(table["events"].sum())
    thin_event_share = float(table.loc[table["thin"], "events"].sum() / events) if events else 0.0
    n_thin_below = int((table["thin"] & (table["k_hi"] <= k_trunc)).sum()) if k_trunc is not None else 0

    k = cells["k"].to_numpy(np.int64)
    if k_max is not None:
        kept = k <= int(k_max)
    elif not truncate:
        kept = np.ones(len(cells), bool)
    elif k_trunc is None:
        kept = np.zeros(len(cells), bool)
    else:
        kept = k <= k_trunc
    kept_idx = np.flatnonzero(kept)
    kept_cells = cells.iloc[kept_idx]
    n_hits = int(kept_cells["hits"].sum())
    n_hits_all = int(cells["hits"].sum())
    all_thin = k_trunc is None and truncate and k_max is None and n_hits_all > 0  # hits, but no class with min_parents parents

    fit_class = table[table["class"].isin(np.unique(cls_of_k[k[kept]])) & (table["events"] > 0)]
    n_nonthin_with_hits = int((~fit_class["thin"]).sum())
    one = int(cls_of_k[1]) if len(cls_of_k) > 1 else -1
    if all_thin:
        fit_note = f"no non-thin class (every class has fewer than {min_parents} parents)"
    elif n_hits == 0:
        fit_note = "no hits"
    elif int(kept_cells.loc[cls_of_k[kept_cells["k"].to_numpy(np.int64)] == one, "hits"].sum()) == 0:
        fit_note = "no hit in the class of k = 1"
    elif n_nonthin_with_hits < MIN_FIT_CLASSES:
        fit_note = f"fewer than {MIN_FIT_CLASSES} non-thin classes"
    else:
        fit_note = ""

    xt = sparse.csr_matrix((piece_seconds.astype(np.float64), (piece_cell, piece_node)), shape=(len(cells), ctx["n_nodes"]))
    return {"version": ctx["version"], "net_key": ctx["net_key"], "cells": cells, "node_k": node_k, "cls_of_k": cls_of_k,
            "classes": classes, "table": table, "k_trunc": k_trunc, "k_min": int(k_min), "min_parents": int(min_parents),
            "truncate": bool(truncate), "k_max": k_max, "thin_event_share": thin_event_share, "n_thin_below_k_trunc": n_thin_below,
            "kept": kept, "kept_idx": kept_idx, "n_hits": n_hits, "n_hits_all": n_hits_all, "n_classes_fit": int(len(fit_class)),
            "n_edges_pool": n_edges_pool, "fit_note": fit_note, "hit_cell": hit_cell, "hit_parent": hit_parent,
            "hit_uploader": hit_uploader, "xt": xt,
            "p_fit": kernel.prepare(kept_cells, cls_of_k) if len(kept_cells) else None,
            "p_all": kernel.prepare(cells, cls_of_k) if len(cells) else None}


def point_estimate(rd):
    """The row's estimates on the original sample, cached in rd: {"fit", "pi", "pi0", "lr", "p_value", "var_beta"}.

    fit is the kernel.fit_prepared result on the kept cells, None when rd["fit_note"] says the row is not fitted; pi is the
    IPF kernel Pi(k)/Pi(1) per degree class (all NaN when no class of k = 1 has hits); lr and p_value the naive likelihood-ratio
    test of beta = 1, var_beta the naive profile variance of beta (NaN without a fit).
    """
    if "point" in rd:
        return rd["point"]
    n_classes = len(rd["classes"])
    pi = np.full(n_classes, np.nan)
    if rd["p_all"] is not None and len(rd["cls_of_k"]) >= 2:
        pi = kernel.ipf_prepared(rd["p_all"], strict=False)["pi"]
    fit, lr, p_value, var_beta = None, np.nan, np.nan, np.nan
    if not rd["fit_note"]:
        fit = kernel.fit_prepared(rd["p_fit"])
        lr, p_value = kernel.lr_beta(rd["p_fit"], fit)
        var_beta = kernel.profile_var_beta(rd["p_fit"], fit)
    rd["point"] = {"fit": fit, "pi": pi, "pi0": float(pi[0]) if rd["k_min"] == 0 and n_classes else float("nan"),
                   "lr": lr, "p_value": p_value, "var_beta": var_beta}
    return rd["point"]


# ---------------------------------------------------------------- replicates
def draw_weights(ctx, r, mode="two_way"):
    """(w_parent, w_uploader) of replicate r: Poisson(1) float64 weights per node and per uploader, from the stream of replicate r.

    The stream is load.rng_for(BOOT_LABEL, version, net_key, r); the node weights are drawn first and the uploader weights second,
    always both. mode "parent" returns all-ones uploader weights, mode "uploader" all-ones node weights (the one-way diagnostics).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    rng = load.rng_for(BOOT_LABEL, ctx["version"], ctx["net_key"], int(r))
    wp = rng.poisson(1.0, ctx["n_nodes"]).astype(np.float64)
    wu = rng.poisson(1.0, ctx["n_uploaders"]).astype(np.float64)
    if mode == "parent":
        wu = np.ones_like(wu)
    elif mode == "uploader":
        wp = np.ones_like(wp)
    return wp, wu


def _replicate(rd, point, wp, wu):
    """(a, beta, converged, pi) of one reweighted row; a, beta NaN when the row has no fit or the replicate has no usable hits."""
    n_classes = len(rd["classes"])
    nan = float("nan")
    if rd["p_all"] is None:
        return nan, nan, False, np.full(n_classes, np.nan)
    hits = np.bincount(rd["hit_cell"], weights=wp[rd["hit_parent"]] * wu[rd["hit_uploader"]], minlength=len(rd["cells"]))
    expo = rd["xt"] @ wp
    pi = np.full(n_classes, np.nan)
    if len(rd["cls_of_k"]) >= 2:
        pi = kernel.ipf_prepared(kernel.reweight(rd["p_all"], hits, expo), strict=False)["pi"]
    if point["fit"] is None:
        return nan, nan, False, pi
    p = kernel.reweight(rd["p_fit"], hits[rd["kept_idx"]], expo[rd["kept_idx"]])
    if p["n_hits"] <= 0 or int((p["h_mc"].reshape(p["n_months"], p["n_classes"]).sum(axis=0) > 0).sum()) < 2:
        return nan, nan, False, pi
    fit = kernel.fit_prepared(p, start=(float(np.log(point["fit"]["a"])), point["fit"]["beta"]))
    return fit["a"], fit["beta"], fit["converged"], pi


def run(ctx, rds, reps, mode="two_way", start_rep=0):
    """Replicate every row of rds on the shared weights of each replicate: a list with one dict per row.

    Each dict has a, beta (float per replicate, NaN for a failed one), converged (bool) and pi (replicates x degree classes,
    the IPF kernel Pi(k)/Pi(1) of each reweighted table). reps is an int, or one int per row (a row with fewer replicates stops
    early); the replicates are numbered start_rep, start_rep + 1, ... and each uses the stream of its own number, so
    run(ctx, rds, 3) then run(ctx, rds, 3, start_rep=3) equals run(ctx, rds, 6).
    """
    counts = [int(reps)] * len(rds) if np.isscalar(reps) else [int(x) for x in reps]
    if len(counts) != len(rds):
        raise ValueError(f"reps has {len(counts)} entries for {len(rds)} rows")
    points = [point_estimate(rd) for rd in rds]
    out = [{"a": np.full(n, np.nan), "beta": np.full(n, np.nan), "converged": np.zeros(n, bool),
            "pi": np.full((n, len(rd["classes"])), np.nan)} for n, rd in zip(counts, rds)]
    for i in range(max(counts, default=0)):
        wp, wu = draw_weights(ctx, start_rep + i, mode)
        for rd, point, n, o in zip(rds, points, counts, out):
            if i < n:
                o["a"][i], o["beta"][i], o["converged"][i], o["pi"][i] = _replicate(rd, point, wp, wu)
    return out


# ---------------------------------------------------------------- summary
def _limits(values):
    """(2.5%, 97.5%) percentiles of the finite values by linear interpolation; (NaN, NaN) when there are none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2], method="linear")
    return float(lo), float(hi)


def summarise(rd, point, boot):
    """The estimate columns of one row: point values, percentile limits, bootstrap moments and the naive and adjusted LR.

    point is point_estimate(rd), boot the dict of run for this row. Keys: a, a_lo, a_hi, beta, beta_lo, beta_hi, pi0, pi0_lo,
    pi0_hi, a_at_bound, converged, n_boot, n_boot_failed, n_boot_unconverged (replicates with a finite beta whose fit did not
    pass the projected-gradient test; they stay in the percentile limits and the bootstrap sd), beta_mean_boot, beta_sd_boot
    (ddof 1), point_outside_iqr (the point beta lies outside the 25% to 75% range of the replicates), lr_naive, p_naive
    (labelled naive: events as independent), deff_beta = var_boot(beta) / profile variance, lr_adj = lr_naive / deff_beta and
    p_adj = chi-square(1) tail of lr_adj.
    """
    nan = float("nan")
    fit = point["fit"]
    beta_rep = np.asarray(boot["beta"], np.float64)
    finite = beta_rep[np.isfinite(beta_rep)]
    n_unconverged = int((~np.asarray(boot["converged"], bool)[np.isfinite(beta_rep)]).sum())
    a_lo, a_hi = _limits(boot["a"])
    beta_lo, beta_hi = _limits(beta_rep)
    pi0_lo, pi0_hi = _limits(boot["pi"][:, 0]) if rd["k_min"] == 0 and boot["pi"].shape[1] else (nan, nan)
    sd = float(np.std(finite, ddof=1)) if len(finite) >= 2 else nan
    outside = False
    if fit is not None and len(finite) >= 2:
        q25, q75 = np.percentile(finite, [25, 75], method="linear")
        outside = bool(fit["beta"] < q25 or fit["beta"] > q75)
    deff = sd ** 2 / point["var_beta"] if np.isfinite(sd) and np.isfinite(point["var_beta"]) and point["var_beta"] > 0 else nan
    lr_adj = point["lr"] / deff if np.isfinite(deff) and deff > 0 else nan
    return {"a": fit["a"] if fit else nan, "a_lo": a_lo, "a_hi": a_hi, "beta": fit["beta"] if fit else nan,
            "beta_lo": beta_lo, "beta_hi": beta_hi, "pi0": point["pi0"], "pi0_lo": pi0_lo, "pi0_hi": pi0_hi,
            "a_at_bound": bool(fit["a_at_bound"]) if fit else False, "converged": bool(fit["converged"]) if fit else False,
            "n_boot": int(len(beta_rep)), "n_boot_failed": int((~np.isfinite(beta_rep)).sum()),
            "n_boot_unconverged": n_unconverged,
            "beta_mean_boot": float(finite.mean()) if len(finite) else nan, "beta_sd_boot": sd, "point_outside_iqr": outside,
            "lr_naive": point["lr"], "p_naive": point["p_value"], "deff_beta": deff, "lr_adj": lr_adj,
            "p_adj": float(stats.chi2.sf(lr_adj, 1)) if np.isfinite(lr_adj) else nan}


# ---------------------------------------------------------------- Pi(k), kappa(k) and diagnostics
def class_summary(rd, boot):
    """Per degree class with exposure: the class table plus Pi(k)/Pi(1), kappa(k) and their percentile limits.

    Columns: class, k_lo, k_hi, k_rep, events, exposure_days, n_parents, thin, in_fit (the class lies inside the fitted degrees
    k_min to k_trunc), pi, pi_lo, pi_hi, kappa, kappa_lo, kappa_hi, kappa_from_k. kappa(k) is the cumulative sum of Pi times class
    width over the classes in order (the kernel mass of all degrees up to the end of the class, in units of Pi(1)); it is NaN
    from the first class whose Pi is NaN. A class that lies wholly below k_min (the rows with k_min = 1 have no exposure at
    k = 0) carries no mass, so kappa then counts the mass from k_min up: kappa_from_k is that k_min (0 or 1), so a reader who
    compares kappa across groups sees that the whole-network rows start at Pi(1) and the others at Pi(0) (IN-05). The limits
    come from the replicate Pi and replicate kappa.
    """
    table, classes = rd["table"], rd["classes"]
    width = (classes["k_hi"] - classes["k_lo"] + 1).to_numpy(np.float64)
    pi = point_estimate(rd)["pi"]
    below = (classes["k_hi"] < rd["k_min"]).to_numpy(bool)  # a NaN Pi there would poison the whole cumulative sum (WR-03)
    mass = np.where(below, 0.0, pi * width)
    kappa = np.cumsum(mass)
    pi_rep = np.asarray(boot["pi"], np.float64)
    mass_rep = np.where(below, 0.0, pi_rep * width)
    kappa_rep = np.cumsum(mass_rep, axis=1) if pi_rep.shape[1] else pi_rep
    index = table["class"].to_numpy(np.int64)
    pi_limits = np.array([_limits(pi_rep[:, c]) for c in index]).reshape(len(index), 2)
    kappa_limits = np.array([_limits(kappa_rep[:, c]) for c in index]).reshape(len(index), 2)
    k_trunc = rd["k_trunc"] if rd["k_trunc"] is not None else -1
    return pd.DataFrame({
        "class": index, "k_lo": table["k_lo"].to_numpy(np.int64), "k_hi": table["k_hi"].to_numpy(np.int64),
        "k_rep": table["k_rep"].to_numpy(np.float64), "events": table["events"].to_numpy(np.int64),
        "exposure_days": table["exposure_s"].to_numpy(np.float64) / SECONDS_PER_DAY,
        "n_parents": table["n_parents"].to_numpy(np.int64), "thin": table["thin"].to_numpy(bool),
        "in_fit": ((table["k_lo"] >= rd["k_min"]) & (table["k_hi"] <= k_trunc)).to_numpy(bool),
        "pi": pi[index], "pi_lo": pi_limits[:, 0], "pi_hi": pi_limits[:, 1],
        "kappa": kappa[index], "kappa_lo": kappa_limits[:, 0], "kappa_hi": kappa_limits[:, 1],
        "kappa_from_k": np.full(len(index), int(rd["k_min"]), np.int64)})


def diag_summary(rd, boot_parent, boot_uploader, boot=None):
    """The one-way diagnostics of a row (D-05: one-way CIs go in a diagnostics table, never in the parameter file).

    Percentile limits of a and beta from the parent-only and the uploader-only replicates (keys a_lo_parent, a_hi_parent,
    beta_lo_parent, ... _uploader), and, when the two-way replicates boot are given, their beta mean, sd (ddof 1) and skew
    (beta_mean_two_way, beta_sd_two_way, beta_skew_two_way); NaN where there are too few finite replicates.
    """
    out = {}
    for side, one_way in (("parent", boot_parent), ("uploader", boot_uploader)):
        for name in ("a", "beta"):
            out[f"{name}_lo_{side}"], out[f"{name}_hi_{side}"] = _limits(one_way[name])
    beta = np.asarray(boot["beta"], np.float64) if boot is not None else np.zeros(0)
    beta = beta[np.isfinite(beta)]
    out["beta_mean_two_way"] = float(beta.mean()) if len(beta) else float("nan")
    out["beta_sd_two_way"] = float(beta.std(ddof=1)) if len(beta) >= 2 else float("nan")
    out["beta_skew_two_way"] = float(stats.skew(beta, bias=False)) if len(beta) >= 3 else float("nan")
    return out


# ---------------------------------------------------------------- group tests (D-06, D-10, D-12)
COND_MAX = 1e12  # a covariance block with a larger condition number counts as singular in rao_scott


def _invertible(m):
    """True when m is finite and well conditioned (condition number below COND_MAX)."""
    m = np.asarray(m, np.float64)
    if not np.isfinite(m).all():
        return False
    with np.errstate(all="ignore"):
        cond = np.linalg.cond(m)
    return bool(np.isfinite(cond) and cond < COND_MAX)


def rao_scott(lr, theta, C, v_naive, v_boot):
    """The design-effect-adjusted LR of a group contrast and the bootstrap Wald cross-check: {"df", "delta",
    "delta_spread", "lr_adj", "p_adj", "wald_boot", "p_wald"}.

    theta is the parameter vector the contrast matrix C (df x len(theta)) acts on, v_naive and v_boot its naive and bootstrap
    covariance. delta is the mean eigenvalue of (C V_naive C')^-1 (C V_boot C'), the first-order Rao-Scott design effect
    (assumption A2: Rao and Scott 1981 adjust a Pearson or likelihood-ratio statistic by the mean generalised design effect);
    lr_adj = lr / delta is compared with chi-square(df). With one degree of freedom delta = var_boot / var_naive, the design effect of
    the beta = 1 test (D-06). delta_spread is the largest over the smallest of those eigenvalues (1 with one degree of freedom):
    the first-order adjustment is reliable only near 1, so a large spread marks a rough adjusted p (WR-06); it is inf when an
    eigenvalue is not positive or the eigenvalues are complex (IN-02), and NaN only when delta itself is missing. wald_boot =
    (C theta)' (C V_boot C')^-1 (C theta) uses the bootstrap covariance alone and is what "agrees
    with the bootstrap CI" means for more than one degree of freedom. A matrix that is singular or not finite gives NaN for what
    needs it (a singular v_boot: everything; a bad v_naive: delta, lr_adj and p_adj), never an exception.
    """
    C = np.atleast_2d(np.asarray(C, np.float64))
    theta = np.asarray(theta, np.float64).ravel()
    df = int(C.shape[0])
    naive = C @ np.asarray(v_naive, np.float64) @ C.T
    boot = C @ np.asarray(v_boot, np.float64) @ C.T
    nan = float("nan")
    out = {"df": df, "delta": nan, "delta_spread": nan, "lr_adj": nan, "p_adj": nan, "wald_boot": nan, "p_wald": nan}
    if not _invertible(boot):
        return out
    shift = C @ theta
    wald = float(shift @ np.linalg.solve(boot, shift))
    out["wald_boot"], out["p_wald"] = wald, float(stats.chi2.sf(wald, df))
    if _invertible(naive):
        design = np.linalg.solve(naive, boot)
        delta = float(np.trace(design) / df)
        if np.isfinite(delta) and delta > 0:
            eigenvalues = np.linalg.eigvals(design)
            real = eigenvalues.real
            # a complex pair or a non-positive eigenvalue means the design-effect matrix is not positive definite (an indefinite
            # naive information): delta_spread is inf, so the row stands out instead of passing as NaN (IN-02)
            complex_part = bool(np.abs(eigenvalues.imag).max() > 1e-8 * np.abs(real).max())
            out["delta_spread"] = float("inf") if (complex_part or real.min() <= 0) else float(real.max() / real.min())
        if np.isfinite(delta) and delta > 0 and np.isfinite(lr):
            out["delta"], out["lr_adj"] = delta, float(lr) / delta
            out["p_adj"] = float(stats.chi2.sf(out["lr_adj"], df))
    return out


def _check_joint_rows(rds):
    """ValueError for fewer than two rows or a row that cannot be fitted (its fit_note says why)."""
    if len(rds) < 2:
        raise ValueError("a group test needs at least two rows")
    for g, rd in enumerate(rds):
        if rd["fit_note"]:
            raise ValueError(f"row {g} cannot be fitted: {rd['fit_note']}")


def _reweighted(rd, wp, wu):
    """The prepared fit table of a row on one replicate's weights (hits wp[parent] x wu[uploader], exposure wp)."""
    hits = np.bincount(rd["hit_cell"], weights=wp[rd["hit_parent"]] * wu[rd["hit_uploader"]], minlength=len(rd["cells"]))
    expo = rd["xt"] @ wp
    return kernel.reweight(rd["p_fit"], hits[rd["kept_idx"]], expo[rd["kept_idx"]])


def _usable(p):
    """A reweighted table can be fitted: it has hits in at least two degree classes."""
    return bool(p["n_hits"] > 0 and int((p["h_mc"].reshape(p["n_months"], p["n_classes"]).sum(axis=0) > 0).sum()) >= 2)


def run_joint(ctx, rds, reps, start_rep=0):
    """Replicate every row of rds on the weights of one shared draw per replicate, for the group tests (research Pitfall 3).

    Per replicate r (stream draw_weights(ctx, r), shared by all rows, so groups that share parents or uploaders keep their
    covariance): each row is refitted alone (kernel.fit_prepared, warm-started at its point fit) and all rows together with one
    beta (kernel.fit_joint share 'beta', warm-started at the point joint fit). Returns {"beta_free" (reps x G), "log_a_free"
    (reps x G), "beta_shared" (reps), "log_a_shared" (reps x G), "converged" (reps), "failed" (reps)}; a replicate in which some
    row has no hits or fewer than two classes with hits is a NaN row with failed True, and so is one whose fit raises ValueError.
    Replicates are numbered start_rep, start_rep + 1, ... and each uses its own stream, as in run. Every row must be fitted
    (rd["fit_note"] empty); ValueError otherwise.
    """
    _check_joint_rows(rds)
    n_groups, reps = len(rds), int(reps)
    points = [point_estimate(rd) for rd in rds]
    point_joint = kernel.fit_joint([rd["p_fit"] for rd in rds], "beta")
    out = {"beta_free": np.full((reps, n_groups), np.nan), "log_a_free": np.full((reps, n_groups), np.nan),
           "beta_shared": np.full(reps, np.nan), "log_a_shared": np.full((reps, n_groups), np.nan),
           "converged": np.zeros(reps, bool), "failed": np.ones(reps, bool)}
    for i in range(reps):
        wp, wu = draw_weights(ctx, start_rep + i)
        ps = [_reweighted(rd, wp, wu) for rd in rds]
        if not all(_usable(p) for p in ps):
            continue
        try:
            free = [kernel.fit_prepared(p, start=(float(np.log(pt["fit"]["a"])), pt["fit"]["beta"])) for p, pt in zip(ps, points)]
            shared = kernel.fit_joint(ps, "beta", start=point_joint)
        except ValueError:
            continue
        out["beta_free"][i] = [f["beta"] for f in free]
        out["log_a_free"][i] = np.log([f["a"] for f in free])
        out["beta_shared"][i], out["log_a_shared"][i] = shared["beta"][0], np.log(shared["a"])
        out["converged"][i] = bool(shared["converged"] and all(f["converged"] for f in free))
        out["failed"][i] = False
    return out


def _covariance(values):
    """Sample covariance (ddof 1) of the rows of values (replicates x parameters); all NaN with fewer than two rows."""
    values = np.asarray(values, np.float64)
    if len(values) < 2:
        return np.full((values.shape[1], values.shape[1]), np.nan)
    return np.atleast_2d(np.cov(values, rowvar=False, ddof=1))


def joint_test(ctx, rds, reps, labels=None, start_rep=0):
    """The group-difference tests of G rows of one net: equal beta, then equal a given a shared beta (D-10, D-12).

    Naive LRs come from kernel.joint_lr (G - 1 degrees of freedom), the contrast C = [I(G-1) | -1] compares every group with the
    last. Beta test: theta = the per-group beta of the free fits, V_naive the diagonal of the per-group profile variances
    (kernel.profile_var_beta; the groups' naive likelihoods are separate), V_boot the covariance of the free-fit replicates.
    a test: theta = the per-group log a of the beta-shared fit, V_naive the inverse observed information of that model
    (kernel.joint_info, the log a block), V_boot the covariance of the beta-shared replicates. Replicates come from run_joint, so
    every group sees the same weights. Returns g, labels (as given, else "0", "1", ...), then for beta and for a: lr_beta,
    df_beta, p_beta_naive, delta_beta, delta_spread_beta, lr_adj_beta, p_adj_beta, wald_boot_beta, p_wald_beta and lr_a, df_a,
    p_a_naive, delta_a, delta_spread_a, lr_adj_a, p_adj_a, wald_boot_a, p_wald_a (rao_scott); note_a, n_boot, n_boot_failed,
    n_boot_unconverged (usable replicates in
    which the shared fit or a free fit did not pass the projected-gradient test). point_converged_beta is True when the two point
    fits of the beta test (none and beta of kernel.joint_lr) converged and point_converged_a when the two of the a test (beta and
    both) did (WR-04, IN-03): a caller must not read a verdict from a test whose point fits did not, and a failed shared-a fit
    voids only the a test; point_converged is True when all three converged. note_beta is the note of the beta LR ("" or kernel.joint_lr's note on a negative LR, in which case lr_beta and its p
    are NaN) and note_a joins "a on bound" and the note of the a LR. When a group's a sits on A_MIN in the
    beta-shared fit the information has no log a for it: note_a is "a on bound", lr_a and the Wald check are reported, delta_a,
    lr_adj_a and p_adj_a are NaN. The adjusted LR decides a group difference, the naive LR is only reported (D-06, D-10, D-12).
    ValueError for fewer than two rows or an unfitted row.
    """
    _check_joint_rows(rds)
    n_groups = len(rds)
    ps = [rd["p_fit"] for rd in rds]
    labels = [str(i) for i in range(n_groups)] if labels is None else list(labels)
    if len(labels) != n_groups:
        raise ValueError(f"{len(labels)} labels for {n_groups} rows")
    lr = kernel.joint_lr(ps)
    none, shared = lr["fits"]["none"], lr["fits"]["beta"]
    contrast = np.hstack([np.eye(n_groups - 1), -np.ones((n_groups - 1, 1))])
    boot = run_joint(ctx, rds, reps, start_rep)
    ok = ~boot["failed"]

    var_beta = np.array([kernel.profile_var_beta(p, {"beta": float(b)}) for p, b in zip(ps, none["beta"])])
    v_naive_beta = np.diag(var_beta)
    beta_test = rao_scott(lr["lr_beta"], none["beta"], contrast, v_naive_beta, _covariance(boot["beta_free"][ok]))

    v_naive_a, note_a = np.full((n_groups, n_groups), np.nan), ""
    if shared["a_at_bound"].any():
        note_a = "a on bound"
    else:
        names, info = kernel.joint_info(ps, shared, "beta")
        index = [i for i, name in enumerate(names) if name.startswith("log_a")]
        if len(index) == n_groups and _invertible(info):
            v_naive_a = np.linalg.inv(info)[np.ix_(index, index)]
    a_test = rao_scott(lr["lr_a"], np.log(shared["a"]), contrast, v_naive_a, _covariance(boot["log_a_shared"][ok]))

    out = {"g": n_groups, "labels": labels}
    for name, test in (("beta", beta_test), ("a", a_test)):
        out.update({f"lr_{name}": lr[f"lr_{name}"], f"df_{name}": lr[f"df_{name}"], f"p_{name}_naive": lr[f"p_{name}_naive"],
                    f"delta_{name}": test["delta"], f"delta_spread_{name}": test["delta_spread"],
                    f"lr_adj_{name}": test["lr_adj"], f"p_adj_{name}": test["p_adj"],
                    f"wald_boot_{name}": test["wald_boot"], f"p_wald_{name}": test["p_wald"]})
    out.update({"note_beta": lr["note_beta"], "note_a": "; ".join(x for x in (note_a, lr["note_a"]) if x),
                "point_converged_beta": bool(lr["fits"]["none"]["converged"] and lr["fits"]["beta"]["converged"]),
                "point_converged_a": bool(lr["fits"]["beta"]["converged"] and lr["fits"]["both"]["converged"]),
                "point_converged": bool(all(f["converged"] for f in lr["fits"].values())), "n_boot": int(len(ok)), "n_boot_failed": int((~ok).sum()),
                "n_boot_unconverged": int((~boot["converged"][ok]).sum())})
    return out
