"""The temporal hold-out of the fitness test (FIT-02; D-05): fit before a cutoff, score on the months after it.

Fitness is claimed only if it predicts. The kernel (a, beta) and the node factors eta are fitted on the months before the cutoff
and scored on the months after it, against the same kernel with eta = 1. The cutoff is fitness_rule.CUTOFF (2026-05-01, one home
for the pre-registered value, a month bound of the window); the held-out months are the six months May to October 2026.

What is fitted before the cutoff (pre_kernel, eta_pre). (a, beta) is a point refit of the truncated kernel on the pre-cutoff months
only (bootstrap.row_data month_mask, kernel.fit_prepared), never the Phase 5 parameter file, so a held-out month informs neither
the kernel, the month factors, the cohort normaliser, phi nor eta. eta is the D-01 estimate on the pre-cutoff pieces and hits
(fitness.estimate_eta, month_mask), gamma-shrunk with the reading's own pre-cutoff NB2 phi (mean 1, s = 1 / phi). A node without
pre-cutoff exposure, which includes every node that enters after the cutoff, has no information and gets eta = 1; it stays in the
score (Pitfall 7): the held-out months are scored on the true degree path and on every held-out hit of a parent in the pool, so the
test is not restricted to survivors.

The score (gain). Per held-out hit, the Poisson log-likelihood gain of kernel x c_m x eta against kernel x c_m, with the month
factors c_m refitted on the held-out months for both models (a model that only has to be right about the shape of the rate within
a month, not about its level, which is what the null calibrates). With w_im = sum over the kept pieces of (k + a)^beta x seconds of
node i in month m, H_m the held-out hits of month m, S1_m = sum_i w_im and Se_m = sum_i eta_i w_im, the profiled month factor is
c_m = H_m / S_m for each model, and substituting it into the log-likelihood the terms in log w cancel in the difference:

    gain = [ sum over held-out hits of log eta(parent) - sum over held-out months of H_m log(Se_m / S1_m) ] / sum_m H_m

so the score is closed form and needs no optimiser; tests/test_fitness_holdout.py checks it against the two profiled
log-likelihoods computed piece by piece to 1e-10. eta = 1 everywhere gives exactly 0. Positive means that eta fitted before the
cutoff places held-out hits better than the kernel alone; it is a statement about prediction, not about why models gain children.

Controls (shuffle_within, shuffle_gains, bootstrap_gain). The shuffle control permutes eta within cohort (the pre-cutoff cohorts of eta_pre) and
scores it the same way: a gain that does not beat its shuffle is the cohort normaliser at work, not fitness. One shuffle is a single
draw (the gain_shuffle of the M1 null); fitness-rule-2 (U-4) reads the 95th percentile of N_SHUFFLES = 200 shuffles, which
shuffle_gains scores from one named stream. The confidence
interval is the 2.5 and 97.5 percentiles of the gain over replicates that reweight the held-out hits and exposure by one Poisson(1)
weight per parent (bootstrap.draw_weights with mode "parent", the same streams as the kernel bootstrap); it is conditional on the
pre-cutoff eta, which is held fixed in every replicate, and it does not reflect the uncertainty of the pre-cutoff fit.

    pre, post = holdout.cutoff_masks(ctx)
    kernel = holdout.pre_kernel(ctx, node_mask, pre)
    est = holdout.eta_pre(ctx, kernel["a"], kernel["beta"], pre, node_mask)
    table = holdout.holdout_table(ctx, kernel["a"], kernel["beta"], post, node_mask)
    score = holdout.gain(table, est["eta"])
"""
import numpy as np
import pandas as pd

import load
from rq2lib import bootstrap, fitness, kernel
from rq2lib.fitness_rule import CUTOFF

N_SHUFFLES = 200  # shuffles of the p95 control of fitness-rule-2 (U-4): the gain must beat the 95th percentile of this many shuffled gains


# ---------------------------------------------------------------- the cutoff
def cutoff_masks(ctx, cutoff=CUTOFF):
    """(pre, post): bool per month of ctx["months"], True for the months that end at or before the cutoff and start at or after it.

    cutoff is a text such as "2026-05-01T00:00:00Z" or epoch seconds, and must be one of ctx["bounds"]. ValueError when it is not,
    and when it leaves no month on either side (the window start or end).
    """
    bounds = np.asarray(ctx["bounds"], np.int64)
    if len(bounds) != len(ctx["months"]) + 1:
        raise ValueError("bounds must have one more entry than months")
    second = int(cutoff) if isinstance(cutoff, (int, np.integer)) else int(pd.Timestamp(cutoff).timestamp())
    if second not in bounds:
        raise ValueError(f"the cutoff {cutoff!r} is not a month bound of the window")
    pre, post = bounds[1:] <= second, bounds[:-1] >= second
    if not pre.any() or not post.any():
        raise ValueError(f"the cutoff {cutoff!r} leaves no month on one side of it")
    return pre, post


# ---------------------------------------------------------------- the pre-cutoff fit
def pre_kernel(ctx, node_mask, pre, hit_mask=None):
    """{a, beta, fit_note, n_hits}: the point refit of the truncated kernel on the pre-cutoff months of the parents in node_mask.

    The same row as the chain's whole-window refit (bootstrap.row_data with k_min 0 and the k_trunc rule, kernel.fit_prepared) with
    month_mask = pre, so hits and exposure of the held-out months are removed alike. hit_mask keeps the counted hits it marks (the
    D-19 dedupe). fit_note is "" when the row was fitted and converged, "kernel point fit not converged" when it was fitted but the
    projected-gradient test failed (a and beta are still returned), and else the reason row_data gives (a and beta are then NaN).
    """
    rd = bootstrap.row_data(ctx, node_mask=node_mask, truncate=True, hit_mask=hit_mask, month_mask=pre, k_min=0)
    if rd["fit_note"]:
        return {"a": float("nan"), "beta": float("nan"), "fit_note": rd["fit_note"], "n_hits": int(rd["n_hits"])}
    fit = kernel.fit_prepared(rd["p_fit"])
    return {"a": float(fit["a"]), "beta": float(fit["beta"]), "fit_note": "" if fit["converged"] else "kernel point fit not converged",
            "n_hits": int(rd["n_hits"])}


def eta_pre(ctx, a, beta, pre, node_mask=None, hit_mask=None, cohort_family=None):
    """{eta, phi, phi_fit, estimate}: eta of every node from the pre-cutoff months, gamma-shrunk with the reading's own phi.

    estimate is fitness.estimate_eta with month_mask = pre (its cohorts are the ones shuffle_within permutes); phi is the NB2
    overdispersion of its pool; eta = (n + s) / (mu + s) with s = 1 / phi, and exactly 1.0 for a node with no pre-cutoff exposure
    (it carries no information). A pool with no node of positive mean has no phi: eta is then NaN everywhere and so is the gain.
    """
    est = fitness.estimate_eta(ctx, a, beta, node_mask=node_mask, month_mask=pre, hit_mask=hit_mask, cohort_family=cohort_family)
    pool = est["in_pool"]
    fit = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    eta = fitness.shrink(est["n"], est["mu"], fit["phi"]) if np.isfinite(fit["phi"]) else np.full(int(ctx["n_nodes"]), np.nan)
    return {"eta": eta, "phi": fit["phi"], "phi_fit": fit, "estimate": est}


# ---------------------------------------------------------------- the held-out table and the score
def holdout_table(ctx, a, beta, post, node_mask=None, hit_mask=None):
    """The held-out pieces and hits as arrays: {pair_node, pair_month, w, hit_node, hit_month, n_hits, n_months}.

    w is the sum of (k + a)^beta x seconds per (node, held-out month) over the kept exposure pieces (the true degree path of the
    whole replay: nothing is dropped for the nodes that entered after the cutoff); hit_node and hit_month are the kept held-out
    hits of the parents in node_mask (and in hit_mask when given), one entry per hit. n_hits is their number.
    """
    pieces = ctx["pieces"]
    n_months = len(ctx["months"])
    post = np.asarray(post, bool)
    node, month = np.asarray(pieces["node"]), np.asarray(pieces["month"])
    hit_parent, hit_month = np.asarray(ctx["hit_parent"]), np.asarray(ctx["hit_month"])
    piece_keep, hit_keep = post[month], post[hit_month]
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        if len(node_mask) != int(ctx["n_nodes"]):
            raise ValueError(f"node_mask has {len(node_mask)} entries for {ctx['n_nodes']} nodes")
        piece_keep = piece_keep & node_mask[node]
        hit_keep = hit_keep & node_mask[hit_parent]
    if hit_mask is not None:
        hit_mask = np.asarray(hit_mask, bool)
        if len(hit_mask) != len(hit_parent):
            raise ValueError(f"hit_mask has {len(hit_mask)} entries for {len(hit_parent)} counted hits")
        hit_keep = hit_keep & hit_mask
    weight = (np.asarray(pieces["k"], np.float64)[piece_keep] + a) ** beta * np.asarray(pieces["seconds"], np.float64)[piece_keep]
    key = node[piece_keep].astype(np.int64) * n_months + month[piece_keep]
    pairs, inverse = np.unique(key, return_inverse=True)
    return {"pair_node": pairs // n_months, "pair_month": pairs % n_months,
            "w": np.bincount(inverse, weights=weight, minlength=len(pairs)),
            "hit_node": hit_parent[hit_keep].astype(np.int64), "hit_month": hit_month[hit_keep].astype(np.int64),
            "n_hits": int(hit_keep.sum()), "n_months": n_months}


def gain(table, eta, node_weight=None):
    """Held-out log-likelihood gain per hit of kernel x eta over the kernel alone, month factors profiled (closed form, see the docstring).

    eta is a value per node; node_weight (one weight per node, default ones) multiplies the exposure of a node and each of its hits,
    which is how a replicate of bootstrap_gain reweights the parents. NaN when there is no held-out hit (or its weight is 0) or an
    eta of a hit parent is NaN. Exactly 0.0 when eta is 1 for every node with exposure.
    """
    eta = np.asarray(eta, np.float64)
    n_months = int(table["n_months"])
    if node_weight is None:
        hit_weight, pair_weight = np.ones(len(table["hit_node"])), table["w"]
    else:
        node_weight = np.asarray(node_weight, np.float64)
        hit_weight, pair_weight = node_weight[table["hit_node"]], node_weight[table["pair_node"]] * table["w"]
    total = float(hit_weight.sum())
    if not total > 0:
        return float("nan")
    by_month = np.bincount(table["hit_month"], weights=hit_weight, minlength=n_months)
    without = np.bincount(table["pair_month"], weights=pair_weight, minlength=n_months)
    with_eta = np.bincount(table["pair_month"], weights=pair_weight * eta[table["pair_node"]], minlength=n_months)
    used = by_month > 0
    penalty = float(np.sum(by_month[used] * np.log(with_eta[used] / without[used])))
    return float((np.sum(hit_weight * np.log(eta[table["hit_node"]])) - penalty) / total)


# ---------------------------------------------------------------- controls
def shuffle_within(eta, cohort, rng):
    """eta permuted among the nodes of each cohort (cohort >= 0); nodes with cohort -1 keep their value. A new array, the input is unchanged."""
    eta, cohort = np.asarray(eta, np.float64), np.asarray(cohort)
    out = eta.copy()
    inside = np.flatnonzero(cohort >= 0)
    if not len(inside):
        return out
    by_cohort = inside[np.argsort(cohort[inside], kind="stable")]  # the members of each cohort in node order, cohorts in order
    shuffled = by_cohort[np.lexsort((rng.random(len(by_cohort)), cohort[by_cohort]))]  # the same cohort blocks, members in random order
    out[by_cohort] = eta[shuffled]
    return out


def shuffle_gains(table, eta, cohort, labels, n=N_SHUFFLES):
    """The gains of n within-cohort shuffles of eta (a float array of length n), all drawn from the one stream load.rng_for(*labels).

    Shuffle i is shuffle_within(eta, cohort, rng) for the stream's i-th draw, scored by gain on the held-out table, so the same labels
    give the same gains and a longer run extends a shorter one. The rule reads np.percentile(gains, 95) of the finite values.
    """
    rng = load.rng_for(*labels)
    out = np.empty(int(n))
    for i in range(int(n)):
        out[i] = gain(table, shuffle_within(eta, cohort, rng))
    return out


def bootstrap_gain(table, eta, ctx, reps, start_rep=0, node_weight=None):
    """The gain of each of reps replicates that weight every parent by its Poisson(1) draw (bootstrap.draw_weights, mode "parent").

    Replicate r uses the stream of bootstrap.draw_weights(ctx, r), numbered start_rep, start_rep + 1, ..., so the same call gives
    the same numbers. eta is held fixed (the interval is conditional on the pre-cutoff estimate). Returns a float array of length reps.
    node_weight (one weight per node, default None) restricts the score to a set of parents, as a matched base unit: the replicate
    weight of a node is its Poisson draw times node_weight; None leaves the replicate weights exactly as drawn.
    """
    out = np.full(int(reps), np.nan)
    if node_weight is not None:
        node_weight = np.asarray(node_weight, np.float64)
    for i in range(int(reps)):
        weights, _ = bootstrap.draw_weights(ctx, start_rep + i, mode="parent")
        out[i] = gain(table, eta, node_weight=weights if node_weight is None else weights * node_weight)
    return out


def interval(values):
    """(2.5%, 97.5%) percentiles of the finite values by linear interpolation; (NaN, NaN) when there are none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5], method="linear")
    return float(lo), float(hi)
