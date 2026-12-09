"""The simulated-net chain of the fitness stages: kernel point refit, eta, phi and the temporal hold-out on one net grown by
load.simulate (D-05, D-06, D-19, D-20).

prepare runs the existing RQ2 chain on a simulated net up to the stored context (events.family_window, exposure.month_bounds,
events.replay, bootstrap.net_context) and the families of the net by ancestry (fitness.family_codes). reading_signals then reads
one reading of that net: all nodes (the pooled reading) or the parents in a node mask (a family reading). It refits the pooled
truncated kernel as the fit_prepared point fit kernel_fe.fe_row uses, passes the refitted (a, beta) to fitness.estimate_eta, fits phi
on the pool, and runs the hold-out of rq2lib.holdout (kernel and eta fitted before the cutoff, gain per hit on the months after it,
and its within-cohort shuffle control). With dedupe it repeats the whole chain on the hits that groups.dedupe_hit_mask keeps (one
hit per uploader, parent and UTC day: kernel refit, eta, phi and hold-out all on those hits, D-19). net_signals is prepare followed
by reading_signals for the pooled reading. The M1 null (rq2_growth/fitness_null.py) and the 2x2 recovery matrix call these, so the
two read the very same chain.

Simulated nets have their own dates, so the replay takes no date supplement. A simulated attachment is not restricted to a family
(a simulated node gets its families by ancestry), so family readings on a simulated net are labelled secondary wherever they are
used (D-20); the dedupe columns are secondary too and never enter the pre-registered rule (D-19). The window starts at the first
dated event and ends at events.WINDOW_END unless end says otherwise (a synthetic schedule that runs on a clock of its own passes its
own end, and its own cutoff, which must be a month bound of that window; cutoff None skips the hold-out).

Keys (existing keys never change meaning): kernel_a, kernel_beta, kernel_fit_note ("" when the pooled refit ran and converged, else
the reason; every other key is then NaN or 0), phi, phi_converged, sd_log_eta (over the nodes with at least fitness.MIN_HITS hits),
n_pool, n_selected, node_share, n_hits, hit_share (fitness.coverage), n_multi_family, n_cohorts, n_merged_cohorts, ccdf (the share of
the selected nodes' eta at or above each point of fitness.ETA_GRID); from plan 06-04: pre_kernel_a and pre_kernel_beta (the kernel
refitted on the months before the cutoff), n_post_hits (held-out hits kept, 0 when the pre-cutoff refit failed), gain and
gain_shuffle (D-05 gain per hit with eta and with eta shuffled within cohort), phi_dedupe, gain_dedupe and dedupe_kernel_beta (the
same statistics on the deduplicated hits). A key whose chain could not run is NaN.
"""
import numpy as np

import load
from rq2lib import bootstrap, events, exposure, fitness, groups, holdout, kernel
from rq2lib.fitness_rule import CUTOFF


def prepare(sim, version, net_key, end=None):
    """{ctx, net, cohort_family, n_multi} of one simulated net: the stored net context, the net, the family codes and their multi count.

    version and net_key label the stored context (they seed the bootstrap and shuffle streams); nothing is fitted here.
    """
    start, stop = events.family_window(sim) if end is None else events.family_window(sim, end)
    months, bounds = exposure.month_bounds(start, stop)
    rep = events.replay(sim, start, stop)
    ctx = bootstrap.net_context(sim, rep, bounds, months, version, net_key)
    codes, n_multi = fitness.family_codes(sim)
    return {"ctx": ctx, "net": sim, "cohort_family": codes, "n_multi": n_multi}


def _whole_window(ctx, node_mask, hit_mask, cohort_family):
    """(kernel fit dict or None, why, estimate, phi fit): the refit on every month, eta at it, and the NB2 phi of the pool."""
    rd = bootstrap.row_data(ctx, node_mask=node_mask, truncate=True, hit_mask=hit_mask, k_min=0)
    if rd["fit_note"]:
        return None, rd["fit_note"], None, None
    fit = kernel.fit_prepared(rd["p_fit"])
    est = fitness.estimate_eta(ctx, fit["a"], fit["beta"], node_mask=node_mask, hit_mask=hit_mask, cohort_family=cohort_family)
    pool = est["in_pool"]
    return fit, "" if fit["converged"] else "kernel point fit not converged", est, fitness.fit_phi(est["n"][pool], est["mu"][pool])


def _held_out(ctx, node_mask, hit_mask, cohort_family, pre, post, shuffle_rng):
    """{pre_kernel_a, pre_kernel_beta, n_post_hits, gain, gain_shuffle}: the hold-out of one reading (gain_shuffle only with a stream)."""
    nan = float("nan")
    out = {"pre_kernel_a": nan, "pre_kernel_beta": nan, "n_post_hits": 0, "gain": nan, "gain_shuffle": nan}
    pre_fit = holdout.pre_kernel(ctx, node_mask, pre, hit_mask)
    out.update(pre_kernel_a=pre_fit["a"], pre_kernel_beta=pre_fit["beta"])
    if not np.isfinite(pre_fit["a"]):
        return out
    pe = holdout.eta_pre(ctx, pre_fit["a"], pre_fit["beta"], pre, node_mask, hit_mask, cohort_family)
    table = holdout.holdout_table(ctx, pre_fit["a"], pre_fit["beta"], post, node_mask, hit_mask)
    out.update(n_post_hits=table["n_hits"], gain=holdout.gain(table, pe["eta"]))
    if shuffle_rng is not None:
        shuffled = holdout.shuffle_within(pe["eta"], pe["estimate"]["cohort"], shuffle_rng)
        out["gain_shuffle"] = holdout.gain(table, shuffled)
    return out


def reading_signals(prep, node_mask=None, cutoff=CUTOFF, dedupe=True):
    """The signals of one reading of a prepared simulated net (see the module docstring for the keys).

    node_mask (bool per node, default every node) selects the parents of the reading: a family reading refits the kernel and runs
    eta, phi and the hold-out on that mask alone, and its cohorts are then entry months of one family. cutoff is a month bound of
    the net's window ("2026-05-01T00:00:00Z", fitness_rule.CUTOFF by default) or None to skip the hold-out; dedupe False skips the
    deduplicated chain.
    """
    ctx = prep["ctx"]
    nan = float("nan")
    out = {"kernel_a": nan, "kernel_beta": nan, "kernel_fit_note": "", "phi": nan, "phi_converged": False, "sd_log_eta": nan,
           "n_pool": 0, "n_selected": 0, "node_share": nan, "n_hits": 0, "hit_share": nan, "n_multi_family": 0, "n_cohorts": 0,
           "n_merged_cohorts": 0, "ccdf": np.full(len(fitness.ETA_GRID), np.nan), "pre_kernel_a": nan, "pre_kernel_beta": nan,
           "n_post_hits": 0, "gain": nan, "gain_shuffle": nan, "phi_dedupe": nan, "gain_dedupe": nan, "dedupe_kernel_beta": nan}
    # a family reading is one family of cohorts; the pooled reading separates the families by their codes
    cohort_family = prep["cohort_family"] if node_mask is None else None
    fit, why, est, phi = _whole_window(ctx, node_mask, None, cohort_family)
    if fit is None:
        out["kernel_fit_note"] = why
        return out
    pool = est["in_pool"]
    selected = fitness.select_nodes(est["n"]) & pool
    out.update(kernel_a=float(fit["a"]), kernel_beta=float(fit["beta"]), kernel_fit_note=why)
    out.update(fitness.coverage(est["n"], selected, pool))
    out.update(phi=phi["phi"], phi_converged=phi["converged"], sd_log_eta=fitness.sd_log_eta(est["eta"], selected),
               n_multi_family=prep["n_multi"], n_cohorts=len(est["cohorts"]),
               n_merged_cohorts=sum(1 for c in est["cohorts"] if c["merged"]), ccdf=fitness.ccdf(est["eta"][selected]))
    masks = None if cutoff is None else holdout.cutoff_masks(ctx, cutoff)
    if masks is not None:
        rng = load.rng_for("fitness_shuffle", ctx["version"], ctx["net_key"])
        out.update(_held_out(ctx, node_mask, None, cohort_family, masks[0], masks[1], rng))
    if dedupe:
        if "dedupe_mask" not in prep:
            prep["dedupe_mask"] = groups.dedupe_hit_mask(ctx, prep["net"])
        keep = prep["dedupe_mask"]
        fit_d, _, _, phi_d = _whole_window(ctx, node_mask, keep, cohort_family)
        if fit_d is not None:
            out.update(phi_dedupe=phi_d["phi"], dedupe_kernel_beta=float(fit_d["beta"]))
            if masks is not None:
                out["gain_dedupe"] = _held_out(ctx, node_mask, keep, cohort_family, masks[0], masks[1], None)["gain"]
    return out


def net_signals(sim, version, net_key, *, end=None, cutoff=CUTOFF, dedupe=True):
    """The signals of the pooled reading of one simulated net: reading_signals(prepare(sim, version, net_key, end), cutoff=..., dedupe=...)."""
    return reading_signals(prepare(sim, version, net_key, end), cutoff=cutoff, dedupe=dedupe)
