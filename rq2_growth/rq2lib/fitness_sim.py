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
same statistics on the deduplicated hits); from plan 06-07 gain_shuffle_p95 (the 95th percentile of the gain over N_SHUFFLES = 200
within-cohort shuffles of eta from the stream ("fitness_shuffle_p95", version, net_key), the shuffle control of fitness-rule-2; NaN
unless reading_signals is asked for it with n_shuffles, so the null stage keeps its cost and its bytes, and gain_shuffle keeps its
single-draw stream and value). A key whose chain could not run is NaN.
"""
import numpy as np
from scipy import stats

import load
from rq2lib import bootstrap, events, exposure, fekernel, fitness, groups, holdout, kernel
from rq2lib.fitness_rule import CUTOFF

SIGMA_CELLS = (1.0, 0.5, 0.25)  # planted lognormal sigmas: the asserted cells and the two power levels (D-09)
CELL_SPECS = {  # cell -> load.simulate arguments (a is added by simulate_cell); an eta of kind "gamma" is a per-node array from gamma_eta
    "M0": {"rule": "M0"},
    "M1": {"rule": "M1"},
    "fitness_only_lognormal": {"rule": None, "beta": 0.0, "eta": ("lognormal", 1.0)},
    "fitness_only_gamma2": {"rule": None, "beta": 0.0, "eta": ("gamma", 2.0)},
    "M2": {"rule": "M2", "eta": ("lognormal", 1.0)},
    "fitness_only_lognormal_s0.5": {"rule": None, "beta": 0.0, "eta": ("lognormal", 0.5)},
    "fitness_only_lognormal_s0.25": {"rule": None, "beta": 0.0, "eta": ("lognormal", 0.25)},
    "M2_s0.5": {"rule": "M2", "eta": ("lognormal", 0.5)},
    "M2_s0.25": {"rule": "M2", "eta": ("lognormal", 0.25)},
}
PLANTS = {"M0": "M0", "M1": "M1", "fitness_only_lognormal": "fitness_only", "fitness_only_gamma2": "fitness_only", "M2": "M2",
          "fitness_only_lognormal_s0.5": "fitness_only", "fitness_only_lognormal_s0.25": "fitness_only", "M2_s0.5": "M2",
          "M2_s0.25": "M2"}  # cell -> the family label of fitness_rule.LABELS that a correct reading gives it


# ---------------------------------------------------------------- planted cells
def gamma_eta(schedule, shape, labels):
    """Planted fitness of every node of the schedule (roots first, then slots): gamma with the given shape and mean 1.

    Drawn from load.rng_for(*labels, "gamma_eta"), so the same labels give the same array and the stream is separate from the
    simulator's own attachment and eta streams. Gamma fitness without attachment is the exact Polya-Lundberg process.
    """
    return load.rng_for(*labels, "gamma_eta").gamma(float(shape), 1.0 / float(shape), schedule.n_nodes)


def simulate_cell(schedule, cell, a, labels):
    """The net of one planted cell (a key of CELL_SPECS) on the schedule, with attachment offset a and the stream of labels."""
    if cell not in CELL_SPECS:
        raise ValueError(f"unknown cell {cell!r}; the cells are {list(CELL_SPECS)}")
    options = dict(CELL_SPECS[cell])
    rule = options.pop("rule")
    if "eta" in options and options["eta"][0] == "gamma":
        options["eta"] = gamma_eta(schedule, options["eta"][1], labels)
    return load.simulate(schedule, rule, a=a, seed=tuple(labels), **options)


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
    """(kernel fit dict or None, why, estimate, phi fit, row_data): the refit on every month, eta at it, the NB2 phi of the pool and the row."""
    rd = bootstrap.row_data(ctx, node_mask=node_mask, truncate=True, hit_mask=hit_mask, k_min=0)
    if rd["fit_note"]:
        return None, rd["fit_note"], None, None, rd
    fit = kernel.fit_prepared(rd["p_fit"])
    est = fitness.estimate_eta(ctx, fit["a"], fit["beta"], node_mask=node_mask, hit_mask=hit_mask, cohort_family=cohort_family)
    pool = est["in_pool"]
    return fit, "" if fit["converged"] else "kernel point fit not converged", est, fitness.fit_phi(est["n"][pool], est["mu"][pool]), rd


def _held_out(ctx, node_mask, hit_mask, cohort_family, pre, post, shuffle_rng, n_shuffles=0):
    """{pre_kernel_a, pre_kernel_beta, n_post_hits, gain, gain_shuffle, gain_shuffle_p95}: the hold-out of one reading.

    gain_shuffle only with a stream (one shuffle); gain_shuffle_p95 only with n_shuffles > 0 (95th percentile of the finite gains of
    n_shuffles shuffles from the stream ("fitness_shuffle_p95", version, net_key)).
    """
    nan = float("nan")
    out = {"pre_kernel_a": nan, "pre_kernel_beta": nan, "n_post_hits": 0, "gain": nan, "gain_shuffle": nan, "gain_shuffle_p95": nan}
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
    if n_shuffles > 0:
        gains = holdout.shuffle_gains(table, pe["eta"], pe["estimate"]["cohort"], ("fitness_shuffle_p95", ctx["version"], ctx["net_key"]),
                                      n_shuffles)
        gains = gains[np.isfinite(gains)]
        out["gain_shuffle_p95"] = float(np.percentile(gains, 95)) if len(gains) else nan
    return out


def _planted_correlation(prep, eta_hat, selected):
    """Spearman correlation of the estimated eta with the planted eta of the net over the selected nodes (NaN: no planted eta)."""
    nodes = prep["net"].nodes
    if "eta" not in nodes.columns:
        return float("nan")
    planted = nodes["eta"].to_numpy(np.float64)
    use = np.asarray(selected, bool) & np.isfinite(eta_hat) & np.isfinite(planted)
    if use.sum() < 3 or np.ptp(eta_hat[use]) == 0 or np.ptp(planted[use]) == 0:
        return float("nan")
    return float(stats.spearmanr(eta_hat[use], planted[use]).statistic)


def _within_node(ctx, node_mask):
    """{fe_a, fe_beta, fe_converged, fe_at_bound, fe_n_nodes, fe_fit_note}: the within-node FE statistic of the reading's parents."""
    fit = fekernel.fit_fe(fekernel.fe_data(ctx, node_mask))
    return {"fe_a": float(fit["a"]), "fe_beta": float(fit["beta"]), "fe_converged": bool(fit["converged"]),
            "fe_at_bound": bool(fit["beta_at_bound"]), "fe_n_nodes": int(fit["n_nodes"]), "fe_fit_note": fit["fit_note"]}


def reading_signals(prep, node_mask=None, cutoff=CUTOFF, dedupe=True, fe=False, kernel_ci_reps=0, n_shuffles=0):
    """The signals of one reading of a prepared simulated net (see the module docstring for the keys).

    node_mask (bool per node, default every node) selects the parents of the reading: a family reading refits the kernel and runs
    eta, phi and the hold-out on that mask alone, and its cohorts are then entry months of one family. cutoff is a month bound of
    the net's window ("2026-05-01T00:00:00Z", fitness_rule.CUTOFF by default) or None to skip the hold-out; dedupe False skips the
    deduplicated chain. fe True adds the within-node FE statistic (fe_* keys) and kernel_ci_reps > 0 the two-way bootstrap interval of
    the pooled kernel row with that many replicates (kernel_beta_lo, kernel_beta_hi, kernel_n_boot); spearman_planted is always read
    when the net has a planted eta. n_shuffles > 0 adds gain_shuffle_p95, the 95th percentile of the gain over that many within-cohort
    shuffles of eta (the shuffle control of fitness-rule-2 uses holdout.N_SHUFFLES = 200); 0 leaves it NaN and the other keys never change.
    """
    ctx = prep["ctx"]
    nan = float("nan")
    out = {"kernel_a": nan, "kernel_beta": nan, "kernel_fit_note": "", "phi": nan, "phi_converged": False, "sd_log_eta": nan,
           "n_pool": 0, "n_selected": 0, "node_share": nan, "n_hits": 0, "hit_share": nan, "n_multi_family": 0, "n_cohorts": 0,
           "n_merged_cohorts": 0, "ccdf": np.full(len(fitness.ETA_GRID), np.nan), "pre_kernel_a": nan, "pre_kernel_beta": nan,
           "n_post_hits": 0, "gain": nan, "gain_shuffle": nan, "gain_shuffle_p95": nan, "phi_dedupe": nan, "gain_dedupe": nan, "dedupe_kernel_beta": nan,
           "fe_a": nan, "fe_beta": nan, "fe_converged": False, "fe_at_bound": False, "fe_n_nodes": 0, "fe_fit_note": "",
           "kernel_beta_lo": nan, "kernel_beta_hi": nan, "kernel_n_boot": 0, "spearman_planted": nan}
    # a family reading is one family of cohorts; the pooled reading separates the families by their codes
    cohort_family = prep["cohort_family"] if node_mask is None else None
    fit, why, est, phi, rd = _whole_window(ctx, node_mask, None, cohort_family)
    if fit is None:
        out["kernel_fit_note"] = why
        return out
    pool = est["in_pool"]
    selected = fitness.select_nodes(est["n"]) & pool
    out.update(kernel_a=float(fit["a"]), kernel_beta=float(fit["beta"]), kernel_fit_note=why)
    out.update(fitness.coverage(est["n"], selected, pool))
    out.update(phi=phi["phi"], phi_converged=phi["converged"], sd_log_eta=fitness.sd_log_eta(est["eta"], selected),
               n_multi_family=prep["n_multi"], n_cohorts=len(est["cohorts"]),
               n_merged_cohorts=sum(1 for c in est["cohorts"] if c["merged"]), ccdf=fitness.ccdf(est["eta"][selected]),
               spearman_planted=_planted_correlation(prep, est["eta"], selected))
    if fe:
        out.update(_within_node(ctx, node_mask))
    if kernel_ci_reps > 0:
        boot = bootstrap.run(ctx, [rd], int(kernel_ci_reps))[0]
        summary = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
        out.update(kernel_beta_lo=summary["beta_lo"], kernel_beta_hi=summary["beta_hi"], kernel_n_boot=summary["n_boot"])
    masks = None if cutoff is None else holdout.cutoff_masks(ctx, cutoff)
    if masks is not None:
        rng = load.rng_for("fitness_shuffle", ctx["version"], ctx["net_key"])
        out.update(_held_out(ctx, node_mask, None, cohort_family, masks[0], masks[1], rng, n_shuffles))
    if dedupe:
        if "dedupe_mask" not in prep:
            prep["dedupe_mask"] = groups.dedupe_hit_mask(ctx, prep["net"])
        keep = prep["dedupe_mask"]
        fit_d, _, _, phi_d, _ = _whole_window(ctx, node_mask, keep, cohort_family)
        if fit_d is not None:
            out.update(phi_dedupe=phi_d["phi"], dedupe_kernel_beta=float(fit_d["beta"]))
            if masks is not None:
                out["gain_dedupe"] = _held_out(ctx, node_mask, keep, cohort_family, masks[0], masks[1], None)["gain"]
    return out


def net_signals(sim, version, net_key, *, end=None, cutoff=CUTOFF, dedupe=True):
    """The signals of the pooled reading of one simulated net: reading_signals(prepare(sim, version, net_key, end), cutoff=..., dedupe=...)."""
    return reading_signals(prepare(sim, version, net_key, end), cutoff=cutoff, dedupe=dedupe)
