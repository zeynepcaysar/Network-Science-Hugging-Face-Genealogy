"""The simulated-net chain of the fitness stages: kernel point refit, eta and phi on one net grown by load.simulate (D-06).

net_signals runs the existing RQ2 chain on a simulated net (events.family_window, exposure.month_bounds, events.replay,
bootstrap.net_context), refits the pooled truncated kernel as the fit_prepared point fit kernel_fe.fe_row uses, passes the refitted
(a, beta) to fitness.estimate_eta with the families of the simulated net (by ancestry, fitness.family_codes), fits phi on the pool and
returns the signals of the net as one flat dict. The M1 null (rq2_growth/fitness_null.py) and the 2x2 recovery matrix call it, so
the two read the very same chain.

Simulated nets have their own dates, so the replay takes no date supplement. A simulated attachment is not restricted to a family
(a simulated node gets its families by ancestry), so family cohorts on a simulated net are labelled secondary wherever they are
used. The window starts at the first dated event and ends at events.WINDOW_END unless end says otherwise (a synthetic schedule that
runs on a clock of its own passes its own end).

Keys (existing keys never change meaning; later plans add keyword options and keys): kernel_a, kernel_beta, kernel_fit_note ("" when
the pooled refit ran and converged, else the reason; the eta keys are then NaN or 0), phi, phi_converged, sd_log_eta (over the nodes
with at least fitness.MIN_HITS hits), n_pool, n_selected, node_share, n_hits, hit_share (fitness.coverage), n_multi_family,
n_cohorts, n_merged_cohorts, ccdf (the share of the selected nodes' eta at or above each point of fitness.ETA_GRID).
"""
import numpy as np

from rq2lib import bootstrap, events, exposure, fitness, kernel


def net_signals(sim, version, net_key, *, end=None):
    """The signals of one simulated net (see the module docstring); version and net_key label the stored context only."""
    start, stop = events.family_window(sim) if end is None else events.family_window(sim, end)
    months, bounds = exposure.month_bounds(start, stop)
    rep = events.replay(sim, start, stop)
    ctx = bootstrap.net_context(sim, rep, bounds, months, version, net_key)
    rd = bootstrap.row_data(ctx, truncate=True, k_min=0)
    nan = float("nan")
    out = {"kernel_a": nan, "kernel_beta": nan, "kernel_fit_note": rd["fit_note"], "phi": nan, "phi_converged": False, "sd_log_eta": nan,
           "n_pool": 0, "n_selected": 0, "node_share": nan, "n_hits": 0, "hit_share": nan, "n_multi_family": 0, "n_cohorts": 0,
           "n_merged_cohorts": 0, "ccdf": np.full(len(fitness.ETA_GRID), np.nan)}
    if rd["fit_note"]:
        return out
    fit = kernel.fit_prepared(rd["p_fit"])
    out.update(kernel_a=float(fit["a"]), kernel_beta=float(fit["beta"]),
               kernel_fit_note="" if fit["converged"] else "kernel point fit not converged")
    codes, n_multi = fitness.family_codes(sim)
    est = fitness.estimate_eta(ctx, fit["a"], fit["beta"], cohort_family=codes)
    pool = est["in_pool"]
    phi = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    selected = fitness.select_nodes(est["n"]) & pool
    out.update(fitness.coverage(est["n"], selected, pool))
    out.update(phi=phi["phi"], phi_converged=phi["converged"], sd_log_eta=fitness.sd_log_eta(est["eta"], selected),
               n_multi_family=n_multi, n_cohorts=len(est["cohorts"]), n_merged_cohorts=sum(1 for c in est["cohorts"] if c["merged"]),
               ccdf=fitness.ccdf(est["eta"][selected]))
    return out
