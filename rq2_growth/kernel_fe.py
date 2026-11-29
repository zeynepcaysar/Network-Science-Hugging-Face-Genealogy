"""RQ2 within-node stage: the fixed-effect kernel by conditional likelihood on the real network, and what the same estimator returns on
simulated networks of known beta (KERN-07; D-14, D-07; SC4 / D-15). Research flag 1: the estimator is biased, so its value is a
statistic to be read against simulation, not an estimate of beta.

Run:   python rq2_growth/kernel_fe.py [--versions full no_swarm quant_collapsed] [--groups families pooled bases] [--n-seeds 20]
                                      [--max-workers 1] [--provisional] [--official CSV]
       (after: python rq2_growth/freeze_official.py --check). A --groups or --versions subset or fewer than 20 simulated seeds per
       rule need --provisional: the run then marks every row provisional and exits 2 without it.
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default) for the
       real rows, and the frozen official list (md5-checked by rq2lib.official.read_official before anything is computed, and against
       the loaded data, WR-03). Window of the real rows: from the full pooled net, as the headline stage (kernel_families).
Steps: Real rows, per version on the pooled four-family net (the same net, window, dates and node masks as kernel_families, so the
       counts match the params files): pooled, the four families and the four matched bases (their base_25m window, D-09), all
       parents and community. Per row rq2lib.fekernel fits the within-node kernel on the nodes with at least FE_MIN_HITS = 10 counted
       hits in the row's months (D-14), with a profiled jointly with beta and a free factor per month; next to it, the pooled truncated
       point beta of the same row (bootstrap.row_data and kernel.fit_prepared on the degrees up to k_trunc, no bootstrap).
       Simulated rows, per version: schedule = load.arrivals_like of the pooled four-family net; per rule and seed the net
       load.simulate grows on that schedule (M1: weight k + a with a = 1; M2: weight eta (k + a) with a = 1 and lognormal eta, sigma
       = 1; the beta of both is 1), the window runs from its first event to events.WINDOW_END, and the same chain and estimator run
       on it (events.replay, bootstrap.net_context, fit_fe), pooled, all parents and community (the frozen official list marks the
       real root ids that a simulated net keeps). N_SIM_SEEDS = 20 seeds per rule and version, the stream of seed s is the label
       ('kernel_fe', version, rule, s), so a run gives the same numbers whatever --max-workers is. The real pooled rows get q_in_m1
       and q_in_m2: the share of the simulated FE betas of the same version and series at or below the real FE beta. The matched
       bases have no simulated distribution: a simulated node carries no base-model ancestry, so a base subtree is not identifiable
       on a simulated net; the base rows are read against the pooled distribution as a statistic only.
Edge-use share (SC4, D-15): kernel_fe.csv carries n_edges_pool (edges whose parent is in the row's group and series, any date or use
       code: the denominator of params_{version}.csv), edge_use_share = n_hits / n_edges_pool (n_hits: the counted hits of the FE-selected
       nodes in the row's months, the hits the conditional likelihood uses) and pooled_edge_use_share (the share of the truncated
       pooled fit in the same row: equal to the edge_use_share of the same group, series and window in params_{version}.csv).
       kernel_fe_sim.csv carries n_edges_pool and edge_use_share computed the same way on each simulated net. On simulated rows the
       share describes the simulated network, not the frozen data; it is reported only to compare the FE subset of real and simulated
       nets (a research warning sign is node counts that differ tenfold between M1 and M2), so it is not an SC4 figure of the real data.
Output (results/rq2/, HFG_RESULTS replaces results/): kernel_fe.csv, kernel_fe_sim.csv, numbers_kernel_fe.csv, kernel_fe_beta.png
       (one panel per version: the simulated FE betas of M1 and M2 as strips, the real FE beta as a line, the pooled betas as
       markers) and kernel_fe.md (generated; a complete run only: all groups and all three versions). Written only through
       load.save_table and load.save_fig; floats carry 8 significant digits and no file holds a date or time of the run, so a rerun
       gives the same bytes, whatever --max-workers is. A row that cannot be fitted keeps empty estimates and the reason in fit_note
       (never dropped). The findings wording for KERN-07 is decided in plan 05-12, not here.
Coverage: pooled, the four families and the four matched bases x all parents and community x three versions; the simulated
       distributions for the pooled rows.
Runtime and memory: one task per (version, real rows) and one per (version, rule, chunk of SEEDS_PER_TASK seeds), each in its own worker
       process (max_tasks_per_child=1). A simulation costs about 5 s and its chain and fits about 10 s, a real task a few minutes; with
       --max-workers 8 the full run takes minutes.
"""
import argparse
import gc
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
import kernel_families as families  # noqa: E402  (shared formats, checks and lookups of the headline stage; no code is copied)
from rq2lib import bootstrap, events, exposure, fekernel, groups, kernel, note, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_fe"
RQ = "rq2"
SIM_LABEL = "kernel_fe"  # first label of every simulation stream, see load.rng_for
N_SIM_SEEDS = 20
SEEDS_PER_TASK = 5       # seeds of one (version, rule) that one worker process runs one after the other
SIM_A = 1.0              # the planted a of both rules (the beta of M1 and M2 is 1)
SIM_RULES = (("M1", {}), ("M2", {"eta": ("lognormal", 1.0)}))  # rule, extra arguments of load.simulate
RULE_TEXT = {"M1": "beta = 1 and no fitness", "M2": "beta = 1 and lognormal fitness (sigma = 1)"}
GROUP_CHOICES = ("families", "pooled", "bases")
SERIES_RUN = ("all", "community")
OUTPUTS = ("kernel_fe.csv", "kernel_fe_sim.csv", "kernel_fe_beta.png", "numbers_kernel_fe.csv", "kernel_fe.md")
FE_COLUMNS = ("version", "group", "series", "window", "fe_a", "fe_beta", "fe_loglik", "a_at_bound", "beta_at_bound", "a_weak",
              "converged", "n_nodes", "n_hits", "n_edges_pool", "edge_use_share", "pooled_beta", "pooled_edge_use_share", "k_trunc",
              "q_in_m1", "q_in_m2", "fit_note", "pooled_fit_note", "official_md5", "provisional")
SIM_COLUMNS = ("version", "rule", "seed", "series", "fe_a", "fe_beta", "a_at_bound", "beta_at_bound", "a_weak", "converged", "n_nodes",
               "n_hits", "n_edges_pool", "edge_use_share", "pooled_beta", "fit_note")
TEXT = ("version", "group", "series", "window", "rule", "fit_note", "pooled_fit_note", "official_md5")
BOOLS = ("a_at_bound", "beta_at_bound", "a_weak", "converged", "provisional")
INTS = ("n_nodes", "n_hits", "n_edges_pool", "k_trunc", "seed")
FLAGS = ("a_at_bound", "beta_at_bound", "a_weak", "converged")
NET_KEY = families.NET_KEY_POOLED  # stream label of the pooled four-family net (the real rows draw no random numbers)
STATS = (("mean", None), ("sd", None), ("p2_5", 2.5), ("p50", 50.0), ("p97_5", 97.5))
SIM_TASK_ROWS = ("fe_beta", "pooled_beta")  # the columns whose distribution over the seeds is quoted


# ---------------------------------------------------------------- one row
def fe_row(ctx, node_mask, month_mask):
    """The within-node fit and the pooled truncated point fit of one row on a net context, as a dict of the FE and pooled columns.

    fe_data and row_data must agree on n_edges_pool (the same node mask): a difference means the denominator of the edge-use share
    is not the params one, and raises. pooled_beta is NaN when the truncated row cannot be fitted (pooled_fit_note says why).
    """
    nan = float("nan")
    fd = fekernel.fe_data(ctx, node_mask=node_mask, month_mask=month_mask)
    fit = fekernel.fit_fe(fd)
    rd = bootstrap.row_data(ctx, node_mask=node_mask, month_mask=month_mask, truncate=True, k_min=0)
    if rd["n_edges_pool"] != fd["n_edges_pool"]:
        raise ValueError(f"edge pool of the FE row ({fd['n_edges_pool']}) differs from the truncated row's ({rd['n_edges_pool']})")
    pooled = kernel.fit_prepared(rd["p_fit"]) if not rd["fit_note"] else None
    pool = fd["n_edges_pool"]
    return {"fe_a": fit["a"], "fe_beta": fit["beta"], "fe_loglik": fit["loglik"], "a_at_bound": fit["a_at_bound"],
            "beta_at_bound": fit["beta_at_bound"], "a_weak": fit["a_weak"], "converged": fit["converged"],
            "n_nodes": fit["n_nodes"], "n_hits": fit["n_hits"], "n_edges_pool": pool,
            "edge_use_share": fit["n_hits"] / pool if pool else nan, "pooled_beta": pooled["beta"] if pooled else nan,
            "pooled_edge_use_share": rd["n_hits"] / pool if pool else nan, "k_trunc": families.or_nan(rd["k_trunc"]),
            "fit_note": fit["fit_note"], "pooled_fit_note": rd["fit_note"]}


# ---------------------------------------------------------------- tasks (one worker process each)
def real_task(spec):
    """The real rows of one version on the pooled four-family net: pooled, the families and the bases, all parents and community."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {families.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%})", flush=True)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY)
    flags = groups.official_flags(net, spec["official"])
    wanted = spec["groups"]
    units = []  # group, base mask, window, month mask
    if "families" in wanted:
        units += [(family, groups.family_mask(net, family), "family", None) for family in params.FAMILIES]
    units.append(("pooled", None, "family", None))
    if "bases" in wanted:
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], "base_25m", groups.month_mask(months, bounds, *span)))
    rows = []
    for group, base_mask, window, month_mask in units:
        for series in SERIES_RUN:
            node_mask = families.all_true_to_none(groups.series_mask(flags, series, base_mask))
            row = {"version": version, "group": group, "series": series, "window": window, **fe_row(ctx, node_mask, month_mask)}
            rows.append(row)
            print(f"note: {version} {group} {series} {window}: FE beta = {row['fe_beta']:.4g}, a = {row['fe_a']:.3g}, {row['n_nodes']:,} nodes, "
                  f"{row['n_hits']:,} hits, pooled beta = {row['pooled_beta']:.4g}"
                  f"{', ' + row['fit_note'] if row['fit_note'] else ''}", flush=True)
        gc.collect()
    numbers = [(version, "pooled", "", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]), ("share_used", counts["share_used"]))]
    return {"rows": rows, "sim_rows": [], "numbers": numbers}


def sim_task(spec):
    """The simulated rows of one version, one rule and some seeds: the same chain and estimator on nets grown with a known beta."""
    version, rule, seeds = spec["version"], spec["rule"], spec["seeds"]
    options = dict(SIM_RULES)[rule]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    rows = []
    for seed in seeds:
        sim = load.simulate(schedule, rule, a=SIM_A, seed=(SIM_LABEL, version, rule, seed), **options)
        start, end = events.family_window(sim)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(sim, start, end)
        ctx = bootstrap.net_context(sim, rep, bounds, months, version, f"{SIM_LABEL}:{rule}:{seed}")
        flags = groups.official_flags(sim, spec["official"])
        for series in SERIES_RUN:
            node_mask = families.all_true_to_none(groups.series_mask(flags, series))
            done = fe_row(ctx, node_mask, None)
            row = {"version": version, "rule": rule, "seed": seed, "series": series, **{c: done[c] for c in SIM_COLUMNS[4:]}}
            rows.append(row)
            print(f"note: {version} {rule} seed {seed} {series}: FE beta = {row['fe_beta']:.4g}, a = {row['fe_a']:.3g}, {row['n_nodes']:,} nodes, "
                  f"pooled beta = {row['pooled_beta']:.4g}", flush=True)
        del sim, ctx, rep
        gc.collect()
    return {"rows": [], "sim_rows": rows, "numbers": []}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = real_task(spec) if spec["kind"] == "real" else sim_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = families.peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def describe(values):
    """{n, mean, sd (ddof 1), p2_5, p50, p97_5} of the finite values; NaN where there are too few."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    nan = float("nan")
    out = {"n": int(len(values)), "mean": float(values.mean()) if len(values) else nan,
           "sd": float(values.std(ddof=1)) if len(values) >= 2 else nan}
    lo, mid, hi = np.percentile(values, [2.5, 50.0, 97.5], method="linear") if len(values) else (nan, nan, nan)
    out.update({"p2_5": float(lo), "p50": float(mid), "p97_5": float(hi)})
    return out


def quantile_in(sim_betas, real_beta):
    """The share of the finite simulated betas at or below the real beta; NaN without a real beta or without a finite simulated one."""
    values = np.asarray(sim_betas, np.float64)
    values = values[np.isfinite(values)]
    if not np.isfinite(real_beta) or len(values) == 0:
        return float("nan")
    return float(np.mean(values <= real_beta))


def typed(rows, columns):
    """A typed frame of dict rows in the order of columns: text as str, flags as bool, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame(rows)[list(columns)].copy()
    for column in columns:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column in BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def real_frame(rows, sim, stamps):
    """kernel_fe.csv as a typed frame: the real rows in params order, with q_in_m1 and q_in_m2 on the pooled rows."""
    for row in rows:
        for rule, column in (("M1", "q_in_m1"), ("M2", "q_in_m2")):
            sims = [r["fe_beta"] for r in sim if (r["version"], r["rule"], r["series"]) == (row["version"], rule, row["series"])]
            row[column] = quantile_in(sims, row["fe_beta"]) if row["group"] == "pooled" else float("nan")
        row.update(stamps)
    keys = [pd.Series([r[c] for r in rows]).map(vocabulary.index).to_numpy()
            for c, vocabulary in (("group", params.GROUP_ORDER), ("series", SERIES_RUN), ("window", params.WINDOWS))]
    keys = [pd.Series([r["version"] for r in rows]).map(load.VERSIONS.index).to_numpy()] + keys
    order = np.lexsort(keys[::-1])
    return typed([rows[i] for i in order], FE_COLUMNS)


def sim_frame(rows):
    """kernel_fe_sim.csv as a typed frame ordered by version, rule, seed, series."""
    rules = [name for name, _ in SIM_RULES]
    keys = [pd.Series([r["version"] for r in rows]).map(load.VERSIONS.index).to_numpy(),
            pd.Series([r["rule"] for r in rows]).map(rules.index).to_numpy(), np.array([r["seed"] for r in rows]),
            pd.Series([r["series"] for r in rows]).map(SERIES_RUN.index).to_numpy()]
    order = np.lexsort(keys[::-1])
    return typed([rows[i] for i in order], SIM_COLUMNS)


def number_rows(real, sim):
    """The numbers-file rows of the tables: the simulated distributions per version, rule and series, and the real pooled rows."""
    out = []
    for (version, rule, series), part in sim.groupby(["version", "rule", "series"], sort=False):
        for column in SIM_TASK_ROWS:
            for name, value in describe(part[column].to_numpy(float)).items():
                out.append((version, rule, series, f"{column}_{name}", value))
        for name, value in (("n_beta_at_bound", int(part["beta_at_bound"].sum())), ("n_a_weak", int(part["a_weak"].sum())),
                            ("n_not_converged", int((~part["converged"]).sum())), ("n_nodes_mean", float(part["n_nodes"].astype(float).mean())),
                            ("n_hits_mean", float(part["n_hits"].astype(float).mean())),
                            ("edge_use_share_mean", float(part["edge_use_share"].astype(float).mean()))):
            out.append((version, rule, series, name, value))
    for row in real[real["group"] == "pooled"].to_dict("records"):
        for name in ("fe_a", "fe_beta", "pooled_beta", "n_nodes", "n_hits", "edge_use_share", "pooled_edge_use_share", "q_in_m1", "q_in_m2",
                     "beta_at_bound", "a_weak", "converged"):
            out.append((row["version"], "pooled", row["series"], name, row[name]))
    return out


# ---------------------------------------------------------------- the figure
FIGURE_CAPTION = (
    "Simulated FE betas of the pooled four families on the observed arrival schedule (one dot per seed): M1 grows with beta = 1 and no "
    "fitness, M2 with beta = 1 and lognormal fitness. Filled dots are all parents, open dots the community series. Diamonds: the mean "
    "pooled truncated beta of the simulated nets. Lines: the real FE beta (solid: all parents, dashed: community). Triangles on the "
    "right: the real pooled truncated beta. The FE beta is a statistic, not an estimate of beta: it is read against the simulated "
    "distributions. Dotted: beta = 1; dash-dotted: the lower bound of the fit.")
STRIP_X = {("M1", "all"): 0.0, ("M1", "community"): 1.0, ("M2", "all"): 2.6, ("M2", "community"): 3.6}
RULE_COLOR = {"M1": "#0072B2", "M2": "#D55E00"}  # Okabe-Ito, colour-blind safe
REAL_X = 4.8


def beta_figure(real, sim, versions):
    """One panel per version: the simulated FE betas of M1 and M2 as strips, the real FE beta as a line, the pooled betas as markers."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.6 * len(versions) + 0.6, 5.4), squeeze=False)
    low, high = kernel.BETA_MIN - 0.15, 1.35
    for ax, version in zip(axes[0], versions):
        for (rule, series), x in STRIP_X.items():
            part = sim[(sim["version"] == version) & (sim["rule"] == rule) & (sim["series"] == series)].sort_values("seed")
            fe = part["fe_beta"].to_numpy(float)
            offset = np.linspace(-0.28, 0.28, len(fe)) if len(fe) > 1 else np.zeros(len(fe))
            filled = series == "all"
            ax.plot(x + offset, fe, linestyle="none", marker="o", markersize=4.2, color=RULE_COLOR[rule], alpha=0.85,
                    markerfacecolor=RULE_COLOR[rule] if filled else "none")
            pooled = part["pooled_beta"].to_numpy(float)
            if np.isfinite(pooled).any():
                ax.plot([x], [np.nanmean(pooled)], linestyle="none", marker="D", markersize=6, color="#444444", markerfacecolor="none")
            drawn = np.concatenate([fe, pooled])
            if np.isfinite(drawn).any():
                low, high = min(low, float(np.nanmin(drawn)) - 0.1), max(high, float(np.nanmax(drawn)) + 0.1)
        for series, style in (("all", "-"), ("community", "--")):
            row = real[(real["version"] == version) & (real["group"] == "pooled") & (real["series"] == series)]
            if not len(row):
                continue
            row = row.iloc[0]
            if np.isfinite(float(row["fe_beta"])):
                ax.axhline(float(row["fe_beta"]), color="#222222", linestyle=style, linewidth=1.3)
                ax.annotate(f"real FE beta {note.g3(row['fe_beta'])} ({series})", xy=(1.8, float(row["fe_beta"])), fontsize=6.5,
                            va="top" if series == "all" else "bottom", ha="center")
            if np.isfinite(float(row["pooled_beta"])):
                low, high = min(low, float(row["pooled_beta"]) - 0.1), max(high, float(row["pooled_beta"]) + 0.1)
                ax.plot([REAL_X], [float(row["pooled_beta"])], linestyle="none", marker="^", markersize=7, color="#222222",
                        markerfacecolor="#222222" if series == "all" else "none")
        ax.axhline(1.0, color="grey", linestyle=":", linewidth=1.0)
        ax.axhline(kernel.BETA_MIN, color="#B22222", linestyle="-.", linewidth=0.9)
        ax.set_xticks(list(STRIP_X.values()) + [REAL_X])
        ax.set_xticklabels([f"{rule}\n{'all' if s == 'all' else 'comm.'}" for rule, s in STRIP_X] + ["real\npooled"], fontsize=7)
        ax.set_xlim(-0.6, REAL_X + 0.5)
        ax.set_title(version)
    for ax in axes[0]:
        ax.set_ylim(low, high)
    axes[0][0].set_ylabel("within-node beta (fit bounds -1 to 4)")
    handles = [Line2D([0], [0], color="#222222", linestyle="-", label="real FE beta, all parents"),
               Line2D([0], [0], color="#222222", linestyle="--", label="real FE beta, community"),
               Line2D([0], [0], marker="D", markerfacecolor="none", color="#444444", linestyle="none", label="simulated pooled beta (mean)"),
               Line2D([0], [0], marker="^", color="#222222", linestyle="none", label="real pooled truncated beta")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.07))
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.14, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the generated note
HEADLINE_TEMPLATE = (
    "**Headline ({head}, the four families pooled, all parents):** The within-node (fixed-effect) beta is a statistic, not an estimate "
    "of beta: the same estimator gives {m1} on networks grown with {m1_rule}, and {m2} with {m2_rule}. The real value {real} lies at the "
    "{q1} quantile of the M1 distribution and the {q2} quantile of the M2 distribution. The pooled truncated beta of the same row is "
    "{pooled}. Each distribution is {n_seeds} simulated networks on the observed arrival schedule, mean (sd), 2.5% to 97.5%.")
CAVEAT_TEMPLATES = {
    "statistic": "Reading (D-14, research Pitfall 1): the conditional likelihood removes the node factors exactly when the degree path of a "
                 "node is independent of its own hits. In an attachment network the degree is the count of the node's own earlier hits, "
                 "so the estimator is biased (Wooldridge 1997: predetermined, not exogenous, regressors). The simulated rows show how "
                 "much: the distributions of the same estimator on networks of known beta are the scale to read the real value on. "
                 "{flag_text}",
    "aging": "Aging: exponential aging is absorbed exactly by the node and month factors (exp(-(t - t_i) / tau) = exp(t_i / tau) "
             "exp(-t / tau)); aging of any other shape is not absorbed and moves the estimate.",
    "threshold": "Threshold (D-14): a node enters with at least {min_hits} counted hits in the row's months, the threshold the fitness work "
                 "of Phase 6 uses; the selection depends on the node's hit count, which the conditional likelihood conditions on. a is "
                 "profiled jointly with beta and is weakly identified: an FE a above {a_weak} is flagged a_weak and a beta on the bound "
                 "beta_at_bound, and neither is read as an interior estimate.",
    "bases": "Bases: the four matched base models have real FE rows (window base_25m) but no simulated distribution: a simulated node "
             "carries no base-model ancestry, so a base subtree is not identifiable on a simulated net. Their FE betas are read against "
             "the pooled distribution as statistics, nothing more.",
    "share": "Edge-use share (SC4, D-15): n_hits / n_edges_pool, with n_hits the hits of the nodes the likelihood uses and n_edges_pool "
             "the edges whose parent is in the pool, any date or use code. On simulated networks the edge-use share describes the "
             "simulated network, not the frozen data; it is shown only to compare the FE subset of real and simulated networks.",
    "decision": "The findings wording for KERN-07 is decided in plan 05-12; this note reports the statistic and its simulated distributions "
                "and says nothing more about preferential attachment or fitness.",
    "wording": "Wording: results are what the data are consistent with under this model, not statements about why models gain children.",
}


def stat_text(numbers, version, rule, series, column):
    """'mean (sd), [2.5%, 97.5%]' of a simulated column from the numbers frame, or 'n/a'."""
    def get(name):
        rows = numbers[(numbers["version"] == version) & (numbers["family"] == rule) & (numbers["series"] == series)
                       & (numbers["name"] == f"{column}_{name}")]
        return float(rows["value"].iloc[0]) if len(rows) and rows["value"].iloc[0] != "" else float("nan")
    mean, sd, lo, hi = get("mean"), get("sd"), get("p2_5"), get("p97_5")
    if not np.isfinite(mean):
        return "n/a"
    return f"{note.g3(mean)} ({families.or_dash(sd, note.g3)}), [{families.or_dash(lo, note.g3)}, {families.or_dash(hi, note.g3)}]"


def count_of(numbers, version, rule, series, name):
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == rule) & (numbers["series"] == series) & (numbers["name"] == name)]
    return rows["value"].iloc[0] if len(rows) else ""


def flag_text(real, sim, versions):
    """One sentence on how often the simulated FE beta sits on the lower bound, and whether the real pooled value does."""
    sit = int(sim["beta_at_bound"].sum())
    pooled = real[real["group"] == "pooled"]
    real_bound = int(pooled["beta_at_bound"].sum())
    return (f"Warning signs checked: {sit} of {len(sim)} simulated FE fits sit on a beta bound, {int(sim['a_weak'].sum())} have a above "
            f"{fekernel.A_WEAK:g}, and {int((~sim['converged']).sum())} did not meet the projected-gradient rule; {real_bound} of "
            f"{len(pooled)} real pooled rows sit on a beta bound.")


def rows_table(real, versions, series_shown):
    """Markdown lines of the real rows, per version, for the groups in the table."""
    lines = []
    for version in versions:
        lines += [f"**{version}**", "", "| group | series | window | FE a | FE beta | flags | nodes | hits | edge_use_share | pooled beta | "
                  "pooled edge_use_share |", "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        part = real[real["version"] == version]
        for row in part.to_dict("records"):
            flags = [name for name in ("a_at_bound", "beta_at_bound", "a_weak") if bool(row[name])]
            if row["fit_note"] == "":
                flags += [] if bool(row["converged"]) else ["not converged"]
            lines.append(f"| {row['group']} | {row['series']} | {row['window']} | {families.or_dash(row['fe_a'], note.g3)} | "
                         f"{families.or_dash(row['fe_beta'], note.g3)} | {', '.join(flags) if flags else '-'}"
                         f"{' (' + row['fit_note'] + ')' if row['fit_note'] else ''} | {note.count(row['n_nodes'])} | {note.count(row['n_hits'])} | "
                         f"{families.or_dash(row['edge_use_share'], note.percent)} | {families.or_dash(row['pooled_beta'], note.g3)} | "
                         f"{families.or_dash(row['pooled_edge_use_share'], note.percent)} |")
        lines.append("")
    return lines


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: real, sim, numbers (frames), versions and the run settings."""
    real, sim, numbers, versions = ctx["real"], ctx["sim"], ctx["numbers"], ctx["versions"]
    head = "no_swarm" if "no_swarm" in versions else versions[0]
    row = families.pick(real, version=head, group="pooled", series="all")
    sentence = HEADLINE_TEMPLATE.format(
        head=head, m1=stat_text(numbers, head, "M1", "all", "fe_beta").split(" (")[0], m1_rule=RULE_TEXT["M1"],
        m2=stat_text(numbers, head, "M2", "all", "fe_beta").split(" (")[0], m2_rule=RULE_TEXT["M2"],
        real=families.or_dash(row["fe_beta"], note.g3), q1=families.or_dash(row["q_in_m1"], note.g3),
        q2=families.or_dash(row["q_in_m2"], note.g3), pooled=families.or_dash(row["pooled_beta"], note.g3), n_seeds=ctx["n_seeds"])
    lines = ["# The within-node (fixed-effect) kernel and its simulated bias (KERN-07)", "",
             "The within-node kernel by conditional likelihood (node factors cancel, month factors free) for the pooled four families, the "
             "four families and the four matched base models, on the full, no_swarm and quant_collapsed versions, and the same estimator "
             "on networks simulated with beta = 1 on the observed arrival schedule. The figure and every number below are generated by "
             "`rq2_growth/kernel_fe.py` from the frozen v1 data.", "",
             "![Simulated FE betas against the real value](kernel_fe_beta.png)", "", "## Headline", "", sentence, "",
             "## Simulated distributions of the FE beta", "",
             "Pooled four families, mean (sd), [2.5%, 97.5%] over the simulated networks of a rule. Nodes is the mean number of "
             "qualifying nodes, on bound the number of simulated FE fits at a beta bound.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| series | rule | FE beta | pooled truncated beta | on bound | nodes | edge_use_share (simulated net) |",
                  "|---|---|---|---|---:|---:|---:|"]
        for series in SERIES_RUN:
            for rule, _ in SIM_RULES:
                share = count_of(numbers, version, rule, series, "edge_use_share_mean")
                nodes = count_of(numbers, version, rule, series, "n_nodes_mean")
                lines.append(f"| {series} | {rule} | {stat_text(numbers, version, rule, series, 'fe_beta')} | "
                             f"{stat_text(numbers, version, rule, series, 'pooled_beta')} | "
                             f"{count_of(numbers, version, rule, series, 'n_beta_at_bound')} | "
                             f"{note.count(round(float(nodes))) if nodes != '' else 'n/a'} | "
                             f"{families.or_dash(float(share) if share != '' else float('nan'), note.percent)} |")
        lines.append("")
    lines += ["## Real rows", "", "FE a and beta of the within-node fit next to the pooled truncated point beta of the same row "
              "(degrees up to k_trunc, no bootstrap). The quantile of the real pooled FE beta in the simulated M1 and M2 distributions is "
              "in the table below.", ""]
    lines += rows_table(real, versions, SERIES_RUN)
    lines += ["| version | series | real FE beta | quantile in M1 | quantile in M2 |", "|---|---|---:|---:|---:|"]
    for version in versions:
        for series in SERIES_RUN:
            r = families.pick(real, version=version, group="pooled", series=series)
            lines.append(f"| {version} | {series} | {families.or_dash(r['fe_beta'], note.g3)} | {families.or_dash(r['q_in_m1'], note.g3)} | "
                         f"{families.or_dash(r['q_in_m2'], note.g3)} |")
    lines += ["", "## Edge-use share (D-15)", "",
              "The edge-use share of the real pooled FE rows (hits of the qualifying nodes over the edges whose parent is in the pool) next to "
              "the share of the pooled truncated fit of the same row (the headline row of params_{version}.csv).", ""]
    for version in versions:
        for series in SERIES_RUN:
            r = families.pick(real, version=version, group="pooled", series=series)
            lines.append(f"- {version}, series {series}: edge-use share of the FE row {families.or_dash(r['edge_use_share'], note.percent)}; "
                         f"of the pooled truncated fit {families.or_dash(r['pooled_edge_use_share'], note.percent)}.")
    provisional = bool(real["provisional"].any())
    lines += ["", "## Caveats", "", f"- {CAVEAT_TEMPLATES['statistic'].format(flag_text=flag_text(real, sim, versions))}",
              f"- {CAVEAT_TEMPLATES['aging']}",
              f"- {CAVEAT_TEMPLATES['threshold'].format(min_hits=fekernel.FE_MIN_HITS, a_weak=f'{fekernel.A_WEAK:g}')}",
              f"- {CAVEAT_TEMPLATES['bases']}", f"- {CAVEAT_TEMPLATES['share']}", f"- {CAVEAT_TEMPLATES['decision']}",
              f"- {CAVEAT_TEMPLATES['wording']}", "", "## Inputs", "",
              f"- Window: {families.number_of(numbers, '', '', 'window_start')} to {families.number_of(numbers, '', '', 'window_end')} (UTC); "
              f"{ctx['n_seeds']} simulated networks per rule and version (streams ('{SIM_LABEL}', version, rule, seed)).",
              f"- Official list md5: `{families.number_of(numbers, '', '', 'official_md5')}`; date supplement md5: "
              f"`{families.number_of(numbers, '', '', 'supplement_md5')}`.",
              f"- Run state: {'provisional (fewer seeds than the default or a subset run)' if provisional else 'final (provisional: False)'}.",
              "", "## Run", "", "`python rq2_growth/kernel_fe.py --max-workers 8` (after `python rq2_growth/freeze_official.py --check`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES),
                    help="groups of the real rows (default: all; a subset needs --provisional; pooled is always run)")
    ap.add_argument("--n-seeds", type=int, default=N_SIM_SEEDS,
                    help=f"simulated networks per rule and version (default {N_SIM_SEEDS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a --groups or --versions subset or fewer seeds than the default")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV,
                    help="frozen official list (default: rq2_growth/external/official_list.csv)")
    args = ap.parse_args()
    for name in ("n_seeds", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    partial_groups = set(args.groups) != set(GROUP_CHOICES)
    partial = partial_groups or set(args.versions) != set(load.VERSIONS)
    if (partial or args.n_seeds < N_SIM_SEEDS) and not args.provisional:
        print(f"error: a --groups or --versions subset or fewer than {N_SIM_SEEDS} simulated seeds would write final-looking results; "
              "pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    wanted = tuple(g for g in GROUP_CHOICES if g in args.groups or g == "pooled")

    # (a) the frozen list first: a changed list or foreign data stops the run before anything is loaded or written (D-10, WR-03)
    try:
        official_df, official_md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        supplement = families.supplement_md5()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1

    # (b) one window for the real rows from the full pooled net, used unchanged for every version (as the headline stage does)
    net_full = load.load_net("full", families=params.FAMILIES)
    failed = [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    start, end = events.family_window(net_full)
    del net_full
    gc.collect()
    print(f"note: real window {families.iso(start)} to {families.iso(end)}, {len(exposure.month_bounds(start, end)[0])} months; "
          f"{args.n_seeds} simulated seeds per rule{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"official_md5": official_md5, "provisional": bool(args.provisional)}
    numbers = [("", "", "", name, value) for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", families.iso(start)),
        ("window_end", families.iso(end)), ("fe_min_hits", fekernel.FE_MIN_HITS), ("a_weak", fekernel.A_WEAK),
        ("n_sim_seeds", args.n_seeds), ("sim_a", SIM_A), ("provisional", bool(args.provisional)))]

    # (c) one task per version (real rows) and per (version, rule, chunk of seeds); results are collected by key and assembled in order
    seeds = list(range(1, args.n_seeds + 1))
    chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("real", version, "", 0) for version in versions]
    keys += [("sim", version, rule, j) for version in versions for rule, _ in SIM_RULES for j in range(len(chunks))]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "official": official_df}
            if key[0] == "real":
                spec.update({"start": start, "end": end, "groups": wanted})
            else:
                spec.update({"rule": key[2], "seeds": chunks[key[3]]})
            futures[key] = pool.submit(run_task, spec)
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {' '.join(str(p) for p in key if p != '')} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {' '.join(str(p) for p in key if p != '')} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the tables
    real_rows = [row for key in keys for row in results[key]["rows"]]
    sim_rows = [row for key in keys for row in results[key]["sim_rows"]]
    for key in keys:
        numbers += results[key]["numbers"]
    sim = sim_frame(sim_rows)
    real = real_frame(real_rows, sim_rows, stamps)
    numbers += number_rows(real, sim)
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(real, 'kernel_fe', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(sim, 'kernel_fe_sim', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_fe', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(beta_figure(real, sim, versions), 'kernel_fe_beta', RQ)}")
    if not partial:
        ctx = {"real": real, "sim": sim, "numbers": numbers_df, "versions": versions, "n_seeds": args.n_seeds}
        print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'kernel_fe.md')}")
    else:
        print("note: kernel_fe.md is written by a complete run only (all groups and all three versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
