"""RQ2 official-versus-community stage: the kernel of the official parents next to the community and all-parents kernels, the joint
test of official against community, and the launch-window runs that drop each official node's own first 7 and 30 days
(KERN-05; D-07, D-11, D-12; SC4 / D-15).

Run:   python rq2_growth/kernel_official.py [--versions full no_swarm quant_collapsed] [--groups families pooled bases]
                                           [--reps 1000] [--reps-sens 200] [--max-workers 1] [--provisional]
       (after: python rq2_growth/freeze_official.py --check). A --groups subset, fewer than 1,000 main-run replicates or fewer than
       200 launch-run replicates need --provisional (D-07): the run then marks every row provisional and exits 2 without it. The
       pooled group is always computed (the joint test is on it).
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default) and
       the frozen official list, md5-checked by rq2lib.official.read_official before anything else is computed (D-10) and checked
       against the loaded data (WR-03): a failed check exits 1 before any file is written. Official means the frozen list only;
       mirror re-uploads of official models stay community (widening the list is deferred to Phase 7, P2 D-09).
Steps: per version one pooled four-family net (multi-family nodes counted once; an official node of two families is official once,
       rq2lib.groups.official_flags) and the window of the headline stage (kernel_families: from the full pooled net, used for every
       version). Every group is a node mask on that net: the four families, pooled and the four matched base units (their
       base_25m window). Each group is fitted as the official series, the community series and all parents, with the headline fit
       A_k = (k + a)^beta on the degrees up to the row's own k_trunc and the two-way cluster bootstrap of rq2lib.bootstrap, so the
       three series of one group run on the same net and the same D-05 weights as the params_{version}.csv rows of kernel_families
       (net_key pooled4); the main-run all and community rows are those rows again.
Joint test (D-12): official against community on the pooled net, main run, by one joint likelihood with a group-specific (a, beta):
       equality of beta first, then of a given a shared beta, each with the Rao-Scott-adjusted LR (rq2lib.bootstrap.joint_test; the
       replicates share the weights of the two series) and the bootstrap Wald cross-check. The verdict is read from the adjusted p
       only; side-by-side intervals are descriptive. A series that cannot be fitted gives "not tested" rows with the reason, and so does a test whose own point fits did
       not both converge (point_converged False; the beta test reads the free and shared-beta fits, the a test the shared-beta and
       shared-a fits, IN-03); a negative joint LR beyond optimiser noise has no LR and a note (WR-04).
Launch windows (D-11): the largest launch spikes sit at generation 1 (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct), so KERN-05's
       "each root's release" is read as each official node's release: every node of the frozen list, roots and official non-root
       nodes, loses its own hits and its own exposure in its first 7 days after pool entry in run launch_7d and in its first 30 days
       in run launch_30d (rq2lib.exposure.kernel_pieces with skip_sec; its degree path is untouched). The launch runs share the
       net, the weights and the group masks of the main run and cover the all-parents and the official series. The community
       series has no official parent in its pool, so the clip leaves it exactly as it is: it is not rerun.
Replicates (D-07): every main-run row (official, community and all, every group) and the joint test use --reps replicates (default
       1,000, N_BOOT); only the launch rows, the D-11 sensitivity runs, use --reps-sens (default 200, N_BOOT_SENS). D-07's headline
       list does not name the official series of D-12; it is run at the headline count because it is the KERN-05 comparison, and no
       row is reclassified below its D-07 count.
Edge-use share (SC4, D-15): every row carries n_edges_pool (edges whose parent is in the row's group and series, any date or use
       code) and edge_use_share = n_hits / n_edges_pool, n_hits being the hits that enter the row's fit after the launch clip; so
       a launch row shows the share left after its clip. A row without a fit shows the share its fit would have used up to its
       k_trunc; a row whose every degree class is thin has no k_trunc and no estimate, so it shows 0 hits and a share of 0
       (fit_note gives the reason). The joint tests carry n_hits, n_edges_pool and edge_use_share of the pooled main-run official
       and community rows together (they partition the pooled all-parents pool). hits_removed_share is 1 minus the events (every counted hit of the row, before
       the k_trunc cut) of the launch row over those of the same group and series in the main run; 0 for the main run.
Output (results/rq2/): kernel_official_{version}.csv (params.PARAM_COLUMNS then run, skip_days, hits_removed_share; is_primary False),
       kernel_official_tests.csv, kernel_official_pi_k.png (pooled official filled against community open, per version),
       numbers_kernel_official.csv and kernel_official.md (a complete run only: all groups, all three versions). Written only through
       load.save_table and load.save_fig; floats carry 8 significant digits and no file holds a date or time of the run, so a
       rerun gives the same bytes, whatever --max-workers is.
Coverage: three versions; families, pooled and the four matched bases; official, community and all parents.
Runtime and memory: one task per version in its own worker process (max_tasks_per_child=1). The cost is the replicates: 27 main-run
       rows at 1,000 replicates and 36 launch rows at 200 per version, about 0.1 s per row and replicate on the pooled net, so about
       an hour per version; a version task needs a few GB.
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
import kernel_families as families  # noqa: E402  (shared row builder, formats and checks of the headline stage; no code is copied)
from rq2lib import bins, bootstrap, events, exposure, figure, groups, note, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_official"
RQ = "rq2"
NET_KEY = families.NET_KEY_POOLED  # the stream label of the pooled four-family net: the launch runs share the main run's weights
LAUNCH_DAYS = (7, 30)  # D-11: days after pool entry that a launch run drops from every official node
RUNS = ("main",) + tuple(f"launch_{days}d" for days in LAUNCH_DAYS)
RUN_DAYS = {"main": 0, **{f"launch_{days}d": days for days in LAUNCH_DAYS}}
SERIES_OF_RUN = {"main": ("all", "community", "official"), **{run: ("all", "official") for run in RUNS[1:]}}  # no community launch row
GROUPS = params.FAMILIES + ("pooled",) + tuple("base:" + label for label in params.BASE_LABELS)
GROUP_CHOICES = ("families", "pooled", "bases")
OUTPUTS = (tuple(f"kernel_official_{version}.csv" for version in load.VERSIONS)
           + ("kernel_official_tests.csv", "kernel_official_pi_k.png", "numbers_kernel_official.csv", "kernel_official.md"))
EXTRA_COLUMNS = ("run", "skip_days", "hits_removed_share")
OFFICIAL_COLUMNS = tuple(params.PARAM_COLUMNS) + EXTRA_COLUMNS
JOINT_LABELS = ("official", "community")
TEST_KINDS = (("official_vs_community_beta", "beta"), ("official_vs_community_a", "a"))  # test name, which parameter the contrast is about
TESTS_COLUMNS = ("version", "test", "groups", "df", "lr_naive", "p_naive", "delta", "delta_spread", "lr_adj", "p_adj", "wald_boot",
                 "p_wald", "verdict_split", "p_ratio", "note", "n_boot", "n_boot_failed", "n_boot_unconverged", "point_converged", "n_hits",
                 "n_edges_pool",
                 "edge_use_share", "verdict")
TESTS_INT_COLUMNS = ("df", "n_boot", "n_boot_failed", "n_boot_unconverged", "n_hits", "n_edges_pool")
TESTS_BOOL_COLUMNS = ("verdict_split", "point_converged")
TESTS_FLOAT_COLUMNS = ("p_ratio",)
QUOTED = ("beta", "beta_lo", "beta_hi", "edge_use_share")  # the numbers file quotes these of every row
ROOT_READING = (  # D-11
    "Reading of KERN-05 (D-11): 'each root's release' is read as each official node's release, because the largest launch "
    "spikes sit at generation 1 (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct). The launch runs therefore drop, for every node "
    "of the frozen official list (roots and official non-root nodes alike), its own hits and its own exposure in the first {days} "
    "days after it enters the pool.")


# ---------------------------------------------------------------- the rows of one net
def units_of(net, rep, bounds, months, wanted, window):
    """The group units of one net: (group, node mask or None, window label, month mask or None, (start, end)) in GROUP_ORDER."""
    start, end = window
    units = []
    if "families" in wanted:
        units += [(family, groups.family_mask(net, family), "family", None, (start, end)) for family in params.FAMILIES]
    units.append(("pooled", None, "family", None, (start, end)))
    if "bases" in wanted:
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], "base_25m", groups.month_mask(months, bounds, *span), span))
    return units


def fit_series(ctx, run_name, units, flags, reps, spec):
    """Fit and bootstrap every (unit, series) row of one context: {"rows", "events", "heads", "boots"}.

    rows are dicts with every PARAM_COLUMNS name plus run and skip_days (hits_removed_share is added once the main run is known);
    events counts every hit of the row before the k_trunc cut (the hits the launch clip is measured on). One bootstrap.run covers
    all rows, so they share the weights of every replicate (D-05). heads and boots (keyed by (group, series)) hold the prepared
    row_data and the replicates for the joint test and the class tables.
    """
    version = ctx["version"]
    entries, rds = [], []
    for group, base_mask, window, month_mask, span in units:
        for series in SERIES_OF_RUN[run_name]:
            entries.append({"group": group, "series": series, "window": window, "start": span[0], "end": span[1]})
            rds.append(bootstrap.row_data(ctx, truncate=True, node_mask=families.all_true_to_none(groups.series_mask(flags, series, base_mask)),
                                          month_mask=month_mask, k_min=0))
    boots = bootstrap.run(ctx, rds, reps)
    out = {"rows": [], "events": {}, "heads": {}, "boots": {}}
    for e, rd, boot in zip(entries, rds, boots):
        stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
        row = families.param_row(version, e, "headline", rd, stats, spec["stamps"])
        row.update({"is_primary": False, "run": run_name, "skip_days": RUN_DAYS[run_name]})
        out["rows"].append(row)
        key = (e["group"], e["series"])
        out["events"][key], out["heads"][key], out["boots"][key] = int(rd["table"]["events"].sum()), rd, boot
        print(f"note: {version} {run_name} {e['group']} {e['series']}: a = {stats['a']:.3g}, beta = {stats['beta']:.4g} "
              f"[{stats['beta_lo']:.4g}, {stats['beta_hi']:.4g}], k_trunc = {rd['k_trunc']}, {rd['n_hits']:,} hits, "
              f"{stats['n_boot_failed']} failed and {stats['n_boot_unconverged']} unconverged replicates"
              f"{', ' + rd['fit_note'] if rd['fit_note'] else ''}", flush=True)
    return out


def joint_rows_official(version, ctx, rds, reps):
    """The two tests-table rows (equal beta, then equal a given a shared beta) of the pooled official and community rows rds.

    rds are the headline row_datas in JOINT_LABELS order; the replicates are those of the row bootstrap (same stream per replicate,
    so the two series share their weights, D-05). A series that cannot be fitted gives 'not tested' rows with the reason;
    n_hits, n_edges_pool and edge_use_share are the sums over the two rows (they partition the pooled pool). The naive LR is
    reported as lr_naive; the adjusted LR and its p decide (D-06, D-12).
    """
    labels = list(JOINT_LABELS)
    n_hits, n_pool = int(sum(rd["n_hits"] for rd in rds)), int(sum(rd["n_edges_pool"] for rd in rds))
    unfitted = [f"{label}: {rd['fit_note']}" for label, rd in zip(labels, rds) if rd["fit_note"]]
    result = None if unfitted else bootstrap.joint_test(ctx, rds, reps, labels=labels)
    nan = float("nan")
    rows = []
    for test, name in TEST_KINDS:
        row = {"version": version, "test": test, "groups": ";".join(labels), "df": len(rds) - 1, "lr_naive": nan, "p_naive": nan,
               "delta": nan, "delta_spread": nan, "lr_adj": nan, "p_adj": nan, "wald_boot": nan, "p_wald": nan,
               "note": ("not tested: " + "; ".join(unfitted)) if unfitted else "", "n_boot": None, "n_boot_failed": None,
               "n_boot_unconverged": None, "point_converged": False, "n_hits": n_hits,
               "n_edges_pool": n_pool, "edge_use_share": n_hits / n_pool if n_pool else nan}
        if result is not None:
            row.update({"df": result[f"df_{name}"], "lr_naive": result[f"lr_{name}"], "p_naive": result[f"p_{name}_naive"],
                        "delta": result[f"delta_{name}"], "delta_spread": result[f"delta_spread_{name}"],
                        "lr_adj": result[f"lr_adj_{name}"], "p_adj": result[f"p_adj_{name}"],
                        "wald_boot": result[f"wald_boot_{name}"], "p_wald": result[f"p_wald_{name}"],
                        "n_boot": result["n_boot"], "n_boot_failed": result["n_boot_failed"],
                        "n_boot_unconverged": result["n_boot_unconverged"]})
        rows.append(families.finish_test_row(row, result, name))
    return rows


def removed_share(events_run, events_main):
    """1 - events_run / events_main: the share of the main run's hits that a launch clip removed; NaN without main hits."""
    return float("nan") if not events_main else 1.0 - events_run / events_main


# ---------------------------------------------------------------- task (one worker process each)
def version_task(spec):
    """One version on its pooled four-family net: the main run, the joint test and the two launch runs."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {families.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%})", flush=True)
    flags = groups.official_flags(net, spec["official"])  # the frozen flag only: a node official in any family is official once
    units = units_of(net, rep, bounds, months, spec["groups"], (start, end))
    numbers = [(version, "pooled", "", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]), ("share_used", counts["share_used"]),
        ("n_official_nodes", int(flags["is_official"].sum())))]
    for family in params.FAMILIES:
        numbers.append((version, family, "", "n_official_nodes", int(official.node_flags(net, spec["official"], family)["is_official"].sum())))
    for group, base_mask, _, _, _ in units:  # the official parents inside a base pool: the note says why that series has no fit
        if group.startswith("base:"):
            numbers.append((version, group, "", "n_official_nodes", int((flags["is_official"] & base_mask).sum())))

    rows, tests, class_tables, events_of = [], [], [], {}
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY)
    main = fit_series(ctx, "main", units, flags, spec["reps"], spec)
    rows += main["rows"]
    events_of["main"] = main["events"]
    t0 = time.time()
    tests = joint_rows_official(version, ctx, [main["heads"][("pooled", s)] for s in JOINT_LABELS], spec["reps"])
    print(f"note: {version} official against community: " + "; ".join(
        f"{r['test']} naive LR {r['lr_naive']:.4g}, adjusted p {r['p_adj']:.3g}, {r['verdict']}"
        f"{' (' + r['note'] + ')' if r['note'] else ''}" for r in tests) + f" ({time.time() - t0:.0f}s)", flush=True)
    for series in JOINT_LABELS:  # the class tables behind the figure
        frame = bootstrap.class_summary(main["heads"][("pooled", series)], main["boots"][("pooled", series)])
        for j, (name, value) in enumerate((("version", version), ("group", "pooled"), ("series", series), ("window", "family"))):
            frame.insert(j, name, value)
        class_tables.append(frame)
    del main, ctx
    gc.collect()

    for days in LAUNCH_DAYS:
        run_name = f"launch_{days}d"
        skip = np.where(flags["is_official"], days * bootstrap.SECONDS_PER_DAY, 0).astype(np.int64)  # only official nodes are clipped
        pieces = exposure.kernel_pieces(net, rep, bounds, months, skip_sec=skip)
        ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY, pieces=pieces)
        launch = fit_series(ctx, run_name, units, flags, spec["reps_sens"], spec)
        rows += launch["rows"]
        events_of[run_name] = launch["events"]
        del launch, ctx, pieces
        gc.collect()

    for row in rows:  # hits_removed_share: the launch clip against the main run of the same group and series
        key = (row["group"], row["series"])
        row["hits_removed_share"] = 0.0 if row["run"] == "main" else removed_share(events_of[row["run"]][key], events_of["main"][key])
    for run_name in RUNS:
        for (group, series), value in events_of[run_name].items():
            numbers.append((version, group, series, f"{run_name}_events", value))
    for group, _, _, _, _ in units:
        total, official_events = events_of["main"][(group, "all")], events_of["main"][(group, "official")]
        numbers.append((version, group, "official", "official_share_of_hits", official_events / total if total else float("nan")))
    return {"rows": rows, "tests": tests, "bins": class_tables, "numbers": numbers}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = version_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = families.peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def official_frame(rows):
    """The typed rows of one version: PARAM_COLUMNS then run, skip_days, hits_removed_share, ordered by group, series, run."""
    parts = []
    for run_name in RUNS:
        sub = [r for r in rows if r["run"] == run_name]
        if not sub:
            continue
        frame = params.params_frame([{c: r[c] for c in params.PARAM_COLUMNS} for r in sub])
        extra = {(r["group"], r["series"]): r for r in sub}
        frame["run"] = run_name
        frame["skip_days"] = RUN_DAYS[run_name]
        frame["hits_removed_share"] = [float(format(extra[(g, s)]["hits_removed_share"], ".8g"))
                                       for g, s in zip(frame["group"], frame["series"])]
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    keys = [frame[column].map(vocabulary.index).to_numpy()
            for column, vocabulary in (("group", params.GROUP_ORDER), ("series", params.SERIES), ("run", RUNS))]
    return frame.iloc[np.lexsort(keys[::-1])].reset_index(drop=True)[list(OFFICIAL_COLUMNS)]


def quoted_numbers(version, frame):
    """The numbers-file rows that quote beta, its limits and the edge-use share of every row of a version's frame."""
    out = []
    for row in frame.to_dict("records"):
        for name in QUOTED:
            out.append((version, row["group"], row["series"], f"{row['run']}_{name}", row[name]))
    return out


# ---------------------------------------------------------------- the figure
FIGURE_CAPTION = (
    "Pooled four families, main run. Filled markers: official parents; open markers: community parents (official parents removed). "
    "The intervals (95% percentile limits of the two-way cluster bootstrap) are descriptive: only the joint test in "
    f"kernel_official_tests.csv supports a difference statement. Classes with fewer than {bins.MIN_PARENTS} distinct parents are thin: "
    "small open grey markers. beta is from the truncated fit.")
SERIES_STYLE = (("official", True, 1.6, "official parents"), ("community", False, 1.0, "community parents"))


def official_figure(bins_frame, params_frame, versions):
    """One panel per version: Pi(k)/Pi(1) of the pooled official (filled) and community (open) parents with the fitted curves."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, len(versions), sharex=True, sharey=True, figsize=(4.4 * len(versions) + 0.6, 5.0), squeeze=False)
    k_top = 10.0
    for ax, version in zip(axes[0], versions):
        handles = []
        for series, filled, width, text in SERIES_STYLE:
            where = {"version": version, "group": "pooled", "series": series}
            sel = families.select(bins_frame, **where)
            fit = families.select(params_frame, run="main", fit="headline", window="family", **where)
            fit_row = fit.iloc[0] if len(fit) else None
            handles.append(figure.kernel_panel(ax, sel, fit_row, figure.POOLED_COLOR, filled, families.beta_label(text, fit_row), width))
            if len(sel):
                k_top = max(k_top, float(sel["k_rep"].astype(float).max()))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)
        ax.set_title(version)
        ax.set_xlabel("degree k (children so far)")
    ticks = [10 ** n for n in range(int(np.ceil(np.log10(k_top))) + 1)]
    grid = np.geomspace(1.0, k_top, 50)
    for ax in axes[0]:
        ax.plot(grid, grid, linestyle=":", color="grey", linewidth=1.0)
        ax.set_xticks([figure.X0, *ticks])
        ax.set_xticklabels(["0", *[str(t) for t in ticks]])
        ax.set_xlim(figure.X0 / 1.4, k_top * 1.6)
    axes[0][0].set_ylabel(r"$\Pi(k)\,/\,\Pi(1)$")
    fig.legend(handles=[Line2D([0], [0], color="grey", linestyle=":", linewidth=1.0, label="linear PA (beta = 1)")],
               loc="upper right", fontsize=7, frameon=False)
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the generated note
HEADLINE_TEMPLATE = (
    "**Official against community (no_swarm, the four families pooled):** official parents {official_text}, community parents "
    "{community_text}, all parents {all_text} (95% percentile limits of the two-way cluster bootstrap). Joint test, one likelihood "
    "with a group-specific (a, beta): equal beta, adjusted p = {p_beta} ({v_beta}); equal a given a shared beta, adjusted p = "
    "{p_a} ({v_a}). The side-by-side intervals are descriptive: only the joint test supports a difference statement.")
CAVEAT_TEMPLATES = {
    "decide": "Tests (D-06, D-12): the naive LR treats every event as independent and is shown for reference only; the adjusted LR "
              "(the naive LR divided by the design effect of the contrast from the two-way bootstrap) is compared with chi-square "
              "and decides every verdict. The bootstrap Wald statistic is the cross-check, and the data are described as consistent "
              "or not consistent with a value, nothing more.",
    "crosscheck": "Cross-check: in {n} of {m} tested rows of the official-versus-community tests the bootstrap Wald p and the "
                  "adjusted p fall on different sides of 0.05{which}. {tail}",
    "launch": "Launch windows (D-11): each root's release is read as each official node's release (see above). The launch rows share the net, the group masks and the replicate weights of "
              "the main run; the community series is not rerun because its pool holds no official parent. The launch rows use "
              "fewer replicates, so their limits are rough. A change of the point beta between the runs shows how much of the "
              "official kernel sits in the first days of its parents; it does not establish the mechanism.",
    "official": "Official means the frozen list (md5 below) and nothing else: mirrors stay community (widening the list is deferred "
                "to Phase 7). A node official in several families is official once in the pooled series.",
    "replicates": "Replicates (D-07): the main run (official, community and all rows, every group, and the joint test) uses {n_boot} "
                  "bootstrap replicates per row; the launch runs (launch_7d and launch_30d) use {n_boot_sens} bootstrap replicates "
                  "per row. D-07's headline list does not name the official series of D-12; it is run at the headline count because "
                  "it is the KERN-05 comparison, and no row is reclassified below its D-07 count.",
    "wording": "Wording: results are what the data are consistent with under this model, not statements about why models gain "
               "children; a and beta describe the attachment kernel as a function of degree only.",
}


def beta_cell(row):
    """'beta [lo, hi]' of a row, or 'n/a (reason)' for a row without a fit."""
    if not np.isfinite(float(row["beta"])):
        return f"n/a ({row['fit_note']})"
    return f"{note.g3(row['beta'])} [{note.g3(row['beta_lo'])}, {note.g3(row['beta_hi'])}]"


def base_official_text(frame, numbers, versions):
    """Why the base official series has no fit, from the data: the official parents of a base pool (range over bases and versions)
    and how many of the main-run base official rows have no fit. UAT test 6."""
    bases = [g for g in GROUPS if g.startswith("base:")]
    counts = [int(families.number_of(numbers, v, g, "n_official_nodes")) for v in versions for g in bases]
    rows = [families.pick(frame, version=v, run="main", group=g, series="official") for v in versions for g in bases]
    n_nofit = sum(not np.isfinite(float(r["beta"])) for r in rows)
    spread = f"{min(counts)} to {max(counts)}" if min(counts) != max(counts) else f"{min(counts)}"
    # not only the base and its instruct release: a base's subtree can hold other official models, so the range is counted
    head = (f"In a base pool the official parents are the base, its instruct release and any other official model in its subtree "
            f"({spread} official nodes per base, over the {len(bases)} bases and {len(versions)} versions)")
    if n_nofit == len(rows):
        tail = (f", so the base official series is empty by construction: all {len(rows)} of its main-run rows have no fit, because "
                f"no degree class reaches {bins.MIN_PARENTS} parents")
    else:
        tail = f", so the base official series is thin: {n_nofit} of its {len(rows)} main-run rows have no fit"
    return f"{head}{tail}. The official-versus-community comparison is therefore made per family and pooled, not per base."


def tests_table(tests):
    """Markdown lines of the joint tests, the naive columns labelled as such."""
    # no delta spread column: both tests have one degree of freedom, so it is 1 on every row (IN-01); the CSV keeps the column
    lines = ["| version | test | naive LR (naive) | naive p (naive) | delta | adjusted LR | adjusted p | Wald p "
             "| verdict split | p ratio | verdict | note |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|"]
    for r in tests.to_dict("records"):
        lines.append(f"| {r['version']} | {r['test']} | {families.or_dash(r['lr_naive'], note.g3)} | "
                     f"{families.or_dash(r['p_naive'], note.g3)} | {families.or_dash(r['delta'], note.g3)} | "
                     f"{families.or_dash(r['lr_adj'], note.g3)} | "
                     f"{families.or_dash(r['p_adj'], note.g3)} | {families.or_dash(r['p_wald'], note.g3)} | "
                     f"{r['verdict_split']} | {families.ratio_text(r['p_ratio'])} | {r['verdict']} | {r['note']} |")
    return lines


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: params, tests, numbers (frames) and versions."""
    frame, tests, numbers, versions = ctx["params"], ctx["tests"], ctx["numbers"], ctx["versions"]
    n_boot, n_boot_sens = families.number_of(numbers, "", "", "n_boot"), families.number_of(numbers, "", "", "n_boot_sens")

    def pick(version, run_name, group, series):
        return families.pick(frame, version=version, run=run_name, group=group, series=series)

    def joint(version, test):
        return families.pick(tests, version=version, test=test)

    head = "no_swarm" if "no_swarm" in versions else versions[0]
    sentence = HEADLINE_TEMPLATE.format(
        official_text="beta = " + beta_cell(pick(head, "main", "pooled", "official")),
        community_text="beta = " + beta_cell(pick(head, "main", "pooled", "community")),
        all_text="beta = " + beta_cell(pick(head, "main", "pooled", "all")),
        p_beta=families.or_dash(joint(head, TEST_KINDS[0][0])["p_adj"], note.g3), v_beta=joint(head, TEST_KINDS[0][0])["verdict"],
        p_a=families.or_dash(joint(head, TEST_KINDS[1][0])["p_adj"], note.g3), v_a=joint(head, TEST_KINDS[1][0])["verdict"])

    split = families.verdict_split_rows(tests)
    m_tested = int(pd.to_numeric(tests["p_adj"]).notna().sum())
    which = (" (" + "; ".join(f"{r['version']} {r['test']}: adjusted p {note.g3(r['p_adj'])}, Wald p {note.g3(r['p_wald'])}"
                              for r in split.to_dict("records")) + ")") if len(split) else ""
    crosscheck = CAVEAT_TEMPLATES["crosscheck"].format(
        n=len(split), m=m_tested, which=which,
        tail=families.crosscheck_tail(tests, "No pair of series could be fitted.",
                                      show_spread=bool((pd.to_numeric(tests["df"]) > 1).any())))

    lines = ["# Official versus community kernels and the launch-window runs (KERN-05)", "",
             "Pi(k)/Pi(1) and the fit A_k = (k + a)^beta of the official parents (the frozen list), the community parents and all "
             "parents, on the full, no_swarm and quant_collapsed versions, with the joint test of official against community and the "
             "launch-window sensitivity runs. The figure and every number below are generated by `rq2_growth/kernel_official.py` "
             "from the frozen v1 data.", "", "![Pi(k)/Pi(1), pooled official against community](kernel_official_pi_k.png)", "",
             "## Headline", "", sentence, "", "## Pooled kernels and the joint test", "",
             "Confidence intervals are 95% percentile limits of the two-way cluster bootstrap (parent and uploader weights); adjusted p "
             "is the p of beta = 1 after the design-effect adjustment (D-06). The edge-use share is n_hits / n_edges_pool of the row.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| series | beta [lo, hi] | k_trunc | thin_event_share | edge_use_share | adjusted p (beta = 1) |",
                  "|---|---|---:|---:|---:|---:|"]
        for series in ("official", "community", "all"):
            row = pick(version, "main", "pooled", series)
            lines.append(f"| {series} | {beta_cell(row)} | {families.or_dash(row['k_trunc'], note.count)} | "
                         f"{families.or_dash(row['thin_event_share'], note.percent)} | {families.or_dash(row['edge_use_share'], note.percent)} | "
                         f"{families.or_dash(row['p_adj'], note.g3)} |")
        lines.append("")
    lines += ["Joint tests of official against community (D-12): equality of beta, then equality of a given a shared beta. The naive "
              "columns treat events as independent; the adjusted LR decides the verdict.", ""]
    lines += tests_table(tests)
    lines += ["", "## Launch-window runs (D-11)", "", ROOT_READING.format(days="7 (launch_7d) and 30 (launch_30d)"), "",
              "Pooled four families, official and all-parents series. hits_removed_share is the share of the main run's hits of the "
              "same group and series that the clip removed; the edge-use share is the share left after the clip.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| series | run | beta [lo, hi] | k_trunc | hits_removed_share | edge_use_share |", "|---|---|---|---:|---:|---:|"]
        for series in ("official", "all"):
            for run_name in RUNS:
                row = pick(version, run_name, "pooled", series)
                lines.append(f"| {series} | {run_name} | {beta_cell(row)} | {families.or_dash(row['k_trunc'], note.count)} | "
                             f"{families.or_dash(row['hits_removed_share'], note.percent)} | {families.or_dash(row['edge_use_share'], note.percent)} |")
        lines.append("")
    moves = []
    for version in versions:
        betas = [float(pick(version, run_name, "pooled", "official")["beta"]) for run_name in RUNS]
        moves.append(f"- {version}: pooled official beta (point) " + (", ".join(f"{run_name} {note.g3(b)}" for run_name, b in zip(RUNS, betas))
                                                                       if all(np.isfinite(betas)) else "n/a in at least one run (no fit)"))
    lines += moves
    lines += ["", "## Per family and per matched base (main run)", "",
              "A series with fewer non-thin degree classes than the fit needs has no a and beta and shows n/a with the reason; it stays "
              "in the tables. Bases run on their base_25m window. " + base_official_text(frame, numbers, versions), ""]
    for version in versions:
        lines += [f"**{version}**", "", "| group | official | community | all |", "|---|---|---|---|"]
        for group in GROUPS:
            lines.append(f"| {group} | " + " | ".join(beta_cell(pick(version, "main", group, s)) for s in ("official", "community", "all")) + " |")
        lines.append("")
    lines += ["## Edge-use share (D-15)", ""]
    for version in versions:
        shares = {s: pick(version, "main", "pooled", s)["edge_use_share"] for s in ("official", "community", "all")}
        lines.append(f"- {version}: edge-use share of the pooled official rows {families.or_dash(shares['official'], note.percent)}, of the "
                     f"pooled community rows {families.or_dash(shares['community'], note.percent)}, of the pooled all-parents rows "
                     f"{families.or_dash(shares['all'], note.percent)}; official parents take "
                     f"{families.or_dash(families.number_of(numbers, version, 'pooled', 'official_share_of_hits', 'official'), note.percent)} "
                     "of the pooled hits (main run).")
    lines += ["", "## Caveats", "", f"- {CAVEAT_TEMPLATES['official']}", f"- {CAVEAT_TEMPLATES['decide']}", f"- {crosscheck}",
              f"- {CAVEAT_TEMPLATES['launch']}",
              f"- {CAVEAT_TEMPLATES['replicates'].format(n_boot=n_boot, n_boot_sens=n_boot_sens)}", f"- {CAVEAT_TEMPLATES['wording']}"]
    provisional = families.number_of(numbers, "", "", "provisional") == "True"
    lines += ["", "## Inputs", "",
              f"- Window: {families.number_of(numbers, '', '', 'window_start')} to {families.number_of(numbers, '', '', 'window_end')} (UTC).",
              f"- Official list md5: `{families.number_of(numbers, '', '', 'official_md5')}`; date supplement md5: "
              f"`{families.number_of(numbers, '', '', 'supplement_md5')}`.",
              f"- Run state: {'provisional (fewer replicates than the defaults or a subset run)' if provisional else 'final (provisional: False)'}.",
              "", "## Run", "", "`python rq2_growth/kernel_official.py --max-workers 3` (after `python rq2_growth/freeze_official.py --check`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES),
                    help="groups to fit (default: all; a subset needs --provisional; pooled is always fitted)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates per main-run row and joint test (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--reps-sens", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"replicates per launch-run row (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a --groups subset or fewer replicates than the defaults")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV,
                    help="frozen official list (default: rq2_growth/external/official_list.csv)")
    args = ap.parse_args()
    for name in ("reps", "reps_sens", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    partial = set(args.groups) != set(GROUP_CHOICES)
    if (partial or args.reps < bootstrap.N_BOOT or args.reps_sens < bootstrap.N_BOOT_SENS) and not args.provisional:
        print(f"error: a --groups subset, fewer than {bootstrap.N_BOOT} main-run replicates or fewer than {bootstrap.N_BOOT_SENS} "
              "launch-run replicates would write final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    wanted = tuple(g for g in GROUP_CHOICES if g in args.groups or g == "pooled")
    if "pooled" not in args.groups:
        print("note: the pooled group is fitted as well: the joint test is on it", flush=True)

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

    # (b) one window from the full pooled net, used unchanged for every version (as the headline stage does)
    net_full = load.load_net("full", families=params.FAMILIES)
    failed = [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    start, end = events.family_window(net_full)
    del net_full
    gc.collect()
    n_months = len(exposure.month_bounds(start, end)[0])
    print(f"note: window {families.iso(start)} to {families.iso(end)}, {n_months} months; {args.reps} main-run and {args.reps_sens} "
          f"launch-run replicates{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"official_md5": official_md5, "supplement_md5": supplement, "provisional": bool(args.provisional)}
    numbers = [("", "", "", name, value) for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", families.iso(start)),
        ("window_end", families.iso(end)), ("min_parents", bins.MIN_PARENTS), ("n_boot", args.reps), ("n_boot_sens", args.reps_sens),
        ("launch_days", ";".join(str(d) for d in LAUNCH_DAYS)), ("ci_type", bootstrap.CI_TYPE), ("provisional", bool(args.provisional)))]

    # (c) one task per version in its own process; results are collected by version and assembled in the fixed order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {
            "version": key, "start": start, "end": end, "official": official_df, "groups": wanted, "reps": args.reps,
            "reps_sens": args.reps_sens, "stamps": stamps}) for key in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the tables, in the vocabulary order
    frames, bins_rows, tests_rows = {}, [], []
    for version in versions:
        frames[version] = official_frame(results[version]["rows"])
        bins_rows += results[version]["bins"]
        tests_rows += results[version]["tests"]
        numbers += results[version]["numbers"] + quoted_numbers(version, frames[version])
        print(f"wrote {load.save_table(frames[version], f'kernel_official_{version}', RQ, float_format=params.FLOAT_FORMAT)}")
    tests_df = pd.DataFrame(tests_rows, columns=list(TESTS_COLUMNS))
    for column in TESTS_INT_COLUMNS:
        tests_df[column] = pd.to_numeric(tests_df[column]).astype("Int64")
    for column in TESTS_BOOL_COLUMNS:
        tests_df[column] = tests_df[column].astype(bool)
    for column in TESTS_FLOAT_COLUMNS:
        tests_df[column] = pd.to_numeric(tests_df[column]).astype(float)
    print(f"wrote {load.save_table(tests_df, 'kernel_official_tests', RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_official', RQ, float_format=params.FLOAT_FORMAT)}")
    all_params, all_bins = pd.concat(frames.values(), ignore_index=True), pd.concat(bins_rows, ignore_index=True)
    print(f"wrote {load.save_fig(official_figure(all_bins, all_params, versions), 'kernel_official_pi_k', RQ)}")
    if not partial and set(versions) == set(load.VERSIONS):
        ctx = {"params": all_params, "tests": tests_df, "numbers": numbers_df, "versions": versions}
        print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'kernel_official.md')}")
    else:
        print("note: kernel_official.md is written by a complete run only (all groups and all three versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
