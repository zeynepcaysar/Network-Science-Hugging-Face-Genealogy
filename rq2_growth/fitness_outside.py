"""RQ2 OUT-03 stage: how the growth-based fitness eta relates to outside measures (downloads, likes, model size) and to the official
uploader, as partial Spearman correlations controlling for age and family (OUT-03; D-12, D-08, D-01, FIT-01).

Run:   python rq2_growth/fitness_outside.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                           [--rule CSV] [--groups PARQUET] [--null CSV] [--outside PARQUET] [--size PARQUET] [--official CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the real run belongs to plan 06-09, after the rule has been shown to the user. The stage calls rq2lib.fitness_real.preflight
       first and refuses (exit 4, nothing written) without a fitness_rule.csv that passes fitness_rule.check_rule, without the frozen
       groups table whose md5 equals its sidecar's, or when fitness_null.csv differs from the null the rule was set from.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of the
       kernel stage through rq2lib.params, the frozen outside tables (outside_measures.parquet, model_size.parquet: md5-checked by
       rq2lib.outside) and the frozen official list (md5-checked by rq2lib.official.read_official). The window is the pooled four-family
       window of the full version.
Steps: per version, rq2lib.fitness_real.standard_readings gives eta of every family parent from its own family's headline row (a node in
       two families is read in the first family of params.FAMILIES). Two node sets: headline = the nodes with at least 10 hits (FIT-04,
       eta of the family reading); shrunk_all_parents = every family parent that is in its reading's pool and has at least one child,
       with the gamma-prior shrunk eta of its reading (the reading's phi), which is less exposed to the winner's curse. Only after eta
       exists does the stage compute the official flag of the frozen list (groups.official_flags) and hand it, with the outside tables, to
       rq2lib.rankcorr.measure_arrays; the readings never see it. Measures: downloads_all_time per day since creation (primary, P4 D-06),
       downloads_30d and likes (secondary), log of the total parameter count (primary) and official on family nodes only (control).
       rq2lib.rankcorr.set_rows gives per set and measure the partial Spearman (ranks residualised on entry-month and family indicators),
       its unadjusted Spearman, the pairs used and the pairs dropped for a missing value, and a percentile interval of a parent bootstrap
       that repeats ranking and residualisation in every replicate (stream rng_for("fitness_outside", version, set, r), shared by
       every measure of a set). Downloads, likes and size are correlates, not a measure of quality: the finding is an association.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_outside.csv (version, set, measure, role, n, n_dropped, rho, rho_lo, rho_hi,
       rho_unadjusted, reps, provisional), numbers_fitness_outside.csv, fitness_outside.md (generated note) and fitness_outside_forest.png
       (one panel per version). Written only through load.save_table, note.write_note and load.save_fig; floats carry 8 significant digits,
       no file holds a date or a time of the run, and worker results are collected by key and assembled in order, so a rerun gives the
       same bytes whatever --max-workers is.
Time:  a bootstrap replicate on 26,000 parents (the order of the shrunk set) takes about 0.02 s on a synthetic panel of that size, so
       the ten correlations of a version with 1,000 replicates take a few minutes; the readings of a version take about as long as the
       kernel_fe real task. One task per version runs in its own worker process (max_tasks_per_child=1); the real run is plan 06-09.
Matched bases: the four matched base models get their OUT-03 rows from the same rankcorr code in plan 06-12, by Thu 17 Dec, after the
       checkpoint-2 pack (user decision U-3, D-15); this stage has no matched-base rows.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional (nothing is written); 4 refused
       by the D-08 preflight (nothing is written).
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
from rq2lib import bootstrap, fitness_real, groups, note, official, outside, params, rankcorr  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import iso, peak_memory_mb, supplement_md5  # noqa: E402

STAGE = "fitness_outside"
RQ = "rq2"
SETS = ("headline", "shrunk_all_parents")
SET_TEXT = {"headline": "nodes with at least 10 hits (eta)", "shrunk_all_parents": "all family parents with a child (shrunk eta)"}
MEASURES = rankcorr.MEASURES  # (name, role): downloads_per_day, downloads_30d, likes, log_params, official
OUTPUTS = ("fitness_outside.csv", "numbers_fitness_outside.csv", "fitness_outside.md", "fitness_outside_forest.png")
COLUMNS = ("version", "set", "measure", "role", "n", "n_dropped", "rho", "rho_lo", "rho_hi", "rho_unadjusted", "reps", "provisional")
TEXT = ("version", "set", "measure", "role")
INTS = ("n", "n_dropped", "reps")
EXIT_REFUSED = fitness_real.EXIT_REFUSED


# ---------------------------------------------------------------- one version (one worker process)
def run_task(spec):
    """The OUT-03 rows of one version: readings, the two eta sets, the measures, the correlations; plus counts, seconds and peak memory."""
    t0 = time.time()
    version = spec["version"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    net, codes = inp["net"], inp["cohort_family"]
    readings = fitness_real.standard_readings(inp)
    n_families = len(params.FAMILIES)
    has_child = np.bincount(net.parent, minlength=net.n_nodes) > 0
    eta_headline, eta_shrunk = np.full(net.n_nodes, np.nan), np.full(net.n_nodes, np.nan)
    for index, family in enumerate(params.FAMILIES):
        got = readings[family]
        mine = codes == index
        picked = mine & got["selected"]
        eta_headline[picked] = got["estimate"]["eta"][picked]
        pool = mine & got["estimate"]["in_pool"] & has_child
        eta_shrunk[pool] = got["eta_shrunk"][pool]
    # eta exists: only now does the official flag of the frozen list enter (D-01, FIT-01)
    flags = groups.official_flags(net, spec["official"])["is_official"]
    family_node = codes < n_families
    measures = rankcorr.measure_arrays(net.ids, inp["created_sec"], family_node, spec["outside"], spec["size"], flags)
    rows = rankcorr.set_rows({"headline": eta_headline, "shrunk_all_parents": eta_shrunk}, measures, inp["entry_month_index"], codes,
                             (STAGE, version), spec["reps"])
    for row in rows:
        row["version"] = version
        print(f"note: {version} {row['set']} {row['measure']}: rho = {row['rho']:.4g} [{row['rho_lo']:.4g}, {row['rho_hi']:.4g}], "
              f"n = {row['n']:,}, dropped {row['n_dropped']:,}", flush=True)
    undated = family_node & (inp["created_sec"] == load.NO_TIME)
    numbers = [(version, "", "", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_family_nodes", int(family_node.sum())), ("n_official_family_nodes", int((flags & family_node).sum())),
        ("n_family_nodes_undated", int(undated.sum())), ("n_multi_family", inp["n_multi"]),
        ("n_set_headline", int(np.isfinite(eta_headline).sum())), ("n_set_shrunk_all_parents", int(np.isfinite(eta_shrunk).sum())),
        ("params_md5", inp["params_md5"]))]
    numbers += [(version, family, "", name, value) for family in params.FAMILIES for name, value in (
        ("kernel_a", readings[family]["a"]), ("kernel_beta", readings[family]["beta"]), ("phi", readings[family]["phi"]),
        ("n_selected", readings[family]["coverage"]["n_selected"]))]
    del inp, readings
    gc.collect()
    return {"rows": rows, "numbers": numbers, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, versions, provisional):
    """fitness_outside.csv as a typed frame ordered by version, set, measure: text as str, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])[list(COLUMNS)].copy()
    order = np.lexsort([frame["measure"].map([m for m, _ in MEASURES].index).to_numpy(), frame["set"].map(SETS.index).to_numpy(),
                        frame["version"].map(versions.index).to_numpy()])
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column == "provisional":
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def number_rows(table):
    """Per-row numbers: rho, rho_lo, rho_hi, rho_unadjusted, n and n_dropped, keyed by version, measure (family column) and set (series)."""
    out = []
    for row in table.to_dict("records"):
        for name in ("rho", "rho_lo", "rho_hi", "rho_unadjusted", "n", "n_dropped"):
            out.append((row["version"], row["measure"], row["set"], name, row[name]))
    return out


# ---------------------------------------------------------------- the figure
FIGURE_CAPTION = (
    "Partial Spearman correlation of the fitness eta with each outside measure, controlling for the entry month and the family "
    "(ranks residualised on month and family indicators). Dots: the correlation with its 95% interval from a parent bootstrap that "
    "repeats ranking and residualisation in every replicate; crosses: the unadjusted Spearman. Blue: nodes with at least 10 hits; "
    "orange: all family parents with a child, shrunk eta. The official row is the positive control on family nodes only. "
    "Correlation only: downloads, likes and size are not a measure of quality. Preliminary.")
SET_COLOR = {"headline": "#0072B2", "shrunk_all_parents": "#D55E00"}  # Okabe-Ito, colour-blind safe
SET_OFFSET = {"headline": 0.17, "shrunk_all_parents": -0.17}


def forest_figure(table, versions):
    """One panel per version: partial rho with its interval per measure and set, the unadjusted rho as a cross."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = [m for m, _ in MEASURES]
    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.6 * len(versions) + 1.6, 5.2), squeeze=False)
    for ax, version in zip(axes[0], versions):
        for name in SETS:
            part = table[(table["version"] == version) & (table["set"] == name)].set_index("measure").reindex(names)
            y = np.arange(len(names)) + SET_OFFSET[name]
            rho, lo, hi = (part[c].to_numpy(float) for c in ("rho", "rho_lo", "rho_hi"))
            ok = np.isfinite(rho) & np.isfinite(lo) & np.isfinite(hi)
            ax.errorbar(rho[ok], y[ok], xerr=[np.maximum(rho[ok] - lo[ok], 0), np.maximum(hi[ok] - rho[ok], 0)], fmt="o", markersize=4.5,
                        color=SET_COLOR[name], capsize=2, linewidth=1.1)
            raw = part["rho_unadjusted"].to_numpy(float)
            keep = np.isfinite(raw)
            ax.plot(raw[keep], y[keep], linestyle="none", marker="x", markersize=5, color=SET_COLOR[name], alpha=0.6)
        ax.axvline(0.0, color="grey", linestyle=":", linewidth=1.0)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels([f"{m}\n({r})" for m, r in MEASURES], fontsize=7)
        ax.set_xlabel("partial Spearman rho", fontsize=8)
        ax.set_title(version)
    axes[0][0].set_ylim(len(names) - 0.4, -0.6)
    handles = [Line2D([0], [0], marker="o", color=SET_COLOR[name], linestyle="-", label=SET_TEXT[name]) for name in SETS]
    handles.append(Line2D([0], [0], marker="x", color="#555555", linestyle="none", label="unadjusted Spearman"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.07))
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.14, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the generated note
def cell(row):
    """'rho [lo, hi] (n)' of one table row as text; 'n/a' where the correlation could not be computed."""
    if not np.isfinite(row["rho"]):
        return f"n/a ({int(row['n']):,})"
    if not (np.isfinite(row["rho_lo"]) and np.isfinite(row["rho_hi"])):
        return f"{note.g3(row['rho'])} (n = {int(row['n']):,})"
    return f"{note.g3(row['rho'])} [{note.g3(row['rho_lo'])}, {note.g3(row['rho_hi'])}] (n = {int(row['n']):,})"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: table (typed frame), numbers (frame), versions, reps and the run stamps."""
    table, numbers, versions = ctx["table"], ctx["numbers"], ctx["versions"]
    head = "no_swarm" if "no_swarm" in versions else versions[0]
    primary = table[(table["version"] == head) & (table["measure"] == "downloads_per_day")].set_index("set")
    provisional = bool(table["provisional"].any())
    lines = ["# Fitness and outside measures (OUT-03): partial Spearman correlations", "",
             "Partial Spearman correlation of the growth-based fitness eta with outside measures of how models are used and sized, and "
             "with the official uploader as a positive control, controlling for entry month and family. Generated by "
             "`rq2_growth/fitness_outside.py` from the frozen v1 data, the frozen outside tables and the frozen official list. "
             "All fitness numbers are preliminary until the checkpoint-2 pack is final." +
             (" This run is provisional (a subset of the versions or fewer replicates)." if provisional else ""), "",
             "![Partial correlations of eta with the outside measures](fitness_outside_forest.png)", "", "## Headline", "",
             f"**{head}, correlation only:** the partial Spearman correlation of eta with downloads_all_time per day since creation (the "
             f"primary measure, pre-registered in P4 D-06) is {cell(primary.loc['headline'])} among the nodes with at least 10 hits and "
             f"{cell(primary.loc['shrunk_all_parents'])} among all family parents with a child, with shrunk eta. Intervals are 95% "
             f"percentile limits of a parent bootstrap with {ctx['reps']:,} replicates that repeats the ranking and the residualisation in "
             "every replicate.", "", "## Method", "",
             "- Fitness eta is the hits ratio given the kernel, normalised within the same-age cohort of the node's family (D-01), read at "
             "the family's headline row of params_{version}.csv. It is blind to the official flag; the flag is computed only after eta exists.",
             "- Partial Spearman (D-12): rank both variables over the nodes where both are present, regress each rank on entry-month "
             "and family indicators, correlate the residuals. The unadjusted Spearman is shown beside it.",
             "- Two node sets: the nodes with at least 10 hits (FIT-04), and all family parents with at least one child with the "
             "gamma-prior shrunk eta, which is less exposed to the winner's curse of picking nodes by their own hit count.",
             "- Measures: downloads_all_time divided by days from creation to the fetch date (primary); downloads_30d and likes "
             "(secondary); log total parameters (primary size measure); official uploader on family nodes only (positive control). "
             "A node with no creation date or a missing value is dropped for that measure and counted in n_dropped.", "",
             "## Reading", "",
             "- Correlation only. Downloads, likes and size are correlates of how readily a model is built upon (derivability), not a "
             "measure of its quality, and eta is itself computed from growth, so a correlation with popularity is partly built in. "
             "Results are what the data are consistent with, not statements about why models gain children.",
             "- The official uploader is a positive control on family nodes: eta is blind to it, so a positive partial correlation "
             "would be consistent with official releases attracting more children than the kernel predicts for their degree.",
             "- The partial correlation removes what entry month and family explain through rank regression; it does not remove other "
             "differences between models, and the interval does not cover choices made outside this stage (the kernel row, the window).", "",
             "## Matched base models", "",
             "The four matched base models (" + ", ".join(params.BASE_LABELS) + ") get their OUT-03 rows from the same code "
             "(`rankcorr.measure_arrays` and `rankcorr.set_rows`) in plan 06-12, due Thu 17 Dec 2026, after the checkpoint-2 pack "
             "(user decision U-3, D-15); this table has no matched-base rows.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"## {version}", "", "| set | measure | role | rho [95% interval] (pairs used) | dropped | unadjusted rho |",
                  "|---|---|---|---|---:|---:|"]
        for row in part.to_dict("records"):
            raw = "n/a" if not np.isfinite(row["rho_unadjusted"]) else note.g3(row["rho_unadjusted"])
            lines.append(f"| {row['set']} | {row['measure']} | {row['role']} | {cell(row)} | {int(row['n_dropped']):,} | {raw} |")
        sizes = {name: int(float(numbers[(numbers["version"] == version) & (numbers["name"] == f"n_set_{name}")]["value"].iloc[0])) for name in SETS}
        lines += ["", f"Set sizes: {sizes['headline']:,} nodes with at least 10 hits; {sizes['shrunk_all_parents']:,} family parents with a child. "
                  f"Family nodes: {int(float(numbers[(numbers['version'] == version) & (numbers['name'] == 'n_family_nodes')]['value'].iloc[0])):,}, "
                  f"of which {int(float(numbers[(numbers['version'] == version) & (numbers['name'] == 'n_official_family_nodes')]['value'].iloc[0])):,}"
                  " official; the official row runs on family nodes only.", ""]
    lines += ["## Inputs", "",
              f"- Pre-registration (D-08): rule table md5 `{ctx['stamps']['rule_md5']}`, null md5 `{ctx['stamps']['null_md5']}`, group table md5 "
              f"`{ctx['stamps']['groups_md5']}`.",
              f"- Outside tables: popularity fetched {ctx['stamps']['fetch_first']} to {ctx['stamps']['fetch_last']} UTC; outside md5 "
              f"`{ctx['stamps']['outside_md5']}`, size md5 `{ctx['stamps']['size_md5']}`; official list md5 `{ctx['stamps']['official_md5']}`; "
              f"date supplement md5 `{ctx['stamps']['supplement_md5']}`.",
              f"- Window: {ctx['stamps']['window_start']} to {ctx['stamps']['window_end']} (UTC); {ctx['reps']:,} bootstrap replicates "
              f"(streams ('{STAGE}', version, set, r)).",
              f"- Run state: {'provisional' if provisional else 'final (provisional: False)'}.", "", "## Run", "",
              "`python rq2_growth/fitness_outside.py --max-workers 3` (after the rule table, the null and the group table are committed; "
              "the real run is plan 06-09).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates per set and measure (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a --versions subset or fewer replicates")
    ap.add_argument("--rule", type=Path, default=None, help="rule table (default: results/rq2/fitness_rule.csv)")
    ap.add_argument("--groups", type=Path, default=None, help="frozen group table (default: rq2_growth/external/groups.parquet)")
    ap.add_argument("--null", type=Path, default=None, help="the null the rule was set from (default: results/rq2/fitness_null.csv)")
    ap.add_argument("--outside", type=Path, default=outside.OUTSIDE_PARQUET, help="frozen outside measures (default: rq2_growth/external/)")
    ap.add_argument("--size", type=Path, default=outside.SIZE_PARQUET, help="frozen size table (default: rq2_growth/external/)")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV, help="frozen official list (default: rq2_growth/external/)")
    args = ap.parse_args()
    for name in ("reps", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")

    # (a) D-08: the pre-registration is complete before any eta of the real network is computed
    try:
        pre = fitness_real.preflight(args.rule, args.groups, args.null)
    except fitness_real.PreflightError as e:
        print(f"error: refused by the pre-registration order (D-08): {e}", file=sys.stderr)
        return EXIT_REFUSED
    partial = set(args.versions) != set(load.VERSIONS)
    if (partial or args.reps < bootstrap.N_BOOT) and not args.provisional:
        print(f"error: a --versions subset or fewer than {bootstrap.N_BOOT} replicates would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (b) the frozen inputs, md5-checked before anything is computed
    try:
        official_df, official_md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        outside_df, outside_md5 = outside.read_frozen(args.outside, outside.OUTSIDE_COLUMNS)
        size_df, size_md5 = outside.read_frozen(args.size, outside.SIZE_COLUMNS)
        supplement = supplement_md5()
        window = outside.fetch_window(outside_df)
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    print(f"note: window {iso(start)} to {iso(end)}; {args.reps} bootstrap replicates{' (provisional)' if args.provisional else ''}; "
          f"rule md5 {pre['rule_md5']}", flush=True)

    # (c) one task per version; results are collected by key and assembled in order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "official": official_df,
                                             "outside": outside_df, "size": size_df}) for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}",
                  flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the tables, the figure and the note
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, bool(args.provisional))
    stamps = {"rule_md5": pre["rule_md5"], "null_md5": pre["null_md5"], "groups_md5": pre["groups_md5"], "outside_md5": outside_md5,
              "size_md5": size_md5, "official_md5": official_md5, "supplement_md5": supplement, "window_start": iso(start),
              "window_end": iso(end), "fetch_first": window["first"], "fetch_last": window["last"]}
    rows = [("", "", "", name, value) for name, value in (
        ("reps", args.reps), ("provisional", bool(args.provisional)), ("min_hits", 10), ("window_start", stamps["window_start"]),
        ("window_end", stamps["window_end"]), ("fetch_first", window["first"]), ("fetch_last", window["last"]),
        ("fetch_span_days", window["span_days"]), ("rule_md5", pre["rule_md5"]), ("null_md5", pre["null_md5"]),
        ("groups_md5", pre["groups_md5"]), ("outside_md5", outside_md5), ("size_md5", size_md5), ("official_md5", official_md5),
        ("supplement_md5", supplement))]
    for v in versions:
        rows += results[v]["numbers"]
    rows += number_rows(table)
    numbers_df = numbers_frame([(STAGE, *row) for row in rows])
    print(f"wrote {load.save_table(table, 'fitness_outside', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_fitness_outside', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(forest_figure(table, versions), 'fitness_outside_forest', RQ)}")
    ctx = {"table": table, "numbers": numbers_df, "versions": versions, "reps": args.reps, "stamps": stamps}
    print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'fitness_outside.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
