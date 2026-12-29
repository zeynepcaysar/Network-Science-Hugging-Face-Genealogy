"""RQ2 sensitivity stage: the one robustness table next to the headline kernel (KERN-08, SC4; D-15 to D-19).

Run:   python rq2_growth/kernel_sensitivity.py [--versions full no_swarm quant_collapsed] [--runs undated_excluded ...]
                                              [--reps-sens 200] [--max-workers 1] [--provisional] [--official CSV]
       (after: python rq2_growth/kernel_families.py, whose params_{version}.csv files supply the reference rows). A --versions or
       --runs subset, or fewer than 200 replicates, needs --provisional (D-07): the run then marks every new row provisional and
       exits 2 without it.
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default), the
       frozen official list (md5-checked by rq2lib.official.read_official first, as in the other stages) and the params_{version}.csv
       files of kernel_families.py, read only through rq2lib.params.read_params. The stage exits 1 with an error naming
       kernel_families.py when a params file is missing, was made with another official list or another window.
Steps: per version the pooled four-family net and the whole net, each fitted exactly as the headline stage does (the headline fit
       A_k = (k + a)^beta on the degrees up to k_trunc, two-way cluster bootstrap of rq2lib.bootstrap) with one change per run, at
       --reps-sens replicates (default 200, rough limits, D-07):
       three KERN-08 runs over the whole grid (four families, pooled, the four matched bases on base_25m, the whole network; all
       parents and community):
         undated_excluded            parents still undated after the date supplement leave hits and exposure;
         swarm_months_excluded       the calendar months 2024-08, 2024-09 and 2024-10 (UTC) leave hits and exposure;
         dedupe_uploader_parent_day  D-17: k still counts all children; only the hits are deduped: of each (child uploader, parent,
                                     UTC day = t // 86400) group of counted hits the one first in the documented event order
                                     (t, child id, parent id) is kept; the exposure is unchanged;
       the merges run over the four families and pooled (D-19):
         merges_excluded             merge edges leave the hits only; k still counts them and the exposure is unchanged;
       and the pooled-only runs (D-15, D-16, D-18; pooled, all parents and community):
         k_ge_1                      no Pi(0): cells with k = 0 are dropped (fit k_ge_1);
         window_2024_01              months before 2024-01 leave hits and exposure, degrees still count every earlier child;
         start_of_month_degree       k fixed at the parent's degree at each month start (the naive degree clock, Pitfall 2);
         half_month                  the normalising factor per half month: each calendar month split at 00:00 UTC on day 16
                                     (D-15's "fortnight" and D-18's "half-month" are this one run, research Open Question 3);
         quarter                     the normalising factor per calendar quarter;
         min_parents_10, _100        the thin-class cut-off MIN_PARENTS 10 and 100 instead of 30 (k_trunc moves with it).
       The date supplement is not varied here (D-15's v1-dates and placeholder-date runs were dropped, WR-06): on the frozen data it
       dates no node of the four-family net, so there a run without it, or with the Hub placeholder taken as a date, gives the
       headline rows cell for cell, and neither run exists on the whole net. The number of nodes the supplement dates is counted per
       net, by default and with the placeholder taken as a date (n_supplement_dated_nodes and n_supplement_dated_nodes_placeholder in the
       numbers file), and the note states the claim only when both are 0 (IN-02).
       The reference rows are the headline and all-k rows of params_{version}.csv for every group, series and window of the grid
       (family window, base_25m for the bases; the lifetime rows are not part of the grid). Every sensitivity row on one net shares
       the replicate weights of the headline row of the same version (labels ('kernel_boot', version, net_key, r)), so the
       differences delta_beta are paired: each task also refits the unmasked headline row of every group it covers on the same
       replicates (reference_betas), and delta_beta_lo and delta_beta_hi are the 2.5% and 97.5% percentiles of beta_run[r] minus
       beta_headline[r] over the replicates where both betas are finite (an unconverged replicate stays, as in the limits of beta;
       a failed one drops its pair, IN-02). A shift is detectable when that interval excludes 0 and material when, in addition,
       |delta_beta| is at least MATERIAL_SHARE of the half-width of the headline interval of the same row (WR-02: the replicates of
       a run and of the headline share nearly all their data, so the paired interval is narrow and a shift of 1e-3 excludes 0); the
       note counts both and calls a run moved only when its shift is material. Nothing here is a headline: the headline reads no_swarm per D-02 and sits in params.
Output (results/rq2/, HFG_RESULTS replaces results/): kernel_sensitivity.csv (the one table: params.PARAM_COLUMNS with is_primary
       False, then run, hits_removed, hits_removed_share, delta_beta, delta_beta_lo, delta_beta_hi, reference_n_boot; versions in
       load.VERSIONS order, rows in the fixed run / group / series order; every row carries edge_use_share, every run its hits removed against the all-k
       reference row of the same group and series: negative when a run has more hits; 0 for the reference rows),
       kernel_sensitivity_start_of_month.png (pooled event-time against start-of-month Pi(k), the method-section illustration),
       kernel_sensitivity_beta.png (pooled beta with its limits per run), numbers_kernel_sensitivity.csv and kernel_sensitivity.md
       (a complete run only). Written only through load.save_table and load.save_fig; floats carry 8 significant digits and no
       file holds a date or time of the run, so a rerun gives the same bytes, whatever --max-workers is.
Coverage: three versions; every run of the grid above; all parents and community.
Runtime and memory: one task per (version, net, run group) in its own worker process (max_tasks_per_child=1); about 0.1 s per row
       and replicate on the pooled net, so a pooled version takes about 30 minutes single process (the headline refit of the paired
       differences adds one row per group and series to every task, so a grid task takes up to twice as long); a task needs a few GB.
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

STAGE = "kernel_sensitivity"
RQ = "rq2"
NET_KEY_POOLED = families.NET_KEY_POOLED  # the stream labels of the headline stage: every run shares its replicate weights
NET_KEY_WHOLE = families.NET_KEY_WHOLE
SERIES_RUN = families.SERIES_RUN
REFERENCE_RUNS = ("headline", "all_k")  # the rows read from params_{version}.csv
RUNS_GRID = ("undated_excluded", "swarm_months_excluded", "dedupe_uploader_parent_day")  # KERN-08, D-15: the whole grid
RUNS_FAMILY = ("merges_excluded",)  # D-19: the family grid
RUNS_POOLED = ("k_ge_1", "window_2024_01", "start_of_month_degree", "half_month", "quarter",
               "min_parents_10", "min_parents_100")  # D-15, D-16, D-18: the pooled kernel only
RUN_CHOICES = RUNS_GRID + RUNS_FAMILY + RUNS_POOLED
RUN_ORDER = REFERENCE_RUNS + RUN_CHOICES
BASE_GROUPS = tuple("base:" + label for label in params.BASE_LABELS)
FAMILY_GROUPS = params.FAMILIES + ("pooled",)
GRID_GROUPS = FAMILY_GROUPS + BASE_GROUPS + ("whole",)
MAIN_CTX_POOLED_RUNS = RUNS_FAMILY + ("k_ge_1", "window_2024_01", "min_parents_10", "min_parents_100")  # one context, one bootstrap pass
OTHER_CTX_RUNS = ("start_of_month_degree", "half_month", "quarter")  # each builds its own context
MIN_PARENTS_OF = {"min_parents_10": 10, "min_parents_100": 100}
PERIOD_OF = {"half_month": "half_month", "quarter": "quarter"}
MATERIAL_SHARE = 0.25  # a shift of beta is material when |delta_beta| is at least this share of the half-width of the headline 95% interval of the row (WR-02)
OUTPUTS = ("kernel_sensitivity.csv", "kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png",
           "numbers_kernel_sensitivity.csv", "kernel_sensitivity.md")
EXTRA_COLUMNS = params.SENSITIVITY_EXTRA
TABLE_COLUMNS = tuple(params.PARAM_COLUMNS) + EXTRA_COLUMNS
SOM_COLORS = (("event_time", figure.POOLED_COLOR, True, 1.6, "event-time degree (headline)"),
              ("start_of_month", "#D55E00", False, 1.2, "start-of-month degree"))


def window_of(group):
    """The window label of a group in the grid: base_25m for a matched base, else family."""
    return "base_25m" if group.startswith("base:") else "family"


def month_start_of(text):
    """Epoch seconds of 00:00 UTC on the first of the month 'YYYY-MM'."""
    return int(np.datetime64(text, "M").astype("datetime64[s]").astype(np.int64))


# ---------------------------------------------------------------- rows of one context
def make_entry(unit, series, flags, **options):
    """The entry of one row: a unit (group, node mask or None, window label, month mask or None, (start, end)) and a series.

    Keys: group, series, window, node_mask (the series pool inside the group), month_mask, hit_mask, k_min (1 for the whole net,
    D-03), min_parents, fit (headline unless a run says otherwise), dates, start, end and run (None: fit_rows' default). options
    replace any of them; an unknown option is a ValueError.
    """
    group, base_mask, window, month_mask, span = unit
    entry = {"group": group, "series": series, "window": window, "node_mask": groups.series_mask(flags, series, base_mask),
             "month_mask": month_mask, "hit_mask": None, "k_min": 1 if group == "whole" else 0, "min_parents": bins.MIN_PARENTS,
             "fit": "headline", "dates": families.DATES, "start": span[0], "end": span[1], "run": None}
    unknown = sorted(set(options) - set(entry))
    if unknown:
        raise ValueError(f"unknown entry option(s) {unknown}")
    entry.update(options)
    return entry


def entry_data(ctx, e):
    """The bootstrap.row_data of one entry on a context."""
    return bootstrap.row_data(ctx, truncate=True, node_mask=families.all_true_to_none(e["node_mask"]), hit_mask=e["hit_mask"],
                              month_mask=e["month_mask"], k_min=e["k_min"], min_parents=e["min_parents"])


def paired_delta(beta_run, beta_ref):
    """(lo, hi): 2.5% and 97.5% percentiles of beta_run[r] - beta_ref[r] over the replicates where both betas are finite.

    The pairs share the replicate weights. A replicate whose fit failed in either row (NaN beta, no usable hits) drops its pair; an
    unconverged but finite replicate stays, as in bootstrap.summarise. (NaN, NaN) when no pair is left. IN-02.
    """
    diff = np.asarray(beta_run, np.float64) - np.asarray(beta_ref, np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(diff, [100 * (1 - bootstrap.CI_LEVEL) / 2, 100 * (1 + bootstrap.CI_LEVEL) / 2], method="linear")
    return float(lo), float(hi)


def reference_betas(ctx, units, flags, reps):
    """{(group, series, window): replicate betas} of the unmasked headline row of every unit and series, on the weights of ctx.

    These are the replicates the headline row of kernel_families.py has for its first reps replicates (same labels, same fit), the
    reference of every paired difference of a task. NaN where a replicate has no fit.
    """
    entries = [make_entry(unit, series, flags) for unit in units for series in SERIES_RUN]
    rds = [entry_data(ctx, e) for e in entries]
    boots = bootstrap.run(ctx, rds, reps)
    return {(e["group"], e["series"], e["window"]): np.asarray(boot["beta"], np.float64) for e, boot in zip(entries, boots)}


def fit_rows(ctx, run_name, entries, reps, version, stamps, with_bins=False, ref=None):
    """Fit and bootstrap every entry on one context: a list of {"run", "row", "events", "bins", "delta"} in the order of entries.

    row is the dict of every PARAM_COLUMNS name (is_primary False, the entry's fit and dates); events counts every hit of the row
    before the k_trunc cut (the quantity hits_removed is measured on); bins is the class table of the row when with_bins, else None;
    delta is (delta_beta_lo, delta_beta_hi), the paired limits against ref[(group, series, window)] (reference_betas), NaN without ref.
    One bootstrap.run covers all rows, so they share the weights of every replicate (D-05); an entry's own run replaces run_name.
    """
    rds = [entry_data(ctx, e) for e in entries]
    boots = bootstrap.run(ctx, rds, reps)
    out = []
    for e, rd, boot in zip(entries, rds, boots):
        stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
        delta = (float("nan"), float("nan")) if ref is None else paired_delta(boot["beta"], ref[(e["group"], e["series"], e["window"])])
        row = families.param_row(version, e, e["fit"], rd, stats, stamps)
        row.update({"dates": e["dates"], "is_primary": False})
        name = e["run"] or run_name
        frame = None
        if with_bins:
            frame = bootstrap.class_summary(rd, boot)
            frame.insert(0, "version", version)
        out.append({"run": name, "row": row, "events": int(rd["cells"]["hits"].sum()), "bins": frame, "delta": delta})
        print(f"note: {version} {name} {e['group']} {e['series']}: beta = {stats['beta']:.4g} [{stats['beta_lo']:.4g}, "
              f"{stats['beta_hi']:.4g}], k_trunc = {rd['k_trunc']}, {rd['n_hits']:,} hits, "
              f"{stats['n_boot_failed']} failed and {stats['n_boot_unconverged']} unconverged replicates"
              f"{', ' + rd['fit_note'] if rd['fit_note'] else ''}", flush=True)
    return out


def units_for(run_name, units):
    """The groups a run covers: the whole grid, the family grid (families and pooled) or the pooled kernel only."""
    if run_name in RUNS_GRID:
        return list(units)
    if run_name in RUNS_FAMILY:
        return [u for u in units if u[0] in FAMILY_GROUPS]
    return [u for u in units if u[0] == "pooled"]


def main_entries(run_names, units, flags, ctx, net, supplied):
    """The entries of the runs that use the headline context (supplement dates, calendar months), one list for all of them."""
    entries = []
    dated = groups.undated_node_mask(supplied)
    swarm_keep = groups.swarm_month_mask(ctx["months"])
    late_keep = groups.window_start_mask(ctx["months"])
    late_start = month_start_of(groups.WINDOW_START_LATE)
    cache = {}
    for run_name in run_names:
        for unit in units_for(run_name, units):
            for series in SERIES_RUN:
                e = make_entry(unit, series, flags, run=run_name)
                if run_name == "undated_excluded":
                    e["node_mask"] = e["node_mask"] & dated
                elif run_name == "swarm_months_excluded":
                    e["month_mask"] = swarm_keep if e["month_mask"] is None else swarm_keep & e["month_mask"]
                elif run_name == "dedupe_uploader_parent_day":
                    if "dedupe" not in cache:
                        cache["dedupe"] = groups.dedupe_hit_mask(ctx, net)
                    e["hit_mask"] = cache["dedupe"]
                elif run_name == "merges_excluded":
                    e["hit_mask"] = groups.merge_hit_mask(ctx)
                elif run_name == "k_ge_1":
                    e["k_min"], e["fit"] = 1, "k_ge_1"
                elif run_name == "window_2024_01":
                    e["month_mask"] = late_keep if e["month_mask"] is None else late_keep & e["month_mask"]  # as swarm_months_excluded
                    e["start"] = max(e["start"], late_start)
                elif run_name in MIN_PARENTS_OF:
                    e["min_parents"] = MIN_PARENTS_OF[run_name]
                else:
                    raise ValueError(f"{run_name} does not run on the headline context")
                entries.append(e)
    return entries


def other_context(run_name, net, rep, start, end, months, bounds, version):
    """(context, dates label) of a run that changes the exposure pieces: start-of-month degrees and the normalising periods."""
    key = NET_KEY_POOLED
    if run_name == "start_of_month_degree":
        pieces = exposure.start_of_month_pieces(net, rep, bounds, months)
        return bootstrap.net_context(net, rep, bounds, months, version, key, pieces=pieces), families.DATES
    labels, period = exposure.period_bounds(start, end, PERIOD_OF[run_name])
    pieces = exposure.kernel_pieces(net, rep, period, labels)
    return bootstrap.net_context(net, rep, period, labels, version, key, pieces=pieces), families.DATES


# ---------------------------------------------------------------- tasks (one worker process each)
def pooled_units(net, rep, bounds, months, window, with_bases):
    """The group units of the pooled net: (group, node mask or None, window label, month mask or None, (start, end))."""
    start, end = window
    units = [(family, groups.family_mask(net, family), "family", None, (start, end)) for family in params.FAMILIES]
    units.append(("pooled", None, "family", None, (start, end)))
    if with_bases:
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], "base_25m", groups.month_mask(months, bounds, *span), span))
    return units


def net_numbers(version, group, net, ctx, supplied):
    """The numbers-file rows that describe one net of a version: nodes, edges, counted hits, undated nodes, uploaders, and the nodes
    the date supplement dates (supplied differs from the v1 seconds exactly there), by default and with the Hub placeholder date
    taken as a date (the second count is the one a placeholder_date run would change, IN-02)."""
    v1 = np.asarray(net.node_sec, np.int64)
    as_date = np.asarray(load.supplement_sec(net, placeholder="date"), np.int64)
    return [(version, group, "", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("n_counted_hits", len(ctx["hit_edge"])),
        ("n_undated_nodes", int((~groups.undated_node_mask(supplied)).sum())),
        ("n_supplement_dated_nodes", int((np.asarray(supplied, np.int64) != v1).sum())),
        ("n_supplement_dated_nodes_placeholder", int((as_date != v1).sum())),
        ("n_uploaders", ctx["n_uploaders"]))]


def pooled_task(spec):
    """The runs of spec on the pooled four-family net of one version."""
    version, start, end, wanted = spec["version"], spec["start"], spec["end"], spec["runs"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {families.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    supplied = load.supplement_sec(net)
    rep = events.replay(net, start, end, node_sec=supplied)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY_POOLED)
    flags = groups.official_flags(net, spec["official"])
    units = pooled_units(net, rep, bounds, months, (start, end), any(r in RUNS_GRID for r in wanted))
    numbers = net_numbers(version, "pooled", net, ctx, supplied)
    reps, stamps = spec["reps_sens"], spec["stamps"]
    rows, som = [], []
    main_runs = [r for r in wanted if r in RUNS_GRID or r in MAIN_CTX_POOLED_RUNS]
    covered = {u[0] for r in wanted for u in units_for(r, units)}  # the groups any run of this task touches
    ref = reference_betas(ctx, [u for u in units if u[0] in covered], flags, reps)  # the paired differences are against these
    if main_runs:
        rows += fit_rows(ctx, main_runs[0], main_entries(main_runs, units, flags, ctx, net, supplied), reps, version, stamps, ref=ref)
    pooled_unit = next(u for u in units if u[0] == "pooled")
    for run_name in (r for r in wanted if r in OTHER_CTX_RUNS):
        if run_name == "start_of_month_degree":  # the event-time Pi(k) next to it, on the same replicate weights (the figure)
            event = fit_rows(ctx, "event_time", [make_entry(pooled_unit, "all", flags)], reps, version, stamps, with_bins=True)[0]
            som.append(event["bins"].assign(kind="event_time"))
        other, dates = other_context(run_name, net, rep, start, end, months, bounds, version)
        entries = [make_entry(pooled_unit, series, flags, run=run_name, dates=dates) for series in SERIES_RUN]
        done = fit_rows(other, run_name, entries, reps, version, stamps, with_bins=run_name == "start_of_month_degree", ref=ref)
        rows += done
        if run_name == "start_of_month_degree":
            som.append(done[0]["bins"].assign(kind="start_of_month"))
        del other
        gc.collect()
    return {"rows": rows, "som": som, "numbers": numbers}


def whole_task(spec):
    """The grid runs of spec on the whole net of one version, on degrees k >= 1 (D-03), delayed non-family roots kept."""
    version, start, end = spec["version"], spec["whole_start"], spec["end"]
    net = load.load_net(version)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the whole-network window start {families.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    supplied = load.supplement_sec(net)
    node_sec, n_reset = groups.whole_node_sec(net, supplied)  # the pool rule; the undated mask reads the supplemented seconds
    rep = events.replay(net, start, end, node_sec=node_sec)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY_WHOLE)
    flags = groups.official_flags(net, spec["official"])
    units = [("whole", None, "family", None, (start, end))]
    numbers = net_numbers(version, "whole", net, ctx, supplied) + [(version, "whole", "", "n_nonfamily_roots_kept_delayed", n_reset)]
    ref = reference_betas(ctx, units, flags, spec["reps_sens"])
    rows = fit_rows(ctx, spec["runs"][0], main_entries(list(spec["runs"]), units, flags, ctx, net, supplied), spec["reps_sens"],
                    version, spec["stamps"], ref=ref)
    return {"rows": rows, "som": [], "numbers": numbers}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = pooled_task(spec) if spec["net_key"] == NET_KEY_POOLED else whole_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = families.peak_memory_mb()
    return out


def task_keys(versions, runs):
    """[(version, net_key, runs tuple)]: every grid run alone on the pooled net (they are the long ones), the other main-context
    and period runs together, and all grid runs together on the whole net."""
    keys = []
    for version in versions:
        keys += [(version, NET_KEY_POOLED, (run_name,)) for run_name in RUNS_GRID if run_name in runs]
        rest = tuple(r for r in RUN_CHOICES if r not in RUNS_GRID and r in runs)
        if rest:
            keys.append((version, NET_KEY_POOLED, rest))
        whole = tuple(r for r in RUNS_GRID if r in runs)
        if whole:
            keys.append((version, NET_KEY_WHOLE, whole))
    return keys


# ---------------------------------------------------------------- the table
def reference_records(version, frame):
    """The headline and all-k rows of params_{version}.csv for every group, series and window of the grid, as dicts (typed frame in).

    Each dict has every PARAM_COLUMNS name with is_primary False and a run key (headline or all_k). KeyError naming the row when a
    row of the grid is missing.
    """
    records = []
    for run_name in REFERENCE_RUNS:
        for group in GRID_GROUPS:
            for series in SERIES_RUN:
                rows = frame[(frame["group"] == group) & (frame["series"] == series) & (frame["window"] == window_of(group))
                             & (frame["fit"] == run_name)]
                if len(rows) != 1:
                    raise KeyError(f"params_{version}.csv has {len(rows)} rows for {group} {series} {window_of(group)} {run_name}")
                record = {c: (None if pd.isna(v) else v) for c, v in rows.iloc[0].items()}
                record.update(is_primary=False, run=run_name)
                records.append(record)
    return records


def window_mismatches(reference, sens_rows):
    """'run group series' of every sensitivity row whose window differs from the headline reference row it is paired with.

    window_2024_01 starts at the later of the reference start and WINDOW_START_LATE; every other run keeps the reference window
    (the stamps are ISO strings of one format, so they compare as text).
    """
    ref = {(r["group"], r["series"], r["window"]): r for r in reference if r["run"] == "headline"}
    late = families.iso(month_start_of(groups.WINDOW_START_LATE))
    bad = []
    for item in sens_rows:
        row = item["row"]
        r = ref[(row["group"], row["series"], row["window"])]
        start = max(r["window_start"], late) if item["run"] == "window_2024_01" else r["window_start"]
        if (row["window_start"], row["window_end"]) != (start, r["window_end"]):
            bad.append(f"{item['run']} {row['group']} {row['series']}")
    return bad


def version_table(version, reference, sens_rows):
    """The rows of one version in the fixed order, typed: PARAM_COLUMNS, run, hits_removed, hits_removed_share, delta_beta_lo and _hi
    (delta_beta itself is added by add_delta_beta) and reference_n_boot.

    The headline reference row differs from itself by 0 on every replicate, so its limits are 0 and 0; the all-k reference row has
    no replicates in this stage and has no limits (it is a reference, not a run).
    """
    keyed = lambda r: (r["group"], r["series"], r["window"])
    baseline = {keyed(r): int(r["n_hits"]) for r in reference if r["run"] == "all_k"}
    head_boot = {keyed(r): int(r["n_boot"]) for r in reference if r["run"] == "headline"}
    records = []
    for r in reference:
        zero = 0.0 if r["run"] == "headline" else float("nan")
        records.append({**r, "hits_removed": 0, "hits_removed_share": 0.0, "reference_n_boot": head_boot[keyed(r)],
                        "delta_beta_lo": zero, "delta_beta_hi": zero})
    for item in sens_rows:
        row = dict(item["row"])
        base = baseline[keyed(row)]
        removed = base - item["events"]
        records.append({**row, "run": item["run"], "hits_removed": removed,
                        "hits_removed_share": removed / base if base else float("nan"), "reference_n_boot": head_boot[keyed(row)],
                        "delta_beta_lo": item["delta"][0], "delta_beta_hi": item["delta"][1]})
    parts = []
    for run_name in RUN_ORDER:
        sub = [r for r in records if r["run"] == run_name]
        if not sub:
            continue
        frame = params.params_frame([{c: r[c] for c in params.PARAM_COLUMNS} for r in sub])
        extra = {keyed(r): r for r in sub}
        keys = list(zip(frame["group"], frame["series"], frame["window"]))
        frame["run"] = run_name
        frame["hits_removed"] = pd.array([int(extra[k]["hits_removed"]) for k in keys], dtype="Int64")
        frame["hits_removed_share"] = [float(extra[k]["hits_removed_share"]) for k in keys]
        frame["delta_beta_lo"] = [float(extra[k]["delta_beta_lo"]) for k in keys]
        frame["delta_beta_hi"] = [float(extra[k]["delta_beta_hi"]) for k in keys]
        frame["reference_n_boot"] = pd.array([int(extra[k]["reference_n_boot"]) for k in keys], dtype="Int64")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def add_delta_beta(frame):
    """delta_beta = beta minus the beta of the headline row of the same version, group, series and window (NaN when either is missing)."""
    head = frame[frame["run"] == "headline"].set_index(["version", "group", "series", "window"])["beta"]
    index = pd.MultiIndex.from_frame(frame[["version", "group", "series", "window"]])
    frame["delta_beta"] = frame["beta"].to_numpy(np.float64) - head.reindex(index).to_numpy(np.float64)
    return frame[list(TABLE_COLUMNS)]


def table_numbers(frame, versions):
    """The numbers-file rows quoted from the table: per pooled row the share of edges used and beta; per masked run the hits removed;
    per run the largest absolute delta_beta of any row."""
    out = []
    for version in versions:
        sub = frame[frame["version"] == version]
        for run_name in RUN_ORDER:
            for series in SERIES_RUN:
                rows = sub[(sub["run"] == run_name) & (sub["group"] == "pooled") & (sub["series"] == series)]
                if len(rows) != 1:
                    continue
                row = rows.iloc[0]
                out += [(version, "pooled", series, f"{run_name}_{name}", row[name])
                        for name in ("edge_use_share", "beta", "beta_lo", "beta_hi", "delta_beta", "delta_beta_lo", "delta_beta_hi")]
                if run_name not in REFERENCE_RUNS:
                    out += [(version, "pooled", series, f"{run_name}_{name}", row[name]) for name in ("hits_removed", "hits_removed_share")]
        for run_name in RUN_CHOICES:
            rows = sub[sub["run"] == run_name]
            size = rows["delta_beta"].abs()
            if size.notna().any():
                top = rows.loc[size.idxmax()]
                out += [(version, "", "", f"{run_name}_max_abs_delta_beta", float(size.max())),
                        (version, "", "", f"{run_name}_max_abs_delta_beta_row", f"{top['group']}/{top['series']}")]
            else:
                out.append((version, "", "", f"{run_name}_max_abs_delta_beta", float("nan")))
    return out


# ---------------------------------------------------------------- the figures
START_CAPTION = (
    "Pooled four families, all parents. Filled grey: event-time degree, the headline definition (k = the children a parent had "
    "before the event). Open orange: start-of-month degree (k = the children it had at the start of the month, the same for every "
    "event of that month). The intervals in the legend are 95% percentile limits of the two-way cluster bootstrap: the "
    "event-time limits are those of the headline row; the start-of-month limits come from {n_boot} replicates on the same weights. "
    f"Classes with fewer than {bins.MIN_PARENTS} distinct parents are thin: small open grey markers. beta is from the truncated fit.")


def start_of_month_figure(som, table, versions, n_boot):
    """One panel per version: Pi(k)/Pi(1) of the pooled all-parents row under event-time and start-of-month degrees, with both fits."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, len(versions), sharex=True, sharey=True, figsize=(4.4 * len(versions) + 0.6, 5.0), squeeze=False)
    k_top = 10.0
    for ax, version in zip(axes[0], versions):
        handles = []
        for kind, color, filled, width, text in SOM_COLORS:
            sel = som[(som["version"] == version) & (som["kind"] == kind)]
            run_name = "headline" if kind == "event_time" else "start_of_month_degree"
            fit = families.select(table, version=version, run=run_name, group="pooled", series="all")
            fit_row = fit.iloc[0] if len(fit) else None
            handles.append(figure.kernel_panel(ax, sel, fit_row, color, filled, families.beta_label(text, fit_row), width))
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
    fig.text(0.01, 0.005, START_CAPTION.format(n_boot=n_boot), fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    return fig


BETA_CAPTION = (
    "Pooled four families. Filled markers: all parents; open markers: community parents (official parents removed). Bars are 95% "
    "percentile limits of the two-way cluster bootstrap: the two reference rows (headline, all_k) use the headline replicates, every "
    "sensitivity row {n_boot} replicates (rough). The dashed line and the band are the headline row of all parents. Rows without a fit "
    "are not drawn. beta is from the truncated fit; the all_k row is not truncated and k_ge_1 has no Pi(0).")


def beta_figure(table, versions, n_boot):
    """One panel per version: the pooled beta with its limits for every run, all parents and community; the headline row is marked."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.6 * len(versions) + 2.2, 6.6), squeeze=False)
    runs = [r for r in RUN_ORDER if (table["run"] == r).any()]
    ys = {r: len(runs) - i for i, r in enumerate(runs)}
    offsets = {"all": 0.17, "community": -0.17}
    for ax, version in zip(axes[0], versions):
        sub = table[(table["version"] == version) & (table["group"] == "pooled")]
        head = sub[(sub["run"] == "headline") & (sub["series"] == "all")]
        if len(head) and np.isfinite(float(head["beta"].iloc[0])) and np.isfinite(float(head["beta_lo"].iloc[0])):
            row = head.iloc[0]
            ax.axvspan(float(row["beta_lo"]), float(row["beta_hi"]), color="#DDDDDD", zorder=0)
            ax.axvline(float(row["beta"]), color="#555555", linestyle="--", linewidth=1.0, zorder=1)
        for series, filled in (("all", True), ("community", False)):
            for run_name in runs:
                rows = sub[(sub["run"] == run_name) & (sub["series"] == series)]
                if not len(rows) or not np.isfinite(float(rows["beta"].iloc[0])):
                    continue
                row = rows.iloc[0]
                beta, lo, hi = float(row["beta"]), float(row["beta_lo"]), float(row["beta_hi"])
                color = "#D55E00" if run_name == "headline" else figure.POOLED_COLOR
                marker = "D" if run_name == "headline" else "o"
                xerr = [[max(beta - lo, 0.0)], [max(hi - beta, 0.0)]] if np.isfinite(lo) and np.isfinite(hi) else None
                ax.errorbar([beta], [ys[run_name] + offsets[series]], xerr=xerr, fmt=marker, color=color, markersize=4.5,
                            markerfacecolor=color if filled else "none", linewidth=1.0, capsize=2)
        ax.set_yticks([ys[r] for r in runs])
        ax.set_yticklabels(runs, fontsize=7)
        ax.set_title(version)
        ax.set_xlabel("beta (95% limits)")
        ax.grid(axis="x", linewidth=0.3)
    fig.text(0.01, 0.005, BETA_CAPTION.format(n_boot=n_boot), fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ---------------------------------------------------------------- the generated note
RUN_TEXT = {
    "headline": "the headline row of params_{version}.csv (1,000 replicates in a final run), the reference all the runs are measured against",
    "all_k": "the all-k row of params_{version}.csv: the same fit on every degree, no truncation at k_trunc (D-01)",
    "undated_excluded": "KERN-08: parents that are still undated after the date supplement leave hits and exposure",
    "swarm_months_excluded": "KERN-08: the calendar months 2024-08, 2024-09 and 2024-10 (UTC) leave hits and exposure",
    "dedupe_uploader_parent_day": "KERN-08, D-17: k still counts all children; only the hits are deduped: of each (uploader, parent, UTC day) "
                                  "group of counted hits the one first in the documented event order (t, child id, parent id) is kept and "
                                  "the others are removed from the hit counts; the exposure is unchanged",
    "merges_excluded": "D-19: merge edges are removed from the hits only; k still counts them and the exposure is unchanged",
    "k_ge_1": "D-15: cells with k = 0 are dropped, so there is no Pi(0) (fit k_ge_1)",
    "window_2024_01": "D-16: months before 2024-01 leave hits and exposure; degrees still count all earlier children",
    "start_of_month_degree": "D-16: k is fixed at the parent's degree at the start of each month, the naive degree clock (Pitfall 2)",
    "half_month": "D-15 and D-18: the normalising factor per half month, each calendar month split at 00:00 UTC on day 16 (D-15's "
                  "'fortnight' and D-18's 'half-month' are this one run)",
    "quarter": "D-18: the normalising factor per calendar quarter",
    "min_parents_10": "D-15: MIN_PARENTS 10 instead of 30, so the thin-class cut-off and k_trunc move",
    "min_parents_100": "D-15: MIN_PARENTS 100 instead of 30, so the thin-class cut-off and k_trunc move",
}
CAVEAT_TEMPLATES = {
    "replicates": "Replicates (D-07): the sensitivity rows use {n_boot_sens} bootstrap replicates (rough percentile limits); the reference rows "
                  "keep the replicates of the headline stage ({n_boot_ref}). delta_beta is the point beta minus the headline point beta; "
                  "delta_beta_lo and delta_beta_hi are the 2.5% and 97.5% percentiles of the paired difference beta_run[r] - "
                  "beta_headline[r] over the replicates r, both fits on the same replicate weights; a replicate where either fit failed "
                  "drops its pair and an unconverged one stays, as in the limits of beta; the limits are rough at {n_boot_sens} "
                  "replicates. A shift is detectable when that interval excludes 0, and material when in addition |delta_beta| is at "
                  "least {material_share} of the half-width of the headline interval of the same row (a floor chosen by this project, "
                  "MATERIAL_SHARE): the run and the headline share nearly all their data, so the paired interval is narrow and a "
                  "very small consistent shift is detectable. A run counts as moved only when its shift is material.",
    "removed": "hits_removed is the number of hits of the row's pool in the all-k reference row minus the hits of the run, before the "
               "k_trunc cut (negative when a run has more hits); hits_removed_share is its ratio to the reference hits. edge_use_share is "
               "n_hits / n_edges_pool of the row.",
    "wording": "Wording: results are what the data are consistent with under this model, not statements about why models gain children; "
               "a sensitivity row with a material shift of beta shows how much the headline depends on that choice, nothing more; a "
               "detectable shift below the floor shows only that the two fits are not identical.",
}


def pooled_row(frame, version, run_name, series):
    """The pooled row of a (version, run, series); KeyError when it is missing or not unique."""
    return families.pick(frame, version=version, run=run_name, group="pooled", series=series)


def excludes_zero(row):
    """True when the paired interval [delta_beta_lo, delta_beta_hi] of a row is finite and does not contain 0 (the run moved beta)."""
    lo, hi = float(row["delta_beta_lo"]), float(row["delta_beta_hi"])
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def headline_half_widths(frame):
    """{(version, group, series, window): half-width of the headline 95% interval of beta} over the headline rows of the table (NaN when missing)."""
    head = frame[frame["run"] == "headline"]
    half = (head["beta_hi"].to_numpy(np.float64) - head["beta_lo"].to_numpy(np.float64)) / 2
    return dict(zip(zip(head["version"], head["group"], head["series"], head["window"]), half))


def is_material(row, half_widths):
    """True when the paired interval of a row excludes 0 and |delta_beta| is at least MATERIAL_SHARE of the headline half-width of the row."""
    half = half_widths.get((row["version"], row["group"], row["series"], row["window"]), float("nan"))
    shift = abs(float(row["delta_beta"]))
    return bool(excludes_zero(row) and np.isfinite(half) and half > 0 and np.isfinite(shift) and shift >= MATERIAL_SHARE * half)


def delta_cell(row):
    """'delta [lo, hi]' of a row for a markdown cell, with n/a for a missing number."""
    cell = lambda name: families.or_dash(row[name], note.g3)
    return f"{cell('delta_beta')} [{cell('delta_beta_lo')}, {cell('delta_beta_hi')}]"


def date_supplement_text(numbers, versions):
    """Why the table has no date-supplement run, from the counts of both variants (default and Hub placeholder taken as a date), IN-02.

    The claim that a run without the supplement, or with the placeholder as a date, would repeat the headline rows is made only when
    both counts of every version are 0 on the pooled net; otherwise the counts are stated and no claim is made.
    """
    count = lambda group, name: {v: int(families.number_of(numbers, v, group, name)) for v in versions}
    pooled, pooled_p = count("pooled", "n_supplement_dated_nodes"), count("pooled", "n_supplement_dated_nodes_placeholder")
    whole, whole_p = count("whole", "n_supplement_dated_nodes"), count("whole", "n_supplement_dated_nodes_placeholder")
    per_version = lambda n: ", ".join(f"{v} {n[v]:,}" for v in versions)
    if any(pooled.values()) or any(pooled_p.values()):
        head = (f"The date supplement dates {per_version(pooled)} nodes of the pooled four-family net ({per_version(pooled_p)} with the "
                "Hub placeholder date taken as a date), so it is not varied as a run here and no claim is made about its effect.")
    else:
        head = (f"The date supplement dates no node of the pooled four-family net, with the Hub placeholder date taken as a date or not "
                f"(counts per version: {per_version(pooled)} and {per_version(pooled_p)}), so a run without the supplement, or with the "
                "placeholder as a date, would repeat the headline rows cell for cell and is not a row of this table.")
    if any(whole.values()) or any(whole_p.values()):
        tail = (f" On the whole network, where a date run could matter, it dates {per_version(whole)} nodes ({per_version(whole_p)} with "
                "the placeholder as a date); that run is not part of the grid.")
    else:
        tail = f" On the whole network it dates {per_version(whole)} nodes as well ({per_version(whole_p)} with the placeholder as a date)."
    return head + tail


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: table, numbers (frames) and versions."""
    frame, numbers, versions = ctx["table"], ctx["numbers"], ctx["versions"]
    n_boot_sens = families.number_of(numbers, "", "", "n_boot_sens")
    n_boot_ref = families.number_of(numbers, "", "", "n_boot_reference")
    provisional = families.number_of(numbers, "", "", "provisional") == "True"
    head_version = "no_swarm" if "no_swarm" in versions else versions[0]
    head = {s: pooled_row(frame, head_version, "headline", s) for s in SERIES_RUN}

    half_widths = headline_half_widths(frame)
    runs_all = [r for r in RUN_CHOICES if excludes_zero(pooled_row(frame, head_version, r, "all"))]  # the all_k row is a reference, not a run (IN-09)
    outside = [r for r in runs_all if is_material(pooled_row(frame, head_version, r, "all"), half_widths)]
    small = [r for r in runs_all if r not in outside]
    sentence = (f"**Headline version (D-02): {head_version}, the four families pooled, all parents:** {families.fit_text(head['all'])} "
                f"(95% percentile limits of the two-way cluster bootstrap); community parents: {families.fit_text(head['community'])}. "
                f"Pooled all-parents runs that moved beta (the paired delta_beta interval excludes 0 and |delta_beta| is at least "
                f"{MATERIAL_SHARE:.0%} of the half-width of the headline interval): {', '.join(outside) if outside else 'none'}. "
                f"Runs with a detectable but small shift (the interval excludes 0, |delta_beta| below that floor): "
                f"{', '.join(small) if small else 'none'}. The headline reads {head_version} per D-02; no row below is a headline.")
    lines = ["# Sensitivity of the headline kernel: the robustness table (KERN-08, SC4)", "",
             "One row per run, group and series, each next to the headline and all-k rows of the parameter files. The figures and every "
             "number below are generated by `rq2_growth/kernel_sensitivity.py` from the frozen v1 data and the params files of "
             "`rq2_growth/kernel_families.py`.", "", "![Pooled beta per run](kernel_sensitivity_beta.png)", "",
             "![Event-time against start-of-month degrees](kernel_sensitivity_start_of_month.png)", "", "## Headline", "", sentence, "",
             "## The runs", ""]
    lines += [f"- `{name}`: {RUN_TEXT[name].format(version='{version}')}." for name in RUN_ORDER]
    lines += ["", "The KERN-08 runs cover the whole grid (four families, pooled, the four matched bases on base_25m, the whole network); the "
              "merges run the four families and pooled; the other runs the pooled kernel only; every run on three versions and both "
              "series (all parents and community).", "", date_supplement_text(numbers, versions), ""]
    lines += ["## Pooled rows", "",
              "beta with 95% percentile limits, delta_beta against the headline point beta with the percentile limits of the paired "
             "difference on the same replicates, the hits removed and the share of edges used.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| run | series | beta [lo, hi] | delta_beta [lo, hi] | hits removed | share of hits | edge_use_share |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for run_name in RUN_ORDER:
            for series in SERIES_RUN:
                row = pooled_row(frame, version, run_name, series)
                lines.append(f"| {run_name} | {series} | {families.fit_text(row).replace('beta = ', '')} | "
                             f"{delta_cell(row)} | {note.count(row['hits_removed'])} | "
                             f"{families.or_dash(row['hits_removed_share'], note.percent)} | {families.or_dash(row['edge_use_share'], note.percent)} |")
        lines.append("")
    lines += ["## Hits removed", ""]
    for version in versions:
        parts = []
        for run_name, text in (("dedupe_uploader_parent_day", "the dedupe run"), ("merges_excluded", "the merges run"),
                               ("swarm_months_excluded", "the swarm-months run"), ("undated_excluded", "the undated run")):
            row = pooled_row(frame, version, run_name, "all")
            parts.append(f"{text} removes {note.count(row['hits_removed'])} hits ({families.or_dash(row['hits_removed_share'], note.percent)})")
        lines.append(f"- {version}: pooled all parents, " + "; ".join(parts) + ".")
    lines += ["", "## Does any run move beta?", ""]
    for version in versions:
        sub = frame[(frame["version"] == version) & ~frame["run"].isin(REFERENCE_RUNS)]
        total, detectable, material, names, small_names = 0, 0, 0, [], []
        for row in sub.to_dict("records"):
            if np.isfinite(float(row["delta_beta_lo"])) and np.isfinite(float(row["delta_beta_hi"])):
                total += 1
                if excludes_zero(row):
                    detectable += 1
                    big = is_material(row, half_widths)
                    material += big
                    if row["group"] == "pooled":
                        (names if big else small_names).append(f"{row['run']} ({row['series']})")
        lines.append(f"- {version}: of {total} sensitivity rows with a paired interval, {detectable} have one that excludes 0 (detectable) and "
                     f"{material} of those also shift beta by at least {MATERIAL_SHARE:.0%} of the headline half-width (material, the run moved beta "
                     f"against the headline row of the same group and series on the same replicates); pooled, material: "
                     f"{', '.join(names) if names else 'none'}; pooled, detectable but small: {', '.join(small_names) if small_names else 'none'}.")
    lines += ["", "Largest absolute delta_beta of any row (any group and series) per run:", ""]
    for version in versions:
        for run_name in RUN_CHOICES:
            value = families.number_of(numbers, version, "", f"{run_name}_max_abs_delta_beta")
            where = families.number_of(numbers, version, "", f"{run_name}_max_abs_delta_beta_row") if value != "" else ""
            lines.append(f"- {version} {run_name}: {note.g3(value) if value != '' else 'n/a'}{f' ({where})' if where else ''}")
    lines += ["", "## Start-of-month degrees (D-16)", "",
              "The start-of-month row fixes k at the parent's degree at the start of each month, so every child that arrives in one month "
              "sees the same k. The figure `kernel_sensitivity_start_of_month.png` shows both kernels as the method-section illustration of "
              "the naive degree clock (Pitfall 2).", ""]
    for version in versions:
        a, b = pooled_row(frame, version, "headline", "all"), pooled_row(frame, version, "start_of_month_degree", "all")
        lines.append(f"- {version}: event-time {families.fit_text(a)}; start-of-month {families.fit_text(b)}; delta_beta "
                     f"{delta_cell(b)}.")
    lines += ["", "## MIN_PARENTS rows (D-15)", "",
              "The headline cut-off is MIN_PARENTS 30; the rows at 10 and 100 move k_trunc and with it beta (pooled, all parents).", ""]
    for version in versions:
        cells = []
        for run_name, label in (("min_parents_10", "10"), ("headline", "30 (headline)"), ("min_parents_100", "100")):
            row = pooled_row(frame, version, run_name, "all")
            cells.append(f"MIN_PARENTS {label}: beta {note.g3(row['beta']) if np.isfinite(float(row['beta'])) else 'n/a'}, "
                         f"k_trunc {families.or_dash(row['k_trunc'], note.count)}")
        lines.append(f"- {version}: " + "; ".join(cells) + ".")
    lines += ["", "## Caveats", "",
              f"- {CAVEAT_TEMPLATES['replicates'].format(n_boot_sens=n_boot_sens, n_boot_ref=n_boot_ref, material_share=f'{MATERIAL_SHARE:.0%}')}",
              f"- {CAVEAT_TEMPLATES['removed']}", f"- {CAVEAT_TEMPLATES['wording']}",
              "", "## Inputs", "",
              f"- Window: {families.number_of(numbers, '', '', 'window_start')} to {families.number_of(numbers, '', '', 'window_end')} (UTC).",
              f"- Official list md5: `{families.number_of(numbers, '', '', 'official_md5')}`; date supplement md5: "
              f"`{families.number_of(numbers, '', '', 'supplement_md5')}`.",
              f"- Run state: {'provisional (fewer replicates than the defaults or a subset run)' if provisional else 'final (provisional: False)'}.",
              "", "## Run", "", "`python rq2_growth/kernel_sensitivity.py --max-workers 6` (after `python rq2_growth/kernel_families.py`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--runs", nargs="+", choices=RUN_CHOICES, default=list(RUN_CHOICES),
                    help="sensitivity runs (default: all; a subset needs --provisional)")
    ap.add_argument("--reps-sens", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"replicates per sensitivity row (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every new row provisional; required for a version or run subset or fewer replicates than the default")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV,
                    help="frozen official list (default: rq2_growth/external/official_list.csv)")
    args = ap.parse_args()
    for name in ("reps_sens", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    partial = set(args.runs) != set(RUN_CHOICES) or set(args.versions) != set(load.VERSIONS)
    if (partial or args.reps_sens < bootstrap.N_BOOT_SENS) and not args.provisional:
        print(f"error: a --versions or --runs subset or fewer than {bootstrap.N_BOOT_SENS} sensitivity replicates would write "
              "final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    runs = tuple(r for r in RUN_CHOICES if r in args.runs)

    # (a) the frozen list first, then the reference rows: a changed list, foreign data or a missing params file stops the run before
    #     anything is loaded or written (D-10, WR-03, T-05-27)
    try:
        official_df, official_md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        supplement = families.supplement_md5()
        frames = {v: params.read_params(v) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    try:
        references = {v: reference_records(v, frames[v]) for v in versions}
    except KeyError as e:
        print(f"error: {e.args[0]} - run rq2_growth/kernel_families.py", file=sys.stderr)
        return 1

    # (b) one window per net from the full version, used unchanged for every version (as the headline stage does)
    net_full = load.load_net("full", families=params.FAMILIES)
    failed = [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    start, end = events.family_window(net_full)
    del net_full
    whole_start = None
    if any(r in RUNS_GRID for r in runs):
        whole_full = load.load_net("full")
        whole_start = events.family_window(whole_full)[0]
        del whole_full
    gc.collect()
    stale = []
    for version in versions:  # the reference rows must come from this list and this window (T-05-27)
        for r in references[version]:
            if r["official_md5"] != official_md5:
                stale.append(f"params_{version}.csv (official list md5 of {r['group']} {r['series']} {r['run']})")
                break
            if r["supplement_md5"] != supplement:  # another date supplement means other hits and exposure (WR-05)
                stale.append(f"params_{version}.csv (date supplement md5 of {r['group']} {r['series']} {r['run']})")
                break
            window = {"whole": whole_start}.get(r["group"], start if r["group"] in FAMILY_GROUPS else None)  # a base has its own window
            if window is not None and r["window_start"] != families.iso(window):
                stale.append(f"params_{version}.csv (window of {r['group']} {r['series']} {r['run']})")
                break
    if stale:
        print(f"error: {'; '.join(stale)} were not made with this official list and window - run rq2_growth/kernel_families.py again",
              file=sys.stderr)
        return 1
    if not args.provisional:  # a provisional or short reference would make a final-looking table of rough paired differences (WR-05)
        rough = [f"params_{v}.csv" for v in versions if any(
            bool(r["provisional"]) or int(r["n_boot"]) != (bootstrap.N_BOOT if r["run"] == "headline" else bootstrap.N_BOOT_SENS)
            for r in references[v])]
        if rough:
            print(f"error: {', '.join(rough)} hold provisional rows or fewer replicates than the default - run "
                  "rq2_growth/kernel_families.py without --provisional, or pass --provisional here", file=sys.stderr)
            return 1
    n_boot_ref = sorted({int(r["n_boot"]) for v in versions for r in references[v] if r["run"] == "headline"})
    print(f"note: window {families.iso(start)} to {families.iso(end)}; {args.reps_sens} sensitivity replicates"
          f"{' (provisional)' if args.provisional else ''}; runs: {', '.join(runs)}", flush=True)
    stamps = {"official_md5": official_md5, "supplement_md5": supplement, "provisional": bool(args.provisional)}
    numbers = {("", "", "", name): value for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", families.iso(start)),
        ("window_end", families.iso(end)), ("min_parents", bins.MIN_PARENTS), ("n_boot_sens", args.reps_sens),
        ("n_boot_reference", "/".join(str(n) for n in n_boot_ref)), ("ci_type", bootstrap.CI_TYPE),
        ("provisional", bool(args.provisional)), ("runs", ";".join(runs)))}
    if whole_start is not None:
        numbers[("", "", "", "whole_window_start")] = families.iso(whole_start)

    # (c) tasks in their own processes; results are collected by key and assembled in the fixed order
    keys = task_keys(versions, runs)
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {
            "version": key[0], "net_key": key[1], "runs": key[2], "start": start, "end": end, "whole_start": whole_start,
            "official": official_df, "reps_sens": args.reps_sens, "stamps": stamps}) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key[0]} {key[1]} {'+'.join(key[2])} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key[0]} {key[1]} {'+'.join(key[2])} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the one table, the numbers, the figures and the note
    parts, som = [], []
    for version in versions:
        rows = [row for key in keys if key[0] == version for row in results[key]["rows"]]
        moved = window_mismatches(references[version], rows)  # the base windows are only known once a task has computed them
        if moved:
            print(f"error: params_{version}.csv was made on another window than {', '.join(moved)} - run "
                  "rq2_growth/kernel_families.py again", file=sys.stderr)
            return 1
        parts.append(version_table(version, references[version], rows))
        for key in keys:
            if key[0] == version:
                som += results[key]["som"]
                for item in results[key]["numbers"]:
                    numbers[item[:4]] = item[4]
    table = add_delta_beta(pd.concat(parts, ignore_index=True))
    numbers_df = numbers_frame([(STAGE, *k, v) for k, v in numbers.items()] + [(STAGE, *row) for row in table_numbers(table, versions)])
    print(f"wrote {load.save_table(table, 'kernel_sensitivity', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_sensitivity', RQ, float_format=params.FLOAT_FORMAT)}")
    if som:
        fig = start_of_month_figure(pd.concat(som, ignore_index=True), table, versions, args.reps_sens)
        print(f"wrote {load.save_fig(fig, 'kernel_sensitivity_start_of_month', RQ)}")
    print(f"wrote {load.save_fig(beta_figure(table, versions, args.reps_sens), 'kernel_sensitivity_beta', RQ)}")
    if not partial:
        print(f"wrote {note.write_note(render_note({'table': table, 'numbers': numbers_df, 'versions': versions}), load.results_dir(RQ) / 'kernel_sensitivity.md')}")
    else:
        print("note: kernel_sensitivity.md is written by a complete run only (all runs and all three versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
