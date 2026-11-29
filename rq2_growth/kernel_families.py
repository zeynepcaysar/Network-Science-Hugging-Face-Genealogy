"""RQ2 headline kernel stage: the attachment kernel Pi(k) and the fit (a, beta) with two-way cluster-bootstrap CIs for the four
families, pooled, the four matched base models and the whole network, on the three network versions (KERN-02, KERN-03, KERN-04,
KERN-05; D-01 to D-09).

Run:   python rq2_growth/kernel_families.py [--versions full no_swarm quant_collapsed] [--groups families pooled bases whole]
                                           [--reps 1000] [--reps-sens 200] [--max-workers 1] [--provisional]
       (after: python rq2_growth/freeze_official.py --check). A --groups subset, fewer than 1,000 headline replicates or fewer
       than 200 sensitivity replicates need --provisional (D-07): the run then marks every row provisional and exits 2 without it.
       The pooled group is always computed (it carries the primary row of every parameter file), so --groups whole also runs it.
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default)
       and the frozen official list, md5-checked by rq2lib.official.read_official before anything else is computed (D-10). The
       list is also checked against the loaded data (WR-03): input md5s before anything is loaded, the official count per
       family on the full net; a failed check exits 1 before any file is written.
Steps: per version one pooled four-family net (multi-family nodes counted once) and one whole net; the pooled window comes from the
       full pooled net, the whole window from the full whole net (D-06, D-07), each used unchanged for every version. Every group is
       a node mask on one net (rq2lib.groups): the four families, pooled, and the four matched base units (the subtrees of the base
       model and its paired instruct model, D-08; their rows run on the first 25 calendar months from the first of the release month
       and on the lifetime to the window end, D-09 assumption A8). Each group runs with all parents and as the community series
       (official parents removed from hits and exposure alike, P2 D-12). Per row two fits, both with the two-way Poisson(1)
       pigeonhole bootstrap of rq2lib.bootstrap (D-05): the headline fit A_k = (k + a)^beta on the degrees up to k_trunc, the upper
       edge of the last class with at least 30 distinct parents (D-01, --reps replicates), and the all-k fit next to it with no
       truncation (D-07, --reps-sens replicates). The whole network is fitted on degrees k >= 1 only and has no Pi(0) (D-03); the
       parentless non-family nodes that were undated in v1 keep their delayed entry whatever the supplement says (D-03), and their
       number is in the numbers file. One-way diagnostics (parent weights only, uploader weights only) go to their own table.
Output (results/rq2/, HFG_RESULTS replaces results/): params_{version}.csv (layout and reader: rq2lib.params, D-04; one primary row
       per file: pooled, all, headline, family; base rows are written for full and no_swarm even when identical, D-02),
       kernel_families_bins_{version}.csv (Pi(k), kappa(k) and their limits per degree class of every group, series and window; thin
       classes kept and flagged, in_fit marks k <= k_trunc), kernel_families_diag_{version}.csv (the one-way limits and the two-way
       replicate moments of every headline row), numbers_kernel_families.csv and kernel_families_pi_k.png. Written only through
       load.save_table and load.save_fig; floats carry 8 significant digits and no file holds a date or time of the run, so a rerun
       gives the same bytes, whatever --max-workers is. Official series and launch windows are kernel_official.py.
Coverage: every group, both series, three versions; the joint base test and the note are plan 05-07.
Runtime and memory: one task per (version, net) in its own worker process (max_tasks_per_child=1), so the arrays of a whole-network
       task are released when it ends; --max-workers N runs N tasks at a time. A whole-network task needs about 1 to 2 GB, a pooled
       task much less; the note lines per finished task give the seconds and the peak memory. The replicates are the cost: about 0.1 s
       per row and replicate on the pooled net.
"""
import argparse
import gc
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import bins, bootstrap, events, exposure, figure, groups, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_families"
RQ = "rq2"
NET_KEY_POOLED = "pooled4"  # stream label of the pooled four-family net (shared by every group fitted from it)
NET_KEY_WHOLE = "whole"     # stream label of the whole net
GROUP_CHOICES = ("families", "pooled", "bases", "whole")
SERIES_RUN = ("all", "community")
OUTPUTS = (tuple(f"{kind}_{version}.csv" for kind in ("params", "kernel_families_bins", "kernel_families_diag")
                 for version in load.VERSIONS) + ("numbers_kernel_families.csv", "kernel_families_pi_k.png"))
DATES = "supplement"  # the date source of every row (P4 D-10)
POINT_COLUMNS = ("a", "beta", "pi0", "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit",
                 "thin_event_share", "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "lr_naive", "p_naive",
                 "window_start", "window_end")  # the columns of a row that do not depend on the bootstrap weights
HEADLINE_NUMBERS = ("a", "beta", "beta_lo", "beta_hi", "k_trunc", "thin_event_share", "edge_use_share", "lr_naive", "p_naive",
                    "deff_beta", "p_adj", "n_boot_failed")


# ---------------------------------------------------------------- helpers
def iso(seconds):
    """Epoch seconds as 'YYYY-MM-DDTHH:MM:SSZ'."""
    return datetime.fromtimestamp(int(seconds), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def supplement_md5():
    """The csv_md5 recorded in the date supplement's provenance sidecar (load.supplement_sec has checked the file against it)."""
    sidecar = load.SUPPLEMENT.with_name(load.SUPPLEMENT.stem + ".provenance.json")
    md5 = json.loads(sidecar.read_text(encoding="utf-8")).get("csv_md5")
    if not md5:
        raise ValueError(f"{sidecar} has no csv_md5 - the sidecar of the date supplement is incomplete")
    return md5


def or_nan(value):
    """None (a row without k_trunc) as NaN, so the written cell is empty."""
    return float("nan") if value is None else value


def peak_memory_mb():
    """Peak resident memory of this process in MB, or None when the platform offers no way to read it (observation only)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except ImportError:
        pass
    try:  # Windows: PeakWorkingSetSize through psapi
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def param_row(version, entry, fit, rd, stats, stamps):
    """One params row (a dict with every PARAM_COLUMNS name) from the entry of the group, row_data, summarise output and stamps."""
    share = rd["n_hits"] / rd["n_edges_pool"] if rd["n_edges_pool"] else float("nan")
    group, series, window = entry["group"], entry["series"], entry["window"]
    return {"version": version, "group": group, "series": series, "fit": fit, "window": window, **stats,
            "fit_note": rd["fit_note"], "k_min": rd["k_min"], "k_trunc": or_nan(rd["k_trunc"]),
            "min_parents": rd["min_parents"], "n_classes_fit": rd["n_classes_fit"], "thin_event_share": rd["thin_event_share"],
            "n_thin_below_k_trunc": rd["n_thin_below_k_trunc"], "n_hits": rd["n_hits"], "n_edges_pool": rd["n_edges_pool"],
            "edge_use_share": share, "ci_type": bootstrap.CI_TYPE, "dates": DATES,
            "window_start": iso(entry["start"]), "window_end": iso(entry["end"]), **stamps,
            "is_primary": (group, series, fit, window) == params.PRIMARY}


def all_true_to_none(mask):
    """None for a missing or all-True mask, so row_data skips the indexing of a pool that is everything."""
    return None if mask is None or bool(np.all(mask)) else np.asarray(mask, bool)


def ordered(frame):
    """Rows in the vocabulary order of group, series, window (stable: the classes of a row keep their order)."""
    keys = [frame[column].map(vocabulary.index).to_numpy()
            for column, vocabulary in (("group", params.GROUP_ORDER), ("series", params.SERIES), ("window", params.WINDOWS))]
    return frame.iloc[np.lexsort(keys[::-1])].reset_index(drop=True)


# ---------------------------------------------------------------- the rows of one net
def fit_entries(ctx, entries, spec):
    """Fit and bootstrap every entry of one net: {"rows", "bins", "diag"} (lists of dicts and frames).

    An entry is a dict with group, series, window, node_mask, month_mask, k_min, start, end. Each gives a headline row (truncated
    at its own k_trunc, spec reps replicates) and an all-k row next to it (no truncation, spec reps_sens replicates); one
    bootstrap.run covers all rows so they share the weights of every replicate (D-05), and the headline rows run twice more
    for the one-way diagnostics. The class table and diagnostics are those of the headline row.
    """
    version, reps, reps_sens = ctx["version"], spec["reps"], spec["reps_sens"]
    heads, alls = [], []
    for e in entries:
        options = {"node_mask": all_true_to_none(e["node_mask"]), "month_mask": e["month_mask"], "k_min": e["k_min"]}
        rd = bootstrap.row_data(ctx, truncate=True, **options)
        rd_all = bootstrap.row_data(ctx, truncate=False, **options)
        for key in ("xt", "hit_cell", "hit_parent", "hit_uploader"):  # the same pieces and hits: keep one copy
            rd_all[key] = rd[key]
        heads.append(rd)
        alls.append(rd_all)
    n = len(heads)
    boots = bootstrap.run(ctx, heads + alls, [reps] * n + [reps_sens] * n)
    by_parent = bootstrap.run(ctx, heads, reps_sens, mode="parent")
    by_uploader = bootstrap.run(ctx, heads, reps_sens, mode="uploader")
    out = {"rows": [], "bins": [], "diag": []}
    for i, e in enumerate(entries):
        for fit, rd, boot in (("headline", heads[i], boots[i]), ("all_k", alls[i], boots[n + i])):
            stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
            out["rows"].append(param_row(version, e, fit, rd, stats, spec["stamps"]))
            if fit == "headline":
                print(f"note: {version} {e['group']} {e['series']} {e['window']} headline: a = {stats['a']:.3g}, "
                      f"beta = {stats['beta']:.4g} [{stats['beta_lo']:.4g}, {stats['beta_hi']:.4g}], k_trunc = {rd['k_trunc']}, "
                      f"{rd['n_hits']:,} hits, {stats['n_boot_failed']} failed replicates"
                      f"{', ' + rd['fit_note'] if rd['fit_note'] else ''}", flush=True)
                if not rd["fit_note"] and not stats["converged"]:
                    print(f"warning: {version} {e['group']} {e['series']} {e['window']}: the fit did not converge", flush=True)
        keys = {"version": version, "group": e["group"], "series": e["series"], "window": e["window"]}
        frame = bootstrap.class_summary(heads[i], boots[i])
        for j, (name, value) in enumerate(keys.items()):
            frame.insert(j, name, value)
        out["bins"].append(frame)
        out["diag"].append({**keys, **bootstrap.diag_summary(heads[i], by_parent[i], by_uploader[i], boots[i])})
    return out


def headline_numbers(version, group, rows):
    """The numbers-file rows of the (group, all, headline) row of a task: a, beta, its limits, the cut-off and the tests."""
    row = next(r for r in rows if (r["group"], r["series"], r["fit"]) == (group, "all", "headline"))
    return [(version, group, "all", name, row[name]) for name in HEADLINE_NUMBERS]


# ---------------------------------------------------------------- tasks (one worker process each)
def pooled_task(spec):
    """The pooled four-family net of one version: families, pooled and the base units, all parents and community, both fits."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%})",
          flush=True)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY_POOLED)
    flags = groups.official_flags(net, spec["official"])
    wanted = spec["groups"]
    entries = []

    def add(group, base_mask, window, month_mask, span):
        for series in SERIES_RUN:
            entries.append({"group": group, "series": series, "window": window, "node_mask": groups.series_mask(flags, series, base_mask),
                            "month_mask": month_mask, "k_min": 0, "start": span[0], "end": span[1]})

    if "families" in wanted:
        for family in params.FAMILIES:
            add(family, groups.family_mask(net, family), "family", None, (start, end))
    add("pooled", None, "family", None, (start, end))
    numbers = [(version, "pooled", "all", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]),
        ("share_used", counts["share_used"]), ("n_uploaders", ctx["n_uploaders"]))]
    for family in params.FAMILIES:
        numbers.append((version, family, "", "n_official_by_family",
                        int(official.node_flags(net, spec["official"], family)["is_official"].sum())))
    if "bases" in wanted:
        masks = groups.base_masks(net)
        numbers.append((version, "bases", "", "n_base_overlap_nodes", groups.overlap_count(masks.values())))
        for pair in groups.BASE_PAIRS:
            label = pair[0]
            numbers.append((version, "base:" + label, "", "n_nodes", int(masks[label].sum())))
            windows = groups.base_window(rep["entry_sec"], net, pair, (start, end))
            for window, span in windows.items():
                add("base:" + label, masks[label], window, groups.month_mask(months, bounds, *span), span)
    fitted = fit_entries(ctx, entries, spec)
    numbers += headline_numbers(version, "pooled", fitted["rows"])
    return {**fitted, "numbers": numbers}


def whole_task(spec):
    """The whole net of one version on degrees k >= 1 (D-03): all parents and community, both fits, delayed non-family roots kept."""
    version, start, end = spec["version"], spec["whole_start"], spec["end"]
    net = load.load_net(version)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the whole-network window start {iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    supplied = load.supplement_sec(net)
    node_sec, n_reset = groups.whole_node_sec(net, supplied)
    n_filled = int(((supplied != load.NO_TIME) & (node_sec == load.NO_TIME)).sum())
    rep = events.replay(net, start, end, node_sec=node_sec)
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version} whole: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%}); "
          f"{n_reset} non-family roots keep delayed entry ({n_filled} dated by the supplement)", flush=True)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY_WHOLE)
    flags = groups.official_flags(net, spec["official"])
    entries = [{"group": "whole", "series": series, "window": "family", "node_mask": groups.series_mask(flags, series),
                "month_mask": None, "k_min": 1, "start": start, "end": end} for series in SERIES_RUN]
    numbers = [(version, "whole", "all", name, value) for name, value in (
        ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]),
        ("share_used", counts["share_used"]), ("n_uploaders", ctx["n_uploaders"]))]
    numbers += [(version, "whole", "", "n_nonfamily_roots_kept_delayed", n_reset),
                (version, "whole", "", "n_nonfamily_roots_supplement_filled", n_filled)]
    fitted = fit_entries(ctx, entries, spec)
    numbers += headline_numbers(version, "whole", fitted["rows"])
    return {**fitted, "numbers": numbers}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = pooled_task(spec) if spec["net_key"] == NET_KEY_POOLED else whole_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS),
                    help="network versions to fit (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES),
                    help="groups to fit (default: all; a subset needs --provisional; pooled is always fitted)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates per headline row (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--reps-sens", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"replicates per all-k row and per one-way diagnostic (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks (one version and net each) run at a time, each in its own process")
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
        print(f"error: a --groups subset, fewer than {bootstrap.N_BOOT} headline replicates or fewer than {bootstrap.N_BOOT_SENS} "
              "sensitivity replicates would overwrite the canonical parameter files; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    wanted = tuple(g for g in GROUP_CHOICES if g in args.groups or g == "pooled")
    if "pooled" not in args.groups:
        print("note: the pooled group is fitted as well: it carries the primary row of every parameter file", flush=True)

    # (a) the frozen list first: a changed list or foreign data stops the run before anything is loaded or written (D-10, WR-03)
    try:
        official_df, official_md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        supplement = supplement_md5()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1

    # (b) one window per net from the full version, used unchanged for every version (D-06, D-07)
    net_full = load.load_net("full", families=params.FAMILIES)
    failed = [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    start, end = events.family_window(net_full)
    del net_full
    whole_start = None
    if "whole" in wanted:
        whole_full = load.load_net("full")
        whole_start = events.family_window(whole_full)[0]
        del whole_full
    gc.collect()
    n_months = len(exposure.month_bounds(start, end)[0])
    print(f"note: window {iso(start)} to {iso(end)}, {n_months} months"
          f"{'; whole network from ' + iso(whole_start) if whole_start is not None else ''}; {args.reps} headline and "
          f"{args.reps_sens} sensitivity replicates{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"official_md5": official_md5, "supplement_md5": supplement, "provisional": bool(args.provisional)}
    numbers = [("", "", "", name, value) for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", iso(start)), ("window_end", iso(end)),
        ("min_parents", bins.MIN_PARENTS), ("n_boot", args.reps), ("n_boot_sens", args.reps_sens),
        ("ci_type", bootstrap.CI_TYPE), ("provisional", bool(args.provisional)))]
    if whole_start is not None:
        numbers.append(("", "", "", "whole_window_start", iso(whole_start)))

    # (c) one task per (version, net) in its own process; results are collected by key and assembled in the fixed order
    keys = [(version, key) for version in versions for key in (NET_KEY_POOLED, NET_KEY_WHOLE) if key == NET_KEY_POOLED or "whole" in wanted]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {
            "version": key[0], "net_key": key[1], "start": start, "end": end, "whole_start": whole_start, "official": official_df,
            "groups": wanted, "reps": args.reps, "reps_sens": args.reps_sens, "stamps": stamps}) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key[0]} {key[1]} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key[0]} {key[1]} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the tables, assembled per version in the vocabulary order
    frames, bins_by_version, diag_by_version = {}, {}, {}
    for version in versions:
        done = [results[key] for key in keys if key[0] == version]
        frames[version] = params.params_frame([row for r in done for row in r["rows"]])
        bins_by_version[version] = ordered(pd.concat([f for r in done for f in r["bins"]], ignore_index=True))
        diag_by_version[version] = ordered(pd.DataFrame([row for r in done for row in r["diag"]]))
        for r in done:
            numbers += r["numbers"]
    if "bases" in wanted and {"full", "no_swarm"} <= set(versions):
        for label in params.BASE_LABELS:
            a, b = (frames[v][frames[v]["group"] == "base:" + label][list(POINT_COLUMNS)].reset_index(drop=True)
                    for v in ("full", "no_swarm"))
            numbers.append(("", "base:" + label, "", "base_rows_identical_full_no_swarm", bool(a.equals(b))))
    for version in versions:
        print(f"wrote {params.write_params(frames[version], version)}")
        print(f"wrote {load.save_table(bins_by_version[version], f'kernel_families_bins_{version}', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(diag_by_version[version], f'kernel_families_diag_{version}', RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_families', RQ, float_format=params.FLOAT_FORMAT)}")
    fig = figure.families_figure(pd.concat(bins_by_version.values(), ignore_index=True),
                                 pd.concat(frames.values(), ignore_index=True), versions)
    print(f"wrote {load.save_fig(fig, 'kernel_families_pi_k', RQ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
