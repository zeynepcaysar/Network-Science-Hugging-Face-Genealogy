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
       classes kept and flagged, in_fit marks k <= k_trunc; kappa(k) is the cumulative kernel mass from k = kappa_from_k, 0 for
       the rows with a Pi(0) and 1 for the whole network, so compare kappa across groups only at equal kappa_from_k), kernel_families_diag_{version}.csv (the one-way limits and the two-way
       replicate moments of every headline row), numbers_kernel_families.csv, kernel_families_pi_k.png, kernel_families_tests.csv, kernel_families_bases.png and
       kernel_families.md (bins and diag carry edge_use_share after window, D-15). Written only through
       load.save_table and load.save_fig; floats carry 8 significant digits and no file holds a date or time of the run, so a rerun
       gives the same bytes, whatever --max-workers is. Official series and launch windows are kernel_official.py.
Joint base test (D-10, plan 05-07): the four matched bases are compared by one joint likelihood with a base-specific (a, beta)
       against a shared one, equality of beta first and then of a given a shared beta, each with the Rao-Scott-adjusted LR
       (rq2lib.bootstrap.joint_test; the replicates share the weights of the four subtrees) and the bootstrap Wald cross-check.
       They run for (all parents, base_25m), (all parents, lifetime) and (community, base_25m), on every version, and go to
       kernel_families_tests.csv with the naive LR labelled as such; the verdict is read from the adjusted p only. A base unit that
       cannot be fitted makes its rows "not tested" with the reason, and so does a joint test whose own point fits did not both
       converge (equal beta: the free and the shared-beta fit; equal a: the shared-beta and the shared-a fit, IN-03; the
       point_converged column of that row is False, the naive numbers stay, the adjusted LR and p do not). A negative joint LR beyond
       optimiser noise is a failed fit, not zero: its LR is empty and the note says so (WR-04). kernel_families_bases.png shows the four bases side by side;
       kernel_families.md is generated from the tables (a complete run only: all groups and all three versions).
Coverage: every group, both series, three versions.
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
from rq2lib import bins, bootstrap, events, exposure, figure, groups, kernel, note, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_families"
RQ = "rq2"
NET_KEY_POOLED = "pooled4"  # stream label of the pooled four-family net (shared by every group fitted from it)
NET_KEY_WHOLE = "whole"     # stream label of the whole net
GROUP_CHOICES = ("families", "pooled", "bases", "whole")
SERIES_RUN = ("all", "community")
OUTPUTS = (tuple(f"{kind}_{version}.csv" for kind in ("params", "kernel_families_bins", "kernel_families_diag")
                 for version in load.VERSIONS)
           + ("numbers_kernel_families.csv", "kernel_families_pi_k.png", "kernel_families_tests.csv", "kernel_families_bases.png",
              "kernel_families.md"))
DATES = "supplement"  # the date source of every row (P4 D-10)
POINT_COLUMNS = ("a", "beta", "pi0", "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit",
                 "thin_event_share", "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "lr_naive", "p_naive",
                 "window_start", "window_end")  # the columns of a row that do not depend on the bootstrap weights
JOINT_SETS = (("all", "base_25m"), ("all", "lifetime"), ("community", "base_25m"))  # (series, window) of the D-10 joint tests
TEST_KINDS = (("bases_beta_equal", "beta"), ("bases_a_equal", "a"))  # test name, which parameter the contrast is about
TESTS_COLUMNS = ("version", "test", "series", "window", "groups", "df", "lr_naive", "p_naive", "delta", "delta_spread", "lr_adj",
                 "p_adj", "wald_boot", "p_wald", "verdict_split", "p_ratio", "note", "n_boot", "n_boot_failed", "n_boot_unconverged",
                 "point_converged", "n_overlap_nodes", "n_hits", "n_edges_pool", "edge_use_share", "verdict")
TESTS_INT_COLUMNS = ("df", "n_boot", "n_boot_failed", "n_boot_unconverged", "n_overlap_nodes", "n_hits", "n_edges_pool")
TESTS_BOOL_COLUMNS = ("verdict_split", "point_converged")
TESTS_FLOAT_COLUMNS = ("p_ratio",)
VERDICT_ALPHA = 0.05    # a joint test says "differ" when the adjusted p is below this
BORDERLINE_RATIO = 10   # the note counts the rows whose adjusted p and Wald p are more than this factor apart (p_ratio; WR-06)
HEADLINE_NUMBERS = ("a", "beta", "beta_lo", "beta_hi", "k_trunc", "thin_event_share", "edge_use_share", "lr_naive", "p_naive",
                    "deff_beta", "p_adj", "n_boot_failed", "n_boot_unconverged")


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
    for the one-way diagnostics. The class table and diagnostics are those of the headline row. "heads" holds the prepared headline
    row_data per (group, series, window) for the joint tests; it is large and stays inside the worker process.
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
    out = {"rows": [], "bins": [], "diag": [], "heads": {}}
    for i, e in enumerate(entries):
        share = {}
        for fit, rd, boot in (("headline", heads[i], boots[i]), ("all_k", alls[i], boots[n + i])):
            stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
            out["rows"].append(param_row(version, e, fit, rd, stats, spec["stamps"]))
            share[fit] = out["rows"][-1]["edge_use_share"]
            if fit == "headline":
                print(f"note: {version} {e['group']} {e['series']} {e['window']} headline: a = {stats['a']:.3g}, "
                      f"beta = {stats['beta']:.4g} [{stats['beta_lo']:.4g}, {stats['beta_hi']:.4g}], k_trunc = {rd['k_trunc']}, "
                      f"{rd['n_hits']:,} hits, {stats['n_boot_failed']} failed and {stats['n_boot_unconverged']} unconverged replicates"
                      f"{', ' + rd['fit_note'] if rd['fit_note'] else ''}", flush=True)
                if not rd["fit_note"] and not stats["converged"]:
                    print(f"warning: {version} {e['group']} {e['series']} {e['window']}: the fit did not converge", flush=True)
        keys = {"version": version, "group": e["group"], "series": e["series"], "window": e["window"]}
        frame = bootstrap.class_summary(heads[i], boots[i])
        for j, (name, value) in enumerate(keys.items()):
            frame.insert(j, name, value)
        frame.insert(len(keys), "edge_use_share", share["all_k"])  # the class table uses every cell: the all-k row's share (D-15)
        out["bins"].append(frame)
        out["diag"].append({**keys, "edge_use_share": share["headline"],
                            **bootstrap.diag_summary(heads[i], by_parent[i], by_uploader[i], boots[i])})
        out["heads"][(e["group"], e["series"], e["window"])] = heads[i]
    return out


def headline_numbers(version, group, rows):
    """The numbers-file rows of the (group, all, headline) row of a task: a, beta, its limits, the cut-off and the tests."""
    row = next(r for r in rows if (r["group"], r["series"], r["fit"]) == (group, "all", "headline"))
    return [(version, group, "all", name, row[name]) for name in HEADLINE_NUMBERS]


# ---------------------------------------------------------------- joint base tests (D-10)
def verdict_of(p_adj, point_converged=True):
    """'differ' when the adjusted p is below VERDICT_ALPHA, 'no detected difference' above, 'not tested' without an adjusted p (D-06).

    'not tested' also when a point fit of the joint test did not converge (point_converged False, WR-04): its LR is not a
    likelihood-ratio of maxima, so it cannot support a verdict whatever p it gives.
    """
    if not point_converged or not np.isfinite(p_adj):
        return "not tested"
    return "differ" if p_adj < VERDICT_ALPHA else "no detected difference"


def p_ratio(p_adj, p_wald):
    """The larger of the two p values over the smaller (inf when only the smaller is 0), NaN unless both are finite."""
    if not (np.isfinite(p_adj) and np.isfinite(p_wald)):
        return float("nan")
    low, high = sorted((float(p_adj), float(p_wald)))
    if high == 0:
        return 1.0
    return float("inf") if low == 0 else high / low


def is_verdict_split(p_adj, p_wald):
    """True when the adjusted p and the bootstrap Wald p are both finite and fall on different sides of VERDICT_ALPHA.

    The one definition behind the verdict_split column and the count in the note (WR-03). A flag for the reader only: the verdict
    still reads from the adjusted p alone (D-06). How far apart two p values on one side are is the p_ratio column.
    """
    if not (np.isfinite(p_adj) and np.isfinite(p_wald)):
        return False
    return bool((p_adj < VERDICT_ALPHA) != (p_wald < VERDICT_ALPHA))


def finish_test_row(row, result, name):
    """Fill the point_converged, note and verdict of a tests-table row from joint_test's result (None: an unfitted unit), WR-04.

    A row whose own test's point fits did not both converge (point_converged_beta: none and beta; point_converged_a: beta and both,
    IN-03) keeps its naive numbers but loses its adjusted LR and p, which are what a verdict reads, and says so in the note; its
    verdict is 'not tested'. The other test of the same unit is judged by its own fits. An unfitted unit has point_converged False
    and its own note.
    """
    nan = float("nan")
    converged = bool(result is not None and result[f"point_converged_{name}"])
    row["point_converged"] = converged
    if result is not None:
        notes = [result["note_a"] if name == "a" else result["note_beta"]]
        if not converged:
            row["lr_adj"] = row["p_adj"] = nan
            notes.append("not tested: a point fit of the joint test did not converge")
        row["note"] = "; ".join(x for x in notes if x)
    row["verdict_split"] = is_verdict_split(row["p_adj"], row["p_wald"])
    row["p_ratio"] = p_ratio(row["p_adj"], row["p_wald"])
    row["verdict"] = verdict_of(row["p_adj"], converged or result is None)
    return row


def joint_rows(version, ctx, series, window, rds, n_overlap, reps):
    """The two tests-table rows (equal beta, then equal a given a shared beta) of the four base rows rds of one (series, window).

    rds are the headline row_datas in params.BASE_LABELS order; the replicates are those of the row bootstrap (same stream per
    replicate, so the four subtrees share their weights, D-05). A unit that cannot be fitted gives 'not tested' rows with the
    reason; n_hits, n_edges_pool and edge_use_share are the sums over the four rows (an overlap node counts in each subtree, as in
    the joint likelihood). The naive LR is reported as lr_naive; the adjusted LR and its p decide (D-06, D-10).
    """
    labels = list(params.BASE_LABELS)
    n_hits, n_pool = int(sum(rd["n_hits"] for rd in rds)), int(sum(rd["n_edges_pool"] for rd in rds))
    unfitted = [f"{label}: {rd['fit_note']}" for label, rd in zip(labels, rds) if rd["fit_note"]]
    result = None if unfitted else bootstrap.joint_test(ctx, rds, reps, labels=labels)
    nan = float("nan")
    rows = []
    for test, name in TEST_KINDS:
        row = {"version": version, "test": test, "series": series, "window": window, "groups": ";".join(labels),
               "df": len(rds) - 1, "lr_naive": nan, "p_naive": nan, "delta": nan, "delta_spread": nan, "lr_adj": nan,
               "p_adj": nan, "wald_boot": nan, "p_wald": nan, "verdict_split": False, "p_ratio": nan,
               "note": ("not tested: " + "; ".join(unfitted)) if unfitted else "", "n_boot": None, "n_boot_failed": None,
               "n_boot_unconverged": None, "point_converged": False, "n_overlap_nodes": int(n_overlap), "n_hits": n_hits,
               "n_edges_pool": n_pool, "edge_use_share": n_hits / n_pool if n_pool else nan}
        if result is not None:
            row.update({"df": result[f"df_{name}"], "lr_naive": result[f"lr_{name}"], "p_naive": result[f"p_{name}_naive"],
                        "delta": result[f"delta_{name}"], "delta_spread": result[f"delta_spread_{name}"],
                        "lr_adj": result[f"lr_adj_{name}"], "p_adj": result[f"p_adj_{name}"],
                        "wald_boot": result[f"wald_boot_{name}"], "p_wald": result[f"p_wald_{name}"],
                        "n_boot": result["n_boot"], "n_boot_failed": result["n_boot_failed"],
                        "n_boot_unconverged": result["n_boot_unconverged"]})
        rows.append(finish_test_row(row, result, name))
    return rows


def verdict_split_rows(tests):
    """The tested rows of a tests frame whose adjusted p and bootstrap Wald p fall on different sides of VERDICT_ALPHA.

    The rows is_verdict_split marks, so the count in the note is the count of True in the verdict_split column. A cross-check for
    the note, never a verdict: the adjusted p alone decides (D-06, D-10).
    """
    p_adj, p_wald = pd.to_numeric(tests["p_adj"]), pd.to_numeric(tests["p_wald"])
    split = [is_verdict_split(a, w) for a, w in zip(p_adj, p_wald)]
    return tests[np.array(split, dtype=bool)]


def crosscheck_tail(tests, untested_text, show_spread=True):
    """The closing sentences of the cross-check caveat of a tests table, every number read from it (WR-06).

    Same side of 0.05 or not, how many rows have a p_ratio above BORDERLINE_RATIO and the largest ratio, how many tests were run
    with no correction for multiple testing, and the largest eigenvalue spread of the design-effect matrix. show_spread=False
    leaves the spread sentence out for a table whose every test has one degree of freedom: the spread is then exactly 1, says
    nothing about the adjusted p, and could read as reassurance (IN-01).
    """
    m_tested = int(pd.to_numeric(tests["p_adj"]).notna().sum())
    count_text = f"{len(tests)} tests were run in this table" + (f" ({m_tested} could be tested)" if m_tested < len(tests) else "")
    if not m_tested:
        return f"{untested_text} {count_text} and no correction for multiple testing was applied."
    split = ("Read those verdicts as borderline (the verdict_split column of the tests table is True for them); the verdict itself "
             "still reads from the adjusted p.")
    parts = [split if len(verdict_split_rows(tests)) else "The two statistics fall on the same side of 0.05 wherever both exist."]
    wide = [r for r in pd.to_numeric(tests["p_ratio"]).dropna() if r > BORDERLINE_RATIO]
    if wide:
        finite = [r for r in wide if np.isfinite(r)]
        top = f"up to {note.g3(max(finite))} times" if finite else ""
        n_zero = len(wide) - len(finite)
        if n_zero:  # a p of exactly 0: its ratio is infinite, and the largest finite one is still reported (IN-03)
            zero_text = ("in one row" if n_zero == 1 else f"in {n_zero} rows") + " one of the two is 0"
            top = f"{top}; {zero_text}" if top else zero_text
        parts.append(f"They can still differ in size: in {len(wide)} of {m_tested} tested rows the larger p is more than "
                     f"{BORDERLINE_RATIO} times the smaller ({top}); the p_ratio column of the tests table holds the ratio of "
                     "every row.")
    parts.append(f"{count_text} and no correction for multiple testing was applied, so each verdict stands for its own test.")
    spread_all = pd.to_numeric(tests["delta_spread"])
    spread = spread_all[np.isfinite(spread_all)]
    if show_spread and len(spread):
        parts.append(f"delta_spread is the largest over the smallest eigenvalue of the design-effect matrix whose mean is delta "
                     f"(largest here {note.g3(spread.max())}); it is 1 for one degree of freedom, and a large spread means the "
                     "adjusted p of that row is a rough one.")
    unusable = int((pd.to_numeric(tests["p_adj"]).notna() & ~np.isfinite(spread_all)).sum())
    if unusable:  # inf: an eigenvalue that is not positive; NaN on a tested row: no spread was computed (IN-02)
        parts.append(f"In {unusable} of {m_tested} tested rows the design-effect matrix has no usable eigenvalue spread (delta_spread "
                     "is inf or missing: an eigenvalue is not positive), so the adjusted p of those rows is not reliable.")
    return " ".join(parts)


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
    n_overlap = 0
    if "bases" in wanted:
        masks = groups.base_masks(net)
        n_overlap = groups.overlap_count(masks.values())
        numbers.append((version, "bases", "", "n_base_overlap_nodes", n_overlap))
        for pair in groups.BASE_PAIRS:
            label = pair[0]
            numbers.append((version, "base:" + label, "", "n_nodes", int(masks[label].sum())))
            windows = groups.base_window(rep["entry_sec"], net, pair, (start, end))
            for window, span in windows.items():
                add("base:" + label, masks[label], window, groups.month_mask(months, bounds, *span), span)
    fitted = fit_entries(ctx, entries, spec)
    heads = fitted.pop("heads")
    tests = []
    if "bases" in wanted:  # D-10: one joint test per (series, window), on the replicate weights of the row bootstrap
        for series, window in JOINT_SETS:
            t0 = time.time()
            rows = joint_rows(version, ctx, series, window, [heads[("base:" + label, series, window)] for label in params.BASE_LABELS],
                              n_overlap, spec["reps"])
            tests += rows
            print(f"note: {version} bases {series} {window}: " + "; ".join(
                f"{r['test']} naive LR {r['lr_naive']:.4g}, adjusted p {r['p_adj']:.3g}, {r['verdict']}"
                f"{' (' + r['note'] + ')' if r['note'] else ''}" for r in rows) + f" ({time.time() - t0:.0f}s)", flush=True)
    numbers += headline_numbers(version, "pooled", fitted["rows"])
    return {**fitted, "numbers": numbers, "tests": tests}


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
    fitted.pop("heads")
    numbers += headline_numbers(version, "whole", fitted["rows"])
    return {**fitted, "numbers": numbers, "tests": []}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = pooled_task(spec) if spec["net_key"] == NET_KEY_POOLED else whole_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


# ---------------------------------------------------------------- the bases figure (D-10)
BASES_CAPTION = (
    "The four bases on their first 25 calendar months (all parents). The side-by-side intervals (95% percentile limits of the "
    "two-way cluster bootstrap) are descriptive: only the joint test in kernel_families_tests.csv supports a difference statement. "
    f"Classes with fewer than {bins.MIN_PARENTS} distinct parents are thin: small open grey markers. beta is from the truncated fit.")


def beta_label(label, row):
    """Legend text 'base: beta = x [lo, hi]' of a params row, or 'base: no fit'."""
    if row is None or not np.isfinite(float(row["beta"])):
        return f"{label}: no fit"
    limits = f" [{note.g3(row['beta_lo'])}, {note.g3(row['beta_hi'])}]" if np.isfinite(float(row["beta_lo"])) else ""
    return f"{label}: beta = {note.g3(row['beta'])}{limits}"


def bases_figure(bins_frame, params_frame, versions):
    """One panel per version with the four bases' Pi(k)/Pi(1) and truncated fits on the base_25m window, all parents (D-10)."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, len(versions), sharex=True, sharey=True, figsize=(4.4 * len(versions) + 0.6, 5.0), squeeze=False)
    k_top = 10.0
    for ax, version in zip(axes[0], versions):
        handles = []
        for family, label in zip(params.FAMILIES, params.BASE_LABELS):
            where = {"version": version, "group": "base:" + label, "series": "all", "window": "base_25m"}
            sel = select(bins_frame, **where)
            fit = select(params_frame, fit="headline", **where)
            handles.append(figure.kernel_panel(ax, sel, fit.iloc[0] if len(fit) else None, load.FAMILY_COLORS[family], True,
                                               beta_label(label, fit.iloc[0] if len(fit) else None)))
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
    fig.text(0.01, 0.005, BASES_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the generated note (D-01, D-02, D-03, D-06, D-08, D-09, D-10)
HEADLINE_TEMPLATE = (  # D-02: both pooled series on no_swarm, degree-dependent wording, the pointer for the age-conditioned reading
    "**Headline (no_swarm, the four families pooled):** the fitted kernel A_k = (k + a)^beta as a function of degree alone, "
    "that is degree-dependent attachment with exponent beta (a description of the fit, not a conclusion on preferential attachment): "
    "all parents {all_text}, community parents {community_text} (95% percentile limits of the two-way cluster bootstrap). "
    "Test of beta = 1, all parents: adjusted p = {all_p} (naive: events treated as independent, LR = {all_lr}, p = {all_pn}); "
    "community parents: adjusted p = {community_p} (naive: events treated as independent, LR = {community_lr}, p = {community_pn}). "
    "This is the attachment kernel as a function of degree alone; for the reading after conditioning on age see kernel_age.md.")
CAVEAT_TEMPLATES = {
    "cutoff": "Cut-off (D-01): a degree class with fewer than MIN_PARENTS {min_parents} distinct parents is thin and stays in the "
              "tables and the likelihood; the headline fit uses the degrees up to k_trunc, the upper edge of the last class with at "
              "least {min_parents} distinct parents. k_trunc and thin_event_share (the share of events in thin classes) are in "
              "every table row. The cut-off is fixed from the data, not redrawn in the bootstrap, so every interval here is "
              "conditional on the cut-off; the rows at MIN_PARENTS 10 and 100 belong to the sensitivity stage (kernel_sensitivity).",
    "decide": "Tests (D-06): the naive LR treats every event as independent and is shown for reference only; the adjusted LR (the "
              "naive LR divided by the design effect from the two-way bootstrap) is compared with chi-square and the adjusted LR "
              "decides. The bootstrap Wald statistic of the joint tests is the cross-check. The adjusted LR decides every verdict, "
              "and the data are described as consistent or not consistent with a value, nothing more.",
    "crosscheck": "Cross-check: in {n} of {m} tested rows of the joint base tests the bootstrap Wald p and the adjusted p fall on "
                  "different sides of 0.05{which}. {tail}",
    "unconverged": "Replicates: {where_text} Every fit of a row, the point fit and each replicate alike, has to pass the "
                   "projected-gradient test, the profile check at its own beta and a scan of the profile over a on {grid} log-spaced "
                   "values (every {decades:.1f} decades) with beta maximised at each; a fit that fails one is restarted, at most "
                   "{restarts} times. A replicate that still fails stays in the limits, and the count of every row is the "
                   "n_boot_unconverged column of the params files. A second peak narrower than the scan grid can be missed. The point "
                   "fits of the group tests (free, shared beta, shared a and beta) are scanned the same way, the shared ones on the "
                   "grids of the groups summed at a common beta or a common a and beta, so the likelihood ratios compare fits on "
                   "equal terms; the warm-started replicate fits of the shared beta are not scanned.",
    "kappa": "kappa(k) in the bins tables is the cumulative kernel mass in units of Pi(1); it starts at Pi(0) for the rows that "
             "have one and at Pi(1) for the whole network (fitted on k >= 1), which the kappa_from_k column records, so compare it "
             "across groups only at equal kappa_from_k.",
    "mistral": "Mistral (D-08): the Mistral base unit joins two roots, Mistral-7B-v0.1 and Mistral-7B-Instruct-v0.2, which is a "
               "separate root; the other three units join a base and its instruct child. Nodes below two units (merge children) "
               "count in both: {overlap}.",
    "window": "Base window (D-09, assumption A8): the headline base comparison covers the first 25 calendar months of each unit, "
              "counted from 00:00 UTC on the first of the release month of the earlier of base and instruct (the release month "
              "included, capped at the window end); the lifetime rows run from the same start to the window end.",
    "identical": "Full and no_swarm: the base rows are {identical} on every point column{because}; both files carry them (D-02).",
    "bases": "Bases: the side-by-side intervals are descriptive; only the joint test supports a difference statement (equality of "
             "beta first, then of a given a shared beta; tests in kernel_families_tests.csv).",
    "whole": "Whole network (D-03): every node, all parents and community, fitted on degrees k >= 1 only (no Pi(0)), a robustness "
             "row from {whole_start}. {reset} that are undated in v1 keep delayed entry whatever the date supplement says "
             "(the supplement dated {filled}).",
    "pi2": "Pi(2)/Pi(1), all parents, family window, read from the class tables as a reading to revisit (CONTEXT Specifics): "
           "compare it with 2, the value of beta = 1 with a = 0. No edge-type split is made here; it is deferred.",
    "wording": "Wording: results are what the data are consistent with under this model, not statements about why models gain "
               "children; a and beta describe the attachment kernel as a function of degree only.",
}


def identical_parts(flags):
    """The two fields of the 'identical' caveat from the per-base flags 'True' / 'False' (numbers-file text): how many bases agree
    between full and no_swarm, and the reason, which is only stated when all of them agree (a base that differs has another cause)."""
    n = sum(v == "True" for v in flags)
    if n == len(flags):
        return {"identical": "identical for all four bases" if len(flags) == 4 else f"identical for all {len(flags)} bases", "because": ", because no swarm node sits in a base subtree"}
    return {"identical": f"identical for {n} of {len(flags)} bases", "because": ""}


def number_of(numbers, version, group, name, series=""):
    """The text of one numbers-file value; KeyError when the row is missing or not unique."""
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == group) & (numbers["series"] == series)
                   & (numbers["name"] == name)]
    if len(rows) != 1:
        raise KeyError(f"numbers file has {len(rows)} rows for version={version!r} group={group!r} series={series!r} name={name!r}")
    return rows["value"].iloc[0]


def select(frame, **where):
    """The rows of frame whose columns equal the given values."""
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= (frame[column] == value).to_numpy(bool)
    return frame[keep]


def pick(frame, **where):
    """The one row of frame with these column values (KeyError when it is missing or not unique)."""
    rows = select(frame, **where)
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} rows for {where}")
    return rows.iloc[0]


def fit_text(row):
    """'beta = x [lo, hi]' of a params row, or 'no fit (reason)'."""
    if not np.isfinite(float(row["beta"])):
        return f"no fit ({row['fit_note']})"
    return f"beta = {note.g3(row['beta'])} [{note.g3(row['beta_lo'])}, {note.g3(row['beta_hi'])}]"


def or_dash(value, fmt):
    """fmt(value), or 'n/a' for a missing number."""
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else fmt(value)


def ratio_text(value):
    """A p ratio for a markdown cell: 'n/a' for a missing one, 'inf' when only the smaller p is 0, else note.g3."""
    if pd.isna(value):
        return "n/a"
    return "inf" if np.isinf(float(value)) else note.g3(value)


def unconverged_text(frame):
    """The 'unconverged' caveat from a params frame: the row with the most unconverged replicates, or that no row has any.

    Counted over every row of the frame (headline and all_k alike, IN-04), which is the params files the sentence names; the
    official, age and sensitivity tables are counted by their own n_boot_unconverged columns and are not part of this sentence.
    """
    frame = frame.reset_index(drop=True)
    counts = pd.to_numeric(frame["n_boot_unconverged"]).fillna(0)
    n = int(counts.max())
    if n == 0:  # idxmax of equal counts names the first row, which says nothing
        where_text = "no row of the params files has bootstrap replicates that failed the convergence check."
    else:
        worst = frame.loc[counts.idxmax()]
        n_boot = int(float(worst["n_boot"]))
        where = f"{worst['version']} {worst['group']} {worst['series']} {worst['window']} {worst['fit']}"
        where_text = (f"the row of the params files with the most bootstrap replicates that failed the convergence check is {where}, "
                      f"{n} of {n_boot} ({note.percent(n / n_boot) if n_boot else 'n/a'}).")
    decades = np.log10(kernel.A_MAX / kernel.A_MIN) / (kernel.SCAN_GRID - 1)
    return CAVEAT_TEMPLATES["unconverged"].format(where_text=where_text, grid=kernel.SCAN_GRID, decades=decades, restarts=kernel.RESTARTS)


def rows_table(frame, versions, groups_shown):
    """Markdown lines of the headline rows (family window) of groups_shown, all parents and community, per version."""
    lines = []
    for version in versions:
        lines += [f"**{version}**", "", "| group | series | fit | k_trunc | thin_event_share | edge_use_share | adjusted p (beta = 1) |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for group in groups_shown:
            for series in SERIES_RUN:
                row = pick(frame, version=version, group=group, series=series, fit="headline", window="family")
                lines.append(f"| {group} | {series} | {fit_text(row)} | {or_dash(row['k_trunc'], note.count)} | "
                             f"{or_dash(row['thin_event_share'], note.percent)} | {or_dash(row['edge_use_share'], note.percent)} | "
                             f"{or_dash(row['p_adj'], note.g3)} |")
        lines.append("")
    return lines


def bases_table(frame, versions):
    """Markdown lines of the base rows (all parents, both windows) per version."""
    lines = []
    for version in versions:
        lines += [f"**{version}**", "", "| base | window | fit | k_trunc | hits |", "|---|---|---|---:|---:|"]
        for label in params.BASE_LABELS:
            for window in ("base_25m", "lifetime"):
                row = pick(frame, version=version, group="base:" + label, series="all", fit="headline", window=window)
                lines.append(f"| {label} | {window} | {fit_text(row)} | {or_dash(row['k_trunc'], note.count)} | {note.count(row['n_hits'])} |")
        lines.append("")
    return lines


def tests_table(tests):
    """Markdown lines of the joint base tests, the naive columns labelled as such."""
    lines = ["| version | series | window | test | naive LR (naive) | naive p (naive) | delta | delta spread | adjusted LR | adjusted p "
             "| Wald p | verdict split | p ratio | verdict | note |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|"]
    for r in tests.to_dict("records"):
        lines.append(f"| {r['version']} | {r['series']} | {r['window']} | {r['test']} | {or_dash(r['lr_naive'], note.g3)} | "
                     f"{or_dash(r['p_naive'], note.g3)} | {or_dash(r['delta'], note.g3)} | {or_dash(r['delta_spread'], note.g3)} | "
                     f"{or_dash(r['lr_adj'], note.g3)} | {or_dash(r['p_adj'], note.g3)} | {or_dash(r['p_wald'], note.g3)} | "
                     f"{r['verdict_split']} | {ratio_text(r['p_ratio'])} | {r['verdict']} | {r['note']} |")
    return lines


def pi2_lines(bins_frame, versions):
    """One line per version: Pi(2)/Pi(1) of the pooled group and every family (all parents, family window)."""
    lines = []
    for version in versions:
        parts = []
        for group in ("pooled", *params.FAMILIES):
            rows = bins_frame[(bins_frame["version"] == version) & (bins_frame["group"] == group) & (bins_frame["series"] == "all")
                              & (bins_frame["window"] == "family") & (bins_frame["k_lo"] == 2) & (bins_frame["k_hi"] == 2)]
            parts.append(f"{group} {note.g3(rows['pi'].iloc[0]) if len(rows) and np.isfinite(float(rows['pi'].iloc[0])) else 'n/a'}")
        lines.append(f"- Pi(2)/Pi(1), {version}: " + ", ".join(parts))
    return lines


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: params, bins, tests, numbers (frames) and versions."""
    frame, bins_frame, tests, numbers, versions = ctx["params"], ctx["bins"], ctx["tests"], ctx["numbers"], ctx["versions"]
    head = {series: pick(frame, version="no_swarm", group="pooled", series=series, fit="headline", window="family")
            for series in SERIES_RUN}
    sentence = HEADLINE_TEMPLATE.format(
        all_text=fit_text(head["all"]), community_text=fit_text(head["community"]),
        all_p=or_dash(head["all"]["p_adj"], note.g3), all_lr=or_dash(head["all"]["lr_naive"], note.g3),
        all_pn=or_dash(head["all"]["p_naive"], note.g3), community_p=or_dash(head["community"]["p_adj"], note.g3),
        community_lr=or_dash(head["community"]["lr_naive"], note.g3), community_pn=or_dash(head["community"]["p_naive"], note.g3))
    overlap = ", ".join(f"{v} {note.count(number_of(numbers, v, 'bases', 'n_base_overlap_nodes'))}" for v in versions)
    identical = [number_of(numbers, "", "base:" + label, "base_rows_identical_full_no_swarm") for label in params.BASE_LABELS]
    split = verdict_split_rows(tests)
    m_tested = int(pd.to_numeric(tests["p_adj"]).notna().sum())
    which = (" (" + "; ".join(f"{r['version']} {r['series']} {r['window']} {r['test']}: adjusted p {note.g3(r['p_adj'])}, "
                              f"Wald p {note.g3(r['p_wald'])}" for r in split.to_dict("records")) + ")") if len(split) else ""
    crosscheck = CAVEAT_TEMPLATES["crosscheck"].format(
        n=len(split), m=m_tested, which=which,
        tail=crosscheck_tail(tests, "No base unit set could be fitted."))
    resets = [number_of(numbers, v, "whole", "n_nonfamily_roots_kept_delayed") for v in versions]
    filled = [number_of(numbers, v, "whole", "n_nonfamily_roots_supplement_filled") for v in versions]
    each = len(set(resets)) == 1 and len(set(filled)) == 1
    reset_text = (f"{note.count(resets[0])} parentless non-family roots" if each else
                  "; ".join(f"{v} {note.count(r)} parentless non-family roots" for v, r in zip(versions, resets)))
    filled_text = note.count(filled[0]) if each else ", ".join(f"{v} {note.count(f)}" for v, f in zip(versions, filled))
    whole_rows = ["", "| version | series | fit | k_trunc | edge_use_share | adjusted p (beta = 1) |", "|---|---|---|---:|---:|---:|"]
    for version in versions:
        for series in SERIES_RUN:
            row = pick(frame, version=version, group="whole", series=series, fit="headline", window="family")
            whole_rows.append(f"| {version} | {series} | {fit_text(row)} | {or_dash(row['k_trunc'], note.count)} | "
                              f"{or_dash(row['edge_use_share'], note.percent)} | {or_dash(row['p_adj'], note.g3)} |")
    provisional = number_of(numbers, "", "", "provisional") == "True"
    lines = ["# Headline attachment kernel: four families, four matched bases, three versions", "",
             "Pi(k)/Pi(1) and the fit A_k = (k + a)^beta for the four families, the four families pooled, the four matched base "
             "models and the whole network, on the full, no_swarm and quant_collapsed versions. The figures and every number "
             "below are generated by `rq2_growth/kernel_families.py` from the frozen v1 data.", "",
             "![Pi(k)/Pi(1) by family and version](kernel_families_pi_k.png)", "",
             "![The four matched bases](kernel_families_bases.png)", "", "## Headline", "", sentence, "",
             "## Pooled and family rows", "",
             "Confidence intervals are 95% percentile limits of the two-way cluster bootstrap (parent and uploader weights). "
             "Adjusted p is the p of beta = 1 after the design-effect adjustment (D-06).", ""]
    lines += rows_table(frame, versions, ("pooled", *params.FAMILIES))
    lines += ["## Matched base models", "", CAVEAT_TEMPLATES["bases"], ""]
    lines += bases_table(frame, versions)
    lines += ["Joint tests of the four bases (D-10): equality of beta, then equality of a given a shared beta. The naive columns "
              "treat events as independent; the adjusted LR decides the verdict.", ""]
    lines += tests_table(tests)
    lines += ["", "## Whole network", ""] + [CAVEAT_TEMPLATES["whole"].format(
        whole_start=number_of(numbers, "", "", "whole_window_start"), reset=reset_text, filled=filled_text)] + whole_rows
    lines += ["", "## Caveats", "",
              f"- {CAVEAT_TEMPLATES['cutoff'].format(min_parents=number_of(numbers, '', '', 'min_parents'))}",
              f"- {CAVEAT_TEMPLATES['decide']}",
              f"- {crosscheck}",
              f"- {unconverged_text(frame)}",
              f"- {CAVEAT_TEMPLATES['kappa']}",
              f"- {CAVEAT_TEMPLATES['mistral'].format(overlap=overlap)}",
              f"- {CAVEAT_TEMPLATES['window']}",
              f"- {CAVEAT_TEMPLATES['identical'].format(**identical_parts(identical))}",
              f"- {CAVEAT_TEMPLATES['pi2']}"]
    lines += ["  " + line for line in pi2_lines(bins_frame, versions)]
    lines += [f"- {CAVEAT_TEMPLATES['wording']}", "", "## Inputs", "",
              f"- Window: {number_of(numbers, '', '', 'window_start')} to {number_of(numbers, '', '', 'window_end')} (UTC); "
              f"{number_of(numbers, '', '', 'n_boot')} bootstrap replicates per headline row and joint test, "
              f"{number_of(numbers, '', '', 'n_boot_sens')} per all-k row and one-way diagnostic.",
              f"- Official list md5: `{number_of(numbers, '', '', 'official_md5')}`; date supplement md5: "
              f"`{number_of(numbers, '', '', 'supplement_md5')}`.",
              f"- Run state: {'provisional (fewer replicates than the defaults or a subset run)' if provisional else 'final (provisional: False)'}.",
              "", "## Run", "", "`python rq2_growth/kernel_families.py --max-workers 6` (after `python rq2_growth/freeze_official.py --check`).", ""]
    return "\n".join(lines)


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
    frames, bins_by_version, diag_by_version, tests_rows = {}, {}, {}, []
    for version in versions:
        done = [results[key] for key in keys if key[0] == version]
        tests_rows += [row for r in done for row in r["tests"]]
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
    all_bins, all_params = pd.concat(bins_by_version.values(), ignore_index=True), pd.concat(frames.values(), ignore_index=True)
    fig = figure.families_figure(all_bins, all_params, versions)
    print(f"wrote {load.save_fig(fig, 'kernel_families_pi_k', RQ)}")
    if "bases" in wanted:  # D-10: the joint base tests and the bases figure
        tests_df = pd.DataFrame(tests_rows, columns=list(TESTS_COLUMNS))
        for column in TESTS_INT_COLUMNS:
            tests_df[column] = pd.to_numeric(tests_df[column]).astype("Int64")
        for column in TESTS_BOOL_COLUMNS:
            tests_df[column] = tests_df[column].astype(bool)
        for column in TESTS_FLOAT_COLUMNS:
            tests_df[column] = pd.to_numeric(tests_df[column]).astype(float)
        print(f"wrote {load.save_table(tests_df, 'kernel_families_tests', RQ, float_format=params.FLOAT_FORMAT)}")
        fig = bases_figure(all_bins, all_params, versions)
        print(f"wrote {load.save_fig(fig, 'kernel_families_bases', RQ)}")
        if not partial and set(versions) == set(load.VERSIONS):
            ctx = {"params": all_params, "bins": all_bins, "tests": tests_df, "numbers": numbers_df, "versions": versions}
            print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'kernel_families.md')}")
        else:
            print("note: kernel_families.md is written by a complete run only (all groups and all three versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
