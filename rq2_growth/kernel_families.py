"""RQ2 headline kernel stage: the attachment kernel Pi(k) and the fit (a, beta) with two-way cluster-bootstrap CIs, written to the
per-version parameter files (KERN-02, KERN-03, KERN-04; D-01, D-04 to D-07).

Run:   python rq2_growth/kernel_families.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--provisional]
       (after: python rq2_growth/freeze_official.py --check). Fewer than 1,000 replicates need --provisional (D-07).
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default)
       and the frozen official list, md5-checked by rq2lib.official.read_official before anything else is computed (D-10). The
       list is also checked against the loaded data (WR-03): input md5s before anything is loaded, the official count per
       family on the full net; a failed check exits 1 before any file is written.
Steps: per version one pooled four-family net (multi-family nodes counted once); the window of the full net (D-06, D-07) for every
       version; the replay of the attachment events with supplemented dates; the exposure pieces and hits; the headline fit
       A_k = (k + a)^beta on the degrees up to k_trunc, the upper edge of the last degree class with at least 30 distinct parents
       (D-01); a two-way Poisson(1) pigeonhole bootstrap on stored arrays (D-05) for percentile CIs of a, beta and Pi(0)/Pi(1);
       the naive likelihood-ratio test of beta = 1 divided by the design effect of the bootstrap (D-06).
Output (results/rq2/, HFG_RESULTS replaces results/): params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv (layout
       and reader: rq2lib.params, D-04; one primary row per file: pooled, all, headline, family) and numbers_kernel_families.csv.
       Written only through load.save_table; floats carry 8 significant digits and no file holds a date or time of the run,
       so a rerun gives the same bytes. provisional is True on every row of a run started with --provisional.
Coverage: this stage fits the pooled group (all parents, headline fit) on the three versions; plan 05-04 adds the four families, the
       four matched base models and the whole network.
Takes about 1 to 2 minutes per version for 200 replicates on the real data.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402

import load  # noqa: E402
from rq2lib import bins, bootstrap, events, exposure, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_families"
RQ = "rq2"
NET_KEY_POOLED = "pooled4"  # stream label of the pooled four-family net (shared by every group fitted from it)
OUTPUTS = tuple(f"params_{version}.csv" for version in load.VERSIONS) + ("numbers_kernel_families.csv",)
GROUP, SERIES, FIT, WINDOW = params.PRIMARY  # the group fitted by this plan: the primary row
DATES = "supplement"  # the date source of every row (P4 D-10)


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


def param_row(version, rd, stats, stamps):
    """One params row (a dict with every PARAM_COLUMNS name) from row_data, summarise output and the run's stamps."""
    share = rd["n_hits"] / rd["n_edges_pool"] if rd["n_edges_pool"] else float("nan")
    return {"version": version, "group": GROUP, "series": SERIES, "fit": FIT, "window": WINDOW, **stats,
            "fit_note": rd["fit_note"], "k_min": rd["k_min"], "k_trunc": or_nan(rd["k_trunc"]),
            "min_parents": rd["min_parents"], "n_classes_fit": rd["n_classes_fit"], "thin_event_share": rd["thin_event_share"],
            "n_thin_below_k_trunc": rd["n_thin_below_k_trunc"], "n_hits": rd["n_hits"], "n_edges_pool": rd["n_edges_pool"],
            "edge_use_share": share, "ci_type": bootstrap.CI_TYPE, "dates": DATES, **stamps, "is_primary": True}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS),
                    help="network versions to fit (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates per row (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required when --reps is below the headline count")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV,
                    help="frozen official list (default: rq2_growth/external/official_list.csv)")
    args = ap.parse_args()
    if args.reps < 1:
        ap.error("--reps must be at least 1")
    if args.reps < bootstrap.N_BOOT and not args.provisional:
        print(f"error: fewer than {bootstrap.N_BOOT} replicates would overwrite the canonical parameter files; "
              "pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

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

    # (b) one window from the pooled full net, used unchanged for every version (D-06, D-07)
    net_full = load.load_net("full", families=params.FAMILIES)
    failed = [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    start, end = events.family_window(net_full)
    months, bounds = exposure.month_bounds(start, end)
    window_start, window_end = iso(start), iso(end)
    print(f"note: window {window_start} to {window_end}, {len(months)} months; {args.reps} replicates"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"n_boot": args.reps, "window_start": window_start, "window_end": window_end, "official_md5": official_md5,
              "supplement_md5": supplement, "provisional": bool(args.provisional)}
    numbers = [("", "", "", name, value) for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", window_start),
        ("window_end", window_end), ("min_parents", bins.MIN_PARENTS), ("n_boot", args.reps),
        ("ci_type", bootstrap.CI_TYPE), ("provisional", bool(args.provisional)))]
    frames = {}

    # (c) per version: replay, pieces, the pooled row, the bootstrap
    for version in versions:
        t0 = time.time()
        net = net_full if version == "full" else load.load_net(version, families=params.FAMILIES)
        dated = net.t[net.t != load.NO_TIME]
        if len(dated) and int(dated.min()) < start:
            print(f"error: {version} has a dated event before the window start {window_start}", file=sys.stderr)
            return 1
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
        counts = load.edge_use_counts(rep["codes"])
        print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} ({counts['share_used']:.2%})",
              flush=True)
        ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY_POOLED)
        rd = bootstrap.row_data(ctx)
        point = bootstrap.point_estimate(rd)
        boot = bootstrap.run(ctx, [rd], args.reps)[0]
        stats = bootstrap.summarise(rd, point, boot)
        row = param_row(version, rd, stats, stamps)
        frames[version] = params.params_frame([row])
        print(f"note: {version} {GROUP} {SERIES} {FIT}: a = {stats['a']:.3g}, beta = {stats['beta']:.4g} "
              f"[{stats['beta_lo']:.4g}, {stats['beta_hi']:.4g}], k_trunc = {rd['k_trunc']}, {rd['n_hits']:,} hits, "
              f"{stats['n_boot_failed']} failed replicates{', ' + rd['fit_note'] if rd['fit_note'] else ''}, "
              f"{time.time() - t0:.0f}s", flush=True)
        if not rd["fit_note"] and not stats["converged"]:
            print(f"warning: {version} {GROUP} {SERIES} {FIT}: the fit did not converge (projected gradient above GRAD_OK)", flush=True)
        numbers += [(version, GROUP, SERIES, name, value) for name, value in (
            ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]),
            ("share_used", counts["share_used"]), ("n_uploaders", ctx["n_uploaders"]))]
        numbers += [(version, GROUP, SERIES, name, row[name]) for name in (
            "a", "beta", "beta_lo", "beta_hi", "k_trunc", "thin_event_share", "edge_use_share", "lr_naive", "p_naive",
            "deff_beta", "p_adj", "n_boot_failed")]

    # (d) the tables: the parameter file of each version and the numbers
    for version in versions:
        print(f"wrote {params.write_params(frames[version], version)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_families', RQ, float_format=params.FLOAT_FORMAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
