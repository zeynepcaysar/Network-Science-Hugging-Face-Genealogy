"""RQ2 age stage: the attachment kernel Pi(k, age) of the pooled four families and the four matched base models, fitted inside
five age bins and after conditioning on age, with an age-only permutation null and a separability share (KERN-06; D-01, D-07,
D-13; SC4 / D-15).

Run:   python rq2_growth/kernel_age.py [--versions full no_swarm quant_collapsed] [--groups pooled bases]
                                       [--reps-sens 200] [--n-null 200] [--max-workers 1] [--provisional] [--official CSV]
       (after: python rq2_growth/freeze_official.py --check). A --groups subset, fewer than 200 replicates or fewer than 200 null
       draws need --provisional (D-07): the run then marks every row provisional and exits 2 without it.
Input: the frozen network through load.py (HFG_DATA replaces data/), the date supplement (load.supplement_sec, on by default) and
       the frozen official list (md5-checked by rq2lib.official.read_official before anything is computed, and against the loaded
       data, WR-03; it only defines the community series). Window: from the full pooled net, as the headline stage (kernel_families).
Steps: per version one pooled four-family net and its age pieces (rq2lib.agekernel.age_pieces: the exposure pieces cut at the age
       edges 30, 90, 180 and 365 days since the parent's own pool entry; a hit's age is t - 1 - entry_sec, the second-before
       convention of the month assignment, so every hit sits in a (calendar month, age bin, degree) cell with exposure). Groups:
       pooled and the four matched base units (their base_25m window); series all parents and community (official parents removed).
       Per (version, group, series), in the order of the fit column:
       - age_bin:<label> x 5: the fit A_k = (k + a)^beta inside one age bin, with a factor per calendar month, on the degrees up to the
         pooled headline k_trunc of the same group, series and version (k_max column; fixed from the original sample, D-01: it is the
         k_trunc of the conditioned row, which equals that of the plain headline row of kernel_families because splitting by age
         changes no (parent, degree) pair);
       - conditioned: one kernel across all bins with a factor per (calendar month, age bin): the kernel after conditioning on age;
       each with the two-way Poisson(1) pigeonhole bootstrap of rq2lib.bootstrap (--reps-sens replicates, the shared weights of the
       version, net_key pooled4), the age-only null (--n-null draws of agekernel.null_hits from the stream
       load.rng_for('kernel_age_null', version, group, series, j), refitted; the null band is the 2.5% and 97.5% percentiles; the
       null's mean beta is about 0 by construction, so the band is a precision diagnostic of the refit and no test: the table has no
       outside-null column, IN-01; a null that keeps the degree structure, for example age labels permuted within degree class and
       calendar month, is deferred to Phase 7) and delayed_hit_share (hits on delayed parents over the row's hits). Pi(k, age)
       itself is tabulated on degree class x age bin with calendar-month factors. Separability of the rank-1 model c_m f(k) g(age) is
       reported two ways (WR-03): the interaction deviance D_rank1 - D_sat against the saturated model in (k, age), divided by the
       design effect of the conditioned row's beta (a first-order one-parameter approximation; the quasi-Poisson dispersion
       D_sat / df_sat where that is not usable) with its chi-square p-value; and the share 1 - (D_rank1 - D_sat) / (D_degree - D_sat)
       against a month-and-degree model, with percentile limits from the same replicate weights (a row whose limits exclude its own
       point share is flagged).
Edge-use share (SC4, D-15): both tables carry n_edges_pool (edges whose parent is in the (group, series) pool, any date or use
       code: the denominator of params_{version}.csv) and edge_use_share. A fits row's share is n_hits / n_edges_pool, n_hits being the
       hits in its fit (degrees up to k_max, its age bin or all bins; with no headline k_trunc, because every degree class is thin, no
       row has a fit and every row shows 0 hits next to the reason in fit_note); the five age-bin rows' n_hits add up to the conditioned
       row's, and that row's share equals the plain headline row's. A table row's share is the summed events of its (group, series) over all
       classes and bins (every hit the Pi(k, age) IPF uses) over n_edges_pool, repeated on every row of that (group, series).
Output (results/rq2/, HFG_RESULTS replaces results/): kernel_age_fits_{version}.csv, kernel_age_table_{version}.csv,
       kernel_age_pi_k.png (pooled, all parents, one panel per version, Pi(k | age bin) for the five bins), numbers_kernel_age.csv
       and kernel_age.md (a complete run only: both groups, all three versions). Written only through load.save_table and
       load.save_fig; floats carry 8 significant digits and no file holds a date or time of the run, so a rerun gives the same
       bytes, whatever --max-workers is. fit_note is empty on a fitted row; a row that cannot be fitted keeps empty a and beta and the
       reason (never dropped). a_at_bound and converged are False on such a row, which is "not fitted" and not a failed fit:
       read them only where fit_note is empty (IN-04).
Coverage: pooled and the four matched bases x all parents and community x three versions, five age bins and the conditioned fit.
Runtime and memory: one task per (version, group set) in its own worker process (max_tasks_per_child=1): pooled in one task, the
       four bases in another, so six tasks run at --max-workers 6. The cost is the replicates and the null draws: about 0.1 s per
       row and replicate and about 0.05 s per null fit.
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
from rq2lib import agekernel, bins, bootstrap, events, exposure, figure, groups, kernel, note, official, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_age"
RQ = "rq2"
NET_KEY = families.NET_KEY_POOLED  # the stream label of the pooled four-family net: the weights are those of kernel_families
NULL_LABEL = "kernel_age_null"     # first label of every null stream, see load.rng_for
GROUP_CHOICES = ("pooled", "bases")
SERIES_RUN = ("all", "community")
AGE_FITS = tuple("age_bin:" + label for label in agekernel.AGE_BINS)
FITS = AGE_FITS + ("conditioned",)
GROUPS_SHOWN = ("pooled",) + tuple("base:" + label for label in params.BASE_LABELS)  # the groups of the note tables, in params order
OUTPUTS = (tuple(f"kernel_age_{kind}_{version}.csv" for kind in ("fits", "table") for version in load.VERSIONS)
           + ("kernel_age_pi_k.png", "numbers_kernel_age.csv", "kernel_age.md"))
FITS_COLUMNS = ("version", "group", "series", "window", "fit", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "a_at_bound",
                "converged", "k_max", "n_hits", "n_edges_pool", "edge_use_share", "delayed_hit_share", "null_beta_mean",
                "null_beta_lo", "null_beta_hi", "n_boot", "n_boot_failed", "n_boot_unconverged", "n_null", "fit_note",
                "official_md5", "provisional")
FITS_TEXT = ("version", "group", "series", "window", "fit", "fit_note", "official_md5")
FITS_INT = ("k_max", "n_hits", "n_edges_pool", "n_boot", "n_boot_failed", "n_boot_unconverged", "n_null")
FITS_BOOL = ("a_at_bound", "converged", "provisional")
TABLE_COLUMNS = ("version", "group", "series", "window", "n_edges_pool", "edge_use_share", "class", "k_lo", "k_hi", "age_bin", "events",
                 "exposure_days", "n_parents", "pi_given_age", "age_profile")
TABLE_INT = ("n_edges_pool", "class", "k_lo", "k_hi", "events", "n_parents")
DEFAULT_REPS = bootstrap.N_BOOT_SENS  # D-07: a sensitivity run, 200 replicates
DEFAULT_NULL = 200
NULL_START = (0.0, 0.0)  # (log a, beta) start of a null refit: the null's beta is about 0
SECONDS_PER_DAY = bootstrap.SECONDS_PER_DAY


# ---------------------------------------------------------------- units of one net
def units_of(net, rep, bounds, months, wanted):
    """The groups of one net: (group, node mask or None, window label, month mask or None) in params order."""
    start, end = rep["start"], rep["end"]
    units = []
    if "pooled" in wanted:
        units.append(("pooled", None, "family", None))
    if "bases" in wanted:
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], "base_25m", groups.month_mask(months, bounds, *span)))
    return units


def percentile_band(values):
    """(mean, 2.5%, 97.5%) of the finite values, NaN triple when there are none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5], method="linear")
    return float(values.mean()), float(lo), float(hi)


def usable(p):
    """A reweighted table can be fitted: it has hits in at least two degree classes."""
    return bool(p["n_hits"] > 0 and int((p["h_mc"].reshape(p["n_months"], p["n_classes"]).sum(axis=0) > 0).sum()) >= 2)


def null_betas(rds, version, group, series, n_null):
    """beta of the age-only null refits: float array (rows x n_null), NaN for a row without a fit or a draw that cannot be fitted.

    Draw j uses the stream load.rng_for('kernel_age_null', version, group, series, j); the rows of the (group, series) take
    their draws from it in the order of rds. A row with a fit_note draws nothing, so the stream a later row sees depends on which
    earlier rows have a fit (fixed by the data and the cut-off, so a rerun is exact); a draw that cannot be refitted still uses its
    numbers, so a failed refit moves no other row.
    """
    out = np.full((len(rds), n_null), np.nan)
    for j in range(n_null):
        rng = load.rng_for(NULL_LABEL, version, group, series, j)
        for i, rd in enumerate(rds):
            if rd["fit_note"]:
                continue
            drawn = agekernel.null_hits(rd, rng)
            p = kernel.reweight(rd["p_fit"], drawn[rd["kept_idx"]], rd["p_fit"]["expo"])
            if not usable(p):
                continue
            try:
                out[i, j] = kernel.fit_prepared(p, start=NULL_START)["beta"]
            except ValueError:
                continue
    return out


def separability_of(ctx, rd, reps, deff):
    """The separability of the conditioned row on its kept degrees: share with bootstrap limits, deviances, and the scaled interaction test.

    The table is the row's cells with k <= k_trunc on (calendar month, degree class, age bin); every replicate reweights hits and
    exposure with the weights of replicate r of the version (bootstrap.draw_weights), as bootstrap.run does, and refits the models
    with the tolerance of the point estimate. deff is the deff_beta of the conditioned row: the interaction deviance D_rank1 - D_sat
    is divided by it (agekernel.scaled_interaction, a first-order one-parameter approximation) or, where it is not usable, by the
    quasi-Poisson dispersion. Keys: share, share_lo, share_hi, share_outside_ci (the point share lies outside its own limits, which
    the Poisson weights' overdispersion can cause), d_null, d_degree, d_rank1, d_sat, df, scale, scale_source, stat, p. NaN (and
    scale_source "none") where the row has no kept degrees or no replicate gives a share.
    """
    nan = float("nan")
    out = {"share": nan, "share_lo": nan, "share_hi": nan, "share_outside_ci": False, "d_null": nan, "d_degree": nan, "d_rank1": nan,
           "d_sat": nan, "df": nan, "scale": nan, "scale_source": "none", "stat": nan, "p": nan}
    k_max = rd["k_trunc"]
    n_bins = ctx["pieces"]["n_bins"]
    if k_max is None or not len(rd["cells"]):
        return out
    flat, shape, keep = agekernel.dense_index(rd["cells"], rd["cls_of_k"], n_bins, k_max=k_max)
    size = int(np.prod(shape))
    flat = flat[keep]
    hits = np.bincount(flat, weights=rd["cells"]["hits"].to_numpy(np.float64)[keep], minlength=size)
    expo = np.bincount(flat, weights=rd["cells"]["exposure_s"].to_numpy(np.float64)[keep], minlength=size)
    point = agekernel.separability(hits, expo, *shape)
    df, df_sat = agekernel.interaction_df(expo, *shape)
    test = agekernel.scaled_interaction(point["d_rank1"], point["d_sat"], df, deff, df_sat)
    kept = np.flatnonzero(keep)
    shares = np.full(reps, nan)
    for r in range(reps):
        wp, wu = bootstrap.draw_weights(ctx, r)
        cell_hits = np.bincount(rd["hit_cell"], weights=wp[rd["hit_parent"]] * wu[rd["hit_uploader"]], minlength=len(rd["cells"]))
        cell_expo = rd["xt"] @ wp
        h = np.bincount(flat, weights=cell_hits[kept], minlength=size)
        e = np.bincount(flat, weights=cell_expo[kept], minlength=size)
        shares[r] = agekernel.separability(h, e, *shape)["share"]
    _, lo, hi = percentile_band(shares)
    n_failed = int((~np.isfinite(shares)).sum())
    if n_failed:  # percentile_band drops them, so the limits rest on fewer replicates than asked for
        print(f"warning: separability: {n_failed} of {reps} replicates gave no share and are left out of the limits", flush=True)
    outside = bool(np.isfinite(point["share"]) and np.isfinite(lo) and (point["share"] < lo or point["share"] > hi))
    if outside:
        print(f"warning: separability: the share {point['share']:.4g} lies outside its own limits [{lo:.4g}, {hi:.4g}]", flush=True)
    out.update({"share": point["share"], "share_lo": lo, "share_hi": hi, "share_outside_ci": outside, "d_null": point["d_null"],
                "d_degree": point["d_degree"], "d_rank1": point["d_rank1"], "d_sat": point["d_sat"], "df": df, "scale": test["scale"],
                "scale_source": test["scale_source"], "stat": test["stat"], "p": test["p"]})
    return out


def delayed_share(ctx, delayed, node_mask, stratum_mask, k_max):
    """(share, n): the share of the row's hits whose parent is delayed, and the number of hits it is a share of."""
    if k_max is None:
        return float("nan"), 0
    keep = stratum_mask[ctx["hit_month"]] & (ctx["hit_k"] <= int(k_max))
    if node_mask is not None:
        keep &= node_mask[ctx["hit_parent"]]
    n = int(keep.sum())
    return (float(delayed[ctx["hit_parent"][keep]].mean()) if n else float("nan")), n


def age_table_rows(ctx, rd, node_mask, stratum_mask, version, group, series, window, n_edges_pool):
    """The Pi(k, age) rows of one (group, series): the table frame in TABLE_COLUMNS order, and its events total.

    rd is the conditioned row (all degrees of the strata of the group); the dense table is (calendar month, degree class,
    age bin) over every cell, thin classes included (n_parents says which they are). n_parents counts the distinct parents with
    exposure at a degree of the class inside the age bin.
    """
    n_bins = ctx["pieces"]["n_bins"]
    cells, classes, cls_of_k = rd["cells"], rd["classes"], rd["cls_of_k"]
    flat, shape, _ = agekernel.dense_index(cells, cls_of_k, n_bins)
    size = int(np.prod(shape))
    hits = np.bincount(flat, weights=cells["hits"].to_numpy(np.float64), minlength=size)
    expo = np.bincount(flat, weights=cells["exposure_s"].to_numpy(np.float64), minlength=size)
    fitted = agekernel.age_table(hits, expo, *shape)
    pieces = ctx["pieces"]
    keep = stratum_mask[pieces["month"]]
    if node_mask is not None:
        keep &= node_mask[pieces["node"]]
    width = shape[1] * n_bins
    key = (pieces["node"][keep].astype(np.int64) * shape[1] + cls_of_k[pieces["k"][keep]]) * n_bins + pieces["age_bin"][keep]
    n_parents = np.bincount(np.unique(key) % width, minlength=width).reshape(shape[1], n_bins)
    events_cb = hits.reshape(shape).sum(axis=0)
    days_cb = expo.reshape(shape).sum(axis=0) / SECONDS_PER_DAY
    total = int(round(events_cb.sum()))
    cls, bin_ = np.nonzero(days_cb > 0)
    order = np.lexsort((bin_, cls))
    cls, bin_ = cls[order], bin_[order]
    share = total / n_edges_pool if n_edges_pool else float("nan")
    frame = pd.DataFrame({
        "version": version, "group": group, "series": series, "window": window, "n_edges_pool": n_edges_pool, "edge_use_share": share,
        "class": cls.astype(np.int64), "k_lo": classes["k_lo"].to_numpy(np.int64)[cls], "k_hi": classes["k_hi"].to_numpy(np.int64)[cls],
        "age_bin": np.array(agekernel.AGE_BINS, dtype=object)[bin_], "events": np.rint(events_cb[cls, bin_]).astype(np.int64),
        "exposure_days": days_cb[cls, bin_], "n_parents": n_parents[cls, bin_].astype(np.int64),
        "pi_given_age": fitted["pi_given_age"][cls, bin_], "age_profile": fitted["age_profile"][cls, bin_]})
    return frame[list(TABLE_COLUMNS)], total


def age_unit(ctx, delayed, node_mask, month_mask, version, group, series, window, spec):
    """Every row, the table and the numbers of one (group, series) on the age context: {"rows", "table", "numbers"}."""
    reps, n_null, n_months = spec["reps_sens"], spec["n_null"], len(ctx["months"]) // ctx["pieces"]["n_bins"]
    n_bins = ctx["pieces"]["n_bins"]
    masks = [agekernel.strata_mask(n_months, n_bins, month_mask, [b]) for b in range(n_bins)]
    masks.append(agekernel.strata_mask(n_months, n_bins, month_mask))
    cond = bootstrap.row_data(ctx, truncate=True, node_mask=node_mask, month_mask=masks[-1], k_min=0)
    k_trunc = cond["k_trunc"]
    k_max = None if k_trunc is None else int(k_trunc)
    rds = [bootstrap.row_data(ctx, truncate=True, node_mask=node_mask, month_mask=m, k_min=0, k_max=-1 if k_max is None else k_max)
           for m in masks[:-1]] + [cond]
    boots = bootstrap.run(ctx, rds, reps)
    nulls = null_betas(rds, version, group, series, n_null)
    rows = []
    for i, (fit, rd, boot, mask) in enumerate(zip(FITS, rds, boots, masks)):
        stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
        share, n_delayed_base = delayed_share(ctx, delayed, node_mask, mask, k_max)
        if n_delayed_base != rd["n_hits"]:
            raise ValueError(f"{version} {group} {series} {fit}: {n_delayed_base} hits in the delayed-share mask, {rd['n_hits']} in the row")
        mean, lo, hi = percentile_band(nulls[i])
        beta = stats["beta"]
        # no headline k_trunc: every row shows the reason of the conditioned row (all-thin pool, or no hits) and keeps no cell, so
        # its n_hits and edge-use share are 0 (no estimate uses a hit, D-15) and the five bins still add up to the conditioned row
        fit_note = rd["fit_note"] if k_max is not None else cond["fit_note"]
        n_hits = rd["n_hits"]
        rows.append({
            "version": version, "group": group, "series": series, "window": window, "fit": fit, "a": stats["a"], "a_lo": stats["a_lo"],
            "a_hi": stats["a_hi"], "beta": beta, "beta_lo": stats["beta_lo"], "beta_hi": stats["beta_hi"],
            "a_at_bound": stats["a_at_bound"], "converged": stats["converged"],
            "k_max": float("nan") if k_max is None else k_max, "n_hits": n_hits, "n_edges_pool": rd["n_edges_pool"],
            "edge_use_share": n_hits / rd["n_edges_pool"] if rd["n_edges_pool"] else float("nan"), "delayed_hit_share": share,
            "null_beta_mean": mean, "null_beta_lo": lo, "null_beta_hi": hi,
            "n_boot": stats["n_boot"], "n_boot_failed": stats["n_boot_failed"], "n_boot_unconverged": stats["n_boot_unconverged"],
            "n_null": n_null, "fit_note": fit_note,
            "official_md5": spec["stamps"]["official_md5"], "provisional": spec["stamps"]["provisional"]})
        print(f"note: {version} {group} {series} {fit}: beta = {beta:.4g} [{stats['beta_lo']:.4g}, {stats['beta_hi']:.4g}], "
              f"null [{lo:.3g}, {hi:.3g}], k_max = {k_max}, {n_hits:,} hits, {stats['n_boot_failed']} failed and "
              f"{stats['n_boot_unconverged']} unconverged replicates{', ' + fit_note if fit_note else ''}", flush=True)
        if not fit_note and not stats["converged"]:
            print(f"warning: {version} {group} {series} {fit}: the fit did not converge", flush=True)
    table, events_total = age_table_rows(ctx, cond, node_mask, masks[-1], version, group, series, window, cond["n_edges_pool"])
    sep = separability_of(ctx, cond, reps, stats["deff_beta"])  # stats: the conditioned row, the last of the loop
    cond_row = rows[-1]
    numbers = [(version, group, series, name, value) for name, value in (
        ("conditioned_beta", cond_row["beta"]), ("conditioned_beta_lo", cond_row["beta_lo"]), ("conditioned_beta_hi", cond_row["beta_hi"]),
        ("conditioned_n_hits", cond_row["n_hits"]), ("conditioned_edge_use_share", cond_row["edge_use_share"]),
        ("table_events", events_total), ("table_edge_use_share", table["edge_use_share"].iloc[0] if len(table) else float("nan")),
        ("separability_share", sep["share"]), ("separability_share_lo", sep["share_lo"]), ("separability_share_hi", sep["share_hi"]),
        ("separability_share_outside_ci", sep["share_outside_ci"]), ("separability_d_null", sep["d_null"]),
        ("separability_d_degree", sep["d_degree"]), ("separability_d_rank1", sep["d_rank1"]), ("separability_d_sat", sep["d_sat"]),
        ("separability_interaction_df", sep["df"]), ("separability_interaction_scale", sep["scale"]),
        ("separability_interaction_scale_source", sep["scale_source"]), ("separability_interaction_stat", sep["stat"]),
        ("separability_interaction_p", sep["p"]))]
    return {"rows": rows, "table": table, "numbers": numbers}


# ---------------------------------------------------------------- task (one worker process each)
def age_task(spec):
    """One version and one set of groups on the pooled four-family net: every (group, series) row, table and number."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {families.iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    counts = load.edge_use_counts(rep["codes"])
    print(f"note: {version} {'+'.join(spec['groups'])}: {net.n_nodes:,} nodes, {net.n_edges:,} edges, used {counts['used']:,} "
          f"({counts['share_used']:.2%})", flush=True)
    flags = groups.official_flags(net, spec["official"])
    units = units_of(net, rep, bounds, months, spec["groups"])
    ages = agekernel.age_pieces(net, rep, bounds, months)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY, pieces=ages)
    numbers = []
    if spec["first"]:
        numbers += [(version, "pooled", "", name, value) for name, value in (
            ("n_nodes", net.n_nodes), ("n_edges", net.n_edges), ("hits_total", counts["used"]), ("share_used", counts["share_used"]),
            ("n_delayed_parents", int(rep["delayed"].sum())))]
    rows, tables = [], []
    for group, base_mask, window, month_mask in units:
        for series in SERIES_RUN:
            node_mask = families.all_true_to_none(groups.series_mask(flags, series, base_mask))
            done = age_unit(ctx, rep["delayed"], node_mask, month_mask, version, group, series, window, spec)
            rows += done["rows"]
            tables.append(done["table"])
            numbers += done["numbers"]
            gc.collect()
    return {"rows": rows, "tables": tables, "numbers": numbers}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = age_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = families.peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def order_keys(frame):
    """Row order of a frame with group and series columns: params group order, series order, then the order of appearance."""
    return [frame[column].map(vocabulary.index).to_numpy() for column, vocabulary in (("group", params.GROUP_ORDER), ("series", SERIES_RUN))]


def typed_fits(rows):
    """The fits rows of one version as a typed frame in FITS_COLUMNS order (floats rounded to the 8 digits that are written)."""
    frame = pd.DataFrame(rows)[list(FITS_COLUMNS)]
    for column in FITS_TEXT:
        frame[column] = frame[column].astype(str)
    for column in FITS_BOOL:
        frame[column] = frame[column].astype(bool)
    for column in FITS_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in FITS_COLUMNS:
        if column not in FITS_TEXT + FITS_BOOL + FITS_INT:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    keys = order_keys(frame) + [frame["fit"].map(FITS.index).to_numpy()]
    return frame.iloc[np.lexsort(keys[::-1])].reset_index(drop=True)


def typed_table(frames):
    """The Pi(k, age) rows of one version as a typed frame in TABLE_COLUMNS order, ordered by group, series, class, age bin."""
    frame = pd.concat(frames, ignore_index=True)
    for column in TABLE_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in ("edge_use_share", "exposure_days", "pi_given_age", "age_profile"):
        frame[column] = frame[column].astype(float).map(lambda v: float(format(v, ".8g")))
    bin_order = frame["age_bin"].map(agekernel.AGE_BINS.index).to_numpy()
    keys = order_keys(frame) + [frame["class"].to_numpy(np.int64), bin_order]
    return frame.iloc[np.lexsort(keys[::-1])].reset_index(drop=True)[list(TABLE_COLUMNS)]


# ---------------------------------------------------------------- the figure
FIGURE_CAPTION = (
    "Pooled four families, all parents: Pi(k)/Pi(1) inside each age bin (days since the parent's pool entry), with a factor per "
    "calendar month. Lines are the fits (k + a)^beta of each bin on the degrees up to the headline k_trunc, with 95% percentile "
    f"limits of the two-way cluster bootstrap. Classes with fewer than {bins.MIN_PARENTS} distinct parents in the bin are left "
    "off. The dotted line is linear attachment (beta = 1).")
BIN_COLORS = ("#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7")  # Okabe-Ito, colour-blind safe, one per age bin
BIN_MARKERS = ("o", "s", "^", "v", "D")
BIN_LINES = ("-", "--", "-.", (0, (3, 1, 1, 1)), ":")


def age_figure(table, fits, versions):
    """One panel per version: Pi(k)/Pi(1) inside each of the five age bins of the pooled all-parents series, with the fitted curves."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, len(versions), sharex=True, sharey=True, figsize=(4.6 * len(versions) + 0.6, 5.4), squeeze=False)
    k_top = 10.0
    for ax, version in zip(axes[0], versions):
        handles = []
        sel = families.select(table, version=version, group="pooled", series="all")
        for b, label in enumerate(agekernel.AGE_BINS):
            part = sel[(sel["age_bin"] == label) & (sel["n_parents"].astype(float) >= bins.MIN_PARENTS)]
            pi = part["pi_given_age"].astype(float).to_numpy()
            k_lo, k_hi = part["k_lo"].astype(float).to_numpy(), part["k_hi"].astype(float).to_numpy()
            ok = np.isfinite(pi) & (pi > 0)
            x = np.where(k_lo == k_hi, k_lo, (k_lo + k_hi) / 2)
            x = np.where(k_lo < 1, figure.X0, x)
            ax.plot(x[ok], pi[ok], linestyle="none", marker=BIN_MARKERS[b], color=BIN_COLORS[b], markersize=4.5, alpha=0.9)
            row = families.select(fits, version=version, group="pooled", series="all", fit=AGE_FITS[b])
            row = row.iloc[0] if len(row) else None
            top = float(x[ok].max()) if ok.any() else 1.0
            k_top = max(k_top, top)
            if row is not None and np.isfinite(float(row["beta"])) and ok.any():
                grid = np.geomspace(1.0, max(top, 2.0), 80)
                ax.plot(grid, ((grid + float(row["a"])) / (1 + float(row["a"]))) ** float(row["beta"]), color=BIN_COLORS[b],
                        linestyle=BIN_LINES[b], linewidth=1.3)
            handles.append(Line2D([0], [0], color=BIN_COLORS[b], linestyle=BIN_LINES[b], marker=BIN_MARKERS[b], markersize=4.5,
                                  label=families.beta_label(label, row)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(handles=handles, loc="upper left", fontsize=6.5, frameon=False, title="age since entry", title_fontsize=7)
        ax.set_title(version)
        ax.set_xlabel("degree k (children so far; classes at their midpoint)")
    ticks = [10 ** n for n in range(int(np.ceil(np.log10(k_top))) + 1)]
    grid = np.geomspace(1.0, k_top, 50)
    for ax in axes[0]:
        ax.plot(grid, grid, linestyle=":", color="grey", linewidth=1.0)
        ax.set_xticks([figure.X0, *ticks])
        ax.set_xticklabels(["0", *[str(t) for t in ticks]])
        ax.set_xlim(figure.X0 / 1.4, k_top * 1.6)
    axes[0][0].set_ylabel(r"$\Pi(k\,|\,\mathrm{age\ bin})\,/\,\Pi(1\,|\,\mathrm{age\ bin})$")
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the generated note
HEADLINE_TEMPLATE = (
    "**Headline ({head}, the four families pooled, all parents), after conditioning on age:** one kernel across the five age bins "
    "with a factor per calendar month and age bin has {conditioned_text} (95% percentile limits of the two-way cluster bootstrap, "
    "{n_boot} replicates). Inside the age bins: {bin_text}. Separability of the rank-1 model against the model "
    "saturated in degree and age: {separability}.")
CAVEAT_TEMPLATES = {
    "bins": "Age is the time since the parent's own pool entry; a hit at second t is placed by the second before it (t - 1), so a child "
            "at entry + 30 days is in 0-30d and one a second later in 30-90d. Age bins (days since pool entry): 0-30, 30-90, "
            "90-180, 180-365 and 365 or more (AGE_EDGES_DAYS = (30, 90, 180, 365); the edges are a choice of this project).",
    "delayed": "Delayed entry: a parent that is undated, or was created after its first child, enters the pool at its first child's "
               "second, so its age counts from that entry; delayed_hit_share in every row of kernel_age_fits_{version}.csv is the "
               "share of the row's hits that fall on such parents.",
    "null": "Null (D-13, Pitfall 3): the age-only null redistributes the hits of every (calendar month, age bin) stratum over the degree "
            "classes in proportion to exposure (the refit keeps the part that lands at or below k_max), so the null's mean beta is about "
            "0 by construction and an observed beta outside the null band is expected; it says nothing about the mechanism, so the "
            "table has no outside-null column and the band is kept only as a precision diagnostic of the refit. The informative "
            "quantities are the within-bin betas and the beta after conditioning on age, with their cluster-bootstrap CIs. The band "
            "is wide where a row has few hits at high degrees, because (a, beta) are weakly identified when the kernel is flat; a wide "
            "band says how precise the refit is, not what the kernel is. A null that keeps the degree structure (for example age "
            "labels permuted within degree class and calendar month) would test the age effect itself; it is deferred to Phase 7.",
    "cutoff": "Cut-off (D-01): every row of one (group, series) is fitted on the degrees up to the pooled headline k_trunc of the same "
              "group, series and version (the k_max column), fixed from the original sample, so the age bins are compared on one "
              "degree range; every interval is conditional on that cut-off. A bin with fewer than {min_fit_classes} non-thin degree "
              "classes has no fit and shows n/a with the reason; it stays in the tables. A (group, series) whose every degree class is "
              "thin has no k_trunc: all its rows show that reason and 0 hits, because no estimate uses them.",
    "separability": "Separability: Poisson deviances of the month-factor model (D_null), the degree model c_m f(k) (D_degree, no age "
                    "effect), the rank-1 model c_m f(k) g(age) (D_rank1) and the model with a free value per (degree class, age bin) "
                    "(D_sat), on the degree classes up to k_trunc. The interaction deviance D_rank1 - D_sat, on the degrees of freedom "
                    "of the (class, bin) cells the rank-1 model cannot reach, is divided by {scale_text} and compared with a "
                    "chi-square distribution: a first-order approximation, because the design effect is that of the conditioned beta, "
                    "a one-parameter statistic, and not of this contrast. The share 1 - (D_rank1 - D_sat) / (D_degree - D_sat) is the "
                    "part of what age adds to a month-and-degree model that one age profile accounts for: 1 means the kernel has the "
                    "same shape in every age bin up to one factor per bin, 0 that all of the age effect is interaction. Its limits are "
                    "percentiles of the same bootstrap replicates; the Poisson weights add overdispersion, which moves the replicate "
                    "shares, so a row whose limits exclude its own point share is flagged in the table ({flagged}).",
    "replicates": "Replicates (D-07): {n_boot} two-way bootstrap replicates per row with the shared weights of the version (a "
                  "sensitivity count, so the limits are rough) and {n_null} null draws per row.",
    "wording": "Wording: results are what the data are consistent with under this model, not statements about why models gain "
               "children; a and beta describe the attachment kernel as a function of degree inside an age bin or after conditioning "
               "on age.",
}


def beta_cell(row):
    """'beta [lo, hi]' of a fits row, or 'n/a (reason)' for a row without a fit."""
    if not np.isfinite(float(row["beta"])):
        return f"n/a ({row['fit_note']})"
    return f"{note.g3(row['beta'])} [{note.g3(row['beta_lo'])}, {note.g3(row['beta_hi'])}]"


def band_cell(row):
    """'[lo, hi]' of the null band of a fits row, or 'n/a'."""
    return "n/a" if not np.isfinite(float(row["null_beta_lo"])) else f"[{note.g3(row['null_beta_lo'])}, {note.g3(row['null_beta_hi'])}]"


def sep_text(numbers, version, group, series):
    """'0.93 [0.88, 0.97]' of the separability share of a (group, series), or 'n/a'."""
    share = families.number_of(numbers, version, group, "separability_share", series)
    if share == "":
        return "n/a"
    lo, hi = (families.number_of(numbers, version, group, f"separability_share_{side}", series) for side in ("lo", "hi"))
    return f"{note.g3(share)} [{note.g3(lo)}, {note.g3(hi)}]" if lo != "" else note.g3(share)


def interaction_text(numbers, version, group, series):
    """'interaction deviance 2.0e+04 on 90 df, scaled 150 (design effect 4.1), p = 1e-20' of a (group, series), or 'n/a'."""
    get = lambda name: families.number_of(numbers, version, group, f"separability_{name}", series)
    if get("d_sat") == "":
        return "n/a"
    value = lambda name: families.or_dash(float(get(name)) if get(name) != "" else float("nan"), note.g3)
    raw = float(get("d_rank1")) - float(get("d_sat"))
    return (f"interaction deviance {note.g3(raw)} on {get('interaction_df') or 'n/a'} df, scaled {value('interaction_stat')} "
            f"({get('interaction_scale_source')} {value('interaction_scale')}), p = {value('interaction_p')}")


def sep_headline(numbers, version, group, series):
    """The headline sentence part: the share with its limits and the scaled interaction test of a (group, series)."""
    share = sep_text(numbers, version, group, series)
    if share == "n/a":
        return "n/a"
    flag = "; its limits exclude the point share" if families.number_of(numbers, version, group, "separability_share_outside_ci", series) == "True" else ""
    return f"share {share} against a month-and-degree model{flag}; {interaction_text(numbers, version, group, series)}"


def flagged_text(numbers, versions):
    """'3 of 36 rows' that are flagged, or 'no row' when none is: rows whose separability limits exclude their own point share."""
    rows = [(v, g, s) for v in versions for g in GROUPS_SHOWN for s in SERIES_RUN]
    n = sum(families.number_of(numbers, v, g, "separability_share_outside_ci", s) == "True" for v, g, s in rows)
    return f"{n} of {len(rows)} rows are flagged" if n else "no row is flagged"


def scale_text(numbers, versions):
    """Which scale divides the interaction deviance in the rows shown: the design effect, the dispersion, or a mix."""
    sources = {families.number_of(numbers, v, g, "separability_interaction_scale_source", s)
               for v in versions for g in GROUPS_SHOWN for s in SERIES_RUN} - {"none"}
    if sources == {"design effect"}:
        return "the design effect deff_beta of the conditioned row"
    if sources == {"dispersion"}:
        return "the quasi-Poisson dispersion D_sat / df_sat (the design effect was not usable)"
    return "the design effect deff_beta of the conditioned row (the quasi-Poisson dispersion D_sat / df_sat where it was not usable; the scale column says which)"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: fits, table, numbers (frames) and versions."""
    fits, numbers, versions = ctx["fits"], ctx["numbers"], ctx["versions"]
    n_boot, n_null = families.number_of(numbers, "", "", "n_boot"), families.number_of(numbers, "", "", "n_null")

    def pick(version, group, series, fit):
        return families.pick(fits, version=version, group=group, series=series, fit=fit)

    head = "no_swarm" if "no_swarm" in versions else versions[0]
    cond = pick(head, "pooled", "all", "conditioned")
    sentence = HEADLINE_TEMPLATE.format(
        head=head, conditioned_text="beta = " + beta_cell(cond), n_boot=n_boot,
        bin_text="; ".join(f"{label} beta = {beta_cell(pick(head, 'pooled', 'all', fit))}"
                           for label, fit in zip(agekernel.AGE_BINS, AGE_FITS)),
        separability=sep_headline(numbers, head, "pooled", "all"))
    lines = ["# The attachment kernel after conditioning on age (KERN-06)", "",
             "Pi(k)/Pi(1) inside five age bins, the fit A_k = (k + a)^beta inside each bin and after conditioning on age (one kernel "
             "across the bins with a factor per calendar month and age bin), the age-only null and the separability share, for the "
             "four families pooled and the four matched base models, on the full, no_swarm and quant_collapsed versions. The figure "
             "and every number below are generated by `rq2_growth/kernel_age.py` from the frozen v1 data.", "",
             "![Pi(k)/Pi(1) inside each age bin, pooled, all parents](kernel_age_pi_k.png)", "", "## Headline", "", sentence, "",
             "## Age bins and delayed entry", "", CAVEAT_TEMPLATES["bins"], "", CAVEAT_TEMPLATES["delayed"],
             "", "## Pooled rows", "",
             "Confidence intervals are 95% percentile limits of the two-way cluster bootstrap. The null band is the 2.5% and 97.5% "
             "percentiles of the beta of the age-only null refits, a precision diagnostic and no test (see Null and separability). The "
             "edge-use share is n_hits / n_edges_pool of the row.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| series | fit | beta [lo, hi] | null band | k_max | n_hits | edge_use_share | "
                  "delayed_hit_share |", "|---|---|---|---|---:|---:|---:|---:|"]
        for series in SERIES_RUN:
            for fit in FITS:
                row = pick(version, "pooled", series, fit)
                lines.append(f"| {series} | {fit} | {beta_cell(row)} | {band_cell(row)} | "
                             f"{families.or_dash(row['k_max'], note.count)} | "
                             f"{note.count(row['n_hits'])} | {families.or_dash(row['edge_use_share'], note.percent)} | "
                             f"{families.or_dash(row['delayed_hit_share'], note.percent)} |")
        lines.append("")
    lines += ["## Null and separability", "", CAVEAT_TEMPLATES["null"], "",
              CAVEAT_TEMPLATES["separability"].format(scale_text=scale_text(numbers, versions), flagged=flagged_text(numbers, versions)), "",
              "| version | group | series | share [lo, hi] | limits exclude the share | interaction deviance and scaled test |",
              "|---|---|---|---|---|---|"]
    for version in versions:
        for group in GROUPS_SHOWN:
            for series in SERIES_RUN:
                flag = families.number_of(numbers, version, group, "separability_share_outside_ci", series) == "True"
                lines.append(f"| {version} | {group} | {series} | {sep_text(numbers, version, group, series)} | {'yes' if flag else 'no'} | "
                             f"{interaction_text(numbers, version, group, series)} |")
    lines += ["", "## Matched base models (base_25m window)", "",
              "The beta of the conditioned row and of each age bin (95% limits), all parents and community. A bin without a fit shows n/a "
              "with the reason.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| group | series | conditioned | " + " | ".join(agekernel.AGE_BINS) + " |",
                  "|---|---|---|" + "---|" * len(agekernel.AGE_BINS)]
        for group in GROUPS_SHOWN[1:]:
            for series in SERIES_RUN:
                lines.append(f"| {group} | {series} | " + " | ".join(
                    beta_cell(pick(version, group, series, fit)) for fit in ("conditioned",) + AGE_FITS) + " |")
        lines.append("")
    lines += ["## Edge-use share (D-15)", "",
              "The edge-use share of the conditioned pooled rows (hits in the fit over the edges whose parent is in the pool, any date or "
              "use code); the Pi(k, age) table counts every hit of its (group, series), also above the cut-off.", ""]
    for version in versions:
        for series in SERIES_RUN:
            row = pick(version, "pooled", series, "conditioned")
            table_share = families.number_of(numbers, version, "pooled", "table_edge_use_share", series)
            lines.append(f"- {version}, series {series}: edge-use share of the conditioned pooled row "
                         f"{families.or_dash(row['edge_use_share'], note.percent)}; of the Pi(k, age) table "
                         f"{families.or_dash(table_share if table_share != '' else float('nan'), note.percent)}.")
    provisional = families.number_of(numbers, "", "", "provisional") == "True"
    lines += ["", "## Caveats", "", f"- {CAVEAT_TEMPLATES['null']}", f"- {CAVEAT_TEMPLATES['cutoff'].format(min_fit_classes=bootstrap.MIN_FIT_CLASSES)}",
              f"- {CAVEAT_TEMPLATES['replicates'].format(n_boot=n_boot, n_null=n_null)}", f"- {CAVEAT_TEMPLATES['wording']}",
              "", "## Inputs", "",
              f"- Window: {families.number_of(numbers, '', '', 'window_start')} to {families.number_of(numbers, '', '', 'window_end')} (UTC).",
              f"- Official list md5: `{families.number_of(numbers, '', '', 'official_md5')}`; date supplement md5: "
              f"`{families.number_of(numbers, '', '', 'supplement_md5')}`.",
              f"- Run state: {'provisional (fewer replicates than the defaults or a subset run)' if provisional else 'final (provisional: False)'}.",
              "", "## Run", "", "`python rq2_growth/kernel_age.py --max-workers 3` (after `python rq2_growth/freeze_official.py --check`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to fit (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=GROUP_CHOICES, default=list(GROUP_CHOICES),
                    help="groups to fit (default: pooled and the four bases; a subset needs --provisional)")
    ap.add_argument("--reps-sens", type=int, default=DEFAULT_REPS,
                    help=f"bootstrap replicates per row (default {DEFAULT_REPS}; fewer need --provisional)")
    ap.add_argument("--n-null", type=int, default=DEFAULT_NULL,
                    help=f"age-only null draws per row (default {DEFAULT_NULL}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks (one version and group set each) run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a --groups subset or fewer replicates or null draws than the defaults")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV,
                    help="frozen official list (default: rq2_growth/external/official_list.csv)")
    args = ap.parse_args()
    for name in ("reps_sens", "n_null", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    partial = set(args.groups) != set(GROUP_CHOICES)
    if (partial or args.reps_sens < DEFAULT_REPS or args.n_null < DEFAULT_NULL) and not args.provisional:
        print(f"error: a --groups subset, fewer than {DEFAULT_REPS} replicates or fewer than {DEFAULT_NULL} null draws would write "
              "final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    wanted = [g for g in GROUP_CHOICES if g in args.groups]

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
    print(f"note: window {families.iso(start)} to {families.iso(end)}, {n_months} months; {args.reps_sens} replicates and "
          f"{args.n_null} null draws per row{' (provisional)' if args.provisional else ''}", flush=True)
    stamps = {"official_md5": official_md5, "supplement_md5": supplement, "provisional": bool(args.provisional)}
    numbers = [("", "", "", name, value) for name, value in (
        ("official_md5", official_md5), ("supplement_md5", supplement), ("window_start", families.iso(start)),
        ("window_end", families.iso(end)), ("min_parents", bins.MIN_PARENTS), ("n_boot", args.reps_sens), ("n_null", args.n_null),
        ("age_edges_days", ";".join(str(d) for d in agekernel.AGE_EDGES_DAYS)), ("ci_type", bootstrap.CI_TYPE),
        ("provisional", bool(args.provisional)))]

    # (c) one task per (version, group set) in its own process; results are collected by key and assembled in the fixed order
    keys = [(version, group) for version in versions for group in wanted]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {
            "version": key[0], "groups": (key[1],), "first": key[1] == wanted[0], "start": start, "end": end, "official": official_df,
            "reps_sens": args.reps_sens, "n_null": args.n_null, "stamps": stamps}) for key in keys}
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

    # (d) the tables, in the vocabulary order
    fits_frames, table_frames = {}, {}
    for version in versions:
        done = [results[k] for k in keys if k[0] == version]
        fits_frames[version] = typed_fits([row for r in done for row in r["rows"]])
        table_frames[version] = typed_table([t for r in done for t in r["tables"]])
        for r in done:
            numbers += r["numbers"]
        print(f"wrote {load.save_table(fits_frames[version], f'kernel_age_fits_{version}', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(table_frames[version], f'kernel_age_table_{version}', RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_age', RQ, float_format=params.FLOAT_FORMAT)}")
    all_fits, all_table = pd.concat(fits_frames.values(), ignore_index=True), pd.concat(table_frames.values(), ignore_index=True)
    print(f"wrote {load.save_fig(age_figure(all_table, all_fits, versions), 'kernel_age_pi_k', RQ)}")
    if not partial and set(versions) == set(load.VERSIONS):
        ctx = {"fits": all_fits, "table": all_table, "numbers": numbers_df, "versions": versions}
        print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'kernel_age.md')}")
    else:
        print("note: kernel_age.md is written by a complete run only (both groups and all three versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
