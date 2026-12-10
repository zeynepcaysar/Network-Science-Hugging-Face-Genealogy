"""RQ2 real-data fitness stage: do models differ in fitness beyond the attachment kernel, and does a model's fitness predict the
children it gains afterwards? (FIT-01 to FIT-04; D-01 to D-08, D-19, D-20; fitness-rule-3, user decisions U-4 and U-5.)

Run:   python rq2_growth/fitness.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                    [--rule CSV] [--groups PARQUET] [--null CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the first real run belongs to plan 06-09, after the user has seen the rule. The stage calls rq2lib.fitness_real.preflight first
       and refuses (exit 4, nothing written) without a fitness_rule.csv that passes fitness_rule.check_rule, without the frozen groups
       table whose md5 equals its sidecar's, or when fitness_null.csv differs from the null the rule was set from. Plan 06-08 only
       builds the stage and tests it on the fixture.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of the
       kernel stage through rq2lib.params, the committed rule table, the committed M1 null (fitness_null.csv, and fitness_null_ccdf.csv
       beside it for the figure) and the frozen group table (only its md5 is checked here). Window: the pooled four-family window of
       the full version. Nothing is read from the official list and no function that reads an official flag is imported (FIT-01).
Steps: per version one worker process. (1) rq2lib.fitness_real.standard_readings: the pooled reading (the primary row of params) and the
       four family readings (each family's headline row, on the nodes whose first family it is); eta per node is the hits ratio given
       the kernel, divided by the node's same-age cohort ratio (D-01, D-03), and the month factors c_m are recomputed from (a, beta)
       on the reading's own pieces because the params file has none (Pitfall 1). (2) Per reading: coverage (the nodes with at least 10
       hits and their share of the hits, FIT-04), sd of log eta over those nodes, the NB2 overdispersion phi over every pool node
       (overdispersion beyond the kernel, not the spread of fitness itself, Pitfall 3), the share of expected hits above k_trunc (D-04),
       the number of multi-family nodes and of merged cohorts (D-03), and the secondary dedupe readings (D-19: the kernel refitted on
       one hit per uploader, parent and UTC day, phi_dedupe, dedupe_kernel_beta, gain_dedupe). (3) The D-05 hold-out per reading: the
       kernel point refit and eta on the months before fitness_rule.CUTOFF only (the shrunk eta uses the reading's own pre-cutoff phi),
       the gain per hit on the months after it, its 95% interval over --reps parent-cluster replicates that hold the pre-cutoff eta
       fixed, one within-cohort shuffle (gain_shuffle, a single draw, secondary) and the 95th percentile of rq2lib.holdout.N_SHUFFLES
       = 200 within-cohort shuffles (gain_shuffle_p95, the control that the rule reads; computed as in fitness_recovery.py: the
       percentile of the finite gains of the one named stream). (4) The comparison with the committed M1 null (D-20): rank p, the null
       p97.5 and maximum and the observed / null-maximum ratio of phi, sd log eta and gain; the pooled reading against the pooled null
       rows (the headline) and each family reading against the secondary per-family null rows. (5) The pooled reading of each version
       is classified by the committed rule (fitness_rule.classify with the version's thresholds): kernel_beta_lo is the lower limit of
       the Phase 5 two-way cluster-bootstrap interval of the primary row (1,000 replicates, the dependence-aware kernel beta interval of
       D-07), fe_beta the within-node FE statistic on the same pooled context, phi, gain and the gain_shuffle_p95. The label can be
       undetermined (cause signals_disagree or not_finite); it is written exactly as the rule returned it and nothing rewrites it.
       Family readings carry no label: the thresholds are calibrated on the pooled reading.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_{version}.csv (one row per reading: pooled, Llama, Mistral, Qwen, Gemma),
       fitness_nodes_{version}.csv (per node, only the nodes with at least 10 hits of the family readings: FIT-04 keeps every per-node
       eta below that threshold out of every file), fitness_cohorts_{version}.csv (the cohorts of each family reading with their merged
       flag), fitness_params_{version}.csv (the Phase 8 contract of rq2lib.fitness_params: distribution parameters of eta per group, no
       per-node value; stamped with the md5 of the kernel params file and the group table and the rule version), numbers_fitness.csv,
       fitness.md (the generated note, marked preliminary: D-15), fitness_eta_ccdf.png (per version, the CCDF of eta of the pooled
       reading's nodes with at least 10 hits against the min-max band of the M1 null CCDFs) and fitness_holdout.png (per version and
       reading the held-out gain per hit with its interval, the 95th percentile of the shuffles that the rule uses, the single shuffle and
       the null maximum). Written only through load.save_table, note.write_note and load.save_fig after load.use_style(); floats carry 8
       significant digits, no file holds a date or a time of the run, and worker results are collected by key and assembled in order, so a
       rerun gives the same bytes whatever --max-workers is.
Time:  measured on the real data (plan 06-09, 1,000 replicates, --max-workers 3, one task per version): 161 s (quant_collapsed), 139 s
       (no_swarm) and 196 s (full), about 202 s of wall time for the three tasks together plus the output files; peak memory per task
       1.33 GB (quant_collapsed), 1.35 GB (no_swarm) and 1.62 GB (full). The fixture run of tests/test_fitness_stage.py takes a few
       seconds per version.
Matched bases: the four matched base models get their fitness, hold-out and OUT-03 rows in plan 06-12 and their group rows in plan 06-11,
       by Thu 17 Dec, after the checkpoint-2 pack (user decision U-3, D-15); this stage has pooled and the four families only.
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
from rq2lib import (bootstrap, fekernel, fitness, fitness_params, fitness_real, fitness_rule, groups, holdout, kernel,  # noqa: E402
                    note, params)
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import iso, peak_memory_mb  # noqa: E402

STAGE = "fitness"
RQ = "rq2"
READINGS = ("pooled",) + params.FAMILIES  # the pooled reading is the headline (D-20); the families are secondary
LABEL_CODES = {"M0": 0, "M1": 1, "fitness_only": 2, "M2": 3, fitness_rule.UNDETERMINED: -1}  # the numbers file codes the label
EXIT_REFUSED = fitness_real.EXIT_REFUSED
COLUMNS = (
    "version", "reading", "role", "kernel_group", "a", "beta", "k_trunc", "n_pool", "n_hits", "n_selected", "node_share", "hit_share",
    "sd_log_eta", "phi", "phi_converged", "phi_dedupe", "dedupe_kernel_beta", "n_multi_family", "n_cohorts", "n_merged_cohorts",
    "share_above_ktrunc", "pre_a", "pre_beta", "n_pre_hits", "n_post_hits", "gain", "gain_lo", "gain_hi", "gain_shuffle",
    "gain_shuffle_p95", "n_shuffles", "gain_dedupe", "n_null_seeds", "phi_null_finite", "phi_null_p97_5", "phi_null_max", "phi_ratio",
    "phi_rank_p", "phi_null_below", "sd_null_max", "sd_rank_p", "gain_null_finite", "gain_null_max", "gain_rank_p", "kernel_beta",
    "kernel_beta_lo", "fe_a", "fe_beta", "fe_converged", "label", "pa", "fitness", "rule_cause", "rule_reason", "rule_version",
    "rule_md5", "params_md5", "groups_md5", "null_md5", "reps", "provisional")
TEXT = ("version", "reading", "role", "kernel_group", "fe_converged", "label", "pa", "fitness", "rule_cause", "rule_reason", "rule_version",
        "rule_md5", "params_md5", "groups_md5", "null_md5")
BOOLS = ("phi_converged", "provisional")
INTS = ("k_trunc", "n_pool", "n_hits", "n_selected", "n_multi_family", "n_cohorts", "n_merged_cohorts", "n_pre_hits", "n_post_hits",
        "n_shuffles", "n_null_seeds", "phi_null_finite", "phi_null_below", "gain_null_finite", "reps")
NODE_COLUMNS = ("id", "family", "entry_month", "n_hits", "expected", "eta", "eta_shrunk", "share_above_ktrunc")
NODE_INTS = ("n_hits",)
COHORT_COLUMNS = ("family", "month_first", "month_last", "n_nodes", "n_with_hit", "hits", "expected", "ratio", "merged")
COHORT_INTS = ("n_nodes", "n_with_hit", "hits")


def month_text(month):
    """'YYYY-MM' of a month index of exposure.month_bounds (months since 1970-01)."""
    month = int(month)
    return f"{1970 + month // 12:04d}-{month % 12 + 1:02d}"


def round8(values):
    """Floats rounded to the 8 significant digits that are written, so the table holds what the CSV shows."""
    return pd.to_numeric(values).astype(float).map(lambda v: float(format(v, ".8g")))


# ---------------------------------------------------------------- one reading
def share_above(got):
    """Share of the reading's expected hits that comes from pieces above k_trunc (D-04): NaN without a k_trunc or an exposed node."""
    est, share = got["estimate"], got["share_above"]
    use = est["in_pool"] & np.isfinite(share) & (est["expected"] > 0)
    return float((share[use] * est["expected"][use]).sum() / est["expected"][use].sum()) if use.any() else float("nan")


def held_out(inp, node_mask, labels, reps=0, hit_mask=None, controls=True):
    """The D-05 hold-out of one reading: {pre_a, pre_beta, n_pre_hits, n_post_hits, gain, gain_lo, gain_hi, gain_shuffle,
    gain_shuffle_p95, n_shuffles}, all NaN or 0 when the pre-cutoff kernel could not be fitted.

    The kernel and eta are fitted on the months before the cutoff only; the gain is scored on the months after it. controls adds the
    interval (reps parent-cluster replicates, eta held fixed), the single within-cohort shuffle (stream labels + ("single",)) and the
    95th percentile of N_SHUFFLES within-cohort shuffles (stream labels + ("p95",)), taken over the finite gains as in
    fitness_recovery.py. hit_mask keeps the counted hits it marks (the D-19 dedupe).
    """
    nan = float("nan")
    out = {"pre_a": nan, "pre_beta": nan, "n_pre_hits": 0, "n_post_hits": 0, "gain": nan, "gain_lo": nan, "gain_hi": nan,
           "gain_shuffle": nan, "gain_shuffle_p95": nan, "n_shuffles": 0}
    ctx = inp["ctx"]
    pre, post = holdout.cutoff_masks(ctx)
    fit = holdout.pre_kernel(ctx, node_mask, pre, hit_mask)
    out.update(pre_a=fit["a"], pre_beta=fit["beta"], n_pre_hits=fit["n_hits"])
    if not np.isfinite(fit["a"]):
        return out
    pe = holdout.eta_pre(ctx, fit["a"], fit["beta"], pre, node_mask, hit_mask, inp["cohort_family"])
    table = holdout.holdout_table(ctx, fit["a"], fit["beta"], post, node_mask, hit_mask)
    out.update(n_post_hits=table["n_hits"], gain=holdout.gain(table, pe["eta"]))
    if not controls:
        return out
    cohort = pe["estimate"]["cohort"]
    out["gain_lo"], out["gain_hi"] = holdout.interval(holdout.bootstrap_gain(table, pe["eta"], ctx, reps))
    out["gain_shuffle"] = holdout.gain(table, holdout.shuffle_within(pe["eta"], cohort, load.rng_for(*labels, "single")))
    gains = holdout.shuffle_gains(table, pe["eta"], cohort, (*labels, "p95"), holdout.N_SHUFFLES)
    gains = gains[np.isfinite(gains)]
    out["n_shuffles"] = int(len(gains))
    out["gain_shuffle_p95"] = float(np.percentile(gains, 95)) if len(gains) else nan
    return out


def dedupe_phi(inp, node_mask, keep):
    """(phi, kernel beta) on the deduplicated hits (D-19): the truncated kernel refitted on the kept hits, eta and the NB2 phi at that fit."""
    ctx = inp["ctx"]
    rd = bootstrap.row_data(ctx, node_mask=node_mask, truncate=True, hit_mask=keep, k_min=0)
    if rd["fit_note"]:
        return float("nan"), float("nan")
    fit = kernel.fit_prepared(rd["p_fit"])
    est = fitness.estimate_eta(ctx, fit["a"], fit["beta"], node_mask=node_mask, hit_mask=keep, cohort_family=inp["cohort_family"])
    pool = est["in_pool"]
    return float(fitness.fit_phi(est["n"][pool], est["mu"][pool])["phi"]), float(fit["beta"])


def read_null(path, version):
    """The committed null of one version as a frame with float phi, sd_log_eta and gain (an empty cell is NaN); no rows when it has none."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    frame = frame[frame["version"] == version].copy()
    for column in ("phi", "sd_log_eta", "gain"):
        frame[column] = pd.to_numeric(frame[column].replace("", np.nan))
    return frame


def null_columns(null, reading, observed):
    """The comparison of one reading with the null rows of that reading (D-20): seeds, p97.5, maximum, ratio and rank p of phi; maximum
    and rank p of sd log eta and gain. Ratios are observed / null maximum (Pitfall 5); NaN when the null has no such row. n_null_seeds
    counts the rows; phi_null_finite and gain_null_finite the seeds with a value, which are the ones a rank p is read against (a family
    has no value on a simulated network where its kernel cannot be fitted)."""
    part = null[null["reading"] == reading]
    out = {"n_null_seeds": int(len(part))}
    nan = float("nan")
    for column, key, label in (("phi", "phi", "phi"), ("sd_log_eta", "sd_log_eta", "sd"), ("gain", "gain", "gain")):
        values = part[column].to_numpy(float)
        finite = values[np.isfinite(values)]
        top = float(finite.max()) if len(finite) else nan
        out[f"{label}_null_max"] = top
        out[f"{label}_rank_p"] = fitness.rank_p(values, observed[key])
        if label in ("phi", "gain"):
            out[f"{label}_null_finite"] = int(len(finite))
        if label == "phi":
            out["phi_null_p97_5"] = fitness.band(values)["p97_5"]
            out["phi_ratio"] = observed[key] / top if np.isfinite(observed[key]) and top > 0 else nan
            out["phi_null_below"] = int((finite < observed[key]).sum()) if np.isfinite(observed[key]) and len(finite) else None
    return out


# ---------------------------------------------------------------- one version (one worker process)
def run_task(spec):
    """The rows of one version: readings, hold-out, null comparison and rule reading, with the per-node and cohort lists."""
    t0 = time.time()
    version, reps = spec["version"], spec["reps"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    ctx, net, codes, months = inp["ctx"], inp["net"], inp["cohort_family"], inp["months"]
    readings = fitness_real.standard_readings(inp)
    keep = groups.dedupe_hit_mask(ctx, net)
    null = read_null(spec["null"], version)
    stamps = spec["stamps"]
    rows, nodes, cohorts = [], [], []
    for name in READINGS:
        got, est = readings[name], readings[name]["estimate"]
        mask = None if name == "pooled" else codes == params.FAMILIES.index(name)
        hold = held_out(inp, mask, (STAGE, version, name), reps)
        phi_dedupe, dedupe_beta = dedupe_phi(inp, mask, keep)
        gain_dedupe = held_out(inp, mask, (STAGE, version, name, "dedupe"), hit_mask=keep, controls=False)["gain"]
        observed = {"phi": got["phi"], "sd_log_eta": got["sd_log_eta"], "gain": hold["gain"]}
        cover = got["coverage"]
        row = {"version": version, "reading": name, "role": "pooled" if name == "pooled" else "family", "kernel_group": name,
               "a": got["a"], "beta": got["beta"], "k_trunc": got["k_trunc"], **cover, "sd_log_eta": got["sd_log_eta"],
               "phi": got["phi"], "phi_converged": got["phi_fit"]["converged"], "phi_dedupe": phi_dedupe,
               "dedupe_kernel_beta": dedupe_beta, "n_multi_family": inp["n_multi"], "n_cohorts": len(est["cohorts"]),
               "n_merged_cohorts": sum(1 for c in est["cohorts"] if c["merged"]), "share_above_ktrunc": share_above(got),
               **hold, "gain_dedupe": gain_dedupe, **null_columns(null, name, observed), "rule_version": stamps["rule_version"],
               "rule_md5": stamps["rule_md5"], "params_md5": inp["params_md5"], "groups_md5": stamps["groups_md5"],
               "null_md5": stamps["null_md5"], "reps": reps}
        if name == "pooled":
            primary = fitness_real.kernel_row(inp, "pooled")
            fe = fekernel.fit_fe(fekernel.fe_data(ctx))
            signals = {"kernel_beta": float(primary["beta"]), "kernel_beta_lo": float(primary["beta_lo"]), "fe_beta": float(fe["beta"]),
                       "phi": got["phi"], "gain": hold["gain"], "gain_shuffle_p95": hold["gain_shuffle_p95"]}
            verdict = fitness_rule.classify(signals, spec["thresholds"])  # the label is what the rule returns: undetermined stays undetermined
            row.update(kernel_beta=signals["kernel_beta"], kernel_beta_lo=signals["kernel_beta_lo"], fe_a=float(fe["a"]),
                       fe_beta=signals["fe_beta"], fe_converged=str(bool(fe["converged"])), label=verdict["label"],
                       pa="" if verdict["pa"] is None else str(verdict["pa"]),
                       fitness="" if verdict["fitness"] is None else str(verdict["fitness"]), rule_cause=verdict["cause"],
                       rule_reason=verdict["reason"])
            ccdf = fitness.ccdf(est["eta"][got["selected"]])
        rows.append(row)
        print(f"note: {version} {name}: a = {got['a']:.4g}, beta = {got['beta']:.4g}, phi = {got['phi']:.4g}, gain = {hold['gain']:.4g} "
              f"(shuffle p95 {hold['gain_shuffle_p95']:.4g}), {cover['n_selected']:,} nodes with at least {fitness.MIN_HITS} hits"
              f"{', label ' + row['label'] if name == 'pooled' else ''}", flush=True)
        if name != "pooled":  # per-node values only for the nodes with at least 10 hits (FIT-04), family readings only
            index = np.flatnonzero(got["selected"] & mask)
            nodes.append({"id": net.ids[index].astype(str), "family": np.full(len(index), name), "entry_month": np.array(
                [month_text(months[m]) for m in inp["entry_month_index"][index]], dtype=str), "n_hits": est["n"][index],
                "expected": est["expected"][index], "eta": est["eta"][index], "eta_shrunk": got["eta_shrunk"][index],
                "share_above_ktrunc": got["share_above"][index]})
            cohorts += [{"family": name, "month_first": month_text(months[c["month_first"]]),
                         "month_last": month_text(months[c["month_last"]]), "n_nodes": c["n_nodes"], "n_with_hit": c["n_with_hit"],
                         "hits": c["hits"], "expected": c["expected"], "ratio": c["ratio"], "merged": c["merged"]} for c in est["cohorts"]]
    del inp, readings, keep
    gc.collect()
    return {"rows": rows, "nodes": nodes, "cohorts": cohorts, "ccdf": ccdf, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, versions, provisional):
    """fitness_{version}.csv rows as one typed frame ordered by version and reading: text as str, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[list(COLUMNS)].copy()
    order = np.lexsort([frame["reading"].map(READINGS.index).to_numpy(), frame["version"].map(versions.index).to_numpy()])
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].where(frame[column].notna(), "").astype(str)
        elif column in BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = round8(frame[column])
    return frame


def nodes_frame(parts):
    """fitness_nodes_{version}.csv: the family readings' selected nodes in params.FAMILIES order, then node order."""
    frame = pd.concat([pd.DataFrame(part) for part in parts], ignore_index=True)[list(NODE_COLUMNS)]
    for column in NODE_COLUMNS:
        if column in NODE_INTS:
            frame[column] = frame[column].astype("Int64")
        elif column not in ("id", "family", "entry_month"):
            frame[column] = round8(frame[column])
    return frame


def cohorts_frame(rows):
    """fitness_cohorts_{version}.csv: the cohorts of every family reading with their merged flag."""
    frame = pd.DataFrame(rows)[list(COHORT_COLUMNS)]
    for column in COHORT_COLUMNS:
        if column in COHORT_INTS:
            frame[column] = frame[column].astype("Int64")
        elif column == "merged":
            frame[column] = frame[column].astype(bool)
        elif column not in ("family", "month_first", "month_last"):
            frame[column] = round8(frame[column])
    return frame


# ---------------------------------------------------------------- the Phase 8 file and the numbers
def params_rows(part):
    """The fitness_params_{version}.csv rows (one per reading) from the version's rows of the main table."""
    rows = []
    for row in part.to_dict("records"):
        rows.append({"version": row["version"], "group": row["reading"], "a": row["a"], "beta": row["beta"], "kernel_fit": "headline",
                     "phi": row["phi"], "phi_converged": bool(row["phi_converged"]), "n_pool": row["n_pool"], "n_hits": row["n_hits"],
                     "n_selected": row["n_selected"], "hit_coverage": row["hit_share"], "sd_log_eta_selected": row["sd_log_eta"],
                     "phi_null_p97_5": row["phi_null_p97_5"], "phi_null_max": row["phi_null_max"], "cutoff": fitness_rule.CUTOFF,
                     "kernel_params_md5": row["params_md5"], "groups_md5": row["groups_md5"], "rule_version": row["rule_version"],
                     "provisional": bool(row["provisional"])})
    return rows


NUMBER_NAMES = ("n_selected", "hit_share", "sd_log_eta", "phi", "phi_ratio", "phi_rank_p", "gain", "gain_lo", "gain_hi", "gain_shuffle",
                "gain_shuffle_p95", "gain_rank_p", "phi_dedupe", "gain_dedupe", "n_multi_family")  # per version and reading


def number_value(value):
    """A table cell as a numbers value: a missing cell (NaN, NA) is NaN, so its text is empty."""
    return float("nan") if pd.isna(value) else value


def number_rows(table, thresholds):
    """The numbers-file rows (version, family, series, name, value): per version and reading the NUMBER_NAMES, per version the four
    thresholds, the pooled label code (LABEL_CODES, -1 for undetermined) and the pooled rule cause ('none' when there is none)."""
    out = []
    for version in dict.fromkeys(table["version"]):
        part = table[table["version"] == version].set_index("reading")
        for reading in READINGS:
            out += [(version, reading, "", name, number_value(part.loc[reading, name])) for name in NUMBER_NAMES]
        out += [(version, "", "", f"threshold_{name}", value) for name, value in thresholds[version].items()]
        pooled = part.loc["pooled"]
        out += [(version, "", "", "label_code", LABEL_CODES[pooled["label"]]), (version, "", "", "rule_cause", pooled["rule_cause"] or "none")]
    return out


# ---------------------------------------------------------------- the figures
COLORS = {"pooled": "#0072B2", "Llama": "#D55E00", "Mistral": "#009E73", "Qwen": "#CC79A7", "Gemma": "#E69F00"}  # Okabe-Ito
CCDF_CAPTION = (
    "Share of the nodes with at least 10 hits whose fitness eta is at or above each value (pooled reading; eta = 1 is what the kernel "
    "predicts for a node of the same age). Blue line: the observed network. Grey band: the minimum to the maximum over the M1 null "
    "seeds (preferential attachment, no fitness). Above the band is necessary, not sufficient, for fitness. Preliminary.")
HOLDOUT_CAPTION = (
    "Held-out gain per hit of kernel x eta over the kernel alone (eta fitted before 2026-05-01, scored on the months after it). Dots with "
    "bars: the gain and its 95% interval over parent-cluster replicates with the pre-cutoff eta held fixed. Crosses: the 95th percentile "
    "of 200 within-cohort shuffles of eta, the control the rule uses. Grey dots: one shuffle (secondary). Diamonds: the maximum over the "
    "M1 null seeds. A reading with no held-out hit shows no marker. Preliminary.")


def ccdf_figure(observed, null_ccdf, versions):
    """One panel per version: the pooled reading's eta CCDF against the min-max band of the null CCDFs (when the null file has them)."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.4 * len(versions) + 1.0, 4.6), squeeze=False)
    for ax, version in zip(axes[0], versions):
        grid = fitness.ETA_GRID
        if null_ccdf is not None:
            part = null_ccdf[(null_ccdf["version"] == version) & (null_ccdf["reading"] == "pooled")]
            if len(part):
                wide = part.pivot(index="eta", columns="seed", values="share").reindex(grid, method="nearest")
                lo, hi = wide.min(axis=1).to_numpy(float), wide.max(axis=1).to_numpy(float)
                ok = np.isfinite(lo) & np.isfinite(hi)
                ax.fill_between(grid[ok], np.maximum(lo[ok], 1e-6), np.maximum(hi[ok], 1e-6), color="#999999", alpha=0.45, linewidth=0,
                                label="M1 null (min to max)")
        values = np.asarray(observed[version], float)
        ok = np.isfinite(values) & (values > 0)
        ax.plot(grid[ok], values[ok], color=COLORS["pooled"], linewidth=1.6, label="observed (pooled)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fitness eta (1 = as the kernel predicts)", fontsize=8)
        ax.set_title(version)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0][0].set_ylabel("share of nodes with eta at or above", fontsize=8)
    fig.text(0.01, 0.005, CCDF_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def holdout_figure(table, versions):
    """One panel per version: gain per hit with its interval per reading, the shuffle p95, the single shuffle and the null maximum."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.4 * len(versions) + 1.0, 4.8), squeeze=False)
    x = np.arange(len(READINGS))
    for ax, version in zip(axes[0], versions):
        part = table[table["version"] == version].set_index("reading").reindex(list(READINGS))
        g, lo, hi, p95, one, top = (part[c].to_numpy(float) for c in ("gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "gain_shuffle", "gain_null_max"))
        ok = np.isfinite(g) & np.isfinite(lo) & np.isfinite(hi)
        ax.errorbar(x[ok], g[ok], yerr=[np.maximum(g[ok] - lo[ok], 0), np.maximum(hi[ok] - g[ok], 0)], fmt="o", markersize=5,
                    color=COLORS["pooled"], capsize=2, linewidth=1.1, label="gain, 95% interval")
        ax.plot(x[np.isfinite(p95)], p95[np.isfinite(p95)], linestyle="none", marker="x", markersize=7, color="#D55E00", label="shuffle p95 (rule)")
        ax.plot(x[np.isfinite(one)], one[np.isfinite(one)], linestyle="none", marker=".", markersize=6, color="#777777", label="one shuffle")
        ax.plot(x[np.isfinite(top)], top[np.isfinite(top)], linestyle="none", marker="D", markersize=4.5, markerfacecolor="none",
                color="#000000", label="M1 null maximum")
        ax.axhline(0.0, color="grey", linestyle=":", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(READINGS, fontsize=7)
        ax.set_title(version)
    axes[0][0].set_ylabel("held-out gain per hit", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="best")
    fig.text(0.01, 0.005, HOLDOUT_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


# ---------------------------------------------------------------- the generated note
def g(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else format(float(value), ".3g")


def pct(value):
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else f"{float(value):.1%}"


def n_of(value):
    return "n/a" if pd.isna(value) else f"{int(value):,}"


def interval_text(row):
    """'gain [lo, hi]' of one reading, or 'n/a (no held-out hit)'."""
    if pd.isna(row["gain"]):
        return "n/a (no held-out hit)"
    return f"{g(row['gain'])} [{g(row['gain_lo'])}, {g(row['gain_hi'])}]"


def rank_text(row, which):
    """'rank p, above k of n usable null seeds, x null maximum' of phi, or 'rank p (n usable null seeds)' of gain.

    n is the null seeds of the reading that have a value, not the null rows.
    """
    column = "phi" if which == "phi" else "gain"
    if not row["n_null_seeds"]:
        return "no null row"
    usable = int(row[f"{column}_null_finite"])
    if not usable:
        return f"no usable null seed (0 of {int(row['n_null_seeds'])})"
    seeds = f"usable null seed{'s' if usable != 1 else ''}"
    text = f"rank p {g(row[f'{column}_rank_p'])}"
    if which == "phi" and not pd.isna(row["phi_null_below"]):
        return text + f", above {int(row['phi_null_below'])} of {usable} {seeds}, {g(row['phi_ratio'])} x the null maximum"
    return text + f" ({usable} {seeds})"


def verdict_text(row):
    """The pooled rule reading of one version in plain words, from the label and cause exactly as the rule returned them."""
    head = f"- **{row['version']}:** label `{row['label']}`. {row['rule_reason']}."
    if row["label"] != fitness_rule.UNDETERMINED:
        return head
    if row["rule_cause"] == "signals_disagree":
        return (head + " The two fitness signals disagree: the phi test and the hold-out test give different answers, so the rule reads "
                "neither fitness nor preferential attachment for this version and does not choose between them.")
    return head + " A signal the rule needs is not finite (cause: not finite), so the rule reads no label for this version."


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: table (typed frame), thresholds ({version: {name: value}}), versions, reps
    and the run stamps. Nothing in it depends on when or how long the run took."""
    table, versions, stamps = ctx["table"], ctx["versions"], ctx["stamps"]
    provisional = bool(table["provisional"].any())
    pooled = table[table["reading"] == "pooled"]
    n_shuffles = holdout.N_SHUFFLES
    lines = ["# Fitness: eta, overdispersion beyond the kernel and the held-out test (FIT-01 to FIT-04)", "",
             "**Preliminary.** Every fitness number in this note is preliminary until the checkpoint-2 pack is final (D-15)." +
             (" This run is provisional (a subset of the versions or fewer replicates)." if provisional else ""), "",
             "Fitness here is derivability, how readily a model is built upon, estimated given the attachment kernel and blind to the "
             "official flag (FIT-01). Generated by `rq2_growth/fitness.py` from the frozen v1 data, the committed decision rule "
             f"({stamps['rule_version']}), the committed M1 null and the frozen group table; every number below is read from the tables "
             "`fitness_{version}.csv`.", "",
             "![CCDF of eta against the M1 null](fitness_eta_ccdf.png)", "", "![Held-out gain per hit](fitness_holdout.png)", "",
             "## The rule's reading of the pooled network", "",
             f"The rule is {stamps['rule_version']}. It was amended twice, each time after it failed on simulated networks and before the "
             "first real fitness run (user decisions U-4 and U-5; the failed runs and the changes are in `fitness_recovery.md`). What the "
             "research had already seen of the real data by then is disclosed in `checkpoint2.md` (D-18).", "",
             fitness_rule.RULE_TEXT, ""]
    lines += [verdict_text(row) for row in pooled.to_dict("records")]
    lines += ["", "| version | T_phi | T_gain | T_kernel_beta | T_fe_beta |", "|---|---:|---:|---:|---:|"]
    for version in versions:
        t = ctx["thresholds"][version]
        lines.append(f"| {version} | {g(t['phi'])} | {g(t['gain'])} | {g(t['kernel_beta'])} | {g(t['fe_beta'])} |")
    lines += ["", "Family readings carry no label: the thresholds are calibrated on the pooled reading (D-20).", "",
              "## Coverage: nodes with at least 10 hits (FIT-04)", "",
              "A per-node eta is reported only for nodes with at least 10 hits (`fitness_nodes_{version}.csv`); a node with fewer hits has no "
              "per-node value in any file. The selection is for reporting only: phi and the cohort normaliser use every node of the pool.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"### {version}", "", "| reading | pool nodes | nodes with at least 10 hits | share of pool nodes | share of hits |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {r['reading']} | {n_of(r['n_pool'])} | {n_of(r['n_selected'])} | {pct(r['node_share'])} | {pct(r['hit_share'])} |"
                  for r in part.to_dict("records")]
        lines.append("")
    lines += ["## Overdispersion phi against the M1 null (FIT-02, FIT-03)", "",
              f"phi is the NB2 overdispersion of the node hit counts around the kernel: {fitness_params.PHI_LABEL}. It is attenuated by "
              "estimation noise, so it is a floor on the heterogeneity that the kernel does not explain, and it is read against the M1 null, "
              "the same chain on networks grown by preferential attachment without fitness. The pooled rows are the headline; the per-family "
              "null rows are secondary (D-20), because a simulated attachment is not restricted to a family and a simulated node gets its "
              "families by ancestry. A value above the null is necessary, not sufficient, for fitness: the null has no uploader clustering "
              "(bulk uploads of one account to one parent), so a value above it is consistent with fitness and is not separable from other "
              "node-level heterogeneity. The rank p is read with its resolution: with n usable null seeds the smallest rank p "
              "is 1 / (1 + n). A null seed is usable when the kernel of the reading can be fitted on its simulated network; that fails for "
              "many seeds of the family rows, so the rank p of a family can be coarse or missing. "
              "The ratio to the null maximum says how far the observed value is from the largest null value (Pitfall 5).", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"### {version}", "", "| reading | role | sd log eta | phi | null p97.5 | null maximum | phi against the null |",
                  "|---|---|---:|---:|---:|---:|---|"]
        lines += [f"| {r['reading']} | {'headline' if r['role'] == 'pooled' else 'secondary'} | {g(r['sd_log_eta'])} | {g(r['phi'])} | "
                  f"{g(r['phi_null_p97_5'])} | {g(r['phi_null_max'])} | {rank_text(r, 'phi')} |" for r in part.to_dict("records")]
        lines.append("")
    lines += ["## Held-out gain (FIT-02; D-05)", "",
              "The first count of each row is the hits that the pre-cutoff kernel is fitted on, at degrees up to the truncation degree "
              "only; the second is every hit after the cutoff, so the two do not add up to all hits.", "",
              f"The kernel point and eta are fitted on the months before {fitness_rule.CUTOFF} only, and scored on the months after it: the "
              "gain is the Poisson log-likelihood gain per hit of kernel x eta over the kernel alone, with the month factors refitted on the "
              "held-out months for both models. The interval is the 2.5 and 97.5 percentiles over "
              f"{ctx['reps']:,} parent-cluster replicates and is conditional on the pre-cutoff eta; it does not reflect the uncertainty of "
              f"the pre-cutoff fit. The 95th percentile of {n_shuffles} within-cohort shuffles of eta is the control the rule uses: a gain "
              "that does not beat its shuffles is the cohort normaliser at work, not fitness. One shuffle (gain_shuffle) is a single draw "
              "and is shown as a secondary number. Positive gain means eta fitted before the cutoff places held-out hits better than the "
              "kernel alone; it is about prediction, not about why models gain children.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"### {version}", "", "| reading | hits in the pre-cutoff fit / held-out hits | gain per hit [95% interval] | shuffle p95 (rule) | one shuffle "
                  "(secondary) | against the null |", "|---|---:|---|---:|---:|---|"]
        lines += [f"| {r['reading']} | {n_of(r['n_pre_hits'])} / {n_of(r['n_post_hits'])} | {interval_text(r)} | {g(r['gain_shuffle_p95'])} | "
                  f"{g(r['gain_shuffle'])} | {rank_text(r, 'gain')} |" for r in part.to_dict("records")]
        lines.append("")
    lines += ["## Secondary readings and cohorts", "",
              "- The dedupe readings (D-19) are secondary: the kernel, phi and the gain are repeated on one hit per uploader, parent and UTC "
              "day; they never enter the rule.",
              "- The per-family null rows (D-20) are secondary: the family readings are compared with the per-family null rows, the pooled "
              "reading with the pooled ones.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"### {version}", "", "| reading | phi (dedupe) | kernel beta (dedupe) | gain per hit (dedupe) | cohorts | merged cohorts | "
                  "share of expected hits above k_trunc |", "|---|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['reading']} | {g(r['phi_dedupe'])} | {g(r['dedupe_kernel_beta'])} | {g(r['gain_dedupe'])} | {n_of(r['n_cohorts'])} | "
                  f"{n_of(r['n_merged_cohorts'])} | {pct(r['share_above_ktrunc'])} |" for r in part.to_dict("records")]
        lines += ["", f"{n_of(part['n_multi_family'].iloc[0])} multi-family node(s) (in two or more families) are read once, in the first of "
                  f"{', '.join(params.FAMILIES)}; a cohort is a family and a month of entry, and merged cohorts (months joined until a "
                  "cohort has 30 nodes with a hit) are listed in `fitness_cohorts_{version}.csv`.", ""]
    lines += ["## Matched base models", "",
              "The four matched base models (" + ", ".join(params.BASE_LABELS) + ") get their fitness, hold-out and OUT-03 rows in plan 06-12 "
              "and their group rows in plan 06-11, due Thu 17 Dec 2026, after the checkpoint-2 pack (user decision U-3, D-15); this "
              "table has the pooled network and the four families only.", "",
              "## Inputs", "",
              f"- Pre-registration (D-08): rule table md5 `{stamps['rule_md5']}`, null md5 `{stamps['null_md5']}`, group table md5 "
              f"`{stamps['groups_md5']}`.",
              "- Kernel parameter files (md5): " + "; ".join(f"{v} `{pooled[pooled['version'] == v]['params_md5'].iloc[0]}`" for v in versions) + ".",
              f"- Window: {stamps['window_start']} to {stamps['window_end']} (UTC); {ctx['reps']:,} replicates of the gain interval; the month "
              "factors c_m are recomputed from (a, beta) on each reading's own pieces (Pitfall 1).",
              f"- Run state: {'provisional' if provisional else 'final (provisional: False)'}.", "", "## Run", "",
              "`python rq2_growth/fitness.py --max-workers 3` (after the rule table, the null and the group table are committed; the real run "
              "is plan 06-09).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"parent-cluster replicates of the gain interval (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a --versions subset or fewer replicates")
    ap.add_argument("--rule", type=Path, default=None, help="rule table (default: results/rq2/fitness_rule.csv)")
    ap.add_argument("--groups", type=Path, default=None, help="frozen group table (default: rq2_growth/external/groups.parquet)")
    ap.add_argument("--null", type=Path, default=None, help="the null the rule was set from (default: results/rq2/fitness_null.csv)")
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
    try:
        start, end = fitness_real.window()
        null_path = Path(load.results_dir(RQ) / fitness_real.NULL_NAME if args.null is None else args.null)
        thresholds = {v: fitness_rule.thresholds_for(pre["rule"], v) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    stamps = {"rule_md5": pre["rule_md5"], "groups_md5": pre["groups_md5"], "null_md5": pre["null_md5"],
              "rule_version": str(pre["rule"]["rule_version"].iloc[0])}
    print(f"note: window {iso(start)} to {iso(end)}; {args.reps} bootstrap replicates{' (provisional)' if args.provisional else ''}; "
          f"rule {stamps['rule_version']} md5 {pre['rule_md5']}", flush=True)

    # (b) one task per version; results are collected by key and assembled in order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "null": str(null_path),
                                             "thresholds": thresholds[v], "stamps": stamps}) for v in versions}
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

    # (c) the tables, the Phase 8 file, the numbers, the figures and the note
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, bool(args.provisional))
    for v in versions:
        part = table[table["version"] == v].reset_index(drop=True)
        print(f"wrote {load.save_table(part, f'fitness_{v}', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(nodes_frame(results[v]['nodes']), f'fitness_nodes_{v}', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(cohorts_frame(results[v]['cohorts']), f'fitness_cohorts_{v}', RQ, float_format=params.FLOAT_FORMAT)}")
        frame = fitness_params.fitness_params_frame(params_rows(part))
        print(f"wrote {fitness_params.write_fitness_params(frame, v)}")
    stamps = {**stamps, "window_start": iso(start), "window_end": iso(end)}
    rows = [("", "", "", name, value) for name, value in (
        ("reps", args.reps), ("provisional", bool(args.provisional)), ("n_shuffles_default", holdout.N_SHUFFLES), ("min_hits", fitness.MIN_HITS),
        ("cutoff", fitness_rule.CUTOFF), ("rule_version", stamps["rule_version"]), ("rule_md5", stamps["rule_md5"]),
        ("null_md5", stamps["null_md5"]), ("groups_md5", stamps["groups_md5"]), ("window_start", stamps["window_start"]),
        ("window_end", stamps["window_end"]))]
    rows += number_rows(table, thresholds)
    numbers_df = numbers_frame([(STAGE, *row) for row in rows])
    print(f"wrote {load.save_table(numbers_df, 'numbers_fitness', RQ, float_format=params.FLOAT_FORMAT)}")
    null_ccdf_path = null_path.with_name("fitness_null_ccdf.csv")
    null_ccdf = None
    if null_ccdf_path.is_file():
        null_ccdf = pd.read_csv(null_ccdf_path, dtype={"version": str, "reading": str}, encoding="utf-8")
    print(f"wrote {load.save_fig(ccdf_figure({v: results[v]['ccdf'] for v in versions}, null_ccdf, versions), 'fitness_eta_ccdf', RQ)}")
    print(f"wrote {load.save_fig(holdout_figure(table, versions), 'fitness_holdout', RQ)}")
    ctx = {"table": table, "thresholds": thresholds, "versions": versions, "reps": args.reps, "stamps": stamps}
    print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'fitness.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
