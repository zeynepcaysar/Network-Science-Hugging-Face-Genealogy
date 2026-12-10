"""RQ2 fitness sensitivities: the D-02 12-month run and the D-04 all-k run of the estimator, and the matched-base fitness, hold-out and
OUT-03 rows (FIT-01 to FIT-04, OUT-03; D-02, D-04, D-05, D-08, D-15; user decision U-3).

Run:   python rq2_growth/fitness_sensitivity.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                                [--rule CSV] [--groups PARQUET] [--null CSV] [--outside PARQUET] [--size PARQUET]
                                                [--official CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the stage calls rq2lib.fitness_real.preflight first and refuses (exit 4, nothing written) without a fitness_rule.csv that passes
       fitness_rule.check_rule, without the frozen groups table whose md5 equals its sidecar's, or when fitness_null.csv differs from the
       null the rule was set from. The rule, the cutoff, the score, the statistics and the estimators are those of fitness.py; nothing
       here changes them.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of the
       kernel stage through rq2lib.params, the committed rule table, the committed M1 null and the frozen group table (md5 checked
       only), the frozen outside tables and the frozen official list (OUT-03 only; the readings never see them). Window: the pooled
       four-family window of the full version.
Steps: per version one worker process; three runs of the D-01 estimator through rq2lib.fitness_real.standard_readings.
       primary: the whole-life headline run, the same inputs and rows as fitness.py, so its pooled and family rows equal that table.
       span12 (D-02): the pieces and hits in the first 12 months after a node's pool entry only, and the nodes that entered less than 12
       months before the window end are dropped (fitness.estimate_eta span_months=12); checks that the spread of eta is not an artefact
       of long exposure. all_k (D-04): the same chain at the reading's all_k row (a, beta) of the same params file (fitted on all
       degrees, not only up to k_trunc); checks that the truncated fit does not drive the result. Per reading and run: the pool, the nodes with at least 10 hits and their
       share of the hits (FIT-04), sd of log eta over those nodes, the NB2 overdispersion phi over the pool, and the share of
       expected hits above k_trunc (empty where a row has no k_trunc). A non-primary run adds the Spearman rank correlation of its eta with the primary eta over
       the nodes selected in both runs (rho_selected, the headline of the comparison) and of the gamma-shrunk eta over the nodes in both
       pools (rho_shrunk, secondary), each with its node count.
       Readings: the pooled network, the four families and the four matched bases (D-15, U-3). A matched base reads the family reading
       of its family (the family's kernel row, eta and cohorts) restricted to the nodes of its base unit (groups.base_masks): coverage,
       sd of log eta, phi refitted on the base pool nodes, and the share above k_trunc are taken over the base nodes only; a node in
       two base units counts in each. For the base rows of the primary run the D-05 hold-out of the family (the kernel and eta fitted
       before the cutoff, shrunk with the family's pre-cutoff phi) is scored on the base nodes only (holdout.gain with node_weight =
       the base indicator): the gain per hit, its 95% interval over parent-cluster replicates (replicate weight = parent weight x base
       indicator, eta held fixed: conditional on the pre-cutoff eta), one within-cohort shuffle and the 95th percentile of 200 within-
       cohort shuffles, drawn from the streams of fitness.py (rng_for("fitness", version, family, "p95" / "single")) so a base row
       reads the very shuffles of its family row. The M1 null has no base reading (simulated networks carry no matched bases): base
       rows are read against their family rows and their own intervals, not against the null.
       OUT-03 within each base: the partial Spearman of the family eta (nodes with at least 10 hits; and the shrunk eta of the base's
       family parents with a child) with the five outside measures of rankcorr.measure_arrays, controlling for the entry month only (one
       family level), with the same 1,000-replicate parent bootstrap as fitness_outside.py. The official flag of the frozen list enters
       only here, after eta exists (FIT-01); few nodes of a base are official, so those rows are descriptive.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_sensitivity.csv (one row per version, reading, run), fitness_sensitivity_outside.csv
       (OUT-03 rows per version, base, set, measure), numbers_fitness_sensitivity.csv, fitness_sensitivity.md (generated note, marked
       preliminary: D-15) and fitness_sensitivity.png. Written only through load.save_table, note.write_note and load.save_fig after
       load.use_style(); floats carry 8 significant digits, no file holds a date or a time of the run, and worker results are collected by
       key and assembled in order, so a rerun gives the same bytes whatever --max-workers is.
Time:  measured on the real data (plan 06-12, 1,000 replicates, --max-workers 3, one task per version): 112 s (full), 93 s (no_swarm) and
       89 s (quant_collapsed), about 118 s of wall time for the three tasks together plus the output files; peak memory per task 1.45 GB
       (full), 1.21 GB (no_swarm) and 1.29 GB (quant_collapsed). The fixture run of tests/test_fitness_sensitivity.py takes a few seconds.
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
from rq2lib import (bootstrap, fitness, fitness_real, fitness_rule, groups, holdout, note, official, outside, params,  # noqa: E402
                    rankcorr)
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import iso, peak_memory_mb, supplement_md5  # noqa: E402

STAGE = "fitness_sensitivity"
RQ = "rq2"
SPAN = 12  # D-02: months after a node's pool entry that the 12-month run keeps
RUNS = (("primary", "headline", None), ("span12", "headline", SPAN), ("all_k", "all_k", None))  # (run, kernel fit, span_months)
RUN_TEXT = {"primary": "whole life", "span12": "12 months", "all_k": "all-k kernel"}
BASE_FAMILY = {label: family for (label, _, _), family in zip(groups.BASE_PAIRS, params.FAMILIES)}  # a base unit reads its family
READINGS = ("pooled",) + params.FAMILIES + tuple("base:" + label for label in params.BASE_LABELS)
HEADLINE_STREAM = "fitness"  # the first stream label of fitness.py: a base row reads the shuffles of its family row
OUTSIDE_STREAM = "fitness_sensitivity_outside"
SETS = ("headline", "shrunk_all_parents")
SET_TEXT = {"headline": "nodes with at least 10 hits (eta)", "shrunk_all_parents": "family parents with a child (shrunk eta)"}
OUTPUTS = ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv", "numbers_fitness_sensitivity.csv", "fitness_sensitivity.md",
           "fitness_sensitivity.png")
EXIT_REFUSED = fitness_real.EXIT_REFUSED
COLUMNS = (
    "version", "reading", "role", "run", "fit", "span_months", "kernel_group", "a", "beta", "n_pool", "n_selected", "node_share", "hit_share",
    "sd_log_eta", "phi", "phi_converged", "share_above_ktrunc", "rho_selected", "n_both_selected", "rho_shrunk", "n_both_pool", "n_post_hits",
    "gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_shuffle_p95", "n_shuffles", "params_md5", "groups_md5", "reps", "provisional")
TEXT = ("version", "reading", "role", "run", "fit", "kernel_group", "params_md5", "groups_md5")
BOOLS = ("phi_converged", "provisional")
INTS = ("span_months", "n_pool", "n_selected", "n_both_selected", "n_both_pool", "n_post_hits", "n_shuffles", "reps")
OUT_COLUMNS = ("version", "base", "set", "measure", "role", "n", "n_dropped", "rho", "rho_lo", "rho_hi", "rho_unadjusted", "reps", "provisional")
OUT_TEXT = ("version", "base", "set", "measure", "role")
OUT_INTS = ("n", "n_dropped", "reps")
MEASURES = rankcorr.MEASURES  # (name, role): downloads_per_day, downloads_30d, likes, log_params, official


def role_of(reading):
    return "pooled" if reading == "pooled" else ("base" if reading.startswith("base:") else "family")


# ---------------------------------------------------------------- one reading of one run
def share_above(got, pool=None):
    """Share of the reading's expected hits that comes from pieces above k_trunc (D-04): NaN without a k_trunc or an exposed node.

    pool (bool per node) restricts the share to a set of nodes, as a matched base unit; the default is the reading's own pool.
    """
    est, share = got["estimate"], got["share_above"]
    use = (est["in_pool"] if pool is None else pool) & np.isfinite(share) & (est["expected"] > 0)
    return float((share[use] * est["expected"][use]).sum() / est["expected"][use].sum()) if use.any() else float("nan")


def reading_stats(got, mask=None):
    """The coverage, spread, phi and share above k_trunc of a reading, over its own pool or, with mask, over the pool nodes inside mask.

    A matched base takes the family reading (its kernel row, eta and cohorts) and keeps the nodes of its base unit: the pool, the nodes
    with at least 10 hits and their share of the hits are counted there, sd of log eta is taken over those nodes, and the NB2 phi is
    refitted on the base pool nodes (mu is the family reading's cohort-normalised mean, so phi reads overdispersion beyond the kernel).
    """
    if mask is None:
        return {**got["coverage"], "sd_log_eta": got["sd_log_eta"], "phi": got["phi"], "phi_converged": got["phi_fit"]["converged"],
                "share_above_ktrunc": share_above(got)}
    est = got["estimate"]
    pool, selected = est["in_pool"] & mask, got["selected"] & mask
    fit = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    return {**fitness.coverage(est["n"], selected, pool), "sd_log_eta": fitness.sd_log_eta(est["eta"], selected), "phi": fit["phi"],
            "phi_converged": fit["converged"], "share_above_ktrunc": share_above(got, pool)}


def reading_row(version, name, family, run, fit, span, got, ref, mask, stamps, reps):
    """The row of one reading in one run. ref is the primary reading of the same family (None in the primary run); mask restricts a base."""
    row = {"version": version, "reading": name, "role": role_of(name), "run": run, "fit": fit, "span_months": span, "kernel_group": family,
           "a": got["a"], "beta": got["beta"], **reading_stats(got, mask), "params_md5": stamps["params_md5"],
           "groups_md5": stamps["groups_md5"], "reps": reps}
    if ref is not None:
        est, base = got["estimate"], ref["estimate"]
        both, both_pool = got["selected"] & ref["selected"], est["in_pool"] & base["in_pool"]
        if mask is not None:
            both, both_pool = both & mask, both_pool & mask
        row.update(rho_selected=rankcorr.unadjusted(est["eta"][both], base["eta"][both]), n_both_selected=int(both.sum()),
                   rho_shrunk=rankcorr.unadjusted(got["eta_shrunk"][both_pool], ref["eta_shrunk"][both_pool]), n_both_pool=int(both_pool.sum()))
    return row


def run_rows(version, run, fit, span, readings, primary, masks, stamps, reps):
    """The rows of one run: pooled, four families and four bases, with the rank correlations to the primary run when it is not the primary."""
    rows = []
    for name in READINGS:
        base = name.startswith("base:")
        label = name.split(":", 1)[1] if base else None
        family = BASE_FAMILY[label] if base else name
        rows.append(reading_row(version, name, family, run, fit, span, readings[family], None if run == "primary" else primary[family],
                                masks[label] if base else None, stamps, reps))
    return rows


# ---------------------------------------------------------------- the base hold-out (D-05)
def family_holdout(inp, family):
    """The pre-cutoff chain of one family, once: {table, eta, cohort} of holdout.py, or None when the pre-cutoff kernel cannot be fitted."""
    ctx, codes = inp["ctx"], inp["cohort_family"]
    node_mask = codes == params.FAMILIES.index(family)
    pre, post = holdout.cutoff_masks(ctx)
    fit = holdout.pre_kernel(ctx, node_mask, pre)
    if not np.isfinite(fit["a"]):
        return None
    pe = holdout.eta_pre(ctx, fit["a"], fit["beta"], pre, node_mask, None, codes)
    return {"table": holdout.holdout_table(ctx, fit["a"], fit["beta"], post, node_mask), "eta": pe["eta"], "cohort": pe["estimate"]["cohort"]}


def base_holdout(inp, hold, mask, version, family, reps):
    """{n_post_hits, gain, gain_lo, gain_hi, gain_shuffle, gain_shuffle_p95, n_shuffles} of one base unit.

    The gain is scored on the base nodes (node_weight = the base indicator) with the family's pre-cutoff eta. The interval is the
    bootstrap_gain percentile interval with replicate weight = parent weight x base indicator; it is conditional on the pre-cutoff
    eta. The single shuffle and the 200 shuffles are drawn from the streams of fitness.py for the family, so the base reads the very
    shuffles of its family row, and scored with the base indicator.
    """
    nan = float("nan")
    out = {"n_post_hits": 0, "gain": nan, "gain_lo": nan, "gain_hi": nan, "gain_shuffle": nan, "gain_shuffle_p95": nan, "n_shuffles": 0}
    if hold is None:
        return out
    table, eta, cohort = hold["table"], hold["eta"], hold["cohort"]
    weight = mask.astype(np.float64)
    out["n_post_hits"] = int(mask[table["hit_node"]].sum())
    out["gain"] = holdout.gain(table, eta, node_weight=weight)
    if not out["n_post_hits"] or not np.isfinite(out["gain"]):
        return out
    out["gain_lo"], out["gain_hi"] = holdout.interval(holdout.bootstrap_gain(table, eta, inp["ctx"], reps, node_weight=weight))
    labels = (HEADLINE_STREAM, version, family)
    out["gain_shuffle"] = holdout.gain(table, holdout.shuffle_within(eta, cohort, load.rng_for(*labels, "single")), node_weight=weight)
    rng = load.rng_for(*labels, "p95")  # the stream and the draw order of holdout.shuffle_gains
    gains = np.array([holdout.gain(table, holdout.shuffle_within(eta, cohort, rng), node_weight=weight) for _ in range(holdout.N_SHUFFLES)])
    gains = gains[np.isfinite(gains)]
    out["n_shuffles"] = int(len(gains))
    out["gain_shuffle_p95"] = float(np.percentile(gains, 95)) if len(gains) else nan
    return out


# ---------------------------------------------------------------- OUT-03 within each base
def base_outside(inp, primary, masks, spec, reps):
    """The OUT-03 rows of the four bases: the family reading's eta inside the base unit against the five outside measures.

    Only now, after eta exists, does the official flag of the frozen list enter (FIT-01). Two sets per base: the family nodes of the base
    with at least 10 hits (eta) and the family parents of the base with at least one child (gamma-shrunk eta of the family reading). One
    family level, so rankcorr.set_rows controls for the entry month only.
    """
    net, codes = inp["net"], inp["cohort_family"]
    has_child = np.bincount(net.parent, minlength=net.n_nodes) > 0
    flags = groups.official_flags(net, spec["official"])["is_official"]
    family_node = codes < len(params.FAMILIES)
    measures = rankcorr.measure_arrays(net.ids, inp["created_sec"], family_node, spec["outside"], spec["size"], flags)
    one_family = np.zeros(net.n_nodes, np.int8)
    rows = []
    for label in params.BASE_LABELS:
        family = BASE_FAMILY[label]
        got = primary[family]
        mine = (codes == params.FAMILIES.index(family)) & masks[label]
        eta_headline, eta_shrunk = np.full(net.n_nodes, np.nan), np.full(net.n_nodes, np.nan)
        picked = mine & got["selected"]
        eta_headline[picked] = got["estimate"]["eta"][picked]
        pool = mine & got["estimate"]["in_pool"] & has_child
        eta_shrunk[pool] = got["eta_shrunk"][pool]
        for row in rankcorr.set_rows({"headline": eta_headline, "shrunk_all_parents": eta_shrunk}, measures, inp["entry_month_index"],
                                     one_family, (OUTSIDE_STREAM, spec["version"], label), reps):
            row["version"], row["base"] = spec["version"], label
            rows.append(row)
            print(f"note: {spec['version']} {label} {row['set']} {row['measure']}: rho = {row['rho']:.4g} [{row['rho_lo']:.4g}, "
                  f"{row['rho_hi']:.4g}], n = {row['n']:,}, dropped {row['n_dropped']:,}", flush=True)
    return rows, int((flags & family_node).sum())


# ---------------------------------------------------------------- one version (one worker process)
def run_task(spec):
    """The rows of one version: three runs of every reading, the base hold-out and the base OUT-03 rows."""
    t0 = time.time()
    version, reps = spec["version"], spec["reps"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    stamps = {"params_md5": inp["params_md5"], "groups_md5": spec["groups_md5"]}
    masks = groups.base_masks(inp["net"])
    rows, primary = [], None
    for run, fit, span in RUNS:
        readings = fitness_real.standard_readings(inp, fit=fit, span_months=span)
        if run == "primary":
            primary = readings
        part = run_rows(version, run, fit, span, readings, primary, masks, stamps, reps)
        if run == "primary":  # the D-05 hold-out of the four bases: the family chain once, scored on each base unit
            holds = {family: family_holdout(inp, family) for family in params.FAMILIES}
            for row in part:
                if row["role"] == "base":
                    label = row["reading"].split(":", 1)[1]
                    row.update(base_holdout(inp, holds[BASE_FAMILY[label]], masks[label], version, BASE_FAMILY[label], reps))
            del holds
        rows += part
        for row in part:
            print(f"note: {version} {run} {row['reading']}: {row['n_selected']:,} nodes with at least {fitness.MIN_HITS} hits, "
                  f"sd log eta = {row['sd_log_eta']:.4g}, phi = {row['phi']:.4g}"
                  f"{'' if run == 'primary' else ', rho = ' + format(row['rho_selected'], '.4g')}", flush=True)
        if run != "primary":
            del readings
        gc.collect()
    outside_rows, n_official = base_outside(inp, primary, masks, spec, reps)
    numbers = [(version, "", "", name, value) for name, value in (
        ("n_nodes", inp["net"].n_nodes), ("n_multi_family", inp["n_multi"]), ("params_md5", inp["params_md5"]),
        ("n_official_family_nodes", n_official))]
    numbers += [(version, "base:" + label, "", "n_base_nodes", int(mask.sum())) for label, mask in masks.items()]
    del inp, primary
    gc.collect()
    return {"rows": rows, "outside": outside_rows, "numbers": numbers, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def round8(values):
    """Floats rounded to the 8 significant digits that are written, so the table holds what the CSV shows."""
    return pd.to_numeric(values).astype(float).map(lambda v: float(format(v, ".8g")))


def typed(frame, columns, text, bools, ints):
    """Columns in order with text as str, flags as bool, counts as Int64 and every other column as floats at 8 digits."""
    frame = frame[list(columns)].copy()
    for column in columns:
        if column in text:
            frame[column] = frame[column].where(frame[column].notna(), "").astype(str)
        elif column in bools:
            frame[column] = frame[column].astype(bool)
        elif column in ints:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = round8(frame[column])
    return frame


def table_frame(rows, versions, provisional):
    """fitness_sensitivity.csv ordered by version, reading and run (pooled, families, bases; primary, span12, all_k)."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    runs = [r for r, _, _ in RUNS]
    order = np.lexsort([frame["run"].map(runs.index).to_numpy(), frame["reading"].map(list(READINGS).index).to_numpy(),
                        frame["version"].map(versions.index).to_numpy()])
    return typed(frame.iloc[order].reset_index(drop=True), COLUMNS, TEXT, BOOLS, INTS)


def outside_frame(rows, versions, provisional):
    """fitness_sensitivity_outside.csv ordered by version, base, set, measure."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])
    names = [m for m, _ in MEASURES]
    order = np.lexsort([frame["measure"].map(names.index).to_numpy(), frame["set"].map(SETS.index).to_numpy(),
                        frame["base"].map(list(params.BASE_LABELS).index).to_numpy(), frame["version"].map(versions.index).to_numpy()])
    return typed(frame.iloc[order].reset_index(drop=True), OUT_COLUMNS, OUT_TEXT, ("provisional",), OUT_INTS)


NUMBER_NAMES = ("n_selected", "hit_share", "sd_log_eta", "phi", "rho_selected", "n_both_selected", "rho_shrunk", "n_both_pool")
HOLD_NAMES = ("n_post_hits", "gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_shuffle_p95")
OUT_NAMES = ("rho", "rho_lo", "rho_hi", "rho_unadjusted", "n", "n_dropped")


def number_value(value):
    """A table cell as a numbers value: a missing cell (NaN, NA) is NaN, so its text is empty."""
    return float("nan") if pd.isna(value) else value


def number_rows(table, out):
    """Numbers rows: per (version, reading, run) the NUMBER_NAMES; per (version, base) the hold-out values of the primary row (series
    holdout); per (version, base, set, measure) the OUT-03 values (series set:measure)."""
    rows = []
    for row in table.to_dict("records"):
        rows += [(row["version"], row["reading"], row["run"], name, number_value(row[name])) for name in NUMBER_NAMES]
        if row["role"] == "base" and row["run"] == "primary":
            rows += [(row["version"], row["reading"], "holdout", name, number_value(row[name])) for name in HOLD_NAMES]
    for row in out.to_dict("records"):
        rows += [(row["version"], "base:" + row["base"], f"{row['set']}:{row['measure']}", name, number_value(row[name])) for name in OUT_NAMES]
    return rows


# ---------------------------------------------------------------- the figure
RUN_STYLE = {"primary": ("o", "#0072B2"), "span12": ("s", "#D55E00"), "all_k": ("^", "#009E73")}  # Okabe-Ito
CAPTION = (
    "Top: sd of log eta over the nodes with at least 10 hits, per reading, for the whole-life run (circle), the 12-month run (D-02, square) "
    "and the all-k kernel run (D-04, triangle). Bottom: held-out gain per hit of the four matched bases (dots, 95% interval over parent-"
    "cluster replicates, conditional on the pre-cutoff eta), the 95th percentile of 200 within-cohort shuffles (crosses, the control) and "
    "one shuffle (grey dots). The M1 null has no base reading. Preliminary.")


def sensitivity_figure(table, versions):
    """One column per version: sd log eta per reading and run (top), the base hold-out gain with its interval and shuffles (bottom)."""
    load.use_style()
    import matplotlib.pyplot as plt

    n = len(versions)
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n + 1.0, 8.2), squeeze=False)
    names = [r.replace("base:", "") for r in READINGS]
    x = np.arange(len(READINGS))
    bases = ["base:" + b for b in params.BASE_LABELS]
    for j, version in enumerate(versions):
        top, bottom = axes[0][j], axes[1][j]
        for run, (marker, color) in RUN_STYLE.items():
            part = table[(table["version"] == version) & (table["run"] == run)].set_index("reading").reindex(list(READINGS))
            values = part["sd_log_eta"].to_numpy(float)
            ok = np.isfinite(values)
            top.plot(x[ok], values[ok], linestyle="none", marker=marker, markersize=5, color=color, label=RUN_TEXT[run])
        top.set_xticks(x)
        top.set_xticklabels(names, rotation=60, ha="right", fontsize=6)
        top.set_title(version)
        if j == 0:
            top.set_ylabel("sd of log eta (nodes with at least 10 hits)", fontsize=8)
            top.legend(fontsize=7, frameon=False, loc="best")
        part = table[(table["version"] == version) & (table["run"] == "primary")].set_index("reading").reindex(bases)
        xb = np.arange(len(bases))
        gain, lo, hi, p95, one = (part[c].to_numpy(float) for c in ("gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "gain_shuffle"))
        ok = np.isfinite(gain) & np.isfinite(lo) & np.isfinite(hi)
        bottom.errorbar(xb[ok], gain[ok], yerr=[np.maximum(gain[ok] - lo[ok], 0), np.maximum(hi[ok] - gain[ok], 0)], fmt="o", markersize=5,
                        color="#0072B2", capsize=2, linewidth=1.1, label="gain, 95% interval")
        bottom.plot(xb[np.isfinite(p95)], p95[np.isfinite(p95)], linestyle="none", marker="x", markersize=7, color="#D55E00",
                    label="shuffle p95 (control)")
        bottom.plot(xb[np.isfinite(one)], one[np.isfinite(one)], linestyle="none", marker=".", markersize=6, color="#777777", label="one shuffle")
        bottom.axhline(0.0, color="grey", linestyle=":", linewidth=1.0)
        bottom.set_xticks(xb)
        bottom.set_xticklabels(params.BASE_LABELS, rotation=20, ha="right", fontsize=7)
        if j == 0:
            bottom.set_ylabel("held-out gain per hit (base nodes)", fontsize=8)
            bottom.legend(fontsize=7, frameon=False, loc="best")
    fig.text(0.01, 0.005, CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# ---------------------------------------------------------------- the generated note
def g(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else format(float(value), ".3g")


def pct(value):
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else f"{float(value):.1%}"


def n_of(value):
    return "n/a" if pd.isna(value) else f"{int(value):,}"


def rho_text(rho, n):
    """'rho (n nodes)' of a rank correlation, 'n/a (n nodes)' when it could not be computed."""
    return f"{g(rho)} ({n_of(n)})"


def gain_text(row):
    if pd.isna(row["gain"]):
        return "n/a (no held-out hit)"
    return f"{g(row['gain'])} [{g(row['gain_lo'])}, {g(row['gain_hi'])}]"


def outside_cell(row):
    """'rho [lo, hi] (n)' of one OUT-03 row, 'n/a (n)' where the correlation could not be computed."""
    if pd.isna(row["rho"]):
        return f"n/a ({n_of(row['n'])})"
    if pd.isna(row["rho_lo"]) or pd.isna(row["rho_hi"]):
        return f"{g(row['rho'])} (n = {n_of(row['n'])})"
    return f"{g(row['rho'])} [{g(row['rho_lo'])}, {g(row['rho_hi'])}] (n = {n_of(row['n'])})"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: table, out (typed frames), versions, reps and the run stamps."""
    table, out, versions, stamps = ctx["table"], ctx["out"], ctx["versions"], ctx["stamps"]
    provisional = bool(table["provisional"].any())
    primary_measures = [name for name, role in MEASURES if role == "primary"]
    lines = ["# Fitness sensitivities and the matched bases (D-02, D-04; FIT-01 to FIT-04, OUT-03)", "",
             "**Preliminary.** Every fitness number in this note is preliminary until the checkpoint-2 pack is final (D-15)." +
             (" This run is provisional (a subset of the versions or fewer replicates)." if provisional else ""), "",
             "Fitness here is derivability, how readily a model is built upon, estimated given the attachment kernel and blind to the official "
             "flag (FIT-01). Generated by `rq2_growth/fitness_sensitivity.py` from the frozen v1 data and the committed rule, null and "
             "group table; the rule, the cutoff, the score and the estimators are those of `fitness.py` and none of them changes here. "
             "Every number below is read from `fitness_sensitivity.csv` and `fitness_sensitivity_outside.csv`.", "",
             "![Spread of eta per run and the base hold-out](fitness_sensitivity.png)", "",
             "## The three runs and what each checks", "",
             "- **primary, whole life.** The headline kernel row, all pieces and hits of a node: the rows equal the pooled and family rows of "
             "`fitness_{version}.csv`, so the two tables never disagree.",
             f"- **span12, the D-02 check.** Only the pieces and hits in the first {SPAN} months after a node's pool entry are kept, and the "
             f"nodes that entered less than {SPAN} months before the window end are dropped (young cohorts). It checks that the spread of "
             "eta is not an artefact of exposure that differs between old and young nodes.",
             "- **all_k, the D-04 check.** The same chain at the reading's all_k row (a, beta) of the same params file, which is fitted on all "
             "degrees instead of the degrees up to k_trunc; in both runs the kernel is extrapolated above k_trunc. It checks that the result "
             "does not hinge on the truncated fit; the share of expected hits above k_trunc is reported for every run.",
             "- Comparison with the whole-life run: the Spearman rank correlation of the two eta vectors over the nodes selected (at least "
             "10 hits) in both runs is the headline of the comparison; the same correlation of the gamma-shrunk eta over the nodes in both "
             "pools is secondary. A high correlation is consistent with the ordering of nodes not depending on the run; it does not say "
             "that eta measures fitness.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"## {version}: coverage, spread and phi per run", "",
                  "| reading | run | pool nodes | nodes with at least 10 hits | share of hits | sd log eta | phi | above k_trunc | "
                  "rank corr. (selected in both) | rank corr. (both pools, shrunk) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in part.to_dict("records"):
            same = r["run"] == "primary"
            lines.append(f"| {r['reading']} | {RUN_TEXT[r['run']]} | {n_of(r['n_pool'])} | {n_of(r['n_selected'])} | {pct(r['hit_share'])} | "
                         f"{g(r['sd_log_eta'])} | {g(r['phi'])} | {pct(r['share_above_ktrunc'])} | "
                         f"{'reference' if same else rho_text(r['rho_selected'], r['n_both_selected'])} | "
                         f"{'reference' if same else rho_text(r['rho_shrunk'], r['n_both_pool'])} |")
        lines.append("")
    lines += ["## Matched base models", "",
              "The four matched base models (" + ", ".join(params.BASE_LABELS) + ") are read through their family: the base rows take the "
              "family reading (the family's kernel row, eta and cohort normaliser) and keep the nodes of the base unit (the base model and "
              "its paired instruct model with everything below them; a node below two units counts in each). Coverage, sd log eta and the "
              "share above k_trunc are taken over the base nodes, and phi is refitted on the base pool nodes. A base row is read against its "
              "family row and its own intervals. The M1 null has no base reading, because the simulated networks carry no matched bases; "
              "no base row is compared with the null.", "",
              "### Held-out gain of the bases (D-05)", "",
              "The family's kernel and eta fitted before the cutoff are scored on the base nodes only. The 95% interval is the percentile "
              "interval over parent-cluster replicates and is conditional on the pre-cutoff eta: it does not reflect the uncertainty of the "
              "pre-cutoff fit. The 95th percentile of 200 within-cohort shuffles (the streams of `fitness.py`, so a base reads the shuffles "
              "of its family) is the control; one shuffle is a single draw and secondary. A gain above its shuffle p95 is consistent with "
              "the pre-cutoff eta carrying information about held-out hits; it is about prediction, not about why models gain children.", ""]
    for version in versions:
        part = table[(table["version"] == version) & (table["role"] == "base") & (table["run"] == "primary")]
        lines += [f"#### {version}", "", "| base | family | pool nodes | nodes with at least 10 hits | hits after the cutoff | "
                  "gain per hit [95% interval] | shuffle p95 (control) | one shuffle |", "|---|---|---:|---:|---:|---|---:|---:|"]
        lines += [f"| {r['reading'].split(':', 1)[1]} | {r['kernel_group']} | {n_of(r['n_pool'])} | {n_of(r['n_selected'])} | "
                  f"{n_of(r['n_post_hits'])} | {gain_text(r)} | {g(r['gain_shuffle_p95'])} | {g(r['gain_shuffle'])} |" for r in part.to_dict("records")]
        lines.append("")
    lines += ["### OUT-03 within each base", "",
              "Partial Spearman correlation of the family eta with the outside measures inside each base unit, controlling for the entry month "
              "only (one family level), with 95% percentile intervals of a parent bootstrap that repeats ranking and residualisation in every "
              f"replicate ({ctx['reps']:,} replicates). The primary measures are shown here ({', '.join(primary_measures)}); all five are in "
              "`fitness_sensitivity_outside.csv`. Few nodes of a base are official, so the official control is descriptive. Downloads and "
              "size are correlates of how readily a model is built upon, not a measure of its quality: the finding is an association.", ""]
    for version in versions:
        part = out[(out["version"] == version) & out["measure"].isin(primary_measures)]
        lines += [f"#### {version}", "", "| base | set | measure | rho [95% interval] (pairs used) | unadjusted rho |", "|---|---|---|---|---:|"]
        lines += [f"| {r['base']} | {SET_TEXT[r['set']]} | {r['measure']} | {outside_cell(r)} | {g(r['rho_unadjusted'])} |"
                  for r in part.to_dict("records")]
        lines.append("")
    lines += ["## Inputs", "",
              f"- Pre-registration (D-08): rule table md5 `{stamps['rule_md5']}`, null md5 `{stamps['null_md5']}`, group table md5 "
              f"`{stamps['groups_md5']}`; rule {stamps['rule_version']}, cutoff {fitness_rule.CUTOFF}.",
              "- Kernel parameter files (md5): " + "; ".join(
                  f"{v} `{table[table['version'] == v]['params_md5'].iloc[0]}`" for v in versions) + ".",
              f"- Outside tables: popularity fetched {stamps['fetch_first']} to {stamps['fetch_last']} UTC; outside md5 `{stamps['outside_md5']}`, "
              f"size md5 `{stamps['size_md5']}`; official list md5 `{stamps['official_md5']}`; date supplement md5 `{stamps['supplement_md5']}`.",
              f"- Window: {stamps['window_start']} to {stamps['window_end']} (UTC); {ctx['reps']:,} replicates.",
              f"- Run state: {'provisional' if provisional else 'final (provisional: False)'}.", "", "## Run", "",
              "`python rq2_growth/fitness_sensitivity.py --max-workers 3` (after the rule table, the null and the group table are committed "
              "and `fitness.py` and `fitness_outside.py` have run).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates (default {bootstrap.N_BOOT}; fewer need --provisional)")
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

    # (b) the frozen inputs of OUT-03, md5-checked before anything is computed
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
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "groups_md5": pre["groups_md5"],
                                             "official": official_df, "outside": outside_df, "size": size_df}) for v in versions}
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

    # (d) the tables, the numbers, the figure and the note
    provisional = bool(args.provisional)
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, provisional)
    out = outside_frame([row for v in versions for row in results[v]["outside"]], versions, provisional)
    stamps = {"rule_md5": pre["rule_md5"], "null_md5": pre["null_md5"], "groups_md5": pre["groups_md5"], "outside_md5": outside_md5,
              "size_md5": size_md5, "official_md5": official_md5, "supplement_md5": supplement, "window_start": iso(start),
              "window_end": iso(end), "fetch_first": window["first"], "fetch_last": window["last"],
              "rule_version": str(pre["rule"]["rule_version"].iloc[0])}
    rows = [("", "", "", name, value) for name, value in (
        ("reps", args.reps), ("provisional", provisional), ("span_months", SPAN), ("n_shuffles", holdout.N_SHUFFLES),
        ("min_hits", fitness.MIN_HITS), ("cutoff", fitness_rule.CUTOFF), ("rule_version", stamps["rule_version"]),
        ("rule_md5", stamps["rule_md5"]), ("null_md5", stamps["null_md5"]), ("groups_md5", stamps["groups_md5"]),
        ("outside_md5", outside_md5), ("size_md5", size_md5), ("official_md5", official_md5), ("supplement_md5", supplement),
        ("window_start", stamps["window_start"]), ("window_end", stamps["window_end"]))]
    for v in versions:
        rows += results[v]["numbers"]
    rows += number_rows(table, out)
    numbers_df = numbers_frame([(STAGE, *row) for row in rows])
    ctx = {"table": table, "out": out, "versions": versions, "reps": args.reps, "stamps": stamps}
    print(f"wrote {load.save_table(table, 'fitness_sensitivity', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(out, 'fitness_sensitivity_outside', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_fitness_sensitivity', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(sensitivity_figure(table, versions), 'fitness_sensitivity', RQ)}")
    print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'fitness_sensitivity.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
