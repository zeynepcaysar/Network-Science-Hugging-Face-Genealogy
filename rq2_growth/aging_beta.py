"""RQ2 beta check of the two Phase 8 candidates: do M3 and the joint fit give the measured beta back when they age? (AGE-01; D-14, D-15)

Run:   python rq2_growth/aging_beta.py [--versions full no_swarm quant_collapsed] [--seeds 10] [--max-workers 6] [--provisional]
       A --versions subset or fewer than 10 seeds need --provisional: the run then marks every row provisional and the note says
       so; without it the run exits 2 and writes nothing. There is no argument that sets a beta, an a, a sigma, a curve or a seed
       range: a miss is a result and nothing is changed because of it (D-14).
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version; the aging parameter
       files results/rq2/aging_params_{version}.csv of plan 07-01 (the joint row and the beta = 1 row, each with its a, its beta and
       its 12-step curve, through rq2lib.aging_sim); results/rq2/aging_fitness.csv of plan 07-05 (the fitness spread of the second
       reading: the sigma planted in the candidates that have fitness, rq2lib.aging_sim.spread_sigma). The real values are quoted
       from committed files and never refitted: params_{version}.csv (beta without age), kernel_age_fits_{version}.csv (beta with
       age) and aging_params_{version}.csv (beta of the joint fit), each by a row selector (REAL_ROWS) that raises unless it finds
       exactly one row. results/rq2/numbers_aging.csv (the degree cut of the aging curve) and results/rq2/numbers_aging_recovery.csv (the
       default step of the simulator and the shift of the youngest age bins that the recovery check measures there) are read for the two
       caveat sentences of the note only (rq2lib.aging_caveats): a table does not depend on them, and a missing file or name, a provisional recovery
       numbers file or one without stage_passes stops the run with exit 1 before any network is grown.
Steps: per version three candidates are grown ten times (seeds 601 to 610, streams ("aging_beta", version, candidate, seed)) by
       load.simulate on the observed arrival schedule of the pooled four-family net: M3 (the beta = 1 row with a lognormal fitness
       of the sigma of the beta = 1 spread; without fitness, flagged, when that spread is too small to plant), joint (the joint row,
       no fitness) and, as a labelled extra, joint_spread (the joint row with the sigma of the joint spread; left out when that
       spread is too small to plant). Each network is read three ways, as on the real network: beta without age (the pooled
       truncated headline fit), beta with age (the conditioned five-bin fit of kernel_age.py) and beta of the joint fit of
       rq2lib.agefit on the 12 age bins of the aging parameter file. Nothing else is computed on these networks (D-15).
Rule:  one fixed rule, in code before the first network of the real run: a candidate hits a measure when the real value lies inside the
       range of its simulated values (smallest to largest) and misses it otherwise (miss_low: every simulated value below the real
       one, miss_high: every one above). The range of ten values is not a confidence interval.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_beta.csv (one row per version, candidate and seed: the planted a, beta and
       sigma, the three betas, convergence flags, the point id of the aging parameter rows), numbers_aging_beta.csv (per version,
       candidate and measure the real value with its limits, the simulated median, minimum and maximum and the outcome as a code: 0
       hit, 1 miss_high, -1 miss_low, 2 no finite value; per version and matched base the real betas) and aging_beta.md (the note,
       the hits and misses first). Written only through load.save_table and note.write_note with 8 significant digits; no file holds a
       date or time of the run, and results are collected by key, so a rerun gives the same bytes whatever --max-workers is.
Coverage: three versions x three candidates x ten seeds = 90 networks (a candidate whose spread cannot be planted is left out or
       grown without fitness and flagged). The four matched base models have real rows only: a simulated network carries no
       matched-base subtrees, so their simulated cells read n/a.
Runtime and memory: a network takes 20 to 40 s to grow and read, about 2 GB per worker; --max-workers 6 or 8 for the real run.
Exit codes: 0 done (a miss exits 0); 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad
       argument.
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
from rq2lib import (agefit, agekernel, aging_caveats, aging_sim, bootstrap, events, exposure, heldout, kernel, note, params,  # noqa: E402
                    stagekit)
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_beta"
RQ = "rq2"
SEEDS = aging_sim.BETA_SEEDS                     # 601 to 610
CANDIDATES = ("M3", "joint", "joint_spread")
FIT_OF = {"M3": "beta1", "joint": "joint", "joint_spread": "joint"}  # the aging parameter rows each candidate is grown from
SPREAD_OF = {"M3": "beta1", "joint": None, "joint_spread": "joint"}  # the spread row whose sigma is planted (None: no fitness)
MEASURES = ("beta_no_age", "beta_with_age", "beta_joint")
MEASURE_LABELS = {"beta_no_age": "beta without age", "beta_with_age": "beta with age", "beta_joint": "beta of the joint fit"}
OUTPUTS = ("aging_beta.csv", "numbers_aging_beta.csv", "aging_beta.md")
BASES = params.BASE_LABELS
OUTCOME_CODES = {"hit": 0, "miss_high": 1, "miss_low": -1, "no_estimate": 2}
CUT_SUBJECT = "the candidate networks and the joint fit of this note"   # what the degree-cut sentence says the curve is behind
STEP_SUBJECT = "the beta check of this note"                            # what the step-lag sentence says networks were grown for
M3_WITHOUT_FITNESS = ("On {versions} the fitness spread measured with aging is too small to plant, so the network called M3 here is "
                      "popularity with aging; it is not the M3 of Phase 8, which needs a fitness spread.")
COLUMNS = ("version", "candidate", "seed", "a", "beta", "sigma", "sigma_source", "m3_without_fitness", "beta_no_age", "beta_with_age",
           "beta_joint", "converged_no_age", "converged_with_age", "converged_joint", "fit_notes", "aging_point_id", "provisional")
TEXT = ("version", "candidate", "sigma_source", "fit_notes", "aging_point_id")
FLAGS = ("m3_without_fitness", "converged_no_age", "converged_with_age", "converged_joint", "provisional")
# the rows of the real network that every candidate is compared with, by a fixed selector; "base" is None where no matched-base row exists
REAL_ROWS = {
    "beta_no_age": {"file": "params_{version}.csv", "stage": "rq2_growth/kernel_families.py",
                    "pooled": {"group": "pooled", "series": "all", "fit": "headline", "window": "family"},
                    "base": {"group": "base:{label}", "series": "all", "fit": "headline", "window": "base_25m"}},
    "beta_with_age": {"file": "kernel_age_fits_{version}.csv", "stage": "rq2_growth/kernel_age.py",
                      "pooled": {"group": "pooled", "series": "all", "window": "family", "fit": "conditioned"},
                      "base": {"group": "base:{label}", "series": "all", "window": "base_25m", "fit": "conditioned"}},
    "beta_joint": {"file": "aging_params_{version}.csv", "stage": "rq2_growth/aging.py",
                   "pooled": {"group": "pooled", "fit": "joint", "bin": "0"}, "base": None},
}
NAN = float("nan")


# ---------------------------------------------------------------- the rule
def compare(real, simulated):
    """The fixed hit-or-miss rule: {median, min, max, n_valid, n_nan, outcome, code, gap} of a real value against simulated ones.

    A value that is not finite is counted out (n_nan). hit when min <= real <= max over the finite values; miss_low when every one is
    below the real value, miss_high when every one is above it; no_estimate (code 2, never a hit) when none is finite. gap is the real
    value minus the nearer end of the range (0 for a hit, positive for miss_low, negative for miss_high). ValueError for a real value
    that is not finite.
    """
    real = float(real)
    if not np.isfinite(real):
        raise ValueError(f"the real value must be finite, got {real}")
    values = np.asarray(simulated, np.float64)
    valid = values[np.isfinite(values)]
    out = {"n_valid": int(len(valid)), "n_nan": int(len(values) - len(valid))}
    if len(valid) == 0:
        out.update(median=NAN, min=NAN, max=NAN, outcome="no_estimate", gap=NAN)
    else:
        low, high = float(valid.min()), float(valid.max())
        if real > high:
            outcome, gap = "miss_low", real - high
        elif real < low:
            outcome, gap = "miss_high", real - low
        else:
            outcome, gap = "hit", 0.0
        out.update(median=float(np.median(valid)), min=low, max=high, outcome=outcome, gap=gap)
    out["code"] = OUTCOME_CODES[out["outcome"]]
    return out


# ---------------------------------------------------------------- the real values (quoted, never refitted)
def real_where(measure, label=None):
    """The column values that select the one real row of a measure: the pooled row, or the row of a matched base model (label)."""
    spec = REAL_ROWS[measure]["pooled" if label is None else "base"]
    if spec is None:
        raise ValueError(f"{measure} has no row for a matched base model")
    return {column: value.format(label=label) for column, value in spec.items()}


def select_real(frame, where, source=""):
    """The one row of a text frame whose columns equal where; ValueError unless there is exactly one."""
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        if column not in frame.columns:
            raise ValueError(f"{source or 'the table'} has no column {column!r}")
        keep &= (frame[column].astype(str) == str(value)).to_numpy(bool)
    part = frame[keep]
    if len(part) != 1:
        raise ValueError(f"expected exactly one row of {source or 'the table'} for {where}, found {len(part)}")
    return part.iloc[0]


def _number(cell):
    text = str(cell).strip()
    return NAN if text == "" else float(text)


def _read_text(measure, version):
    """The committed file of a measure as a text frame; FileNotFoundError names the stage that writes it."""
    spec = REAL_ROWS[measure]
    path = load.results_dir(RQ) / spec["file"].format(version=version)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run {spec['stage']}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8"), path.name


def real_values(version):
    """{"pooled": {measure: {value, lo, hi}}, "bases": {label: {measure: {value, lo, hi}, "delayed_share": x}}} of the real network.

    Each value is quoted from its committed file by the selector of REAL_ROWS (ValueError unless it finds exactly one row).
    The joint fit has no row for a matched base here (plan 07-13 writes them to aging_groups.csv).
    """
    out = {"pooled": {}, "bases": {label: {} for label in BASES}}
    for measure in MEASURES:
        frame, name = _read_text(measure, version)
        row = select_real(frame, {**real_where(measure), "version": version}, name)
        out["pooled"][measure] = {"value": _number(row["beta"]), "lo": _number(row["beta_lo"]), "hi": _number(row["beta_hi"])}
        if REAL_ROWS[measure]["base"] is None:
            continue
        for label in BASES:
            row = select_real(frame, {**real_where(measure, label), "version": version}, name)
            out["bases"][label][measure] = {"value": _number(row["beta"]), "lo": _number(row["beta_lo"]), "hi": _number(row["beta_hi"])}
            if measure == "beta_with_age":
                out["bases"][label]["delayed_share"] = _number(row["delayed_hit_share"])
    return out


# ---------------------------------------------------------------- the candidates
def plan_candidates(version):
    """(specs, dropped): the candidates of a version in CANDIDATES order and the names left out.

    A spec holds candidate, fit (the aging parameter rows), sigma (the plantable lognormal sigma of its spread row, None for no fitness),
    sigma_source ("aging_fitness" or "none") and m3_without_fitness (M3 whose beta = 1 spread is too small to plant: it is grown without
    fitness, with no fallback to another sigma). joint_spread is dropped when its spread cannot be planted.
    """
    specs, dropped = [], []
    for candidate in CANDIDATES:
        spread = SPREAD_OF[candidate]
        sigma = None if spread is None else aging_sim.spread_sigma(version, spread)
        if candidate == "joint_spread" and sigma is None:
            dropped.append(candidate)
            continue
        specs.append({"candidate": candidate, "fit": FIT_OF[candidate], "sigma": sigma,
                      "sigma_source": "aging_fitness" if sigma is not None else "none",
                      "m3_without_fitness": bool(candidate == "M3" and sigma is None)})
    return specs, dropped


def grow_network(schedule, version, candidate, seed):
    """(net, info) of one candidate network on an arrival schedule; info holds a, beta, sigma, sigma_source, m3_without_fitness, aging_point_id.

    The stream is (STAGE, version, candidate, seed). ValueError for a candidate that is not one of CANDIDATES or is left out on this version.
    """
    if candidate not in CANDIDATES:
        raise ValueError(f"unknown candidate {candidate!r}; the candidates are {list(CANDIDATES)}")
    specs = {s["candidate"]: s for s in plan_candidates(version)[0]}
    if candidate not in specs:
        raise ValueError(f"{candidate} is left out on {version}: its fitness spread is too small to plant")
    spec = specs[candidate]
    point = aging_sim.aging_point(version, spec["fit"])
    net = aging_sim.simulate_aged(schedule, point, spec["sigma"], (STAGE, version, candidate, int(seed)))
    info = {"a": point["a"], "beta": point["beta"], "sigma": spec["sigma"], "sigma_source": spec["sigma_source"],
            "m3_without_fitness": spec["m3_without_fitness"], "aging_point_id": point["point_id"]}
    return net, info


# ---------------------------------------------------------------- the three readings of one network
def measure_network(net, version, key):
    """The three betas of one simulated network, read as on the real network: a dict.

    beta_no_age: the pooled truncated headline fit (bootstrap.row_data and kernel.fit_prepared, as fitness_sim reads a simulated net).
    beta_with_age: the conditioned five-bin fit of kernel_age.py (one kernel across the strata of calendar month x age bin, edges
    agekernel.AGE_EDGES_DAYS). beta_joint: the joint fit of rq2lib.agefit on the 12 age bins and the dated parents (as aging.py).
    converged_* are the convergence flags of the fits; fit_notes joins the reasons of a reading that gave no estimate (its beta is NaN).
    A simulated network has no date supplement and no delayed parent. key labels the contexts (no bootstrap is run here).
    """
    start, stop = events.family_window(net)
    months, bounds = exposure.month_bounds(start, stop)
    rep = events.replay(net, start, stop)
    out, notes = {}, []

    def finish(measure, beta, converged, why):
        out["beta_" + measure] = beta
        out["converged_" + measure] = bool(converged)
        if why:
            notes.append(f"{measure}: {why}")

    ctx = bootstrap.net_context(net, rep, bounds, months, version, key)  # without age
    rd = bootstrap.row_data(ctx, node_mask=None, truncate=True, k_min=0)
    if rd["fit_note"]:
        finish("no_age", NAN, False, rd["fit_note"])
    else:
        fit = kernel.fit_prepared(rd["p_fit"])
        finish("no_age", float(fit["beta"]), fit["converged"], "")
    del ctx, rd
    gc.collect()

    ages = agekernel.age_pieces(net, rep, bounds, months)  # with age: five bins, one kernel after conditioning on (month, age bin)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, key, pieces=ages)
    n_bins = ages["n_bins"]
    every = agekernel.strata_mask(len(ctx["months"]) // n_bins, n_bins)
    rd = bootstrap.row_data(ctx, truncate=True, node_mask=None, month_mask=every, k_min=0)
    if rd["fit_note"]:
        finish("with_age", NAN, False, rd["fit_note"])
    else:
        fit = kernel.fit_prepared(rd["p_fit"])
        finish("with_age", float(fit["beta"]), fit["converged"], "")
    del ctx, ages, rd
    gc.collect()

    ctx, ages = agefit.age_context(net, rep, bounds, months, version, key)  # the joint fit on the 12 bins of the parameter file
    rd = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    if rd["fit_note"]:
        finish("joint", NAN, False, rd["fit_note"])
    else:
        point = agefit.fit(agefit.prepare(rd, ages["n_bins"]), beta=None)
        finish("joint", point["beta"] if not point["fit_note"] else NAN, point["converged"] and not point["fit_note"], point["fit_note"])
    del ctx, ages, rd
    gc.collect()
    out["fit_notes"] = "; ".join(notes)
    return out


# ---------------------------------------------------------------- tasks (one worker process each)
def run_task(spec):
    """The row of one network (version, candidate, seed) plus its seconds and peak memory."""
    t0 = time.time()
    version, candidate, seed = spec["version"], spec["candidate"], spec["seed"]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    net, info = grow_network(schedule, version, candidate, seed)
    row = {"version": version, "candidate": candidate, "seed": seed, **info}
    row.update(measure_network(net, version, f"{STAGE}:{candidate}:{seed}"))
    print(f"note: {version} {candidate} seed {seed}: beta without age {row['beta_no_age']:.4g}, with age {row['beta_with_age']:.4g}, "
          f"joint {row['beta_joint']:.4g}{' (' + row['fit_notes'] + ')' if row['fit_notes'] else ''}", flush=True)
    del net
    gc.collect()
    return {"row": row, "seconds": time.time() - t0, "peak_mb": stagekit.peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, provisional):
    """aging_beta.csv as a typed frame ordered by version, candidate and seed: text as str, seed as Int64, flags as bool, floats at 8 digits."""
    frame = pd.DataFrame([{c: r.get(c) for c in COLUMNS} for r in rows], columns=list(COLUMNS))
    frame["provisional"] = bool(provisional)
    order = np.lexsort((frame["seed"].to_numpy(), frame["candidate"].map(CANDIDATES.index).to_numpy(),
                        frame["version"].map(load.VERSIONS.index).to_numpy()))
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].fillna("").astype(str)
        elif column == "seed":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif column in FLAGS:
            frame[column] = frame[column].astype(bool)
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def comparisons(table, real):
    """One dict per (version, candidate, measure) in table order: version, candidate, measure, real, lo, hi and compare()'s keys."""
    out = []
    for version in [v for v in load.VERSIONS if v in set(table["version"])]:
        for candidate in [c for c in CANDIDATES if c in set(table[table["version"] == version]["candidate"])]:
            part = table[(table["version"] == version) & (table["candidate"] == candidate)]
            for measure in MEASURES:
                value = real[version]["pooled"][measure]
                got = compare(value["value"], part[measure].to_numpy(np.float64))
                out.append({"version": version, "candidate": candidate, "measure": measure, "real": value["value"], "lo": value["lo"],
                            "hi": value["hi"], **got})
    return out


def number_rows(table, comps, real, n_seeds, provisional):
    """The numbers-file rows (version, family, series, name, value): the comparisons, the planted values and the real betas of the bases."""
    out = [("", "", "", "n_seeds", n_seeds), ("", "", "", "seed_first", SEEDS[0]), ("", "", "", "seed_last", SEEDS[n_seeds - 1]),
           ("", "", "", "provisional", bool(provisional)),
           ("", "", "", "n_comparisons", len(comps)), ("", "", "", "n_hit", sum(c["outcome"] == "hit" for c in comps)),
           ("", "", "", "n_miss", sum(c["outcome"] in ("miss_low", "miss_high") for c in comps))]
    for (version, candidate), part in table.groupby(["version", "candidate"], sort=False):
        first = part.iloc[0]
        out += [(version, candidate, "", "planted_a", first["a"]), (version, candidate, "", "planted_beta", first["beta"]),
                (version, candidate, "", "planted_sigma", first["sigma"]), (version, candidate, "", "n_networks", len(part))]
        if candidate == "M3":
            out.append((version, candidate, "", "m3_without_fitness", bool(first["m3_without_fitness"])))
    for c in comps:
        for name, value in (("real", c["real"]), ("real_lo", c["lo"]), ("real_hi", c["hi"]), ("sim_median", c["median"]), ("sim_min", c["min"]),
                            ("sim_max", c["max"]), ("n_sim", c["n_valid"]), ("n_sim_nan", c["n_nan"]), ("gap_to_range", c["gap"]),
                            ("outcome", c["code"])):
            out.append((c["version"], c["candidate"], c["measure"], name, value))
    for version in [v for v in load.VERSIONS if v in real and v in set(table["version"])]:
        for label in BASES:
            base = real[version]["bases"][label]
            for measure in ("beta_no_age", "beta_with_age"):
                out += [(version, "base:" + label, measure, "real", base[measure]["value"]),
                        (version, "base:" + label, measure, "real_lo", base[measure]["lo"]),
                        (version, "base:" + label, measure, "real_hi", base[measure]["hi"])]
            out.append((version, "base:" + label, "beta_with_age", "delayed_hit_share", base["delayed_share"]))
    return out


# ---------------------------------------------------------------- the note
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or not np.isfinite(float(value)) else format(float(value), ".3g")


def names(items):
    """'a', 'a and b' or 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def real_text(value, lo, hi):
    """'1.26 [1.19, 1.33]' with the upper edge of the fitted range marked on the value."""
    edge = " (edge of the fitted range)" if np.isfinite(value) and value >= kernel.BETA_MAX * (1 - 1e-9) else ""
    return f"{g3(value)}{edge} [{g3(lo)}, {g3(hi)}]"


def finding(comps, flagged, provisional, n_seeds):
    """The first paragraph: the M3 sentence if it applies, the counts, every miss with its numbers, then every hit; one sentence per line."""
    many = NUMBER_WORDS.get(n_seeds, str(n_seeds))
    lines = []
    if provisional:
        lines.append("Provisional run: a subset of versions or fewer seeds than the full run, so this is not the committed result.")
    if flagged:
        lines.append(M3_WITHOUT_FITNESS.format(versions=names(flagged)))
    hits = [c for c in comps if c["outcome"] == "hit"]
    misses = [c for c in comps if c["outcome"] in ("miss_low", "miss_high")]
    nothing = [c for c in comps if c["outcome"] == "no_estimate"]
    lines.append(f"Of {len(comps)} comparisons of a candidate with the real network (version, candidate and measure), {len(hits)} hit and "
                 f"{len(misses)} miss" + (f"; {len(nothing)} have no finite simulated value." if nothing else "."))
    for c in misses:
        side = "below" if c["outcome"] == "miss_low" else "above"
        lines.append(f"On {c['version']}, {c['candidate']} misses {MEASURE_LABELS[c['measure']]}: the real value is {g3(c['real'])}, the "
                     f"{NUMBER_WORDS.get(c['n_valid'], c['n_valid'])} simulated values lie from {g3(c['min'])} to {g3(c['max'])} "
                     f"(median {g3(c['median'])}), all {side} it, {g3(abs(c['gap']))} from the nearer end of the range.")
    for c in nothing:
        lines.append(f"On {c['version']}, {c['candidate']} has no finite simulated value of {MEASURE_LABELS[c['measure']]} "
                     f"(real value {g3(c['real'])}).")
    for version, candidate in dict.fromkeys((c["version"], c["candidate"]) for c in hits):
        mine = [c for c in hits if (c["version"], c["candidate"]) == (version, candidate)]
        lines.append(f"On {version}, {candidate} hits " + "; ".join(
            f"{MEASURE_LABELS[c['measure']]} (the real value {g3(c['real'])} lies inside the range {g3(c['min'])} to {g3(c['max'])} of the "
            f"{many} simulated values, median {g3(c['median'])})" for c in mine) + ".")
    return "\n".join(lines)


def result_table(comps):
    """The markdown table of every comparison."""
    lines = ["| version | candidate | measure | real [95% limits] | simulated median | simulated range | outcome |", "|---|---|---|---|---:|---|---|"]
    for c in comps:
        lines.append(f"| {c['version']} | {c['candidate']} | {MEASURE_LABELS[c['measure']]} | {real_text(c['real'], c['lo'], c['hi'])} | "
                     f"{g3(c['median'])} | {g3(c['min'])} to {g3(c['max'])} | {c['outcome']} |")
    return lines


def planted_table(table):
    """The markdown table of the planted values per version and candidate."""
    lines = ["| version | candidate | a | beta | lognormal sigma | sigma source |", "|---|---|---:|---:|---:|---|"]
    for (version, candidate), part in table.groupby(["version", "candidate"], sort=False):
        first = part.iloc[0]
        label = "M3 without fitness" if bool(first["m3_without_fitness"]) else candidate
        lines.append(f"| {version} | {label} | {g3(first['a'])} | {g3(first['beta'])} | {g3(first['sigma'])} | {first['sigma_source']} |")
    return lines


def base_table(real, versions):
    """The markdown table of the real betas of the four matched bases, with n/a for every simulated cell."""
    lines = ["| version | base model | beta without age [95% limits] | beta with age [95% limits] | delayed share of hits | simulated |",
             "|---|---|---|---|---:|---|"]
    for version in versions:
        for label in BASES:
            base = real[version]["bases"][label]
            lines.append(f"| {version} | {label} | {real_text(**{k: base['beta_no_age'][k] for k in ('value', 'lo', 'hi')})} | "
                         f"{real_text(**{k: base['beta_with_age'][k] for k in ('value', 'lo', 'hi')})} | {g3(base['delayed_share'])} | n/a |")
    return lines


def render_note(table, real, n_seeds, provisional, caveats=None):
    """The text of aging_beta.md from the typed table, the real values ({version: real_values}) and the run's settings.

    The first paragraph says which candidates hit and which miss, with the numbers; nothing in it depends on when the run was made.
    caveats: {"cut": sentence, "step_lag": sentence} of rq2lib.aging_caveats; the cut sentence is its own paragraph after the description of
    the joint fit, the step sentence stands in the paragraph on what the networks are. A sentence that is not given is left out.
    """
    caveats = caveats or {}
    comps = comparisons(table, real)
    versions = [v for v in load.VERSIONS if v in set(table["version"])]
    flagged = [v for v in versions if bool(table[(table["version"] == v) & (table["candidate"] == "M3")]["m3_without_fitness"].any())]
    left_out = [v for v in versions if "joint_spread" not in set(table[table["version"] == v]["candidate"])]
    many = NUMBER_WORDS.get(n_seeds, str(n_seeds))
    lines = [finding(comps, flagged, provisional, n_seeds), "",
             "# Do the two Phase 8 candidates give the measured beta back? (D-14)", "",
             f"Each candidate is grown {many} times per version on the arrival schedule of the real network and beta is read on every network "
             "as on the real one. Generated by `rq2_growth/aging_beta.py` from the frozen v1 data, the aging parameter files and the spread "
             "of the second fitness reading. A candidate reproduces beta, or misses it; that is all this check says.", "",
             "## The rule", "",
             "A candidate hits a measure when the real value lies inside the range of its simulated values, from the smallest to the largest, and "
             "misses it otherwise (miss_low: every simulated value is below the real one; miss_high: every one is above it). This is a range "
             f"of {many} values, not a confidence interval. The rule, the seeds, the candidates and every planted value were fixed in code and "
             "committed before the first network of this run was grown. Nothing was changed after a result, and the stage has no argument "
             "that could change it (D-14).", "",
             "## Results", "",
             "The real values are quoted from the committed files, never refitted: results/rq2/params_{version}.csv (without age), "
             "kernel_age_fits_{version}.csv (with age) and aging_params_{version}.csv (the joint fit).", ""] + result_table(comps)
    lines += ["", "## The candidates", "",
              "- M3: the beta = 1 row of the aging parameter file (its a, beta exactly 1 and its 12-step curve) with a lognormal fitness whose "
              "sigma is the fitness spread of the beta = 1 row of the second reading (results/rq2/aging_fitness.csv, D-05).",
              "- joint: the joint row of the aging parameter file (its a, its beta and its curve), no fitness.",
              "- joint_spread (extra): the joint row with the sigma of the joint row of the second reading.", ""]
    if flagged:
        lines += [f"On {names(flagged)} the spread of the beta = 1 row is not plantable (its phi fit did not converge or its sigma is below "
                  f"{aging_sim.SIGMA_PLANT_MIN}), so M3 is grown without fitness there, with no other sigma in its place; the table marks it "
                  "as M3 without fitness.", ""]
    if left_out:
        lines += [f"The extra candidate joint_spread is left out on {names(left_out)}: the fitness spread of the joint row is not plantable "
                  "there, and it is not replaced by another sigma.", ""]
    lines += planted_table(table)
    lines += ["", "## The three measures", "",
              "- beta without age: the pooled truncated headline fit of Phase 5 (the primary row of params_{version}.csv).",
              "- beta with age: the kernel after conditioning on age, the five-bin fit of kernel_age.py (one kernel across the strata of "
              "calendar month and age bin, bins 0-30, 30-90, 90-180, 180-365 and 365+ days), the row group pooled, series all, window family, "
              "fit conditioned of kernel_age_fits_{version}.csv.",
              "- beta of the joint fit: the kernel and a 12-step aging curve fitted together on the dated parents (rq2lib.agefit, as "
              "rq2_growth/aging.py reads the real network).", ""]
    if caveats.get("cut"):
        lines += [caveats["cut"], ""]
    lines += ["## What the networks are", "",
              "Each network is grown by load.simulate on the observed arrival schedule of the version, the attachment weight being "
              "(k + a)^beta times the measured aging factor of the age of the parent, a 12-step curve, with a lognormal fitness where the "
              "candidate has one. Seeds 601 to 610; the stream of a network is its label, so a rerun gives the same network. Their aging is "
              "separable (one curve for every degree). " + (caveats["step_lag"] + " " if caveats.get("step_lag") else "")
              + "These networks were grown at the simulator's default step and the check was not rerun at the finer step, so whether the "
              "shift is behind any of the misses has not been tested. Hit or miss is reported as the rule gives it.", "",
              "## The matched base models", "",
              f"The four matched base models, {', '.join(BASES[:-1])} and {BASES[-1]}, have real rows only. Their simulated cells read n/a "
              "because a simulated network carries no matched-base subtrees, so there is nothing to grow and measure for them. The real "
              "betas are quoted from params_{version}.csv (headline fit, base_25m window) and kernel_age_fits_{version}.csv (conditioned fit, "
              "base_25m window), each with its 95% limits. A beta at 4 is on the edge of the fitted range (the upper bound of the fit), not "
              "an estimate that has settled. The delayed share of hits is the share of the row's hits on parents that enter the pool at their "
              "first child (kernel_age_fits delayed_hit_share); the joint fit leaves delayed parents out, and the joint beta of each base is "
              "in aging_groups.csv (plan 07-13).", ""] + base_table(real, versions)
    lines += ["", "## Held out", "", heldout.HELD_OUT_DECLARATION,
              "", "Only beta is computed on these networks (D-15): no top share, no turnover and no young share.", "", "## Run", "",
              "`python rq2_growth/aging_beta.py` (after `rq2_growth/aging.py`, `rq2_growth/aging_spread.py`, `rq2_growth/kernel_families.py` "
              "and `rq2_growth/kernel_age.py`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def build_parser():
    """The argument parser: versions, seeds, workers and the provisional flag, and nothing that could move a parameter (D-14)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help=f"networks per version and candidate, the first N of seeds 601 to 610 (default {len(SEEDS)})")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions or fewer seeds")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if not 1 <= args.seeds <= len(SEEDS):
        ap.error(f"--seeds must be between 1 and {len(SEEDS)}")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.seeds < len(SEEDS)
    if partial and not args.provisional:
        print(f"error: a --versions subset or fewer than {len(SEEDS)} seeds would write a final-looking result; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) the inputs, all read before anything is run: the candidates and the real values
    try:
        plans = {v: plan_candidates(v) for v in versions}
        real = {v: real_values(v) for v in versions}
        caveats = {"cut": aging_caveats.cut_sentence(CUT_SUBJECT, aging_caveats.read_cut(versions), versions),
                   "step_lag": aging_caveats.step_lag_sentence(STEP_SUBJECT, versions)}  # for the note only: a missing name stops the run
    except FileNotFoundError as e:
        print(f"error: {e} (the stages that write the inputs: rq2_growth/aging.py, aging_spread.py, kernel_families.py and kernel_age.py)", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    seeds = list(SEEDS[:args.seeds])
    for v in versions:
        specs, dropped = plans[v]
        print(f"note: {v}: " + ", ".join(f"{s['candidate']} sigma {s['sigma']:.6f}" if s["sigma"] is not None else f"{s['candidate']} without fitness"
                                         for s in specs) + (f"; left out: {', '.join(dropped)}" if dropped else ""), flush=True)

    # (b) one task per (version, candidate, seed), collected by key
    keys = [(v, s["candidate"], seed) for v in versions for s in plans[v][0] for seed in seeds]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    t0 = time.time()
    try:
        futures = {key: pool.submit(run_task, {"version": key[0], "candidate": key[1], "seed": key[2]}) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {' '.join(str(k) for k in key)} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {' '.join(str(k) for k in key)} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)
    print(f"note: {len(keys)} networks read in {time.time() - t0:.0f}s wall time", flush=True)

    # (c) the tables and the note
    try:
        table = table_frame([results[key]["row"] for key in keys], bool(args.provisional))
        comps = comparisons(table, real)
        numbers = numbers_frame([(STAGE, *row) for row in number_rows(table, comps, real, args.seeds, bool(args.provisional))])
        bad = [name for name in numbers["name"] if any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"a number name holds a held-out name (D-15): {sorted(set(bad))}")
        text = render_note(table, real, args.seeds, bool(args.provisional), caveats=caveats)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(table, 'aging_beta', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_aging_beta', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'aging_beta.md')}")
    counts = {name: sum(c["outcome"] == name for c in comps) for name in OUTCOME_CODES}
    print("result: " + ", ".join(f"{n} {name}" for name, n in counts.items()) + f" of {len(comps)} comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
