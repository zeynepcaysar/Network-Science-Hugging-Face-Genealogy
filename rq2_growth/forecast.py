"""RQ2 growth-model ladder, hold-out 2: the network at the cutoff grown twelve months forward and scored on the links after it (MODEL-04; D-11, D-12).

Run:   python rq2_growth/forecast.py [--versions no_swarm full quant_collapsed] [--groups pooled Llama Mistral Qwen Gemma] [--seeds 100] [--max-workers 20]
       [--pilot | --status] [--provisional]
       The defaults are all three versions, all five groups and 100 seeds: 3 x 5 x 5 cells x 100 = 7,500 networks, and 4,500 of them while M2 and M3 are not
       accepted by forecast_check.py; no_swarm first and its pooled network before the families. A table needs all five groups; a run of fewer versions or seeds writes one only with --provisional. There is no argument that
       sets the cutoff, the window, a parameter, a step, the scale of new fitness or a statistic.
Input: the frozen network through load.py (HFG_DATA replaces data/); results/rq2/aging_groups.csv for the age grid of a family; results/rq2/
       numbers_ladder_step.csv for the step of each class of rungs; results/rq2/numbers_forecast_check.csv for the rungs with fitness that may be grown;
       before_correction.csv for the scores from before the correction of 2026-12-27. HFG_RESULTS replaces results/.
Steps: per version and group, the kernel, the beta = 1 age curve, the joint fit and the two fitness spreads are refitted on the links before 2025-11-01
       (rq2lib.refit.pre_cutoff). The network is put back to that second (rq2lib.forward_sim.start_state) and grown on the arrivals observed in the
       twelve months after it, 100 times per rung (seeds 1201 to 1300) for M0, M1, M2, M3 and the joint fit, at the committed step of the rung, one
       replicate file per network (data/.cache/ladder, block "forecast"). Models that exist at the cutoff keep the fitness learned from their own links
       before it, new models draw theirs with mean 1 from the spread that is read together with it (D-12; rq2lib.history_slots for M2, rq2lib.history for M3). M2 and M3 are grown only when
       rq2_growth/forecast_check.py has accepted them on planted networks (rq2lib.acceptance, results/rq2/numbers_forecast_check.csv). A rung whose refit is not usable has no network and reads "no
       estimate" with its reason; no other refit takes its place. The observed network cut to the same models and links is read by the same functions,
       and the two are scored by rq2lib.score_table through rq2lib.validation_rule (D-06, D-07, D-09): degree shape of the children received after the
       cutoff, leaf share of the models that arrive after it, top-10 share of the links after it, overlap of the monthly top-20 lists over the twelve
       months (the first against the observed list of October 2025) and depth of the models that arrive after it (mean over the four family forecasts,
       seed by seed). The four matched base models have real rows only.
Output: results/rq2/forecast_params.csv (version, group, rung, a, beta, sigma, curve_id, status, reason), forecast_networks.csv (the columns of
       ladder_networks.csv), forecast.csv (score_table.SCORE_COLUMNS), numbers_forecast.csv, forecast.md and forecast.png. 8 significant digits, no date
       or time of the run, replicates read by key in seed order, so the bytes do not depend on --max-workers. --status prints the complete and missing
       networks and grows nothing (a cell without a usable refit counts as complete; exit 0 or 3); --pilot grows one network per cell on a pilot seed,
       prints seconds, memory and the projected hours and writes nothing: no statistic is printed or kept.
Exit codes: 0 done (a rung that fails exits 0; a request that writes no table exits 0 after growing); 1 an input or a gate is missing, a task failed
       (finished files stay), a network of a usable cell is missing or forecast_params.csv and the refits disagree (--status); 2 a bad argument; 3 --status
       found networks missing.
"""
import argparse
import hashlib
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import family_holdout  # noqa: E402
import ladder_run  # noqa: E402
import ladder_table  # noqa: E402
import load  # noqa: E402
from rq2lib import acceptance, correction, forward_sim, groups, history, history_slots, ladder, ladder_runs, note, official, params, refit, score_table, stagekit, turnover, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "forecast"
RQ = "rq2"
FAMILIES = params.FAMILIES
GROUPS = ladder.GROUPS
RUNGS_HERE = refit.RUNGS  # M0, M1, M2, M3 and the joint fit
VERSIONS_ORDER = ("no_swarm", "full", "quant_collapsed")  # the order of work
CELLS = tuple((v, g, r) for v in VERSIONS_ORDER for g in GROUPS for r in RUNGS_HERE)
MAX_WORKERS = ladder_run.MAX_WORKERS
TABLES = ("forecast_params", "forecast_networks", "forecast", "numbers_forecast")
PARAM_COLUMNS = ("version", "group", "rung", "a", "beta", "sigma", "curve_id", "status", "reason")
PARAM_TEXT = ("version", "group", "rung", "curve_id", "status", "reason")
MONTHLY = "top10_so_far"  # the concentration path under the five statistics
NOT_GROWN = "no estimate"
LABEL_ROOM = 0.36        # the part of a panel that a "no estimate" label takes at its bottom; where the line of the real network lies there, the label goes to the top

D12_TEXT = ("D-12: a model that exists at the cutoff keeps the fitness learned from its own links before it, shrunk towards the average (M2 and M3 only; "
            "the other rungs have no fitness). A model that appears after the cutoff draws its fitness from the lognormal distribution with mean 1. The values of the old models, the "
            "spread of the new ones, the month factors and, for M2, the offset a are read together from one likelihood of the links before the cutoff, in which the fitness of a "
            "model has mean 1 over the models (`rq2lib/history_slots.py` for M2; for M3 `rq2lib/history.py`, which keeps the a and the age curve that are refitted without fitness). This is not circular: neither the "
            "values nor the spread use any link of the twelve months that are scored. Everywhere else in this project fitness is only drawn and never "
            "read from a model.")
SCALE_TEXT = ("**The fitness of the models at the cutoff (M2 and M3).** An old model was given its hits over its expected hits, and the expected hits had been scaled to the hits of its own cohort. "
              "That is its fitness relative to a mean weighted by exposure, which the hubs dominate, while a new model drew with an unweighted mean of 1. So the old models were too weak against "
              "the new ones, and a network grown by M2 or M3 itself missed its own forecast. The scores of these two rungs from before the correction therefore said nothing about the real network.")
PARAM_CELLS = (("M1 a", "M1", "a"), ("M2 a", "M2", "a"), ("M2 sigma", "M2", "sigma"), ("M3 a", "M3", "a"), ("M3 sigma", "M3", "sigma"), ("joint a", "joint", "a"), ("joint beta", "joint", "beta"))


# ---------------------------------------------------------------- the window
def cutoff_sec():
    """The cutoff of D-11 in epoch seconds (refit.FORECAST_CUTOFF)."""
    return int(pd.Timestamp(refit.FORECAST_CUTOFF).timestamp())


def end_sec():
    return int(pd.Timestamp(refit.FORECAST_END).timestamp())


def _month_numbers():
    return np.arange(turnover.month_index(refit.FORECAST_CUTOFF[:7]), turnover.month_index(refit.FORECAST_END[:7]), dtype=np.int64)


def forecast_months():
    """The twelve forecast months as 'YYYY-MM'."""
    return [turnover.month_label(m) for m in _month_numbers()]


# ---------------------------------------------------------------- the start state and the observed side
_STARTS = {}  # the last start state of this process: a work item grows several networks of one cell


def start_of(version, group):
    """(net, forward_sim.start_state at the cutoff) of the pooled four-family network or of one family."""
    key = (str(load.DATA), version, group)
    if key not in _STARTS:
        net = load.load_net(version, families=FAMILIES if group == "pooled" else (group,))
        _STARTS.clear()
        _STARTS[key] = (net, forward_sim.start_state(net, cutoff_sec(), end_sec()))
    return _STARTS[key]


def digest_of(start):
    """md5 over everything of a start state that a grown network depends on."""
    schedule = start["schedule"]
    digest = hashlib.md5(usedforsecurity=False)
    for values in (schedule.root_sec, schedule.slot_sec, schedule.slot_m, start["degree"], start["depth"], start["history"]["parent"],
                   start["history"]["child"], start["history"]["sec"], start["node"], start["slot_node"], (start["cutoff_sec"], start["end_sec"])):
        digest.update(np.ascontiguousarray(values, np.int64).tobytes())
    digest.update("\n".join(map(str, schedule.root_ids)).encode("utf-8"))
    return digest.hexdigest()


def real_counterpart(net, start):
    """The observed network cut to what a forecast network holds: the history of `start` and the observed links of the same slots, in the same node order.

    The history keeps its links and seconds; every slot keeps the links that its model really has. A link that the start state leaves out (a child dated
    at or after the end, an undated child, a history model's own parent after the cutoff) is not in it. The same forward_sim.join_history builds it and a
    grown network, so the two are read on the same terms. RuntimeError when a parent of a slot is not in the start state: the two sides would differ.
    """
    schedule = start["schedule"]
    order = np.concatenate([start["node"], net.index_of(schedule.root_ids[len(start["node"]):]), start["slot_node"]]).astype(np.int64)
    place = np.full(net.n_nodes, -1, np.int64)
    place[order] = np.arange(len(order))
    into_slot = np.zeros(net.n_nodes, bool)
    into_slot[start["slot_node"]] = True
    keep = into_slot[net.child]
    parent = place[net.parent[keep]]
    if (parent < 0).any():
        raise RuntimeError(f"{int((parent < 0).sum())} observed links of the forecast come from a model that the start state does not hold")
    nodes = None if net.nodes is None else net.nodes.iloc[order].reset_index(drop=True)
    node_sec = np.concatenate([schedule.root_sec, schedule.slot_sec])
    ids = np.concatenate([schedule.root_ids, net.ids[start["slot_node"]]])
    slots = load.Net(ids, node_sec, parent, place[net.child[keep]], net.rel[keep], nodes, {"source": "observed"})
    return forward_sim.join_history(slots, start)


def forecast_statistics(net, cutoff):
    """ladder_runs.measure of a joined network after the cutoff; the two monthly overlaps hold the twelve forecast months and no other."""
    got = ladder_runs.measure(net, since=cutoff)
    outside = ~np.isin(turnover.window_months(), _month_numbers())
    for name in ("overlap_new", "overlap_total"):
        got[name] = np.where(outside, np.nan, got[name])
    return got


# ---------------------------------------------------------------- the refits and the tasks
def refits_of(versions, groups):
    """{version: {"inp": refit.inputs, "got": {group: refit.pre_cutoff}}}, the versions in the order of work."""
    out = {}
    for version in [v for v in VERSIONS_ORDER if v in versions]:
        inp = refit.inputs(version)
        out[version] = {"inp": inp, "got": {group: refit.pre_cutoff(inp, group) for group in GROUPS if group in groups}}
        print(f"note: {version}: refitted on the links before {refit.FORECAST_CUTOFF[:10]}", flush=True)
    return out


def settings_of(inp, got, rung, group, where, attempt=None):
    """(spec that is grown, fitness of every model of inp["net"] or None, reason) of a rung whose refits are in got; the spec is None when the reason is not empty.

    M0, M1 and the joint fit take their refit as it is (refit.settings_from). M2 and M3 take the fitness of the models at the cutoff, the spread of the new ones and, for M2, the
    offset a from one likelihood, so that old and new models are on one scale. This is also how rq2_growth/forecast_check.py forecasts its planted networks. attempt is the
    reading of forecast_check.ATTEMPTS, None for the one in use (acceptance.IN_USE): 1 is rq2lib.history, 2 rq2lib.history_slots, which for M3 reads a and the age curve as well.
    """
    if rung not in history.RUNGS:
        ok, why = refit.usable(got, rung)
        return (refit.settings_from(got, rung, where), None, "") if ok else (None, None, why)
    revised = (acceptance.IN_USE[rung] if attempt is None else attempt) == 2
    whole = revised and rung == "M3"
    try:
        read = (history_slots if revised else history).read(inp, got, rung, group)
    except ValueError as e:
        return None, None, f"no estimate: {str(e).split('has no estimate: ')[-1]}"
    if read["note"]:
        return None, None, f"no estimate: fitness of the models at the cutoff: {read['note']}"
    spec = {"rung": rung, "rule": rung, "a": read["a"], "beta": 1.0, "eta": ("lognormal", read["sigma"]), "aging": None if rung == "M2" else read["spec"] if whole else got["beta1"]["spec"],
            "sigma": read["sigma"], "source": {"fitness": f"refit of {where}, fitness of the old models with its spread" + (" and a" if rung == "M2" else ", a and age curve" if whole else "")}}
    if rung == "M3" and not whole:
        spec["source"]["beta1"] = f"refit of {where}, {refit.PART_NAMES['beta1']}"
    return spec, read["eta"], ""


def in_schedule_order(inp, values, group, start):
    """The values of the history models of a start state in schedule order, from one value per model of the pooled net of the refit (mapped by id)."""
    where = inp["net"].index_of(start["schedule"].root_ids[:start["counts"]["history_models"]])
    if (where < 0).any():
        raise RuntimeError(f"{int((where < 0).sum())} history models of {group} are not in the pooled network of the refit")
    return np.asarray(values, np.float64)[where]


def request(refits, seeds=None):
    """(tasks, {(version, group, rung): reason}) for the cells of CELLS that `refits` holds.

    A cell whose refit is usable has a task (block "forecast") at the committed step of its rung; the others have their reason and no task. The spec of a
    task names the start state and the history's fitness by their md5, so a replicate file grown from another start counts as missing.
    """
    seeds = ladder.FORECAST_SEEDS if seeds is None else seeds
    steps = {rung: ladder_runs.chosen_step(rung) for rung in RUNGS_HERE}
    tasks, absent = [], {}
    for version, group, rung in CELLS:
        if version not in refits or group not in refits[version]["got"]:
            continue
        inp, got = refits[version]["inp"], refits[version]["got"][group]
        reason = acceptance.refusal(rung) if rung in acceptance.JUDGED else ""   # no forecast with a fitness that did not pass the check on planted networks
        if not reason:
            spec, values, reason = settings_of(inp, got, rung, group, f"{version} {group}, links before the cutoff")
        if reason:
            absent[(version, group, rung)] = reason
            continue
        start = start_of(version, group)[1]
        spec["source"] = dict(spec["source"], start=f"start state at the cutoff, md5 {digest_of(start)}")
        old = None
        if values is not None:
            old = in_schedule_order(inp, values, group, start)
            spec["source"]["history fitness"] = f"read with the spread, md5 {hashlib.md5(old.tobytes(), usedforsecurity=False).hexdigest()}"
        task = ladder_runs.make_task(STAGE, version, group, rung, seeds, spec=spec, step=steps[rung])
        task["eta_history"] = old
        tasks.append(task)
    return tasks, absent


# ---------------------------------------------------------------- one network
def grown_net(task, seed):
    """One forecast network of a task: the slots of the start state grown under its spec, joined to the history."""
    start = start_of(task["version"], task["group"])[1]
    if digest_of(start) not in task["spec"]["source"]["start"]:
        raise RuntimeError(f"the start state of {task['version']} {task['group']} is not the one the task was made from: the data changed during the run")
    return grow_on(start, task["spec"], task["eta_history"], ladder_runs.labels_of(task, seed), task["step"])


def grow_on(start, spec, old, labels, step):
    """The slots of a start state grown under a spec from the cutoff on, joined to the history; old holds the fitness of the history models, None for a rung without fitness."""
    schedule = start["schedule"]
    kwargs = {}
    if spec["a"] is not None:
        kwargs["a"] = spec["a"]
    if spec["rule"] in ladder.GENERAL_RULES:
        kwargs["beta"] = spec["beta"]
    if spec["aging"] is not None:
        kwargs["aging"] = spec["aging"]
    if spec["eta"] is not None:  # D-12: the history keeps its refitted values, every model that appears after the cutoff draws with mean 1
        sigma = spec["eta"][1]
        drawn = np.exp(sigma * load.rng_for(*labels, "eta").standard_normal(schedule.n_nodes - len(old)) - sigma ** 2 / 2)
        kwargs["eta"] = np.concatenate([old, drawn])
    sim = forward_sim.simulate_forward(schedule, spec["rule"], step=step, seed=labels, degree=start["degree"], depth=start["depth"],
                                       start_sec=start["cutoff_sec"], **kwargs)
    return forward_sim.join_history(sim, start)


def replicate(task, seed):
    """The arrays of one replicate file (the replicate function of ladder_runs.run)."""
    return forecast_statistics(grown_net(task, seed), cutoff_sec())


def _pilot_one(task):
    """Seconds to load the start state, seconds to grow one network on a pilot seed and read it, peak memory; the statistics are thrown away."""
    began = time.time()
    start_of(task["version"], task["group"])
    loaded = time.time()
    replicate(task, ladder.PILOT_SEEDS[0])
    return {"load_seconds": loaded - began, "seconds": time.time() - loaded, "peak_mb": stagekit.peak_memory_mb()}


def pilot(tasks, workers):
    """Time one network per task, at most `workers` at a time, and print the projected CPU hours, wall hours and peak memory; nothing is written."""
    if workers == 1:
        timed = [_pilot_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
            timed = [future.result() for future in [pool.submit(_pilot_one, task) for task in tasks]]
    cpu, peaks = 0.0, []
    for task, got in zip(tasks, timed):
        items = -(-len(task["seeds"]) // ladder_runs.ladder_chunk(task))
        cpu += (len(task["seeds"]) * got["seconds"] + items * got["load_seconds"]) / 3600
        peaks.append(got["peak_mb"] or 0.0)
        memory = "" if got["peak_mb"] is None else f", peak memory {got['peak_mb']:,.0f} MB"
        print(f"note: pilot {task['version']} {task['group']} {task['rung']} step {task['step']:g}: {got['seconds']:.1f} s per network, "
              f"{got['load_seconds']:.1f} s to load{memory}", flush=True)
    peak = sum(sorted(peaks, reverse=True)[:workers]) / 1024
    print(f"note: pilot projects {cpu:.2f} CPU-hours, {cpu / workers:.2f} hours on {workers} workers, peak memory about {peak:.1f} GB "
          f"({len(tasks)} networks timed)", flush=True)


def collect(tasks):
    """(rows of the networks table, {(version, group, rung): [arrays in seed order]}); ladder_run.Missing when a network of a task is not there."""
    rows, cells, lost = [], {}, []
    rule = validation_rule.rule_stamp()
    for task in tasks:
        for seed in task["seeds"]:
            got = ladder_runs.read_of(task, seed, replicate)
            if got is None or (task["spec"]["aging"] is not None and str(got.get("rule_stamp")) != rule):
                lost.append((task, seed))
                continue
            rows.append(ladder_run.row_of(task, seed, got))
            cells.setdefault((task["version"], task["group"], task["rung"]), []).append(got)
    if lost:
        task, seed = lost[0]
        raise ladder_run.Missing(f"{len(lost)} replicate files are missing, stale or written under another rule (for example "
                                 f"{ladder_runs.key_text(task, [seed])}): run rq2_growth/forecast.py again")
    return rows, cells


def listing_conflicts(tasks, absent):
    """Where an existing forecast_params.csv and the refits disagree on which cells have an estimate."""
    path = load.results_dir(RQ) / "forecast_params.csv"
    if not path.is_file():
        return []
    usable = {(t["version"], t["group"], t["rung"]) for t in tasks}
    out = []
    for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
        cell = (row["version"], row["group"], row["rung"])
        if row["status"] == NOT_GROWN and cell in usable:
            out.append(f"{' '.join(cell)}: forecast_params.csv lists it as no estimate, but its refit is usable")
        elif row["status"] == "estimate" and cell in absent:
            out.append(f"{' '.join(cell)}: forecast_params.csv lists an estimate, but its refit is not usable ({absent[cell]})")
    return out


# ---------------------------------------------------------------- the real side and the tables
def real_side(versions):
    """({version: the real values that score_rows takes}, {version: base rows}, {version: the real monthly path}, {(version, group): counts})."""
    real, bases, monthly, counts = {}, {}, {}, {}
    months = np.isin(turnover.window_months(), _month_numbers())
    for version in versions:
        per = {}
        for group in GROUPS:
            net, start = start_of(version, group)
            observed = real_counterpart(net, start)
            per[group] = forecast_statistics(observed, start["cutoff_sec"])
            counts[(version, group)] = start["counts"]
            if group == "pooled":
                bases[version] = score_table.base_rows(observed, (cutoff_sec(), end_sec()), observed.node_sec, since=cutoff_sec(), version=version)
        pooled = per["pooled"]
        real[version] = {"hist": (pooled["hist_k"], pooled["hist_n"]), "leaf_share": float(pooled["leaf_share"]), "top10_share": float(pooled["top10_share"]),
                         "top20_overlap": score_table.value_of(pooled, "top20_overlap"), "young_share": score_table.value_of(pooled, "young_share"),
                         "tail_slope": float(pooled["alpha5"]), "depth": {family: float(per[family]["mean_depth"]) for family in FAMILIES}}
        monthly[version] = {"real": np.asarray(pooled[MONTHLY], np.float64)[months]}
    return real, bases, monthly, counts


def monthly_bands(monthly, cells):
    """Add per version and rung the median and the 95% band of the monthly path of the pooled networks."""
    months = np.isin(turnover.window_months(), _month_numbers())
    for version, per in monthly.items():
        for rung in RUNGS_HERE:
            nets = cells.get((version, "pooled", rung))
            if not nets:
                continue
            paths = np.array([np.asarray(a[MONTHLY], np.float64)[months] for a in nets])
            lo, hi = np.percentile(paths, validation_rule.BAND, axis=0)
            per[rung] = (np.median(paths, axis=0), lo, hi)


def param_rows(tasks, absent):
    """One row per version, group and rung of the request: what is grown, or why nothing is."""
    by = {(t["version"], t["group"], t["rung"]): t["spec"] for t in tasks}
    out = []
    for cell in sorted(set(by) | set(absent), key=lambda c: (load.VERSIONS.index(c[0]), GROUPS.index(c[1]), RUNGS_HERE.index(c[2]))):
        row = {name: None for name in PARAM_COLUMNS}
        row.update(version=cell[0], group=cell[1], rung=cell[2], curve_id="", reason="")
        if cell in absent:
            row.update(status=NOT_GROWN, reason=absent[cell])
        else:
            spec = by[cell]
            row.update(status="estimate", a=spec["a"], beta=spec["beta"], sigma=spec["sigma"],
                       curve_id=family_holdout.curve_id(spec["a"], spec["beta"], spec["aging"]))
        out.append(row)
    return out


def param_frame(rows):
    frame = pd.DataFrame(rows, columns=list(PARAM_COLUMNS))
    for column in PARAM_COLUMNS:
        frame[column] = frame[column].fillna("").astype(str) if column in PARAM_TEXT else pd.to_numeric(frame[column]).astype(float)
    return frame


def reading_of(rows, refused=()):
    """validation_rule.second_reading of M3 and the joint fit on the forecast rows; not formed when the table lacks a version or when M3 was not accepted by the check on
    planted networks (refused: the rungs that were not)."""
    if "M3" in refused:
        return {"winner": None, "text": "Not formed: M3 has no forecast, because its fitness of the models at the cutoff did not pass the check on planted networks (forecast_check.md)."}
    missing = [v for v in validation_rule.VERSIONS if not any(r["version"] == v and r["rung"] in validation_rule.RUNGS for r in rows)]
    if missing:
        return {"winner": None, "text": f"Not formed: the second reading needs all three versions, and this table has no {ladder_table.names(missing)}."}
    return validation_rule.second_reading(score_table.votes_of(rows), score_table.vote_reasons(rows))


def number_rows(versions, counts, frame, cells, monthly, reading, steps, n_seeds, provisional):
    """(version, family = group, series = rung, name, value): the request, the steps, the counts of the start state, every score cell and the figure's path."""
    seeds = ladder.FORECAST_SEEDS[:n_seeds]
    out = [("", "", "", "seed_first", seeds[0]), ("", "", "", "seed_last", seeds[-1]), ("", "", "", "cutoff", refit.FORECAST_CUTOFF),
           ("", "", "", "end", refit.FORECAST_END), ("", "", "", "rule_stamp", validation_rule.rule_stamp()), ("", "", "", "band_low", validation_rule.BAND[0]),
           ("", "", "", "band_high", validation_rule.BAND[1]), ("", "", "", "step_aged", steps["M3"]), ("", "", "", "step_aging_free", steps["M1"]),
           ("", "", "second reading", "text", reading["text"])]
    for version in versions:
        out += [(version, "", "", "n_seeds", n_seeds), (version, "", "", "provisional", bool(provisional))]
        out += [(version, group, "", name, value) for group in GROUPS for name, value in counts[(version, group)].items()]
        for rung, path in monthly[version].items():
            values, suffix = (path, "") if rung == "real" else (path[0], "_median")
            out += [(version, "pooled", rung, f"{MONTHLY}_{month}{suffix}", value) for month, value in zip(forecast_months(), values)]
            if rung != "real":
                out += [(version, "pooled", rung, f"{MONTHLY}_{month}_{end}", value) for end, values in (("lo", path[1]), ("hi", path[2]))
                        for month, value in zip(forecast_months(), values)]
    for r in frame[~frame["group"].str.startswith("base:")].to_dict("records"):
        cell, name = (r["version"], r["group"], r["rung"]), r["statistic"]
        out += [(*cell, f"{name}_{field}", r[column]) for field, column in family_holdout.SCORE_NUMBERS]
        fails = float("nan") if r["fails"] is None or pd.isna(r["fails"]) else int(r["fails"])
        out += [(*cell, f"{name}_n_networks", int(r["n_networks"])), (*cell, f"{name}_fails", fails), (*cell, f"{name}_status", r["status"]),
                (*cell, f"{name}_outcome", ladder_table.OUTCOME_CODES[r["direction"]])]
        if r["status"] != "scored":
            out.append((*cell, f"{name}_reason", r["note"]))
    for cell, counted in ladder_table.counters_of(cells).items():
        out += [(*cell, f"count_{name}", value) for name, value in counted.items()]
    return out


# ---------------------------------------------------------------- the note
def _gap_text(gap):
    """'has no score on X and Y (reason)' for every reason among the rows without a score."""
    by = {}
    for row in gap:
        by.setdefault(row["note"] or row["status"], []).append(ladder_table.LABELS[row["statistic"]])
    return "; and ".join(f"has no score on {ladder_table.names(labels)} ({reason})" for reason, labels in by.items())


def control_text():
    """How often networks that were grown by the rungs without fitness miss their own forecast, from numbers_forecast_check.csv."""
    got = acceptance.control_fails()
    return " and ".join(f"those grown by {name} in {got[rung][0]} of {got[rung][1]}" for rung, name in (("joint", "the joint fit"), ("M1", "M1")))


def finding(frame, versions, absent, provisional, controls=""):
    """The first paragraph: for every version and rung the counted statistics that fail, then those that have no score with their reason, and the cells
    that were not grown; one sentence per line. A rung that the check on planted networks kept out has its reason once, in the last lines. controls is control_text(). provisional is the reason why the run is provisional (provisional_reason), empty for a final one."""
    counted = frame[frame["role"] == "counted"]
    words = ladder_table.NUMBER_WORDS
    lines = []
    if provisional:
        lines.append(f"Provisional run: {provisional}. This is not the committed result.")
    failed = int((counted["fails"] == True).sum())  # noqa: E712
    gaps = int((counted["status"] != "scored").sum())
    lines.append(f"Of {len(counted)} comparisons of a rung with the observed network after the cutoff on a counted statistic (version, rung and statistic), "
                 f"{failed} {'fails' if failed == 1 else 'fail'}" + (f" and {gaps} {'has' if gaps == 1 else 'have'} no score." if gaps else "."))
    if controls:
        lines.append(f"A fail of the joint fit is weak evidence here: in the check on planted networks (forecast_check.md), networks miss their own forecast in many comparisons, {controls}, "
                     "because the bands hold no uncertainty of the refitted parameters.")
    refused = refused_in(absent)
    for version in versions:
        for rung in RUNGS_HERE:
            part = counted[(counted["version"] == version) & (counted["rung"] == rung)].to_dict("records")
            if not part:
                continue
            head = f"On {version}, {ladder.RUNG_LABELS[rung]} "
            gap = [r for r in part if r["status"] != "scored"]
            failing = [r for r in part if r["status"] == "scored" and r["fails"] == True]  # noqa: E712
            have = len(part) - len(gap)
            if not have and rung in refused:
                lines.append(f"{head}has no score on any counted statistic: it was not grown, for the reason at the end of this paragraph.")
                continue
            if not have:
                reasons = {r["note"] or r["status"] for r in gap}
                why = next(iter(reasons)) if len(reasons) == 1 else "; ".join(f"{ladder_table.LABELS[r['statistic']]}: {r['note']}" for r in gap)
                lines.append(f"{head}has no score on any counted statistic: {why}.")
                continue
            if failing:
                many = f"all {words[have]}" if len(failing) == have else f"{words[len(failing)]} of {words[have]}"
                text = f"{head}fails {many} counted statistics{' that have a score' if gap else ''}: " + "; ".join(map(ladder_table.fail_clause, failing))
                text += f"; and {_gap_text(gap)}" if gap else ""
            elif gap:
                text = f"{head}fails no counted statistic among the {words[have]} that have a score, and {_gap_text(gap)}"
            else:
                text = f"{head}fails no counted statistic"
            lines.append(text + ".")
        lines += [f"Not grown on {v}: {group}, {ladder.RUNG_LABELS[rung]}: {reason}." for (v, group, rung), reason in absent.items() if v == version and rung not in refused]
    lines += [f"{ladder.RUNG_LABELS[rung]} was grown on no version and for no family: {reason}." for rung, reason in refused.items()]
    return "\n".join(lines)


def grown_names(refused):
    """The rungs that were grown, in words, and those that were not."""
    names = {"joint": "the joint fit"}
    text = ladder_table.names([names.get(r, r) for r in RUNGS_HERE if r not in refused])
    return text + (f"; {ladder_table.names(refused)} did not pass the check on planted networks and {'is' if len(refused) == 1 else 'are'} not grown" if refused else "")


def refused_in(absent):
    """{rung: reason} of the rungs that the check on planted networks kept out of this run (acceptance.refusal), from the absent cells."""
    return {rung: reason for (_, _, rung), reason in absent.items() if rung in acceptance.JUDGED and "forecast_check.md" in reason}


def outcome_text(refused):
    """What became of the correction of the fitness, for the section on what was corrected."""
    head = ("Both are now read from one likelihood under the rule that is grown. The reading, and the one revision that was allowed, were written down before they were tried, and tried on planted "
            "networks only (forecast_check.md). ")
    if not refused:
        return head + "M2 and M3 passed that check and were grown again."
    names = ladder_table.names(refused)
    return head + (f"{names} did not pass it, so {'its' if len(refused) == 1 else 'their'} forecast is withdrawn and not replaced: the rows read \"no estimate\". No forecast of the real network was grown "
                   f"with {'it' if len(refused) == 1 else 'them'} after the correction.")


def check_lines():
    """What the check on planted networks said of M2 and M3 (forecast_check.py), from its numbers file."""
    out = [f"{ladder_table.SHORT[rung]}, {acceptance.attempts_text(rung)}" for rung in acceptance.JUDGED]
    closed = acceptance.closed_text()
    return ["Whether a rung may be forecast this way was decided on planted networks before any forecast of the real network was grown with the corrected reading (forecast_check.md); the first "
            f"forecasts, with the faulty scale, had been scored before (commit {correction.COMMIT}). Compared were five statistics of "
            "twelve planted networks per attempt with their own forecasts. " + "; ".join(out) + ". A rung that does not pass has no estimate here.", ""] + ([closed, ""] if closed else [])


def provisional_reason(versions, n_seeds):
    """Why this run is provisional, as one clause: fewer networks than the full run, versions that were not asked for, or the flag alone."""
    full, lost = len(ladder.FORECAST_SEEDS), [v for v in load.VERSIONS if v not in versions]
    parts = ([f"{n_seeds} of {full} networks per rung"] if n_seeds < full else []) + ([f"without the versions {ladder_table.names(lost)}"] if lost else [])
    return "; ".join(parts) or "nothing is missing, the flag --provisional was given"


def late_labels(version):
    """{family: {"models", "links", "family_links"}} of the models that were in the network at the cutoff and got their own parent after it: a family label is inherited from the
    parents, so theirs comes from that later link alone. links: how many links they have as a parent before the cutoff in the family; family_links: all links of the family before it.

    A model of one of the four organisations has its label from its owner and is left out, and so is a family without such a model.
    """
    net, start = start_of(version, "pooled")
    old = np.zeros(net.n_nodes, bool)
    old[net.index_of(start["schedule"].root_ids[:start["counts"]["history_models"]])] = True
    late = np.unique(net.child[(net.t >= start["cutoff_sec"]) & (net.t < start["end_sec"]) & old[net.child]])
    late = late[[str(net.ids[i]).split("/")[0] not in official.ORG.values() for i in late]] if len(late) else late
    before, out = net.t < start["cutoff_sec"], {}
    for family in FAMILIES:
        member = groups.family_mask(net, family)
        mine = late[member[late]]
        links = before & member[net.parent] & member[net.child]
        if len(mine):
            out[family] = {"models": len(mine), "links": int((links & np.isin(net.parent, mine)).sum()), "family_links": int(links.sum())}
    return out


def label_lines(labels, versions):
    """What late_labels means for the refits, with its counts; [] when no version has such a model."""
    said = [f"{v}, {family}: {got['models']} model{'' if got['models'] == 1 else 's'} with {got['links']:,} of the {got['family_links']:,} links of the family before the cutoff"
            for v in versions for family, got in labels.get(v, {}).items()]
    return [] if not said else ["A model that got its own parent after the cutoff has its family label only from that later link, because a family is inherited from the parents and the labels are those of the whole "
                                f"snapshot. So its links as a parent before the cutoff enter the refit of that family, although the label was not known at the cutoff. Counted: {'; '.join(said)}.", ""]


def start_lines(numbers, versions):
    """The counts of the start state per version and group."""
    columns = (("history models", "history_models"), ("history links", "history_links"), ("new roots", "new_roots"),
               ("of them at their first child's second", "new_roots_at_first_child"), ("slots", "slots"), ("links onto slots", "slot_links"),
               (f"links left out: from {refit.FORECAST_END[:10]} on", "later_links"), ("links left out: own parent after the cutoff", "history_child_later_links"),
               ("links left out: undated child", "undated_links"))
    lines = ["| version | group | " + " | ".join(label for label, _ in columns) + " |", "|---|---|" + "---:|" * len(columns)]
    for version in versions:
        for group in GROUPS:
            cells = [f"{int(float(family_holdout.number(numbers, version, group, name))):,}" for _, name in columns]
            lines.append(f"| {version} | {group} | " + " | ".join(cells) + " |")
    return lines + [""]


def parameter_lines(table, versions):
    cells = PARAM_CELLS
    g4 = lambda v: "n/a" if pd.isna(v) else format(float(v), ".4g")  # noqa: E731
    lines = ["| version | group | " + " | ".join(label for label, _, _ in cells) + " |", "|---|---|" + "---:|" * len(cells)]
    for version in versions:
        for group in GROUPS:
            mine = table[(table["version"] == version) & (table["group"] == group)].set_index("rung")
            values = [g4(mine.loc[rung, column]) if mine.loc[rung, "status"] == "estimate" else NOT_GROWN for _, rung, column in cells]
            lines.append(f"| {version} | {group} | " + " | ".join(values) + " |")
    return lines + [""]


def render_note(table, param_table, numbers, absent, ctx):
    """The text of forecast.md (LF line ends, final newline) from the typed tables, the numbers table, the absent cells and ctx: versions, provisional,
    corrected (the lines of correction.section), votes, reading, counters and steps (the lines of score_table.step_section)."""
    versions, provisional, refused = ctx["versions"], ctx["provisional"], refused_in(absent)
    n = int(float(family_holdout.number(numbers, versions[0], "", "n_seeds")))
    cutoff, end = refit.FORECAST_CUTOFF[:10], refit.FORECAST_END[:10]
    months = forecast_months()
    before = turnover.month_label(turnover.month_index(months[0]) - 1)

    def count(version, name):
        return f"{int(float(family_holdout.number(numbers, version, 'pooled', name))):,}"

    controls = control_text()
    lines = [finding(table, versions, absent, provisional, controls), "",
             "# The network at the cutoff grown twelve months forward (MODEL-04, D-11, D-12)", "",
             f"Cutoff {cutoff}, fixed before any forecast was run. Every parameter is refitted on the links before it: the attachment kernel (a and beta), the "
             "age curve with beta fixed at 1, the joint fit of popularity and aging, and the lognormal fitness spreads of M2 and M3, for the pooled four-family "
             f"network and for each family on its own. The network as it was at the cutoff is then grown to {end} (the months {months[0]} to {months[-1]}) "
             f"{n} times per rung ({grown_names(refused)}), and what happened after the cutoff is compared with the observed network cut to the same "
             "models and links. Generated by `rq2_growth/forecast.py` from the frozen v1 data; nothing in it depends on when it was made.", "",
             "This is a test on links that were already observed, grown on observed arrivals: when a model arrives and how many parents it has are taken from "
             "the data, and only which parents it takes is drawn. So it is not a prediction of the future of the Hub.", "",
             "The rule is the one of the ladder (D-06): a rung fails a counted statistic when the real value lies outside the central 95% of its simulated "
             f"networks. Degree shape is a distance between CCDFs: {validation_rule.SHAPE_DECISION} Counted are the degree shape of the children received after "
             "the cutoff, the leaf share of the models that arrive after it, the top-10 share of the links after it, the overlap of the monthly top-20 lists over "
             f"the twelve months (the first against the observed list of {before}) and the depth of the models that arrive after it, the mean "
             "over the four family forecasts seed by seed. The pooled network gives the other four; the young share is shown and the tail slope is a diagnostic. "
             + score_table.TAIL_BOUND, "",
             "## The start state and what is left out", "",
             f"The start state holds the links before the cutoff and no other. Roots that appear after the cutoff are part of the observed arrivals: on the pooled "
             "network " + "; ".join(f"{v}: {count(v, 'new_roots')} new roots, {count(v, 'new_roots_at_first_child')} of which enter at their first child's second"
                                    for v in versions) + ".", "",
             f"Two kinds of link after the cutoff are not forecast. Links dated from {end} on: " + ", ".join(f"{v} {count(v, 'later_links')}" for v in versions)
             + " on the pooled network. A link of a model that was already in the network at the cutoff, as the parent of an earlier child, and got its own parent "
             "after the cutoff: " + ", ".join(f"{v} {count(v, 'history_child_later_links')}" for v in versions) + ". Links onto undated children are left out "
             "as well: " + ", ".join(f"{v} {count(v, 'undated_links')}" for v in versions) + ". The observed side is cut in the same way, so it holds "
             + ", ".join(f"{v} {count(v, 'slot_links')}" for v in versions) + " links after the cutoff on the pooled network.", ""]
    lines += label_lines(ctx["labels"], versions)
    lines += start_lines(numbers, versions)
    lines += ["## Fitness", "", D12_TEXT, "", *check_lines(),
              "The age grid of a family (12 or "
              "5 bins) comes from aging_groups.csv, which was chosen from hit counts of the whole window, the held-out months included.", "",
              "## The rungs", "", "M1′ is not run here: the two hold-out tests carry the rungs M0, M1, M2, M3 and the joint fit, for which the refits on part of the data are made, and M1′ and "
              "fitness without popularity are not among them. What M1′ gives on the whole window is in ladder_table.md.", "",
              "## Refitted parameters", "",
              "M1 grows with the a that is fitted with beta held at 1. " + ("" if "M2" in refused else "M2 grows with beta 1 as well; its a is read together with the fitness and so is not that of "
              "M1: a kernel without fitness reads part of the fitness of the hubs into the degree. ") + ("" if "M3" in refused else "M3's a belongs to the age curve with beta fixed at 1. ")
              + "The age curves are named by their id in forecast_params.csv.", ""]
    lines += parameter_lines(param_table, versions)
    lines += ["## Results", "", "Every row. A shown row has no fail: its direction says whether the real value lies outside the band. The families have rows for "
              "their depth only. forecast.png shows the five counted statistics by rung and version and, below them, the top-10 share of all links month by month "
              "over the twelve months.", ""]
    for version in versions:
        lines += ladder_table.result_tables(table, [version], RUNGS_HERE)
    lines += ctx["corrected"]
    lines += ["## M3 against the joint fit: a second reading", ""]
    lines += ladder_table.vote_table(table, ctx["votes"], versions)
    lines += ["", ctx["reading"], "",
              "The verdict of D-07 is the one of the validation table (ladder_table.md). "
              + ("The second reading would apply the same rule to the forecast; it is made only of rungs that passed the check on planted networks." if "M3" in refused_in(absent) else
                 "This is a second reading of the same rule on the forecast: it needs three wins on every version also when fewer than five statistics were scored, and it does not replace that "
                 "verdict."), ""]
    lines += score_table.absence_section(table.to_dict("records"))
    lines += ["## The matched base models", "",
              f"The four matched base models, {', '.join(params.BASE_LABELS[:-1])} and {params.BASE_LABELS[-1]}, have real rows for the links after the cutoff on "
              f"every version that was run. Their simulated cells read n/a: {score_table.BASE_REASON}. The columns models and k_max over N are those of the whole subtree, "
              "history included; the other columns read what came after the cutoff.", ""]
    lines += ladder_table.base_table(table, versions) + [""]
    lines += ctx["steps"]
    lines += ["The steps were not checked on forecast networks: the check of plan 08-06 grew networks with the parameters of the ladder and none of the forecast.", ""]
    if ctx["counters"]:
        lines += ["## What the runs did", "", *ladder_table.run_findings(ctx["counters"], "forward_sim.simulate_forward"), ""]
    lines += ["## What the bands leave out", "", ladder_table.parameter_text(ladder_table.count_text([n])), "",
              f"What that costs was seen in the check on planted networks (forecast_check.md, the pooled no_swarm network): networks that a rung grew itself miss a forecast made by the same steps, {controls} "
              "counted comparisons. Bands that held the uncertainty of the refitted parameters would be missed in about 5% of them. So a fail of the joint fit in this note is weak evidence "
              "against it.", ""] + score_table.held_out_section()
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------- the figure
def stats_figure(frame, monthly, versions):
    """Rows: the five counted statistics by rung, then the cumulative top-10 share over the twelve months; columns: the versions.

    A rung shows the median and the 95% band of its networks, the real value is black: one line, but for the degree shape one short mark per rung (the
    distance to that rung's own median curve). A rung without a score has its status written in its place and its reason under the figure. monthly[version]
    is {"real": path, rung: (median, lo, hi)}.
    """
    load.use_style()
    import matplotlib.pyplot as plt

    counted = validation_rule.COUNTED
    rungs = list(RUNGS_HERE)
    colors, short = ladder_table.RUNG_COLORS, ladder_table.SHORT
    fig, axes = plt.subplots(len(counted) + 1, len(versions), figsize=(4.0 * len(versions) + 1.2, 2.3 * (len(counted) + 1) + 1.6), squeeze=False)
    gaps = {}
    for i, statistic in enumerate(counted):
        for j, version in enumerate(versions):
            ax = axes[i][j]
            mine = frame[(frame["version"] == version) & (frame["statistic"] == statistic) & frame["rung"].isin(rungs)].set_index("rung")
            absent = []   # written when the panel has its limits, away from the line of the real network
            for x, rung in enumerate(rungs):
                if rung not in mine.index:
                    continue
                row = mine.loc[rung]
                if row["status"] != "scored":
                    absent.append((x, rung, row["status"]))
                    where = gaps.setdefault((rung, row["status"], row["note"]), ({}, {}))   # versions and statistics, in the order in which they come
                    where[0][version] = where[1][statistic] = None
                    continue
                low = row["median"] if statistic == "degree_shape" else row["lo"]
                ax.vlines(x, low, row["hi"], color=colors[rung], linewidth=3.0, zorder=2)
                ax.plot([x], [row["median"]], marker="o", markersize=5, color=colors[rung], zorder=3)
            real = mine["real"].dropna()
            if statistic == "degree_shape" and len(real):
                at = np.array([rungs.index(r) for r in real.index], float)
                ax.hlines(real.to_numpy(float), at - 0.35, at + 0.35, color="black", linewidth=1.4, zorder=4, label="real network")
            elif len(real):
                ax.axhline(float(real.iloc[0]), color="black", linewidth=1.4, zorder=1, label="real network")
            low, high = ax.get_ylim()
            at_bottom = statistic == "degree_shape" or not len(real) or (float(real.iloc[0]) - low) / (high - low) > LABEL_ROOM
            for x, rung, status in absent:
                ax.text(x, 0.03 if at_bottom else 0.97, status, rotation=90, ha="center", va="bottom" if at_bottom else "top", fontsize=7, color=colors[rung],
                        transform=ax.get_xaxis_transform())
            ax.set_xlim(-0.6, len(rungs) - 0.4)
            ax.set_xticks(range(len(rungs)))
            ax.set_xticklabels([short[r] for r in rungs], fontsize=8)
            if i == 0:
                ax.set_title(version)
            if j == 0:
                label = "distance of the CCDFs" if statistic == "degree_shape" else ladder_table.LABELS[statistic]
                ax.set_ylabel(label.replace(" (mean over the four families)", "\n(four families)").replace("month-to-month ", "monthly "), fontsize=8)
    months = forecast_months()
    x = np.arange(len(months))
    for j, version in enumerate(versions):
        ax = axes[len(counted)][j]
        for rung in rungs:
            if rung not in monthly[version]:
                continue
            median, lo, hi = monthly[version][rung]
            ax.fill_between(x, lo, hi, color=colors[rung], alpha=0.2, linewidth=0)
            ax.plot(x, median, color=colors[rung], linewidth=1.2, label=short[rung])
        ax.plot(x, monthly[version]["real"], color="black", linewidth=1.8, label="real network", zorder=5)
        ax.set_xticks(x[::3])
        ax.set_xticklabels(months[::3], fontsize=8)
        ax.set_xlabel(f"month, {months[0]} to {months[-1]}", fontsize=8)
        if j == 0:
            ax.set_ylabel("top-10 share of all links so far", fontsize=8)
    handles, labels = axes[len(counted)][0].get_legend_handles_labels()
    lines = [f"{ladder_table.names(where)} {short[rung]}, {ladder_table.names(ladder_table.LABELS[s] for s in statistics)}: {status} ({reason})"
             for (rung, status, reason), (where, statistics) in gaps.items() if "forecast_check.md" not in reason]
    refused = list(dict.fromkeys(short[rung] for rung, _, reason in gaps if "forecast_check.md" in reason))
    if refused:   # one line in the figure; the note gives the numbers of the check
        lines = [f"{ladder_table.names(refused)}: no estimate on any version, because the fitness of the models at the cutoff did not pass the check on planted networks "
                 "(forecast_check.md)."] + lines
    wrapped = [textwrap.fill(line, width=int(55 * len(versions)) + 30) for line in lines]
    height = fig.get_figheight()
    below = (0.16 * sum(w.count("\n") + 1 for w in wrapped)) / height
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, below))
    if wrapped:
        fig.text(0.01, below, "\n".join(wrapped), ha="left", va="top", fontsize=7)
    fig.tight_layout(rect=(0, below + 0.4 / height, 1, 1))
    return fig


# ---------------------------------------------------------------- the stage
def outputs(versions, tasks, absent, n_seeds, provisional):
    """({table name: text frame}, note text, figure) from the replicate files and the observed network; nothing is written."""
    rows_networks, cells = collect(tasks)
    present = [v for v in load.VERSIONS if v in versions]
    real, bases, monthly, counts = real_side(present)
    monthly_bands(monthly, cells)
    steps = {rung: ladder_runs.chosen_step(rung) for rung in RUNGS_HERE}
    rows = score_table.score_rows(real, cells, steps, rungs=RUNGS_HERE, versions=present, absent=absent, provisional=provisional)
    rows += [dict(row, provisional=provisional) for version in present for row in bases[version]]
    reading, votes = reading_of(rows, refused_in(absent)), score_table.votes_of(rows)
    frame = score_table.table_frame(rows)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(present, counts, frame, cells, monthly, reading, steps, n_seeds, provisional)])
    text = {name: family_holdout.as_text(value) for name, value in (("forecast_params", param_frame(param_rows(tasks, absent))),
            ("forecast_networks", ladder_run.table_frame(rows_networks, provisional)), ("forecast", frame), ("numbers_forecast", numbers))}
    table = family_holdout.typed_table(text["forecast"])
    param_table = family_holdout.typed(text["forecast_params"], [c for c in PARAM_COLUMNS if c not in PARAM_TEXT])
    corrected = correction.section("forecast", table, ladder_table.SHORT, lambda statistic, group: ladder_table.LABELS[statistic], extra=(SCALE_TEXT, outcome_text(refused_in(absent))))
    ctx = {"corrected": corrected, "versions": present, "provisional": provisional_reason(present, n_seeds) if provisional else "", "votes": votes, "reading": reading["text"], "counters": ladder_table.counters_of(cells),
           "labels": {version: late_labels(version) for version in present}, "steps": score_table.step_section()}
    return text, render_note(table, param_table, text["numbers_forecast"], absent, ctx), stats_figure(table, monthly, present)


def build_parser():
    """The argument parser: which versions and groups, how many networks and workers; nothing that could move the cutoff, a parameter or a step."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(VERSIONS_ORDER), help="network versions (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS), help="pooled network and families (default: all five)")
    ap.add_argument("--seeds", type=int, default=None, help=f"networks per cell, the first N of the seeds (default: all {len(ladder.FORECAST_SEEDS)})")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {MAX_WORKERS})")
    ap.add_argument("--pilot", action="store_true", help="time one network per cell, print the projected hours, write nothing")
    ap.add_argument("--status", action="store_true", help="print the complete and missing networks and grow nothing (exit 0 or 3)")
    ap.add_argument("--provisional", action="store_true", help="write the tables of a run with fewer versions or seeds, every row marked provisional")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    full = len(ladder.FORECAST_SEEDS)
    n_seeds = full if args.seeds is None else args.seeds
    if not 1 <= n_seeds <= full:
        ap.error(f"--seeds must be between 1 and {full}")
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    if args.pilot and args.status:
        ap.error("--pilot and --status cannot be asked for together")
    versions = [v for v in VERSIONS_ORDER if v in args.versions]
    groups = [g for g in GROUPS if g in args.groups]

    try:  # the gate of D-07 and the steps come before the refits, and every refit before the first network
        ladder_run.gate(RUNGS_HERE)
        for rung in RUNGS_HERE:
            ladder_runs.chosen_step(rung)
        tasks, absent = request(refits_of(versions, groups), ladder.FORECAST_SEEDS[:n_seeds])
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for (version, group, rung), reason in absent.items():
        print(f"note: {version} {group} {rung}: {reason}", flush=True)
    if args.status:
        conflicts = listing_conflicts(tasks, absent)
        if conflicts:
            print("error: " + "; ".join(conflicts[:2]) + (f"; and {len(conflicts) - 2} more" if len(conflicts) > 2 else ""), file=sys.stderr)
            return 1
        return ladder_run.status(tasks, replicate)
    if args.pilot:
        pilot(tasks, args.max_workers)
        return 0
    try:
        done = ladder_runs.run(tasks, args.max_workers, replicate=replicate, chunk=ladder_runs.ladder_chunk)
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: done, {done['grown']} networks grown, {done['complete']} were complete", flush=True)
    if len(groups) < len(GROUPS):
        print("note: no table written: a table needs all five groups", flush=True)
        return 0
    if (n_seeds < full or len(versions) < len(VERSIONS_ORDER)) and not args.provisional:
        print(f"note: no table written: {len(versions)} of 3 versions and {n_seeds} of {full} seeds; pass --provisional to write tables marked provisional",
              flush=True)
        return 0

    try:
        text, note_text, figure = outputs(versions, tasks, absent, n_seeds, bool(args.provisional))
    except (ladder_run.Missing, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for name in TABLES:
        print(f"wrote {load.save_table(text[name], name, RQ)}")
    print(f"wrote {note.write_note(note_text, load.results_dir(RQ) / 'forecast.md')}")
    print(f"wrote {load.save_fig(figure, 'forecast', RQ)}")
    table = family_holdout.typed_table(text["forecast"])
    counted = table[table["role"] == "counted"]
    print(f"result: {int((counted['fails'] == True).sum())} fail and {int((counted['status'] != 'scored').sum())} without a score, "  # noqa: E712
          f"of {len(counted)} counted rows{' (provisional)' if args.provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
