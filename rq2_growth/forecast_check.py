"""RQ2 growth-model ladder: does a planted rule survive its own forecast? The acceptance test of the forecast of M2 and M3 (MODEL-04; D-12, CR-01 of the Phase 8 review).

Run:   python rq2_growth/forecast_check.py [--max-workers 20] [--pilot | --status] [--provisional --networks 2 --forecasts 5]
       Before rq2_growth/forecast.py, which grows M2 and M3 only when they were accepted here. There is no argument that sets a rule, a limit, a parameter or a seed.
Why:   a forecast that misses the real network says something about the rung only if the same procedure does not miss a network that was grown by that rung. The forecast of
       M2 and M3 did, until the correction of 2026-12-27 (rq2lib/history.py and its revision, rq2lib/history_slots.py).
Input: the arrival schedule of the pooled four-family network of no_swarm (load.py, HFG_DATA replaces data/) and the parameter files of rq2lib.ladder (results/rq2/,
       HFG_RESULTS replaces results/). No link of the real network is read beyond its schedule, and no forecast of the real network is grown or read.
Steps: per rung (M2, M3 and the controls M1 and joint, which have no fitness) 12 networks are grown on that schedule with the committed parameters of the rung, at its committed
       step. Each takes the place of the real network: everything is refitted on its links before 2025-11-01 (refit.pre_cutoff, history.read), it is put back to that second and
       grown forward 40 times by the code of forecast.py (start_state, grow_on, forecast_statistics), and its own links after the cutoff are scored against those 40 networks by
       the unchanged rule of the ladder (score_table.group_rows, validation_rule) on the five counted statistics, with the depth of the pooled network in place of the mean
       over the families. The fails out of 60 are judged by rq2lib.acceptance, whose rule was written down before any code.
       ATTEMPTS lists what was tried, one entry per method and set of planted networks: one method, and at most one revision on new networks.
Output: results/rq2/forecast_check.csv (attempt, rung, seed, statistic, planted, median, lo, hi, direction, fails, networks, step), numbers_forecast_check.csv (per attempt and
       rung the fails, the limit, the errors and the outcome; per network the planted and the refitted numbers) and forecast_check.md. One replicate file per network in
       data/.cache/forecast_check, under a stamp of its settings and of the code of the reading, so a killed run goes on where it stopped and a change of the method grows
       everything again. 8 significant digits, no date or time of the run, so the bytes do not depend on --max-workers.
Runtime: 2,880 forecasts and 72 planted networks in all; the 48 of attempt 1 took 33 minutes on 20 workers with other work on the machine; --pilot times one network of each rung.
Exit codes: 0 done, accepted or not; 1 an input is missing or a work item failed (finished files stay); 2 a bad argument; 3 --status found networks missing.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import forecast  # noqa: E402
import ladder_run  # noqa: E402
import ladder_table  # noqa: E402
import load  # noqa: E402
from rq2lib import acceptance, correction, fitness_real, forward_sim, history, history_slots, ladder, ladder_runs, note, params, refit, score_table, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "forecast_check"
RQ = "rq2"
VERSION, GROUP = "no_swarm", "pooled"
ATTEMPTS = {1: {"rungs": acceptance.JUDGED + acceptance.CONTROLS, "seeds": tuple(range(1701, 1713)),
                "method": "the fitness of the old models, its spread and the month factors from one likelihood; a read in it for M2, a and the age curve of M3 as refitted "
                          "without fitness (`rq2lib/history.py`)"},
            2: {"rungs": acceptance.JUDGED, "seeds": tuple(range(1721, 1733)),
                "method": "the same likelihood with the parents of one model drawn without replacement, as the rule draws them; for M3 a and the age curve are read in it too "
                          "(`rq2lib/history_slots.py`)",
                "reason": "in attempt 1 the top-10 share of all 12 planted M2 networks came out too low, because a dominant hub that a model with several parents can name only once was taken for a "
                          "weaker model; and M3 kept an a that was fitted without fitness, which gives new models too few first links"}}
CONTROL_ATTEMPT = acceptance.CONTROL_ATTEMPT   # the controls have no fitness, so a revision does not change them: their networks are grown once
COUNTED = validation_rule.COUNTED
COLUMNS = ("attempt", "rung", "seed", "statistic", "planted", "median", "lo", "hi", "direction", "fails", "networks", "step")
MAX_WORKERS = ladder_run.MAX_WORKERS
REFITTED = ("a", "beta", "sigma")   # of the rung as it is forecast, beside the planted ones


# ---------------------------------------------------------------- keys and files
def method_stamp(attempt=1):
    """md5 over the syntax tree of the module of a reading without its docstrings: a changed method makes every forecast of a rung with fitness stale."""
    of = lambda module: validation_rule.rule_stamp(Path(module.__file__).read_text(encoding="utf-8"))  # noqa: E731
    return of(history) if attempt == 1 else f"{of(history)} {of(history_slots)}"


def keys(networks=acceptance.N_NETWORKS):
    """[(attempt, rung, seed)] of everything that was planted, in the order of work."""
    return [(attempt, rung, seed) for attempt, entry in ATTEMPTS.items() for rung in entry["rungs"] for seed in entry["seeds"][:networks]]


def path_of(key, what):
    attempt, rung, seed = key
    return load.DATA / ".cache" / "forecast_check" / f"check_{attempt}_{rung}_{seed}_{what}.npz"


def stamp_of(key):
    """The stamp of every file of one planted network: its settings, its labels, the step, the statistics code and, for a rung with fitness, the method."""
    attempt, rung, seed = key
    spec = ladder.settings(VERSION, GROUP, rung)
    if rung in acceptance.JUDGED:
        spec = dict(spec, source=dict(spec["source"], method=method_stamp(attempt), attempt=attempt))
    return ladder_runs.stamp_of(spec, labels_of(key), ladder_runs.chosen_step(rung))


def labels_of(key, network=None):
    """The stream of a planted network, or of one of its forecasts."""
    attempt, rung, seed = key
    planted = ladder.labels(STAGE, VERSION, GROUP, rung, seed)
    return planted if network is None else planted + ("forward", attempt, network)


def missing(key, forecasts):
    """(the planted network is missing, [numbers of the forecasts that are]); a planted network whose refit is no estimate has no forecasts."""
    stamp = stamp_of(key)
    planted = ladder_runs.read(path_of(key, "planted"), stamp)
    if planted is not None and str(planted["refit_note"]):
        return False, []
    return planted is None, [i for i in range(forecasts) if ladder_runs.read(path_of(key, f"{i:02d}"), stamp) is None]


# ---------------------------------------------------------------- one planted network
def refitted(net, rung, attempt):
    """(spec that is grown forward, fitness of every model or None, note) of a planted network, from its links before the cutoff."""
    start, end = fitness_real.window()
    inp = refit.net_inputs(net, VERSION, start, end, net.node_sec)
    got = refit.pre_cutoff(inp, GROUP)
    return forecast.settings_of(inp, got, rung, GROUP, "a planted network before the cutoff", attempt)


def work(key, forecasts):
    """Grow one planted network, refit it and write what is missing of it: the planted side and its forecasts; returns the seconds of each part."""
    attempt, rung, seed = key
    lost_planted, lost = missing(key, forecasts)
    if not lost_planted and not lost:
        return {}
    began = time.time()
    stamp, step, spec = stamp_of(key), ladder_runs.chosen_step(rung), ladder.settings(VERSION, GROUP, rung)
    net = ladder.grow(ladder.schedule_of(VERSION, GROUP), spec, labels_of(key), step)
    net = load.Net([f"planted:{i}" for i in range(net.n_nodes)], net.node_sec, net.parent, net.child, net.rel, net.nodes, net.meta)   # the forecasts number their own models sim:0000000
    planted = time.time()
    mine, eta, why = refitted(net, rung, attempt)
    start = forward_sim.start_state(net, forecast.cutoff_sec(), forecast.end_sec())
    if lost_planted:
        arrays = forecast.forecast_statistics(forecast.real_counterpart(net, start), start["cutoff_sec"])
        numbers = {name: np.nan if mine is None or mine[name] is None else mine[name] for name in REFITTED}
        ladder_runs.write(path_of(key, "planted"), {**arrays, **{f"refit_{name}": value for name, value in numbers.items()}, "refit_note": why}, stamp)
    fitted = time.time()
    if not why:
        old = None if eta is None else eta[net.index_of(start["schedule"].root_ids[:start["counts"]["history_models"]])]
        for i in lost:
            grown = forecast.grow_on(start, mine, old, labels_of(key, i), step)
            ladder_runs.write(path_of(key, f"{i:02d}"), forecast.forecast_statistics(grown, start["cutoff_sec"]), stamp)
    return {"plant": planted - began, "refit": fitted - planted, "forecast": (time.time() - fitted) / max(len(lost), 1)}


# ---------------------------------------------------------------- the scores
def as_real(arrays):
    """The planted network after the cutoff in the form in which score_table.group_rows takes the real one."""
    return {"hist": (arrays["hist_k"], arrays["hist_n"]), "leaf_share": float(arrays["leaf_share"]), "top10_share": float(arrays["top10_share"]),
            **{name: score_table.value_of(arrays, name) for name in ("top20_overlap", "young_share", "tail_slope", "depth")}}


def score(key, forecasts):
    """The five counted rows of one planted network against its own forecasts, by the rule of the ladder; a refit that is no estimate fails all five."""
    attempt, rung, seed = key
    stamp, step = stamp_of(key), ladder_runs.chosen_step(rung)
    planted = ladder_runs.read(path_of(key, "planted"), stamp)
    why = str(planted["refit_note"])
    nets = [] if why else [ladder_runs.read(path_of(key, f"{i:02d}"), stamp) for i in range(forecasts)]
    rows = score_table.group_rows(as_real(planted), nets, step, VERSION, GROUP, rung, absent=why)
    out = [{"attempt": attempt, "rung": rung, "seed": seed, "statistic": r["statistic"], "planted": r["real"], "median": r["median"], "lo": r["lo"], "hi": r["hi"],
            "direction": r["direction"], "fails": True if r["status"] != "scored" else bool(r["fails"]), "networks": len(nets), "step": step} for r in rows if r["role"] == "counted"]
    return out, {**{name: float(planted[f"refit_{name}"]) for name in REFITTED}, "note": why}


def judge(frame):
    """{(attempt, rung): {"fails", "trials", "rate", "limit", "errors": {statistic: mean of (planted - median) / planted}, "accepted", "why"}} by rq2lib.acceptance."""
    controls = frame[(frame["attempt"] == CONTROL_ATTEMPT) & frame["rung"].isin(acceptance.CONTROLS)]
    out = {}
    for (attempt, rung), mine in frame.groupby(["attempt", "rung"], sort=False):
        fails, trials = int(mine["fails"].sum()), len(mine)
        rate, limit = acceptance.limit_of(int(controls["fails"].sum()), len(controls), trials)
        errors = {s: float(((part["planted"] - part["median"]) / part["planted"]).mean(skipna=False)) for s, part in mine.groupby("statistic", sort=False)
                  if s != "degree_shape"}
        ok, why = acceptance.accept(fails, limit, errors["top10_share"])
        out[(attempt, rung)] = {"fails": fails, "trials": trials, "rate": rate, "limit": limit, "errors": errors, "accepted": ok if rung in acceptance.JUDGED else None,
                                "why": why if rung in acceptance.JUDGED else ""}
    return out


# ---------------------------------------------------------------- the outputs
def number_rows(frame, fits, judged, networks, forecasts, provisional):
    """(version, family = attempt, series = rung, name, value) rows: the design, the outcome of every rung and the numbers of every planted network."""
    out = [("", "", "", "provisional", bool(provisional)), ("", "", "", "networks", networks), ("", "", "", "forecasts", forecasts),
           ("", "", "", "rule_stamp", validation_rule.rule_stamp()), *(("", f"attempt {attempt}", "", "method_stamp", method_stamp(attempt)) for attempt in ATTEMPTS)]
    for (attempt, rung), got in judged.items():
        where = (VERSION, f"attempt {attempt}", rung)
        mine = frame[(frame["attempt"] == attempt) & (frame["rung"] == rung)]
        out += [(*where, "fails", got["fails"]), (*where, "trials", got["trials"]), (*where, "top10_error", got["errors"]["top10_share"])]
        out += [(*where, f"fails_{s}", int(part["fails"].sum())) for s, part in mine.groupby("statistic", sort=False)]
        out += [(*where, f"error_{s}", value) for s, value in got["errors"].items()]
        if rung in acceptance.JUDGED:
            out += [(*where, "control_rate", got["rate"]), (*where, "limit", got["limit"]), (*where, "accepted", got["accepted"]), (*where, "why", got["why"])]
        spec = ladder.settings(VERSION, GROUP, rung)
        out += [(*where, f"planted_{name}", spec[name]) for name in REFITTED if spec[name] is not None]
    for (attempt, rung, seed), got in fits.items():
        where = (VERSION, f"attempt {attempt}", rung)
        out += [(*where, f"refit_{name}_{seed}", got[name]) for name in REFITTED if np.isfinite(got[name])]
        if got["note"]:
            out.append((*where, f"refit_note_{seed}", got["note"]))
    return out


def percent(value):
    return f"{value:+.1%}" if np.isfinite(value) else "n/a"


def lost_lines(fits):
    """The planted networks whose refit is no estimate, with the reason; they count as five fails and leave the mean error of their rung without a value."""
    lost = [(key, got["note"]) for key, got in fits.items() if got["note"]]
    return [f"- Attempt {attempt}, {ladder_table.SHORT[rung]}, seed {seed}: {why}. It counts as five fails, and the mean error of the rung is not formed." for (attempt, rung, seed), why in lost]


def use_text(rung, judged):
    """Which attempt of a rung the forecast takes, and why not another one that was accepted."""
    attempt = acceptance.IN_USE[rung]
    if (attempt, rung) not in judged:
        return f"{ladder_table.SHORT[rung]} attempt {attempt}, which is not in this run"
    text = f"{ladder_table.SHORT[rung]} attempt {attempt}" + ("" if judged[(attempt, rung)]["accepted"] else ", which was not accepted, so the rung has no forecast")
    if not any(got["accepted"] for (_, r), got in judged.items() if r == rung):
        return f"{ladder_table.SHORT[rung]} has no forecast, because no attempt was accepted"
    other = [a for (a, r), got in judged.items() if r == rung and a != attempt and got["accepted"]]
    return text + (f" (attempt {other[0]} was accepted, but it reads the a and the age curve of the rung again, and the correction may not change the parameters of M3 without a decision of "
                   "the owner)" if other else "")


def render_note(frame, fits, judged, networks, forecasts, provisional, closed=""):
    """The text of forecast_check.md from the scores; closed is acceptance.closed_text, why M3 has no forecast."""
    g3, label = ladder_table.g3, ladder_table.LABELS
    lines = []
    if provisional:
        lines += [f"Provisional run: {networks} networks per rung and {forecasts} forecasts each. This is not the committed result.", ""]
    for (attempt, rung), got in judged.items():
        if rung in acceptance.JUDGED:
            said = "is accepted" if got["accepted"] else f"is not accepted ({got['why']})"
            lines.append(f"Attempt {attempt}, {ladder.RUNG_LABELS[rung]}: {said}. {got['fails']} of {got['trials']} comparisons fail, at most {got['limit']} may; "
                         f"{acceptance.error_text(got['errors']['top10_share'])}.")
    lines += ["", "# Does a planted rule survive its own forecast? (D-12, CR-01 of the Phase 8 review)", "",
              "Until 2026-12-27 the forecast of M2 and M3 did not: networks that were grown by M2 or M3 missed their own forecast, because the fitness of the models at the cutoff and "
              "the fitness drawn by new models were not on one scale. That was found in the code review, after the first score. This check decides whether the corrected reading "
              "may be used on the real network. Its rule was written down before any code of the correction. The first forecasts of the real network with M2 and M3 (plan 08-11) had been grown "
              f"and scored before that, under the faulty scale; their scores are those of commit {correction.COMMIT} (before_correction.csv). No forecast of the real network with M2 or M3 "
              "under the corrected reading was grown or read before the outcome was committed. Generated by `rq2_growth/forecast_check.py`; nothing in it depends on when it was made.", "",
              f"Per rung {networks} networks are grown on the arrivals of the pooled {VERSION} network with the committed parameters. Each takes the place of the real network: it is refitted "
              f"before {refit.FORECAST_CUTOFF[:10]} and forecast {forecasts} times by the code of the forecast, and its own links after the cutoff are scored by the rule of the ladder "
              "(validation_rule, unchanged) on the five counted statistics, with the depth of the pooled network in place of the mean over the families. M1 and the joint fit have no "
              "fitness; they are the controls, and their fail rate is what the refit of the parameters alone costs, because the bands leave out the uncertainty of a refit.", "",
              f"A rung is accepted when its fails are at most the {acceptance.QUANTILE:.1%} point of a binomial with the pooled fail rate of the two controls (at least {acceptance.MIN_RATE:.0%}), and "
              f"when the mean of (planted - median) / planted of the top-10 share is within {acceptance.MAX_ERROR:.0%} of 0.", "", "## Outcome", "",
              "| attempt | rung | " + " | ".join(label[s].split(" (")[0] for s in COUNTED) + " | fails | at most | mean error of the top-10 share | outcome |",
              "|---|---|" + "---:|" * (len(COUNTED) + 3) + "---|"]
    for (attempt, rung), got in judged.items():
        mine = frame[(frame["attempt"] == attempt) & (frame["rung"] == rung)].groupby("statistic")["fails"].sum()
        role = "control" if got["accepted"] is None else "accepted" if got["accepted"] else "not accepted"
        lines.append(f"| {attempt} | {ladder_table.SHORT[rung]} | " + " | ".join(str(int(mine[s])) for s in COUNTED)
                     + f" | {got['fails']} of {got['trials']} | {'' if got['accepted'] is None else got['limit']} | {percent(got['errors']['top10_share'])} | {role} |")
    rate = next(iter(judged.values()))["rate"]
    lines += ["", f"The columns of the statistics count the fails among {networks} networks. Pooled fail rate of the controls: {rate:.1%}.", "", "## What was tried", ""]
    lines += [f"- Attempt {attempt} ({', '.join(ladder_table.SHORT[r] for r in entry['rungs'])}; planted seeds {entry['seeds'][0]} to {entry['seeds'][-1]}): {entry['method']}."
              + (f" Reason for the revision: {entry['reason']}." if entry.get("reason") else "") for attempt, entry in ATTEMPTS.items()]
    lines += ["", *lost_lines(fits)]
    lines += ["", "What the forecast takes: " + "; ".join(use_text(rung, judged) for rung in acceptance.JUDGED) + "."] + (["", closed] if closed else [])
    lines += ["", "## Planted and refitted numbers", "", "The mean over the planted networks, with the smallest and the largest.", "",
              "| attempt | rung | number | planted | refitted before the cutoff |", "|---|---|---|---:|---|"]
    for (attempt, rung) in judged:
        spec = ladder.settings(VERSION, GROUP, rung)
        for name in REFITTED:
            values = np.array([got[name] for (a, r, _), got in fits.items() if (a, r) == (attempt, rung) and np.isfinite(got[name])])
            if spec[name] is not None and len(values) and not (name == "beta" and rung != "joint"):
                lines.append(f"| {attempt} | {ladder_table.SHORT[rung]} | {name} | {g3(spec[name])} | {g3(values.mean())} ({g3(values.min())} to {g3(values.max())}) |")
    lines += ["", "## Every network", "", "The top-10 share after the cutoff, planted and forecast.", "", "| attempt | rung | seed | planted | median | 95% band | fails of five |",
              "|---|---|---|---:|---:|---|---:|"]
    fails = frame.groupby(["attempt", "rung", "seed"])["fails"].sum()
    for r in frame[frame["statistic"] == "top10_share"].to_dict("records"):
        lines.append(f"| {r['attempt']} | {ladder_table.SHORT[r['rung']]} | {r['seed']} | {g3(r['planted'])} | {g3(r['median'])} | {g3(r['lo'])} to {g3(r['hi'])} | "
                     f"{int(fails[(r['attempt'], r['rung'], r['seed'])])} |")
    lines += ["", "## What this does not show", "",
              "The check is made on the pooled network of no_swarm with one set of parameters per rung. The other versions and the families are forecast by the same code without a check of "
              "their own. An accepted rung is one whose forecast would hold a network that was grown by its own rule; it does not say that the real network was grown by it.", ""]
    return "\n".join(lines)


def outputs(networks, forecasts, provisional):
    """Score every planted network and write the three files; returns the outcome."""
    rows, fits = [], {}
    for key in keys(networks):
        mine, fits[key] = score(key, forecasts)
        rows += mine
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in ("planted", "median", "lo", "hi"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    judged = judge(frame)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, fits, judged, networks, forecasts, provisional)])
    print(f"wrote {load.save_table(frame, STAGE, RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, acceptance.NAME, RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(frame, fits, judged, networks, forecasts, provisional, acceptance.closed_text(numbers)), load.results_dir(RQ) / f'{STAGE}.md')}")
    return judged


# ---------------------------------------------------------------- the stage
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-workers", type=int, default=1, help=f"planted networks worked on at a time, each in its own process (1 to {MAX_WORKERS})")
    ap.add_argument("--networks", type=int, default=acceptance.N_NETWORKS, help="planted networks per rung (fewer need --provisional)")
    ap.add_argument("--forecasts", type=int, default=acceptance.N_FORECASTS, help="forecasts per planted network (fewer need --provisional)")
    ap.add_argument("--pilot", action="store_true", help="time the first planted network of each rung with one forecast, print the projected minutes")
    ap.add_argument("--status", action="store_true", help="print what is complete and missing and grow nothing (exit 0 or 3)")
    ap.add_argument("--provisional", action="store_true", help="write the tables of a smaller run, marked provisional: no stage accepts a rung from them")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    if not (1 <= args.networks <= acceptance.N_NETWORKS and 1 <= args.forecasts <= acceptance.N_FORECASTS):
        ap.error(f"--networks must be 1 to {acceptance.N_NETWORKS} and --forecasts 1 to {acceptance.N_FORECASTS}")
    smaller = (args.networks, args.forecasts) != (acceptance.N_NETWORKS, acceptance.N_FORECASTS)
    if smaller and not (args.provisional or args.status or args.pilot):
        ap.error("fewer networks or forecasts than the brief asks for need --provisional")
    try:
        ladder_run.gate(ladder.AGED_RUNGS)
        todo = keys(args.networks)
        lost = {key: missing(key, args.forecasts) for key in todo}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.status:
        for attempt, rung in dict.fromkeys(key[:2] for key in todo):
            mine = [lost[key] for key in todo if key[:2] == (attempt, rung)]
            print(f"status: attempt {attempt} {rung}: {sum(p for p, _ in mine)} planted networks and {sum(len(f) for _, f in mine)} forecasts missing", flush=True)
        return 3 if any(p or f for p, f in lost.values()) else 0
    if args.pilot:
        first = [next(key for key in todo if key[1] == rung) for rung in ATTEMPTS[max(ATTEMPTS)]["rungs"]]
        with ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1) as pool:
            timed = dict(zip(first, pool.map(work, first, [1] * len(first))))
        total = 0.0
        for key, got in timed.items():
            if got:
                one = got["plant"] + got["refit"] + args.forecasts * got["forecast"]
                total += one * args.networks
                print(f"note: pilot {key[1]}: {got['plant']:.0f} s to plant, {got['refit']:.0f} s to refit, {got['forecast']:.1f} s per forecast; {one / 60:.1f} min per network", flush=True)
        print(f"note: pilot projects {total / 3600:.1f} CPU-hours, {total / 60 / args.max_workers:.0f} minutes on {args.max_workers} workers", flush=True)
        return 0

    began, items = time.time(), [key for key in todo if lost[key][0] or lost[key][1]]
    print(f"note: {len(items)} planted networks to grow or finish, {sum(len(lost[key][1]) for key in items)} forecasts", flush=True)
    items.sort(key=lambda key: key[1] not in ladder.AGED_RUNGS)   # the longest first
    try:
        if args.max_workers == 1:
            for key in items:
                work(key, args.forecasts)
        else:
            pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
            futures = {pool.submit(work, key, args.forecasts): key for key in items}
            try:
                for i, future in enumerate(as_completed(futures), start=1):
                    future.result()
                    print(f"note: {i}/{len(items)} planted networks, {time.time() - began:.0f}s; {futures[future]}", flush=True)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        judged = outputs(args.networks, args.forecasts, bool(args.provisional))
    except Exception as e:  # a work item failed: what is finished stays
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    for (attempt, rung), got in judged.items():
        print(f"result: attempt {attempt} {rung}: {got['fails']} of {got['trials']} fail, limit {got['limit']}, top-10 error {percent(got['errors']['top10_share'])}"
              + ("" if got["accepted"] is None else f": {'accepted' if got['accepted'] else 'not accepted, ' + got['why']}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
