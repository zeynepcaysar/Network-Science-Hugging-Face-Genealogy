"""RQ2 growth-model ladder, step 2: score the rungs against the real network, one table, one note, two figures (MODEL-03; D-01 to D-10, D-15).

Run:   python rq2_growth/ladder_table.py [--versions full no_swarm quant_collapsed] [--rungs M0 M1 M1p M2 M3 joint gamma M1p_upper] [--provisional]
       A --versions or --rungs subset needs --provisional: the run then marks every row provisional and forms no verdict; without it the run exits 2 and
       writes nothing. Without --rungs the request holds the seven required rungs, and the optional rung M1p_upper (M1' at the upper limit of the measured beta, plan 08-18) as
       soon as its parameters are there (rows m1p_upper of results/rq2/ladder_params.csv): its rows are added, those of the seven and the verdict stay as they are. A run that does not name it
       does not replace a table that holds it (exit 2).
       There is no argument that sets a parameter, a step or a rule: a rung that fails a statistic is a result, and nothing is changed because of it (D-07).
Input: the replicate files of rq2_growth/ladder_run.py (data/.cache/ladder, through rq2lib.ladder_runs, read at ladder_runs.chosen_step of each rung; a file of
       another stamp is not read, and a network with aging stored under another rule than the code's validation_rule.rule_stamp() stops the stage); the frozen
       network through load.py for the real values (the pooled four-family network of each version and the network of each family); results/rq2/
       numbers_ladder_step.csv for the step; before_correction.csv for the scores from before the correction of 2026-12-27; numbers_forecast_check.csv for one sentence on the
       a of M3 (forecast_check.py runs later in the order of the stages: without its file the sentence is left out and the run says so). HFG_DATA replaces data/, HFG_RESULTS replaces results/.
Steps: per version the real network is measured by the code that measured the simulated ones (rq2lib.ladder_runs.measure on the pooled network, over the window of
       fitness_real.window() and the date supplement; validation.mean_depth on the network of each family); per version and rung the five counted statistics
       (degree shape, leaf share, top-10 edge share, month-to-month top-20 overlap, depth as the mean over the four families seed by seed), the shown ones (young
       share, depth of each family) and the diagnostic tail slope are scored by rq2lib.score_table through rq2lib.validation_rule (D-06, D-08, D-09, D-15); the
       votes and the verdict of D-07 come from validation_rule.verdict on the three versions, and from nothing else. Beside the verdict stands how often it and every
       vote stay when the networks of M3 and the joint fit are drawn again with replacement (vote_stability): a reading that was added after the scores were seen.
Output: results/rq2/ladder_table.csv (one row per version, rung and statistic, and one row per matched base model and statistic with real values only: version,
       group, rung, statistic, role, status, step, n_networks, real, median, lo, hi, fails, direction, miss, miss_rel, closeness, note, provisional),
       ladder_shape.csv (the CCDF of the real network and the band of every rung), numbers_ladder_table.csv (every number of the note, the votes, the verdict, the rule
       stamp in the code and in the replicates), ladder_table.md (the note), ladder_stats.png and ladder_ccdf.png. load.save_table with 8 significant digits; no file holds
       a date or time of the run, and replicates are read by key in seed order, so a rerun gives the same bytes.
Exit codes: 0 done (a rung that fails exits 0); 1 an input is missing, stale or written under another rule (the message names the stage to run); 2 a subset without
       --provisional, a table that holds the optional rung while the request does not, or a bad argument.
"""
import argparse
import functools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import acceptance, correction, fitness_real, ladder, ladder_runs, note, params, refit, score_table, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_table"
RQ = "rq2"
GROUP = "pooled"
OUTCOME_CODES = {"inside": 0, "above": 1, "below": -1, "none": 2, "": 3, "equal": 0, "real tail heavier": 1, "real tail lighter": -1}
LABELS = {"degree_shape": "degree shape", "leaf_share": "leaf share", "top10_share": "top-10 edge share", "top20_overlap": "month-to-month top-20 overlap",
          "depth": "depth (mean over the four families)", "young_share": "young share", "tail_slope": "tail slope",
          **{f"depth:{f}": f"depth of {f}" for f in params.FAMILIES}}
SHORT = {"M0": "M0", "M1": "M1", "M1p": "M1′", "M2": "M2", "M3": "M3", "joint": "joint", "gamma": "gamma", "M1p_upper": "M1′ upper"}
RUNG_COLORS = {"M0": "#E69F00", "M1": "#56B4E9", "M1p": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "joint": "#CC79A7", "gamma": "#7F7F7F",
               "M1p_upper": "#332288"}  # Okabe-Ito, and a dark blue for the optional rung; black is the real network
CCDF_RUNGS = ("M0", "M1", "M2", "M3", "joint", "gamma", "M1p_upper")   # M1′ is left out to keep the panels readable; its band is in ladder_shape.csv
CLOSE_TO_ONE = 0.05   # a pooled exponent of M1′ nearer to 1 than this is called close to 1 in the note; wording only, no rule reads it
DRAWS = 5000   # resampled sets of networks behind the reading of how firm the votes are (WR-01 of the Phase 8 review); no rule reads it
VOTES = ("M3", "joint", "tie")
GAMMA_NOTE = ("The shape of its gamma fitness is the a of the headline kernel row, as in the control of Phase 7 (D-05). That a was fitted together with the free beta, like the one that M1 and M2 "
              "had before their correction; this rung was left as it was, because it grows with beta 0 and uses no kernel k + a.")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


class StampMismatch(RuntimeError):
    """A replicate with aging was stored under another rule than the one the code holds (validation_rule.rule_stamp)."""


# ---------------------------------------------------------------- inputs
def build_parser():
    """The argument parser: what to score and whether a subset may be written, and nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--rungs", nargs="+", choices=list(ladder.ALL_RUNGS), default=None,
                    help="rungs of the ladder (default: the seven required ones, and the optional M1p_upper when results/rq2/ladder_params.csv has its rows)")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions or rungs, forms no verdict")
    return ap


def task_of(version, group, rung):
    """The task of one cell at the committed step of its rung: pooled seeds 1001 to 1100, family seeds 1101 to 1200."""
    seeds = ladder.POOLED_SEEDS if group == GROUP else ladder.FAMILY_SEEDS
    return ladder_runs.make_task("ladder", version, group, rung, seeds, step=ladder_runs.chosen_step(rung))


def chosen_steps(rungs):
    """{rung: the committed simulator step}."""
    return {rung: ladder_runs.chosen_step(rung) for rung in rungs}


def read_cell(version, group, rung):
    """(task, {seed index: arrays}) of the replicate files of one cell that carry the current stamp; absent or stale files are not in the dict.

    StampMismatch for a network with aging whose stored rule stamp is not validation_rule.rule_stamp() of the code (D-07, T-08-18).
    """
    task = task_of(version, group, rung)
    rule = validation_rule.rule_stamp()
    found = {}
    for index, seed in enumerate(task["seeds"]):
        got = ladder_runs.read_of(task, seed)
        if got is None:
            continue
        if task["spec"]["aging"] is not None and str(got.get("rule_stamp")) != rule:
            raise StampMismatch(f"{ladder_runs.key_text(task, [seed])} was read under the rule {got.get('rule_stamp')}, the code holds {rule}: the rule changed "
                                "after the networks with aging were read (D-07); nothing is scored")
        found[index] = got
    return task, found


@functools.lru_cache(maxsize=None)
def _window():
    return fitness_real.window()


def real_values(version):
    """The real network of a version as the scoring reads it: the pooled four-family statistics and the depth of each family's own network."""
    net = load.load_net(version, families=params.FAMILIES)
    sec = load.supplement_sec(net)
    ordered, seconds = ladder_runs.in_arrival_order(net, sec)   # ties of the monthly lists as in a grown network (WR-03)
    got = ladder_runs.measure(ordered, _window(), seconds)
    depth, size = {}, {}
    for family in params.FAMILIES:
        part = load.load_net(version, families=(family,))
        depth[family], size[family] = validation.mean_depth(part), part.n_nodes
    return {"hist": (got["hist_k"], got["hist_n"]), "leaf_share": float(got["leaf_share"]), "top10_share": float(got["top10_share"]),
            "top20_overlap": score_table.value_of(got, "top20_overlap"), "young_share": score_table.value_of(got, "young_share"), "tail_slope": float(got["alpha5"]),
            "depth": depth, "n_nodes": int(got["n_nodes"]), "n_nodes_family": size, "bases": score_table.base_rows(net, _window(), sec, version=version)}


# ---------------------------------------------------------------- how firm the votes are (a reading beside the rule of D-07)
def curve_distances(real_curve, curves, index):
    """The largest gap between the real curve and the pointwise median of curves[i] for i in a row of index, one value per row of index.

    A curve P(K >= x | K >= 1) falls with x, so beyond some x every curve and the real one are small and no largest gap lies there: only the first part is read, and it is
    doubled until the largest gap found in every row exceeds everything that was left out. The result is the one of the whole width.
    """
    width = max(len(real_curve), max(len(c) for c in curves))
    grid = np.zeros((len(curves) + 1, width))
    for i, c in enumerate([*curves, real_curve]):
        grid[i, :len(c)] = c
    bound = np.append(grid.max(axis=0), 0.0)   # no gap at x or beyond it is larger than bound[x]
    part = 64
    while True:
        part = min(part, width)
        out = np.array([np.abs(grid[-1, :part] - np.median(grid[row, :part], axis=0)).max() for row in index])
        if part == width or out.min() >= bound[part]:
            return out
        part *= 2


def closeness_draws(real, nets, families, rng, draws):
    """{counted statistic: closeness to the real network in every draw} of one rung: the pooled networks are drawn again with replacement, the same ones for the four pooled
    statistics, and so are the seeds of the four family networks for the depth."""
    pooled = rng.integers(0, len(nets), size=(draws, len(nets)))
    seeds = rng.integers(0, len(families[params.FAMILIES[0]]), size=(draws, len(families[params.FAMILIES[0]])))
    curve = lambda hist: validation.tail_curve((np.asarray(hist[0], np.int64), np.asarray(hist[1], np.int64)))  # noqa: E731
    out = {"degree_shape": curve_distances(curve(real["hist"]), [curve((a["hist_k"], a["hist_n"])) for a in nets], pooled)}
    depth = np.mean([[score_table.value_of(a, "depth") for a in families[f]] for f in params.FAMILIES], axis=0)
    values = {s: (np.array([score_table.value_of(a, s) for a in nets]), pooled, real[s]) for s in ("leaf_share", "top10_share", "top20_overlap")}
    values["depth"] = (depth, seeds, float(np.mean([real["depth"][f] for f in params.FAMILIES])))
    for s, (simulated, index, truth) in values.items():
        out[s] = np.array([validation_rule.closeness(truth, m) for m in np.nanmedian(simulated[index], axis=1)])
    return out


def vote_stability(real, cells, votes, verdict, draws=DRAWS):
    """How often the votes and the verdict of D-07 stay the same when the networks of M3 and of the joint fit are drawn again with replacement.

    It reads validation_rule.vote and changes nothing: {"draws", "verdicts": {"M3", "joint", "none": share of the draws with this winner},
    "verdict": the share of the one that the table has, "versions": {version: {"rung": the rung with more
    wins (None for a draw), "wins", "above": its wins above MIN_WINS, "keeps": share of the draws in which it has MIN_WINS wins, "shares": {statistic: {vote: share}}}}}. The
    stream is load.rng_for("ladder_table", "vote resampling", version, rung), which no network was grown with.
    """
    out, enough = {"draws": draws, "versions": {}}, {}
    for version in validation_rule.VERSIONS:
        close = {rung: closeness_draws(real[version], cells[(version, GROUP, rung)], {f: cells[(version, f, rung)] for f in params.FAMILIES},
                                       load.rng_for("ladder_table", "vote resampling", version, rung), draws) for rung in validation_rule.RUNGS}
        cast = {s: np.array([validation_rule.vote(a, b) for a, b in zip(close["M3"][s], close["joint"][s])]) for s in validation_rule.COUNTED}
        count = {rung: np.sum([cast[s] == rung for s in validation_rule.COUNTED], axis=0) for rung in validation_rule.RUNGS}
        for rung in validation_rule.RUNGS:
            enough.setdefault(rung, []).append(count[rung] >= validation_rule.MIN_WINS)
        wins = verdict["wins"][version]
        ahead = None if wins["M3"] == wins["joint"] else max(validation_rule.RUNGS, key=wins.get)
        out["versions"][version] = {"rung": ahead, "wins": max(wins["M3"], wins["joint"]), "above": max(wins["M3"], wins["joint"]) - validation_rule.MIN_WINS,
                                    "keeps": float(enough[ahead][-1].mean()) if ahead else 0.0,
                                    "shares": {s: {vote: float((cast[s] == vote).mean()) for vote in VOTES} for s in validation_rule.COUNTED}}
    won = {rung: np.all(got, axis=0) for rung, got in enough.items()}
    out["verdicts"] = {"M3": float(won["M3"].mean()), "joint": float(won["joint"].mean()), "none": float((~(won["M3"] | won["joint"])).mean())}
    out["verdict"] = out["verdicts"][verdict["winner"] or "none"]
    return out


# ---------------------------------------------------------------- numbers and counters
def counters_of(cells):
    """{(version, group, rung): {networks, with_fallback, fallback_slots, capped, short, no_tail_slope}} from the arrays of every cell that was read."""
    out = {}
    for key, nets in cells.items():
        fallback = [int(a["n_fallback_slots"]) for a in nets]
        out[key] = {"networks": len(nets), "with_fallback": sum(f > 0 for f in fallback), "fallback_slots": sum(fallback),
                    "capped": sum(int(a["n_m_capped"]) for a in nets), "short": sum(int(a["n_edges_short"]) for a in nets),
                    "no_tail_slope": sum(not np.isfinite(float(a["alpha5"])) for a in nets)}
    return out


def number_rows(frame, votes, verdict, counters, real, replicate_rule, provisional, versions, stability=None):
    """The numbers-file rows (version, family = group, series = rung, name, value): every cell of the table, the votes, the verdict, the counters, the stamps,
    and how often the votes and the verdict stay when the networks are drawn again (series "resampling")."""
    out = [("", "", "", "provisional", bool(provisional)), ("", "", "", "n_rows", len(frame)), ("", "", "", "pooled_seed_first", ladder.POOLED_SEEDS[0]),
           ("", "", "", "pooled_seed_last", ladder.POOLED_SEEDS[-1]), ("", "", "", "family_seed_first", ladder.FAMILY_SEEDS[0]),
           ("", "", "", "family_seed_last", ladder.FAMILY_SEEDS[-1]), ("", "", "", "rule_stamp_code", validation_rule.rule_stamp()),
           ("", "", "", "rule_stamp_replicates", replicate_rule), ("", "", "", "band_low", validation_rule.BAND[0]), ("", "", "", "band_high", validation_rule.BAND[1]),
           ("", "", "", "min_wins", validation_rule.MIN_WINS), ("", "", "", "tie_digits", validation_rule.TIE_DIGITS)]
    for r in frame.to_dict("records"):
        fails = float("nan") if r["fails"] is None or pd.isna(r["fails"]) else int(r["fails"])
        name = str(r["statistic"]).replace(":", "_")
        n = int(r["n_networks"])
        for field, value in (("real", r["real"]), ("sim_median", r["median"]), ("sim_lo", r["lo"]), ("sim_hi", r["hi"]), ("n_networks", n), ("fails", fails),
                             ("outcome", OUTCOME_CODES[r["direction"]]), ("miss", r["miss"]), ("miss_rel", r["miss_rel"]), ("closeness", r["closeness"]),
                             ("step", r["step"])):
            out.append((r["version"], r["group"], r["rung"], f"{name}_{field}", value))
    scored = frame[frame["rung"].isin(ladder.ALL_RUNGS)]
    for (version, rung), part in scored.groupby(["version", "rung"], sort=False):
        counted = part[part["role"] == "counted"]
        out += [(version, "", rung, "n_counted_scored", int((counted["status"] == "scored").sum())), (version, "", rung, "n_counted_fail", int((counted["fails"] == True).sum()))]  # noqa: E712
    for version, per in votes.items():
        out += [(version, "", "vote", f"{s.replace(':', '_')}", v) for s, v in per.items()]
    if verdict is not None:
        out.append(("", "", "verdict", "winner", verdict["winner"] or "none"))
        out.append(("", "", "verdict", "text", verdict["text"]))
        out += [(v, "", "verdict", f"wins_{r}", n) for v, per in verdict["wins"].items() for r, n in per.items()]
    if stability is not None:
        out += [("", "", "resampling", "draws", stability["draws"]), ("", "", "resampling", "verdict_same", stability["verdict"])]
        out += [("", "", "resampling", f"verdict_{winner}", share) for winner, share in stability["verdicts"].items()]
        for version, one in stability["versions"].items():
            out += [(version, "", "resampling", "closer_rung", one["rung"] or "none"), (version, "", "resampling", "wins", one["wins"]),
                    (version, "", "resampling", "wins_above_needed", one["above"]), (version, "", "resampling", "keeps_enough_wins", one["keeps"])]
            out += [(version, "", "resampling", f"{s}_{vote}", share) for s, shares in one["shares"].items() for vote, share in shares.items()]
    for (version, group, rung), c in counters.items():
        out += [(version, group, rung, f"count_{name}", value) for name, value in c.items()]
    for version, (ln_n, half) in reference_values(real, versions).items():
        out += [(version, "families", "reference", "ln_n", ln_n), (version, "families", "reference", "half_ln_n", half)]
    return out


# ---------------------------------------------------------------- the note
def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or pd.isna(value) else format(float(value), ".3g")


def names(items):
    """'a', 'a and b' or 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def where_text(row):
    """How the real value lies against the rung's simulated values, in words."""
    direction = row["direction"]
    if row["statistic"] == "degree_shape":
        return {"real tail heavier": "the real tail is heavier than the median curve", "real tail lighter": "the real tail is lighter than the median curve",
                "equal": "the real curve equals the median curve"}.get(direction, direction)
    return {"above": "the real value lies above the band", "below": "the real value lies below the band", "inside": "the real value lies inside the band"}.get(direction, direction)


def fail_clause(row):
    """One failed counted statistic with the real value, the median, the band or limit, the direction and the miss."""
    label = LABELS[row["statistic"]]
    if row["statistic"] == "degree_shape":
        return (f"{label} (largest gap of the CCDFs {g3(row['real'])} against a limit of {g3(row['hi'])} and a median of {g3(row['median'])}; "
                f"{where_text(row)}; miss {g3(row['miss'])})")
    return (f"{label} (real {g3(row['real'])}, simulated median {g3(row['median'])}, 95% band {g3(row['lo'])} to {g3(row['hi'])}; "
            f"{where_text(row)}; miss {g3(row['miss'])})")


def finding(frame, versions, rungs, provisional):
    """The first paragraph: for every version and rung the counted statistics that fail, each with its numbers, and the rungs that fail none; one sentence per line.
    provisional is the reason why the run is provisional (provisional_reason), empty for a final one."""
    counted = frame[(frame["role"] == "counted") & frame["rung"].isin(rungs)]
    lines = []
    if provisional:
        lines.append(f"Provisional run: {provisional}. This is not the committed result and no verdict is formed.")
    total = len(counted)
    failed = int((counted["fails"] == True).sum())  # noqa: E712
    open_ = int((counted["status"] != "scored").sum())
    lines.append(f"Of {total} comparisons of a rung with the real network on a counted statistic (version, rung and statistic), {failed} fail"
                 + (f" and {open_} have no score." if open_ else "."))
    for version in versions:
        for rung in rungs:
            part = counted[(counted["version"] == version) & (counted["rung"] == rung)]
            failing = part[part["fails"] == True]  # noqa: E712
            unscored = part[part["status"] != "scored"]
            label = ladder.RUNG_LABELS[rung]
            if len(failing) == len(part) and len(part):
                head = f"On {version}, {label} fails all {NUMBER_WORDS.get(len(part), len(part))} counted statistics: "
            elif len(failing):
                head = f"On {version}, {label} fails {NUMBER_WORDS.get(len(failing), len(failing))} of {NUMBER_WORDS.get(len(part), len(part))} counted statistics: "
            else:
                head = f"On {version}, {label} fails no counted statistic"
            text = head + "; ".join(fail_clause(r) for r in failing.to_dict("records")) if len(failing) else head
            if len(unscored):
                text += ("; " if len(failing) else ", but ") + "has no score on " + names(LABELS[s] for s in unscored["statistic"])
            lines.append(text + ".")
    return "\n".join(lines)


def result_tables(frame, versions, rungs):
    """The markdown tables of every row, one per version."""
    lines = []
    for version in versions:
        lines += [f"**{version}**", "", "| rung | statistic | role | real | simulated median | 95% band | direction | fails | miss | closeness | networks | step |",
                  "|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|"]
        for r in frame[(frame["version"] == version) & frame["rung"].isin(rungs)].to_dict("records"):
            band = "n/a" if pd.isna(r["hi"]) else (f"up to {g3(r['hi'])}" if r["statistic"] == "degree_shape" else f"{g3(r['lo'])} to {g3(r['hi'])}")
            fails = "" if r["fails"] is None or pd.isna(r["fails"]) else ("yes" if r["fails"] else "no")
            lines.append(f"| {SHORT[r['rung']]} | {LABELS[r['statistic']]} | {r['role']} | {g3(r['real'])} | {g3(r['median'])} | {band} | {r['direction'] or r['status']} | "
                         f"{fails} | {g3(r['miss'])} | {g3(r['closeness'])} | {int(r['n_networks'])} | {g3(r['step'])} |")
        lines.append("")
    return lines


def vote_table(frame, votes, versions):
    """The markdown table of the closeness of M3 and the joint fit and the vote, per version and counted statistic."""
    lines = ["| version | statistic | closeness of M3 | closeness of the joint fit | closer |", "|---|---|---:|---:|---|"]
    for version in versions:
        for statistic in validation_rule.COUNTED:
            pair = [frame[(frame["version"] == version) & (frame["rung"] == rung) & (frame["statistic"] == statistic)] for rung in validation_rule.RUNGS]
            values = [g3(p["closeness"].iloc[0]) if len(p) else "n/a" for p in pair]
            vote = votes.get(version, {}).get(statistic, "n/a")
            lines.append(f"| {version} | {LABELS[statistic]} | {values[0]} | {values[1]} | {'the joint fit' if vote == 'joint' else vote} |")
    return lines


def percent(share):
    """A share as a percentage; a share that is not exactly 0 or 1 is never written as 0% or 100%."""
    if share in (0.0, 1.0):
        return f"{share:.0%}"
    return "over 99.9%" if share > 0.999 else "under 0.1%" if share < 0.001 else f"{share:.1%}"


def firmness_lines(stability, verdict, votes):
    """How firm the verdict is: the wins above the needed ones, and how often the votes and the verdict stay when the networks of the two rungs are drawn again."""
    rungs = {"M3": "M3", "joint": "the joint fit"}
    margin = "; ".join(f"on {v} {rungs[one['rung']]} has {one['wins']} wins, " + (f"{one['above']} above" if one["above"] > 0 else "exactly" if one["above"] == 0 else f"{-one['above']} below")
                       + f" the {validation_rule.MIN_WINS} that the rule needs, and has at least {validation_rule.MIN_WINS} in {percent(one['keeps'])} of the draws"
                       if one["rung"] else f"on {v} the two have {one['wins']} wins each" for v, one in stability["versions"].items())
    other = [(share, f"\"{validation_rule.NOT_SEPARATED}\"" if winner == "none" else f"that {rungs[winner]} is closer") for winner, share in stability["verdicts"].items()
             if winner != (verdict["winner"] or "none") and share > 0]
    lines = ["How firm this is. This is a reading beside the rule: it was added after the scores were seen, and it changes no vote and not the verdict. The networks of each of the two rungs "
             f"are drawn again {stability['draws']:,} times with replacement, as many as there are, and the votes are read again from their medians. {margin[0].upper()}{margin[1:]}. In "
             f"{percent(stability['verdict'])} of the draws the verdict stays as it is"
             + "".join(f"; in {percent(share)} it would read {text}" for share, text in other) + ". The draws hold the randomness of the networks only, not the uncertainty of the parameters.", "",
             "| version | statistic | vote | the vote stays | M3 closer | the joint fit closer | tie |", "|---|---|---|---:|---:|---:|---:|"]
    for version, one in stability["versions"].items():
        for s, shares in one["shares"].items():
            vote = votes[version][s]
            lines.append(f"| {version} | {LABELS[s]} | {rungs.get(vote, vote)} | {percent(shares[vote])} | " + " | ".join(percent(shares[v]) for v in VOTES) + " |")
    return lines + [""]


def gamma_lines(frame, versions):
    """D-05: per version the counted statistics that fitness without popularity misses, and the rungs with popularity that do not miss them."""
    popular = [r for r in ("M1", "M1p", "M2", "M3", "joint", "M1p_upper") if r in set(frame["rung"])]
    if "gamma" not in set(frame["rung"]):
        return ["Fitness without popularity was not part of this run."]
    lines = []
    counted = frame[frame["role"] == "counted"]
    for version in versions:
        mine = counted[counted["version"] == version]
        miss = [s for s in validation_rule.COUNTED if len(mine[(mine["rung"] == "gamma") & (mine["statistic"] == s) & (mine["fails"] == True)])]  # noqa: E712
        if not miss:
            lines.append(f"On {version}, fitness without popularity fails none of the five counted statistics, so on this version the counted statistics do not show that popularity is needed.")
            continue
        parts = []
        for s in miss:
            fine = [SHORT[r] for r in popular if len(mine[(mine["rung"] == r) & (mine["statistic"] == s) & (mine["fails"] == False)])]  # noqa: E712
            parts.append(f"{LABELS[s]} (rungs with popularity that do not fail it: {names(fine) if fine else 'none'})")
        lines.append(f"On {version}, fitness without popularity fails {NUMBER_WORDS.get(len(miss), len(miss))} of the five counted statistics: " + "; ".join(parts) + ".")
    lines.append("A statistic that this rung misses and some rung with popularity does not miss is consistent with popularity being needed for it; a statistic that every rung misses "
                 "says nothing about popularity.")
    return lines


def base_table(frame, versions):
    """The markdown table of the real values of the four matched base models, with n/a in every simulated cell."""
    bases = frame[frame["group"].str.startswith("base:")]
    lines = ["| version | base model | models | links | leaf share | top-10 edge share | mean depth | k_max over N | simulated |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for version in versions:
        for label in params.BASE_LABELS:
            mine = bases[(bases["version"] == version) & (bases["group"] == f"base:{label}")].set_index("statistic")["real"]
            if not len(mine):
                continue
            cells = [g3(mine[s]) if s not in ("models", "links") or pd.isna(mine[s]) else f"{int(mine[s]):,}" for s in score_table.BASE_STATISTICS]
            lines.append(f"| {version} | {label} | " + " | ".join(cells) + " | n/a |")
    return lines


def tail_lines(frame, versions, rungs, counters):
    """The tail slope section: the diagnostic rows without a fail, and the networks that have no tail slope."""
    rows = frame[(frame["statistic"] == "tail_slope") & frame["rung"].isin(rungs)]
    lines = ["| version | rung | real | simulated median | 95% band | direction | networks without a tail slope |", "|---|---|---:|---:|---|---|---:|"]
    for r in rows.to_dict("records"):
        lost = counters.get((r["version"], GROUP, r["rung"]), {}).get("no_tail_slope", 0)
        lines.append(f"| {r['version']} | {SHORT[r['rung']]} | {g3(r['real'])} | {g3(r['median'])} | {g3(r['lo'])} to {g3(r['hi'])} | {r['direction'] or r['status']} | {lost} |")
    return lines


def run_findings(counters, simulator="load.simulate"):
    """Fallback slots, capped slots, short edges and networks without a tail slope, stated plainly from the counters of the cells that were read; simulator grew them."""
    total = sum(c["networks"] for c in counters.values())
    with_fb = sum(c["with_fallback"] for c in counters.values())
    slots = sum(c["fallback_slots"] for c in counters.values())
    cells = [(k, c) for k, c in counters.items() if c["fallback_slots"]]
    lost = [(k, c) for k, c in counters.items() if c["no_tail_slope"]]
    capped, short = sum(c["capped"] for c in counters.values()), sum(c["short"] for c in counters.values())
    if capped or short:
        where = "; ".join(f"{v} {g} {SHORT.get(r, r)} ({c['capped']:,} capped, {c['short']:,} short)" for (v, g, r), c in counters.items() if c["capped"] or c["short"])
        ends = (f"Warning: {capped:,} capped slots and {short:,} short edges were counted. A capped slot takes fewer parents than it asked for and a short edge is one that was not drawn, "
                f"so networks of these cells can hold fewer links than the real one: {where}.")
    else:
        ends = "No slot was capped and no edge was short in any network (counted: 0 capped slots, 0 short edges)."
    lines = [f"Fallback slots. In {with_fb:,} of the {total:,} networks that were read, {slots:,} slots could not draw as many distinct parents as they asked for from the models "
             f"with positive weight and took the fallback of {simulator}. {ends}"]
    if cells:
        word = lambda n, one, many: f"{n:,} {one if n == 1 else many}"   # noqa: E731
        lines.append("The fallback is confined to " + "; ".join(f"{v} {g} {SHORT.get(r, r)} ({word(c['with_fallback'], 'network', 'networks')}, {word(c['fallback_slots'], 'slot', 'slots')})"
                                                               for (v, g, r), c in cells) + ". load.simulate documents the fallback as reached when a slot asks for more distinct parents than it has models with "
                     "positive weight; the cause of these cells was not traced.")
    lines.append(f"Networks without a tail slope. {sum(c['no_tail_slope'] for c in counters.values()):,} of the {total:,} networks have no tail slope, because fewer than "
                 f"{score_table.tail_fit.MIN_TAIL} models have {score_table.tail_fit.XMIN} or more children (the fit of tail_fit needs that many)"
                 + ("." if not lost else ": " + "; ".join(f"{v} {g} {SHORT.get(r, r)} {c['no_tail_slope']} of {c['networks']}" for (v, g, r), c in lost) + ". "
                    "The tail slope is a diagnostic and is never scored, so a missing slope changes no fail and no vote; a pooled row with such networks names their number."))
    return lines


def m1p_exponents(versions, betas):
    """The sentences that give the exponents of M1′: the pooled one of every version, and the range over the families with the one furthest from 1."""
    if not betas:
        return ""
    pooled = {v: betas[v][GROUP] for v in versions}
    close = "it is close to 1" if all(abs(b - 1) < CLOSE_TO_ONE for b in pooled.values()) else "it is the measured one"
    ranges = []
    for v in versions:
        own = {f: betas[v][f] for f in params.FAMILIES}
        ranges.append(f"{v} {min(own.values()):.2f} to {max(own.values()):.2f} (furthest from 1: {max(own, key=lambda f: abs(own[f] - 1))})")
    return (f" On the pooled network {close} ({', '.join(f'{v} {b:.2f}' for v, b in pooled.items())}); the family networks, which give the depth, are grown with the exponent of each "
            f"family: {'; '.join(ranges)}.")


def m1p_differences(frame, version):
    """In words, the counted statistics on which M1 and M1′ differ in a fail or in its direction, from their rows; [] when there is none, None without both rungs."""
    counted = frame[(frame["role"] == "counted") & (frame["version"] == version)]
    pair = [{r["statistic"]: r for r in counted[counted["rung"] == rung].to_dict("records") if r["status"] == "scored"} for rung in ("M1", "M1p")]
    if not all(pair):
        return None
    out = []
    for s in [s for s in validation_rule.COUNTED if s in pair[0] and s in pair[1]]:
        one, two = pair[0][s], pair[1][s]
        if one["fails"] and two["fails"]:
            if one["direction"] != two["direction"]:
                where = [r["direction"] if s == "degree_shape" else f"the real value {r['direction']}" for r in (one, two)]
                out.append(f"both fail {LABELS[s]}, M1 with {where[0]}{'' if s == 'degree_shape' else ' the band'} and M1′ with " + (where[1] if s == "degree_shape" else f"it {two['direction']}"))
        elif one["fails"] or two["fails"]:
            loser, other, row = ("M1", "M1′", one) if one["fails"] else ("M1′", "M1", two)
            out.append(f"{loser} fails {LABELS[s]} and {other} does not ({where_text(row)})")
    return out


def m1p_text(frame, versions, betas):
    """The paragraph on M1′ (D-03): its exponents, the two things in which it differs from M1, and the counted statistics on which the rows of the two rungs differ.

    betas is {version: {group: exponent of M1′}}, empty without the parameter files. Everything said about M1′ against M1 is said here and nowhere else. Since the correction
    of 2026-12-27 each of the two has the a that was fitted at its own exponent, so what separates them is the pair (a, beta) and nothing else.
    """
    text = ("M1′ is grown with the measured headline beta of each group as its exponent, M1 with 1." + m1p_exponents(versions, betas)
            + " Each has the offset a that belongs to its exponent: M1′ the a that was fitted together with the measured beta, M1 the a that was fitted on the same links with "
              "beta held at 1. So the two are the best fits of one kernel with a free and with a fixed exponent, and they differ in nothing else.")
    found = {v: m1p_differences(frame, v) for v in versions}
    found = {v: d for v, d in found.items() if d is not None}
    if any(found.values()):
        text += " By the counted statistics the two rungs are not the same network. " + " ".join(f"On {v}, {'; '.join(d)}." for v, d in found.items() if d)
    alike = [v for v, d in found.items() if not d]
    if alike:
        text += f" By fails and directions, no counted statistic tells them apart on {names(alike)}."
    return text


def upper_text(betas):
    """The sentence on the optional rung (D-03): M1′ at the largest exponent that the data allow; betas as in m1p_text."""
    values = f" ({', '.join(f'{v} {g3(b[GROUP])}' for v, b in betas.items())} on the pooled network)" if betas else ""
    return (f"M1′ upper is the same rule at the largest exponent that the data allow: beta is the upper end of the 95% interval of the measured beta of each group{values}, and a is "
            "fitted again at that beta (ladder_params.csv). The run was planned before the first score (D-03); its a was fitted after it, on the links of the headline fit and on no "
            "statistic of this table. It has no part in the comparison of M3 with the joint fit.")


def count_text(counts):
    """A number of networks as the notes write it: 'six', '100', or '5 to 6' when the cells differ (a provisional run); rows without networks are left out."""
    counts = sorted({int(n) for n in counts if not pd.isna(n) and int(n) > 0})
    if not counts:
        return "no"
    return str(NUMBER_WORDS.get(counts[0], counts[0])) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"


def low_a_text(here):
    """The paragraph on the a of M3, which is fitted without fitness and came out too low on planted networks (rq2lib.acceptance.planted_a); "" when the check has not run or did not find that.

    here says what the a of M3 is in the note that prints it and what is not known because of it.
    """
    got = acceptance.planted_a()
    if got is None or not got["hi"] < got["planted"]:
        return ""
    return ("M3's a came out too low on planted networks. It is the a of the age curve with beta fixed at 1, which is fitted without fitness, although M3 grows with fitness. In the check on "
            f"planted networks (forecast_check.md) {got['networks']} networks were grown by M3 on the arrivals of the pooled no_swarm network with a = {g3(got['planted'])}, and that fit on their "
            f"links before {refit.FORECAST_CUTOFF[:10]} gave {g3(got['mean'])} on average ({g3(got['lo'])} to {g3(got['hi'])}). {here}")


def request_size(rungs):
    """The number of networks that ladder_run.py grows for these rungs: the pooled and the family seeds on every version."""
    return len(rungs) * len(load.VERSIONS) * sum(len(ladder.POOLED_SEEDS if group == GROUP else ladder.FAMILY_SEEDS) for group in ladder.GROUPS)


def ccdf_text(shape, versions):
    """Why ladder_ccdf.png has no curve of M1′, from ladder_shape.csv; "" when one of the two rungs is not there. Close means closer to M1 than the curve of any other rung."""
    gaps = {}
    for version in versions:
        curves = shape[shape["version"] == version].pivot(index="x", columns="rung", values="median")
        if not {"M1", "M1p"} <= set(curves.columns):
            return ""
        gaps[version] = curves.drop(columns="M1").sub(curves["M1"], axis=0).abs().max()
    closest = all(gap["M1p"] == gap.min() for gap in gaps.values())
    said = ", ".join(f"{g3(gap['M1p'])} on {version}" for version, gap in gaps.items())
    return ("ladder_ccdf.png shows no curve of M1′, "
            + (f"because it lies close to that of M1: the largest gap between the two median curves is {said}, on every version smaller than the gap between M1 and any other rung"
               if closest else f"to keep the panels readable; the largest gap between its median curve and that of M1 is {said}") + ". Its curve and band are in ladder_shape.csv.")


def parameter_text(count):
    """What the bands leave out (D-10); count is the number of networks of a rung, as count_text() writes it."""
    return (f"The bands leave out parameter uncertainty (D-10): every rung is grown from the point values of its parameters, and the 95% band is the spread of {count} networks of one "
            "parameter set. A real value outside a band says it is outside what these point values give; it does not say what the parameters could give.")


def provisional_reason(versions, rungs, missing):
    """Why this run is provisional, as one clause: the versions and rungs that were not asked for and the cells that lack networks; the flag alone when nothing is missing."""
    parts = []
    for what, lost in (("versions", [v for v in load.VERSIONS if v not in versions]), ("rungs", [SHORT[r] for r in ladder.RUNGS if r not in rungs])):
        if lost:
            parts.append(f"without the {what} {names(lost)}")
    if missing:
        parts.append(f"networks are missing in {len(missing)} cell{'' if len(missing) == 1 else 's'} (version, group and rung)")
    return "; ".join(parts) or "nothing is missing, the flag --provisional was given"


def reference_values(real, versions):
    """{version: (ln n, half ln n)}, each the mean over the four families of the value for the family's number of models; empty for a version without the sizes."""
    out = {}
    for version in versions:
        if version in real and real[version].get("n_nodes_family"):
            sizes = np.array([real[version]["n_nodes_family"][f] for f in params.FAMILIES], np.float64)
            out[version] = (float(np.mean(np.log(sizes))), float(np.mean(np.log(sizes)) / 2))
    return out


def render_note(frame, verdict, votes, versions, rungs, ctx):
    """The text of ladder_table.md (LF line ends, final newline) from the typed table, the verdict and votes, and ctx: provisional (the reason, or ""), counters, corrected (the lines of
    correction.section), betas and upper_betas (m1p_betas), present, steps, reference (reference_values) and stability (vote_stability; None without a
    verdict)."""
    provisional = ctx["provisional"]
    grown = count_text(frame.loc[frame["rung"].isin(rungs), "n_networks"])
    extra = "M1p_upper" in rungs   # its a was fitted after the first score, so nothing that was fixed before is said of it (CR-02)
    measured = ("parameters measured in Phases 5 to 7 (the a of M1, M2" + (" and M1′ upper" if extra else "") + " was fitted again in Phase 8 on the same links, at the beta that is grown)")
    fixed = ("The rule, the steps, the seeds and the parameters of M0, M1′, M3, the joint fit and fitness without popularity were fixed in code and committed before the first network with "
             "aging was read, and nothing of them was changed after the first score (D-07). The a of M1 and M2 and the spread of M2 were corrected after it"
             + (" (see \"Corrected after the first score\")" if ctx["corrected"] else "") + "; neither rung has a part in the verdict."
             + (" The optional rung M1′ upper was added after the first score: the run was planned before it, its a was fitted and its networks were grown after it, and it has no part "
                "in the verdict." if extra else ""))
    lines = [finding(frame, versions, rungs, provisional), "",
             "# The ladder against the real network: where each rule fails (MODEL-03)", "",
             f"Each rung is grown {grown} times per version on the arrival schedule of the real network (the pooled four-family network, "
             f"and each family on its own roots and arrivals for the depth), from {measured}, and set against the real network on the five counted "
             "statistics. Generated by `rq2_growth/ladder_table.py` from the frozen v1 data and the replicate files of `rq2_growth/ladder_run.py`; nothing in it depends "
             "on when it was made.", "",
             "## The rule", "",
             "A rung fails a counted statistic when the real value lies outside the central 95% of its simulated networks, from the 2.5 to the 97.5 percentile; a value on a limit "
             "is inside (D-06). The table also gives the direction and the size of the miss against the median, so that rungs can be compared when all of them fail. "
             f"Degree shape is a distance between CCDFs and has its own reading: {validation_rule.SHAPE_DECISION} "
             "Five statistics count (D-08): degree shape, leaf share, top-10 edge share, the month-to-month top-20 overlap (children received in the month, 34 months) and depth "
             "averaged over the four families, seed by seed. Shown and not counted: the share of new links to young models, because the fitted age curve nearly fixes it, and "
             f"the depth of each family. The tail slope is a diagnostic (D-15), with no fail and no vote. {fixed}", "",
             "Depth is the mean breadth-first distance of a model to the nearest model without a parent, by the same code for the real network of a family and for the network "
             "grown for it; it is not the generation column restricted to the family. Depth is compared with networks grown from the observed roots and arrivals of the family. "
             "ln n and half ln n stand only as reference values beside depth, as the mean over the four families' node counts"
             + (": " + "; ".join(f"{v} {g3(ln)} and {g3(half)}" for v, (ln, half) in ctx["reference"].items()) if ctx["reference"] else "") + "; they enter no score.", ""]
    if verdict is None:
        lines += ["## M3 against the joint fit (D-07)", "", f"No verdict is formed in this run, which is provisional: {provisional}. The verdict is read from a complete run only.", ""]
    else:
        lines += ["## M3 against the joint fit (D-07)", "", f"Verdict: {verdict['text']}", "",
                  "One rung is called closer only if it is closer to the real value, by |real - median| over the real value (the distance itself for degree shape), on at least "
                  f"{validation_rule.MIN_WINS} of the five counted statistics on all three versions; two values equal to {validation_rule.TIE_DIGITS} significant digits are a tie. "
                  "The width of a band never enters.", ""] + vote_table(frame, votes, versions)
        lines += ["", "Wins per version: " + "; ".join(f"{v} M3 {w['M3']}, joint {w['joint']}, tie {w['tie']}" for v, w in verdict["wins"].items()) + ".", ""]
        lines += firmness_lines(ctx["stability"], verdict, votes)
    low = low_a_text("The a of M3 in this table was measured by that fit on the real links and is not corrected. In which direction this moves the votes between M3 and the joint fit is not known.")
    lines += [low, ""] if low else []
    lines += ctx["corrected"]
    lines += ["## The rungs", "", "- " + "\n- ".join(f"{SHORT[r]}: {ladder.RUNG_LABELS[r]}" for r in rungs), "", m1p_text(frame, versions, ctx["betas"]), ""]
    if "M1p_upper" in rungs:
        lines += [upper_text(ctx["upper_betas"]), ""]
    lines += [ctx["ccdf"], ""] if ctx.get("ccdf") else []
    more = "" if tuple(rungs) in (ladder.RUNGS, ladder.default_rungs()) else " --rungs " + " ".join(rungs)   # the request that gives these files again
    lines += ["## Results", "", "Every row of the table, one version at a time. A shown row has no fail: its direction says whether the real value lies outside the band.", ""]
    lines += result_tables(frame, versions, rungs)
    lines += ["## Fitness without popularity (D-05)", ""] + gamma_lines(frame, versions) + [GAMMA_NOTE, ""]
    lines += ["## The tail slope (diagnostic, D-15)", "", score_table.TAIL_NOTE + ". " + score_table.TAIL_BOUND, ""] + tail_lines(frame, versions, rungs, ctx["counters"]) + [""]
    lines += ["## The matched base models", "",
              f"The four matched base models, {', '.join(params.BASE_LABELS[:-1])} and {params.BASE_LABELS[-1]}, have real rows on every version. Their simulated cells read n/a: "
              f"{score_table.BASE_REASON}. Each row is the subtree of the base model and its paired instruct model, read by the code that reads a simulated network.", ""]
    lines += base_table(frame, versions) + [""]
    lines += ["## What the bands leave out (D-10)", "", parameter_text(grown), ""] + score_table.cut_section(ctx["present"])
    lines += ["## Findings of the run", ""] + [f"- {text}" for text in run_findings(ctx["counters"])] + [""]
    lines += ctx["steps"] + score_table.absence_section(frame.to_dict("records")) + score_table.held_out_section()
    lines += ["## Wording", "", "Results are what the networks are consistent with under these comparisons, not statements about why models gain children.", "",
              "## Run", "", f"`python rq2_growth/ladder_run.py{more}` (all {request_size(rungs):,} networks), then `python rq2_growth/ladder_table.py{more}`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def stats_figure(frame, versions, rungs):
    """Rows: the five counted statistics; columns: the versions. Per rung the median and the 95% band of the simulated networks, and the real value as a black line.
    Degree shape is a distance to the rung's own median curve, so there the real network has one value, and one short black mark, per rung."""
    load.use_style()
    import matplotlib.pyplot as plt

    counted = validation_rule.COUNTED
    fig, axes = plt.subplots(len(counted), len(versions), sharex=True, figsize=(4.0 * len(versions) + 1.2, 2.3 * len(counted) + 1.2), squeeze=False)
    for i, statistic in enumerate(counted):
        for j, version in enumerate(versions):
            ax = axes[i][j]
            mine = frame[(frame["version"] == version) & (frame["statistic"] == statistic) & frame["rung"].isin(rungs)].set_index("rung")
            for x, rung in enumerate(rungs):
                if rung not in mine.index or mine.loc[rung, "status"] != "scored":
                    continue
                row = mine.loc[rung]
                low = row["median"] if statistic == "degree_shape" else row["lo"]
                ax.vlines(x, low, row["hi"], color=RUNG_COLORS[rung], linewidth=3.0, zorder=2)
                ax.plot([x], [row["median"]], marker="o", markersize=5, color=RUNG_COLORS[rung], zorder=3)
            real = mine["real"].dropna()
            if statistic == "degree_shape" and len(real):
                at = np.array([rungs.index(r) for r in real.index], float)
                ax.hlines(real.to_numpy(float), at - 0.35, at + 0.35, color="black", linewidth=1.4, zorder=4, label="real network")
            elif len(real):
                ax.axhline(float(real.iloc[0]), color="black", linewidth=1.4, zorder=1, label="real network")
            ax.set_xticks(range(len(rungs)))
            ax.set_xticklabels([SHORT[r] for r in rungs], rotation=45, ha="right", fontsize=8)
            if i == 0:
                ax.set_title(version)
            if j == 0:
                ax.set_ylabel(("distance of the CCDFs" if statistic == "degree_shape" else LABELS[statistic]).replace(" (mean over the four families)", "\n(four families)"), fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def ccdf_figure(shape, versions, rungs):
    """One panel per version: the CCDF among models with a child of the real network (black) and the band of each rung."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(4.4 * len(versions) + 0.8, 4.4), squeeze=False)
    for j, version in enumerate(versions):
        ax = axes[0][j]
        for rung in [r for r in CCDF_RUNGS if r in rungs]:
            part = shape[(shape["version"] == version) & (shape["rung"] == rung)]
            if not len(part):
                continue
            ax.fill_between(part["x"], part["lo"].clip(lower=1e-12), part["hi"].clip(lower=1e-12), color=RUNG_COLORS[rung], alpha=0.25, linewidth=0)
            ax.plot(part["x"], part["median"].clip(lower=1e-12), color=RUNG_COLORS[rung], linewidth=1.2, label=SHORT[rung])
        real = shape[shape["version"] == version].drop_duplicates("x").sort_values("x")
        if len(real):
            ax.plot(real["x"], real["real"].clip(lower=1e-12), color="black", linewidth=1.8, label="real network", zorder=5)
            floor = float(real["real"][real["real"] > 0].min())
            ax.set_ylim(bottom=floor / 3, top=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(version)
        ax.set_xlabel("children x")
        if j == 0:
            ax.set_ylabel("share of models with a child that have at least x")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# ---------------------------------------------------------------- the stage
def m1p_betas(versions, rung="M1p"):
    """{version: {group: beta of M1′, or of M1′ at the upper limit}}, empty when the parameter files are not there (a fixture)."""
    try:
        return {v: {g: ladder.settings(v, g, rung)["beta"] for g in ladder.GROUPS} for v in versions}
    except (FileNotFoundError, ValueError):
        return {}


def present_items(rungs):
    """What the note says of the cut list of D-02: the optional rung is scored here, or was left out of the request although its parameters are there; the numbers file of the
    check exists."""
    return ({"upper_limit"} if "M1p_upper" in rungs else {"upper_limit_left_out"} if "M1p_upper" in ladder.default_rungs() else set()) | ({"beta_limits"} if (load.results_dir(RQ) / "numbers_ladder_limits.csv").is_file() else set())


def read_all(versions, rungs):
    """({(version, group, rung): [arrays in seed order]}, missing cells) for every cell; nothing is written.

    The four families of a cell are cut to the seed indices that all four have, so that the depth is formed seed by seed (only a provisional run has fewer).
    """
    cells, missing = {}, []
    for version in versions:
        for rung in rungs:
            found = {}
            for group in ladder.GROUPS:
                task, got = read_cell(version, group, rung)
                found[group] = got
                lost = len(task["seeds"]) - len(got)
                if lost:
                    missing.append((version, group, rung, lost, len(task["seeds"])))
            common = set.intersection(*(set(found[f]) for f in params.FAMILIES))
            cells[(version, GROUP, rung)] = [found[GROUP][i] for i in sorted(found[GROUP])]
            for family in params.FAMILIES:
                cells[(version, family, rung)] = [found[family][i] for i in sorted(common)]
    return cells, missing


def main(argv=None):
    args = build_parser().parse_args(argv)
    versions = [v for v in load.VERSIONS if v in args.versions]
    rungs = [r for r in ladder.ALL_RUNGS if r in (ladder.default_rungs() if args.rungs is None else args.rungs)]
    partial = set(versions) != set(load.VERSIONS) or not set(ladder.RUNGS) <= set(rungs)
    provisional = bool(args.provisional)
    if partial and not provisional:
        print("error: a --versions or --rungs subset would write a final-looking table; pass --provisional", file=sys.stderr)
        return 2

    dropped = ladder_runs.dropped_rungs("ladder_table", rungs)
    if dropped:
        print(f"error: {ladder_runs.dropped_text('ladder_table', dropped)}", file=sys.stderr)
        return 2

    # (a) the inputs, all read before anything is written
    try:
        cells, missing = read_all(versions, rungs)
        empty = [m for m in missing if m[3] == m[4]]
        if missing and (empty or not provisional):
            version, group, rung, lost, total = (empty or missing)[0]
            print(f"error: {len(missing)} cells have missing or stale replicate files (for example {version} {group} {rung}: {lost} of {total}); "
                  "run rq2_growth/ladder_run.py, then this stage again", file=sys.stderr)
            return 1
        real = {v: real_values(v) for v in versions}
        steps = chosen_steps(rungs)
        betas, present, steps_text = m1p_betas(versions), present_items(rungs), score_table.step_section()
        upper_betas = m1p_betas(versions, "M1p_upper") if "M1p_upper" in rungs else {}
    except StampMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (b) the rows, the verdict of D-07 from the rule only, the numbers
    rows = score_table.score_rows(real, cells, steps, rungs=rungs, versions=versions, provisional=provisional)
    rows += [dict(r, provisional=provisional) for v in versions for r in real[v].get("bases", [])]
    frame = score_table.table_frame(rows)
    full = not partial
    votes = score_table.votes_of(rows) if full else {}
    verdict = validation_rule.verdict(votes) if full and not provisional else None
    stability = vote_stability(real, cells, votes, verdict) if verdict is not None else None
    counters = counters_of(cells)
    replicate_rule = " ".join(sorted({str(a["rule_stamp"]) for (_, _, rung), nets in cells.items() if rung in ladder.AGED_RUNGS for a in nets})) or "none"   # what the files carry
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, votes, verdict, counters, real, replicate_rule, provisional, versions, stability)])
    shape = pd.DataFrame(score_table.shape_rows(real, cells, rungs=rungs, versions=versions), columns=["version", "rung", "x", "real", "median", "lo", "hi"])
    for column in ("real", "median", "lo", "hi"):
        shape[column] = shape[column].astype(float).map(lambda v: float(format(v, ".8g")))
    corrected = correction.section("ladder_table", frame, SHORT, lambda statistic, group: LABELS[statistic])
    if not acceptance.path_of_file().is_file():
        print(f"note: {acceptance.NAME}.csv is not there, so the note says nothing on the a of M3; run {acceptance.STAGE} and this stage again", flush=True)
    ctx = {"corrected": corrected, "ccdf": ccdf_text(shape, versions), "provisional": provisional_reason(versions, rungs, missing) if provisional else "", "reference": reference_values(real, versions), "counters": counters, "betas": betas, "upper_betas": upper_betas, "present": present, "steps": steps_text, "stability": stability}
    text = render_note(frame, verdict, votes, versions, rungs, ctx)

    # (c) everything is there: write
    print(f"wrote {load.save_table(frame, 'ladder_table', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(shape, 'ladder_shape', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_table', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'ladder_table.md')}")
    print(f"wrote {load.save_fig(stats_figure(frame, versions, rungs), 'ladder_stats', RQ)}")
    print(f"wrote {load.save_fig(ccdf_figure(shape, versions, rungs), 'ladder_ccdf', RQ)}")
    counted = frame[frame["role"] == "counted"]
    fails = int((counted["fails"] == True).sum())  # noqa: E712
    print(f"result: {fails} fail, {len(counted) - fails} inside or without a score, of {len(counted)} counted rows"
          f"{'; ' + verdict['text'] if verdict else ''}{' (provisional)' if provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
