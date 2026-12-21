"""RQ2 growth-model ladder, step 2: score the seven rungs against the real network, one table, one note, two figures (MODEL-03; D-01 to D-10, D-15).

Run:   python rq2_growth/ladder_table.py [--versions full no_swarm quant_collapsed] [--rungs M0 M1 M1p M2 M3 joint gamma] [--provisional]
       A --versions or --rungs subset needs --provisional: the run then marks every row provisional and forms no verdict; without it the run exits 2 and
       writes nothing. There is no argument that sets a parameter, a step or a rule: a rung that fails a statistic is a result, and nothing is changed
       because of it (D-07).
Input: the replicate files of rq2_growth/ladder_run.py (data/.cache/ladder, through rq2lib.ladder_runs, read at ladder_runs.chosen_step of each rung; a file of
       another stamp is not read, and a network with aging stored under another rule than the code's validation_rule.rule_stamp() stops the stage); the frozen
       network through load.py for the real values (the pooled four-family network of each version and the network of each family); results/rq2/
       numbers_ladder_step.csv for the step. HFG_DATA replaces data/, HFG_RESULTS replaces results/.
Steps: per version the real network is measured by the code that measured the simulated ones (rq2lib.ladder_runs.measure on the pooled network, over the window of
       fitness_real.window() and the date supplement; validation.mean_depth on the network of each family); per version and rung the five counted statistics
       (degree shape, leaf share, top-10 edge share, month-to-month top-20 overlap, depth as the mean over the four families seed by seed), the shown ones (young
       share, depth of each family) and the diagnostic tail slope are scored by rq2lib.score_table through rq2lib.validation_rule (D-06, D-08, D-09, D-15); the
       votes and the verdict of D-07 come from validation_rule.verdict on the three versions, and from nothing else.
Output: results/rq2/ladder_table.csv (one row per version, rung and statistic, and one row per matched base model and statistic with real values only: version,
       group, rung, statistic, role, status, step, n_networks, real, median, lo, hi, fails, direction, miss, miss_rel, closeness, note, provisional),
       ladder_shape.csv (the CCDF of the real network and the band of every rung), numbers_ladder_table.csv (every number of the note, the votes, the verdict, the rule
       stamp in the code and in the replicates), ladder_table.md (the note), ladder_stats.png and ladder_ccdf.png. load.save_table with 8 significant digits; no file holds
       a date or time of the run, and replicates are read by key in seed order, so a rerun gives the same bytes.
Exit codes: 0 done (a rung that fails exits 0); 1 an input is missing, stale or written under another rule (the message names the stage to run); 2 a subset without
       --provisional or a bad argument.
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
from rq2lib import fitness_real, ladder, ladder_runs, note, params, score_table, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_table"
RQ = "rq2"
GROUP = "pooled"
OUTCOME_CODES = {"inside": 0, "above": 1, "below": -1, "none": 2, "": 3, "equal": 0, "real tail heavier": 1, "real tail lighter": -1}
LABELS = {"degree_shape": "degree shape", "leaf_share": "leaf share", "top10_share": "top-10 edge share", "top20_overlap": "month-to-month top-20 overlap",
          "depth": "depth (mean over the four families)", "young_share": "young share", "tail_slope": "tail slope",
          **{f"depth:{f}": f"depth of {f}" for f in params.FAMILIES}}
SHORT = {"M0": "M0", "M1": "M1", "M1p": "M1′", "M2": "M2", "M3": "M3", "joint": "joint", "gamma": "gamma"}
RUNG_COLORS = {"M0": "#E69F00", "M1": "#56B4E9", "M1p": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "joint": "#CC79A7", "gamma": "#7F7F7F"}  # Okabe-Ito; black is the real network
CCDF_RUNGS = ("M0", "M1", "M2", "M3", "joint", "gamma")   # M1′ lies on M1 and is left out of the curves
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


class StampMismatch(RuntimeError):
    """A replicate with aging was stored under another rule than the one the code holds (validation_rule.rule_stamp)."""


# ---------------------------------------------------------------- inputs
def build_parser():
    """The argument parser: what to score and whether a subset may be written, and nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--rungs", nargs="+", choices=list(ladder.RUNGS), default=list(ladder.RUNGS), help="rungs of the ladder (default: all seven)")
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
        got = ladder_runs.read(ladder_runs.path_for(task, seed), ladder_runs.stamp_for(task, seed))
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
    got = ladder_runs.measure(net, _window(), sec)
    depth, size = {}, {}
    for family in params.FAMILIES:
        part = load.load_net(version, families=(family,))
        depth[family], size[family] = validation.mean_depth(part), part.n_nodes
    return {"hist": (got["hist_k"], got["hist_n"]), "leaf_share": float(got["leaf_share"]), "top10_share": float(got["top10_share"]),
            "top20_overlap": score_table.value_of(got, "top20_overlap"), "young_share": score_table.value_of(got, "young_share"), "tail_slope": float(got["alpha5"]),
            "depth": depth, "n_nodes": int(got["n_nodes"]), "n_nodes_family": size, "bases": score_table.base_rows(net, _window(), sec, version=version)}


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


def number_rows(frame, votes, verdict, counters, real, replicate_rule, provisional, versions):
    """The numbers-file rows (version, family = group, series = rung, name, value): every cell of the table, the votes, the verdict, the counters, the stamps."""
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
    scored = frame[frame["rung"].isin(ladder.RUNGS)]
    for (version, rung), part in scored.groupby(["version", "rung"], sort=False):
        counted = part[part["role"] == "counted"]
        out += [(version, "", rung, "n_counted_scored", int((counted["status"] == "scored").sum())), (version, "", rung, "n_counted_fail", int((counted["fails"] == True).sum()))]  # noqa: E712
    for version, per in votes.items():
        out += [(version, "", "vote", f"{s.replace(':', '_')}", v) for s, v in per.items()]
    if verdict is not None:
        out.append(("", "", "verdict", "winner", verdict["winner"] or "none"))
        out.append(("", "", "verdict", "text", verdict["text"]))
        out += [(v, "", "verdict", f"wins_{r}", n) for v, per in verdict["wins"].items() for r, n in per.items()]
    for (version, group, rung), c in counters.items():
        out += [(version, group, rung, f"count_{name}", value) for name, value in c.items()]
    for version in versions:
        if version in real and real[version].get("n_nodes_family"):
            sizes = np.array([real[version]["n_nodes_family"][f] for f in params.FAMILIES], np.float64)
            out += [(version, "families", "reference", "ln_n", float(np.mean(np.log(sizes)))), (version, "families", "reference", "half_ln_n", float(np.mean(np.log(sizes)) / 2))]
    return out


# ---------------------------------------------------------------- the note and the figures (task 2)
def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or pd.isna(value) else format(float(value), ".3g")


def render_note(frame, verdict, votes, versions, rungs, ctx):
    """Placeholder until the note of task 2: the heading only."""
    return "# The ladder against the real network\n"


def stats_figure(frame, versions, rungs):
    """Placeholder until the figures of task 2: an empty figure."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    return fig


def ccdf_figure(shape, versions, rungs):
    return stats_figure(shape, versions, rungs)


# ---------------------------------------------------------------- the stage
def m1p_betas(versions):
    """{version: measured beta of M1′ on the pooled network}, empty when the parameter files are not there (a fixture)."""
    try:
        return {v: ladder.settings(v, GROUP, "M1p")["beta"] for v in versions}
    except (FileNotFoundError, ValueError):
        return {}


def present_items():
    """The items of the cut list of D-02 that were run: their numbers files are in the results folder."""
    folder = load.results_dir(RQ)
    return {name for name, file in (("upper_limit", "numbers_ladder_fixed_beta.csv"), ("beta_limits", "numbers_ladder_limits.csv")) if (folder / file).is_file()}


def read_all(versions, rungs, provisional):
    """({(version, group, rung): [arrays in seed order]}, replicate rule stamp, missing cells) for every cell; nothing is written.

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
    rungs = [r for r in ladder.RUNGS if r in args.rungs]
    partial = set(versions) != set(load.VERSIONS) or set(rungs) != set(ladder.RUNGS)
    provisional = bool(args.provisional)
    if partial and not provisional:
        print("error: a --versions or --rungs subset would write a final-looking table; pass --provisional", file=sys.stderr)
        return 2

    # (a) the inputs, all read before anything is written
    try:
        cells, missing = read_all(versions, rungs, provisional)
        empty = [m for m in missing if m[3] == m[4]]
        if missing and (empty or not provisional):
            version, group, rung, lost, total = (empty or missing)[0]
            print(f"error: {len(missing)} cells have missing or stale replicate files (for example {version} {group} {rung}: {lost} of {total}); "
                  "run rq2_growth/ladder_run.py, then this stage again", file=sys.stderr)
            return 1
        real = {v: real_values(v) for v in versions}
        steps = chosen_steps(rungs)
        betas, present, steps_text = m1p_betas(versions), present_items(), score_table.step_section()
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
    counters = counters_of(cells)
    replicate_rule = validation_rule.rule_stamp()
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, votes, verdict, counters, real, replicate_rule, provisional, versions)])
    shape = pd.DataFrame(score_table.shape_rows(real, cells, rungs=rungs, versions=versions), columns=["version", "rung", "x", "real", "median", "lo", "hi"])
    for column in ("real", "median", "lo", "hi"):
        shape[column] = shape[column].astype(float).map(lambda v: float(format(v, ".8g")))
    ctx = {"provisional": provisional, "n_networks": len(ladder.POOLED_SEEDS), "counters": counters, "betas": betas, "present": present, "steps": steps_text}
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
