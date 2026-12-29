"""RQ2 release-pulse event study: what the attachments of the family around a new generation look like next to what popularity and the
measured aging curve predict (AGE-04; D-10, D-11). Descriptive: it has no rule, no threshold and no label.

Run:   python rq2_growth/releases.py [--set detail|small] [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 3]
                                      [--official CSV] [--provisional]
       A --versions subset or fewer than 1,000 replicates need --provisional: the run then says so in its numbers and note and exits 2
       without it, writing nothing. --set detail is the two pairs of the figure (Llama 3 to 3.1, Qwen 2 to 2.5) plus the four matched
       bases; --set small (plan 07-11, D-10 cut list) is the nine other pairs of the rule, read by the same code, rule, windows and
       prediction, with a base row in every pair whose older or newer generation holds a matched base model (rq2lib.release.generation_of
       on the ids of rq2lib.groups.BASE_PAIRS): Gemma 1 to 2 and 2 to 3, Mistral 7B v0.1 to v0.2 and v0.2 to v0.3, Qwen 2.5 to 3.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec); the frozen official
       list rq2_growth/external/official_list.csv (md5-checked by rq2lib.official, and against the data's own md5 and official counts);
       results/rq2/aging_params_{version}.csv of plan 07-01 (the joint row: kernel point and 12-step curve, read through
       rq2lib.aging_params); results/rq2/aging_recovery.csv when it exists, with stage_passes of numbers_aging_recovery.csv, for the one
       sentence of the note on how well the step curve was recovered (without the table the note says it did not read it; a provisional
       table or numbers file, or a numbers file without stage_passes, stops the run with exit 1). The release rule and the eleven pairs are fixed in
       rq2lib.release before any share is computed.
Steps: per version the pooled four-family net with the window of the headline stage, the age pieces at the 11 edges of the aging file
       and the counted hits; for every generation of the rule its models, children and event month (first dated child from another
       account than the publisher's); for each pair of --set the observed share of the family's hits on the older and on the newer
       generation per month, the share the held-fixed curve predicts, their gap, and the effect (the gap minus its mean over the six
       months before the event) for the months -6 to +6; and the four matched bases (a base and its paired instruct model) around the
       release of their own generation. Intervals: 1,000 two-way Poisson weight draws of rq2lib.bootstrap with the curve and kernel
       held fixed at the committed point. Beside them an uploader-only check (a check added after the results were seen, so it never
       replaces the headline): the same replicates with every model's weight at 1 and a Poisson(1) weight per uploader only
       (rq2lib.bootstrap.draw_weights, mode "uploader"), so a side of a few models is no longer 0 by construction; a side whose hits in the
       months 0 to +6 come from at most three uploaders is marked in the notes.
Output (results/rq2/, HFG_RESULTS replaces results/): release_generations.csv (one row per generation and version), release_shares.csv
       (one row per version, pair, side and month; the uploader-only limits are the last two columns, lo_uploader and hi_uploader),
       numbers_releases.csv (per side also effect_mean_after_lo_uploader, effect_mean_after_hi_uploader and n_uploaders_after, the distinct
       uploaders of the side's hits in the months 0 to +6), releases.png and releases.md (the generated note). Written only
       through load.save_table, load.save_fig and note.write_note with 8 significant digits; no file holds a date or time of the run and
       results are collected by key, so a rerun gives the same bytes whatever --max-workers is. Nothing is written until every task is done.
       --set small writes release_small_shares.csv, numbers_release_small.csv, release_small.png and release_small.md instead (in the
       numbers file also n_models_weighted per side and the cut of the aging curve) and none of the five files above.
Coverage: three versions x two pairs x (old, new) plus four matched bases, months -6 to +6 around the event of the newer generation;
       --set small: three versions x nine pairs x (old, new) plus the base rows of the five pairs that hold a matched base model.
Runtime and memory: one task per version in its own process (max_tasks_per_child=1), about 1.5 GB each; a replicate costs a few tenths
       of a second per family.
Exit codes: 0 done; 1 an input or a task failed, or the rows are incomplete (nothing is written): a pair side or matched base missing on a
       version, a side without its 13 months, or the release rule on the no_swarm generation table not giving rq2lib.release.RELEASE_PAIRS
       (--provisional turns these findings into warnings and the run goes on); 2 a partial run without --provisional or a bad argument.
"""
import argparse
import gc
import math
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
from rq2lib import (agefit, aging_caveats, aging_params, bootstrap, events, exposure, groups, note, official, params,  # noqa: E402
                    release, stagekit)
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "releases"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the aging stage
KERNEL_FIT = "joint"
SMALL_PAIRS = tuple(pair for pair in release.RELEASE_PAIRS if pair not in release.DETAIL_PAIRS)   # the nine pairs of plan 07-11 (D-13 cut list)
SETS = {"detail": release.DETAIL_PAIRS, "small": SMALL_PAIRS}
OUTPUTS = ("release_generations.csv", "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")
SMALL_OUTPUTS = ("release_small_shares.csv", "numbers_release_small.csv", "release_small.png", "release_small.md")
SMALL_STAT_NAMES = ("n_models_weighted",)  # also written for --set small: the models of a side that carry a parent weight (not left out)
ZERO_SHARE = 0.025   # a limit cuts off this share of the draws on each side; a point mass of at least this size at 0 puts 0 inside the limits
SHARE_COLUMNS = ("version", "pair", "side", "month", "rel_month", "observed", "predicted", "gap", "effect", "lo", "hi", "n_hits",
                 "n_hits_family", "coverage", "aging_point_id", "lo_uploader", "hi_uploader")   # the last two: the check added after the results
SHARE_FLOATS = ("observed", "predicted", "gap", "effect", "lo", "hi", "n_hits", "n_hits_family", "coverage", "lo_uploader", "hi_uploader")
GENERATION_COLUMNS = ("version", "family", "generation", "n_models", "children", "event_month", "qualifies")
STAT_NAMES = ("event_month", "effect_mean_after", "effect_mean_after_lo", "effect_mean_after_hi", "effect_at_event", "gap_mean_before",
              "gap_mean_after", "observed_mean_before", "observed_mean_after", "predicted_mean_before", "predicted_mean_after",
              "n_months_before", "n_months_after", "n_hits_after", "coverage_mean", "n_models_left_out", "children_left_out",
              "effect_mean_after_lo_uploader", "effect_mean_after_hi_uploader", "n_uploaders_after")   # the last three: the check added after the results
UPLOADER_HEADING = "## Uploader-only check (added after the results were seen)"
SIDE_COLORS = {"old": "#0072B2", "new": "#D55E00"}   # Okabe-Ito, colour-blind safe
NAN = float("nan")


# ---------------------------------------------------------------- one task
def finite_mean(values):
    """Mean of the finite values, NaN when there is none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else NAN


def base_release_of(pairs):
    """((label, pair), ...) of the matched bases that a set of pairs holds: a base model is in a pair when the generation of its id or of
    its paired instruct model (release.generation_of on the repo name) is the older or the newer generation of the pair, in pair order."""
    held = {label: {release.generation_of(i.split("/", 1)[-1]) for i in (base, instruct)} for label, base, instruct in groups.BASE_PAIRS}
    return tuple((label, pair) for pair in pairs for label in held if held[label] & {pair[1], pair[2]})


def zero_by_construction(n_models):
    """True when a side of n_models weighted models has every weight 0 in at least ZERO_SHARE of the Poisson(1) draws (exp(-n) >= 2.5 percent):
    0 is then inside its replicate limits whatever the data show."""
    return bool(math.exp(-int(n_models)) >= ZERO_SHARE)


def left_out(net, delayed, mask):
    """[(id, children)] of the models in mask that are delayed parents, most children first (ties by id); they are in no share."""
    degree = np.bincount(net.parent, minlength=net.n_nodes)
    nodes = np.flatnonzero(np.asarray(mask, bool) & np.asarray(delayed, bool))
    return sorted(((str(net.ids[n]), int(degree[n])) for n in nodes), key=lambda row: (-row[1], row[0]))


def side_stats(version, side, result, event_month, point_id, n_weighted=0):
    """The numbers of one side: dict of STAT_NAMES plus version, family, pair (text), side and left_out."""
    rel = result["rel_month"]
    before, after = rel < 0, rel >= 0
    return {"version": version, "family": side["pair"][0], "pair": release.pair_name(side["pair"]), "side": side["side"],
            "event_month": event_month, "effect_mean_after": result["after_mean"], "effect_mean_after_lo": result["after_lo"],
            "effect_mean_after_hi": result["after_hi"], "effect_at_event": float(result["effect"][rel == 0][0]),
            "gap_mean_before": finite_mean(result["gap"][before]), "gap_mean_after": finite_mean(result["gap"][after]),
            "observed_mean_before": finite_mean(result["observed"][before]), "observed_mean_after": finite_mean(result["observed"][after]),
            "predicted_mean_before": finite_mean(result["predicted"][before]), "predicted_mean_after": finite_mean(result["predicted"][after]),
            "n_months_before": int(np.isfinite(result["gap"][before]).sum()), "n_months_after": int(np.isfinite(result["gap"][after]).sum()),
            "n_hits_after": float(np.nansum(result["n_hits"][after])), "coverage_mean": finite_mean(result["coverage"]),
            "n_models_left_out": len(side["left_out"]), "children_left_out": sum(c for _, c in side["left_out"]),
            "effect_mean_after_lo_uploader": result["after_lo_uploader"], "effect_mean_after_hi_uploader": result["after_hi_uploader"],
            "n_uploaders_after": result["n_uploaders_after"], "left_out": side["left_out"], "aging_point_id": point_id, "n_models_weighted": int(n_weighted)}


def uploader_draws(ctx, reps):
    """The replicate weights of the uploader-only check: every model weighs 1 and each uploader has the Poisson(1) weight of the two-way draw
    of the same replicate (rq2lib.bootstrap.draw_weights, mode "uploader")."""
    return (bootstrap.draw_weights(ctx, r, mode="uploader") for r in range(reps))


def uploaders_after(study, side):
    """The number of distinct uploaders of the hits on a side in the months 0 to +WINDOW_MONTHS after its event (the months of the mean effect)."""
    hits = np.flatnonzero(np.asarray(side["mask"], bool)[study["hit_parent"]])
    month = study["hit_month"][hits] - int(side["event_index"])
    inside = (month >= 0) & (month <= release.WINDOW_MONTHS)
    return int(len(np.unique(study["hit_uploader"][hits[inside]])))


def run_both(study, sides, ctx, reps):
    """release.run_sides with the two-way draws (the headline) and, beside it, with the uploader-only draws: the result dicts of the two-way
    run with lo_uploader, hi_uploader (13 months), after_lo_uploader, after_hi_uploader and n_uploaders_after added; nothing of the two-way run
    changes."""
    two_way = release.run_sides(study, sides, (bootstrap.draw_weights(ctx, r) for r in range(reps)))
    uploader = release.run_sides(study, sides, uploader_draws(ctx, reps))
    for side, result, extra in zip(sides, two_way, uploader):
        result.update({"lo_uploader": extra["lo"], "hi_uploader": extra["hi"], "after_lo_uploader": extra["after_lo"],
                       "after_hi_uploader": extra["after_hi"], "n_uploaders_after": uploaders_after(study, side)})
    return two_way


def version_task(spec):
    """One version: the generation rows, the share rows (13 months per side) and the statistics of every side."""
    version, start, end, reps = spec["version"], spec["start"], spec["end"], spec["reps"]
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {stagekit.iso(start)}")
    ids = release.generation_ids(spec["official"])
    gen_rows = release.generation_rows(net, ids, version)
    event_of = {row["generation"]: release.month_index(row["event_month"]) for row in gen_rows if row["event_month"]}
    frame = aging_params.read_aging_params(version)
    fit = aging_params.fit_rows(frame, KERNEL_FIT)
    point = {**aging_params.kernel_point(fit), "spec": aging_params.aging_spec(fit)}
    point_id = aging_params.point_id(fit)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ctx, ages = agefit.age_context(net, rep, bounds, months, version, NET_KEY)
    first = int(ages["calendar_months"][0])
    sides = release.sides_for(net, ids, event_of, spec["pairs"], base_release=spec["base_release"])
    share_rows, stats = [], []
    for family in params.FAMILIES:
        mine = [s for s in sides if s["pair"][0] == family]
        run = []
        for side in mine:
            if side["event"] is None:
                print(f"note: {version} {release.pair_name(side['pair'])} {side['side']}: the newer generation has no event, no rows", flush=True)
            else:
                run.append({**side, "event_index": int(side["event"]) - first, "left_out": left_out(net, rep["delayed"], side["mask"])})
        if not run:
            continue
        study = release.study_data(ages, ctx, rep, point, groups.family_mask(net, family))
        results = run_both(study, run, ctx, reps)
        weighted = np.unique(study["node"])   # the models of the family that carry a parent weight (dated, with exposure)
        for side, result in zip(run, results):
            pair = release.pair_name(side["pair"])
            for i in range(release.N_REL):
                share_rows.append({"version": version, "pair": pair, "side": side["side"], "month": release.month_text(int(result["month"][i])),
                                   "rel_month": int(result["rel_month"][i]), "observed": result["observed"][i], "predicted": result["predicted"][i],
                                   "gap": result["gap"][i], "effect": result["effect"][i], "lo": result["lo"][i], "hi": result["hi"][i],
                                   "n_hits": result["n_hits"][i], "n_hits_family": result["n_hits_family"][i],
                                   "coverage": result["coverage"][i], "aging_point_id": point_id,
                                   "lo_uploader": result["lo_uploader"][i], "hi_uploader": result["hi_uploader"][i]})
            stats.append(side_stats(version, side, result, release.month_text(side["event"]), point_id,
                                    int(np.isin(np.flatnonzero(side["mask"]), weighted).sum())))
            print(f"note: {version} {pair} {side['side']}: mean effect months 0 to 6 = {result['after_mean']:.4g} "
                  f"[{result['after_lo']:.4g}, {result['after_hi']:.4g}]", flush=True)
        del study
        gc.collect()
    aging = {"aging_point_id": point_id, "aging_provisional": bool(fit["provisional"].iloc[0]), "aging_n_boot": int(fit["n_boot"].iloc[0])}
    if spec["small"]:   # the cut of the curve: it is fitted only on parent-moments with at most k_trunc children
        aging.update({"aging_k_trunc": int(fit["k_trunc"].iloc[0]), "aging_hit_share": float(fit["hit_share"].iloc[0])})
    return {"gen_rows": gen_rows, "share_rows": share_rows, "stats": stats, "aging": aging}


def run_task(spec):
    """Entry point of one worker process: the rows of the task plus its seconds and peak memory."""
    t0 = time.time()
    out = version_task(spec)
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- tables
def shares_frame(rows):
    """release_shares.csv as a frame in SHARE_COLUMNS order: text as str, rel_month as int, the rest as float."""
    frame = pd.DataFrame(rows, columns=list(SHARE_COLUMNS))
    for column in SHARE_FLOATS:
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    frame["rel_month"] = frame["rel_month"].astype(int)
    return frame


def generations_frame(rows):
    """release_generations.csv: version, family, generation, n_models, children, event_month (text, empty for none), qualifies."""
    frame = pd.DataFrame(rows, columns=list(GENERATION_COLUMNS))
    frame["qualifies"] = frame["qualifies"].astype(bool)
    return frame


def number_rows(stats, auxiliary, stamps, names=STAT_NAMES):
    """The numbers-file rows (version, family, series, name, value): the statistics of every side (names) and the run stamps."""
    out = [("", "", "", name, value) for name, value in stamps.items()]
    for version, aging in auxiliary.items():
        out += [(version, "", "", name, value) for name, value in aging.items()]
    for row in stats:
        series = f"{row['pair']} {row['side']}"
        out += [(row["version"], row["family"], series, name, row[name]) for name in names]
        out.append((row["version"], row["family"], series, "aging_point_id", row["aging_point_id"]))
    return out


# ---------------------------------------------------------------- figure
def other_releases(generations, pair, event):
    """[(generation label, months relative to event)] of the generations of the pair's family, other than the pair's newer generation, with
    an event within six months of event (the event month of that generation), in table order. The newer generation is left out by its
    label: a generation released in the same month is another release and stays, at 0 months."""
    part = generations[(generations["family"] == pair[0]) & (generations["event_month"] != "") & (generations["generation"] != pair[2])]
    out = []
    for _, row in part.iterrows():
        rel = release.month_index(row["event_month"]) - event
        if abs(rel) <= release.WINDOW_MONTHS:
            out.append((row["generation"], int(rel)))
    return out


def other_release_lines(generations, pairs):
    """The bullet lines of "Other releases inside the windows" (generations: the rows of the shown version): per pair the other releases of
    the family with their months from the event and their children, or that there is none; one line saying so when no pair has an event."""
    children = {row["generation"]: int(row["children"]) for _, row in generations.iterrows()}
    lines = []
    for pair in pairs:
        new = generations[generations["generation"] == pair[2]]
        if not len(new) or not new["event_month"].iloc[0]:
            continue
        near = other_releases(generations, pair, release.month_index(new["event_month"].iloc[0]))
        text = ", ".join(f"{label} ({rel:+d} months, {children[label]:,} children)" for label, rel in near)
        lines.append(f"- {release.pair_name(pair)}: {text if text else 'no other release of the family has its event inside the window'}.")
    return lines or ["- no pair has an event on this data."]


def figure(shares, generations, pairs, versions):
    """One row per pair: left observed (solid) and predicted (dashed) share on the older and the newer generation (no_swarm) with the
    other releases of the family as dotted lines; right the effect (gap minus its pre-event mean) of the three versions, with the
    replicate limits of no_swarm as a band."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    shown = "no_swarm" if "no_swarm" in versions else versions[0]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(12.0, 4.4 * len(pairs)), squeeze=False)
    for row, pair in enumerate(pairs):
        text = release.pair_name(pair)
        left, right = axes[row]
        event = None
        for side in ("old", "new"):
            part = shares[(shares["version"] == shown) & (shares["pair"] == text) & (shares["side"] == side)].sort_values("rel_month")
            if not len(part):
                continue
            label = pair[1] if side == "old" else pair[2]
            left.plot(part["rel_month"], part["observed"], color=SIDE_COLORS[side], linestyle="-", marker="o", markersize=3.5,
                      label=f"{label}, observed")
            left.plot(part["rel_month"], part["predicted"], color=SIDE_COLORS[side], linestyle="--", marker=None,
                      label=f"{label}, predicted")
            first = part["month"].iloc[0]
            event = release.month_index(first) + release.WINDOW_MONTHS
        left.axvline(0, color="black", linewidth=1.2)
        if event is not None:
            for label, rel in other_releases(generations[generations["version"] == shown], pair, event):
                left.axvline(rel, color="grey", linestyle=":", linewidth=0.9)
                left.text(rel, 0.02, f" {label} ", rotation=90, fontsize=6.5, color="dimgrey", va="bottom", ha="right" if rel < 0 else "left",
                          transform=left.get_xaxis_transform(),
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6})
        left.set_title(f"{text}: share of the {pair[0]} family's new children ({shown})", fontsize=9)
        left.set_xlabel("months from the first outside child of the newer generation")
        left.set_ylabel("share of the family's counted hits")
        left.set_xticks(range(-release.WINDOW_MONTHS, release.WINDOW_MONTHS + 1, 2))
        left.legend(fontsize=7, frameon=False, loc="best")
        for side in ("old", "new"):
            label = pair[1] if side == "old" else pair[2]
            for version in versions:
                part = shares[(shares["version"] == version) & (shares["pair"] == text) & (shares["side"] == side)].sort_values("rel_month")
                if not len(part):
                    continue
                right.plot(part["rel_month"], part["effect"], color=SIDE_COLORS[side], linestyle=load.VERSION_STYLES[version], linewidth=1.4)
                if version == shown:
                    right.fill_between(part["rel_month"], part["lo"], part["hi"], color=SIDE_COLORS[side], alpha=0.15, linewidth=0)
        right.axhline(0, color="black", linewidth=0.8)
        right.axvline(0, color="black", linewidth=1.2)
        right.set_title(f"{text}: gap minus its mean of the six months before", fontsize=9)
        right.set_xlabel("months from the first outside child of the newer generation")
        right.set_ylabel("effect (share points)")
        right.set_xticks(range(-release.WINDOW_MONTHS, release.WINDOW_MONTHS + 1, 2))
        handles = [Line2D([0], [0], color=SIDE_COLORS[s], linestyle="-", label=(pair[1] if s == "old" else pair[2])) for s in ("old", "new")]
        handles += [Line2D([0], [0], color="grey", linestyle=load.VERSION_STYLES[v], label=v) for v in versions]
        right.legend(handles=handles, fontsize=7, frameon=False, loc="best", ncol=2)
    fig.text(0.01, 0.005, f"Band: replicate limits of the {shown} effect with the aging curve held fixed. The gap describes the months; it does not explain them.",
             fontsize=6.5, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ---------------------------------------------------------------- note
def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def limits_text(row):
    """'effect [lo, hi]' of the mean effect after the event, or 'n/a'."""
    if not np.isfinite(row["effect_mean_after"]):
        return "n/a"
    return f"{note.g3(row['effect_mean_after'])} [{note.g3(row['effect_mean_after_lo'])}, {note.g3(row['effect_mean_after_hi'])}]"


def left_out_section(stats, pairs):
    """The lines of "Models left out" (one version): per side the delayed parents that no share contains, the five largest by name."""
    lines = ["## Models left out", "", "A model dated after its first child (a delayed parent) has no known age, so the aging curve cannot "
             "predict its share and it is in neither the observed nor the predicted one. Left out, with their children:", ""]
    names = {(release.pair_name(pair), side): pair[1] if side == "old" else pair[2] for pair in pairs for side in ("old", "new")}
    base = {f"base:{label}": label for label, _ in release.BASE_RELEASE}
    got = False
    for _, r in stats.iterrows():
        rows = r["left_out"]
        if not rows:
            continue
        label = base.get(r["side"]) or names[(r["pair"], r["side"])]
        text = ", ".join(f"`{name}` ({children:,})" for name, children in rows[:5])
        more = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
        pair_ids = dict((lab, (b, i)) for lab, b, i in groups.BASE_PAIRS).get(label, ("", ""))
        alone = f" So this matched base is read from its {'instruct' if rows[0][0] == pair_ids[0] else 'base'} model alone." if r["side"] in base else ""
        lines += [f"- {label}: {len(rows)} model{'s' if len(rows) > 1 else ''} with {int(r['children_left_out']):,} child{'' if r['children_left_out'] == 1 else 'ren'}: {text}{more}.{alone}"]
        got = True
    if not got:
        lines += ["- none on this data."]
    lines += ["", "The models left out differ by version (`n_models_left_out` and `children_left_out` in numbers_releases.csv), so the columns of the "
              "version table do not always compare the same set of models."]
    return lines + [""]


NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def number_word(n):
    """The word of a count up to ten, the digits above it."""
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else f"{n:,}"


def pairs_text(pairs):
    """'Llama 3 to 3.1 and Qwen 2 to 2.5': the names of the pairs, the last one after 'and'."""
    names = [release.pair_name(pair) for pair in pairs]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def pairs_count(n):
    return f"{number_word(n)} pair{'' if n == 1 else 's'}"


def fewest_models_text(generations, pairs, shown):
    """' (Llama 3 has five official models in the list)': the generation of the pairs with the fewest official models on the shown version
    (the first one in pair order on a tie); empty when the table holds none of them."""
    counts = {row["generation"]: int(row["n_models"]) for _, row in generations[generations["version"] == shown].iterrows()}
    labels = [label for pair in pairs for label in (pair[1], pair[2]) if label in counts]
    if not labels:
        return ""
    label = min(labels, key=counts.get)
    return f" ({label} has {number_word(counts[label])} official model{'' if counts[label] == 1 else 's'} in the list)"


def recovery_of(frame, stage_passes):
    """{'n_bins', 'n_failed', 'n_young', 'stage_passes'}: the asserted step-curve bins of an aging_recovery.csv frame read as text, those that
    failed and those of them in the youngest bins (rq2lib.aging_note.step_failures, the count the aging note uses), and the verdict of the
    stage (stage_passes of numbers_aging_recovery.csv; aging_caveats.recovery_facts)."""
    return aging_caveats.recovery_facts(frame, stage_passes)


def read_recovery():
    """The recovery facts of the committed results/rq2/aging_recovery.csv and numbers_aging_recovery.csv (HFG_RESULTS applies), or None when the
    table is not there; ValueError when either is provisional or the numbers file has no stage_passes (aging_caveats.read_recovery)."""
    return aging_caveats.read_recovery()


def recovery_sentence(recovery):
    """The sentence of the status paragraph on the recovery check of the aging curve, from recovery_of (None: the table was not read).

    "Passed" is the stage's own verdict (stage_passes), not the absence of failed bins: a stage that failed on a shape parameter, a flagged
    quantity or a network without an estimate, with every bin passed, is said to have not passed its count rule."""
    if recovery is None:
        return ("The recovery check of the curve (`results/rq2/aging_recovery.csv`) was not read for this note, so the note does not say "
                "how well the curve was recovered.")
    if not recovery["n_bins"]:
        return "`results/rq2/aging_recovery.md` records no bin of the step curve, so the note does not say how well the curve was recovered."
    if recovery["stage_passes"]:
        return ("`results/rq2/aging_recovery.md` records that the recovery check of the step curve passed, with no more misses than chance allows "
                "(the note has the counts).")
    if not recovery["n_failed"]:
        return ("`results/rq2/aging_recovery.md` records that the recovery check of the curve did not pass its count rule, although no bin of the "
                "step curve is marked failed (the failure is in a shape parameter, a flagged quantity or a network without an estimate), so the "
                "curve is not shown to be recovered.")
    if recovery["n_young"] * 2 > recovery["n_failed"]:
        return ("`results/rq2/aging_recovery.md` records that the recovery check of the curve failed in part, most clearly on the youngest "
                "age bins, so a gap in the launch month of a generation rests on the part of the curve that is least well recovered.")
    return ("`results/rq2/aging_recovery.md` records that the recovery check of the curve failed in part, not mostly on the youngest age "
            "bins, so a gap in a month of the window rests on a curve that is not fully recovered.")


def render_note(stats, generations, pairs, versions, reps, provisional, aging, recovery=None, cut=None):
    """The note as text (LF line ends, final newline) from the statistics, the generation table and recovery_of (None: not read); cut is
    aging_caveats.read_cut's result (None: no sentence on the degree cut)."""
    shown = "no_swarm" if "no_swarm" in versions else versions[0]
    aging_provisional = any(a["aging_provisional"] for a in aging.values())
    lines = ["# Release pulses: attachments around a new generation against what popularity and aging predict", "",
             f"For the {pairs_text(pairs)} releases, and for the four matched base models, the share of the family's new "
             "children that go to the older generation, to the newer one or to a base model is set against the share that the attachment "
             "kernel and the measured aging curve predict from the models' own ages and child counts. Generated by "
             "`rq2_growth/releases.py` from the frozen v1 data, the frozen official list and the aging parameter file."
             + (" This run is provisional." if provisional else ""), "",
             "![Observed and predicted shares around the releases and the effect of the release month](releases.png)", "",
             "## How to read it", "",
             f"The event of a generation is the month of the first dated child of one of its models that is uploaded from another account "
             f"than the publisher's (a child of the publisher's own account does not count). Months are counted from that event, -6 to +6. "
             f"A generation enters a pair only through the rule fixed before any share was computed (`rq2lib.release`): at least "
             f"{release.MIN_CHILDREN:,} children on no_swarm, events at least {release.MIN_MONTHS_APART} months apart, and room for "
             f"{release.WINDOW_MONTHS} months after the newer event. Observed is a side's share of the family's counted hits in a month "
             f"(dated parents only), predicted its share of (k + a)^beta x the aging factor x seconds over the family's pool, and the gap "
             f"their difference. The effect is the gap minus the mean gap of the six months before the event, because the aged kernel "
             f"leaves a gap for official models even before a release. The kernel and the 12-step curve are the joint fit of the aging "
             f"parameter file, held fixed: the limits below are the 2.5 and 97.5 percent points over {reps:,} weight draws of parents and "
             f"uploaders and are conditional on that curve, so they do not carry its own uncertainty.", ""]
    lines += [f"## Headline ({shown})", "",
              "Mean effect over the months 0 to +6 after the event, with the replicate limits, in share points of the family's hits.", ""]
    rows = []
    for pair in pairs:
        for side in ("old", "new"):
            hit = stats[(stats["version"] == shown) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
            label = pair[1] if side == "old" else pair[2]
            if not len(hit):
                rows.append([release.pair_name(pair), label, "n/a", "n/a", "n/a", "n/a", "n/a"])
                continue
            r = hit.iloc[0]
            rows.append([release.pair_name(pair), label, r["event_month"], note.g3(r["gap_mean_before"]), note.g3(r["gap_mean_after"]),
                         limits_text(r), f"{int(r['n_months_before'])} / {int(r['n_months_after'])}"])
    lines += table(["pair", "side", "event month", "mean gap before", "mean gap after", "mean effect after [limits]",
                    "months with a gap (before / after)"], rows)
    lines += ["", "## The three network versions", ""]
    rows = []
    for pair in pairs:
        for side in ("old", "new"):
            cells = []
            for version in versions:
                hit = stats[(stats["version"] == version) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
                cells.append(limits_text(hit.iloc[0]) if len(hit) else "n/a")
            rows.append([release.pair_name(pair), pair[1] if side == "old" else pair[2], *cells])
    lines += table(["pair", "side", *versions], rows)
    lines += ["", "## The four matched bases", "",
              "A matched base model is the base and its paired instruct model together, read around the release of the generation named "
              "in the second column; the older and newer generation of the other pairs are not shown here (plan 07-11 reads them).", ""]
    rows = []
    for label, pair in release.BASE_RELEASE:
        hit = stats[(stats["version"] == shown) & (stats["side"] == f"base:{label}")]
        if not len(hit):
            rows.append([label, pair[2], "n/a", "n/a", "n/a", "n/a"])
            continue
        r = hit.iloc[0]
        rows.append([label, pair[2], r["event_month"], note.g3(r["observed_mean_after"]), note.g3(r["predicted_mean_after"]), limits_text(r)])
    lines += table(["matched base", "release of", "event month", f"mean observed share after ({shown})", "mean predicted share after",
                    "mean effect after [limits]"], rows)
    lines += ["", f"The limits of a matched base contain 0 whatever the data show. Every draw gives each model a Poisson(1) weight, and a base "
              f"is two models (or one, see the models left out): in about {100 * math.exp(-2):.1f} percent of the draws both weigh 0 and the effect of that draw is exactly 0, "
              f"more than the 2.5 percent on each side that the limits cut off. So a base whose limits contain 0 is not evidence that nothing "
              f"happened; read the observed next to the predicted share. A generation of few models feels the same pull to a smaller degree"
              f"{fewest_models_text(generations, pairs, shown)}.", ""]
    lines += left_out_section(stats[stats["version"] == shown], pairs)
    lines += ["## Other releases inside the windows", ""]
    lines += other_release_lines(generations[generations["version"] == shown], pairs)
    lines += ["", "These other releases share the family's hits in the same months, so a gap in a window can come from them as well as from the "
              "pair; they are drawn in the left panels as dotted lines.", ""]
    lines += uploader_section(stats, pairs, versions, release.BASE_RELEASE)
    lines += ["## What this is and is not", "",
              "The gap describes what happened in a month next to what popularity and age predict; it does not explain it. The prediction "
              "conditions on the models' realised child counts and ages, so it is not a forecast made before the release. The other "
              f"{pairs_count(len(release.RELEASE_PAIRS) - len(pairs))} of the rule are in plan 07-11's cut list (D-13); only the "
              f"{pairs_count(len(pairs))} above and the four matched bases are read here.", ""]
    if cut is not None:
        lines += [aging_caveats.cut_sentence("the predicted shares", cut, versions), ""]
    lines += ["## Inputs and status", "",
              f"The aging parameter file is {'provisional (' + str(min(a['aging_n_boot'] for a in aging.values())) + ' bootstrap replicates): its point values are final and its intervals are not' if aging_provisional else 'final'}. "
              + recovery_sentence(recovery), ""]
    lines += ["## Run", "", "`python rq2_growth/releases.py` (after plan 07-01's `rq2_growth/aging.py` has written `results/rq2/aging_params_{version}.csv`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the smaller pairs (--set small, plan 07-11)
def side_label(pair, side):
    """The name of a side of a pair: the older or newer generation label, or 'Qwen2.5-7B (matched base)'."""
    if side in ("old", "new"):
        return pair[1] if side == "old" else pair[2]
    return f"{side.split(':', 1)[1]} (matched base)"


def small_figure(shares, pairs, versions):
    """One small panel per pair (three columns): the effect (gap minus its mean of the six months before) of the older and the newer
    generation on every version, the replicate limits of the shown version as a band, and the matched base of the pair, if it holds
    one, as a black line of the shown version."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    shown = "no_swarm" if "no_swarm" in versions else versions[0]
    columns = 3
    rows = max(1, math.ceil(len(pairs) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13.0, 3.3 * rows + 0.9), squeeze=False, sharex=True)
    for i, pair in enumerate(pairs):
        ax = axes[i // columns][i % columns]
        text = release.pair_name(pair)
        drawn = False
        for side in ("old", "new"):
            for version in versions:
                part = shares[(shares["version"] == version) & (shares["pair"] == text) & (shares["side"] == side)].sort_values("rel_month")
                if not len(part):
                    continue
                drawn = True
                ax.plot(part["rel_month"], part["effect"], color=SIDE_COLORS[side], linestyle=load.VERSION_STYLES[version], linewidth=1.2)
                if version == shown:
                    ax.fill_between(part["rel_month"], part["lo"], part["hi"], color=SIDE_COLORS[side], alpha=0.15, linewidth=0)
        base = shares[(shares["version"] == shown) & (shares["pair"] == text) & shares["side"].str.startswith("base:")].sort_values("rel_month")
        for _, part in base.groupby("side"):
            ax.plot(part["rel_month"], part["effect"], color="black", linestyle="-", linewidth=1.0)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(0, color="black", linewidth=1.0)
        ax.set_title(text + (" (with a matched base)" if len(base) else ""), fontsize=8.5)
        ax.set_xticks(range(-release.WINDOW_MONTHS, release.WINDOW_MONTHS + 1, 2))
        ax.tick_params(labelsize=7)
        if not drawn:
            ax.text(0.5, 0.5, "no rows (no event of the newer generation)", transform=ax.transAxes, ha="center", va="center", fontsize=7)
        if i % columns == 0:
            ax.set_ylabel("effect (share points)", fontsize=7.5)
        if i // columns == rows - 1:
            ax.set_xlabel("months from the first outside child of the newer generation", fontsize=7.5)
    for j in range(len(pairs), rows * columns):
        axes[j // columns][j % columns].axis("off")
    handles = [Line2D([0], [0], color=SIDE_COLORS["old"], label="older generation"), Line2D([0], [0], color=SIDE_COLORS["new"], label="newer generation"),
               Line2D([0], [0], color="black", label=f"matched base ({shown})")]
    handles += [Line2D([0], [0], color="grey", linestyle=load.VERSION_STYLES[v], label=v) for v in versions]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.01, 0.005, f"Band: replicate limits of the {shown} effect with the aging curve held fixed; a side of at most three models has limits that contain 0 "
             "by construction. The gap describes the months; it does not explain them.", fontsize=6.5, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def flagged(row):
    """True when the replicate limits of a side contain 0 by construction: it has an effect and at most three models that carry a weight."""
    return bool(np.isfinite(row["effect_mean_after"]) and zero_by_construction(row["n_models_weighted"]))


def small_limits(row):
    """limits_text of a side, with '(0 by construction)' where flagged."""
    return limits_text(row) + (" (0 by construction)" if flagged(row) else "")


def few_uploaders(row):
    """True when a side has an effect and its hits in the months 0 to +6 come from at most three uploaders: under the uploader-only draws
    every one of them weighs 0 in at least ZERO_SHARE of the draws, so the side has no hit at all there and its lower limit is set by that case."""
    return bool(np.isfinite(row["effect_mean_after"]) and zero_by_construction(row["n_uploaders_after"]))


def uploader_limits_text(row):
    """'effect [lo, hi]' of the uploader-only draws, with '(at most three uploaders)' where few_uploaders, or 'n/a'."""
    if not np.isfinite(row["effect_mean_after"]):
        return "n/a"
    lo, hi = row["effect_mean_after_lo_uploader"], row["effect_mean_after_hi_uploader"]
    limits = f"[{note.g3(lo)}, {note.g3(hi)}]" if np.isfinite(lo) and np.isfinite(hi) else "[n/a]"
    return f"{note.g3(row['effect_mean_after'])} {limits}" + (" (at most three uploaders)" if few_uploaders(row) else "")


def uploader_sides(pairs, base_release):
    """[(pair, side)] of the uploader-only tables: old and new of every pair, each followed by the matched base of its pair, then the matched
    bases whose pair is not in pairs."""
    out = []
    for pair in pairs:
        out += [(pair, "old"), (pair, "new")] + [(pair, f"base:{label}") for label, base_pair in base_release if base_pair == pair]
    return out + [(base_pair, f"base:{label}") for label, base_pair in base_release if base_pair not in pairs]


def uploader_section(stats, pairs, versions, base_release):
    """The lines of "Uploader-only check (added after the results were seen)": what each set of limits resamples, the mark of a side of at most
    three uploaders, and per version a table of the two sets of limits side by side for every side of the set."""
    lines = [UPLOADER_HEADING, "",
             "The headline limits of this note give a Poisson(1) weight to every model and every uploader (two-way). This check keeps the weight of "
             "every model at 1 and draws only the uploaders' weights (uploader-only), so a side of a few models is no longer 0 by construction. It was "
             "added after the results were seen and changes no headline number: the two-way limits and every other column are as they were, and the "
             "tables below set the two sets of limits side by side.", "",
             "A side whose hits in the months 0 to +6 come from at most three uploaders is marked (at most three uploaders) in the uploader-only "
             f"column: one of its uploaders weighs 0 in {100 * math.exp(-1):.1f} percent of the draws, two of them both in {100 * math.exp(-2):.1f}, "
             f"three in {100 * math.exp(-3):.1f}, so in at least {100 * ZERO_SHARE:.1f} percent of the draws the side has no hit at all in those months and "
             "its lower limit is set by that case, not by the spread of many uploaders. Read the observed next to the predicted share for such a side.", ""]
    sides = uploader_sides(pairs, base_release)
    for version in versions:
        lines += [f"### {version}", ""]
        rows = []
        for pair, side in sides:
            hit = stats[(stats["version"] == version) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
            if not len(hit):
                rows.append([release.pair_name(pair), side_label(pair, side), "n/a", "n/a", "n/a"])
                continue
            r = hit.iloc[0]
            rows.append([release.pair_name(pair), side_label(pair, side), small_limits(r), uploader_limits_text(r), f"{int(r['n_uploaders_after']):,}"])
        lines += table(["pair", "side", "two-way limits", "uploader-only limits", "uploaders in months 0 to +6"], rows) + [""]
    return lines


def cut_sentence(aging, versions):
    """One sentence on the degree cut of the aging curve: it is fitted below the cut and applied above it."""
    parts = [f"{aging[v]['aging_k_trunc']:,} children on `{v}`, holding {note.percent(aging[v]['aging_hit_share'])} of the edges of the dated parents"
             for v in versions]
    return ("The aging curve behind the predicted shares is fitted only on parent-moments with at most k_trunc children (the cut of its fit: "
            + "; ".join(parts) + "), so the prediction applies the curve above the cut, where it was not fitted; this is stated here and changes no "
            "value of this note.")


def left_out_by_label(stats, version):
    """{side label: {"pairs": [pair names], "rows": [(id, children)]}} of one version: a generation that is in two pairs appears once."""
    out = {}
    for _, r in stats[stats["version"] == version].iterrows():
        pair = next(p for p in SMALL_PAIRS if release.pair_name(p) == r["pair"])
        entry = out.setdefault(side_label(pair, r["side"]), {"pairs": [], "rows": r["left_out"], "side": r["side"]})
        entry["pairs"].append(r["pair"])
    return out


def small_left_out_lines(stats, versions, shown):
    """The section "Models left out" of the smaller pairs: per generation or matched base of the shown version the delayed parents that no share
    contains, with their children (the five largest by name), and the sides on the other versions whose models left out differ."""
    lines = ["## Models left out", "", "A model dated after its first child (a delayed parent) has no known age, so the aging curve cannot predict its "
             "share and it is in neither the observed nor the predicted one. Left out on "
             f"`{shown}`, with their children (a generation that is in two pairs is named once):", ""]
    base_ids = {label: (b, i) for label, b, i in groups.BASE_PAIRS}
    got = False
    for label, entry in left_out_by_label(stats, shown).items():
        rows = entry["rows"]
        if not rows:
            continue
        got = True
        text = ", ".join(f"`{name}` ({children:,})" for name, children in rows[:5]) + (f" and {len(rows) - 5} more" if len(rows) > 5 else "")
        alone = ""
        if entry["side"].startswith("base:"):
            base, instruct = base_ids[entry["side"].split(":", 1)[1]]
            gone = {name for name, _ in rows}
            alone = (" So this matched base is read from its instruct model alone." if base in gone and instruct not in gone else
                     " So this matched base is read from its base model alone." if instruct in gone and base not in gone else
                     " So no model is left to read this matched base from." if base in gone and instruct in gone else "")
        lines.append(f"- {label} (in {', '.join(entry['pairs'])}): {len(rows)} model{'s' if len(rows) > 1 else ''} with "
                     f"{sum(c for _, c in rows):,} child{'' if sum(c for _, c in rows) == 1 else 'ren'}: {text}.{alone}")
    if not got:
        lines.append("- none on this data.")
    base = {k: tuple(sorted(n for n, _ in e["rows"])) for k, e in left_out_by_label(stats, shown).items()}
    differ = []
    for v in versions:
        if v == shown:
            continue
        for label, entry in left_out_by_label(stats, v).items():
            if tuple(sorted(n for n, _ in entry["rows"])) != base.get(label, ()):
                text = ", ".join(f"`{n}` ({c:,})" for n, c in entry["rows"][:5]) if entry["rows"] else "no model left out"
                differ.append(f"- {v}, {label}: {text}.")
    lines += [""] + ([f"On the other versions the models left out differ from those on `{shown}` in these generations:"] + differ if differ else
                     [f"On the other versions the models left out are the same as on `{shown}`."])
    lines += ["", "The counts for every side and version are in `numbers_release_small.csv` (`n_models_left_out`, `children_left_out`), so the columns "
              "of the version table do not always compare the same set of models.", ""]
    return lines


def repeated_base_pairs(base_release, generations):
    """The pairs of base_release whose base row is also a row of the default run (--set detail): the same matched base model read around an
    event of the same month (release.BASE_RELEASE with the event month of the newer generation of its pair); generations holds one version."""
    month = {row["generation"]: row["event_month"] for _, row in generations.iterrows()}
    default = {(label, month.get(pair[2], "")) for label, pair in release.BASE_RELEASE}
    return [pair for label, pair in base_release if month.get(pair[2], "") and (label, month[pair[2]]) in default]


def repeated_base_sentence(base_release, generations):
    """' Two of the base rows (Gemma 1 to 2 and ...) repeat the rows of the same name in `releases.md`.', or '' when none does."""
    repeated = repeated_base_pairs(base_release, generations)
    if not repeated:
        return ""
    many = len(repeated) > 1
    return (f" {number_word(len(repeated)).capitalize()} of the base rows ({pairs_text(repeated)}) repeat{'' if many else 's'} the "
            f"row{'s' if many else ''} of the same name in `releases.md`.")


def render_small_note(stats, generations, pairs, versions, reps, provisional, aging, base_release, recovery=None):
    """The note of --set small as text (LF line ends, final newline) from the statistics and the generation table."""
    shown = "no_swarm" if "no_swarm" in versions else versions[0]
    with_base = {pair: label for label, pair in base_release}
    detail_names = " and ".join(release.pair_name(p) for p in release.DETAIL_PAIRS)
    aging_provisional = any(a["aging_provisional"] for a in aging.values())
    count = number_word(len(pairs))
    lines = [f"# Release pulses of the {count} smaller pairs: attachments around a new generation against what popularity and aging predict", "",
             f"The same study as `releases.md`, with the same rule, windows, event, kernel, aging curve and replicate draws, for the {count} other "
             f"pairs of the release rule (`rq2lib.release.RELEASE_PAIRS` without the {number_word(len(release.DETAIL_PAIRS))} detailed pairs, {detail_names}, which are in "
             "`releases.md`). Generated by `rq2_growth/releases.py --set small` from the frozen v1 data, the frozen official list and the aging "
             "parameter file." + (" This run is provisional." if provisional else ""), "",
             f"![Effect of the release month for the {count} smaller pairs](release_small.png)", "",
             "## Limits of this reading", ""]
    flag_rows = [(v, r) for v in versions for _, r in stats[stats["version"] == v].iterrows() if flagged(r)]
    lines += ["- Limits that contain 0 by construction. Every weight draw gives each model a Poisson(1) weight, so a side of n models that carry a "
              f"weight has every weight 0 in exp(-n) of the draws ({100 * math.exp(-1):.1f} percent for one model, {100 * math.exp(-2):.1f} for two, "
              f"{100 * math.exp(-3):.1f} for three, {100 * math.exp(-4):.1f} for four), and the effect of such a draw is exactly 0. A side of at most "
              "three models therefore has limits that contain 0 whatever the data show, which is not evidence that nothing happened; the tables mark "
              "such a side with (0 by construction), and read the observed next to the predicted share."]
    for v in versions:
        rows = [f"{r['pair']} / {side_label(next(p for p in SMALL_PAIRS if release.pair_name(p) == r['pair']), r['side'])} "
                f"({int(r['n_models_weighted'])})" for w, r in flag_rows if w == v]
        lines += [f"- On `{v}`, the limits of these sides contain 0 by construction (models with a weight in brackets): {'; '.join(rows)}." if rows
                  else f"- On `{v}`, no side has at most three models with a weight."]
    lines += ["- Degree cut. " + cut_sentence(aging, versions), ""]
    lines += uploader_section(stats, pairs, versions, base_release)
    lines += [f"## The {count} pairs", "",
              f"The pairs hold a matched base model when the older or the newer generation contains the base or the paired instruct model of one of "
              f"the four matched base models. {len(with_base)} pairs hold a matched base model and {len(pairs) - len(with_base)} hold none; no other of these "
              "pairs holds one." + repeated_base_sentence(base_release, generations[generations["version"] == shown]), ""]
    rows = []
    gen = generations[generations["version"] == shown].set_index("generation")
    for pair in pairs:
        new = gen.loc[pair[2]] if pair[2] in gen.index else None
        weighted = []
        for side in ("old", "new"):
            hit = stats[(stats["version"] == shown) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
            weighted.append(str(int(hit.iloc[0]["n_models_weighted"])) if len(hit) else "n/a")
        rows.append([release.pair_name(pair), f"{with_base[pair]}" if pair in with_base else "none",
                     (new["event_month"] if new is not None and new["event_month"] else "n/a"),
                     f"{int(gen.loc[pair[1]]['n_models']) if pair[1] in gen.index else 0} / {int(new['n_models']) if new is not None else 0}",
                     " / ".join(weighted)])
    lines += table(["pair", "matched base model in it", "event month of the newer generation", f"models in the list, old / new ({shown})",
                    f"models with a weight, old / new ({shown})"], rows)
    lines += ["", f"## Headline ({shown})", "",
              "Mean effect over the months 0 to +6 after the event, with the replicate limits, in share points of the family's hits.", ""]
    rows = []
    for pair in pairs:
        for side in ("old", "new") + (("base:" + with_base[pair],) if pair in with_base else ()):
            hit = stats[(stats["version"] == shown) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
            if not len(hit):
                rows.append([release.pair_name(pair), side_label(pair, side), "n/a", "n/a", "n/a", "n/a", "n/a"])
                continue
            r = hit.iloc[0]
            rows.append([release.pair_name(pair), side_label(pair, side), r["event_month"], note.g3(r["gap_mean_before"]), note.g3(r["gap_mean_after"]),
                         small_limits(r), f"{int(r['n_months_before'])} / {int(r['n_months_after'])}"])
    lines += table(["pair", "side", "event month", "mean gap before", "mean gap after", "mean effect after [limits]",
                    "months with a gap (before / after)"], rows)
    lines += ["", "## The three network versions", ""]
    rows = []
    for pair in pairs:
        for side in ("old", "new") + (("base:" + with_base[pair],) if pair in with_base else ()):
            cells = []
            for version in versions:
                hit = stats[(stats["version"] == version) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == side)]
                cells.append(small_limits(hit.iloc[0]) if len(hit) else "n/a")
            rows.append([release.pair_name(pair), side_label(pair, side), *cells])
    lines += table(["pair", "side", *versions], rows)
    lines += ["", f"## The matched bases in these pairs ({shown})", "",
              "A matched base model is the base and its paired instruct model together, read around the event of the newer generation of the pair.", ""]
    rows = []
    for pair in pairs:
        if pair not in with_base:
            continue
        hit = stats[(stats["version"] == shown) & (stats["pair"] == release.pair_name(pair)) & (stats["side"] == "base:" + with_base[pair])]
        if not len(hit):
            rows.append([release.pair_name(pair), with_base[pair], "n/a", "n/a", "n/a", "n/a"])
            continue
        r = hit.iloc[0]
        rows.append([release.pair_name(pair), with_base[pair], r["event_month"], note.g3(r["observed_mean_after"]), note.g3(r["predicted_mean_after"]),
                     small_limits(r)])
    lines += table(["pair", "matched base", "event month", "mean observed share after", "mean predicted share after", "mean effect after [limits]"], rows)
    lines += [""]
    lines += small_left_out_lines(stats, versions, shown)
    lines += ["## Other releases inside the windows", ""]
    lines += other_release_lines(generations[generations["version"] == shown], pairs)
    lines += ["", "These other releases share the family's hits in the same months, so a gap in a window can come from them as well as from the pair.", "",
              "## What this is and is not", "",
              "The gap describes what happened in a month next to what popularity and age predict; it describes what happened and does not explain it. "
              "The prediction conditions on the models' realised child counts and ages, so it is not a forecast made before the release. These pairs are "
              "the cut-list half of D-10 (D-13): nothing else in the phase depends on them.", "",
              "## Inputs and status", "",
              f"The aging parameter file is {'provisional (' + str(min(a['aging_n_boot'] for a in aging.values())) + ' bootstrap replicates): its point values are final and its intervals are not' if aging_provisional else 'final'}. "
              + recovery_sentence(recovery) + f" The replicate limits use {reps:,} weight draws of parents and uploaders and are conditional on "
              "the curve held fixed.", "",
              "## Run", "", "`python rq2_growth/releases.py --set small --max-workers 3`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def completeness_problems(results, versions, pairs, base_release):
    """[text] of what a run lacks, before anything is written: per version the sides of the pairs (old, new) and of the matched bases that have
    no statistics or share rows (the newer generation has no event), those without all 13 months, and, when no_swarm is run, a generation table
    whose release rule (release.release_pairs) does not give release.RELEASE_PAIRS (release.py: the study stops and reports both)."""
    sides = [(release.pair_name(p), s) for p in pairs for s in ("old", "new")] + [(release.pair_name(p), f"base:{label}") for label, p in base_release]
    months = set(int(m) for m in release.REL_MONTHS)
    problems = []
    for version in versions:
        found = {}
        for row in results[version]["share_rows"]:
            found.setdefault((row["pair"], row["side"]), set()).add(int(row["rel_month"]))
        stated = {(row["pair"], row["side"]) for row in results[version]["stats"]}
        missing = [f"{pair} {side}" for pair, side in sides if (pair, side) not in stated or (pair, side) not in found]
        if missing:
            problems.append(f"{version}: no rows for {', '.join(missing)}")
        short = [f"{pair} {side} ({len(found[(pair, side)])} of {release.N_REL} months)" for pair, side in sides
                 if (pair, side) in found and found[(pair, side)] != months]
        if short:
            problems.append(f"{version}: not all {release.N_REL} months for {', '.join(short)}")
    if "no_swarm" in versions:
        table = pd.DataFrame(results["no_swarm"]["gen_rows"], columns=list(release.TABLE_COLUMNS))
        table["children"] = table["children"].astype(int)
        got, want = release.release_pairs(table), list(release.RELEASE_PAIRS)
        if got != want:
            problems.append(f"the release rule on the no_swarm generation table gives {pairs_text(got) if got else 'no pair'}, but "
                            f"rq2lib.release.RELEASE_PAIRS holds {pairs_text(want)}; neither is edited to match")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", dest="pair_set", choices=sorted(SETS), default="detail", help="which pairs to read (default detail)")
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT, help=f"weight draws per family (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV, help="the frozen official list (default rq2_growth/external/official_list.csv)")
    ap.add_argument("--provisional", action="store_true", help="mark the run provisional; required for a subset of versions or fewer replicates")
    args = ap.parse_args()
    if args.reps < 0:
        ap.error("--reps must be at least 0")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.reps < bootstrap.N_BOOT
    if partial and not args.provisional:
        print(f"error: a --versions subset or fewer than {bootstrap.N_BOOT} replicates would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    small = args.pair_set == "small"
    pairs = SETS[args.pair_set]
    base_release = base_release_of(pairs) if small else release.BASE_RELEASE

    # (a) the frozen inputs, checked before anything is computed
    try:
        official_df, official_md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        supplement = stagekit.supplement_md5()
        for version in versions:
            aging_params.read_aging_params(version)
        net_full = load.load_net("full", families=params.FAMILIES)
        failed += [text for ok, text in official.check_counts(net_full, official_df, args.official) if not ok]
        start, end = events.family_window(net_full)
        recovery = read_recovery()
        cut = aging_caveats.read_cut(versions)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if recovery is None:
        print("note: results/rq2/aging_recovery.csv not found - the note will not say how well the aging curve was recovered", flush=True)
    if failed:
        for text in failed:
            print(f"error: {text}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}; {args.reps} replicates{' (provisional)' if args.provisional else ''}", flush=True)

    # (b) one task per version in its own process; results are collected by version, so the output does not depend on --max-workers
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "official": official_df, "pairs": pairs,
                                              "base_release": base_release, "small": small})
                   for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (b2) every side the run promised is there, with its 13 months, and the rule still gives the frozen pairs: else nothing is written
    problems = completeness_problems(results, versions, pairs, base_release)
    for text in problems:
        print(f"{'warning' if args.provisional else 'error'}: {text}", file=sys.stderr)
    if problems and not args.provisional:
        return 1

    # (c) the tables, the figure and the note
    try:
        generations = generations_frame([row for v in versions for row in results[v]["gen_rows"]])
        shares = shares_frame([row for v in versions for row in results[v]["share_rows"]])
        stats = pd.DataFrame([row for v in versions for row in results[v]["stats"]], columns=None if any(results[v]["stats"] for v in versions) else
                             ["version", "family", "pair", "side", *STAT_NAMES, "left_out", "aging_point_id", "n_models_weighted"])
        aging = {v: results[v]["aging"] for v in versions}
        stamps = {"n_reps": args.reps, "provisional": bool(args.provisional), "window_start": stagekit.iso(start), "window_end": stagekit.iso(end),
                  "official_md5": official_md5, "supplement_md5": supplement, "min_children": release.MIN_CHILDREN,
                  "min_months_apart": release.MIN_MONTHS_APART, "window_months": release.WINDOW_MONTHS, "last_month": release.LAST_MONTH,
                  "kernel_fit": KERNEL_FIT}
        if small:
            stamps["pair_set"] = "small"
            numbers = numbers_frame([("release_small", *row) for row in number_rows(results_stats(results, versions), aging, stamps,
                                                                                   STAT_NAMES + SMALL_STAT_NAMES)])
            text = render_small_note(stats, generations, pairs, versions, args.reps, bool(args.provisional), aging, base_release, recovery)
            fig = small_figure(shares, pairs, versions)
        else:
            numbers = numbers_frame([(STAGE, *row) for row in number_rows(results_stats(results, versions), aging, stamps)])
            text = render_note(stats, generations, pairs, versions, args.reps, bool(args.provisional), aging, recovery, cut)
            fig = figure(shares, generations, pairs, versions)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if small:   # the nine smaller pairs go to their own four files; the five files of --set detail are not touched
        print(f"wrote {load.save_table(shares, 'release_small_shares', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers, 'numbers_release_small', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_fig(fig, 'release_small', RQ)}")
        print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'release_small.md')}")
        return 0
    print(f"wrote {load.save_table(generations, 'release_generations', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(shares, 'release_shares', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_releases', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(fig, 'releases', RQ)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'releases.md')}")
    return 0


def results_stats(results, versions):
    """The statistics rows of every version, in version order."""
    return [row for v in versions for row in results[v]["stats"]]


if __name__ == "__main__":
    sys.exit(main())
