"""RQ2 release-pulse event study: what the attachments of the family around a new generation look like next to what popularity and the
measured aging curve predict (AGE-04; D-10, D-11). Descriptive: it has no rule, no threshold and no label.

Run:   python rq2_growth/releases.py [--set detail] [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 3]
                                      [--official CSV] [--provisional]
       A --versions subset or fewer than 1,000 replicates need --provisional: the run then says so in its numbers and note and exits 2
       without it, writing nothing. --set detail is the two pairs of the figure (Llama 3 to 3.1, Qwen 2 to 2.5) plus the four matched
       bases; the other nine pairs of the rule are plan 07-11's.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec); the frozen official
       list rq2_growth/external/official_list.csv (md5-checked by rq2lib.official, and against the data's own md5 and official counts);
       results/rq2/aging_params_{version}.csv of plan 07-01 (the joint row: kernel point and 12-step curve, read through
       rq2lib.aging_params). The release rule and the eleven pairs are fixed in rq2lib.release before any share is computed.
Steps: per version the pooled four-family net with the window of the headline stage, the age pieces at the 11 edges of the aging file
       and the counted hits; for every generation of the rule its models, children and event month (first dated child from another
       account than the publisher's); for each pair of --set the observed share of the family's hits on the older and on the newer
       generation per month, the share the held-fixed curve predicts, their gap, and the effect (the gap minus its mean over the six
       months before the event) for the months -6 to +6; and the four matched bases (a base and its paired instruct model) around the
       release of their own generation. Intervals: 1,000 two-way Poisson weight draws of rq2lib.bootstrap with the curve and kernel
       held fixed at the committed point.
Output (results/rq2/, HFG_RESULTS replaces results/): release_generations.csv (one row per generation and version), release_shares.csv
       (one row per version, pair, side and month), numbers_releases.csv, releases.png and releases.md (the generated note). Written only
       through load.save_table, load.save_fig and note.write_note with 8 significant digits; no file holds a date or time of the run and
       results are collected by key, so a rerun gives the same bytes whatever --max-workers is. Nothing is written until every task is done.
Coverage: three versions x two pairs x (old, new) plus four matched bases, months -6 to +6 around the event of the newer generation.
Runtime and memory: one task per version in its own process (max_tasks_per_child=1), about 1.5 GB each; a replicate costs a few tenths
       of a second per family.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad argument.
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
from rq2lib import (agefit, aging_params, bootstrap, events, exposure, groups, note, official, params, release,  # noqa: E402
                    stagekit)
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "releases"
RQ = "rq2"
NET_KEY = "pooled4"  # the stream label of the pooled four-family net: the replicate weights are those of the aging stage
KERNEL_FIT = "joint"
SETS = {"detail": release.DETAIL_PAIRS}
OUTPUTS = ("release_generations.csv", "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")
SHARE_COLUMNS = ("version", "pair", "side", "month", "rel_month", "observed", "predicted", "gap", "effect", "lo", "hi", "n_hits",
                 "n_hits_family", "coverage", "aging_point_id")
SHARE_FLOATS = ("observed", "predicted", "gap", "effect", "lo", "hi", "n_hits", "n_hits_family", "coverage")
GENERATION_COLUMNS = ("version", "family", "generation", "n_models", "children", "event_month", "qualifies")
STAT_NAMES = ("event_month", "effect_mean_after", "effect_mean_after_lo", "effect_mean_after_hi", "effect_at_event", "gap_mean_before",
              "gap_mean_after", "observed_mean_before", "observed_mean_after", "predicted_mean_before", "predicted_mean_after",
              "n_months_before", "n_months_after", "n_hits_after", "coverage_mean", "n_models_left_out", "children_left_out")
SIDE_COLORS = {"old": "#0072B2", "new": "#D55E00"}   # Okabe-Ito, colour-blind safe
NAN = float("nan")


# ---------------------------------------------------------------- one task
def finite_mean(values):
    """Mean of the finite values, NaN when there is none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else NAN


def left_out(net, delayed, mask):
    """[(id, children)] of the models in mask that are delayed parents, most children first (ties by id); they are in no share."""
    degree = np.bincount(net.parent, minlength=net.n_nodes)
    nodes = np.flatnonzero(np.asarray(mask, bool) & np.asarray(delayed, bool))
    return sorted(((str(net.ids[n]), int(degree[n])) for n in nodes), key=lambda row: (-row[1], row[0]))


def side_stats(version, side, result, event_month, point_id):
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
            "left_out": side["left_out"], "aging_point_id": point_id}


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
    sides = release.sides_for(net, ids, event_of, spec["pairs"], base_release=release.BASE_RELEASE)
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
        draws = (bootstrap.draw_weights(ctx, r) for r in range(reps))
        results = release.run_sides(study, run, draws)
        for side, result in zip(run, results):
            pair = release.pair_name(side["pair"])
            for i in range(release.N_REL):
                share_rows.append({"version": version, "pair": pair, "side": side["side"], "month": release.month_text(int(result["month"][i])),
                                   "rel_month": int(result["rel_month"][i]), "observed": result["observed"][i], "predicted": result["predicted"][i],
                                   "gap": result["gap"][i], "effect": result["effect"][i], "lo": result["lo"][i], "hi": result["hi"][i],
                                   "n_hits": result["n_hits"][i], "n_hits_family": result["n_hits_family"][i],
                                   "coverage": result["coverage"][i], "aging_point_id": point_id})
            stats.append(side_stats(version, side, result, release.month_text(side["event"]), point_id))
            print(f"note: {version} {pair} {side['side']}: mean effect months 0 to 6 = {result['after_mean']:.4g} "
                  f"[{result['after_lo']:.4g}, {result['after_hi']:.4g}]", flush=True)
        del study
        gc.collect()
    aging = {"aging_point_id": point_id, "aging_provisional": bool(fit["provisional"].iloc[0]), "aging_n_boot": int(fit["n_boot"].iloc[0])}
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


def number_rows(stats, auxiliary, stamps):
    """The numbers-file rows (version, family, series, name, value): the statistics of every side and the run stamps."""
    out = [("", "", "", name, value) for name, value in stamps.items()]
    for version, aging in auxiliary.items():
        out += [(version, "", "", name, value) for name, value in aging.items()]
    for row in stats:
        series = f"{row['pair']} {row['side']}"
        out += [(row["version"], row["family"], series, name, row[name]) for name in STAT_NAMES]
        out.append((row["version"], row["family"], series, "aging_point_id", row["aging_point_id"]))
    return out


# ---------------------------------------------------------------- figure
def other_releases(generations, family, event):
    """[(generation label, months relative to event)] of the family's generations with an event within six months of event, nearest last."""
    part = generations[(generations["family"] == family) & (generations["event_month"] != "")]
    out = []
    for _, row in part.iterrows():
        rel = release.month_index(row["event_month"]) - event
        if abs(rel) <= release.WINDOW_MONTHS:
            out.append((row["generation"], int(rel)))
    return out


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
            for label, rel in other_releases(generations[generations["version"] == shown], pair[0], event):
                if rel == 0:
                    continue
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


def render_note(stats, generations, pairs, versions, reps, provisional, aging):
    """The note as text (LF line ends, final newline) from the statistics and the generation table."""
    shown = "no_swarm" if "no_swarm" in versions else versions[0]
    aging_provisional = any(a["aging_provisional"] for a in aging.values())
    lines = ["# Release pulses: attachments around a new generation against what popularity and aging predict", "",
             "For the Llama 3 to 3.1 and Qwen 2 to 2.5 releases, and for the four matched base models, the share of the family's new "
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
              f"happened; read the observed next to the predicted share. A generation of few models feels the same pull to a smaller degree "
              f"(Llama 3 has five official models in the list).", ""]
    lines += left_out_section(stats[stats["version"] == shown], pairs)
    lines += ["## Other releases inside the windows", ""]
    got = False
    part = generations[generations["version"] == shown]
    for pair in pairs:
        new = part[part["generation"] == pair[2]]
        if not len(new) or not new["event_month"].iloc[0]:
            continue
        event = release.month_index(new["event_month"].iloc[0])
        near = [(label, rel) for label, rel in other_releases(part, pair[0], event) if rel != 0]
        children = {row["generation"]: int(row["children"]) for _, row in part.iterrows()}
        text = ", ".join(f"{label} ({'+' if rel > 0 else ''}{rel} months, {children[label]:,} children)" for label, rel in near)
        lines += [f"- {release.pair_name(pair)}: {text if text else 'no other release of the family has its event inside the window'}."]
        got = True
    if not got:
        lines += ["- no pair has an event on this data."]
    lines += ["", "These other releases share the family's hits in the same months, so a gap in a window can come from them as well as from the "
              "pair; they are drawn in the left panels as dotted lines.", "",
              "## What this is and is not", "",
              "The gap describes what happened in a month next to what popularity and age predict; it does not explain it. The prediction "
              "conditions on the models' realised child counts and ages, so it is not a forecast made before the release. The other nine "
              "pairs of the rule are in plan 07-11's cut list (D-13); only the two pairs above and the four matched bases are read here.", "",
              "## Inputs and status", "",
              f"The aging parameter file is {'provisional (' + str(min(a['aging_n_boot'] for a in aging.values())) + ' bootstrap replicates): its point values are final and its intervals are not' if aging_provisional else 'final'}. "
              "`results/rq2/aging_recovery.md` records that the recovery check of the curve failed in part, most clearly on the youngest "
              "age bins, so a gap in the launch month of a generation rests on the part of the curve that is least well recovered.", ""]
    lines += ["## Run", "", "`python rq2_growth/releases.py` (after plan 07-01's `rq2_growth/aging.py` has written `results/rq2/aging_params_{version}.csv`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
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
    pairs = SETS[args.pair_set]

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
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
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
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "official": official_df, "pairs": pairs})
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

    # (c) the tables, the figure and the note
    try:
        generations = generations_frame([row for v in versions for row in results[v]["gen_rows"]])
        shares = shares_frame([row for v in versions for row in results[v]["share_rows"]])
        stats = pd.DataFrame([row for v in versions for row in results[v]["stats"]])
        aging = {v: results[v]["aging"] for v in versions}
        stamps = {"n_reps": args.reps, "provisional": bool(args.provisional), "window_start": stagekit.iso(start), "window_end": stagekit.iso(end),
                  "official_md5": official_md5, "supplement_md5": supplement, "min_children": release.MIN_CHILDREN,
                  "min_months_apart": release.MIN_MONTHS_APART, "window_months": release.WINDOW_MONTHS, "last_month": release.LAST_MONTH,
                  "kernel_fit": KERNEL_FIT}
        numbers = numbers_frame([(STAGE, *row) for row in number_rows(results_stats(results, versions), aging, stamps)])
        text = render_note(stats, generations, pairs, versions, args.reps, bool(args.provisional), aging)
        fig = figure(shares, generations, pairs, versions)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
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
