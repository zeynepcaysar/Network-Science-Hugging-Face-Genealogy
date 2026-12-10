"""RQ2 FIT-05 stage: group fitness by licence, uploader type, base/instruct line and size class, within each family, pooled and in the
four matched base models (FIT-05; D-13, D-10, D-11, D-08).

Run:   python rq2_growth/fitness_groups.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                           [--rule CSV] [--groups PARQUET] [--null CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the stage calls rq2lib.fitness_real.preflight first and refuses (exit 4, nothing written) without a fitness_rule.csv that
       passes fitness_rule.check_rule, without the frozen group table whose md5 equals its sidecar's, or when fitness_null.csv differs
       from the null the rule was set from.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of
       the kernel stage through rq2lib.params, and the frozen group table rq2_growth/external/groups.parquet through
       rq2lib.outside.read_frozen (D-11: the labels are read, never re-derived; the stage reads no model record).
Steps: per version, rq2lib.fitness_real.standard_readings gives, for the pooled four-family reading and for each family (a node in two
       families is read in the first family of params.FAMILIES), the counted hits N_i, the cohort-normalised expected hits mu_i and the
       NB2 phi of the reading. A matched base model is its family reading restricted to the nodes of that base's unit
       (groups.base_masks), with the family's kernel row and phi. For every reading and one grouping variable at a time the stage
       computes rq2lib.grouppost's grid posterior of each class's fitness multiplier mu_g (relative to the average model of its reading,
       the NB2 mean of the reading's nodes; D-13 as changed on 2026-12-10) from every pool node of the class, the zero-hit nodes
       included, with an empirical-Bayes normal prior on log mu_g (tau per reading and variable), and a parent x uploader two-way
       cluster-bootstrap interval of the class's sum(w N) / sum(w mu) over the reading's own sum N / sum mu (conditional on mu_i). A
       class is called different only when both intervals exclude 1 and it has at least one hit. The columns boot_avg_lo, boot_avg_hi
       and different_avg repeat the check with the reading's ratio re-estimated in every replicate (a robustness reading).
Output: see OUTPUTS (results/rq2/, HFG_RESULTS replaces results/), written only through load.save_table, load.save_fig and
       note.write_note; floats carry 8 significant digits, no file holds a date or a time of the run, and worker results are collected
       by key and assembled in order, so a rerun gives the same bytes whatever --max-workers is.
Time:  measured on the real data (plan 06-11, 1,000 replicates, --max-workers 3, one task per version, max_tasks_per_child=1): 48 s
       (full), 37 s (no_swarm) and 39 s (quant_collapsed), about 54 s of wall time for the three tasks together plus the output
       files; peak memory per task 1.40 GB (full), 1.16 GB (no_swarm) and 1.24 GB (quant_collapsed). The robustness reading of
       2026-12-10 runs the bootstrap a second time, which adds less than the first run.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional (nothing is written); 4
       refused by the D-08 preflight (nothing is written).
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
from rq2lib import bootstrap, fitness_real, grouppost, groups, groupsfreeze, note, outside, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import iso, peak_memory_mb  # noqa: E402

STAGE = "fitness_groups"
RQ = "rq2"
VARIABLES = (("licence_class", "primary"), ("uploader_type", "primary"), ("line", "primary"), ("size_class", "primary"),
             ("size_class_active", "sensitivity"))  # (column of the frozen table, role); size_class_active is the D-10 MoE sensitivity
CLASSES = {"licence_class": groupsfreeze.LICENCE_CLASSES, "uploader_type": groupsfreeze.UPLOADER_TYPES,
           "line": groupsfreeze.LINE_CLASSES, "size_class": groupsfreeze.SIZE_CLASSES, "size_class_active": groupsfreeze.SIZE_CLASSES}
READINGS = ("pooled",) + tuple(params.FAMILIES) + tuple("base:" + label for label in params.BASE_LABELS)
OUTPUTS = ("fitness_groups.csv", "numbers_fitness_groups.csv", "fitness_groups.md", "fitness_groups.png", "fitness_groups_bases.png")
COLUMNS = ("version", "reading", "role", "variable", "variable_role", "class", "n_nodes", "n_hits", "sum_mu", "ratio_raw", "tau", "phi",
           "reading_mean", "reading_ratio", "post_mean", "post_median", "cri_lo", "cri_hi", "at_grid_edge", "boot_lo", "boot_hi", "n_boot", "n_boot_nan", "different",
           "boot_avg_lo", "boot_avg_hi", "different_avg", "groups_md5", "params_md5", "provisional")
TEXT = ("version", "reading", "role", "variable", "variable_role", "class", "groups_md5", "params_md5")
INTS = ("n_nodes", "n_hits", "n_boot", "n_boot_nan")
BOOLS = ("at_grid_edge", "different", "different_avg", "provisional")
EXIT_REFUSED = fitness_real.EXIT_REFUSED
NAN = float("nan")


def reading_role(reading):
    """pooled, family or base for a reading label."""
    return "pooled" if reading == "pooled" else ("base" if reading.startswith("base:") else "family")


# ---------------------------------------------------------------- one version (one worker process)
def class_codes(values, classes, column):
    """int codes of the class labels in values; a label outside the frozen class tuple raises ValueError."""
    codes = pd.Categorical(np.asarray(values, dtype=object), categories=list(classes)).codes.astype(np.int64)
    if (codes < 0).any():
        bad = sorted(set(np.asarray(values, dtype=object)[codes < 0].tolist()))
        raise ValueError(f"frozen group table column {column} has labels outside {list(classes)}: {bad[:5]}")
    return codes


def reading_units(inp, readings, wanted):
    """[(label, role, pool mask, estimate, phi)] for the wanted reading labels; a base is its family reading inside its unit."""
    units, masks = [], None
    for label in wanted:
        role = reading_role(label)
        if role == "base":
            masks = groups.base_masks(inp["net"]) if masks is None else masks
            tag = label.split(":", 1)[1]
            family = params.FAMILIES[params.BASE_LABELS.index(tag)]
            got = readings[family]
            pool = got["estimate"]["in_pool"] & masks[tag]
        else:
            got = readings[label]
            pool = got["estimate"]["in_pool"]
        units.append((label, role, pool, got["estimate"], got["phi"]))
    return units


def run_task(spec):
    """The FIT-05 rows of one version: readings, class codes, the grid posteriors; plus seconds and peak memory."""
    t0 = time.time()
    version = spec["version"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    net = inp["net"]
    readings = fitness_real.standard_readings(inp)
    frame = spec["groups"]
    where = pd.Index(frame["id"]).get_indexer(net.ids)
    if (where < 0).any():
        raise ValueError(f"{int((where < 0).sum()):,} of {net.n_nodes:,} nodes of {version} have no row in the frozen group table")
    codes = {column: class_codes(frame[column].to_numpy(object)[where], CLASSES[column], column) for column, _ in VARIABLES}
    rows, tables, slots = [], [], []
    for label, role, pool, est, phi in reading_units(inp, readings, spec["readings"]):
        idx = np.flatnonzero(pool)
        n, mu = est["n"][idx], est["mu"][idx]
        mean = grouppost.reading_mean(n, mu, phi)  # mu_g = 1 is the average model of the reading
        whole = float(n.sum() / mu.sum()) if mu.sum() > 0 else NAN
        lls = grouppost.group_logliks_multi(n, mu * (mean if np.isfinite(mean) else 1.0), [codes[c][idx] for c, _ in VARIABLES],
                                            [len(CLASSES[c]) for c, _ in VARIABLES], phi)
        for (column, variable_role), ll in zip(VARIABLES, lls):
            k, cls = len(CLASSES[column]), codes[column][idx]
            used = np.bincount(cls[mu > 0], minlength=k) > 0
            tau, _ = grouppost.eb_tau(ll, nonempty=used)
            n_nodes = np.bincount(cls, minlength=k)
            n_hits = np.bincount(cls, weights=n, minlength=k)
            sum_mu = np.bincount(cls, weights=mu, minlength=k)
            tables.append((idx, cls, mu, k))
            slots.append(len(rows))
            for c, name in enumerate(CLASSES[column]):
                post = (grouppost.posterior(ll[c], tau) if np.isfinite(tau) else
                        {"post_mean": NAN, "post_median": NAN, "cri_lo": NAN, "cri_hi": NAN, "at_grid_edge": False})
                if not used[c]:
                    post["at_grid_edge"] = False  # the prior was returned: no data, so no statement about the grid edge
                rows.append({"version": version, "reading": label, "role": role, "variable": column, "variable_role": variable_role,
                             "class": name, "n_nodes": int(n_nodes[c]), "n_hits": int(round(n_hits[c])), "sum_mu": float(sum_mu[c]),
                             "ratio_raw": float(n_hits[c] / sum_mu[c]) if sum_mu[c] > 0 else NAN, "tau": tau, "phi": float(phi),
                             "reading_mean": mean, "reading_ratio": whole, **post,
                             "boot_lo": NAN, "boot_hi": NAN, "boot_avg_lo": NAN, "boot_avg_hi": NAN, "n_boot": int(spec["reps"]), "n_boot_nan": int(spec["reps"]),
                             "params_md5": inp["params_md5"]})
    # the check: the unit-weight ratio of every table is the raw ratio, so the hits the bootstrap sees are the hits of the readings
    ctx = inp["ctx"]
    ones = grouppost.ratio_from_weights(ctx["hit_parent"], ctx["hit_uploader"], np.ones(net.n_nodes), np.ones(ctx["n_uploaders"]), tables)
    for slot, (_, _, _, k), ratio in zip(slots, tables, ones):
        raw = np.array([rows[slot + c]["ratio_raw"] for c in range(k)])
        if not np.allclose(ratio, raw, rtol=1e-9, atol=0, equal_nan=True):
            raise ValueError(f"{version}: the hits of the bootstrap tables do not add up to the hits of the readings")
    boot = grouppost.ratio_replicates(ctx, None, tables, spec["reps"])
    boot_avg = grouppost.ratio_replicates(ctx, None, tables, spec["reps"], relative=True)  # the same replicates, over their own average
    for slot, (_, _, _, k), draws, draws_avg in zip(slots, tables, boot, boot_avg):
        for c in range(k):
            lo, hi = grouppost.percentile_limits(draws[:, c] / rows[slot + c]["reading_ratio"])
            avg_lo, avg_hi = grouppost.percentile_limits(draws_avg[:, c])
            rows[slot + c].update(boot_lo=lo, boot_hi=hi, boot_avg_lo=avg_lo, boot_avg_hi=avg_hi,
                                  n_boot_nan=int((~np.isfinite(draws[:, c])).sum()))
    pooled = reading_units(inp, readings, ("pooled",))[0][2]
    n_moe = int((codes["size_class"][pooled] != codes["size_class_active"][pooled]).sum())  # D-10: pool nodes reclassed by params_active
    n_nodes = int(net.n_nodes)
    del inp, readings, ctx, tables, boot, boot_avg
    gc.collect()
    return {"rows": rows, "n_moe_reclassed": n_moe, "n_nodes": n_nodes, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, versions, provisional, groups_md5):
    """fitness_groups.csv as a typed frame in the order of versions, READINGS, VARIABLES and class order."""
    frame = pd.DataFrame(rows)
    for name, low, high in (("different", "boot_lo", "boot_hi"), ("different_avg", "boot_avg_lo", "boot_avg_hi")):
        frame[name] = [grouppost.different(*limits) for limits in zip(frame["cri_lo"], frame["cri_hi"], frame[low], frame[high], frame["n_hits"])]
    frame["groups_md5"] = groups_md5
    frame["provisional"] = provisional
    frame = frame[list(COLUMNS)].copy()
    classes = {column: list(CLASSES[column]) for column, _ in VARIABLES}
    order = np.lexsort([frame.apply(lambda r: classes[r["variable"]].index(r["class"]), axis=1).to_numpy(),
                        frame["variable"].map([c for c, _ in VARIABLES].index).to_numpy(),
                        frame["reading"].map(list(READINGS).index).to_numpy(), frame["version"].map(versions.index).to_numpy()])
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column in BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


# ---------------------------------------------------------------- numbers
def summary_frame(table):
    """One row per (version, reading, variable): n_nodes, n_classes_nonempty, n_different, n_edge, tau, phi, reading_mean, in table order."""
    keys = ["version", "reading", "variable"]
    rows = []
    for (version, reading, variable), part in table.groupby(keys, sort=False):
        rows.append({"version": version, "reading": reading, "variable": variable, "tau": float(part["tau"].iloc[0]),
                     "phi": float(part["phi"].iloc[0]), "reading_mean": float(part["reading_mean"].iloc[0]),
                     "n_nodes": int(part["n_nodes"].sum()),
                     "n_classes_nonempty": int((part["n_nodes"] > 0).sum()), "n_different": int(part["different"].sum()),
                     "n_edge": int(part["at_grid_edge"].sum())})
    return pd.DataFrame(rows)


def number_rows(table, summary):
    """Numbers rows: per (version, reading, variable) tau, class counts and differing classes; per class the posterior and the limits."""
    out = []
    for row in summary.to_dict("records"):
        for name in ("tau", "phi", "reading_mean", "n_nodes", "n_classes_nonempty", "n_different", "n_edge"):
            out.append((row["version"], row["reading"], row["variable"], name, row[name]))
    for row in table.to_dict("records"):
        series = f"{row['variable']}:{row['class']}"
        for name in ("n_nodes", "n_hits", "post_median", "cri_lo", "cri_hi", "boot_lo", "boot_hi"):
            out.append((row["version"], row["reading"], series, name, row[name]))
    return out


# ---------------------------------------------------------------- the figures
FIGURE_CAPTION = (
    "Fitness multiplier mu_g of each class relative to the average model of its reading (vertical line at 1). Dot: posterior median; thick "
    "bar: 95% credible interval of the empirical-Bayes gamma-Poisson model; thin bar: 95% parent x uploader two-way bootstrap interval of "
    "the class's ratio of hits to expected hits over its reading's, conditional on the expected hits. A class is called different "
    "only when both intervals exclude 1 and it has a hit. The dot counts the models of a class almost evenly, the thin bar counts them by "
    "expected hits, so a dot can lie outside its thin bar. Classes with no node are not drawn. Preliminary; consistent with, not a causal statement.")
POOLED_COLOR = "#444444"
PRIMARY = tuple(column for column, role in VARIABLES if role == "primary")


def reading_color(reading):
    if reading == "pooled":
        return POOLED_COLOR
    family = reading if reading in params.FAMILIES else params.FAMILIES[params.BASE_LABELS.index(reading.split(":", 1)[1])]
    return load.FAMILY_COLORS[family]


def reading_text(reading):
    return "pooled" if reading == "pooled" else (reading.split(":", 1)[1] + " (base)" if reading.startswith("base:") else reading)


def forest_figure(table, version, readings):
    """One panel per primary variable: per class and reading the posterior median, the credible interval (thick) and the bootstrap interval."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    part = table[table["version"] == version]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.0), squeeze=False)
    grid_low, grid_high = float(np.exp(grouppost.LOG_MU_GRID[0])), float(np.exp(grouppost.LOG_MU_GRID[-1]))
    shown_rows = part[part["variable"].isin(PRIMARY) & part["reading"].isin(readings) & (part["n_nodes"] > 0)]
    limits = np.concatenate([shown_rows[c].to_numpy(float) for c in ("cri_lo", "cri_hi", "boot_lo", "boot_hi")])
    limits = limits[np.isfinite(limits)]
    low = max(grid_low, min(0.8, float(limits.min()) / 1.15)) if len(limits) else grid_low  # the axis follows the data inside the grid
    high = min(grid_high, max(1.25, float(limits.max()) * 1.15)) if len(limits) else grid_high
    spread = 0.8 / max(len(readings), 1)
    for ax, variable in zip(axes.ravel(), PRIMARY):
        shown = [c for c in CLASSES[variable] if (part[(part["variable"] == variable) & (part["class"] == c) & part["reading"].isin(readings)]["n_nodes"] > 0).any()]
        for j, cls in enumerate(shown):
            for r, reading in enumerate(readings):
                row = part[(part["variable"] == variable) & (part["class"] == cls) & (part["reading"] == reading)]
                if row.empty or int(row["n_nodes"].iloc[0]) == 0 or not np.isfinite(row["post_median"].iloc[0]):
                    continue
                row = row.iloc[0]
                y = j + (r - (len(readings) - 1) / 2) * spread
                color = reading_color(reading)
                if np.isfinite(row["boot_lo"]) and np.isfinite(row["boot_hi"]):
                    ax.plot([np.clip(row["boot_lo"], low, high), np.clip(row["boot_hi"], low, high)], [y, y], color=color, linewidth=1.0, alpha=0.8)
                ax.plot([np.clip(row["cri_lo"], low, high), np.clip(row["cri_hi"], low, high)], [y, y], color=color, linewidth=4.0, alpha=0.45,
                        solid_capstyle="butt")
                ax.plot([np.clip(row["post_median"], low, high)], [y], marker="D" if bool(row["different"]) else "o", markersize=4.5, color=color)
        ax.axvline(1.0, color="grey", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ax.set_yticks(np.arange(len(shown)))
        ax.set_yticklabels(shown, fontsize=8)
        ax.set_ylim(len(shown) - 0.5, -0.5)
        ax.set_title(variable)
        ax.set_xlabel("fitness multiplier relative to the average model (log scale)", fontsize=8)
    handles = [Line2D([0], [0], color=reading_color(r), linewidth=4.0, alpha=0.6, label=reading_text(r)) for r in readings]
    handles.append(Line2D([0], [0], marker="D", color="#222222", linestyle="none", label="called different"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.suptitle(f"Group fitness, {version}", fontsize=11)
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6.5, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    return fig


# ---------------------------------------------------------------- the generated note
def fmt_interval(lo, mid, hi):
    return "n/a" if not np.isfinite(mid) else f"{note.g3(mid)} [{note.g3(lo)}, {note.g3(hi)}]"


def class_phrase(row):
    """'class (nodes, median [credible], bootstrap [lo, hi])' of one table row, with a remark when the intervals lie on opposite sides of 1."""
    boot = "no bootstrap" if not np.isfinite(row["boot_lo"]) else f"bootstrap [{note.g3(row['boot_lo'])}, {note.g3(row['boot_hi'])}]"
    opposite = (row["cri_lo"] > 1 and row["boot_hi"] < 1) or (row["cri_hi"] < 1 and row["boot_lo"] > 1)
    return (f"{row['class']} ({note.count(row['n_nodes'])} nodes, {fmt_interval(row['cri_lo'], row['post_median'], row['cri_hi'])}, {boot}" +
            ("; the two intervals disagree on the direction" if opposite else "") + ")")


def call_phrase(row):
    """'variable class (...)' of one table row, with the sensitivity variable marked."""
    return f"{row['variable']}{' (sensitivity)' if row['variable_role'] == 'sensitivity' else ''} {class_phrase(row)}"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: table, summary, moe (per version), versions, reps, provisional and stamps."""
    table, summary, versions = ctx["table"], ctx["summary"], ctx["versions"]
    head = "no_swarm" if "no_swarm" in versions else versions[0]
    provisional = bool(table["provisional"].any())
    pooled_head = table[(table["version"] == head) & (table["reading"] == "pooled") & (table["variable_role"] == "primary")]
    called = pooled_head[pooled_head["different"]]
    head_mean = float(pooled_head["reading_mean"].iloc[0])
    unknown = {v: int(table[(table["version"] == v) & (table["reading"] == "pooled") & (table["variable"] == "line") &
                            (table["class"] == "unknown")]["n_nodes"].iloc[0]) for v in versions}
    lines = ["# Group fitness (FIT-05): licence, uploader type, base/instruct line and size class", "",
             "Fitness multiplier of groups of models, relative to the average model of the same reading, within each family, pooled over the "
             "four families and in the four matched base models, on every network version. Generated by `rq2_growth/fitness_groups.py` from the frozen v1 data "
             "and the frozen group table. All fitness numbers are preliminary until the checkpoint-2 pack is final, and every statement here is "
             "what the data are consistent with, not a causal claim." +
             (" This run is provisional (a subset of the versions or fewer replicates)." if provisional else ""), "",
             f"![Group fitness, {head}](fitness_groups.png)", "", "![Group fitness in the four matched base models](fitness_groups_bases.png)", "",
             "## Headline", "",
             f"**{head}, pooled four-family reading, primary variables:** {len(called)} of {int((pooled_head['n_nodes'] > 0).sum())} non-empty "
             f"classes {'is' if len(called) == 1 else 'are'} called different from the average model of the reading, which needs both the credible interval and the bootstrap "
             "interval to exclude 1." + ("" if called.empty else " Called different: " + "; ".join(call_phrase(r) for r in called.to_dict("records")) +
                               f". The robustness reading below keeps {int(called['different_avg'].sum())} of these calls."),
             "", "Per variable, pooled reading, " + head + " (nodes in the pool, posterior median [95% credible interval], bootstrap interval, different):", ""]
    for variable in PRIMARY:
        lines += [f"**{variable}**", "", "| class | nodes | hits | ratio of hits to expected hits | median [credible interval] | bootstrap interval | different |",
                  "|---|---:|---:|---:|---|---|---|"]
        for row in pooled_head[pooled_head["variable"] == variable].to_dict("records"):
            boot = "n/a" if not np.isfinite(row["boot_lo"]) else f"[{note.g3(row['boot_lo'])}, {note.g3(row['boot_hi'])}]"
            ratio = "n/a" if not np.isfinite(row["ratio_raw"]) else note.g3(row["ratio_raw"])
            lines.append(f"| {row['class']} | {note.count(row['n_nodes'])} | {note.count(row['n_hits'])} | {ratio} | "
                         f"{fmt_interval(row['cri_lo'], row['post_median'], row['cri_hi'])} | {boot} | {'yes' if row['different'] else 'no'} |")
        lines.append("")
    lines += ["## Method", "",
              "- mu_g is the fitness multiplier of a class of nodes relative to the average model of its reading: 1 means that the class gets "
              "as many hits, given its degrees and months, as the average model of the same reading.",
              "- The average model is the one multiplier of the kernel's expected hits that fits all nodes of the reading best under the "
              "model described next (column `reading_mean`; " + note.g3(head_mean) + f" for {head}, pooled). It is not the plain ratio of hits to "
              "expected hits, which the cohort normalisation fixes at 1 for a whole reading: that ratio is set by the few nodes that hold many "
              "expected hits, and the model counts the nodes more evenly.",
              "- **This reference was changed after the first results were seen** (decision of 2026-12-10). The first version, in commit "
              "`e6fc7e8`, compared every class with the plain ratio of 1, so nearly every class read as below average, the average ones included. "
              "Three things changed together: the prior and the posterior are centred on the average model; the bootstrap ratio is divided by the "
              "plain ratio of the whole reading, which is 1 except in the matched base models, so the pooled and family bootstrap intervals "
              "are those of the first version; and a class with no hits is never called different. The group table, the "
              "model, the tau grid and the rule of two intervals are as before. The fitness verdict (D-08) does not use group fitness.",
              "- Model (D-13): each node's hits N_i follow the gamma-Poisson model with expected hits mu_g x mu_i, where mu_i is the node's "
              "cohort-normalised expected hits from the kernel row of its reading and the node fitness is gamma distributed around mu_g with "
              "shape 1 / phi, phi being the reading's overdispersion. In its marginal form this is the negative binomial (NB2) likelihood used "
              "here, so the spread between nodes widens each group's interval. D-13's shrinkage toward the mean is a normal prior on "
              "log mu_g centred at log 1, the average model, with standard deviation tau; tau is chosen per reading and variable by empirical Bayes (the value of "
              f"a grid of {len(grouppost.TAU_GRID)} that maximises the summed log marginal likelihood of the variable's classes). The posterior of "
              f"mu_g is computed exactly on a fixed grid of {len(grouppost.LOG_MU_GRID)} log-spaced points from 0.05 to 20; the credible interval "
              "is the 2.5 and 97.5 percent posterior quantiles. A class with no node returns the prior.",
              "- Every pool node of a class enters, the nodes with no hit included; nodes are not selected on their hit count, because that would "
              "bias mu_g upward. One grouping variable at a time; there is no joint model.",
              f"- Check: a parent x uploader two-way cluster bootstrap with {ctx['reps']:,} replicates (Poisson(1) weights per parent node and per "
              "uploader, as in the kernel stages) of the ratio of weighted hits to weighted expected hits per class, divided by the observed "
              "ratio of the whole reading. It is conditional on the expected hits mu_i: the kernel row, the month factors and the cohort normalisers are not re-estimated inside a replicate. "
              "The limits are the 2.5 and 97.5 percent percentiles of the replicates.",
              "- A class is called different only when both intervals exclude 1. A class with no node, or with an interval limit that is not "
              "finite, is never called different, and a class with no hits is never called different (its bootstrap interval is the single "
              "point 0, which says nothing about it). A class counts as at the grid edge when the posterior holds more than 0.1% of its mass in "
              "the outer five grid points on either side, so its interval is cut by the grid.",
              "- Reading the two intervals. The credible interval is a statement about mu_g under the model, in which the node i counts by "
              "1 / (1 + phi m_i); the bootstrap interval is about the plain ratio, in which a node counts by its expected hits. Both are read "
              "against the same reading's average, but they can still differ for one class, and a posterior median can lie outside the bootstrap "
              "interval: a class whose models with few expected hits are the fit ones reads higher by the model than by the plain ratio. The credible interval does not model the clustering of "
              "hits on parents and uploaders and takes the average model as known, so it is narrower than the bootstrap interval; the rule of two "
              "intervals is the guard against reading either alone.",
              "- Fitness itself stays official-blind (FIT-01). The official uploader enters here only as the uploader-type class `official` "
              "(FIT-05), after the node fitness exists; the group table was frozen before any fitness number was computed (D-11).", "",
              "## Classes", "",
              "- licence_class: permissive, family, non_commercial, none, rest (the literal D-10 lists: cc-by-sa, cc-by-nd, cc0, unlicense and "
              "openrail are in rest). Compared within family, because the restrictive licences nearly coincide with family.",
              "- uploader_type: official, quantiser, bulk, regular, single, the type of the node's author as counted on the full network.",
              "- line: base, instruct, other, mixed, unknown. `other` holds the nodes whose nearest official ancestor is an official guard, "
              "embedding, reranker, image, speech or similar release, or a Qwen3.x release without a -Base name; `unknown` holds the nodes "
              "with no official ancestor and is not a base or instruct reading (in the pooled reading it has " +
              ", ".join(f"{note.count(unknown[v])} nodes in {v}" for v in versions) + "); `mixed` is a merge of both lines or an "
              "equally near pair.",
              "- size_class: <1B, 1-3B, 3-9B, 9-20B, 20-40B, >=40B on total parameters, unknown without a count. Mixture-of-experts models are "
              "classed by their total parameters.", ""]
    lines += ["## Mixture-of-experts sensitivity", "",
              "size_class_active reclasses the mixture-of-experts models that have an active parameter count by that count. It is a "
              "sensitivity row, labelled so in the table, never the primary reading. Pool nodes reclassed (their size_class_active differs "
              "from size_class), pooled reading:", ""]
    for version in versions:
        part = table[(table["version"] == version) & (table["reading"] == "pooled")]
        prim = part[part["variable"] == "size_class"].set_index("class")["different"]
        sens = part[part["variable"] == "size_class_active"].set_index("class")["different"]
        changed = [c for c in CLASSES["size_class"] if bool(prim[c]) != bool(sens[c])]
        lines.append(f"- {version}: {note.count(ctx['moe'][version])} nodes reclassed; classes whose call changes between size_class and "
                     f"size_class_active: {', '.join(changed) if changed else 'none'}.")
    lines += ["", "## Robustness of the calls", "",
              "The bootstrap check takes the average of the reading as a fixed number. Here the reading's ratio is re-estimated in every replicate, so "
              "the sampling noise of the average itself enters as well (columns `boot_avg_lo`, `boot_avg_hi` and `different_avg`). This is a "
              "robustness reading added with the change of 2026-12-10, not the call. Calls of the primary variables that it removes or adds:", ""]
    for version in versions:
        part = table[(table["version"] == version) & (table["variable_role"] == "primary")]
        gone, new = part[part["different"] & ~part["different_avg"]], part[~part["different"] & part["different_avg"]]
        texts = []
        for label, rows_ in (("removes", gone), ("adds", new)):
            names = "; ".join(f"{r['reading']} {r['variable']} {r['class']} [{note.g3(r['boot_avg_lo'])}, {note.g3(r['boot_avg_hi'])}]"
                              for r in rows_.to_dict("records"))
            texts.append(f"{label} {names if names else 'none'}")
        lines.append(f"- {version}: {'. It '.join(texts)}.")
    lines += ["", "## Matched base models", "",
              "The four matched base models (" + ", ".join(params.BASE_LABELS) + ") are the family reading restricted to the nodes of the unit "
              "of the base and its paired instruct model, with the family's kernel row and phi. Classes called different per base and version "
              "are in the sections below; the nodes and hits of each base are in the table `fitness_groups.csv`.", ""]
    for version in versions:
        part = table[table["version"] == version]
        lines += [f"## {version}", "", "| reading | variable | nodes | non-empty classes | different | at grid edge | tau | phi | average model |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in summary[summary["version"] == version].to_dict("records"):
            lines.append(f"| {row['reading']} | {row['variable']} | {note.count(row['n_nodes'])} | {row['n_classes_nonempty']} | "
                         f"{row['n_different']} | {row['n_edge']} | {note.g3(row['tau']) if np.isfinite(row['tau']) else 'n/a'} | {note.g3(row['phi'])} | "
                         f"{note.g3(row['reading_mean']) if np.isfinite(row['reading_mean']) else 'n/a'} |")
        lines.append("")
        diff = part[part["different"]]
        lines.append("Classes called different (both intervals exclude 1): " + ("none." if diff.empty else ""))
        for reading in READINGS:
            mine = diff[diff["reading"] == reading]
            if len(mine):
                lines.append(f"- {reading}: " + "; ".join(call_phrase(r) for r in mine.to_dict("records")) + ".")
        edge = part[part["at_grid_edge"]]
        lines += ["", f"Classes at the grid edge: {'none' if edge.empty else str(len(edge))}." +
                  ("" if edge.empty else " " + "; ".join(f"{r['reading']} {r['variable']}:{r['class']}" for r in edge.head(30).to_dict('records')) +
                   (f"; and {len(edge) - 30} more" if len(edge) > 30 else "") + "."),
                  f"Classes with no node (the prior is returned): {int((part['n_nodes'] == 0).sum())} of {len(part)} class rows.", ""]
    lines += ["## Inputs", "",
              f"- Pre-registration (D-08): rule table md5 `{ctx['stamps']['rule_md5']}`, null md5 `{ctx['stamps']['null_md5']}`, group table md5 "
              f"`{ctx['stamps']['groups_md5']}`.",
              f"- Window: {ctx['stamps']['window_start']} to {ctx['stamps']['window_end']} (UTC); {ctx['reps']:,} bootstrap replicates "
              f"(streams ('kernel_boot', version, '{fitness_real.NET_KEY}', r)).",
              f"- Run state: {'provisional' if provisional else 'final (provisional: False)'}.", "", "## Run", "",
              "`python rq2_growth/fitness_groups.py --max-workers 3` (after the rule table, the null and the group table are committed).", ""]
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

    # (b) the frozen group table (md5-checked) and the window
    try:
        groups_df, groups_md5 = outside.read_frozen(fitness_real.GROUPS_PARQUET if args.groups is None else args.groups,
                                                    groupsfreeze.GROUP_COLUMNS)
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if groups_md5 != pre["groups_md5"]:
        print("error: the group table changed between the preflight and the read", file=sys.stderr)
        return 1
    needed = ["id"] + [column for column, _ in VARIABLES]
    spec_groups = groups_df[needed].copy()

    # (c) one task per version; results are collected by key and assembled in order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "groups": spec_groups,
                                             "readings": READINGS}) for v in versions}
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

    # (d) the table, the numbers, the figures and the note
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, bool(args.provisional), groups_md5)
    summary = summary_frame(table)
    stamps = {"rule_md5": pre["rule_md5"], "null_md5": pre["null_md5"], "groups_md5": groups_md5, "window_start": iso(start), "window_end": iso(end)}
    rows = [("", "", "", name, value) for name, value in (
        ("reps", args.reps), ("provisional", bool(args.provisional)), ("n_grid_points", len(grouppost.LOG_MU_GRID)),
        ("n_tau_values", len(grouppost.TAU_GRID)), ("window_start", stamps["window_start"]), ("window_end", stamps["window_end"]),
        ("rule_md5", pre["rule_md5"]), ("null_md5", pre["null_md5"]), ("groups_md5", groups_md5))]
    for v in versions:
        rows += [(v, "", "", "n_nodes", results[v]["n_nodes"]), (v, "", "", "n_moe_reclassed", results[v]["n_moe_reclassed"])]
    rows += number_rows(table, summary)
    numbers_df = numbers_frame([(STAGE, *row) for row in rows])
    head = "no_swarm" if "no_swarm" in versions else versions[0]
    print(f"wrote {load.save_table(table, 'fitness_groups', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_fitness_groups', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(forest_figure(table, head, ('pooled',) + tuple(params.FAMILIES)), 'fitness_groups', RQ)}")
    print(f"wrote {load.save_fig(forest_figure(table, head, tuple('base:' + b for b in params.BASE_LABELS)), 'fitness_groups_bases', RQ)}")
    ctx = {"table": table, "summary": summary, "versions": versions, "reps": args.reps, "stamps": stamps,
           "moe": {v: results[v]["n_moe_reclassed"] for v in versions}}
    print(f"wrote {note.write_note(render_note(ctx), load.results_dir(RQ) / 'fitness_groups.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
