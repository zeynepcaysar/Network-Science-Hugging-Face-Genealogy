"""RQ2 young-share and first-mover stage: how much of the new attention goes to recently uploaded models, and whether being early goes
together with being big, on the three network versions, next to networks grown without aging (AGE-02 young-share part, AGE-03; D-04,
D-08, D-09, D-15).

Run:   python rq2_growth/first_movers.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--max-workers 8] [--provisional]
       A --versions subset or fewer than 20 seeds need --provisional (the run then says so in numbers_first_movers.csv and writes no note);
       without it the run exits 2 and writes nothing. --seeds 0 runs the real network only. Needs results/rq2/params_{version}.csv
       and fitness_params_{version}.csv for the control networks (not for --seeds 0).
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec): per version the pooled
       four-family network, replayed over the window of the headline stages (rq2lib.fitness_real.window). The controls read the primary
       kernel row of params_{version}.csv (the offset a) and the pooled row of fitness_params_{version}.csv (the lognormal sigma).
Steps: (1) Young share (D-08): per month from 2024-01 to 2026-10, the share of counted hits whose parent entered the pool strictly less
       than 90 days (headline), 30 and 365 days before the child; the real network and four networks without aging (M0, M1, M2_measured,
       gamma; rq2lib.control_nets, seeds 701 to 720) are read with the same function on the same counted hits. (2) First movers (D-09):
       per upload month (month of the pool entry) the mean final children and the mean children in the model's first 12 months (models
       at least 12 months old at the window end), for the real network and the popularity-only networks M1 only; the Spearman
       correlation of upload month with both counts among models with at least one such child, and the share of the 20 models with
       most final children (all models, ties by node index) by upload year, those without an upload month in a row of their own. (3) The 20 models with most final children: their cumulative children k_i(t) by month.
       (4) The four matched base models: upload month, final children, rank, months in the monthly top 20 both ways, first-year children.
       A control row carries the median over the seeds and the 2.5% and 97.5% percentiles. Delayed parents (undated, or dated after
       their first child) have no upload month and are left out of the monthly means and the correlations; their number is
       reported, and a delayed parent among the 20 models with most children stays in the list, in a row of its own.
Output (results/rq2/, HFG_RESULTS replaces results/): hub_young.csv (version, network, days, month, share, lo, hi, n_seeds),
       hub_first_movers.csv (version, network, upload_month, n_models, mean_final_children, mean_first_year_children and their bands
       final_lo, final_hi, first_year_lo, first_year_hi, n_seeds; network is real or M1), hub_trajectories.csv (version, id,
       upload_month, month, children), hub_bases.csv, numbers_first_movers.csv, hub_young.png, hub_first_movers.png,
       hub_trajectories.png and first_movers.md (a complete run only: all versions, 20 seeds). Written only through load.save_table,
       load.save_fig and note.write_note with 8 significant digits; no file holds a date or time of the run, and results are collected
       by key and assembled in a fixed order, so a rerun gives the same bytes whatever --max-workers is. A failed task or input stops
       the run before anything is written. The files of plan 07-02 (hub_turnover.csv and the other hub files) are never touched.
Coverage: three versions x three age limits x 34 months on the real network and four controls; first movers on the real network and M1;
       the four matched base models on all three versions.
Held-out data (D-15): young share and first movers are read on the real network and on networks without aging only; rq2lib.turnover
       refuses a network grown with aging (rq2lib.heldout), and the note declares which held-out statistics were seen.
Runtime and memory: one task per version for the real network and one per (version, control, chunk of 5 seeds): a control network takes
       a few seconds to grow and replay, about 1.5 GB per worker; --max-workers 8 is a few minutes.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad argument.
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
from rq2lib import control_nets, events, fitness_real, groups, heldout, note, params, rankcorr, turnover  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import number_of, peak_memory_mb  # noqa: E402

STAGE = "first_movers"
RQ = "rq2"
REAL = "real"
NETWORKS = (REAL,) + control_nets.CONTROLS
MOVER_NETWORKS = (REAL, control_nets.POPULARITY_ONLY)  # D-09: the first-mover comparison uses the popularity-only networks only
SEEDS_PER_TASK = 5  # seeds of one control grown in one worker process
BAND = (2.5, 97.5)  # the percentiles of the seeds that a control row carries
RECENT_MONTHS = 12  # the young share of the last (and of the first) 12 months of the window is one number per network
OUTPUTS = ("hub_young.csv", "hub_first_movers.csv", "hub_trajectories.csv", "hub_bases.csv", "numbers_first_movers.csv", "hub_young.png",
           "hub_first_movers.png", "hub_trajectories.png", "first_movers.md")
YOUNG_COLUMNS = ("version", "network", "days", "month", "share", "lo", "hi", "n_seeds")
MOVER_COLUMNS = ("version", "network", "upload_month", "n_models", "mean_final_children", "mean_first_year_children", "final_lo",
                 "final_hi", "first_year_lo", "first_year_hi", "n_seeds")
TRAJECTORY_COLUMNS = ("version", "id", "upload_month", "month", "children")
BASE_COLUMNS = ("version", "base", "upload_month", "children", "rank", "months_in_top_new", "months_in_top_total", "first_year_children")
MOVER_SCALARS = ("spearman_final_children", "spearman_first_year_children", "n_with_child", "n_with_first_year_child")


# ---------------------------------------------------------------- summaries of one network
def pooled(got, window):
    """Share of the hits of the months `window` (a slice) that go to young parents; NaN without hits."""
    hits = int(got["hits"][window].sum())
    return float(got["young"][window].sum() / hits) if hits else float("nan")


def young_summary(net, rep):
    """{days: {"share": per month, "early": pooled first 12 months, "recent": pooled last 12 months}} of one network at the three limits."""
    months = turnover.window_months()
    out = {}
    for days in turnover.YOUNG_DAYS:
        got = turnover.young_share_by_month(net, rep, months, days)
        out[days] = {"share": got["share"], "early": pooled(got, slice(None, RECENT_MONTHS)), "recent": pooled(got, slice(-RECENT_MONTHS, None))}
    return out


def spearman(x, y):
    """Spearman correlation of two arrays (average ranks); NaN with fewer than 3 pairs or a constant variable."""
    if len(x) < 3:
        return float("nan")
    rx, ry = rankcorr.ranks(x), rankcorr.ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def top_models(net, frame, end):
    """(final_all, top, upload): the children dated before `end` of every node, the 20 nodes with most (ties by node index) and their
    upload months (-1 for a node without one, a delayed parent). `frame` is turnover.first_movers of the same net."""
    final_all = np.bincount(net.parent[net.t < end], minlength=net.n_nodes)
    top = np.lexsort((np.arange(net.n_nodes), -final_all))[:turnover.TOP]
    nodes = frame["node"].to_numpy(np.int64)
    upload = np.full(len(top), -1, np.int64)
    if len(nodes):
        pos = np.minimum(np.searchsorted(nodes, top), len(nodes) - 1)
        known = nodes[pos] == top
        upload[known] = frame["upload_month"].to_numpy(np.int64)[pos[known]]
    return final_all, top, upload


def mover_summary(frame, top_upload):
    """The numbers of one network that the first-mover tables need, from turnover.first_movers: per upload month the models, the sum of
    their final children, the models old enough for the first year and the sum of their first-year children; the Spearman correlations
    of upload month with both counts among models with at least one such child; the number of the 20 models with most final children
    (top_upload: their upload months, -1 for none) in each upload year, under year 0 for those without an upload month."""
    month = frame["upload_month"].to_numpy(np.int64)
    final = frame["final_children"].to_numpy(np.float64)
    first = frame["first_year_children"].to_numpy(np.float64)
    top_years = {}
    for u in np.asarray(top_upload, np.int64):
        year = int(1970 + u // 12) if u >= 0 else 0
        top_years[year] = top_years.get(year, 0) + 1
    if not len(month):
        return {"month0": 0, "n": np.zeros(0), "sum_final": np.zeros(0), "n_first": np.zeros(0), "sum_first": np.zeros(0),
                "top_years": top_years, **{name: float("nan") for name in MOVER_SCALARS}}
    month0 = int(month.min())
    slot = month - month0
    size = int(slot.max()) + 1
    old = np.isfinite(first)
    has, has_first = final > 0, old & (first > 0)
    return {"month0": month0, "n": np.bincount(slot, minlength=size).astype(float),
            "sum_final": np.bincount(slot, weights=final, minlength=size),
            "n_first": np.bincount(slot[old], minlength=size).astype(float),
            "sum_first": np.bincount(slot[old], weights=first[old], minlength=size),
            "spearman_final_children": spearman(month[has], final[has]),
            "spearman_first_year_children": spearman(month[has_first], first[has_first]),
            "n_with_child": float(has.sum()), "n_with_first_year_child": float(has_first.sum()),
            "top_years": top_years}


def base_rows(net, version, frame, final_all, end):
    """The rows of hub_bases.csv of one version: the four matched base models. A base model that is not in the network stops the run."""
    ids = np.array([base for _, base, _ in groups.BASE_PAIRS], dtype=object)
    index = net.index_of(ids)
    missing = [str(i) for i, ix in zip(ids, index) if ix < 0]
    if missing:
        raise ValueError(f"matched base models not in the network: {missing}")
    months_in = {}
    for mode in turnover.MODES:
        nodes, spent = turnover.turnover_of(net, mode)["in_top"]
        months_in[mode] = dict(zip(nodes.tolist(), spent.tolist()))
    where = {int(n): i for i, n in enumerate(frame["node"].to_numpy())}
    order = np.arange(net.n_nodes)
    rows = []
    for (label, _, _), node in zip(groups.BASE_PAIRS, index):
        node = int(node)
        count = final_all[node]
        rank = 1 + int((final_all > count).sum()) + int(((final_all == count) & (order < node)).sum())
        row = frame.iloc[where[node]] if node in where else None
        rows.append({"version": version, "base": label, "upload_month": "" if row is None else turnover.month_label(row["upload_month"]),
                     "children": int(count), "rank": rank, "months_in_top_new": int(months_in["new"].get(node, 0)),
                     "months_in_top_total": int(months_in["total"].get(node, 0)),
                     "first_year_children": float("nan") if row is None else float(row["first_year_children"])})
    return rows


# ---------------------------------------------------------------- tasks (one worker process each)
def real_task(spec):
    """One version: the real pooled four-family network. Keys: young, movers, counts, trajectories (rows), bases (rows)."""
    version, start, end = spec["version"], spec["start"], spec["end"]
    net = load.load_net(version, families=params.FAMILIES)
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges", flush=True)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    frame = turnover.first_movers(net, rep, end)
    final_all, top, upload = top_models(net, frame, end)
    known = upload >= 0
    months = turnover.window_months(turnover.month_label(upload[known].min() if known.any() else turnover.month_index(turnover.FIRST_MONTH)),
                                    turnover.LAST_MONTH)
    k_t = turnover.trajectories(net, top, months)
    trajectories = [{"version": version, "id": str(net.ids[node]), "upload_month": turnover.month_label(upload[i]) if known[i] else "",
                     "month": turnover.month_label(month), "children": int(k_t[i, j])}
                    for i, node in enumerate(top) for j, month in enumerate(months)]
    return {"young": young_summary(net, rep), "movers": mover_summary(frame, upload), "trajectories": trajectories,
            "bases": base_rows(net, version, frame, final_all, end),
            "top_without": [(rank, str(net.ids[node])) for rank, node, ok in zip(range(1, len(top) + 1), top, known) if not ok],
            "counts": {"n_models": len(frame), "n_delayed_left_out": frame.attrs["n_delayed"], "n_undated_left_out": frame.attrs["n_undated"],
                       "top20_without_upload_month": int((~known).sum())}}


def control_task(spec):
    """One control of one version for a chunk of seeds, each grown on the version's arrival schedule and replayed in the real window.

    Keys: runs, a list in seed order of {"seed", "young"} plus "movers" for the popularity-only control.
    """
    version, name = spec["version"], spec["name"]
    net = load.load_net(version, families=params.FAMILIES)
    schedule = load.arrivals_like(net)
    del net
    runs = []
    for seed in spec["seeds"]:
        sim = control_nets.simulate_control(schedule, name, version, seed, settings=spec["settings"])
        rep = events.replay(sim, spec["start"], spec["end"])
        run = {"seed": seed, "young": young_summary(sim, rep)}
        if name == control_nets.POPULARITY_ONLY:
            frame = turnover.first_movers(sim, rep, spec["end"])
            run["movers"] = mover_summary(frame, top_models(sim, frame, spec["end"])[2])
        runs.append(run)
        del sim, rep
        gc.collect()
    return {"runs": runs}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = {"real": real_task, "control": control_task}[spec["kind"]](spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = peak_memory_mb()
    return out


# ---------------------------------------------------------------- aggregation over seeds
def median_of(values):
    """Median of the finite values, NaN when there is none."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float("nan")


def band_of(values):
    """(lo, hi): the BAND percentiles of the finite values, NaN when there is none."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, BAND)
    return float(lo), float(hi)


def centre_and_band(matrix, network):
    """Per column of a (seeds x months) matrix: the median and its band; the band is NaN for the real network (one run)."""
    centre = np.array([median_of(matrix[:, j]) for j in range(matrix.shape[1])])
    if network == REAL:
        return centre, np.full(len(centre), np.nan), np.full(len(centre), np.nan)
    bands = np.array([band_of(matrix[:, j]) for j in range(matrix.shape[1])]).reshape(-1, 2)
    return centre, bands[:, 0], bands[:, 1]


def merge_movers(summaries):
    """The per-seed mover summaries on one grid of upload months: dict with month0, n, mean_final, mean_first (seeds x months), summaries."""
    full = [s for s in summaries if len(s["n"])]
    if not full:
        return {"month0": 0, "n": np.zeros((len(summaries), 0)), "mean_final": np.zeros((len(summaries), 0)),
                "mean_first": np.zeros((len(summaries), 0)), "summaries": summaries}
    lo = min(s["month0"] for s in full)
    size = max(s["month0"] + len(s["n"]) for s in full) - lo

    def grid(key):
        out = np.zeros((len(summaries), size))
        for i, s in enumerate(summaries):
            out[i, s["month0"] - lo:s["month0"] - lo + len(s[key])] = s[key]
        return out

    n, n_first = grid("n"), grid("n_first")
    mean_final = np.where(n > 0, grid("sum_final") / np.maximum(n, 1), np.nan)
    mean_first = np.where(n_first > 0, grid("sum_first") / np.maximum(n_first, 1), np.nan)
    return {"month0": lo, "n": n, "mean_final": mean_final, "mean_first": mean_first, "summaries": summaries}


# ---------------------------------------------------------------- tables
def young_rows(version, network, days, matrix):
    """The hub_young.csv rows of one (version, network, limit): one per month of the window."""
    months = turnover.window_months()
    centre, lo, hi = centre_and_band(matrix, network)
    return [{"version": version, "network": network, "days": days, "month": turnover.month_label(m), "share": centre[j], "lo": lo[j],
             "hi": hi[j], "n_seeds": matrix.shape[0]} for j, m in enumerate(months)]


def mover_rows(version, network, merged):
    """The hub_first_movers.csv rows of one (version, network): one per upload month that has models."""
    n_centre, _, _ = centre_and_band(merged["n"], network)
    final, final_lo, final_hi = centre_and_band(merged["mean_final"], network)
    first, first_lo, first_hi = centre_and_band(merged["mean_first"], network)
    return [{"version": version, "network": network, "upload_month": turnover.month_label(merged["month0"] + j), "n_models": n_centre[j],
             "mean_final_children": final[j], "mean_first_year_children": first[j], "final_lo": final_lo[j], "final_hi": final_hi[j],
             "first_year_lo": first_lo[j], "first_year_hi": first_hi[j], "n_seeds": merged["n"].shape[0]}
            for j in range(merged["n"].shape[1]) if n_centre[j] > 0]


def typed(rows, columns, text=(), ints=(), floats=()):
    """A table as a typed frame in the order of columns, floats rounded to the 8 digits that are written."""
    frame = pd.DataFrame(rows, columns=list(columns))
    for column in text:
        frame[column] = frame[column].astype(str)
    for column in ints:
        frame[column] = pd.to_numeric(frame[column]).round().astype("Int64")
    for column in floats:
        frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def young_numbers(version, network, runs):
    """Numbers of the young share of one (version, network): the first and last 12 months at every limit; a control adds its band."""
    out = []
    for days in turnover.YOUNG_DAYS:
        for name in ("early", "recent"):
            values = [run[days][name] for run in runs]
            out.append((version, network, f"{days}d", f"young_share_{name}", median_of(values)))
            if network != REAL:
                lo, hi = band_of(values)
                out += [(version, network, f"{days}d", f"young_share_{name}_lo", lo), (version, network, f"{days}d", f"young_share_{name}_hi", hi)]
    return out


def mover_numbers(version, network, merged, first_year):
    """Numbers of the first movers of one (version, network): the correlations, the model counts and the top-20 share by upload year
    (every year from first_year to the last year of the window)."""
    summaries = merged["summaries"]
    out = []
    for name in MOVER_SCALARS:
        values = [s[name] for s in summaries]
        out.append((version, network, "", name, median_of(values)))
        if network != REAL:
            lo, hi = band_of(values)
            out += [(version, network, "", name + "_lo", lo), (version, network, "", name + "_hi", hi)]
    for year in [*range(first_year, int(turnover.LAST_MONTH[:4]) + 1), 0]:  # year 0: the models without an upload month
        values = [s["top_years"].get(year, 0) / turnover.TOP for s in summaries]
        series = str(year) if year else "none"
        out.append((version, network, series, "top20_share_upload_year", median_of(values)))
        if network == REAL and year:
            out.append((version, network, series, "upload_year", year))  # the row label of the note's table is a number of the file too
        if network != REAL:
            lo, hi = band_of(values)
            out += [(version, network, series, "top20_share_upload_year_lo", lo), (version, network, series, "top20_share_upload_year_hi", hi)]
    return out


# ---------------------------------------------------------------- the figures
CONTROL_COLORS = {"M0": "#E69F00", "M1": "#56B4E9", "M2_measured": "#009E73", "gamma": "#CC79A7"}  # Okabe-Ito, colour-blind safe
CONTROL_LINES = {"M0": ":", "M1": "--", "M2_measured": "-.", "gamma": (0, (3, 1, 1, 1))}
YEAR_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")  # one per upload year of a top-20 model
YOUNG_CAPTION = (
    "Share of the counted hits (new links) in each month that go to a parent which entered the pool less than 90 days (top row, the "
    "headline), 30 days (middle) or 365 days (bottom) before the child, four families pooled, January 2024 to October 2026. Black: the "
    "real network. Lines and bands: the median and the central 95% of the seeds of four networks grown without aging on the same "
    "arrival schedule (M0 uniform, M1 popularity only, M2_measured popularity plus fitness, gamma fitness only). A gap is a month "
    "without hits.")
MOVER_CAPTION = (
    "Mean children per model by the month it was uploaded (the month of its pool entry), four families pooled, delayed parents left out. "
    "Top row: final children, the children dated before the end of the window; late models have had less time, and this row does not "
    "correct for that. Bottom row: children in each model's first 12 months, for models at least 12 months old at the end of the window "
    "(equal-age). Black: the real network. Dashed line and band: the median and central 95% of the seeds of M1, networks grown by "
    "popularity only on the same arrival schedule. Means include models without children.")
TRAJECTORY_CAPTION = (
    "Cumulative children k_i(t) at the end of each month of the 20 models with most children at the end of the window (ties by node "
    "index), four families pooled. Colour: the year the model was uploaded; dashed grey: a model without an upload month (a delayed parent). A "
    "model has no line before its first child.")


def year_ticks(ax, first_month, last_month):
    """January ticks labelled by year on an axis of month numbers, the ones inside first_month to last_month."""
    years = [y for y in range(int(first_month[:4]), int(last_month[:4]) + 1)
             if first_month <= f"{y}-01" <= last_month or y == int(first_month[:4]) and first_month.endswith("-01")]
    ax.set_xticks([turnover.month_index(f"{y}-01") for y in years])
    ax.set_xticklabels([str(y) for y in years])


def young_figure(table, versions):
    """One panel per version (columns) and age limit (rows, the headline first): the real young share and the control bands."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(turnover.YOUNG_DAYS), len(versions), sharex=True, sharey="row",
                             figsize=(4.4 * len(versions) + 0.8, 2.9 * len(turnover.YOUNG_DAYS) + 1.0), squeeze=False)
    for r, days in enumerate(turnover.YOUNG_DAYS):
        for c, version in enumerate(versions):
            ax = axes[r][c]
            for network in NETWORKS:
                rows = table[(table["version"] == version) & (table["network"] == network) & (table["days"] == days)]
                if not len(rows):
                    continue
                x = np.array([turnover.month_index(m) for m in rows["month"]])
                y = rows["share"].astype(float).to_numpy()
                if network == REAL:
                    ax.plot(x, y, color="black", linewidth=1.8, marker="o", markersize=3, label="real network", zorder=5)
                else:
                    ax.fill_between(x, rows["lo"].astype(float).to_numpy(), rows["hi"].astype(float).to_numpy(), color=CONTROL_COLORS[network],
                                    alpha=0.18, linewidth=0)
                    ax.plot(x, y, color=CONTROL_COLORS[network], linestyle=CONTROL_LINES[network], linewidth=1.2, label=network)
            ax.set_ylim(0, 1.02)
            year_ticks(ax, turnover.FIRST_MONTH, turnover.LAST_MONTH)
            if r == 0:
                ax.set_title(version)
            if c == 0:
                ax.set_ylabel(f"share of new links to\nmodels under {days} days")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.01, 0.005, YOUNG_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.99))
    return fig


def mover_figure(table, versions):
    """One panel per version (columns): mean final children (top row) and mean first-year children (bottom row) by upload month."""
    load.use_style()
    import matplotlib.pyplot as plt

    columns = (("mean_final_children", "final_lo", "final_hi", "mean final children\nper model"),
               ("mean_first_year_children", "first_year_lo", "first_year_hi", "mean children in the first 12\nmonths per model (equal age)"))
    fig, axes = plt.subplots(len(columns), len(versions), sharex=True, sharey="row",
                             figsize=(4.4 * len(versions) + 0.8, 3.3 * len(columns) + 1.0), squeeze=False)
    for r, (mean, lo, hi, label) in enumerate(columns):
        for c, version in enumerate(versions):
            ax = axes[r][c]
            for network in MOVER_NETWORKS:
                rows = table[(table["version"] == version) & (table["network"] == network)]
                if not len(rows):
                    continue
                x = np.array([turnover.month_index(m) for m in rows["upload_month"]])
                y = rows[mean].astype(float).to_numpy()
                y = np.where(y > 0, y, np.nan)
                if network == REAL:
                    ax.plot(x, y, color="black", linewidth=1.8, marker="o", markersize=3, label="real network", zorder=5)
                else:
                    ax.fill_between(x, np.where(rows[lo].astype(float) > 0, rows[lo].astype(float), np.nan),
                                    np.where(rows[hi].astype(float) > 0, rows[hi].astype(float), np.nan),
                                    color=CONTROL_COLORS[network], alpha=0.18, linewidth=0)
                    ax.plot(x, y, color=CONTROL_COLORS[network], linestyle=CONTROL_LINES[network], linewidth=1.2,
                            label=f"{network} (popularity only)")
            ax.set_yscale("log")
            if len(table):
                first, last = table["upload_month"].min(), table["upload_month"].max()
                year_ticks(ax, first, last)
            if r == 0:
                ax.set_title(version)
            if c == 0:
                ax.set_ylabel(label)
            if r == len(columns) - 1:
                ax.set_xlabel("upload month")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.01, 0.005, MOVER_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.095, 1, 0.99))
    return fig


def trajectory_figure(table, versions):
    """One panel per version: the cumulative children of the 20 models with most children, coloured by upload year."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(versions), sharex=True, sharey=True, figsize=(4.4 * len(versions) + 0.8, 4.6), squeeze=False)
    years = sorted({int(m[:4]) for m in table["upload_month"] if m})
    color = {year: YEAR_COLORS[i % len(YEAR_COLORS)] for i, year in enumerate(years)}
    color[0] = "#7f7f7f"  # a model without an upload month (a delayed parent)
    for ax, version in zip(axes[0], versions):
        part = table[table["version"] == version]
        for _, one in part.groupby("id", sort=True):
            one = one.sort_values("month")
            x = np.array([turnover.month_index(m) for m in one["month"]])
            y = one["children"].astype(float).to_numpy()
            year = int(one["upload_month"].iloc[0][:4]) if one["upload_month"].iloc[0] else 0
            ax.plot(x, np.where(y > 0, y, np.nan), color=color[year], linewidth=1.1, alpha=0.9, linestyle="-" if year else "--")
        ax.set_yscale("log")
        ax.set_title(version)
        ax.set_xlabel("month")
        if len(part):
            year_ticks(ax, part["month"].min(), part["month"].max())
    axes[0][0].set_ylabel("children so far, k_i(t)")
    handles = [Line2D([0], [0], color=color[y], linewidth=1.6, label=f"uploaded {y}") for y in years]
    if (table["upload_month"] == "").any():
        handles.append(Line2D([0], [0], color=color[0], linewidth=1.6, linestyle="--", label="no upload month"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.005, TRAJECTORY_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.14, 1, 0.99))
    return fig


# ---------------------------------------------------------------- the generated note
WARNING = ("Young share and first movers are description only: they say how the real network compares with networks grown without "
           "aging, and no Phase 8 parameter may be chosen from them (D-15).")
WORDING = ("Wording: results are what the data are consistent with under these comparisons, not statements about why models gain "
           "children.")


def plain(value):
    """A count as 1,234 when it is whole; a median over seeds can be a half, which gets 3 significant digits (written in full from 1,000)."""
    value = float(value)
    if value == int(value):
        return note.count(value)
    return f"{float(format(value, '.3g')):,.0f}" if abs(value) >= 1000 else note.g3(value)


def escape_id(text):
    """A model id as a Markdown code span with the pipe character escaped (ids are uploader-chosen text, T-07-22)."""
    return "`" + str(text).replace("|", "\\|").replace("`", "'") + "`"


def place(value, lo, hi):
    """Where a value lies against a band: above, below or inside."""
    return "above" if value > hi else "below" if value < lo else "inside"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: numbers (frame of text), versions. Every number is read from numbers."""
    numbers, versions = ctx["numbers"], ctx["versions"]

    def get(version, group, series, name):
        return number_of(numbers, version, group, name, series)

    def value(version, network, series, name):
        text = get(version, network, series, name)
        return None if text == "" else float(text)

    def cell(version, network, series, name, fmt=note.g3):
        """A value, and for a control its central 95% of the seeds in brackets; n/a for a missing number."""
        v = value(version, network, series, name)
        if v is None:
            return "n/a"
        if network == REAL:
            return fmt(v)
        lo, hi = value(version, network, series, name + "_lo"), value(version, network, series, name + "_hi")
        return fmt(v) if lo is None or hi is None else f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]"

    def against(version, series, name, network):
        """Whether the real value lies above, inside or below the central 95% of the seeds of a control."""
        v = value(version, REAL, series, name)
        lo, hi = value(version, network, series, name + "_lo"), value(version, network, series, name + "_hi")
        return "n/a" if v is None or lo is None or hi is None else place(v, lo, hi)

    head, short, long_ = (get("", "", "", n) for n in ("young_days_headline", "young_days_short", "young_days_long"))
    recent, first_year, top = get("", "", "", "recent_months"), get("", "", "", "first_year_months"), get("", "", "", "top")
    n_seeds, first, last = get("", "", "", "n_seeds"), get("", "", "", "first_month"), get("", "", "", "last_month")
    series = {"headline": f"{head}d", "short": f"{short}d", "long": f"{long_}d"}
    lines = ["# Young share and first movers next to networks without aging (AGE-02, AGE-03)", "",
             "How much of the new attention goes to recently uploaded models, and whether being early goes together with being big, in "
             f"the four families pooled, on the {', '.join(versions[:-1])} and {versions[-1]} versions. The real network is set beside "
             f"four networks grown without aging on its own arrival schedule (D-04; {n_seeds} seeds each): M0 (uniform attachment), M1 "
             "(popularity only), M2_measured (popularity plus fitness at the measured strength) and gamma (fitness without attachment). "
             "The young share is compared with all four (D-08); the first movers with M1 only (D-09). The figures and every number "
             "below are generated by `rq2_growth/first_movers.py` from the frozen v1 data.", "",
             "![Share of new links to young models, real network and networks without aging](hub_young.png)", "",
             "## Share of new links that go to young models (D-08)", "",
             f"A link goes to a young model when the parent entered the pool strictly less than a limit before the child: a child at exactly "
             f"the limit is not young, one second less is. The headline limit is {head} days, with {short} days and {long_} days beside it. "
             "The share is taken over the counted hits only (the links the kernel counts), the same hits for the real and the simulated "
             f"networks. Each cell pools the months {get('', '', '', 'recent_first_month')} to {last} (the last {recent} months) or "
             f"{first} to {get('', '', '', 'early_last_month')} (the first {recent} months of the window); a control is the median over "
             f"its {n_seeds} seeds with the central {get('', '', '', 'band_percent')}% of the seeds in brackets.", ""]
    for version in versions:
        lines += [f"**{version}**", "",
                  f"| network | {head} days, last {recent} months | {short} days, last {recent} months | {long_} days, last {recent} months | "
                  f"{head} days, first {recent} months | real network against the band, {head} days, last / first {recent} months |",
                  "|---|---|---|---|---|---|"]
        for network in NETWORKS:
            where = "" if network == REAL else (f"{against(version, series['headline'], 'young_share_recent', network)} / "
                                                f"{against(version, series['headline'], 'young_share_early', network)}")
            lines.append(f"| {'real network' if network == REAL else network} | "
                         f"{cell(version, network, series['headline'], 'young_share_recent')} | "
                         f"{cell(version, network, series['short'], 'young_share_recent')} | "
                         f"{cell(version, network, series['long'], 'young_share_recent')} | "
                         f"{cell(version, network, series['headline'], 'young_share_early')} | {where} |")
        lines.append("")
    lines += ["![Mean children by upload month, real network and M1](hub_first_movers.png)", "",
              "## First movers: final children and children in the first year (D-09)", "",
              "Two views of whether the models uploaded early are the ones with many children. Final children against upload month "
              "counts every child dated before the end of the window; late models have had less time to gain children, and this view "
              f"does not correct for that. The equal-age view counts only the children in each model's first {first_year} months, for "
              f"models that were at least {first_year} months old at the end of the window, so every model had the same time. Each is "
              "set beside M1, networks grown by popularity only on the same arrival schedule. Upload month is the month of the model's "
              "pool entry; models without one (delayed parents) are left out of the means and the correlations.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| network | Spearman, upload month and final children | Spearman, upload month and first-year children | "
                  "models with a child | models with a first-year child |", "|---|---|---|---:|---:|"]
        for network in MOVER_NETWORKS:
            lines.append(f"| {'real network' if network == REAL else network} | {cell(version, network, '', 'spearman_final_children')} | "
                         f"{cell(version, network, '', 'spearman_first_year_children')} | "
                         f"{cell(version, network, '', 'n_with_child', plain)} | {cell(version, network, '', 'n_with_first_year_child', plain)} |")
        lines += ["", f"Real network against the central {get('', '', '', 'band_percent')}% of the M1 seeds: final children "
                  f"{against(version, '', 'spearman_final_children', control_nets.POPULARITY_ONLY)}, first-year children "
                  f"{against(version, '', 'spearman_first_year_children', control_nets.POPULARITY_ONLY)}.", ""]
    lines += [f"## The {top} models with most children, by upload year", "",
              f"Share of the {top} models with most final children (ties by node index) that were uploaded in each year; M1 is the median "
              "over its seeds with the band in brackets. A delayed parent has no upload month and sits in the last row.", ""]
    for version in versions:
        years = sorted({int(s) for s in numbers[(numbers["version"] == version) & (numbers["name"] == "top20_share_upload_year")]["series"]
                        if s != "none"})
        lines += [f"**{version}**", "", "| upload year | real network | M1 |", "|---:|---:|---:|"]
        for year in [*years, "none"]:
            lines.append(f"| {year if year != 'none' else 'no upload month'} | {cell(version, REAL, str(year), 'top20_share_upload_year')} | "
                         f"{cell(version, control_nets.POPULARITY_ONLY, str(year), 'top20_share_upload_year')} |")
        lines.append("")
    lines += ["![Cumulative children of the top models](hub_trajectories.png)", "",
              "## Matched base models", "",
              f"The four matched base models: the month they were uploaded, their children at the end of the window, their rank among all models "
              f"by those children, the months they spent in the monthly top {top} (ranked by the children received in the month, and by all "
              f"children so far) and their children in the first {first_year} months. A base model without an upload month is a delayed "
              "parent: it was dated after its first child.", ""]
    for version in versions:
        lines += [f"**{version}**", "", f"| base model | upload month | children | rank | months in the top {top}, new | months in the top {top}, total | "
                  f"children in the first {first_year} months |", "|---|---|---:|---:|---:|---:|---:|"]
        for label in params.BASE_LABELS:
            group = f"base:{label}"
            first_text = get(version, group, "", "first_year_children")
            upload = get(version, group, "", "upload_month")
            lines.append(f"| {label} | {upload or 'n/a'} | {note.count(get(version, group, '', 'children'))} | "
                         f"{note.count(get(version, group, '', 'rank'))} | {note.count(get(version, group, '', 'months_in_top_new'))} | "
                         f"{note.count(get(version, group, '', 'months_in_top_total'))} | "
                         f"{('n/a (no upload month)' if not upload else 'not yet old enough') if first_text == '' else note.count(first_text)} |")
        lines.append("")
    def missing(version):
        """The top-20 models of a version without an upload month, by rank among all models (rank and id from the numbers file)."""
        rows = numbers[(numbers["version"] == version) & (numbers["name"] == "top20_without_upload_month_id")]
        rows = rows.assign(order=rows["series"].astype(int)).sort_values("order")
        found = [f"rank {get(version, REAL, r, 'top20_without_upload_month_rank')} {escape_id(i)}" for r, i in zip(rows["series"], rows["value"])]
        return ", ".join(found) if found else "none"

    left = "; ".join(f"{v}: {plain(get(v, REAL, '', 'n_delayed_left_out'))} delayed parents and {plain(get(v, REAL, '', 'n_undated_left_out'))} "
                     "other undated models" for v in versions)
    lines += ["## Held-out data", "", heldout.HELD_OUT_DECLARATION, "", WARNING, "",
              "## Coverage", "",
              f"- Versions: {', '.join(versions)}; the universe is the pooled four-family network of each version.",
              f"- Young share: {get('', '', '', 'n_months')} months, {first} to {last}, at {head}, {short} and {long_} days, for the real network "
              f"and the four networks without aging ({n_seeds} seeds each, seeds {get('', '', '', 'seed_first')} to {get('', '', '', 'seed_last')}); "
              "the sigma = 1 control of D-04 is not part of this stage.",
              f"- First movers: the real network and M1 only; upload months from the month of the first model to the window end; models "
              f"without an upload month are left out, namely {left}.",
              f"- Of the {top} models with most final children, those without an upload month are counted in the last row of the upload-year "
              "tables and are in the trajectories: " + "; ".join(f"{v}: {missing(v)}" for v in versions) + ".",
              f"- {WORDING}", "", "## Run", "", "`python rq2_growth/first_movers.py --max-workers 8`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=control_nets.N_SEEDS,
                    help=f"seeds of every control network (default {control_nets.N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="allow a --versions subset or fewer seeds than the default; the run is marked provisional in numbers_first_movers.csv")
    args = ap.parse_args()
    if not 0 <= args.seeds <= control_nets.N_SEEDS:
        ap.error(f"--seeds must be between 0 and {control_nets.N_SEEDS}")
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.seeds < control_nets.N_SEEDS
    if partial and not args.provisional:
        print(f"error: a --versions subset or fewer than {control_nets.N_SEEDS} seeds would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    print(f"note: {len(versions)} version(s), {args.seeds} seed(s) per control{' (provisional)' if args.provisional else ''}", flush=True)

    # (a) the window and the settings of the controls, read before anything is run: a missing file stops the run here
    try:
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    settings = {}
    if args.seeds:
        try:
            settings = {v: control_nets.control_settings(v) for v in versions}
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        for version in versions:
            print(f"note: {version}: controls with a = {settings[version]['a']:.8g}, lognormal sigma = {settings[version]['sigma']:.8g}", flush=True)

    # (b) one task per version for the real network and one per (version, control, chunk of seeds); collected by key, assembled in order
    seeds = list(control_nets.CONTROL_SEEDS[:args.seeds])
    chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [("real", version) for version in versions] + [("control", version, name, j) for version in versions
                                                          for name in control_nets.CONTROLS for j in range(len(chunks))]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {}
        for key in keys:
            spec = {"kind": key[0], "version": key[1], "start": start, "end": end}
            if key[0] == "control":
                spec.update(name=key[2], seeds=chunks[key[3]], settings=settings[key[1]])
            futures[key] = pool.submit(run_task, spec)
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

    # (c) the tables in a fixed order
    months = turnover.window_months()
    young, movers, trajectories, bases = [], [], [], []
    recent_first, early_last = turnover.month_label(months[-RECENT_MONTHS]), turnover.month_label(months[RECENT_MONTHS - 1])
    numbers = [("", "", "", name, value) for name, value in (
        ("top", turnover.TOP), ("first_month", turnover.FIRST_MONTH), ("last_month", turnover.LAST_MONTH), ("n_months", len(months)),
        ("young_days_headline", turnover.YOUNG_DAYS[0]), ("young_days_short", turnover.YOUNG_DAYS[1]), ("young_days_long", turnover.YOUNG_DAYS[2]),
        ("recent_months", RECENT_MONTHS), ("recent_first_month", recent_first), ("early_last_month", early_last),
        ("first_year_months", turnover.FIRST_YEAR_MONTHS), ("n_seeds", args.seeds), ("seed_first", control_nets.CONTROL_SEEDS[0]),
        ("seed_last", control_nets.CONTROL_SEEDS[max(args.seeds, 1) - 1]), ("band_percent", round(BAND[1] - BAND[0], 6)),
        ("provisional", bool(args.provisional)))]
    for version in versions:
        done = results[("real", version)]
        runs = {REAL: [{"young": done["young"], "movers": done["movers"]}]}
        for name in control_nets.CONTROLS if chunks else ():
            runs[name] = [run for j in range(len(chunks)) for run in results[("control", version, name, j)]["runs"]]
        merged = {network: merge_movers([r["movers"] for r in one]) for network, one in runs.items() if network in MOVER_NETWORKS}
        first_year = min(1970 + m["month0"] // 12 for m in merged.values() if m["n"].shape[1])  # one year range for the real network and M1
        for network, one in runs.items():
            for days in turnover.YOUNG_DAYS:
                young += young_rows(version, network, days, np.vstack([r["young"][days]["share"] for r in one]))
            numbers += young_numbers(version, network, [r["young"] for r in one])
            if network in merged:
                movers += mover_rows(version, network, merged[network])
                numbers += mover_numbers(version, network, merged[network], first_year)
        trajectories += done["trajectories"]
        bases += done["bases"]
        numbers += [(version, REAL, "", name, value) for name, value in done["counts"].items()]
        for rank, model in done["top_without"]:
            numbers += [(version, REAL, str(rank), "top20_without_upload_month_rank", rank), (version, REAL, str(rank), "top20_without_upload_month_id", model)]
        for row in done["bases"]:
            group = f"base:{row['base']}"
            numbers += [(version, group, "", name, row[name]) for name in BASE_COLUMNS[2:]]
    young_table = typed(young, YOUNG_COLUMNS, text=("version", "network", "month"), ints=("days", "n_seeds"), floats=("share", "lo", "hi"))
    mover_table = typed(movers, MOVER_COLUMNS, text=("version", "network", "upload_month"), ints=("n_seeds",),
                        floats=MOVER_COLUMNS[3:10])
    trajectory_table = typed(trajectories, TRAJECTORY_COLUMNS, text=("version", "id", "upload_month", "month"), ints=("children",))
    base_table = typed(bases, BASE_COLUMNS, text=("version", "base", "upload_month"),
                       ints=("children", "rank", "months_in_top_new", "months_in_top_total", "first_year_children"))
    for table, name in ((young_table, "hub_young"), (mover_table, "hub_first_movers"), (trajectory_table, "hub_trajectories"),
                        (base_table, "hub_bases")):
        print(f"wrote {load.save_table(table, name, RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_first_movers', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(young_figure(young_table, versions), 'hub_young', RQ)}")
    print(f"wrote {load.save_fig(mover_figure(mover_table, versions), 'hub_first_movers', RQ)}")
    print(f"wrote {load.save_fig(trajectory_figure(trajectory_table, versions), 'hub_trajectories', RQ)}")
    if not partial:
        print(f"wrote {note.write_note(render_note({'numbers': numbers_df, 'versions': versions}), load.results_dir(RQ) / 'first_movers.md')}")
    else:
        print("note: first_movers.md is written by a complete run only (all versions, 20 seeds)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
