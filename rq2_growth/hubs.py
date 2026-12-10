"""RQ2 hub stage: who the hubs are each month and how fast they change, on the three network versions, next to networks grown without
aging (AGE-02, turnover half; D-04, D-07, D-15). Plan 07-12 adds the young share of new links and the first movers in their own stages.

Run:   python rq2_growth/hubs.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--max-workers 8] [--provisional]
       A --versions subset or fewer than 20 seeds need --provisional (the run then says so in numbers_hubs.csv and writes no note);
       without it the run exits 2 and writes nothing. --seeds 0 runs the real network only. Needs results/rq2/params_{version}.csv
       and fitness_params_{version}.csv for the control networks (not for --seeds 0).
Input: the frozen network through load.py (HFG_DATA replaces data/): per version the pooled four-family network (the universe of every
       Phase 5 and 6 stage; hubs outside the families are not listed). The controls read the primary kernel row of params_{version}.csv
       (the offset a) and the pooled row of fitness_params_{version}.csv (the lognormal sigma) through their typed readers.
Steps: per version, the monthly top 20 of January 2024 to October 2026 (rq2lib.turnover), ranked two ways (D-07): by the children
       received in the month ("new", the headline) and by all children received before the month ("total", beside it); ties by node
       index. A month with fewer than 20 models that have a positive count has no list and is counted as skipped; the overlap of a
       month is taken against the previous calendar month and only when both have a list (empty otherwise, never 0). Also the number
       of models that were ever in a list, the months each spent in the lists (median, and how many were listed in one month only),
       and for the four matched base models the children so far, the rank in the last month and the months in the lists, both ways.
       The same functions read the real network and, per version, 20 seeds of each of four networks without aging (D-04) grown on
       the version's own arrival schedule: M0, M1 (popularity only), M2_measured (popularity plus fitness at the measured sigma)
       and gamma (fitness without attachment), rq2lib.control_nets, seeds 701 to 720. A control row carries the median over the seeds
       and the 2.5% and 97.5% percentiles. The sigma = 1 control of D-04 is plan 07-10's.
Output (results/rq2/, HFG_RESULTS replaces results/): hub_turnover.csv (version, network, mode, month, overlap, lo, hi, n_seeds,
       n_skipped: one row per month from 2024-02; network is "real" or a control; n_skipped is the number of runs, 1 for the real
       network, that have no overlap in the month), hub_top20.csv (version, mode, month, rank, id, new, total: the real lists),
       numbers_hubs.csv, hub_turnover.png (one panel per version and ranking, controls as shaded ranges) and hubs.md (a complete run
       only: all versions, 20 seeds). Written only through load.save_table, load.save_fig and note.write_note with 8 significant
       digits; no file holds a date or time of the run, and results are collected by key and assembled in a fixed order, so a rerun
       gives the same bytes whatever --max-workers is. A failed task or input stops the run before anything is written.
Coverage: three versions x two rankings x 34 months (33 overlaps) on the real network and four controls; the four matched base models
       on all three versions.
Held-out data (D-15): turnover is read on the real network and on networks without aging only; rq2lib.turnover refuses a network grown
       with aging (rq2lib.heldout), and the note declares which held-out statistics were seen.
Runtime and memory: one task per version for the real network and one per (version, control, chunk of 5 seeds): a control network takes
       a few seconds to grow on the full schedule, about 1.5 GB per worker; --max-workers 8 is a few minutes.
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
from rq2lib import control_nets, groups, heldout, note, params, turnover  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import number_of, peak_memory_mb  # noqa: E402

STAGE = "hubs"
RQ = "rq2"
REAL = "real"
NETWORKS = (REAL,) + control_nets.CONTROLS
SEEDS_PER_TASK = 5  # seeds of one control grown in one worker process
BAND = (2.5, 97.5)  # the percentiles of the seeds that a control row carries
TURNOVER_COLUMNS = ("version", "network", "mode", "month", "overlap", "lo", "hi", "n_seeds", "n_skipped")
TURNOVER_TEXT = ("version", "network", "mode", "month")
TURNOVER_INT = ("n_seeds", "n_skipped")
TOP20_COLUMNS = ("version", "mode", "month", "rank", "id", "new", "total")
TOP20_INT = ("rank", "new", "total")
SCALARS = ("median_overlap", "n_months_listed", "n_months_skipped", "ever_in_top", "median_months_in_top", "one_month_models")
N_LEADERS = 5  # the leaders of the last listed month that the note shows
N_LEADERS_WORD = "five"
MODE_TEXT = {"new": "new children in the month", "total": "all children so far"}
OUTPUTS = ("hub_turnover.csv", "hub_top20.csv", "numbers_hubs.csv", "hub_turnover.png", "hubs.md")


# ---------------------------------------------------------------- summaries of one ranking
def summarise(result):
    """The scalar summaries of a turnover.turnover_of dict (names SCALARS): median overlap, listed and skipped months, models ever listed,
    their median months and the number that were listed in one month only."""
    nodes, spent = result["in_top"]
    return {"median_overlap": result["median_overlap"], "n_months_listed": result["n_months"] - result["n_skipped"],
            "n_months_skipped": result["n_skipped"], "ever_in_top": len(nodes),
            "median_months_in_top": float(np.median(spent)) if len(spent) else float("nan"),
            "one_month_models": int((spent == 1).sum())}


def top20_rows(net, version, mode, result):
    """The rows of hub_top20.csv of one ranking: one per rank of every month that has a list."""
    rows = []
    for month, listed in zip(result["months"], result["tops"]):
        if listed is None:
            continue
        new, total = turnover.monthly_counts(net, int(month))
        for rank, node in enumerate(listed, start=1):
            rows.append({"version": version, "mode": mode, "month": turnover.month_label(month), "rank": rank, "id": str(net.ids[node]),
                         "new": int(new[node]), "total": int(total[node])})
    return rows


def leader_numbers(rows, mode):
    """Numbers of the leaders of the last listed month of one ranking: (series, name, value) with the month, then rank, id, new and total."""
    listed = [r for r in rows if r["mode"] == mode]
    if not listed:
        return []
    month = max(r["month"] for r in listed)
    out = [(mode, "leaders_month", month)]
    for r in listed:
        if r["month"] == month and r["rank"] <= N_LEADERS:
            out += [(mode, f"leader_{r['rank']}_{key}", r[key]) for key in ("rank", "id", "new", "total")]
    return out


def base_numbers(net, results):
    """Numbers of the four matched base models: (group, series, name, value). results is {mode: turnover.turnover_of dict}.

    children_end counts the children dated before the month after the window; per mode, count_last_month is the ranking's count in the
    last month of the window, rank_last_month the rank among all nodes (empty for a model with no such child) and months_in_top the
    months the model was in a list. A base model that is not in the network stops the run.
    """
    ids = [base for _, base, _ in groups.BASE_PAIRS]
    index = net.index_of(np.array(ids, dtype=object))
    missing = [i for i, ix in zip(ids, index) if ix < 0]
    if missing:
        raise ValueError(f"matched base models not in the network: {missing}")
    last = int(turnover.window_months()[-1])
    end = load.outdeg_before(net, load.month_start_sec(last + 1))[index]
    out = []
    for j, (label, _, _) in enumerate(groups.BASE_PAIRS):
        out.append((f"base:{label}", "", "children_end", int(end[j])))
    for mode, result in results.items():
        nodes, spent = result["in_top"]
        months_of = dict(zip(nodes.tolist(), spent.tolist()))
        where = turnover.rank_of(net, index, last, mode)
        for j, (label, _, _) in enumerate(groups.BASE_PAIRS):
            rank = int(where["rank"][j])
            out += [(f"base:{label}", mode, "count_last_month", int(where["count"][j])),
                    (f"base:{label}", mode, "rank_last_month", rank if rank > 0 else float("nan")),
                    (f"base:{label}", mode, "months_in_top", int(months_of.get(int(index[j]), 0)))]
    return out


# ---------------------------------------------------------------- tasks (one worker process each)
def real_task(spec):
    """One version: the real pooled four-family network ranked both ways. Keys: results (per mode), top20 (rows), bases (numbers)."""
    version = spec["version"]
    net = load.load_net(version, families=params.FAMILIES)
    print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges", flush=True)
    out = {"results": {}, "top20": []}
    full = {}
    for mode in turnover.MODES:
        result = turnover.turnover_of(net, mode)
        full[mode] = result
        out["results"][mode] = {"months": result["months"], "overlaps": result["overlaps"], "summary": summarise(result)}
        out["top20"] += top20_rows(net, version, mode, result)
    out["bases"] = base_numbers(net, full)
    return out


def control_task(spec):
    """One control of one version for a chunk of seeds, each grown on the version's arrival schedule and ranked both ways.

    Keys: runs, a list in seed order of {"seed", "modes": {mode: {"overlaps", "summary"}}}.
    """
    version, name = spec["version"], spec["name"]
    net = load.load_net(version, families=params.FAMILIES)
    schedule = load.arrivals_like(net)
    del net
    runs = []
    for seed in spec["seeds"]:
        sim = control_nets.simulate_control(schedule, name, version, seed, settings=spec["settings"])
        modes = {}
        for mode in turnover.MODES:
            result = turnover.turnover_of(sim, mode)
            modes[mode] = {"overlaps": result["overlaps"], "summary": summarise(result)}
        runs.append({"seed": seed, "modes": modes})
        del sim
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


def merge_control(chunks, mode):
    """(overlaps, summaries) of one control and ranking over all seeds of its chunks, in seed order: an array (seeds x months) and a list."""
    runs = [run for chunk in chunks for run in chunk["runs"]]
    return np.vstack([run["modes"][mode]["overlaps"] for run in runs]), [run["modes"][mode]["summary"] for run in runs]


def control_summary(summaries):
    """The SCALARS of a control over its seeds (the median of each) plus the band of the per-seed median overlap."""
    out = {name: median_of([s[name] for s in summaries]) for name in SCALARS}
    out["median_overlap_lo"], out["median_overlap_hi"] = band_of([s["median_overlap"] for s in summaries])
    return out


# ---------------------------------------------------------------- tables
def turnover_rows(version, network, mode, months, overlaps, lo=None, hi=None, n_seeds=1, n_skipped=None):
    """The hub_turnover.csv rows of one (version, network, mode): one per month from the second one; lo and hi only for a control."""
    rows = []
    for i in range(1, len(months)):
        rows.append({"version": version, "network": network, "mode": mode, "month": turnover.month_label(months[i]),
                     "overlap": overlaps[i], "lo": float("nan") if lo is None else lo[i], "hi": float("nan") if hi is None else hi[i],
                     "n_seeds": n_seeds, "n_skipped": int(np.isnan(overlaps[i])) if n_skipped is None else int(n_skipped[i])})
    return rows


def control_rows(version, name, mode, months, matrix):
    """The rows of one control and ranking: per month the median over the seeds, its band, the seed count and the seeds without overlap."""
    centre = [median_of(matrix[:, i]) for i in range(matrix.shape[1])]
    bands = [band_of(matrix[:, i]) for i in range(matrix.shape[1])]
    return turnover_rows(version, name, mode, months, centre, [b[0] for b in bands], [b[1] for b in bands], n_seeds=matrix.shape[0],
                         n_skipped=np.isnan(matrix).sum(axis=0))


def typed_turnover(rows):
    """hub_turnover.csv as a typed frame in TURNOVER_COLUMNS order, floats rounded to the 8 digits that are written."""
    frame = pd.DataFrame(rows)[list(TURNOVER_COLUMNS)]
    for column in TURNOVER_TEXT:
        frame[column] = frame[column].astype(str)
    for column in TURNOVER_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in ("overlap", "lo", "hi"):
        frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def typed_top20(rows):
    """hub_top20.csv as a typed frame in TOP20_COLUMNS order."""
    frame = pd.DataFrame(rows, columns=list(TOP20_COLUMNS))
    for column in TOP20_INT:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    return frame


# ---------------------------------------------------------------- the figure
CONTROL_COLORS = {"M0": "#E69F00", "M1": "#56B4E9", "M2_measured": "#009E73", "gamma": "#CC79A7"}  # Okabe-Ito, colour-blind safe
CONTROL_LINES = {"M0": ":", "M1": "--", "M2_measured": "-.", "gamma": (0, (3, 1, 1, 1))}
FIGURE_CAPTION = (
    "Share of the monthly top 20 that was also in the previous month's top 20, four families pooled, January 2024 to October 2026. Top row: "
    "ranked by the children a model received in the month; bottom row: by all children received before the month. Black: the real "
    "network. Lines and bands: the median and the central 95% of the seeds of four networks grown without aging on the same arrival "
    "schedule (M0 uniform, M1 popularity only, M2_measured popularity plus fitness, gamma fitness only). A gap is a month without a "
    "top 20 (fewer than 20 models with a positive count) or next to one.")


def turnover_figure(table, versions):
    """One panel per version (columns) and ranking (rows): the month-to-month overlap of the real network and the control bands."""
    load.use_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(turnover.MODES), len(versions), sharex=True, sharey="row",
                             figsize=(4.4 * len(versions) + 0.8, 3.4 * len(turnover.MODES) + 1.0), squeeze=False)
    years = [y for y in range(int(turnover.FIRST_MONTH[:4]), int(turnover.LAST_MONTH[:4]) + 1)]
    ticks = [turnover.month_index(f"{y}-01") for y in years]
    for r, mode in enumerate(turnover.MODES):
        for c, version in enumerate(versions):
            ax = axes[r][c]
            for network in NETWORKS:
                rows = table[(table["version"] == version) & (table["network"] == network) & (table["mode"] == mode)]
                if not len(rows):
                    continue
                x = np.array([turnover.month_index(m) for m in rows["month"]])
                y = rows["overlap"].astype(float).to_numpy()
                if network == REAL:
                    ax.plot(x, y, color="black", linewidth=1.8, marker="o", markersize=3, label="real network", zorder=5)
                else:
                    ax.fill_between(x, rows["lo"].astype(float).to_numpy(), rows["hi"].astype(float).to_numpy(), color=CONTROL_COLORS[network],
                                    alpha=0.18, linewidth=0)
                    ax.plot(x, y, color=CONTROL_COLORS[network], linestyle=CONTROL_LINES[network], linewidth=1.2, label=network)
            ax.set_ylim(top=1.02)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(y) for y in years])
            if r == 0:
                ax.set_title(version)
            if c == 0:
                ax.set_ylabel(f"overlap with last month\n(ranked by {MODE_TEXT[mode]})")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 0.99))
    return fig


# ---------------------------------------------------------------- the generated note
WARNING = ("Turnover is description only: it says how the hub lists of the real network change next to networks without aging, and no "
           "Phase 8 parameter may be chosen from it (D-15).")
WORDING = ("Wording: results are what the data are consistent with under these comparisons, not statements about why models gain "
           "children.")


def plain(value):
    """A count as 1,234 when it is whole (a median over seeds can be a half), else with 3 significant digits."""
    return note.count(value) if float(value) == int(float(value)) else note.g3(value)


def escape_id(text):
    """A model id as a Markdown code span with the pipe character escaped (ids are uploader-chosen text, T-07-04)."""
    return "`" + str(text).replace("|", "\\|").replace("`", "'") + "`"


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: numbers (frame of text), versions. Every number is read from numbers."""
    numbers, versions = ctx["numbers"], ctx["versions"]

    def get(version, group, series, name):
        return number_of(numbers, version, group, name, series)

    def overlap(version, network, mode):
        text = f"{note.g3(get(version, network, mode, 'median_overlap'))}" if get(version, network, mode, "median_overlap") != "" else "n/a"
        if network != REAL and get(version, network, mode, "median_overlap_lo") != "":
            text += f" [{note.g3(get(version, network, mode, 'median_overlap_lo'))}, {note.g3(get(version, network, mode, 'median_overlap_hi'))}]"
        return text

    def pair(version, network, name, fmt=plain):
        cells = [get(version, network, mode, name) for mode in turnover.MODES]
        return " / ".join("n/a" if c == "" else fmt(c) for c in cells)

    top, n_seeds, n_months = get("", "", "", "top"), get("", "", "", "n_seeds"), get("", "", "", "n_months")
    first, last = get("", "", "", "first_month"), get("", "", "", "last_month")
    lines = ["# Hub turnover next to networks without aging (AGE-02)", "",
             f"Who is in the monthly top {top} of the four families pooled, how much that list changes from one month to the next and how "
             f"long models stay in it, on the {', '.join(versions[:-1])} and {versions[-1]} versions. The list is ranked two ways (D-07): by the children a model "
             f"received in the month ({MODE_TEXT['new']}, the headline) and by all children it had received before the month "
             f"({MODE_TEXT['total']}). The real network is set beside four networks grown without aging on its own arrival schedule "
             f"(D-04; {n_seeds} seeds each): M0 (uniform attachment), M1 (popularity only), M2_measured (popularity plus fitness at the "
             "measured strength) and gamma (fitness without attachment). The figure and every number below are generated by "
             "`rq2_growth/hubs.py` from the frozen v1 data.", "",
             "![Month-to-month overlap of the monthly top 20, real network and networks without aging](hub_turnover.png)", "",
             "## Headline", "",
             f"Overlap is the share of the {top} models of a month that were also in the previous month's list ({first} to {last}, "
             f"{n_months} months). A network without aging is shown by its median over the seeds with the central {get('', '', '', 'band_percent')}% "
             "of the seeds in brackets.", ""]
    for version in versions:
        parts = [f"real network {overlap(version, REAL, 'new')}"] + [f"{name} {overlap(version, name, 'new')}" for name in control_nets.CONTROLS]
        lines.append(f"- **{version}**, ranked by {MODE_TEXT['new']}: median overlap {'; '.join(parts)}.")
        parts = [f"real network {overlap(version, REAL, 'total')}"] + [f"{name} {overlap(version, name, 'total')}" for name in control_nets.CONTROLS]
        lines.append(f"- **{version}**, ranked by {MODE_TEXT['total']}: median overlap {'; '.join(parts)}.")
    lines += ["", "## Who leads in the last month", "",
              f"The {N_LEADERS_WORD} models with the most {MODE_TEXT['new']} in the last listed month, with the children they had received "
              "before that month.", ""]
    for version in versions:
        month = get(version, REAL, "new", "leaders_month")
        lines += [f"**{version}**, {month}", "",
                  f"| rank | model | {MODE_TEXT['new']} | children before the month |", "|---:|---|---:|---:|"]
        for rank in range(1, N_LEADERS + 1):
            lines.append(f"| {note.count(get(version, REAL, 'new', f'leader_{rank}_rank'))} | {escape_id(get(version, REAL, 'new', f'leader_{rank}_id'))} | "
                         f"{note.count(get(version, REAL, 'new', f'leader_{rank}_new'))} | "
                         f"{note.count(get(version, REAL, 'new', f'leader_{rank}_total'))} |")
        lines.append("")
    lines += ["## Turnover next to networks without aging", "",
              f"In each cell the first number is the ranking by {MODE_TEXT['new']} and the second the ranking by {MODE_TEXT['total']}. A "
              f"control is the median over its {n_seeds} seeds.", ""]
    for version in versions:
        lines += [f"**{version}**", "", f"| network | median overlap | models ever in the top {top} | median months in the top {top} | "
                  "models in one month only | months without a list |", "|---|---|---:|---:|---:|---:|"]
        for network in NETWORKS:
            lines.append(f"| {'real network' if network == REAL else network} | "
                         f"{' / '.join(overlap(version, network, m).split(' [')[0] for m in turnover.MODES)} | "
                         f"{pair(version, network, 'ever_in_top')} | {pair(version, network, 'median_months_in_top')} | "
                         f"{pair(version, network, 'one_month_models')} | {pair(version, network, 'n_months_skipped')} |")
        lines.append("")
    lines += ["## Matched base models", "",
              f"The four matched base models in {last}: their children by the end of the window, and for each ranking the model's rank "
              f"among all models in that month and the months it spent in the top {top}. A model without a child in the ranking's count "
              "has no rank.", ""]
    for version in versions:
        lines += [f"**{version}**", "", f"| base model | children by the end | rank, {MODE_TEXT['new']} | months in the top {top}, new | "
                  f"rank, {MODE_TEXT['total']} | months in the top {top}, total |", "|---|---:|---|---:|---|---:|"]
        for label in params.BASE_LABELS:
            group = f"base:{label}"
            cells = [label, note.count(get(version, group, "", "children_end"))]
            for mode in turnover.MODES:
                rank = get(version, group, mode, "rank_last_month")
                cells += [f"rank {note.count(rank)}" if rank != "" else f"no child in {last}", note.count(get(version, group, mode, "months_in_top"))]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    skipped = "; ".join(f"{v}: {plain(get(v, REAL, 'new', 'n_months_skipped'))} ranked by new children, {plain(get(v, REAL, 'total', 'n_months_skipped'))} by all children so far"
                        for v in versions)
    lines += ["## Held-out data", "", heldout.HELD_OUT_DECLARATION, "", WARNING, "",
              "## Coverage", "",
              f"- Versions: {', '.join(versions)}; the universe is the pooled four-family network of each version.",
              f"- Months: {first} to {last}, {n_months} months, {get('', '', '', 'n_overlaps')} overlaps; a month with fewer than {top} models that have a positive "
              "count has no list and is skipped. Months without a list on the real network, " + skipped + ".",
              f"- Controls: {n_seeds} seeds of each of the four networks per version, seeds {get('', '', '', 'seed_first')} to {get('', '', '', 'seed_last')}, grown on the version's own "
              "arrival schedule; the sigma = 1 control of D-04 is not part of this stage.",
              f"- {WORDING}", "", "## Run", "", "`python rq2_growth/hubs.py --max-workers 8`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=control_nets.N_SEEDS,
                    help=f"seeds of every control network (default {control_nets.N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="allow a --versions subset or fewer seeds than the default; the run is marked provisional in numbers_hubs.csv")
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

    # (a) the settings of the controls, read before anything is run: a missing parameter file stops the run here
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
            spec = {"kind": key[0], "version": key[1]}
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
    rows, top20 = [], []
    numbers = [("", "", "", name, value) for name, value in (
        ("top", turnover.TOP), ("first_month", turnover.FIRST_MONTH), ("last_month", turnover.LAST_MONTH), ("n_months", len(months)), ("n_overlaps", len(months) - 1),
        ("n_seeds", args.seeds), ("seed_first", control_nets.CONTROL_SEEDS[0]), ("seed_last", control_nets.CONTROL_SEEDS[max(args.seeds, 1) - 1]),
        ("band_percent", round(BAND[1] - BAND[0], 6)), ("provisional", bool(args.provisional)))]
    for version in versions:
        done = results[("real", version)]
        top20 += done["top20"]
        for mode in turnover.MODES:
            one = done["results"][mode]
            rows += turnover_rows(version, REAL, mode, one["months"], one["overlaps"])
            numbers += [(version, REAL, mode, name, value) for name, value in one["summary"].items()]
            numbers += [(version, REAL, series, name, value) for series, name, value in leader_numbers(done["top20"], mode)]
            for name in control_nets.CONTROLS if chunks else ():
                matrix, summaries = merge_control([results[("control", version, name, j)] for j in range(len(chunks))], mode)
                rows += control_rows(version, name, mode, months, matrix)
                numbers += [(version, name, mode, key_, value) for key_, value in control_summary(summaries).items()]
        numbers += [(version, group, series, name, value) for group, series, name, value in done["bases"]]
    table = typed_turnover(rows)
    print(f"wrote {load.save_table(table, 'hub_turnover', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(typed_top20(top20), 'hub_top20', RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_hubs', RQ, float_format=params.FLOAT_FORMAT)}")
    if args.seeds:
        print(f"wrote {load.save_fig(turnover_figure(table, versions), 'hub_turnover', RQ)}")
    if not partial:
        print(f"wrote {note.write_note(render_note({'numbers': numbers_df, 'versions': versions}), load.results_dir(RQ) / 'hubs.md')}")
    else:
        print("note: hubs.md is written by a complete run only (all versions, 20 seeds)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
