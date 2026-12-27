"""RQ2 growth-model ladder, diagnostic: how much of the new links one model takes, per family and month, real network against the rungs (MODEL-06; D-01, D-04).

Run:   python rq2_growth/condensation.py [--versions full no_swarm quant_collapsed] [--provisional]
       A --versions subset needs --provisional: the run then marks every row provisional; without it the run exits 2 and writes nothing. No argument sets a
       parameter, a step or a rule, and no later stage reads a parameter from here: this is a description.
Input: the replicate files of rq2_growth/ladder_run.py (plan 08-07, data/.cache/ladder; links, top1_new, top10_new, top1_so_far, top10_so_far and kmax_over_n of
       every network, read through ladder_table.read_cell, that is by ladder_runs.read under the current stamp and rule); the frozen network through load.py (the
       pooled four-family network of each version and the network of each family); results/rq2/numbers_ladder_step.csv for the sentence on the steps,
       before_correction.csv for the readings from before the correction of 2026-12-27.
       HFG_DATA replaces data/, HFG_RESULTS replaces results/. No network is grown here.
Steps: per version the pooled network, the network of each family and the subtree of each matched base model are read by validation.concentration and
       validation.kmax_over_n, the functions that read the simulated networks when they were grown; per rung the median and the 2.5 to 97.5 percentiles over its 100
       networks are formed month by month, for the mean of the first and of the last 12 months, for the change between them and for k_max over N.
Output: results/rq2/condensation.csv, one row per version, group (pooled, a family, "base:<label>"), network ("real" or a rung), reading, top and month:
           reading     "month" (share of the links of the month that go to its top models), "so_far" (share of all links so far that the top models by then hold)
                       or "kmax_over_n" (children of the largest model over the number of models at the end; top 1, empty month)
           share       the real value, or the median over the networks of a rung; lo and hi their 95% band (empty for the real network)
           links       the links of the REAL network behind the share: those of the month, all so far, or all
           n_networks  the simulated networks with a value (0 for the real network, and in a month without links, where the share is empty)
       The base models have real rows only (score_table.BASE_REASON). numbers_condensation.csv (every number of the note), condensation.md (the note) and
       condensation.png. 8 significant digits, no date or time of the run, replicates read by key in seed order: a rerun gives the same bytes.
Exit codes: 0 done; 1 an input is missing, stale or read under another rule (the message names the stage to run); 2 a subset without --provisional or a bad argument.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ladder_table  # noqa: E402
import load  # noqa: E402
from rq2lib import correction, groups, ladder, ladder_runs, note, params, score_table, turnover, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "condensation"
RQ = "rq2"
REAL = "real"
READINGS = ("month", "so_far")
TOPS = (1, 10)
SERIES = tuple((reading, top) for reading in READINGS for top in TOPS)
KMAX = "kmax_over_n"
YEAR = 12                                   # the first and the last 12 of the 34 months are averaged, over the months that have links
LEVEL = 0.05                                # a share "stays level" when the two 12-month means differ by less than 5 percentage points; fixed before the series were read
COLUMNS = ("version", "group", "network", "reading", "top", "month", "share", "lo", "hi", "links", "n_networks", "provisional")
BAND_RUNGS = ("M1", "M2", "M3", "joint")    # the bands of the figure; the table and the note hold all seven rungs
SHORT, RUNG_COLORS, g3, names = ladder_table.SHORT, ladder_table.RUNG_COLORS, ladder_table.g3, ladder_table.names
BASE_GROUPS = tuple(f"base:{label}" for label in params.BASE_LABELS)
GROUP_TEXT = {"pooled": "the four families pooled", **{f: f for f in params.FAMILIES}}
SERIES_TEXT = {("month", 1): "of the month, top 1", ("month", 10): "of the month, top 10", ("so_far", 1): "so far, top 1", ("so_far", 10): "so far, top 10"}


class Missing(RuntimeError):
    """A replicate file of the ladder is absent or stale."""


# ---------------------------------------------------------------- the networks
def build_parser():
    """The argument parser: which versions, and whether a subset may be written."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions")
    return ap


def shares_of(arrays):
    """{(reading, top): array over the months} from the monthly arrays of one network; NaN in a month without links, never 0."""
    links = np.asarray(arrays["links"], np.float64)
    has = links > 0
    out = {}
    for top in TOPS:
        share = np.full(len(links), np.nan)
        share[has] = np.asarray(arrays[f"top{top}_new"], np.float64)[has] / links[has]
        out[("month", top)] = share
        out[("so_far", top)] = np.asarray(arrays[f"top{top}_so_far"], np.float64)
    return out


def read_real(net):
    """The series and k_max over N of one real network, by the functions that measured the simulated ones (ladder_runs.measure)."""
    months = turnover.window_months()
    got = validation.concentration(net, months)
    so_far = np.searchsorted(net.t, load.month_start_sec(months + 1), side="left")
    return {"shares": shares_of(got), "links": got["links"], "links_so_far": so_far, KMAX: validation.kmax_over_n(net), "n_nodes": net.n_nodes, "n_edges": net.n_edges}


def real_side(version):
    """{group: read_real} of the pooled network, the network of each family and the subtree of each matched base model (groups.base_masks)."""
    pooled = load.load_net(version, families=params.FAMILIES)
    out = {"pooled": read_real(pooled)}
    for family in params.FAMILIES:
        out[family] = read_real(load.load_net(version, families=(family,)))
    for label, mask in groups.base_masks(pooled).items():
        out[f"base:{label}"] = read_real(validation.subnet(pooled, mask))
    return out


def read_rung(version, group, rung):
    """{"shares": {(reading, top): networks x months}, "kmax_over_n": array} of the networks of one cell, in seed order; Missing when one is not there."""
    task, found = ladder_table.read_cell(version, group, rung)
    lost = [seed for index, seed in enumerate(task["seeds"]) if index not in found]
    if lost:
        raise Missing(f"{len(lost)} replicate files are missing or stale (for example {ladder_runs.key_text(task, lost[:1])}): "
                      "run rq2_growth/ladder_run.py, then this stage again")
    nets = [found[index] for index in range(len(task["seeds"]))]
    shares = [shares_of(arrays) for arrays in nets]
    return {"shares": {key: np.vstack([s[key] for s in shares]) for key in SERIES}, KMAX: np.array([float(arrays[KMAX]) for arrays in nets])}


# ---------------------------------------------------------------- medians, bands, 12-month means
def band_of(matrix):
    """(median, lo, hi, n): per column of networks x values, over the networks that have one; NaN and n = 0 where none has."""
    matrix = np.asarray(matrix, np.float64)
    n = np.isfinite(matrix).sum(axis=0)
    median, lo, hi = (np.full(matrix.shape[1], np.nan) for _ in range(3))
    some = n > 0
    if some.any():
        median[some] = np.nanmedian(matrix[:, some], axis=0)
        lo[some], hi[some] = np.nanpercentile(matrix[:, some], validation_rule.BAND, axis=0)
    return median, lo, hi, n


def year_means(series):
    """{"first12", "last12", "change"}: the mean over the first and the last 12 months (the last axis), months without links left out, and last minus first."""
    series = np.asarray(series, np.float64)

    def mean(part):
        has = np.isfinite(part)
        n = has.sum(axis=-1)
        return np.where(n > 0, np.where(has, part, 0.0).sum(axis=-1) / np.maximum(n, 1), np.nan)
    first, last = mean(series[..., :YEAR]), mean(series[..., -YEAR:])
    return {"first12": first, "last12": last, "change": last - first}


def word_of(change):
    """'rises', 'falls' or 'stays level' (LEVEL); 'n/a' without a change."""
    if not np.isfinite(change):
        return "n/a"
    return "stays level" if abs(change) < LEVEL else "rises" if change > 0 else "falls"


def position(real, lo, hi):
    """Where the real value lies: 'above', 'below' or 'inside' the band (a value on a limit is inside, as in D-06); 'n/a' without a value."""
    if not np.isfinite([real, lo, hi]).all():
        return "n/a"
    return "above" if real > hi else "below" if real < lo else "inside"


# ---------------------------------------------------------------- the tables
def table_rows(version, real, rungs, provisional):
    """The rows of condensation.csv of one version: per group the real network and then the rungs, per network the two readings and the k_max row."""
    labels = [turnover.month_label(m) for m in turnover.window_months()]
    out = []
    for group, truth in real.items():
        links = {"month": truth["links"], "so_far": truth["links_so_far"]}
        for network in (REAL,) + (() if group in BASE_GROUPS else ladder.RUNGS):
            head = {"version": version, "group": group, "network": network}
            for reading, top in SERIES:
                if network == REAL:
                    share, n = truth["shares"][(reading, top)], np.zeros(len(labels), int)
                    lo = hi = np.full(len(labels), np.nan)
                else:
                    share, lo, hi, n = band_of(rungs[(group, network)]["shares"][(reading, top)])
                out += [dict(head, reading=reading, top=top, month=label, share=share[i], lo=lo[i], hi=hi[i], links=links[reading][i], n_networks=n[i], provisional=provisional)
                        for i, label in enumerate(labels)]
            if network == REAL:
                share, lo, hi, n = truth[KMAX], np.nan, np.nan, 0
            else:
                share, lo, hi, n = (x[0] for x in band_of(rungs[(group, network)][KMAX][:, None]))
            out.append(dict(head, reading=KMAX, top=1, month="", share=share, lo=lo, hi=hi, links=truth["n_edges"], n_networks=n, provisional=provisional))
    return out


def table_frame(rows):
    """condensation.csv as a typed frame in COLUMNS order, floats rounded to the 8 digits that are written."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in ("share", "lo", "hi"):
        frame[column] = frame[column].astype(float).map(lambda v: float(format(v, ".8g")))
    for column in ("top", "links", "n_networks"):
        frame[column] = frame[column].astype(np.int64)
    return frame


def number_rows(version, real, rungs):
    """The numbers-file rows (version, family = group, series = network, name, value) of one version."""
    out = []
    for group, truth in real.items():
        links = truth["links"]
        cell = (version, group, REAL)
        out += [(*cell, "models", truth["n_nodes"]), (*cell, "links", truth["n_edges"]), (*cell, KMAX, truth[KMAX]),
                (*cell, "links_after_window", truth["n_edges"] - int(truth["links_so_far"][-1])), (*cell, "links_before_window", int(truth["links_so_far"][0] - links[0])),
                (*cell, "months_without_links", int((links == 0).sum())), (*cell, "months_at_most_10_links", int(((links > 0) & (links <= 10)).sum())),
                (*cell, "first12_months", int((links[:YEAR] > 0).sum())), (*cell, "last12_months", int((links[-YEAR:] > 0).sum()))]
        means = {key: year_means(truth["shares"][key]) for key in SERIES}
        for reading, top in SERIES:
            got = means[(reading, top)]
            out += [(*cell, f"{reading}_top{top}_{part}", float(value)) for part, value in got.items()]
            out.append((*cell, f"{reading}_top{top}_word", word_of(float(got["change"]))))
        if group in BASE_GROUPS:
            continue
        for rung in ladder.RUNGS:
            cell, nets = (version, group, rung), rungs[(group, rung)]
            for reading, top in SERIES:
                name, matrix, series = f"{reading}_top{top}", nets["shares"][(reading, top)], truth["shares"][(reading, top)]
                for part, values in year_means(matrix).items():
                    median, lo, hi, _ = (x[0] for x in band_of(values[:, None]))
                    out += [(*cell, f"{name}_{part}", median), (*cell, f"{name}_{part}_lo", lo), (*cell, f"{name}_{part}_hi", hi),
                            (*cell, f"{name}_{part}_real", position(float(means[(reading, top)][part]), lo, hi))]
                _, lo, hi, _ = band_of(matrix)
                where = [position(*x) for x in zip(series, lo, hi)]
                out += [(*cell, f"{name}_months_{word}", where.count(word)) for word in ("above", "inside", "below")]
            median, lo, hi, _ = (x[0] for x in band_of(nets[KMAX][:, None]))
            out += [(*cell, KMAX, median), (*cell, f"{KMAX}_lo", lo), (*cell, f"{KMAX}_hi", hi), (*cell, f"{KMAX}_real", position(truth[KMAX], lo, hi))]
    return out


# ---------------------------------------------------------------- the note
MONTH_TEXT = ("The share of the month (the headline) is, of the links whose child is dated in a month, the part that goes to the one model, or to the ten models, with "
              "most new children in that month; the ranking starts afresh every month.")
SO_FAR_TEXT = ("The share so far is, of all links dated before the end of a month, the part that the one model, or the ten models, with most children by then hold; links from "
               "before January 2024 count in it.")
UNIVERSE_TEXT = ("Both are read on the group's own network: for a family the models of that family and the links between them (a model that belongs to two families counts in both), "
                 "for the pooled row the four-family network, and for a rung the networks grown on the arrivals of the same group.")
KMAX_TEXT = ("k_max over N is the number of children of the largest model divided by the number of models of the network, at the end of the window.")
READING_TEXT = ("The question asks for the \"top-1 and top-10 share of new edges over time\", which can mean either share: this note reads it as the share of the month and puts the "
                "share so far beside it, so the other choice needs no new run.")
TIES_TEXT = "Models with equal counts are ordered by node index, which decides who is named in the top and never changes a share."
MEANS_TEXT = (f"To put 34 months into one number, the first {YEAR} (January to December 2024) and the last {YEAR} (November 2025 to October 2026) are averaged, each month with the same "
              f"weight and months without links left out. A share rises or falls when the two means differ by at least {100 * LEVEL:g} percentage points and stays level otherwise; "
              "this limit was fixed in code before the series were read, and it is a way of wording, not a test.")
FEW_TEXT = ("In a month with at most ten links the top 10 share is 1 whatever the rule, and the top 1 share can never be below one over the number of links")
FEW_FAMILY_TEXT = ", so early months of a small family say little"   # only where a family has such a month
NOT_CONDENSED_TEXT = ("No network is called condensed here. Condensation means that one model keeps a fixed part of all links while the network grows; one month, one family, one simulated "
                      "network or one value of k_max over N cannot show that, and these series describe one history of 34 months.")
NO_VOTE_TEXT = ("This comparison is a description: it adds no vote to the comparison of M3 with the joint fit (D-07), ranks no rung, and no parameter or rung was chosen or changed "
                "because of it.")


def lookup(numbers):
    """get(version, group, network, name) -> text of a number of the numbers frame."""
    table = {(r.version, r.family, r.series, r.name_): r.value for r in numbers.rename(columns={"name": "name_"}).itertuples(index=False)}
    return lambda *key: table[key]


def finding(get, versions, provisional):
    """The first paragraph: one line per version and group with both monthly shares, how they move, and the rungs whose band holds the last 12 months."""
    lines = ["Provisional run: a subset of versions, so this is not the committed result."] if provisional else []
    lines.append("What the monthly shares of the real network do from the first 12 to the last 12 months, and which rungs give the same share in the last 12.")
    for version in versions:
        for group in ladder.GROUPS:
            real = {top: [get(version, group, REAL, f"month_top{top}_{part}") for part in ("first12", "last12", "word")] for top in TOPS}
            inside = {top: [SHORT[r] for r in ladder.RUNGS if get(version, group, r, f"month_top{top}_last12_real") == "inside"] for top in TOPS}
            text = [f"the share of a month's links that goes to its top {'model' if top == 1 else '10'} {word} ({num(first)} to {num(last)}; the last value lies inside the band of "
                    f"{names(inside[top]) if inside[top] else 'no rung'})" for top, (first, last, word) in real.items()]
            lines.append(f"On {version}, {GROUP_TEXT[group]}: {text[0]}, and {text[1]}.")
    return "\n".join(lines)


def num(text):
    """A number of the numbers file with three significant digits; 'n/a' for an empty one."""
    return g3(float(text)) if text != "" else "n/a"


def band_cell(get, version, group, rung, name):
    """'median (lo to hi) position' of one rung."""
    median, lo, hi, where = (get(version, group, rung, f"{name}{end}") for end in ("", "_lo", "_hi", "_real"))
    return "n/a" if median == "" else f"{num(median)} ({num(lo)} to {num(hi)}) {where}"


def real_table(get, versions, groups_):
    """The markdown table of the real series: both 12-month means, the change and its word."""
    lines = ["| version | group | share | first 12 months | last 12 months | change | reading |", "|---|---|---|---:|---:|---:|---|"]
    for version in versions:
        for group in groups_:
            for reading, top in SERIES:
                name = f"{reading}_top{top}"
                first, last, change, word = (get(version, group, REAL, f"{name}_{part}") for part in ("first12", "last12", "change", "word"))
                lines.append(f"| {version} | {group} | {SERIES_TEXT[(reading, top)]} | {num(first)} | {num(last)} | {num(change)} | {word} |")
    return lines


def rung_table(get, versions, series, part):
    """The markdown table of one 12-month number of every rung, with the band and the place of the real value."""
    lines = ["| version | group | share | real | " + " | ".join(SHORT[r] for r in ladder.RUNGS) + " |", "|---|---|---|---:|" + "---|" * len(ladder.RUNGS)]
    for version in versions:
        for group in ladder.GROUPS:
            for reading, top in series:
                name = f"{reading}_top{top}_{part}"
                lines.append(f"| {version} | {group} | {SERIES_TEXT[(reading, top)]} | {num(get(version, group, REAL, name))} | "
                             + " | ".join(band_cell(get, version, group, r, name) for r in ladder.RUNGS) + " |")
    return lines


def months_table(get, versions):
    """The markdown table of the months in which the real monthly share lies above, inside and below the band of a rung."""
    lines = ["| version | group | share | " + " | ".join(SHORT[r] for r in ladder.RUNGS) + " |", "|---|---|---|" + "---|" * len(ladder.RUNGS)]
    for version in versions:
        for group in ladder.GROUPS:
            for top in TOPS:
                cells = [" / ".join(get(version, group, r, f"month_top{top}_months_{word}") for word in ("above", "inside", "below")) for r in ladder.RUNGS]
                lines.append(f"| {version} | {group} | {SERIES_TEXT[('month', top)]} | " + " | ".join(cells) + " |")
    return lines


def kmax_table(get, versions):
    """The markdown table of k_max over N: the real value and every rung."""
    lines = ["| version | group | models | real | " + " | ".join(SHORT[r] for r in ladder.RUNGS) + " |", "|---|---|---:|---:|" + "---|" * len(ladder.RUNGS)]
    for version in versions:
        for group in ladder.GROUPS:
            lines.append(f"| {version} | {group} | {int(get(version, group, REAL, 'models')):,} | {num(get(version, group, REAL, KMAX))} | "
                         + " | ".join(band_cell(get, version, group, r, KMAX) for r in ladder.RUNGS) + " |")
    return lines


def base_table(get, versions):
    """The markdown table of the matched base models: the monthly shares of their subtrees, the share so far in the last 12 months, k_max over N, and n/a for the rungs."""
    lines = ["| version | base model | models | links | month top 1, first 12 | month top 1, last 12 | month top 10, first 12 | month top 10, last 12 | so far top 1, last 12 | "
             "so far top 10, last 12 | k_max over N | simulated |", "|---|---|" + "---:|" * 9 + "---|"]
    for version in versions:
        for label, group in zip(params.BASE_LABELS, BASE_GROUPS):
            cells = [f"{int(get(version, group, REAL, name)):,}" for name in ("models", "links")]
            cells += [num(get(version, group, REAL, name)) for name in ("month_top1_first12", "month_top1_last12", "month_top10_first12", "month_top10_last12",
                                                                        "so_far_top1_last12", "so_far_top10_last12", KMAX)]
            lines.append(f"| {version} | {label} | " + " | ".join(cells) + " | n/a |")
    return lines


def gap_lines(get, versions):
    """The section on months without links and with at most ten, counted per version and group."""
    def counts(name):
        return "; ".join(f"{version}: " + ", ".join(f"{group.removeprefix('base:')} {get(version, group, REAL, name)}" for group in ladder.GROUPS + BASE_GROUPS
                                                   if get(version, group, REAL, name) != "0") for version in versions
                         if any(get(version, group, REAL, name) != "0" for group in ladder.GROUPS + BASE_GROUPS)) or "none"
    few = any(get(version, family, REAL, "months_at_most_10_links") != "0" for version in versions for family in params.FAMILIES)
    return ["## Months without links", "", "A month without links has no share: its cell is empty, the figure skips it, and no mean holds it. Such months, of 34: "
            f"{counts('months_without_links')}. {FEW_TEXT}{FEW_FAMILY_TEXT if few else ''}. Months with one to ten links: {counts('months_at_most_10_links')}.", ""]


def window_text(get, versions):
    """The sentence that says whether links lie after the window, where k_max over N counts them and the series do not."""
    after = sum(int(get(version, group, REAL, "links_after_window")) for version in versions for group in ladder.GROUPS)
    return ("No link is dated after October 2026, so the last month of the share so far and k_max over N see the same links." if after == 0 else
            f"{after:,} links (summed over the versions and groups) are dated after October 2026 or have no date; k_max over N counts them and the monthly series do not.")


READING_NAMES = {**{f"{r}_top{t}_last12": f"{SERIES_TEXT[(r, t)]}, mean of the last {YEAR} months" for r, t in SERIES},
                 **{f"month_top{t}_change": f"{SERIES_TEXT[('month', t)]}, change" for t in TOPS}, KMAX: "k_max over N"}


def corrected(numbers):
    """(lines, sentence) of correction.reading_section for the readings of M1 and M2 that the tables below show."""
    rows = numbers[numbers["version"] != ""].assign(value=numbers["value"].astype(str))
    return correction.reading_section("condensation", correction.share_rows(rows), SHORT, READING_NAMES.get,
                                      ("The comparison covers the means of the last 12 months, the change of the monthly shares, and k_max over N. It leaves out the table of the months above, inside and below the band, whose M1 and M2 cells were corrected too.",))


def render_note(numbers, versions, ctx):
    """The text of condensation.md (LF line ends, final newline) from the numbers frame, the versions and ctx: provisional, n_networks, steps (lines)."""
    get = lookup(numbers)
    section, said = corrected(numbers)
    lines = [finding(get, versions, ctx["provisional"]) + ("\n" + said if said else ""), "",
             "# How much of the new links one model takes (MODEL-06)", "",
             "Whether links pile up on one model as the network grows, per family and pooled, month by month from January 2024 to October 2026, next to what each rung of the ladder "
             f"gives ({ctx['n_networks']} networks per rung, group and version, the networks of `rq2_growth/ladder_run.py`; nothing was grown for this note). Generated by "
             "`rq2_growth/condensation.py` from the frozen v1 data; nothing in it depends on when it was made.", "",
             "![Share of each month's links that goes to its top model and top 10 models, real network and rungs](condensation.png)", "",
             "## What is counted", "", f"- {MONTH_TEXT}", f"- {SO_FAR_TEXT}", f"- {KMAX_TEXT} {window_text(get, versions)}", f"- {UNIVERSE_TEXT}", f"- {TIES_TEXT}", f"- {READING_TEXT}", "",
             "## How to read it", "", MEANS_TEXT, "", NOT_CONDENSED_TEXT, "", NO_VOTE_TEXT, "",
             f"A rung is shown by the median of its networks and, in brackets, their central 95% (2.5 to 97.5 percentile). The word after it says where the real value lies: above, inside or "
             f"below that band. {ladder_table.parameter_text(ctx['n_networks'])}", "",
             "## The real network", ""] + real_table(get, versions, ladder.GROUPS) + [""]
    lines += ["## The rungs", "", "- " + "\n- ".join(f"{SHORT[r]}: {ladder.RUNG_LABELS[r]}" for r in ladder.RUNGS), "",
              "### Mean of the last 12 months", ""] + rung_table(get, versions, SERIES, "last12")
    lines += ["", "### Change of the monthly share from the first to the last 12 months", ""] + rung_table(get, versions, SERIES[:2], "change")
    lines += ["", "### Months above / inside / below the band", "", "In how many months the real monthly share lies above, inside and below the band that a rung gives for that month.", ""]
    lines += months_table(get, versions) + ["", "## k_max over N", ""] + kmax_table(get, versions) + [""]
    lines += section
    lines += ["## The matched base models", "",
              f"Of the links inside the subtree of each matched base model and its instruct model, the share that goes to the top models of that subtree. The simulated cells read n/a: "
              f"{score_table.BASE_REASON}.", ""] + base_table(get, versions) + [""]
    lines += gap_lines(get, versions) + ctx["steps"] + score_table.held_out_section()
    lines += ["## Wording", "", "Results are what the networks are consistent with under these comparisons, not statements about why models gain children.", "",
              "## Run", "", f"`python rq2_growth/ladder_run.py` (all {ladder_table.request_size(ladder.default_rungs()):,} networks of the {len(ladder.default_rungs())} rungs of its "
              f"request; this note reads the {ladder_table.request_size(ladder.RUNGS):,} of the {len(ladder.RUNGS)} rungs above), then `python rq2_growth/condensation.py`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the figure
def figure(table, versions):
    """Rows: pooled and the four families; columns: the versions, and k_max over N at the right. Per month the real top-1 (thin) and top-10 share (thick) in
    black over the 95% bands of M1, M2, M3 and the joint fit; at the right the median and band of every rung on every version, the real value as a black mark."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(ladder.GROUPS), len(versions) + 1, figsize=(4.2 * len(versions) + 3.6, 2.5 * len(ladder.GROUPS) + 1.2), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0] * len(versions) + [0.8]})
    months = [turnover.month_label(m) for m in turnover.window_months()]
    x = np.arange(len(months))
    ticks = [i for i, m in enumerate(months) if m.endswith("-01")]
    for i, group in enumerate(ladder.GROUPS):
        mine = table[table["group"] == group]
        for j, version in enumerate(versions):
            ax = axes[i][j]
            part = mine[mine["version"] == version]

            def series(network, top):
                return part[(part["network"] == network) & (part["reading"] == "month") & (part["top"] == top)]
            for rung in BAND_RUNGS:
                for top in TOPS:
                    rows = series(rung, top)
                    ax.fill_between(x, rows["lo"].to_numpy(float), rows["hi"].to_numpy(float), facecolor=RUNG_COLORS[rung], alpha=0.30 if top == 10 else 0.18, linewidth=0, zorder=2)
                    ax.plot(x, rows["share"].to_numpy(float), color=RUNG_COLORS[rung], linewidth=0.9, linestyle="-" if top == 10 else "--", zorder=3)
            for top, width in ((10, 2.6), (1, 1.0)):
                ax.plot(x, series(REAL, top)["share"].to_numpy(float), color="black", linewidth=width, label=f"real network, top {top}", zorder=5)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(ticks)
            ax.set_xticklabels([months[t][:4] for t in ticks])
            if i == 0:
                ax.set_title(version)
            if j == 0:
                ax.set_ylabel(f"{GROUP_TEXT[group]}\nshare of the month's links", color=load.FAMILY_COLORS.get(group, "black"))
        ax, width = axes[i][len(versions)], len(ladder.RUNGS) + 2
        for j, version in enumerate(versions):
            part = mine[(mine["version"] == version) & (mine["reading"] == KMAX)].set_index("network")
            for r, rung in enumerate(ladder.RUNGS):
                row = part.loc[rung]
                ax.vlines(j * width + r, row["lo"], row["hi"], color=RUNG_COLORS[rung], linewidth=3.0, zorder=2)
                ax.plot([j * width + r], [row["share"]], marker="o", markersize=3.5, color=RUNG_COLORS[rung], zorder=3)
            ax.hlines(part.loc[REAL, "share"], j * width - 0.7, j * width + len(ladder.RUNGS) - 0.3, color="black", linewidth=1.8, zorder=4)
        ax.set_yscale("log")
        ax.set_xticks([j * width + (len(ladder.RUNGS) - 1) / 2 for j in range(len(versions))])
        ax.set_xticklabels(versions, fontsize=7)
        ax.set_ylabel("largest model's children / models", fontsize=8)
        if i == 0:
            ax.set_title("k_max over N at the end")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles += [Patch(facecolor=RUNG_COLORS[r], alpha=0.6) for r in ladder.RUNGS]
    labels += [SHORT[r] + ("" if r in BAND_RUNGS else " (right only)") for r in ladder.RUNGS]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.012))
    fig.text(0.5, 0.004, "Bands: central 95% of the networks of a rung; solid coloured line: median of the top 10 share, dashed: of the top 1 share.", fontsize=8, ha="center", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return fig


# ---------------------------------------------------------------- the stage
def main(argv=None):
    args = build_parser().parse_args(argv)
    versions = [v for v in load.VERSIONS if v in args.versions]
    provisional = bool(args.provisional)
    if len(versions) < len(load.VERSIONS) and not provisional:
        print("error: a --versions subset would write a final-looking table; pass --provisional", file=sys.stderr)
        return 2

    # (a) the inputs, all read before anything is written
    try:
        rungs = {v: {(g, r): read_rung(v, g, r) for g in ladder.GROUPS for r in ladder.RUNGS} for v in versions}
        real = {v: real_side(v) for v in versions}
        steps = score_table.step_section()
    except (Missing, ladder_table.StampMismatch, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (b) the table, the numbers and the note
    table = table_frame([row for v in versions for row in table_rows(v, real[v], rungs[v], provisional)])
    n_networks = len(rungs[versions[0]][("pooled", ladder.RUNGS[0])][KMAX])
    rows = [("", "", "", "provisional", provisional), ("", "", "", "n_networks", n_networks), ("", "", "", "n_months", len(turnover.window_months())),
            ("", "", "", "level_limit", LEVEL), ("", "", "", "band_low", validation_rule.BAND[0]), ("", "", "", "band_high", validation_rule.BAND[1]),
            ("", "", "", "rule_stamp_code", validation_rule.rule_stamp())]
    numbers = numbers_frame([(STAGE, *row) for row in rows + [row for v in versions for row in number_rows(v, real[v], rungs[v])]])
    text = render_note(numbers, versions, {"provisional": provisional, "n_networks": n_networks, "steps": steps})

    # (c) everything is there: write
    print(f"wrote {load.save_table(table, STAGE, RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, f'numbers_{STAGE}', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / f'{STAGE}.md')}")
    print(f"wrote {load.save_fig(figure(table, versions), STAGE, RQ)}")
    print(f"result: {len(table):,} rows, {len(versions)} versions, {n_networks} networks per rung and group{' (provisional)' if provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
