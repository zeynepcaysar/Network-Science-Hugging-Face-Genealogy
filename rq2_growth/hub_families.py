"""RQ2 hub rows per model family: how fast each family's hub list turns over, how much of its new attention goes to young models and
whether its early models are its big ones, on the three network versions (AGE-02, AGE-03; D-07, D-08, D-09, D-15). This stage may be
dropped without changing a required result: it writes files of its own, and every output of the hub, first-mover and release stages
keeps its bytes.

Run:   python rq2_growth/hub_families.py [--versions full no_swarm quant_collapsed] [--provisional]
       A --versions subset needs --provisional (the run then says so in numbers_hub_families.csv and writes no note); without it the
       run exits 2 and writes nothing. One process, no simulated network.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec): per version the
       pooled four-family network, replayed over the window of the headline stages (rq2lib.fitness_real.window). The pooled rows of
       the note are quoted from the committed results/rq2/numbers_hubs.csv (plan 07-02) and numbers_first_movers.csv (plan 07-12),
       never recomputed; a missing one stops the run (exit 1) and names the stage that writes it.
Steps: per version and family (a model of two families counts in both, as in Phase 5; rq2lib.groups.family_mask):
       (1) Turnover (D-07): the monthly top 20 among the family's own models from 2024-01 to 2026-10, ranked by the children received
       in the month ("new", the headline) and by all children so far ("total"), ties by node index; a month in which fewer than 20 of
       the family's models have a positive count has no list and is skipped (as in plan 07-02). Median overlap of consecutive lists
       and the number of models ever listed. (2) Young share (D-08): per month and for the last 12 months pooled, the share of the
       family's counted hits whose parent entered the pool strictly less than 90 (headline), 30 and 365 days before the child.
       (3) First movers (D-09): per upload month the mean final children and the mean children in the first 12 months, and the
       Spearman correlation of upload month with both, among the family's models with an upload month. A delayed parent (undated, or
       dated after its first child) has none and is left out of this block only; those with at least NAME_MIN_CHILDREN children are named in the note.
Cut-offs: MIN_OVERLAPS, MIN_MONTH_HITS and MIN_MODELS, set and tested (tests/test_hub_families.py) before any family row was computed;
       they do not change after a family row has been seen. A cell whose count is below its cut-off has no value, keeps its count and
       is marked too_thin; the note prints it as n/a with the count.
Output (results/rq2/, HFG_RESULTS replaces results/): hub_families.csv (version, family, block "turnover", "young" or "first_movers",
       measure, month (empty for a summary), value, n (the count the value rests on, always there), too_thin; value is empty where
       too_thin is True), numbers_hub_families.csv and hub_families.md (a complete run only: all three versions). Written only through
       load.save_table and note.write_note with 8 significant digits; no file holds a date or time of the run, so a rerun gives the
       same bytes. A failed input stops the run before anything is written.
Coverage: three versions x four families x two rankings, three age limits and the first-mover measures. A family is described and not
       tested: there is no simulated network per family, because a simulated attachment is not restricted to a family.
Held-out data (D-15): everything is read on the real network; rq2lib.turnover refuses a network grown with aging (rq2lib.heldout),
       and the note declares which held-out statistics were seen. No Phase 8 parameter may be chosen from a family row.
Exit codes: 0 done; 1 an input failed (nothing is written); 2 a partial run without --provisional or a bad argument.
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

import load  # noqa: E402
from rq2lib import events, fitness_real, groups, heldout, note, params, rankcorr, turnover  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import number_of  # noqa: E402

STAGE = "hub_families"
RQ = "rq2"
# The cut-offs. They were set, with their test (tests/test_hub_families.py), before the first family row was computed, and nothing
# about them changes after a family row has been seen (T-07-25).
MIN_OVERLAPS = 12      # pairs of consecutive months that both have a list, for a median overlap
MIN_MONTH_HITS = 100   # counted hits of the family, for a young share (a month, or the last 12 months pooled)
MIN_MODELS = 30        # models, for the mean of an upload month and for a correlation
NAME_MIN_CHILDREN = 100  # the models left out that the note names: those with at least this many children (a display rule, no value depends on it)
RECENT_MONTHS = 12     # the young share of the last 12 months of the window is one number per family
BLOCKS = ("turnover", "young", "first_movers")
COLUMNS = ("version", "family", "block", "measure", "month", "value", "n", "too_thin")
OUTPUTS = ("hub_families.csv", "numbers_hub_families.csv", "hub_families.md")
QUOTED = {"hubs": "numbers_hubs.csv", "movers": "numbers_first_movers.csv"}
QUOTED_PLAN = {"hubs": "plan 07-02 (python rq2_growth/hubs.py)", "movers": "plan 07-12 (python rq2_growth/first_movers.py)"}
FIRST_MOVER_MEASURES = ("spearman_final_children", "spearman_first_year_children")
NAN = float("nan")


# ---------------------------------------------------------------- cells and rows
def cell(value, n, minimum):
    """(value, n, too_thin): the value as a float, NaN and too_thin True when the count n is below the cut-off `minimum`.

    A value that does not exist (NaN) at an adequate count is missing and is not called too thin.
    """
    n = int(n)
    thin = n < minimum
    return (NAN if thin else float(value)), n, bool(thin)


def month_text(month):
    """'YYYY-MM' of a month number (months since 1970-01)."""
    return turnover.month_label(month)


def make_row(version, family, block, measure, month, cell_):
    """One row of hub_families.csv as a dict; cell_ is the result of cell()."""
    value, n, thin = cell_
    return {"version": version, "family": family, "block": block, "measure": measure, "month": month, "value": value, "n": n,
            "too_thin": thin}


def family_masks(net):
    """{family: bool per node} in params.FAMILIES order: a model of two families is in both masks (Phase 5)."""
    heldout.refuse_aging(net)
    return {family: groups.family_mask(net, family) for family in params.FAMILIES}


def n_in_two_families(masks):
    """The number of models that are in two or more of the family masks."""
    return int((np.sum([np.asarray(m, np.int64) for m in masks.values()], axis=0) >= 2).sum())


# ---------------------------------------------------------------- block 1: turnover (D-07)
def turnover_rows(net, version, family, mask):
    """The turnover rows of one family: per ranking the median overlap (n = pairs of consecutive months with a list) and the models ever listed.

    The top 20 is taken among the family's own models (node_mask). The overlap needs MIN_OVERLAPS pairs. The number of models ever listed
    is a count, always shown; its n is the number of months with a list.
    """
    heldout.refuse_aging(net)
    months = turnover.window_months()
    rows = []
    for mode in turnover.MODES:
        tops = turnover.monthly_top(net, months, mode, node_mask=mask)
        overlaps = turnover.overlap_series(tops, months)
        pairs = int(np.isfinite(overlaps).sum())
        rows.append(make_row(version, family, "turnover", f"median_overlap_{mode}", "", cell(turnover.median_overlap(overlaps), pairs, MIN_OVERLAPS)))
        nodes, _ = turnover.time_in_top(tops)
        listed = sum(t is not None for t in tops)
        rows.append(make_row(version, family, "turnover", f"ever_in_top_{mode}", "", (float(len(nodes)), listed, False)))
    return rows


# ---------------------------------------------------------------- block 2: young share (D-08)
def young_rows(net, rep, version, family, mask):
    """The young-share rows of one family at the three limits: one per month of the window, and the last RECENT_MONTHS months pooled.

    n is the number of counted hits of the family behind the share (a month, or the pooled months); a share needs MIN_MONTH_HITS.
    """
    heldout.refuse_aging(net)
    months = turnover.window_months()
    rows = []
    for days in turnover.YOUNG_DAYS:
        got = turnover.young_share_by_month(net, rep, months, days, node_mask=mask)
        for j, month in enumerate(months):
            rows.append(make_row(version, family, "young", f"young_share_{days}d", month_text(month), cell(got["share"][j], got["hits"][j], MIN_MONTH_HITS)))
        hits, young = int(got["hits"][-RECENT_MONTHS:].sum()), int(got["young"][-RECENT_MONTHS:].sum())
        rows.append(make_row(version, family, "young", f"young_share_recent_{days}d", "", cell(young / hits if hits else NAN, hits, MIN_MONTH_HITS)))
    return rows


# ---------------------------------------------------------------- block 3: first movers (D-09)
def spearman(x, y):
    """Spearman correlation (average ranks); NaN with fewer than 3 pairs or a constant variable (as in first_movers.py)."""
    if len(x) < 3:
        return NAN
    rx, ry = rankcorr.ranks(x), rankcorr.ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return NAN
    return float(np.corrcoef(rx, ry)[0, 1])


def mover_summary_rows(frame, mask, version, family):
    """The first-mover rows of one family from a turnover.first_movers frame: the models whose node is in `mask` (bool per node).

    Per upload month the mean final children and the mean children in the first 12 months (the models old enough), each with the number of
    models it rests on (a mean needs MIN_MODELS); and the Spearman correlation of upload month with both, among the models with at least
    one such child (a correlation needs MIN_MODELS of them).
    """
    part = frame[np.asarray(mask, bool)[frame["node"].to_numpy(np.int64)]]
    month = part["upload_month"].to_numpy(np.int64)
    final = part["final_children"].to_numpy(np.float64)
    first = part["first_year_children"].to_numpy(np.float64)
    old = np.isfinite(first)
    rows = []
    for m in np.unique(month):
        here = month == m
        n_final, n_first = int(here.sum()), int((here & old).sum())
        rows.append(make_row(version, family, "first_movers", "mean_final_children", month_text(m),
                             cell(final[here].mean() if n_final else NAN, n_final, MIN_MODELS)))
        rows.append(make_row(version, family, "first_movers", "mean_first_year_children", month_text(m),
                             cell(first[here & old].mean() if n_first else NAN, n_first, MIN_MODELS)))
    has, has_first = final > 0, old & (first > 0)
    rows.append(make_row(version, family, "first_movers", "spearman_final_children", "",
                         cell(spearman(month[has], final[has]), int(has.sum()), MIN_MODELS)))
    rows.append(make_row(version, family, "first_movers", "spearman_first_year_children", "",
                         cell(spearman(month[has_first], first[has_first]), int(has_first.sum()), MIN_MODELS)))
    return rows


def mover_rows(net, rep, end, version, family, mask):
    """The first-mover rows of one family on a net: turnover.first_movers, then mover_summary_rows."""
    heldout.refuse_aging(net)
    return mover_summary_rows(turnover.first_movers(net, rep, end), mask, version, family)


def left_out(net, rep, end, mask, named_min=NAME_MIN_CHILDREN):
    """{n, children, named} of the family's models that the first-mover block leaves out: delayed parents (dated after their first child) and undated models.

    children is the number of children dated before `end` of those models; named is a list of (id, children) of those with at least
    `named_min` children, most children first (ties by node index). The turnover and young-share rows count every child, so these
    models are left out of the first-mover block only.
    """
    heldout.refuse_aging(net)
    entry = np.asarray(rep["entry_sec"], np.int64)
    out = np.asarray(mask, bool) & (np.asarray(rep["delayed"], bool) | (entry == load.NO_TIME))
    children = np.bincount(net.parent[net.t < end], minlength=net.n_nodes)
    nodes = np.flatnonzero(out)
    order = np.lexsort((nodes, -children[nodes]))
    big = [n for n in nodes[order] if children[n] >= named_min]
    return {"n": int(len(nodes)), "children": int(children[nodes].sum()), "named": [(str(net.ids[n]), int(children[n])) for n in big]}


# ---------------------------------------------------------------- the table and the numbers
def typed_table(rows):
    """hub_families.csv as a typed frame in COLUMNS order: text as str, n as Int64, too_thin as bool, value at 8 significant digits."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in ("version", "family", "block", "measure", "month"):
        frame[column] = frame[column].astype(str)
    frame["n"] = pd.to_numeric(frame["n"]).astype("Int64")
    frame["too_thin"] = frame["too_thin"].astype(bool)
    frame["value"] = pd.to_numeric(frame["value"]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def summary_numbers(rows):
    """Numbers-file tuples (version, family, series, name, value) of the summary rows (month empty): the value and, beside it, its count."""
    out = []
    for r in rows:
        if r["month"] != "":
            continue
        measure = r["measure"]
        if measure.startswith("median_overlap_"):
            series, name, count = measure.rsplit("_", 1)[1], "median_overlap", "n_overlaps"
        elif measure.startswith("ever_in_top_"):
            series, name, count = measure.rsplit("_", 1)[1], "ever_in_top", "n_months_listed"
        elif measure.startswith("young_share_recent_"):
            series, name, count = measure.rsplit("_", 1)[1], "young_share_recent", "young_hits_recent"
        elif measure == "spearman_final_children":
            series, name, count = "", measure, "n_with_child"
        elif measure == "spearman_first_year_children":
            series, name, count = "", measure, "n_with_first_year_child"
        else:
            raise ValueError(f"no numbers name for the summary measure {measure!r}")
        out += [(r["version"], r["family"], series, name, r["value"]), (r["version"], r["family"], series, count, r["n"])]
    return out


# ---------------------------------------------------------------- the quoted pooled rows
def read_quoted(kind):
    """The numbers file of plan 07-02 (kind "hubs") or 07-12 ("movers") as text; FileNotFoundError names the stage that writes it."""
    path = load.results_dir(RQ) / QUOTED[kind]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage of {QUOTED_PLAN[kind]}: the pooled rows are quoted from it")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(frame.columns) != ["stage", "version", "family", "series", "name", "value"]:
        raise ValueError(f"{path} is not a numbers file")
    return frame


def quoted_value(quoted, version, series, name):
    """The text of one quoted pooled number (family 'real'); KeyError naming the file when it is missing."""
    return number_of(quoted, version, "real", name, series)


def quoted_provisional(quoted):
    """True when the quoted numbers file says it comes from a provisional run."""
    rows = quoted[(quoted["version"] == "") & (quoted["name"] == "provisional")]
    return bool(len(rows)) and rows["value"].iloc[0] == "True"


# ---------------------------------------------------------------- the generated note
WARNING = ("Family rows are description only: no family row enters a claim, a label, a threshold or a parameter, and no Phase 8 parameter may "
           "be chosen from them (D-15).")
WORDING = ("Wording: results are what the data are consistent with under these comparisons, not statements about why models gain "
           "children.")
TESTED_SENTENCE = ("A family is described and not tested: there is no network grown without aging per family (a simulated "
                   "attachment is not restricted to a family), so no row below is set against a null, and a null cell would read n/a. "
                   "Two families whose values lie close are compared by eye and not called different.")


def plain(value):
    """A count as 1,234."""
    return note.count(float(value))


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: numbers (this stage's numbers frame as text), hubs and movers (the two quoted
    numbers frames), versions. Every number in it is read from one of the three frames."""
    numbers, hubs, movers, versions = ctx["numbers"], ctx["hubs"], ctx["movers"], ctx["versions"]

    def get(version, family, series, name):
        return number_of(numbers, version, family, name, series)

    def value_or_na(text, count_text, unit):
        return f"n/a ({plain(count_text)} {unit})" if text == "" else note.g3(text)

    def quoted_cell(frame, version, series, name):
        text = quoted_value(frame, version, series, name)
        return "n/a" if text == "" else note.g3(text)

    top, recent, name_min = get("", "", "", "top"), get("", "", "", "recent_months"), plain(get("", "", "", "name_min_children"))
    head, short, long_ = (get("", "", "", n) for n in ("young_days_headline", "young_days_short", "young_days_long"))
    first, last = get("", "", "", "first_month"), get("", "", "", "last_month")
    min_overlaps, min_hits, min_models = (get("", "", "", n) for n in ("min_overlaps", "min_month_hits", "min_models"))
    series = {"headline": f"{head}d", "short": f"{short}d", "long": f"{long_}d"}
    lines = ["# Hub turnover, young share and first movers per family (AGE-02, AGE-03)", "",
             f"The hub rows of the pooled network (hubs.md, first_movers.md), cut by model family: Llama, Mistral, Qwen and Gemma, on the "
             f"{', '.join(versions[:-1])} and {versions[-1]} versions. Pooled stays the headline: every table starts with the pooled row, "
             "quoted from the committed numbers of the pooled stages, and the family rows follow it. A model of two families counts in both "
             "family rows. Generated by `rq2_growth/hub_families.py` from the frozen v1 data.", "",
             TESTED_SENTENCE, "",
             f"A cell rests on a count, and where the count is below its cut-off the table prints n/a with the count and no value. The cut-offs "
             f"were set before any family row was computed: {min_overlaps} pairs of consecutive months with a list for a median overlap, "
             f"{min_hits} counted hits for a young share and {min_models} models for a mean of an upload month or a correlation.", ""]
    if ctx.get("quoted_provisional"):
        lines += ["The pooled rows are quoted from a provisional run of the pooled stages.", ""]
    lines += ["## Hub turnover (D-07)", "",
              f"The monthly top {top} among a family's own models, from {first} to {last}, ranked by the children received in the month (new, "
              "the headline) and by all children received before the month (total). Overlap is the share of a month's list that was also in "
              "the previous month's list; a month in which fewer than "
              f"{top} of the family's models have a positive count has no list and is skipped. Each cell is the median overlap, then the number of "
              f"models ever listed.", ""]
    for version in versions:
        lines += [f"**{version}**", "", "| row | median overlap, new | median overlap, total | models ever listed, new | models ever listed, total |",
                  "|---|---|---|---:|---:|",
                  f"| pooled (quoted) | {quoted_cell(hubs, version, 'new', 'median_overlap')} | {quoted_cell(hubs, version, 'total', 'median_overlap')} | "
                  f"{plain(quoted_value(hubs, version, 'new', 'ever_in_top'))} | {plain(quoted_value(hubs, version, 'total', 'ever_in_top'))} |"]
        for family in params.FAMILIES:
            cells = [value_or_na(get(version, family, mode, "median_overlap"), get(version, family, mode, "n_overlaps"), "overlaps")
                     for mode in turnover.MODES]
            ever = [f"{plain(get(version, family, mode, 'ever_in_top'))}" if get(version, family, mode, "n_months_listed") != "0"
                    else "none (no month has a list)" for mode in turnover.MODES]
            lines.append(f"| {family} | {cells[0]} | {cells[1]} | {ever[0]} | {ever[1]} |")
        lines.append("")
    lines += ["## Share of new links that go to young models (D-08)", "",
              f"A link goes to a young model when the parent entered the pool strictly less than a limit before the child. Each cell pools the "
              f"last {recent} months of the window and counts the family's counted hits only; the headline limit is {head} days, with {short} "
              f"and {long_} days beside it. The last column is the number of hits behind the headline cell.", ""]
    for version in versions:
        lines += [f"**{version}**", "",
                  f"| row | {head} days | {short} days | {long_} days | hits behind the {head}-day cell |", "|---|---|---|---|---:|",
                  f"| pooled (quoted) | {quoted_cell(movers, version, series['headline'], 'young_share_recent')} | "
                  f"{quoted_cell(movers, version, series['short'], 'young_share_recent')} | "
                  f"{quoted_cell(movers, version, series['long'], 'young_share_recent')} | n/a |"]
        for family in params.FAMILIES:
            hits = get(version, family, series["headline"], "young_hits_recent")
            cells = [value_or_na(get(version, family, series[key], "young_share_recent"), get(version, family, series[key], "young_hits_recent"),
                                 "hits") for key in ("headline", "short", "long")]
            lines.append(f"| {family} | {cells[0]} | {cells[1]} | {cells[2]} | {plain(hits)} |")
        lines.append("")
    lines += ["## First movers (D-09)", "",
              "Whether the models uploaded early are the ones with many children, as the Spearman correlation of a model's upload month with "
              "its final children and with its children in its first 12 months (models at least that old at the window end), among the models "
              "with at least one such child. A negative value goes with early models having more children. The table by upload month is in "
              "hub_families.csv. Models without an upload month are left out of this block (see Models left out).", ""]
    for version in versions:
        lines += [f"**{version}**", "",
                  "| row | upload month and final children | upload month and first-year children | models with a child | models with a first-year child |",
                  "|---|---|---|---:|---:|",
                  f"| pooled (quoted) | {quoted_cell(movers, version, '', 'spearman_final_children')} | "
                  f"{quoted_cell(movers, version, '', 'spearman_first_year_children')} | "
                  f"{plain(quoted_value(movers, version, '', 'n_with_child'))} | {plain(quoted_value(movers, version, '', 'n_with_first_year_child'))} |"]
        for family in params.FAMILIES:
            lines.append(f"| {family} | {value_or_na(get(version, family, '', 'spearman_final_children'), get(version, family, '', 'n_with_child'), 'models')} | "
                         f"{value_or_na(get(version, family, '', 'spearman_first_year_children'), get(version, family, '', 'n_with_first_year_child'), 'models')} | "
                         f"{plain(get(version, family, '', 'n_with_child'))} | {plain(get(version, family, '', 'n_with_first_year_child'))} |")
        lines.append("")
    lines += ["## Models left out", "",
              "The first-mover rows need an upload month, so a model dated after its first child (a delayed parent) or without a date is left "
              f"out of them; the turnover and young-share rows count every child. For each family the models with at least {name_min} children "
              "are named, with their children; the others are in the count.", ""]
    for version in versions:
        for family in params.FAMILIES:
            n = int(get(version, family, "", "n_left_out"))
            named = [(get(version, family, str(r), "left_out_id"), get(version, family, str(r), "left_out_children"))
                     for r in range(1, int(get(version, family, "", "n_left_out_named")) + 1)]
            detail = ": " + ", ".join(f"`{i.replace('|', chr(92) + '|').replace('`', chr(39))}` ({plain(c)})" for i, c in named) if named else ""
            lines.append(f"- {version}, {family}: " + (f"{plain(n)} model{'s' if n != 1 else ''} with {plain(get(version, family, '', 'children_left_out'))} "
                                                       f"children{detail}." if n else "none."))
        lines.append("")
    lines += ["## Matched base models", "",
              "The four matched base models keep their own rows in `hubs.md` (turnover), `first_movers.md` (young share, first movers) and "
              "`aging_spread.md` (fitness with aging in the kernel); this note does not repeat them.", "",
              "## Held-out data", "", heldout.HELD_OUT_DECLARATION, "", WARNING, "",
              "## Coverage", "",
              f"- Versions: {', '.join(versions)}; the universe is the pooled four-family network of each version, read as it is "
              f"(no network grown with aging, no simulated network).",
              f"- Months: {first} to {last}, {get('', '', '', 'n_months')} months; the young share pools the last {recent}.",
              f"- Models of two families, counted in both family rows: " + "; ".join(f"{v}: {plain(get(v, '', '', 'n_in_two_families'))}" for v in versions) + ".",
              f"- {WORDING}", "", "## Run", "", "`python rq2_growth/hub_families.py`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--provisional", action="store_true", help="allow a --versions subset; the run is marked provisional in numbers_hub_families.csv")
    args = ap.parse_args()
    partial = set(args.versions) != set(load.VERSIONS)
    if partial and not args.provisional:
        print("error: a --versions subset would write final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    print(f"note: {len(versions)} version(s){' (provisional)' if args.provisional else ''}", flush=True)

    # (a) the quoted pooled numbers and the window, read before anything is run: a missing file stops the run here
    try:
        quoted = {kind: read_quoted(kind) for kind in QUOTED}
        for version in versions:  # every number the note quotes must be there
            for kind, series, name in (("hubs", "new", "median_overlap"), ("hubs", "total", "median_overlap"), ("hubs", "new", "ever_in_top"),
                                       ("hubs", "total", "ever_in_top"), ("movers", "", "spearman_final_children"),
                                       ("movers", "", "spearman_first_year_children"), ("movers", "", "n_with_child"),
                                       ("movers", "", "n_with_first_year_child"),
                                       *(("movers", f"{d}d", "young_share_recent") for d in turnover.YOUNG_DAYS)):
                quoted_value(quoted[kind], version, series, name)
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (b) one version at a time: the pooled four-family net, replayed once, then the four families
    rows, numbers = [], []
    per_version = {}
    for version in versions:
        net = load.load_net(version, families=params.FAMILIES)
        print(f"note: {version}: {net.n_nodes:,} nodes, {net.n_edges:,} edges", flush=True)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
        masks = family_masks(net)
        frame = turnover.first_movers(net, rep, end)
        per_version[version] = {"n_in_two_families": n_in_two_families(masks)}
        for family in params.FAMILIES:
            mask = masks[family]
            made = turnover_rows(net, version, family, mask) + young_rows(net, rep, version, family, mask) + mover_summary_rows(frame, mask, version, family)
            rows += made
            numbers += summary_numbers(made)
            out = left_out(net, rep, end, mask)
            numbers += [(version, family, "", "n_left_out", out["n"]), (version, family, "", "children_left_out", out["children"]),
                        (version, family, "", "n_left_out_named", len(out["named"])),
                        (version, family, "", "n_models_first_movers", int(mask[frame["node"].to_numpy(np.int64)].sum()))]
            for rank, (model, children) in enumerate(out["named"], start=1):
                numbers += [(version, family, str(rank), "left_out_id", model), (version, family, str(rank), "left_out_children", children)]
            print(f"note: {version} {family}: {int(mask.sum()):,} models, {out['n']:,} left out of the first movers", flush=True)
        numbers.append((version, "", "", "n_in_two_families", per_version[version]["n_in_two_families"]))
        del net, rep, frame
    months = turnover.window_months()
    quoted_prov = any(quoted_provisional(q) for q in quoted.values())
    numbers += [("", "", "", name, value) for name, value in (
        ("min_overlaps", MIN_OVERLAPS), ("min_month_hits", MIN_MONTH_HITS), ("min_models", MIN_MODELS), ("name_min_children", NAME_MIN_CHILDREN),
        ("top", turnover.TOP), ("first_month", turnover.FIRST_MONTH), ("last_month", turnover.LAST_MONTH), ("n_months", len(months)),
        ("recent_months", RECENT_MONTHS), ("young_days_headline", turnover.YOUNG_DAYS[0]), ("young_days_short", turnover.YOUNG_DAYS[1]),
        ("young_days_long", turnover.YOUNG_DAYS[2]), ("first_year_months", turnover.FIRST_YEAR_MONTHS),
        ("provisional", bool(args.provisional)), ("quoted_provisional", bool(quoted_prov)))]

    # (c) the table, the numbers file and, for a complete run, the note
    table = typed_table(rows)
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(table, 'hub_families', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_hub_families', RQ, float_format=params.FLOAT_FORMAT)}")
    if not partial:
        text = render_note({"numbers": numbers_df, "hubs": quoted["hubs"], "movers": quoted["movers"], "versions": versions,
                            "quoted_provisional": quoted_prov})
        print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'hub_families.md')}")
    else:
        print("note: hub_families.md is written by a complete run only (all versions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
