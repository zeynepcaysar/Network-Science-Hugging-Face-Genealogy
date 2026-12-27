"""The scores from before the correction of 2026-12-27, and the section "Corrected after the first score" of the three notes (MODEL-03, MODEL-04; CR-01, CR-02, WR-03).

The code review of Phase 8 found two errors after the rungs had been scored. The owner decided to correct both and to grow the networks they reach again. So that a reader can
see what the correction moved, the counted rows of commit COMMIT for everything that could change are frozen in results/rq2/before_correction.csv
(rq2_growth/freeze_before_correction.py, a copy out of the history that is made once), and ladder_table.md, family_holdout.md and forecast.md print them beside the present rows.

results/rq2/before_correction.csv, COLUMNS in this order: commit; table (ladder_table, family_holdout or forecast, the csv it is from); version, group, rung, statistic; real,
median, lo, hi, direction and fails as they stood there. Rows: the counted rows of M1 and M2 in all three tables, those of M3 in the forecast, and in the family hold-out the
top-20 overlap of the other rungs, whose real side changed with the order of ties.
"""
import pandas as pd

import load
from rq2lib.numbers import as_bool

RQ = "rq2"
NAME = "before_correction"
COMMIT = "45be1d0"
DATE = "2026-12-27"
STAGE = "rq2_growth/freeze_before_correction.py"
COLUMNS = ("commit", "table", "version", "group", "rung", "statistic", "real", "median", "lo", "hi", "direction", "fails")
NUMERIC = ("real", "median", "lo", "hi")
TITLE = "## Corrected after the first score"
CHANGED = {"ladder_table": ("M1", "M2"), "family_holdout": ("M1", "M2"), "forecast": ("M1", "M2", "M3")}   # the rungs whose networks were grown again
TIES = "top20_overlap"   # in the family hold-out the real value of it was read in another order of ties

OFFSET_TEXT = ("**The offset of M1 and M2.** Both rungs grow with weight k + a, that is with beta 1, but until then they took the a that had been fitted together with a free beta. a and "
               "beta move together, so that a does not belong to beta 1: the pair is not a fit of anything. The a is now the one that maximises the same likelihood on the same links with "
               "beta held at 1, and the fitness spread of M2 is read under that kernel.")
UNCHANGED_TEXT = ("**What was not changed.** The rule that scores a rung, the statistics, the percentiles, the votes, the seeds and the steps are those from before the first score, and so are the "
                  "parameters and the networks of every rung that is not in the table below.")


def frozen_rows(tables):
    """The rows of before_correction.csv from {table: the text frame of its csv at COMMIT}."""
    out = []
    for table, rungs in CHANGED.items():
        frame = tables[table]
        counted = frame[frame["role"] == "counted"]
        keep = counted["rung"].isin(rungs) | ((counted["statistic"] == TIES) & (table == "family_holdout"))
        out.append(counted[keep].assign(commit=COMMIT, table=table))
    return pd.concat(out, ignore_index=True)[list(COLUMNS)]


def read(table):
    """The frozen rows of one table, typed; None when the file is not there (a fixture)."""
    if table not in CHANGED:
        raise ValueError(f"table must be one of {tuple(CHANGED)}, not {table!r}")
    path = load.results_dir(RQ) / f"{NAME}.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != COLUMNS or set(frame["commit"]) != {COMMIT}:
        raise ValueError(f"{path} does not hold the columns {COLUMNS} of commit {COMMIT}; run {STAGE}")
    frame = frame[frame["table"] == table].reset_index(drop=True)
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    frame["fails"] = [None if text == "" else as_bool(text) for text in frame["fails"]]
    return frame


def _g3(value):
    return "n/a" if value is None or pd.isna(value) else format(float(value), ".3g")


def _side(row):
    """The cells real, median, band and fails of a row."""
    if row is None or pd.isna(row["median"]):
        return ["n/a" if row is None else _g3(row["real"]), "no estimate", "", ""]
    band = f"up to {_g3(row['hi'])}" if row["statistic"] == "degree_shape" else f"{_g3(row['lo'])} to {_g3(row['hi'])}"
    return [_g3(row["real"]), _g3(row["median"]), band, "yes" if row["fails"] else "no"]


def _count(rows):
    scored = [r for r in rows if r is not None and not pd.isna(r["median"])]
    return f"{sum(bool(r['fails']) for r in scored)} of {len(scored)}" if scored else "no estimate"


def section(table, frame, short, label, extra=()):
    """The lines of the section: what was wrong, how it was found, what was changed and what not, and old against new row by row; [] without the frozen file.

    frame is the typed table of the stage (version, group, rung, statistic, real, median, lo, hi, fails), short and label the names of the rungs and of the statistics in the
    note, extra further paragraphs of the stage.
    """
    old = read(table)
    if old is None:
        return []
    now = {(r["version"], r["group"], r["rung"], r["statistic"]): r for r in frame.to_dict("records")}
    pairs = [(r, now.get((r["version"], r["group"], r["rung"], r["statistic"]))) for r in old.to_dict("records")]
    pairs = [(a, b) for a, b in pairs if a["version"] in set(frame["version"])]
    main, ties = ([p for p in pairs if (p[0]["rung"] in CHANGED[table]) == wanted] for wanted in (True, False))
    lines = [TITLE, "",
             f"The scores of this table had been read when, on {DATE}, the review of the code found errors in how some rungs were built. So they were found after the scores had been "
             f"seen. The owner of the analysis decided to correct them and to grow the networks they reach again. The values from "
             f"before the correction stand beside the present ones below; they are those of commit {COMMIT} (before_correction.csv).", "", OFFSET_TEXT, ""]
    for text in extra:
        lines += [text, ""]
    lines += [UNCHANGED_TEXT, ""]
    totals = []
    for rung in CHANGED[table]:
        mine = [p for p in main if p[0]["rung"] == rung]
        totals.append(f"{short[rung]} failed {_count([a for a, _ in mine])} and now fails {_count([b for _, b in mine])}" if any(b is not None and not pd.isna(b["median"]) for _, b in mine)
                      else f"{short[rung]} failed {_count([a for a, _ in mine])} and now has no estimate")
    lines += ["Counted comparisons: " + "; ".join(totals) + ".", ""]
    families = table == "family_holdout"
    lines += ["| version | " + ("family left out | " if families else "") + "rung | statistic | real, before | median, before | 95% band, before | failed | real, now | median, now | 95% band, now | fails |",
              "|---|---|---|" + ("---|" if families else "") + "---:|---:|---|---|---:|---:|---|---|"]
    for a, b in main:
        cells = [a["version"]] + ([a["group"]] if families else []) + [short[a["rung"]], label(a["statistic"], a["group"])] + _side(a) + _side(b)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if ties:
        moved = [(a, b) for a, b in ties if b is not None and b["fails"] is not None and bool(a["fails"]) != bool(b["fails"])]
        said = "; ".join(f"{a['version']}, {a['group']} left out, {short[a['rung']]} (real {_g3(a['real'])} before, {_g3(b['real'])} now, band {_g3(b['lo'])} to {_g3(b['hi'])}: "
                         f"{'fails' if b['fails'] else 'passes'})" for a, b in moved)
        lines += ["Among the rungs whose networks were not grown again, the order of ties changes the outcome of " + (f"{len(moved)}: {said}." if moved else "none."), ""]
    return lines
