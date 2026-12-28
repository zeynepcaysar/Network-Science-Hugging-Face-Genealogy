"""The main results of RQ2 side by side on the three versions of the network (DELIV-01).

Run:   python rq2_growth/robustness.py
       No arguments: it always covers the three versions, so no partial table can look final.
Input: tables that other stages committed in results/rq2/ (HFG_RESULTS replaces results/). It opens no network and needs no data folder.
Steps: each cell is read from one file by key and column (rq2lib.ledger) and compared between the versions.
Output: results/rq2/robustness.md is the note, robustness.csv holds every value with its file, key and column, numbers_robustness.csv
       holds the same values in the layout of every numbers file (series = row id, name = what the value is). Values are the stored
       text of up to 8 significant digits; the note rounds each one once from it. No date of the run: a rerun gives the same bytes.
Exit codes: 0 done; 1 an input is missing or unreadable, or a cell is empty without a known reason (nothing is written);
       2 an argument was given.

It computes no estimate, fits nothing and grows nothing. The reading of a row is the verdict that a stage wrote where there is
one; otherwise the rule below the column "How it was compared" says how the versions are compared. All comparisons are strict
and are made on the stored values, never on the rounded ones: a value exactly on a limit counts as not beyond it.
"""
import argparse
import sys
from collections import namedtuple
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import load  # noqa: E402
from rq2lib import ledger, note, numbers  # noqa: E402

STAGE = "robustness"
RQ = "rq2"
OUTPUTS = ("robustness.csv", "numbers_robustness.csv", "robustness.md")
VERSIONS = load.VERSIONS
COLUMNS = ("table", "id", "result", "version", "group", "value", "lo", "hi", "status", "reason", "rule", "same_reading", "file",
           "key", "column", "format")

# ---------------------------------------------------------------- what a row reads
# One value of a row: `result` says what it is, `file` and `where` find the row ({v} stands for the version), `column` the cell.
# lo and hi are the limits that go with it: another column of the same row (a name) or another row (a change of `where`).
Q = namedtuple("Q", "result file where column fmt lo hi group op")
Got = namedtuple("Got", "raw text lo hi lo_text hi_text", defaults=("", "", "", ""))


def q(result, file, where, column="value", fmt="g3", lo=None, hi=None, group="pooled", op="value"):
    return Q(result, file, where, column, fmt, lo, hi, group, op)


# A row of the first table: cell(e) is the text of one version, reading(e) what is compared between the versions.
Row = namedtuple("Row", "id name takes cell reading compared where")


def same_reading(readings):
    """'yes' when all versions give the same reading."""
    return "yes" if len(set(readings)) == 1 else "no"


def number(got):
    return float(got.raw)


def with_limits(got):
    return f"{got.text} [{got.lo_text}, {got.hi_text}]"


RESULTS = (
    Row("R01", "Kernel exponent beta, four families pooled (1 means: in proportion to popularity)",
        (q("beta", "params_{v}.csv", {"is_primary": "True"}, "beta", lo="beta_lo", hi="beta_hi"),
         q("p_adj", "params_{v}.csv", {"is_primary": "True"}, "p_adj")),
        lambda e: f"{with_limits(e['beta'])}, p {e['p_adj'].text}",
        lambda e: number(e["p_adj"]) < 0.05,
        "Is p below 0.05? p tests whether beta differs from 1.", "kernel_families.md"),
)


# ---------------------------------------------------------------- reading the cells
def _fill(value, version):
    return value.replace("{v}", version)


def read(book, take, version):
    """The Got of one value of one version and the ledger entry of the value itself."""
    file = _fill(take.file, version)
    where = {name: _fill(text, version) for name, text in take.where.items()}
    entry = book.take(file, where, take.column, take.fmt, take.op)
    limits = []
    for limit in (take.lo, take.hi):
        if limit is None:
            limits.append(("", ""))
            continue
        other = ({**where, **limit}, take.column) if isinstance(limit, dict) else (where, limit)
        found = book.take(file, *other, take.fmt, take.op)
        limits.append((found.raw, found.text))
    (lo, lo_text), (hi, hi_text) = limits
    return Got(entry.raw, entry.text, lo, hi, lo_text, hi_text), entry


def record(table, row, result, version, group, entry, got=None, reason="", rule=""):
    """One line of robustness.csv: a computed value with its source, or what was not computed with the reason."""
    computed = got is not None
    return {"table": table, "id": row, "result": result, "version": version, "group": group,
            "value": got.raw if computed else "", "lo": got.lo if computed else "", "hi": got.hi if computed else "",
            "status": "computed" if computed else "not computed", "reason": reason, "rule": rule, "same_reading": "",
            "file": entry.file if entry else "", "key": entry.key if entry else "",
            "column": entry.column if entry else "", "format": entry.format if entry else ""}


def first_table(book, records):
    """(row, texts per version, same reading) for every row of RESULTS; the values go into records."""
    out = []
    for row in RESULTS:
        texts, readings, lines = [], [], []
        for version in VERSIONS:
            values = {}
            for take in row.takes:
                got, entry = read(book, take, version)
                values[take.result if take.group == "pooled" else f"{take.result}:{take.group}"] = got
                lines.append(record("1", row.id, take.result, version, take.group, entry, got, rule=row.compared))
            texts.append(row.cell(values))
            readings.append(row.reading(values))
        same = same_reading(readings)
        records += [{**line, "same_reading": same} for line in lines]
        out.append((row, texts, same))
    return out


def numbers_of(records):
    """The computed values of the records, once each, in the six columns of a numbers file."""
    rows = []
    for line in records:
        if line["status"] != "computed":
            continue
        for suffix, column in (("", "value"), ("_lo", "lo"), ("_hi", "hi")):
            if line[column] != "":
                rows.append((STAGE, line["version"], line["group"], line["id"], line["result"] + suffix, line[column]))
    return numbers.numbers_frame(rows)


# ---------------------------------------------------------------- the note
def markdown(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(cells) + " |" for cells in rows)]


def render_note(first):
    lines = ["# Do the main results hold on all three versions of the network?", "",
             "The network is studied in three versions: all models (full), without the automated adapter uploads (no_swarm), and with "
             "quantised copies merged into the model they copy (quant_collapsed). Each row is one result with its value on each "
             "version. This note computes no new estimate: every value is read from a committed result file.", "",
             "\"Same reading?\" asks whether the answer to the question in \"How it was compared\" is the same on all three versions. "
             "It does not mean that the three numbers are the same.", "",
             "## The main results", ""]
    lines += markdown(("Result", *VERSIONS, "Same reading?", "How it was compared", "Where"),
                      [(row.name, *texts, same, row.compared, f"[{row.where}]({row.where})") for row, texts, same in first])
    lines += ["", "## Files and run", "",
              "[robustness.csv](robustness.csv) holds every value of this note, with the file, the key and the column it is read from.",
              "", "`python rq2_growth/robustness.py`", ""]
    return "\n".join(lines)


def build(results):
    """(table, numbers, note text, ledger) from the committed tables of one results folder."""
    book = ledger.Ledger(results)
    records = []
    first = first_table(book, records)
    table = pd.DataFrame(records, columns=list(COLUMNS))
    return table, numbers_of(records), render_note(first), book


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    try:
        table, values, text, _ = build(load.results_dir(RQ))
    except ledger.LedgerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(table, STAGE, RQ)}")
    print(f"wrote {load.save_table(values, f'numbers_{STAGE}', RQ)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / f'{STAGE}.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
