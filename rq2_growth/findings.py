"""The findings of RQ2 as one document: the prose of a template, with every number read from a committed file (D-08 to D-11).

Run:   python rq2_growth/findings.py
       No arguments. The text is changed in rq2_growth/findings_template.md, never in results/rq2/findings.md.
Input: rq2_growth/findings_template.md, the slot table rq2lib/findings_slots.py and tables and notes that other stages committed in
       results/rq2/ (HFG_RESULTS replaces results/). It opens no network and needs no data folder.
Steps: each {{name}} of the template is replaced by the cell that the slot table names, read through rq2lib.ledger; a number is
       rounded once, from the stored text, by the format of its slot. Two tables are added at the end: every claim with the figure
       or table, the script, the versions and the files behind it, and every number with its file, key, column and format, in the
       order in which the numbers first appear in the text.
Output: results/rq2/findings.md and numbers_findings.csv (name = the slot, value = the stored text). Both are built in memory
       before the first is written. No date of the run: a rerun gives the same bytes.
Exit codes: 0 done; 1 an input is missing or empty, a slot has no entry or an entry no sentence, or a value cannot be read
       (nothing is written); 2 an argument was given.
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import load  # noqa: E402
from rq2lib import findings_slots, ledger, note, numbers, steps  # noqa: E402

STAGE = "findings"
RQ = "rq2"
OUTPUTS = ("findings.md", "numbers_findings.csv")
TEMPLATE = HERE / "findings_template.md"
STEPS_FILE = "rq2lib/steps.py"                                  # what a slot with op 'steps' is read from
RUN_TIMES = {"total_minutes": True, "total_minutes_without_kept": False}   # column -> include_kept
SLOT = re.compile(r"\{\{([a-z0-9_]+)\}\}")
SOURCES = "## Where every claim and number comes from"
SOURCES_TEXT = (
    "The first table links each claim to what shows it. The second links each number of the text to the file, the row and the "
    "column that it is read from, and a test reads every number again from there. A file without a folder stands beside this "
    "document in `results/rq2/`. `rq2_growth/findings.py` writes this document from `rq2_growth/findings_template.md`: change the "
    "template, not this file.")
CLAIM_HEADER = ("claim", "step", "figure or table", "script", "versions", "file")
NUMBER_HEADER = ("n", "text", "slot", "file", "key", "column", "operation", "format", "script")


class FindingsError(Exception):
    """The template and the slot table do not fit together, or a phrase or a run time cannot be read."""


# ---------------------------------------------------------------- one value
def run_time(entry):
    """The row of a slot that reads the recorded run times."""
    if entry.column not in RUN_TIMES or entry.fmt != "hours":
        raise FindingsError(f"slot {entry.name}: a run time is one of {sorted(RUN_TIMES)} in the format hours")
    raw = format(steps.total_minutes(steps.STEPS, include_kept=RUN_TIMES[entry.column]), ".8g")
    return {"file": STEPS_FILE, "key": "", "column": entry.column, "op": "steps", "format": "hours", "raw": raw,
            "text": f"{float(raw) / 60:.0f}"}


def quoted(results, entry):
    """The row of a quote slot: the phrase, when its note still holds it."""
    path = Path(results) / entry.file
    if not path.is_file() or entry.phrase not in path.read_text(encoding="utf-8"):
        raise FindingsError(f"slot {entry.name}: {entry.file} does not hold the phrase {entry.phrase!r}")
    return {"file": entry.file, "key": "", "column": "", "op": "quote", "format": "text", "raw": entry.phrase, "text": entry.phrase}


def taken(book, entry):
    """The row of a slot that reads one table."""
    got = book.take(entry.file, entry.where, entry.column, entry.fmt, entry.op)
    return {"file": got.file, "key": got.key, "column": got.column, "op": got.op, "format": got.format, "raw": got.raw,
            "text": got.text}


# ---------------------------------------------------------------- the text
def fill(results, template, slots, quotes):
    """(text, rows): the template with every slot replaced, and one row per slot in the order of first appearance.

    FindingsError when the slots of the template and the entries differ, or a brace pair is left over; LedgerError when a value
    cannot be read.
    """
    entries = {}
    for entry in (*slots, *quotes):
        if entry.name in entries:
            raise FindingsError(f"the slot {entry.name} has two entries")
        entries[entry.name] = entry
    used = list(dict.fromkeys(SLOT.findall(template)))
    unknown = [name for name in used if name not in entries]
    if unknown:
        raise FindingsError(f"the template has slots without an entry: {', '.join(unknown)}")
    unused = [name for name in entries if name not in used]
    if unused:
        raise FindingsError(f"entries that no sentence uses: {', '.join(unused)}")
    book = ledger.Ledger(results)
    rows = []
    for name in used:
        entry = entries[name]
        if isinstance(entry, findings_slots.Quote):
            row = quoted(results, entry)
        else:
            row = run_time(entry) if entry.op == "steps" else taken(book, entry)
        rows.append({"slot": name, "version": getattr(entry, "version", ""), "group": getattr(entry, "group", ""),
                     "series": getattr(entry, "where", {}).get("series", ""), **row})
    texts = {row["slot"]: row["text"] for row in rows}
    text = SLOT.sub(lambda found: texts[found[1]], template)
    if "{{" in text or "}}" in text:
        raise FindingsError("a pair of braces {{ or }} is left in the text: a slot name has small letters, digits and _ only")
    return text, rows


def markdown(header, rows):
    cells = [[str(cell).replace("|", "\\|") for cell in row] for row in rows]
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(row) + " |" for row in cells)]


def owner(file):
    return STEPS_FILE if file == STEPS_FILE else steps.owner_of(file)


def claim_rows(results, claims):
    """The rows of the claim table; FindingsError when a table of a claim is not there or no script writes a file of it."""
    rows = []
    for claim in claims:
        files = list(dict.fromkeys(name.format(v=version) for name in claim.files for version in claim.versions))
        missing = [name for name in (claim.figure, *files) if name.endswith(".csv") and not (Path(results) / name).is_file()]
        if missing:
            raise FindingsError(f"claim {claim.id}: {', '.join(missing)} is not in {results}")
        try:
            scripts = list(dict.fromkeys(owner(name) for name in (claim.figure, *files)))
        except KeyError as e:
            raise FindingsError(f"claim {claim.id}: {e}") from e
        rows.append((claim.sentence, claim.step, claim.figure, ", ".join(scripts), ", ".join(claim.versions), ", ".join(files)))
    return rows


def number_rows(rows):
    return [(n, row["text"], row["slot"], row["file"], row["key"], row["column"], row["op"], row["format"], owner(row["file"]))
            for n, row in enumerate(rows, 1)]


def build(results):
    """(findings.md as text, numbers_findings.csv as a frame) from the template and the committed files of one results folder."""
    template = TEMPLATE.read_text(encoding="utf-8")
    if not template.strip():
        raise FindingsError(f"{TEMPLATE} is empty")
    text, rows = fill(results, template, findings_slots.SLOTS, findings_slots.QUOTES)
    sources = ["", SOURCES, "", SOURCES_TEXT, "", "### Claims", "", *markdown(CLAIM_HEADER, claim_rows(results, findings_slots.CLAIMS)),
               "", "### Numbers", "", *markdown(NUMBER_HEADER, number_rows(rows)), ""]
    values = numbers.numbers_frame(sorted((STAGE, row["version"], row["group"], row["series"], row["slot"], row["raw"])
                                          for row in rows))
    return text.rstrip("\n") + "\n" + "\n".join(sources), values


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    try:
        text, values = build(load.results_dir(RQ))
    except (FindingsError, ledger.LedgerError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(values, f'numbers_{STAGE}', RQ)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / f'{STAGE}.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
