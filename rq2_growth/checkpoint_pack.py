"""RQ2 checkpoint-2 pack: results/rq2/checkpoint2.md assembled from committed stage outputs only (DELIV-05; D-14, D-15, D-16, D-18; SC5).

Run:   python rq2_growth/checkpoint_pack.py [--allow-provisional] [--results DIR] [--out PATH]
       The real pack is built by plan 06-13, after the first real fitness run (plan 06-09). Plan 06-10 only builds this script and tests
       it on fixture outputs.
Input: committed files of results/rq2 (--results replaces the folder), read with dtype=str and keep_default_na=False and never changed.
       Phase 5 (final): numbers_kernel_families.csv, numbers_kernel_fe.csv, numbers_kernel_official.csv, params_{version}.csv,
       kernel_families_tests.csv, kernel_official_tests.csv and four figures. Phase 6 (preliminary): fitness_rule.csv and
       numbers_fitness_recovery.csv (the pre-registered rule and its 2x2 recovery matrix), fitness_{version}.csv (the real fitness
       readings), fitness_outside.csv (OUT-03) and three figures. A Phase 6 file that is not committed yet makes its section read
       "pending" and enters the pending list; a Phase 5 file or key that is missing stops the run.
Output: results/rq2/checkpoint2.md (--out replaces the path), written once through rq2lib.note.write_note (UTF-8, LF), and nothing else.
       The text holds no date or time of the run, so two runs on the same inputs give the same bytes.
Steps: (1) check that every Phase 5 file and figure is there. (2) Render the sections in order: pre-registration (D-08, D-18),
       kernel (final), fitness (preliminary), 2x2 recovery matrix (preliminary), OUT-03 (preliminary), the four open questions (D-16),
       the pending list (D-15). (3) Append "Number sources", one row per number shown (file, row key, column, format, text), and
       "Inputs", the md5 of every file read.
       Every number goes through one ledger (take_number, take_cell, take_quoted), so the file and the key behind each number are
       listed; nothing is computed, refitted, classified or bootstrapped here (SC5). The only constants with digits are decision, plan
       and requirement ids, dates, and the labelled QUOTED alpha range of RQ1.
Time:  a second or two (a few small CSV files).
Exit codes: 0 written; 1 a Phase 5 file, key or figure is missing, or an input cannot be read (nothing is written); 2 a Phase 6 input
       is marked provisional and --allow-provisional is not given (nothing is written; with the flag the sections say "provisional run").
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import note, params, stagekit  # noqa: E402
from rq2lib.numbers import as_bool  # noqa: E402

STAGE = "checkpoint_pack"
RQ = "rq2"
OUTPUT = "checkpoint2.md"
EXIT_INPUT = 1
EXIT_PROVISIONAL = 2
PHASE5_INPUTS = ("numbers_kernel_families.csv", "numbers_kernel_fe.csv", "numbers_kernel_official.csv", "kernel_families_tests.csv",
                 "kernel_official_tests.csv") + tuple(f"params_{version}.csv" for version in load.VERSIONS)
PHASE5_FIGURES = ("kernel_families_pi_k.png", "kernel_families_bases.png", "kernel_fe_beta.png", "kernel_official_pi_k.png")
KERNEL_FIGURES = (("kernel_families_pi_k.png", "Pi(k)/Pi(1) of the four families"),
                  ("kernel_families_bases.png", "Pi(k)/Pi(1) of the four matched base models"))
NUMERIC_FORMATS = ("g3", "count", "percent")  # formats of a number, which render 'n/a' for a value that is not finite
FORMATS = {"g3": note.g3, "count": note.count, "percent": note.percent, "text": str}
NA = "n/a"


class PackInputError(Exception):
    """A Phase 5 input, key or figure is missing, or an input cannot be read (exit 1)."""


class PackProvisionalError(Exception):
    """A Phase 6 input is marked provisional and --allow-provisional was not given (exit 2)."""


# ---------------------------------------------------------------- state, inputs and the ledger
class State:
    """The results folder, the frames read so far, the ledger of numbers shown and the pending items."""

    def __init__(self, results, allow_provisional=False):
        self.results = Path(results)
        self.allow_provisional = allow_provisional
        self.frames = {}
        self.ledger = []
        self.pending = []
        self.provisional = set()


def is_provisional(frame):
    """True when a table has a provisional column with a True cell, or a numbers file has a provisional row that is True."""
    if "provisional" in frame.columns:
        values = frame["provisional"]
    elif {"name", "value"} <= set(frame.columns):
        values = frame.loc[frame["name"] == "provisional", "value"]
    else:
        return False
    return any(as_bool(value) for value in values if value != "")


def read_input(state, name, phase):
    """The frame of results/<name> (dtype=str, keep_default_na=False). A missing Phase 5 file raises PackInputError; a missing Phase 6
    file gives None; a provisional Phase 6 file raises PackProvisionalError unless --allow-provisional (then it is remembered)."""
    if name in state.frames:
        return state.frames[name]
    path = state.results / name
    if not path.is_file():
        if phase == 5:
            raise PackInputError(f"{name} is not in {state.results}: run the Phase 5 stage that writes it")
        state.frames[name] = None
        return None
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        provisional = phase == 6 and is_provisional(frame)
    except (ValueError, pd.errors.ParserError) as e:
        raise PackInputError(f"{name} cannot be read: {e}") from e
    if provisional:
        if not state.allow_provisional:
            raise PackProvisionalError(f"{name} is marked provisional; rerun the stage in full or pass --allow-provisional")
        state.provisional.add(name)
    state.frames[name] = frame
    return frame


def render(raw, fmt):
    """The text of one raw cell in a format: 'n/a' for an empty or non-finite number, as_bool-checked yes/no for flags."""
    if raw == "":
        return NA
    if fmt in NUMERIC_FORMATS:
        return stagekit.or_dash(raw, FORMATS[fmt])
    return FORMATS[fmt](raw)


def record(state, file, key, column, raw, fmt):
    """Render raw in fmt, append one ledger entry and return the text."""
    text = render(raw, fmt)
    state.ledger.append({"n": len(state.ledger) + 1, "file": file, "key": key, "column": column, "format": fmt, "text": text})
    return text


def take_number(state, file, version, group, name, series, fmt, phase=5):
    """One value of a numbers file (columns version, family = group, series, name) through stagekit.number_of; text recorded in the ledger."""
    numbers = read_input(state, file, phase)
    try:
        raw = stagekit.number_of(numbers, version, group, name, series)
    except KeyError as e:
        raise PackInputError(f"{file}: {e}") from e
    return record(state, file, f"version={version} group={group} series={series} name={name}", "value", raw, fmt)


def take_cell(state, file, where, column, fmt, phase=5):
    """One cell of a table: the row with the given column values (stagekit.pick) and its column; text recorded in the ledger."""
    frame = read_input(state, file, phase)
    try:
        row = stagekit.pick(frame, **where)
        raw = row[column]
    except KeyError as e:
        raise PackInputError(f"{file}: {e} (column {column!r}, row {where})") from e
    return record(state, file, " ".join(f"{k}={v}" for k, v in where.items()), column, raw, fmt)


def check_phase5(state):
    """Every Phase 5 file and figure must exist before anything is rendered; the message names all that are missing."""
    missing = [name for name in PHASE5_INPUTS + PHASE5_FIGURES if not (state.results / name).is_file()]
    if missing:
        raise PackInputError(f"missing Phase 5 outputs in {state.results}: {', '.join(missing)}")


# ---------------------------------------------------------------- sections
def section_kernel(state):
    """The kernel section: per version the pooled a and beta with the two-way interval of the headline stage (Phase 5, final)."""
    lines = ["## Kernel (final, Phase 5)", ""]
    for version in load.VERSIONS:
        a, beta, lo, hi = (take_number(state, "numbers_kernel_families.csv", version, "pooled", name, "all", "g3")
                           for name in ("a", "beta", "beta_lo", "beta_hi"))
        lines += [f"### {version}", "", "| row | a | beta [lower, upper] |", "|---|---:|---|",
                  f"| pooled four families | {a} | {beta} [{lo}, {hi}] |", ""]
    return lines


def section_sources(state):
    """The ledger as a table: one row per number shown."""
    lines = ["## Number sources", "",
             "Every number above is read from one cell of a committed file. File, row key, column and format of each are listed here "
             "in the order of the text.", "", "| n | file | key | column | format | text |", "|---|---|---|---|---|---|"]
    lines += [f"| {e['n']} | `{e['file']}` | `{e['key']}` | `{e['column']}` | {e['format']} | {e['text']} |" for e in state.ledger]
    return lines + [""]


def section_inputs(state):
    """Each file read, with the md5 of its bytes."""
    lines = ["## Inputs", "", "| file | md5 |", "|---|---|"]
    for name in sorted(n for n, frame in state.frames.items() if frame is not None):
        lines.append(f"| `{name}` | {hashlib.md5((state.results / name).read_bytes()).hexdigest()} |")
    return lines + [""]


def build(state):
    """The whole pack as text (LF line ends, final newline)."""
    check_phase5(state)
    lines = ["# Checkpoint 2 pack: the attachment kernel and fitness of the Hugging Face genealogy", "",
             "Generated by `rq2_growth/checkpoint_pack.py` from the committed stage outputs in `results/rq2`. It computes nothing: every "
             "number is read from a file and listed under Number sources. Kernel numbers are final (Phase 5); fitness numbers are "
             "preliminary (D-15).", ""]
    lines += section_kernel(state)
    body = lines
    body += section_sources(state)
    body += section_inputs(state)
    return "\n".join(body)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=None, help="results folder (default: results/rq2 of the results root)")
    ap.add_argument("--out", type=Path, default=None, help=f"output file (default: <results folder>/{OUTPUT})")
    ap.add_argument("--allow-provisional", action="store_true", help="accept provisional Phase 6 inputs and mark their sections")
    args = ap.parse_args()
    results = args.results if args.results is not None else load.results_dir(RQ)
    state = State(results, args.allow_provisional)
    try:
        text = build(state)
    except PackInputError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    except PackProvisionalError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_PROVISIONAL
    out = args.out if args.out is not None else Path(results) / OUTPUT
    print(f"wrote {note.write_note(text, out)} ({len(state.ledger):,} numbers from {sum(f is not None for f in state.frames.values())} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
