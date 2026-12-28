"""Read one value of a committed results table by file, key and column, and record where it came from.

A note that puts numbers of several stages side by side has to be able to say for every number which file, which row and which
column it is from. A Ledger reads each table once, as text, and every value taken from it is one Entry.

    book = ledger.Ledger(load.results_dir("rq2"))
    entry = book.take("params_full.csv", {"is_primary": "True"}, "beta", "g3")     # one row of a table
    entry.text, entry.raw          # '1.01', '1.0119652'
    book.take("numbers_aging.csv", {"version": "full", "family": "joint", "series": "headline", "name": "claimed_span"}, "value")
    book.take("forecast.csv", {"version": "full", "rung": "M0", "role": "counted"}, "fails", "count", "sum")
    book.entries                   # every take, in order: n, file, key, column, op, format, raw, text

A numbers file is read like any table: its key columns are version, family, series and name, its value column is value.
The key of an entry is 'column=value' parts joined with '; '.

LedgerError is raised, and nothing is recorded, when the file is missing or unreadable, a column is not there, no row or (for
op 'value') more than one row has the key, a row is provisional, or a cell is empty. A value that was never computed is
therefore never shown as blank or as 0: the caller has to know the reason and take it from where it is written.
"""
from collections import namedtuple
from pathlib import Path

import pandas as pd

from rq2lib import note

Entry = namedtuple("Entry", "n file key column op format raw text")
FORMATS = {"g3": note.g3, "percent": note.percent, "count": note.count, "text": str}
_NUMBER = {"True": 1.0, "False": 0.0}   # a column of booleans can be summed


class LedgerError(Exception):
    """A value cannot be read: no file, no column, no or more than one row, a provisional row or an empty cell."""


def _number(cell):
    return _NUMBER[cell] if cell in _NUMBER else float(cell)


def _extreme(choose):
    """The stored text of the cell with the smallest or largest number."""
    return lambda cells: choose(cells, key=_number)


OPS = {   # op -> the raw text made from the cells of the matching rows
    "value": lambda cells: cells[0],
    "count": lambda cells: str(len(cells)),
    "sum": lambda cells: format(sum(map(_number, cells)), ".8g"),
    "mean": lambda cells: format(sum(map(_number, cells)) / len(cells), ".8g"),
    "min": _extreme(min),
    "max": _extreme(max),
}


class Ledger:
    """The tables of one results folder and the list of values taken from them."""

    def __init__(self, results):
        self.results = Path(results)
        self.frames = {}
        self.entries = []

    def frame(self, file):
        """The table results/<file> with every cell as text; read once."""
        if file not in self.frames:
            path = self.results / file
            if not path.is_file():
                raise LedgerError(f"{file} is not in {self.results}: run the stage that writes it")
            try:
                self.frames[file] = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
            except (OSError, ValueError) as e:
                raise LedgerError(f"{file} cannot be read: {e}") from e
        return self.frames[file]

    def _find(self, file, where, column, op):
        """(key text, table, matching rows); LedgerError when a column or the row is not there."""
        frame = self.frame(file)
        key = "; ".join(f"{name}={value}" for name, value in where.items())
        unknown = [name for name in (*where, column) if name not in frame.columns]
        if unknown:
            raise LedgerError(f"{file}: no column {', '.join(unknown)} (key {key}, column {column})")
        keep = pd.Series(True, index=frame.index)
        for name, value in where.items():
            keep &= frame[name] == value
        rows = frame[keep]
        if not len(rows) or (op == "value" and len(rows) > 1):
            raise LedgerError(f"{file}: {len(rows)} rows have the key {key} (column {column})")
        return key, frame, rows

    def is_empty(self, file, where, column):
        """True when the one row with the key has nothing in the column; records nothing. For a cell whose reason is known."""
        return self._find(file, where, column, "value")[2][column].iloc[0] == ""

    def take(self, file, where, column, fmt="text", op="value"):
        """One entry: the cell of `column` in the row of `file` that has the values of `where` (column -> text), rendered in fmt.

        op 'value' needs exactly one row; count, sum, mean, min and max are made over all matching rows (at least one).
        """
        key, frame, rows = self._find(file, where, column, op)
        if self._provisional(frame, rows, where):
            raise LedgerError(f"{file}: a provisional row (key {key}, column {column}); run its stage in full")
        cells = list(rows[column])
        if "" in cells:
            raise LedgerError(f"{file}: an empty cell at key {key}, column {column}, and no reason for it is known")
        try:
            raw = OPS[op](cells)
            text = FORMATS[fmt](raw)
        except ValueError as e:
            raise LedgerError(f"{file}: key {key}, column {column} cannot be read as {fmt} ({op}): {e}") from e
        entry = Entry(len(self.entries) + 1, file, key, column, op, fmt, raw, text)
        self.entries.append(entry)
        return entry

    @staticmethod
    def _provisional(frame, rows, where):
        """True for a row marked provisional: a provisional column, or in a numbers file a provisional row of the same version."""
        if "provisional" in rows.columns:
            return (rows["provisional"] == "True").any()
        if {"name", "value", "version"} <= set(frame.columns):
            marks = frame[(frame["name"] == "provisional") & (frame["value"] == "True")]
            return marks["version"].isin(["", where.get("version", "")]).any()
        return False
