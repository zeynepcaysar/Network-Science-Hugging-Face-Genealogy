"""The robustness table: the main results side by side on the three versions, built from committed files only (D-12, DELIV-01).

rq2_growth/robustness.py reads the results that other stages committed and computes no estimate, so these tests need no data.
They run the stage on a copy of the committed tables of results/rq2 in a temporary results folder.

Run from the repo root after activating the venv:  python -m pytest tests/test_robustness.py
"""
import ast
import csv
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "rq2_growth" / "robustness.py"
LEDGER = ROOT / "rq2_growth" / "rq2lib" / "ledger.py"
COMMITTED = ROOT / "results" / "rq2"
OUTPUTS = ("robustness.csv", "numbers_robustness.csv", "robustness.md")
VERSIONS = ("full", "no_swarm", "quant_collapsed")
ALLOWED_TOP = {"load", "pandas"}                                                     # beside the standard library
ALLOWED_RQ2LIB = {"ledger", "note", "numbers", "params", "stagekit", "steps"}


def stage():
    assert SCRIPT.is_file(), "rq2_growth/robustness.py is not there"
    return importlib.import_module("robustness")


def ledger_module():
    assert LEDGER.is_file(), "rq2_growth/rq2lib/ledger.py is not there"
    return importlib.import_module("rq2lib.ledger")


def inputs(root):
    """<root>/rq2 with a copy of every committed table of results/rq2 except the three of the stage itself."""
    folder = Path(root) / "rq2"
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(COMMITTED.glob("*.csv")):
        if path.name not in OUTPUTS:
            shutil.copyfile(path, folder / path.name)
    return folder


def run(root, *args):
    """The stage in a subprocess from a foreign working directory; HFG_DATA points at a folder that does not exist."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_RESULTS=str(root), HFG_DATA=str(Path(root) / "no_data_here"))
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8",
                          cwd=str(root), env=env)


def records(path):
    """The rows of a CSV file as dicts, read with the csv module (every cell is its stored text)."""
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rewrite(path, change):
    """Read a CSV as dicts, apply change(rows) in place and write it back with the same columns."""
    rows = records(path)
    change(rows)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table_rows(text, heading=None):
    """The cells of every row of the Markdown tables of a text (header and ruler lines included), one list per line."""
    part = text if heading is None else text.split(heading, 1)[1]
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in part.splitlines() if line.startswith("|")]


# ---------------------------------------------------------------- one row from file to note
def test_row_end_to_end(tmp_path):
    folder = inputs(tmp_path)
    done = run(tmp_path)
    assert done.returncode == 0, done.stderr
    for name in OUTPUTS:
        assert (folder / name).is_file(), name
    beta = [r for r in records(folder / "robustness.csv") if (r["table"], r["id"], r["result"]) == ("1", "R01", "beta")]
    assert [r["version"] for r in beta] == list(VERSIONS)
    for row in beta:
        source = [r for r in records(folder / f"params_{row['version']}.csv") if r["is_primary"] == "True"]
        assert len(source) == 1
        assert (row["value"], row["lo"], row["hi"]) == (source[0]["beta"], source[0]["beta_lo"], source[0]["beta_hi"])
        assert row["status"] == "computed" and row["same_reading"] == "yes" and row["file"] == f"params_{row['version']}.csv"
    numbers = records(folder / "numbers_robustness.csv")
    assert list(numbers[0]) == ["stage", "version", "family", "series", "name", "value"]
    keys = [tuple(r.values())[:5] for r in numbers]
    assert keys == sorted(keys) and len(keys) == len(set(keys))
    text = (folder / "robustness.md").read_text(encoding="utf-8")
    line = next(cells for cells in table_rows(text) if cells[0].startswith("Kernel exponent"))
    assert [cell.split(" ")[0] for cell in line[1:4]] == [format(float(r["value"]), ".3g") for r in beta]
    assert line[4] == "yes"
    assert b"\r" not in (folder / "robustness.md").read_bytes()


def test_ledger_resolves(tmp_path):
    folder = inputs(tmp_path)
    entries = stage().build(folder)[3].entries
    assert entries and [e.n for e in entries] == list(range(1, len(entries) + 1))
    cache = {}
    for entry in entries:
        rows = cache.setdefault(entry.file, records(folder / entry.file))
        where = dict(item.partition("=")[::2] for item in entry.key.split("; "))
        found = [r for r in rows if all(r[column] == value for column, value in where.items())]
        cells = [r[entry.column] for r in found]
        if entry.op == "value":
            assert len(cells) == 1 and cells[0] == entry.raw, entry
        elif entry.op == "count":
            assert str(len(cells)) == entry.raw, entry
        else:
            values = [{"True": 1.0, "False": 0.0}.get(cell, None) if cell in ("True", "False") else float(cell) for cell in cells]
            expected = {"sum": sum, "min": min, "max": max, "mean": lambda v: sum(v) / len(v)}[entry.op](values)
            assert float(entry.raw) == pytest.approx(expected), entry


def test_ledger_ops_and_errors(tmp_path):
    ledger = ledger_module()
    (tmp_path / "t.csv").write_text("version,rung,fails,miss,provisional\nfull,a,True,0.5,False\nfull,a,False,0.25,False\n"
                                    "full,b,True,,False\nfull,c,True,1,True\n", encoding="utf-8")
    book = ledger.Ledger(tmp_path)
    where = {"version": "full", "rung": "a"}
    assert book.take("t.csv", where, "fails", "count", "count").raw == "2"
    assert book.take("t.csv", where, "fails", "count", "sum").raw == "1"
    assert book.take("t.csv", where, "miss", "g3", "min").raw == "0.25"
    assert book.take("t.csv", where, "miss", "g3", "max").text == "0.5"
    assert book.take("t.csv", where, "miss", "g3", "mean").raw == "0.375"
    assert book.entries[0].key == "version=full; rung=a"
    for bad_file, bad_where, column, op in (
            ("no.csv", where, "fails", "value"),                                  # no file
            ("t.csv", {"version": "full", "rung": "z"}, "fails", "value"),        # no row
            ("t.csv", {"version": "full", "rung": "z"}, "fails", "count"),        # no row, also for a count
            ("t.csv", where, "fails", "value"),                                   # two rows
            ("t.csv", {"version": "full", "rung": "b"}, "miss", "value"),         # empty cell
            ("t.csv", {"version": "full", "rung": "c"}, "miss", "value"),         # provisional row
            ("t.csv", {"version": "full", "rung": "b"}, "no_column", "value"),    # no column
            ("t.csv", {"no_column": "x"}, "miss", "value")):
        with pytest.raises(ledger.LedgerError):
            book.take(bad_file, bad_where, column, "text", op)
    (tmp_path / "n.csv").write_text("stage,version,family,series,name,value\ns,full,f,x,beta,1\ns,,,,provisional,True\n",
                                    encoding="utf-8")
    with pytest.raises(ledger.LedgerError):
        ledger.Ledger(tmp_path).take("n.csv", {"version": "full", "family": "f", "series": "x", "name": "beta"}, "value")


def test_missing_input_writes_nothing(tmp_path):
    folder = inputs(tmp_path)
    (folder / "params_no_swarm.csv").unlink()
    done = run(tmp_path)
    assert done.returncode == 1 and "params_no_swarm.csv" in done.stderr
    assert not any((folder / name).exists() for name in OUTPUTS)


def test_empty_cell_stops(tmp_path):
    folder = inputs(tmp_path)

    def blank(rows):
        for row in rows:
            if row["is_primary"] == "True":
                row["beta"] = ""

    rewrite(folder / "params_full.csv", blank)
    done = run(tmp_path)
    assert done.returncode == 1
    for word in ("params_full.csv", "is_primary=True", "beta"):
        assert word in done.stderr, done.stderr
    assert not any((folder / name).exists() for name in OUTPUTS)


def test_bad_argument(tmp_path):
    inputs(tmp_path)
    assert run(tmp_path, "--versions").returncode == 2


def test_imports_no_estimator():
    for path in (SCRIPT, LEDGER):
        assert path.is_file(), path.name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, "relative import"
                if node.module == "rq2lib":
                    assert {alias.name for alias in node.names} <= ALLOWED_RQ2LIB, ast.unparse(node)
                    continue
                if node.module.startswith("rq2lib."):
                    assert node.module.split(".")[1] in ALLOWED_RQ2LIB, ast.unparse(node)
                    continue
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                assert name in ALLOWED_TOP or name in sys.stdlib_module_names, f"{path.name} imports {name}"
