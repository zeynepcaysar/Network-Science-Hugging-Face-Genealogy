"""The robustness table: the main results side by side on the three versions, built from committed files only (D-12, DELIV-01).

rq2_growth/robustness.py reads the results that other stages committed and computes no estimate, so these tests need no data.
They run the stage on a copy of the committed tables of results/rq2 in a temporary results folder.

Run from the repo root after activating the venv:  python -m pytest tests/test_robustness.py
"""
import ast
import csv
import importlib
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import git_history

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


# ---------------------------------------------------------------- all rows of the first table
ROW_IDS = [f"R{n:02d}" for n in range(1, 18)]
NO_ROWS = {"R09", "R17"}   # aging with beta fixed at 1, and the tail exponent


def row_of(module, row_id):
    found = [row for row in module.RESULTS if row.id == row_id]
    assert len(found) == 1, f"no row {row_id} in RESULTS"
    return found[0]


def built(folder):
    """(records of the CSV as dicts, note text) of the stage on a results folder, without writing anything."""
    table, _, text, _ = stage().build(folder)
    return table.to_dict("records"), text


def line_of(text, module, row_id):
    """The cells of one row of the first table: name, full, no_swarm, quant_collapsed, same reading, how, where."""
    name = row_of(module, row_id).name
    found = [cells for cells in table_rows(text, "## The main results") if cells[0] == name]
    assert len(found) == 1, (row_id, len(found))
    return found[0]


def made_up(module, **values):
    """The cells of one version for a reading rule: 'result' or 'result__group' -> raw or (raw, lo, hi)."""
    out = {}
    for name, value in values.items():
        raw, lo, hi = value if isinstance(value, tuple) else (value, "", "")
        out[name.replace("__", ":")] = module.Got(raw, raw, lo, hi, lo, hi)
    return out


def young(real):
    return {"young_share__real": real, "young_share__M0": ("0.1", "0.09", "0.2"), "young_share__M1": ("0.1", "0.09", "0.11"),
            "young_share__M2_measured": ("0.1", "0.09", "0.11"), "young_share__gamma": ("0.1", "0.09", "0.3")}


def fails(*counts, models=("M0", "M1", "M2", "M3", "joint")):
    return {f"fails__{model}": str(count) for model, count in zip(models, counts)}


def overlap(real):
    return {"overlap__real": real, "overlap__M1": ("0.9", "0.85", "0.95"), "overlap__gamma": ("0.15", "0.1", "0.2")}


def alpha(real):
    return {"alpha__real": real, "alpha__M1": ("1.96", "1.93", "1.99")}


ALL_MODELS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
# row -> (cells that read one way, cells that read the other way, cells with a value exactly on the limit, which read like the second)
RULES = {
    "R01": ({"p_adj": "0.04"}, {"p_adj": "0.8"}, {"p_adj": "0.05"}),
    "R02": ({"beta_fixed_age": ("1.2", "1.1", "1.3")}, {"beta_fixed_age": ("1.2", "0.9", "1.3")}, {"beta_fixed_age": ("1.2", "1", "1.3")}),
    "R05": ({"phi": "0.05", "phi_limit": "0.02"}, {"phi": "0.01", "phi_limit": "0.02"}, {"phi": "0.02", "phi_limit": "0.02"}),
    "R06": ({"gain": "0.07", "gain_shuffle_p95": "0.04"}, {"gain": "0.03", "gain_shuffle_p95": "0.04"},
            {"gain": "0.04", "gain_shuffle_p95": "0.04"}),
    "R07": ({"rho": ("0.3", "0.2", "0.4")}, {"rho": ("0.1", "-0.1", "0.2")}, {"rho": ("0.1", "0", "0.2")}),
    "R11": (overlap("0.6"), overlap("0.9"), overlap("0.85")),
    "R12": (young("0.4"), young("0.2"), young("0.3")),
    "R17": (alpha("1.5"), alpha("1.95"), alpha("1.93")),
}


@pytest.mark.parametrize("row_id", sorted(RULES))
def test_reading_rules(row_id):
    module = stage()
    reading = row_of(module, row_id).reading
    first, second, limit = (reading(made_up(module, **cells)) for cells in RULES[row_id])
    assert module.same_reading([first, first, first]) == "yes" and module.same_reading([first, second, first]) == "no"
    assert first != second and limit == second, (row_id, first, second, limit)


def test_reading_rules_without_a_limit():
    module = stage()
    for row_id in ("R08", "R09"):
        reading = row_of(module, row_id).reading
        a, b = (reading(made_up(module, claimed_span=span)) for span in ("from 60 days on", "in no age bin"))
        assert module.same_reading([a, a]) == "yes" and module.same_reading([a, b]) == "no"
    # fewest fails: two models with the same count are both the best; a model with no fail passes all five
    best = row_of(module, "R15").reading
    assert best(made_up(module, **fails(20, 16, 13, 15, 15))) == ("M2",)
    assert best(made_up(module, **fails(20, 13, 13, 15, 15))) == ("M1", "M2")
    for row_id, models in (("R13", ALL_MODELS), ("R16", ("M0", "M1", "joint"))):
        passes = row_of(module, row_id).reading
        assert passes(made_up(module, **fails(*[5] * len(models), models=models))) == ()
        assert passes(made_up(module, **fails(*[1] * len(models), models=models))) == ()      # one fail is not a pass
        assert passes(made_up(module, **fails(*[0] + [5] * (len(models) - 1), models=models))) == ("M0",)


def test_known_readings(tmp_path):
    records_, text = built(inputs(tmp_path))
    module = stage()
    same = {line["id"]: line["same_reading"] for line in records_ if line["table"] == "1"}
    assert same == {row_id: "no" if row_id in NO_ROWS else "yes" for row_id in ROW_IDS}
    for row_id in ROW_IDS:
        assert line_of(text, module, row_id)[4] == same[row_id]


def change_cell(path, where, column, value):
    def change(rows):
        hit = [row for row in rows if all(row[k] == v for k, v in where.items())]
        assert len(hit) == 1, (path.name, where, len(hit))
        hit[0][column] = value

    rewrite(path, change)


def test_stage_verdicts_are_taken_over(tmp_path):
    folder = inputs(tmp_path)
    module = stage()
    before = built(folder)[1]
    for row_id, shown in (("R03", "differ"), ("R04", "(M2)"), ("R10", "the rule is fooled"), ("R14", "joint fit closer")):
        for cell in line_of(before, module, row_id)[1:4]:
            assert shown in cell, (row_id, cell)
    change_cell(folder / "kernel_official_tests.csv", {"version": "full", "test": "official_vs_community_beta"}, "verdict", "same")
    change_cell(folder / "fitness_full.csv", {"reading": "pooled"}, "label", "M1")
    change_cell(folder / "numbers_aging_rule.csv", {"version": "", "name": "verdict_triggered"}, "value", "0")
    change_cell(folder / "numbers_ladder_table.csv", {"version": "", "series": "verdict", "name": "winner"}, "value", "M3")
    after = built(folder)[1]
    official = line_of(after, module, "R03")
    assert official[1].startswith("same") and official[2].startswith("differ") and official[4] == "no"
    label = line_of(after, module, "R04")
    assert "popularity alone (M1)" in label[1] and "(M2)" in label[2] and label[4] == "no"
    for cell in line_of(after, module, "R10")[1:4]:
        assert "the rule is fooled" not in cell
    for cell in line_of(after, module, "R14")[1:4]:
        assert cell.startswith("M3 closer"), cell


def test_forecast_without_estimate(tmp_path):
    records_, text = built(inputs(tmp_path))
    module = stage()
    for cell in line_of(text, module, "R16")[1:4]:
        assert "M2, M3: no forecast" in cell, cell
    missing = [line for line in records_ if line["id"] == "R16" and line["group"] in ("M2", "M3")]
    assert sorted((line["version"], line["group"]) for line in missing) == sorted((v, m) for v in VERSIONS for m in ("M2", "M3"))
    for line in missing:
        assert line["status"] == "not computed" and line["value"] == "" and line["reason"], line
    assert "did not pass the check on planted networks" in " ".join(text.split())


def test_weak_row_and_text(tmp_path):
    records_, text = built(inputs(tmp_path))
    module = stage()
    cells = line_of(text, module, "R14")[1:4]
    assert ["weak" in cell for cell in cells] == [False, True, False]
    assert "71.1%" in cells[1]
    under = text.split("## The main results", 1)[1]
    for words in ("is not the same number", "20.3%", "57.8%", "14.1%", "No: aging", "No: tail exponent", "consistent with"):
        assert words in under, words


def test_rows_and_order(tmp_path):
    records_, text = built(inputs(tmp_path))
    module = stage()
    assert [row.id for row in module.RESULTS] == ROW_IDS and len({row.name for row in module.RESULTS}) == 17
    first = [line for line in records_ if line["table"] == "1"]
    assert list(dict.fromkeys(line["id"] for line in first)) == ROW_IDS
    for row_id in ROW_IDS:
        versions = [line["version"] for line in first if line["id"] == row_id]
        assert list(dict.fromkeys(versions)) == list(VERSIONS), row_id
        cells = line_of(text, module, row_id)
        assert all(cells[1:5]), row_id
    for line in first:
        assert line["value"] != "" or line["reason"] != "", line
        assert line["rule"], line
    for heading in ("Result", "Same reading?", "How it was compared", "Where"):
        assert heading in table_rows(text, "## The main results")[0]
    for name in {line_of(text, module, row_id)[6] for row_id in ROW_IDS}:
        assert (COMMITTED / name.split("](")[1].rstrip(")")).is_file(), name


# ---------------------------------------------------------------- families and matched base models
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
GROUPS = FAMILIES + BASES                                   # families before bases
CELLS = tuple(f"C{n}" for n in range(1, 9))
CSV_COLUMNS = ["table", "id", "result", "version", "group", "value", "lo", "hi", "status", "reason", "rule", "same_reading", "file",
               "key", "column", "format"]


def never_computed(version):
    """(group, cell) of the second table that has no value on a version."""
    out = {(family, "C2") for family in FAMILIES} | {(base, "C7") for base in BASES}
    return out | ({("Gemma-2-9B", "C5")} if version == "quant_collapsed" else set())


def group_table(text, version):
    part = text.split("## Families and matched base models", 1)[1].split(f"\n### {version}\n", 1)[1]
    return table_rows(part.split("\n### ", 1)[0])


def test_second_table(tmp_path):
    records_, text = built(inputs(tmp_path))
    second = [line for line in records_ if line["table"] == "2" and line["id"] in CELLS]
    for version in VERSIONS:
        header, _, *rows = group_table(text, version)
        assert len(header) == 9 and [row[0] for row in rows] == list(GROUPS), version
        for row in rows:
            for cell_id, cell in zip(CELLS, row[1:]):
                here = [line for line in second if (line["version"], line["group"], line["id"]) == (version, row[0], cell_id)]
                assert here and cell, (version, row[0], cell_id)
                if (row[0], cell_id) in never_computed(version):
                    assert cell.startswith("not computed ("), (version, row[0], cell_id, cell)
                    assert all(line["status"] == "not computed" and line["reason"] and not line["value"] for line in here)
                    mark = cell.removeprefix("not computed ")
                    assert f"\n- {mark} " in text, mark
                else:
                    assert "not computed" not in cell, (version, row[0], cell_id, cell)
                    assert all(line["status"] == "computed" and line["value"] != "" for line in here)
    reasons = {(line["group"], line["id"]): line["reason"] for line in second if line["version"] == "quant_collapsed"}
    assert reasons["Llama", "C2"] == "the kernel by age was run for the pooled network and the four base models only"
    assert "a simulated network has no matched-base subtrees" in reasons["Mistral-7B", "C7"]
    assert reasons["Gemma-2-9B", "C5"] == "joint fit: beta 4 is on a bound of the kernel fit (-1 to 4)"
    # a family's held-out gain was computed: it stands in the fitness table of its version
    gain = [line for line in second if (line["version"], line["group"], line["id"], line["result"]) == ("full", "Llama", "C4", "gain")]
    source = [r for r in records(COMMITTED / "fitness_full.csv") if r["reading"] == "Llama"]
    assert [line["value"] for line in gain] == [source[0]["gain"]] and gain[0]["file"] == "fitness_full.csv"
    # the column "wide" of aging_groups.csv is the five-bin age grid, not a wide interval, and hub_bases.csv counts the one model
    grid = [line for line in second if line["file"] == "aging_groups.csv" and line["column"] == "wide"]
    assert grid and {line["result"] for line in grid} == {"wide_age_bins"}
    under = text.split("## Families and matched base models", 1)[1]
    assert "the base model itself, without its instruct version, was in the monthly top 20" in under
    for words in ("Not computed for any row", "only for Gemma on quant_collapsed", "upper bound", "wide",
                  "no non-thin class (every class has fewer than 30 parents)", "M0, M1, M2, M3, joint"):
        assert words in under, words


def test_second_table_reads_its_own_group(tmp_path):
    """Every value of a family or base model comes from rows of that group, and the four families add up to the first table."""
    records_, _ = built(inputs(tmp_path))
    second = [line for line in records_ if line["table"] == "2" and line["id"] in CELLS and line["file"]]
    for line in second:
        assert any(part.split("=", 1)[1] in (line["group"], f"base:{line['group']}") for part in line["key"].split("; ")), line
    for version in VERSIONS:
        for model in ("M0", "M1", "M2", "M3", "joint"):
            for what in ("fails", "comparisons"):
                own = [int(line["value"]) for line in second
                       if (line["version"], line["id"], line["result"]) == (version, "C7", f"{what}_{model}") and line["value"]]
                pooled = [int(line["value"]) for line in records_
                          if (line["table"], line["id"], line["version"], line["group"], line["result"]) == ("1", "R15", version, model, what)]
                assert len(own) == len(FAMILIES) and [sum(own)] == pooled, (version, model, what, own, pooled)
                assert what == "fails" or own == [5] * len(FAMILIES), (version, model, own)


def test_csv_layout(tmp_path):
    folder = inputs(tmp_path)
    assert run(tmp_path).returncode == 0
    lines = records(folder / "robustness.csv")
    assert list(lines[0]) == CSV_COLUMNS
    for line in lines:
        assert line["status"] in ("computed", "not computed"), line
        assert line["value"] != "" or line["reason"] != "", line
        if line["status"] == "computed":
            assert line["value"] != "" and line["file"] and line["key"] and line["column"] and line["format"], line
        else:
            assert line["value"] == line["lo"] == line["hi"] == "", line
        assert line["same_reading"] in (("yes", "no") if line["table"] == "1" else ("",)), line
    second = [line for line in lines if line["table"] == "2" and line["id"] in CELLS]
    assert list(dict.fromkeys(line["version"] for line in second)) == list(VERSIONS)
    assert list(dict.fromkeys(line["group"] for line in second)) == list(GROUPS)
    assert any(line["group"] == "M1p_upper" for line in lines)                       # the note leaves it out
    official = [line for line in lines if line["id"] == "official_kernel"]
    assert len(official) == len(VERSIONS) * len(BASES) and {line["status"] for line in official} == {"not computed"}
    numbers = records(folder / "numbers_robustness.csv")
    keys = [tuple(r.values())[:5] for r in numbers]
    assert keys == sorted(keys) and len(keys) == len(set(keys))
    assert len(numbers) == sum(line[column] != "" for line in lines for column in ("value", "lo", "hi"))


# ---------------------------------------------------------------- the committed files
def test_committed_outputs_reproduce(tmp_path):
    """A run on the inputs as committed gives the three committed files byte for byte (and a second run the same again)."""
    at_head = lambda name: git_history.blob_at("HEAD", f"results/rq2/{name}")
    lines = csv.DictReader(io.StringIO(at_head("robustness.csv").decode("utf-8"), newline=""))
    read = sorted({line["file"] for line in lines} - {""})
    assert read and not set(read) & set(OUTPUTS)
    folder = tmp_path / "rq2"
    folder.mkdir()
    for name in read:
        (folder / name).write_bytes(at_head(name))
    for _ in range(2):
        done = run(tmp_path)
        assert done.returncode == 0, done.stderr
        for name in OUTPUTS:
            assert (folder / name).read_bytes() == at_head(name), name
