"""Tests of the checkpoint-2 pack builder rq2_growth/checkpoint_pack.py (DELIV-05; D-14, D-16, D-18; SC5), plan 06-10.

The pack assembles results/rq2/checkpoint2.md from committed stage outputs and computes nothing. These tests run it on fixture
outputs written by tests/pack_fixture.py (Phase 5 and Phase 6 layouts with known values), always in subprocesses with HFG_RESULTS
at a temporary folder and list-form arguments, so no run reads or writes the repo's own results/rq2.

What the groups prove:
- AST guard: the pack imports no estimator (only the standard library, pandas, load and four rq2lib modules, and from
  rq2lib.fitness_rule only the constants RULE_TEXT, RULE_VERSION and CUTOFF) and calls nothing named classify, build_thresholds,
  run, fit* or estimate*.
- Tracer: a pooled kernel table flows from numbers_kernel_families.csv through the ledger into the text; a missing Phase 5 input
  exits 1 and writes nothing; two runs give the same bytes and the text holds no date-time.

Run from the repo root after activating the venv:  python -m pytest tests/test_checkpoint_pack.py
"""
import ast
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import pack_fixture

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "rq2_growth" / "checkpoint_pack.py"
REPO_RESULTS = ROOT / "results" / "rq2"
VERSIONS = pack_fixture.VERSIONS

ALLOWED_TOP = set(sys.stdlib_module_names) | {"pandas", "load"}
ALLOWED_RQ2LIB = {"params", "note", "numbers", "stagekit"}
RULE_CONSTANTS = {"RULE_TEXT", "RULE_VERSION", "CUTOFF"}
FORBIDDEN_CALLS = {"classify", "build_thresholds", "run"}


def g3(raw):
    return format(float(raw), ".3g")


def run_pack(folder, *args, out=None):
    """Run the pack in a subprocess from a folder that is not the repo root, with HFG_RESULTS at folder's parent."""
    folder = Path(folder)
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env["HFG_RESULTS"] = str(folder.parent)
    out_args = ["--out", str(out)] if out is not None else []
    return subprocess.run([sys.executable, str(PACK), "--results", str(folder), *out_args, *map(str, args)], capture_output=True,
                          text=True, encoding="utf-8", cwd=folder.parent, env=env)


def sources(text):
    """The Number sources table as a list of dicts (n, file, key, column, format, text)."""
    block = text.split("\n## Number sources")[1].split("\n## ")[0]
    rows = []
    for line in block.splitlines():
        if not line.startswith("| ") or line.startswith("| n |") or line.startswith("|---"):
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split(" | ")]
        rows.append(dict(zip(("n", "file", "key", "column", "format", "text"), cells)))
    return rows


def section(text, title):
    """The text of the '## title' section (up to the next '## ')."""
    start = text.index(f"\n## {title}") + 1
    return text[start:].split("\n## ", 1)[0]


@pytest.fixture(scope="module")
def phase5(tmp_path_factory):
    """A results folder with the Phase 5 fixture only, the values written and one run of the pack on it."""
    base = tmp_path_factory.mktemp("pack_phase5")
    folder = base / "rq2"
    values = pack_fixture.write_phase5(folder)
    out = base / "pack.md"
    done = run_pack(folder, out=out)
    return {"base": base, "folder": folder, "values": values, "out": out, "done": done}


# ---------------------------------------------------------------- the tracer
def test_pack_tracer(phase5):
    """The pooled kernel table of each version holds g3 of the fixture's a, beta, beta_lo and beta_hi, with one source entry per value."""
    done = phase5["done"]
    assert done.returncode == 0, done.stderr
    text = phase5["out"].read_text(encoding="utf-8")
    kernel = section(text, "Kernel (final, Phase 5)")
    entries = sources(text)
    for version in VERSIONS:
        v = phase5["values"]["kernel_families"][version]
        assert f"{g3(v['beta'])} [{g3(v['beta_lo'])}, {g3(v['beta_hi'])}]" in kernel, version
        assert g3(v["a"]) in kernel
        for name in ("a", "beta", "beta_lo", "beta_hi"):
            key = f"version={version} group=pooled series=all name={name}"
            found = [e for e in entries if e["file"] == "numbers_kernel_families.csv" and e["key"] == key]
            assert len(found) >= 1, key
            assert all(e["text"] == g3(v[name]) for e in found), key
    assert not (phase5["folder"] / "checkpoint2.md").exists()  # --out was given: nothing else is written


def test_missing_phase5_exits_1(phase5, tmp_path):
    """Without numbers_kernel_families.csv the run exits 1, names the file and writes no pack."""
    folder = tmp_path / "rq2"
    pack_fixture.write_phase5(folder)
    (folder / "numbers_kernel_families.csv").unlink()
    out = tmp_path / "pack.md"
    done = run_pack(folder, out=out)
    assert done.returncode == 1, done.stdout
    assert "numbers_kernel_families.csv" in done.stderr + done.stdout
    assert not out.exists() and not (folder / "checkpoint2.md").exists()


def test_missing_phase5_key_exits_1(tmp_path):
    """A Phase 5 file without the pooled row of a version exits 1 and names the key."""
    folder = tmp_path / "rq2"
    pack_fixture.write_phase5(folder)
    path = folder / "numbers_kernel_families.csv"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("kernel_families,no_swarm,pooled,all,beta_lo")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "pack.md"
    done = run_pack(folder, out=out)
    assert done.returncode == 1
    assert "beta_lo" in done.stderr + done.stdout and "numbers_kernel_families.csv" in done.stderr + done.stdout
    assert not out.exists()


def test_pack_imports_no_estimator():
    """The pack imports only the allowlist and calls no estimator-like function (SC5)."""
    tree = ast.parse(PACK.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ALLOWED_TOP, f"import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            module = node.module or ""
            names = {alias.name for alias in node.names}
            if module == "rq2lib":
                assert names <= ALLOWED_RQ2LIB, f"from rq2lib import {sorted(names - ALLOWED_RQ2LIB)}"
            elif module.startswith("rq2lib."):
                sub = module.split(".")[1]
                if sub == "fitness_rule":
                    assert names <= RULE_CONSTANTS, f"from rq2lib.fitness_rule import {sorted(names - RULE_CONSTANTS)}"
                else:
                    assert sub in ALLOWED_RQ2LIB, f"from {module}"
            else:
                assert module.split(".")[0] in ALLOWED_TOP, f"from {module}"
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            assert name not in FORBIDDEN_CALLS, f"call of {name}"
            assert not name.startswith(("fit", "estimate")), f"call of {name}"


def test_rerun_byte_identical(phase5):
    """A second run gives the same bytes, and the text holds no date-time of the run."""
    first = phase5["out"].read_bytes()
    again = phase5["base"] / "again.md"
    done = run_pack(phase5["folder"], out=again)
    assert done.returncode == 0, done.stderr
    assert again.read_bytes() == first
    text = first.decode("utf-8")
    assert not re.search(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", text)
    assert "\r" not in text and text.endswith("\n")


def inputs_table(text):
    """{file: md5} of the Inputs section."""
    block = text.split("\n## Inputs")[1]
    rows = re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{32}) \|$", block, flags=re.M)
    return dict(rows)


def test_inputs_section_md5(phase5):
    """The Inputs section lists each file read with the md5 of its bytes."""
    listed = inputs_table(phase5["out"].read_text(encoding="utf-8"))
    assert "numbers_kernel_families.csv" in listed
    for name, md5 in listed.items():
        assert hashlib.md5((phase5["folder"] / name).read_bytes()).hexdigest() == md5, name


def test_default_output_name(tmp_path):
    """Without --out the pack is results/rq2/checkpoint2.md of the folder given, and nothing else is created there."""
    folder = tmp_path / "rq2"
    pack_fixture.write_phase5(folder)
    before = sorted(p.name for p in folder.iterdir())
    done = run_pack(folder)
    assert done.returncode == 0, done.stderr
    after = sorted(p.name for p in folder.iterdir())
    assert sorted(set(after) - set(before)) == ["checkpoint2.md"]
