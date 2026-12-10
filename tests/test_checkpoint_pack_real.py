"""Checks of the committed checkpoint-2 pack (marked `data`; DELIV-05; D-14, D-15, D-16, D-18; SC5), plan 06-13.

rq2_growth/checkpoint_pack.py is tested on fixture outputs in tests/test_checkpoint_pack.py; this module reads what the real build
committed as results/rq2/checkpoint2.md, and every input of it, as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree,
so a local rebuild stays invisible until it is committed). It checks that rebuilding the pack from the committed input blobs gives the
committed bytes, that every number of the Number sources table is the formatted cell of its committed file, that the md5 of each input
is that of its committed blob, that no section is marked provisional, that the D-18 disclosure and the four D-16 questions are there
with their numbers, that all three versions and the four matched bases are named in every block, and that the fitness, matrix and
OUT-03 sections hold numbers (and no "pending" outside the matched-base lines) once fitness_no_swarm.csv is committed.

Run from the repo root after activating the venv:

    python -m pytest tests/test_checkpoint_pack_real.py -m data -q
"""
import functools
import hashlib
import importlib.util
import re
import subprocess
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import pack_fixture
import test_checkpoint_pack as tcp

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
PACK_SCRIPT = ROOT / "rq2_growth" / "checkpoint_pack.py"
VERSIONS = pack_fixture.VERSIONS
BASES = pack_fixture.BASES
LINK = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def text():
    return committed("checkpoint2.md").decode("utf-8")


@pytest.fixture(scope="module")
def pm():
    """The pack module imported from its file (constants only; main is not run)."""
    spec = importlib.util.spec_from_file_location("checkpoint_pack_real_check", PACK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inputs_folder(text, tmp_path_factory):
    """The committed blobs of every file in the pack's Inputs table, and of every linked figure, in a temporary results folder."""
    folder = tmp_path_factory.mktemp("pack_real") / "rq2"
    folder.mkdir()
    for name in sorted(set(tcp.inputs_table(text)) | set(LINK.findall(text))):
        (folder / name).write_bytes(committed(name))
    return folder


# ---------------------------------------------------------------- tests
def test_pack_matches_rebuild(text, inputs_folder, tmp_path):
    """Rebuilding the pack from the committed input blobs and figures gives the committed bytes (T-06-23)."""
    out = tmp_path / "rebuilt.md"
    done = tcp.run_pack(inputs_folder, out=out)
    assert done.returncode == 0, done.stderr
    assert out.read_bytes() == committed("checkpoint2.md")
    assert b"\r" not in committed("checkpoint2.md") and text.endswith("\n")


def test_pack_ledger_real(text, inputs_folder, pm):
    """Every Number sources row is the formatted cell of its committed file and is shown in the text (T-06-23)."""
    entries = tcp.sources(text)
    assert len(entries) > 500
    assert [int(e["n"]) for e in entries] == list(range(1, len(entries) + 1))
    body = text.split("\n## Number sources")[0]
    for entry in entries:
        if entry["file"] == pm.QUOTED_FILE:
            assert pm.QUOTED[entry["key"]][0] == entry["text"]
        else:
            assert tcp.resolve(inputs_folder, entry) == entry["text"], entry
        assert entry["text"] in body, entry
    assert {e["file"] for e in entries} >= {"numbers_kernel_families.csv", "fitness_rule.csv", "fitness_full.csv", "fitness_no_swarm.csv",
                                            "fitness_quant_collapsed.csv", "fitness_outside.csv", "numbers_fitness_recovery.csv",
                                            "kernel_official_tests.csv", "kernel_families_tests.csv"}


def test_pack_inputs_md5(text, pm):
    """Every file of the Inputs table is committed and its md5 is that of the committed blob; the table holds every file the ledger names."""
    listed = tcp.inputs_table(text)
    assert len(listed) == 14 and set(pm.PHASE5_INPUTS) <= set(listed)
    for name, md5 in listed.items():
        assert hashlib.md5(committed(name)).hexdigest() == md5, name
    assert {e["file"] for e in tcp.sources(text)} - {pm.QUOTED_FILE} <= set(listed)
    for figure in LINK.findall(text):
        assert committed(figure)[:8] == b"\x89PNG\r\n\x1a\n", figure


def test_pack_no_provisional(text, pm):
    """No section reads 'provisional run', and no committed Phase 6 input of the pack carries a provisional mark."""
    assert "provisional" not in text.lower()
    for name, owner in pm.PHASE6_OWNERS.items():
        assert not pm.is_provisional(frame(name)), (name, owner)


def test_pack_disclosure_and_questions(text, pm):
    """The D-18 disclosure and the amendment disclosure verbatim; the four D-16 questions in order with their numbers and figures."""
    block = tcp.section(text, tcp.S_PRE)
    assert pm.DISCLOSURE in block and pm.AMENDMENT_DISCLOSURE in block and pm.CHECKPOINT_TEXT in block
    bound = [line for line in block.splitlines() if "lower bound of the kernel fit" in line]
    assert len(bound) == 1 and "no_swarm" in bound[0] and "full" not in bound[0] and "quant_collapsed" not in bound[0]  # WR-04
    for phrase in ("per-family sd of log eta", "overdispersion phi", "hold-out gains"):
        assert phrase in pm.DISCLOSURE
    questions = tcp.section(text, tcp.S_QUESTIONS)
    heads = [m.start() for m in re.finditer(r"^### Question \d", questions, flags=re.M)]
    assert len(heads) == 4 and heads == sorted(heads)
    parts = [questions[a:b] for a, b in zip(heads, heads[1:] + [len(questions)])]
    for part, question in zip(parts, pm.QUESTIONS):
        assert part.startswith(f"### {question['title']}")
        assert f"]({question['figure'][0]})" in part
    official, tests = frame("numbers_kernel_official.csv"), frame("kernel_official_tests.csv")
    for version in VERSIONS:  # Q3: pooled official and community main beta, the adjusted verdict and p
        line = [x for x in parts[2].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1
        for series in ("official", "community"):
            for name in ("main_beta", "main_beta_lo", "main_beta_hi"):
                row = official[(official["version"] == version) & (official["family"] == "pooled") & (official["series"] == series)
                               & (official["name"] == name)]
                assert len(row) == 1 and format(float(row["value"].iloc[0]), ".3g") in line[0], (version, series, name)
        verdict = tests[(tests["version"] == version) & (tests["test"] == "official_vs_community_beta")]
        assert len(verdict) == 1
        assert verdict["verdict"].iloc[0] in line[0] and format(float(verdict["p_adj"].iloc[0]), ".3g") in line[0]
    for base in BASES:  # Q4: the base beta interval per version
        row = tcp.table_row(parts[3], base)
        for version, cell in zip(VERSIONS, row[1:]):
            params = frame(f"params_{version}.csv")
            e = params[(params["group"] == f"base:{base}") & (params["series"] == "all") & (params["fit"] == "headline")
                       & (params["window"] == "base_25m")]
            assert len(e) == 1
            beta, lo, hi = (format(float(e[c].iloc[0]), ".3g") for c in ("beta", "beta_lo", "beta_hi"))
            assert cell == f"{beta} [{lo}, {hi}]", (base, version)
    counts = []  # the Qwen2.5-7B base pool's official nodes
    for version in VERSIONS:
        row = official[(official["version"] == version) & (official["family"] == "base:Qwen2.5-7B") & (official["name"] == "n_official_nodes")]
        assert len(row) == 1
        counts.append(row["value"].iloc[0])
        line = [x for x in parts[3].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1 and line[0].rstrip(".").endswith(f" {row['value'].iloc[0]}")
    assert counts == ["17", "17", "9"]
    alpha = pm.QUOTED["alpha_rq1"]
    assert alpha[0] in parts[1] and alpha[1] in parts[1]


def test_pack_versions_and_bases(text):
    """Every block names all three versions and the four matched bases: kernel rows final, fitness and OUT-03 pending, matrix not applicable."""
    for title in (tcp.S_PRE, tcp.S_KERNEL, tcp.S_FITNESS, tcp.S_MATRIX, tcp.S_OUTSIDE):
        block = tcp.section(text, title)
        for version in VERSIONS:
            assert f"### {version}\n" in block, (title, version)
    kernel = tcp.section(text, tcp.S_KERNEL)
    for version in VERSIONS:
        part = tcp.version_block(kernel, version)
        for base in BASES:
            row = tcp.table_row(part, f"{base} (matched base)")
            assert row[2] != "n/a" and "pending" not in " ".join(row), (version, base)
    for title in (tcp.S_FITNESS, tcp.S_OUTSIDE):
        block = tcp.section(text, title)
        for base in BASES:
            assert f"- {base} (matched base): pending by Thu 17 Dec (D-15, plan 06-12)" in block, (title, base)
    matrix = tcp.section(text, tcp.S_MATRIX)
    for base in BASES:
        assert f"- {base} (matched base): not applicable" in matrix, base
    pending = tcp.section(text, tcp.S_PENDING)
    assert "FIT-05" in pending and "matched-base fitness, hold-out and OUT-03 rows" in pending


def test_pack_fitness_present_or_pending(text, pm):
    """With fitness_no_swarm.csv committed the fitness, matrix and OUT-03 sections hold numbers and read pending only on the matched-base lines."""
    committed("fitness_no_swarm.csv")  # the real fitness table is committed (06-09), so the sections below read numbers
    for title in (tcp.S_FITNESS, tcp.S_MATRIX, tcp.S_OUTSIDE):
        block = tcp.section(text, title)
        lines = [x for x in block.splitlines() if "(matched base)" not in x]
        assert not [x for x in lines if "pending" in x.lower()], title
        assert "pending: " not in block, title
    pending = tcp.section(text, tcp.S_PENDING)
    assert "not committed yet" not in pending
    for version in VERSIONS:  # the pooled label shown is the label of the committed table
        fitness = frame(f"fitness_{version}.csv")
        pooled = fitness[fitness["reading"] == "pooled"]
        assert len(pooled) == 1
        label = pooled["label"].iloc[0]
        assert label in pm.LABEL_MEANING or label == pm.UNDETERMINED
        assert f"label `{label}`" in tcp.version_block(tcp.section(text, tcp.S_FITNESS), version)
    outside = frame("fitness_outside.csv")
    headline = outside[outside["set"] == "headline"]
    assert len(headline) == 5 * len(VERSIONS)
    assert pm.NOT_YET_TEXT not in text
