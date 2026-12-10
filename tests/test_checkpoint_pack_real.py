"""Checks of the committed checkpoint-2 pack (marked `data`; DELIV-05; D-14, D-15, D-16, D-18; SC5), plan 06-13.

rq2_growth/checkpoint_pack.py is tested on fixture outputs in tests/test_checkpoint_pack.py; this module reads what the real build
committed as results/rq2/checkpoint2.md and checkpoint2_sources.md, and every input of them, as git blobs (`git show
HEAD:results/rq2/<file>`, not the working tree, so a local rebuild stays invisible until it is committed). It checks that rebuilding the
pack from the committed input blobs gives the committed bytes, that every number of the Number sources table is the formatted cell of its
committed file, that the md5 of each input is that of its committed blob, that no section is marked provisional, that the D-18 disclosure
and the four D-16 questions are there with their numbers, that all three versions and the four matched bases are named in every block,
that the fitness, matrix and OUT-03 sections hold numbers and no "pending", and that the fixed sentences of the summary and of the
upload-burst check are true of the committed numbers, and that the texts about ageing are those of the committed verdict of the rule test
on networks with ageing (plan 07-07).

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
NOTE_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+\.md)\)")
SOURCES = "checkpoint2_sources.md"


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
def src():
    return committed(SOURCES).decode("utf-8")


@pytest.fixture(scope="module")
def pm():
    """The pack module imported from its file (constants only; main is not run)."""
    spec = importlib.util.spec_from_file_location("checkpoint_pack_real_check", PACK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inputs_folder(text, src, tmp_path_factory):
    """The committed blobs of every file in the pack's Inputs table, and of every linked figure and note, in a temporary results folder."""
    folder = tmp_path_factory.mktemp("pack_real") / "rq2"
    folder.mkdir()
    for name in sorted(set(tcp.inputs_table(src)) | set(LINK.findall(text)) | set(NOTE_LINK.findall(text)) - {SOURCES}):
        (folder / name).write_bytes(committed(name))
    return folder


# ---------------------------------------------------------------- tests
def test_pack_matches_rebuild(text, inputs_folder, tmp_path):
    """Rebuilding the pack from the committed input blobs and figures gives the committed bytes (T-06-23)."""
    out = tmp_path / "checkpoint2.md"  # the same name: the pack names its sources file after itself
    done = tcp.run_pack(inputs_folder, out=out)
    assert done.returncode == 0, done.stderr
    for name in ("checkpoint2.md", SOURCES):
        assert (tmp_path / name).read_bytes() == committed(name), name
        assert b"\r" not in committed(name) and committed(name).endswith(b"\n"), name
    assert f"]({SOURCES})" in text


def test_pack_ledger_real(text, src, inputs_folder, pm):
    """Every Number sources row is the formatted cell of its committed file and is shown in the text (T-06-23)."""
    entries = tcp.sources(src)
    assert len(entries) > 500
    assert [int(e["n"]) for e in entries] == list(range(1, len(entries) + 1))
    body = text
    for entry in entries:
        if entry["file"] == pm.QUOTED_FILE:
            assert pm.QUOTED[entry["key"]][0] == entry["text"]
        else:
            assert tcp.resolve(inputs_folder, entry) == entry["text"], entry
        assert entry["text"] in body, entry
    assert {e["file"] for e in entries} >= {"numbers_kernel_families.csv", "fitness_rule.csv", "fitness_full.csv", "fitness_no_swarm.csv",
                                            "fitness_quant_collapsed.csv", "fitness_outside.csv", "numbers_fitness_recovery.csv",
                                            "kernel_official_tests.csv", "kernel_families_tests.csv", "numbers_fitness_null.csv",
                                            "fitness_sensitivity.csv", "fitness_sensitivity_outside.csv"}


def test_pack_inputs_md5(text, src, pm):
    """Every file of the Inputs table is committed and its md5 is that of the committed blob; the table holds every file the ledger names."""
    listed = tcp.inputs_table(src)
    assert len(listed) == 18 and set(pm.PHASE5_INPUTS) <= set(listed) and "numbers_aging_rule.csv" in listed
    for name, md5 in listed.items():
        assert hashlib.md5(committed(name)).hexdigest() == md5, name
    assert {e["file"] for e in tcp.sources(src)} - {pm.QUOTED_FILE} <= set(listed)
    for figure in LINK.findall(text):
        assert committed(figure)[:8] == b"\x89PNG\r\n\x1a\n", figure


def test_pack_no_provisional(text, pm):
    """No section reads 'provisional run', and no committed Phase 6 input of the pack carries a provisional mark."""
    assert "provisional" not in text.lower() and "provisional" not in committed(SOURCES).decode("utf-8").lower()
    for name, owner in pm.PHASE6_OWNERS.items():
        assert not pm.is_provisional(frame(name)), (name, owner)
    assert not pm.is_provisional(frame("numbers_aging_rule.csv"))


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
    for alpha in pm.QUOTED.values():
        assert alpha[0] in parts[1] and alpha[1] in parts[1]


def test_pack_versions_and_bases(text):
    """Every block names all three versions and the four matched bases: rows in the kernel, fitness and OUT-03 blocks, not applicable in the matrix."""
    for title in (tcp.S_PRE, tcp.S_KERNEL, tcp.S_FITNESS, tcp.S_MATRIX, tcp.S_OUTSIDE):
        block = tcp.section(text, title)
        for version in VERSIONS:
            assert f"### {version}\n" in block, (title, version)
    for title, filled in ((tcp.S_KERNEL, (1, 2)), (tcp.S_FITNESS, (1, 2, 3, 4, 8, 9, 10)), (tcp.S_OUTSIDE, (1, 2, 3, 4))):
        for version in VERSIONS:
            part = tcp.version_block(tcp.section(text, title), version)
            for base in BASES:
                row = tcp.table_row(part, f"{base} (matched base)")
                assert all(row[i] != "n/a" for i in filled) and "pending" not in " ".join(row), (title, version, base)
    matrix = tcp.section(text, tcp.S_MATRIX)
    for base in BASES:
        assert f"- {base} (matched base): not applicable" in matrix, base
    after = tcp.section(text, tcp.S_PENDING)
    assert "](fitness_groups.md)" in after and "](fitness_sensitivity.md)" in after and "Phase 7" in after


def test_pack_claims_real(text, pm):
    """The fixed sentences that carry a finding are true of the committed numbers: the summary and the upload-burst check."""
    families, null = frame("numbers_kernel_families.csv"), frame("numbers_fitness_null.csv")

    def value(numbers, version, series, name):
        row = numbers[(numbers["version"] == version) & (numbers["family"] == "pooled") & (numbers["series"] == series) & (numbers["name"] == name)]
        assert len(row) == 1, (version, series, name)
        return float(row["value"].iloc[0])

    for version in VERSIONS:
        assert value(families, version, "all", "beta_lo") < 1 < value(families, version, "all", "beta_hi"), version  # "close to ... one"
        fitness = frame(f"fitness_{version}.csv").set_index("reading")
        pooled = fitness.loc["pooled"]
        assert float(pooled["gain"]) > float(pooled["gain_shuffle_p95"]) and float(pooled["phi"]) > float(pooled["phi_null_max"]), version
        for statistic in ("phi", "gain"):  # one hit per burst: above the null, by a smaller ratio than all hits, and the null's phi rises too
            once, null_once = float(pooled[f"{statistic}_dedupe"]), value(null, version, "", f"{statistic}_dedupe_max")
            every, null_every = float(pooled[statistic]), float(pooled[f"{statistic}_null_max"])
            assert once > null_once and once / null_once < every / null_every, (version, statistic)
        assert value(null, version, "", "phi_dedupe_max") > float(pooled["phi_null_max"]), version
        negative = [r for r in pack_fixture.FAMILIES if float(fitness.loc[r, "gain_dedupe"]) < 0]
        assert negative == (["Llama"] if version == "quant_collapsed" else []), version  # the one family reading that the text names
    assert pm.BURST_TEXT in text
    assert pm.AGEING_TEXT not in text and "none of those networks has ageing" not in text  # the pack reports the test on networks with ageing
    summary = tcp.section(text, tcp.S_SUMMARY)
    assert "- full, no_swarm, quant_collapsed: label `M2`" in summary


def test_pack_fitness_present_or_pending(text, pm):
    """With fitness_no_swarm.csv committed the fitness, matrix and OUT-03 sections hold numbers and nothing in them reads pending."""
    committed("fitness_no_swarm.csv")  # the real fitness table is committed (06-09), so the sections below read numbers
    for title in (tcp.S_FITNESS, tcp.S_MATRIX, tcp.S_OUTSIDE):
        block = tcp.section(text, title)
        assert "pending" not in block.lower(), title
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


def test_pack_aging_verdict_real(text):
    """The ageing texts of the committed pack are those of the committed verdict: the counts are the committed ones and the agreed sentence is there exactly when it was triggered."""
    numbers = frame("numbers_aging_rule.csv")

    def stage_wide(name):
        row = numbers[(numbers["version"] == "") & (numbers["family"] == "") & (numbers["name"] == name)]
        assert len(row) == 1, name
        return row["value"].iloc[0]

    assert stage_wide("rule_version") == "fitness-rule-3" and stage_wide("provisional") == "False"
    triggered = stage_wide("verdict_triggered") == "1"
    n, called, undetermined = (stage_wide(name) for name in ("n_nofitness_networks", "n_nofitness_called", "n_nofitness_undetermined"))
    assert (n, triggered) == ("30", int(called) > 0)  # the verdict is recomputed from the counts it rests on
    assert (tcp.AGREED in text) == triggered
    summary = tcp.section(text, tcp.S_SUMMARY).splitlines()
    caveat = [x for x in summary if x.startswith("- ") and "ageing" in x.lower()]
    assert len(caveat) == 1
    assert f"{n} networks" in caveat[0] and f"fitness in {called} of" in caveat[0] and f"{undetermined} were undetermined" in caveat[0]
    if triggered:
        last = max(i for i, x in enumerate(summary) if x.startswith("- ") and "label `" in x)
        assert tcp.AGREED in [x for x in summary[last + 1:] if x.strip()][0]  # directly under the labels
        assert tcp.AGREED in tcp.question_one_part(text) and tcp.AGREED in tcp.aging_part(text)
    for version in VERSIONS:
        rows = [tcp.cells(x) for x in tcp.aging_part(text).splitlines() if x.startswith(f"| {version} |")]
        assert len(rows) == 2, version
        for (cell, label), row in zip(tcp.AGING_LABELS.items(), rows):
            counts = numbers[(numbers["version"] == version) & (numbers["family"] == cell)].set_index("name")["value"]
            assert row[1:] == [label, counts["n_networks"], counts["n_called_fitness"], counts["n_undetermined"]], (version, cell)
