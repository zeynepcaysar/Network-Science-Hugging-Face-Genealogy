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
- Contents: the summary at the top, the pre-registration paragraph with both disclosures, the kernel, fitness (both causes of an
  undetermined label, the upload-burst check and the ageing caveat), matrix and OUT-03 sections on all three versions with the four
  matched bases, the four D-16 questions, the list of what comes after the pack, the full rule text at the end, the refusals
  (provisional inputs exit 2, missing figures), and the CHECKPOINT_TEXT that depends on whether the real fitness tables exist.
- Ledger: the sources are their own file beside the pack; every row of Number sources is re-read from its file, no numeric token of the text is unsourced, and the string
  constants of the script hold digits only in decision, plan and requirement ids, dates and the labelled QUOTED constant.
- Stage outputs (slow): the pack reads what the Phase 6 stages themselves write on the fitness fixture, so its keys match the writers.

Run from the repo root after activating the venv:  python -m pytest tests/test_checkpoint_pack.py
"""
import ast
import hashlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import fitness_fixture
import pack_fixture

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "rq2_growth" / "checkpoint_pack.py"
VERSIONS = pack_fixture.VERSIONS

ALLOWED_TOP = set(sys.stdlib_module_names) | {"pandas", "load"}
ALLOWED_RQ2LIB = {"params", "note", "numbers", "stagekit"}
RULE_CONSTANTS = {"RULE_TEXT", "RULE_VERSION", "CUTOFF"}
FORBIDDEN_CALLS = {"classify", "build_thresholds", "run"}


def g3(raw):
    return format(float(raw), ".3g")


def committed_bytes(name, root=ROOT):
    """The bytes of results/rq2/<name> as committed at HEAD (git show, list-form arguments), not whatever is on disk.

    A skip only where there is nothing to check: the folder is not a git checkout (a source archive) or git does not track the file at all.
    A file that git tracks but HEAD does not hold (staged and never committed) is a failure, and so is a file that is tracked and
    committed but missing from the working tree: HEAD still holds it, so it is read.
    """
    rel = f"results/rq2/{name}"

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, cwd=root)

    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        pytest.skip("not a git checkout: the committed files cannot be read")
    shown = git("show", f"HEAD:{rel}")
    if shown.returncode == 0:
        return shown.stdout
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        pytest.skip(f"{rel} is not tracked by git")
    raise AssertionError(f"{rel} is tracked but not committed at HEAD: {shown.stderr.decode('utf-8', 'replace')}")


def committed_frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False)."""
    return pd.read_csv(io.BytesIO(committed_bytes(name)), dtype=str, keep_default_na=False)


def test_committed_bytes_reads_head_and_skips_only_untracked_files(tmp_path):
    """HEAD is read even when the working copy is gone; a staged file HEAD lacks fails; only a file git does not track is skipped."""
    def git(*args):
        done = subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args], capture_output=True, cwd=tmp_path)
        assert done.returncode == 0, done.stderr
    git("init", "-q")
    (tmp_path / "results" / "rq2").mkdir(parents=True)
    (tmp_path / "results" / "rq2" / "kept.csv").write_bytes(b"a,b\n1,2\n")
    git("add", "results/rq2/kept.csv")
    git("commit", "-q", "-m", "one")
    (tmp_path / "results" / "rq2" / "kept.csv").unlink()  # missing from the working tree, committed at HEAD: read, not skipped
    assert committed_bytes("kept.csv", tmp_path) == b"a,b\n1,2\n"
    (tmp_path / "results" / "rq2" / "staged.csv").write_bytes(b"x\n")
    git("add", "results/rq2/staged.csv")
    with pytest.raises(AssertionError, match="tracked but not committed"):
        committed_bytes("staged.csv", tmp_path)
    with pytest.raises(pytest.skip.Exception, match="not tracked"):
        committed_bytes("never_added.csv", tmp_path)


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


def sources_path(out):
    """The sources file the pack writes beside its output: <name>_sources.md."""
    out = Path(out)
    return out.with_name(f"{out.stem}_sources.md")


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
    entries = sources(sources_path(phase5["out"]).read_text(encoding="utf-8"))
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
    again = phase5["base"] / "again" / "pack.md"  # the same name: the pack names its sources file after itself
    again.parent.mkdir()
    done = run_pack(phase5["folder"], out=again)
    assert done.returncode == 0, done.stderr
    assert again.read_bytes() == first
    assert sources_path(again).read_bytes() == sources_path(phase5["out"]).read_bytes()
    for text in (first.decode("utf-8"), sources_path(again).read_bytes().decode("utf-8")):
        assert not re.search(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", text)
        assert "\r" not in text and text.endswith("\n")


def inputs_table(text):
    """{file: md5} of the Inputs section."""
    block = text.split("\n## Inputs")[1]
    rows = re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{32}) \|$", block, flags=re.M)
    return dict(rows)


def test_inputs_section_md5(phase5):
    """The Inputs section lists each file read with the md5 of its bytes."""
    listed = inputs_table(sources_path(phase5["out"]).read_text(encoding="utf-8"))
    assert "numbers_kernel_families.csv" in listed
    for name, md5 in listed.items():
        assert hashlib.md5((phase5["folder"] / name).read_bytes()).hexdigest() == md5, name


def test_default_output_name(tmp_path):
    """Without --out the pack is results/rq2/checkpoint2.md of the folder given, with its sources file, and nothing else is created there."""
    folder = tmp_path / "rq2"
    pack_fixture.write_phase5(folder)
    before = sorted(p.name for p in folder.iterdir())
    done = run_pack(folder)
    assert done.returncode == 0, done.stderr
    after = sorted(p.name for p in folder.iterdir())
    assert sorted(set(after) - set(before)) == ["checkpoint2.md", "checkpoint2_sources.md"]
    assert "](checkpoint2_sources.md)" in (folder / "checkpoint2.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- helpers of the content tests
@pytest.fixture(scope="module")
def pm():
    """The pack module imported from its file (constants and formats; main is not run)."""
    spec = importlib.util.spec_from_file_location("checkpoint_pack_under_test", PACK)
    module = importlib.util.module_from_spec(spec)
    sys.modules["checkpoint_pack_under_test"] = module
    spec.loader.exec_module(module)
    return module


def build_case(base, name, phase6=True, args=(), **kwargs):
    """Write the fixture outputs into base/name/rq2, run the pack and return everything a test needs."""
    folder = Path(base) / name / "rq2"
    v5 = pack_fixture.write_phase5(folder)
    v6 = pack_fixture.write_phase6(folder, **kwargs) if phase6 else None
    out = Path(base) / f"{name}.md"
    done = run_pack(folder, *args, out=out)
    text = out.read_text(encoding="utf-8") if out.exists() else None
    src = sources_path(out).read_text(encoding="utf-8") if sources_path(out).exists() else None
    return {"folder": folder, "v5": v5, "v6": v6, "out": out, "done": done, "text": text, "sources": src}


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """Phase 5 and Phase 6 fixture outputs, default labels (M1, undetermined by disagreement, M2)."""
    case = build_case(tmp_path_factory.mktemp("pack_full"), "full")
    assert case["done"].returncode == 0, case["done"].stderr
    return case


@pytest.fixture(scope="module")
def causes(tmp_path_factory):
    """Both causes of an undetermined pooled label (full: signals_disagree, quant_collapsed: not_finite) and a plain M1 on no_swarm."""
    labels = {"full": ("undetermined", "signals_disagree"), "no_swarm": ("M1", ""), "quant_collapsed": ("undetermined", "not_finite")}
    case = build_case(tmp_path_factory.mktemp("pack_causes"), "causes", labels=labels)
    assert case["done"].returncode == 0, case["done"].stderr
    case["labels"] = labels
    return case


@pytest.fixture(scope="module")
def rule_only(tmp_path_factory):
    """The rule table and the recovery numbers are committed, the real fitness tables and OUT-03 are not (06-09 has not run)."""
    base = tmp_path_factory.mktemp("pack_rule_only")
    folder = Path(base) / "rule_only" / "rq2"
    pack_fixture.write_phase5(folder)
    values = pack_fixture.write_phase6(folder)
    for name in ("fitness_full.csv", "fitness_no_swarm.csv", "fitness_quant_collapsed.csv", "fitness_outside.csv", *pack_fixture.BASE_FILES,
                 *pack_fixture.PHASE6_NOTES, *pack_fixture.PHASE6_FIGURES):
        (folder / name).unlink()
    out = Path(base) / "rule_only.md"
    done = run_pack(folder, out=out)
    assert done.returncode == 0, done.stderr
    return {"folder": folder, "v6": values, "out": out, "text": out.read_text(encoding="utf-8")}


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table_row(block, first):
    """The cells of the one table row of block whose first cell is `first`."""
    found = [cells(line) for line in block.splitlines() if line.startswith(f"| {first} |")]
    assert len(found) == 1, f"{len(found)} rows start with {first!r}"
    return found[0]


def version_block(block, version):
    """The text of the '### version' subsection."""
    return block.split(f"### {version}\n", 1)[1].split("\n### ", 1)[0]


def count_text(raw):
    return f"{int(raw):,}"


def percent_text(raw):
    return f"{float(raw):.1%}"


def or_na(raw, fmt=g3):
    return "n/a" if raw == "" else fmt(raw)


S_PRE, S_KERNEL, S_FITNESS = "Pre-registration", "Kernel (final, Phase 5)", "Fitness (preliminary)"
S_MATRIX, S_OUTSIDE = "2x2 recovery matrix (preliminary)", "Fitness and outside measures, OUT-03 (preliminary)"
S_QUESTIONS, S_PENDING = "Open questions for the instructor", "After this pack"
S_SUMMARY, S_RULE = "Summary", "The full decision rule"
BURST_HEAD, AGEING_HEAD = "### Upload-burst check", "### Ageing"
BASES = pack_fixture.BASES


# ---------------------------------------------------------------- pre-registration (D-08, D-18, U-4, U-5)
def test_preregistration_paragraph(full, pm):
    """The rule in short, RULE_VERSION, both disclosures and CHECKPOINT_TEXT verbatim; per version the four thresholds with their separation flags; the seeds."""
    block = section(full["text"], S_PRE)
    for constant in (pm.RULE_SHORT, pm.RULE_VERSION, pm.CUTOFF[:10], pm.DISCLOSURE, pm.AMENDMENT_DISCLOSURE, pm.CHECKPOINT_TEXT):
        assert constant in block
    assert pm.RULE_TEXT not in block and S_RULE in block  # the full wording is the last section (user decision 2026-12-10)
    assert pm.NOT_YET_TEXT not in block
    rule = full["v6"]["rule"]
    for version in VERSIONS:
        part = version_block(block, version)
        for threshold in pack_fixture.THRESHOLDS:
            entry = rule[version][threshold]
            expected = [threshold, g3(entry["value"]), entry["set_by"], g3(entry["lower_edge"]), g3(entry["upper_edge"]),
                        "yes" if entry["separated"] == "True" else "no"]
            assert table_row(part, threshold) == expected, (version, threshold)
    assert table_row(version_block(block, "quant_collapsed"), "gain")[-1] == "no"  # the fixture has one failed separation: shown, not hidden
    assert "1 to 3" in block and "11, 12, 15" in block  # read from numbers_fitness_recovery.csv, not hard-coded


def test_rule_text_at_the_end(full, rule_only, pm):
    """The full rule text is the last section of the pack, once; the short form before it names both tests, the disagreement and both attachment signals."""
    for case in (full, rule_only):
        text = case["text"]
        assert text.count(pm.RULE_TEXT) == 1 and pm.RULE_TEXT in section(text, S_RULE)
        assert re.findall(r"^## (.+)$", text, flags=re.M)[-1] == S_RULE
    for phrase in ("phi", "held-out gain", "shuffle", "undetermined", "within-node beta", "kernel beta"):
        assert phrase in pm.RULE_SHORT, phrase
    assert len(pm.RULE_SHORT) < len(pm.RULE_TEXT) / 3 and not re.search(r"\d", pm.RULE_SHORT)


def test_seeds_are_read_not_hard_coded(tmp_path):
    """A consecutive range of test seeds is shown as 'first to last'; other seeds as a list."""
    case = build_case(tmp_path, "range", seeds=(10, list(range(301, 311))))
    assert case["done"].returncode == 0, case["done"].stderr
    block = section(case["text"], S_PRE)
    assert "1 to 10" in block and "301 to 310" in block


def test_disclosure_scope(pm):
    """D-18: one sentence, digit-free, naming what the research look covered and that its numbers are not quoted."""
    sentence = pm.DISCLOSURE
    assert sentence.count(". ") == 0 and sentence.endswith(".") and not re.search(r"\d", sentence)
    for phrase in ("no_swarm", "per-family sd of log eta", "overdispersion phi", "hold-out gains", "before any decision rule was committed",
                   "not quoted anywhere", "simulated cells", "calibration seeds"):
        assert phrase in sentence, phrase


def test_amendment_disclosure_scope(pm, full):
    """U-4, U-5 and the correction: amended twice before any real number; the attachment half is not blind; digit-free."""
    text = pm.AMENDMENT_DISCLOSURE
    assert not re.search(r"\d", text)
    for phrase in ("amended twice", "before the first real fitness run", "loosened the pass mark after a failure",
                   "after seeing the failed seeds", "changes what counts as a pass", "fitness_recovery.md", "not blind",
                   "kernel beta interval", "within-node fixed-effect beta", "already known", "all three versions",
                   "could only be popularity without fitness, popularity with fitness, or undetermined",
                   "only the fitness half of the verdict was open"):
        assert phrase in text, phrase
    assert text in section(full["text"], S_PRE)


def test_rank_p_wording(pm):
    """The rank p is (1 + null seeds at or above) / (1 + null seeds): the sentence says so and does not call it a share (WR-03)."""
    assert "share of null seeds" not in pm.PHI_READING
    assert "one plus the number of null seeds at or above the observed value" in pm.PHI_READING
    assert "over one plus the number of null seeds" in pm.PHI_READING and "never zero" in pm.PHI_READING


def test_threshold_on_the_fit_bound(pm):
    """A kernel beta threshold whose lower edge is the bound of the kernel fit is named, with what it is used for (WR-04)."""
    from rq2lib import kernel
    assert pm.BETA_FLOOR == kernel.BETA_MIN  # the pack imports no estimator, so it carries the bound itself
    rule = pd.DataFrame([{"version": v, "threshold": t, "lower_edge": edge} for v, t, edge in (
        ("full", "kernel_beta", "-0.0047"), ("no_swarm", "kernel_beta", "-1.0"), ("no_swarm", "fe_beta", "-1.0"))])
    lines = pm.bound_lines(rule)
    assert len(lines) == 2 and lines[1] == ""
    assert "no_swarm" in lines[0] and "full" not in lines[0]
    assert "not comparable" in lines[0] and "only when fitness is not found" in lines[0]
    assert pm.bound_lines(rule.iloc[:1]) == []


def test_wording_for_the_instructor(full, pm):
    """Read as the instructor: terms explained at first use, no sentence in conflict with the disclosure or the committed numbers (06-13)."""
    text = full["text"]
    guide = text.split("\n## Pre-registration")[0]
    assert pm.READING_GUIDE in guide  # the terms come before their first use
    for term in ("hit", "eta", "preferential attachment", "M0", "M1", "M2", "fitness_only", "n/a", "NB2", "preliminary"):
        assert term in pm.READING_GUIDE, term
    assert "Each threshold comes from calibration seeds only" not in text  # T_gain and T_phi also read the M1 null
    assert "before any real fitness number was computed" not in text  # D-18 says the research look saw real numbers earlier
    assert "before the first real fitness run" in section(text, S_PRE) and pm.DISCLOSURE in section(text, S_PRE)
    kernel = section(text, S_KERNEL)
    assert "not an estimate of beta" in kernel and "edge of the range" in kernel
    fitness = section(text, S_FITNESS)
    assert pm.LABEL_READING in fitness and "carry no label" in pm.LABEL_READING and "consistent with fitness" in pm.LABEL_READING
    assert "no value for that cell" in pm.READING_GUIDE
    assert "mark met" in section(text, S_MATRIX) and "many of their seeds" not in section(text, S_MATRIX)
    outside = section(text, S_OUTSIDE)
    assert "role says how" in outside.lower() and "partly built in" in outside and "bootstrap" in outside
    question_four = section(text, S_QUESTIONS).split("### Question 4")[1]
    assert "empty by construction" in question_four and "has no fit" in question_four and "instruct release" in question_four
    for word in ("proves", "proven", "causes", "caused by"):  # the wording rules: never a causal claim
        assert word not in text.replace(pm.RULE_TEXT, ""), word


def test_attachment_claim_matches_committed_files():
    """The 'attachment half is not blind' claim holds on the committed files: kernel beta lower limit and FE beta lie above their thresholds."""
    rule = committed_frame("fitness_rule.csv")  # read at HEAD: a missing or renamed committed file fails, it is not skipped
    families = committed_frame("numbers_kernel_families.csv")
    fe = committed_frame("numbers_kernel_fe.csv")

    def threshold(version, name):
        return float(rule[(rule["version"] == version) & (rule["threshold"] == name)]["value"].iloc[0])

    def value(frame, version, name):
        part = frame[(frame["version"] == version) & (frame["family"] == "pooled") & (frame["series"] == "all") & (frame["name"] == name)]
        return float(part["value"].iloc[0])

    for version in VERSIONS:
        assert value(families, version, "beta_lo") > threshold(version, "kernel_beta"), version
        assert value(fe, version, "fe_beta") > threshold(version, "fe_beta"), version


def test_checkpoint_text_depends_on_fitness_tables(full, rule_only, pm):
    """CHECKPOINT_TEXT only when the real fitness tables exist; otherwise a sentence that no real fitness number exists yet."""
    with_tables = section(full["text"], S_PRE)
    assert pm.CHECKPOINT_TEXT in with_tables and pm.NOT_YET_TEXT not in with_tables
    without = section(rule_only["text"], S_PRE)
    assert pm.NOT_YET_TEXT in without and pm.CHECKPOINT_TEXT not in without
    assert "No fitness number of the real network has been computed yet" in pm.NOT_YET_TEXT
    assert pm.RULE_SHORT in without and pm.DISCLOSURE in without and pm.AMENDMENT_DISCLOSURE in without
    for version in VERSIONS:  # the committed rule is shown either way
        assert version_block(without, version)
    for title in (S_FITNESS, S_OUTSIDE):
        assert "pending: fitness_" in section(rule_only["text"], title)
    assert "pending" not in section(rule_only["text"], S_MATRIX)


def test_pending_without_phase6(phase5, pm):
    """With the Phase 5 outputs only the run exits 0; the Phase 6 sections read pending, and so do the D-15 items and the missing files."""
    assert phase5["done"].returncode == 0, phase5["done"].stderr
    text = phase5["out"].read_text(encoding="utf-8")
    for title in (S_FITNESS, S_MATRIX, S_OUTSIDE):
        assert "pending" in section(text, title), title
    assert pm.NOT_YET_TEXT in section(text, S_PRE)
    pending = section(text, S_PENDING)
    for keyword, plan in (("FIT-05", "06-11"), ("12-month", "06-12")):
        line = [x for x in pending.splitlines() if x.startswith("- ") and keyword in x]
        assert len(line) == 1 and plan in line[0] and "pending by Thu 17 Dec" in line[0], keyword
    for name in ("fitness_rule.csv", "numbers_fitness_recovery.csv", "fitness_full.csv", "fitness_no_swarm.csv", "fitness_quant_collapsed.csv",
                 "fitness_outside.csv", "numbers_fitness_null.csv", *pack_fixture.BASE_FILES):
        assert name in pending, name


def test_after_the_pack(full, rule_only):
    """What is done points to its note instead of reading pending; the ageing, turnover and model-ladder work is named as still to come."""
    done, waiting = section(full["text"], S_PENDING), section(rule_only["text"], S_PENDING)
    for keyword, note_file in (("FIT-05", "fitness_groups.md"), ("12-month", "fitness_sensitivity.md")):
        line = [x for x in done.splitlines() if x.startswith("- ") and keyword in x]
        assert len(line) == 1 and f"]({note_file})" in line[0] and "pending" not in line[0], keyword
        line = [x for x in waiting.splitlines() if x.startswith("- ") and keyword in x]
        assert len(line) == 1 and "pending by Thu 17 Dec" in line[0] and "](" not in line[0], keyword
    assert "not committed yet" not in done
    for phrase in ("Phase 7", "ageing", "hub turnover", "Phase 8", "growth models"):
        assert phrase in done, phrase


# ---------------------------------------------------------------- the summary (user decision 2026-12-10)
def test_summary_at_the_top(full, pm):
    """The first section: the question, the label of each version, the evidence table, what could change the reading and the four questions; short."""
    text = full["text"]
    assert re.findall(r"^## (.+)$", text, flags=re.M)[0] == S_SUMMARY
    block = section(text, S_SUMMARY)
    assert "preliminary" in block.lower() and len([x for x in block.splitlines() if x]) <= 40
    assert "consistent with" in block and "not a proof" in block
    assert "not all of it" in block and "does not explain the result" not in block  # the burst check shrinks the excess, it does not settle it
    assert "preferential attachment" in block and "fitness" in block
    for version in VERSIONS:
        label = full["v6"]["labels"][version][0]
        line = [x for x in block.splitlines() if x.startswith("- ") and version in x and f"label `{label}`" in x]
        assert len(line) == 1, version
        e, pooled = full["v6"]["fitness"][version]["pooled"], full["v5"]["kernel_families"][version]
        assert table_row(block, version) == [version, f"{g3(pooled['beta'])} [{g3(pooled['beta_lo'])}, {g3(pooled['beta_hi'])}]", g3(e["phi"]),
                                             g3(e["phi_null_max"]), g3(e["gain"]), g3(e["gain_shuffle_p95"])]
    for phrase in ("can produce the same pattern", "age", "Phase 7", "upload burst", "no_swarm", "adapter swarms", "quantised copies"):
        assert phrase in block, phrase
    for question in pm.QUESTIONS:
        assert f"- {question['title']}" in block
    assert not re.search(r"\b(?:D-\d\d|U-\d|FIT-\d\d|OUT-\d\d)\b", block)  # no project codes before the reading guide


def test_summary_groups_equal_labels(tmp_path):
    """Versions with the same label share one line; an undetermined label says what disagrees."""
    labels = {"full": ("M2", ""), "no_swarm": ("M2", ""), "quant_collapsed": ("undetermined", "signals_disagree")}
    case = build_case(tmp_path, "same", labels=labels)
    assert case["done"].returncode == 0, case["done"].stderr
    block = section(case["text"], S_SUMMARY)
    assert "- full, no_swarm: label `M2`" in block
    line = [x for x in block.splitlines() if x.startswith("- quant_collapsed: label `undetermined`")]
    assert len(line) == 1 and "disagree" in line[0]


def test_summary_without_fitness(phase5, rule_only):
    """Without the real fitness tables the summary says so, shows the kernel beta and claims nothing about fitness."""
    for text in (phase5["out"].read_text(encoding="utf-8"), rule_only["text"]):
        block = section(text, S_SUMMARY)
        assert "pending" in block and "label `" not in block and "upload burst" not in block.lower()
        for version in VERSIONS:
            pooled = phase5["values"]["kernel_families"][version]
            assert f"{g3(pooled['beta'])} [{g3(pooled['beta_lo'])}, {g3(pooled['beta_hi'])}]" in table_row(block, version)


# ---------------------------------------------------------------- the sources file (user decision 2026-12-10)
def test_sources_in_their_own_file(full):
    """The pack holds neither the sources table nor the md5 list; it links the file beside it that does, and says so at the top."""
    text, src = full["text"], full["sources"]
    assert "## Number sources" not in text and "## Inputs" not in text and not re.search(r"[0-9a-f]{32}", text)
    assert src is not None and "\n## Number sources" in src and "\n## Inputs" in src
    name = sources_path(full["out"]).name
    assert f"[{name}]({name})" in text.split("\n## ")[0]
    assert full["out"].name in src.split("\n## ")[0]


# ---------------------------------------------------------------- upload bursts and ageing (user decision 2026-12-10)
def test_burst_check(full, pm):
    """Per version the pooled phi and gain on all hits and on one hit per burst, each beside the null maximum of the same kind; labelled secondary."""
    block = section(full["text"], S_FITNESS)
    part = block.split(BURST_HEAD, 1)[1].split("\n### ", 1)[0]
    assert pm.BURST_TEXT in part
    for phrase in ("secondary", "not part of the rule", "one hit per uploader, parent and day", "does not catch"):
        assert phrase in pm.BURST_TEXT, phrase
    rows = [cells(x) for x in part.splitlines() if x.startswith("| ")]
    for version in VERSIONS:
        e, null = full["v6"]["fitness"][version]["pooled"], full["v6"]["burst_null"][version]
        assert [version, "phi", g3(e["phi"]), g3(e["phi_null_max"]), g3(e["phi_dedupe"]), g3(null["phi_dedupe_max"])] in rows, version
        assert [version, "gain per hit", g3(e["gain"]), g3(e["gain_null_max"]), g3(e["gain_dedupe"]), g3(null["gain_dedupe_max"])] in rows, version


AS_OF = ("As of 14 Dec 2026, the date of the checkpoint session. The notes it links to may have changed since; the recovery check of the "
         "ageing curve has passed since then (aging_recovery.md).")


def test_as_of_line(full, pm):
    """One fixed line near the top dates the pack to the session of 14 Dec 2026 and says that the recovery check has passed since; it is its own
    paragraph after the generated-by paragraph and before the summary, and it carries no number, so the sources file does not move."""
    text = full["text"]
    assert pm.AS_OF_TEXT == AS_OF and text.count(AS_OF) == 1
    paragraphs = text.split("\n\n")
    assert paragraphs[0].startswith("# Checkpoint 2 pack") and paragraphs[1].startswith("Generated by `rq2_growth/checkpoint_pack.py`")
    assert paragraphs[2] == AS_OF and paragraphs[3].startswith("## Summary")
    assert "14 Dec 2026" not in full["sources"] and "aging_recovery" not in full["sources"]


def test_ageing_caveat(full, pm):
    """The fitness section says that ageing is not in the model, that it can look like fitness, and that Phase 7 measures it."""
    block = section(full["text"], S_FITNESS)
    part = block.split(AGEING_HEAD, 1)[1].split("\n### ", 1)[0]
    assert pm.AGEING_TEXT in part
    for phrase in ("not in the model", "may be ageing", "within-node beta", "Phase 7"):
        assert phrase in pm.AGEING_TEXT, phrase


def test_question_one_is_the_problem(full):
    """Question 1 states that popularity and fitness can produce the same pattern as the problem, not as a reason for the rule (D-16, changed)."""
    part = section(full["text"], S_QUESTIONS).split("### Question 1")[1].split("### Question 2")[0]
    for phrase in ("Popularity and fitness can produce the same pattern", "Polya-Lundberg", "the problem we ask about", "not an argument for our rule",
                   "none of those networks has ageing"):
        assert phrase in part, phrase
    assert "make our combined decision rule an accepted way" not in full["text"]


# ---------------------------------------------------------------- refusal
def test_provisional_refused(tmp_path):
    """A provisional Phase 6 input exits 2 and writes nothing; with --allow-provisional the affected sections say 'provisional run'."""
    case = build_case(tmp_path, "prov", provisional=True)
    assert case["done"].returncode == 2, case["done"].stdout
    assert "provisional" in case["done"].stderr and not case["out"].exists()
    allowed = build_case(tmp_path, "prov_ok", provisional=True, args=("--allow-provisional",))
    assert allowed["done"].returncode == 0, allowed["done"].stderr
    for title in (S_PRE, S_FITNESS, S_MATRIX, S_OUTSIDE):
        assert "provisional run" in section(allowed["text"], title), title
    assert "provisional run" not in section(allowed["text"], S_KERNEL)


def test_final_run_has_no_provisional_mark(full):
    assert "provisional run" not in full["text"]


# ---------------------------------------------------------------- the kernel section
def test_kernel_section(full):
    """Final Phase 5 numbers per version: pooled, four families and four matched bases, the FE beta, and the test verdicts."""
    block = section(full["text"], S_KERNEL)
    v5 = full["v5"]
    for version in VERSIONS:
        part = version_block(block, version)
        pooled = v5["kernel_families"][version]
        assert table_row(part, "pooled four families") == ["pooled four families", g3(pooled["a"]),
                                                          f"{g3(pooled['beta'])} [{g3(pooled['beta_lo'])}, {g3(pooled['beta_hi'])}]"]
        for family in pack_fixture.FAMILIES:
            row = v5["params"][version][family]
            assert table_row(part, family) == [family, g3(row["a"]), f"{g3(row['beta'])} [{g3(row['beta_lo'])}, {g3(row['beta_hi'])}]"]
        for base in BASES:
            row = v5["params"][version][f"base:{base}"]
            assert table_row(part, f"{base} (matched base)") == [f"{base} (matched base)", g3(row["a"]),
                                                                f"{g3(row['beta'])} [{g3(row['beta_lo'])}, {g3(row['beta_hi'])}]"]
        assert g3(v5["fe"][version]["fe_beta"]) in part and g3(v5["fe"][version]["pooled_beta"]) in part
        bases = v5["bases_test"][version]
        official = v5["official_test"][version]
        assert bases["verdict"] in part and g3(bases["p_adj"]) in part
        assert official["verdict"] in part and g3(official["p_adj"]) in part
    for figure in ("kernel_families_pi_k.png", "kernel_families_bases.png"):
        assert f"]({figure})" in block


def test_versions_and_bases(full):
    """Each block names the three versions and the four bases: rows in the kernel, fitness and OUT-03 blocks, not applicable in the matrix."""
    text = full["text"]
    for title in (S_KERNEL, S_FITNESS, S_MATRIX, S_OUTSIDE):
        block = section(text, title)
        for version in VERSIONS:
            assert f"### {version}\n" in block, (title, version)
    for base in BASES:
        assert f"{base} (matched base)" in section(text, S_KERNEL)
        for version in VERSIONS:
            e = full["v6"]["bases"][version][base]
            row = table_row(version_block(section(text, S_FITNESS), version), f"{base} (matched base)")
            assert row == [f"{base} (matched base)", count_text(e["n_selected"]), percent_text(e["hit_share"]), g3(e["sd_log_eta"]), g3(e["phi"]),
                           "n/a", "n/a", "n/a", f"{g3(e['gain'])} [{g3(e['gain_lo'])}, {g3(e['gain_hi'])}]", g3(e["gain_shuffle_p95"]),
                           count_text(e["n_shuffles"])], (version, base)
            o = full["v6"]["bases_outside"][version][base]
            row = table_row(version_block(section(text, S_OUTSIDE), version), f"{base} (matched base)")
            assert row == [f"{base} (matched base)"] + [cell for m in ("downloads_per_day", "log_params") for cell in (
                count_text(o[m]["n"]), f"{g3(o[m]['rho'])} [{g3(o[m]['rho_lo'])}, {g3(o[m]['rho_hi'])}]")], (version, base)
        lines = [x for x in section(text, S_MATRIX).splitlines() if base in x]
        assert len(lines) == 1 and "not applicable" in lines[0], base
    assert "pending" not in section(text, S_FITNESS) and "pending" not in section(text, S_OUTSIDE)


def test_bases_pending_without_their_tables(rule_only, tmp_path):
    """Without the matched-base tables the fitness and OUT-03 sections list the four bases as pending by Thu 17 Dec, once each."""
    case = build_case(tmp_path, "nobases")
    for name in pack_fixture.BASE_FILES:
        (case["folder"] / name).unlink()
    done = run_pack(case["folder"], out=case["out"])
    assert done.returncode == 0, done.stderr
    for text in (rule_only["text"], case["out"].read_text(encoding="utf-8")):
        for base in BASES:
            for title in (S_FITNESS, S_OUTSIDE):
                lines = [x for x in section(text, title).splitlines() if base in x]
                assert len(lines) == 1, (title, base)
                assert "pending by Thu 17 Dec" in lines[0] and "D-15" in lines[0] and "06-12" in lines[0]


# ---------------------------------------------------------------- the fitness section
def test_fitness_section(full):
    """Preliminary; per version and reading the coverage, sd log eta, phi against the null, the gain with its interval and the p95 shuffle control."""
    block = section(full["text"], S_FITNESS)
    assert block.startswith("## Fitness (preliminary)")
    assert "preliminary" in block.lower() and "necessary, not sufficient" in block
    for version in VERSIONS:
        part = version_block(block, version)
        for reading in pack_fixture.READINGS:
            e = full["v6"]["fitness"][version][reading]
            expected = [reading, count_text(e["n_selected"]), percent_text(e["hit_share"]), g3(e["sd_log_eta"]), g3(e["phi"]),
                        g3(e["phi_null_p97_5"]), g3(e["phi_null_max"]), g3(e["phi_rank_p"]),
                        "n/a" if e["gain"] == "" else f"{g3(e['gain'])} [{g3(e['gain_lo'])}, {g3(e['gain_hi'])}]",
                        or_na(e["gain_shuffle_p95"]), count_text(e["n_shuffles"])]
            assert table_row(part, reading) == expected, (version, reading)
        label = full["v6"]["labels"][version][0]
        assert f"label `{label}`" in part
    for figure in ("fitness_eta_ccdf.png", "fitness_holdout.png"):
        assert f"]({figure})" in block


def test_undetermined_causes(causes):
    """The label is shown exactly as in the table, with the rule's reason, for both causes of undetermined, and nothing turns it into another label."""
    block = section(causes["text"], S_FITNESS)
    table = {v: pd.read_csv(causes["folder"] / f"fitness_{v}.csv", dtype=str, keep_default_na=False) for v in VERSIONS}
    for version in VERSIONS:
        part = version_block(block, version)
        pooled = table[version][table[version]["reading"] == "pooled"].iloc[0]
        assert f"label `{pooled['label']}`" in part
        assert pooled["rule_reason"] in part
        if pooled["rule_cause"]:
            assert f"cause `{pooled['rule_cause']}`" in part
    disagree, not_finite, plain = (version_block(block, v) for v in ("full", "quant_collapsed", "no_swarm"))
    assert "The two fitness signals disagree" in disagree and "neither fitness nor preferential attachment" in disagree
    assert "does not choose" in disagree
    assert "needs is not finite" in not_finite and "The two fitness signals disagree" not in not_finite
    assert "does not choose" not in not_finite
    assert "label `M1`" in plain and "disagree" not in plain and "not finite" not in plain
    for label in ("M0", "fitness_only", "M2"):
        assert f"label `{label}`" not in block


@pytest.mark.parametrize("name", ["badlabel", "badcause"])
def test_unknown_label_or_cause_exits_1(tmp_path, name):
    """A label outside the rule's vocabulary, or an undetermined without a known cause, is an error and writes nothing."""
    case = build_case(tmp_path, name, labels={"full": ("undetermined", "signals_disagree")})
    path = case["folder"] / "fitness_full.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    pooled = frame["reading"] == "pooled"
    if name == "badlabel":
        frame.loc[pooled, "label"] = "M9"
    else:
        frame.loc[pooled, "rule_cause"] = "other"
    frame.to_csv(path, index=False, lineterminator="\n")
    case["out"].unlink()
    done = run_pack(case["folder"], out=case["out"])
    assert done.returncode == 1, name
    assert "fitness_full.csv" in done.stderr and not case["out"].exists()


def test_rule_version_mismatch_exits_1(tmp_path):
    """A rule table written by another rule version is refused: the pack states the rule of its own code."""
    case = build_case(tmp_path, "oldrule")
    path = case["folder"] / "fitness_rule.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["rule_version"] = "fitness-rule-2"
    frame.to_csv(path, index=False, lineterminator="\n")
    case["out"].unlink()
    done = run_pack(case["folder"], out=case["out"])
    assert done.returncode == 1 and "fitness_rule.csv" in done.stderr and not case["out"].exists()


# ---------------------------------------------------------------- the matrix and OUT-03
def test_matrix_section(full, pm):
    """Asserted cell x label counts with right, undetermined and wrong; the spurious kernel beta and the FE bound share of the fitness-only cells."""
    block = section(full["text"], S_MATRIX)
    matrix = full["v6"]["matrix"]
    part = version_block(block, "no_swarm")
    for cell, planted in pack_fixture.ASSERTED_CELLS:
        e = matrix["no_swarm"][(cell, "asserted")]
        expected = [cell, planted] + [count_text(e[f"n_label_{label}"]) for label in ("M0", "M1", "fitness_only", "M2", "undetermined")] + [
            count_text(e["n_passed"]), count_text(e["n_undetermined"]), count_text(e["n_wrong"]), count_text(e["n_seeds"]),
            "yes" if e["pass_mark_met"] == "True" else "no"]
        found = [row for row in (cells(x) for x in part.splitlines() if x.startswith(f"| {cell} |")) if len(row) == len(expected)]
        assert found == [expected], cell
    assert "undetermined seed of a cell with planted fitness is fitness that was planted and not found" in block
    for version in VERSIONS:
        rows = [cells(x) for x in version_block(block, version).splitlines() if x.startswith("| ")]
        for cell, role in matrix[version]:
            if cell.startswith("fitness_only"):
                e = matrix[version][(cell, role)]
                assert [cell, role, count_text(e["n_seeds"]), g3(e["kernel_beta_mean"]), percent_text(e["fe_at_bound_share"])] in rows, (version, cell, role)
    for version in ("full", "quant_collapsed"):
        assert pm.MATRIX_NO_ASSERTED_TEXT in version_block(block, version)
    assert pm.MATRIX_NO_ASSERTED_TEXT not in version_block(block, "no_swarm")


def measure_label(measure):
    """The plain label of an outside measure (written here, independently of the pack)."""
    return {"downloads_per_day": "downloads per day since creation", "downloads_30d": "downloads in the last month", "likes": "likes",
            "log_params": "log of the parameter count", "official": "official uploader (control)"}[measure]


def test_outside_section(full):
    """OUT-03: the headline set's partial rho with its interval per version and measure, with the role; the shrunk set is not the one shown."""
    block = section(full["text"], S_OUTSIDE)
    for version in VERSIONS:
        part = version_block(block, version)
        for measure, role in pack_fixture.MEASURES:
            e = full["v6"]["outside"][version][measure]
            expected = [measure_label(measure), role, count_text(e["n"]), f"{g3(e['rho'])} [{g3(e['rho_lo'])}, {g3(e['rho_hi'])}]"]
            assert table_row(part, measure_label(measure)) == expected, (version, measure)
    assert "](fitness_outside_forest.png)" in block


# ---------------------------------------------------------------- the four open questions (D-16)
def test_open_questions(full, pm):
    """Four questions in D-16 order, each with its numbers and a figure."""
    block = section(full["text"], S_QUESTIONS)
    heads = [m.start() for m in re.finditer(r"^### Question \d", block, flags=re.M)]
    assert len(heads) == 4 and heads == sorted(heads)
    parts = [block[a:b] for a, b in zip(heads, heads[1:] + [len(block)])]
    v5, v6 = full["v5"], full["v6"]
    figures = ("kernel_fe_beta.png", "kernel_families_pi_k.png", "kernel_official_pi_k.png", "kernel_families_bases.png")
    for part, figure in zip(parts, figures):
        assert f"]({figure})" in part
    assert "Polya-Lundberg" in parts[0] and "alpha" in parts[1] and "official" in parts[2] and "matched base" in parts[3]
    for version in VERSIONS:  # Q1: pooled versus fixed-effect beta, simulated M2 cell and the fitness-only spurious beta
        line = [x for x in parts[0].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1
        fe, e = v5["fe"][version], v6["matrix"][version][("fitness_only_lognormal", "calibration")]
        for raw in (fe["pooled_beta"], fe["fe_beta"], fe["m2_pooled_beta_mean"], fe["m2_fe_beta_mean"], e["kernel_beta_mean"]):
            assert g3(raw) in line[0], (version, raw)
    assert set(pm.QUOTED) == {f"alpha_{version}" for version in VERSIONS}
    for version in VERSIONS:  # Q2: pooled beta and the quoted alpha ranges of RQ1 (with their source) per version
        quoted_text, quoted_source = pm.QUOTED[f"alpha_{version}"]
        assert quoted_source in parts[1] and "fbd1f98" in quoted_source
        pooled = v5["kernel_families"][version]
        line = [x for x in parts[1].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1
        for name in ("beta", "beta_lo", "beta_hi"):
            assert g3(pooled[name]) in line[0]
        assert quoted_text in line[0]
    for version in VERSIONS:  # Q3: official and community main beta, adjusted verdict and p
        line = [x for x in parts[2].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1
        o = v5["official"][version]
        for series in ("official", "community"):
            for name in ("main_beta", "main_beta_lo", "main_beta_hi"):
                assert g3(o[series][name]) in line[0], (version, series, name)
        t = v5["official_test"][version]
        assert t["verdict"] in line[0] and g3(t["p_adj"]) in line[0]
    for base in BASES:  # Q4: the four base beta intervals per version
        row = table_row(parts[3], base)
        for version, cell in zip(VERSIONS, row[1:]):
            e = v5["params"][version][f"base:{base}"]
            assert cell == f"{g3(e['beta'])} [{g3(e['beta_lo'])}, {g3(e['beta_hi'])}]", (base, version)
    for version in VERSIONS:  # the Qwen2.5-7B base pool's official nodes: 17, 17 and 9
        line = [x for x in parts[3].splitlines() if x.startswith(f"- {version}:")]
        assert len(line) == 1 and line[0].rstrip(".").endswith(f" {v5['qwen_official'][version]}")
    assert [v5["qwen_official"][v] for v in VERSIONS] == ["17", "17", "9"]


# ---------------------------------------------------------------- the ledger
FORMAT = {
    "g3": lambda raw: format(float(raw), ".3g"), "count": lambda raw: f"{int(raw):,}", "percent": lambda raw: f"{float(raw):.1%}",
    "text": str, "yesno": lambda raw: "yes" if raw == "True" else "no", "calib_range": lambda raw: f"1 to {int(raw)}",
    "seed_list": lambda raw: (lambda s: f"{s[0]} to {s[-1]}" if s == list(range(s[0], s[-1] + 1)) and len(s) > 1 else ", ".join(map(str, s)))(
        [int(x) for x in raw.split(";")])}


def resolve(folder, entry):
    """The text of one ledger entry, re-read from its file by its key and column and formatted here."""
    frame = pd.read_csv(Path(folder) / entry["file"], dtype=str, keep_default_na=False)
    where = dict(item.split("=", 1) for item in entry["key"].split(" "))
    if {"stage", "family"} <= set(frame.columns):
        where = {("family" if k == "group" else k): v for k, v in where.items()}
    keep = pd.Series(True, index=frame.index)
    for column, value in where.items():
        keep &= frame[column] == value
    assert keep.sum() == 1, (entry, int(keep.sum()))
    raw = frame.loc[keep, entry["column"]].iloc[0]
    if raw == "":
        return "n/a"
    return FORMAT[entry["format"]](raw)


def test_ledger_resolves(full, pm):
    """Every Number sources row, re-read from its file by key and column and formatted, equals the text shown; the ledger numbers run 1..N."""
    entries = sources(full["sources"])
    assert len(entries) > 200
    assert [int(e["n"]) for e in entries] == list(range(1, len(entries) + 1))
    body = full["text"]
    for entry in entries:
        if entry["file"] == pm.QUOTED_FILE:
            assert pm.QUOTED[entry["key"]][0] == entry["text"]
        else:
            assert resolve(full["folder"], entry) == entry["text"], entry
        assert entry["text"] in body, entry
    assert {e["file"] for e in entries} >= {"numbers_kernel_families.csv", "fitness_rule.csv", "fitness_full.csv", "fitness_outside.csv",
                                            "numbers_fitness_recovery.csv", "params_no_swarm.csv", "kernel_official_tests.csv",
                                            "numbers_fitness_null.csv", *pack_fixture.BASE_FILES}


NUMBER = re.compile(r"\d+(?:\.\d+)?")


def string_constants(tree):
    """Every str constant of a module that is not a docstring."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docstrings.add(id(node.body[0].value))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings]


def test_no_unsourced_numbers(full, pm):
    """Every numeric token of the body is in a ledger text or in a vetted string constant (ids, dates, the rule text, the base labels)."""
    tree = ast.parse(PACK.read_text(encoding="utf-8"))
    vetted = [n.value for n in string_constants(tree)] + [pm.RULE_TEXT, pm.RULE_VERSION, pm.CUTOFF, *pm.params.BASE_LABELS]
    allowed = {tok for text in vetted for tok in NUMBER.findall(text)}
    allowed |= {tok for entry in sources(full["sources"]) for tok in NUMBER.findall(entry["text"])}
    body = full["text"]
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)
    body = re.sub(r"^\s*[-*]\s", "", body, flags=re.M)
    stray = sorted({tok for tok in NUMBER.findall(body) if tok not in allowed})
    assert stray == []


ALLOWED_DIGITS = [r"\b\d{2} Dec 2026\b", r"\b[A-Za-z_][A-Za-z_]*\d[\w.]*", r"\b[A-Za-z]+-\d{1,2}\b", r"\b\d\d-\d\d\b", r"\b\d{2} Dec\b", r"\b12-month\b", r"\b12-step\b",
                  r"\b2x2\b", r"\b(?:Phase|Checkpoint|Question) \d\b", r"\bat least 10 hits\b"]


def test_constants_digits(pm):
    """Digits in the string constants only in decision, plan and requirement ids, dates, identifiers and QUOTED; the disclosures hold none."""
    tree = ast.parse(PACK.read_text(encoding="utf-8"))
    quoted = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "QUOTED" for t in node.targets):
            quoted = {id(n) for n in ast.walk(node.value)}
    for node in string_constants(tree):
        if id(node) in quoted:
            continue
        rest = node.value
        for pattern in ALLOWED_DIGITS:
            rest = re.sub(pattern, " ", rest)
        assert not re.search(r"\d", rest), f"line {node.lineno}: {node.value!r}"
    assert not re.search(r"\d", pm.DISCLOSURE) and not re.search(r"\d", pm.AMENDMENT_DISCLOSURE)
    assert all(re.search(r"\d", text) for text, _ in pm.QUOTED.values())  # the labelled quoted constants hold digits


def test_figures_linked(full, tmp_path):
    """Every linked PNG exists; a missing Phase 5 figure exits 1; a missing Phase 6 figure renders as pending."""
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", full["text"])
    assert links and all(link.endswith(".png") and (full["folder"] / link).is_file() for link in links)
    case = build_case(tmp_path, "nofig5")
    (case["folder"] / "kernel_fe_beta.png").unlink()
    case["out"].unlink()
    done = run_pack(case["folder"], out=case["out"])
    assert done.returncode == 1 and "kernel_fe_beta.png" in done.stderr and not case["out"].exists()
    case = build_case(tmp_path, "nofig6")
    (case["folder"] / "fitness_holdout.png").unlink()
    case["out"].unlink()
    done = run_pack(case["folder"], out=case["out"])
    assert done.returncode == 0, done.stderr
    text = case["out"].read_text(encoding="utf-8")
    assert "](fitness_holdout.png)" not in text and "pending: fitness_holdout.png" in text
    assert "](fitness_eta_ccdf.png)" in text
    assert "fitness_holdout.png" in section(text, S_PENDING)


def test_inputs_cover_every_file_read(full, pm):
    """The Inputs section lists every Phase 5 file and the Phase 6 files read, each with the md5 of its bytes."""
    listed = inputs_table(full["sources"])
    expected = set(pm.PHASE5_INPUTS) | {f for files in pm.PHASE6_INPUTS.values() for f in files}
    assert set(listed) == expected
    for name, md5 in listed.items():
        assert hashlib.md5((full["folder"] / name).read_bytes()).hexdigest() == md5, name


# ---------------------------------------------------------------- the committed inputs and the stage outputs
COMMITTED = ("numbers_kernel_families.csv", "numbers_kernel_fe.csv", "numbers_kernel_official.csv", "kernel_families_tests.csv",
             "kernel_official_tests.csv", "params_full.csv", "params_no_swarm.csv", "params_quant_collapsed.csv", "fitness_rule.csv",
             "numbers_fitness_recovery.csv", *pack_fixture.PHASE5_FIGURES)


def test_pack_on_committed_inputs(tmp_path, pm):
    """The pack builds from the committed Phase 5 files, the rule table and the recovery numbers (simulated numbers only): their layouts match the code."""
    folder = tmp_path / "rq2"
    folder.mkdir()
    for name in COMMITTED:  # no real fitness table, no OUT-03: only what is committed before the first real run, read at HEAD
        (folder / name).write_bytes(committed_bytes(name))
    out = tmp_path / "pack.md"
    done = run_pack(folder, out=out)
    assert done.returncode == 0, done.stderr
    text = out.read_text(encoding="utf-8")
    block = section(text, S_PRE)
    assert "1 to 10" in block and "301 to 310" in block and pm.RULE_VERSION in block
    rule = committed_frame("fitness_rule.csv")
    for row in rule.itertuples():
        assert g3(row.value) in table_row(version_block(block, row.version), row.threshold)
    numbers = committed_frame("numbers_fitness_recovery.csv")
    m2 = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "M2") & (numbers["series"] == "asserted")].set_index("name")["value"]
    row = table_row(version_block(section(text, S_MATRIX), "no_swarm"), "M2")
    assert row[7] == count_text(m2["n_passed"]) and row[9] == count_text(m2["n_wrong"])
    families = committed_frame("numbers_kernel_families.csv")
    beta = families[(families["version"] == "no_swarm") & (families["family"] == "pooled") & (families["series"] == "all") & (families["name"] == "beta")]
    assert g3(beta["value"].iloc[0]) in version_block(section(text, S_KERNEL), "no_swarm")
    assert pm.NOT_YET_TEXT in block and "pending" in section(text, S_FITNESS)
    assert "Qwen2.5-7B" in section(text, S_QUESTIONS)


@pytest.mark.slow
def test_pack_on_stage_outputs(tmp_path_factory):
    """The pack reads what the Phase 6 stages write on the fitness fixture (provisional), so its keys match the writers; no section reads pending."""
    start = time.time()
    base = tmp_path_factory.mktemp("pack_stage_outputs")
    data, results, external, expected = fitness_fixture.build(base)
    fitness_fixture.write_outside(external, data)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    elsewhere = base / "elsewhere"
    paths = ("--rule", inputs["rule"], "--groups", inputs["groups"], "--null", inputs["null"])
    done = fitness_fixture.run(ROOT / "rq2_growth" / "fitness.py", "--versions", *VERSIONS, "--reps", 20, "--provisional", *paths,
                               "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    done = fitness_fixture.run(ROOT / "rq2_growth" / "fitness_outside.py", "--versions", *VERSIONS, "--reps", 20, "--provisional", *paths,
                               "--outside", external / "outside_measures.parquet", "--size", external / "model_size.parquet",
                               "--official", external / "official_list.csv", "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    done = fitness_fixture.run(ROOT / "rq2_growth" / "fitness_sensitivity.py", "--versions", *VERSIONS, "--reps", 20, "--provisional", *paths,
                               "--outside", external / "outside_measures.parquet", "--size", external / "model_size.parquet",
                               "--official", external / "official_list.csv", "--max-workers", 2, data=data, results=results, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    second = base / "second"
    shutil.copytree(results, second)  # a second results folder for the recovery run; it holds the small null and the params files
    recovery = fitness_fixture.run(ROOT / "rq2_growth" / "fitness_recovery.py", "--versions", "no_swarm", "--n-calib", 2, "--test-seeds", 101, 102,
                                   "--reps", 10, "--provisional", "--max-workers", 2, data=data, results=second, cwd=elsewhere)
    assert recovery.returncode in (0, 3), recovery.stderr  # the fixture is too small to promise a passing matrix; the numbers file is written either way
    folder = base / "pack" / "rq2"
    pack_fixture.write_phase5(folder)
    stage = Path(results) / "rq2"
    for name in ("fitness_rule.csv", "fitness_full.csv", "fitness_no_swarm.csv", "fitness_quant_collapsed.csv", "fitness_outside.csv",
                 *pack_fixture.BASE_FILES, *pack_fixture.PHASE6_FIGURES):
        shutil.copy2(stage / name, folder / name)
    pack_fixture.write_null_numbers(folder, {"burst_null": {}}, "True")  # the fixture's null has no_swarm only, the pack needs all three versions
    shutil.copy2(Path(second) / "rq2" / "numbers_fitness_recovery.csv", folder / "numbers_fitness_recovery.csv")
    out = base / "pack.md"
    done = run_pack(folder, "--allow-provisional", out=out)
    assert done.returncode == 0, done.stderr
    text = out.read_text(encoding="utf-8")
    for title in (S_PRE, S_FITNESS, S_MATRIX, S_OUTSIDE):
        block = section(text, title)
        assert "pending" not in block, title
        assert "provisional run" in block, title
    pooled = pd.read_csv(folder / "fitness_no_swarm.csv", dtype=str, keep_default_na=False).query("reading == 'pooled'").iloc[0]
    assert f"label `{pooled['label']}`" in version_block(section(text, S_FITNESS), "no_swarm")
    print(f"slow pack test: {time.time() - start:.0f} s")


# ================================================================ the rule test on networks that age (plan 07-07, D-06)
# numbers_aging_rule.csv is an optional Phase 7 input. Without it the pack is what it was before this plan, byte for byte; with it the
# ageing caveat of the summary, the ageing section after the burst check and the ageing sentence of Question 1 take the new text, and
# the agreed sentence stands in the pack exactly when the rule read fitness in a network without fitness.
OLD_PACK_MD5 = {"pack": "6b8bd27a0d853ddca49faf148cc28838", "sources": "50f2adde80508443b79a038c9ccf613e"}  # of the pack on the Phase 5 and 6 fixtures, built before plan 07-07
AGREED = "popularity, plus fitness or aging that we cannot separate"  # D-06, written here and not imported
AGING_LABELS = {"pop_aging": "without fitness", "pop_fitness_aging": "with fitness"}  # the plain names of the two kinds of network in the pack
CODES = re.compile(r"\b(?:D-\d\d|U-\d|FIT-\d\d|OUT-\d\d|\d\d-\d\d)\b")


def build_case7(base, name, triggered=False, provisional=False, args=()):
    """Phase 5, 6 and 7 fixture outputs into base/name/rq2, one run of the pack, and everything a test needs."""
    folder = Path(base) / name / "rq2"
    v5 = pack_fixture.write_phase5(folder)
    v6 = pack_fixture.write_phase6(folder)
    v7 = pack_fixture.write_phase7(folder, triggered=triggered, provisional=provisional)
    out = Path(base) / f"{name}.md"
    done = run_pack(folder, *args, out=out)
    text = out.read_text(encoding="utf-8") if out.exists() else None
    src = sources_path(out).read_text(encoding="utf-8") if sources_path(out).exists() else None
    return {"folder": folder, "v5": v5, "v6": v6, "v7": v7, "out": out, "done": done, "text": text, "sources": src}


@pytest.fixture(scope="module")
def quiet(tmp_path_factory):
    """The rule read fitness in none of the networks without fitness (three undetermined)."""
    case = build_case7(tmp_path_factory.mktemp("pack_quiet"), "quiet", triggered=False)
    assert case["done"].returncode == 0, case["done"].stderr
    return case


@pytest.fixture(scope="module")
def loud(tmp_path_factory):
    """The rule read fitness in three networks without fitness (one M2 and two fitness_only)."""
    case = build_case7(tmp_path_factory.mktemp("pack_loud"), "loud", triggered=True)
    assert case["done"].returncode == 0, case["done"].stderr
    return case


def without_as_of(data):
    """The bytes of a pack without the paragraph that dates it to the session (the golden hashes below are those of the packs before that line)."""
    return data.replace(("\n\n" + AS_OF).encode("utf-8"), b"")


def test_pack_without_phase7_is_unchanged(tmp_path):
    """Without numbers_aging_rule.csv the pack and its sources file are the bytes that the code before plan 07-07 wrote on the same fixtures."""
    case = build_case(tmp_path, "golden")
    assert case["done"].returncode == 0, case["done"].stderr
    assert AS_OF.encode("utf-8") in case["out"].read_bytes()
    assert hashlib.md5(without_as_of(case["out"].read_bytes())).hexdigest() == OLD_PACK_MD5["pack"]
    assert hashlib.md5(sources_path(case["out"]).read_bytes()).hexdigest() == OLD_PACK_MD5["sources"]
    assert "numbers_aging_rule.csv" not in case["sources"] and "pending: numbers_aging_rule" not in case["text"]


def test_agreed_sentence_is_shared(pm):
    """The pack's sentence is the one of rq2lib.aging_verdict, and the pack reads its input list from PHASE7_INPUTS."""
    from rq2lib import aging_verdict
    assert pm.AGREED_SENTENCE == aging_verdict.SENTENCE == AGREED
    assert pm.PHASE7_INPUTS == {"aging_rule": ("numbers_aging_rule.csv",), "second_reading": ("aging_fitness.csv", "numbers_aging_spread.csv")}


def aging_part(text):
    """The text of the ageing subsection of the fitness section (its heading starts with 'Ageing')."""
    return section(text, S_FITNESS).split(AGEING_HEAD, 1)[1].split("\n### ", 1)[0]


def question_one_part(text):
    return section(text, S_QUESTIONS).split("### Question 1")[1].split("### Question 2")[0]


def caveat_line(text):
    """The summary bullet about ageing."""
    lines = [x for x in section(text, S_SUMMARY).splitlines() if x.startswith("- ") and "ageing" in x.lower()]
    assert len(lines) == 1, lines
    return lines[0]


def test_pack_with_verdict_not_triggered(quiet, full, pm):
    """The three texts give the counts and keep the caveat that part of the reading may be ageing; none says ageing is ruled out."""
    text, totals = quiet["text"], quiet["v7"]["totals"]
    assert (totals["n_networks"], totals["n_called"], totals["n_undetermined"]) == ("30", "0", "3")
    assert AGREED not in text and "ruled out" not in text and pm.AGEING_TEXT not in text
    assert "none of those networks has ageing" not in text  # the sentence that no tested network had ageing is gone
    caveat = caveat_line(text)
    assert f"{totals['n_networks']} networks" in caveat and f"fitness in {totals['n_called']} of them" in caveat
    assert f"{totals['n_undetermined']} were undetermined" in caveat and "may still be ageing" in caveat
    part = aging_part(text)
    assert "may still be ageing" in part and "without ageing" in part and "not a rate" in part
    for version in VERSIONS:  # per version and cell: networks, read as fitness, undetermined
        for cell, label in AGING_LABELS.items():
            e = quiet["v7"]["cells"][(cell, version)]
            assert [version, label, e["n_networks"], e["n_called_fitness"], e["n_undetermined"]] in [cells(x) for x in part.splitlines() if x.startswith("| ")]
    q1 = question_one_part(text)
    assert f"{totals['n_networks']} networks" in q1 and f"fitness in {totals['n_called']} of them" in q1
    assert f"{totals['n_undetermined']} were undetermined" in q1 and "Popularity and fitness can produce the same pattern" in q1
    assert "the problem we ask about" in q1 and "not an argument for our rule" in q1


def test_pack_with_verdict_triggered(loud, pm):
    """The agreed sentence stands directly under the labels of the summary and in Question 1, the undetermined count is shown, and the caveat stays."""
    text, totals = loud["text"], loud["v7"]["totals"]
    assert (totals["n_networks"], totals["n_called"], totals["n_undetermined"]) == ("30", "3", "3")
    block = section(text, S_SUMMARY).splitlines()
    last_label = max(i for i, x in enumerate(block) if x.startswith("- ") and "label `" in x)
    following = [x for x in block[last_label + 1:] if x.strip()]
    assert AGREED in following[0], following[0]  # the next non-blank line under the label lines
    assert AGREED in question_one_part(text) and AGREED in aging_part(text)
    for part in (caveat_line(text), question_one_part(text), aging_part(text)):
        assert f"fitness in {totals['n_called']} of" in part or f"{totals['n_called']} of the {totals['n_networks']}" in part
        assert f"{totals['n_undetermined']} " in part and "undetermined" in part
    assert "may be ageing" in caveat_line(text) and "none of those networks has ageing" not in text and pm.AGEING_TEXT not in text
    for version in VERSIONS:
        for cell, label in AGING_LABELS.items():
            e = loud["v7"]["cells"][(cell, version)]
            assert [version, label, e["n_networks"], e["n_called_fitness"], e["n_undetermined"]] in [cells(x) for x in aging_part(text).splitlines() if x.startswith("| ")]


def test_agreed_sentence_only_when_triggered(quiet, loud, full):
    """The sentence is in the pack exactly when the verdict is triggered (and in no pack without the Phase 7 file)."""
    assert AGREED in loud["text"] and AGREED not in quiet["text"] and AGREED not in full["text"]


def test_old_numbers_unchanged(full, quiet, loud):
    """Every ledger entry of the pack without the new file is in the pack with it, and the only old lines that change are the four ageing texts."""
    def entries(case):
        return {(e["file"], e["key"], e["column"], e["format"], e["text"]) for e in sources(case["sources"])}
    before = entries(full)
    for case in (quiet, loud):
        assert before <= entries(case)
        assert len(entries(case) - before) > 0  # the new counts are in the ledger
        lines = set(case["text"].splitlines())
        removed = [x for x in full["text"].splitlines() if x not in lines and not x.startswith("Generated by")]  # the header names the sources file after the pack
        assert len(removed) == 4 and all("age" in x.lower() for x in removed), removed  # caveat bullet, section title and text, Question 1


@pytest.mark.parametrize("case_name", ("quiet", "loud"))
def test_summary_still_one_screen(case_name, request):
    """The summary keeps its limit of 40 non-blank lines and holds no project code with the new text."""
    block = section(request.getfixturevalue(case_name)["text"], S_SUMMARY)
    assert len([x for x in block.splitlines() if x.strip()]) <= 40
    assert not CODES.search(block), CODES.search(block)


@pytest.mark.parametrize("case_name", ("quiet", "loud"))
def test_ledger_with_aging_resolves(case_name, request, pm):
    """Every ledger entry of a pack with the Phase 7 file is re-read from its file and shown; the file is listed with its md5."""
    case = request.getfixturevalue(case_name)
    entries = sources(case["sources"])
    assert [int(e["n"]) for e in entries] == list(range(1, len(entries) + 1))
    assert any(e["file"] == "numbers_aging_rule.csv" for e in entries)
    for entry in entries:
        if entry["file"] != pm.QUOTED_FILE:
            assert resolve(case["folder"], entry) == entry["text"], entry
        assert entry["text"] in case["text"], entry
    listed = inputs_table(case["sources"])
    assert set(listed) == set(pm.PHASE5_INPUTS) | {f for files in pm.PHASE6_INPUTS.values() for f in files} | {"numbers_aging_rule.csv"}
    for name, md5 in listed.items():
        assert hashlib.md5((case["folder"] / name).read_bytes()).hexdigest() == md5, name
    stray = sorted({tok for tok in NUMBER.findall(re.sub(r"!\[[^\]]*\]\([^)]*\)", "", re.sub(r"^\s*[-*]\s", "", case["text"], flags=re.M)))
                    if tok not in {t for e in entries for t in NUMBER.findall(e["text"])}
                    | {tok for n in string_constants(ast.parse(PACK.read_text(encoding="utf-8"))) for tok in NUMBER.findall(n.value)}
                    | {tok for text in (pm.RULE_TEXT, pm.RULE_VERSION, pm.CUTOFF, *pm.params.BASE_LABELS) for tok in NUMBER.findall(text)}})
    assert stray == []


def test_provisional_aging_rule_refused(tmp_path):
    """A provisional numbers_aging_rule.csv exits 2 and writes nothing; with --allow-provisional the ageing section says 'provisional run' and no verdict is used."""
    case = build_case7(tmp_path, "prov7", provisional=True)
    assert case["done"].returncode == 2, case["done"].stdout
    assert "numbers_aging_rule.csv" in case["done"].stderr and "provisional" in case["done"].stderr and not case["out"].exists()
    allowed = build_case7(tmp_path, "prov7_ok", provisional=True, args=("--allow-provisional",))
    assert allowed["done"].returncode == 0, allowed["done"].stderr
    assert "provisional run" in aging_part(allowed["text"]) and AGREED not in allowed["text"]
    assert "none of those networks has ageing" in allowed["text"]  # a provisional run decides nothing: the text stays what it was


def test_aging_rule_input_is_checked(tmp_path):
    """A numbers file of another rule version, or a complete one without its verdict rows, exits 1 and names the file; nothing is written."""
    for name, drop in (("other_rule", None), ("no_verdict", "verdict_triggered")):
        folder = Path(tmp_path) / name / "rq2"
        pack_fixture.write_phase5(folder)
        pack_fixture.write_phase6(folder)
        pack_fixture.write_phase7(folder, triggered=False)
        path = folder / "numbers_aging_rule.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        if drop is None:
            lines = [x.replace("fitness-rule-3", "fitness-rule-9") for x in lines]
        else:
            lines = [x for x in lines if f",{drop}," not in x]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out = Path(tmp_path) / f"{name}.md"
        done = run_pack(folder, out=out)
        assert done.returncode == 1, (name, done.stdout)
        assert "numbers_aging_rule.csv" in done.stderr and not out.exists()


# ================================================================ the second fitness reading (aging_fitness.csv, secondary, D-05)
# aging_fitness.csv and numbers_aging_spread.csv are optional Phase 7 inputs. Without both the pack is what it was before the subsection,
# byte for byte; with both the only change is one inserted subsection of the fitness section, after the ageing subsection.
SECOND_READING_OLD_MD5 = {"pack": "71df6373e21ab7850baf5c62a9c15c18", "sources": "498c90cc6fcbc209e7a2daf70733d1eb"}  # the quiet 07-07 fixture named "quiet", built before the subsection
SECOND_HEAD = "### Second fitness reading"
SECOND_FILES = ("aging_fitness.csv", "numbers_aging_spread.csv")
KERNEL_FITS = ("joint", "beta1")
KERNEL_TEXT = {"joint": "joint", "beta1": "beta fixed at one"}  # the kernel rows as the pack names them
NEGATIVE_ROWS = (("base:Mistral-7B", "joint", "full"), ("base:Mistral-7B", "joint", "no_swarm"), ("base:Mistral-7B", "joint", "quant_collapsed"),
                 ("base:Mistral-7B", "beta1", "quant_collapsed"))  # the committed base rows with a negative held-out gain
AGING_FITNESS_COLUMNS = ("version", "group", "kernel_fit", "a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits",
                         "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_null_p97_5",
                         "phi_null_max", "gain_null_max", "phi_rank_p", "phi_plain", "gain_plain", "reading", "cutoff", "aging_point_id", "provisional")


def second_reading_rows():
    """The 30 rows of a fixture aging_fitness.csv as dicts of text: pooled rows above their null and above the plain phi, base rows with empty null columns."""
    rows = []
    for v, version in enumerate(VERSIONS):
        for k, fit in enumerate(KERNEL_FITS):
            rows.append({"version": version, "group": "pooled", "kernel_fit": fit, "phi": f"{0.2213 + 0.0171 * v + 0.0293 * k:.8g}",
                         "phi_plain": f"{0.0417 + 0.0113 * v:.8g}", "gain": f"{0.0517 + 0.0071 * v + 0.0129 * k:.8g}",
                         "gain_lo": f"{0.0113 + 0.0031 * v:.8g}", "gain_hi": f"{0.0919 + 0.0043 * v + 0.0061 * k:.8g}",
                         "phi_null_max": f"{0.0257 + 0.0067 * v:.8g}", "gain_null_max": f"{0.00137 + 0.00041 * v:.8g}",
                         "phi_rank_p": "0.047619048"})
            for b, base in enumerate(BASES):
                negative = ("base:" + base, fit, version) in NEGATIVE_ROWS
                gain = -(0.0431 + 0.0197 * v + 0.0083 * k) if negative else 0.0621 + 0.0237 * b + 0.0071 * v + 0.0137 * k
                rows.append({"version": version, "group": "base:" + base, "kernel_fit": fit, "phi": f"{0.1109 + 0.0311 * b + 0.0173 * v + 0.0397 * k:.8g}",
                             "gain": f"{gain:.8g}", "gain_lo": f"{gain - 0.0913 - 0.0059 * b:.8g}", "gain_hi": f"{gain + 0.1177 + 0.0067 * v:.8g}"})
    return rows


def write_second_reading(folder, edit=None, files=SECOND_FILES, provisional=False, n_seeds=20):
    """Write aging_fitness.csv (edit may change the list of row dicts) and numbers_aging_spread.csv (n_seeds) into folder."""
    rows = second_reading_rows()
    if edit is not None:
        edit(rows)
    frame = pd.DataFrame([{**{c: "" for c in AGING_FITNESS_COLUMNS}, "reading": "secondary", "cutoff": "2026-05-01T00:00:00Z", "provisional": str(bool(provisional)),
                           **row} for row in rows], columns=list(AGING_FITNESS_COLUMNS))
    if "aging_fitness.csv" in files:
        pack_fixture.write_table(folder, "aging_fitness.csv", frame)
    if "numbers_aging_spread.csv" in files:
        pack_fixture.write_numbers(folder, "numbers_aging_spread.csv", [("aging_spread", "", "", "", "cutoff", "2026-05-01T00:00:00Z"),
                                                                        ("aging_spread", "", "", "", "n_seeds", n_seeds),
                                                                        ("aging_spread", "", "", "", "provisional", str(bool(provisional)))])
    return rows


def build_second(base, name, edit=None, files=SECOND_FILES, args=(), provisional=False):
    """The 07-07 fixture (rule test not triggered) plus the second-reading files, one run of the pack named <name>.md."""
    folder = Path(base) / name / "rq2"
    pack_fixture.write_phase5(folder)
    pack_fixture.write_phase6(folder)
    pack_fixture.write_phase7(folder, triggered=False)
    rows = write_second_reading(folder, edit, files, provisional)
    out = Path(base) / f"{name}.md"
    done = run_pack(folder, *args, out=out)
    text = out.read_text(encoding="utf-8") if out.exists() else None
    src = sources_path(out).read_text(encoding="utf-8") if sources_path(out).exists() else None
    return {"folder": folder, "rows": rows, "out": out, "done": done, "text": text, "sources": src}


def second_part(text):
    """The second-reading subsection of the fitness section (up to the next '### ' or '## ')."""
    return section(text, S_FITNESS).split(SECOND_HEAD, 1)[1].split("\n### ", 1)[0]


@pytest.fixture(scope="module")
def second(tmp_path_factory):
    case = build_second(tmp_path_factory.mktemp("pack_second"), "quiet")
    assert case["done"].returncode == 0, case["done"].stderr
    return case


def test_second_reading_absent_is_unchanged(tmp_path):
    """Without both files (none, or only one of them) the pack and its sources file are the bytes of the code before the subsection, and neither file is read."""
    for name, files in (("none", ()), ("only_fitness", ("aging_fitness.csv",)), ("only_spread", ("numbers_aging_spread.csv",))):
        case = build_second(Path(tmp_path) / name, "quiet", files=files)
        assert case["done"].returncode == 0, case["done"].stderr
        assert hashlib.md5(without_as_of(case["out"].read_bytes())).hexdigest() == SECOND_READING_OLD_MD5["pack"], name
        assert hashlib.md5(sources_path(case["out"]).read_bytes()).hexdigest() == SECOND_READING_OLD_MD5["sources"], name
        assert "aging_fitness.csv" not in case["sources"] and "numbers_aging_spread.csv" not in case["sources"], name


def test_second_reading_inserted_only(tmp_path, second):
    """With the files the pack differs from the pack without them by insertions only, in one subsection after the ageing subsection."""
    import difflib
    without = build_second(Path(tmp_path) / "without", "quiet", files=())
    before, after = without["text"].splitlines(), second["text"].splitlines()
    ops = [op for op in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes() if op[0] != "equal"]
    assert [op[0] for op in ops] == ["insert"], ops
    inserted = after[ops[0][3]:ops[0][4]]
    assert inserted[0].startswith(SECOND_HEAD) and "(secondary)" in inserted[0]
    assert not any(line.startswith("## ") or (line.startswith("### ") and i > 0) for i, line in enumerate(inserted))
    fitness = section(second["text"], S_FITNESS)
    assert fitness.index(AGEING_HEAD) < fitness.index(SECOND_HEAD) and fitness.count(SECOND_HEAD) == 1
    assert aging_part(second["text"]) == aging_part(without["text"])


def test_second_reading_ledger(second, pm):
    """Every number of the subsection is a ledger entry of aging_fitness.csv or numbers_aging_spread.csv, and every such entry resolves to its cell."""
    entries = [e for e in sources(second["sources"]) if e["file"] in SECOND_FILES]
    assert {e["file"] for e in entries} == set(SECOND_FILES)
    keys = [e["key"] for e in entries if e["file"] == "aging_fitness.csv"]
    assert all(re.fullmatch(r"version=\S+ group=\S+ kernel_fit=\S+", key) for key in keys)
    for entry in entries:
        assert resolve(second["folder"], entry) == entry["text"], entry
    part = second_part(second["text"])
    allowed = {tok for e in entries for tok in NUMBER.findall(e["text"])} | {"12"} | {tok for base in pm.params.BASE_LABELS for tok in NUMBER.findall(base)}
    stray = sorted({tok for tok in NUMBER.findall(CODES.sub("", part)) if tok not in allowed})  # decision ids such as D-05 are not numbers
    assert stray == []
    assert "numbers_aging_spread.csv" in inputs_table(second["sources"]) and "aging_fitness.csv" in inputs_table(second["sources"])
    for name, md5 in inputs_table(second["sources"]).items():
        assert hashlib.md5((second["folder"] / name).read_bytes()).hexdigest() == md5, name


def test_second_reading_pooled_table(second):
    """One row per version and kernel row with the committed cells in g3, the interval of the held-out gain, and the count of networks without fitness."""
    part = second_part(second["text"])
    rows = {(r["version"], r["kernel_fit"]): r for r in second["rows"] if r["group"] == "pooled"}
    assert len(rows) == 6
    header = [x for x in part.splitlines() if x.startswith("| version |")]
    assert len(header) == 1 and "phi plain" in header[0] and "phi aged" in header[0] and "rank p" in header[0]
    for version in VERSIONS:
        for fit in KERNEL_FITS:
            r = rows[(version, fit)]
            found = [cells(x) for x in part.splitlines() if x.startswith(f"| {version} | {KERNEL_TEXT[fit]} |")]
            assert found == [[version, KERNEL_TEXT[fit], g3(r["phi_plain"]), g3(r["phi"]), g3(r["phi_null_max"]),
                              f"{g3(r['gain'])} [{g3(r['gain_lo'])}, {g3(r['gain_hi'])}]", g3(r["gain_null_max"]), g3(r["phi_rank_p"])]], (version, fit)
    assert "20 networks" in part and "both lie above the largest value" in part


def test_second_reading_guards(tmp_path):
    """A pooled row that contradicts the fixed claim, lacks a reading of 'secondary' or is missing stops the build (exit 1, aging_fitness.csv named, nothing written)."""
    def pooled(version, fit, **change):
        def edit(rows):
            for row in rows:
                if (row["version"], row["group"], row["kernel_fit"]) == (version, "pooled", fit):
                    row.update(change)
        return edit

    def drop(rows):
        rows[:] = [r for r in rows if (r["version"], r["group"], r["kernel_fit"]) != ("no_swarm", "pooled", "beta1")]

    cases = {"phi_not_above_null": pooled("full", "joint", phi="0.0211"), "gain_not_above_null": pooled("no_swarm", "beta1", gain="0.0000011"),
             "phi_not_above_plain": pooled("quant_collapsed", "joint", phi="0.0301", phi_null_max="0.0101", phi_plain="0.0411"),
             "reading_not_secondary": pooled("full", "beta1", reading="primary"), "pooled_row_missing": drop,
             "null_empty": pooled("full", "joint", phi_null_max="")}
    for name, edit in cases.items():
        case = build_second(Path(tmp_path) / name, "quiet", edit=edit)
        assert case["done"].returncode == 1, (name, case["done"].stdout)
        assert "aging_fitness.csv" in case["done"].stderr and not case["out"].exists(), name


def test_second_reading_provisional(tmp_path):
    """A provisional aging_fitness.csv exits 2 and writes nothing; with --allow-provisional the pack says which files are provisional."""
    case = build_second(Path(tmp_path) / "refused", "quiet", provisional=True)
    assert case["done"].returncode == 2 and "provisional" in case["done"].stderr and not case["out"].exists()
    allowed = build_second(Path(tmp_path) / "allowed", "quiet", provisional=True, args=("--allow-provisional",))
    assert allowed["done"].returncode == 0, allowed["done"].stderr
    assert "aging_fitness.csv" in allowed["text"].split("\n## ", 1)[0] or "provisional run" in second_part(allowed["text"])


def test_second_reading_base_table(second):
    """The four matched bases in one labelled table: a row per base and kernel row, a column per version, 'phi; gain [interval]' in g3; no null comparison; the negative gains named."""
    part = second_part(second["text"])
    assert part.count("Matched base models") == 1 and "no comparison with networks without fitness" in part
    header = [cells(x) for x in part.splitlines() if x.startswith("| base model |")]
    assert header == [["base model", "kernel row", *VERSIONS]]
    rows = {(r["version"], r["group"], r["kernel_fit"]): r for r in second["rows"]}
    table = [cells(x) for x in part.splitlines() if x.startswith("| ") and cells(x)[0] in BASES]
    assert [(r[0], r[1]) for r in table] == [(base, KERNEL_TEXT[fit]) for base in BASES for fit in KERNEL_FITS]
    for row in table:
        fit = [k for k, v in KERNEL_TEXT.items() if v == row[1]][0]
        for version, cell in zip(VERSIONS, row[2:]):
            r = rows[(version, "base:" + row[0], fit)]
            assert cell == f"{g3(r['phi'])}; {g3(r['gain'])} [{g3(r['gain_lo'])}, {g3(r['gain_hi'])}]", (row[0], fit, version)
    negative = [x for x in part.splitlines() if "below zero" in x]
    assert len(negative) == 1
    for base, fit, version in NEGATIVE_ROWS:
        r = rows[(version, base, fit)]
        assert f"{g3(r['gain'])}" in negative[0] and version in negative[0]
    assert negative[0].count("Mistral-7B") == len(NEGATIVE_ROWS) and not any(b in negative[0] for b in BASES if b != "Mistral-7B")


def test_second_reading_base_guards(tmp_path):
    """Base rows are checked for presence, reading and the set of negative gains, never against the null: a base row with a null value above its phi is fine."""
    def base_row(version, base, fit):
        return lambda rows: [r for r in rows if (r["version"], r["group"], r["kernel_fit"]) == (version, "base:" + base, fit)][0]

    def null_above(rows):
        base_row("full", "Llama-3.1-8B", "joint")(rows).update(phi_null_max="0.9", gain_null_max="0.9", phi_plain="0.9")

    case = build_second(Path(tmp_path) / "null", "quiet", edit=null_above)
    assert case["done"].returncode == 0, case["done"].stderr

    def missing(rows):
        rows.remove(base_row("quant_collapsed", "Gemma-2-9B", "beta1")(rows))

    def extra(rows):
        base_row("full", "Llama-3.1-8B", "joint")(rows).update(gain="-0.0123")

    def fewer(rows):
        base_row("no_swarm", "Mistral-7B", "joint")(rows).update(gain="0.0123")

    def other_reading(rows):
        base_row("full", "Qwen2.5-7B", "beta1")(rows).update(reading="primary")

    for name, edit, needles in (("missing", missing, ("base:Gemma-2-9B", "quant_collapsed", "beta1")),
                                ("extra", extra, ("base:Llama-3.1-8B", "full", "joint")),
                                ("fewer", fewer, ("base:Mistral-7B", "no_swarm", "joint")),
                                ("reading", other_reading, ("base:Qwen2.5-7B", "full", "beta1"))):
        case = build_second(Path(tmp_path) / name, "quiet", edit=edit)
        assert case["done"].returncode == 1, (name, case["done"].stdout)
        assert all(needle in case["done"].stderr for needle in ("aging_fitness.csv", *needles)) and not case["out"].exists(), (name, case["done"].stderr)


def test_second_reading_caveats(second):
    """The five caveats stand in the subsection, and it carries no label name of the rule."""
    part = second_part(second["text"])
    for phrase in ("several times the plain phi", "not explained", "12-step curve at the simulator's default step", "under review",
                   "one curve for every degree", "family and an entry month share", "carries no label and changes no label of this pack"):
        assert phrase in part, phrase
    assert "M1" not in part and "M2" not in part and "M0" not in part
