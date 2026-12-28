"""The findings document: a template with named number slots, filled from committed files only (D-08 to D-11, DELIV-06).

rq2_growth/findings.py reads results that other stages committed and computes no estimate, so these tests need no data. They run
the script on a copy of the committed tables and notes of results/rq2 in a temporary results folder.

Run from the repo root after activating the venv:  python -m pytest tests/test_findings.py
"""
import csv
import importlib
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import git_history

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "rq2_growth" / "findings.py"
TEMPLATE = ROOT / "rq2_growth" / "findings_template.md"
COMMITTED = ROOT / "results" / "rq2"
OUTPUTS = ("findings.md", "numbers_findings.csv")
STEPS_FILE = "rq2lib/steps.py"
SOURCES = "## Where every claim and number comes from"
HEADLINE = ("popularity is needed to explain the growth but is not enough; something else is at work, fitness or aging, and we "
            "cannot separate the two; no simple growth model we tried reproduces the network")
LEADS = ("**What we asked.**", "**What we did, and why.**", "**What we found.**", "**What changed our mind.**",
         "**What this does not show.**")
NUMBER_COLUMNS = ["n", "text", "slot", "file", "key", "column", "operation", "format", "script"]
CLAIM_COLUMNS = ["claim", "step", "figure or table", "script", "versions", "file"]
SLOT = re.compile(r"\{\{([a-z0-9_]+)\}\}")
NUMBER_WORDS = re.compile(
    r"\b(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundreds?|thousands?|millions?)\b", re.IGNORECASE)
INTERNAL = (r"\b(?:D|U|WR|IN|CR)-\d", r"\b(?:AGE|CASE|DELIV|ENV|EXTRA|FIT|INFRA|KERN|MODEL|OUT|SIM)-\d", r"\bPhase \d",
            r"\b0\d-\d\d\b", r"\.planning", r"\b(?:CONTEXT|SUMMARY|PLAN|ROADMAP|REQUIREMENTS|PITFALLS)\b",
            r"(?i)\b(?:causes|caused|proves|proven)\b")


def stage():
    assert SCRIPT.is_file(), "rq2_growth/findings.py is not there"
    return importlib.import_module("findings")


def slot_table():
    stage()
    return importlib.import_module("rq2lib.findings_slots")


def entry_names(slots):
    return [entry.name for entry in (*slots.SLOTS, *slots.QUOTES)]


def input_files(slots):
    """The files of results/rq2 that the script reads or looks for: those of the slots and quotes, and the tables of the claims."""
    claimed = {name.format(v=v) for claim in slots.CLAIMS for name in (claim.figure, *claim.files) for v in claim.versions}
    named = {entry.file for entry in (*slots.SLOTS, *slots.QUOTES)} - {STEPS_FILE}
    return sorted(named | {name for name in claimed if name.endswith(".csv")})


def inputs(root):
    """<root>/rq2 with a copy of every committed table and note of results/rq2 except the two files of the script itself."""
    folder = Path(root) / "rq2"
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted([*COMMITTED.glob("*.csv"), *COMMITTED.glob("*.md")]):
        if path.name not in OUTPUTS:
            shutil.copyfile(path, folder / path.name)
    return folder


def run(root, *args):
    """The script in a subprocess from a foreign working directory; HFG_DATA points at a folder that does not exist."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_RESULTS=str(root), HFG_DATA=str(Path(root) / "no_data_here"))
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8",
                          cwd=str(root), env=env)


def document(tmp_path):
    """(results folder, findings.md as text) of one run."""
    folder = inputs(tmp_path)
    done = run(tmp_path)
    assert done.returncode == 0, done.stderr
    return folder, (folder / "findings.md").read_text(encoding="utf-8")


def body(text):
    """The document without the two source tables."""
    assert text.count(SOURCES) == 1
    return text.split(SOURCES)[0]


def source_table(text, heading):
    """(header, rows) of the Markdown table under a third-level heading of the source part."""
    part = text.split(SOURCES, 1)[1].split(f"### {heading}", 1)[1].split("\n### ", 1)[0]
    cells = [[cell.strip() for cell in line.strip().strip("|").split(" |")] for line in part.splitlines() if line.startswith("|")]
    return cells[0], cells[2:]


def records(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def steps_of(text):
    """title -> section text of every step of the document."""
    sections = body(text).split("\n## ")[1:]
    return {part.split("\n", 1)[0]: part for part in sections if part.startswith("Step ")}


# ---------------------------------------------------------------- the headline
def test_headline(tmp_path):
    _, text = document(tmp_path)
    verdict = importlib.import_module("rq2lib.aging_verdict")
    assert text.startswith("# ")
    paragraphs = [part for part in text.split("\n\n")[1:] if part.strip() and not part.lstrip().startswith("#")]
    first = paragraphs[0]
    assert HEADLINE in first and verdict.SENTENCE in first
    assert re.search(r"[Nn]eeded.{0,80}\bmodels we tested\b", first), "the text does not say what 'needed' is said of"
    before_steps = text.split("\n## Step ", 1)[0]
    assert HEADLINE in before_steps and "(robustness.md)" in before_steps


# ---------------------------------------------------------------- the template
def test_template_has_no_typed_result():
    slots = slot_table()
    text = SLOT.sub(" ", TEMPLATE.read_text(encoding="utf-8"))
    for term, reason in slots.FIXED_TERMS:
        pattern = r"(?<![\w.,])" + re.escape(term) + r"(?![\w%]|[.,]\d)"
        assert reason.strip() and re.search(pattern, text), f"the fixed term {term!r} is not used or has no reason"
        text = re.sub(pattern, " ", text)
    typed = [line for line in text.splitlines() if re.search(r"\d", line)]
    assert typed == [], "a digit is typed into the template outside a slot and outside the fixed terms"
    assert NUMBER_WORDS.findall(text) == []


def test_slots_and_entries_match():
    slots = slot_table()
    used = set(SLOT.findall(TEMPLATE.read_text(encoding="utf-8")))
    names = entry_names(slots)
    assert len(names) == len(set(names)), "a slot name has two entries"
    assert used - set(names) == set(), "slots without an entry"
    assert set(names) - used == set(), "entries that no sentence uses"


def refused(tmp_path, monkeypatch, capsys, change):
    """main() after change(findings, slots, folder): exit code 1 and the two files as they were."""
    findings, slots = stage(), slot_table()
    folder = inputs(tmp_path)
    for name in OUTPUTS:
        (folder / name).write_text("old\n", encoding="utf-8")
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    change(findings, slots, folder)
    assert findings.main([]) == 1
    assert [(folder / name).read_text(encoding="utf-8") for name in OUTPUTS] == ["old\n", "old\n"]
    return capsys.readouterr().err


def test_an_unknown_slot_stops_the_script(tmp_path, monkeypatch, capsys):
    def change(findings, slots, folder):
        other = tmp_path / "template.md"
        other.write_text(TEMPLATE.read_text(encoding="utf-8") + "\n{{no_such_slot}}\n", encoding="utf-8")
        monkeypatch.setattr(findings, "TEMPLATE", other)
    assert "no_such_slot" in refused(tmp_path, monkeypatch, capsys, change)


def test_a_malformed_slot_stops_the_script(tmp_path, monkeypatch, capsys):
    def change(findings, slots, folder):
        other = tmp_path / "template.md"
        other.write_text(TEMPLATE.read_text(encoding="utf-8") + "\n{{Not A Slot}}\n", encoding="utf-8")
        monkeypatch.setattr(findings, "TEMPLATE", other)
    assert "{{" in refused(tmp_path, monkeypatch, capsys, change)


def test_an_unused_entry_stops_the_script(tmp_path, monkeypatch, capsys):
    def change(findings, slots, folder):
        monkeypatch.setattr(slots, "SLOTS", (*slots.SLOTS, slots.SLOTS[0]._replace(name="nobody_reads_this")))
    assert "nobody_reads_this" in refused(tmp_path, monkeypatch, capsys, change)


def test_an_empty_cell_stops_the_script(tmp_path, monkeypatch, capsys):
    def change(findings, slots, folder):
        path = folder / "params_no_swarm.csv"
        rows = records(path)
        for row in rows:
            if row["is_primary"] == "True":
                row["beta"] = ""
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    assert "empty cell" in refused(tmp_path, monkeypatch, capsys, change)


def test_a_missing_input_stops_the_script(tmp_path, monkeypatch, capsys):
    def change(findings, slots, folder):
        (folder / "params_full.csv").unlink()
    assert "params_full.csv" in refused(tmp_path, monkeypatch, capsys, change)


def test_a_bad_argument_is_exit_code_two(tmp_path):
    stage()
    inputs(tmp_path)
    assert run(tmp_path, "--no-such-option").returncode == 2


# ---------------------------------------------------------------- the sources
FORMATS = {"g3": lambda raw: format(float(raw), ".3g"), "percent": lambda raw: f"{float(raw):.1%}",
           "count": lambda raw: f"{int(raw):,}", "text": str, "hours": lambda raw: f"{float(raw) / 60:.0f}"}


def read_again(folder, row):
    """The text of one row of the number table, read again with the csv module."""
    if row["operation"] == "quote":
        assert row["text"] in (folder / row["file"]).read_text(encoding="utf-8")
        return row["text"]
    if row["operation"] == "steps":
        steps = importlib.import_module("rq2lib.steps")
        kept = {"total_minutes": True, "total_minutes_without_kept": False}[row["column"]]
        return FORMATS[row["format"]](steps.total_minutes(steps.STEPS, include_kept=kept))
    where = dict(item.partition("=")[::2] for item in row["key"].split("; "))
    cells = [r[row["column"]] for r in records(folder / row["file"]) if all(r[c] == v for c, v in where.items())]
    assert cells, row
    if row["operation"] == "value":
        assert len(cells) == 1, row
        return FORMATS[row["format"]](cells[0])
    numbers = [float({"True": "1", "False": "0"}.get(cell, cell)) for cell in cells]
    made = {"count": len, "sum": sum, "min": min, "max": max, "mean": lambda v: sum(v) / len(v)}[row["operation"]](numbers)
    if row["format"] == "count":
        assert made == int(made), row
        made = int(made)
    return FORMATS[row["format"]](made)


def test_sources_resolve(tmp_path):
    folder, text = document(tmp_path)
    slots, steps = slot_table(), importlib.import_module("rq2lib.steps")
    header, rows = source_table(text, "Numbers")
    assert header == NUMBER_COLUMNS
    rows = [dict(zip(header, cells)) for cells in rows]
    template = TEMPLATE.read_text(encoding="utf-8")
    assert [row["slot"] for row in rows] == list(dict.fromkeys(SLOT.findall(template)))   # order of first appearance
    assert [row["n"] for row in rows] == [str(n) for n in range(1, len(rows) + 1)]
    named = {entry.name: entry for entry in slots.SLOTS}
    for row in rows:
        assert read_again(folder, row) == row["text"], row
        assert row["text"] in body(text), row
        if row["slot"] in named:
            assert row["file"] == named[row["slot"]].file, row
        assert row["script"] == (STEPS_FILE if row["file"] == STEPS_FILE else steps.owner_of(row["file"])), row


def test_the_numbers_file(tmp_path):
    folder, text = document(tmp_path)
    lines = records(folder / "numbers_findings.csv")
    assert list(lines[0]) == ["stage", "version", "family", "series", "name", "value"]
    assert {line["stage"] for line in lines} == {"findings"}
    assert sorted(line["name"] for line in lines) == sorted(entry_names(slot_table()))
    keys = [tuple(line.values())[:5] for line in lines]
    assert keys == sorted(keys)
    assert b"\r" not in (folder / "findings.md").read_bytes() and b"\r" not in (folder / "numbers_findings.csv").read_bytes()


def test_every_claim_names_its_evidence(tmp_path):
    folder, text = document(tmp_path)
    slots, steps = slot_table(), importlib.import_module("rq2lib.steps")
    header, rows = source_table(text, "Claims")
    assert header == CLAIM_COLUMNS
    assert len(rows) == len(slots.CLAIMS) == len({claim.id for claim in slots.CLAIMS})
    titles = list(steps_of(text))
    for claim, cells in zip(slots.CLAIMS, rows):
        row = dict(zip(header, cells))
        assert not re.search(r"\d", claim.sentence), claim.id
        assert row["claim"] == claim.sentence
        assert claim.step == "The answer in short" or any(title.startswith(claim.step) for title in titles), claim.id
        for name in (row["figure or table"], *row["file"].split(", ")):
            assert (folder / name).is_file() or (COMMITTED / name).is_file(), (claim.id, name)
            assert steps.owner_of(name) in row["script"], (claim.id, name)


def test_quotes_and_run_times_are_read(tmp_path, monkeypatch):
    """A quote slot prints a phrase of a committed note and a steps slot the recorded run times; a phrase that is gone stops it."""
    findings, slots = stage(), slot_table()
    folder = tmp_path
    (folder / "a.md").write_text("labelled 46 of 50 asserted test seeds as planted\n", encoding="utf-8")
    template = "{{said}} and {{all_hours}} h, {{new_hours}} h without the kept networks.\n"
    quotes = (slots.Quote("said", "a.md", "46 of 50 asserted test seeds"),)
    entries = (slots.Slot("all_hours", STEPS_FILE, {}, "total_minutes", "hours", "steps", "", ""),
               slots.Slot("new_hours", STEPS_FILE, {}, "total_minutes_without_kept", "hours", "steps", "", ""))
    text, rows = findings.fill(folder, template, entries, quotes)
    steps = importlib.import_module("rq2lib.steps")
    hours = [f"{steps.total_minutes(steps.STEPS, include_kept=kept) / 60:.0f}" for kept in (True, False)]
    assert text == f"46 of 50 asserted test seeds and {hours[0]} h, {hours[1]} h without the kept networks.\n"
    assert [row["op"] for row in rows] == ["quote", "steps", "steps"]
    (folder / "a.md").write_text("another sentence\n", encoding="utf-8")
    with pytest.raises(findings.FindingsError, match="said"):
        findings.fill(folder, template, entries, quotes)


def test_quotes_stand_in_their_notes():
    slots = slot_table()
    assert len(slots.QUOTES) <= 5
    for quote in slots.QUOTES:
        assert quote.phrase in (COMMITTED / quote.file).read_text(encoding="utf-8"), quote.name


# ---------------------------------------------------------------- the text
def test_step_layout(tmp_path):
    _, text = document(tmp_path)
    steps = steps_of(text)
    assert steps, "no step in the document"
    for title, part in steps.items():
        assert [part.count(lead) for lead in LEADS] == [1] * len(LEADS), title
        at = [part.index(lead) for lead in LEADS]
        assert at == sorted(at), title
    kernel = next(part for title, part in steps.items() if title.startswith("Step two:"))
    assert kernel.count("**The low exponent of the pilot.**") == 1
    assert kernel.index(LEADS[3]) < kernel.index("**The low exponent of the pilot.**") < kernel.index(LEADS[4])


def test_text_stands_alone(tmp_path):
    _, text = document(tmp_path)
    for pattern in INTERNAL:
        assert re.findall(pattern, text) == [], pattern
    assert "{{" not in text and "}}" not in text


# ---------------------------------------------------------------- the committed files
def test_rerun_is_identical(tmp_path):
    """A run on the inputs as committed gives the two committed files byte for byte, and a second run the same again."""
    slots = slot_table()
    at_head = lambda name: git_history.blob_at("HEAD", f"results/rq2/{name}")
    folder = tmp_path / "rq2"
    folder.mkdir()
    for name in input_files(slots):
        (folder / name).write_bytes(at_head(name))
    for _ in range(2):
        done = run(tmp_path)
        assert done.returncode == 0, done.stderr
        for name in OUTPUTS:
            assert (folder / name).read_bytes() == at_head(name), name


# ---------------------------------------------------------------- the whole document
TITLES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
CHANGES = (("The low exponent of the pilot.", "two"), ("Model sizes read wrongly.", "one"),
           ("The fitness rule was changed twice.", "four"), ("The aging check failed first.", "five"),
           ("Aging read as fitness.", "six"), ("Two errors after the first score.", "eight"))
LIMITS = ("No full rerun.", "One computer.", "Bands without parameter uncertainty.",
          "No forecast for the two models with fitness.", "The forecast of the joint fit is weak evidence.",
          "The offset of M3 is too low.", "Fitness and aging cannot be separated.",
          "The aging curve stops below the largest hubs.", "The aging claim depends on the fit.",
          "The tail exponent says little.", "Observational data.", "One snapshot.", "The rule test has its own limits.",
          "Some real numbers were seen early.", "Base models are wide.")
LIMITS_TITLE, RUN_TITLE = "What the whole project cannot say", "How it was run and checked"


def step(text, number):
    """The section of one step, found by its number word."""
    return next(part for title, part in steps_of(text).items() if title.startswith(f"Step {number}:"))


def section(text, title):
    return next(part for part in body(text).split("\n## ")[1:] if part.split("\n", 1)[0] == title)


def visible(text):
    """The words a reader sees: no image lines, no link targets, no marks of Markdown."""
    text = re.sub(r"(?m)^!\[[^\]]*\]\([^)]*\)$", "", text)
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).replace("**", "").replace("`", "")


def words(text):
    return sum(bool(re.search(r"[A-Za-z0-9]", token)) for token in visible(text).split())


def sentences(text):
    """The sentences of the prose: tables and headings are left out, and every list item or paragraph ends one."""
    lines = [line for line in visible(text).splitlines() if line.strip() and not line.startswith(("|", "#"))]
    return [part for line in lines for part in re.split(r"(?<=[.?!])[\"')]*\s+", line) if words(part)]


def length_is_right(count):
    return 6000 <= count <= 7500


def test_all_steps(tmp_path):
    _, text = document(tmp_path)
    titles = list(steps_of(text))
    assert [title.split(":")[0] for title in titles] == [f"Step {number}" for number in TITLES]
    claims = slot_table().CLAIMS
    for number, title in zip(TITLES, titles):
        part = steps_of(text)[title]
        assert [part.count(lead) for lead in LEADS] == [1] * len(LEADS), title
        at = [part.index(lead) for lead in LEADS]
        assert at == sorted(at), title
        assert any(claim.step == f"Step {number}" for claim in claims), title
    for claim in claims:
        for name in (claim.figure, *claim.files):
            for version in claim.versions:
                assert git_history.blob_at("HEAD", f"results/rq2/{name.format(v=version)}"), (claim.id, name)


def test_changes_of_mind(tmp_path):
    _, text = document(tmp_path)
    for lead, number in CHANGES:
        assert body(text).count(f"**{lead}**") == 1, lead
        part = step(text, number)
        assert part.index(LEADS[3]) < part.index(f"**{lead}**") < part.index(LEADS[4]), lead


def test_limitations(tmp_path):
    _, text = document(tmp_path)
    part = section(text, LIMITS_TITLE)
    paragraphs = [paragraph for paragraph in part.split("\n\n") if paragraph.startswith("**")]
    leads = [paragraph.split("**")[1] for paragraph in paragraphs]
    assert [leads.count(lead) for lead in LIMITS] == [1] * len(LIMITS)
    for lead, paragraph in zip(leads, paragraphs):
        assert len(sentences(paragraph.split("**", 2)[2])) >= 2, f"{lead} says what it is and not what it means"


def test_sentences_say_what_their_source_says():
    """What a number test cannot see: the denominator of a share, what a test compared, and how far a "none" reaches."""
    template = TEMPLATE.read_text(encoding="utf-8")
    part = lambda number: next(text for text in template.split("\n## ") if text.startswith(f"Step {number}:"))
    shares = [sentence for sentence in sentences(template) if "{{hit_share_aging_" in sentence]
    assert len(shares) == 2 and all("of the links of parents with an upload date" in sentence for sentence in shares)
    assert "{{hit_share_aging_full}}" in part("five")    # every version with its own number
    assert "no difference in beta between the four" in part("two")    # the offsets a do differ there
    assert "offsets a differ" in part("two")
    assert "ties in the real monthly top 20" in part("eight")    # the third change after the first score
    assert "moved one reading in this table and two of single families" in part("ten")
    reach = [sentence for sentence in sentences(template) if "range holds the real value" in sentence]
    assert len(reach) == 1 and "last 12 months" in reach[0]    # two ranges hold the value of 2024


def test_fit_label(tmp_path):
    from_module = importlib.import_module("rq2lib.tail_fit").AGREEMENT
    _, text = document(tmp_path)
    assert from_module in step(text, "ten")
    assert ("not agreed" in section(text, LIMITS_TITLE)) == ("not agreed" in from_module)


def test_length_and_sentences(tmp_path):
    _, text = document(tmp_path)
    assert length_is_right(6000) and length_is_right(7500) and not length_is_right(5999) and not length_is_right(7501)
    count = words(body(text))
    assert length_is_right(count), f"{count} words without the two source tables"
    found = sentences(body(text))
    assert sum(words(sentence) for sentence in found) / len(found) <= 22


def test_run_story(tmp_path):
    _, text = document(tmp_path)
    part = section(text, RUN_TITLE)
    for phrase in ("never run in one go", "one Windows computer", "macOS and Linux machines", "test data"):
        assert phrase in part, phrase
    assert "rq2-results-v1" not in text    # no tag is made: the pull request names the frozen commit
    steps = importlib.import_module("rq2lib.steps")
    hours = [f"{steps.total_minutes(steps.STEPS, include_kept=kept) / 60:.0f}" for kept in (True, False)]
    assert f"about {hours[0]} hours, or about {hours[1]} hours" in part
