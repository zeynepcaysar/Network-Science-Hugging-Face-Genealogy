"""Tests of the aging note, `aging.py --note` and rq2lib/aging_note.py (AGE-01; plan 07-13, D-04, D-06, D-13, D-15).

The note is rendered from committed tables only. These tests run it on hand-made input files (tests/aging_note_fixture.py: the
columns the note reads and a few round numbers), so what the note must contain is stated here without the real results. They
check that note mode computes nothing (a subprocess with no data folder writes aging.md and nothing else, and names the first missing
or provisional input), the order of the first paragraph, the claim on four and on five controls, the family rows or their absence,
the cut list, and that every number of the note is one that a quoted file holds.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_note.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import aging_note_fixture as fx

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging.py"
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
ALLOWED = re.compile(r"\b(?:Phase \d+|beta = 1|95% interval|13 Dec 2026|19 Dec 2026|1/\d+)")  # names, a level, dates and the step fraction written with digits
RECOVERY_HEADING = "Recovery of planted curves, judged against the estimator's value without noise"  # the section on the synthetic networks


def render(folder):
    from rq2lib import aging_note, heldout
    return aging_note.render(folder, heldout.HELD_OUT_DECLARATION)


@pytest.fixture
def results(tmp_path):
    return fx.make_results(tmp_path / "rq2")


def text_of(folder):
    text, _ = render(folder)
    return text


def first_paragraph(text):
    return text.split("## What was found\n\n", 1)[1].split("\n\n", 1)[0]


def run_note(results_root, *args, data="no-such-data-folder"):
    """aging.py --note in a subprocess from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at a folder that does not exist."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(Path(results_root) / data), HFG_RESULTS=str(results_root))
    return subprocess.run([sys.executable, str(STAGE), "--note", *args], capture_output=True, text=True, encoding="utf-8",
                          cwd=str(results_root), env=env)


def listing(folder):
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in Path(folder).rglob("*") if p.is_file())


# ---------------------------------------------------------------- note mode
def test_note_mode_computes_nothing(tmp_path):
    """--note on hand-made files writes aging.md and nothing else, with no data folder; it exits 1 naming the first missing or provisional input."""
    root = tmp_path / "root"
    fx.make_results(root / "rq2")
    before = listing(root)
    done = run_note(root)
    assert done.returncode == 0, done.stderr
    after = listing(root)
    assert [name for name, _ in after if name not in dict(before)] == [str(Path("rq2") / "aging.md")]
    assert [item for item in before if item in after] == before  # no input file was rewritten
    in_process = text_of(root / "rq2")
    assert (root / "rq2" / "aging.md").read_bytes() == in_process.encode("utf-8")
    assert b"\r" not in (root / "rq2" / "aging.md").read_bytes()
    assert run_note(root, "--reps", "3").returncode == 2  # it takes no other argument

    (root / "rq2" / "aging_rule.csv").unlink()
    (root / "rq2" / "aging_groups.csv").unlink()
    missing = run_note(root)
    assert missing.returncode == 1 and "aging_rule.csv" in missing.stderr and "aging_groups.csv" not in missing.stderr  # the first one only

    provisional = tmp_path / "prov"
    fx.make_results(provisional / "rq2", provisional_rule=True)
    stopped = run_note(provisional)
    assert stopped.returncode == 1 and "numbers_aging_rule.csv" in stopped.stderr and "provisional" in stopped.stderr
    assert not (provisional / "rq2" / "aging.md").exists()


def test_note_is_the_same_bytes_every_time(results):
    assert text_of(results) == text_of(results)


# ---------------------------------------------------------------- the sections
def test_note_sections(results):
    """The note holds the held-out declaration word for word, the coverage per version, the D-06 text, the averaging sentence, the claim, tau with its estimator and the bases."""
    from rq2lib import aging_verdict, heldout
    text = text_of(results)
    assert heldout.HELD_OUT_DECLARATION in text
    assert aging_verdict.SENTENCE in text and "4 of 6 networks" in text and "2 were undetermined" in text
    for version in fx.VERSIONS:
        assert f"{version} 95.0% of 123,456 hits" in text
    assert "average over degrees" in text
    assert "full from 60 days on" in text and "no_swarm in no age bin" in text
    assert "ageparam-1" in text and "| full | 250 |" in text
    for base in fx.BASES:
        assert base in text
    for heading in ("What was found", "How it was decided", "What it means for the fitness finding", RECOVERY_HEADING,
                    "Check rows and smooth shapes", "Matched base models", "Families", "Coverage", "Cut list", "Held-out data", "What Phase 8 reads"):
        assert f"## {heading}\n" in text, heading
    order = [text.index(f"## {h}\n") for h in ("What was found", "How it was decided", "What it means for the fitness finding", RECOVERY_HEADING,
                                                "Check rows and smooth shapes", "Matched base models", "Families", "Coverage", "Cut list",
                                                "Held-out data", "What Phase 8 reads")]
    assert order == sorted(order)
    assert "because" not in text.lower()  # the note says what the data are consistent with, never why models gain children


def test_note_coverage_names_the_degree_cut(results):
    """Dated parents first, then the degree cut with the share of edges the curve is fitted on, and what the curve cannot say about the largest hubs."""
    text = text_of(results)
    part = section(text, "Coverage")
    assert "the part the headline curve is fitted on" not in text  # the dated parents' hits are not what the curve is fitted on
    for version in fx.VERSIONS:
        assert f"{version} 95.0% of 123,456 hits" in part  # step one: the dated parents
        cut = "3,000" if version == "quant_collapsed" else "2,000"
        assert f"{version} 86,420 hits, 70.0% of the edges of the dated parents, cut at {cut} children" in part  # step two: the degree cut
    assert part.index("dated parents") < part.index("86,420 hits")
    assert "more children than the cut" in part and "largest hubs" in part
    assert "launch activity" in part and "average over degrees" in part


def test_note_names_both_fitness_readings_and_their_limits(results):
    """The agreed sentence comes first, then the second reading as a different, unlabelled test, then the limits of both."""
    text = text_of(results)
    part = text.split("## What it means for the fitness finding\n", 1)[1].split("\n## ", 1)[0]
    assert part.index("The finding, agreed") < part.index("A second reading") < part.index("These are two different tests")
    assert "6 of the 6 rows" in part and "20 networks" in part  # the second reading: every row above all 20 networks without fitness
    assert "not close to the real network on phi" in part
    assert "- full: no fitness 0.5, with fitness 0.2, real network 0.04." in part
    assert "neither test can show whether aging that differs by degree" in part
    assert "3 of the hits are the joint candidate" in part and "not independent support" in part
    assert "9 hit and 18 miss" in part


def fitness_part(text):
    return section(text, "What it means for the fitness finding")


LIMIT_HEAD = ("The first test has a limit. The networks it reads are not close to the real network on phi, the signal the rule reads "
              "(mean phi of the simulated networks beside phi of the real network):")
LIMIT_TAIL = "So the test shows that aging of this kind can be read as fitness by the rule, not that the phi of the real network comes from aging."


def test_note_limit_sentences_follow_the_verdict(tmp_path):
    """The limit of the first test is stated as a limit only when the rule was triggered and the networks are far from the real phi; the
    committed facts (triggered, real phi far below the simulated means) keep the committed two sentences word for word."""
    committed = fitness_part(text_of(fx.make_results(tmp_path / "committed")))
    assert LIMIT_HEAD in committed and LIMIT_TAIL in committed
    assert committed.index(LIMIT_HEAD) < committed.index("- full: no fitness 0.5") < committed.index(LIMIT_TAIL)

    quiet = fitness_part(text_of(fx.make_results(tmp_path / "quiet", triggered=False)))
    assert "The rule read fitness in none of the 6 simulated networks" in quiet  # the verdict module's own sentence
    assert "The rule did not read fitness in the simulated networks." in quiet
    assert "can be read as fitness by the rule" not in quiet and "So the test shows" not in quiet
    assert "- full: no fitness 0.5, with fitness 0.2, real network 0.04." in quiet  # the numbers are still listed

    near = fitness_part(text_of(fx.make_results(tmp_path / "near", phi_real=0.15)))
    assert "not close to the real network" not in near and "The first test has a limit" not in near
    assert "(mean phi of the simulated networks beside phi of the real network):" in near
    assert "- full: no fitness 0.5, with fitness 0.2, real network 0.15." in near
    assert "The test shows that aging of this kind can be read as fitness by the rule" in near  # triggered, so this part stays


PASSED_SENTENCE = ("The test on synthetic data passed in all 36 setting-and-seed groups, on networks grown at 1/8 of the simulator's default step and "
                   "judged against the value the estimator returns on the planted curve without noise, not against the planted bin average. It does "
                   "not show that the real curve is right or that the planted bin averages came back.")
RECOVERY_COMMITTED = ("The decay time, the power and the joint beta each came back on every check; the step curve did not, mostly in the "
                      "youngest bins. The details are in aging_recovery.md.")


def edit_recovery(folder, mask):
    """Rewrite the passed column of aging_recovery.csv: mask(row) is the new text for a row, or None to keep it."""
    path = Path(folder) / "aging_recovery.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for i, row in frame.iterrows():
        new = mask(row)
        if new is not None:
            frame.loc[i, "passed"] = new
    frame.to_csv(path, index=False, lineterminator="\n")


def test_recovery_sentence_follows_the_counts():
    """The step-curve half of the sentence comes from the counts of failed bins; the committed counts (27 of 27 shape checks, 44 of 297
    bins failed, 28 of them young) keep the committed sentence word for word."""
    from rq2lib import aging_note
    rec = {"n_checks": 36, "n_passed": 17, "n_shape": 27, "n_shape_ok": 27, "n_bins": 297, "n_bins_failed": 44, "n_young_failed": 28,
           "n_rows_failed": 44, "stage_passes": False}
    assert aging_note.recovery_sentence(rec) == RECOVERY_COMMITTED
    came_back = aging_note.recovery_sentence({**rec, "n_bins_failed": 0, "n_young_failed": 0})
    assert "the step curve did not" not in came_back and "the step curve passed with no more misses than chance allows" in came_back
    spread = aging_note.recovery_sentence({**rec, "n_young_failed": 10})
    assert "the step curve did not, mostly in the youngest bins" not in spread and "and not mostly in the youngest bins" in spread
    shapes = aging_note.recovery_sentence({**rec, "n_shape_ok": 26})
    assert shapes.startswith("Not every shape parameter came back; the step curve did not, mostly in the youngest bins.")
    both = aging_note.recovery_sentence({**rec, "n_shape_ok": 26, "n_bins_failed": 0, "n_young_failed": 0})
    assert both.startswith("Not every shape parameter came back; the step curve passed with no more misses than chance allows.")
    assert "came back on every check" not in aging_note.recovery_sentence({**rec, "n_shape": 0, "n_shape_ok": 0})


def test_note_recovery_paragraph_is_chosen_by_the_step_bins(tmp_path):
    """The note prints the committed sentence for the failure it describes (youngest bins), and says otherwise when the step curve recovered,
    when the failed bins are not the youngest, or when a shape parameter failed."""
    failed = text_of(fx.make_results(tmp_path / "failed"))
    assert RECOVERY_COMMITTED in section(failed, RECOVERY_HEADING)
    passed = section(text_of(fx.make_results(tmp_path / "passed", recovery_failed=False)), RECOVERY_HEADING)
    assert "the step curve passed with no more misses than chance allows" in passed and "mostly in the youngest bins" not in passed
    old = fx.make_results(tmp_path / "old")
    edit_recovery(old, lambda r: "False" if r["quantity"] == "bin" and int(float(r["bin"])) in (6, 7, 9) else None)
    spread = section(text_of(old), RECOVERY_HEADING)
    assert "the step curve did not, and not mostly in the youngest bins" in spread
    shape = fx.make_results(tmp_path / "shape")
    edit_recovery(shape, lambda r: "False" if r["quantity"] == "tau" else None)
    assert "Not every shape parameter came back; the step curve did not, mostly in the youngest bins." in section(text_of(shape), RECOVERY_HEADING)


def test_note_failures_first(tmp_path):
    """A failed recovery and a version whose M3 has no fitness to plant are in the first paragraph, and absent when there is none."""
    import aging_beta
    bad = fx.make_results(tmp_path / "bad", recovery_failed=True, m3_flagged=("no_swarm",))
    para = first_paragraph(text_of(bad))
    assert para.startswith("The test on synthetic data failed: 17 of 36 setting-and-seed groups passed.")
    assert aging_beta.M3_WITHOUT_FITNESS.format(versions="no_swarm") in para
    assert para.index("failed") < para.index("is popularity with aging") < para.index("Keeping all parents")
    good = fx.make_results(tmp_path / "good", recovery_failed=False)
    para = first_paragraph(text_of(good))
    assert "failed" not in para and "is popularity with aging" not in para
    assert para.startswith(PASSED_SENTENCE)
    assert para.index("not against the planted bin average") < para.index("does not show") and "1/8 of the simulator's default step" in para


def test_note_first_paragraph(tmp_path):
    """The population check names the changed bins of a version that has some and says none otherwise; it and FOUR_CONTROLS come before the claimed span."""
    from rq2lib import aging_note
    some = fx.make_results(tmp_path / "some", changed={("full", "joint"): [7, 8]})
    para = first_paragraph(text_of(some))
    assert "changes the verdict in these age bins: full (joint fit): 90-180d and 180-270d." in para
    none = fx.make_results(tmp_path / "none")
    para_none = first_paragraph(text_of(none))
    assert "changes the verdict in no age bin on any version" in para_none
    for p in (para, para_none):
        assert aging_note.FOUR_CONTROLS in p
        assert p.index("changes the verdict") < p.index(aging_note.FOUR_CONTROLS) < p.index("full from 60 days on")


def section(text, heading):
    return text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_note_claim_by_point_value(tmp_path):
    """A claimed bin whose upper limit is not below every control is named, with its margin and the recovery error of that bin, in How it was decided; the first section keeps one sentence."""
    plain = text_of(fx.make_results(tmp_path / "plain"))
    assert "In every claimed bin the real upper limit is also below every control." in section(plain, "How it was decided")
    assert "In every claimed bin the real upper limit is also below every control" in section(plain, "What was found")
    gap = text_of(fx.make_results(tmp_path / "gap", interval_gap=True))
    found, decided = section(gap, "What was found"), section(gap, "How it was decided")
    assert "- quant_collapsed, joint fit, 180-270d: point 0.36, upper limit 0.52, lowest control 2.5 percentile 0.5 (gamma)" in decided
    assert "which does not remove the margin" in decided
    assert "These bins are claimed by the rule as it stands; the rule was not changed after seeing them." in decided
    assert "The rule compares the real point value with the controls, not its interval." in decided
    assert gap.count("- quant_collapsed, joint fit") == 1  # no other bin is in the list
    for moved in ("The rule compares the real point value", "These bins are claimed by the rule as it stands", "- quant_collapsed, joint fit"):
        assert moved not in found, moved
    sentence = next(p for p in found.split("\n\n") if p.startswith("In 1 claimed bin"))
    assert "quant_collapsed (joint fit): 180-270d" in sentence and "How it was decided" in sentence
    assert sentence.count(". ") == 0 and sentence.endswith(".")  # one sentence


def test_note_how_it_was_decided(results):
    """The claim rule, the controls and the closest control (gamma, in every claimed bin of the hand data) are in the second section."""
    text = text_of(results)
    part = text.split("## How it was decided\n", 1)[1].split("\n## ", 1)[0]
    assert "below the 2.5 percentile of every control" in part and "20 seeds each" in part
    assert "gamma (fitness without attachment) in 18" in part and "of 18 claimed bins" in part
    assert "M2 at the measured strength falls to 0.8 to 1 in the oldest bin" in part


def edit_curve(folder, version, row, fit, bin_number, column, value):
    """Set one cell of aging_curve.csv (text, '' for a missing number)."""
    path = Path(folder) / "aging_curve.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    pick = (frame["version"] == version) & (frame["row"] == row) & (frame["fit"] == fit) & (frame["bin"] == str(bin_number))
    assert pick.sum() == 1
    frame.loc[pick, column] = value
    frame.to_csv(path, index=False, lineterminator="\n")


def test_note_near_one_sentence_is_checked_against_the_range(tmp_path):
    """The committed facts (M0 and M1 seeds between 0.92 and 1.05) keep the sentence that says they stay near one; a missing value or a
    seed far from one is stated as such, and the range is taken over the finite values whatever their order."""
    sentence = ("M0 and M1 stay near one in every bin older than the reference: their seeds range from 0.92 to 1.05 in all these bins on all "
                "versions. M2 at the measured strength falls to 0.8 to 1 in the oldest bin. The closest control is the one the real curve has "
                "to lie below.")
    assert sentence in section(text_of(fx.make_results(tmp_path / "plain")), "How it was decided")

    missing = fx.make_results(tmp_path / "missing")
    edit_curve(missing, "full", "headline", "joint", 6, "M0_lo", "")        # the first value read: a plain min() would give nan
    edit_curve(missing, "full", "headline", "joint", 11, "M2_measured_lo", "")
    part = section(text_of(missing), "How it was decided")
    assert ("M0 and M1 are not shown to stay near one in every bin older than the reference: their seeds range from 0.92 to 1.05 in these "
            "bins on all versions; 1 of the values is missing.") in part
    assert "M2 at the measured strength falls to 0.8 to 1 in the oldest bin (1 of the values is missing)." in part
    assert not re.search(r"\bnan\b", part.lower()) and "M0 and M1 stay near one" not in part

    far = fx.make_results(tmp_path / "far")
    edit_curve(far, "no_swarm", "headline", "joint", 7, "M1_hi", "1.6")
    part = section(text_of(far), "How it was decided")
    assert "not shown to stay near one in every bin older than the reference: their seeds range from 0.92 to 1.6 in these bins" in part
    assert "is missing" not in part and "are missing" not in part


def test_note_beta_one_claim_is_smaller(results):
    """The claim with beta free is stated before the smaller claim with beta fixed at 1, and the closest control of the open bins is named."""
    text = text_of(results)
    para = text.split("\n\n")
    first = next(p for p in para if p.startswith("The claim depends on beta being free."))
    assert "full from 60 to 90 days; no_swarm in no age bin; quant_collapsed from 60 to 90 days" in first
    assert "gamma (fitness without attachment)" in first
    assert text.index("With beta free") < text.index(first)


# ---------------------------------------------------------------- five controls
def test_note_five_controls(tmp_path):
    """Without aging_checks.csv the note holds FOUR_CONTROLS; with it FIVE_CONTROLS, the span of the five-control claim, each removed bin by name, and no removed bin as a claim."""
    from rq2lib import aging_note
    four = fx.make_results(tmp_path / "four", interval_gap=True)
    text4 = text_of(four)
    assert aging_note.FOUR_CONTROLS in text4 and aging_note.FIVE_CONTROLS not in text4
    assert "quant_collapsed from 60 days on" in text4
    five = fx.make_results(tmp_path / "five", interval_gap=True,
                           checks={"span": "from 90 days on", "removed": {("quant_collapsed", "joint"): [6, 8]}})
    text5 = text_of(five)
    assert aging_note.FIVE_CONTROLS in text5 and aging_note.FOUR_CONTROLS not in text5
    para = first_paragraph(text5)
    assert "quant_collapsed (joint fit): 60-90d and 180-270d" in para and "full (joint fit): none" in para
    assert "full from 90 days on" in para and "from 60 days on" not in para
    assert "- quant_collapsed, joint fit, 180-270d" not in text5  # the removed bin is nowhere stated as a claim
    assert text5.index(aging_note.FIVE_CONTROLS) < text5.index("full from 90 days on")
    none_removed = text_of(fx.make_results(tmp_path / "none", checks={"span": "from 60 days on"}))
    assert "full (joint fit): none" in none_removed and "quant_collapsed (joint fit): none" in none_removed


def test_note_refuses_unusable_checks(tmp_path):
    """A provisional aging_checks.csv, or one without sigma1 rows, is refused like any other input."""
    from rq2lib import aging_note
    provisional = fx.make_results(tmp_path / "prov", checks={"provisional": True})
    with pytest.raises(aging_note.NoteInputError, match="aging_checks.csv is marked provisional"):
        aging_note.render(provisional, "x")
    no_sigma = fx.make_results(tmp_path / "nosigma", checks={"sigma1": False})
    with pytest.raises(aging_note.NoteInputError, match="no sigma1 rows"):
        aging_note.render(no_sigma, "x")


# ---------------------------------------------------------------- families and bases
def test_note_families(tmp_path):
    """With family rows the note prints them with their grid; without, it prints FAMILIES_OPEN; both times it says that no group row carries a claim."""
    from rq2lib import aging_note
    with_rows = text_of(fx.make_results(tmp_path / "with"))
    part = with_rows.split("## Families\n", 1)[1].split("\n## ", 1)[0]
    assert "| full | Llama | 5 bins | 1.5 [1, 2] | 777 |" in part and "| quant_collapsed | Gemma | 5 bins (wide) |" in part
    assert aging_note.FAMILIES_OPEN not in with_rows and "at least 100 hits and 30 parents" in part
    without = text_of(fx.make_results(tmp_path / "without", families=False))
    part = without.split("## Families\n", 1)[1].split("\n## ", 1)[0]
    assert aging_note.FAMILIES_OPEN in part and "| Llama |" not in without
    for text in (with_rows, without):
        assert aging_note.NO_GROUP_CLAIM in text
        assert "No group row carries a claim that models age" in text.split("## Families\n", 1)[1]


def test_note_bases_and_left_out(results):
    """The matched bases are in a table, the left-out base model is named and the Gemma row is said to rest on the other model of its pair."""
    text = text_of(results)
    part = text.split("## Matched base models\n", 1)[1].split("\n## ", 1)[0]
    assert "| full | base:Gemma-2-9B | 5 bins (wide) |" in part
    assert "Base models left out: google/gemma-2-9b (Gemma-2-9B), on full, no_swarm and quant_collapsed." in part
    assert "rests on the other model of its pair" in part


# ---------------------------------------------------------------- the cut list and the numbers
def test_note_cut_list(tmp_path):
    """The note names the cut-list items and their files, and is the same bytes whether or not those files exist."""
    from rq2lib import aging_note
    results = fx.make_results(tmp_path / "rq2")
    text = text_of(results)
    part = text.split("## Cut list\n", 1)[1].split("\n## ", 1)[0]
    assert aging_note.CUT_LIST in part
    for name in ("aging_checks.md", "unsloth_mirrors.md", "release_small.md", "hub_families.md", "aging_spread_families.md"):
        assert name in part, name
    for name in ("aging_checks.md", "unsloth_mirrors.md", "release_small.md", "hub_families.md", "aging_spread_families.md"):
        (results / name).write_text("a note of another block\n", encoding="utf-8")
    assert text_of(results) == text


def read_table(folder, name):
    return pd.read_csv(Path(folder) / name, dtype=str, keep_default_na=False)


def named_number(folder, file, **where):
    """The one value (text) of a numbers file row, read with pandas: where = version, family, series, name."""
    frame = read_table(folder, file)
    for column, value in where.items():
        frame = frame[frame[column] == value]
    assert len(frame) == 1, (file, where, len(frame))
    return frame["value"].iloc[0]


def percent(share):
    return f"{100 * float(share):.1f}"


def table_numbers(folder):
    """Every number of a table of the folder as the note may print it, read with pandas and not taken from the renderer's ledger.

    A number cell gives its text, 'g' format with 2 and 3 significant digits, one decimal, thousands separators and the percentage of a
    share. A bare whole number below 100 in a table (a count, a bin index) is left out here: it matches by accident, so each one the note
    prints has to be named in `derived_counts` instead. (A decimal cell such as 1.0 still gives 1: the note rounds the control limits.)
    """
    found = set()
    for path in sorted(Path(folder).glob("*.csv")):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        for column in frame.columns:
            for cell in frame[column].unique():
                try:
                    x = float(cell)
                except ValueError:
                    if column in ("value", "grid"):  # a text cell of a numbers file or a grid ('from 60 to 90 days', '5 bins') quotes its numbers
                        found |= set(NUMBER.findall(cell))
                    continue
                if cell in ("True", "False") or x != x:
                    continue
                forms = {cell, format(x, "g"), format(x, ".2g"), format(x, ".3g"), format(x, ".1f"), f"{x:,.0f}", f"{100 * x:.1f}", f"{100 * x:.0f}"}
                forms |= {f.lstrip("-") for f in forms}  # a sign is printed with the number and is not part of it
                found |= {f for f in forms if "." in cell or not re.fullmatch(r"\d{1,2}", f)}
    return found


def derived_counts(folder):
    """{what: count} the note prints as whole numbers below 100, each worked out here from the tables (pandas) by the rule of its sentence."""
    rec = read_table(folder, "aging_recovery.csv")
    asserted = rec[rec["role"] == "asserted"]
    bins_ = asserted[asserted["quantity"] == "bin"]
    shape = asserted[asserted["quantity"] != "bin"]
    failed = bins_[bins_["passed"] == "False"]
    curve = read_table(folder, "aging_curve.csv")
    head = curve[(curve["row"] == "headline") & (curve["claim"] == "True")]
    if (Path(folder) / "numbers_aging_checks.csv").is_file():  # a bin the fifth control removes is no longer claimed
        checks = read_table(folder, "numbers_aging_checks.csv")
        checks = checks[checks["name"] == "bins_removed"]
        removed = {(r["version"], r["family"], int(b)) for _, r in checks.iterrows() for b in r["value"].split(";") if b}
        head = head[[(r["version"], r["fit"], int(r["bin"])) not in removed for _, r in head.iterrows()]]
    beta = read_table(folder, "numbers_aging_beta.csv")
    out = {
        "checks passed": named_number(folder, "numbers_aging_recovery.csv", name="n_checks_passed"),
        "checks": named_number(folder, "numbers_aging_recovery.csv", name="n_checks"),
        "shape checks passed": str((shape["passed"] == "True").sum()), "shape checks": str(len(shape)),
        "failed bins": str(len(failed)), "bins": str(len(bins_)), "failed young bins": str((failed["bin"].astype(int) < 3).sum()),
        "claimed bins, joint fit": str((head["fit"] == "joint").sum()), "claimed bins, beta = 1 fit": str((head["fit"] == "beta1").sum()),
        "comparisons": named_number(folder, "numbers_aging_beta.csv", name="n_comparisons"),
        "hits": named_number(folder, "numbers_aging_beta.csv", name="n_hit"), "misses": named_number(folder, "numbers_aging_beta.csv", name="n_miss"),
        "own-input hits": str(((beta["family"] == "joint") & (beta["series"] == "beta_joint") & (beta["name"] == "outcome") & (beta["value"] == "0")).sum()),
        "no-fitness networks called fitness": named_number(folder, "numbers_aging_rule.csv", name="n_nofitness_called"),
        "no-fitness networks": named_number(folder, "numbers_aging_rule.csv", name="n_nofitness_networks"),
        "undetermined": named_number(folder, "numbers_aging_rule.csv", name="n_nofitness_undetermined"),
        "rows of the second reading": str(len(read_table(folder, "aging_fitness.csv"))),
        "seeds": named_number(folder, "numbers_aging.csv", name="n_seeds"),
        "grid minimum parents": named_number(folder, "numbers_aging_groups.csv", name="grid_min_parents"),
        "setting checks passed": named_number(folder, "numbers_aging_recovery.csv", version="full", series="exp_tau120", name="n_passed"),
        "setting checks": named_number(folder, "numbers_aging_recovery.csv", version="full", series="exp_tau120", name="n_assert_seeds"),
    }
    for name in ("n_bias_flags", "n_tol_misses", "tol_miss_bound", "n_interval_misses", "interval_miss_bound", "n_bias_flags_bin_average"):
        out[name] = named_number(folder, "numbers_aging_recovery.csv", name=name)
    out["step divisor"] = str(round(float(named_number(folder, "numbers_aging_recovery.csv", name="default_step"))
                                    / float(named_number(folder, "numbers_aging_recovery.csv", name="recovery_step"))))
    return out


def claimed_bins_close_to_a_control(folder, fit):
    """Claimed bins of the headline row whose upper limit is not below the lowest control limit, counted from aging_curve.csv."""
    curve = read_table(folder, "aging_curve.csv")
    head = curve[(curve["row"] == "headline") & (curve["claim"] == "True") & (curve["fit"] == fit)]
    lows = head[[f"{c}_lo" for c in fx.CONTROLS]].astype(float).min(axis=1)
    return int((head["hi"].astype(float) >= lows).sum())


def margins_and_errors(folder):
    """[(version, fit, label, margin, error)] of the claimed bins whose upper limit is not below the lowest control, from the tables.

    margin = lowest control 2.5 percentile - real value; error = mean (estimate - bin_average) of the asserted rows of that bin in the step
    recovery setting of the fit, the weighted bin average of the planted curve (None when there is none).
    """
    curve = read_table(folder, "aging_curve.csv")
    rec = read_table(folder, "aging_recovery.csv")
    head = curve[(curve["row"] == "headline") & (curve["claim"] == "True")]
    found = []
    for _, r in head.iterrows():
        lowest = min(float(r[f"{c}_lo"]) for c in fx.CONTROLS)
        if float(r["hi"]) < lowest:
            continue
        rows = rec[(rec["role"] == "asserted") & (rec["quantity"] == "bin") & (rec["version"] == r["version"]) & (rec["bin"] == r["bin"])
                   & (rec["setting"] == ("step_joint" if r["fit"] == "joint" else "step_beta1"))]
        error = (rows["estimate"].astype(float) - rows["bin_average"].astype(float)).mean() if len(rows) else None
        found.append((r["version"], r["fit"], r["age_bin"], lowest - float(r["value"]), error))
    return found


def test_note_numbers_are_sourced(tmp_path):
    """Every number of the note is in the tables it quotes (read with pandas), and the counts are the ones its sentences name.

    The oracle is not the ledger of the renderer: the allowed numbers come from the tables of the folder, whole numbers below 100 are
    allowed only as the counts of `derived_counts`, and the sentences with counts are compared word for word with the sentence the
    tables give. A note that quotes a wrong value, or the value of another quantity, fails.
    """
    from rq2lib import aging_note, heldout
    for name, kwargs in (("plain", {}), ("gap", {"interval_gap": True, "changed": {("full", "joint"): [7]}}),
                         ("five", {"checks": {"span": "from 90 days on", "removed": {("full", "joint"): [6]}}})):
        folder = fx.make_results(tmp_path / name, **kwargs)
        text, ledger = aging_note.render(folder, heldout.HELD_OUT_DECLARATION)
        assert ledger and all(len(item) == 3 and item[2] != "" for item in ledger)
        counts = derived_counts(folder)
        stripped = text
        for fixed in (heldout.HELD_OUT_DECLARATION, aging_note.FOUR_CONTROLS, aging_note.FIVE_CONTROLS, aging_note.CUT_LIST,
                      aging_note.FAMILIES_OPEN, aging_note.NO_GROUP_CLAIM, aging_note.FITNESS_TESTS, aging_note.SECOND_LIMIT,
                      aging_note.HEADLINE_KERNEL, aging_note.NOT_AVERAGED):
            stripped = stripped.replace(fixed, "")
        stripped = ALLOWED.sub(" ", stripped)
        stripped = re.sub(r"\d+(?:-\d+)?d\+?|\d+d\b", " ", stripped)   # age bin labels (their edges are checked in the sentences below)
        stripped = re.sub(r"[A-Za-z][\w.:/+-]*", " ", stripped)        # names with digits: Llama-3.1-8B, exp_tau120, aging_params_{version}.csv
        close_bins = margins_and_errors(folder)
        worked_out = {f"{abs(x):.{d}g}" for _, _, _, margin, error in close_bins for x in (margin, error) if x is not None for d in (2, 3)}
        nu_pairs, (nu_default, nu_recovery), nu_spread = nu_figures(folder)  # the step comparison of nu: no_swarm, the averages, the spread
        worked_nu = {f"{x:.3g}" for x in (*nu_pairs["no_swarm"], nu_default, nu_recovery, abs(nu_recovery - nu_default), min(nu_spread), max(nu_spread))}
        unsourced = sorted(set(NUMBER.findall(stripped)) - table_numbers(folder) - set(counts.values()) - worked_out - worked_nu)
        assert not unsourced, f"{name}: numbers in the note that no quoted table gave: {unsourced}"

        # the sentences with counts, each against what the tables give
        found = section(text, "What was found")
        decided = section(text, "How it was decided")
        meaning = section(text, "What it means for the fitness finding")
        if name == "plain" or name == "five" or name == "gap":
            assert (f"The test on synthetic data failed: {counts['checks passed']} of {counts['checks']} setting-and-seed groups passed. The planted "
                    f"decay time, the planted power and the joint beta came back in {counts['shape checks passed']} of {counts['shape checks']} "
                    f"parameter checks. The planted "
                    f"step curve did not come back in {counts['failed bins']} of {counts['bins']} age bins, and {counts['failed young bins']} of those "
                    "lie in the three youngest bins, so no claim is made for them.") in found
        assert (f"- joint fit: of {counts['claimed bins, joint fit']} claimed bins on all versions, the closest is gamma (fitness without attachment) "
                f"in {counts['claimed bins, joint fit']}.") in decided
        assert (f"- beta = 1 fit: of {counts['claimed bins, beta = 1 fit']} claimed bins on all versions, the closest is gamma (fitness without "
                f"attachment) in {counts['claimed bins, beta = 1 fit']}.") in decided
        assert (f"The rule called fitness in {counts['no-fitness networks called fitness']} of {counts['no-fitness networks']} networks grown with "
                f"popularity and aging but without fitness; {counts['undetermined']} were undetermined.") in meaning
        assert f"of {counts['comparisons']} comparisons, {counts['hits']} hit and {counts['misses']} miss" in meaning
        assert f"{counts['own-input hits']} of the hits are the joint candidate returning the joint beta that was planted in it" in meaning
        assert f"It was made on {counts['rows of the second reading']} rows" in meaning
        assert f"{counts['seeds']} seeds each" in decided
        assert f"{percent(named_number(folder, 'numbers_aging.csv', version='full', family='pooled', series='', name='dated_hit_share'))}% of 123,456 hits" in text
        for version, fit, label, margin, error in close_bins:  # each close bin: its margin and its recovery error, from the tables
            assert f"{version}, {'joint fit' if fit == 'joint' else 'beta = 1 fit'}, {label}: point " in decided
            assert f"the point lies {margin:.2g} below it" in decided, (name, label, margin)
            assert f"came back {error:.2g} from the planted bin average" in decided, (name, label, error)
        close = claimed_bins_close_to_a_control(folder, "joint") + claimed_bins_close_to_a_control(folder, "beta1")
        if close:
            assert f"In {close} claimed bin{'s' if close > 1 else ''} the real upper limit is not below the closest control" in found, name
        else:
            assert "In every claimed bin the real upper limit is also below every control" in found, name


# ---------------------------------------------------------------- the month-factor bias and the pass rule (plan 07-21)
def paragraph(part, word):
    """The one paragraph of a section that holds the word (an AssertionError when there are none or several)."""
    found = [p for p in part.split("\n\n") if word in p]
    assert len(found) == 1, (word, len(found))
    return found[0]


def proof(folder, **kwargs):
    return section(text_of(fx.make_results(folder, **kwargs)), RECOVERY_HEADING)


def test_recovery_section_counts_groups_and_names_the_step_choice(tmp_path):
    """The section counts setting-and-seed groups, not checks (the tolerance checks and the interval checks keep that word), and says who chose
    the step and when: the sentence of the step choice stands once, in a paragraph of its own after the counts."""
    folder = fx.make_results(tmp_path / "passed", recovery_failed=False)
    part = section(text_of(folder), RECOVERY_HEADING)
    assert "Groups passed (one group per asserted seed), by version and setting:" in part and "Checks passed" not in part
    assert "In all, 36 of 36 groups passed. The shape parameters and the step curve passed with no more misses than chance allows." in part
    sentence = ("The owner chose 1/8 of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably leave too "
                "much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe.")
    assert part.count(sentence) == 1 and part.count("probe") == 2 and sentence in part.split("\n\n")
    assert part.index("In all, 36 of 36 groups") < part.index(sentence) < part.index("month-factor bias")
    assert not re.search(r"probe[^.;]*(showed|found|measured|\d+(?:\.\d+)?%)", part)
    failed = text_of(fx.make_results(tmp_path / "failed"))
    assert "In all, 17 of 36 groups passed." in section(failed, RECOVERY_HEADING) and "checks passed" not in first_paragraph(failed)


def test_note_states_month_factor_bias(tmp_path):
    """The recovery section holds one paragraph on the month-factor bias: per version the youngest-bin range of target over bin average on
    the planted networks and the shift of a refit with one factor per UTC day on the real data, each a ledger entry of its file."""
    from rq2lib import aging_note, heldout
    folder = fx.make_results(tmp_path / "plain")
    text, ledger = aging_note.render(folder, heldout.HELD_OUT_DECLARATION)
    para = paragraph(section(text, RECOVERY_HEADING), "month-factor bias")
    assert "one factor per calendar month" in para and "come in bursts" in para
    for version, low, high in (("full", "-3.0%", "12.0%"), ("no_swarm", "-5.0%", "15.0%"), ("quant_collapsed", "1.0%", "9.0%")):
        assert f"{version} {low} to {high}" in para, version  # both step settings, the three youngest bins
    for version, fit, young, anywhere, share in (("full", "joint fit", "3.4%", "3.4%", "18.0%"), ("full", "beta = 1 fit", "2.7%", "4.1%", "11.0%"),
                                                  ("quant_collapsed", "joint fit", "6.6%", "6.6%", "22.0%")):
        assert (f"{version}, {fit}: the three youngest bins by at most {young}, any bin by at most {anywhere}, at most {share} of the "
                "half-width of the 95% interval") in para, (version, fit)
    assert "one factor per UTC day" in para and "not refitted" in para and "judged against that value" in para
    sourced = {(f, t) for f, _, t in ledger}
    for value in ("3.4%", "4.1%", "18.0%"):
        assert ("numbers_aging_month_bias.csv", value) in sourced, value
    assert ("numbers_aging_recovery.csv", "12.0%") in sourced  # a range end of the planted networks


def test_note_requires_month_bias(tmp_path):
    """numbers_aging_month_bias.csv is a required input: a missing file names it, a provisional one is refused like the other inputs."""
    from rq2lib import aging_note
    gone = fx.make_results(tmp_path / "gone")
    (gone / "numbers_aging_month_bias.csv").unlink()
    with pytest.raises(aging_note.NoteInputError, match="numbers_aging_month_bias.csv is not in"):
        aging_note.render(gone, "x")
    provisional = fx.make_results(tmp_path / "prov", provisional_month_bias=True)
    with pytest.raises(aging_note.NoteInputError, match="numbers_aging_month_bias.csv is marked provisional"):
        aging_note.render(provisional, "x")
    assert "numbers_aging_month_bias.csv" in text_of(fx.make_results(tmp_path / "ok")).split("Generated by", 1)[1]


def test_recovery_error_against_bin_average():
    """recovery_error is the mean of estimate minus bin_average over the asserted rows of the setting of the fit and the bin, not the
    estimate minus the planted (target) value."""
    from types import SimpleNamespace
    from rq2lib import aging_note
    rows = [("full", "step_joint", 1, "asserted", "bin", 4, 0.9, 1.0, 0.8), ("full", "step_joint", 2, "asserted", "bin", 4, 1.1, 1.0, 0.8),
            ("full", "step_joint", 1, "calibration", "bin", 4, 5.0, 1.0, 0.8), ("full", "step_joint", 1, "asserted", "bin", 5, 5.0, 1.0, 0.8),
            ("full", "step_beta1", 1, "asserted", "bin", 4, 5.0, 1.0, 0.8), ("no_swarm", "step_joint", 1, "asserted", "bin", 4, 5.0, 1.0, 0.8)]
    frame = pd.DataFrame(rows, columns=["version", "setting", "seed", "role", "quantity", "bin", "estimate", "planted", "bin_average"]).astype(str)
    inputs = SimpleNamespace(frames={"aging_recovery.csv": frame})
    assert aging_note.recovery_error(inputs, "full", "joint", 4) == pytest.approx(0.2)  # (0.9 - 0.8 + 1.1 - 0.8) / 2; against the target it would be 0
    assert aging_note.recovery_error(inputs, "full", "joint", 7) is None


def pass_rule_paragraph(folder, **kwargs):
    return paragraph(proof(folder, **kwargs), "The pass rule of this check was changed")


def test_note_states_pass_rule(tmp_path):
    """The pass rule was changed after the first recovery run failed: why, what it asks with this run's counts, the pass probability as an
    accepted independence figure, and how the weighted bin average fares under it; every number a ledger entry, each word from the numbers."""
    from rq2lib import aging_note, heldout
    folder = fx.make_results(tmp_path / "failed")
    text, ledger = aging_note.render(folder, heldout.HELD_OUT_DECLARATION)
    para = paragraph(section(text, RECOVERY_HEADING), "The pass rule of this check was changed")
    assert para.startswith(
        "The pass rule of this check was changed after the first recovery run failed (the owner's decision of 13 Dec 2026). That run asked every "
        "tau, nu and beta to lie inside its interval and its tolerance, every bin inside its tolerance, and at most one bin per setting and seed "
        "outside its interval. For this run's 423 tolerance checks an unbiased estimate would pass the tolerance part of that rule alone with "
        "probability about 27.0%; the first run had its own number of checks, and aging_recovery.md gives the figure for them. The check now asks for")
    assert "which is why the rule was changed" not in para and "324" not in para  # the first run's own count is the recovery note's to give
    assert "no quantity flagged by the guard" in para and "at most 4 of the 423 tolerance checks" in para and "at most 30 of the 423 interval checks" in para
    assert "93.0%" in para and "accepted before this run" in para and "treat the checks as independent" in para and "0.21" in para
    assert "0.95" not in para and not re.search(r"\b(?:A2|B2|C2)\b|decision B", para)
    assert "3 of 108" in para and "9 tolerance misses" in para and "41 interval misses" in para and "the stage failed" in para
    assert "12 flags and fails" in para
    sourced = {t for f, _, t in ledger if f.startswith("numbers_aging_recovery.csv")}
    for value in ("27.0%", "93.0%", "0.21", "4", "30", "423", "108", "3", "9", "41", "12"):
        assert value in sourced, value
    passed = pass_rule_paragraph(tmp_path / "passed", recovery_failed=False, overrides={("", "", "", "old_target_passes"): 1})
    assert "the stage passed" in passed and "2 tolerance misses" in passed and "11 interval misses" in passed and "0 of 108" in passed
    assert "12 flags and passes" in passed


def test_aging_note_no_bare_cause_letters(tmp_path):
    """The note of a fixture render (every section) and aging.py's module docstring name the causes in words, never by a bare letter."""
    import ast
    texts = {"note": text_of(fx.make_results(tmp_path / "plain")),
             "note with checks": text_of(fx.make_results(tmp_path / "five", checks={"span": "from 90 days on"}, interval_gap=True)),
             "docstring": ast.get_docstring(ast.parse(STAGE.read_text(encoding="utf-8")))}
    label = re.compile(r"(Table|Panel|Figure|Group|Person) $")
    for name, text in texts.items():
        assert not re.search(r"\((A|B|C)\)", text), name
        for m in re.finditer(r"(?<![\w'])([ABC])(?![\w'])", text):
            before, after = text[:m.start()], text[m.end():]
            if label.search(before):
                continue
            if m.group(1) == "A" and (re.search(r"(^|\n)[ \t]*$", before) or before.endswith((". ", ": ", "| "))) and not re.match(r" [A-Z](?![\w'])", after):
                continue
            raise AssertionError(f"{name}: bare cause letter {m.group(1)!r} in ...{text[max(0, m.start() - 40):m.end() + 40]!r}...")
    assert "month-factor bias" in section(texts["note"], RECOVERY_HEADING)


def test_recovery_sentence_count_rule():
    """With nothing failed the sentence says the shape parameters and the step curve passed with no more misses than chance allows
    (aging_recovery.md has the counts); the branches that failed keep their text."""
    from rq2lib import aging_note
    rec = {"n_checks": 36, "n_passed": 36, "n_shape": 27, "n_shape_ok": 27, "n_bins": 297, "n_bins_failed": 0, "n_young_failed": 0,
           "n_rows_failed": 0, "stage_passes": True}
    sentence = aging_note.recovery_sentence(rec)
    assert sentence == ("The shape parameters and the step curve passed with no more misses than chance allows. The counts are in "
                        "aging_recovery.md.")
    assert "every check" not in sentence and "every bin" not in sentence
    failed = aging_note.recovery_sentence({**rec, "n_bins_failed": 44, "n_young_failed": 28, "n_rows_failed": 44, "stage_passes": False})
    assert failed == RECOVERY_COMMITTED


# ---------------------------------------------------------------- a stage that failed with no row marked failed
REASON_NONE = ("the numbers file counts no flagged quantity and no miss count over its bound, which leaves a network without a usable estimate "
               "or a quantity without a row in the tolerance table")
FAILED_WITHOUT_ROWS_FIRST = ("The test on synthetic data did not pass its count rule, although no setting-and-seed group failed and no row of its "
                             f"table is marked failed ({REASON_NONE}), so the planted curves are not shown to be recovered.")
FAILED_WITHOUT_ROWS_SECTION = ("In all, 36 of 36 groups passed. The stage did not pass its count rule all the same: no row is marked failed, but "
                               f"{REASON_NONE}, so the shape parameters and the step curve are not shown to be recovered. The details are in "
                               "aging_recovery.md.")


def claims_a_pass(text):
    """The places in a note that say something passed, other than the count of groups that passed (the table heading and the sentence of the
    counts), which are numbers and not a verdict."""
    return [text[max(0, m.start() - 60):m.end() + 40] for m in re.finditer(r"(?<!roups )passed", text)]


def test_a_stage_that_failed_without_a_failed_row_is_not_described_as_passed(tmp_path):
    """One calibration network without an estimate fails the stage (stage_passes 0) and leaves every asserted row marked passed: the note says
    in its first paragraph and in the recovery section that the stage did not pass its count rule, and nowhere in the whole note that
    anything passed."""
    text = text_of(fx.make_results(tmp_path / "unusable", recovery_failed=False, unusable_network=True))
    assert first_paragraph(text).startswith(FAILED_WITHOUT_ROWS_FIRST)
    assert FAILED_WITHOUT_ROWS_SECTION in section(text, RECOVERY_HEADING)
    assert claims_a_pass(text) == []
    for sentence in ("passed in all", "The shape parameters and the step curve passed", "the step curve passed", "the stage passed",
                     "does not show that the real curve is right"):
        assert sentence not in text, sentence
    assert "so the stage failed" in text  # the pass-rule paragraph, which reads stage_passes
    assert "12 flags and fails" in text


def test_the_passed_and_the_failed_rows_states_keep_their_words(tmp_path):
    """The two other states say what they said: a stage that passed says so, a stage with failed rows gives its counts; neither gets the
    wording of a failure that no row shows."""
    passed = text_of(fx.make_results(tmp_path / "passed", recovery_failed=False))
    failed = text_of(fx.make_results(tmp_path / "failed"))
    assert first_paragraph(passed).startswith(PASSED_SENTENCE) and "so the stage passed" in passed
    assert first_paragraph(failed).startswith("The test on synthetic data failed: 17 of 36 setting-and-seed groups passed.")
    for text in (passed, failed):
        assert "did not pass its count rule" not in text and "all the same" not in text and "no row is marked failed" not in text


def test_the_failure_that_no_row_shows_names_what_the_numbers_file_counts(tmp_path):
    """When the numbers file counts a flagged quantity or a miss count over its bound, the sentence names those and not a network without an
    estimate; the three causes are told apart by the numbers, none by a fixed text."""
    for n, (overrides, reason) in enumerate((({("", "", "", "n_bias_flags"): 2}, "the numbers file counts a quantity flagged by the guard"),
                              ({("", "", "", "n_tol_misses"): 9, ("", "", "", "n_interval_misses"): 41},
                               "the numbers file counts more tolerance misses than the bound allows and more interval misses than the bound allows"),
                              ({("", "", "", "n_bias_flags"): 1, ("", "", "", "n_interval_misses"): 31},
                               "the numbers file counts a quantity flagged by the guard and more interval misses than the bound allows"))):
        text = text_of(fx.make_results(tmp_path / f"case{n}", recovery_failed=False, unusable_network=True, overrides=overrides))
        assert f"although no setting-and-seed group failed and no row of its table is marked failed ({reason}), so the planted curves" in first_paragraph(text)
        assert f"no row is marked failed, but {reason}, so the shape parameters and the step curve are not shown to be recovered" in text
        assert "a network without a usable estimate" not in text and claims_a_pass(text) == []


def test_recovery_sentence_of_a_failure_that_no_row_shows():
    """The sentence of the recovery section for a stage that failed with every row passed, and the three states told apart by stage_passes and the
    failed rows: passed (both pass), failed rows (the counts), failed with no row (the reason)."""
    from rq2lib import aging_note
    rec = {"n_checks": 36, "n_passed": 36, "n_shape": 27, "n_shape_ok": 27, "n_bins": 297, "n_bins_failed": 0, "n_young_failed": 0,
           "n_rows_failed": 0, "stage_passes": False, "failure_reason": REASON_NONE}
    assert aging_note.recovery_sentence(rec) == (f"The stage did not pass its count rule all the same: no row is marked failed, but {REASON_NONE}, so "
                                                 "the shape parameters and the step curve are not shown to be recovered. The details are in aging_recovery.md.")
    assert aging_note.recovery_sentence({**rec, "stage_passes": True}).startswith("The shape parameters and the step curve passed")
    assert aging_note.recovery_sentence({**rec, "n_bins_failed": 44, "n_young_failed": 28, "n_rows_failed": 44}) == RECOVERY_COMMITTED


def test_a_table_and_a_numbers_file_that_contradict_each_other_are_refused(tmp_path):
    """A stage that passed with a row marked failed (or with a group that did not pass) is an error that names both files, as the shared reader
    of the other notes does; a numbers file without a usable stage_passes is refused too, not read as a failure or a pass."""
    from rq2lib import aging_note
    rows = fx.make_results(tmp_path / "rows", recovery_failed=False)
    edit_recovery(rows, lambda r: "False" if r["quantity"] == "bin" and int(float(r["bin"])) == 3 and r["seed"] == "101" else None)
    with pytest.raises(aging_note.NoteInputError, match=r"stage_passes of numbers_aging_recovery\.csv says the stage passed, but aging_recovery\.csv has 1 failed asserted rows.*not of one run"):
        aging_note.render(rows, "x")
    groups = fx.make_results(tmp_path / "groups", recovery_failed=False, overrides={("", "", "", "n_checks_passed"): 35})
    with pytest.raises(aging_note.NoteInputError, match=r"stage_passes of numbers_aging_recovery\.csv says the stage passed, but .*35 of 36 groups.*not of one run"):
        aging_note.render(groups, "x")
    gone = fx.make_results(tmp_path / "gone", recovery_failed=False)
    numbers = gone / "numbers_aging_recovery.csv"
    frame = pd.read_csv(numbers, dtype=str, keep_default_na=False)
    frame[frame["name"] != "stage_passes"].to_csv(numbers, index=False, lineterminator="\n")
    with pytest.raises(aging_note.NoteInputError, match=r"numbers_aging_recovery\.csv has no stage_passes row"):
        aging_note.render(gone, "x")
    odd = fx.make_results(tmp_path / "odd", recovery_failed=False, overrides={("", "", "", "stage_passes"): "maybe"})
    with pytest.raises(aging_note.NoteInputError, match=r"stage_passes is 'maybe', not 1 or 0"):
        aging_note.render(odd, "x")


# ---------------------------------------------------------------- the step comparison (plan 07-21, IN-07)
def phase8(folder, **kwargs):
    return section(text_of(fx.make_results(folder, **kwargs)), "What Phase 8 reads")


def directions(part):
    return re.findall(r"which is (smaller|larger|about the same)", part)


NO_SWARM = ("no_swarm", "pooled")


def test_phase8_direction_follows_numbers(tmp_path):
    """The words smaller, larger and about the same come from the numbers of the recovery table, one for the step bins, one for the power-law
    bins, and two for nu (no_swarm, and the average over the versions; absolute values); no sentence claims a direction that the numbers do
    not show."""
    from rq2lib import aging_note
    lowered = phase8(tmp_path / "lowered")  # the recovery step lowers both bin errors and raises the error of nu
    assert directions(lowered) == ["smaller", "smaller", "larger", "larger"]
    assert "was 0.9 at the default step and 0.6 at the recovery step, which is smaller" in lowered
    assert "it was 0.25 and 0.065, which is smaller" in lowered and "on no_swarm it was 0.006 at the default step and 0.011 at the recovery step, which is larger" in lowered
    swapped = phase8(tmp_path / "swapped", overrides={(*NO_SWARM, "step_beta1", "bin_default_abs_error"): 0.6,
                                                      (*NO_SWARM, "step_beta1", "bin_recovery_abs_error"): 0.9,
                                                      (*NO_SWARM, "power_nu1", "bin_default_abs_error"): 0.065,
                                                      (*NO_SWARM, "power_nu1", "bin_recovery_abs_error"): 0.25,
                                                      (*NO_SWARM, "power_nu1", "nu_default_error"): -0.011,
                                                      (*NO_SWARM, "power_nu1", "nu_recovery_error"): 0.006})
    assert directions(swapped) == ["larger", "larger", "smaller", "larger"]  # no_swarm alone turns, the average over the versions does not
    same = phase8(tmp_path / "same", overrides={(*NO_SWARM, "step_beta1", "bin_recovery_abs_error"): 0.9004,
                                                (*NO_SWARM, "power_nu1", "bin_recovery_abs_error"): 0.2504,
                                                (*NO_SWARM, "power_nu1", "nu_recovery_error"): -0.0060004})
    assert directions(same) == ["about the same"] * 3 + ["larger"]
    for part in (lowered, swapped, same):
        assert "Halving the step" not in part and "reduces the error" not in part and "does not remove it" not in part
    assert aging_note.direction(0.9, 0.6) == "smaller" and aging_note.direction("0.6", "0.9") == "larger"
    assert aging_note.direction(0.0123, 0.01234) == "about the same" and aging_note.direction(-0.011, 0.006) == "smaller"


def nu_figures(folder):
    """Worked out here from the tables of a fixture folder (pandas, not the note's code): the absolute errors of nu at the two steps per version,
    their averages over the versions, and the standard deviation of the error of nu over the calibration seeds per version."""
    numbers = read_table(folder, "numbers_aging_recovery.csv")
    recovery = read_table(folder, "aging_recovery.csv")
    pairs, spread = {}, []
    for version in fx.VERSIONS:
        value = lambda name: abs(float(numbers[(numbers["version"] == version) & (numbers["series"] == "power_nu1") & (numbers["name"] == name)]["value"].iloc[0]))
        pairs[version] = (value("nu_default_error"), value("nu_recovery_error"))
        rows = recovery[(recovery["version"] == version) & (recovery["quantity"] == "nu") & (recovery["role"] == "calibration")]
        spread.append(float((rows["estimate"].astype(float) - rows["planted"].astype(float)).std(ddof=1)))
    return pairs, tuple(sum(p[i] for p in pairs.values()) / len(pairs) for i in (0, 1)), spread


def test_phase8_nu_has_no_direction_within_the_spread(tmp_path):
    """With the difference of the two steps (0.004, averaged over the versions) inside the spread of the error of nu between calibration seeds
    (0.0105) the sentence says that the error is about the same at both steps, smaller or larger on no_swarm and on average as the numbers
    are, and gives the spread."""
    folder = fx.make_results(tmp_path / "within")
    part = section(text_of(folder), "What Phase 8 reads")
    pairs, (default, recovery), spread = nu_figures(folder)
    assert abs(recovery - default) < min(spread)
    (d, r) = pairs["no_swarm"]
    assert (f"For nu (absolute value) the error is about the same at the two steps, with no direction that three seeds can show: on no_swarm it was "
            f"{d:.3g} at the default step and {r:.3g} at the recovery step, which is {'larger' if r > d else 'smaller'}; averaged over full, no_swarm "
            f"and quant_collapsed it was {default:.3g} and {recovery:.3g}, which is {'larger' if recovery > default else 'smaller'}, and the difference "
            f"of {abs(recovery - default):.3g} is within the spread between seeds (the standard deviation of the error of nu over the calibration "
            f"seeds is {min(spread):.3g}).") in part
    assert (default, recovery) == pytest.approx((0.004, 0.008))


def test_phase8_nu_keeps_its_direction_outside_the_spread(tmp_path):
    """With a spread between seeds smaller than the difference the sentence gives the pairs with their directions and says that the difference
    is larger than the spread."""
    folder = fx.make_results(tmp_path / "outside", nu_spread=0.001)
    part = section(text_of(folder), "What Phase 8 reads")
    pairs, (default, recovery), spread = nu_figures(folder)
    assert abs(recovery - default) > max(spread)
    (d, r) = pairs["no_swarm"]
    assert (f"For nu (absolute value) it was {d:.3g} and {r:.3g} on no_swarm, which is {'larger' if r > d else 'smaller'}; averaged over full, "
            f"no_swarm and quant_collapsed it was {default:.3g} and {recovery:.3g}, which is {'larger' if recovery > default else 'smaller'}, and "
            f"the difference of {abs(recovery - default):.3g} is larger than the spread between seeds (the standard deviation of the error of nu "
            f"over the calibration seeds is {min(spread):.3g}).") in part
    assert "about the same at the two steps" not in part


def test_phase8_names_the_size_of_the_shift_and_the_step(tmp_path):
    """The note no longer says that a network 'ages slightly differently': it quotes the mean relative error of the step value against the
    no-noise target at the default step in bins 0 and 1, as a range over the versions and the two step settings, from the recovery numbers;
    and the sentence on the recovery step has its verb, in the format of the caveat sentences (0.01, not 0.0100)."""
    folder = fx.make_results(tmp_path / "plain")
    part = section(text_of(folder), "What Phase 8 reads")
    numbers = read_table(folder, "numbers_aging_recovery.csv")
    pick = lambda b: [float(x) for x in numbers[numbers["name"] == f"bin{b}_default_rel_error"]["value"]]
    assert len(pick(0)) == len(pick(1)) == 6
    ends = lambda values: f"{100 * min(values):.1f}% to {100 * max(values):.1f}%"
    assert (ends(pick(0)), ends(pick(1))) == ("-16.0% to -10.2%", "5.1% to 13.6%")
    assert ("A network grown from the step curve at the default step ages differently from the curve, mostly in the youngest bins: against the "
            "value the estimator returns on the planted curve without noise, the mean relative error of the step value is "
            f"{ends(pick(0))} in age bin 0 and {ends(pick(1))} in age bin 1, over full, no_swarm and quant_collapsed and the settings step_beta1 and "
            "step_joint. The simulator reads a model's age at the first second of a batch. The recovery check grows its networks at a step of 0.01 "
            "(the default step 0.08 divided by 8) and grows comparison networks at the default step.") in part
    assert "slightly" not in part and "and a comparison at the default step" not in part


def test_phase8_names_default_step_networks(tmp_path):
    """Phase 8 is told which networks carry the youngest-bin shift, that load.py is not changed in this phase and where the exact draws are;
    the two steps are quoted from the recovery table and the note does not read the half-step rows any more."""
    part = phase8(tmp_path / "plain")
    assert "networks grown with the step curve at the default step" in part and "M3" in part and "youngest-bin shift" in part
    assert "load.py is owned by Person A and is not changed in this phase" in part
    assert "aging_recovery.md" in part and "exact in-batch draws" in part
    assert "a step of 0.01 (the default step 0.08 divided by 8)" in part
    folder = fx.make_results(tmp_path / "nohalf")
    frame = read_table(folder, "numbers_aging_recovery.csv")
    assert not frame["name"].str.contains("half").any()  # the fixture has no half-step row, and the renderer asks for none
