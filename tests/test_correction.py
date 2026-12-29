"""The frozen scores from before the correction and the section of the notes that prints them (rq2lib/correction.py, rq2_growth/freeze_before_correction.py; CR-01, CR-02, WR-03).

Run from the repo root after activating the venv:  python -m pytest tests/test_correction.py -m "not data and not slow"
The data test compares the committed file with the commit it is from.
"""
import io
import sys
from pathlib import Path

import pandas as pd
import pytest

import git_history

ROOT = Path(__file__).resolve().parents[1]
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SHORT = {"M0": "M0", "M1": "M1", "M1p": "M1′", "M2": "M2", "M3": "M3", "joint": "joint"}


def lazy():
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from rq2lib import correction
    return correction


def table(rungs, groups=("pooled",), median=0.9, fails="True"):
    """A results table as text: the counted statistics of the rungs on two versions, and one shown row that is never frozen."""
    rows = [{"version": v, "group": g, "rung": r, "statistic": s, "role": "shown" if s == "young_share" else "counted", "real": "0.5", "median": str(median), "lo": "0.8", "hi": "1",
             "direction": "below", "fails": fails if s != "young_share" else ""} for v in ("full", "no_swarm") for g in groups for r in rungs for s in COUNTED + ("young_share",)]
    return pd.DataFrame(rows)


def test_what_is_frozen():
    """The counted rows of the rungs that were grown again, and in the family hold-out the top-20 overlap of every rung; nothing else, and each cell as the text it was."""
    correction = lazy()
    rungs = ("M0", "M1", "M2", "M3", "joint")
    got = correction.frozen_rows({"ladder_table": table(rungs + ("M1p",)), "family_holdout": table(rungs, ("Llama", "Qwen")), "forecast": table(rungs)})
    assert tuple(got.columns) == correction.COLUMNS and set(got["commit"]) == {"45be1d0"}
    of = lambda name: got[got["table"] == name]  # noqa: E731
    assert set(of("ladder_table")["rung"]) == {"M1", "M2"} and len(of("ladder_table")) == 2 * 2 * 5
    assert set(of("forecast")["rung"]) == {"M1", "M2", "M3"} and len(of("forecast")) == 2 * 3 * 5
    family = of("family_holdout")
    assert len(family) == 2 * 2 * (2 * 5 + 3) and set(family.loc[family["rung"].isin(("M0", "M3", "joint")), "statistic"]) == {"top20_overlap"}
    assert set(got["median"]) == {"0.9"} and "young_share" not in set(got["statistic"])


def test_section(tmp_path, monkeypatch):
    """Old and new side by side, the totals per rung, a rung without an estimate said as such, the ties of the rungs that were not grown again; nothing without the file."""
    correction = lazy()
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    now = table(("M1", "M2", "M3"), median=0.55, fails="False")
    typed = now.assign(**{c: pd.to_numeric(now[c]) for c in ("real", "median", "lo", "hi")}, fails=[{"True": True, "False": False}.get(f) for f in now["fails"]])
    typed.loc[typed["rung"] == "M3", ["median", "lo", "hi", "fails"]] = [None, None, None, None]
    label = lambda statistic, group: statistic  # noqa: E731
    assert correction.section("forecast", typed, SHORT, label) == []
    rungs = ("M0", "M1", "M2", "M3", "joint")
    frozen = correction.frozen_rows({"ladder_table": table(rungs), "family_holdout": table(rungs, ("Llama",)), "forecast": table(rungs)})
    (tmp_path / "rq2").mkdir(exist_ok=True)
    frozen.to_csv(tmp_path / "rq2" / "before_correction.csv", index=False)
    text = "\n".join(correction.section("forecast", typed, SHORT, label, extra=("**More.** Said by the stage.",)))
    assert text.startswith("## Corrected after the first score") and "45be1d0" in text and "found after the scores had been" in text and "What was not changed" in text and "Said by the stage" in text
    assert "M1 failed 10 of 10 and now fails 0 of 10; M2 failed 10 of 10 and now fails 0 of 10; M3 failed 10 of 10 and now has no estimate" in text
    assert "| full | M1 | leaf_share | 0.5 | 0.9 | 0.8 to 1 | yes | 0.5 | 0.55 | 0.8 to 1 | no |" in text and "| full | M1 | degree_shape | 0.5 | 0.9 | up to 1 | yes |" in text
    assert "| full | M3 | leaf_share | 0.5 | 0.9 | 0.8 to 1 | yes | 0.5 | no estimate |  |  |" in text and "order of ties changes" not in text
    family = table(rungs, ("Llama",), fails="False")
    typed = family.assign(**{c: pd.to_numeric(family[c]) for c in ("real", "median", "lo", "hi")}, fails=[{"True": True, "False": False}.get(f) for f in family["fails"]])
    text = "\n".join(correction.section("family_holdout", typed[typed["version"] == "full"], SHORT, label))
    assert "| full | Llama | M2 | depth |" in text and "no_swarm" not in text and "changes the outcome of 3: full, Llama left out, M0" in text
    frozen.assign(commit="abc").to_csv(tmp_path / "rq2" / "before_correction.csv", index=False)
    with pytest.raises(ValueError, match="45be1d0"):
        correction.read("forecast")


def alpha_table(lo, hi, versions=("full", "no_swarm")):
    """alpha_diag.csv as text: per version the real exponent 1.94 and M1 at the measured a and at a = 1."""
    row = lambda v, source, alpha, low, high: {"version": v, "population": "four families pooled", "source": source, "x_min": "5", "alpha": alpha, "lo": low, "hi": high}  # noqa: E731
    return pd.DataFrame([r for v in versions for r in (row(v, "real", "1.94", "", ""), row(v, "M1, measured a", "1.97", lo, hi), row(v, "M1, a = 1", "2.5", "2.4", "2.6"))])


def share_table(correction, places):
    """numbers_condensation.csv as text: two groups, the real network, M1, M2 and a rung that was not grown again; places is {(group, rung, reading): (lo, hi, place)}."""
    rows = []
    for group in ("pooled", "Llama"):
        for rung in ("real", "M1", "M2", "M3"):
            for name in correction.SHARES:
                if rung == "real":
                    rows.append(("full", group, rung, name, "0.3"))
                    continue
                lo, hi, where = places.get((group, rung, name), ("0.1", "0.5", "inside"))
                rows += [("full", group, rung, f"{name}{end}", value) for end, value in (("", "0.2"), ("_lo", lo), ("_hi", hi), ("_real", where))]
    return pd.DataFrame(rows, columns=["version", "family", "series", "name", "value"])


def test_the_readings_of_the_notes_without_a_score():
    """Frozen are M1 at the measured a with its real value and the place of that value, and the readings of M1 and M2 that condensation.md shows; no fail is claimed for them."""
    correction = lazy()
    got = correction.frozen_readings(alpha_table("1.95", "2.00"), share_table(correction, {("Llama", "M2", "kmax_over_n"): ("0.31", "0.5", "below")}))
    assert tuple(got.columns) == correction.COLUMNS and set(got["commit"]) == {"45be1d0"} and set(got["fails"]) == {""}
    alpha = got[got["table"] == "alpha_diag"]
    assert alpha[["version", "group", "rung", "statistic", "real", "median", "lo", "hi", "direction"]].values.tolist() == [
        [v, "four families pooled", "M1", "alpha_xmin5", "1.94", "1.97", "1.95", "2.00", "below"] for v in ("full", "no_swarm")]
    share = got[got["table"] == "condensation"]
    assert len(share) == 2 * 2 * 7 and set(share["rung"]) == {"M1", "M2"} and set(share["real"]) == {"0.3"}
    assert (share["direction"] == "below").sum() == 1


def test_section_of_a_note_without_a_score(tmp_path, monkeypatch):
    """Old beside new for every reading in which the real value changed its place, the count of all, and one sentence for the first paragraph; nothing without the file."""
    correction = lazy()
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    now = correction.alpha_rows(alpha_table("1.90", "2.00"))
    ask = lambda table, rows: correction.reading_section(table, rows, SHORT, lambda s: f"<{s}>", ("Said by the stage.",))  # noqa: E731
    assert ask("alpha_diag", now) == ([], "")
    (tmp_path / "rq2").mkdir(exist_ok=True)
    before = share_table(correction, {("Llama", "M2", "kmax_over_n"): ("0.31", "0.5", "below")})
    correction.frozen_readings(alpha_table("1.95", "2.00"), before).to_csv(tmp_path / "rq2" / "before_correction.csv", index=False)
    lines, said = ask("alpha_diag", now)
    text = "\n".join(lines)
    assert text.startswith("## Corrected after the first score") and "45be1d0" in text and "Said by the stage." in text and "ladder_table.md" in text
    assert "| full | four families pooled | M1 | <alpha_xmin5> | 1.94 | 1.97 | 1.95 to 2 | below | 1.97 | 1.9 to 2 | inside |" in lines
    assert "2 of 2 readings of M1" in text and "2 of 2 readings of M1" in said and "2026-12-27" in said and "\n" not in said
    one = ask("alpha_diag", now[now["version"] == "full"])   # a run of one version says nothing of the others
    assert "1 of 1 readings" in one[1] and "no_swarm" not in "\n".join(one[0])
    lines, said = ask("condensation", correction.share_rows(before))
    assert "0 of 28 readings of M1 and M2" in said and any(line.startswith("No reading changed") for line in lines) and not any(line.startswith("| ") for line in lines)
    lines, _ = ask("condensation", correction.share_rows(share_table(correction, {})))
    assert [line for line in lines if line.startswith("| full |")] == ["| full | Llama | M2 | <kmax_over_n> | 0.3 | 0.2 | 0.31 to 0.5 | below | 0.2 | 0.1 to 0.5 | inside |"]


@pytest.mark.data
def test_the_committed_file_is_that_of_the_commit():
    """before_correction.csv holds the cells of the tables of commit 45be1d0, letter by letter: the three with a score, then the readings of the two without."""
    correction = lazy()
    at = lambda name: pd.read_csv(io.StringIO(git_history.text_of("show", f"{correction.COMMIT}:results/rq2/{name}.csv")), dtype=str, keep_default_na=False)  # noqa: E731
    scored, readings = correction.frozen_rows({name: at(name) for name in correction.CHANGED}), correction.frozen_readings(at("alpha_diag"), at("numbers_condensation"))
    want = pd.concat([scored, readings], ignore_index=True)
    got = pd.read_csv(io.StringIO(git_history.text_of("show", "HEAD:results/rq2/before_correction.csv")), dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(got, want)
    assert len(scored) == 30 + 120 + 36 + 45 and len(readings) == 3 * 5 * 2 + 3 * 5 * 2 * 7


def test_the_closing_statement_admits_the_correction():
    """All notes of the phase end with what was known before the rule was closed. Parameters were changed after the first score, so the statement may not deny it."""
    from rq2lib import score_table
    text = score_table.PHASE8_KNEW
    assert "no rule, step or seed was changed after the first score" in text and "no rule, parameter" not in text
    assert "2026-12-27" in text and all(part in text for part in ("offset a of M1 and M2", "spread of M2", "M2 and M3 in the forecast", "ladder_table.md", "alpha_diag.md and condensation.md"))
