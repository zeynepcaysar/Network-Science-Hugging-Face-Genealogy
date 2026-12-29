"""Checks across all notes and tables of Phase 8: do they say the same thing? (marked `data`; MODEL-01 to MODEL-07; D-01, D-02, D-06, D-07, D-17), plan 08-16.

Every stage of the phase has its own tests. This module compares the stages with each other and reads what was committed under results/rq2/ as git blobs (`git show
HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed): that a quantity of the same population has the same value in every table;
that every note names its versions, the four matched base models and every row without a score with its reason; that the held-out declaration stands word for word
where a held-out statistic is shown; that each item of the cut list of D-02 is said to be run or cut as the tables have it, so the same tests pass before and after
the runs of plans 08-17 and 08-18; that no note uses causal wording or calls the shared fit agreed; that the simulator step and its check are stated; and that the
files of Phases 5 to 7 were not changed. One test without the marker reads rq2_growth/README.md.

A failure here is corrected in the stage that renders the sentence, never in the note or in a number.

Run from the repo root after activating the venv:  python -m pytest tests/test_phase8_notes.py -q -rs
"""
import re
from functools import lru_cache
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import git_history

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
NOTES = ("ladder_step", "ladder_table", "forecast", "family_holdout", "alpha_diag", "condensation", "prior_work")
SIMULATED = ("ladder_table", "forecast", "family_holdout", "alpha_diag", "condensation")   # the notes that report simulated networks beside the real one
SCORED = ("ladder_table", "forecast", "family_holdout")                                    # their tables have the columns of a score row
AGED = ("M3", "joint")                                                                     # every other rung has no age curve
LABEL = "agreed within the team"                                                           # tail_fit.AGREEMENT, the shared fit
STAGES = ("ladder_step", "ladder_fixed_beta", "ladder_run", "ladder_table", "family_holdout", "forecast_check", "forecast", "alpha_diag", "condensation", "prior_work")   # the run order
BEFORE_PHASE = "docs(07): checkpoint2_qa.md says that it describes the state of the session of 14 Dec 2026"   # f269dfb, the commit that Phase 8 was cut from
FROZEN = ("load.py", "rq2_growth/rq2lib/heldout.py", "rq2_growth/rq2lib/turnover.py", "rq2_growth/rq2lib/sim_stats.py", "rq2_growth/rq2lib/fitness_rule.py",
          "tests/test_aging_guard.py")   # beside every file that results/rq2/ held at that commit


# ---------------------------------------------------------------- the committed files
@lru_cache(maxsize=None)
def committed():
    """The names of the files of results/rq2/ at HEAD."""
    return frozenset(Path(p).name for p in git_history.text_of("ls-tree", "--name-only", "HEAD", "results/rq2/").splitlines())


@lru_cache(maxsize=None)
def note(name):
    return git_history.blob_at("HEAD", f"results/rq2/{name}.md").decode("utf-8")


@lru_cache(maxsize=None)
def table(name):
    """A committed csv as text cells, so no cell is guessed."""
    return pd.read_csv(StringIO(git_history.blob_at("HEAD", f"results/rq2/{name}.csv").decode("utf-8")), dtype=str, keep_default_na=False)


def cell(name, column, /, **where):
    """The one cell of a table that the conditions name."""
    frame = table(name)
    for key, value in where.items():
        frame = frame[frame[key] == value]
    assert len(frame) == 1, (name, column, where, len(frame))
    return frame.iloc[0][column]


def number(name, version, family, series, key):
    """One value of a numbers file (stage, version, family, series, name, value)."""
    return cell(f"numbers_{name}", "value", version=version, family=family, series=series, name=key)


def eight(text):
    """A cell at 8 significant digits, so that 1 and 1.0 are the same number and nothing else is."""
    return format(float(text), ".8g")


def paragraphs(text):
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def holdout_versions():
    return [v for v in VERSIONS if v in set(table("family_holdout")["version"])]


# ---------------------------------------------------------------- the same quantity, the same value
def shared_quantities():
    """[(what, {where it stands: value})] for every quantity that two tables give for the same population."""
    out = []
    for v in VERSIONS:
        ladder = lambda group, statistic, column="real", rung="M1": cell("ladder_table", column, version=v, group=group, rung=rung, statistic=statistic)  # noqa: E731
        alpha = lambda population, source, x, column: cell("alpha_diag", column, version=v, population=population, source=source, x_min=x)  # noqa: E731
        prior = lambda quantity, population, x="": cell("prior_work", "value", quantity=quantity, source="this study", version=v, population=population, x_min=x)  # noqa: E731
        for x in ("5", "20"):
            for population in ("whole network",) + FAMILIES:
                out.append((f"alpha {v} {population} x_min {x}", {"alpha_diag": alpha(population, "real", x, "alpha"), "prior_work": prior("alpha", population, x)}))
                out.append((f"tail {v} {population} x_min {x}", {"alpha_diag": alpha(population, "real", x, "n_tail"), "prior_work": prior("alpha_tail", population, x)}))
        out.append((f"tail slope {v} pooled", {"ladder_table": ladder("pooled", "tail_slope"), "alpha_diag": alpha("four families pooled", "real", "5", "alpha")}))
        for here, there in (("median", "alpha"), ("lo", "lo"), ("hi", "hi")):   # both read the same 100 networks of M1
            out.append((f"tail slope of M1 {v} pooled {here}", {"ladder_table": ladder("pooled", "tail_slope", here),
                                                               "alpha_diag": alpha("four families pooled", "M1, measured a", "5", there)}))
        for group in ("pooled",) + FAMILIES:
            one = table("ladder_networks")
            one = one[(one["version"] == v) & (one["group"] == group)]
            assert one["n_nodes"].nunique() == one["n_edges"].nunique() == 1, (v, group)
            sizes = {"models": {"ladder_networks": one["n_nodes"].iloc[0], "condensation": number("condensation", v, group, "real", "models")},
                     "links": {"ladder_networks": one["n_edges"].iloc[0], "condensation": number("condensation", v, group, "real", "links")}}
            parts = ("history_links", "slot_links", "later_links", "history_child_later_links", "undated_links")
            sizes["links"]["forecast, history and later links together"] = str(sum(int(number("forecast", v, group, "", p)) for p in parts))
            if group in FAMILIES and v in holdout_versions():
                sizes["models"]["family_holdout"] = number("family_holdout", v, group, "", "n_nodes")
                sizes["links"]["family_holdout"] = number("family_holdout", v, group, "", "n_links")
            out += [(f"{what} {v} {group}", values) for what, values in sizes.items()]
            offset = {"ladder_params": cell("ladder_params", "a", version=v, group=group, row="m1_m2"),
                      "alpha_diag": number("alpha_diag", v, "four families pooled" if group == "pooled" else group, "M1, measured a", "a")}
            if group in FAMILIES and v in holdout_versions():
                offset["family_holdout"] = cell("family_holdout_params", "own_a", version=v, left_out=group, rung="M1")
            out.append((f"a of M1 {v} {group}", offset))
        for label in BASES:
            base = f"base:{label}"
            same = {s: {"ladder_table": ladder(base, s, rung="n/a")} for s in ("models", "links", "leaf_share", "top10_share", "mean_depth", "kmax_over_n")}
            if v in holdout_versions():
                for s, values in same.items():
                    values["family_holdout"] = cell("family_holdout", "real", version=v, group=base, rung="n/a", statistic=s)
            for s, name in (("models", "models"), ("links", "links"), ("kmax_over_n", "kmax_over_n")):
                same[s]["condensation"] = number("condensation", v, base, "real", name)
            if cell("prior_work", "value", quantity="base_tree_holds_instruct", version=v, population=base) == "True":   # the subtree of the pair is then this tree
                same["models"]["prior_work"] = cell("prior_work", "value", quantity="base_tree_size", version=v, population=base)
            out += [(f"{s} {v} {label}", values) for s, values in same.items()]
    for v in holdout_versions():   # the family's own network: the ladder reads its depth, the exponent notes its tail
        for f in FAMILIES:
            held = lambda statistic, rung="M1": cell("family_holdout", "real", version=v, group=f, rung=rung, statistic=statistic)  # noqa: E731
            out.append((f"depth {v} {f}", {"family_holdout": held("depth"), "ladder_table": cell("ladder_table", "real", version=v, group=f, rung="M1", statistic=f"depth:{f}")}))
            out.append((f"alpha {v} {f}", {"family_holdout": held("tail_slope"), "alpha_diag": cell("alpha_diag", "alpha", version=v, population=f, source="real", x_min="5")}))
    return [(what, values) for what, values in out if len(values) > 1]


@pytest.mark.data
def test_shared_quantities_agree():
    """Depth, exponents, sizes, the offset a and the values of the matched base models have the same 8 digits wherever two tables give them for the same population."""
    pairs = shared_quantities()
    assert len(pairs) == 153 + 20 * len(holdout_versions()), len(pairs)   # 51 a version and 20 more where the family test was run: nothing drops out unseen
    differ = {what: values for what, values in pairs if len({eight(value) for value in values.values()}) != 1}
    assert not differ, differ


@pytest.mark.data
def test_real_value_does_not_depend_on_the_rung():
    """The real value of a statistic is the same beside every rung (the degree shape is a distance to the rung's own median curve and is left out)."""
    for name in SCORED:
        frame = table(name)
        frame = frame[(frame["rung"] != "n/a") & (frame["statistic"] != "degree_shape") & (frame["status"] == "scored")]
        many = frame.groupby(["version", "group", "statistic"])["real"].nunique()
        assert len(many) and (many == 1).all(), (name, many[many != 1])


@pytest.mark.data
def test_almost_the_same_network():
    """The forecast's real network lacks only the links of models that got their own parent after the cutoff: two shares may differ by those links and no more."""
    for v in VERSIONS:
        left_out = int(number("forecast", v, "pooled", "", "history_child_later_links"))
        after = int(number("forecast", v, "pooled", "", "slot_links"))
        young = [float(cell(name, "real", version=v, group="pooled", rung="M1", statistic="young_share")) for name in ("ladder_table", "forecast")]
        assert abs(young[0] - young[1]) <= (left_out + 0.5) / after, (v, young)
        so_far = float(cell("condensation", "share", version=v, group="pooled", network="real", reading="so_far", top="10", month="2026-10"))
        links = int(cell("condensation", "links", version=v, group="pooled", network="real", reading="so_far", top="10", month="2026-10"))
        assert links == int(number("forecast", v, "pooled", "", "history_links")) + after + left_out, (v, links)
        assert abs(so_far - float(number("forecast", v, "pooled", "real", "top10_so_far_2026-10"))) <= (left_out + 0.5) / links, v


# ---------------------------------------------------------------- versions, base models and absences
@pytest.mark.data
def test_notes_cover_versions_and_bases():
    """Each note names the three versions, or the missing ones as missing, the four matched bases with rows or the sentence why it has none, and every row without a score."""
    from rq2lib import score_table
    for name in NOTES:
        text, frame = note(name), table(name)
        assert all(re.search(rf"\b{v}\b", text) for v in VERSIONS), name
        missing = [v for v in VERSIONS if v not in set(frame["version"])]
        assert name == "family_holdout" or not missing, (name, missing)
        for v in missing:
            assert re.search(rf"^- `{v}`: not run\b", text, re.M), (name, v)
        assert all(label in text for label in BASES), name
        if name == "ladder_step":
            assert "have no rows here: a simulated network has no base subtrees" in text
            continue
        for v in (v for v in VERSIONS if v not in missing):
            for label in BASES:
                rows = [line for line in text.splitlines() if line.startswith(f"| {v} | {label} |")]
                assert rows, (name, v, label)
                assert name == "prior_work" or all(line.rstrip().endswith("| n/a |") for line in rows), (name, v, label)
        if name in SIMULATED:
            assert score_table.BASE_REASON in text, name
    for name in SCORED:
        frame = table(name)
        for r in frame[(frame["status"] != "scored") & ~frame["group"].str.startswith("base:")].to_dict("records"):
            assert r["note"] and f"| {r['version']} | {r['group']} | {r['rung']} | {r['statistic']} | {r['status']} | {r['note']} |" in note(name), (name, r)
    for v in holdout_versions():   # the two notes that print the whole subtree of a base print the same line
        for label in BASES:
            lines = [[line for line in note(name).splitlines() if line.startswith(f"| {v} | {label} |")] for name in ("ladder_table", "family_holdout")]
            assert lines[0] == lines[1] and len(lines[0]) == 1, (v, label)


# ---------------------------------------------------------------- fixed sentences
@pytest.mark.data
def test_declaration():
    """The notes that show a held-out statistic beside simulated networks quote the declaration of Phase 7 word for word; the two others show none."""
    from rq2lib import heldout
    for name in SIMULATED:
        assert heldout.HELD_OUT_DECLARATION in note(name), name
        before = note(name)[:note(name).index(heldout.HELD_OUT_DECLARATION)].rstrip().splitlines()[-1]
        assert before.startswith("The declaration of Phase 7, word for word") and before.endswith("is Phase 7:"), (name, before)   # "this phase" is not Phase 8
        assert "What Phase 8 knew before its rule was closed" in note(name), name
    assert "This stage never reads the real network and prints no value of it" in note("ladder_step")
    for words in ("top-20 overlap", "top-10 share", "top-1 share", "young share"):
        assert words not in note("prior_work"), words


def one_sentence(text, *words):
    """The one paragraph of a note that holds all the words."""
    found = [p for p in paragraphs(text) if all(w in p for w in words)]
    assert len(found) == 1, (words, len(found))
    return found[0]


@pytest.mark.data
def test_cut_items_are_stated():
    """The three items of the cut list of D-02 are said to be run or cut, in agreement with what was committed."""
    present = holdout_versions()
    assert "no_swarm" in present
    for v in VERSIONS:   # plan 08-17, in the note of the family test
        line = [t for t in note("family_holdout").splitlines() if t.startswith(f"- `{v}`: ")]
        assert len(line) == 1, (v, line)
        assert line[0] == f"- `{v}`: run" if v in present else "not run" in line[0] and "cut" in line[0], line
    text = note("ladder_table")
    items = (("the upper-limit run of M1′, plan 08-18", ("upper 95% limit of its beta (D-03)",), "M1p_upper" in set(table("ladder_table")["rung"])),
             ("the beta-limits check, plan 08-19", ("ends of the interval of beta (D-10)",), "numbers_ladder_limits.csv" in committed()))
    for what, words, run in items:
        said = one_sentence(text, *words)
        assert ("was made" in said) == run and bool(re.search(r"was not made|was cut|is cut", said)) != run, (what, run, said)
    if "numbers_ladder_limits.csv" not in committed():
        said = one_sentence(text, "ends of the interval of beta (D-10)")
        assert "the owner cut it on 2026-12-27 as a known limitation" in said and "it is not known whether a verdict changes" in said, said


@pytest.mark.data
def test_bands_leave_out_parameters():
    """Every note with bands says that they hold no parameter uncertainty (D-10), the limitation that stays with or without the check of plan 08-19."""
    for name in SIMULATED:
        assert re.search(r"leave out parameter uncertainty|holds no uncertainty of", note(name)), name


@pytest.mark.data
def test_known_limits_stand_where_they_matter():
    """What the check on planted networks showed stands in the notes that it qualifies, with the numbers of its file; and the note of the check does not deny the first forecasts."""
    planted = float(number("forecast_check", "no_swarm", "attempt 1", "M3", "planted_a"))
    frame = table("numbers_forecast_check")
    refits = frame[(frame["family"] == "attempt 1") & (frame["series"] == "M3") & frame["name"].str.startswith("refit_a_")]["value"].astype(float)
    assert len(refits) == 12
    for name, section in (("ladder_table", "## M3 against the joint fit (D-07)"), ("family_holdout", "## What the bands leave out")):
        said = one_sentence(note(name).split(section)[1].split("\n## ")[0], "came out too low on planted networks")
        assert f"a = {planted:.3g}" in said and f"gave {refits.mean():.3g} on average" in said and "not corrected" in said and "not known" in said, name
    fails = {rung: number("forecast_check", "no_swarm", "attempt 1", rung, "fails") for rung in ("M1", "joint")}
    controls = f"those grown by the joint fit in {fails['joint']} of 60 and those grown by M1 in {fails['M1']} of 60"
    assert controls in paragraphs(note("forecast"))[0] and controls in one_sentence(note("forecast").split("## What the bands leave out")[1], "weak evidence")
    both = [one_sentence(note(name), "M3 has no forecast although") for name in ("forecast", "forecast_check")]
    assert both[0] == both[1] and "did not converge" in both[0] and "could not have been used in any case" in both[0]
    check = note("forecast_check")
    assert "no forecast of the real network with M2 or M3 was grown" not in check and "had been grown and scored before that" in check
    curves = one_sentence(note("ladder_table"), "ladder_ccdf.png shows no curve of M1′")
    assert "because it lies close to that of M1" in curves


@pytest.mark.data
def test_corrected_readings_are_shown():
    """alpha_diag.md and condensation.md list every reading of M1 and M2 that the correction changed, old beside new, and no other: compared again with commit 45be1d0."""
    at = lambda name: pd.read_csv(StringIO(git_history.blob_at("45be1d0", f"results/rq2/{name}.csv").decode("utf-8")), dtype=str, keep_default_na=False)  # noqa: E731
    keys = ["version", "family", "series", "name"]
    both = at("numbers_condensation").merge(table("numbers_condensation"), on=keys, suffixes=("_old", "_new"))
    shown = both["name"].str.fullmatch(r"(month|so_far)_top(1|10)_last12_real|month_top(1|10)_change_real|kmax_over_n_real")
    moved = {"condensation": both[shown & (both["value_old"] != both["value_new"])][["version", "family", "series"]].values.tolist()}
    assert shown.sum() == 3 * 5 * 7 * 7 and set(row[2] for row in moved["condensation"]) == {"M1", "M2"}
    place = lambda real, r: "above" if real > float(r["hi"]) else "below" if real < float(r["lo"]) else "inside"  # noqa: E731
    now, old, moved["alpha_diag"] = table("alpha_diag"), at("alpha_diag"), []
    for r, was in zip(now.to_dict("records"), old.to_dict("records")):
        assert [r[k] for k in ("version", "population", "source", "x_min")] == [was[k] for k in ("version", "population", "source", "x_min")]
        if r["source"] == "M1, measured a":
            real = float(cell("alpha_diag", "alpha", version=r["version"], population=r["population"], source="real", x_min=r["x_min"]))
            if place(real, r) != place(real, was):
                moved["alpha_diag"].append([r["version"], r["population"], "M1"])
        else:
            assert r == was   # a real value or a network with a = 1
    for name, want in moved.items():
        section = note(name).split("## Corrected after the first score")[1].split("\n## ")[0]
        rows = [line.strip("| ").split(" | ")[:3] for line in section.splitlines() if re.match(r"\| (full|no_swarm|quant_collapsed) \|", line)]
        assert want and sorted(rows) == sorted(want), name
        assert f"{len(want)} of " in paragraphs(note(name))[0].splitlines()[-1], name


@pytest.mark.data
def test_wording():
    """No note claims a cause or a proof, and the word agreed stands only inside the label of the shared fit."""
    for name in NOTES:
        text = note(name)
        found = re.findall(r"\b(?:causes|caused by|proves|proven)\b", text, re.I)
        assert not found, (name, found)
        left = re.findall(r".{0,60}\bagreed\b", text.replace(LABEL, ""), re.I)
        assert not left, (name, left)
    for name in ("alpha_diag", "prior_work"):   # the two notes that report the shared fit say what it is
        assert LABEL in note(name), name


@pytest.mark.data
def test_steps_are_stated():
    """The step of every rung and what it was checked on are those of numbers_ladder_step.csv, in the tables and in the notes."""
    value = {key: cell("numbers_ladder_step", "value", version="", name=key) for key in
             ("chosen_step_aged", "chosen_step_aging_free", "chosen_divisor_aged", "chosen_divisor_aging_free", "checked_on_aged", "checked_on_aging_free")}
    aged, free = (format(float(value[f"chosen_step_{c}"]), "g") for c in ("aged", "aging_free"))
    for name in ("ladder_table", "forecast", "family_holdout", "ladder_networks", "forecast_networks", "family_holdout_networks"):
        frame = table(name)
        for rung, step in frame[frame["rung"] != "n/a"][["rung", "step"]].drop_duplicates().itertuples(index=False):
            assert format(float(step), "g") == (aged if rung in AGED else free), (name, rung, step)
    step_note = note("ladder_step")
    for c, step in (("aged", aged), ("aging_free", free)):
        assert f"| {value[f'chosen_divisor_{c}']} | {step} | {value[f'checked_on_{c}']} |" in step_note, c
    unchecked = value["checked_on_aging_free"].startswith("not checked")
    for name in SIMULATED:
        said = one_sentence(note(name).split("## Simulator step", 1)[1].split("\n## ", 1)[0], "ladder_step.md")
        assert free in said, name
        assert ("not checked against a finer one" if unchecked else value["checked_on_aging_free"]) in said, (name, said)
        if name != "alpha_diag":   # M1 only: no network of that note has an age curve
            assert aged in said and value["checked_on_aged"] in said, name


# ---------------------------------------------------------------- the files of the earlier phases
@pytest.mark.data
def test_frozen_files():
    """Phase 8 changed no result file of the phases before it, no held-out guard and not the loader: every blob at its last commit is the one it started from."""
    start = git_history.require_commit(BEFORE_PHASE)
    mine = [line.split("\t") for line in git_history.text_of("log", "--format=%H%x09%s", f"{start}..HEAD").splitlines()]
    end = next(sha for sha, subject in mine if re.match(r"[a-z]+\(08-(?:\d\d|review|fix|verify)\)", subject))   # a later phase may rerun a stage; that is not Phase 8's change
    blobs = lambda ref: dict(reversed(line.split("\t")) for line in git_history.text_of("ls-tree", "-r", ref, "--", "results/rq2", *FROZEN).splitlines())  # noqa: E731
    before, after = blobs(start), blobs(end)
    assert set(FROZEN) <= set(before) and sum(path.startswith("results/rq2/") for path in before) > 100
    changed = [path for path, blob in before.items() if after.get(path) != blob]
    assert not changed, changed


# ---------------------------------------------------------------- the README
def test_readme_lists_the_stages():
    """The README has a row and a command for every stage of the phase, in the run order, and offers no command of a stage that does not exist."""
    text = (ROOT / "rq2_growth" / "README.md").read_text(encoding="utf-8")
    phase = text.split("## Phase 8", 1)[1].split("\n## ", 1)[0]
    block = phase.split("```bash", 1)[1].split("```", 1)[0]
    at = [block.index(f"rq2_growth/{stage}.py") for stage in STAGES]
    assert at == sorted(at), dict(zip(STAGES, at))
    for stage in STAGES:
        assert re.search(rf"^\| `{stage}\.py` \|", text, re.M), stage
    for command in re.findall(r"rq2_growth/(\w+)\.py", text):
        assert (ROOT / "rq2_growth" / f"{command}.py").is_file(), command
    assert "ladder_limits.py" not in text
    corrected = one_sentence(phase, "Corrected after the first score")
    assert "the refit of one of its twelve planted networks did not converge" in corrected and "would have changed the parameters of M3" in corrected   # both reasons
    assert "45be1d0" in phase and "`before_correction.csv`" in phase and corrected   # what was changed after a score is said where the gates are
    limitation = one_sentence(phase, "parameter uncertainty")
    assert "beta interval" in limitation and "not known" in limitation and "cut" in limitation
