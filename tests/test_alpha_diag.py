"""The exponent diagnostic: does popularity alone read as an exponent of about 1.9 on the observed arrivals? (MODEL-05; D-14 to D-17), plan 08-13.

rq2_growth/alpha_diag.py fits RQ1's fixed-x_min power law to the M1 networks of the ladder (the measured a) and to networks of its own grown with a = 1, and
sets both beside the real network. The stage is run on the simulated four-family network of tests/test_refit.py, written as CSV files by
tests/test_family_holdout.py, with the parameter files of tests/test_ladder_params.py; three seeds stand in for the 100 of the ladder. The sentences are
tested on hand-made numbers. Nothing here reads the real data.

Run from the repo root:  .venv/Scripts/python.exe -m pytest tests/test_alpha_diag.py -q -m "not data and not slow"
"""
import functools
import contextlib
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import load
import test_family_holdout
import test_ladder_params
import test_ladder_stage
import test_refit

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "rq2_growth" / "alpha_diag.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
WHOLE, POOLED = "whole network", "four families pooled"
BASES = tuple(f"base:{label}" for label in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"))
REAL, MEASURED, A_ONE = "real", "M1, measured a", "M1, a = 1"
SEEDS = {"POOLED_SEEDS": (1001, 1002, 1003), "FAMILY_SEEDS": (1101, 1102, 1103), "ALPHA_SEEDS": (1601, 1602, 1603)}
FILES = ("alpha_diag.csv", "numbers_alpha_diag.csv", "alpha_diag.md", "alpha_diag.png")
COLUMNS = ["version", "population", "source", "x_min", "n_networks", "alpha", "lo", "hi", "se", "n_tail", "share_at_or_below_real",
           "exponent_infinite_tree", "provisional"]
ALPHA = re.compile(r"(?<![\d.])[1-3]\.\d{3}(?!\d)")  # the note writes an exponent of a fit, and nothing else, with three decimals


def lazy():
    """The stage, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import alpha_diag
    return alpha_diag


# ---------------------------------------------------------------- the data
@contextlib.contextmanager
def pointed(data, results, serial=True):
    """This process reads `data` and writes `results`, three seeds count as the full request and (serial) no worker process is started."""
    from rq2lib import ladder, ladder_runs
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(load, "DATA", Path(data))
        mp.setenv("HFG_DATA", str(data))
        mp.setenv("HFG_RESULTS", str(results))
        for name, seeds in SEEDS.items():
            mp.setattr(ladder, name, seeds)
        if serial:
            mp.setattr(ladder_runs, "run", test_ladder_stage.serial_run())
        yield mp


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(data, results): the fixture network, the parameter and step files and the M1 networks of the ladder; the diagnostic has not been run in it."""
    lazy()
    from rq2lib import ladder, ladder_runs
    folder = tmp_path_factory.mktemp("alpha_diag")
    data, results = folder / "data", folder / "results"
    _, _, parent, child = test_refit.fixture()
    test_family_holdout.write_data(data, parent, child)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(results))
        test_ladder_params.write_results(results)
        test_ladder_stage.put_steps(results)
    with pointed(data, results, serial=False):
        ladder_runs.run([ladder_runs.make_task("ladder", version, group, "M1", SEEDS["POOLED_SEEDS" if group == "pooled" else "FAMILY_SEEDS"],
                                               step=ladder_runs.chosen_step("M1")) for version in VERSIONS for group in ladder.GROUPS], 3)
    return data, results


def copy_of(source, folder, without="rep_alpha_*"):
    """A private copy of (data, results) without the replicate files that match `without`."""
    data, results = Path(folder) / "data", Path(folder) / "results"
    shutil.copytree(source[0], data, ignore=shutil.ignore_patterns(without))
    shutil.copytree(source[1], results)
    return data, results


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    """One complete run of the three versions and the networks that it grew."""
    stage = lazy()
    from rq2lib import ladder
    data, results = copy_of(world, tmp_path_factory.mktemp("base"))
    grown = []
    with pointed(data, results) as mp:
        real_grow = ladder.grow

        @functools.wraps(real_grow)   # a spy, not another simulator: the origin of the files reads the function behind it
        def grow(schedule, spec, labels, step=load.SIM_STEP):
            net = real_grow(schedule, spec, labels, step)
            grown.append({"labels": tuple(labels), "spec": spec, "step": net.meta["step"], "a": net.meta["a"]})
            return net

        mp.setattr(ladder, "grow", grow)
        assert stage.main([]) == 0
    return {"data": data, "results": results, "grown": grown}


def table_of(results):
    return pd.read_csv(Path(results) / "rq2" / "alpha_diag.csv", dtype=str, keep_default_na=False)


def note_of(results):
    return (Path(results) / "rq2" / "alpha_diag.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- populations
def test_populations_are_not_mixed(base):
    """The simulated rows are the pooled four families and each family; the whole network and the matched base models are real only, with the reason."""
    from rq2lib import score_table
    table = table_of(base["results"])
    assert list(table.columns) == COLUMNS and list(table["version"].unique()) == list(VERSIONS)
    for source, want in ((REAL, (WHOLE, POOLED) + FAMILIES + BASES), (MEASURED, (POOLED,) + FAMILIES), (A_ONE, (POOLED,) + FAMILIES)):
        for version in VERSIONS:
            mine = table[(table["version"] == version) & (table["source"] == source)]
            assert sorted(zip(mine["population"], mine["x_min"])) == sorted((p, x) for p in want for x in ("5", "20")), (version, source)
    assert set(table["source"]) == {REAL, MEASURED, A_ONE}
    note = note_of(base["results"])
    assert "outside the four families" in note and "no simulated network stands beside it" in note and score_table.BASE_REASON in note
    for label in BASES:
        rows = [line for line in note.split("\n") if line.startswith("|") and f"| {label[5:]} |" in line]
        assert len(rows) == 6 and all(line.endswith("| n/a |") for line in rows)


def test_values_are_the_fit_of_the_networks(base):
    """Real rows and simulated medians and bands, recomputed here from the loaded network and the replicate files."""
    from rq2lib import ladder, tail_fit
    table = table_of(base["results"])
    folder = base["data"] / ".cache" / "ladder"
    with pointed(base["data"], base["results"]):
        for population, families in ((WHOLE, None), (POOLED, FAMILIES), ("Qwen", ("Qwen",))):
            net = load.load_net("no_swarm", families=families)
            for x in (5, 20):
                row = table[(table["version"] == "no_swarm") & (table["population"] == population) & (table["source"] == REAL) & (table["x_min"] == str(x))].iloc[0]
                alpha, se, n_tail = tail_fit.tail_alpha(np.bincount(net.parent, minlength=net.n_nodes), x)
                assert int(row["n_tail"]) == n_tail
                for text, value in ((row["alpha"], alpha), (row["se"], se)):
                    assert text == "" if np.isnan(value) else float(text) == pytest.approx(value, rel=1e-7)
        for source, block, rung, a in ((MEASURED, "ladder", "M1", ladder.settings("no_swarm", "Qwen", "M1")["a"]), (A_ONE, "alpha", "M1_a1", 1.0)):
            files = sorted(folder.glob(f"rep_{block}_no_swarm_Qwen_{rung}_*.npz"))
            assert len(files) == 3
            fits = []
            for path in files:
                with np.load(path) as got:
                    fits.append(tail_fit.alpha_of_hist((got["hist_k"], got["hist_n"]), 5))
            row = table[(table["version"] == "no_swarm") & (table["population"] == "Qwen") & (table["source"] == source) & (table["x_min"] == "5")].iloc[0]
            values = np.array([f[0] for f in fits])
            real = float(table[(table["version"] == "no_swarm") & (table["population"] == "Qwen") & (table["source"] == REAL) & (table["x_min"] == "5")]["alpha"].iloc[0])
            assert [float(row[c]) for c in ("alpha", "lo", "hi")] == pytest.approx([np.median(values), *np.percentile(values, (2.5, 97.5))], rel=1e-7)
            assert row["n_networks"] == "3" and float(row["n_tail"]) == np.median([f[2] for f in fits]) and row["se"] == ""
            assert float(row["share_at_or_below_real"]) == pytest.approx(np.mean(values <= real), rel=1e-7)
            assert float(row["exponent_infinite_tree"]) == pytest.approx(2 + a, rel=1e-7)


# ---------------------------------------------------------------- the answer
def cells(version, population, x, real, measured, one, tail=4000):
    """Table rows of one version, population and x_min from (lo, median, hi) of the two kinds of networks."""
    out = [{"source": REAL, "alpha": real, "se": 0.014, "n_tail": tail}]
    for source, (lo, median, hi), a in ((MEASURED, measured, 0.1), (A_ONE, one, 1.0)):
        out.append({"source": source, "n_networks": 100, "alpha": median, "lo": lo, "hi": hi, "n_tail": tail + 11, "share_at_or_below_real": 0.0, "exponent_infinite_tree": 2 + a})
    return [dict({c: None for c in COLUMNS}, version=version, population=population, x_min=x, provisional=False, **row) for row in out]


@pytest.mark.parametrize("band, outcome, verb", [((1.85, 1.899, 1.95), "holds 1.9", "gives"), ((1.952, 1.997, 2.024), "lies above 1.9", "does not give"),
                                                 ((1.6, 1.7, 1.8), "lies below 1.9", "does not give")])
def test_answer_sentence(band, outcome, verb):
    """The band against 1.9 chooses the first sentence, for every version, with the real value beside it; a = 1 never enters it."""
    stage = lazy()
    frame = stage.typed_frame([row for v in VERSIONS for row in cells(v, POOLED, 5, 1.946, band, (2.4, 2.5, 2.6))])
    text = stage.answer(frame, VERSIONS)
    first = text[0]
    assert "popularity alone" in first and "the measured a" in first and f"{verb} an apparent exponent near 1.9" in first
    assert first.count(outcome) == 3 and all(f"on {v} " in first for v in VERSIONS)
    for value in (*band, 1.946):
        assert first.count(f"{value:.3f}") == 3
    assert "the real value 1.946" in first and "x_min 5" in first and POOLED in first and "4,000 models" in first and "4,011 models" in first
    where = "above" if band[2] < 1.946 else "below" if band[0] > 1.946 else "inside"
    assert first.count(f"lies {where} the band") == 3
    assert "a = 1" not in first
    answer = [s for s in text if "the answer (D-16)" in s]
    link = [s for s in text if s.startswith("With a = 1")]
    assert len(answer) == 1 and "measured a" in answer[0]
    assert len(link) == 1 and "sim_alpha" in link[0] and "RQ1" in link[0] and "not the answer" in link[0] and "2.500" in link[0]


def test_answer_when_the_versions_differ():
    """One version whose band holds 1.9 and two that do not: the first sentence names which, and a version without a fit is not called either."""
    stage = lazy()
    bands = {"full": (1.85, 1.89, 1.95), "no_swarm": (1.952, 1.997, 2.024)}
    rows = [row for v, band in bands.items() for row in cells(v, POOLED, 5, 1.946, band, (2.4, 2.5, 2.6))]
    first = stage.answer(stage.typed_frame(rows), ("full", "no_swarm"))[0]
    assert "near 1.9 at this network size on full but not on no_swarm" in first
    nan = float("nan")
    rows += cells("quant_collapsed", POOLED, 5, 1.768, (nan, nan, nan), (nan, nan, nan), tail=37)
    first = stage.answer(stage.typed_frame(rows), VERSIONS)[0]
    assert "on quant_collapsed no network has a fit" in first and "near 1.9 at this network size on full but not on no_swarm" in first


# ---------------------------------------------------------------- every alpha has its x_min, its population and its tail
def test_every_alpha_is_labelled(base):
    """Prose: x_min, the population and a tail size stand in the sentence of every exponent. Tables: the row has the three cells."""
    note = note_of(base["results"])
    names = (WHOLE, POOLED) + FAMILIES + tuple(b[5:] for b in BASES)
    found, header = 0, []
    for line in note.split("\n"):
        columns = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else []
        if columns and "alpha" in line and "x_min" in line:
            header = columns
        for _ in ALPHA.finditer(line):
            found += 1
            if columns:
                cell = dict(zip(header, columns))
                assert cell["x_min"] in ("5", "20") and cell["population"] in names and re.fullmatch(r"[\d,.]+", cell["models in the tail"]), line
            else:
                assert "x_min 5" in line or "x_min 20" in line, line
                assert any(n in line for n in names) and re.search(r"[\d,.]+ models", line), line
    assert found > 60


def test_wei(base):
    """The value of Wei et al. stands with its x_min and population, beside our whole network only."""
    line = [s for s in note_of(base["results"]).split("\n") if "Wei et al." in s and "1.92" in s and not s.startswith("|")]
    assert line and "x_min 5" in line[0] and "685,139 models" in line[0]


# ---------------------------------------------------------------- no verdict
def test_what_the_correction_changed(base, monkeypatch):
    """With the frozen exponents the note says which readings of M1 changed and whether the answer of the first line did; without them it has no such section."""
    stage = lazy()
    from rq2lib import correction
    assert "Corrected after the first score" not in note_of(base["results"]).split("## Held out")[0]
    row = lambda v, x, lo, hi, where: {"version": v, "group": POOLED, "rung": "M1", "statistic": f"alpha_xmin{x}", "real": 1.0, "median": 1.5, "lo": lo, "hi": hi, "direction": where, "fails": None}  # noqa: E731
    old = pd.DataFrame([row(v, x, 9.0, 9.5, "below") for v in VERSIONS for x in stage.XMINS])
    monkeypatch.setattr(correction, "read", lambda table: old)
    with pointed(base["data"], base["results"]):
        lines, said = stage.corrected(stage.read_table(), VERSIONS)
    text = "\n".join(lines)
    assert "of 6 readings of M1" in said and "9 to 9.5 | below" in text
    held = [v for v in VERSIONS if stage.side(1.9, stage.pick(stage.typed_frame(table_of(base["results"]).replace("", None).to_dict("records")), v, POOLED, "M1, measured a", 5)) == "inside"]
    assert ("is the same as before" if not held else "before the correction it held 1.9 on no version") in text


def test_no_verdict(base):
    """D-15: no fail, no vote, no target; the note calls the exponent a diagnostic."""
    stage = lazy()
    table, note = table_of(base["results"]), note_of(base["results"])
    assert not [c for c in table.columns if any(word in c for word in ("fail", "vote", "score", "verdict", "closeness"))]
    numbers = pd.read_csv(base["results"] / "rq2" / "numbers_alpha_diag.csv", dtype=str, keep_default_na=False)
    assert not numbers["name"].str.contains("fail|vote|verdict|closeness").any() and set(numbers["stage"]) == {"alpha_diag"}
    assert "diagnostic" in note.split("\n\n")[0]
    sentences = [s for s in re.split(r"(?<=[.:])\s+", note) if "target" in s.lower()]
    assert len(sentences) == 1 and "never a target" in sentences[0]
    assert "no rung is judged by it" in note
    from rq2lib import heldout
    assert heldout.HELD_OUT_DECLARATION in note
    assert "the committed step of the rungs without aging; the step is not checked against a finer one, it is the finest step that was run (ladder_step.md)" in note
    assert stage.STAGE == "alpha_diag" and stage.XMINS == (5, 20)


# ---------------------------------------------------------------- the networks with a = 1
def test_a_one_settings(base, tmp_path):
    """a_one_spec is the M1 rung with another name, a and source; the networks carry a = 1 at the committed step; another A_ONE makes the files stale."""
    stage = lazy()
    from rq2lib import ladder, ladder_runs
    data, results = copy_of((base["data"], base["results"]), tmp_path, without="nothing")
    step = load.SIM_STEP / test_ladder_stage.DIVISORS["aging_free"]
    with pointed(data, results) as mp:
        for group in ladder.GROUPS:
            one, m1 = stage.a_one_spec("no_swarm", group), ladder.settings("no_swarm", group, "M1")
            assert {key for key in m1 if one[key] != m1[key]} == {"rung", "a", "source"}
            assert one["rung"] == "M1_a1" and one["a"] == 1.0 and "not measured" in str(one["source"]) and "D-16" in str(one["source"])
        with pytest.raises(ValueError, match="M1_a1"):
            ladder.settings("no_swarm", "pooled", "M1_a1")
        tasks = stage.a_one_tasks(VERSIONS, 3)
        assert len(tasks) == 15 and {t["block"] for t in tasks} == {"alpha"} and not any(ladder_runs.missing_seeds(t) for t in tasks)
        mp.setattr(stage, "A_ONE", 0.9)
        assert all(ladder_runs.missing_seeds(t) == list(SEEDS["ALPHA_SEEDS"]) for t in stage.a_one_tasks(VERSIONS, 3))
    assert len(base["grown"]) == 45 and {(g["a"], g["step"]) for g in base["grown"]} == {(1.0, step)}   # the M1 networks of the ladder are read, never grown
    assert {g["labels"][:2] + g["labels"][4:] for g in base["grown"]} == {("ladder", "alpha", "M1_a1", s) for s in SEEDS["ALPHA_SEEDS"]}


def test_missing_ladder_networks_stop_the_stage(world, tmp_path, capsys):
    """The networks at the measured a belong to ladder_run.py: without them the stage names it and grows nothing."""
    stage = lazy()
    data, results = copy_of(world, tmp_path, without="rep_ladder_no_swarm_Gemma_M1_1102.npz")
    with pointed(data, results):
        assert stage.main([]) == 1
    assert "ladder_run.py" in capsys.readouterr().err
    assert not list((data / ".cache" / "ladder").glob("rep_alpha_*")) and not [n for n in FILES if (results / "rq2" / n).exists()]


# ---------------------------------------------------------------- the label of the shared fit
def test_agreement_label(base, monkeypatch):
    """D-17: the note and the caption of its table carry tail_fit.AGREEMENT, read from the one constant."""
    stage = lazy()
    from rq2lib import tail_fit
    note = note_of(base["results"])
    assert tail_fit.AGREEMENT in note.split("\n\n")[0]
    captions = [line for line in note.split("\n") if line.startswith("Table")]
    assert captions and all(tail_fit.AGREEMENT in line for line in captions)
    source = RUN.read_text(encoding="utf-8")
    assert "tail_fit.AGREEMENT" in source and tail_fit.AGREEMENT not in source
    frame = stage.typed_frame([row for v in VERSIONS for row in cells(v, POOLED, 5, 1.946, (1.85, 1.9, 1.95), (2.4, 2.5, 2.6))])
    monkeypatch.setattr(tail_fit, "AGREEMENT", "a label of the test")
    assert any("a label of the test" in s for s in stage.answer(frame, VERSIONS))


# ---------------------------------------------------------------- thin tails and the end of the fit's range
def test_small_tail():
    """Fewer than 50 models at x_min: no exponent, the tail size stands in the row and in the text; one network without a fit is left out and counted."""
    stage = lazy()
    rng = np.random.default_rng(5)
    thin = np.unique(np.concatenate([np.full(500, 1), np.full(37, 30)]), return_counts=True)
    row = stage.real_row("no_swarm", "Gemma", thin, 20, False)
    assert np.isnan(row["alpha"]) and np.isnan(row["se"]) and row["n_tail"] == 37
    text = stage.alpha_cell(stage.typed_frame([row]).iloc[0])
    assert text.startswith("n/a") and "37" in text and "50" in text
    wide = np.unique(rng.zipf(2.0, 20_000), return_counts=True)
    nets = [{"hist_k": k, "hist_n": n} for k, n in (wide, thin, wide)]
    got, counts = stage.sim_row("no_swarm", "Gemma", MEASURED, nets, 20, 1.9, 0.1, False)
    from rq2lib import tail_fit
    assert got["alpha"] == pytest.approx(tail_fit.alpha_of_hist(wide, 20)[0]) and got["n_networks"] == 3 and counts["without_fit"] == 1
    none, counts = stage.sim_row("no_swarm", "Gemma", MEASURED, [nets[1]] * 2, 20, 1.9, 0.1, False)
    assert np.isnan(none["alpha"]) and np.isnan(none["share_at_or_below_real"]) and none["n_tail"] == 37 and counts["without_fit"] == 2


def test_end_of_the_range_is_counted():
    """powerlaw looks for the exponent up to 3 only, which is the infinite tree at a = 1: a fit that ends there is counted and the note says so."""
    stage = lazy()
    steep = np.unique(np.random.default_rng(1).zipf(3.5, 400_000), return_counts=True)
    _, counts = stage.sim_row("no_swarm", "Gemma", A_ONE, [{"hist_k": steep[0], "hist_n": steep[1]}] * 2, 5, 1.9, 1.0, False)
    assert counts["at_upper_end"] == 2 and stage.ALPHA_MAX == 3.0


# ---------------------------------------------------------------- the stage as a program
def test_stage_fixture(world, tmp_path):
    """End to end in a process of its own: 3 seeds with --provisional, the same bytes for 1 and 2 workers, and a rerun grows what is missing."""
    first, second = copy_of(world, tmp_path / "a"), copy_of(world, tmp_path / "b")

    def stage(where, *args):
        return fitness_fixture.run(RUN, "--versions", "no_swarm", "--seeds", 3, *args, data=where[0], results=where[1], cwd=tmp_path)

    status = stage(first, "--status")
    assert status.returncode == 3 and "15 of 30 networks complete" in status.stdout, status.stderr
    done = stage(first, "--max-workers", 2)
    assert done.returncode == 0, done.stderr
    assert "no table written" in done.stdout and not [n for n in FILES if (first[1] / "rq2" / n).exists()]
    done = stage(first, "--max-workers", 2, "--provisional")
    assert done.returncode == 0 and "0 networks to grow (15 complete)" in done.stdout, done.stderr + done.stdout
    assert set(table_of(first[1])["provisional"]) == {"True"} and note_of(first[1]).startswith("Provisional run")
    wrote = {name: (first[1] / "rq2" / name).read_bytes() for name in FILES}
    victim = first[0] / ".cache" / "ladder" / "rep_alpha_no_swarm_Llama_M1_a1_1602.npz"
    victim.unlink()
    again = stage(first, "--max-workers", 1, "--provisional")
    assert again.returncode == 0 and "1 networks to grow (14 complete)" in again.stdout and victim.exists()
    assert {name: (first[1] / "rq2" / name).read_bytes() for name in FILES} == wrote
    other = stage(second, "--max-workers", 1, "--provisional")
    assert other.returncode == 0, other.stderr
    assert {name: (second[1] / "rq2" / name).read_bytes() for name in FILES} == wrote
    status = stage(second, "--status")
    assert status.returncode == 0 and "30 of 30 networks complete" in status.stdout
    assert stage(second, "--seeds", 101).returncode == 2


# ---------------------------------------------------------------- the figure
def test_figure(base):
    """One column per version, x_min 5 above 20; real values with their error, two bands, the lines at 2 and 1.92, and a title that says diagnostic."""
    stage = lazy()
    import matplotlib.pyplot as plt
    from rq2lib import tail_fit
    with pointed(base["data"], base["results"]):
        fig = stage.figure(stage.read_table(), VERSIONS)
    try:
        axes = np.array(fig.axes).reshape(2, 3)
        assert [ax.get_title().split(" ")[0] for ax in axes[0]] == list(VERSIONS)
        assert "iagnostic" in fig.get_suptitle() and any(tail_fit.AGREEMENT in t.get_text() for t in fig.texts)
        levels = [{round(float(line.get_ydata()[0]), 4) for line in ax.lines if len(set(np.ravel(line.get_ydata()))) == 1 and len(line.get_xdata()) == 2} for ax in axes[:, 0]]
        assert levels[0] >= {2.0, 1.92} and 2.0 in levels[1] and 1.92 not in levels[1]
        assert len(axes[0][0].get_xticks()) == 2 + len(FAMILIES) + len(BASES)
    finally:
        plt.close(fig)
