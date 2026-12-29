"""Tests of the decision rule on networks that age (AGE-01; D-06), plan 07-07: the verdict module first, the stage after it.

The first block pins the verdict before any network is labelled: the agreed sentence, the trigger (a no-fitness network labelled M2 or
fitness_only, on any version; undetermined does not trigger) and the counts-only text of the case that is not triggered. They are
written independently of rq2lib/aging_verdict.py and were committed before the first label existed.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_rule.py
"""
import re
import string

import pytest

# written independently of the module under test (D-06, user, 2026-12-10)
AGREED_SENTENCE = "popularity, plus fitness or aging that we cannot separate"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
NO_FITNESS = "pop_aging"
WITH_FITNESS = "pop_fitness_aging"


def rows_for(labels_no_fitness, labels_fitness=None):
    """Hand rows (version, cell, seed, label): the labels of the no-fitness networks of each version, then those with fitness."""
    rows = []
    for version in VERSIONS:
        for i, label in enumerate(labels_no_fitness[version]):
            rows.append({"version": version, "cell": NO_FITNESS, "seed": 401 + i, "label": label})
        for i, label in enumerate((labels_fitness or {}).get(version, ())):
            rows.append({"version": version, "cell": WITH_FITNESS, "seed": 401 + i, "label": label})
    return rows


def ten(label, **replace):
    """Ten labels of one cell, all `label`, with some positions replaced ({position: label})."""
    out = [label] * 10
    for position, other in replace.items():
        out[int(position.lstrip("p"))] = other
    return out


# ---------------------------------------------------------------- the verdict (before any label)
def test_sentence_is_the_agreed_one():
    """SENTENCE equals the sentence the user fixed, character for character, in the module's own spelling (aging)."""
    from rq2lib import aging_verdict
    assert aging_verdict.SENTENCE == AGREED_SENTENCE


def test_trigger_labels():
    """CALLED_FITNESS is exactly M2 and fitness_only, both are labels of the rule, and undetermined is not one of them."""
    from rq2lib import aging_verdict, fitness_rule
    assert aging_verdict.CALLED_FITNESS == ("M2", "fitness_only")
    assert set(aging_verdict.CALLED_FITNESS) <= set(fitness_rule.LABELS.values())
    assert fitness_rule.UNDETERMINED not in aging_verdict.CALLED_FITNESS
    assert aging_verdict.NO_FITNESS_CELL == NO_FITNESS
    assert aging_verdict.CELLS == (NO_FITNESS, WITH_FITNESS)


def test_one_network_triggers():
    """Thirty no-fitness rows of which one, on quant_collapsed, is M2: triggered for the whole finding."""
    from rq2lib import aging_verdict
    rows = rows_for({"full": ten("M1"), "no_swarm": ten("M1"), "quant_collapsed": ten("M1", p3="M2")})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is True
    assert (result["n_called"], result["n_networks"], result["n_undetermined"]) == (1, 30, 0)
    assert aging_verdict.finding(result) == AGREED_SENTENCE
    only = rows_for({"full": ten("M1", p0="fitness_only"), "no_swarm": ten("M0"), "quant_collapsed": ten("M0")})
    assert aging_verdict.verdict(only)["triggered"] is True  # fitness_only triggers as well, on any version


def test_undetermined_does_not_trigger():
    """Undetermined rows are counted and the verdict is not triggered; M0 and M1 do not trigger either."""
    from rq2lib import aging_verdict
    rows = rows_for({"full": ten("undetermined", p1="M0"), "no_swarm": ten("M1", p0="undetermined", p1="undetermined"),
                     "quant_collapsed": ten("M1")})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is False and result["n_called"] == 0
    assert (result["n_undetermined"], result["n_networks"]) == (9 + 2, 30)


def test_fitness_networks_do_not_trigger():
    """M2 labels of the networks that have fitness alone do not trigger, and they are not counted among the no-fitness networks."""
    from rq2lib import aging_verdict
    rows = rows_for({v: ten("M1") for v in VERSIONS}, {v: ten("M2") for v in VERSIONS})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is False and result["n_networks"] == 30 and result["n_called"] == 0


def test_not_triggered_states_counts_only():
    """The text of a not-triggered result is the template filled with the counts, and the template says nothing else."""
    from rq2lib import aging_verdict
    template = aging_verdict.NOT_TRIGGERED
    fields = [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]
    assert sorted(fields) == ["n_networks", "n_undetermined"] and len(fields) == 2
    rows = rows_for({"full": ten("M1", p0="undetermined"), "no_swarm": ten("M1"), "quant_collapsed": ten("M0")})
    result = aging_verdict.verdict(rows)
    expected = ("The rule read fitness in none of the 30 simulated networks with popularity and aging but without fitness; "
                "1 of them were undetermined.")
    assert aging_verdict.finding(result) == expected == template.format(n_networks=30, n_undetermined=1)
    assert AGREED_SENTENCE not in expected
    for word in ("cannot", "never", "ruled out", "proves", "shows that aging", "does not produce"):
        assert word not in template, word  # counts only: no statement about what aging can or cannot produce


def test_unknown_label_raises():
    """A label or a cell the rule does not have is an error, never a count."""
    from rq2lib import aging_verdict
    good = rows_for({v: ten("M1") for v in VERSIONS})
    aging_verdict.verdict(good)
    for bad in ({"version": "full", "cell": NO_FITNESS, "seed": 499, "label": "M3"},
                {"version": "full", "cell": NO_FITNESS, "seed": 499, "label": ""},
                {"version": "full", "cell": "pop_only", "seed": 499, "label": "M1"}):
        with pytest.raises(ValueError):
            aging_verdict.verdict(good + [bad])
    with pytest.raises(ValueError):
        aging_verdict.verdict([])  # nothing to decide from: not a verdict


def test_verdict_module_imports_the_standard_library_only():
    """aging_verdict reads no rule, no table and no network: it imports the standard library and nothing else."""
    import ast
    import sys
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "rq2_growth" / "rq2lib" / "aging_verdict.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]]
        else:
            continue
        for name in names:
            assert name in sys.stdlib_module_names or name == "__future__", name
    assert re.search(r"popularity, plus fitness or aging that we cannot separate", source.read_text(encoding="utf-8"))


# ================================================================ the stage (rq2_growth/aging_rule.py)
# The tests below were added after the verdict module was committed; they test the stage that applies it. The module fixture builds
# the generated four-family dataset with the parameter files of tests/hubs_fixture.py, runs the aging stage of plan 07-01 on it for the
# aging parameter file, writes a spread file (aging_fitness.csv), a rule table (fitness_rule.csv) and the pooled fitness_{version}.csv
# the stage quotes, and runs the stage from a folder that is neither the repo root nor rq2_growth/ with HFG_DATA and HFG_RESULTS set.
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import fitness_fixture
import hubs_fixture
from sim_helpers import bursty_schedule
from test_aging_caveats import write_recovery
from test_aging_fitness import make_row
from test_aging_params import make_rows
from test_fitness_params import make_row as make_fitness_row

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_rule.py"
AGING = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"
VERSION = "no_swarm"
STAGE_ARGS = ("--versions", VERSION, "--seeds", 1, "--reps", 10, "--shuffles", 5, "--provisional")
OUTPUTS = ("aging_rule.csv", "numbers_aging_rule.csv", "aging_rule.md")
COLUMNS = ["version", "cell", "seed", "label", "cause", "kernel_a", "kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain",
           "gain_shuffle_p95", "t_phi", "t_gain", "t_kernel_beta", "t_fe_beta", "sigma", "sigma_source", "a", "beta", "aging_point_id",
           "meta_aging", "rule_version", "provisional"]
FOUR = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
FIXTURE_THRESHOLDS = {"phi": 0.02, "gain": 0.0001, "kernel_beta": 0.5, "fe_beta": 0.0}  # a valid rule table of the fixture, not the real one


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(Path(folder) / "rq2" / name, dtype=str, keep_default_na=False)


class results_env:
    """HFG_RESULTS pointing at a folder while the fixture writes its files through the writers of rq2lib."""

    def __init__(self, folder):
        self.folder = str(folder)

    def __enter__(self):
        self.before = os.environ.get("HFG_RESULTS")
        os.environ["HFG_RESULTS"] = self.folder

    def __exit__(self, *exc):
        if self.before is None:
            os.environ.pop("HFG_RESULTS", None)
        else:
            os.environ["HFG_RESULTS"] = self.before


def write_rule_table(results):
    """A rule table with fitness-rule-3 on every row (separated, not provisional) for the three versions."""
    from rq2lib import fitness_rule
    rows = [{"version": v, "rule_version": fitness_rule.RULE_VERSION, "threshold": name, "value": value, "set_by": "test",
             "lower_classes": "M0", "upper_classes": "M1", "lower_edge": 0.0, "upper_edge": 1.0, "upper_share": 1.0, "separated": True,
             "n_lower": 10, "n_upper": 10, "cutoff": fitness_rule.CUTOFF, "score": fitness_rule.SCORE,
             "statistics": ";".join(fitness_rule.STATISTICS), "min_hits": fitness_rule.MIN_HITS, "calibration_seeds": 10,
             "test_seeds": 10, "null_md5": "0" * 32, "provisional": False}
            for v in fitness_fixture.VERSIONS for name, value in FIXTURE_THRESHOLDS.items()]
    with results_env(results):
        fitness_rule.write_rule(fitness_rule.rule_frame(rows))


def write_real_fitness(results):
    """The Phase 6 table the stage quotes: a pooled row with the committed label (M2 in the real data) and a family row per version."""
    for version in fitness_fixture.VERSIONS:
        frame = pd.DataFrame({"version": version, "reading": ["pooled", "Llama"], "label": ["M2", ""]})
        frame.to_csv(Path(results) / "rq2" / f"fitness_{version}.csv", index=False, lineterminator="\n")


def write_spread(results, phi):
    """aging_fitness.csv with the pooled rows of the fixture version for both kernel fits and the given phi."""
    from rq2lib import aging_fitness
    with results_env(results):
        aging_fitness.write_spread(aging_fitness.spread_frame([make_row(VERSION, "pooled", fit, phi=phi) for fit in ("joint", "beta1")]))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and the input files, then run the stage: provisional, with a spread too small to plant, and without --provisional."""
    import shutil
    base = tmp_path_factory.mktemp("aging_rule")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    made = fitness_fixture.run(AGING, "--versions", VERSION, "--reps", 0, "--seeds", 0, "--provisional", data=data, results=results, cwd=elsewhere)
    assert made.returncode == 0, made.stderr
    write_rule_table(results)
    write_real_fitness(results)
    write_spread(results, 0.2)
    write_recovery(Path(results) / "rq2")   # the numbers file the note reads for its step sentence (the names of plan 07-19)
    folders = {name: base / name for name in ("res1", "res_small", "res_refused", "res_norule", "res_other", "res_nostep")}
    for folder in folders.values():
        shutil.copytree(results, folder)
    write_recovery(folders["res_other"] / "rq2", bins={"no_swarm": (0.2, 0.3)})   # other numbers behind the sentence
    write_recovery(folders["res_nostep"] / "rq2", drop="default_step")            # the file as the first recovery run wrote it
    write_spread(folders["res_small"], 0.001)  # sigma 0.032: below SIGMA_PLANT_MIN, so the Phase 6 sigma is planted
    (folders["res_norule"] / "rq2" / "fitness_rule.csv").unlink()
    out = {}
    for key, folder, extra in (("first", "res1", STAGE_ARGS), ("small", "res_small", STAGE_ARGS),
                               ("refused", "res_refused", STAGE_ARGS[:-1]), ("norule", "res_norule", STAGE_ARGS),
                               ("other", "res_other", STAGE_ARGS), ("nostep", "res_nostep", STAGE_ARGS)):
        out[key] = fitness_fixture.run(STAGE, *extra, data=data, results=folders[folder], cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, before=before, after=listing(REPO_RESULTS), **folders, **out)


def test_rule_stage_fixture(runs):
    """The provisional run exits 0 and writes the three files: one row per cell, the sigma and its source, no verdict sentence."""
    from rq2lib import aging_verdict
    assert runs.first.returncode == 0, runs.first.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).is_file(), name
    table = read(runs.res1, "aging_rule.csv")
    assert list(table.columns) == COLUMNS
    assert sorted(table["cell"]) == ["pop_aging", "pop_fitness_aging"] and set(table["seed"]) == {"401"} and set(table["version"]) == {VERSION}
    assert set(table["provisional"]) == {"True"} and set(table["rule_version"]) == {"fitness-rule-3"}
    assert set(table["label"]) <= {"M0", "M1", "fitness_only", "M2", "undetermined"} and (table["label"] != "").all()
    with_fitness = table[table["cell"] == "pop_fitness_aging"].iloc[0]
    assert with_fitness["sigma_source"] == "aging_fitness"
    np.testing.assert_allclose(float(with_fitness["sigma"]), np.sqrt(np.log(1.2)), rtol=1e-6)  # phi 0.2 of the beta = 1 spread row
    without = table[table["cell"] == "pop_aging"].iloc[0]
    assert without["sigma"] == "" and without["sigma_source"] == "none"
    assert (table["meta_aging"] != "").all() and (table["aging_point_id"].str.len() == 32).all()
    for name, value in FIXTURE_THRESHOLDS.items():
        np.testing.assert_allclose(table["t_" + name].astype(float), value)  # the thresholds are those of the rule table
    numbers = read(runs.res1, "numbers_aging_rule.csv")
    assert set(numbers["stage"]) == {"aging_rule"}
    names = set(numbers["name"])
    assert {"n_networks", "n_label_M0", "n_label_M1", "n_label_fitness_only", "n_label_M2", "n_undetermined", "n_called_fitness",
            "provisional"} <= names
    assert "verdict_triggered" not in names  # only a complete run decides the sentence
    text = (runs.res1 / "rq2" / "aging_rule.md").read_text(encoding="utf-8")
    assert aging_verdict.SENTENCE not in text and "The rule read fitness in none of" not in text  # a partial run decides nothing
    assert "provisional" in text.lower()
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_sigma_fallback_is_used(runs):
    """A spread whose sigma is below SIGMA_PLANT_MIN plants the Phase 6 sigma of the version, and the csv says fitness_params."""
    assert runs.small.returncode == 0, runs.small.stderr
    table = read(runs.res_small, "aging_rule.csv")
    row = table[table["cell"] == "pop_fitness_aging"].iloc[0]
    assert row["sigma_source"] == "fitness_params"
    np.testing.assert_allclose(float(row["sigma"]), runs.expected["sigma"][VERSION], rtol=1e-6)


def test_partial_needs_provisional(runs):
    """A subset of versions without --provisional exits 2, says so and writes nothing."""
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert not [p for p in runs.res_refused.rglob("*") if p.name in OUTPUTS]


def test_missing_rule_table_exits_1(runs):
    """Without fitness_rule.csv the stage exits 1, names the stage that writes it and writes nothing."""
    assert runs.norule.returncode == 1, runs.norule.stderr
    assert "fitness_recovery.py" in runs.norule.stderr
    assert not [p for p in runs.res_norule.rglob("*") if p.name in OUTPUTS]


@pytest.fixture
def small_results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder with an aging parameter file, a spread file and a fitness_params file of the fixture version."""
    from rq2lib import aging_fitness, aging_params, fitness_params
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    aging_params.write_aging_params(aging_params.aging_params_frame(make_rows(VERSION)), VERSION)
    aging_fitness.write_spread(aging_fitness.spread_frame([make_row(VERSION, "pooled", fit, phi=0.09) for fit in ("joint", "beta1")]))
    fitness_params.write_fitness_params(fitness_params.fitness_params_frame(
        [make_fitness_row(group, VERSION, phi=0.05) for group in fitness_params.GROUPS]), VERSION)
    return tmp_path


def test_cells_are_what_they_say(small_results):
    """The pop_aging network has no eta and has the joint curve; the pop_fitness_aging network has eta of the rule-test sigma and beta 1."""
    import aging_rule
    from rq2lib import aging_sim
    schedule = bursty_schedule(500, n_roots=5, months=12, burst_share=0.2)
    plain, info = aging_rule.grow_network(schedule, VERSION, "pop_aging", 401)
    joint = aging_sim.aging_point(VERSION, "joint")
    assert plain.meta["eta"] is None and "eta" not in plain.nodes.columns and plain.meta["aging"] == joint["spec"]
    assert plain.meta["beta"] == joint["beta"] and plain.meta["a"] == joint["a"]
    assert info["sigma"] is None and info["sigma_source"] == "none" and info["aging_point_id"] == joint["point_id"]
    with_fitness, info = aging_rule.grow_network(schedule, VERSION, "pop_fitness_aging", 401)
    sigma, source = aging_sim.rule_test_sigma(VERSION)
    beta1 = aging_sim.aging_point(VERSION, "beta1")
    assert with_fitness.meta["eta"] == ("lognormal", sigma) and with_fitness.meta["beta"] == 1.0 and with_fitness.meta["rule"] == "M3"
    assert with_fitness.meta["aging"] == beta1["spec"] and info["sigma"] == sigma and info["sigma_source"] == source
    again, _ = aging_rule.grow_network(schedule, VERSION, "pop_aging", 401)
    np.testing.assert_array_equal(again.parent, plain.parent)  # the stream is the label ("aging_rule", version, cell, seed)
    other, _ = aging_rule.grow_network(schedule, VERSION, "pop_aging", 402)
    assert not np.array_equal(other.parent, plain.parent)
    with pytest.raises(ValueError):
        aging_rule.grow_network(schedule, VERSION, "pop_only", 401)


def hand_table(no_fitness, with_fitness, sigma_source="aging_fitness"):
    """The typed table of the stage from hand labels per version: {version: [labels]} for each cell."""
    import aging_rule
    rows = []
    for cell, labels in (("pop_aging", no_fitness), ("pop_fitness_aging", with_fitness)):
        for version in VERSIONS:
            for i, label in enumerate(labels[version]):
                rows.append({"version": version, "cell": cell, "seed": 401 + i, "label": label, "cause": "",
                             "sigma": None if cell == "pop_aging" else 0.4 + 0.01 * VERSIONS.index(version),
                             "sigma_source": "none" if cell == "pop_aging" else sigma_source, "a": 0.9, "beta": 1.26,
                             "aging_point_id": "c" * 32, "meta_aging": "piecewise(12)", "t_phi": 0.02, "t_gain": 0.0001,
                             "t_kernel_beta": 0.5, "t_fe_beta": 0.0})
    return aging_rule.table_frame(rows, provisional=False)


def render(table, real=None, **kwargs):
    import aging_rule
    real = real or {v: "M2" for v in VERSIONS}
    return aging_rule.render_note(table, real, {v: (0.4, "aging_fitness") for v in VERSIONS}, 10, False, **kwargs)


def test_note_both_ways():
    """Rendered from hand rows the note starts with the sentence when triggered and with the filled template otherwise."""
    from rq2lib import aging_verdict
    triggered = render(hand_table({"full": ten("M1"), "no_swarm": ten("M1"), "quant_collapsed": ten("M1", p0="M2")},
                                  {v: ten("M2") for v in VERSIONS}))
    quiet = render(hand_table({"full": ten("M1", p4="undetermined"), "no_swarm": ten("M0"), "quant_collapsed": ten("M1")},
                              {v: ten("M2") for v in VERSIONS}))
    assert triggered.startswith(AGREED_SENTENCE + "\n")
    expected = aging_verdict.NOT_TRIGGERED.format(n_networks=30, n_undetermined=1)
    assert quiet.startswith(expected + "\n") and AGREED_SENTENCE not in quiet
    assert expected not in triggered
    for text in (triggered, quiet):
        assert "undetermined" in text and "fitness-rule-3" in text
        for version in VERSIONS:
            assert version in text
        for base in FOUR:
            assert base in text  # the four matched bases are named, with the reason they have no label here
        assert "no label" in text or "has no label" in text or "undefined" in text
        assert "M2" in text  # the committed label of the real pooled network is quoted beside the simulated ones
    assert "1 of the 30" in triggered or "1 of 30" in triggered or "in 1 of" in triggered  # the count that triggered it
    for word in ("proves", "confirms", "never produces", "cannot produce", "ruled out"):
        assert word not in quiet, word  # counts only when not triggered: nothing about what aging can or cannot produce


def test_note_says_what_the_networks_are():
    """The note names both limitations of the aging networks (separable curve on the estimator's own bins; the first-second reading of a step)."""
    text = render(hand_table({v: ten("M1") for v in VERSIONS}, {v: ten("M2") for v in VERSIONS}), caveats={"step_lag": STEP_SENTENCE})
    assert "one curve for every degree" in text
    assert "same 12 age bins" in text
    assert STEP_SENTENCE in text and "first second of a batch" not in text
    assert "undetermined" in text


# ---------------------------------------------------------------- the simulator step in the note (plan 07-22)
STEP_LAG_NO_SWARM = ("4.5% to 5.4% in age bin 0", "0.8% to 1.0% in age bin 1")       # 0.045 and 0.008, joint setting x 1.2
STEP_SENTENCE = "Networks grown for a hand note carry the shift of the youngest age bins that the recovery check measures at the default step."
SEPARABLE = "Their aging is separable (one curve for every degree)"
KEPT = ("These networks were grown at the simulator's default step and the check was not rerun at the finer step, so whether the shift changes any "
        "label has not been tested. The labels are reported as the rule gives them, and the limit on an aging curve that differs by degree stands.")
OLD_KEPT = "These are limits of the test, not reasons to read the labels differently."


def test_rule_note_step_sentence(runs):
    """aging_rule.md holds the step-lag sentence, with numbers of numbers_aging_recovery.csv, in place of the fixed sentence on the first second
    of a batch; the separable-aging sentence before it stays and the closing sentences say that the step was not tested."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "aging_rule.md").read_text(encoding="utf-8")
    step = next(p for p in text.split("\n\n") if p.startswith(SEPARABLE))
    assert "Networks grown for " in step and all(part in step for part in STEP_LAG_NO_SWARM), step[-700:]
    assert "the 12-step curve at the simulator's default step" in step and "exact in-batch draws" in step
    assert step.index("same 12 age bins") < step.index("Networks grown for ") < step.index(KEPT) and step.rstrip().endswith(KEPT)
    for gone in ("first second of a batch", "the simulator reads the age of a step curve", "does not come back exactly", OLD_KEPT):
        assert gone not in text, gone
    assert text.count("Networks grown for ") == 1 and text.count(KEPT) == 1
    for no_size in ("shifts the label", "does not change", "changes no label", "would not"):
        assert no_size not in step, no_size  # no direction and no size is guessed for the effect


def test_rule_render_note_caveats_keyword():
    """render_note takes the step sentence through a keyword caveats (default none): without it the text is the one of the code before without
    the fixed sentence on the first second of a batch, with it the sentence stands in that place and nothing else moves."""
    import inspect
    import aging_rule
    assert "caveats" in inspect.signature(aging_rule.render_note).parameters
    table = hand_table({v: ten("M1") for v in VERSIONS}, {v: ten("M2") for v in VERSIONS})
    plain = render(table)
    given = render(table, caveats={"step_lag": STEP_SENTENCE})
    assert STEP_SENTENCE not in plain and KEPT in plain and SEPARABLE in plain and "first second of a batch" not in plain
    assert given.count(STEP_SENTENCE) == 1 and given.replace(" " + STEP_SENTENCE, "") == plain


def test_rule_tables_unchanged(runs):
    """Other numbers behind the step sentence change the note and no byte of the two tables (the sentence enters render_note only)."""
    for done in (runs.first, runs.other):
        assert done.returncode == 0, done.stderr
    for name in OUTPUTS[:2]:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res_other / "rq2" / name).read_bytes(), name
    mine = (runs.res1 / "rq2" / "aging_rule.md").read_text(encoding="utf-8").split("\n\n")
    other = (runs.res_other / "rq2" / "aging_rule.md").read_text(encoding="utf-8").split("\n\n")
    assert mine != other and "20.0% to 24.0% in age bin 0" in "\n\n".join(other)
    assert [p for p in mine if "Networks grown for" not in p] == [p for p in other if "Networks grown for" not in p]


def test_rule_needs_step_inputs(runs):
    """A numbers_aging_recovery.csv without the default-step names stops the stage with exit 1 before any task, names the file and writes nothing."""
    assert runs.nostep.returncode == 1, runs.nostep.stderr
    assert "numbers_aging_recovery.csv" in runs.nostep.stderr and "default_step" in runs.nostep.stderr
    assert "done in" not in runs.nostep.stdout  # no network was grown
    assert not [p for p in runs.res_nostep.rglob("*") if p.name in OUTPUTS]


def test_note_quotes_the_real_label_unchanged():
    """The label of the real pooled network is the committed one, per version, beside the simulated labels."""
    text = render(hand_table({v: ten("M1") for v in VERSIONS}, {v: ten("M2") for v in VERSIONS}),
                  {"full": "M2", "no_swarm": "M1", "quant_collapsed": "undetermined"})
    row = [line for line in text.splitlines() if line.startswith("| no_swarm | pop_aging")]
    assert row and row[0].rstrip(" |").endswith("M1")


def test_rule_untouched():
    """The stage imports classify and thresholds_for from fitness_rule and builds no threshold, rule table or label of its own."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == "fitness_rule"}
    assert {"classify", "thresholds_for", "read_rule", "check_rule"} <= used
    assert not used & {"build_thresholds", "rule_frame", "write_rule", "null_edge", "PASS_SHARE", "MARGIN_SD"}, sorted(used)
    assigned = {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)}
    assert not [name for name in assigned if name.upper().startswith(("T_", "THRESHOLD"))], assigned
    assert ast.get_docstring(tree) and 'STAGE = "aging_rule"' in STAGE.read_text(encoding="utf-8")
    assert any(line.startswith("Run:") for line in ast.get_docstring(tree).splitlines())


def test_verdict_labels_are_those_of_the_rule():
    """aging_verdict.LABELS is the label set of fitness-rule-3: the four classes and undetermined."""
    from rq2lib import aging_verdict, fitness_rule
    assert set(aging_verdict.LABELS) == set(fitness_rule.LABELS.values()) | {fitness_rule.UNDETERMINED}
    assert aging_verdict.UNDETERMINED == fitness_rule.UNDETERMINED
