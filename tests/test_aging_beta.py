"""Tests of the beta check of the two Phase 8 aging candidates (AGE-01; D-14, D-15), plan 07-08: the hit-or-miss rule first, the stage after it.

D-14 asks whether the two candidates that Phase 8 will use (M3: beta = 1 with the measured aging and the D-05 fitness spread; and the
joint fit with its beta) give the measured beta back when they are grown on the observed arrivals and read with the estimators of the
real network. The rule that says hit or miss is fixed here, before any network of the real run exists: the real value lies inside the
range of the ten simulated values (smallest to largest), or it does not. No argument of the stage may move a parameter after a miss.
The expected values below are written independently of rq2_growth/aging_beta.py.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_beta.py
"""
import ast
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import hubs_fixture
import test_params
from sim_helpers import bursty_schedule
from test_aging_caveats import write_aging, write_recovery
from test_aging_fitness import make_row
from test_aging_params import make_rows

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_beta.py"
AGING = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"
VERSION = "no_swarm"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
OUTPUTS = ("aging_beta.csv", "numbers_aging_beta.csv", "aging_beta.md")
CANDIDATES = ("M3", "joint", "joint_spread")
MEASURES = ("beta_no_age", "beta_with_age", "beta_joint")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
COLUMNS = ["version", "candidate", "seed", "a", "beta", "sigma", "sigma_source", "m3_without_fitness", "beta_no_age", "beta_with_age",
           "beta_joint", "converged_no_age", "converged_with_age", "converged_joint", "fit_notes", "aging_point_id", "provisional"]
# the sentence the plan fixes for a candidate called M3 that has no fitness (written here, not imported)
M3_SENTENCE = ("On {versions} the fitness spread measured with aging is too small to plant, so the network called M3 here is popularity "
               "with aging; it is not the M3 of Phase 8, which needs a fitness spread.")


def rv(value, lo, hi):
    """A real value as the stage hands it to the note: {value, lo, hi}."""
    return {"value": value, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- the rule (before any network)
@pytest.mark.parametrize("real, simulated, outcome, code, gap", [
    (1.00, [0.9, 1.1, 1.0], "hit", 0, 0.0),                       # inside
    (1.10, [0.9, 1.1, 1.0], "hit", 0, 0.0),                       # on the largest value: inside the range
    (0.90, [0.9, 1.1, 1.0], "hit", 0, 0.0),                       # on the smallest
    (1.50, [0.9, 1.1, 1.0], "miss_low", -1, 0.4),                 # every simulated value below the real one
    (0.50, [0.9, 1.1, 1.0], "miss_high", 1, -0.4),               # every simulated value above the real one
    (1.00, [np.nan, 0.9, 1.1, np.nan], "hit", 0, 0.0),            # a NaN measure is counted out, not read as a value
])
def test_compare_rule(real, simulated, outcome, code, gap):
    """The rule: hit when min <= real <= max, miss_low when all simulated values are below the real one, miss_high when all above."""
    import aging_beta
    got = aging_beta.compare(real, simulated)
    assert got["outcome"] == outcome and got["code"] == code
    assert got["gap"] == pytest.approx(gap, abs=1e-12)  # real minus the nearer end of the range, 0 for a hit
    valid = [v for v in simulated if np.isfinite(v)]
    assert got["n_valid"] == len(valid) and got["n_nan"] == len(simulated) - len(valid)
    assert (got["min"], got["max"]) == (min(valid), max(valid)) and got["median"] == pytest.approx(float(np.median(valid)))


def test_compare_counts_out_nan_and_refuses_a_bad_real():
    """No finite simulated value is its own outcome (code 2, never a hit); a real value that is not finite is an error."""
    import aging_beta
    got = aging_beta.compare(1.0, [np.nan, np.nan])
    assert got["outcome"] == "no_estimate" and got["code"] == 2 and got["n_valid"] == 0 and got["n_nan"] == 2
    assert np.isnan(got["median"]) and np.isnan(got["gap"])
    assert aging_beta.OUTCOME_CODES == {"hit": 0, "miss_high": 1, "miss_low": -1, "no_estimate": 2}
    with pytest.raises(ValueError):
        aging_beta.compare(float("nan"), [1.0, 1.1])


def test_no_tuning_arguments():
    """The parser has exactly --versions, --seeds, --max-workers and --provisional: nothing that could move a beta, a, sigma or curve (D-14)."""
    import aging_beta
    parser = aging_beta.build_parser()
    options = sorted(opt for action in parser._actions for opt in action.option_strings if opt not in ("-h", "--help"))
    assert options == ["--max-workers", "--provisional", "--seeds", "--versions"]
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "add_argument"]
    assert len(calls) == 4  # no second parser, no hidden option in a helper
    assert aging_beta.SEEDS == tuple(range(601, 611))
    assert ast.get_docstring(tree) and 'STAGE = "aging_beta"' in STAGE.read_text(encoding="utf-8")
    assert any(line.startswith("Run:") for line in ast.get_docstring(tree).splitlines())


# ---------------------------------------------------------------- the candidates
def put_spread(beta1_phi, joint_phi):
    """aging_fitness.csv (in the folder HFG_RESULTS names now) with a pooled row per kernel fit and the given phi."""
    from rq2lib import aging_fitness
    aging_fitness.write_spread(aging_fitness.spread_frame([make_row(VERSION, "pooled", "beta1", phi=beta1_phi),
                                                            make_row(VERSION, "pooled", "joint", phi=joint_phi)]))


@pytest.fixture
def small_results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder with an aging parameter file of the fixture version and a plantable spread for both fits."""
    from rq2lib import aging_params
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    aging_params.write_aging_params(aging_params.aging_params_frame(make_rows(VERSION)), VERSION)
    put_spread(0.09, 0.16)
    return tmp_path


def sigma_of(phi):
    return float(np.sqrt(np.log(1.0 + phi)))  # the lognormal sigma of an NB2 phi, written here


def test_candidates_planted(small_results):
    """M3 has beta exactly 1 and the D-05 sigma of the beta = 1 row, joint the joint beta and no eta, joint_spread the joint row with its own sigma."""
    import aging_beta
    from rq2lib import aging_sim
    schedule = bursty_schedule(500, n_roots=5, months=12, burst_share=0.2)
    specs, dropped = aging_beta.plan_candidates(VERSION)
    assert [s["candidate"] for s in specs] == list(CANDIDATES) and dropped == []
    beta1, joint = aging_sim.aging_point(VERSION, "beta1"), aging_sim.aging_point(VERSION, "joint")
    net, info = aging_beta.grow_network(schedule, VERSION, "M3", 601)
    assert net.meta["beta"] == 1.0 and net.meta["rule"] == "M3" and net.meta["a"] == beta1["a"] and net.meta["aging"] == beta1["spec"]
    assert net.meta["eta"] == ("lognormal", pytest.approx(sigma_of(0.09)))
    assert info["sigma"] == pytest.approx(sigma_of(0.09)) and info["sigma_source"] == "aging_fitness" and info["m3_without_fitness"] is False
    net, info = aging_beta.grow_network(schedule, VERSION, "joint", 601)
    assert net.meta["eta"] is None and "eta" not in net.nodes.columns and net.meta["beta"] == joint["beta"] == 1.26
    assert net.meta["a"] == joint["a"] and net.meta["aging"] == joint["spec"]
    assert info["sigma"] is None and info["sigma_source"] == "none" and info["aging_point_id"] == joint["point_id"]
    net, info = aging_beta.grow_network(schedule, VERSION, "joint_spread", 601)
    assert net.meta["eta"] == ("lognormal", pytest.approx(sigma_of(0.16))) and net.meta["beta"] == joint["beta"]
    assert info["sigma"] == pytest.approx(sigma_of(0.16)) and info["m3_without_fitness"] is False
    again, _ = aging_beta.grow_network(schedule, VERSION, "M3", 601)
    other, _ = aging_beta.grow_network(schedule, VERSION, "M3", 602)
    first, _ = aging_beta.grow_network(schedule, VERSION, "M3", 601)
    np.testing.assert_array_equal(again.parent, first.parent)  # the stream is ("aging_beta", version, candidate, seed)
    assert not np.array_equal(other.parent, first.parent)
    with pytest.raises(ValueError):
        aging_beta.grow_network(schedule, VERSION, "pop_only", 601)


def test_unplantable_spread_is_flagged_and_dropped(small_results):
    """A spread too small to plant leaves M3 without eta and flags it (no fallback); joint_spread is left out, and the rule is the module's own."""
    import aging_beta
    schedule = bursty_schedule(500, n_roots=5, months=12, burst_share=0.2)
    put_spread(0.001, 0.16)  # sigma 0.032 < 0.05 on the beta = 1 row only
    specs, dropped = aging_beta.plan_candidates(VERSION)
    assert [s["candidate"] for s in specs] == list(CANDIDATES) and dropped == []
    net, info = aging_beta.grow_network(schedule, VERSION, "M3", 601)
    assert net.meta["eta"] is None and net.meta["beta"] == 1.0 and "eta" not in net.nodes.columns
    assert info["sigma"] is None and info["sigma_source"] == "none" and info["m3_without_fitness"] is True
    put_spread(0.001, 0.001)  # both too small: M3 flagged and joint_spread dropped with a note line
    specs, dropped = aging_beta.plan_candidates(VERSION)
    assert [s["candidate"] for s in specs] == ["M3", "joint"] and dropped == ["joint_spread"]
    assert [s["m3_without_fitness"] for s in specs] == [True, False]


# ---------------------------------------------------------------- the real values
def hand_params(extra=()):
    """A params_{version}.csv-like frame with decoys: the selector must pick the primary pooled row and each base's base_25m headline row."""
    rows = [test_params.make_row(group="pooled", series="all", fit="headline", window="family", beta=1.01, beta_lo=0.92, beta_hi=1.09,
                                 is_primary=True)]
    rows += [test_params.make_row(group="pooled", series="community", fit="headline", window="family", beta=7.0),
             test_params.make_row(group="pooled", series="all", fit="all_k", window="family", beta=8.0)]
    for i, label in enumerate(BASES):
        rows += [test_params.make_row(group="base:" + label, series="all", fit="headline", window="base_25m", beta=0.5 + 0.1 * i,
                                      beta_lo=0.1 + 0.1 * i, beta_hi=0.9 + 0.1 * i),
                 test_params.make_row(group="base:" + label, series="all", fit="headline", window="lifetime", beta=9.0)]
    return [r for r in rows + list(extra)]


def hand_age_fits(extra=(), pooled=(1.26, 1.19, 1.33)):
    """A kernel_age_fits_{version}.csv-like frame (the columns the stage reads) with the rows the selector must not read."""
    def row(group, series, window, fit, beta, lo, hi, delayed=0.01):
        return {"version": VERSION, "group": group, "series": series, "window": window, "fit": fit, "beta": beta, "beta_lo": lo,
                "beta_hi": hi, "delayed_hit_share": delayed, "fit_note": ""}
    rows = [row("pooled", "all", "family", "conditioned", *pooled), row("pooled", "community", "family", "conditioned", 6.0, 1, 2),
            row("pooled", "all", "family", "age_bin:0-30d", 5.0, 1, 2), row("pooled", "all", "family", "age_bin:30-90d", 5.5, 1, 2)]
    for i, label in enumerate(BASES):
        rows += [row("base:" + label, "all", "base_25m", "conditioned", 1.1 + 0.2 * i, 0.4 + 0.1 * i, 1.8 + 0.1 * i, 0.02 * (i + 1)),
                 row("base:" + label, "all", "base_25m", "age_bin:0-30d", 9.0, 1, 2),
                 row("base:" + label, "community", "base_25m", "conditioned", 9.5, 1, 2)]
    return pd.DataFrame(rows + list(extra))


def put_real_files(results_dir, version=VERSION, age_extra=(), params_extra=()):
    """Write the hand params and kernel_age_fits files of a version under results_dir/rq2 (params through its writer)."""
    from rq2lib import params
    os.environ["HFG_RESULTS"] = str(results_dir)
    rows = [{**r, "version": version} for r in hand_params(params_extra)]
    params.write_params(params.params_frame(rows), version)
    frame = hand_age_fits(age_extra)
    frame["version"] = version
    frame.to_csv(Path(results_dir) / "rq2" / f"kernel_age_fits_{version}.csv", index=False, lineterminator="\n")


def test_real_row_selector(small_results):
    """The selector returns the pooled/all/family/conditioned row and each base's all/base_25m/conditioned row, and the headline rows of params; a missing or doubled row raises."""
    import aging_beta
    put_real_files(small_results)
    real = aging_beta.real_values(VERSION)
    assert real["pooled"]["beta_no_age"] == rv(1.01, 0.92, 1.09) and real["pooled"]["beta_with_age"] == rv(1.26, 1.19, 1.33)
    joint = real["pooled"]["beta_joint"]  # the joint row of the aging parameter file (make_rows: beta 1.26, limits 1.1 and 1.4)
    assert (joint["value"], joint["lo"], joint["hi"]) == (1.26, 1.1, 1.4)
    for i, label in enumerate(BASES):
        base = real["bases"][label]
        assert base["beta_no_age"] == pytest.approx(rv(0.5 + 0.1 * i, 0.1 + 0.1 * i, 0.9 + 0.1 * i))
        assert base["beta_with_age"] == pytest.approx(rv(1.1 + 0.2 * i, 0.4 + 0.1 * i, 1.8 + 0.1 * i))
        assert base["delayed_share"] == pytest.approx(0.02 * (i + 1))
    where = aging_beta.real_where("beta_with_age")
    assert where == {"group": "pooled", "series": "all", "window": "family", "fit": "conditioned"}
    assert aging_beta.real_where("beta_no_age", BASES[0]) == {"group": "base:" + BASES[0], "series": "all", "fit": "headline",
                                                              "window": "base_25m"}
    assert aging_beta.real_where("beta_with_age", BASES[3]) == {"group": "base:" + BASES[3], "series": "all", "window": "base_25m",
                                                                "fit": "conditioned"}
    frame = hand_age_fits().astype(str)
    assert aging_beta.select_real(frame, where)["beta"] == "1.26"
    with pytest.raises(ValueError, match="exactly one"):
        aging_beta.select_real(frame[frame["fit"] != "conditioned"], where)  # missing
    with pytest.raises(ValueError, match="exactly one"):
        aging_beta.select_real(pd.concat([frame, frame.iloc[[0]]]), where)  # doubled
    put_real_files(small_results, age_extra=[{"version": VERSION, "group": "pooled", "series": "all", "window": "family",
                                              "fit": "conditioned", "beta": 3.0, "beta_lo": 1, "beta_hi": 2, "delayed_hit_share": 0.0,
                                              "fit_note": ""}])
    with pytest.raises(ValueError, match="exactly one"):
        aging_beta.real_values(VERSION)


def test_base_rows(small_results):
    """Each of the four bases has the real beta without and with age and its limits; the note names them, shows n/a in the simulated cells and says why."""
    import aging_beta
    put_real_files(small_results)
    real = {VERSION: aging_beta.real_values(VERSION)}
    assert sorted(real[VERSION]["bases"]) == sorted(BASES)
    real[VERSION]["bases"][BASES[3]]["beta_with_age"] = rv(4.0, 1.51, 4.0)  # a beta on the upper bound of the fitted range
    table = hand_table([VERSION])
    text = aging_beta.render_note(table, real, 10, False)
    section = text.split("## The matched base models")[1].split("\n## ")[0]
    for label in BASES:
        assert label in section
    assert "n/a" in section and "carries no matched-base subtrees" in section
    assert "edge of the fitted range" in section
    assert "aging_groups.csv" in section  # their joint beta is read there (plan 07-13)
    rows = [line for line in section.splitlines() if line.startswith("| " + VERSION)]
    assert len(rows) == 4 and all(line.count("n/a") >= 1 for line in rows)


# ---------------------------------------------------------------- the two caveat sentences (plan 07-22: the degree cut and the simulator step)
CUT_NO_SWARM = "2,051 children on `no_swarm`, holding 86.7% of the edges of the dated parents"      # k_trunc 2051, hit share 0.86650844
STEP_LAG_NO_SWARM = ("4.5% to 5.4% in age bin 0", "0.8% to 1.0% in age bin 1")       # 0.045 and 0.008, joint setting x 1.2
CUT_SENTENCE = "The aging curve behind a hand note is fitted only at or below a cut and extrapolated above it."
STEP_SENTENCE = "Networks grown for a hand note carry the shift of the youngest age bins that the recovery check measures at the default step."
KEPT = ("These networks were grown at the simulator's default step and the check was not rerun at the finer step, so whether the shift is behind "
        "any of the misses has not been tested. Hit or miss is reported as the rule gives it.")
OLD_KEPT = "This changes no outcome above: hit or miss stays as the rule gives it."


def paragraphs_of(folder):
    return (folder / "rq2" / "aging_beta.md").read_text(encoding="utf-8").split("\n\n")


def test_beta_note_sentences(runs):
    """aging_beta.md holds the degree-cut sentence right after the description of the joint fit and the step-lag sentence where the fixed
    sentence on the first second of a batch was; the closing sentences say that the step was not tested."""
    assert runs.first.returncode == 0, runs.first.stderr
    paragraphs = paragraphs_of(runs.res1)
    where = next(i for i, p in enumerate(paragraphs) if "- beta of the joint fit:" in p)
    cut = paragraphs[where + 1]
    assert cut.startswith("The aging curve behind ") and CUT_NO_SWARM in cut, cut[:300]
    assert "applied above the cut, where it was not fitted" in cut and "extrapolated for the largest hubs" in cut
    assert sum(p.startswith("The aging curve behind ") for p in paragraphs) == 1
    step = next(p for p in paragraphs if p.startswith("Each network is grown by load.simulate"))
    assert "Networks grown for " in step and all(part in step for part in STEP_LAG_NO_SWARM), step[-700:]
    assert "the 12-step curve at the simulator's default step" in step and "exact in-batch draws" in step
    assert step.index("Their aging is separable") < step.index("Networks grown for ") < step.index(KEPT)
    assert step.rstrip().endswith(KEPT)
    text = "\n\n".join(paragraphs)
    for gone in ("first second of a batch", "the simulator reads the age of a step curve", "does not come back exactly", OLD_KEPT):
        assert gone not in text, gone
    assert text.count("Networks grown for ") == 1 and text.count(KEPT) == 1
    for no_size in ("shifts the", "changes no", "does not change", "would not"):
        assert no_size not in step, no_size  # no direction and no size is guessed for the effect


def test_beta_render_note_caveats_keyword():
    """render_note takes the two sentences through a keyword caveats (default none): without it the text is the one of the code before without
    the fixed sentence on the first second of a batch, with it the cut sentence is its own paragraph and the step sentence takes that place."""
    import inspect
    import aging_beta
    assert "caveats" in inspect.signature(aging_beta.render_note).parameters
    table, real = hand_table(), hand_real()
    plain = aging_beta.render_note(table, real, 10, False)
    both = aging_beta.render_note(table, real, 10, False, caveats={"cut": CUT_SENTENCE, "step_lag": STEP_SENTENCE})
    assert CUT_SENTENCE not in plain and STEP_SENTENCE not in plain and KEPT in plain and "first second of a batch" not in plain
    assert both.count(CUT_SENTENCE) == 1 and both.count(STEP_SENTENCE) == 1
    assert both.replace("\n\n" + CUT_SENTENCE, "").replace(" " + STEP_SENTENCE, "") == plain
    only_cut = aging_beta.render_note(table, real, 10, False, caveats={"cut": CUT_SENTENCE})
    assert only_cut.replace("\n\n" + CUT_SENTENCE, "") == plain


def test_beta_tables_unchanged(runs):
    """Other numbers behind the two sentences change the note and no byte of the two tables (the sentences enter render_note only)."""
    for done in (runs.first, runs.other):
        assert done.returncode == 0, done.stderr
    for name in OUTPUTS[:2]:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res_other / "rq2" / name).read_bytes(), name
    mine, other = paragraphs_of(runs.res1), paragraphs_of(runs.res_other)
    assert mine != other and "20.0% to 24.0% in age bin 0" in "\n\n".join(other)
    assert [p for p in mine if "Networks grown for" not in p] == [p for p in other if "Networks grown for" not in p]


def test_beta_needs_caveat_inputs(runs):
    """A numbers_aging_recovery.csv without the default-step names, or no numbers_aging.csv, stops the stage with exit 1 before any task, names
    the file and writes nothing."""
    for done, folder, name in ((runs.nostep, runs.res_nostep, "numbers_aging_recovery.csv"), (runs.nocut, runs.res_nocut, "numbers_aging.csv")):
        assert done.returncode == 1, (name, done.stderr)
        assert name in done.stderr, done.stderr
        assert "done in" not in done.stdout, name  # no network was grown
        assert not [p for p in folder.rglob("*") if p.name in OUTPUTS], name
    assert "default_step" in runs.nostep.stderr


# ---------------------------------------------------------------- the note
def hand_rows(versions=VERSIONS, flagged=(), candidates=CANDIDATES):
    """Hand rows of the stage: ten seeds per version and candidate; beta with age 1.0 to 1.10 (median 1.04), without age 0.2 less, joint 0.25 more."""
    rows = []
    sims = [1.0, 1.02, 1.04, 1.06, 1.08, 1.10, 1.0, 1.02, 1.04, 1.06]  # median 1.04, range 1.0 to 1.10
    for version in versions:
        for candidate in candidates:
            for i, seed in enumerate(range(601, 611)):
                rows.append({"version": version, "candidate": candidate, "seed": seed, "a": 0.9, "beta": 1.0 if candidate == "M3" else 1.26,
                             "sigma": None if candidate == "joint" or (candidate == "M3" and version in flagged) else 0.42,
                             "sigma_source": "none" if candidate == "joint" or (candidate == "M3" and version in flagged) else "aging_fitness",
                             "m3_without_fitness": bool(candidate == "M3" and version in flagged),
                             "beta_no_age": sims[i] - 0.2, "beta_with_age": sims[i],
                             "beta_joint": sims[i] + 0.25, "converged_no_age": True, "converged_with_age": True, "converged_joint": True,
                             "fit_notes": "", "aging_point_id": "c" * 32})
    return rows


def hand_table(versions=VERSIONS, **kw):
    import aging_beta
    return aging_beta.table_frame(hand_rows(versions, **kw), provisional=False)


def hand_real(versions=VERSIONS):
    """Real values: no age 0.84 (inside the hand range 0.8 to 0.9, a hit), with age 1.26 (above every hand value, a miss), joint 1.31 (inside 1.25 to 1.35, a hit)."""
    out = {}
    for version in versions:
        out[version] = {"pooled": {"beta_no_age": rv(0.84, 0.75, 0.9), "beta_with_age": rv(1.26, 1.19, 1.33), "beta_joint": rv(1.31, 1.25, 1.37)},
                        "bases": {label: {"beta_no_age": rv(0.8 + 0.1 * i, 0.4, 1.4), "beta_with_age": rv(1.1 + 0.1 * i, 0.6, 1.7),
                                          "delayed_share": 0.01 * (i + 1)} for i, label in enumerate(BASES)}}
    return out


def first_paragraph(text):
    return text.split("\n\n")[0]


def test_miss_is_reported():
    """A miss is named in the first paragraph with the version, the candidate, the real value, the simulated median and the word 'misses'."""
    import aging_beta
    table = hand_table(["no_swarm"], candidates=("M3", "joint"))
    text = aging_beta.render_note(table, hand_real(["no_swarm"]), 10, False)
    head = first_paragraph(text)
    assert "misses" in head and "no_swarm" in head and "M3" in head
    assert "1.26" in head and "1.04" in head  # the real beta with age, and the median of the ten simulated values
    assert "hit" in head or "inside" in head  # the hits are named as well
    assert not re.search(r"\b(explains|reproduces the network)\b", text)  # it reproduces or misses beta, nothing more
    assert "range" in text and "not a confidence interval" in text  # a hit is a range of ten values, said so


def test_miss_exits_zero_and_is_the_first_paragraph_of_the_fixture(runs):
    """In the fixture run the real values are far above every simulated value: the stage exits 0 and the note's first paragraph says misses."""
    assert runs.first.returncode == 0, runs.first.stderr
    head = first_paragraph((runs.res1 / "rq2" / "aging_beta.md").read_text(encoding="utf-8"))
    assert "misses" in head and "no_swarm" in head


def test_m3_without_fitness_is_said():
    """When an M3 row is flagged the first paragraph holds the fixed sentence with the version named; without a flag the sentence is absent."""
    import aging_beta
    one = aging_beta.render_note(hand_table(flagged=("no_swarm",)), hand_real(), 10, False)
    assert M3_SENTENCE.format(versions="no_swarm") in first_paragraph(one)
    two = aging_beta.render_note(hand_table(flagged=("full", "no_swarm")), hand_real(), 10, False)
    assert M3_SENTENCE.format(versions="full and no_swarm") in first_paragraph(two)
    three = aging_beta.render_note(hand_table(flagged=VERSIONS), hand_real(), 10, False)
    assert M3_SENTENCE.format(versions="full, no_swarm and quant_collapsed") in first_paragraph(three)
    none = aging_beta.render_note(hand_table(), hand_real(), 10, False)
    assert "is popularity with aging" not in none and "too small to plant" not in none.split("## ")[0]
    assert aging_beta.M3_WITHOUT_FITNESS == M3_SENTENCE


def test_note_says_what_it_is():
    """The note names the three measures, the limit of the simulated aging, the held-out declaration and quotes no scratch figure of the discussion."""
    import aging_beta
    from rq2lib import heldout
    text = aging_beta.render_note(hand_table(), hand_real(), 10, False, caveats={"step_lag": STEP_SENTENCE})
    for measure_words in ("without age", "with age", "joint fit"):
        assert measure_words in text
    assert STEP_SENTENCE in text and "first second of a batch" not in text
    assert heldout.HELD_OUT_DECLARATION in text
    assert "only beta" in text.lower()
    assert "0.5 and 0.75" not in text.replace(heldout.HELD_OUT_DECLARATION, "")  # D-16: no figure of the discussion outside the declaration
    for version in VERSIONS:
        assert version in text


# ---------------------------------------------------------------- the estimators on a network
def test_estimators_match_the_committed_ones(small_results):
    """On a grown fixture network the stage's three betas equal the library's own: fitness_sim's headline refit, kernel_age's conditioned row and agefit's joint fit."""
    import aging_beta
    import kernel_age
    from rq2lib import agefit, agekernel, bootstrap, events, exposure, fitness_sim, stagekit
    schedule = bursty_schedule(4000, n_roots=5, months=24, burst_share=0.2)
    net, _ = aging_beta.grow_network(schedule, VERSION, "M3", 601)
    got = aging_beta.measure_network(net, VERSION, "test:M3:601")
    assert set(got) >= {"beta_no_age", "beta_with_age", "beta_joint", "converged_no_age", "converged_with_age", "converged_joint", "fit_notes"}
    assert np.isfinite([got["beta_no_age"], got["beta_with_age"], got["beta_joint"]]).all(), got
    start, stop = events.family_window(net)
    # without age: the pooled truncated headline refit as fitness_sim reads a simulated network
    signals = fitness_sim.reading_signals(fitness_sim.prepare(net, VERSION, "other-key"), cutoff=None, dedupe=False)
    assert got["beta_no_age"] == pytest.approx(signals["kernel_beta"], rel=1e-9)
    # with age: kernel_age's own conditioned row (no node mask, no month mask), through its age_unit
    months, bounds = exposure.month_bounds(start, stop)
    rep = events.replay(net, start, stop)
    ages = agekernel.age_pieces(net, rep, bounds, months)
    ctx = bootstrap.net_context(net, rep, bounds, months, VERSION, "pooled4", pieces=ages)
    spec = {"reps_sens": 1, "n_null": 0, "stamps": {"official_md5": "", "provisional": True}}
    done = kernel_age.age_unit(ctx, rep["delayed"], None, None, VERSION, "pooled", "all", "family", spec)
    conditioned = [r for r in done["rows"] if r["fit"] == "conditioned"][0]
    assert got["beta_with_age"] == pytest.approx(conditioned["beta"], rel=1e-9)
    # joint: the 12-bin fit on the dated parents (agefit, as rq2_growth/aging.py reads the real network)
    ctx12, ages12 = agefit.age_context(net, rep, bounds, months, VERSION, "pooled4")
    rd = agefit.age_row(ctx12, ages12, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    point = agefit.fit(agefit.prepare(rd, ages12["n_bins"]), beta=None)
    assert got["beta_joint"] == pytest.approx(point["beta"], rel=1e-9) and got["converged_joint"] == bool(point["converged"])


# ---------------------------------------------------------------- the stage on the fixture
def listing(folder):
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(Path(folder) / "rq2" / name, dtype=str, keep_default_na=False)


STAGE_ARGS = ("--versions", VERSION, "--seeds", 2, "--provisional")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and the inputs (aging parameter file by aging.py on the fixture, a plantable and an unplantable spread, real files far above any simulated beta), then run the stage."""
    import shutil
    from rq2lib import aging_fitness
    base = tmp_path_factory.mktemp("aging_beta")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    made = fitness_fixture.run(AGING, "--versions", VERSION, "--reps", 0, "--seeds", 0, "--provisional", data=data, results=results, cwd=elsewhere)
    assert made.returncode == 0, made.stderr
    saved = os.environ.get("HFG_RESULTS")
    try:
        os.environ["HFG_RESULTS"] = str(results)
        aging_fitness.write_spread(aging_fitness.spread_frame([make_row(VERSION, "pooled", "beta1", phi=0.09),
                                                                make_row(VERSION, "pooled", "joint", phi=0.16)]))
        # real files: every real beta well above the betas of the simulated fixture networks, so every comparison is a miss
        far = {"beta_no_age": 3.0, "beta_with_age": 3.2}
        rows = [test_params.make_row(group="pooled", series="all", fit="headline", window="family", beta=far["beta_no_age"], beta_lo=2.8,
                                     beta_hi=3.3, is_primary=True)]
        rows += [test_params.make_row(group="base:" + label, series="all", fit="headline", window="base_25m", beta=0.5 + 0.1 * i,
                                      beta_lo=0.1, beta_hi=0.9) for i, label in enumerate(BASES)]
        from rq2lib import params
        params.write_params(params.params_frame([{**r, "version": VERSION} for r in rows]), VERSION)
        ages = hand_age_fits(pooled=(far["beta_with_age"], 3.0, 3.4)).assign(version=VERSION)
        ages.to_csv(Path(results) / "rq2" / f"kernel_age_fits_{VERSION}.csv", index=False, lineterminator="\n")
        write_aging(Path(results) / "rq2")      # the numbers files the note reads for its two caveat sentences (the names of plan 07-19)
        write_recovery(Path(results) / "rq2")
        folders = {name: base / name for name in ("res1", "res_twin", "res_small", "res_refused", "res_other", "res_nostep", "res_nocut")}
        for folder in folders.values():
            shutil.copytree(results, folder)
        write_recovery(folders["res_other"] / "rq2", bins={"no_swarm": (0.2, 0.3)})   # other numbers behind the sentences
        write_recovery(folders["res_nostep"] / "rq2", drop="default_step")            # the file as the first recovery run wrote it
        (folders["res_nocut"] / "rq2" / "numbers_aging.csv").unlink()
        os.environ["HFG_RESULTS"] = str(folders["res_small"])
        aging_fitness.write_spread(aging_fitness.spread_frame([make_row(VERSION, "pooled", "beta1", phi=0.001),
                                                                make_row(VERSION, "pooled", "joint", phi=0.001)]))
    finally:
        if saved is None:
            os.environ.pop("HFG_RESULTS", None)
        else:
            os.environ["HFG_RESULTS"] = saved
    out = {}
    for key, folder, extra in (("first", "res1", STAGE_ARGS + ("--max-workers", 1)), ("twin", "res_twin", STAGE_ARGS + ("--max-workers", 2)),
                               ("small", "res_small", STAGE_ARGS), ("refused", "res_refused", STAGE_ARGS[:-1]),
                               ("other", "res_other", STAGE_ARGS), ("nostep", "res_nostep", STAGE_ARGS), ("nocut", "res_nocut", STAGE_ARGS)):
        out[key] = fitness_fixture.run(STAGE, *extra, data=data, results=folders[folder], cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, before=before, after=listing(REPO_RESULTS), **folders, **out)


def test_stage_fixture(runs):
    """The provisional run exits 0 and writes the three outputs, three measures on every network, two seeds per candidate; the subset without --provisional exits 2."""
    assert runs.first.returncode == 0, runs.first.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).is_file(), name
    table = read(runs.res1, "aging_beta.csv")
    assert list(table.columns) == COLUMNS
    assert sorted(set(table["candidate"])) == sorted(CANDIDATES) and set(table["seed"]) == {"601", "602"} and len(table) == 6
    assert set(table["provisional"]) == {"True"} and (table["aging_point_id"].str.len() == 32).all()
    for measure in MEASURES:
        assert np.isfinite(table[measure].astype(float)).all(), measure
    m3 = table[table["candidate"] == "M3"]
    assert (m3["beta"].astype(float) == 1.0).all() and (m3["sigma_source"] == "aging_fitness").all() and (m3["m3_without_fitness"] == "False").all()
    assert (table[table["candidate"] == "joint"]["sigma"] == "").all()
    numbers = read(runs.res1, "numbers_aging_beta.csv")
    assert set(numbers["stage"]) == {"aging_beta"}
    for candidate in CANDIDATES:
        for measure in MEASURES:
            part = numbers[(numbers["family"] == candidate) & (numbers["series"] == measure)]
            assert {"real", "real_lo", "real_hi", "sim_median", "sim_min", "sim_max", "n_sim", "outcome"} <= set(part["name"]), (candidate, measure)
            assert part[part["name"] == "n_sim"]["value"].iloc[0] == "2"
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2
    assert runs.refused.returncode == 2 and "--provisional" in runs.refused.stderr
    assert not [p for p in runs.res_refused.rglob("*") if p.name in OUTPUTS]


def test_workers_do_not_change_the_bytes(runs):
    """--max-workers 1 and 2 give identical bytes in all three outputs."""
    assert runs.twin.returncode == 0, runs.twin.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res_twin / "rq2" / name).read_bytes(), name


def test_unplantable_spread_in_the_stage(runs):
    """With both spreads too small the stage grows M3 without fitness, flags the rows, leaves joint_spread out and says so in the first paragraph."""
    assert runs.small.returncode == 0, runs.small.stderr
    table = read(runs.res_small, "aging_beta.csv")
    assert sorted(set(table["candidate"])) == ["M3", "joint"]
    m3 = table[table["candidate"] == "M3"]
    assert (m3["m3_without_fitness"] == "True").all() and (m3["sigma"] == "").all() and (m3["sigma_source"] == "none").all()
    text = (runs.res_small / "rq2" / "aging_beta.md").read_text(encoding="utf-8")
    assert M3_SENTENCE.format(versions=VERSION) in first_paragraph(text)
    assert "joint_spread" in text and "left out" in text


def test_real_values_are_quoted(runs):
    """The real values of the numbers file equal the cells of the three files of the fixture, for the pooled network and the four bases."""
    numbers = read(runs.res1, "numbers_aging_beta.csv")

    def value(family, series, name):
        """The number as float; an empty cell (a limit the aging stage did not bootstrap in the fixture) is NaN."""
        part = numbers[(numbers["family"] == family) & (numbers["series"] == series) & (numbers["name"] == name)]
        assert len(part) == 1, (family, series, name)
        text = part["value"].iloc[0]
        return float("nan") if text == "" else float(text)

    def cell(frame, column):
        text = frame[column].iloc[0]
        return float("nan") if text == "" else float(text)

    params_file = read(runs.res1, f"params_{VERSION}.csv")
    ages = read(runs.res1, f"kernel_age_fits_{VERSION}.csv")
    joint = read(runs.res1, f"aging_params_{VERSION}.csv")
    pick = lambda frame, **where: frame[np.logical_and.reduce([frame[k] == v for k, v in where.items()])]
    sources = {("pooled", "beta_no_age"): pick(params_file, group="pooled", series="all", fit="headline", window="family"),
               ("pooled", "beta_with_age"): pick(ages, group="pooled", series="all", fit="conditioned", window="family"),
               ("pooled", "beta_joint"): pick(joint, group="pooled", fit="joint", bin="0")}
    for label in BASES:
        sources[("base:" + label, "beta_no_age")] = pick(params_file, group="base:" + label, series="all", fit="headline", window="base_25m")
        sources[("base:" + label, "beta_with_age")] = pick(ages, group="base:" + label, series="all", fit="conditioned", window="base_25m")
    for (group, measure), frame in sources.items():
        assert len(frame) == 1, (group, measure)
        for name, column in (("real", "beta"), ("real_lo", "beta_lo"), ("real_hi", "beta_hi")):
            family = group if group != "pooled" else None
            if family is not None:
                assert value(family, measure, name) == pytest.approx(cell(frame, column), rel=1e-7, nan_ok=True), (group, measure, name)
            else:  # the pooled values are repeated under every candidate
                for candidate in CANDIDATES:
                    assert value(candidate, measure, name) == pytest.approx(cell(frame, column), rel=1e-7, nan_ok=True), (candidate, measure, name)
    text = (runs.res1 / "rq2" / "aging_beta.md").read_text(encoding="utf-8")
    for label in BASES:
        assert label in text


def test_numbers_hold_no_held_out_name(runs):
    """No name of the numbers file holds a held-out statistic (D-15); the numbers file's names are beta, outcome and settings only."""
    from rq2lib import heldout
    numbers = read(runs.res1, "numbers_aging_beta.csv")
    for name in numbers["name"]:
        assert not any(part in name.lower() for part in heldout.FORBIDDEN_NAMES), name
    table = read(runs.res1, "aging_beta.csv")
    assert not [c for c in table.columns if any(part in c.lower() for part in heldout.FORBIDDEN_NAMES)]
