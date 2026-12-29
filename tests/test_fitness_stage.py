"""Tests for the real-data fitness stage rq2_growth/fitness.py on the generated four-family dataset (FIT-01 to FIT-04; D-01 to D-08,
D-19, D-20; plan 06-08, fitness-rule-3).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files, a frozen official list),
the stage inputs of the D-08 order (a small null, a passing rule table tied to it, a stub group table) and copies the results folder
several times. The stage runs in subprocesses from a folder that is neither the repo root nor rq2_growth/, always with HFG_DATA and
HFG_RESULTS at the fixture and with --rule, --groups and --null given explicitly, so no run can fall back to a real file: a no_swarm
run (1 worker, --provisional, 20 replicates), the same run in a results folder without the rule table (the preflight refuses, exit
4), the subset run without --provisional (exit 2), a 2-worker repeat, two runs whose rule table or params file is edited so that the pooled label is
undetermined (cause signals disagree, cause not finite), and a run that reads the hold-out test from the shuffle p95 only. The tests
read the written files. The numbers are fixture numbers, a wiring check; D-08: no real fitness number is computed by this plan, the
first real run is after the user has seen the rule (plan 06-09). Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_stage.py
"""
import ast
import importlib.util
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
READINGS = ("pooled", "Llama", "Mistral", "Qwen", "Gemma")
FAMILIES = READINGS[1:]
MODEL_LABELS = ("M0", "M1", "fitness_only", "M2", "undetermined")
REPS = 20
N_SHUFFLES = 200
TABLE_COLUMNS = [
    "version", "reading", "role", "kernel_group", "a", "beta", "k_trunc", "n_pool", "n_hits", "n_selected", "node_share", "hit_share",
    "sd_log_eta", "phi", "phi_converged", "phi_dedupe", "dedupe_kernel_beta", "n_multi_family", "n_cohorts", "n_merged_cohorts",
    "share_above_ktrunc", "pre_a", "pre_beta", "n_pre_hits", "n_post_hits", "gain", "gain_lo", "gain_hi", "gain_shuffle",
    "gain_shuffle_p95", "n_shuffles", "gain_dedupe", "n_null_seeds", "phi_null_finite", "phi_null_p97_5", "phi_null_max", "phi_ratio",
    "phi_rank_p", "phi_null_below", "sd_null_max", "sd_rank_p", "gain_null_finite", "gain_null_max", "gain_rank_p", "kernel_beta",
    "kernel_beta_lo", "fe_a", "fe_beta", "fe_converged", "label", "pa", "fitness", "rule_cause", "rule_reason", "rule_version",
    "rule_md5", "params_md5", "groups_md5", "null_md5", "reps", "provisional"]
POOLED_ONLY = ("kernel_beta", "kernel_beta_lo", "fe_a", "fe_beta", "fe_converged", "label", "pa", "fitness", "rule_cause", "rule_reason")
NODE_COLUMNS = ["id", "family", "entry_month", "n_hits", "expected", "eta", "eta_shrunk", "share_above_ktrunc"]
COHORT_COLUMNS = ["family", "month_first", "month_last", "n_nodes", "n_with_hit", "hits", "expected", "ratio", "merged"]
VERSION = "no_swarm"
HELD_OUT = ("pooled", "Mistral")  # the readings of the fixture that have hits after the cutoff (the other families have none)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(folder / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def output_names(version=VERSION):
    return (f"fitness_{version}.csv", f"fitness_nodes_{version}.csv", f"fitness_cohorts_{version}.csv", f"fitness_params_{version}.csv")


ALL_OUTPUTS = output_names() + ("numbers_fitness.csv", "fitness.md", "fitness_eta_ccdf.png", "fitness_holdout.png")


def edited_rule(folder, **values):
    """Rewrite folder/rq2/fitness_rule.csv with the given threshold values for every version (everything else unchanged)."""
    path = folder / "rq2" / "fitness_rule.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name, value in values.items():
        frame.loc[frame["threshold"] == name, "value"] = repr(float(value))
    frame.to_csv(path, index=False, lineterminator="\n")


def without_beta_lo(folder):
    """Blank the interval limit beta_lo of the primary row of params_no_swarm.csv in folder (the no-fitness branch reads it)."""
    path = folder / "rq2" / f"params_{VERSION}.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[frame["is_primary"] == "True", "beta_lo"] = ""
    frame.to_csv(path, index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build everything and run the stage in the fixture's own folders (never the real ones)."""
    base = tmp_path_factory.mktemp("fitness_stage")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    names = ("res1", "res2", "res3", "res4", "res5", "res6", "res7")
    folders = {}
    for name in names:
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res3"] / "rq2" / "fitness_rule.csv").unlink()
    edited_rule(folders["res5"], phi=1e-9, gain=1e9)    # phi test yes, hold-out test no: the signals disagree
    edited_rule(folders["res6"], phi=1e9, gain=1e9)     # both tests no: PA is read from the lower limit of the kernel beta interval
    without_beta_lo(folders["res6"])                     # ... which is missing: a needed signal is not finite
    edited_rule(folders["res7"], phi=1e-9, gain=-1e9)   # the hold-out test then rests on the shuffle p95 alone

    def run(folder, *extra, workers=1):
        res = folders[folder]
        paths = ("--rule", res / "rq2" / "fitness_rule.csv", "--groups", external / "groups.parquet", "--null", res / "rq2" / "fitness_null.csv")
        return fitness_fixture.run(STAGE, "--versions", VERSION, "--reps", REPS, *paths, "--max-workers", workers, *extra,
                                   data=data, results=res, cwd=base / "elsewhere")

    out = {"first": run("res1", "--provisional"), "second": run("res2", "--provisional", workers=2), "norule": run("res3", "--provisional"), "third": run("res4"),
           "disagree": run("res5", "--provisional"), "notfinite": run("res6", "--provisional"), "p95only": run("res7", "--provisional")}
    return SimpleNamespace(base=base, data=data, external=external, expected=expected, inputs=inputs, before=before,
                           after=listing(REPO_RESULTS), run=run, folders=folders, **folders, **out)


# ---------------------------------------------------------------- refusal and exit codes
def test_fitness_refused_without_rule(runs):
    """Without fitness_rule.csv the stage exits 4, names the rule table, and writes none of its files."""
    assert runs.norule.returncode == 4, runs.norule.stderr
    assert "fitness_rule" in runs.norule.stderr
    written = {p.name for p in (runs.res3 / "rq2").iterdir()}
    for name in output_names() + ("numbers_fitness.csv", "fitness.md", "fitness_eta_ccdf.png", "fitness_holdout.png"):
        assert name not in written, name


def test_fitness_needs_provisional(runs):
    """The subset run without --provisional exits 2 and writes none of the stage files."""
    assert runs.third.returncode == 2, runs.third.stderr
    assert "--provisional" in runs.third.stderr
    written = {p.name for p in (runs.res4 / "rq2").iterdir()}
    for name in output_names() + ("numbers_fitness.csv", "fitness.md"):
        assert name not in written, name


# ---------------------------------------------------------------- the main table
def test_fitness_tables(runs):
    """Five rows for no_swarm (pooled, then the four families), finite phi and sd log eta everywhere, a finite gain with gain_lo <= gain
    <= gain_hi wherever the reading has held-out hits, rank p on the fixture null's 1/3 grid, and a label from the rule's label set on
    the pooled row only. (The fixture's families are small: only Mistral has hits after the cutoff besides the pooled reading, so the
    gain of Llama, Qwen and Gemma is NaN there; see HELD_OUT.)"""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, f"fitness_{VERSION}")
    assert list(table.columns) == TABLE_COLUMNS
    assert list(table["reading"]) == list(READINGS) and set(table["version"]) == {VERSION}
    assert list(table["role"]) == ["pooled"] + ["family"] * 4
    assert set(table["provisional"]) == {"True"} and set(table["reps"]) == {str(REPS)}
    for column in ("phi", "sd_log_eta"):
        assert np.isfinite(table[column].astype(float)).all(), column
    assert (table["phi"].astype(float) >= 1e-6).all()
    ranked = table[table["phi_rank_p"] != ""]  # a family reading has a rank p only where the fixture null has a finite family row
    assert "pooled" in set(ranked["reading"]) and len(ranked) >= 2
    for column in ("phi_ratio", "phi_rank_p", "sd_rank_p", "phi_null_max", "sd_null_max"):
        assert np.isfinite(ranked[column].astype(float)).all(), column
    assert (ranked["phi_ratio"].astype(float) > 0).all()
    held = table[table["reading"].isin(HELD_OUT)]
    assert (held["n_post_hits"].astype(int) > 0).all()
    for column in ("gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_dedupe", "gain_rank_p"):
        assert np.isfinite(held[column].astype(float)).all(), column
    gain, lo, hi = (held[c].astype(float) for c in ("gain", "gain_lo", "gain_hi"))
    assert ((lo <= gain) & (gain <= hi)).all()
    empty = table[~table["reading"].isin(HELD_OUT)]
    assert (empty["n_post_hits"].astype(int) == 0).all() and (empty["gain"] == "").all()  # no held-out hit: no gain, never a made-up one
    seeds = 2  # the fixture null: two seeds, so the rank p sits on the grid 1/3, 2/3, 1
    assert set(table["n_null_seeds"]) == {str(seeds)}
    for column in ("phi_rank_p", "sd_rank_p", "gain_rank_p"):
        values = pd.to_numeric(table[column].replace("", np.nan)).dropna()
        assert np.isin(np.round(values * (1 + seeds), 6), [1.0, 2.0, 3.0]).all(), column
    pooled, families = table.iloc[0], table.iloc[1:]
    assert pooled["label"] in MODEL_LABELS and pooled["rule_version"] == "fitness-rule-3"
    for column in POOLED_ONLY:
        assert (families[column] == "").all(), column
    for column in ("rule_md5", "params_md5", "groups_md5", "null_md5"):
        assert len(set(table[column])) == 1 and len(table[column].iloc[0]) == 32, column
    assert table["null_md5"].iloc[0] == runs.inputs["null_md5"]
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_shuffle_p95_column(runs):
    """gain_shuffle_p95 is written next to the single draw for every reading with held-out hits, from 200 shuffles, and the pooled label
    is read from it."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, f"fitness_{VERSION}").set_index("reading")
    held = table.loc[list(HELD_OUT)]
    assert np.isfinite(held["gain_shuffle_p95"].astype(float)).all()
    assert set(held["n_shuffles"]) == {str(N_SHUFFLES)}
    assert (held["gain_shuffle_p95"] != held["gain_shuffle"]).all()  # the percentile of 200 draws is not the single draw
    rest = table.drop(index=list(HELD_OUT))
    assert (rest["gain_shuffle_p95"] == "").all() and set(rest["n_shuffles"]) == {"0"}  # nothing to score: no p95, never a made-up one
    # T_phi tiny (phi test yes) and T_gain very low: the hold-out test is then "gain > shuffle p95" alone, so the label is undetermined
    # exactly when the gain does not beat its p95 (and read from p95, not from the single draw)
    assert runs.p95only.returncode == 0, runs.p95only.stderr
    row = read(runs.res7, f"fitness_{VERSION}").iloc[0]
    beats = float(row["gain"]) > float(row["gain_shuffle_p95"])
    assert (row["label"] != "undetermined") == beats, (row["label"], row["gain"], row["gain_shuffle_p95"], row["gain_shuffle"])
    assert row["rule_cause"] == ("" if beats else "signals_disagree")
    assert f"shuffle p95 {float(row['gain_shuffle_p95']):.4g}" in row["rule_reason"]


def test_pooled_label_follows_the_rule(runs):
    """The pooled label, the cause and the reason are what rule.classify returns for the pooled row's own signals."""
    from rq2lib import fitness_rule
    assert runs.first.returncode == 0, runs.first.stderr
    row = read(runs.res1, f"fitness_{VERSION}").iloc[0]
    rule = fitness_rule.read_rule(runs.res1 / "rq2" / "fitness_rule.csv")
    signals = {"kernel_beta": float(row["kernel_beta"]), "kernel_beta_lo": float(row["kernel_beta_lo"]), "fe_beta": float(row["fe_beta"]),
               "phi": float(row["phi"]), "gain": float(row["gain"]), "gain_shuffle_p95": float(row["gain_shuffle_p95"])}
    want = fitness_rule.classify(signals, fitness_rule.thresholds_for(rule, VERSION))
    assert (row["label"], row["rule_cause"], row["rule_reason"]) == (want["label"], want["cause"], want["reason"])


# ---------------------------------------------------------------- undetermined labels reach every output unchanged
def pooled_row(folder):
    return read(folder, f"fitness_{VERSION}").iloc[0]


def number(folder, name, family=""):
    numbers = read(folder, "numbers_fitness")
    rows = numbers[(numbers["version"] == VERSION) & (numbers["family"] == family) & (numbers["name"] == name)]
    assert len(rows) == 1, (name, family, len(rows))
    return rows["value"].iloc[0]


def test_undetermined_signals_disagree(runs):
    """Phi test yes, hold-out test no: the pooled label stays undetermined in the table, with the cause signals disagree, no PA and no
    fitness read, and the reason as the rule returned it (the numbers file and the note are checked in test_undetermined_reaches_outputs)."""
    assert runs.disagree.returncode == 0, runs.disagree.stderr
    row = pooled_row(runs.res5)
    assert row["label"] == "undetermined" and row["rule_cause"] == "signals_disagree"
    assert row["pa"] == "" and row["fitness"] == ""
    assert row["rule_reason"].startswith("signals disagree:")


def test_undetermined_not_finite(runs):
    """A needed signal that is not finite: the pooled label stays undetermined in the table with the cause not finite and no PA read."""
    assert runs.notfinite.returncode == 0, runs.notfinite.stderr
    row = pooled_row(runs.res6)
    assert row["label"] == "undetermined" and row["rule_cause"] == "not_finite"
    assert "kernel_beta_lo is not finite" in row["rule_reason"]
    assert row["pa"] == ""  # PA could not be read


# ---------------------------------------------------------------- per-node and cohort files
def test_nodes_min_hits(runs):
    """Every per-node row has n_hits >= 10 and the row count is the sum of n_selected of the four family rows (FIT-04)."""
    assert runs.first.returncode == 0, runs.first.stderr
    nodes = read(runs.res1, f"fitness_nodes_{VERSION}")
    table = read(runs.res1, f"fitness_{VERSION}")
    assert list(nodes.columns) == NODE_COLUMNS
    assert len(nodes) > 0 and (nodes["n_hits"].astype(int) >= 10).all()
    assert len(nodes) == int(table[table["role"] == "family"]["n_selected"].astype(int).sum())
    assert list(dict.fromkeys(nodes["family"])) == [f for f in FAMILIES if f in set(nodes["family"])]  # params.FAMILIES order
    assert not nodes.duplicated(["id"]).any()  # a node is read once, in one family
    assert nodes["entry_month"].str.fullmatch(r"\d{4}-\d{2}").all()
    assert "id" not in read(runs.res1, f"fitness_cohorts_{VERSION}").columns  # no other file holds a per-node column
    assert "id" not in table.columns


def test_cohorts_listed(runs):
    """Every family's cohorts are listed with their merged flag, and n_cohorts of the main table matches."""
    assert runs.first.returncode == 0, runs.first.stderr
    cohorts = read(runs.res1, f"fitness_cohorts_{VERSION}")
    table = read(runs.res1, f"fitness_{VERSION}").set_index("reading")
    assert list(cohorts.columns) == COHORT_COLUMNS and set(cohorts["family"]) == set(FAMILIES)
    assert set(cohorts["merged"]) <= {"True", "False"}
    for family in FAMILIES:
        part = cohorts[cohorts["family"] == family]
        assert len(part) == int(table.loc[family, "n_cohorts"]) > 0
        assert int((part["merged"] == "True").sum()) == int(table.loc[family, "n_merged_cohorts"])
        assert (part["month_first"] <= part["month_last"]).all()
    assert int(table.loc["pooled", "n_cohorts"]) == int(table.loc[list(FAMILIES), "n_cohorts"].astype(int).sum())


def test_family_rows_use_family_kernel(runs):
    """Each family row's a and beta equal the headline row of that family in the fixture's params file."""
    assert runs.first.returncode == 0, runs.first.stderr
    frame = read(runs.res1, f"params_{VERSION}")
    table = read(runs.res1, f"fitness_{VERSION}").set_index("reading")
    for family in FAMILIES:
        row = frame[(frame["group"] == family) & (frame["series"] == "all") & (frame["fit"] == "headline") & (frame["window"] == "family")]
        assert len(row) == 1
        assert float(table.loc[family, "a"]) == pytest.approx(float(row["a"].iloc[0]))
        assert float(table.loc[family, "beta"]) == pytest.approx(float(row["beta"].iloc[0]))
        assert table.loc[family, "kernel_group"] == family


def test_pooled_kernel_interval(runs):
    """The pooled row's kernel_beta and kernel_beta_lo equal the primary row's beta and beta_lo (the Phase 5 interval)."""
    assert runs.first.returncode == 0, runs.first.stderr
    frame = read(runs.res1, f"params_{VERSION}")
    primary = frame[frame["is_primary"] == "True"]
    assert len(primary) == 1
    pooled = read(runs.res1, f"fitness_{VERSION}").iloc[0]
    assert float(pooled["kernel_beta"]) == pytest.approx(float(primary["beta"].iloc[0]))
    assert float(pooled["kernel_beta_lo"]) == pytest.approx(float(primary["beta_lo"].iloc[0]))
    assert float(pooled["a"]) == pytest.approx(float(primary["a"].iloc[0]))
    assert np.isfinite(float(pooled["fe_beta"]))


# ---------------------------------------------------------------- the stage never reads the official flag
def test_stage_never_official():
    """An ast walk of rq2_growth/fitness.py finds no official import and no name official_flags, series_mask or read_official (FIT-01)."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names} | {alias.asname or "" for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or ""} | {alias.name for alias in node.names} | {alias.asname or "" for alias in node.names}
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    assert not [n for n in names if "official" in n.lower()], sorted(n for n in names if "official" in n.lower())
    assert not names & {"official_flags", "series_mask", "read_official"}


# ================================================================ plan 06-08 task 2: the Phase 8 file, the numbers, the note, the figures
def numbers_of(folder):
    return read(folder, "numbers_fitness")


def test_fitness_params_written(runs):
    """fitness_params_no_swarm.csv reads back through read_fitness_params with the five groups, phi equal to the main table's phi per
    reading, the counts of the table and the md5 stamps filled; it holds no per-node column."""
    from rq2lib import fitness_params
    assert runs.first.returncode == 0, runs.first.stderr
    frame = fitness_params.read_fitness_params(VERSION, runs.res1 / "rq2" / f"fitness_params_{VERSION}.csv")
    table = read(runs.res1, f"fitness_{VERSION}").set_index("reading")
    assert list(frame["group"]) == ["Llama", "Mistral", "Qwen", "Gemma", "pooled"] and set(frame["version"]) == {VERSION}
    for row in frame.to_dict("records"):
        mine = table.loc[row["group"]]
        assert row["phi"] == pytest.approx(float(mine["phi"]))
        assert (row["a"], row["beta"]) == (pytest.approx(float(mine["a"])), pytest.approx(float(mine["beta"])))
        assert (int(row["n_pool"]), int(row["n_hits"]), int(row["n_selected"])) == (int(mine["n_pool"]), int(mine["n_hits"]), int(mine["n_selected"]))
        assert row["hit_coverage"] == pytest.approx(float(mine["hit_share"])) and row["sd_log_eta_selected"] == pytest.approx(float(mine["sd_log_eta"]))
        assert row["kernel_fit"] == "headline" and row["rule_version"] == "fitness-rule-3" and bool(row["provisional"])
        assert row["kernel_params_md5"] == mine["params_md5"] and row["groups_md5"] == mine["groups_md5"]
        assert len(row["kernel_params_md5"]) == 32 and len(row["groups_md5"]) == 32 and row["cutoff"] == "2026-05-01T00:00:00Z"
        want = mine["phi_null_max"]
        assert (np.isnan(row["phi_null_max"]) if want == "" else row["phi_null_max"] == pytest.approx(float(want)))
    assert not {"id", "eta"} & set(frame.columns)


def test_numbers_file(runs):
    """numbers_fitness.csv has stage fitness, the four thresholds and the pooled label code for no_swarm, and phi_rank_p per reading."""
    assert runs.first.returncode == 0, runs.first.stderr
    numbers = numbers_of(runs.res1)
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"] and set(numbers["stage"]) == {"fitness"}
    table = read(runs.res1, f"fitness_{VERSION}").set_index("reading")
    rule = pd.read_csv(runs.res1 / "rq2" / "fitness_rule.csv", dtype=str, keep_default_na=False)
    rule = rule[rule["version"] == VERSION].set_index("threshold")["value"]
    for name in ("phi", "gain", "kernel_beta", "fe_beta"):
        assert float(number(runs.res1, f"threshold_{name}")) == pytest.approx(float(rule[name]))
    code = {"M0": "0", "M1": "1", "fitness_only": "2", "M2": "3", "undetermined": "-1"}
    assert number(runs.res1, "label_code") == code[table.loc["pooled", "label"]]
    assert number(runs.res1, "rule_cause") in ("none", "signals_disagree", "not_finite")
    for reading in READINGS:
        for name in ("n_selected", "hit_share", "sd_log_eta", "phi", "phi_ratio", "phi_rank_p", "gain", "gain_lo", "gain_hi", "gain_shuffle",
                     "gain_shuffle_p95", "gain_rank_p", "phi_dedupe", "gain_dedupe", "n_multi_family"):
            assert number(runs.res1, name, reading) == table.loc[reading, name], (reading, name)
    for name, want in (("reps", str(REPS)), ("provisional", "True"), ("n_shuffles_default", str(N_SHUFFLES)), ("rule_version", "fitness-rule-3")):
        rows = numbers[(numbers["version"] == "") & (numbers["name"] == name)]
        assert len(rows) == 1 and rows["value"].iloc[0] == want, name


def test_undetermined_reaches_outputs(runs):
    """An undetermined pooled row reaches the numbers file (code -1, the cause) and the note unchanged, for both causes. For signals
    disagree the note says in plain words that the two fitness signals disagree and reads neither fitness nor preferential attachment."""
    assert runs.disagree.returncode == 0 and runs.notfinite.returncode == 0
    for folder, cause in ((runs.res5, "signals_disagree"), (runs.res6, "not_finite")):
        row = pooled_row(folder)
        assert row["label"] == "undetermined" and row["rule_cause"] == cause
        assert number(folder, "label_code") == "-1" and number(folder, "rule_cause") == cause
        text = (folder / "rq2" / "fitness.md").read_text(encoding="utf-8")
        low = text.lower()
        assert row["rule_reason"] in text  # the reason as the rule returned it, with both tests and their numbers
        assert "undetermined" in low
        for label in ("m0", "m1", "m2", "fitness_only"):
            assert f"label {label}" not in low and f"label: {label}" not in low and f"label `{label}`" not in low, label
    low = (runs.res5 / "rq2" / "fitness.md").read_text(encoding="utf-8").lower()
    assert "the two fitness signals disagree" in low and "neither fitness nor preferential attachment" in low
    low = (runs.res6 / "rq2" / "fitness.md").read_text(encoding="utf-8").lower()
    assert "the two fitness signals disagree" not in low and "not finite" in low


def stage_module():
    """The stage imported from its file (its name is also that of rq2lib.fitness); main is not run."""
    spec = importlib.util.spec_from_file_location("fitness_stage_under_test", STAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_null_counts_usable_seeds():
    """A null seed without a value (no kernel fit for that family in the simulated network) is counted as a row and not as a usable
    seed, and 'above k of n' is read against the usable seeds (WR-02 of the Phase 6 review)."""
    stage, nan = stage_module(), float("nan")
    null = pd.DataFrame({"reading": ["some"] * 4 + ["none"] * 2, "phi": [0.1, nan, 0.3, nan, nan, nan],
                         "sd_log_eta": [0.1, nan, 0.3, nan, nan, nan], "gain": [nan, nan, 0.2, nan, nan, nan]})
    observed = {"phi": 0.2, "sd_log_eta": 0.2, "gain": 0.1}
    some = stage.null_columns(null, "some", observed)
    assert (some["n_null_seeds"], some["phi_null_finite"], some["phi_null_below"], some["gain_null_finite"]) == (4, 2, 1, 1)
    assert some["phi_rank_p"] == pytest.approx(2 / 3) and some["gain_rank_p"] == pytest.approx(1.0)
    assert stage.rank_text(some, "phi").startswith("rank p 0.667, above 1 of 2 usable null seeds")
    assert stage.rank_text(some, "gain") == "rank p 1 (1 usable null seed)"
    none = stage.null_columns(null, "none", observed)
    assert (none["n_null_seeds"], none["phi_null_finite"], none["gain_null_finite"]) == (2, 0, 0)
    for which in ("phi", "gain"):
        assert stage.rank_text(none, which) == "no usable null seed (0 of 2)"
    assert stage.rank_text(stage.null_columns(null, "absent", observed), "phi") == "no null row"


def test_note_hit_counts_and_order(runs):
    """The hold-out table says that its first count is the hits of the pre-cutoff fit (k up to k_trunc only), not all hits before the
    cutoff (WR-01); the note does not say that no real number had been seen before the rule (D-18)."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness.md").read_text(encoding="utf-8")
    assert "hits before / after the cutoff" not in text
    assert "| reading | hits in the pre-cutoff fit / held-out hits |" in text
    assert "do not add up to all hits" in text and "up to the truncation degree" in text
    assert "before any real fitness number" not in text and "before the first real fitness run" in text and "D-18" in text


def test_note_wording(runs):
    """The note and the two figure captions carry no preliminary label; the note names phi as overdispersion beyond the kernel, gives the
    10-hit threshold with the coverage per family, states 'necessary, not sufficient', marks the dedupe and per-family null rows secondary,
    reports the rank p as above k of n null seeds with the ratio to the null maximum, marks the 95th percentile as the control the rule
    reads, points the four matched bases to fitness_sensitivity.md and fitness_groups.md with no due date or plan number in that section,
    and uses none of the forbidden claims."""
    from rq2lib import fitness_params, fitness_rule
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness.md").read_text(encoding="utf-8")
    low, lines = text.lower(), text.splitlines()
    table = read(runs.res1, f"fitness_{VERSION}")
    stage = importlib.import_module("fitness")
    assert "preliminary" not in low and fitness_params.PHI_LABEL in text
    assert "preliminary" not in (stage.CCDF_CAPTION + stage.HOLDOUT_CAPTION).lower()
    assert "at least 10 hits" in low
    for row in table[table["role"] == "family"].to_dict("records"):  # the coverage of every family: its nodes and its share of the hits
        assert any(row["reading"] in line and f"{int(row['n_selected']):,}" in line and f"{float(row['hit_share']):.1%}" in line
                   for line in lines), row["reading"]
    assert "necessary, not sufficient" in low and "consistent with" in low and "not separable" in low
    assert any("secondary" in line.lower() and "dedupe" in line.lower() for line in lines)
    assert any("secondary" in line.lower() and "per-family null" in line.lower() for line in lines)
    assert re.search(r"above \d+ of 2 usable null seeds", low) and "null maximum" in low
    assert "95th percentile" in low and "the control the rule uses" in low
    assert fitness_rule.RULE_TEXT in text and "fitness-rule-3" in text and "amended twice" in low
    bases = text.split("## Matched base models", 1)[1].split("\n## ", 1)[0]
    for label in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert label in bases, label
    assert "fitness_sensitivity.md" in bases and "fitness_groups.md" in bases
    assert "Thu 17 Dec" not in text and not re.search(r"\bdue\b|\bDec\b|\b\d\d-\d\d\b", bases)
    assert "multi-family" in low and "merged cohorts" in low
    assert f"label {table.iloc[0]['label']}" in text or f"`{table.iloc[0]['label']}`" in text
    for word in ("proves", "causes", "ground truth", "the variance of fitness"):
        assert word not in low, word


def test_figures_and_bytes(runs):
    """Both figures exist as PNG files, and every output is byte-identical between --max-workers 1 and 2."""
    assert runs.first.returncode == 0 and runs.second.returncode == 0, runs.second.stderr
    for name in ALL_OUTPUTS:
        first, second = (runs.res1 / "rq2" / name), (runs.res2 / "rq2" / name)
        assert first.is_file() and first.stat().st_size > 0, name
        assert first.read_bytes() == second.read_bytes(), name
    for name in ("fitness_eta_ccdf.png", "fitness_holdout.png"):
        assert (runs.res1 / "rq2" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
