"""Tests for the real-data fitness stage rq2_growth/fitness.py on the generated four-family dataset (FIT-01 to FIT-04; D-01 to D-08,
D-19, D-20; plan 06-08, fitness-rule-3).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files, a frozen official list),
the stage inputs of the D-08 order (a small null, a passing rule table tied to it, a stub group table) and copies the results folder
several times. The stage runs in subprocesses from a folder that is neither the repo root nor rq2_growth/, always with HFG_DATA and
HFG_RESULTS at the fixture and with --rule, --groups and --null given explicitly, so no run can fall back to a real file: a no_swarm
run (1 worker, --provisional, 20 replicates), the same run in a results folder without the rule table (the preflight refuses, exit
4), the subset run without --provisional (exit 2), two runs whose rule table or params file is edited so that the pooled label is
undetermined (cause signals disagree, cause not finite), and a run that reads the hold-out test from the shuffle p95 only. The tests
read the written files. The numbers are fixture numbers, a wiring check; D-08: no real fitness number is computed by this plan, the
first real run is after the user has seen the rule (plan 06-09). Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_stage.py
"""
import ast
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
    "gain_shuffle_p95", "n_shuffles", "gain_dedupe", "n_null_seeds", "phi_null_p97_5", "phi_null_max", "phi_ratio", "phi_rank_p",
    "phi_null_below", "sd_null_max", "sd_rank_p", "gain_null_max", "gain_rank_p", "kernel_beta", "kernel_beta_lo", "fe_a", "fe_beta",
    "fe_converged", "label", "pa", "fitness", "rule_cause", "rule_reason", "rule_version", "rule_md5", "params_md5", "groups_md5",
    "null_md5", "reps", "provisional"]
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
    names = ("res1", "res3", "res4", "res5", "res6", "res7")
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

    out = {"first": run("res1", "--provisional"), "norule": run("res3", "--provisional"), "third": run("res4"),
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
