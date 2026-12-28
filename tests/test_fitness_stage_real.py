"""Checks of the committed real-data fitness outputs (marked `data`; FIT-01 to FIT-04; D-05 to D-08, D-18 to D-20), plan 06-09.

rq2_growth/fitness.py is tested on a fixture in tests/test_fitness_stage.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the three versions carry the five readings and none is provisional, that the pooled label is one of the rule's labels with
a finite shuffle control over 200 shuffles, that the per-node table keeps only nodes with at least 10 hits and agrees with the family
rows, that the pooled FE beta is the Phase 5 statistic, that every row carries the md5 of the committed rule, null, group table and
kernel params it used, that the Phase 8 parameter files read back, that the note carries no preliminary label, and that the committed rule applied
to the committed pooled signals returns the committed label and cause. It asserts no particular label: the label is whatever the
approved rule returned (D-08). No number is quoted here.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_fitness_stage_real.py -m data -q
"""
import functools
import hashlib
import re
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
READINGS = ("pooled", "Llama", "Mistral", "Qwen", "Gemma")
FAMILIES = READINGS[1:]
LABELS = ("M0", "M1", "fitness_only", "M2", "undetermined")  # the rule's label set, undetermined included (U-5)
N_SHUFFLES = 200
PARAM_GROUPS = {"Llama", "Mistral", "Qwen", "Gemma", "pooled"}
SIGNALS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle_p95")


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def blob(path):
    """Bytes of a repo path as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD."""
    return blob(f"results/rq2/{name}")


def frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


def floats(series):
    """A text column as floats; an empty cell is NaN."""
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


def md5(data):
    return hashlib.md5(data).hexdigest()


def pooled_row(version):
    table = frame(f"fitness_{version}.csv")
    row = table[table["reading"] == "pooled"]
    assert len(row) == 1, version
    return row.iloc[0]


# ---------------------------------------------------------------- tests
def test_fitness_complete():
    """Per version the five readings once each, none provisional, 1,000 replicates, and a pooled label from the rule's label set."""
    for version in load.VERSIONS:
        table = frame(f"fitness_{version}.csv")
        assert list(table["reading"]) == list(READINGS), version
        assert set(table["version"]) == {version}
        assert set(table["provisional"]) == {"False"}, version
        assert set(table["reps"]) == {"1000"}, version
        assert list(table["role"]) == ["pooled"] + ["family"] * 4, version
        pooled = table[table["reading"] == "pooled"].iloc[0]
        assert pooled["label"] in LABELS, (version, pooled["label"])
        assert pooled["rule_cause"] in ("", "signals_disagree", "not_finite"), version
        assert (pooled["label"] == "undetermined") == (pooled["rule_cause"] != ""), version
        assert pooled["rule_reason"], version
        families = table[table["reading"].isin(FAMILIES)]
        assert (families["label"] == "").all(), version  # family readings carry no label (thresholds are calibrated on the pooled one)
    assert len(frame("numbers_fitness.csv")) > 0


def test_pooled_shuffle_control():
    """Every pooled row has a finite gain_shuffle_p95 over 200 shuffles (the control the rule reads) and finite phi and gain."""
    for version in load.VERSIONS:
        row = pooled_row(version)
        assert np.isfinite(float(row["gain_shuffle_p95"])), version
        assert int(row["n_shuffles"]) == N_SHUFFLES, version
        for column in ("phi", "gain", "sd_log_eta", "kernel_beta_lo", "fe_beta"):
            assert np.isfinite(float(row[column])), (version, column)


def test_nodes_min_hits_real():
    """FIT-04: every committed per-node row has at least 10 hits; the per-version count is the sum of n_selected of the family rows."""
    for version in load.VERSIONS:
        nodes = frame(f"fitness_nodes_{version}.csv")
        assert len(nodes) > 0, version
        assert (nodes["n_hits"].astype(int) >= 10).all(), version
        table = frame(f"fitness_{version}.csv")
        families = table[table["reading"].isin(FAMILIES)]
        assert len(nodes) == int(families["n_selected"].astype(int).sum()), version
        assert set(nodes["family"]) <= set(FAMILIES), version


def test_null_counts_are_usable_seeds():
    """The null seeds behind every rank p are the ones with a value: the counts equal the committed null's finite rows, and each rank p
    follows from them (WR-02)."""
    null = frame("fitness_null.csv")
    for version in load.VERSIONS:
        for row in frame(f"fitness_{version}.csv").to_dict("records"):
            part = null[(null["version"] == version) & (null["reading"] == row["reading"])]
            assert int(row["n_null_seeds"]) == len(part) == 20
            for signal in ("phi", "gain"):
                finite = int((part[signal] != "").sum())
                assert int(row[f"{signal}_null_finite"]) == finite, (version, row["reading"], signal)
                assert (row[f"{signal}_rank_p"] == "") == (finite == 0), (version, row["reading"], signal)
            if row["phi_rank_p"]:
                below, finite = int(row["phi_null_below"]), int(row["phi_null_finite"])
                assert float(row["phi_rank_p"]) == pytest.approx((1 + finite - below) / (1 + finite), rel=1e-6)


def test_note_never_counts_unusable_seeds():
    """No sentence of the committed note reads a rank against null seeds that gave no value (WR-02)."""
    text = committed("fitness.md").decode("utf-8")
    assert "usable null seeds" in text and "no usable null seed (0 of 20)" in text
    assert not re.search(r"above (\d+) of 20 null seeds", text)


def test_fe_beta_matches_phase5():
    """The pooled FE beta of each version equals the Phase 5 pooled, all-parents, family-window FE beta to 1e-6 relative."""
    fe = frame("kernel_fe.csv")
    for version in load.VERSIONS:
        rows = fe[(fe["version"] == version) & (fe["group"] == "pooled") & (fe["series"] == "all") & (fe["window"] == "family")]
        assert len(rows) == 1, version
        want = float(rows["fe_beta"].iloc[0])
        got = float(pooled_row(version)["fe_beta"])
        assert got == pytest.approx(want, rel=1e-6), (version, got, want)


def test_md5_stamps():
    """Every row carries the committed rule's version and the md5 of the committed rule, null, group table and kernel params."""
    rule = frame("fitness_rule.csv")
    assert len(set(rule["rule_version"])) == 1
    rule_version = rule["rule_version"].iloc[0]
    want = {
        "rule_md5": md5(committed("fitness_rule.csv")),
        "null_md5": md5(committed("fitness_null.csv")),
        "groups_md5": md5(blob("rq2_growth/external/groups.parquet")),
    }
    assert set(rule["null_md5"]) == {want["null_md5"]}
    for version in load.VERSIONS:
        table = frame(f"fitness_{version}.csv")
        assert set(table["rule_version"]) == {rule_version}, version
        for column, value in want.items():
            assert set(table[column]) == {value}, (version, column)
        assert set(table["params_md5"]) == {md5(committed(f"params_{version}.csv"))}, version


def test_params_files_read(tmp_path):
    """read_fitness_params on the committed bytes gives the five groups of each version (Phase 8 contract)."""
    from rq2lib import fitness_params

    for version in load.VERSIONS:
        path = tmp_path / f"fitness_params_{version}.csv"
        path.write_bytes(committed(f"fitness_params_{version}.csv"))
        got = fitness_params.read_fitness_params(version, path=path)
        assert set(got["group"]) == PARAM_GROUPS, version
        assert len(got) == len(PARAM_GROUPS), version


def test_note_has_no_preliminary_label():
    """The generated note carries no preliminary label: the checkpoint-2 pack it pointed to is final."""
    assert "preliminary" not in committed("fitness.md").decode("utf-8").lower()


def test_committed_label_follows_the_committed_rule(tmp_path):
    """fitness_rule.classify on the committed pooled signals and the committed thresholds gives the committed label and cause back."""
    from rq2lib import fitness_rule

    path = tmp_path / "fitness_rule.csv"
    path.write_bytes(committed("fitness_rule.csv"))
    rule = fitness_rule.read_rule(path)
    fitness_rule.check_rule(rule)
    for version in load.VERSIONS:
        row = pooled_row(version)
        signals = {name: float(row[name]) if row[name] != "" else float("nan") for name in SIGNALS}
        got = fitness_rule.classify(signals, fitness_rule.thresholds_for(rule, version))
        assert got["label"] == row["label"], (version, got["label"], row["label"])
        assert got["cause"] == row["rule_cause"], (version, got["cause"], row["rule_cause"])
