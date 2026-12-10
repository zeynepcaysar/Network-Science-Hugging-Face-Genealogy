"""Checks of the committed beta check of the two Phase 8 candidates (marked `data`; AGE-01; D-14), plan 07-08.

rq2_growth/aging_beta.py is tested on a fixture in tests/test_aging_beta.py; this module reads what the real run committed
(results/rq2/aging_beta.csv, numbers_aging_beta.csv and aging_beta.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the working
tree, so a local rerun stays invisible until it is committed). It checks that every version has its candidates with ten seeds (601 to 610) and
finite, converged betas, that the outcome codes of the numbers file are what the fixed hit-or-miss rule gives on the rows (the rule written
out here again, and the stage's compare() beside it), that the first paragraph of the note names every miss, that the real values are the
cells of the three committed files (the selector written out here), and that the planted values and point ids are those of the committed
aging parameter and spread files. Nothing is judged about whether a candidate hits or misses: that is a result.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_beta_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
CANDIDATES = ("M3", "joint", "joint_spread")
MEASURES = ("beta_no_age", "beta_with_age", "beta_joint")
SEEDS = tuple(range(601, 611))
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
FIT_OF = {"M3": "beta1", "joint": "joint", "joint_spread": "joint"}
CODES = {"hit": 0, "miss_high": 1, "miss_low": -1}


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


def number(text):
    return float("nan") if text == "" else float(text)


@pytest.fixture(scope="module")
def table():
    return frame("aging_beta.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_aging_beta.csv")


def value_of(numbers, version, family, series, name):
    part = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == series) & (numbers["name"] == name)]
    assert len(part) == 1, (version, family, series, name)
    return number(part["value"].iloc[0])


def test_rows_complete(table):
    """Three versions, the candidates the spreads allow and ten seeds each; every beta is finite and converged; nothing is provisional."""
    assert set(table["version"]) == set(VERSIONS) and set(table["provisional"]) == {"False"}
    keys = set(zip(table["version"], table["candidate"], table["seed"].astype(int)))
    assert len(keys) == len(table)  # no row twice
    for version in VERSIONS:
        present = {c for v, c, _ in keys if v == version}
        assert {"M3", "joint"} <= present <= set(CANDIDATES), version
        for candidate in present:
            assert {s for v, c, s in keys if (v, c) == (version, candidate)} == set(SEEDS), (version, candidate)
    for measure in MEASURES:
        assert np.isfinite(table[measure].astype(float)).all(), measure
    for flag in ("converged_no_age", "converged_with_age", "converged_joint"):
        assert set(table[flag]) == {"True"}, flag
    m3 = table[table["candidate"] == "M3"]
    assert ((m3["m3_without_fitness"] == "True") == (m3["sigma"] == "")).all()  # M3 is grown without fitness exactly when it says so
    assert (table[table["candidate"] == "joint"]["sigma"] == "").all() and set(table[table["candidate"] == "joint"]["sigma_source"]) == {"none"}


def test_outcomes_recomputed(table, numbers):
    """The outcome code of every (version, candidate, measure) is what the fixed rule gives on the csv, by the stage's compare() and by the rule written here."""
    import aging_beta
    count = {"hit": 0, "miss": 0}
    for (version, candidate), part in table.groupby(["version", "candidate"]):
        for measure in MEASURES:
            real = value_of(numbers, version, candidate, measure, "real")
            sims = part[measure].astype(float).to_numpy()
            got = aging_beta.compare(real, sims)
            code = int(value_of(numbers, version, candidate, measure, "outcome"))
            low, high = sims.min(), sims.max()
            expected = 0 if low <= real <= high else (-1 if real > high else 1)  # the rule: inside the range, else all below (-1) or all above (1)
            assert code == expected == got["code"], (version, candidate, measure)
            for name, key in (("sim_median", "median"), ("sim_min", "min"), ("sim_max", "max")):
                assert value_of(numbers, version, candidate, measure, name) == pytest.approx(got[key], rel=1e-7)
            assert int(value_of(numbers, version, candidate, measure, "n_sim")) == len(sims) == 10
            count["hit" if code == 0 else "miss"] += 1
    assert int(value_of(numbers, "", "", "", "n_hit")) == count["hit"] and int(value_of(numbers, "", "", "", "n_miss")) == count["miss"]
    # the first paragraph of the note names every miss ("<candidate> misses") and every hit-line candidate, and states the counts
    head = blob("aging_beta.md").decode("utf-8").split("\n\n")[0]
    assert head.count(" misses ") == count["miss"]
    assert f"{count['hit']} hit and {count['miss']} miss" in head
    assert "Provisional run" not in blob("aging_beta.md").decode("utf-8")


def test_real_values_match_sources(numbers):
    """The real values of the numbers file are the cells of params, kernel_age_fits and aging_params at HEAD, by the selector written out here, for the pooled network and the four bases."""
    pick = lambda frame_, **where: frame_[np.logical_and.reduce([frame_[k] == v for k, v in where.items()])]
    for version in VERSIONS:
        params_file, ages, joint = frame(f"params_{version}.csv"), frame(f"kernel_age_fits_{version}.csv"), frame(f"aging_params_{version}.csv")
        pooled = {"beta_no_age": pick(params_file, group="pooled", series="all", fit="headline", window="family"),
                  "beta_with_age": pick(ages, group="pooled", series="all", window="family", fit="conditioned"),
                  "beta_joint": pick(joint, group="pooled", fit="joint", bin="0")}
        for measure, rows in pooled.items():
            assert len(rows) == 1, (version, measure)
            for candidate in {c for c in table_candidates(version)}:
                for name, column in (("real", "beta"), ("real_lo", "beta_lo"), ("real_hi", "beta_hi")):
                    got = value_of(numbers, version, candidate, measure, name)
                    assert got == pytest.approx(number(rows[column].iloc[0]), rel=1e-7, nan_ok=True), (version, candidate, measure, name)
        for label in BASES:
            for measure, source, where in (("beta_no_age", params_file, dict(series="all", fit="headline", window="base_25m")),
                                           ("beta_with_age", ages, dict(series="all", fit="conditioned", window="base_25m"))):
                rows = pick(source, group="base:" + label, **where)
                assert len(rows) == 1, (version, label, measure)
                for name, column in (("real", "beta"), ("real_lo", "beta_lo"), ("real_hi", "beta_hi")):
                    got = value_of(numbers, version, "base:" + label, measure, name)
                    assert got == pytest.approx(number(rows[column].iloc[0]), rel=1e-7), (version, label, measure, name)
            share = pick(ages, group="base:" + label, series="all", fit="conditioned", window="base_25m")["delayed_hit_share"].iloc[0]
            assert value_of(numbers, version, "base:" + label, "beta_with_age", "delayed_hit_share") == pytest.approx(number(share), rel=1e-7)
    note = blob("aging_beta.md").decode("utf-8")
    for label in BASES:
        assert label in note


def table_candidates(version):
    """The candidates of a version in the committed table."""
    return set(frame("aging_beta.csv").query("version == @version")["candidate"])


def test_point_id_matches_params(table, tmp_path):
    """The point id, a and beta of every row are those of the committed aging parameter rows of its fit, and the planted sigma is the committed spread's (D-14: nothing tuned)."""
    from rq2lib import aging_params, aging_sim
    for version in VERSIONS:
        path = tmp_path / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"aging_params_{version}.csv"))
        spread_path = tmp_path / "aging_fitness.csv"
        spread_path.write_bytes(blob("aging_fitness.csv"))
        params_frame = aging_params.read_aging_params(version, path)
        for candidate in table[table["version"] == version]["candidate"].unique():
            rows = aging_params.fit_rows(params_frame, FIT_OF[candidate])
            part = table[(table["version"] == version) & (table["candidate"] == candidate)]
            assert set(part["aging_point_id"]) == {aging_params.point_id(rows)}, (version, candidate)
            point = aging_params.kernel_point(rows)
            assert np.allclose(part["a"].astype(float), point["a"], rtol=1e-7) and np.allclose(part["beta"].astype(float), point["beta"], rtol=1e-7)
            spread = {"M3": "beta1", "joint": None, "joint_spread": "joint"}[candidate]
            sigma = None if spread is None else aging_sim.spread_sigma(version, spread, spread_path)
            if sigma is None:
                assert (part["sigma"] == "").all() and set(part["sigma_source"]) == {"none"}
            else:
                assert np.allclose(part["sigma"].astype(float), sigma, rtol=1e-7) and set(part["sigma_source"]) == {"aging_fitness"}
