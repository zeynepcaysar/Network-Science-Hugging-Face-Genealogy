"""Tests for the FIT-05 group posterior rq2lib/grouppost.py and the stage rq2_growth/fitness_groups.py (D-13, D-10, D-11; plan 06-11).

Unit tests call grouppost on planted data (streams load.rng_for("test_grouppost", ...)). The stage tests build the generated four-family
dataset of tests/fitness_fixture.py, its synthetic params files, the stage inputs of the D-08 order (a small null, a passing rule table
tied to it) and a fixture group table (fitness_fixture.write_groups, every class of each variable present, one licence class empty,
mixture-of-experts rows), then run the stage in subprocesses from a folder that is neither the repo root nor rq2_growth/. The numbers
are fixture numbers, a wiring check; the real FIT-05 run is Task 3 of plan 06-11. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_groups.py -m "not data and not slow"
"""
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import load
import fitness_fixture
from rq2lib import grouppost

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_groups.py"
REPO_RESULTS = ROOT / "results" / "rq2"
STEP = float(np.diff(grouppost.LOG_MU_GRID)[0])  # one grid step on the log scale
REPS = 20


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def planted(rng, sizes, mu_g, phi, mean_mu=1.0, shape_mu=2.0):
    """(n, mu, codes) of groups with planted fitness multipliers: N ~ Poisson(eta mu_i), eta ~ Gamma(mean mu_g, shape 1 / phi)."""
    codes = np.repeat(np.arange(len(sizes)), sizes)
    mu = rng.gamma(shape_mu, mean_mu / shape_mu, len(codes))
    eta = rng.gamma(1.0 / phi, np.asarray(mu_g)[codes] * phi)
    return rng.poisson(eta * mu).astype(np.int64), mu, codes


# ---------------------------------------------------------------- grouppost, unit tests
def test_grid_posterior_covers_planted():
    """Three groups of 3,000 nodes (mu_g 0.6, 1.0, 1.8, phi 0.8): after the EB tau every credible interval covers its planted value."""
    rng = load.rng_for("test_grouppost", "cover")
    truth = (0.6, 1.0, 1.8)
    n, mu, codes = planted(rng, [3000] * 3, truth, 0.8)
    ll = grouppost.group_logliks(n, mu, codes, 3, 0.8)
    assert ll.shape == (3, len(grouppost.LOG_MU_GRID))
    tau, _ = grouppost.eb_tau(ll)
    for row, value in zip(ll, truth):
        post = grouppost.posterior(row, tau)
        assert post["cri_lo"] <= value <= post["cri_hi"], (value, post)
        assert post["cri_lo"] <= post["post_median"] <= post["cri_hi"]


def test_empty_group_returns_prior():
    """A class with no node has a zero row: post_median 1 and limits exp(-1.96 tau) and exp(1.96 tau) within one grid step."""
    n, mu = np.array([2, 0, 5]), np.array([1.0, 2.0, 1.5])
    ll = grouppost.group_logliks(n, mu, np.array([0, 0, 0]), 2, 0.5)
    assert np.all(ll[1] == 0.0) and not np.all(ll[0] == 0.0)
    tau = 0.5
    post = grouppost.posterior(ll[1], tau)
    assert abs(np.log(post["post_median"])) <= STEP
    assert abs(np.log(post["cri_lo"]) + 1.96 * tau) <= STEP and abs(np.log(post["cri_hi"]) - 1.96 * tau) <= STEP
    assert post["at_grid_edge"] is False


def test_shrinkage_toward_family_mean():
    """A 5-node group with raw ratio 3 has a posterior median between 1 and 3, closer to 1 on the log scale than the raw ratio."""
    n, mu = np.full(5, 3, dtype=np.int64), np.ones(5)
    ll = grouppost.group_logliks(n, mu, np.zeros(5, dtype=np.int64), 1, 0.5)
    post = grouppost.posterior(ll[0], 0.5)
    assert 1.0 < post["post_median"] < 3.0 and abs(np.log(post["post_median"])) < abs(np.log(3.0))
    wide = grouppost.posterior(ll[0], 3.0)  # a wider prior shrinks less
    assert post["post_median"] < wide["post_median"] < 3.0


def test_eb_tau():
    """Groups all planted at 1 give tau_hat among the three smallest tau; planted 0.5 and 2.0 give tau_hat >= 0.3."""
    rng = load.rng_for("test_grouppost", "tau")
    n, mu, codes = planted(rng, [20000] * 4, (1.0,) * 4, 0.3)
    tau_flat, marginal = grouppost.eb_tau(grouppost.group_logliks(n, mu, codes, 4, 0.3))
    assert tau_flat in grouppost.TAU_GRID[:3] and marginal.shape == grouppost.TAU_GRID.shape
    n, mu, codes = planted(rng, [20000] * 2, (0.5, 2.0), 0.3)
    tau_spread, _ = grouppost.eb_tau(grouppost.group_logliks(n, mu, codes, 2, 0.3))
    assert tau_spread >= 0.3
    assert grouppost.TAU_GRID[0] == pytest.approx(0.02) and grouppost.TAU_GRID[-1] == pytest.approx(3.0) and len(grouppost.TAU_GRID) == 50
    assert len(grouppost.LOG_MU_GRID) == 401 and np.exp(grouppost.LOG_MU_GRID[200]) == pytest.approx(1.0)
    assert np.exp(grouppost.LOG_MU_GRID[0]) == pytest.approx(0.05) and np.exp(grouppost.LOG_MU_GRID[-1]) == pytest.approx(20.0)


def test_grid_edge_flag():
    """A group planted at 40 (beyond the grid) has at_grid_edge True; one planted at 1 has it False."""
    rng = load.rng_for("test_grouppost", "edge")
    n, mu, codes = planted(rng, [2000], (40.0,), 0.3)
    high = grouppost.posterior(grouppost.group_logliks(n, mu, codes, 1, 0.3)[0], 0.5)
    assert high["at_grid_edge"] is True and high["cri_hi"] > 15.0
    n, mu, codes = planted(rng, [2000], (1.0,), 0.3)
    flat = grouppost.posterior(grouppost.group_logliks(n, mu, codes, 1, 0.3)[0], 0.5)
    assert flat["at_grid_edge"] is False


def test_zero_hit_nodes_enter():
    """Zero-hit nodes with exposure lower a group's posterior median: every pool node enters, no N >= 10 selection (D-13)."""
    rng = load.rng_for("test_grouppost", "zero")
    n = rng.poisson(1.5, 300).astype(np.int64)
    mu = np.ones(300)
    base = grouppost.posterior(grouppost.group_logliks(n, mu, np.zeros(300, dtype=np.int64), 1, 0.5)[0], 0.5)
    n2, mu2 = np.concatenate([n, np.zeros(700, dtype=np.int64)]), np.ones(1000)
    more = grouppost.posterior(grouppost.group_logliks(n2, mu2, np.zeros(1000, dtype=np.int64), 1, 0.5)[0], 0.5)
    assert more["post_median"] < base["post_median"] and more["cri_hi"] < base["cri_lo"] + 2.0
    assert more["post_median"] < 0.8 * base["post_median"]


def test_nodes_without_exposure_are_skipped():
    """A node with mu = 0 adds nothing to any class row, whatever its count."""
    n, mu = np.array([1, 7, 2]), np.array([1.0, 0.0, 1.0])
    with_zero = grouppost.group_logliks(n, mu, np.zeros(3, dtype=np.int64), 1, 0.4)
    without = grouppost.group_logliks(n[[0, 2]], mu[[0, 2]], np.zeros(2, dtype=np.int64), 1, 0.4)
    assert np.allclose(with_zero, without)


# ---------------------------------------------------------------- the stage on the fixture
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the fixture and run the stage: the tracer run, and a run in a results folder whose rule table was deleted."""
    base = tmp_path_factory.mktemp("fitness_groups")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    groups = fitness_fixture.write_groups(external, data)
    folders = {}
    for name in ("res1", "res2"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res2"] / "rq2" / "fitness_rule.csv").unlink()
    common = ("--versions", "no_swarm", "--reps", REPS, "--provisional", "--groups", groups, "--max-workers", 1)
    out = {}
    for key, folder in (("first", "res1"), ("norule", "res2")):
        out[key] = fitness_fixture.run(STAGE, *common, data=data, results=folders[folder], cwd=base / "elsewhere")
    return SimpleNamespace(base=base, data=data, external=external, groups=groups, expected=expected, inputs=inputs, before=before,
                           after=listing(REPO_RESULTS), **folders, **out)


def read(folder, name):
    return pd.read_csv(folder / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def test_groups_stage_tracer(runs):
    """The tracer run exits 0 and writes licence_class rows for the four family readings with finite tau and ordered intervals."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_groups")
    rows = table[(table["variable"] == "licence_class") & (table["role"] == "family")]
    assert set(rows["reading"]) == {"Llama", "Mistral", "Qwen", "Gemma"}
    assert len(rows) > 0
    tau = pd.to_numeric(rows["tau"])
    assert np.isfinite(tau).all() and (tau > 0).all()
    for column in ("post_median", "cri_lo", "cri_hi"):
        assert np.isfinite(pd.to_numeric(rows[column])).all(), column
    lo, mid, hi = (pd.to_numeric(rows[c]) for c in ("cri_lo", "post_median", "cri_hi"))
    assert ((lo <= mid) & (mid <= hi)).all()
    assert set(table["groups_md5"]) == {hashlib.md5(runs.groups.read_bytes()).hexdigest()}
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_groups_refused_without_rule(runs):
    """Without fitness_rule.csv the stage exits 4, names the rule table and writes none of its files."""
    assert runs.norule.returncode == 4, runs.norule.stderr
    assert "fitness_rule" in runs.norule.stderr
    assert not any(p.name.startswith(("fitness_groups", "numbers_fitness_groups")) for p in (runs.res2 / "rq2").iterdir())
