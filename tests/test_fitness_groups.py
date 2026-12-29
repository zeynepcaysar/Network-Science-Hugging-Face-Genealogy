"""Tests for the FIT-05 group posterior rq2lib/grouppost.py and the stage rq2_growth/fitness_groups.py (D-13, D-10, D-11; plan 06-11).

Unit tests call grouppost on planted data (streams load.rng_for("test_grouppost", ...)). The stage tests build the generated four-family
dataset of tests/fitness_fixture.py, its synthetic params files, the stage inputs of the D-08 order (a small null, a passing rule table
tied to it) and a fixture group table (fitness_fixture.write_groups, every class of each variable present, one licence class empty,
mixture-of-experts rows), then run the stage in subprocesses from a folder that is neither the repo root nor rq2_growth/. The numbers
are fixture numbers, a wiring check; the real FIT-05 run is Task 3 of plan 06-11. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_groups.py -m "not data and not slow"
"""
import ast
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


def test_reading_mean_is_the_nb2_mean():
    """reading_mean is the one multiplier that maximises the NB2 likelihood of every node; NaN without a hit or without exposure."""
    rng = load.rng_for("test_grouppost", "reading_mean")
    n, mu, _ = planted(rng, [20000], (0.76,), 0.05, mean_mu=3.0)
    got = grouppost.reading_mean(n, mu, 0.05)
    assert got == pytest.approx(0.76, abs=0.02)
    m = got * mu
    assert np.sum((n - m) / (1 + 0.05 * m)) == pytest.approx(0.0, abs=1e-6)  # the NB2 score at the mean
    best = grouppost.LOG_MU_GRID[int(np.argmax(grouppost.nb2_loglik_grid(n, mu, 0.05)))]
    assert abs(np.log(got) - best) <= STEP
    assert grouppost.reading_mean(np.append(n, 5), np.append(mu, 0.0), 0.05) == pytest.approx(got)  # no exposure, no say
    assert np.isnan(grouppost.reading_mean(np.zeros(3, dtype=np.int64), np.ones(3), 0.05))
    assert np.isnan(grouppost.reading_mean(np.array([1, 2]), np.zeros(2), 0.05))


def test_classes_are_read_against_the_reading():
    """Four classes that all sit at 0.76 of the expected hits are average models of their reading: none is below it (D-13, 2026-12-10)."""
    rng = load.rng_for("test_grouppost", "recentre")
    n, mu, codes = planted(rng, [8000] * 4, (0.76,) * 4, 0.05, mean_mu=3.0)
    plain = grouppost.group_logliks(n, mu, codes, 4, 0.05)
    assert all(grouppost.posterior(row, 0.3)["cri_hi"] < 1.0 for row in plain)  # against 1 every one of them looks unfit
    own = grouppost.group_logliks(n, grouppost.reading_mean(n, mu, 0.05) * mu, codes, 4, 0.05)
    tau, _ = grouppost.eb_tau(own)
    for row in own:
        post = grouppost.posterior(row, tau)
        assert post["cri_lo"] <= 1.0 <= post["cri_hi"], post
    n, mu, codes = planted(rng, [8000] * 2, (0.5, 1.0), 0.05, mean_mu=3.0)
    own = grouppost.group_logliks(n, grouppost.reading_mean(n, mu, 0.05) * mu, codes, 2, 0.05)
    tau, _ = grouppost.eb_tau(own)
    low, high = (grouppost.posterior(row, tau) for row in own)
    assert low["cri_hi"] < 1.0 < high["cri_lo"]
    assert high["post_median"] / low["post_median"] == pytest.approx(2.0, rel=0.06)  # the contrast of the classes is kept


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
    for name in ("res1", "res2", "res3", "res4", "res5"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res2"] / "rq2" / "fitness_rule.csv").unlink()
    one = ("--versions", "no_swarm", "--reps", REPS, "--provisional", "--groups", groups)
    two = ("--versions", "full", "no_swarm", "--reps", REPS, "--provisional", "--groups", groups)
    out = {}
    for key, folder, args, workers in (("first", "res1", one, 1), ("norule", "res2", one, 1), ("two_one", "res3", two, 1),
                                       ("two_two", "res4", two, 2)):
        out[key] = fitness_fixture.run(STAGE, *args, "--max-workers", workers, data=data, results=folders[folder], cwd=base / "elsewhere")
    out["subset"] = fitness_fixture.run(STAGE, "--versions", "no_swarm", "--groups", groups, data=data, results=folders["res5"],
                                        cwd=base / "elsewhere")
    return SimpleNamespace(base=base, data=data, results=results, external=external, groups=groups, expected=expected, inputs=inputs,
                           before=before, after=listing(REPO_RESULTS), **folders, **out)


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


# ---------------------------------------------------------------- Task 2: the bootstrap check and its helpers (unit tests)
def test_ratio_ones_weights():
    """With all-ones weights the class ratio of ratio_from_weights is sum N / sum mu."""
    hit_node = np.array([0, 0, 1, 3, 3, 3])
    hit_uploader = np.array([0, 1, 0, 1, 1, 0])
    mu = np.array([1.0, 2.0, 0.5, 1.5, 1.0])
    codes = np.array([0, 0, 1, 1, 1])
    table = (np.arange(5), codes, mu, 3)  # class 2 is empty
    got = grouppost.ratio_from_weights(hit_node, hit_uploader, np.ones(5), np.ones(2), [table])[0]
    n = np.bincount(hit_node, minlength=5)
    assert got[0] == pytest.approx(n[:2].sum() / mu[:2].sum()) and got[1] == pytest.approx(n[2:].sum() / mu[2:].sum())
    assert np.isnan(got[2])
    sub = grouppost.ratio_from_weights(hit_node, hit_uploader, np.ones(5), np.ones(2), [(np.array([2, 3]), np.array([0, 0]), mu[[2, 3]], 1)])[0]
    assert sub[0] == pytest.approx((n[2] + n[3]) / (mu[2] + mu[3]))  # a table sees only the hits of its own nodes
    weighted = grouppost.ratio_from_weights(hit_node, hit_uploader, np.array([2.0, 0.0, 1.0, 1.0, 1.0]), np.array([1.0, 3.0]), [table])[0]
    assert weighted[0] == pytest.approx((2 * (1 + 3)) / (2 * 1.0 + 0 * 2.0))  # node 0: wp 2, hits weighted 2 x (1 + 3); exposure 2 x 1


def test_ratio_relative_to_the_reading():
    """relative=True divides each class ratio by the ratio of all nodes of its table under the same weights; a class that is the whole
    reading is 1 in every replicate."""
    hit_node, hit_uploader = np.array([0, 0, 1, 3, 3, 3]), np.array([0, 1, 0, 1, 1, 0])
    mu, codes = np.array([1.0, 2.0, 0.5, 1.5, 1.0]), np.array([0, 0, 1, 1, 1])
    wp, wu = np.array([2.0, 1.0, 1.0, 3.0, 0.0]), np.array([1.0, 2.0])
    table = (np.arange(5), codes, mu, 3)
    plain = grouppost.ratio_from_weights(hit_node, hit_uploader, wp, wu, [table])[0]
    got = grouppost.ratio_from_weights(hit_node, hit_uploader, wp, wu, [table], relative=True)[0]
    weight = wp[hit_node] * wu[hit_uploader]
    whole = weight.sum() / (wp * mu).sum()
    assert np.allclose(got[:2], plain[:2] / whole) and np.isnan(got[2])
    one = grouppost.ratio_from_weights(hit_node, hit_uploader, wp, wu, [(np.arange(5), np.zeros(5, np.int64), mu, 2)], relative=True)[0]
    assert one[0] == pytest.approx(1.0) and np.isnan(one[1])
    none = grouppost.ratio_from_weights(hit_node, hit_uploader, np.zeros(5), wu, [table], relative=True)[0]
    assert np.isnan(none).all()  # a replicate without any weighted hit has no average to compare with


def test_ratio_replicates_deterministic():
    """The same arrays on a second call and reps rows per table; replicate r does not depend on how many were drawn before."""
    rng = load.rng_for("test_grouppost", "ratio")
    n_nodes, n_hits = 400, 3000
    ctx = {"version": "no_swarm", "net_key": "test_groups", "n_nodes": n_nodes, "n_uploaders": 25,
           "hit_parent": rng.integers(0, n_nodes, n_hits), "hit_uploader": rng.integers(0, 25, n_hits)}
    mu = rng.gamma(2.0, 0.5, n_nodes)
    tables = [(np.arange(n_nodes), rng.integers(0, 3, n_nodes), mu, 3), (np.arange(0, n_nodes, 2), rng.integers(0, 2, n_nodes // 2), mu[::2], 2)]
    first = grouppost.ratio_replicates(ctx, None, tables, 7)
    again = grouppost.ratio_replicates(ctx, None, tables, 7)
    assert [a.shape for a in first] == [(7, 3), (7, 2)]
    for a, b in zip(first, again):
        assert np.array_equal(a, b, equal_nan=True)
    longer = grouppost.ratio_replicates(ctx, None, tables, 10)
    assert np.array_equal(longer[0][:7], first[0], equal_nan=True)
    keep = np.ones(n_hits, bool)
    keep[::2] = False
    fewer = grouppost.ratio_replicates(ctx, keep, tables[:1], 3)[0]
    assert not np.array_equal(fewer, first[0][:3], equal_nan=True)  # hit_keep removes hits


def test_different_needs_both():
    """different() is True only when both intervals exclude 1, on either side; a NaN limit gives False."""
    assert grouppost.different(1.2, 1.5, 1.1, 1.4) is True
    assert grouppost.different(0.5, 0.8, 0.6, 0.9) is True
    assert grouppost.different(1.2, 1.5, 0.9, 1.4) is False   # the bootstrap interval holds 1
    assert grouppost.different(0.9, 1.5, 1.1, 1.4) is False   # the credible interval holds 1
    assert grouppost.different(0.5, 0.8, 1.1, 1.4) is True    # excluding 1 on opposite sides still excludes 1 in both
    assert grouppost.different(1.0, 1.5, 1.1, 1.4) is False   # a limit at 1 does not exclude it
    assert grouppost.different(float("nan"), 1.5, 1.1, 1.4) is False
    assert grouppost.different(1.2, 1.5, float("nan"), float("nan")) is False


def test_different_needs_a_hit():
    """A class with no hit is never called different: its bootstrap interval is the point 0, which says nothing (2026-12-10)."""
    assert grouppost.different(0.05, 0.5, 0.0, 0.0, n_hits=0) is False
    assert grouppost.different(0.05, 0.5, 0.1, 0.6, n_hits=0) is False
    assert grouppost.different(0.05, 0.5, 0.1, 0.6, n_hits=3) is True


# ---------------------------------------------------------------- Task 2: the stage on the fixture
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
READING_LABELS = ("pooled",) + FAMILIES + tuple("base:" + b for b in BASES)
CLASSES = {  # written independently of the stage
    "licence_class": ("permissive", "family", "non_commercial", "none", "rest"),
    "uploader_type": ("official", "quantiser", "bulk", "regular", "single"),
    "line": ("base", "instruct", "other", "mixed", "unknown"),
    "size_class": ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown"),
    "size_class_active": ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown")}
VARIABLE_ROLES = {"licence_class": "primary", "uploader_type": "primary", "line": "primary", "size_class": "primary",
                  "size_class_active": "sensitivity"}
OUTPUT_NAMES = ("fitness_groups.csv", "numbers_fitness_groups.csv", "fitness_groups.md", "fitness_groups.png", "fitness_groups_bases.png")
TABLE_COLUMNS = ["version", "reading", "role", "variable", "variable_role", "class", "n_nodes", "n_hits", "sum_mu", "ratio_raw", "tau",
                 "phi", "reading_mean", "reading_ratio", "post_mean", "post_median", "cri_lo", "cri_hi", "at_grid_edge", "boot_lo", "boot_hi", "n_boot", "n_boot_nan",
                 "different", "boot_avg_lo", "boot_avg_hi", "different_avg", "groups_md5", "params_md5", "provisional"]


@pytest.fixture(scope="module")
def inproc(runs):
    """The readings of the fixture's no_swarm version in this process (the same code the stage runs), for independent counts."""
    from rq2lib import fitness_real, groups
    mp = pytest.MonkeyPatch()
    mp.setattr(load, "DATA", runs.data)
    mp.setenv("HFG_RESULTS", str(runs.results))
    start, end = fitness_real.window()
    inp = fitness_real.real_inputs("no_swarm", start, end)
    readings = fitness_real.standard_readings(inp)
    yield SimpleNamespace(inp=inp, readings=readings, masks=groups.base_masks(inp["net"]))
    mp.undo()


def floats(series):
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


def test_groups_table(runs):
    """Nine readings x five variables x every class; finite tau per (reading, variable); ordered intervals; different follows both."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_groups")
    assert list(table.columns) == TABLE_COLUMNS
    expected = [(r, v, c) for r in READING_LABELS for v in CLASSES for c in CLASSES[v]]
    assert list(zip(table["reading"], table["variable"], table["class"])) == expected
    assert set(table["version"]) == {"no_swarm"} and set(table["provisional"]) == {"True"} and set(table["n_boot"]) == {str(REPS)}
    for (reading, variable), part in table.groupby(["reading", "variable"]):
        assert np.isfinite(floats(part["tau"])).all() and floats(part["tau"]).nunique() == 1, (reading, variable)
        assert set(part["variable_role"]) == {VARIABLE_ROLES[variable]}
    seen = table[floats(table["post_median"]).notna()]
    assert len(seen) == len(table)
    lo, mid, hi = (floats(table[c]) for c in ("cri_lo", "post_median", "cri_hi"))
    assert ((lo <= mid) & (mid <= hi)).all()
    blo, bhi = floats(table["boot_lo"]), floats(table["boot_hi"])
    both = blo.notna() & bhi.notna()
    assert both.any() and (blo[both] <= bhi[both]).all()
    nodes = pd.to_numeric(table["n_nodes"])
    assert (blo[nodes == 0].isna()).all() and (table.loc[nodes == 0, "different"] == "False").all()  # an empty class: prior, no bootstrap
    outside_one = lambda a, b: (a > 1) | (b < 1)  # noqa: E731
    want = outside_one(lo, hi) & outside_one(blo, bhi) & both & (pd.to_numeric(table["n_hits"]) > 0)
    assert list(table["different"] == "True") == list(want)
    alo, ahi = floats(table["boot_avg_lo"]), floats(table["boot_avg_hi"])
    robust = outside_one(lo, hi) & outside_one(alo, ahi) & alo.notna() & ahi.notna() & (pd.to_numeric(table["n_hits"]) > 0)
    assert list(table["different_avg"] == "True") == list(robust)
    pooled = table[(table["reading"] == "pooled") & (table["variable"] == "licence_class")]
    assert pooled["n_nodes"].astype(int).sum() == table[(table["reading"] == "pooled") & (table["variable"] == "size_class")]["n_nodes"].astype(int).sum()
    assert (pooled.loc[pooled["class"] == "rest", "n_nodes"] == "0").all()  # the fixture leaves one licence class empty
    ratio = floats(table["ratio_raw"])
    ok = ratio.notna()
    assert np.allclose(ratio[ok], floats(table["n_hits"])[ok] / floats(table["sum_mu"])[ok], rtol=1e-6)


def test_groups_reading_mean(runs, inproc):
    """Every class is measured against its own reading: reading_mean is the NB2 mean of the reading's nodes, the base units have their
    own, and the posterior of a class is the one on the expected hits scaled by it (D-13 as changed on 2026-12-10)."""
    table = read(runs.res1, "fitness_groups")
    groups = pd.read_parquet(runs.groups).set_index("id")
    classes = CLASSES["licence_class"]
    for reading in READING_LABELS:
        part = table[table["reading"] == reading]
        assert part["reading_mean"].nunique() == 1 and part["reading_ratio"].nunique() == 1, reading
        tag = reading.split(":", 1)[1] if reading.startswith("base:") else None
        got = inproc.readings[FAMILIES[BASES.index(tag)] if tag else reading]
        pool = got["estimate"]["in_pool"] & (inproc.masks[tag] if tag else True)
        n, mu = got["estimate"]["n"][pool], got["estimate"]["mu"][pool]
        mean = float(part["reading_mean"].iloc[0])
        assert mean == pytest.approx(grouppost.reading_mean(n, mu, got["phi"]), rel=1e-6), reading
        assert float(part["reading_ratio"].iloc[0]) == pytest.approx(n.sum() / mu.sum(), rel=1e-6), reading
        rows = part[part["variable"] == "licence_class"]
        codes = np.array([classes.index(v) for v in groups.loc[inproc.inp["net"].ids[pool], "licence_class"]])
        ll = grouppost.group_logliks(n, mean * mu, codes, len(classes), got["phi"])
        tau = float(rows["tau"].iloc[0])
        for k, row in enumerate(rows.to_dict("records")):
            assert float(row["post_median"]) == pytest.approx(grouppost.posterior(ll[k], tau)["post_median"], rel=1e-5), (reading, k)


def test_groups_bootstrap_reference(runs, inproc):
    """boot_lo and boot_hi are the percentiles of the plain class ratio over the reading's own ratio (a fixed number); boot_avg_lo and
    boot_avg_hi re-estimate the reading's ratio in every replicate (the robustness reading)."""
    table = read(runs.res1, "fitness_groups")
    groups = pd.read_parquet(runs.groups).set_index("id")
    ctx, classes = inproc.inp["ctx"], CLASSES["uploader_type"]
    for reading, family, mask in (("pooled", "pooled", None), ("base:" + BASES[2], FAMILIES[2], inproc.masks[BASES[2]])):
        est = inproc.readings[family]["estimate"]
        idx = np.flatnonzero(est["in_pool"] if mask is None else est["in_pool"] & mask)
        codes = np.array([classes.index(v) for v in groups.loc[inproc.inp["net"].ids[idx], "uploader_type"]])
        tables = [(idx, codes, est["mu"][idx], len(classes))]
        whole = est["n"][idx].sum() / est["mu"][idx].sum()
        plain = grouppost.ratio_replicates(ctx, None, tables, REPS)[0] / whole
        own = grouppost.ratio_replicates(ctx, None, tables, REPS, relative=True)[0]
        rows = table[(table["reading"] == reading) & (table["variable"] == "uploader_type")].to_dict("records")
        for k, row in enumerate(rows):
            for got, want in ((("boot_lo", "boot_hi"), plain), (("boot_avg_lo", "boot_avg_hi"), own)):
                limits = grouppost.percentile_limits(want[:, k])
                for name, value in zip(got, limits):
                    if np.isnan(value):
                        assert row[name] == "", (reading, k, name)
                    else:
                        assert float(row[name]) == pytest.approx(value, rel=1e-6), (reading, k, name)


def test_groups_note_direction():
    """A class whose two intervals exclude 1 on opposite sides is named as such; robustness calls that differ are listed."""
    import importlib
    stage = importlib.import_module("fitness_groups")
    row = {"class": "regular", "n_nodes": 10, "cri_lo": 1.1, "post_median": 1.2, "cri_hi": 1.3, "boot_lo": 0.5, "boot_hi": 0.8,
           "variable_role": "primary", "variable": "uploader_type"}
    assert "disagree on the direction" in stage.class_phrase(row)
    assert "disagree" not in stage.class_phrase({**row, "boot_lo": 1.05, "boot_hi": 1.9})
    assert "(sensitivity)" in stage.call_phrase({**row, "variable_role": "sensitivity"})


def test_groups_bases_present(runs, inproc):
    """The four base readings have role base, the family's phi and as many nodes as the family pool inside the base unit."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_groups")
    for family, label in zip(FAMILIES, BASES):
        part = table[(table["reading"] == "base:" + label) & (table["variable"] == "licence_class")]
        assert set(part["role"]) == {"base"}
        fam = table[(table["reading"] == family) & (table["variable"] == "licence_class")]
        assert set(part["phi"]) == set(fam["phi"]) and len(set(part["phi"])) == 1
        want = int((inproc.readings[family]["estimate"]["in_pool"] & inproc.masks[label]).sum())
        assert want > 0 and part["n_nodes"].astype(int).sum() == want, label
        assert want < fam["n_nodes"].astype(int).sum()  # the unit is a subset of the family pool
    assert set(table[table["reading"] == "pooled"]["role"]) == {"pooled"}


def test_groups_moe_sensitivity(runs, inproc):
    """size_class_active rows are labelled sensitivity and n_moe_reclassed counts the pooled pool nodes whose size classes differ."""
    assert runs.first.returncode == 0, runs.first.stderr
    numbers = read(runs.res1, "numbers_fitness_groups")
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "n_moe_reclassed")]
    assert len(row) == 1
    groups = pd.read_parquet(runs.groups).set_index("id")
    pool = inproc.readings["pooled"]["estimate"]["in_pool"]
    ids = inproc.inp["net"].ids[pool]
    differ = (groups.loc[ids, "size_class"] != groups.loc[ids, "size_class_active"]).sum()
    assert differ > 0 and int(row["value"].iloc[0]) == int(differ)
    table = read(runs.res1, "fitness_groups")
    assert set(table[table["variable"] == "size_class_active"]["variable_role"]) == {"sensitivity"}
    assert set(table[table["variable"] == "size_class"]["variable_role"]) == {"primary"}


def test_groups_numbers(runs):
    """The numbers file carries tau, class counts, differing classes and the per-class limits, all with the stage name."""
    numbers = read(runs.res1, "numbers_fitness_groups")
    assert set(numbers["stage"]) == {"fitness_groups"}
    for name in ("tau", "n_classes_nonempty", "n_different", "n_nodes"):
        got = numbers[(numbers["family"] == "pooled") & (numbers["series"] == "licence_class") & (numbers["name"] == name)]
        assert len(got) == 1, name
    for name in ("post_median", "cri_lo", "cri_hi", "boot_lo", "boot_hi"):
        got = numbers[(numbers["family"] == "pooled") & (numbers["series"] == "licence_class:permissive") & (numbers["name"] == name)]
        assert len(got) == 1, name
    table = read(runs.res1, "fitness_groups")
    n_diff = numbers[(numbers["family"] == "pooled") & (numbers["series"] == "line") & (numbers["name"] == "n_different")]
    want = ((table["reading"] == "pooled") & (table["variable"] == "line") & (table["different"] == "True")).sum()
    assert int(n_diff["value"].iloc[0]) == int(want)


def test_groups_note(runs):
    """The note names each variable, the model, both intervals, the conditional bootstrap, the MoE sensitivity, the bases and the edge;
    neither the note nor the figure caption carries a preliminary label."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness_groups.md").read_text(encoding="utf-8")
    low = text.lower()
    for variable in CLASSES:
        assert variable in text, variable
    for phrase in ("gamma-poisson", "credible interval", "two-way", "both intervals exclude 1", "conditional on", "grid edge",
                   "consistent with", "sensitivity", "official-blind", "uploader type", "average model of its reading",
                   "changed after the first results were seen", "e6fc7e8", "no hits is never called different",
                   "## robustness of the calls", "re-estimated in every replicate"):
        assert phrase in low, phrase
    import importlib
    assert "preliminary" not in low and "preliminary" not in importlib.import_module("fitness_groups").FIGURE_CAPTION.lower()
    for label in BASES:
        assert label in text, label
    numbers = read(runs.res1, "numbers_fitness_groups")
    moe = int(numbers[(numbers["version"] == "no_swarm") & (numbers["name"] == "n_moe_reclassed")]["value"].iloc[0])
    assert f"{moe:,}" in text
    for word in ("proves", "causes", "ground truth", "family mean of 1", "which excludes 1 by construction"):
        assert word not in low, word
    assert "fitness_groups.png" in text and "fitness_groups_bases.png" in text


def test_groups_never_reads_models_jsonl():
    """An AST walk finds no string constant naming the model records and no import of the freeze script or its licence reader."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "models.jsonl" not in node.value and "models.jsonl.gz" not in node.value
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any("freeze_groups" in n for n in names), names
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("read_licences", "read_licence", "licences_from_models"), node.attr
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "read_frozen"]
    assert calls, "the stage must read the group table through outside.read_frozen"


def test_groups_bytes(runs):
    """Tables, numbers, note and both figures are byte-identical between --max-workers 1 and 2."""
    assert runs.two_one.returncode == 0 and runs.two_two.returncode == 0, runs.two_two.stderr
    for name in OUTPUT_NAMES:
        assert (runs.res3 / "rq2" / name).read_bytes() == (runs.res4 / "rq2" / name).read_bytes(), name
    table = read(runs.res3, "fitness_groups")
    assert list(dict.fromkeys(table["version"])) == ["full", "no_swarm"]


def test_groups_needs_provisional(runs):
    """A subset run without --provisional exits 2 and writes none of the files."""
    assert runs.subset.returncode == 2, runs.subset.stderr
    assert "--provisional" in runs.subset.stderr
    for name in OUTPUT_NAMES:
        assert not (runs.res5 / "rq2" / name).exists(), name
