"""Tests for the stage rq2_growth/aging_groups.py: the aging rows of the four matched base models (plan 07-13, Task 1; AGE-01).

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds, a swarm hub, quantised copies,
merges, delayed parents) and runs the stage in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA
at the dataset and HFG_RESULTS at a temporary folder (list-form arguments, no PYTHONPATH). A hand network checks which hits a base unit
counts (dated parents only, inside the unit and inside its first 25 calendar months); fake estimators check that a joint fit on a
bound or without convergence is written as n/a and keeps its beta = 1 row; a real net checks that a hit mask removes hits and leaves
the exposure. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_groups.py
"""
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture
import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_groups.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
FITS = ("joint", "beta1")
N_COARSE = 5
REPS = 5
GROUP_COLUMNS = ("version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a",
                 "beta", "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot",
                 "n_boot_failed", "converged", "wide", "left_out", "fit_note", "provisional")


# ---------------------------------------------------------------- helpers
def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size, mtime) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


def written(folder):
    """The names under folder/rq2 (empty list when there is no such folder), sorted."""
    return sorted(p.name for p in (folder / "rq2").iterdir()) if (folder / "rq2").is_dir() else []


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset; run --groups bases with 5 provisional replicates (1 and 2 workers), a refused partial run and a short run."""
    base = tmp_path_factory.mktemp("aging_groups")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res1, res2, res3 = (base / f"res{i}" for i in (1, 2, 3))
    args = ("--groups", "bases", "--reps", REPS, "--provisional")
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    refused = run(STAGE, "--groups", "bases", "--versions", "no_swarm", "--reps", REPS, data=data, results=res3, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, first=first, second=second, refused=refused, res1=res1, res2=res2,
                           res3=res3, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


def groups_table(runs):
    assert runs.first.returncode == 0, runs.first.stderr
    return pd.read_csv(runs.res1 / "rq2" / "aging_groups.csv", dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- the tracer
def test_base_rows_on_fixture(runs):
    """--groups bases writes the two tables: four bases on three versions, both fits, five bins, the wide flag, and no figure."""
    assert runs.first.returncode == 0, runs.first.stderr
    assert written(runs.res1) == ["aging_groups.csv", "numbers_aging_groups.csv"]  # no figure, no parameter file
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2
    frame = groups_table(runs)
    assert list(frame.columns) == list(GROUP_COLUMNS)
    assert set(frame["version"]) == set(VERSIONS) and set(frame["group"]) == set(BASES)
    assert set(frame["window"]) == {"base_25m"} and set(frame["grid"]) == {"5 bins"} and set(frame["ref_bin"]) == {"1"}
    assert set(frame["wide"]) == {"True"} and set(frame["provisional"]) == {"True"}
    for version in VERSIONS:
        for group in BASES:
            part = frame[(frame["version"] == version) & (frame["group"] == group)]
            assert len(part) == len(FITS) * N_COARSE, (version, group)
            for fit in FITS:
                rows = part[part["fit"] == fit]
                assert list(rows["bin"]) == [str(b) for b in range(N_COARSE)], (version, group, fit)
                assert list(rows["age_bin"]) == ["0-30d", "30-90d", "90-180d", "180-365d", "365d+"]
                values = rows["value"]
                if values.eq("").all():  # a fit that cannot be made says why
                    assert rows["fit_note"].ne("").all(), (version, group, fit)
                else:
                    assert float(rows[rows["bin"] == "1"]["value"].iloc[0]) == 1.0  # the 30-90 day reference bin
            beta1 = part[part["fit"] == "beta1"]
            assert set(beta1["beta"]) <= {"1", ""}  # beta = 1 is fixed
    left_out = frame.groupby("group")["left_out"].agg(lambda x: ";".join(sorted(set(x))))
    assert left_out["base:Gemma-2-9B"] == "google/gemma-2-9b"  # the base is created after its first child (delayed): its unit rests on the instruct model
    assert [left_out[g] for g in BASES[:3]] == ["", "", ""]
    numbers = pd.read_csv(runs.res1 / "rq2" / "numbers_aging_groups.csv", dtype=str, keep_default_na=False)
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert set(numbers["stage"]) == {"aging_groups"}


# ---------------------------------------------------------------- which hits a base unit counts
def hand_net():
    """A hand network with the eight seeds. Llama unit: base A (Jul 2024), instruct B, children c1 (A), c2 (B), c3 (A, after the 25
    months), d1 (child of c1), z (A, created after its own first child y, so a delayed parent) and y2 (second child of z)."""
    def t(y, m, d):
        return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())

    nodes = [
        ("meta-llama/Llama-3.1-8B", t(2024, 7, 10), "Llama", "meta-llama", False),
        ("meta-llama/Llama-3.1-8B-Instruct", t(2024, 7, 12), "Llama", "meta-llama", False),
        ("mistralai/Mistral-7B-v0.1", t(2024, 5, 20), "Mistral", "mistralai", False),
        ("mistralai/Mistral-7B-Instruct-v0.2", t(2024, 8, 5), "Mistral", "mistralai", False),
        ("Qwen/Qwen2.5-7B", t(2024, 9, 1), "Qwen", "Qwen", False),
        ("Qwen/Qwen2.5-7B-Instruct", t(2024, 9, 2), "Qwen", "Qwen", False),
        ("google/gemma-2-9b", t(2024, 6, 27), "Gemma", "google", False),
        ("google/gemma-2-9b-it", t(2024, 6, 28), "Gemma", "google", False),
        ("u1/m1", t(2024, 6, 5), "Mistral", "u1", False),
        ("u1/c1", t(2024, 9, 10), "Llama", "u1", False),
        ("u2/c2", t(2024, 9, 11), "Llama", "u2", False),
        ("u3/c3", t(2026, 9, 10), "Llama", "u3", False),
        ("u4/d1", t(2025, 1, 5), "Llama", "u4", False),
        ("u5/z", t(2025, 3, 1), "Llama", "u5", False),
        ("u6/y", t(2025, 2, 1), "Llama", "u6", False),
        ("u7/y2", t(2025, 4, 1), "Llama", "u7", False),
    ]
    edges = [("mistralai/Mistral-7B-v0.1", "u1/m1", "finetune"), ("meta-llama/Llama-3.1-8B", "u1/c1", "finetune"),
             ("meta-llama/Llama-3.1-8B-Instruct", "u2/c2", "finetune"), ("meta-llama/Llama-3.1-8B", "u3/c3", "finetune"),
             ("u1/c1", "u4/d1", "finetune"), ("meta-llama/Llama-3.1-8B", "u5/z", "finetune"), ("u5/z", "u6/y", "finetune"),
             ("u5/z", "u7/y2", "finetune")]
    return sim_helpers.make_net(nodes, edges)


def test_base_window_and_dated_parents():
    """Of a unit only hits of dated parents, inside the unit and inside its first 25 calendar months, enter the row."""
    import aging_groups
    import load
    from rq2lib import agefit, events, exposure
    net = hand_net()
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    assert bool(rep["delayed"][list(net.ids).index("u5/z")])  # z is created after its own first child
    ctx, ages = agefit.age_context(net, rep, bounds, months, "hand", "pooled4", edges_days=aging_groups.COARSE_EDGES)
    units = {group: (mask, window, calendar) for group, mask, window, calendar in aging_groups.base_units(net, rep, bounds, months)}
    assert list(units) == list(BASES)
    mask, window, calendar = units["base:Llama-3.1-8B"]
    assert window == "base_25m"
    labels = [load.month_of(int(s)) for s in (datetime(2024, 7, 1, tzinfo=timezone.utc).timestamp(),
                                              datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp(),
                                              datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp(),
                                              datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp())]
    where = {int(label): i for i, label in enumerate(months)}
    assert calendar[where[int(labels[0])]] and calendar[where[int(labels[1])]]  # July 2024 and July 2026 are months 1 and 25
    assert not calendar[where[int(labels[2])]] and not calendar[where[int(labels[3])]]  # Aug 2026 is month 26, June 2024 is before
    ids = list(net.ids)
    assert not mask[ids.index("u5/z")] and mask[ids.index("u1/c1")] and not mask[ids.index("u1/m1")]  # z delayed, m1 in another unit
    rd = agefit.age_row(ctx, ages, node_mask=mask, calendar_mask=calendar)
    # hits on A from c1 and z, on B from c2, on c1 from d1; not c3 (month 26), not y2 (a delayed parent), not y (its first child)
    assert rd["n_hits_all"] == 4
    assert agefit.age_row(ctx, ages, node_mask=mask)["n_hits_all"] == 5  # without the window c3 counts
    unit_only = np.asarray(units["base:Llama-3.1-8B"][0]) | (np.arange(net.n_nodes) == ids.index("u5/z"))
    assert agefit.age_row(ctx, ages, node_mask=unit_only, calendar_mask=calendar)["n_hits_all"] == 5  # without the dated cut y2 counts


# ---------------------------------------------------------------- group_row
class FakeFit:
    """Stands in for agefit: a fixed row, a point fit that the test chooses and no bootstrap work."""
    REF_BIN = 5

    def __init__(self, beta, converged, n_bins=5):
        self.beta, self.converged, self.n_bins = beta, converged, n_bins
        self.calls = []

    def age_row(self, ctx, ages, node_mask=None, hit_mask=None, bins=None, calendar_mask=None, k_min=0):
        n = self.n_bins
        return {"hits_bin": np.arange(1, n + 1) * 100, "parents_bin": np.arange(1, n + 1) * 40, "expo_bin": np.ones(n), "k_trunc": 12,
                "n_hits": 1500, "n_hits_all": 1600, "hit_share": 0.5, "n_edges_pool": 3000, "fit_note": ""}

    def prepare(self, rd, n_bins):
        return {"rd": rd}

    def fit(self, p, beta=None, start=None, ref_bin=5):
        self.calls.append(("fit", beta, ref_bin))
        b = 1.0 if beta is not None else self.beta
        return {"a": 0.1, "beta": b, "values": np.linspace(2.0, 0.5, self.n_bins), "loglik": -1.0,
                "converged": True if beta is not None else self.converged, "a_at_bound": False, "fit_note": "", "n_hits": 1500.0,
                "active": np.ones(self.n_bins, bool)}

    def replicates(self, ctx, rd, n_bins, point, reps, beta=None, start_rep=0, ref_bin=5):
        self.calls.append(("replicates", beta, reps))
        n = self.n_bins
        return {"a": np.full(reps, 0.1), "beta": np.full(reps, point["beta"]), "values": np.tile(point["values"], (reps, 1)),
                "converged": np.ones(reps, bool)}

    def summarise(self, point, boot):
        n = len(point["values"])
        return {"a_lo": 0.05, "a_hi": 0.2, "beta_lo": 0.9, "beta_hi": 1.1, "values_lo": point["values"] * 0.9,
                "values_hi": point["values"] * 1.1, "n_boot": int(len(boot["a"])), "n_boot_failed": 0}


@pytest.mark.parametrize("beta, converged, reason", [(4.0, True, "bound"), (-1.0, True, "bound"), (1.2, False, "converge")])
def test_joint_on_a_bound_is_na(monkeypatch, beta, converged, reason):
    """A joint fit that did not converge, or whose beta sits on a bound of the kernel fit, has no values and says why; beta = 1 stays."""
    import aging_groups
    fake = FakeFit(beta, converged)
    monkeypatch.setattr(aging_groups, "agefit", fake)
    row = aging_groups.group_row({}, {"n_bins": 5}, np.ones(3, bool), 1, 3)
    joint, beta1 = row["fits"]["joint"], row["fits"]["beta1"]
    assert joint["point"] is None and joint["limits"] is None and reason in joint["fit_note"]
    assert beta1["point"] is not None and beta1["fit_note"] == "" and beta1["point"]["beta"] == 1.0
    assert beta1["limits"]["n_boot"] == 3
    assert ("replicates", None, 3) not in fake.calls  # no bootstrap work for a fit that is n/a


def test_joint_inside_the_bounds_is_kept(monkeypatch):
    """A converged joint fit with beta inside the bounds keeps its values and its interval."""
    import aging_groups
    fake = FakeFit(1.3, True)
    monkeypatch.setattr(aging_groups, "agefit", fake)
    row = aging_groups.group_row({}, {"n_bins": 5}, np.ones(3, bool), 1, 3)
    joint = row["fits"]["joint"]
    assert joint["point"]["beta"] == 1.3 and joint["limits"]["beta_lo"] == 0.9 and joint["fit_note"] == ""
    assert ("fit", None, 1) in fake.calls and ("fit", 1.0, 1) in fake.calls  # both fits use the given reference bin


# ---------------------------------------------------------------- the hit mask
@pytest.fixture(scope="module")
def real_net(runs):
    """The pooled four-family net of the fixture's no_swarm version with its 5-bin age context, loaded in this process."""
    import load
    from rq2lib import agefit, events, exposure, params
    saved = load.DATA
    load.DATA = Path(runs.data)
    try:
        net = load.load_net("no_swarm", families=params.FAMILIES)
        start, end = events.family_window(net)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end)
        ctx, ages = agefit.age_context(net, rep, bounds, months, "no_swarm", "pooled4", edges_days=(30, 90, 180, 365))
    finally:
        load.DATA = saved
    return SimpleNamespace(net=net, rep=rep, ctx=ctx, ages=ages)


def test_group_row_hit_mask(real_net):
    """Hits outside the hit mask leave the numerator and the exposure stays (the check runs of plan 07-10 use this)."""
    import aging_groups
    from rq2lib import agefit
    dated = agefit.dated_mask(real_net.rep)
    n_hits = len(real_net.ctx["hit_edge"])
    keep = np.arange(n_hits) % 2 == 0
    full = aging_groups.group_row(real_net.ctx, real_net.ages, dated, 1, 0)
    half = aging_groups.group_row(real_net.ctx, real_net.ages, dated, 1, 0, hit_mask=keep)
    assert 0 < half["rd"]["n_hits_all"] < full["rd"]["n_hits_all"]
    assert half["hits_bin"].sum() < full["hits_bin"].sum()
    assert np.array_equal(half["expo_bin"], full["expo_bin"])  # the exposure of the parents stays
    assert full["rd"]["n_hits_all"] == int(dated[real_net.ctx["hit_parent"]].sum())


# ---------------------------------------------------------------- runs and files
def test_groups_byte_identical(runs):
    """--max-workers 1 and 2 give identical bytes; a version subset without --provisional exits 2 and writes nothing."""
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    for name in ("aging_groups.csv", "numbers_aging_groups.csv"):
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert written(runs.res3) == []
    assert runs.after == runs.before


def test_groups_stay_out_of_the_parameter_files(runs):
    """The stage writes no aging_params file, and the table has no claim column: a group is described and not tested."""
    assert runs.first.returncode == 0, runs.first.stderr
    assert not [n for n in written(runs.res1) if n.startswith("aging_params")]
    frame = groups_table(runs)
    assert not [c for c in frame.columns if "claim" in c.lower()]
    numbers = pd.read_csv(runs.res1 / "rq2" / "numbers_aging_groups.csv", dtype=str, keep_default_na=False)
    assert not numbers["name"].str.contains("claim").any()
    text = STAGE.read_text(encoding="utf-8")
    assert "write_aging_params" not in text  # the stage cannot write a parameter file


# ================================================================ Task 2: the grid rule and the aging rows of the four families
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
N_FINE = 12


def test_grid_rule():
    """All twelve bins at 100 hits and 30 parents give the twelve bins; a bin at 99 hits or 29 parents the five; a coarse reference below 100 none."""
    import aging_groups
    hits, parents = np.full(N_FINE, 100), np.full(N_FINE, 30)
    assert aging_groups.grid_for(hits, parents) == "12 bins"
    assert aging_groups.grid_for(hits * 50, parents * 50) == "12 bins"
    for b in (0, 5, 6, 11):  # one bin short of the hits, whichever bin it is: the five bins, because the coarse reference has hits
        short = hits.copy()
        short[b] = 99
        assert aging_groups.grid_for(short, parents) == "5 bins", b
        few = parents.copy()
        few[b] = 29
        assert aging_groups.grid_for(hits, few) == "5 bins", b
    # the coarse reference bin (30 to 90 days) holds the fine bins 5 and 6 (30-60 and 60-90 days)
    low = np.full(N_FINE, 1000)
    low[5], low[6] = 60, 39
    assert aging_groups.grid_for(low, parents) is None  # 99 hits in the coarse reference bin
    low[6] = 40
    assert aging_groups.grid_for(low, parents) == "5 bins"  # exactly 100
    thin = np.full(N_FINE, 5)
    assert aging_groups.grid_for(thin, np.full(N_FINE, 5)) is None
    spread = np.full(N_FINE, 5)
    spread[5] = 100
    assert aging_groups.grid_for(spread, np.full(N_FINE, 1)) == "5 bins"  # the parents do not matter for the coarse grid


def test_grid_rule_constants():
    """The constants of the rule are those fixed before any family row was computed; the coarse grid is the Phase 5 one."""
    import aging_groups
    from rq2lib import agekernel
    assert aging_groups.GRID_MIN_HITS == 100 and aging_groups.GRID_MIN_PARENTS == 30 and aging_groups.COARSE_REF_BIN == 1
    assert tuple(aging_groups.COARSE_EDGES) == tuple(agekernel.AGE_EDGES_DAYS) == (30, 90, 180, 365)
    assert aging_groups.N_REPS == 200


@pytest.fixture(scope="module")
def family_runs(runs):
    """A default run (families, bases and the figure) with 5 provisional replicates on the fixture, after the parameter files it draws."""
    assert runs.first.returncode == 0, runs.first.stderr
    stage = ROOT / "rq2_growth" / "aging.py"
    prep, res_a, res_b = runs.base / "res_prep", runs.base / "res_fam", runs.base / "res_nofig"
    made = run(stage, "--reps", 0, "--seeds", 0, "--provisional", data=runs.data, results=prep, cwd=runs.elsewhere)
    assert made.returncode == 0, made.stderr
    shutil.copytree(prep, res_a)
    shutil.copytree(prep, res_b)
    args = ("--reps", REPS, "--provisional")
    default = run(STAGE, *args, "--max-workers", 2, data=runs.data, results=res_a, cwd=runs.elsewhere)
    families_only = run(STAGE, "--groups", "families", *args, "--max-workers", 1, data=runs.data, results=res_b, cwd=runs.elsewhere)
    return SimpleNamespace(prep=prep, res=res_a, res_families=res_b, default=default, families_only=families_only)


def test_family_rows_on_fixture(family_runs):
    """Four families on three versions with their grid and the fine-bin minima that chose it; n/a with a fit_note where the rule gives none."""
    assert family_runs.default.returncode == 0, family_runs.default.stderr
    assert "aging_groups.png" in written(family_runs.res)
    assert not [n for n in written(family_runs.res) if n.startswith("aging_params") and n not in
                {f"aging_params_{v}.csv" for v in VERSIONS}]
    frame = pd.read_csv(family_runs.res / "rq2" / "aging_groups.csv", dtype=str, keep_default_na=False)
    rows = frame[frame["group"].isin(FAMILIES)]
    assert set(rows["group"]) == set(FAMILIES) and set(rows["version"]) == set(VERSIONS) and set(rows["window"]) == {"family"}
    seen = set()
    for (version, group), part in rows.groupby(["version", "group"]):
        grid = part["grid"].iloc[0]
        seen.add(grid)
        assert set(part["grid"]) == {grid} and set(part["min_hits_fine"]) != {""}, (version, group)
        enough = int(part["min_hits_fine"].iloc[0]) >= 100 and int(part["min_parents_fine"].iloc[0]) >= 30
        assert (grid == "12 bins") == enough, (version, group, grid)  # the rule written out again
        if grid == "12 bins":
            assert len(part) == 2 * 12 and set(part["ref_bin"]) == {"5"} and set(part["wide"]) == {"False"}
        elif grid == "5 bins":
            assert len(part) == 2 * 5 and set(part["ref_bin"]) == {"1"} and set(part["wide"]) == {"True"}
        else:
            assert grid == "none" and len(part) == 2 and set(part["value"]) == {""} and set(part["bin"]) == {""}
            assert part["fit_note"].ne("").all() and set(part["fit"]) == {"joint", "beta1"}
    assert seen <= {"12 bins", "5 bins", "none"}
    bases = frame[frame["group"].isin(BASES)]
    assert set(bases["min_hits_fine"]) == {""} and set(bases["grid"]) == {"5 bins"}  # a base never chooses its grid
    assert not [c for c in frame.columns if "claim" in c.lower()]
    numbers = pd.read_csv(family_runs.res / "rq2" / "numbers_aging_groups.csv", dtype=str, keep_default_na=False)
    run_level = numbers[numbers["version"] == ""].set_index("name")["value"]
    assert run_level["grid_min_hits"] == "100" and run_level["grid_min_parents"] == "30"


def test_model_of_two_families():
    """A parent of two families adds its hits to both family rows (as in Phase 5) and the pooled net holds it once."""
    import aging_groups
    from rq2lib import agefit, events, exposure
    def t(y, m, d):
        return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())

    nodes = [("a/root-l", t(2024, 1, 5), "Llama", "a", False), ("b/root-m", t(2024, 1, 6), "Mistral", "b", False),
             ("c/merge", t(2024, 2, 1), "Llama;Mistral", "c", False), ("d/only-l", t(2024, 2, 2), "Llama", "d", False),
             ("e/k1", t(2024, 3, 1), "Llama", "e", False), ("e/k2", t(2024, 3, 2), "Mistral", "e", False),
             ("e/k3", t(2024, 3, 3), "Llama", "e", False), ("e/k4", t(2024, 3, 4), "Llama", "e", False)]
    edges = [("a/root-l", "c/merge", "merge"), ("b/root-m", "c/merge", "merge"), ("c/merge", "e/k1", "finetune"),
             ("c/merge", "e/k2", "finetune"), ("c/merge", "e/k3", "finetune"), ("d/only-l", "e/k4", "finetune")]
    net = sim_helpers.make_net(nodes, edges)
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    ctx, ages = agefit.age_context(net, rep, bounds, months, "hand", "pooled4", edges_days=aging_groups.COARSE_EDGES)
    units = {family: mask for family, mask in aging_groups.family_units(net, rep)}
    assert list(units) == list(FAMILIES)
    ids = list(net.ids)
    assert units["Llama"][ids.index("c/merge")] and units["Mistral"][ids.index("c/merge")]
    llama = agefit.age_row(ctx, ages, node_mask=units["Llama"])["n_hits_all"]
    mistral = agefit.age_row(ctx, ages, node_mask=units["Mistral"])["n_hits_all"]
    pooled = agefit.age_row(ctx, ages, node_mask=agefit.dated_mask(rep))["n_hits_all"]
    assert (llama, mistral, pooled) == (5, 4, 6)  # the 3 hits on the merge parent are in both rows
    assert llama + mistral > pooled  # a model of two families counts in both rows, the pooled net once


def test_base_rows_do_not_move(runs, family_runs):
    """A default run writes the figure and the same base rows as --groups bases; --groups families writes the family rows and no figure."""
    assert family_runs.default.returncode == 0, family_runs.default.stderr
    assert runs.first.returncode == 0, runs.first.stderr
    bases_only = pd.read_csv(runs.res1 / "rq2" / "aging_groups.csv", dtype=str, keep_default_na=False)
    default = pd.read_csv(family_runs.res / "rq2" / "aging_groups.csv", dtype=str, keep_default_na=False)
    pick = lambda frame: frame[frame["group"].isin(BASES)].reset_index(drop=True)
    assert pick(default).equals(pick(bases_only))
    assert (family_runs.res / "rq2" / "aging_groups.png").stat().st_size > 10_000
    assert family_runs.families_only.returncode == 0, family_runs.families_only.stderr
    assert "aging_groups.png" not in written(family_runs.res_families)
    fam = pd.read_csv(family_runs.res_families / "rq2" / "aging_groups.csv", dtype=str, keep_default_na=False)
    assert set(fam["group"]) == set(FAMILIES)
    assert fam.equals(default[default["group"].isin(FAMILIES)].reset_index(drop=True))


# ================================================================ plan 07-22: the caption of aging_groups.png follows the recovery table
CAPTION_START = ("Attachment against a model's age since its pool entry, joint fit (kernel and curve together), dated parents only. Top row: the four "
                 "families on the whole window; bottom row: the four matched base models on their first 25 calendar months. Grey: the pooled four "
                 "families (twelve bins, reference 30-60 days). Solid: a group on the twelve bins; dashed: a group on the five bins (reference "
                 "30-90 days, flagged wide), chosen for each family by a rule on its hits (at least 100 hits and 30 parents in every one of the twelve "
                 "bins). Each curve is relative to its own reference bin and its own month factors, so groups are comparable in shape only; the "
                 "shaded bands are 95% two-way bootstrap limits (200 replicates), wide for a small group, and overlapping bands are not a difference. "
                 "No row claims that models age: a group is described, not tested. Bins younger than the reference bin carry the uploader's own "
                 "launch children; ")
CAPTION_END = " The beta = 1 rows are in aging_groups.csv."


def hand_recovery_frame(failed=(), n_bins=12):
    """An aging_recovery.csv frame read as text: one asserted step-bin row per bin, those in failed with passed False, and rows that are not
    step bins (a shape parameter that failed, a calibration bin) that the count must not take."""
    rows = [("asserted", "bin", str(b), "False" if b in failed else "True") for b in range(n_bins)]
    rows += [("asserted", "tau", "", "False"), ("calibration", "bin", "0", "False")]
    return pd.DataFrame(rows, columns=["role", "quantity", "bin", "passed"])


def hand_recovery(failed=(), n_bins=12, passes=None):
    """What the caption reads (aging_caveats.read_recovery's dict): the counts of the step bins of hand_recovery_frame and stage_passes, which
    is False when a bin failed unless passes says otherwise."""
    from rq2lib import aging_caveats
    return aging_caveats.recovery_facts(hand_recovery_frame(failed, n_bins), (not failed) if passes is None else passes)


def test_caption_follows_recovery():
    """The recovery clause of the caption is read from the recovery table: failed young bins, a pass under the count rule (no more misses than
    chance allows, not every bin back), failures that are not young, or a table that was not read; every other sentence is the committed text."""
    import aging_groups
    assert hasattr(aging_groups, "caption") and not hasattr(aging_groups, "FIGURE_CAPTION")
    young = aging_groups.caption(hand_recovery(failed=(0, 1)))
    passed = aging_groups.caption(hand_recovery())
    older = aging_groups.caption(hand_recovery(failed=(7, 9)))
    unread = aging_groups.caption(None)
    empty = aging_groups.caption(hand_recovery(n_bins=0))
    assert "the step-curve recovery failed in the youngest bins" in young and "aging_recovery.md" in young
    assert "the step curve passed the recovery check with no more misses than chance allows" in passed
    assert "every bin" not in passed and "failed" not in passed
    assert "failed in part, but not in the youngest bins" in older and "failed in the youngest bins" not in older
    assert "was not read" in unread and "does not say how well" in unread and "passed" not in unread and "failed" not in unread
    assert "records no bin of the step curve" in empty
    shape = aging_groups.caption(hand_recovery(passes=False))   # failed on tau, nu, beta or a flag, with no failed bin: never described as passed
    assert "did not pass the recovery check" in shape and "aging_recovery.md" in shape and "passed" not in shape.split(CAPTION_START)[1]
    texts = {"young": young, "passed": passed, "older": older, "unread": unread, "empty": empty, "shape": shape}
    assert len(set(texts.values())) == len(texts)
    for name, text in texts.items():
        assert text.startswith(CAPTION_START) and text.endswith(CAPTION_END), name
        assert "recovery failed there" not in text, name


def test_figure_draws_the_caption(monkeypatch):
    """groups_figure takes the recovery table and draws caption(recovery) as the text of the figure; without one it says it was not read."""
    import aging_groups
    import matplotlib.pyplot as plt
    monkeypatch.setattr(aging_groups, "read_pooled", lambda version: np.ones(12))
    frame = pd.DataFrame({"version": [], "group": [], "fit": [], "grid": [], "bin": [], "value": [], "lo": [], "hi": []})
    for recovery in (hand_recovery(failed=(0,)), hand_recovery(), None):
        fig = aging_groups.groups_figure(frame, ["no_swarm"], recovery)
        try:
            assert aging_groups.caption(recovery) in [t.get_text() for t in fig.texts]
        finally:
            plt.close(fig)


def test_recovery_is_read_once_or_none(tmp_path, monkeypatch):
    """read_recovery gives the counts of the aging_recovery.csv of the results folder with stage_passes of numbers_aging_recovery.csv, None when
    the table is not there, and refuses a provisional table, a provisional numbers file and a missing stage_passes (a ValueError naming the file)."""
    import aging_groups
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    assert aging_groups.read_recovery() is None
    folder = tmp_path / "rq2"
    folder.mkdir(exist_ok=True)
    table = hand_recovery_frame(failed=(1,))
    table["provisional"] = "False"
    table.to_csv(folder / "aging_recovery.csv", index=False, lineterminator="\n")
    numbers = "stage,version,family,series,name,value\naging_recovery,,,,provisional,False\n"
    (folder / "numbers_aging_recovery.csv").write_text(numbers, encoding="utf-8")
    with pytest.raises(ValueError, match="stage_passes"):
        aging_groups.read_recovery()
    (folder / "numbers_aging_recovery.csv").write_text(numbers + "aging_recovery,,,,stage_passes,0\n", encoding="utf-8")
    got = aging_groups.read_recovery()
    assert got == {"n_bins": 12, "n_failed": 1, "n_young": 1, "stage_passes": False}
    assert aging_groups.caption(got) == aging_groups.caption(hand_recovery(failed=(1,)))
    table["provisional"] = "True"
    table.to_csv(folder / "aging_recovery.csv", index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="aging_recovery.csv.*provisional|provisional.*aging_recovery.csv"):
        aging_groups.read_recovery()
    table["provisional"] = "False"
    table.to_csv(folder / "aging_recovery.csv", index=False, lineterminator="\n")
    (folder / "numbers_aging_recovery.csv").write_text(numbers.replace("provisional,False", "provisional,True") + "aging_recovery,,,,stage_passes,0\n",
                                                       encoding="utf-8")
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*provisional|provisional.*numbers_aging_recovery.csv"):
        aging_groups.read_recovery()
