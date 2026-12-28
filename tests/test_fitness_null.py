"""Tests for the M1 null stage rq2_growth/fitness_null.py on the generated four-family dataset (FIT-02, FIT-03; D-05, D-06, D-19,
D-20), plans 06-02 (tracer) and 06-04 (hold-out gain, dedupe columns, per-family rows, CCDF table, note).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files, a frozen official list),
copies the params files into three result folders and runs the stage in subprocesses from a folder that is neither the repo root nor
rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at one of the copies: a subset run (no_swarm, 2 seeds, --provisional) with
1 worker and again with 2 workers, and the same subset without --provisional. The tests read the written files: the table layout
(pooled headline row and four secondary family rows per seed), the CCDF table, the numbers file with its bands and rank-p resolution,
the note, byte identity of all four outputs across worker counts, the refusal of an unmarked partial run, and the planted a of the
null (read back from the numbers file) against the primary row of the params file. The signals of one simulated net are also read
through rq2lib.fitness_sim directly (the keys of plan 06-02 keep their values). Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_null.py
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "fitness_null.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
TABLE_COLUMNS = ["version", "seed", "reading", "role", "kernel_a_planted", "kernel_a", "kernel_beta", "kernel_fit_note", "phi",
                 "phi_converged", "sd_log_eta", "n_pool", "n_selected", "node_share", "n_hits", "hit_share", "n_multi_family",
                 "n_cohorts", "n_merged_cohorts", "pre_kernel_a", "pre_kernel_beta", "n_post_hits", "gain", "gain_shuffle",
                 "phi_dedupe", "gain_dedupe", "dedupe_kernel_beta", "provisional"]
OUTPUT_NAMES = ("fitness_null.csv", "fitness_null_ccdf.csv", "numbers_fitness_null.csv", "fitness_null.md")
READINGS = ("pooled", "Llama", "Mistral", "Qwen", "Gemma")
BAND_STATISTICS = ("phi", "sd_log_eta", "gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "kernel_beta")
SEEDS = 2
ARGS = ("--versions", "no_swarm", "--seeds", SEEDS)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(runs, key, name):
    return pd.read_csv(getattr(runs, key) / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and run the stage: 1 worker, 2 workers (both --provisional) and 1 worker without --provisional."""
    base = tmp_path_factory.mktemp("fitness_null")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    folders = {}
    for name in ("res1", "res2", "res3"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    out = {}
    for key, workers, provisional in (("first", 1, True), ("second", 2, True), ("third", 1, False)):
        extra = ("--provisional",) if provisional else ()
        res = folders[{"first": "res1", "second": "res2", "third": "res3"}[key]]
        out[key] = fitness_fixture.run(STAGE, *ARGS, "--max-workers", workers, *extra, data=data, results=res, cwd=base / "elsewhere")
    return SimpleNamespace(base=base, data=data, expected=expected, before=before, after=listing(REPO_RESULTS), **folders, **out)


def test_null_stage_end_to_end(runs):
    """The subset run exits 0 and writes the table (pooled headline and four secondary family rows per seed) and the numbers."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs, "res1", "fitness_null")
    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == SEEDS * len(READINGS)
    assert set(table["version"]) == {"no_swarm"} and set(table["provisional"]) == {"True"}
    pooled = table[table["reading"] == "pooled"]
    assert list(pooled["seed"]) == ["1", "2"]
    assert np.isfinite(pooled["kernel_beta"].astype(float)).all()
    assert (pooled["phi"].astype(float) >= 1e-6).all()
    assert (pooled["n_pool"].astype(int) > 0).all() and (pooled["n_hits"].astype(int) > 0).all()
    numbers = read(runs, "res1", "numbers_fitness_null")
    assert set(numbers["stage"]) == {"fitness_null"}
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "pooled") & (numbers["name"] == "n_seeds")]
    assert list(row["value"]) == [str(SEEDS)]
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_null_columns_and_readings(runs):
    """Readings pooled (headline) and the four families (secondary); the hold-out and dedupe columns are finite on the pooled rows."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs, "res1", "fitness_null")
    assert list(table["reading"].iloc[:len(READINGS)]) == list(READINGS)  # seed 1: pooled first, then the families in order
    assert set(table.loc[table["reading"] == "pooled", "role"]) == {"headline"}
    assert set(table.loc[table["reading"] != "pooled", "role"]) == {"secondary"}
    pooled = table[table["reading"] == "pooled"]
    for column in ("gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "pre_kernel_a", "pre_kernel_beta", "dedupe_kernel_beta"):
        assert np.isfinite(pooled[column].astype(float)).all(), column
    assert (pooled["n_post_hits"].astype(int) > 0).all()
    assert (pooled["gain"].astype(float).abs() < 0.2).all()  # M1 has no fitness: the held-out gain per hit sits near 0
    planted = float(runs.expected["primary_a"]["no_swarm"])
    np.testing.assert_allclose(table["kernel_a_planted"].astype(float), planted, rtol=1e-7)


def test_null_ccdf(runs):
    """The CCDF table has 61 rows per (version, seed) for the pooled reading, shares non-increasing in eta."""
    assert runs.first.returncode == 0, runs.first.stderr
    ccdf = read(runs, "res1", "fitness_null_ccdf")
    assert list(ccdf.columns) == ["version", "seed", "reading", "eta", "share"]
    assert set(ccdf["reading"]) == {"pooled"}
    assert len(ccdf) == 61 * SEEDS
    for _, part in ccdf.groupby("seed"):
        assert len(part) == 61
        eta, share = part["eta"].astype(float).to_numpy(), part["share"].astype(float).to_numpy()
        assert (np.diff(eta) > 0).all()
        assert np.isfinite(share).all() and (np.diff(share) <= 0).all()
        assert share[0] == pytest.approx(1.0) and 0 <= share[-1] <= 1


def test_null_numbers_bands(runs):
    """rank_p_resolution is 1 / (1 + seeds) for every (version, reading), and each statistic has its band rows (phi_p97_5 among them)."""
    assert runs.first.returncode == 0, runs.first.stderr
    numbers = read(runs, "res1", "numbers_fitness_null")
    for reading in READINGS:
        part = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == reading)]
        resolution = part[part["name"] == "rank_p_resolution"]
        assert len(resolution) == 1 and float(resolution["value"].iloc[0]) == pytest.approx(1 / 3, rel=1e-7), reading
        names = set(part["name"])
        for statistic in BAND_STATISTICS:
            for suffix in ("n", "mean", "sd", "p2_5", "p50", "p97_5", "min", "max"):
                assert f"{statistic}_{suffix}" in names, (reading, statistic, suffix)
    assert "phi_p97_5" in set(numbers.loc[numbers["family"] == "pooled", "name"])


def test_null_note(runs):
    """fitness_null.md states what the null is not (no uploader clustering), the D-20 caveat, the rank-p resolution and the seeds."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness_null.md").read_text(encoding="utf-8")
    assert "D-20" in text and "not restricted to a family" in text
    assert "clustering" in text and "necessary, not sufficient" in text
    assert "1/3" in text  # the rank-p resolution of the 2-seed run
    assert "M1" in text and "2 seeds" in text
    assert "proves" not in text


def test_null_needs_provisional(runs):
    """The same subset without --provisional exits 2 and writes none of the four files."""
    assert runs.third.returncode == 2, runs.third.stderr
    assert "--provisional" in runs.third.stderr
    for name in OUTPUT_NAMES:
        assert not (runs.res3 / "rq2" / name).exists()


def test_null_byte_identical(runs):
    """1 worker and 2 workers write the same bytes in every output (the output does not depend on the worker count)."""
    assert runs.first.returncode == 0 and runs.second.returncode == 0, runs.second.stderr
    for name in OUTPUT_NAMES:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name


def test_null_m1_a_from_primary_row(runs):
    """The a of the simulated M1 net is the primary row's a of the version's params file (read back from the numbers file)."""
    numbers = read(runs, "res1", "numbers_fitness_null")
    row = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "pooled") & (numbers["name"] == "a_planted")]
    assert len(row) == 1
    assert float(row["value"].iloc[0]) == pytest.approx(runs.expected["primary_a"]["no_swarm"], rel=1e-7)
    assert runs.expected["primary_a"]["no_swarm"] != 1.0  # the fixture's primary a is not the simulator's default


# ---------------------------------------------------------------- the chain on one simulated net
OLD_KEYS = ("kernel_a", "kernel_beta", "kernel_fit_note", "phi", "phi_converged", "sd_log_eta", "n_pool", "n_selected", "node_share",
            "n_hits", "hit_share", "n_multi_family", "n_cohorts", "n_merged_cohorts", "ccdf")
NEW_KEYS = ("pre_kernel_a", "pre_kernel_beta", "n_post_hits", "gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "dedupe_kernel_beta")
# recorded from net_signals of plan 06-02 on this sim (4,000-node M1 net on the bursty schedule, seed ("holdout_test", 1))
RECORDED = {"kernel_a": 0.9159493993127089, "kernel_beta": 0.9656560435600682, "phi": 0.010434410654820245,
            "sd_log_eta": 0.29620141610087153, "n_pool": 4000, "n_selected": 62, "node_share": 0.0155, "n_hits": 3995,
            "hit_share": 0.33591989987484355, "n_multi_family": 0, "n_cohorts": 10, "n_merged_cohorts": 1}
# the last digits of log and exp differ between systems and move where the searches stop; fit_phi searches log phi with xatol
# 1e-6, so phi is no sharper than that. Results are printed with 3 digits. Every other recorded value keeps 1e-9.
RECORDED_REL = {"kernel_a": 1e-8, "kernel_beta": 1e-8, "sd_log_eta": 1e-8, "phi": 1e-4}
SIM_END = "1971-01-01T00:00:00Z"
SIM_CUTOFF = "1970-08-01T00:00:00Z"
_SIM = {}


def sim():
    if "net" not in _SIM:
        import load
        from sim_helpers import bursty_schedule
        _SIM["net"] = load.simulate(bursty_schedule(4000, n_roots=5, months=12, burst_share=0.2), "M1", a=1.0, seed=("holdout_test", 1))
    return _SIM["net"]


def test_net_signals_keys_kept():
    """net_signals still returns every 06-02 key with its 06-02 value, equal to reading_signals(prepare(...)), plus the new keys."""
    from rq2lib import fitness_sim
    net = sim()
    old = fitness_sim.net_signals(net, "v", "k", end=SIM_END, cutoff=SIM_CUTOFF)
    new = fitness_sim.reading_signals(fitness_sim.prepare(net, "v", "k", end=SIM_END), cutoff=SIM_CUTOFF)
    assert set(OLD_KEYS) <= set(old) and set(NEW_KEYS) <= set(old)
    assert set(old) == set(new)
    for key in old:
        np.testing.assert_array_equal(np.asarray(old[key]), np.asarray(new[key]), err_msg=key)
    for key, value in RECORDED.items():
        assert old[key] == pytest.approx(value, rel=RECORDED_REL.get(key, 1e-9)), key
    assert old["kernel_fit_note"] == "" and old["ccdf"].shape == (61,)
    for key in ("pre_kernel_a", "pre_kernel_beta", "gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "dedupe_kernel_beta"):
        assert np.isfinite(old[key]), key
    assert old["n_post_hits"] > 50
    assert abs(old["gain"]) < 0.05  # M1 has no fitness, so the held-out gain per hit sits near 0


def test_reading_signals_switches():
    """cutoff None leaves the hold-out keys NaN and dedupe False the dedupe keys, without changing any other key."""
    from rq2lib import fitness_sim
    prep = fitness_sim.prepare(sim(), "v", "k", end=SIM_END)
    full = fitness_sim.reading_signals(prep, cutoff=SIM_CUTOFF)
    no_cut = fitness_sim.reading_signals(prep, cutoff=None)
    no_dedupe = fitness_sim.reading_signals(prep, cutoff=SIM_CUTOFF, dedupe=False)
    for key in ("pre_kernel_a", "pre_kernel_beta", "gain", "gain_shuffle", "gain_dedupe"):
        assert np.isnan(no_cut[key]), key
    assert no_cut["n_post_hits"] == 0
    for key in ("phi_dedupe", "gain_dedupe", "dedupe_kernel_beta"):
        assert np.isnan(no_dedupe[key]), key
    for key in OLD_KEYS:
        np.testing.assert_array_equal(np.asarray(full[key]), np.asarray(no_cut[key]), err_msg=key)
        np.testing.assert_array_equal(np.asarray(full[key]), np.asarray(no_dedupe[key]), err_msg=key)
    for key in ("pre_kernel_a", "pre_kernel_beta", "gain", "gain_shuffle"):
        assert full[key] == no_dedupe[key], key


def test_dedupe_chain_uses_the_mask(monkeypatch):
    """The dedupe columns come from the hits that groups.dedupe_hit_mask keeps: halving the hits moves them, and not the other keys."""
    from rq2lib import fitness_sim, groups
    prep = fitness_sim.prepare(sim(), "v", "k", end=SIM_END)
    base = fitness_sim.reading_signals(prep, cutoff=SIM_CUTOFF)
    assert base["phi_dedupe"] == base["phi"] and base["dedupe_kernel_beta"] == base["kernel_beta"]  # nothing is duplicated on this net
    every_other = np.arange(len(prep["ctx"]["hit_edge"])) % 2 == 0
    monkeypatch.setattr(groups, "dedupe_hit_mask", lambda ctx, net: every_other)
    halved = fitness_sim.reading_signals(fitness_sim.prepare(sim(), "v", "k", end=SIM_END), cutoff=SIM_CUTOFF)
    for key in ("phi", "kernel_beta", "gain", "gain_shuffle", "n_post_hits"):
        assert halved[key] == base[key], key
    assert halved["dedupe_kernel_beta"] != halved["kernel_beta"]
    assert halved["phi_dedupe"] != halved["phi"] and halved["gain_dedupe"] != halved["gain"]
    assert np.isfinite([halved["phi_dedupe"], halved["gain_dedupe"], halved["dedupe_kernel_beta"]]).all()
