"""Tests for the second fitness reading stage rq2_growth/aging_spread.py on the generated four-family dataset (AGE-01; D-05), plan 07-05.

The module fixture builds the dataset of tests/kernel_fixture.py with the kernel and fitness parameter files of tests/hubs_fixture.py,
runs the aging stage of plan 07-01 on it for the aging parameter file, writes a minimal fitness_{version}.csv (the Phase 6 pooled row
that the stage quotes), and runs the spread stage in subprocesses from a folder that is neither the repo root nor rq2_growth/, with
HFG_DATA at the dataset and HFG_RESULTS at temporary folders (list-form arguments, no PYTHONPATH): a provisional subset run with one
and with two workers, the same run without --provisional, and a run without the aging parameter file. The tests read what the stage
wrote: the rows of both kernel rows and the four matched bases, the null networks, the absence of any label, the exit codes, byte
identity across worker counts, and the wording of the note for hand-made rows above and below the null. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_spread.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hubs_fixture
from test_aging_fitness import make_row

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_spread.py"
AGING = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
SEEDS = 2
ARGS = ("--versions", "no_swarm", "--seeds", SEEDS, "--shuffles", 5, "--gain-reps", 5)
OUTPUTS = ("aging_fitness.csv", "aging_spread_null.csv", "numbers_aging_spread.csv", "aging_spread.md")
FITS = ("joint", "beta1")
BASES = ("base:Llama-3.1-8B", "base:Mistral-7B", "base:Qwen2.5-7B", "base:Gemma-2-9B")
NULL_COLUMNS = ["version", "kernel_fit", "seed", "fit_note", "fit_converged", "a", "beta", "pre_a", "pre_beta", "phi", "phi_converged",
                "lognormal_sigma", "n_pool", "n_hits", "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "provisional"]
SECONDARY_SENTENCE = "This is a secondary reading: it is not part of the decision rule and carries no label."


# ---------------------------------------------------------------- helpers
def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


def write_plain_fitness(results):
    """The Phase 6 table the stage quotes: one pooled row per version with a phi and a gain (the stage reads these two columns only)."""
    for i, version in enumerate(("full", "no_swarm", "quant_collapsed")):
        frame = pd.DataFrame({"version": version, "reading": ["pooled", "Llama"], "phi": [0.0503 + i, 0.054], "gain": [0.0738 + i, 0.077]})
        frame.to_csv(Path(results) / "rq2" / f"fitness_{version}.csv", index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and the parameter files, then run the stage: 1 worker, 2 workers, without --provisional, and without aging params."""
    base = tmp_path_factory.mktemp("aging_spread")
    before = listing(REPO_RESULTS)
    data, results, _ = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    made = run(AGING, "--versions", "no_swarm", "--reps", 0, "--seeds", 0, "--provisional", data=data, results=results, cwd=elsewhere)
    assert made.returncode == 0, made.stderr
    write_plain_fitness(results)
    folders = {}
    for name in ("res1", "res2", "res3", "res4"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res4"] / "rq2" / "aging_params_no_swarm.csv").unlink()
    out = {}
    for key, res, workers, extra in (("first", "res1", 1, ("--provisional",)), ("second", "res2", 2, ("--provisional",)),
                                     ("refused", "res3", 1, ()), ("missing", "res4", 1, ("--provisional",))):
        out[key] = run(STAGE, *ARGS, "--max-workers", workers, *extra, data=data, results=folders[res], cwd=elsewhere)
    return SimpleNamespace(base=base, before=before, after=listing(REPO_RESULTS), **folders, **out)


# ---------------------------------------------------------------- the stage on the fixture
def test_spread_stage_fixture(runs):
    """The subset run exits 0 and writes the four outputs: both kernel rows, the pooled reading and the four bases, 2 null networks per row."""
    assert runs.first.returncode == 0, runs.first.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).is_file(), name
    spread = read(runs.res1, "aging_fitness.csv")
    assert len(spread) == len(FITS) * (1 + len(BASES)) and set(spread["version"]) == {"no_swarm"}
    for fit in FITS:
        assert list(spread.loc[spread["kernel_fit"] == fit, "group"]) == ["pooled", *BASES]
    assert set(spread["reading"]) == {"secondary"} and set(spread["provisional"]) == {"True"}
    pooled = spread[spread["group"] == "pooled"]
    assert (pooled["phi"].astype(float) > 0).all() and (pooled["n_pool"].astype(int) > 0).all()
    np.testing.assert_allclose(pooled["phi_plain"].astype(float), 1.0503, atol=1e-9)  # quoted from the fitness_no_swarm.csv pooled row
    np.testing.assert_allclose(pooled["gain_plain"].astype(float), 1.0738, atol=1e-9)
    null = read(runs.res1, "aging_spread_null.csv")
    assert list(null.columns) == NULL_COLUMNS and len(null) == len(FITS) * SEEDS
    assert sorted(set(null["seed"])) == ["501", "502"] and set(null["kernel_fit"]) == set(FITS)
    numbers = read(runs.res1, "numbers_aging_spread.csv")
    assert set(numbers["stage"]) == {"aging_spread"} and len(numbers) > 0
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_bases_have_no_null(runs):
    """The matched bases read the pooled aged reading inside their unit: their null cells are empty and the note shows n/a."""
    assert runs.first.returncode == 0, runs.first.stderr
    spread = read(runs.res1, "aging_fitness.csv")
    bases = spread[spread["group"] != "pooled"]
    assert len(bases) == len(FITS) * len(BASES)
    for column in ("phi_null_p97_5", "phi_null_max", "gain_null_max", "phi_rank_p"):
        assert set(bases[column]) == {""}, column
    pooled = spread[spread["group"] == "pooled"]
    assert (pooled["phi_null_max"] != "").all() and (pooled["phi_rank_p"] != "").all()
    assert "n/a" in (runs.res1 / "rq2" / "aging_spread.md").read_text(encoding="utf-8")


def test_no_label_anywhere(runs):
    """No column of the two tables and no number name holds 'label'; the note holds the secondary-reading sentence and gives no rule label."""
    assert runs.first.returncode == 0, runs.first.stderr
    for name in ("aging_fitness.csv", "aging_spread_null.csv"):
        assert not [c for c in read(runs.res1, name).columns if "label" in c.lower()], name
    numbers = read(runs.res1, "numbers_aging_spread.csv")
    assert not [n for n in numbers["name"] if "label" in n.lower()]
    note = (runs.res1 / "rq2" / "aging_spread.md").read_text(encoding="utf-8")
    assert SECONDARY_SENTENCE in note and "secondary reading" in note
    for word in ("confirms", "proves", "fitness_only"):
        assert word not in note, word
    spread = read(runs.res1, "aging_fitness.csv")
    assert not ({"M0", "M1", "M2", "fitness_only"} & set(spread.to_numpy().ravel()))


def test_partial_needs_provisional(runs):
    """The subset run without --provisional exits 2, says so, and writes nothing."""
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert not [p for p in runs.res3.rglob("*") if p.name in OUTPUTS]


def test_missing_aging_params_exits_1(runs):
    """Without aging_params_{version}.csv the stage exits 1, names the stage that writes it (plan 07-01) and writes nothing."""
    assert runs.missing.returncode == 1, runs.missing.stderr
    assert "aging.py" in runs.missing.stderr and "07-01" in runs.missing.stderr
    assert not [p for p in runs.res4.rglob("*") if p.name in OUTPUTS]


def test_byte_identical(runs):
    """--max-workers 1 and 2 write the same bytes for all four outputs."""
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name


# ---------------------------------------------------------------- the note
def hand_frames(phi, gain, null_phi, null_gain):
    """A spread frame (both kernel rows of no_swarm, pooled only) and a null frame whose values are given, for the wording test."""
    import aging_spread
    from rq2lib import aging_fitness
    rows = [make_row("no_swarm", "pooled", fit, phi=phi, gain=gain, phi_null_p97_5=null_phi, phi_null_max=null_phi,
                     gain_null_max=null_gain, provisional=False) for fit in FITS]
    null = []
    for fit in FITS:
        for seed in (501, 502):
            null.append({"version": "no_swarm", "kernel_fit": fit, "seed": seed, "fit_note": "", "fit_converged": True, "a": 0.1,
                         "beta": 1.0, "pre_a": 0.1, "pre_beta": 1.0, "phi": null_phi * (0.5 + 0.5 * (seed - 501)), "phi_converged": True,
                         "lognormal_sigma": 0.01, "n_pool": 1000, "n_hits": 900, "n_selected": 10, "hit_coverage": 0.5,
                         "sd_log_eta_selected": 0.1, "gain": null_gain * (0.5 + 0.5 * (seed - 501))})
    return aging_spread.render_note(aging_fitness.spread_frame(rows), aging_spread.null_frame(null, False), ["no_swarm"], 2, False)


def test_note_wording_both_ways():
    """Rows above the largest null value get the sentence that says so; rows below get the other; neither says confirms or proves."""
    above = hand_frames(phi=0.09, gain=0.05, null_phi=0.001, null_gain=0.002)
    below = hand_frames(phi=0.0005, gain=0.05, null_phi=0.001, null_gain=0.002)
    assert "both lie above the largest value" in above and "both lie above the largest value" not in below
    assert "does not lie above the largest value" in below and "does not lie above the largest value" not in above
    for text in (above, below):
        assert SECONDARY_SENTENCE in text
        for word in ("confirms", "proves", "confirmed", "proved"):
            assert word not in text, word
        assert "family x entry-month" in text  # the cohort caveat


def test_note_says_when_the_spread_cannot_be_planted():
    """A beta = 1 spread that is not plantable is named, with the consequence for Phase 8's M3."""
    small = hand_frames(phi=0.001, gain=0.05, null_phi=0.0001, null_gain=0.002)
    big = hand_frames(phi=0.09, gain=0.05, null_phi=0.0001, null_gain=0.002)
    assert "cannot be grown from the measured spread" in small and "cannot be grown from the measured spread" not in big
    assert "plantable" in big
