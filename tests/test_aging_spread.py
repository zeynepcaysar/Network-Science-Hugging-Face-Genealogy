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
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hubs_fixture
from test_aging_caveats import write_aging, write_recovery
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
    write_aging(results / "rq2")      # the numbers files the note reads for its two caveat sentences (the names of plan 07-19)
    write_recovery(results / "rq2")
    folders = {}
    for name in ("res1", "res2", "res3", "res4", "res5", "res6", "res7"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res4"] / "rq2" / "aging_params_no_swarm.csv").unlink()
    write_recovery(folders["res5"] / "rq2", bins={"no_swarm": (0.2, 0.3)})   # other numbers behind the two sentences
    write_recovery(folders["res6"] / "rq2", drop="default_step")             # the file as the first recovery run wrote it: no default-step name
    (folders["res7"] / "rq2" / "numbers_aging.csv").unlink()
    out = {}
    for key, res, workers, extra in (("first", "res1", 1, ("--provisional",)), ("second", "res2", 2, ("--provisional",)),
                                     ("refused", "res3", 1, ()), ("missing", "res4", 1, ("--provisional",)),
                                     ("other", "res5", 1, ("--provisional",)), ("no_step", "res6", 1, ("--provisional",)),
                                     ("no_cut", "res7", 1, ("--provisional",))):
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


# ---------------------------------------------------------------- the two caveat sentences (plan 07-22: the degree cut and the simulator step)
# the values of the numbers files that write_aging and write_recovery of tests/test_aging_caveats.py put into the fixture folders
CUT_NO_SWARM = "2,051 children on `no_swarm`, holding 86.7% of the edges of the dated parents"      # k_trunc 2051, hit share 0.86650844
STEP_LAG_NO_SWARM = ("4.5% to 5.4% in age bin 0", "0.8% to 1.0% in age bin 1")       # 0.045 and 0.008, joint setting x 1.2
STEP_STEPS = ("default step (0.01)", "a step of 0.00125")


def note_paragraphs(folder):
    return (folder / "rq2" / "aging_spread.md").read_text(encoding="utf-8").split("\n\n")


def test_spread_note_has_both_sentences(runs):
    """aging_spread.md holds the degree-cut sentence and the step-lag sentence once each, as one paragraph right after the paragraph on how
    the networks without fitness are grown; both read their numbers from the numbers files of the folder."""
    assert runs.first.returncode == 0, runs.first.stderr
    paragraphs = note_paragraphs(runs.res1)
    where = next(i for i, p in enumerate(paragraphs) if p.startswith("Phi (the overdispersion"))
    caveat = paragraphs[where + 1]
    assert caveat.startswith("The aging curve behind ") and CUT_NO_SWARM in caveat, caveat[:300]
    for phrase in ("applied above the cut, where it was not fitted", "extrapolated for the largest hubs", "Networks grown for ",
                   "the 12-step curve at the simulator's default step", *STEP_LAG_NO_SWARM, *STEP_STEPS, "exact in-batch draws"):
        assert phrase in caveat, phrase
        assert "\n\n".join(paragraphs).count(phrase) == 1, phrase
    assert paragraphs[where + 2].startswith("This is a secondary reading")


def test_spread_render_note_caveats_keyword():
    """render_note takes the sentences through a keyword caveats (default empty): without it the text is the one of the code before, with it
    the sentences are one paragraph and nothing else moves."""
    import inspect
    import aging_spread
    assert "caveats" in inspect.signature(aging_spread.render_note).parameters
    plain = hand_frames(phi=0.09, gain=0.05, null_phi=0.001, null_gain=0.002)
    both = hand_frames(phi=0.09, gain=0.05, null_phi=0.001, null_gain=0.002, caveats=["First sentence.", "Second sentence."])
    assert "First sentence. Second sentence." in both and "First sentence" not in plain
    assert both.replace("\n\nFirst sentence. Second sentence.", "") == plain
    assert both.count("\n\n") == plain.count("\n\n") + 1


def test_spread_tables_unchanged(runs):
    """Other numbers behind the two sentences change the note and no byte of the three tables (the note sentences enter render_note only)."""
    for done in (runs.first, runs.other):
        assert done.returncode == 0, done.stderr
    for name in OUTPUTS[:3]:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res5 / "rq2" / name).read_bytes(), name
    mine, other = note_paragraphs(runs.res1), note_paragraphs(runs.res5)
    assert mine != other and "20.0% to 24.0% in age bin 0" in "\n\n".join(other)
    assert [p for p in mine if "Networks grown for" not in p] == [p for p in other if "Networks grown for" not in p]


def test_spread_needs_caveat_inputs(runs):
    """A numbers_aging_recovery.csv without the default-step names, or no numbers_aging.csv, stops the stage with exit 1 before any task, names
    the file and writes nothing."""
    for done, folder, name in ((runs.no_step, runs.res6, "numbers_aging_recovery.csv"), (runs.no_cut, runs.res7, "numbers_aging.csv")):
        assert done.returncode == 1, (name, done.stderr)
        assert name in done.stderr, done.stderr
        assert "done in" not in done.stdout, name  # no task was started
        assert not [p for p in folder.rglob("*") if p.name in OUTPUTS], name
    assert "default_step" in runs.no_step.stderr


# ---------------------------------------------------------------- the note
def hand_frames(phi, gain, null_phi, null_gain, **kwargs):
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
    return aging_spread.render_note(aging_fitness.spread_frame(rows), aging_spread.null_frame(null, False), ["no_swarm"], 2, False, **kwargs)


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


# ================================================================ plan 07-14: the second fitness reading per family (--families)
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
FAMILY_GRIDS = {"Llama": "12 bins", "Mistral": "5 bins", "Qwen": "none", "Gemma": "12 bins"}  # a hand-made aging_groups.csv
FAMILY_OUTPUTS = ("aging_spread_families.csv", "numbers_aging_spread_families.csv", "aging_spread_families.md")
FAMILY_ARGS = ("--families", "--versions", "no_swarm", "--shuffles", 5, "--gain-reps", 5)
FAMILY_COLUMNS = ["version", "group", "kernel_fit", "a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits",
                  "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_null_p97_5",
                  "phi_null_max", "gain_null_max", "phi_rank_p", "phi_plain", "gain_plain", "reading", "cutoff", "aging_point_id",
                  "provisional", "grid", "n_post_hits", "fit_note"]
NULL_FIELDS = ("phi_null_p97_5", "phi_null_max", "gain_null_max", "phi_rank_p", "aging_point_id")
PLAIN_PHI = {"Llama": 0.054, "Mistral": 0.061, "Qwen": 0.047, "Gemma": 0.071}
PLAIN_GAIN = {"Llama": 0.077, "Mistral": 0.081, "Qwen": 0.069, "Gemma": 0.083}


def write_groups(results, grids=FAMILY_GRIDS, provisional=False, skip=(), versions=("full", "no_swarm", "quant_collapsed")):
    """A hand-made aging_groups.csv: the columns the stage reads (version, group, window, grid, fit, provisional), a row per version, family and fit."""
    rows = [{"version": v, "group": f, "window": "family", "grid": g, "fit": fit, "provisional": str(provisional)}
            for v in versions for f, g in grids.items() if f not in skip for fit in FITS]
    pd.DataFrame(rows).to_csv(Path(results) / "rq2" / "aging_groups.csv", index=False, lineterminator="\n")


def write_family_fitness(results):
    """fitness_{version}.csv with the pooled row and one row per family (reading = the family), each with its own phi and gain."""
    for i, version in enumerate(("full", "no_swarm", "quant_collapsed")):
        frame = pd.DataFrame({"version": version, "reading": ["pooled", *FAMILIES], "phi": [0.0503 + i, *PLAIN_PHI.values()],
                              "gain": [0.0738 + i, *PLAIN_GAIN.values()]})
        frame.to_csv(Path(results) / "rq2" / f"fitness_{version}.csv", index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def family_runs(runs, tmp_path_factory):
    """The dataset of the `runs` fixture with family inputs added, and the runs of --families: 1 and 2 workers, without --provisional, and
    with a missing, a provisional and an incomplete aging_groups.csv; plus a copy of the plain run's folder that the flag runs in."""
    assert runs.first.returncode == 0, runs.first.stderr
    base = tmp_path_factory.mktemp("aging_spread_families")
    data = runs.base / "data"
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    folders = {}
    for name in ("one", "two", "refused", "no_groups", "no_pooled", "provisional_groups", "lacking", "after_plain"):
        folders[name] = base / name
        shutil.copytree(runs.res1, folders[name])  # the plain run's folder: the pooled spread file the family rows are quoted against is in it
        write_family_fitness(folders[name])
        write_groups(folders[name], provisional=name == "provisional_groups", skip=("Gemma",) if name == "lacking" else ())
    (folders["no_groups"] / "rq2" / "aging_groups.csv").unlink()
    (folders["no_pooled"] / "rq2" / "aging_fitness.csv").unlink()
    plain_before = {n: (folders["after_plain"] / "rq2" / n).read_bytes() for n in OUTPUTS}
    out = {}
    for key, res, workers, extra in (("first", "one", 1, ("--provisional",)), ("second", "two", 2, ("--provisional",)),
                                     ("refused", "refused", 1, ()), ("no_groups", "no_groups", 1, ("--provisional",)), ("no_pooled", "no_pooled", 1, ("--provisional",)),
                                     ("provisional_groups", "provisional_groups", 1, ("--provisional",)),
                                     ("lacking", "lacking", 1, ("--provisional",)), ("after_plain", "after_plain", 1, ("--provisional",))):
        out[key] = run(STAGE, *FAMILY_ARGS, "--max-workers", workers, *extra, data=data, results=folders[res], cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, plain_before=plain_before, elsewhere=elsewhere, ran=out, **folders)


def test_families_flag_fixture(family_runs):
    """--families writes exactly the three family files: four families and both kernel rows, reading secondary, empty null columns, a grid each."""
    assert family_runs.ran["first"].returncode == 0, family_runs.ran["first"].stderr
    for name in FAMILY_OUTPUTS:
        assert (family_runs.one / "rq2" / name).is_file(), name
    written = {p.name for p in (family_runs.one / "rq2").iterdir()} - {p.name for p in (family_runs.refused / "rq2").iterdir()}
    assert written == set(FAMILY_OUTPUTS)  # the refused run's folder is the plain run's folder untouched
    table = read(family_runs.one, "aging_spread_families.csv")
    assert list(table.columns) == FAMILY_COLUMNS
    assert len(table) == len(FAMILIES) * len(FITS)
    for fit in FITS:
        assert list(table.loc[table["kernel_fit"] == fit, "group"]) == list(FAMILIES)
    assert set(table["version"]) == {"no_swarm"} and set(table["reading"]) == {"secondary"} and set(table["provisional"]) == {"True"}
    for column in NULL_FIELDS:
        assert set(table[column]) == {""}, column  # a family is not tested: no null network, no rank p
    assert dict(zip(table["group"], table["grid"])) == FAMILY_GRIDS
    assert (table["n_pool"].astype(int) > 0).all() and (table["n_hits"].astype(int) > 0).all()  # the counts are there on every row
    assert (table["n_post_hits"].astype(int) >= 0).all()
    assert not (set(table["group"]) & {"pooled"})


def test_workers_give_identical_bytes(family_runs):
    for done in (family_runs.ran["first"], family_runs.ran["second"]):
        assert done.returncode == 0, done.stderr
    for name in FAMILY_OUTPUTS:
        assert (family_runs.one / "rq2" / name).read_bytes() == (family_runs.two / "rq2" / name).read_bytes(), name


def test_family_spread_cutoffs():
    """FAMILY_MIN_SELECTED is 100 and FAMILY_MIN_POST_HITS 1000: one below the first blanks phi, one below the second the gain, counts stay;
    a fit without an estimate blanks both and keeps its fit_note."""
    import aging_spread
    assert aging_spread.FAMILY_MIN_SELECTED == 100 and aging_spread.FAMILY_MIN_POST_HITS == 1000
    nan = float("nan")

    def row(**over):
        base = {"phi": 0.05, "phi_converged": True, "sd_log_eta_selected": 0.3, "n_selected": 100, "n_pool": 5000, "n_hits": 8000,
                "gain": 0.02, "gain_lo": 0.01, "gain_hi": 0.03, "gain_shuffle_p95": 0.004, "n_post_hits": 1000, "fit_note": ""}
        base.update(over)
        return aging_spread.cut_off(base)

    both = row()
    assert both["phi"] == 0.05 and both["gain"] == 0.02
    low_phi = row(n_selected=99)
    assert np.isnan(low_phi["phi"]) and np.isnan(low_phi["sd_log_eta_selected"]) and low_phi["gain"] == 0.02 and low_phi["n_selected"] == 99
    low_gain = row(n_post_hits=999)
    assert np.isnan(low_gain["gain"]) and np.isnan(low_gain["gain_lo"]) and np.isnan(low_gain["gain_hi"]) and np.isnan(low_gain["gain_shuffle_p95"])
    assert low_gain["phi"] == 0.05 and low_gain["n_post_hits"] == 999
    no_fit = row(fit_note="no hit in the reference bin")
    assert np.isnan(no_fit["phi"]) and np.isnan(no_fit["gain"]) and no_fit["fit_note"] == "no hit in the reference bin"
    assert no_fit["n_pool"] == 5000 and no_fit["n_hits"] == 8000 and no_fit["n_selected"] == 100 and no_fit["n_post_hits"] == 1000
    pre_only = row(fit_note="pre-cutoff: no hits", gain=nan)  # the months before the cutoff have no fit: phi stays, there is no gain
    assert pre_only["phi"] == 0.05 and np.isnan(pre_only["gain"])


def test_family_grid_reader(tmp_path):
    """The grid of a family is read from aging_groups.csv: twelve bins with the reference bin 30-60 days, five bins with 30-90 days, none."""
    import aging_spread
    from rq2lib import agefit, agekernel
    (tmp_path / "rq2").mkdir()
    write_groups(tmp_path)
    got = aging_spread.read_family_grids(["no_swarm"], path=tmp_path / "rq2" / "aging_groups.csv")
    assert got == {("no_swarm", f): g for f, g in FAMILY_GRIDS.items()}
    assert aging_spread.GRIDS["12 bins"] == (agefit.AGE_EDGES_DAYS_FINE, agefit.REF_BIN)
    assert aging_spread.GRIDS["5 bins"] == (agekernel.AGE_EDGES_DAYS, 1)
    assert "none" not in aging_spread.GRIDS
    for problem, kwargs in (("provisional", {"provisional": True}), ("lacks", {"skip": ("Gemma",)})):
        write_groups(tmp_path, **kwargs)
        with pytest.raises(ValueError, match="07-13"):
            aging_spread.read_family_grids(["no_swarm"], path=tmp_path / "rq2" / "aging_groups.csv")
    with pytest.raises(FileNotFoundError, match="07-13"):
        aging_spread.read_family_grids(["no_swarm"], path=tmp_path / "rq2" / "missing.csv")
    write_groups(tmp_path, grids={**FAMILY_GRIDS, "Qwen": "7 bins"})
    with pytest.raises(ValueError, match="grid"):
        aging_spread.read_family_grids(["no_swarm"], path=tmp_path / "rq2" / "aging_groups.csv")


RECOMPUTE_FAMILY = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "rq2_growth")]
import numpy as np
from rq2lib import agefit, agekernel, events, fitness_real, groups
version = sys.argv[2]
start, end = fitness_real.window()
inp = fitness_real.real_inputs(version, start, end)
net = inp["net"]
rep = events.replay(net, start, end, node_sec=inp["created_sec"])
dated = agefit.dated_mask(rep)
out = {}
for family, edges, ref in (("Llama", agefit.AGE_EDGES_DAYS_FINE, agefit.REF_BIN), ("Mistral", agekernel.AGE_EDGES_DAYS, 1)):
    ctx, ages = agefit.age_context(net, rep, inp["bounds"], inp["months"], version, "pooled4", edges_days=edges)
    rd = agefit.age_row(ctx, ages, node_mask=groups.family_mask(net, family) & dated)
    out[family] = {}
    for fit, beta in (("joint", None), ("beta1", 1.0)):
        p = None if rd["fit_note"] else agefit.fit(agefit.prepare(rd, ages["n_bins"]), beta=beta, ref_bin=ref)
        out[family][fit] = None if p is None or p["fit_note"] else [float(p["a"]), float(p["beta"]), bool(p["converged"])]
print(json.dumps(out))
"""


def test_family_grid_is_the_fit_grid(family_runs):
    """Each family is fitted on the edges of its own grid, whole-window point: the a and beta of a row equal agefit on that grid (twelve bins for
    Llama, five for Mistral, with their reference bins) on the family's dated parents; a family with grid none has counts and no value."""
    assert family_runs.ran["first"].returncode == 0, family_runs.ran["first"].stderr
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(family_runs.data), HFG_RESULTS=str(family_runs.one))
    done = subprocess.run([sys.executable, "-c", RECOMPUTE_FAMILY, str(ROOT), "no_swarm"], capture_output=True, text=True, encoding="utf-8",
                          cwd=family_runs.elsewhere, env=env)
    assert done.returncode == 0, done.stderr
    import json
    want = json.loads(done.stdout.strip().splitlines()[-1])
    table = read(family_runs.one, "aging_spread_families.csv")
    seen = 0
    for family in ("Llama", "Mistral"):
        for fit in FITS:
            row = table[(table["group"] == family) & (table["kernel_fit"] == fit)].iloc[0]
            expected = want[family][fit]
            if row["a"] == "":
                continue  # no estimate of the stage (not converged, a bound, or the pre-cutoff fit): nothing to compare
            assert expected is not None, (family, fit)
            np.testing.assert_allclose([float(row["a"]), float(row["beta"])], expected[:2], rtol=1e-6)
            seen += 1
    assert seen > 0, "no family row had an estimate on the fixture: the grid test compared nothing"
    qwen = table[table["group"] == "Qwen"]
    assert set(qwen["grid"]) == {"none"} and set(qwen["a"]) == {""} and set(qwen["phi"]) == {""} and set(qwen["gain"]) == {""}
    assert (qwen["n_pool"].astype(int) > 0).all() and (qwen["n_hits"].astype(int) > 0).all() and (qwen["n_selected"] != "").all()
    assert all("grid" in note or "none" in note for note in qwen["fit_note"])


def test_family_inputs_missing_exit_1(family_runs):
    """A missing, a provisional and an incomplete aging_groups.csv stop the run with exit 1, naming plan 07-13 Task 2, and write nothing."""
    for key, folder in (("no_groups", family_runs.no_groups), ("provisional_groups", family_runs.provisional_groups),
                        ("lacking", family_runs.lacking)):
        done = family_runs.ran[key]
        assert done.returncode == 1, (key, done.stderr)
        assert "07-13" in done.stderr and "Task 2" in done.stderr, key
        assert not [p for p in (folder / "rq2").iterdir() if p.name in FAMILY_OUTPUTS], key
    assert family_runs.ran["no_pooled"].returncode == 1 and "aging_fitness.csv" in family_runs.ran["no_pooled"].stderr  # the quoted pooled rows
    assert not [p for p in (family_runs.no_pooled / "rq2").iterdir() if p.name in FAMILY_OUTPUTS]
    assert family_runs.ran["refused"].returncode == 2 and "--provisional" in family_runs.ran["refused"].stderr
    assert not [p for p in (family_runs.refused / "rq2").iterdir() if p.name in FAMILY_OUTPUTS]


def test_family_plain_values(family_runs):
    """phi_plain and gain_plain of a family row are the family's row of the fixture's fitness_{version}.csv."""
    assert family_runs.ran["first"].returncode == 0, family_runs.ran["first"].stderr
    table = read(family_runs.one, "aging_spread_families.csv")
    for family in FAMILIES:
        part = table[table["group"] == family]
        np.testing.assert_allclose(part["phi_plain"].astype(float), PLAIN_PHI[family], atol=1e-9)
        np.testing.assert_allclose(part["gain_plain"].astype(float), PLAIN_GAIN[family], atol=1e-9)


def test_families_flag_leaves_the_rest(family_runs, runs):
    """The flag leaves the four files of the plain run byte-identical, and the plain run writes no family file."""
    assert family_runs.ran["after_plain"].returncode == 0, family_runs.ran["after_plain"].stderr
    for name in OUTPUTS:
        assert (family_runs.after_plain / "rq2" / name).read_bytes() == family_runs.plain_before[name], name
    assert not [p for p in (runs.res1 / "rq2").iterdir() if p.name in FAMILY_OUTPUTS]
    assert not [p for p in (runs.res2 / "rq2").iterdir() if p.name in FAMILY_OUTPUTS]


def test_no_label_in_the_family_files(family_runs):
    """No column or number name of the three family files holds 'label'; the note holds the secondary-reading sentence and no rule label."""
    assert family_runs.ran["first"].returncode == 0, family_runs.ran["first"].stderr
    assert not [c for c in read(family_runs.one, "aging_spread_families.csv").columns if "label" in c.lower()]
    numbers = read(family_runs.one, "numbers_aging_spread_families.csv")
    assert not [n for n in numbers["name"] if "label" in n.lower()]
    text = (family_runs.one / "rq2" / "aging_spread_families.md").read_text(encoding="utf-8")
    assert SECONDARY_SENTENCE in text
    for word in ("confirms", "proves", "fitness_only"):
        assert word not in text, word
    table = read(family_runs.one, "aging_spread_families.csv")
    assert not ({"M0", "M1", "M2", "fitness_only"} & set(table.to_numpy().ravel()))
    from rq2lib import heldout
    assert not [n for n in numbers["name"] if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]


def test_family_note(family_runs):
    """The note puts the pooled row above the families, says a family is described and not tested with the missing null, names the cut-offs,
    the grid of each family, the degree cut in one sentence and the four matched bases, and holds only numbers of its numbers file or of
    the quoted pooled file."""
    from rq2lib import heldout
    from test_hubs_stage import numeric_tokens
    assert family_runs.ran["first"].returncode == 0, family_runs.ran["first"].stderr
    text = (family_runs.one / "rq2" / "aging_spread_families.md").read_text(encoding="utf-8")
    assert text.index("## Pooled") < text.index("## The four families")
    assert "described and not tested" in text and "n/a" in text
    assert "no network grown without fitness per family" in text
    assert "aging_spread.md" in text  # the four matched bases are there
    assert "not part of the decision rule" in text
    assert heldout.HELD_OUT_DECLARATION in text
    for family in FAMILIES:
        assert family in text
    for grid in ("12 bins", "5 bins", "none"):
        assert grid in text, grid
    sentence = [s for s in text.split("\n") if "where it was not fitted" in s]
    assert len(sentence) == 1 and "parent-moments with at most" in sentence[0], sentence
    assert not re.search(r"\b(confirm|confirms|confirmed|prove|proves|proved|because|caused by)\b", text, re.IGNORECASE)
    numbers = read(family_runs.one, "numbers_aging_spread_families.csv")
    quoted = read(family_runs.one, "aging_fitness.csv")
    allowed = set()
    for value in list(numbers["value"]) + [v for column in ("phi", "phi_plain", "gain", "gain_plain", "gain_lo", "gain_hi", "a", "beta", "n_pool", "n_hits", "n_selected")
                                           for v in quoted[column]]:
        try:
            v = float(value)
        except ValueError:
            continue
        allowed.update({v, float(format(v, ".3g"))})
    body = text.replace(heldout.HELD_OUT_DECLARATION, " ")
    stray = [t for t in numeric_tokens(body) if t not in allowed]
    assert not stray, f"numbers in the note that no numbers file holds: {stray[:10]}"
