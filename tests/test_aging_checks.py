"""Tests for the cut-list checks of the aging claim, rq2_growth/aging_checks.py and the fifth control of rq2lib/control_nets.py (AGE-01;
D-03, D-04, D-13), plan 07-10.

Task 1, the fifth control (M2 at sigma = 1): the network carries a lognormal eta with sigma 1, beta 1 and no aging, grown under the
stream name M2_sigma1. On hand rows the claim with five controls drops a bin that the fifth lies below, and the numbers file names
the removed bins, the claimed span and claim_changed_bins with five; a bin that the real value passes only by the 2.5 percentile and
not by the lowest seed is listed. The note names that change in its first sentence. On the generated four-family dataset the stage
runs after aging.py in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA and HFG_RESULTS set
(list-form arguments, no PYTHONPATH): it writes the three files and leaves every file of plan 07-09 byte for byte as it was, one and
two workers give identical bytes, and a partial run without --provisional exits 2 and writes nothing. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_checks.py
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

ROOT = Path(__file__).resolve().parents[1]
AGING = ROOT / "rq2_growth" / "aging.py"
CHECKS = ROOT / "rq2_growth" / "aging_checks.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FITS = ("joint", "beta1")
N_BINS = 12
REF_BIN = 5
LABELS = ("0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d", "90-180d", "180-270d", "270-365d", "365-730d", "730d+")
EDGES_LO = [0, 1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730]
CONTROLS = ("M0", "M1", "M2_measured", "gamma")
OUTPUTS = ("aging_checks.csv", "numbers_aging_checks.csv", "aging_checks.md")
CHECK_COLUMNS = ("version", "group", "check", "fit", "bin", "age_bin", "value", "lo", "hi", "headline_value", "claim_four", "claim_five",
                 "n_hits", "k_trunc", "hit_share", "seed_min", "headline_k_trunc", "headline_hit_share", "n_boot", "n_boot_failed",
                 "fit_note", "wide", "provisional")


# ---------------------------------------------------------------- the fifth control
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data, results, expected = hubs_fixture.build(tmp_path_factory.mktemp("aging_checks_nets"))
    return data, results, expected


@pytest.fixture
def env(built, monkeypatch):
    """The loader at the fixture data and the results folder at the fixture's params files."""
    import load
    data, results, expected = built
    monkeypatch.setattr(load, "DATA", data)
    monkeypatch.setenv("HFG_RESULTS", str(results))
    return expected


def test_sigma1_is_m2_without_aging(env):
    """The fifth control is M2 at the version's primary a with a lognormal eta of sigma 1: beta 1, eta stored, no aging, its own stream."""
    import load
    from rq2lib import control_nets, heldout, params
    schedule = load.arrivals_like(load.load_net("no_swarm", families=params.FAMILIES))
    net = control_nets.simulate_sigma1(schedule, "no_swarm", 701)
    assert net.meta["source"] == "sim" and net.meta["aging"] is None
    heldout.refuse_aging(net)
    assert net.meta["rule"] == "M2" and net.meta["beta"] == 1.0
    assert net.meta["a"] == pytest.approx(env["primary_a"]["no_swarm"], rel=1e-7)
    assert net.meta["eta"] == ("lognormal", 1.0)
    assert net.meta["seed"] == ("aging_control", "no_swarm", "M2_sigma1", 701)
    eta = net.nodes["eta"].to_numpy(float)
    assert eta.min() > 0 and 0.5 < np.median(np.log(eta)) + 1 < 1.5 and 0.7 < np.std(np.log(eta)) < 1.3  # sigma 1, not the measured 0.2
    measured = control_nets.simulate_control(schedule, "M2_measured", "no_swarm", 701)
    assert not np.array_equal(net.parent, measured.parent)  # a stream of its own
    again = control_nets.simulate_sigma1(schedule, "no_swarm", 701)
    np.testing.assert_array_equal(net.parent, again.parent)
    assert control_nets.SIGMA1 == 1.0 and control_nets.SIGMA1_NAME == "M2_sigma1"
    assert control_nets.CONTROLS == CONTROLS  # the four of plan 07-02 stay four


# ---------------------------------------------------------------- the claim with five controls, on hand rows
def hand_rows():
    """Real values and control seeds by hand: bins 6 to 11 are older than the reference bin.

    Under four controls every bin 6 to 11 is claimed. The fifth control (sigma 1) lies at 0.45 in bin 6, below the real 0.5, which
    removes bin 6. The all_parents row has 0.95 in bin 7, a bin that it does not claim. Gamma has 20 seeds from 0.40 to 0.80 in bin 8:
    the 2.5 percentile is 0.4100 and the real 0.405 lies below it and not below the lowest seed, 0.40.
    """
    real = np.array([9, 4, 2, 1.5, 1.2, 1.0, 0.5, 0.4, 0.405, 0.2, 0.1, 0.05])
    allp = real.copy()
    allp[7] = 0.95
    seeds = 20
    flat = lambda level: np.tile(np.array([3, 2, 1.5, 1.2, 1.1, 1.0, level, level, level, level, level, level], float), (seeds, 1))
    controls = {"M0": flat(1.0), "M1": flat(1.0), "M2_measured": flat(0.9), "gamma": flat(0.6)}
    controls["gamma"][:, 8] = np.linspace(0.40, 0.80, seeds)
    sigma1 = flat(0.9)
    sigma1[:, 6] = 0.45
    return real, allp, controls, sigma1


def test_five_control_claim():
    """With five controls bin 6 drops out; bins_removed lists it, the span and claim_changed_bins are the five-control ones, and bin 8 is flagged as not below every seed."""
    from rq2lib import age_claim
    import aging_checks
    real, allp, controls, sigma1 = hand_rows()
    out = aging_checks.claims(real, allp, controls, sigma1, REF_BIN)
    assert [b for b, f in enumerate(out["four"]) if f] == [6, 7, 8, 9, 10, 11]
    assert [b for b, f in enumerate(out["five"]) if f] == [7, 8, 9, 10, 11]
    assert out["removed"] == [6]
    assert out["changed"] == age_claim.changed_bins(out["five"], out["all_five"]) == [7]
    assert out["not_every_seed"] == [8]
    rows = aging_checks.claim_numbers("full", "joint", out)
    names = {(fit, series, name): value for _, fit, series, name, value in rows}
    assert names[("joint", "headline", "claimed_span")] == "from 90 days on" == age_claim.claimed_span(out["five"], EDGES_LO)
    assert names[("joint", "headline", "claimed_bins")] == "7-11"
    assert names[("joint", "headline", "claim_changed_bins")] == "7"
    assert names[("joint", "headline", "bins_removed")] == "6"
    assert names[("joint", "headline", "bins_not_below_every_seed")] == "8"
    assert all(r[0] == "full" for r in rows)


def test_fifth_control_that_removes_nothing():
    """A fifth control that lies above the real values in every bin removes nothing: bins_removed is empty and the five-control claim is the four-control one."""
    import aging_checks
    real, allp, controls, sigma1 = hand_rows()
    sigma1[:, 6] = 0.9
    out = aging_checks.claims(real, allp, controls, sigma1, REF_BIN)
    assert out["removed"] == [] and out["five"] == out["four"]
    rows = aging_checks.claim_numbers("full", "beta1", out)
    assert {(r[1], r[3]): r[4] for r in rows}[("beta1", "bins_removed")] == ""


def test_note_names_the_change_first():
    """The note's first sentence says that the fifth control removes the bin and names it; with no removed bin it says the claimed span stays."""
    import aging_checks
    real, allp, controls, sigma1 = hand_rows()
    texts = {}
    for key, level in (("removed", 0.45), ("kept", 0.9)):
        sigma1[:, 6] = level
        out = aging_checks.claims(real, allp, controls, sigma1, REF_BIN)
        rows = [r for v in VERSIONS for fit in FITS for r in aging_checks.claim_numbers(v, fit, out)]
        frame = aging_checks.numbers_table(rows, run={"n_seeds": 20, "n_reps": 200, "provisional": False})
        texts[key] = aging_checks.render_note(frame, aging_checks.empty_checks(), ran=("sigma1",))
    first = {k: t.split("\n\n")[1].split(". ")[0] for k, t in texts.items()}  # the first sentence after the title
    assert "removes" in first["removed"] and "60-90d" in first["removed"]
    assert "removes no claimed" in first["kept"] and "60-90d" not in first["kept"]
    for text in texts.values():
        assert "no_own_uploader" in text and "no_first_week" in text  # the checks that were not run are named
        assert "cut-list" in text or "not run" in text


def test_partial_run_rule():
    """A subset of versions, fewer replicates or seeds than the default, or a run without sigma1 is partial and needs --provisional."""
    import aging_checks
    full = dict(checks=("sigma1", "no_own_uploader", "no_first_week"), versions=VERSIONS, reps=200, seeds=20)
    assert aging_checks.is_partial(**full) is False
    assert aging_checks.is_partial(**{**full, "checks": ("sigma1",)}) is False  # the launch checks may be left out
    assert aging_checks.is_partial(**{**full, "checks": ("no_own_uploader", "no_first_week")}) is True
    assert aging_checks.is_partial(**{**full, "versions": ("full",)}) is True
    assert aging_checks.is_partial(**{**full, "reps": 199}) is True
    assert aging_checks.is_partial(**{**full, "seeds": 19}) is True


# ---------------------------------------------------------------- the stage on the generated dataset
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


def names_in(folder):
    return sorted(p.name for p in (folder / "rq2").iterdir()) if (folder / "rq2").is_dir() else []


def table(folder, name):
    return pd.read_csv(Path(folder) / "rq2" / name, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The dataset, aging.py (5 replicates, 2 seeds), then aging_checks.py --checks sigma1 with one and two workers and a refused partial run."""
    base = tmp_path_factory.mktemp("aging_checks_stage")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    seed = base / "seed"
    shutil.copytree(results, seed)
    aging = run(AGING, "--reps", 5, "--seeds", 2, "--provisional", "--max-workers", 2, data=data, results=seed, cwd=elsewhere)
    res1, res2, res3 = (base / f"res{i}" for i in (1, 2, 3))
    for res in (res1, res2, res3):
        shutil.copytree(seed, res)
    args = ("--checks", "sigma1", "--seeds", 2, "--reps", 5, "--provisional")
    one = run(CHECKS, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    two = run(CHECKS, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    refused = run(CHECKS, "--checks", "sigma1", "--seeds", 2, "--max-workers", 1, data=data, results=res3, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, aging=aging, seed=seed, res1=res1, res2=res2, res3=res3, one=one, two=two,
                           refused=refused, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


def test_checks_stage_fixture(runs):
    """--checks sigma1 --seeds 2 --provisional writes the three files; one and two workers give identical bytes; a partial run without --provisional exits 2 and writes nothing."""
    assert runs.aging.returncode == 0, runs.aging.stderr
    for done in (runs.one, runs.two):
        assert done.returncode == 0, done.stderr
    seeded = set(names_in(runs.seed))
    for res in (runs.res1, runs.res2):
        assert set(names_in(res)) - seeded == set(OUTPUTS)
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert set(names_in(runs.res3)) == seeded  # nothing written
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_headline_files_untouched(runs):
    """Every file of plan 07-09 keeps its bytes: the curve, the controls, the shapes, the numbers, the figure and the parameter files."""
    assert runs.one.returncode == 0, runs.one.stderr
    for path in sorted((runs.seed / "rq2").iterdir()):
        assert (runs.res1 / "rq2" / path.name).read_bytes() == path.read_bytes(), path.name
    assert not (runs.res1 / "rq2" / "aging.md").exists()  # the note of 07-13 is rendered by aging.py --note, not by this stage


def test_sigma1_rows(runs):
    """72 sigma1 rows (3 versions x 2 fits x 12 bins), labelled, with the headline value of the curve file and a claim with five that never exceeds the claim with four."""
    assert runs.one.returncode == 0, runs.one.stderr
    frame = table(runs.res1, "aging_checks.csv")
    assert tuple(frame.columns) == CHECK_COLUMNS
    assert len(frame) == len(VERSIONS) * len(FITS) * N_BINS and set(frame["check"]) == {"sigma1"} and set(frame["group"]) == {"pooled"}
    assert set(frame["provisional"]) == {"True"}
    curve = table(runs.res1, "aging_curve.csv")
    head = curve[curve["row"] == "headline"]
    for version in VERSIONS:
        for fit in FITS:
            rows = frame[(frame["version"] == version) & (frame["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))
            want = head[(head["version"] == version) & (head["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))
            assert list(rows["bin"].astype(int)) == list(range(N_BINS)) and list(rows["age_bin"]) == list(LABELS)
            assert list(rows["headline_value"]) == list(want["value"])
            assert list(rows["claim_four"]) == list(want["claim"])
            for four, five in zip(rows["claim_four"], rows["claim_five"]):
                assert not (five == "True" and four != "True"), (version, fit)
            for _, r in rows.iterrows():
                if r["value"] != "":
                    assert float(r["lo"]) <= float(r["value"]) <= float(r["hi"]) and float(r["seed_min"]) <= float(r["lo"]) + 1e-12


def test_numbers_file(runs):
    """numbers_aging_checks.csv holds, per version and fit, the five-control span, claimed bins, claim_changed_bins and bins_removed under the names of numbers_aging.csv."""
    assert runs.one.returncode == 0, runs.one.stderr
    from rq2lib import age_claim, heldout
    nums = table(runs.res1, "numbers_aging_checks.csv")
    assert list(nums.columns) == ["stage", "version", "family", "series", "name", "value"] and set(nums["stage"]) == {"aging_checks"}
    for name in nums["name"]:
        assert not any(part in name.lower() for part in heldout.FORBIDDEN_NAMES), name
    frame = table(runs.res1, "aging_checks.csv")

    def one(version, fit, series, name):
        rows = nums[(nums["version"] == version) & (nums["family"] == fit) & (nums["series"] == series) & (nums["name"] == name)]
        assert len(rows) == 1, (version, fit, series, name)
        return rows["value"].iloc[0]

    for version in VERSIONS:
        for fit in FITS:
            rows = frame[(frame["version"] == version) & (frame["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))
            five = [{"True": True, "False": False, "": None}[c] for c in rows["claim_five"]]
            four = [{"True": True, "False": False, "": None}[c] for c in rows["claim_four"]]
            assert one(version, fit, "headline", "claimed_span") == age_claim.claimed_span(five, EDGES_LO)
            assert one(version, fit, "headline", "claimed_bins") == age_claim.claimed_bins(five)
            removed = [b for b in range(N_BINS) if four[b] is True and five[b] is not True]
            assert one(version, fit, "headline", "bins_removed") == ";".join(str(b) for b in removed)
            one(version, fit, "headline", "claim_changed_bins")
    run_rows = nums[(nums["version"] == "") & (nums["name"] == "provisional")]
    assert list(run_rows["value"]) == ["True"]


def test_note_is_written_and_labelled(runs):
    """The note is generated: it names the fifth control, the checks that were not run, and is the same text for one and two workers."""
    assert runs.one.returncode == 0, runs.one.stderr
    text = (runs.res1 / "rq2" / "aging_checks.md").read_text(encoding="utf-8")
    assert text.startswith("# ") and "sigma" in text
    assert "no_own_uploader" in text and "no_first_week" in text  # not run in this fixture run: named
    assert "\r" not in text
