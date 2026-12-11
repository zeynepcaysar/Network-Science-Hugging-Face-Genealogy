"""Tests for the cut-list checks of the aging claim, rq2_growth/aging_checks.py and the fifth control of rq2lib/control_nets.py (AGE-01;
D-03, D-04, D-13), plan 07-10.

Task 1, the fifth control (M2 at sigma = 1): the network carries a lognormal eta with sigma 1, beta 1 and no aging, grown under the
stream name M2_sigma1. On hand rows the claim with five controls drops a bin that the fifth lies below, and the numbers file names
the removed bins, the claimed span and claim_changed_bins with five; a bin that the real value passes only by the 2.5 percentile and
not by the lowest seed is listed. The note names that change in its first sentence. On the generated four-family dataset the stage
runs after aging.py in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA and HFG_RESULTS set
(list-form arguments, no PYTHONPATH): it writes the three files and leaves every file of plan 07-09 byte for byte as it was, one and
two workers give identical bytes, and a partial run without --provisional exits 2 and writes nothing. Nothing is written to the repo.

Task 2, the two launch check runs: on a hand network exactly the hits whose child has the parent's author leave the numerator (the
exposure and the degrees stay) and the removed share is the one counted by hand; without the first week the age bins 0 to 2 have no
value and the other bins keep the hits of the headline; every row of the table names its check, and the note calls the runs check
runs beside the headline; the matched bases have rows for the own-uploader check only, on the five-bin grid and flagged wide, and the
note says why the other two checks have none. A stage run of all three checks writes the same bytes with one and two workers, and a
run without sigma1 and without --provisional exits 2 and writes nothing.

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
import kernel_fixture
import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
AGING = ROOT / "rq2_growth" / "aging.py"
GROUPS = ROOT / "rq2_growth" / "aging_groups.py"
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
ALL_CHECKS = ("sigma1", "no_own_uploader", "no_first_week")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
COARSE_LABELS = ("0-30d", "30-90d", "90-180d", "180-365d", "365d+")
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
    """The dataset, aging.py (5 replicates, 2 seeds) and aging_groups.py --groups bases; then aging_checks.py --checks sigma1 with one and two
    workers and a refused partial run, all three checks with one and two workers, and a refused run without sigma1."""
    base = tmp_path_factory.mktemp("aging_checks_stage")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    seed = base / "seed"
    shutil.copytree(results, seed)
    aging = run(AGING, "--reps", 5, "--seeds", 2, "--provisional", "--max-workers", 2, data=data, results=seed, cwd=elsewhere)
    groups = run(GROUPS, "--groups", "bases", "--reps", 5, "--provisional", "--max-workers", 2, data=data, results=seed, cwd=elsewhere)
    res1, res2, res3, res4, res5, res6 = (base / f"res{i}" for i in (1, 2, 3, 4, 5, 6))
    for res in (res1, res2, res3, res4, res5, res6):
        shutil.copytree(seed, res)
    args = ("--checks", "sigma1", "--seeds", 2, "--reps", 5, "--provisional")
    one = run(CHECKS, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    two = run(CHECKS, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    refused = run(CHECKS, "--checks", "sigma1", "--seeds", 2, "--max-workers", 1, data=data, results=res3, cwd=elsewhere)
    full_args = ("--seeds", 2, "--reps", 5, "--provisional")
    full1 = run(CHECKS, *full_args, "--max-workers", 1, data=data, results=res4, cwd=elsewhere)
    full2 = run(CHECKS, *full_args, "--max-workers", 2, data=data, results=res5, cwd=elsewhere)
    no_sigma1 = run(CHECKS, "--checks", "no_own_uploader", "no_first_week", "--max-workers", 1, data=data, results=res6, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, aging=aging, groups=groups, seed=seed, res1=res1, res2=res2, res3=res3,
                           res4=res4, res5=res5, res6=res6, one=one, two=two, refused=refused, full1=full1, full2=full2, no_sigma1=no_sigma1,
                           elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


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


# ================================================================ the two launch check runs (Task 2)
@pytest.fixture(scope="module")
def own_net():
    """A hand network: parent P of account A with children c1 (A), c2 (B), c3 (A), c4 (B), and c2 has a child g1 of account B."""
    import load
    from datetime import datetime, timezone
    from rq2lib import agefit, events, exposure

    def t(y, m, d):
        return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())

    nodes = [("A/p", t(2024, 6, 1), "Llama", "A", False), ("A/c1", t(2024, 6, 2), "Llama", "A", False),
             ("B/c2", t(2024, 6, 3), "Llama", "B", False), ("A/c3", t(2024, 7, 15), "Llama", "A", False),
             ("B/c4", t(2024, 8, 10), "Llama", "B", False), ("B/g1", t(2024, 9, 1), "Llama", "B", False)]
    edges = [("A/p", "A/c1", "finetune"), ("A/p", "B/c2", "finetune"), ("A/p", "A/c3", "finetune"), ("A/p", "B/c4", "finetune"),
             ("B/c2", "B/g1", "finetune")]
    net = sim_helpers.make_net(nodes, edges)
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end)
    ctx, ages = agefit.age_context(net, rep, bounds, months, "hand", "pooled4")
    return SimpleNamespace(net=net, rep=rep, ctx=ctx, ages=ages)


def test_own_uploader_mask(own_net):
    """Exactly the hits whose child has the parent's author are dropped: 3 of 5 (c1, c3, g1); exposure and degrees stay; the share removed is 3/5."""
    import aging_checks
    from rq2lib import agefit
    net, ctx = own_net.net, own_net.ctx
    own = aging_checks.own_uploader_hits(net, ctx)
    assert len(own) == len(ctx["hit_edge"]) == 5
    child_ids = [net.ids[net.child[e]] for e in ctx["hit_edge"]]
    assert sorted(i for i, flag in zip(child_ids, own) if flag) == ["A/c1", "A/c3", "B/g1"]
    head = agefit.age_row(ctx, own_net.ages)
    cut = aging_checks.launch_row("no_own_uploader", net, own_net.rep, ctx, own_net.ages)
    assert head["n_hits_all"] == 5 and cut["n_hits_all"] == 2
    assert aging_checks.removed_share(head, cut) == pytest.approx(3 / 5)
    assert cut["cells"]["exposure_s"].sum() == head["cells"]["exposure_s"].sum()  # the exposure stays
    by_k = lambda rd: rd["cells"].groupby("k")["exposure_s"].sum().to_dict()
    assert by_k(cut) == by_k(head)  # so do the degrees
    np.testing.assert_array_equal(ctx["edges_per_node"], np.bincount(net.parent, minlength=net.n_nodes))


def test_own_uploader_needs_a_named_account():
    """A child without an author is nobody's own child: an empty or missing author never equals the parent's."""
    import aging_checks
    from datetime import datetime, timezone
    from rq2lib import agefit, events, exposure
    t = lambda m, d: int(datetime(2024, m, d, tzinfo=timezone.utc).timestamp())
    net = sim_helpers.make_net([("x/p", t(6, 1), "Llama", "", False), ("x/c", t(6, 2), "Llama", "", False), ("y/d", t(6, 3), "Llama", "y", False)],
                               [("x/p", "x/c", "finetune"), ("x/p", "y/d", "finetune")])
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    ctx, _ = agefit.age_context(net, events.replay(net, start, end), bounds, months, "hand", "pooled4")
    assert not aging_checks.own_uploader_hits(net, ctx).any()


@pytest.fixture(scope="module")
def fixture_net(tmp_path_factory):
    """The context of the no_swarm pooled net of the generated dataset, as the stage builds it."""
    import load
    from rq2lib import agefit, events, exposure, params
    base = tmp_path_factory.mktemp("aging_checks_net")
    data, _ = kernel_fixture.build(base)
    saved = load.DATA
    load.DATA = Path(data)
    try:
        start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
        net = load.load_net("no_swarm", families=params.FAMILIES)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    finally:
        load.DATA = saved
    ctx, ages = agefit.age_context(net, rep, bounds, months, "no_swarm", "pooled4")
    return SimpleNamespace(net=net, rep=rep, ctx=ctx, ages=ages)


def test_first_week_bins(fixture_net):
    """Bins 0 to 2 (younger than 7 days) have no value and no hit; the other bins are refitted on the same hits as the headline."""
    import aging_checks
    from rq2lib import agefit
    assert aging_checks.FIRST_WEEK_BINS == (0, 1, 2)
    net, rep, ctx, ages = fixture_net.net, fixture_net.rep, fixture_net.ctx, fixture_net.ages
    head = agefit.age_row(ctx, ages, node_mask=agefit.dated_mask(rep))
    cut = aging_checks.launch_row("no_first_week", net, rep, ctx, ages)
    per_bin = lambda rd: np.bincount(rd["cells"]["month"].to_numpy(np.int64) % ages["n_bins"], weights=rd["cells"]["hits"].to_numpy(float),
                                     minlength=ages["n_bins"])
    h, c = per_bin(head), per_bin(cut)
    assert h[:3].sum() > 0 and c[:3].sum() == 0
    np.testing.assert_array_equal(h[3:], c[3:])
    assert cut["n_hits_all"] == head["n_hits_all"] - int(h[:3].sum())
    point = agefit.fit(agefit.prepare(cut, ages["n_bins"]))
    assert point["fit_note"] == "" and np.isnan(point["values"][:3]).all() and np.isfinite(point["values"][3:]).all()
    assert point["values"][agefit.REF_BIN] == 1.0


def test_own_uploader_row_on_the_fixture(fixture_net):
    """On the generated dataset the own-uploader row has fewer hits than the headline and the same exposure."""
    import aging_checks
    from rq2lib import agefit
    net, rep, ctx, ages = fixture_net.net, fixture_net.rep, fixture_net.ctx, fixture_net.ages
    head = agefit.age_row(ctx, ages, node_mask=agefit.dated_mask(rep))
    cut = aging_checks.launch_row("no_own_uploader", net, rep, ctx, ages)
    assert 0 < cut["n_hits_all"] < head["n_hits_all"]
    assert cut["cells"]["exposure_s"].sum() == head["cells"]["exposure_s"].sum()
    assert 0 < aging_checks.removed_share(head, cut) < 1


def check_frame(runs, res):
    assert runs.aging.returncode == 0, runs.aging.stderr
    assert runs.groups.returncode == 0, runs.groups.stderr
    return table(res, "aging_checks.csv")


def test_full_stage_bytes(runs):
    """All three checks: one and two workers give identical bytes, the files of plan 07-09 and 07-13 are untouched, and nothing goes to the repo."""
    for done in (runs.full1, runs.full2):
        assert done.returncode == 0, done.stderr
    for name in OUTPUTS:
        assert (runs.res4 / "rq2" / name).read_bytes() == (runs.res5 / "rq2" / name).read_bytes(), name
    for path in sorted((runs.seed / "rq2").iterdir()):
        assert (runs.res4 / "rq2" / path.name).read_bytes() == path.read_bytes(), path.name
    assert runs.after == runs.before


def test_run_without_sigma1_is_refused(runs):
    """--checks without sigma1 and without --provisional exits 2 naming sigma1 and writes nothing."""
    assert runs.no_sigma1.returncode == 2, runs.no_sigma1.stderr
    assert "sigma1" in runs.no_sigma1.stderr and "--provisional" in runs.no_sigma1.stderr
    assert set(names_in(runs.res6)) == set(names_in(runs.seed))


def test_check_rows_are_labelled(runs):
    """Every row names its check; only the sigma1 rows carry a claim; a launch row has the headline value of the curve file; the note calls them check runs."""
    frame = check_frame(runs, runs.res4)
    assert set(frame["check"]) == set(ALL_CHECKS)
    assert set(frame["group"]) == {"pooled", *BASES}
    for check in ("no_own_uploader", "no_first_week"):
        part = frame[frame["check"] == check]
        assert (part["claim_four"] == "").all() and (part["claim_five"] == "").all(), check
    assert (frame[frame["check"] == "sigma1"]["claim_four"] != "").any()
    curve = table(runs.res4, "aging_curve.csv")
    head = curve[curve["row"] == "headline"]
    pooled = frame[(frame["group"] == "pooled") & (frame["check"] != "sigma1")]
    assert len(pooled) == 2 * len(VERSIONS) * len(FITS) * N_BINS
    for (version, fit), rows in pooled.groupby(["version", "fit"]):
        want = head[(head["version"] == version) & (head["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))["value"].tolist()
        for check, part in rows.groupby("check"):
            got = part.sort_values("bin", key=lambda c: c.astype(int))
            assert got["headline_value"].tolist() == want, (version, fit, check)
            assert (got["headline_k_trunc"] != "").all() and (got["k_trunc"] != "").all()
    text = (runs.res4 / "rq2" / "aging_checks.md").read_text(encoding="utf-8")
    assert "check run" in text and "beside the headline" in text
    assert "without children from the parent's own uploader" in text and "without the parent's first 7 days" in text
    assert "removed" in text and "k_trunc" in text


def test_first_week_rows(runs):
    """In the stage output the no_first_week rows have no value in bins 0 to 2 and a value in the others; no_own_uploader has all twelve."""
    frame = check_frame(runs, runs.res4)
    weekless = frame[frame["check"] == "no_first_week"]
    own = frame[(frame["check"] == "no_own_uploader") & (frame["group"] == "pooled")]
    for _, r in weekless.iterrows():
        assert (r["value"] == "") == (int(r["bin"]) <= 2), (r["version"], r["fit"], r["bin"])
    assert (own["value"] != "").all()
    ref = own[own["bin"] == str(REF_BIN)]
    assert (ref["value"].astype(float) == 1.0).all()


def test_base_rows(runs):
    """no_own_uploader has a row for each of the four bases on every version and both fits on the five-bin grid, flagged wide; sigma1 and no_first_week have none, and the note says why."""
    frame = check_frame(runs, runs.res4)
    bases = frame[frame["group"].str.startswith("base:")]
    assert set(bases["check"]) == {"no_own_uploader"}
    assert len(bases) == len(VERSIONS) * len(BASES) * len(FITS) * len(COARSE_LABELS)
    assert set(bases["group"]) == set(BASES) and set(bases["wide"]) == {"True"}
    for (_, _, _), rows in bases.groupby(["version", "group", "fit"]):
        assert list(rows.sort_values("bin", key=lambda c: c.astype(int))["age_bin"]) == list(COARSE_LABELS)
    groups = table(runs.res4, "aging_groups.csv")
    for _, r in bases.iterrows():
        want = groups[(groups["version"] == r["version"]) & (groups["group"] == r["group"]) & (groups["fit"] == r["fit"]) & (groups["bin"] == r["bin"])]
        assert len(want) == 1 and r["headline_value"] == want["value"].iloc[0]
    assert not set(frame[frame["check"] != "no_own_uploader"]["group"]) & set(BASES)
    text = (runs.res4 / "rq2" / "aging_checks.md").read_text(encoding="utf-8")
    assert "matched-base" in text and "30 days" in text  # the reason for sigma1 and for no_first_week
    assert "five-bin" in text and "wide" in text
