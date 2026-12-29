"""Tests for the aging stage rq2_growth/aging.py on the generated four-family dataset (AGE-01; D-01, D-02, D-03, D-04), plans 07-01
and 07-09.

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds, a swarm hub, quantised
copies, merges, delayed parents) with the params and fitness_params files the control networks read (tests/hubs_fixture.py), and runs
the stage in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS
at a temporary copy of the fixture's results (list-form arguments, no PYTHONPATH). The tracer tests read what the stage wrote: the
parameter file of the version run (2 fits x 12 age bins, read back by its typed reader, and one network grown from the file with
load.simulate), and, without control networks (--seeds 0), the curve and controls tables. A second pair of runs (all three versions, 5
provisional replicates, 2 seeds of each control, one and two workers) checks that the bytes do not depend on the worker count, that
the interval columns are filled and that the control networks of D-04 are in the tables, each without aging. Nothing is written to the
repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_stage.py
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
STAGE = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
N_BINS = 12
FITS = ("joint", "beta1")
VERSIONS = ("full", "no_swarm", "quant_collapsed")
REPS = 5
SEEDS = 2
CONTROLS = ("M0", "M1", "M2_measured", "gamma")
INPUTS = tuple(f"{kind}_{v}.csv" for kind in ("params", "fitness_params") for v in VERSIONS)  # the files the fixture's results folder starts with
STAGE_TABLES = ("aging_curve.csv", "aging_controls.csv", "aging_parametric.csv", "numbers_aging.csv", "aging_curve.png")
CHECK_ROWS = ("all_parents", "k_ge_1", "first_bin_reference")
KINDS = ("exp", "power", "lognormal")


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


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset and run the stage for no_swarm without control networks (--seeds 0): a provisional run without replicates and
    the same run without --provisional; then all versions with 5 replicates and 2 seeds per control, with one and two workers."""
    base = tmp_path_factory.mktemp("aging_stage")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res1, res2, res3, res4 = (base / f"res{i}" for i in (1, 2, 3, 4))
    for res in (res1, res2, res3, res4):
        shutil.copytree(results, res)
    args = ("--versions", "no_swarm", "--reps", 0, "--seeds", 0, "--max-workers", 1)
    first = run(STAGE, *args, "--provisional", data=data, results=res1, cwd=elsewhere)
    refused = run(STAGE, *args, data=data, results=res2, cwd=elsewhere)
    boot_args = ("--reps", REPS, "--seeds", SEEDS, "--provisional")
    boot1 = run(STAGE, *boot_args, "--max-workers", 1, data=data, results=res3, cwd=elsewhere)
    boot2 = run(STAGE, *boot_args, "--max-workers", 2, data=data, results=res4, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, first=first, refused=refused, res1=res1, res2=res2,
                           res3=res3, res4=res4, boot1=boot1, boot2=boot2, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


def written(folder):
    """The names the stage wrote under folder/rq2 (the fixture's own input files left out), sorted."""
    return sorted(set(p.name for p in (folder / "rq2").iterdir()) - set(INPUTS))


def frame_of(runs):
    """The no_swarm parameter file of the first run, read by the typed reader (path given, so no environment is touched)."""
    from rq2lib import aging_params
    return aging_params.read_aging_params("no_swarm", path=runs.res1 / "rq2" / "aging_params_no_swarm.csv")


# ---------------------------------------------------------------- the tracer
def test_aging_end_to_end(runs):
    """The stage fits the fixture and writes the file of the version run and the curve tables; the reader gives 2 fits x 12 bins with the stated values."""
    assert runs.first.returncode == 0, runs.first.stderr
    assert written(runs.res1) == sorted(["aging_params_no_swarm.csv", *STAGE_TABLES])
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2
    frame = frame_of(runs)
    assert len(frame) == len(FITS) * N_BINS
    for fit in FITS:
        rows = frame[frame["fit"] == fit].sort_values("bin")
        assert list(rows["bin"]) == list(range(N_BINS))
        assert np.isfinite(rows["a"]).all() and (rows["a"] > 0).all()
        assert (rows["hit_share"] > 0).all() and (rows["hit_share"] <= 1).all()
        ref = rows[rows["bin"] == int(rows["ref_bin"].iloc[0])]
        assert len(ref) == 1 and float(ref["value"].iloc[0]) == 1.0
    beta1 = frame[frame["fit"] == "beta1"]
    assert (beta1["beta"] == 1.0).all() and beta1["beta_fixed"].all()
    assert np.isfinite(frame[frame["fit"] == "joint"]["beta"]).all() and not frame[frame["fit"] == "joint"]["beta_fixed"].any()
    raw = pd.read_csv(runs.res1 / "rq2" / "aging_params_no_swarm.csv", dtype=str, keep_default_na=False)
    assert set(raw["provisional"]) == {"True"}  # --provisional marks every row
    assert set(raw["n_boot"]) == {"0"}  # no replicates, so no interval limits
    assert set(raw.loc[raw["fit"] == "joint", "value_lo"]) == {""}


def test_aging_file_drives_simulation(runs):
    """aging_spec of the joint rows goes into load.simulate and the network records exactly that spec."""
    assert runs.first.returncode == 0, runs.first.stderr
    import load
    from rq2lib import aging_params, params
    joint = aging_params.fit_rows(frame_of(runs), "joint")
    spec, point = aging_params.aging_spec(joint), aging_params.kernel_point(joint)
    saved = load.DATA
    load.DATA = Path(runs.data)
    try:
        net = load.load_net("no_swarm", families=params.FAMILIES)
        sim = load.simulate(load.arrivals_like(net), None, a=point["a"], beta=point["beta"], aging=spec, seed=("aging_stage_test", "no_swarm"))
    finally:
        load.DATA = saved
    assert sim.meta["aging"] == spec
    assert sim.n_nodes == net.n_nodes


def test_aging_needs_provisional(runs):
    """A subset of versions or fewer replicates than the default without --provisional exits 2 and writes no file."""
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert written(runs.res2) == []  # only the fixture's own input files are there


# ---------------------------------------------------------------- nothing is written before every step has succeeded (review WR-05)
LATE_FAILURES = {
    "held_out_name": "from rq2lib import heldout\nheldout.FORBIDDEN_NAMES = ('n_reps',)\n",  # the numbers file of the stage holds n_reps
    "figure": "import aging\ndef boom(*a, **k):\n    raise ValueError('the figure cannot be drawn')\naging.curve_figure = boom\n",
}


def run_with_failure(patch, *args, data, results, cwd):
    """aging.main() in a subprocess (HFG_DATA and HFG_RESULTS set, no PYTHONPATH) after `patch` made one late step fail."""
    code = (f"import sys\nsys.path[:0] = [{str(ROOT)!r}, {str(STAGE.parent)!r}]\n{patch}import aging\nsys.argv = ['aging.py'] + {[str(a) for a in args]!r}\n"
            "if __name__ == '__main__':\n    sys.exit(aging.main())\n")
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=env)


@pytest.fixture(scope="module")
def late(tmp_path_factory):
    """The dataset and one copy of the fixture's input files per late failure; the stage is run on each with the failure injected."""
    base = tmp_path_factory.mktemp("aging_late")
    data, results, _ = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    out = {}
    for name, patch in LATE_FAILURES.items():
        res = base / f"res_{name}"
        shutil.copytree(results, res)
        done = run_with_failure(patch, "--versions", "no_swarm", "--reps", 0, "--seeds", 0, "--provisional", "--max-workers", 1,
                                data=data, results=res, cwd=elsewhere)
        out[name] = (res, done)
    return out


@pytest.mark.parametrize("name,message", [("held_out_name", "held-out"), ("figure", "the figure cannot be drawn")])
def test_a_late_failure_leaves_no_new_file(late, name, message):
    """A failure after the fits (a held-out name in the numbers, a figure that cannot be drawn) exits 1 with the error and writes none of
    the parameter files or tables: the stage builds every frame and the figure before its first write."""
    res, done = late[name]
    assert done.returncode == 1, done.stderr
    assert message in done.stderr
    assert written(res) == []  # only the fixture's own input files are there


# ---------------------------------------------------------------- the full estimator
def test_stage_byte_identical(runs):
    """--max-workers 1 and 2 write identical bytes for all three versions with 5 provisional replicates; the repo's results are untouched."""
    for done in (runs.boot1, runs.boot2):
        assert done.returncode == 0, done.stderr
    names = sorted([f"aging_params_{v}.csv" for v in VERSIONS] + list(STAGE_TABLES))
    for res in (runs.res3, runs.res4):
        assert written(res) == names
    for name in names:
        assert (runs.res3 / "rq2" / name).read_bytes() == (runs.res4 / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before


def test_replicates_fill_the_interval_columns(runs):
    """With replicates the limits, the replicate counts and the provisional mark are written for every version and both fits."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    from rq2lib import aging_params
    for version in VERSIONS:
        frame = aging_params.read_aging_params(version, path=runs.res3 / "rq2" / f"aging_params_{version}.csv")
        assert len(frame) == len(FITS) * N_BINS and frame["provisional"].all()
        assert (frame["n_boot"] == REPS).all() and (frame["n_boot_failed"] <= REPS).all()
        for fit in FITS:
            rows = aging_params.fit_rows(frame, fit)
            assert np.isfinite(rows["a_lo"].iloc[0]) and rows["a_lo"].iloc[0] <= rows["a_hi"].iloc[0]
            ref = rows[rows["bin"] == int(rows["ref_bin"].iloc[0])].iloc[0]
            assert ref["value_lo"] == 1.0 and ref["value_hi"] == 1.0
        beta1 = aging_params.fit_rows(frame, "beta1")
        assert beta1["beta_lo"].isna().all() and beta1["beta_hi"].isna().all()
        joint = aging_params.fit_rows(frame, "joint")
        assert np.isfinite(joint["beta_lo"].iloc[0]) and joint["beta_lo"].iloc[0] <= joint["beta_hi"].iloc[0]


def test_point_values_do_not_depend_on_the_replicate_count(runs):
    """The point columns of the run without replicates equal those of the run with 5: only the limits and counts move (point_id)."""
    assert runs.first.returncode == 0 and runs.boot1.returncode == 0, runs.boot1.stderr
    from rq2lib import aging_params
    for fit in FITS:
        none = aging_params.fit_rows(frame_of(runs), fit)
        some = aging_params.fit_rows(aging_params.read_aging_params(
            "no_swarm", path=runs.res3 / "rq2" / "aging_params_no_swarm.csv"), fit)
        assert aging_params.point_id(none) == aging_params.point_id(some)


# ================================================================ the curve against the aging-free controls (plan 07-09, Task 1)
def table(folder, name):
    """A table the stage wrote, as strings (no NA conversion)."""
    return pd.read_csv(Path(folder) / "rq2" / name, dtype=str, keep_default_na=False)


def test_stage_writes_controls(runs):
    """--seeds 2 writes the curve and the controls tables: the four controls, both fits, 12 bins, a claim column, two seeds each."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    controls = table(runs.res3, "aging_controls.csv")
    assert {"version", "control", "seed", "fit", "beta", "bin", "value"} <= set(controls.columns)
    for version in VERSIONS:
        part = controls[controls["version"] == version]
        assert set(part["control"]) == set(CONTROLS), version
        assert set(part["fit"]) == set(FITS)
        for control in CONTROLS:
            one = part[part["control"] == control]
            assert sorted(set(one["seed"].astype(int))) == [701, 702], (version, control)
            for (seed, fit), rows in one.groupby(["seed", "fit"]):
                assert sorted(rows["bin"].astype(int)) == list(range(N_BINS)), (version, control, seed, fit)
    curve = table(runs.res3, "aging_curve.csv")
    assert {"version", "row", "fit", "bin", "age_bin", "value", "lo", "hi", "claim"} <= set(curve.columns)
    for control in CONTROLS:
        assert {f"{control}_lo", f"{control}_hi"} <= set(curve.columns), control
    head = curve[curve["row"] == "headline"]
    for version in VERSIONS:
        for fit in FITS:
            rows = head[(head["version"] == version) & (head["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))
            assert list(rows["bin"].astype(int)) == list(range(N_BINS))
            assert set(rows["claim"]) <= {"True", "False", ""}
            # a bin at or below the reference bin (5, 30-60 days) is never claimed
            assert (rows[rows["bin"].astype(int) <= 5]["claim"] == "").all()
            lo, hi = rows["M0_lo"].replace("", np.nan).astype(float), rows["M0_hi"].replace("", np.nan).astype(float)
            ok = lo.notna() & hi.notna()
            assert ok.any() and (lo[ok] <= hi[ok]).all()


def test_claim_column_follows_the_rule(runs):
    """The claim of every headline bin is the rule applied to the control values of the controls table (recomputed here with the hand rule)."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    controls = table(runs.res3, "aging_controls.csv")
    controls["value"] = controls["value"].replace("", np.nan).astype(float)
    curve = table(runs.res3, "aging_curve.csv")
    head = curve[curve["row"] == "headline"]
    for version in VERSIONS:
        for fit in FITS:
            rows = head[(head["version"] == version) & (head["fit"] == fit)].sort_values("bin", key=lambda c: c.astype(int))
            for _, r in rows.iterrows():
                b = int(r["bin"])
                real = float(r["value"]) if r["value"] != "" else np.nan
                expected = ""
                if b > 5 and np.isfinite(real):
                    lows = []
                    for control in CONTROLS:
                        seeds = controls[(controls["version"] == version) & (controls["fit"] == fit) & (controls["control"] == control)
                                         & (controls["bin"].astype(int) == b)]["value"].to_numpy(float)
                        seeds = seeds[np.isfinite(seeds)]
                        lows.append(np.percentile(seeds, 2.5) if len(seeds) else np.nan)
                    if all(np.isfinite(lows)):
                        expected = str(bool(all(real < low for low in lows)))
                assert r["claim"] == expected, (version, fit, b)


def test_controls_have_no_aging():
    """A control network with meta["aging"] set raises; one without passes."""
    import sim_helpers
    import aging
    net = sim_helpers.make_net([("a", 100, "Llama", "u", False), ("b", 200, "Llama", "u", False)], [("a", "b", "finetune")])
    net.meta["aging"] = None
    aging.require_aging_free(net, "M1")
    net.meta["aging"] = ("exp", 30.0)
    with pytest.raises(ValueError, match="M1"):
        aging.require_aging_free(net, "M1")


# ================================================================ check rows, smooth shapes, numbers and figure (plan 07-09, Task 2)
def number(folder, version, family, series, name):
    """The one value (text) of numbers_aging.csv; fails when the row is missing or not unique."""
    frame = table(folder, "numbers_aging.csv")
    rows = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["series"] == series) & (frame["name"] == name)]
    assert len(rows) == 1, (version, family, series, name, len(rows))
    return rows["value"].iloc[0]


def curve_rows(folder, version, row, fit):
    """The 12 rows of aging_curve.csv of one (version, row, fit) in bin order, floats as float."""
    frame = table(folder, "aging_curve.csv")
    part = frame[(frame["version"] == version) & (frame["row"] == row) & (frame["fit"] == fit)].copy()
    part["bin"] = part["bin"].astype(int)
    part = part.sort_values("bin").reset_index(drop=True)
    assert list(part["bin"]) == list(range(N_BINS)), (version, row, fit)
    return part


def as_float(column):
    return column.replace("", np.nan).astype(float).to_numpy()


def test_full_outputs_on_fixture(runs):
    """A run writes the parameter files, all tables and the figure and no note; --max-workers 1 and 2 give identical bytes."""
    for done in (runs.boot1, runs.boot2):
        assert done.returncode == 0, done.stderr
    names = sorted([f"aging_params_{v}.csv" for v in VERSIONS] + list(STAGE_TABLES))
    assert written(runs.res3) == names and written(runs.res4) == names
    assert not (runs.res3 / "rq2" / "aging.md").exists()  # the note is plan 07-13's mode that reads committed tables only
    for name in names:
        assert (runs.res3 / "rq2" / name).read_bytes() == (runs.res4 / "rq2" / name).read_bytes(), name
    png = (runs.res3 / "rq2" / "aging_curve.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
    assert runs.after == runs.before


def test_check_rows(runs):
    """all_parents has at least the hits of the headline, k_ge_1 fewer; first_bin_reference is the headline curve divided by its first value."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    for version in VERSIONS:
        for fit in FITS:
            hits = {row: int(number(runs.res3, version, fit, row, "n_hits")) for row in ("headline",) + CHECK_ROWS}
            assert hits["all_parents"] >= hits["headline"], (version, fit, hits)
            assert hits["k_ge_1"] < hits["headline"], (version, fit, hits)
            head = as_float(curve_rows(runs.res3, version, "headline", fit)["value"])
            first = as_float(curve_rows(runs.res3, version, "first_bin_reference", fit)["value"])
            assert first[0] == 1.0
            np.testing.assert_allclose(first, head / head[0], rtol=1e-3, err_msg=f"{version} {fit}")
            for row in CHECK_ROWS:
                assert len(curve_rows(runs.res3, version, row, fit)) == N_BINS


def test_claim_on_both_populations(runs):
    """The headline and the all_parents row carry the claim of below_all on their own values; the other check rows an empty one; claim_changed_bins is changed_bins of the two."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    from rq2lib import age_claim
    controls = table(runs.res3, "aging_controls.csv")
    controls["value"] = controls["value"].replace("", np.nan).astype(float)
    for version in VERSIONS:
        for fit in FITS:
            matrices = {}
            for control in CONTROLS:
                part = controls[(controls["version"] == version) & (controls["fit"] == fit) & (controls["control"] == control)]
                matrices[control] = np.vstack([g.sort_values("bin", key=lambda c: c.astype(int))["value"].to_numpy(float)
                                               for _, g in part.groupby("seed")])
            verdicts = {}
            for row in ("headline", "all_parents"):
                part = curve_rows(runs.res3, version, row, fit)
                expected = age_claim.below_all(as_float(part["value"]), matrices, 5)
                assert list(part["claim"]) == ["" if f is None else str(f) for f in expected], (version, fit, row)
                verdicts[row] = expected
            for row in ("k_ge_1", "first_bin_reference"):
                assert (curve_rows(runs.res3, version, row, fit)["claim"] == "").all(), (version, fit, row)
            changed = age_claim.changed_bins(verdicts["headline"], verdicts["all_parents"])
            assert number(runs.res3, version, fit, "headline", "claim_changed_bins") == ";".join(str(b) for b in changed)
            assert number(runs.res3, version, fit, "headline", "claimed_span") == age_claim.claimed_span(verdicts["headline"], [0, 1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730])
            assert number(runs.res3, version, fit, "all_parents", "claimed_bins") == age_claim.claimed_bins(verdicts["all_parents"])


def test_parametric_rows(runs):
    """The three kinds run on every version, their estimator column is ageparam.ESTIMATOR, and the exp row equals ageparam.profile with the dated-parent mask and the headline's truncation."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    import load
    from rq2lib import agefit, ageparam, aging_params, events, exposure, params, stagekit
    frame = table(runs.res3, "aging_parametric.csv")
    assert {"version", "kind", "estimator", "parameters", "a", "beta", "loglik", "deviance_vs_step"} <= set(frame.columns)
    for version in VERSIONS:
        part = frame[frame["version"] == version]
        assert sorted(part["kind"]) == sorted(KINDS), version
        assert (part["estimator"] == ageparam.ESTIMATOR).all()
    file = aging_params.read_aging_params("no_swarm", path=runs.res3 / "rq2" / "aging_params_no_swarm.csv")
    k_trunc = int(file["k_trunc"].iloc[0])
    saved = load.DATA
    load.DATA = Path(runs.data)
    try:
        start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
        net = load.load_net("no_swarm", families=params.FAMILIES)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
        ctx, ages = agefit.age_context(net, rep, bounds, months, "no_swarm", "pooled4")
        want = ageparam.profile(ctx, ages, "exp", node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)), k_max=k_trunc, with_deviance=True)
    finally:
        load.DATA = saved
    row = frame[(frame["version"] == "no_swarm") & (frame["kind"] == "exp")].iloc[0]
    assert float(row["param_1"]) == pytest.approx(want["params"][0], rel=1e-6)
    assert float(row["a"]) == pytest.approx(want["a"], rel=1e-6) and float(row["beta"]) == pytest.approx(want["beta"], rel=1e-6)
    assert float(row["loglik"]) == pytest.approx(want["loglik"], rel=1e-6)
    assert float(row["deviance_vs_step"]) == pytest.approx(want["deviance_step"], rel=1e-5, abs=1e-6)


def test_numbers_names(runs):
    """numbers_aging.csv has per version the dated-parent hit share, the separability share, the claimed span and both betas; no held-out name."""
    assert runs.boot1.returncode == 0, runs.boot1.stderr
    from rq2lib import heldout
    frame = table(runs.res3, "numbers_aging.csv")
    assert list(frame.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert set(frame["stage"]) == {"aging"}
    for name in frame["name"]:
        assert not any(part in name.lower() for part in heldout.FORBIDDEN_NAMES), name
    for version in VERSIONS:
        share = float(number(runs.res3, version, "pooled", "", "dated_hit_share"))
        assert 0 < share <= 1
        assert 0 < float(number(runs.res3, version, "pooled", "", "separability_share")) <= 1.5
        assert number(runs.res3, version, "joint", "headline", "claimed_span") != ""
        assert float(number(runs.res3, version, "joint", "headline", "beta")) > 0
        assert float(number(runs.res3, version, "beta1", "headline", "beta")) == 1.0
        assert float(number(runs.res3, version, "joint", "headline", "beta_lo")) <= float(number(runs.res3, version, "joint", "headline", "beta_hi"))
        for kind in KINDS:
            assert number(runs.res3, version, kind, "", "estimator") == "ageparam-1"
    assert number(runs.res3, "", "", "", "provisional") == "True"
    assert number(runs.res3, "", "", "", "claim_low_percentile") == "2.5"
