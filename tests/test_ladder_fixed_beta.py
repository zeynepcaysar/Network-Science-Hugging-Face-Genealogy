"""Tests of M1' at the upper limit of the measured beta, the optional rung of the ladder (MODEL-01, MODEL-02; D-02, D-03), plan 08-18.

rq2lib/refit.py fits a with beta held fixed (fit_a_at_beta), rq2_growth/ladder_fixed_beta.py does so for every version and group at the upper 95% limit of the
group's measured beta and writes results/rq2/ladder_params.csv, rq2lib/ladder_params.py reads that file and refuses what cannot be used, and rq2lib/ladder.py grows the
rung M1p_upper from it. The rung is an addition: the seven required rungs, their replicate files, their rows and the verdict of D-07 are the same with and without it.

The cells with a known kernel are those of tests/test_kernel_fit.py, the parameter files are those of tests/test_ladder_params.py and the scored world
is the hand-made one of tests/test_ladder_table.py.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_fixed_beta.py -m "not data and not slow"
"""
import functools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_kernel_fit
import test_ladder_params
import test_ladder_table
from test_ladder_params import GROUPS, RUNGS, VERSIONS, kernel_value

UPPER = "M1p_upper"
EIGHT = RUNGS + (UPPER,)
JOINT_BETA = 1.26   # the joint-fit beta of the fixture's pooled group (tests/test_ladder_params.py)
COLUMNS = ["version", "group", "row", "beta", "a", "a_at_bound", "beta_source", "n_hits", "k_trunc", "phi", "sigma", "note", "sigma_note", "provisional"]


# ---------------------------------------------------------------- the refit
@functools.lru_cache(maxsize=None)
def fitted(a, beta):
    """(prepared cells, headline fit) of generated cells with this kernel."""
    from rq2lib import kernel
    p = kernel.prepare(test_kernel_fit.poisson_cells(8, 60, a, beta, seed=818, total=50_000.0), test_kernel_fit.identity_classes(60))
    return p, kernel.fit_prepared(p)


@pytest.mark.parametrize("a,beta", [(0.1, 1.01), (1.0, 1.0), (0.3, 1.2)])
def test_point_beta_gives_point_a(a, beta):
    """At the fitted beta the refit gives the fitted a; at another beta the likelihood is lower, and no value of a on a grid beats the one that is returned."""
    from rq2lib import kernel, refit
    p, fit = fitted(a, beta)
    assert fit["converged"] and not fit["a_at_bound"]
    got = refit.fit_a_at_beta(p, fit["beta"])
    assert set(got) == {"a", "loglik", "a_at_bound"}
    assert got["a"] == pytest.approx(fit["a"], rel=1e-6) and got["a_at_bound"] is False
    assert got["loglik"] == pytest.approx(fit["loglik"], abs=1e-6)
    for other in (fit["beta"] - 0.1, fit["beta"] + 0.1):
        off = refit.fit_a_at_beta(p, other)
        assert off["loglik"] < got["loglik"] - 1.0
        assert (off["a"] > got["a"]) == (other > fit["beta"])   # a larger exponent needs a larger offset for the same children of the childless
        grid = [kernel._loglik(p, x, other) for x in np.geomspace(kernel.A_MIN, kernel.A_MAX, 400)]
        assert off["loglik"] >= max(grid)
        assert off["loglik"] == pytest.approx(kernel._loglik(p, off["a"], other), abs=1e-6)


def test_bound_is_flagged():
    """Cells whose childless models never get a child push a to its lower bound: the value is the bound and it is flagged."""
    from rq2lib import kernel, refit
    cells = test_kernel_fit.poisson_cells(8, 60, 0.0, 1.0, seed=818)
    assert (cells.loc[cells["k"] == 0, "hits"] == 0).all() and (cells.loc[cells["k"] == 0, "exposure_s"] > 0).all()
    got = refit.fit_a_at_beta(kernel.prepare(cells, test_kernel_fit.identity_classes(60)), 1.0)
    assert got["a_at_bound"] is True and got["a"] == pytest.approx(kernel.A_MIN, rel=1e-6)


# ---------------------------------------------------------------- the parameter file
def upper_beta(version, group):
    """The upper limit of beta in the fixture: another distance to the point value in every cell."""
    return round(kernel_value(version, group)[1] + 0.05 + 0.01 * GROUPS.index(group) + 0.002 * VERSIONS.index(version), 6)


def upper_a(version, group):
    return round(1.5 * kernel_value(version, group)[0] + 0.001 * GROUPS.index(group), 6)


def param_rows():
    """The rows of ladder_params.csv that belong to the fixture's kernel rows: those of M1 and M2 and those of M1' at the upper limit."""
    upper = [{"version": v, "group": g, "row": "m1p_upper", "beta": upper_beta(v, g), "a": upper_a(v, g), "a_at_bound": False,
              "beta_source": f"params_{v}.csv, column beta_hi", "n_hits": 1000, "k_trunc": 40, "phi": np.nan, "sigma": np.nan, "note": "", "sigma_note": "", "provisional": False}
             for v in VERSIONS for g in GROUPS]
    return [row for pair in zip(test_ladder_params.beta_one_rows(), upper) for row in pair]


def write_limits(results):
    """Put the fixture's upper limits into the beta_hi column of the kernel rows of params_{version}.csv (HFG_RESULTS must point at `results`)."""
    from rq2lib import params
    for version in VERSIONS:
        frame = params.read_params(version)
        for group in GROUPS:
            mine = (frame["group"] == group) & (frame["series"] == "all") & (frame["fit"] == "headline") & (frame["window"] == "family")
            assert mine.sum() == 1
            frame.loc[mine, "beta_hi"] = upper_beta(version, group)
        params.write_params(frame, version)


@pytest.fixture(scope="module")
def with_file(tmp_path_factory):
    """A results folder with the six parameter files of the seven rungs and ladder_params.csv."""
    folder = tmp_path_factory.mktemp("ladder_fixed_beta") / "results"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(folder))
        test_ladder_params.write_results(folder)
        write_limits(folder)
        pd.DataFrame(param_rows()).to_csv(folder / "rq2" / "ladder_params.csv", index=False, lineterminator="\n", float_format="%.8g")
    return folder


@pytest.fixture
def env(with_file, monkeypatch):
    monkeypatch.setenv("HFG_RESULTS", str(with_file))
    return with_file


def test_reader_round_trip(env, tmp_path, monkeypatch):
    """The writer gives the bytes of the fixture's file whatever the order of its rows. The file has the columns of the Design in one row per version and group, typed; row_of gives one of them and names what it has not."""
    from rq2lib import ladder_params
    raw = pd.read_csv(env / "rq2" / "ladder_params.csv", dtype=str, keep_default_na=False)
    assert list(raw.columns) == COLUMNS == list(ladder_params.COLUMNS) and len(raw) == 30
    frame = ladder_params.read_ladder_params()
    mine = copy_of(env, tmp_path, monkeypatch)
    ladder_params.write_ladder_params(param_rows()[::-1])
    assert (mine / "rq2" / "ladder_params.csv").read_bytes() == (env / "rq2" / "ladder_params.csv").read_bytes()
    assert list(zip(frame["version"], frame["group"], frame["row"])) == [(v, g, r) for v in VERSIONS for g in GROUPS for r in ("m1_m2", "m1p_upper")]
    got = ladder_params.row_of(frame, "no_swarm", "Qwen", "m1p_upper")
    assert got["beta"] == upper_beta("no_swarm", "Qwen") and got["a"] == upper_a("no_swarm", "Qwen") and not got["a_at_bound"] and got["n_hits"] == 1000
    for bad in (("no_swarm", "Qwen", "m9"), ("no_swarm", "Falcon", "m1p_upper")):
        with pytest.raises(ValueError, match=bad[2] if bad[2] == "m9" else bad[1]):
            ladder_params.row_of(frame, *bad)


def spoiled(case):
    """(rows of the file with one thing wrong, words of the message)."""
    frame = pd.DataFrame(param_rows())
    at = (frame["version"] == "no_swarm") & (frame["group"] == "Mistral") & (frame["row"] == ("m1_m2" if case.startswith("M1") else "m1p_upper"))
    if case == "M1 a missing":
        frame.loc[at, "a"] = np.nan
        return frame, "no_swarm Mistral m1_m2.*a = nan"
    if case == "M1 beta is not 1":
        frame.loc[at, "beta"] = 1.01
        return frame, "no_swarm Mistral m1_m2.*beta = 1.01"
    if case == "M1 row missing":
        return frame[~at], "no_swarm Mistral m1_m2"
    if case == "M1 sigma is not that of phi":
        frame.loc[at, "sigma"] = 0.5
        return frame, "no_swarm Mistral m1_m2.*sigma"
    if case == "unknown column":
        return frame.assign(colour=0.2), "colour"
    if case == "missing column":
        return frame.drop(columns="k_trunc"), "k_trunc"
    if case == "missing row":
        return frame[~at], "no_swarm Mistral"
    if case == "row twice":
        return pd.concat([frame, frame[at]]), "twice"
    if case == "unknown row":
        return frame.assign(row=frame["row"].replace("m1p_upper", "m3_upper")), "m3_upper"
    if case == "a not positive":
        frame.loc[at, "a"] = 0.0
        return frame, "no_swarm Mistral.*a = 0"
    if case == "a missing":
        frame.loc[at, "a"] = np.nan
        return frame, "no_swarm Mistral.*a = nan"
    if case == "beta not above the measured one":
        frame.loc[at, "beta"] = kernel_value("no_swarm", "Mistral")[1]
        return frame, "no_swarm Mistral.*not above the measured"
    if case == "another beta than the limit":
        frame.loc[at, "beta"] = upper_beta("no_swarm", "Mistral") + 0.01
        return frame, "no_swarm Mistral.*upper limit"
    if case == "provisional":
        return frame.assign(provisional=True), "provisional"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["M1 a missing", "M1 beta is not 1", "M1 row missing", "M1 sigma is not that of phi", "unknown column", "missing column", "missing row", "row twice", "unknown row", "a not positive", "a missing",
                                  "beta not above the measured one", "another beta than the limit", "provisional"])
def test_reader_refuses(env, tmp_path, case):
    from rq2lib import ladder_params
    frame, words = spoiled(case)
    path = tmp_path / "ladder_params.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=words):
        ladder_params.read_ladder_params(path)


def test_missing_file_names_the_stage(tmp_path, monkeypatch):
    from rq2lib import ladder_params
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ladder_fixed_beta.py"):
        ladder_params.read_ladder_params()


# ---------------------------------------------------------------- the rung
def copy_of(results, tmp_path, monkeypatch):
    mine = tmp_path / "results"
    shutil.copytree(results, mine)
    monkeypatch.setenv("HFG_RESULTS", str(mine))
    return mine


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("group", GROUPS)
def test_upper_rung_settings(env, version, group):
    """The rung is the rule of M1' with the beta and the a of the file; the source names the file, the row and the limit."""
    from rq2lib import ladder
    got = ladder.settings(version, group, UPPER)
    assert set(got) == set(ladder.SPEC_KEYS) and got["rung"] == UPPER and got["rule"] == "M1p"
    assert got["beta"] == upper_beta(version, group) and got["a"] == upper_a(version, group)
    assert got["eta"] is None and got["aging"] is None and got["sigma"] is None
    text = " ".join(got["source"].values())
    assert "ladder_params.csv" in text and f"{version} {group}" in text and "upper 95% limit" in text and "joint" not in text


def test_joint_beta_is_refused(with_file, tmp_path, monkeypatch):
    """The joint-fit beta is not the upper limit of the measured one, so a file that holds it stops the rung, and M1 and M2 with it, because the file is read whole (D-03)."""
    from rq2lib import ladder
    mine = copy_of(with_file, tmp_path, monkeypatch)
    frame = pd.DataFrame(param_rows())
    frame.loc[(frame["version"] == "no_swarm") & (frame["group"] == "pooled") & (frame["row"] == "m1p_upper"), "beta"] = JOINT_BETA
    frame.to_csv(mine / "rq2" / "ladder_params.csv", index=False)
    assert ladder.settings("no_swarm", "pooled", "joint")["beta"] == pytest.approx(JOINT_BETA)
    with pytest.raises(ValueError, match="joint fit"):
        ladder.settings("no_swarm", "pooled", UPPER)
    for rung in RUNGS:
        if rung not in ("M1", "M2"):
            ladder.settings("no_swarm", "pooled", rung)


def test_an_a_on_its_bound_grows_nothing(with_file, tmp_path, monkeypatch):
    """A refit whose a lies on a bound stays in the file with its note, and the rung is refused for that group only."""
    from rq2lib import kernel, ladder
    mine = copy_of(with_file, tmp_path, monkeypatch)
    frame = pd.DataFrame(param_rows())
    at = (frame["version"] == "full") & (frame["group"] == "Gemma") & (frame["row"] == "m1p_upper")
    frame.loc[at, ["a", "a_at_bound", "note"]] = [kernel.A_MIN, True, "a is on a bound of the kernel fit"]
    frame.to_csv(mine / "rq2" / "ladder_params.csv", index=False)
    with pytest.raises(ValueError, match="full Gemma.*on a bound"):
        ladder.settings("full", "Gemma", UPPER)
    ladder.settings("full", "Qwen", UPPER)


def test_rung_grows_as_a_direct_call(env):
    """The networks are those of load.simulate with the rule of M1' and the two values, in a stream of their own."""
    import load
    import sim_helpers
    from rq2lib import ladder
    schedule = sim_helpers.bursty_schedule(300)
    labels = ladder.labels("ladder", "no_swarm", "Llama", UPPER, ladder.FAMILY_SEEDS[0])
    got = ladder.grow(schedule, ladder.settings("no_swarm", "Llama", UPPER), labels)
    want = load.simulate(schedule, "M1p", a=upper_a("no_swarm", "Llama"), beta=upper_beta("no_swarm", "Llama"), seed=labels)
    assert sim_helpers.arrays_digest(got) == sim_helpers.arrays_digest(want)


def test_the_rung_is_an_addition(env):
    """RUNGS, the required request and the stamps of its networks are what they were: the optional rung stands beside them, last in every order."""
    import ladder_run
    from rq2lib import ladder, ladder_runs
    assert tuple(ladder.RUNGS) == RUNGS and ladder.OPTIONAL_RUNGS == (UPPER,) and ladder.ALL_RUNGS == EIGHT
    assert UPPER in ladder.RUNG_LABELS and UPPER not in ladder.AGED_RUNGS
    assert len(ladder_run.REQUIRED) == 10500 and {k[2] for k in ladder_run.REQUIRED} == set(RUNGS)
    more = ladder_run.request_keys(VERSIONS, GROUPS, EIGHT, 100)
    assert len(more) == 12000 and [k for k in more if k[2] != UPPER] == list(ladder_run.REQUIRED)
    assert {k[3] for k in more if k[1:3] == ("pooled", UPPER)} == set(range(1001, 1101)) and {k[3] for k in more if k[1:3] == ("Qwen", UPPER)} == set(range(1101, 1201))
    assert ladder_runs.chosen_step(UPPER) == ladder_runs.chosen_step("M1p")


def test_required_rows_of_the_networks_table(tmp_path, monkeypatch, capsys):
    """ladder_run.py with the eighth rung writes a final table whose rows of the seven are the same bytes; the rung alone is grown and writes no table."""
    import load
    import ladder_run
    import test_ladder_stage
    import hubs_fixture
    from rq2lib import ladder, ladder_params, ladder_runs
    data, results, _ = hubs_fixture.build(tmp_path)
    monkeypatch.setattr(load, "DATA", data)
    monkeypatch.setenv("HFG_DATA", str(data))
    monkeypatch.setenv("HFG_RESULTS", str(results))
    test_ladder_params.write_results(results)
    test_ladder_stage.put_steps(results)
    monkeypatch.setattr(ladder_runs, "run", test_ladder_stage.serial_run())
    small = ("M0", "M1p")
    monkeypatch.setattr(ladder_run, "REQUIRED", tuple(ladder_run.request_keys(("no_swarm",), ("pooled", "Llama"), small, 2)))
    args = ["--versions", "no_swarm", "--groups", "pooled", "Llama", "--seeds", "2", "--rungs"]
    table = Path(results) / "rq2" / "ladder_networks.csv"
    assert ladder_run.main([*args, *small]) == 0
    before = table.read_text(encoding="utf-8").splitlines()
    capsys.readouterr()
    assert ladder_run.main([*args, *small, UPPER]) == 1 and "m1p_upper" in capsys.readouterr().err   # no parameters of the rung yet
    write_limits(results)
    ladder_params.write_ladder_params(param_rows())
    assert ladder_run.main([*args, UPPER]) == 0
    assert "no table written" in capsys.readouterr().out and table.read_text(encoding="utf-8").splitlines() == before
    assert ladder_run.main([*args, *small, UPPER]) == 0
    after = table.read_text(encoding="utf-8").splitlines()
    assert [line for line in after if f",{UPPER}," not in line] == before and len(after) == len(before) + 4
    assert not [line for line in after[1:] if not line.endswith(",False")]
    assert ladder.RUNGS == RUNGS


def test_the_rung_is_there_when_its_rows_are(env, tmp_path, monkeypatch):
    """ladder_params.csv is a file of M1 and M2 as well, so the optional rung is in the default request only when the file has its rows."""
    from rq2lib import ladder, ladder_params
    mine = copy_of(env, tmp_path, monkeypatch)
    assert ladder_params.has_upper() and ladder.default_rungs() == EIGHT
    ladder_params.write_ladder_params(test_ladder_params.beta_one_rows())
    assert not ladder_params.has_upper() and ladder.default_rungs() == RUNGS
    ladder.settings("full", "Qwen", "M1")
    with pytest.raises(ValueError, match="m1p_upper"):
        ladder.settings("full", "Qwen", UPPER)
    ladder_params.write_ladder_params(param_rows()[:-1])   # some of its rows: a broken file, not a missing rung
    with pytest.raises(ValueError, match="quant_collapsed Gemma m1p_upper"):
        ladder_params.read_ladder_params()
    (mine / "rq2" / "ladder_params.csv").unlink()
    assert not ladder_params.has_upper() and ladder.default_rungs() == RUNGS
    with pytest.raises(FileNotFoundError, match="ladder_fixed_beta.py"):
        ladder.settings("full", "Qwen", "M2")


def test_a_spread_without_an_estimate_stops_m2_only(env, tmp_path, monkeypatch):
    """A spread under (a, 1) that is no estimate keeps M1 and refuses M2 with its reason."""
    from rq2lib import ladder, ladder_params
    copy_of(env, tmp_path, monkeypatch)
    rows = param_rows()
    rows[0].update(phi=np.nan, sigma=np.nan, sigma_note="phi fit did not converge")
    ladder_params.write_ladder_params(rows)
    ladder.settings("full", "pooled", "M1")
    with pytest.raises(ValueError, match="full pooled.*phi fit did not converge"):
        ladder.settings("full", "pooled", "M2")


def test_the_step_check_keeps_the_settings_it_ran_with(env):
    """earlier_settings gives M1 and M2 the offset and the spread of the free-beta kernel, as they were when the step check was made; every other rung is the one of settings()."""
    import ladder_step
    from rq2lib import ladder
    for group in GROUPS:
        a, _ = kernel_value("no_swarm", group)
        one, two = (ladder.earlier_settings("no_swarm", group, rung) for rung in ("M1", "M2"))
        assert one["a"] == two["a"] == pytest.approx(a, rel=1e-7) and one["beta"] == two["beta"] == 1.0
        assert two["sigma"] == pytest.approx(np.sqrt(np.log1p(test_ladder_params.fitness_phi("no_swarm", group))), rel=1e-7) and two["eta"] == ("lognormal", two["sigma"])
        assert one["source"]["a"].endswith("(column a), beta fixed at 1") and "params_no_swarm.csv" in one["source"]["a"] and "fitness_params_no_swarm.csv" in two["source"]["sigma"]
        for rung in RUNGS:
            assert (ladder.earlier_settings("no_swarm", group, rung) == ladder.settings("no_swarm", group, rung)) == (rung not in ("M1", "M2")), rung
            task = ladder_step.step_tasks("no_swarm", (rung,), (1,), (1401,), groups=(group,))[0]
            assert task["spec"] == ladder.earlier_settings("no_swarm", group, rung)


# ---------------------------------------------------------------- the stage
def test_stage_writes_the_refit(tmp_path, monkeypatch, capsys):
    """ladder_fixed_beta.py on a simulated network: one row per version and group at the upper limit, the same bytes for any worker count, and a refit that does not
    give back the measured a at the measured beta stops the stage before anything is written."""
    import ladder_fixed_beta
    import test_refit
    from rq2lib import bootstrap, fitness_params, groups, kernel, ladder_params, params, refit
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "results"))
    test_ladder_params.write_results(tmp_path / "results")
    inp = test_refit.original()
    monkeypatch.setattr(refit, "inputs", lambda version: inp)
    fits = {}
    for group in GROUPS:
        rd = bootstrap.row_data(inp["ctx"], node_mask=None if group == "pooled" else groups.family_mask(inp["net"], group), truncate=True, k_min=0)
        fits[group] = (kernel.fit_prepared(rd["p_fit"]), rd)
    for version in VERSIONS:
        frame = params.read_params(version)
        for group, (fit, rd) in fits.items():
            mine = (frame["group"] == group) & (frame["series"] == "all") & (frame["fit"] == "headline") & (frame["window"] == "family")
            frame.loc[mine, ["a", "beta", "beta_hi"]] = [float(format(x, ".8g")) for x in (fit["a"], fit["beta"], fit["beta"] + 0.08)]
            frame.loc[mine, ["n_hits", "k_trunc"]] = [int(rd["n_hits"]), int(rd["k_trunc"])]
        params.write_params(frame, version)
        spreads = fitness_params.read_fitness_params(version)
        for group, (fit, rd) in fits.items():
            phi, _ = refit.spread_under(inp, float(format(fit["a"], ".8g")), float(format(fit["beta"], ".8g")), inp["cohort_family"] == params.FAMILIES.index(group) if group != "pooled" else None)
            spreads.loc[spreads["group"] == group, ["phi", "gamma_shape", "lognormal_sigma"]] = [phi, 1 / phi, np.sqrt(np.log1p(phi))]
        fitness_params.write_fitness_params(spreads, version)
    assert ladder_fixed_beta.main([]) == 0
    folder = tmp_path / "results" / "rq2"
    first = [(folder / n).read_bytes() for n in ("ladder_params.csv", "numbers_ladder_fixed_beta.csv")]
    got = ladder_params.read_ladder_params()
    numbers = pd.read_csv(folder / "numbers_ladder_fixed_beta.csv", dtype=str, keep_default_na=False)
    for group, (fit, rd) in fits.items():
        row = ladder_params.row_of(got, "full", group, "m1p_upper")
        assert row["a"] == pytest.approx(refit.fit_a_at_beta(rd["p_fit"], row["beta"])["a"], rel=1e-7) and row["a"] > fit["a"]
        assert row["n_hits"] == rd["n_hits"] and row["k_trunc"] == rd["k_trunc"]
        one = ladder_params.row_of(got, "full", group, "m1_m2")
        best = refit.fit_a_at_beta(rd["p_fit"], 1.0)
        assert one["beta"] == 1.0 and one["a"] == pytest.approx(best["a"], rel=1e-7) and one["n_hits"] == rd["n_hits"]
        assert all(kernel._loglik(rd["p_fit"], best["a"] * step, 1.0) < best["loglik"] for step in (0.99, 1.01, fit["a"] / best["a"]))   # the maximum at the beta that is grown
        read = inp["cohort_family"] == params.FAMILIES.index(group) if group != "pooled" else None
        phi, note = refit.spread_under(inp, best["a"], 1.0, read)
        assert note == one["sigma_note"] == "" and one["phi"] == pytest.approx(phi, rel=1e-7) and one["sigma"] == pytest.approx(np.sqrt(np.log1p(phi)), rel=1e-7)
        value = numbers[(numbers["version"] == "full") & (numbers["family"] == group) & (numbers["series"] == "m1p_upper")].set_index("name")["value"].astype(float)
        assert value["a_refit_at_measured_beta"] == pytest.approx(value["a_measured"], rel=1e-5) and value["a_upper"] == pytest.approx(row["a"], rel=1e-7)
        assert float(numbers[(numbers["version"] == "full") & (numbers["family"] == group) & (numbers["name"] == "loglik_gain")]["value"].iloc[0]) > 0
    assert ladder_fixed_beta.main(["--rows", "m1_m2"]) == 2 and "m1p_upper" in capsys.readouterr().err   # the rows of the optional rung are not dropped in silence
    (folder / "ladder_params.csv").unlink()
    assert ladder_fixed_beta.main(["--rows", "m1_m2"]) == 0 and not ladder_params.has_upper()
    assert ladder_fixed_beta.main(["--provisional"]) == 0
    with pytest.raises(ValueError, match="provisional"):
        ladder_params.read_ladder_params()
    assert ladder_fixed_beta.main([]) == 0 and [(folder / n).read_bytes() for n in ("ladder_params.csv", "numbers_ladder_fixed_beta.csv")] == first
    frame = params.read_params("no_swarm")
    frame.loc[(frame["group"] == "Qwen") & (frame["series"] == "all") & (frame["fit"] == "headline"), "a"] *= 1.01
    params.write_params(frame, "no_swarm")
    capsys.readouterr()
    assert ladder_fixed_beta.main([]) == 1
    assert "no_swarm Qwen" in capsys.readouterr().err and (folder / "ladder_params.csv").read_bytes() == first[0]


# ---------------------------------------------------------------- the table and the note
def code_of(main, args):
    """The exit code of a stage; a refused argument (argparse) counts as its code."""
    try:
        return main(args)
    except SystemExit as e:
        return e.code


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """{"seven", "eight"}: the output folder of ladder_table.py on the hand-made world, without and with the optional rung."""
    _, ladder_table = test_ladder_table.lazy()
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(test_ladder_table.CENTRE, UPPER, 0.44)
        root = test_ladder_table.setup_world(mp, tmp_path_factory.mktemp("eight"))
        test_ladder_table.write_world(VERSIONS, EIGHT, test_ladder_table.N_SEEDS)
        # the file of the refit is there in both runs: only the scored networks say that the run was made
        (root / "results" / "rq2" / "numbers_ladder_fixed_beta.csv").write_text("stage,version,family,series,name,value\n", encoding="utf-8")
        for name, args in (("seven", []), ("eight", ["--rungs", *EIGHT])):
            code = code_of(ladder_table.main, args)
            out[name] = root / f"{name}_exit_{code}"
            shutil.copytree(root / "results" / "rq2", out[name])
    return out


def lines_of(folder, name):
    return (folder / name).read_text(encoding="utf-8").splitlines()


def test_table_with_and_without(scored):
    """With the rung every row of the seven keeps its bytes and the verdict its text; without it the note says that the run was not made."""
    from rq2lib import score_table
    assert [folder.name for folder in scored.values()] == ["seven_exit_0", "eight_exit_0"]
    for name, rows in (("ladder_table.csv", 3 * 11), ("ladder_shape.csv", None)):
        seven, eight = lines_of(scored["seven"], name), lines_of(scored["eight"], name)
        assert UPPER not in "\n".join(seven) and [line for line in eight if f",{UPPER}," not in line] == seven
        assert len(eight) > len(seven) and (rows is None or len(eight) == len(seven) + rows)
    assert not [line for line in lines_of(scored["eight"], "ladder_table.csv")[1:] if not line.endswith(",False")]   # final, not provisional
    verdict = lambda name: [line for line in lines_of(scored[name], "numbers_ladder_table.csv") if ",verdict," in line or ",vote," in line]  # noqa: E731
    assert verdict("seven") == verdict("eight") and len(verdict("seven")) > 15
    notes = {name: (folder / "ladder_table.md").read_text(encoding="utf-8") for name, folder in scored.items()}
    assert score_table.CUT_UPPER in notes["seven"] and score_table.DONE_UPPER not in notes["seven"]
    assert score_table.DONE_UPPER in notes["eight"] and score_table.CUT_UPPER not in notes["eight"] and score_table.CUT_LIMITS in notes["eight"]
    assert "Of 105 comparisons" in notes["seven"] and "Of 120 comparisons" in notes["eight"]
    assert UPPER not in notes["seven"].replace(score_table.CUT_UPPER, "") and notes["eight"].count("| M1′ upper |") == 3 * 11 + 3   # the results and the tail slope table
    assert f"--rungs {' '.join(EIGHT)}" in notes["eight"] and "--rungs" not in notes["seven"]
    # what was fixed before the first network with aging was read is said of the rungs of which it is true: not of M1 and M2, and not of the optional rung
    before = ("The rule, the steps, the seeds and the parameters of M0, M1′, M3, the joint fit and fitness without popularity were fixed in code and committed before the first network with "
              "aging was read")
    rule = {name: text.split("## The rule")[1].split("\n## ")[0] for name, text in notes.items()}
    assert before in rule["seven"] and "M1′ upper" not in rule["seven"]
    assert before in rule["eight"] and all("The a of M1 and M2 and the spread of M2 were corrected after it" in text and "every parameter" not in text for text in rule.values())
    assert "M1′ upper was added after the first score" in rule["eight"] and "no part in the verdict" in rule["eight"]
    measured = {name: next(line for line in text.split("\n") if "from parameters measured in Phases 5 to 7" in line) for name, text in notes.items()}
    assert "M1′ upper" not in measured["seven"] and "the a of M1, M2 and M1′ upper was fitted again in Phase 8" in measured["eight"]


def test_incomplete_rung_stops(tmp_path, monkeypatch, capsys):
    """Asked for the eighth rung without all of its networks, the stage names it, exits 1 and writes nothing; the seven are scored without it."""
    _, ladder_table = test_ladder_table.lazy()
    monkeypatch.setitem(test_ladder_table.CENTRE, UPPER, 0.44)
    root = test_ladder_table.setup_world(monkeypatch, tmp_path)
    test_ladder_table.write_world(VERSIONS, EIGHT, test_ladder_table.N_SEEDS, skip={("full", "Gemma", UPPER, 2)})
    assert code_of(ladder_table.main, ["--rungs", *EIGHT]) == 1
    assert f"full Gemma {UPPER}" in capsys.readouterr().err and not (root / "results" / "rq2" / "ladder_table.csv").exists()
    assert ladder_table.main(["--rungs", *RUNGS[:-1], UPPER]) == 2   # a required rung is missing: a subset, with or without the optional one
    assert ladder_table.main([]) == 0


def test_base_rows_with_the_eighth_rung(scored):
    """The four matched base models keep their real rows on every version; the simulated cells of the eighth rung are n/a for the reason of the other seven."""
    from rq2lib import params, score_table
    assert [folder.name for folder in scored.values()] == ["seven_exit_0", "eight_exit_0"]
    bases = {name: [line for line in lines_of(folder, "ladder_table.csv") if ",base:" in line] for name, folder in scored.items()}
    assert bases["seven"] == bases["eight"] and len(bases["eight"]) == 3 * 4 * len(score_table.BASE_STATISTICS)
    frame = pd.read_csv(scored["eight"] / "ladder_table.csv", dtype=str, keep_default_na=False)
    mine = frame[frame["group"].str.startswith("base:")]
    assert set(mine["rung"]) == {"n/a"} and set(mine["median"]) == {""} and mine["note"].str.contains(score_table.BASE_REASON, regex=False).all()
    sections = [(folder / "ladder_table.md").read_text(encoding="utf-8").split("## The matched base models")[1].split("\n## ")[0] for folder in scored.values()]
    assert sections[0] == sections[1] and all(sections[1].count(f"| {label} |") == 3 for label in params.BASE_LABELS)
