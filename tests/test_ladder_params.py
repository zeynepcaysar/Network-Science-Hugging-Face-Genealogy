"""Tests of the rung table of the ladder: seven rungs, five groups, three versions, every number from a committed parameter file (MODEL-01, MODEL-02;
D-03, D-04, D-05), plan 08-04.

The module fixture writes small parameter files of its own, with a different value for every version, family and fit, so a value taken from the
wrong row shows: params_{version}.csv and fitness_params_{version}.csv (tests/fitness_fixture, tests/test_fitness_params), aging_params_{version}.csv,
aging_fitness.csv, aging_groups.csv and aging_spread_families.csv. The expected values are computed in this file from the numbers that the fixture was
built with, never by rq2lib.ladder. The tests that grow networks with aging (M3 and the joint fit) compare arrays, settings and meta only: no
validation statistic of such a network is computed, stored or printed here (D-07, the owner's decision is plan 08-05). The data test reads the
committed bytes (`git show HEAD:results/rq2/<file>`).

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_params.py -q -rs
"""
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import sim_helpers
import test_age_group_params as groups
import test_aging_fitness
import test_aging_params
import test_fitness_params

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
AGED = ("M3", "joint")
EARLIER_SEEDS = (set(range(1, 21)) | set(range(101, 111)) | set(range(201, 211)) | set(range(301, 311)) | set(range(401, 411)) | set(range(501, 521))
                 | set(range(601, 611)) | set(range(701, 721)) | set(range(901, 907)))   # written here, not read from the modules
PHASE8_RANGES = {"POOLED_SEEDS": (1001, 1100), "FAMILY_SEEDS": (1101, 1200), "FORECAST_SEEDS": (1201, 1300), "HOLDOUT_SEEDS": (1301, 1400),
                 "STEP_SEEDS": (1401, 1430), "LIMIT_SEEDS": (1501, 1600), "ALPHA_SEEDS": (1601, 1700), "PILOT_SEEDS": (1901, 1906)}
SPREAD_PHI = 0.09   # the family spreads of tests/test_age_group_params


def kernel_value(version, group):
    """(a, beta) of the free-beta kernel row of a group in the fixture; the pooled one is the primary row."""
    vi = VERSIONS.index(version)
    if group == "pooled":
        return fitness_fixture.PRIMARY_A[version], 1.02 + 0.01 * vi
    gi = FAMILIES.index(group)
    return 0.2 + 0.05 * gi + 0.01 * vi, 1.03 + 0.02 * gi + 0.005 * vi


def beta_one_value(version, group):
    """(a, phi) of the fixture's row for the rungs that grow at beta 1 with popularity (M1, M2): neither is the value of the free-beta kernel row."""
    a, _ = kernel_value(version, group)
    return round(0.8 * a - 0.001 * GROUPS.index(group), 6), round(fitness_phi(version, group) + 0.0125, 6)


def beta_one_rows():
    """The rows of ladder_params.csv that M1 and M2 are grown from."""
    out = []
    for v in VERSIONS:
        for g in GROUPS:
            a, phi = beta_one_value(v, g)
            out.append({"version": v, "group": g, "row": "m1_m2", "beta": 1.0, "a": a, "a_at_bound": False, "beta_source": "held at 1, the beta that M1 and M2 grow with",
                        "n_hits": 1000, "k_trunc": 40, "phi": phi, "sigma": float(format(math.sqrt(math.log1p(phi)), ".8g")), "note": "", "sigma_note": "", "provisional": False})
    return out


def fitness_phi(version, group):
    return 0.04 + 0.01 * VERSIONS.index(version) + 0.005 * (GROUPS.index(group) if group in GROUPS else 0)


def pooled_spread_phi(version, fit):
    return (0.06 + 0.01 * VERSIONS.index(version)) if fit == "beta1" else 0.2


def write_results(results):
    """Write the six kinds of parameter files into results/rq2 (HFG_RESULTS must point at `results`)."""
    from rq2lib import aging_fitness, aging_params, fitness_params, params
    for version in VERSIONS:
        rows = fitness_fixture.params_rows(version)
        for row in rows:
            if row["series"] == "all" and row["fit"] == "headline" and row["window"] == "family" and (row["group"] in FAMILIES or row["is_primary"]):
                row["a"], row["beta"] = kernel_value(version, row["group"])
        params.write_params(params.params_frame(rows), version)
        fp = [test_fitness_params.make_row(g, version, phi=fitness_phi(version, g)) for g in fitness_params.GROUPS]
        fitness_params.write_fitness_params(fitness_params.fitness_params_frame(fp), version)
        aging_params.write_aging_params(aging_params.aging_params_frame(test_aging_params.make_rows(version)), version)
    spread = [test_aging_fitness.make_row(v, "pooled", fit, phi=pooled_spread_phi(v, fit)) for v in VERSIONS for fit in ("joint", "beta1")]
    aging_fitness.write_spread(aging_fitness.spread_frame(spread))
    folder = Path(results) / "rq2"
    groups.groups_frame().to_csv(folder / "aging_groups.csv", index=False, lineterminator="\n")
    groups.spread_frame().to_csv(folder / "aging_spread_families.csv", index=False, lineterminator="\n")
    pd.DataFrame(beta_one_rows()).to_csv(folder / "ladder_params.csv", index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ladder_params") / "results"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(folder))
        write_results(folder)
    return folder


@pytest.fixture
def env(results, monkeypatch):
    monkeypatch.setenv("HFG_RESULTS", str(results))
    return results


def expected(version, group, rung):
    """What the Design table says a rung takes from the fixture files, as a dict of the settings values."""
    a_k, beta_k = kernel_value(version, group)
    a_one, phi_one = beta_one_value(version, group)
    sigma_one = math.sqrt(math.log1p(phi_one))
    want = {"rung": rung, "rule": rung, "a": None, "beta": None, "eta": None, "aging": None, "sigma": None}
    if rung == "M0":
        want.update(beta=0.0)
    elif rung == "M1":
        want.update(a=a_one, beta=1.0)
    elif rung == "M1p":
        want.update(a=a_k, beta=beta_k)
    elif rung == "M2":
        want.update(a=a_one, beta=1.0, eta=("lognormal", sigma_one), sigma=sigma_one)
    elif rung == "gamma":
        want.update(rule=None, a=a_k, beta=0.0, eta=("gamma", a_k))
    elif group == "pooled":
        fit = "beta1" if rung == "M3" else "joint"
        a, beta = (0.55, 1.0) if fit == "beta1" else (0.9, 1.26)
        sigma = math.sqrt(math.log1p(pooled_spread_phi(version, "beta1"))) if rung == "M3" else None
        want.update(rule="M3" if rung == "M3" else None, a=a, beta=1.0 if rung == "M3" else beta, aging=("piecewise", test_aging_params.EDGES, test_aging_params.VALUES),
                    sigma=sigma, eta=None if sigma is None else ("lognormal", sigma))
    else:
        fit = "beta1" if rung == "M3" else "joint"
        a, beta = groups.kernel_of(version, group, fit)
        sigma = math.sqrt(math.log1p(SPREAD_PHI)) if rung == "M3" else None
        want.update(rule="M3" if rung == "M3" else None, a=a, beta=1.0 if rung == "M3" else beta,
                    aging=("piecewise", groups.EDGES[groups.GRID_OF[group]], tuple(groups.values_of(version, group, fit))),
                    sigma=sigma, eta=None if sigma is None else ("lognormal", sigma))
    return want


def same(got, want):
    assert got["rung"] == want["rung"] and got["rule"] == want["rule"]
    for key in ("beta", "a", "sigma"):
        if want[key] is None:
            assert got[key] is None, key
        else:
            assert got[key] == pytest.approx(want[key], rel=1e-7), key
    for key in ("eta", "aging"):
        if want[key] is None:
            assert got[key] is None, key
        else:
            assert got[key][0] == want[key][0] and np.allclose(np.hstack([np.ravel(x) for x in got[key][1:]]),
                                                               np.hstack([np.ravel(x) for x in want[key][1:]]), rtol=1e-7), key


# ---------------------------------------------------------------- the settings
@pytest.mark.parametrize("version", ("no_swarm", "quant_collapsed"))
@pytest.mark.parametrize("group", ("pooled", "Mistral", "Llama"))
@pytest.mark.parametrize("rung", RUNGS)
def test_settings_come_from_the_files(env, version, group, rung):
    """Every number equals the cell that the Design table names, and `source` names the file and row of each used value."""
    from rq2lib import ladder
    got = ladder.settings(version, group, rung)
    assert set(got) == {"rung", "rule", "a", "beta", "eta", "aging", "sigma", "source"}
    same(got, expected(version, group, rung))
    text = " ".join(str(v) for v in got["source"].values())
    if rung == "M0":
        assert got["source"] == {}
    if rung in ("M1p", "gamma"):
        assert f"params_{version}.csv" in text and (group == "pooled" or group in text)
    if rung in ("M1", "M2"):   # the offset belongs to the beta that is grown (CR-02 of the Phase 8 review)
        assert "ladder_params.csv" in text and f"{version} {group}" in text and "beta" in text and f"params_{version}.csv" not in text
    if rung in AGED and group == "pooled":
        assert f"aging_params_{version}.csv" in text
        assert (f"aging_fitness.csv" in text) == (rung == "M3")
    if rung in AGED and group != "pooled":
        assert "aging_groups.csv" in text and group in text and ("aging_spread_families.csv" in text) == (rung == "M3")
        assert groups.GRID_OF[group] in text   # the note can say which grid was measured for the family


def test_family_rungs_use_their_own_rows(env):
    """The four families differ from each other and from the pooled group in every kernel, spread and curve value: no row is reused."""
    from rq2lib import ladder
    for rung in ("M1", "M1p", "M2", "gamma", "M3", "joint"):
        seen = [ladder.settings("no_swarm", group, rung)["a"] for group in GROUPS]
        assert len(set(seen)) == 5, (rung, seen)
    curves = {group: ladder.settings("no_swarm", group, "M3")["aging"][2] for group in FAMILIES}
    assert len(curves["Llama"]) == len(curves["Qwen"]) == 12 and len(curves["Mistral"]) == len(curves["Gemma"]) == 5
    assert len({v for c in curves.values() for v in c}) == sum(len(c) for c in curves.values()) - 3   # only the four reference bins (exactly 1) coincide


def test_the_headline_beta_is_never_the_joint_beta(env):
    """M1' takes the measured headline beta of the kernel row; the joint beta (with its curve) appears only in the joint rung (D-03)."""
    from rq2lib import ladder
    for version in VERSIONS:
        assert ladder.settings(version, "pooled", "M1p")["beta"] == pytest.approx(kernel_value(version, "pooled")[1])
        assert ladder.settings(version, "pooled", "joint")["beta"] == pytest.approx(1.26)
        for rung in set(RUNGS) - {"joint"}:
            assert ladder.settings(version, "pooled", rung)["beta"] != pytest.approx(1.26)


def test_gamma_is_fitness_without_popularity(env):
    """D-05: beta = 0, no aging, a gamma fitness whose shape is the measured a of the group's kernel row."""
    from rq2lib import ladder
    for group in GROUPS:
        got = ladder.settings("no_swarm", group, "gamma")
        a = kernel_value("no_swarm", group)[0]
        assert got["rule"] is None and got["beta"] == 0.0 and got["aging"] is None and got["eta"] == ("gamma", pytest.approx(a, rel=1e-7))


def test_unknown_names_are_refused(env):
    from rq2lib import ladder
    for bad, word in ((("no_swarm", "pooled", "M9"), "M9"), (("no_swarm", "Falcon", "M1"), "Falcon"), (("everything", "pooled", "M1"), "everything")):
        with pytest.raises(ValueError, match=word):
            ladder.settings(*bad)


def test_missing_file_names_the_stage(tmp_path, monkeypatch):
    from rq2lib import ladder
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError):
        ladder.settings("no_swarm", "pooled", "M1")
    assert ladder.settings("no_swarm", "pooled", "M0")["a"] is None   # M0 needs no file


def test_unplantable_spread_raises(results, tmp_path, monkeypatch):
    """M3 is refused, never grown without fitness under the same name; the other rungs of the same row are still built."""
    from rq2lib import aging_fitness, ladder
    mine = tmp_path / "results"
    shutil.copytree(results, mine)
    monkeypatch.setenv("HFG_RESULTS", str(mine))
    rows = [test_aging_fitness.make_row(v, "pooled", fit, phi=pooled_spread_phi(v, fit), phi_converged=not (v == "no_swarm" and fit == "beta1"))
            for v in VERSIONS for fit in ("joint", "beta1")]
    aging_fitness.write_spread(aging_fitness.spread_frame(rows))
    with pytest.raises(ValueError, match=r"M3.*no_swarm|no_swarm.*M3"):
        ladder.settings("no_swarm", "pooled", "M3")
    assert ladder.settings("full", "pooled", "M3")["sigma"] is not None
    assert ladder.settings("no_swarm", "pooled", "joint")["eta"] is None
    frame = groups.spread_frame()
    frame.loc[(frame["version"] == "no_swarm") & (frame["group"] == "Mistral") & (frame["kernel_fit"] == "beta1"), ["phi", "gamma_shape", "lognormal_sigma"]] = [
        1e-4, 1e4, math.sqrt(math.log1p(1e-4))]
    frame.to_csv(mine / "rq2" / "aging_spread_families.csv", index=False, lineterminator="\n")
    with pytest.raises(ValueError, match=r"no_swarm Mistral beta1"):
        ladder.settings("no_swarm", "Mistral", "M3")
    for fine in (("no_swarm", "Mistral", "joint"), ("no_swarm", "Mistral", "M2"), ("no_swarm", "Llama", "M3")):
        ladder.settings(fine[0], fine[1], fine[2])


def test_a_curve_and_spread_that_disagree_are_refused(results, tmp_path, monkeypatch):
    """The family's curve file and spread file must carry the same (a, beta): a row from another run is refused with the names."""
    from rq2lib import ladder
    mine = tmp_path / "results"
    shutil.copytree(results, mine)
    monkeypatch.setenv("HFG_RESULTS", str(mine))
    frame = groups.spread_frame()
    frame.loc[(frame["version"] == "full") & (frame["group"] == "Gemma") & (frame["kernel_fit"] == "beta1"), "a"] = 0.5
    frame.to_csv(mine / "rq2" / "aging_spread_families.csv", index=False, lineterminator="\n")
    with pytest.raises(ValueError, match=r"full Gemma beta1"):
        ladder.settings("full", "Gemma", "M3")


# ---------------------------------------------------------------- the networks (arrays and meta only; D-07)
def labels_of(rung, seed=1001):
    return ("probe", "no_swarm", "pooled", rung, seed)


def digest(net):
    return sim_helpers.arrays_digest(net)


def test_aged_rungs_match_phase7(env):
    """At the default step and the same labels, M3 and joint give the arrays of aging_sim.simulate_aged; a step reaches load.simulate (meta step)."""
    import load
    from rq2lib import aging_sim, ladder
    schedule = sim_helpers.bursty_schedule(400)
    point = {fit: aging_sim.aging_point("no_swarm", fit) for fit in ("beta1", "joint")}
    sigma = aging_sim.spread_sigma("no_swarm", "beta1")
    for rung, fit, s in (("M3", "beta1", sigma), ("joint", "joint", None)):
        spec = ladder.settings("no_swarm", "pooled", rung)
        got = ladder.grow(schedule, spec, ("aging_rule", "no_swarm", 401))
        want = aging_sim.simulate_aged(schedule, point[fit], s, ("aging_rule", "no_swarm", 401))
        assert digest(got) == digest(want)
        assert got.meta["aging"] == want.meta["aging"] and got.meta["a"] == want.meta["a"] and got.meta["beta"] == want.meta["beta"]
        assert got.meta["step"] == load.SIM_STEP and got.meta["eta"] == want.meta["eta"]
        coarse = ladder.grow(schedule, spec, ("aging_rule", "no_swarm", 401), step=0.05)
        assert coarse.meta["step"] == 0.05 and digest(coarse) != digest(got)


@pytest.mark.parametrize("group", FAMILIES)
def test_family_aged_rungs_use_the_family_curve(env, group):
    """A family's M3 and joint networks are the load.simulate calls of its own file values (a, beta, curve, sigma), nothing pooled."""
    import load
    from rq2lib import ladder
    schedule = sim_helpers.bursty_schedule(400)
    want = expected("no_swarm", group, "M3")
    direct = load.simulate(schedule, "M3", a=want["a"], eta=want["eta"], aging=want["aging"], seed=labels_of("M3"))
    got = ladder.grow(schedule, ladder.settings("no_swarm", group, "M3"), labels_of("M3"))
    assert digest(got) == digest(direct) and got.meta["aging"] == want["aging"]
    want = expected("no_swarm", group, "joint")
    direct = load.simulate(schedule, None, a=want["a"], beta=want["beta"], aging=want["aging"], seed=labels_of("joint"))
    got = ladder.grow(schedule, ladder.settings("no_swarm", group, "joint"), labels_of("joint"))
    assert digest(got) == digest(direct) and got.meta["eta"] is None and got.meta["beta"] == want["beta"]


def test_gamma_matches_the_phase7_control(env):
    """With the labels of control_nets, the gamma rung gives the arrays of simulate_control (floored draw, beta 0, shape a)."""
    from rq2lib import control_nets, ladder
    schedule = sim_helpers.bursty_schedule(400)
    got = ladder.grow(schedule, ladder.settings("no_swarm", "pooled", "gamma"), ("aging_control", "no_swarm", "gamma", 701))
    want = control_nets.simulate_control(schedule, "gamma", "no_swarm", 701)
    assert digest(got) == digest(want) and got.meta["beta"] == 0.0 and got.meta["aging"] is None


def test_m1p_matches_a_direct_call_and_differs_from_m1(env):
    import load
    from rq2lib import ladder
    schedule = sim_helpers.bursty_schedule(400)
    a, beta = kernel_value("no_swarm", "pooled")
    got = ladder.grow(schedule, ladder.settings("no_swarm", "pooled", "M1p"), labels_of("M1p"))
    assert digest(got) == digest(load.simulate(schedule, "M1p", a=a, beta=beta, seed=labels_of("M1p")))
    assert got.meta["beta"] == pytest.approx(beta)
    assert digest(got) != digest(ladder.grow(schedule, ladder.settings("no_swarm", "pooled", "M1"), labels_of("M1p")))


def test_every_rung_grows_on_every_group(env):
    """All seven rungs grow on a schedule for the five groups: node counts equal the schedule's, aging only on the aged rungs (arrays and meta only)."""
    from rq2lib import ladder
    schedule = sim_helpers.bursty_schedule(300)
    for group in GROUPS:
        for rung in RUNGS:
            net = ladder.grow(schedule, ladder.settings("no_swarm", group, rung), labels_of(rung))
            assert net.n_nodes == 300 and (net.meta["aging"] is not None) == (rung in AGED)


# ---------------------------------------------------------------- constants, seeds and streams
def test_constants():
    from rq2lib import ladder
    assert tuple(ladder.RUNGS) == RUNGS and tuple(ladder.AGED_RUNGS) == AGED and ladder.GROUPS == GROUPS
    assert set(ladder.RUNG_LABELS) == set(RUNGS) | {"M1p_upper"} and all(isinstance(t, str) and t for t in ladder.RUNG_LABELS.values())
    assert len(ladder.PARAM_FILES) == 7 and len(set(ladder.PARAM_FILES)) == 7   # the file of M1, M2 and the optional rung is the seventh


def test_seed_ranges_are_disjoint():
    """All Phase 8 ranges are as the plan fixes them, share no seed with each other or with any earlier range; six of them have 100 seeds."""
    from rq2lib import ladder
    ranges = {}
    for name, (first, last) in PHASE8_RANGES.items():
        got = tuple(getattr(ladder, name))
        assert got == tuple(range(first, last + 1)), name
        ranges[name] = set(got)
    for name in ("POOLED_SEEDS", "FAMILY_SEEDS", "FORECAST_SEEDS", "HOLDOUT_SEEDS", "LIMIT_SEEDS", "ALPHA_SEEDS"):
        assert len(ranges[name]) == 100, name
    names = list(ranges)
    for i, one in enumerate(names):
        assert not ranges[one] & EARLIER_SEEDS, one
        for other in names[i + 1:]:
            assert not ranges[one] & ranges[other], (one, other)


def test_seed_ranges_agree_with_the_modules_they_must_not_meet():
    """The earlier ranges, read from their modules, are inside the set written out above (the list here is not stale)."""
    from rq2lib import aging_sim, control_nets, ladder
    modules = (set(aging_sim.RESERVED_SEEDS) | set(aging_sim.RULE_SEEDS) | set(aging_sim.NULL_SEEDS) | set(aging_sim.BETA_SEEDS)
               | set(control_nets.CONTROL_SEEDS))
    assert modules <= EARLIER_SEEDS
    for name in PHASE8_RANGES:
        assert not set(getattr(ladder, name)) & modules


def test_streams_differ():
    """Changing the block, version, group, rung or seed of the key changes the stream (its first draw)."""
    import load
    from rq2lib import ladder
    base = ("ladder", "no_swarm", "pooled", "M1", 1001)
    first = lambda key: load.rng_for(*ladder.labels(*key)).random()
    draws = {first(base)}
    for i, other in enumerate(("step", "full", "Llama", "M2", 1002)):
        key = list(base)
        key[i] = other
        assert ladder.labels(*key) != ladder.labels(*base)
        draws.add(first(tuple(key)))
    assert len(draws) == 6
    assert ladder.labels(*base) == ladder.labels("ladder", "no_swarm", "pooled", "M1", np.int64(1001))


# ---------------------------------------------------------------- the committed files
def blob(name):
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


@pytest.mark.data
def test_committed_parameters(tmp_path, monkeypatch):
    """settings() works for 3 versions x 5 groups x 7 rungs on the committed files, and M1p pooled has the beta of params."""
    from rq2lib import ladder
    folder = tmp_path / "results" / "rq2"
    folder.mkdir(parents=True)
    names = []
    for name in ladder.PARAM_FILES:
        for version in VERSIONS if "{version}" in name else (None,):
            real = name.format(version=version) if version else name
            (folder / real).write_bytes(blob(real))
            names.append(real)
    assert len(set(names)) == 3 * 3 + 4
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "results"))
    for version in VERSIONS:
        table = pd.read_csv(folder / f"params_{version}.csv", dtype=str, keep_default_na=False)
        row = table[(table["group"] == "pooled") & (table["series"] == "all") & (table["fit"] == "headline") & (table["window"] == "family")]
        assert len(row) == 1
        for group in GROUPS:
            for rung in RUNGS:
                spec = ladder.settings(version, group, rung)
                assert spec["rung"] == rung and (spec["aging"] is not None) == (rung in AGED) and (spec["eta"] is not None) == (rung in ("M2", "M3", "gamma"))
        assert ladder.settings(version, "pooled", "M1p")["beta"] == pytest.approx(float(row["beta"].iloc[0]), rel=1e-7)
        assert ladder.settings(version, "pooled", "M1p")["a"] == pytest.approx(float(row["a"].iloc[0]), rel=1e-7)
        for group in FAMILIES:
            grid = ladder.settings(version, group, "M3")["aging"]
            assert len(grid[1]) == (12 if group in ("Llama", "Qwen") else 5)
