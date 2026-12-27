"""The point refits of rq2lib/refit.py on the frozen data (marked `data`; MODEL-04, D-11, D-13), plan 08-10.

With nothing left out the refit chain has to give back the committed parameters of Phases 5 to 7, to the 8 digits their files
carry, so that a refit on fewer links is the same estimator and not a new one. The committed files are read as git blobs
(`git show HEAD:<path>`). Before the cutoff and without a family the refits only have to run; their values are printed (run with
-rP to see them) and no forecast is made or scored here. No number is quoted in this module and nothing is written under results/.

Run from the repo root:  .venv/Scripts/python.exe -m pytest tests/test_refit_real.py -m data -q -rsP
"""
import functools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import acceptance, age_group_params, aging_fitness, aging_params, groups, history, history_slots, params, refit

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
RTOL = 1e-5
MIN_POOLED_HITS = 10_000


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    """name -> path of a copy of results/rq2/<name> as committed at HEAD."""
    folder = tmp_path_factory.mktemp("committed")

    def get(name):
        path = folder / name
        if not path.is_file():
            out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)  # list form, no shell
            assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
            path.write_bytes(out.stdout)
        return path

    return get


@functools.lru_cache(maxsize=None)
def inputs(version):
    return refit.inputs(version)


@functools.lru_cache(maxsize=None)
def whole(version, group):
    return refit.of_group(inputs(version), group)


@functools.lru_cache(maxsize=None)
def left_out(version, family):
    return refit.training_inputs(inputs(version), family), refit.leave_out(inputs(version), family)


def same(got, want, what):
    np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), rtol=RTOL, atol=0.0, err_msg=str(what))


def lines(got):
    """The values of a bundle and what each rung can do with them, as text for the log."""
    out = [f"    kernel a={got['kernel']['a']:.8g} beta={got['kernel']['beta']:.8g} hits={got['kernel']['n_hits']}; "
           f"M2 sigma={got['m2']['sigma']:.8g}",
           f"    beta1  a={got['beta1']['a']:.8g} sigma={got['beta1']['sigma']:.8g} hits={got['beta1']['n_hits']}",
           f"    joint  a={got['joint']['a']:.8g} beta={got['joint']['beta']:.8g} hits={got['joint']['n_hits']}"]
    for fit in ("beta1", "joint"):
        if got[fit]["spec"] is not None:
            out.append(f"    {fit} curve " + " ".join(f"{v:.4g}" for v in got[fit]["spec"][2]))
    bad = [f"{rung}: {reason}" for rung in refit.RUNGS for ok, reason in [refit.usable(got, rung)] if not ok]
    return "\n".join(out + [f"    NOT USABLE {line}" for line in bad])


def at_beta_one(committed, version, group):
    """(a, sigma) of the committed row that M1 and M2 grow with."""
    frame = pd.read_csv(committed("ladder_params.csv"), dtype=str, keep_default_na=False)
    row = frame[(frame["version"] == version) & (frame["group"] == group) & (frame["row"] == "m1_m2")]
    assert len(row) == 1 and float(row["beta"].iloc[0]) == 1
    return [float(row["a"].iloc[0]), float(row["sigma"].iloc[0])]


# ---------------------------------------------------------------- nothing left out
@pytest.mark.parametrize("version", load.VERSIONS)
def test_whole_window_pooled(version, committed):
    got = whole(version, "pooled")
    assert not any(got[part]["note"] for part in ("kernel", "m2", "beta1", "joint"))
    primary = params.primary_row(version, committed(f"params_{version}.csv"))
    same([got["kernel"]["a"], got["kernel"]["beta"]], [primary["a"], primary["beta"]], "kernel")
    same([got["kernel1"]["a"], got["m2"]["sigma"]], at_beta_one(committed, version, "pooled"), "a and sigma at beta 1")   # M2 grows with beta 1 (CR-02)
    curves = aging_params.read_aging_params(version, committed(f"aging_params_{version}.csv"))
    for fit in ("beta1", "joint"):
        rows = aging_params.fit_rows(curves, fit)
        point = aging_params.kernel_point(rows)
        same(got[fit]["a"], point["a"], (fit, "a"))
        assert len(got[fit]["spec"][2]) == 12
        assert got[fit]["spec"][1] == aging_params.aging_spec(rows)[1]
        same(got[fit]["spec"][2], aging_params.aging_spec(rows)[2], (fit, "curve"))
    same(got["joint"]["beta"], aging_params.kernel_point(aging_params.fit_rows(curves, "joint"))["beta"], "joint beta")
    spread = aging_fitness.spread_row(aging_fitness.read_spread(committed("aging_fitness.csv")), version, "beta1")
    same(got["beta1"]["sigma"], spread["lognormal_sigma"], "beta1 sigma")
    print(f"{version} pooled, whole window\n{lines(got)}")


@pytest.mark.parametrize("family", params.FAMILIES)
def test_whole_window_families(family, committed):
    version = "no_swarm"
    got = whole(version, family)
    assert not any(got[part]["note"] for part in ("kernel", "m2", "beta1", "joint"))
    frame = params.read_params(version, committed(f"params_{version}.csv"))
    row = frame[(frame["group"] == family) & (frame["series"] == "all") & (frame["fit"] == "headline") & (frame["window"] == "family")]
    assert len(row) == 1
    same([got["kernel"]["a"], got["kernel"]["beta"]], [row["a"].iloc[0], row["beta"].iloc[0]], "kernel")
    same([got["kernel1"]["a"], got["m2"]["sigma"]], at_beta_one(committed, version, family), "a and sigma at beta 1")   # M2 grows with beta 1 (CR-02)
    curves = age_group_params.read_family_aging(committed("aging_groups.csv"))
    for fit in ("beta1", "joint"):
        point = age_group_params.family_point(curves, version, family, fit)
        same(got[fit]["a"], point["a"], (fit, "a"))
        assert got[fit]["spec"][1] == point["spec"][1]
        same(got[fit]["spec"][2], point["spec"][2], (fit, "curve"))
    same(got["joint"]["beta"], age_group_params.family_point(curves, version, family, "joint")["beta"], "joint beta")
    spreads = age_group_params.read_family_spread(committed("aging_spread_families.csv"))
    row = spreads[(spreads["version"] == version) & (spreads["group"] == family) & (spreads["kernel_fit"] == "beta1")]
    assert len(row) == 1
    same(got["beta1"]["sigma"], row["lognormal_sigma"].iloc[0], "beta1 sigma")
    print(f"{version} {family}, whole window, {refit.grid_of(version, family)}\n{lines(got)}")


# ---------------------------------------------------------------- before the cutoff
@pytest.mark.parametrize("version", load.VERSIONS)
def test_pre_cutoff_runs(version):
    inp = inputs(version)
    for group in ("pooled",) + params.FAMILIES:
        got = refit.pre_cutoff(inp, group)
        print(f"{version} {group}, before {refit.FORECAST_CUTOFF}\n{lines(got)}")
        for part in ("kernel", "beta1", "joint"):
            assert 0 < got[part]["n_hits"] < whole_hits(version, group, part), (group, part)
        if group == "pooled":
            assert min(got[part]["n_hits"] for part in ("kernel", "beta1", "joint")) >= MIN_POOLED_HITS
        for rung in acceptance.JUDGED:   # the fitness of the old models is read on the real network only for a rung that the check on planted networks accepted
            if refit.usable(got, rung)[0] and not acceptance.refusal(rung):
                eta = (history_slots if acceptance.IN_USE[rung] == 2 else history).read(inp, got, rung, group)["eta"]
                assert eta.shape == (inp["net"].n_nodes,) and np.isfinite(eta).all() and (eta > 0).all()


def whole_hits(version, group, part):
    return whole(version, group)[part]["n_hits"]


# ---------------------------------------------------------------- a family left out
@pytest.mark.parametrize("family", params.FAMILIES)
def test_leave_out_runs(family):
    inp = inputs("no_swarm")
    train, got = left_out("no_swarm", family)
    net, sub = inp["net"], train["net"]
    assert not groups.family_mask(sub, family).any()
    assert sub.n_nodes == int((~groups.family_mask(net, family)).sum())
    pool = ~train["multi"]
    assert train["multi"].any() and pool.any() and not (sum(groups.family_mask(sub, f).astype(int) for f in params.FAMILIES)[pool] > 1).any()
    index = net.index_of(sub.ids)
    lost = int((np.bincount(net.child, minlength=net.n_nodes)[index] - np.bincount(sub.child, minlength=sub.n_nodes)).sum())
    assert lost == 0  # a model inherits the families of its parents, so no training model loses a parent by the cut
    cut = train["cut"]
    assert min(cut.values()) > 0 and cut["links"] == net.n_edges - sub.n_edges
    print(f"without {family}: {sub.n_nodes} models, {sub.n_edges} links, {int(train['multi'].sum())} of two training families; cut {cut}\n"
          f"{lines(got)}")


@pytest.mark.parametrize("family", params.FAMILIES)
def test_leave_out_is_blind(family):
    inp = inputs("no_swarm")
    net = inp["net"]
    out = groups.family_mask(net, family)
    keep = ~(out[net.parent] | out[net.child])
    assert (~keep).any()
    fewer = load.Net(net.ids, net.node_sec, net.parent[keep], net.child[keep], net.rel[keep], net.nodes, net.meta)
    got = refit.leave_out(refit.net_inputs(fewer, inp["version"], inp["start"], inp["end"], inp["created_sec"]), family)
    was = left_out("no_swarm", family)[1]
    for part in ("kernel", "m2", "beta1", "joint"):
        assert repr(got[part]) == repr(was[part]), part
