"""Tests of the Phase 8 fitness parameter contract rq2lib/fitness_params.py (FIT-02, DELIV-04; Pitfall 13, T-06-09), plan 06-06.

results/rq2/fitness_params_{version}.csv is the file Phase 8 reads: one row per group of GROUPS with the kernel point (a, beta), the
overdispersion phi beyond the kernel and the two moment-matched eta parameters gamma_shape = 1 / phi and lognormal_sigma =
sqrt(log(1 + phi)). The tests write small files into a temporary HFG_RESULTS folder and check the typed reader, its refusals, the
eta spec and that load.simulate accepts that spec. Nothing is read from the real data.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_params.py
"""
import math

import numpy as np
import pandas as pd
import pytest

GROUPS = ("Llama", "Mistral", "Qwen", "Gemma", "pooled")


def make_row(group="pooled", version="full", phi=0.25, **over):
    """One fitness parameter row dict without the two computed moment columns."""
    row = {"version": version, "group": group, "a": 1.123456789012, "beta": 1.0, "kernel_fit": "primary", "phi": phi,
           "phi_converged": True, "n_pool": 100000, "n_hits": 40000, "n_selected": 1500, "hit_coverage": 0.61234567891,
           "sd_log_eta_selected": 0.44123456789, "phi_null_p97_5": 0.00012345678, "phi_null_max": 0.00023456789,
           "cutoff": "2026-05-01T00:00:00Z", "kernel_params_md5": "a" * 32, "groups_md5": "b" * 32,
           "rule_version": "fitness-rule-1", "provisional": False}
    row.update(over)
    return row


def full_frame(version="full"):
    from rq2lib import fitness_params
    rows = [make_row(group, version, phi=0.1 * (i + 1)) for i, group in enumerate(reversed(GROUPS))]
    return fitness_params.fitness_params_frame(rows)


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder: write_fitness_params and read_fitness_params resolve results/rq2 inside it."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    return tmp_path / "rq2"


def rewrite(path, edit):
    """Read the written CSV as text, let edit(frame) change it and write it back (to make a damaged file)."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = edit(frame)
    frame.to_csv(path, index=False, lineterminator="\n")


# ---------------------------------------------------------------- frame and file
def test_frame_fills_moments():
    from rq2lib import fitness_params
    frame = fitness_params.fitness_params_frame([make_row("pooled", phi=0.25), make_row("Llama", phi=0.25)])
    assert list(frame["group"]) == ["Llama", "pooled"]  # GROUPS order, not input order
    assert list(frame.columns) == list(fitness_params.FITNESS_PARAM_COLUMNS)
    assert frame["gamma_shape"].tolist() == [4.0, 4.0]
    assert frame["lognormal_sigma"].iloc[0] == pytest.approx(math.sqrt(math.log(1.25)), rel=1e-7)
    assert fitness_params.GROUPS == GROUPS


def test_frame_refuses_bad_rows():
    from rq2lib import fitness_params
    with pytest.raises(ValueError, match="gamma_shape"):
        fitness_params.fitness_params_frame([make_row(gamma_shape=4.0)])  # computed from phi, never supplied
    with pytest.raises(ValueError, match="whole"):
        fitness_params.fitness_params_frame([make_row("whole")])
    with pytest.raises(ValueError, match="phi"):
        fitness_params.fitness_params_frame([make_row(phi=-0.1)])
    with pytest.raises(ValueError, match="twice"):
        fitness_params.fitness_params_frame([make_row("Qwen"), make_row("Qwen")])


def test_roundtrip_bytes(results):
    from rq2lib import fitness_params, params
    frame = full_frame()
    path = fitness_params.write_fitness_params(frame, "full")
    assert path == results / "fitness_params_full.csv"
    first = path.read_bytes()
    back = fitness_params.read_fitness_params("full")
    assert list(back.columns) == list(fitness_params.FITNESS_PARAM_COLUMNS)
    assert list(back["group"]) == list(GROUPS)
    assert back["phi_converged"].dtype == bool and back["provisional"].dtype == bool
    for column in ("n_pool", "n_hits", "n_selected"):
        assert str(back[column].dtype) == "Int64"
    for column in ("a", "beta", "phi", "gamma_shape", "lognormal_sigma", "hit_coverage", "sd_log_eta_selected", "phi_null_p97_5",
                   "phi_null_max"):
        assert back[column].dtype == np.float64
        want = frame[column].to_numpy()
        np.testing.assert_array_equal(back[column].to_numpy(), want)
        assert all(float(format(v, ".8g")) == v for v in want)  # exactly the 8 significant digits that were written
    pd.testing.assert_frame_equal(back, frame)
    fitness_params.write_fitness_params(back, "full")
    assert path.read_bytes() == first
    assert params.FLOAT_FORMAT == "%.8g"


def test_write_checks_version(results):
    from rq2lib import fitness_params
    with pytest.raises(ValueError, match="version"):
        fitness_params.write_fitness_params(full_frame("full"), "no_swarm")
    with pytest.raises(ValueError, match="version"):
        fitness_params.write_fitness_params(full_frame("full"), "everything")


def test_reader_refusals(results):
    from rq2lib import fitness_params
    path = fitness_params.write_fitness_params(full_frame(), "full")
    good = path.read_bytes()

    def damaged(edit, match):
        path.write_bytes(good)
        rewrite(path, edit)
        with pytest.raises(ValueError, match=match):
            fitness_params.read_fitness_params("full")

    damaged(lambda f: f.assign(extra="x"), "extra")
    damaged(lambda f: f.drop(columns=["phi_null_max"]), "phi_null_max")
    damaged(lambda f: f.assign(group=["Llama", "Mistral", "Qwen", "Gemma", "whole"]), "whole")
    damaged(lambda f: f.assign(group=["Llama", "Llama", "Qwen", "Gemma", "pooled"]), "Llama")
    damaged(lambda f: f.assign(gamma_shape="3"), "gamma_shape")
    damaged(lambda f: f.assign(lognormal_sigma="0.5"), "lognormal_sigma")
    damaged(lambda f: f.assign(version="no_swarm"), "version")
    path.write_bytes(good)
    assert len(fitness_params.read_fitness_params("full")) == 5


# ---------------------------------------------------------------- eta spec
def test_eta_spec_lognormal_and_gamma(results):
    from rq2lib import fitness_params
    fitness_params.write_fitness_params(fitness_params.fitness_params_frame([make_row("pooled", phi=0.25)]), "full")
    row = fitness_params.read_fitness_params("full").iloc[0]
    assert fitness_params.eta_spec(row) == ("lognormal", row["lognormal_sigma"])
    kind, values = fitness_params.eta_spec(row, "gamma")
    assert kind == "empirical" and isinstance(values, tuple) and len(values) == fitness_params.N_QUANTILES == 1000
    assert all(b > a for a, b in zip(values, values[1:])) and values[0] > 0
    assert abs(float(np.mean(values)) - 1.0) < 0.01
    assert float(np.var(values)) == pytest.approx(0.25, rel=0.15)  # the gamma spread of the planted phi
    with pytest.raises(ValueError, match="kind"):
        fitness_params.eta_spec(row, "beta")


def test_eta_spec_refuses_no_overdispersion():
    from rq2lib import fitness_params
    for phi in (0.0, float("nan")):
        row = fitness_params.fitness_params_frame([make_row(phi=phi)]).iloc[0]
        with pytest.raises(ValueError, match="phi"):
            fitness_params.eta_spec(row)


def test_spec_runs_in_simulator(results):
    import load
    from rq2lib import fitness_params
    fitness_params.write_fitness_params(fitness_params.fitness_params_frame([make_row("pooled", phi=0.25)]), "full")
    row = fitness_params.read_fitness_params("full").iloc[0]
    for kind in ("lognormal", "gamma"):
        net = load.simulate(load.synthetic_arrivals(300, n_roots=3), "M2", a=1.0, eta=fitness_params.eta_spec(row, kind),
                            seed=("test_fitness_params", 1))
        eta = np.asarray(net.nodes["eta"], dtype=float)
        assert len(eta) == 300 and np.isfinite(eta).all() and (eta > 0).all()


def test_no_per_node_column():
    from rq2lib import fitness_params
    names = fitness_params.FITNESS_PARAM_COLUMNS
    assert not {"id", "node", "eta"} & set(names) and not any(name.startswith("eta") for name in names)
    assert len(names) == len(set(names)) == 21 and set(fitness_params.TYPES) == set(names)
    assert "overdispersion beyond the kernel" in fitness_params.PHI_LABEL
