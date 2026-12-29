"""Tests for rq2lib/fitness_real.py: the pre-registration preflight (D-08) and the real-data chain, on the generated fixture (plan 06-05).

The module fixture builds the four-family dataset of tests/fitness_fixture.py, its synthetic params files, a frozen official list, the
outside tables and the stage inputs (a small null, a passing rule table, a stub group table), and points load.DATA and HFG_RESULTS at
them for the in-process calls. The preflight tests change copies of those files. The readings are read from the fixture's params
files (headline rows a = 1.0, beta = 1.0 for every family, the pooled primary row carries its own a, the all-k rows a = 1.2,
beta = 0.95). No real data are read and no fitness estimate of the real network is computed here (D-08).

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_real.py
"""
import ast
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fitness_fixture

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "rq2_growth" / "rq2lib" / "fitness_real.py"
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """The fixture dataset, the outside tables and the stage inputs, with load.DATA and HFG_RESULTS pointing at them."""
    base = tmp_path_factory.mktemp("fitness_real")
    data, results, external, expected = fitness_fixture.build(base)
    fitness_fixture.write_outside(external, data)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    import load
    mp = pytest.MonkeyPatch()
    mp.setattr(load, "DATA", data)
    mp.setenv("HFG_RESULTS", str(results))
    yield SimpleNamespace(base=base, data=data, results=results, external=external, expected=expected, **inputs)
    mp.undo()


def get_module():
    from rq2lib import fitness_real
    return fitness_real


# ---------------------------------------------------------------- the preflight
def test_preflight_refuses_missing_rule(env, tmp_path):
    """No fitness_rule.csv: PreflightError naming the rule table."""
    fitness_real = get_module()
    with pytest.raises(fitness_real.PreflightError, match="fitness_rule"):
        fitness_real.preflight(rule_path=tmp_path / "fitness_rule.csv", groups_path=env.groups, null_path=env.null)
    assert issubclass(fitness_real.PreflightError, ValueError)


def test_preflight_refuses_bad_rule(env, tmp_path):
    """A rule table with a separation check that failed is refused with the message of check_rule."""
    fitness_real = get_module()
    frame = pd.read_csv(env.rule, dtype=str, keep_default_na=False)
    frame.loc[frame.index[0], "separated"] = "False"
    bad = tmp_path / "fitness_rule.csv"
    frame.to_csv(bad, index=False, lineterminator="\n")
    with pytest.raises(fitness_real.PreflightError, match="separation"):
        fitness_real.preflight(rule_path=bad, groups_path=env.groups, null_path=env.null)


def test_preflight_refuses_groups(env, tmp_path):
    """A missing group table and a group table whose md5 differs from its sidecar are both refused."""
    fitness_real = get_module()
    with pytest.raises(fitness_real.PreflightError, match="groups"):
        fitness_real.preflight(rule_path=env.rule, groups_path=tmp_path / "groups.parquet", null_path=env.null)
    copy = tmp_path / "groups.parquet"
    shutil.copy(env.groups, copy)
    shutil.copy(env.groups.with_name("groups.provenance.json"), copy.with_name("groups.provenance.json"))
    fitness_real.preflight(rule_path=env.rule, groups_path=copy, null_path=env.null)  # the untouched copy passes
    copy.write_bytes(copy.read_bytes() + b"\x00")
    with pytest.raises(fitness_real.PreflightError, match="md5"):
        fitness_real.preflight(rule_path=env.rule, groups_path=copy, null_path=env.null)
    copy.with_name("groups.provenance.json").unlink()
    with pytest.raises(fitness_real.PreflightError, match="groups"):
        fitness_real.preflight(rule_path=env.rule, groups_path=copy, null_path=env.null)


def test_preflight_refuses_null_mismatch(env, tmp_path):
    """fitness_null.csv edited after the rule was written: PreflightError naming null_md5."""
    fitness_real = get_module()
    edited = tmp_path / "fitness_null.csv"
    edited.write_bytes(Path(env.null).read_bytes() + b"edited\n")
    with pytest.raises(fitness_real.PreflightError, match="null_md5"):
        fitness_real.preflight(rule_path=env.rule, groups_path=env.groups, null_path=edited)
    with pytest.raises(fitness_real.PreflightError, match="fitness_null"):
        fitness_real.preflight(rule_path=env.rule, groups_path=env.groups, null_path=tmp_path / "absent.csv")


def test_preflight_passes(env):
    """The fixture stage inputs pass, and the md5s of the rule table, the group table and the null come back."""
    fitness_real = get_module()
    from rq2lib import official
    done = fitness_real.preflight(rule_path=env.rule, groups_path=env.groups, null_path=env.null)
    assert set(done) == {"rule", "rule_md5", "groups_md5", "null_md5"}
    assert done["null_md5"] == env.null_md5 == official.file_md5(env.null)
    assert done["rule_md5"] == official.file_md5(env.rule)
    assert done["groups_md5"] == official.file_md5(env.groups)
    assert len(done["rule"]) == 12 and set(done["rule"]["version"]) == set(fitness_fixture.VERSIONS)
    default = fitness_real.preflight(groups_path=env.groups)  # default rule and null paths come from the results folder (HFG_RESULTS)
    assert default["rule_md5"] == done["rule_md5"]


# ---------------------------------------------------------------- the chain
@pytest.fixture(scope="module")
def chain(env):
    """The window and the real inputs of the no_swarm fixture net, read once."""
    fitness_real = get_module()
    start, end = fitness_real.window()
    inp = fitness_real.real_inputs("no_swarm", start, end)
    return SimpleNamespace(module=fitness_real, start=start, end=end, inp=inp)


def test_real_inputs_keys(chain, env):
    """real_inputs carries the net, its context, the months, the cohort families and the node creation seconds."""
    inp = chain.inp
    for key in ("version", "net", "ctx", "months", "bounds", "cohort_family", "n_multi", "params", "params_md5", "entry_month_index",
                "created_sec"):
        assert key in inp, key
    n = inp["net"].n_nodes
    assert inp["version"] == "no_swarm" and chain.start < chain.end
    assert len(inp["cohort_family"]) == len(inp["entry_month_index"]) == len(inp["created_sec"]) == n
    assert len(inp["months"]) + 1 == len(inp["bounds"])
    assert len(inp["params_md5"]) == 32 and set(inp["params"]["version"]) == {"no_swarm"}
    assert inp["n_multi"] >= 1  # the fixture holds a merge child in two families


def test_standard_readings_fixture(chain, env):
    """Readings exist for pooled and the four families; each family reading uses its own headline row, the pooled one the primary
    row; within each cohort sum n equals sum mu."""
    readings = chain.module.standard_readings(chain.inp)
    assert list(readings) == ["pooled"] + list(FAMILIES)
    primary_a = env.expected["primary_a"]["no_swarm"]
    assert readings["pooled"]["a"] == pytest.approx(primary_a) and readings["pooled"]["beta"] == pytest.approx(1.0)
    codes = chain.inp["cohort_family"]
    for index, family in enumerate(FAMILIES):
        got = readings[family]
        assert got["a"] == pytest.approx(1.0) and got["beta"] == pytest.approx(1.0), family  # the family's headline row, not the primary a
        est = got["estimate"]
        assert est["in_pool"].any() and not est["in_pool"][codes != index].any(), family
        for j in range(len(est["cohorts"])):
            members = est["cohort"] == j
            assert est["n"][members].sum() == pytest.approx(est["mu"][members].sum(), rel=1e-9, abs=1e-9), (family, j)
        assert got["selected"].dtype == bool and (est["n"][got["selected"]] >= 10).all()
        assert got["eta_shrunk"].shape == (chain.inp["net"].n_nodes,) and np.isfinite(got["phi"])
        assert set(got["coverage"]) >= {"n_pool", "n_selected", "node_share", "n_hits", "hit_share"}
    for name, got in readings.items():
        for j in range(len(got["estimate"]["cohorts"])):
            members = got["estimate"]["cohort"] == j
            assert got["estimate"]["n"][members].sum() == pytest.approx(got["estimate"]["mu"][members].sum(), rel=1e-9, abs=1e-9), name


def test_reading_fit_and_masks(chain):
    """fit='all_k' reads the family's all_k row; a month mask and a node mask restrict the pool; the k_trunc share is a share."""
    module = chain.module
    headline = module.reading(chain.inp, "Qwen")
    all_k = module.reading(chain.inp, "Qwen", fit="all_k")
    assert (headline["a"], headline["beta"]) == (pytest.approx(1.0), pytest.approx(1.0))
    assert (all_k["a"], all_k["beta"]) == (pytest.approx(1.2), pytest.approx(0.95))
    first_half = np.arange(len(chain.inp["months"])) < len(chain.inp["months"]) // 2
    early = module.reading(chain.inp, "Qwen", month_mask=first_half)
    assert early["estimate"]["n"].sum() < headline["estimate"]["n"].sum()
    share = headline["share_above"]
    assert np.isnan(share[~headline["estimate"]["in_pool"]]).all()
    finite = share[np.isfinite(share)]
    assert len(finite) and ((finite >= 0) & (finite <= 1)).all()
    with pytest.raises(ValueError):
        module.reading(chain.inp, "NoSuchGroup")


def test_reading_never_official():
    """An AST walk of rq2lib/fitness_real.py finds no import of the official module and none of its flag functions."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name.split(".")[-1] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported += [node.module.split(".")[-1]] if node.module else []
            imported += [alias.name for alias in node.names]
    assert "official" not in imported, imported
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"official_flags", "series_mask", "read_official", "is_official", "official"}, names & {"official_flags"}
