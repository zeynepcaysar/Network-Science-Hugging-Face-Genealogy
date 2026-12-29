"""Tests for the D-02 / D-04 sensitivity stage rq2_growth/fitness_sensitivity.py on the generated four-family dataset (FIT-01 to FIT-04,
OUT-03; D-02, D-04, D-05, D-08, D-15; plan 06-12).

The module fixture builds the dataset of tests/fitness_fixture.py (four families, synthetic params files with headline and all_k rows,
a frozen official list), the outside and size tables and the stage inputs of the D-08 order (a small null, a passing rule table tied
to it, a stub group table). The stage runs in subprocesses from a folder that is neither the repo root nor rq2_growth/, always with
HFG_DATA and HFG_RESULTS at the fixture and with every input path given explicitly, so no run can fall back to a real file. The tests
read the written files. The numbers are fixture numbers, a wiring check; the fixture's families are small, so only the pooled
reading and Mistral have hits after the cutoff (plan 06-08): a hold-out column is asserted finite only where such hits exist and is
an empty cell elsewhere. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_sensitivity.py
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
STAGE = ROOT / "rq2_growth" / "fitness_sensitivity.py"
HEADLINE_STAGE = ROOT / "rq2_growth" / "fitness.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSION = "no_swarm"
REPS = 20
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
BASE_FAMILY = dict(zip(BASE_LABELS, FAMILIES))
RUNS = ("primary", "span12", "all_k")
SPAN = 12
ALL_K = {"a": 1.2, "beta": 0.95}  # the fixture params file's all_k rows (tests/fitness_fixture.py)
READINGS = ("pooled",) + FAMILIES + tuple("base:" + b for b in BASE_LABELS)
TABLE_COLUMNS = [
    "version", "reading", "role", "run", "fit", "span_months", "kernel_group", "a", "beta", "n_pool", "n_selected", "node_share", "hit_share",
    "sd_log_eta", "phi", "phi_converged", "share_above_ktrunc", "rho_selected", "n_both_selected", "rho_shrunk", "n_both_pool", "n_post_hits",
    "gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_shuffle_p95", "n_shuffles", "params_md5", "groups_md5", "reps", "provisional"]
OUTSIDE_COLUMNS = ["version", "base", "set", "measure", "role", "n", "n_dropped", "rho", "rho_lo", "rho_hi", "rho_unadjusted", "reps",
                   "provisional"]
SETS = ("headline", "shrunk_all_parents")
MEASURES = ("downloads_per_day", "downloads_30d", "likes", "log_params", "official")
OUTPUTS = ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv", "numbers_fitness_sensitivity.csv", "fitness_sensitivity.md",
           "fitness_sensitivity.png")
HOLDOUT = ("n_post_hits", "gain", "gain_lo", "gain_hi", "gain_shuffle", "gain_shuffle_p95", "n_shuffles")


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(folder, name):
    return pd.read_csv(folder / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def floats(series):
    return pd.to_numeric(series.replace("", np.nan)).astype(float)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build everything and run the stage in the fixture's own folders (never the real ones)."""
    base = tmp_path_factory.mktemp("fitness_sensitivity")
    before = listing(REPO_RESULTS)
    data, results, external, expected = fitness_fixture.build(base)
    fitness_fixture.write_outside(external, data)
    inputs = fitness_fixture.stage_inputs(base, data, results, external)
    folders = {}
    for name in ("res1", "res2", "res3", "res4"):
        folders[name] = base / name
        shutil.copytree(results, folders[name])
    (folders["res2"] / "rq2" / "fitness_rule.csv").unlink()

    def run(folder, *extra, workers=1):
        res = folders[folder]
        paths = ("--rule", res / "rq2" / "fitness_rule.csv", "--groups", external / "groups.parquet", "--null", res / "rq2" / "fitness_null.csv",
                 "--outside", external / "outside_measures.parquet", "--size", external / "model_size.parquet", "--official",
                 external / "official_list.csv")
        return fitness_fixture.run(STAGE, "--versions", VERSION, "--reps", REPS, *paths, "--max-workers", workers, *extra,
                                   data=data, results=res, cwd=base / "elsewhere")

    headline = fitness_fixture.run(
        HEADLINE_STAGE, "--versions", VERSION, "--reps", REPS, "--rule", folders["res4"] / "rq2" / "fitness_rule.csv", "--groups",
        external / "groups.parquet", "--null", folders["res4"] / "rq2" / "fitness_null.csv", "--provisional", data=data, results=folders["res4"],
        cwd=base / "elsewhere")
    out = {"first": run("res1", "--provisional"), "norule": run("res2", "--provisional"), "second": run("res3", "--provisional", workers=2),
           "headline": headline}
    return SimpleNamespace(base=base, data=data, results=results, external=external, expected=expected, inputs=inputs, before=before,
                           after=listing(REPO_RESULTS), run=run, folders=folders, **folders, **out)


# ---------------------------------------------------------------- refusal
def test_sensitivity_refused_without_rule(runs):
    """Without fitness_rule.csv the stage exits 4, names the rule table, and writes none of its files."""
    assert runs.norule.returncode == 4, runs.norule.stderr
    assert "fitness_rule" in runs.norule.stderr
    written = {p.name for p in (runs.res2 / "rq2").iterdir()}
    for name in ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv", "numbers_fitness_sensitivity.csv", "fitness_sensitivity.md",
                 "fitness_sensitivity.png"):
        assert name not in written, name


# ---------------------------------------------------------------- the tracer: the D-02 12-month run
def test_span12_tracer(runs):
    """The family readings have primary and span12 rows; a span12 row has a pool no larger than its primary row's, a finite rank
    correlation in [-1, 1] wherever at least three nodes are selected in both runs, and n_both_selected at most the smaller n_selected."""
    assert runs.first.returncode == 0, runs.first.stderr
    table = read(runs.res1, "fitness_sensitivity")
    primary = table[(table["run"] == "primary") & table["reading"].isin(FAMILIES)].set_index("reading")
    span = table[(table["run"] == "span12") & table["reading"].isin(FAMILIES)].set_index("reading")
    assert list(primary.index) == list(FAMILIES) and list(span.index) == list(FAMILIES)
    assert (span["span_months"] == str(SPAN)).all() and (primary["span_months"] == "").all()
    assert (span["n_pool"].astype(int) <= primary["n_pool"].astype(int)).all()
    assert (span["n_pool"].astype(int) < primary["n_pool"].astype(int)).any()  # the 12-month rule drops the young cohorts somewhere
    both = span["n_both_selected"].astype(int)
    assert (both <= np.minimum(span["n_selected"].astype(int), primary["n_selected"].astype(int))).all()
    rho = floats(span["rho_selected"])
    enough = both >= 3
    assert enough.any()
    assert np.isfinite(rho[enough]).all() and ((rho[enough] >= -1) & (rho[enough] <= 1)).all()
    assert rho[~enough].isna().all()


def test_span12_pool_rule(runs, monkeypatch):
    """The pool of a span12 reading holds only nodes that entered at least 12 months before the window end (D-02)."""
    import load
    monkeypatch.setattr(load, "DATA", runs.data)
    monkeypatch.setenv("HFG_RESULTS", str(runs.results))
    from rq2lib import fitness_real

    start, end = fitness_real.window()
    inp = fitness_real.real_inputs(VERSION, start, end)
    n_months = len(inp["months"])
    whole = fitness_real.standard_readings(inp)
    span = fitness_real.standard_readings(inp, span_months=SPAN)
    for name in ("pooled",) + FAMILIES:
        pool = span[name]["estimate"]["in_pool"]
        assert (inp["entry_month_index"][pool] <= n_months - SPAN).all(), name
        assert pool.sum() <= whole[name]["estimate"]["in_pool"].sum(), name
    assert span["pooled"]["estimate"]["in_pool"].sum() < whole["pooled"]["estimate"]["in_pool"].sum()


# ---------------------------------------------------------------- the table
def table_of(runs):
    assert runs.first.returncode == 0, runs.first.stderr
    return read(runs.res1, "fitness_sensitivity")


def test_sensitivity_table_layout(runs):
    """Nine readings x three runs for no_swarm in the stated order and columns, md5 stamps on every row, nothing else written to the repo."""
    table = table_of(runs)
    assert list(table.columns) == TABLE_COLUMNS
    assert list(table["reading"]) == [r for r in READINGS for _ in RUNS] and list(table["run"]) == list(RUNS) * len(READINGS)
    assert set(table["version"]) == {VERSION} and set(table["provisional"]) == {"True"} and set(table["reps"]) == {str(REPS)}
    assert list(table["role"]) == [("pooled" if r == "pooled" else "base" if r.startswith("base:") else "family") for r in READINGS for _ in RUNS]
    for column in ("params_md5", "groups_md5"):
        assert len(set(table[column])) == 1 and len(table[column].iloc[0]) == 32, column
    assert (table[table["run"] == "span12"]["span_months"] == str(SPAN)).all()
    assert (table[table["run"] != "span12"]["span_months"] == "").all()
    assert set(table["fit"]) == {"headline", "all_k"} and (table[table["run"] == "all_k"]["fit"] == "all_k").all()
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).is_file(), name
    numbers = read(runs.res1, "numbers_fitness_sensitivity")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"] and set(numbers["stage"]) == {"fitness_sensitivity"}
    assert {"n_selected", "sd_log_eta", "phi", "rho_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle", "rho"} <= set(numbers["name"])
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_primary_matches_fitness_stage(runs):
    """The primary pooled and family rows equal fitness_no_swarm.csv of fitness.py on the same inputs (relative 1e-12) in n_selected,
    hit_share, sd_log_eta, phi and share_above_ktrunc, so the two tables never disagree."""
    assert runs.headline.returncode == 0, runs.headline.stderr
    head = read(runs.res4, f"fitness_{VERSION}").set_index("reading")
    table = table_of(runs)
    primary = table[(table["run"] == "primary") & table["reading"].isin(("pooled",) + FAMILIES)].set_index("reading")
    assert list(primary.index) == list(head.index)
    assert (primary["n_selected"] == head["n_selected"]).all() and (primary["n_pool"] == head["n_pool"]).all()
    for column in ("hit_share", "sd_log_eta", "phi", "share_above_ktrunc", "a", "beta"):
        got, want = floats(primary[column]), floats(head[column])
        assert (got.isna() == want.isna()).all(), column
        np.testing.assert_allclose(got.dropna().to_numpy(), want.dropna().to_numpy(), rtol=1e-12, atol=0, err_msg=column)
    assert (primary["params_md5"] == head["params_md5"]).all() and (primary["groups_md5"] == head["groups_md5"]).all()
    for column in ("rho_selected", "n_both_selected", "rho_shrunk", "n_both_pool") + HOLDOUT:
        assert (primary[column] == "").all(), column  # no comparison with itself, and the hold-out of these readings is in fitness.py


def test_all_k_rows(runs):
    """All-k rows carry fit all_k and the a and beta of the fixture params file's all_k rows, in every reading of every kind, with a
    finite rank correlation wherever three nodes are selected in both runs and the pooled and family readings are covered."""
    table = table_of(runs)
    part = table[table["run"] == "all_k"]
    assert len(part) == len(READINGS) and (part["fit"] == "all_k").all() and (part["span_months"] == "").all()
    np.testing.assert_allclose(floats(part["a"]), ALL_K["a"], rtol=1e-12)
    np.testing.assert_allclose(floats(part["beta"]), ALL_K["beta"], rtol=1e-12)
    rho, both = floats(part["rho_selected"]), part["n_both_selected"].astype(int)
    assert np.isfinite(rho[both >= 3]).all() and ((rho[both >= 3] >= -1) & (rho[both >= 3] <= 1)).all()
    assert (both >= 3).any() and np.isfinite(rho[part["reading"] == "pooled"]).all()
    shrunk = floats(part["rho_shrunk"])
    assert np.isfinite(shrunk[part["n_both_pool"].astype(int) >= 3]).all()
    prim = table[table["run"] == "primary"]
    assert (floats(prim["a"][prim["reading"] == "pooled"]) != ALL_K["a"]).all()  # the primary rows read the headline row


# ---------------------------------------------------------------- the matched bases
def test_base_rows(runs, monkeypatch):
    """The four base readings appear in every run with role base and the kernel of their family; n_pool is the family pool inside the base
    unit; coverage cannot exceed the family's; the primary base rows carry gain_lo <= gain <= gain_hi and a finite shuffle where the base
    has held-out hits, and every other hold-out cell is empty (never a made-up number)."""
    table = table_of(runs)
    import load
    monkeypatch.setattr(load, "DATA", runs.data)
    monkeypatch.setenv("HFG_RESULTS", str(runs.results))
    from rq2lib import fitness_real, groups

    start, end = fitness_real.window()
    inp = fitness_real.real_inputs(VERSION, start, end)
    masks = groups.base_masks(inp["net"])
    family_readings = fitness_real.standard_readings(inp)
    for label in BASE_LABELS:
        family = BASE_FAMILY[label]
        rows = table[table["reading"] == "base:" + label]
        assert list(rows["run"]) == list(RUNS) and (rows["role"] == "base").all() and (rows["kernel_group"] == family).all()
        primary = rows[rows["run"] == "primary"].iloc[0]
        pool = family_readings[family]["estimate"]["in_pool"] & masks[label]
        assert int(primary["n_pool"]) == int(pool.sum()) > 0, label
        fam = table[(table["reading"] == family) & (table["run"] == "primary")].iloc[0]
        assert int(primary["n_selected"]) <= int(fam["n_selected"]) and int(primary["n_pool"]) <= int(fam["n_pool"])
        assert primary["a"] == fam["a"] and primary["beta"] == fam["beta"]
        assert (rows[rows["run"] != "primary"][list(HOLDOUT)] == "").all().all()
        if int(primary["n_post_hits"]) > 0:
            gain, lo, hi = (float(primary[c]) for c in ("gain", "gain_lo", "gain_hi"))
            assert lo <= gain <= hi
            assert np.isfinite(float(primary["gain_shuffle"])) and np.isfinite(float(primary["gain_shuffle_p95"]))
            assert primary["n_shuffles"] == "200"
        else:
            assert (primary[list(HOLDOUT[1:])] == "").all() or primary["n_shuffles"] == "0"
    assert (table[(table["role"] == "base") & (table["run"] == "primary")]["n_post_hits"].astype(int) > 0).any()  # the fixture has a base with held-out hits


def test_base_outside_rows(runs):
    """Four bases x two sets x five measures for no_swarm, rho_lo <= rho <= rho_hi where finite, one entry-month control (one family level)."""
    assert runs.first.returncode == 0, runs.first.stderr
    out = read(runs.res1, "fitness_sensitivity_outside")
    assert list(out.columns) == OUTSIDE_COLUMNS
    assert list(zip(out["base"], out["set"], out["measure"])) == [(b, s, m) for b in BASE_LABELS for s in SETS for m in MEASURES]
    assert set(out["version"]) == {VERSION} and set(out["reps"]) == {str(REPS)} and set(out["provisional"]) == {"True"}
    rho, lo, hi = (floats(out[c]) for c in ("rho", "rho_lo", "rho_hi"))
    use = np.isfinite(rho) & np.isfinite(lo) & np.isfinite(hi)
    assert use.any() and ((lo[use] <= rho[use]) & (rho[use] <= hi[use])).all()
    assert ((rho[np.isfinite(rho)] >= -1) & (rho[np.isfinite(rho)] <= 1)).all()
    assert set(out[out["measure"] == "official"]["role"]) == {"control"}
    assert (out["n"].astype(int) + out["n_dropped"].astype(int) > 0).any()


# ---------------------------------------------------------------- FIT-01, the note and the bytes
def test_sensitivity_never_official():
    """FIT-01: no argument of a reading, standard_readings or real_inputs call names an official variable; the flag is computed only after
    the readings exist (the first official_flags call comes after the last standard_readings call)."""
    tree = ast.parse(STAGE.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

    def callee(node):
        return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")

    reading_calls = [c for c in calls if callee(c) in ("reading", "standard_readings", "real_inputs")]
    assert reading_calls
    for call in reading_calls:
        names = {n.id for a in (*call.args, *[k.value for k in call.keywords]) for n in ast.walk(a) if isinstance(n, ast.Name)}
        names |= {n.attr for a in (*call.args, *[k.value for k in call.keywords]) for n in ast.walk(a) if isinstance(n, ast.Attribute)}
        names |= {k.arg for k in call.keywords}
        assert not any("official" in str(name).lower() for name in names), (callee(call), names)
    # the official flag is computed in a helper that run_task calls only after its last standard_readings call
    helper = [f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
              and any(isinstance(c, ast.Call) and callee(c) == "official_flags" for c in ast.walk(f))]
    assert helper and "run_task" not in helper
    task = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "run_task")
    inside = [c for c in ast.walk(task) if isinstance(c, ast.Call)]
    last_reading = max(c.lineno for c in inside if callee(c) == "standard_readings")
    assert all(c.lineno > last_reading for c in inside if callee(c) in helper)


def test_sensitivity_note(runs):
    """The note names D-02 and D-04, the four bases, that the M1 null has no base reading, that the base hold-out interval is conditional
    on the pre-cutoff eta, carries no preliminary label (nor does the figure caption), and makes no causal claim."""
    assert runs.first.returncode == 0, runs.first.stderr
    text = (runs.res1 / "rq2" / "fitness_sensitivity.md").read_text(encoding="utf-8")
    for needle in ("D-02", "D-04", "no base reading", "conditional on", "consistent with") + BASE_LABELS:
        assert needle in text, needle
    import importlib
    stage = importlib.import_module("fitness_sensitivity")
    assert "preliminary" not in text.lower() and "preliminary" not in stage.CAPTION.lower()
    for word in ("proves", "causes", "ground truth"):
        assert word not in text.lower(), word
    assert "fitness_sensitivity.png" in text and "\r" not in text and text.endswith("\n")


def test_sensitivity_bytes(runs):
    """The tables, the numbers, the note and the figure are byte-identical between --max-workers 1 and 2."""
    assert runs.first.returncode == 0 and runs.second.returncode == 0, runs.second.stderr
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res3 / "rq2" / name).read_bytes(), name
