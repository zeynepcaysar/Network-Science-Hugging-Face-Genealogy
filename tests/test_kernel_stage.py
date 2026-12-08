"""Tests for the headline kernel stage rq2_growth/kernel_families.py on the generated four-family dataset (KERN-02, KERN-03, KERN-04,
KERN-05; D-01 to D-10), plans 05-03 (pooled group), 05-04 (every group of the headline grid) and 05-07 (joint base test, bases
figure, generated note, edge-use share on the bins and diagnostics tables).

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds, a swarm hub, quantised
copies, merges, a non-family world), freezes an official list for it and runs the stage three times in subprocesses from a folder
that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder, 10 provisional
replicates: runs 1 and 2 with --max-workers 1, run 3 with --max-workers 2. The tests read the written files: the exact file names,
byte identity of the three runs (the output must not depend on the number of worker processes), the D-04 layout of the parameter
files (45 columns, one primary row per version) and its grid (every group x series x window x fit), the whole-network rows
(k >= 1, no Pi(0), D-03), the base rows on full and no_swarm, the per-class Pi(k)/kappa(k) tables, the diagnostics table, the rule
for rows that cannot be fitted, the rule that partial or short runs need --provisional, and the refusal of data the frozen list does
not belong to. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_stage.py
"""
import json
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

import kernel_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_families.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
EXPECTED_OUTPUTS = tuple(sorted(
    [f"{kind}_{v}.csv" for kind in ("params", "kernel_families_bins", "kernel_families_diag") for v in VERSIONS]
    + ["numbers_kernel_families.csv", "kernel_families_pi_k.png", "kernel_families_tests.csv", "kernel_families_bases.png",
       "kernel_families.md"]))
EXPECTED_COLUMNS = [
    "version", "group", "series", "fit", "window", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "pi0", "pi0_lo", "pi0_hi",
    "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit", "thin_event_share",
    "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "n_boot", "n_boot_failed", "n_boot_unconverged",
    "ci_type", "beta_mean_boot", "beta_sd_boot", "point_outside_iqr", "lr_naive", "p_naive", "deff_beta", "lr_adj", "p_adj",
    "window_start", "window_end", "dates", "official_md5", "supplement_md5", "provisional", "is_primary"]
BINS_COLUMNS = ["version", "group", "series", "window", "edge_use_share", "class", "k_lo", "k_hi", "k_rep", "events", "exposure_days", "n_parents",
                "thin", "in_fit", "pi", "pi_lo", "pi_hi", "kappa", "kappa_lo", "kappa_hi", "kappa_from_k"]
DIAG_COLUMNS = ["version", "group", "series", "window", "edge_use_share", "a_lo_parent", "a_hi_parent", "beta_lo_parent", "beta_hi_parent",
                "a_lo_uploader", "a_hi_uploader", "beta_lo_uploader", "beta_hi_uploader", "beta_mean_two_way",
                "beta_sd_two_way", "beta_skew_two_way"]
# the columns of a base row that do not depend on the bootstrap weights (the stream label carries the version and the nets differ in size)
POINT_COLUMNS = ["a", "beta", "pi0", "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit",
                 "thin_event_share", "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "lr_naive", "p_naive",
                 "window_start", "window_end"]
TESTS_COLUMNS = ["version", "test", "series", "window", "groups", "df", "lr_naive", "p_naive", "delta", "delta_spread", "lr_adj", "p_adj",
                 "wald_boot", "p_wald", "verdict_split", "p_ratio", "note", "n_boot", "n_boot_failed", "n_boot_unconverged", "point_converged",
                 "n_overlap_nodes", "n_hits", "n_edges_pool", "edge_use_share", "verdict"]
JOINT_SETS = (("all", "base_25m"), ("all", "lifetime"), ("community", "base_25m"))  # (series, window) of the joint base tests
TEST_KINDS = ("bases_beta_equal", "bases_a_equal")
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
REPS = 10


def grid():
    """Every (group, series, window, fit) the stage must write per version."""
    rows = []
    for group in FAMILIES + ("pooled", "whole"):
        rows += [(group, s, "family", f) for s in ("all", "community") for f in ("headline", "all_k")]
    for group in BASES:
        rows += [(group, s, w, f) for w in ("base_25m", "lifetime") for s in ("all", "community") for f in ("headline", "all_k")]
    return sorted(rows)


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


def table(runs, name):
    """A stage table as strings (the same read the team would do: no NA conversion)."""
    assert runs.first.returncode == 0, runs.first.stderr
    return pd.read_csv(runs.res1 / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def primary(runs, version):
    params = table(runs, f"params_{version}")
    rows = params[params.is_primary == "True"]
    assert len(rows) == 1, (version, len(rows))
    return rows.iloc[0]


def number(runs, version, group, name, series=""):
    numbers = table(runs, "numbers_kernel_families")
    rows = numbers[(numbers.version == version) & (numbers.family == group) & (numbers.series == series) & (numbers.name == name)]
    assert len(rows) == 1, (version, group, series, name, len(rows))
    return rows.value.iloc[0]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the stage three times. Keeps results only: each test asserts for itself."""
    base = tmp_path_factory.mktemp("kernel_stage")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    args = ("--official", official_csv, "--reps", REPS, "--reps-sens", REPS, "--provisional")
    res1, res2, res3 = base / "res1", base / "res2", base / "res3"
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 1, data=data, results=res2, cwd=elsewhere)
    third = run(STAGE, *args, "--max-workers", 2, data=data, results=res3, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, official_csv=official_csv, first=first,
                           second=second, third=third, res1=res1, res2=res2, res3=res3, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the stage
def test_outputs_and_byte_identity(runs):
    """Exact file names; the three runs (1 worker, 1 worker, 2 workers) are byte for byte the same."""
    assert runs.freeze.returncode == 0, runs.freeze.stderr
    for done in (runs.first, runs.second, runs.third):
        assert done.returncode == 0, done.stderr
    for res in (runs.res1, runs.res2, runs.res3):
        assert sorted(p.name for p in (res / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)
    for name in EXPECTED_OUTPUTS:
        first = (runs.res1 / "rq2" / name).read_bytes()
        assert first == (runs.res2 / "rq2" / name).read_bytes(), name
        assert first == (runs.res3 / "rq2" / name).read_bytes(), name  # T-05-10: the worker count does not change a byte
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_params_contract(runs):
    """D-04: the 45 columns in a fixed order, one primary row (pooled, all, headline, family), the stamps of the run."""
    sidecar = json.loads((runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8"))
    for version in VERSIONS:
        params = table(runs, f"params_{version}")
        assert list(params.columns) == EXPECTED_COLUMNS
        assert (params.version == version).all()
        rows = params[params.is_primary == "True"]
        assert len(rows) == 1
        row = rows.iloc[0]
        assert (row.group, row.series, row.fit, row.window) == ("pooled", "all", "headline", "family")
        assert set(params.provisional) == {"True"}
        assert set(params.official_md5) == {sidecar["csv_md5"]}
        assert set(params.ci_type) == {"percentile_two_way"}
        assert set(params.dates) == {"supplement"}
        assert len(set(params.supplement_md5)) == 1 and len(params.supplement_md5.iloc[0]) == 32
        assert set(params.is_primary) <= {"True", "False"}
    expected = runs.expected
    assert primary(runs, "full").window_start == expected["window_start"]
    assert primary(runs, "full").window_end == "2026-11-01T00:00:00Z"


def test_row_grid(runs):
    """Every group x series x window x fit is written once per version, in the vocabulary order; headline rows carry the replicates."""
    for version in VERSIONS:
        params = table(runs, f"params_{version}")
        got = list(zip(params.group, params.series, params.window, params.fit))
        assert sorted(got) == grid(), version
        assert len(got) == len(set(got)) == 56
        assert int((params.is_primary == "True").sum()) == 1
        assert set(params.n_boot) == {str(REPS)}  # headline and all-k rows at 10 replicates each
        order = {g: i for i, g in enumerate(FAMILIES + ("pooled",) + BASES + ("whole",))}
        assert [order[g] for g in params.group] == sorted(order[g] for g in params.group)  # D-04 order, never completion order
        windows = params.groupby("group").window.agg(set)
        for group in FAMILIES + ("pooled", "whole"):
            assert windows[group] == {"family"}, group
        for group in BASES:
            assert windows[group] == {"base_25m", "lifetime"}, group
        for fit, truncated in (("headline", True), ("all_k", False)):
            sub = params[params.fit == fit]
            assert len(sub) == 28
    full = table(runs, "params_full")
    base = full[(full.group == "base:Mistral-7B") & (full.series == "all") & (full.fit == "headline")].set_index("window")
    assert base.loc["base_25m", "window_start"] == "2023-09-01T00:00:00Z"
    assert base.loc["base_25m", "window_end"] == "2025-10-01T00:00:00Z"
    assert base.loc["lifetime", "window_end"] == "2026-11-01T00:00:00Z"
    gemma = full[(full.group == "base:Gemma-2-9B") & (full.window == "base_25m")].iloc[0]
    assert (gemma.window_start, gemma.window_end) == ("2024-06-01T00:00:00Z", "2026-07-01T00:00:00Z")
    assert float(primary(runs, "full").beta) > 0 and primary(runs, "full").fit_note == ""
    assert primary(runs, "no_swarm").fit_note == ""


def test_whole_rows(runs):
    """D-03: the whole network is fitted on k >= 1 only: k_min 1, no Pi(0); the count of roots that keep delayed entry is reported."""
    for version in VERSIONS:
        params = table(runs, f"params_{version}")
        whole = params[params.group == "whole"]
        assert len(whole) == 4 and set(whole.k_min) == {"1"}
        assert set(whole.pi0) == {""} and set(whole.pi0_lo) == {""} and set(whole.pi0_hi) == {""}
        assert set(params[params.group != "whole"].k_min) == {"0"}
        assert set(whole.window_start) == {runs.expected["whole_window_start"]}
        assert number(runs, version, "whole", "n_nonfamily_roots_kept_delayed") == str(runs.expected["n_reset"])
        bins = table(runs, f"kernel_families_bins_{version}")
        sub = bins[bins.group == "whole"]
        assert len(sub) > 0 and (sub.k_lo.astype(int) >= 1).all()  # no class of k = 0
    whole = table(runs, "params_full")
    whole = whole[(whole.group == "whole") & (whole.series == "all") & (whole.fit == "headline")].iloc[0]
    assert whole.fit_note == "" and np.isfinite(float(whole.beta))
    assert float(whole.n_hits) > 0


def test_base_rows(runs):
    """D-02: base rows are written for full and no_swarm even when identical; the numbers file says per base whether they are."""
    full, no_swarm = table(runs, "params_full"), table(runs, "params_no_swarm")
    for label, _, _ in kernel_fixture.SEEDS:
        group = "base:" + label
        a = full[full.group == group].reset_index(drop=True)
        b = no_swarm[no_swarm.group == group].reset_index(drop=True)
        assert len(a) == len(b) == 8
        same = bool((a[POINT_COLUMNS] == b[POINT_COLUMNS]).all().all())
        assert same  # no swarm node sits in a fixture base subtree, so every point column agrees
        assert number(runs, "", group, "base_rows_identical_full_no_swarm") == "True"
        assert runs.expected["units"]["full"][label] == runs.expected["units"]["no_swarm"][label]
    for version in VERSIONS:
        assert number(runs, version, "bases", "n_base_overlap_nodes") == str(runs.expected["overlap"][version])
    for family, count in runs.expected["official_by_family"].items():
        assert number(runs, "full", family, "n_official_by_family") == str(count)


def test_bins_table(runs):
    """Pi(k), kappa(k) and their limits per class for every (group, series, window); thin classes kept and flagged."""
    seen_thin = seen_nonthin = False
    for version in VERSIONS:
        bins = table(runs, f"kernel_families_bins_{version}")
        params = table(runs, f"params_{version}")
        head = params[params.fit == "headline"]
        assert list(bins.columns) == BINS_COLUMNS
        assert (bins.version == version).all()
        keys = sorted(set(zip(bins.group, bins.series, bins.window)))
        assert keys == sorted(zip(head.group, head.series, head.window)), version
        for (group, series, window), rows in bins.groupby(["group", "series", "window"], sort=False):
            k_trunc = head[(head.group == group) & (head.series == series) & (head.window == window)].k_trunc.iloc[0]
            classes = rows["class"].astype(int).to_numpy()
            assert (np.diff(classes) > 0).all()
            assert (rows.k_lo.astype(int).to_numpy()[1:] > rows.k_hi.astype(int).to_numpy()[:-1]).all()
            if group == "pooled" and series == "all":
                assert (np.diff(classes) == 1).all()  # contiguous from the lowest class with exposure
            k_hi = rows.k_hi.astype(int).to_numpy()
            want = (k_hi <= int(k_trunc)) if k_trunc != "" else np.zeros(len(rows), bool)
            assert (rows.in_fit.to_numpy() == np.where(want, "True", "False")).all(), (version, group, series, window)
            pi = pd.to_numeric(rows.pi)
            lo, hi = pd.to_numeric(rows.pi_lo), pd.to_numeric(rows.pi_hi)
            both = lo.notna() & hi.notna()
            assert (lo[both] <= hi[both]).all()
            kappa = pd.to_numeric(rows.kappa).dropna()
            assert (np.diff(kappa.to_numpy()) >= -1e-12).all()  # kappa(k) is a cumulative sum
            assert set(rows.kappa_from_k) == {head[(head.group == group) & (head.series == series) & (head.window == window)].k_min.iloc[0]}  # IN-05
            one = rows[rows.k_lo.astype(int) == 1]
            if len(one) and pd.notna(pd.to_numeric(one.pi).iloc[0]):
                assert abs(float(one.pi.iloc[0]) - 1.0) < 1e-6  # normalised at k = 1
            seen_thin |= bool((rows.thin == "True").any())
            seen_nonthin |= bool((rows.thin == "False").any())
            assert set(rows.thin) <= {"True", "False"} and set(rows.in_fit) <= {"True", "False"}
    assert seen_thin and seen_nonthin


def test_diag_table(runs):
    """One diagnostics row per headline row: the one-way parent and uploader limits and the two-way replicate moments (D-05)."""
    for version in VERSIONS:
        diag = table(runs, f"kernel_families_diag_{version}")
        params = table(runs, f"params_{version}")
        head = params[params.fit == "headline"]
        assert list(diag.columns) == DIAG_COLUMNS
        assert len(diag) == len(head) == 28
        assert sorted(zip(diag.group, diag.series, diag.window)) == sorted(zip(head.group, head.series, head.window))
    diag = table(runs, "kernel_families_diag_full")
    row = diag[(diag.group == "pooled") & (diag.series == "all")].iloc[0]
    for column in ("beta_lo_parent", "beta_hi_parent", "beta_lo_uploader", "beta_hi_uploader", "beta_sd_two_way"):
        assert np.isfinite(float(row[column])), column
    assert float(row.beta_lo_parent) <= float(row.beta_hi_parent)
    assert float(row.beta_lo_uploader) <= float(row.beta_hi_uploader)


def test_min_classes_rule(runs):
    """A group with fewer than 5 non-thin classes has the note and no a, beta; its class table is still written (D-01)."""
    full = table(runs, "params_full")
    bins = table(runs, "kernel_families_bins_full")
    short = full[full.fit_note == "fewer than 5 non-thin classes"]
    assert len(short) > 0  # the fixture's Llama, Qwen and Gemma families are too small for a fit
    assert set(short.a) == {""} and set(short.beta) == {""}
    assert set(short.a_at_bound) == {"False"} and set(short.converged) == {"False"}
    present = set(zip(bins.group, bins.series, bins.window))
    for _, row in short.iterrows():
        assert (row.group, row.series, row.window) in present
    assert int((full.fit_note == "").sum()) > 0  # and the rows that can be fitted are fitted


def test_numbers_file(runs):
    numbers = table(runs, "numbers_kernel_families")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert (numbers.stage == "kernel_families").all()
    whole = numbers[(numbers.version == "") & (numbers.family == "")].set_index("name").value
    sidecar = json.loads((runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8"))
    assert whole["official_md5"] == sidecar["csv_md5"]
    assert whole["n_boot"] == str(REPS) and whole["n_boot_sens"] == str(REPS) and whole["provisional"] == "True"
    assert whole["min_parents"] == "30" and whole["ci_type"] == "percentile_two_way"
    assert whole["window_start"] == runs.expected["window_start"] and whole["whole_window_start"] == runs.expected["whole_window_start"]


def test_pooled_row_numbers(runs):
    for version in ("full", "no_swarm"):
        row = primary(runs, version)
        a, beta, lo, hi = (float(row[c]) for c in ("a", "beta", "beta_lo", "beta_hi"))
        assert np.isfinite(a) and np.isfinite(beta), version
        assert int(row.k_trunc) >= 1
        assert 0.0 <= float(row.thin_event_share) <= 1.0
        assert 0.0 < float(row.edge_use_share) <= 1.0
        assert int(row.n_hits) <= int(row.n_edges_pool)
        assert row.fit_note == "" and int(row.min_parents) == 30
        assert np.isfinite(lo) and np.isfinite(hi)
    row = primary(runs, "quant_collapsed")  # the fixture's quant_collapsed edge file has the edges without the copies
    assert row.fit_note == "" and int(row.n_hits) > 0


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a partial run or fewer replicates than the defaults without --provisional exit 2 before anything is loaded or written."""
    for extra in (("--groups", "pooled"), ("--reps", REPS), ("--reps-sens", REPS), ("--versions", "full", "--groups", "bases")):
        results = tmp_path / ("res_" + "_".join(map(str, extra)))
        done = run(STAGE, "--official", runs.official_csv, *extra, data=runs.data, results=results, cwd=runs.elsewhere)
        assert done.returncode == 2, (extra, done.stderr)
        assert "error:" in done.stderr and "--provisional" in done.stderr and "usage:" not in done.stderr  # the rule, not argparse
        assert not any(p.is_file() for p in results.rglob("*"))


def test_refuses_foreign_data(runs, tmp_path):
    """WR-03: the frozen list was made from other data than HFG_DATA holds, so the stage stops before it loads or writes."""
    data = tmp_path / "data"
    shutil.copytree(runs.data, data)
    with open(data / "nodes.csv", "ab") as handle:
        handle.write(b"x")  # one changed byte, so the md5 recorded in the sidecar no longer matches
    results = tmp_path / "res"
    done = run(STAGE, "--official", runs.official_csv, "--reps", REPS, "--reps-sens", REPS, "--provisional", data=data,
               results=results, cwd=runs.elsewhere)
    assert done.returncode == 1, done.stderr
    assert "error:" in done.stderr and "nodes.csv" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


def test_subset_run_is_marked(runs, tmp_path):
    """A --groups subset with --provisional writes the files of the groups asked for (plus the pooled primary row), all provisional."""
    results = tmp_path / "res"
    done = run(STAGE, "--official", runs.official_csv, "--reps", 3, "--reps-sens", 3, "--provisional", "--versions", "full",
               "--groups", "families", data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 0, done.stderr
    params = pd.read_csv(results / "rq2" / "params_full.csv", dtype=str, keep_default_na=False)
    assert set(params.provisional) == {"True"}
    assert set(params.group) == set(FAMILIES) | {"pooled"}
    assert int((params.is_primary == "True").sum()) == 1


# ---------------------------------------------------------------- plan 05-07: edge use, joint base test, figure, note
def short(value):
    """The text of a number as the note prints it (3 significant digits)."""
    return format(float(value), ".3g")


def test_edge_use_columns(runs):
    """SC4, D-15: bins and diag carry the row's edge_use_share directly after window, equal to the params rows; the joint tests
    carry the summed share of their four base rows."""
    tests = table(runs, "kernel_families_tests")
    for version in VERSIONS:
        params = table(runs, f"params_{version}")
        bins = table(runs, f"kernel_families_bins_{version}")
        diag = table(runs, f"kernel_families_diag_{version}")
        assert list(bins.columns)[:5] == ["version", "group", "series", "window", "edge_use_share"]
        assert list(diag.columns)[:5] == ["version", "group", "series", "window", "edge_use_share"]
        for fit, frame in (("all_k", bins), ("headline", diag)):
            ref = params[params.fit == fit].set_index(["group", "series", "window"]).edge_use_share
            for key, rows in frame.groupby(["group", "series", "window"], sort=False):
                assert set(rows.edge_use_share) == {ref[key]}, (version, fit, key)
        head = params[(params.fit == "headline") & params.group.isin(BASES)]
        for _, row in tests[tests.version == version].iterrows():
            rows = head[(head.series == row.series) & (head.window == row.window)]
            assert len(rows) == 4
            hits, pool = int(rows.n_hits.astype(int).sum()), int(rows.n_edges_pool.astype(int).sum())
            assert (int(row.n_hits), int(row.n_edges_pool)) == (hits, pool)
            assert float(row.edge_use_share) == pytest.approx(hits / pool, rel=1e-7)


def test_tests_table(runs):
    """D-10: one row per version, (series, window) and test kind: 18 rows, df 3, the verdict read from the adjusted p only.

    The fixture's base units are too small to fit (05-04), so these rows are the 'not tested' rows with their reason; the rows
    that are computed are checked by test_joint_rows_computed."""
    tests = table(runs, "kernel_families_tests")
    assert list(tests.columns) == TESTS_COLUMNS
    assert len(tests) == 18
    assert list(zip(tests.version, tests.series, tests.window, tests.test)) == [
        (v, s_, w, k) for v in VERSIONS for s_, w in JOINT_SETS for k in TEST_KINDS]
    assert set(tests.df) == {"3"}
    for _, row in tests.iterrows():
        assert row.groups == ";".join(label for label, _, _ in kernel_fixture.SEEDS)
        assert row.n_overlap_nodes == str(runs.expected["overlap"][row.version])
        assert row.verdict in ("differ", "no detected difference", "not tested")
        assert row.point_converged in ("True", "False")
        if row.p_adj == "":
            assert row.verdict == "not tested" and row.lr_adj == "" and row.note != ""  # the reason is stated
        else:
            assert row.point_converged == "True"  # WR-04: a test whose point fits did not converge has no adjusted p
            assert row.verdict == ("differ" if float(row.p_adj) < 0.05 else "no detected difference")
        if row.note == "a on bound":
            assert row.lr_adj == ""


def test_joint_rows_computed():
    """The row builder on a net where all four groups fit: df 3, naive and adjusted values, the verdict from p_adj only, the
    summed edge use; and the not-tested rows when one unit cannot be fitted."""
    import kernel_families as stage
    from test_joint_fit import group_rows, shared_uploader_net
    net, group = shared_uploader_net(3, n_groups=4, per_group=20)
    ctx, rds = group_rows(net, group, 4)
    rows = stage.joint_rows("full", ctx, "all", "base_25m", rds, 2, 30)
    assert [r["test"] for r in rows] == list(TEST_KINDS)
    labels = ";".join(label for label, _, _ in kernel_fixture.SEEDS)
    hits, pool = sum(rd["n_hits"] for rd in rds), sum(rd["n_edges_pool"] for rd in rds)
    for row in rows:
        assert set(row) == set(TESTS_COLUMNS)
        assert (row["version"], row["series"], row["window"], row["groups"], row["df"]) == ("full", "all", "base_25m", labels, 3)
        assert (row["n_overlap_nodes"], row["n_hits"], row["n_edges_pool"]) == (2, hits, pool)
        assert row["edge_use_share"] == pytest.approx(hits / pool)
        assert row["n_boot"] == 30 and 0 <= row["n_boot_failed"] < 30 and 0 <= row["n_boot_unconverged"] <= 30
        assert row["delta"] > 0 and row["lr_adj"] == pytest.approx(row["lr_naive"] / row["delta"])
        assert row["delta_spread"] >= 1.0  # largest over smallest eigenvalue, at least 1 (WR-06)
        assert 0 <= row["p_adj"] <= 1 and 0 <= row["p_naive"] <= 1 and np.isfinite(row["wald_boot"])
        assert row["verdict"] == ("differ" if row["p_adj"] < 0.05 else "no detected difference")
        assert row["verdict_split"] == stage.is_verdict_split(row["p_adj"], row["p_wald"])
        assert row["p_ratio"] == stage.p_ratio(row["p_adj"], row["p_wald"]) and row["p_ratio"] >= 1.0
        assert row["point_converged"] is True
    broken = [dict(rd) for rd in rds]
    broken[1]["fit_note"] = "no hits"
    for row in stage.joint_rows("full", ctx, "community", "lifetime", broken, 2, 30):
        assert row["verdict"] == "not tested" and "no hits" in row["note"] and row["df"] == 3 and row["point_converged"] is False
        assert np.isnan(row["lr_adj"]) and np.isnan(row["p_adj"]) and np.isnan(row["lr_naive"])
        assert row["n_hits"] == hits and row["n_edges_pool"] == pool
        assert row["verdict_split"] is False and np.isnan(row["p_ratio"]) and np.isnan(row["delta_spread"])


def test_a_failed_shared_a_fit_voids_only_the_a_test(monkeypatch):
    """IN-03: the beta test reads the free and shared-beta fits, the a test the shared-beta and shared-a fits, so a shared-a fit that did
    not converge makes the a row 'not tested' and leaves the beta verdict standing (and the reverse for a failed free fit)."""
    import kernel_families as stage
    from rq2lib import bootstrap, kernel
    from test_joint_fit import group_rows, shared_uploader_net
    net, group = shared_uploader_net(3, n_groups=4, per_group=20)
    ctx, rds = group_rows(net, group, 4)
    real = kernel.fit_joint

    def failing(share):
        def fit(ps, share_, **kw):
            out = real(ps, share_, **kw)
            return {**out, "converged": False} if share_ == share else out
        return fit

    monkeypatch.setattr(kernel, "fit_joint", failing("both"))
    out = bootstrap.joint_test(ctx, rds, 10)
    assert out["point_converged_beta"] is True and out["point_converged_a"] is False and out["point_converged"] is False
    rows = {r["test"]: r for r in stage.joint_rows("full", ctx, "all", "base_25m", rds, 2, 10)}
    beta_row, a_row = rows["bases_beta_equal"], rows["bases_a_equal"]
    assert beta_row["point_converged"] is True and np.isfinite(beta_row["p_adj"]) and beta_row["verdict"] != "not tested"
    assert a_row["point_converged"] is False and np.isnan(a_row["p_adj"]) and a_row["verdict"] == "not tested"
    monkeypatch.setattr(kernel, "fit_joint", failing("none"))
    out = bootstrap.joint_test(ctx, rds, 10)
    assert out["point_converged_beta"] is False and out["point_converged_a"] is True
    rows = {r["test"]: r for r in stage.joint_rows("full", ctx, "all", "base_25m", rds, 2, 10)}
    assert rows["bases_beta_equal"]["verdict"] == "not tested" and rows["bases_a_equal"]["verdict"] != "not tested"


def test_joint_rows_not_converged_point_fit_is_not_tested(monkeypatch):
    """WR-04: a joint test whose point fits did not all converge keeps its naive numbers, loses its adjusted p and is 'not tested'."""
    import kernel_families as stage
    from rq2lib import bootstrap
    from test_joint_fit import group_rows, shared_uploader_net
    net, group = shared_uploader_net(3, n_groups=4, per_group=20)
    ctx, rds = group_rows(net, group, 4)
    real = bootstrap.joint_test
    monkeypatch.setattr(bootstrap, "joint_test", lambda *a, **k: {**real(*a, **k), "point_converged": False,
                                                                  "point_converged_beta": False, "point_converged_a": False})
    for row in stage.joint_rows("full", ctx, "all", "base_25m", rds, 2, 10):
        assert row["point_converged"] is False and row["verdict"] == "not tested"
        assert np.isfinite(row["lr_naive"]) and np.isnan(row["lr_adj"]) and np.isnan(row["p_adj"]) and not row["verdict_split"]
        assert "did not converge" in row["note"]


def test_bases_figure(runs):
    """The bases figure is written next to the other figure (byte identity of the three runs is test_outputs_and_byte_identity)."""
    path = runs.res1 / "rq2" / "kernel_families_bases.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000
    assert sorted(p.name for p in (runs.res1 / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)


def test_identical_caveat_names_its_reason_only_when_every_base_agrees():
    """IN-06: 'because no swarm node sits in a base subtree' is only said when all four bases are identical in full and no_swarm."""
    import kernel_families as stage
    every = stage.identical_parts(["True"] * 4)
    assert every == {"identical": "identical for all four bases", "because": ", because no swarm node sits in a base subtree"}
    some = stage.identical_parts(["True", "False", "True", "True"])
    assert some == {"identical": "identical for 3 of 4 bases", "because": ""}
    for parts in (every, some):
        text = stage.CAVEAT_TEMPLATES["identical"].format(**parts)
        assert text.startswith("Full and no_swarm: the base rows are identical for ") and text.endswith("both files carry them (D-02).")
        assert ("because" in text) == (parts is every)


def test_note_contents(runs):
    """D-02 and the caveats of the CONTEXT: the headline sentence with both pooled betas, CIs and adjusted p values read from the
    params rows; the cut-off, Mistral, window A8, D-03, naive-versus-adjusted and Pi(2)/Pi(1) lines; no claim of proof."""
    text = (runs.res1 / "rq2" / "kernel_families.md").read_text(encoding="utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    headline = [line for line in text.splitlines() if line.startswith("**Headline")]
    assert len(headline) == 1
    line = headline[0]
    assert "no_swarm" in line and "degree-dependent attachment with exponent beta" in line and "kernel_age.md" in line
    assert "naive: events treated as independent" in line
    params = table(runs, "params_no_swarm")
    for series in ("all", "community"):
        row = params[(params.group == "pooled") & (params.series == series) & (params.fit == "headline")
                     & (params.window == "family")].iloc[0]
        assert row.fit_note == "", series
        assert f"beta = {short(row.beta)} [{short(row.beta_lo)}, {short(row.beta_hi)}]" in line, series
        assert f"adjusted p = {short(row.p_adj)}" in line, series
    assert "MIN_PARENTS 30" in text and "conditional on the cut-off" in text and "k_trunc" in text and "thin_event_share" in text
    assert "two roots" in text and "Mistral" in text
    assert "A8" in text and "25 calendar months" in text
    assert "whole network" in text and "k >= 1" in text
    assert f"{runs.expected['n_reset']} parentless non-family roots" in text
    assert "the adjusted LR decides" in text and "naive" in text
    assert "kernel_families_tests.csv" in text and "only the joint test supports a difference statement" in text
    assert ("the base rows are identical for all four bases on every point column, because no swarm node sits in a base subtree; "
            "both files carry them (D-02)") in text  # the fixture has no swarm node in a base subtree (IN-06)
    assert "Cross-check" in text
    all_rows = pd.concat([table(runs, f"params_{v}") for v in VERSIONS], ignore_index=True)  # IN-04: every row of the params files
    unconverged = all_rows.n_boot_unconverged.astype(int)
    worst = all_rows.loc[unconverged.idxmax()]  # the caveat names the row with the most unconverged replicates (IN-05, IN-04)
    if unconverged.max() > 0:
        assert (f"Replicates: the row of the params files with the most bootstrap replicates that failed the convergence check is "
                f"{worst.version} {worst.group} {worst.series} {worst.window} {worst.fit}, {unconverged.max()} of {worst.n_boot} (") in text
    else:  # WR-05: no arbitrary row is named when every count is 0
        assert "Replicates: no row of the params files has bootstrap replicates that failed the convergence check." in text
        assert "with the most bootstrap replicates" not in text
    assert "scan of the profile over a on 8 log-spaced values" in text and "point fits of the group tests (free, shared beta, shared a and beta) are scanned" in text
    assert "the warm-started replicate fits of the shared beta are not scanned" in text
    assert "kappa_from_k" in text and "compare it across groups only at equal kappa_from_k" in text
    for version in VERSIONS:
        assert any("Pi(2)/Pi(1)" in l and version in l for l in text.splitlines()), version
    assert "a reading to revisit" in text and "edge-type" in text
    sidecar = json.loads((runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8"))
    assert sidecar["csv_md5"] in text and "provisional" in text


def test_is_verdict_split_and_tail():
    """verdict_split: both p finite and on different sides of 0.05, nothing else; the ratio is its own column; the verdict text is not touched (WR-03)."""
    import kernel_families as stage
    assert stage.BORDERLINE_RATIO == 10
    assert stage.is_verdict_split(0.049, 0.084) and stage.is_verdict_split(0.22, 0.03)  # different sides of 0.05
    assert not stage.is_verdict_split(0.0049, 2.4e-7) and not stage.is_verdict_split(1e-3, 0.0)  # same side, however far apart
    assert not stage.is_verdict_split(6.8e-6, 0.0023) and not stage.is_verdict_split(0.3, 0.2) and not stage.is_verdict_split(0.01, 0.025)
    assert not stage.is_verdict_split(float("nan"), 0.01) and not stage.is_verdict_split(0.01, float("nan"))
    assert stage.p_ratio(0.0049, 2.4e-7) == pytest.approx(0.0049 / 2.4e-7) and stage.p_ratio(1e-3, 0.0) == float("inf")
    assert np.isnan(stage.p_ratio(float("nan"), 0.01))
    assert stage.verdict_of(0.0493) == "differ" and stage.verdict_of(0.2) == "no detected difference"  # the verdict text is unchanged
    p_adj, p_wald = [0.0049, 0.3, np.nan], [2.4e-7, 0.2, np.nan]
    tests = pd.DataFrame({"p_adj": p_adj, "p_wald": p_wald, "delta_spread": [1.0, 5.0, np.nan],
                          "p_ratio": [stage.p_ratio(a, w) for a, w in zip(p_adj, p_wald)]})
    tail = stage.crosscheck_tail(tests, "none")
    assert "same side of 0.05" in tail and "agree" not in tail and "borderline" not in tail
    assert "1 of 2 tested rows" in tail and "up to 2.04e+04 times" in tail and "p_ratio column" in tail
    assert "3 tests were run in this table (2 could be tested)" in tail and "no correction for multiple testing" in tail and "largest here 5" in tail
    zero = pd.DataFrame({"p_adj": [0.0049, 0.0, 0.3], "p_wald": [2.4e-7, 1e-3, 0.2], "delta_spread": [1.0, 1.0, 1.0],
                         "p_ratio": [stage.p_ratio(a, w) for a, w in zip([0.0049, 0.0, 0.3], [2.4e-7, 1e-3, 0.2])]})
    tail = stage.crosscheck_tail(zero, "none")  # an infinite ratio does not hide the largest finite one (IN-03)
    assert "in 2 of 3 tested rows" in tail and "up to 2.04e+04 times; in one row one of the two is 0" in tail
    assert "delta_spread" not in stage.crosscheck_tail(tests, "none", show_spread=False)  # one degree of freedom (IN-01)
    split = pd.DataFrame({"p_adj": [0.049, 0.3], "p_wald": [0.084, 0.2], "delta_spread": [1.0, 1.0], "p_ratio": [1.71, 1.5]})
    assert "borderline" in stage.crosscheck_tail(split, "none") and "more than 10 times" not in stage.crosscheck_tail(split, "none")
    broken = pd.DataFrame({"p_adj": [0.2, 0.3, np.nan], "p_wald": [0.3, 0.2, np.nan], "delta_spread": [1.5, np.inf, np.nan],
                           "p_ratio": [1.5, 1.5, np.nan]})  # an inf spread on a tested row, a NaN one on an untested row (IN-02)
    tail = stage.crosscheck_tail(broken, "none")
    assert "largest here 1.5" in tail and "In 1 of 2 tested rows the design-effect matrix has no usable eigenvalue spread" in tail
    assert "no usable eigenvalue spread" not in stage.crosscheck_tail(tests, "none")
    nothing = pd.DataFrame({"p_adj": [np.nan], "p_wald": [np.nan], "delta_spread": [np.nan], "p_ratio": [np.nan]})
    assert "none" in stage.crosscheck_tail(nothing, "none") and "1 tests were run in this table (0 could be tested)" in stage.crosscheck_tail(nothing, "none")


def test_ratio_text():
    """The markdown cell of a p ratio: n/a when missing, inf when the smaller p is 0, else three significant digits (WR-03)."""
    import kernel_families as stage
    assert stage.ratio_text(float("nan")) == "n/a" and stage.ratio_text(float("inf")) == "inf" and stage.ratio_text(540.0) == "540"


def test_verdict_split_rows():
    """The note counts the tested rows whose adjusted p and bootstrap Wald p fall on different sides of 0.05, the same rows the
    verdict_split column marks (a cross-check, not a verdict)."""
    import kernel_families as stage
    tests = pd.DataFrame({"version": "full", "series": "all", "window": "base_25m", "test": ["a", "b", "c", "d", "e"],
                          "p_adj": [0.049, 0.2, np.nan, 0.01, 1e-8], "p_wald": [0.084, 0.3, 0.001, 0.02, 0.003]})
    assert list(stage.verdict_split_rows(tests).test) == ["a"]
    assert list(stage.verdict_split_rows(tests).test) == [
        t for t, a, w in zip(tests.test, tests.p_adj, tests.p_wald) if stage.is_verdict_split(a, w)]
    assert len(stage.verdict_split_rows(tests.iloc[:0])) == 0


def test_unconverged_text_names_no_row_when_every_count_is_zero():
    """WR-05: with all counts 0 the caveat says no row has unconverged replicates (idxmax would name the first row); with a count it names the worst."""
    import kernel_families as stage
    frame = pd.DataFrame({"version": ["full", "full", "no_swarm", "no_swarm"], "group": ["Llama", "Qwen", "Qwen", "Qwen"],
                          "series": ["all"] * 4, "window": ["family"] * 4, "fit": ["headline"] * 3 + ["all_k"],
                          "n_boot": ["1000"] * 3 + ["200"], "n_boot_unconverged": ["0", "0", "0", "0"]})
    text = stage.unconverged_text(frame)
    assert text.startswith("Replicates: no row of the params files has bootstrap replicates that failed the convergence check.")
    assert "full Llama" not in text and "0 of 1000" not in text
    assert "scan of the profile over a on 8 log-spaced values (every 1.3 decades)" in text and "at most 10 times" in text
    frame.loc[2, "n_boot_unconverged"] = "16"
    text = stage.unconverged_text(frame)
    assert text.startswith("Replicates: the row of the params files with the most bootstrap replicates that failed the convergence check "
                           "is no_swarm Qwen all family headline, 16 of 1000 (1.6%).")
    frame.loc[3, "n_boot_unconverged"] = "20"  # IN-04: an all_k row counts, the sentence is about every row of the params files
    text = stage.unconverged_text(frame)
    assert "is no_swarm Qwen all family all_k, 20 of 200 (10.0%)." in text
