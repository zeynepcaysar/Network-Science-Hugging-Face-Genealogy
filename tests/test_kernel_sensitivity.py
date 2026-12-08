"""Tests for the sensitivity stage rq2_growth/kernel_sensitivity.py on the generated four-family dataset (KERN-08, D-15 to D-19, SC4),
plan 05-11: the one robustness table with the headline and all-k reference rows, the three KERN-08 runs over the whole grid, the
merges run over the family grid, the pooled-only runs, the edge-use and hits-removed shares, the start-of-month figure and the note.

The module fixture builds the dataset of tests/kernel_fixture.py, freezes an official list for it, runs kernel_families.py (10
replicates, provisional) into a results folder for the reference rows, and runs the sensitivity stage twice from copies of that
folder in subprocesses (run 1 with one worker, run 2 with two; HFG_DATA at the dataset). The tests read the written files: the exact
file names and byte identity, the row grid, the reference rows against the params files, the number of hits each masked run removes
(counted independently from the CSVs of the dataset, never through load.py or rq2lib), delta_beta, the rule that a missing params file
stops the stage, the rule that partial or short runs need --provisional, the shared replicate weights of the sensitivity and
headline rows, and the wording of the note. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_sensitivity.py
The data-marked guards of the committed results are at the end of the file (added with the real run, plan 05-11 task 3).
"""
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_sensitivity.py"
HEADLINE_STAGE = ROOT / "rq2_growth" / "kernel_families.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
GRID_GROUPS = FAMILIES + ("pooled",) + BASES + ("whole",)
SERIES = ("all", "community")
RUNS_GRID = ("undated_excluded", "swarm_months_excluded", "dedupe_uploader_parent_day")
RUNS_FAMILY = ("merges_excluded",)
RUNS_POOLED = ("k_ge_1", "window_2024_01", "start_of_month_degree", "half_month", "quarter", "min_parents_10", "min_parents_100")
DROPPED_RUNS = ("v1_dates", "placeholder_date")  # WR-06: the date supplement cannot reach the pooled net, so these rows are gone
REFERENCE = ("headline", "all_k")
RUN_ORDER = REFERENCE + RUNS_GRID + RUNS_FAMILY + RUNS_POOLED
EXPECTED_OUTPUTS = tuple(sorted(["kernel_sensitivity.csv", "kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png",
                                 "numbers_kernel_sensitivity.csv", "kernel_sensitivity.md"]))
PARAM_COLUMNS = [
    "version", "group", "series", "fit", "window", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "pi0", "pi0_lo", "pi0_hi",
    "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit", "thin_event_share",
    "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "n_boot", "n_boot_failed", "n_boot_unconverged",
    "ci_type", "beta_mean_boot", "beta_sd_boot", "point_outside_iqr", "lr_naive", "p_naive", "deff_beta", "lr_adj", "p_adj",
    "window_start", "window_end", "dates", "official_md5", "supplement_md5", "provisional", "is_primary"]
EXPECTED_COLUMNS = PARAM_COLUMNS + ["run", "hits_removed", "hits_removed_share", "delta_beta", "delta_beta_lo", "delta_beta_hi",
                                    "reference_n_boot"]
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
REPS = 10
WINDOW_END = kernel_fixture.sec(2026, 11, 1)


def window_of(group):
    return "base_25m" if group.startswith("base:") else "family"


def expected_keys():
    """Every (run, group, series, window) the stage must write per version."""
    keys = set()
    for group in GRID_GROUPS:
        for series in SERIES:
            keys |= {(run, group, series, window_of(group)) for run in REFERENCE + RUNS_GRID}
    for group in FAMILIES + ("pooled",):
        keys |= {(run, group, series, "family") for run in RUNS_FAMILY for series in SERIES}
    keys |= {(run, "pooled", series, "family") for run in RUNS_POOLED for series in SERIES}
    return keys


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


def table(runs, name="kernel_sensitivity"):
    """A stage table as strings (no NA conversion), from the first run."""
    assert runs.first.returncode == 0, runs.first.stderr
    return pd.read_csv(runs.res1 / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def number(runs, version, group, name, series=""):
    numbers = table(runs, "numbers_kernel_sensitivity")
    rows = numbers[(numbers.version == version) & (numbers.family == group) & (numbers.series == series) & (numbers.name == name)]
    assert len(rows) == 1, (version, group, series, name, len(rows))
    return rows.value.iloc[0]


def num(value):
    return float(value) if value != "" else float("nan")


def pooled(frame, run_name, series="all", version=None):
    rows = frame[(frame.run == run_name) & (frame.group == "pooled") & (frame.series == series)]
    if version is not None:
        rows = rows[rows.version == version]
    assert len(rows) == 1, (run_name, series, version, len(rows))
    return rows.iloc[0]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the headline stage, then the sensitivity stage twice (1 and 2 workers)."""
    base = tmp_path_factory.mktemp("kernel_sensitivity")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    res_fam = base / "res_families"
    headline = run(HEADLINE_STAGE, "--official", official_csv, "--reps", REPS, "--reps-sens", REPS, "--provisional",
                   "--max-workers", 2, data=data, results=res_fam, cwd=elsewhere)
    res1, res2 = base / "res1", base / "res2"
    shutil.copytree(res_fam, res1)
    shutil.copytree(res_fam, res2)
    args = ("--official", official_csv, "--reps-sens", REPS, "--provisional")
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, headline=headline, official_csv=official_csv,
                           first=first, second=second, res_fam=res_fam, res1=res1, res2=res2, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- independent counts from the CSVs
def hit_facts(data_dir, version, start):
    """{merge, swarm_months, dedupe, undated, hits}: hits of the pooled four-family net that each masked run removes, counted from the
    CSV files with plain Python and pandas (the hit rule of P2 D-02 written out again: dated child inside the window, later than the
    parent's entry, a delayed parent entering at its first child)."""
    nodes = pd.read_csv(data_dir / "nodes.csv", dtype=str, keep_default_na=False)
    edges = pd.read_csv(data_dir / ("edges_quant_collapsed.csv" if version == "quant_collapsed" else "edges.csv"), dtype=str,
                        keep_default_na=False)
    keep = nodes["families"] != ""
    if version == "no_swarm":
        keep &= nodes["is_swarm"] != "True"
    if version == "quant_collapsed":
        keep &= nodes["is_quant_copy"] != "True"
    ids = set(nodes.id[keep])
    nodes = nodes[keep].set_index("id")
    edges = edges[edges.parent.isin(ids) & edges.child.isin(ids)]
    sec = {}
    for node_id, text in nodes["created_at"].items():
        sec[node_id] = int(datetime.fromisoformat(text).timestamp()) if text else None
    first = {}
    for parent, child in zip(edges.parent, edges.child):
        if sec[child] is not None:
            first[parent] = min(first.get(parent, sec[child]), sec[child])

    def entry_of(parent):
        own, early = sec[parent], first.get(parent)
        if early is not None and (own is None or own > early):
            return early
        return own

    hits = []
    for parent, child, rel in zip(edges.parent, edges.child, edges.rel):
        t, entry = sec[child], entry_of(parent)
        if t is not None and entry is not None and start <= t < WINDOW_END and t > entry:
            hits.append((parent, child, rel, t))
    month = lambda t: (datetime.fromtimestamp(t - 1, timezone.utc).year, datetime.fromtimestamp(t - 1, timezone.utc).month)
    author = nodes["author"]
    groups = {(author[child], parent, t // 86400) for parent, child, _, t in hits}
    return {"hits": len(hits), "merge": sum(1 for h in hits if h[2] == "merge"),
            "swarm_months": sum(1 for h in hits if month(h[3]) in ((2024, 8), (2024, 9), (2024, 10))),
            "dedupe": len(hits) - len(groups), "undated": sum(1 for h in hits if sec[h[0]] is None)}


# ---------------------------------------------------------------- the stage
def test_outputs_and_byte_identity(runs):
    """Exact file names; the two runs (1 and 2 workers) are byte for byte the same; the headline stage's files are not touched."""
    assert runs.freeze.returncode == 0, runs.freeze.stderr
    assert runs.headline.returncode == 0, runs.headline.stderr
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    written = {p.name for p in (runs.res_fam / "rq2").iterdir()}
    for res in (runs.res1, runs.res2):
        names = {p.name for p in (res / "rq2").iterdir()}
        assert sorted(names - written) == sorted(EXPECTED_OUTPUTS)
        assert names >= written
    for name in EXPECTED_OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name  # the worker count changes no byte
    for name in written:  # the headline stage's files are read, never rewritten
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res_fam / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before  # nothing written to the repo's own results/rq2


def test_robustness_grid(runs):
    """One table: per version every grid run x group x series, the merges run on the families and pooled, each pooled-only run, and the
    reference rows; every row has its edge-use share; the rows are in the fixed run / group / series order."""
    frame = table(runs)
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert set(frame.version) == set(VERSIONS)
    versions_seen = list(dict.fromkeys(frame.version))
    assert versions_seen == list(VERSIONS)  # load.VERSIONS order
    want = expected_keys()
    assert len(want) == 40 + 60 + 10 + 14
    group_order = {g: i for i, g in enumerate(FAMILIES + ("pooled",) + BASES + ("whole",))}
    for version in VERSIONS:
        sub = frame[frame.version == version]
        got = list(zip(sub.run, sub.group, sub.series, sub.window))
        assert len(got) == len(set(got)) == len(want), version
        assert set(got) == want, version
        order = [(RUN_ORDER.index(r), group_order[g], SERIES.index(s)) for r, g, s, _ in got]
        assert order == sorted(order), version
        assert set(sub.is_primary) == {"False"}
        assert (sub.edge_use_share != "").all(), version
        share = sub.edge_use_share.astype(float)
        assert ((share >= 0) & (share <= 1)).all(), version
        assert (share[sub.group == "pooled"] > 0).all()
        for run_name in RUN_ORDER:
            fits = set(sub[sub.run == run_name].fit)
            assert fits == ({"k_ge_1"} if run_name == "k_ge_1" else {"all_k"} if run_name == "all_k" else {"headline"}), run_name
        assert set(sub[sub.run == "k_ge_1"].k_min) == {"1"} and set(sub[sub.run == "min_parents_10"].min_parents) == {"10"}
        assert set(sub[sub.run == "min_parents_100"].min_parents) == {"100"}
        assert not set(sub.run) & set(DROPPED_RUNS), version
        assert set(sub[sub.run == "dedupe_uploader_parent_day"].dates) == {"supplement"}
        assert set(sub[sub.run == "window_2024_01"].window_start) == {"2024-01-01T00:00:00Z"}
        assert set(sub[sub.group == "whole"].k_min) == {"1"}
        assert set(sub[sub.run.isin(REFERENCE)].n_boot) == {str(REPS)}  # the reference rows keep the replicates of the headline stage's run
        assert set(sub[~sub.run.isin(REFERENCE)].n_boot) == {str(REPS)}
        assert set(sub[~sub.run.isin(REFERENCE)].provisional) == {"True"}


def test_reference_rows_equal_the_params_files(runs):
    """The headline and all-k rows are the params rows of the grid, read through the params reader; is_primary is False in the table."""
    frame = table(runs)
    for version in VERSIONS:
        ref = pd.read_csv(runs.res_fam / "rq2" / f"params_{version}.csv", dtype=str, keep_default_na=False)
        sub = frame[(frame.version == version) & frame.run.isin(REFERENCE)]
        assert len(sub) == 40
        for _, row in sub.iterrows():
            want = ref[(ref.group == row.group) & (ref.series == row.series) & (ref.window == row.window) & (ref.fit == row.run)]
            assert len(want) == 1, (version, row.group, row.series, row.run)
            for column in PARAM_COLUMNS:
                if column != "is_primary":
                    assert row[column] == want.iloc[0][column], (version, row.group, row.series, row.run, column)
            assert row.hits_removed == "0" and row.reference_n_boot == row.n_boot
        # the lifetime base rows are not part of the grid
        assert "lifetime" not in set(frame[frame.version == version].window)


def test_masked_runs_remove_exactly_the_counted_hits(runs):
    """On the pooled all-parents rows each masked run removes exactly the hits counted from the CSVs, leaves the edge pool alone
    (k and exposure are untouched by the hit masks) and reports its share of the hits."""
    frame = table(runs)
    start = int(datetime.fromisoformat(runs.expected["window_start"].replace("Z", "+00:00")).timestamp())
    for version in VERSIONS:
        facts = hit_facts(runs.data, version, start)
        base = pooled(frame, "all_k", "all", version)
        assert int(base.n_hits) == facts["hits"], version
        for run_name, key in (("dedupe_uploader_parent_day", "dedupe"), ("merges_excluded", "merge"),
                              ("swarm_months_excluded", "swarm_months"), ("undated_excluded", "undated")):
            row = pooled(frame, run_name, "all", version)
            assert int(row.hits_removed) == facts[key], (version, run_name)
            assert float(row.hits_removed_share) == pytest.approx(facts[key] / facts["hits"], rel=1e-6), (version, run_name)
            if run_name != "undated_excluded":  # the hit masks leave the pool of edges alone
                assert row.n_edges_pool == base.n_edges_pool, (version, run_name)
            assert float(row.edge_use_share) <= float(base.edge_use_share) + 1e-12 or run_name == "undated_excluded"
        assert facts["dedupe"] >= 2 and facts["merge"] > 0 and facts["swarm_months"] > 0, version  # the fixture has all three defects
        assert int(pooled(frame, "min_parents_10", "all", version).hits_removed) == 0
        assert int(pooled(frame, "half_month", "all", version).hits_removed) == 0
        assert int(pooled(frame, "start_of_month_degree", "all", version).hits_removed) == 0
    assert int(runs.expected["n_merge_edges"]) > 0 and runs.expected["same_day_duplicate_edges"] >= 3


def test_delta_beta(runs):
    """delta_beta is the row's beta minus the headline beta of the same version, group, series and window, where both exist."""
    frame = table(runs)
    for version in VERSIONS:
        sub = frame[frame.version == version]
        head = sub[sub.run == "headline"].set_index(["group", "series", "window"]).beta
        checked = 0
        for _, row in sub.iterrows():
            ref = num(head[(row.group, row.series, row.window)])
            beta, delta = num(row.beta), num(row.delta_beta)
            if np.isfinite(beta) and np.isfinite(ref):
                assert delta == pytest.approx(beta - ref, abs=1e-6), (version, row.run, row.group, row.series)
                checked += 1
            else:
                assert not np.isfinite(delta), (version, row.run, row.group, row.series)
        assert checked > 20
        assert (sub[sub.run == "headline"].delta_beta.map(num).dropna() == 0).all()


def test_delta_beta_limits_are_the_paired_percentiles(runs):
    """IN-02: the headline rows differ from themselves by 0 on every replicate; the all-k reference rows have no limits; a run row has
    ordered limits where it has any; and a row with a fit has a limit pair, empty only when no replicate pair is finite."""
    frame = table(runs)
    seen_pair = False
    for version in VERSIONS:
        sub = frame[frame.version == version]
        head = sub[sub.run == "headline"]
        assert set(head.delta_beta_lo) == {"0"} and set(head.delta_beta_hi) == {"0"}, version
        assert (sub[sub.run == "all_k"].delta_beta_lo == "").all() and (sub[sub.run == "all_k"].delta_beta_hi == "").all(), version
        for _, row in sub[~sub.run.isin(REFERENCE)].iterrows():
            lo, hi = num(row.delta_beta_lo), num(row.delta_beta_hi)
            assert np.isfinite(lo) == np.isfinite(hi), (version, row.run, row.group, row.series)
            if np.isfinite(lo):
                seen_pair = True
                assert lo <= hi, (version, row.run, row.group, row.series)
    assert seen_pair


def test_paired_delta_drops_pairs_where_either_replicate_failed():
    """IN-02: the limits are percentiles of beta_run[r] - beta_ref[r] over the replicates where both are finite (a failed one is NaN)."""
    import kernel_sensitivity as stage
    run = np.array([1.0, 1.2, np.nan, 1.5, 1.1, 1.3])
    ref = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0])
    diff = np.array([0.0, 0.2, 0.1, 0.3])  # pairs 0, 1, 4 and 5
    lo, hi = stage.paired_delta(run, ref)
    want = np.percentile(diff, [2.5, 97.5], method="linear")
    assert (lo, hi) == pytest.approx(tuple(want))
    assert all(np.isnan(stage.paired_delta(np.array([np.nan, 1.0]), np.array([1.0, np.nan]))))  # no finite pair, no limits
    same = np.array([1.0, 1.3, 0.9])
    assert stage.paired_delta(same, same) == (0.0, 0.0)  # a run that is the headline on every replicate


def test_excludes_zero_is_the_moved_rule():
    """IN-02: a run moved beta when the finite interval of delta excludes 0; a missing interval is not a move."""
    import kernel_sensitivity as stage
    row = lambda lo, hi: {"delta_beta_lo": lo, "delta_beta_hi": hi}
    assert stage.excludes_zero(row(0.01, 0.2)) and stage.excludes_zero(row(-0.3, -0.001))
    assert not stage.excludes_zero(row(-0.1, 0.1)) and not stage.excludes_zero(row(0.0, 0.1)) and not stage.excludes_zero(row(0.0, 0.0))
    assert not stage.excludes_zero(row(float("nan"), float("nan")))


def test_date_supplement_claim_needs_both_counts_to_be_zero():
    """IN-02: the 'repeat the headline rows cell for cell' claim is made only when the default and the placeholder-as-date counts of every
    version are 0 on the pooled net; a nonzero count of either variant states the count and no claim."""
    import kernel_sensitivity as stage
    versions = ("full", "no_swarm")

    def numbers_of(pooled, pooled_p, whole, whole_p):
        rows = [(v, g, "", name, str(n[i])) for g, name, n in (("pooled", "n_supplement_dated_nodes", pooled),
                                                            ("pooled", "n_supplement_dated_nodes_placeholder", pooled_p),
                                                            ("whole", "n_supplement_dated_nodes", whole),
                                                            ("whole", "n_supplement_dated_nodes_placeholder", whole_p))
                for i, v in enumerate(versions)]
        return pd.DataFrame(rows, columns=["version", "family", "series", "name", "value"]).assign(stage="kernel_sensitivity")

    claim = "would repeat the headline rows cell for cell"
    text = stage.date_supplement_text(numbers_of((0, 0), (0, 0), (0, 0), (0, 0)), versions)
    assert claim in text and "parents" not in text
    text = stage.date_supplement_text(numbers_of((0, 0), (0, 0), (38278, 38278), (38278, 40000)), versions)
    assert claim in text and "38,278" in text and "40,000" in text and "that run is not part of the grid" in text
    for pooled, pooled_p in (((0, 3), (0, 3)), ((0, 0), (0, 7))):  # a pooled count above 0 in either variant: counts, no claim
        text = stage.date_supplement_text(numbers_of(pooled, pooled_p, (0, 0), (0, 0)), versions)
        assert claim not in text and "no claim is made" in text and str(max(pooled + pooled_p)) in text


def test_a_tiny_detectable_shift_is_not_material():
    """WR-02: a run moved beta only when its paired interval excludes 0 and |delta_beta| reaches MATERIAL_SHARE of the headline half-width."""
    import kernel_sensitivity as stage
    key = {"version": "no_swarm", "group": "pooled", "series": "all", "window": "family"}
    frame = pd.DataFrame([{**key, "run": "headline", "beta": 1.0, "beta_lo": 0.9, "beta_hi": 1.1}])  # half-width 0.1
    half = stage.headline_half_widths(frame)
    assert half[("no_swarm", "pooled", "all", "family")] == pytest.approx(0.1)
    row = lambda delta, lo, hi, **over: {**key, "delta_beta": delta, "delta_beta_lo": lo, "delta_beta_hi": hi, **over}
    floor = stage.MATERIAL_SHARE * 0.1
    assert not stage.is_material(row(6e-4, 5e-4, 7e-4), half)  # detectable (excludes 0) and tiny: the window_2024_01 case of the review
    assert stage.excludes_zero(row(6e-4, 5e-4, 7e-4))
    assert stage.is_material(row(0.17, 0.15, 0.19), half)
    assert stage.is_material(row(-(floor * 1.01), -0.03, -0.01), half) and not stage.is_material(row(-(floor * 0.99), -0.03, -0.01), half)
    assert not stage.is_material(row(0.17, -0.1, 0.2), half)  # a big point shift whose interval contains 0 is not a detectable move
    assert not stage.is_material(row(0.17, 0.15, 0.19, group="base:Mistral-7B"), half)  # no headline row of that group: no floor, no claim
    assert not stage.is_material(row(0.17, 0.15, 0.19), {("no_swarm", "pooled", "all", "family"): float("nan")})


def test_missing_params_refused(runs, tmp_path):
    """Without the params files of the headline stage the stage exits 1 naming kernel_families.py and writes nothing."""
    results = tmp_path / "res"
    done = run(STAGE, "--official", runs.official_csv, "--reps-sens", REPS, "--provisional", data=runs.data, results=results,
               cwd=runs.elsewhere)
    assert done.returncode == 1, done.stderr
    assert "error:" in done.stderr and "kernel_families.py" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a version or run subset, or fewer replicates than the default, without --provisional exits 2 before anything is read."""
    for extra in (("--versions", "full"), ("--runs", "dedupe_uploader_parent_day"), ("--reps-sens", REPS)):
        results = tmp_path / ("res_" + "_".join(map(str, extra)))
        done = run(STAGE, "--official", runs.official_csv, *extra, data=runs.data, results=results, cwd=runs.elsewhere)
        assert done.returncode == 2, (extra, done.stderr)
        assert "error:" in done.stderr and "--provisional" in done.stderr and "usage:" not in done.stderr
        assert not any(p.is_file() for p in results.rglob("*"))


def test_refuses_changed_official_list(runs, tmp_path):
    """The frozen list is checked first, as in the other stages: a changed byte stops the run before anything is computed."""
    official = tmp_path / "official_list.csv"
    shutil.copy(runs.official_csv, official)
    shutil.copy(runs.official_csv.with_name("official_list.provenance.json"), tmp_path / "official_list.provenance.json")
    with open(official, "ab") as handle:
        handle.write(b"\n")
    results = tmp_path / "res"
    shutil.copytree(runs.res_fam, results)
    done = run(STAGE, "--official", official, "--reps-sens", REPS, "--provisional", data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 1 and "error:" in done.stderr, done.stderr
    assert not (results / "rq2" / "kernel_sensitivity.csv").exists()


def test_refuses_another_date_supplement(runs, tmp_path):
    """A params file made with another date supplement is stale: the stage stops before any task runs (WR-05)."""
    results = tmp_path / "res"
    shutil.copytree(runs.res_fam, results)
    path = results / "rq2" / "params_full.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["supplement_md5"] = "0" * 32
    frame.to_csv(path, index=False)
    done = run(STAGE, "--official", runs.official_csv, "--reps-sens", REPS, "--provisional", data=runs.data, results=results,
               cwd=runs.elsewhere)
    assert done.returncode == 1 and "date supplement md5" in done.stderr, done.stderr
    assert not (results / "rq2" / "kernel_sensitivity.csv").exists()


def test_refuses_provisional_reference_without_flag(runs, tmp_path):
    """Provisional reference rows (a --reps 5 params file) cannot head a table that is not itself marked provisional (WR-05)."""
    results = tmp_path / "res"
    shutil.copytree(runs.res_fam, results)
    done = run(STAGE, "--official", runs.official_csv, data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 1 and "provisional rows" in done.stderr, done.stderr
    assert not (results / "rq2" / "kernel_sensitivity.csv").exists()


def test_window_mismatches_flags_a_moved_base_window():
    """A sensitivity row on another window than its headline reference is named; window_2024_01 may start later (WR-05)."""
    import kernel_sensitivity as stage
    key = {"group": "base:Mistral-7B", "series": "all", "window": "base_25m"}
    ref = [{**key, "run": "headline", "window_start": "2023-01-01T00:00:00Z", "window_end": "2025-01-01T00:00:00Z"}]

    def item(run_name, start, end="2025-01-01T00:00:00Z"):
        return {"run": run_name, "row": {**key, "window_start": start, "window_end": end}}

    same = [item("min_parents_10", "2023-01-01T00:00:00Z"), item("window_2024_01", "2024-01-01T00:00:00Z")]
    assert stage.window_mismatches(ref, same) == []
    moved = [item("min_parents_10", "2023-02-01T00:00:00Z"), item("k_ge_1", "2023-01-01T00:00:00Z", "2025-02-01T00:00:00Z")]
    assert stage.window_mismatches(ref, moved) == ["min_parents_10 base:Mistral-7B all", "k_ge_1 base:Mistral-7B all"]


def test_window_2024_01_keeps_the_month_mask_of_its_unit():
    """IN-04: window_2024_01 intersects the unit's month mask (as swarm_months_excluded does) instead of replacing it."""
    import kernel_sensitivity as stage
    from rq2lib import exposure, groups
    months, _ = exposure.month_bounds(kernel_fixture.sec(2023, 10, 1), kernel_fixture.sec(2024, 4, 1))  # 2023-10 .. 2024-03
    flags = {"is_official": np.zeros(3, bool)}
    window = (kernel_fixture.sec(2023, 10, 1), kernel_fixture.sec(2024, 4, 1))
    own = np.array([False, True, True, True, True, False])  # a unit window that stops before 2024-03
    for mask, want in ((None, [False, False, False, True, True, True]), (own, [False, False, False, True, True, False])):
        unit = ("pooled", None, "family", mask, window)
        entries = stage.main_entries(["window_2024_01"], [unit], flags, {"months": months}, None, np.arange(3))
        assert len(entries) == 2 and all(list(e["month_mask"]) == want for e in entries), (mask, want)
        assert all(e["start"] == stage.month_start_of(groups.WINDOW_START_LATE) for e in entries)


def test_sensitivity_rows_share_the_headline_weights(runs, monkeypatch):
    """Every sensitivity row on the pooled net uses the replicate weights of the headline row of the same version (labels
    ('kernel_boot', version, 'pooled4', r)): a row fitted without any mask reproduces the headline row of the same replicates."""
    import load
    import kernel_sensitivity as stage
    from rq2lib import bootstrap, events, exposure, groups, official, params
    monkeypatch.setattr(load, "DATA", runs.data)
    official_df, official_md5 = official.read_official(runs.official_csv)
    net = load.load_net("full", families=params.FAMILIES)
    start, end = events.family_window(net)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ctx = bootstrap.net_context(net, rep, bounds, months, "full", "pooled4")
    flags = groups.official_flags(net, official_df)
    unit = ("pooled", None, "family", None, (start, end))
    stamps = {"official_md5": official_md5, "supplement_md5": "x" * 32, "provisional": True}
    entries = [stage.make_entry(unit, series, flags) for series in SERIES]
    rows = stage.fit_rows(ctx, "check", entries, REPS, "full", stamps)
    ref = pd.read_csv(runs.res_fam / "rq2" / "params_full.csv", dtype=str, keep_default_na=False)
    for series, got in zip(SERIES, rows):
        head = ref[(ref.group == "pooled") & (ref.series == series) & (ref.fit == "headline") & (ref.window == "family")].iloc[0]
        for column in ("a", "beta", "beta_lo", "beta_hi", "n_hits", "k_trunc"):
            want, have = num(head[column]), float(got["row"][column])
            assert (np.isnan(want) and np.isnan(have)) or have == pytest.approx(want, rel=1e-6), (series, column)
        assert got["events"] >= int(head["n_hits"])
    # a dedupe row is paired with it: same weights, fewer hits
    mask = groups.dedupe_hit_mask(ctx, net)
    dedupe = stage.fit_rows(ctx, "dedupe_uploader_parent_day", [stage.make_entry(unit, "all", flags, hit_mask=mask)], REPS, "full", stamps)[0]
    assert dedupe["events"] == rows[0]["events"] - int((~mask).sum())


def test_figures(runs):
    """Both figures are PNG files of a reasonable size, in the shared style."""
    for name in ("kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png"):
        path = runs.res1 / "rq2" / name
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000, name


def test_numbers_file(runs):
    """Per version: hits removed and share per masked run, the pooled edge-use share per run and series, the largest |delta_beta| per run."""
    numbers = table(runs, "numbers_kernel_sensitivity")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert (numbers.stage == "kernel_sensitivity").all()
    whole = numbers[(numbers.version == "") & (numbers.family == "")].set_index("name").value
    assert whole["n_boot_sens"] == str(REPS) and whole["provisional"] == "True"
    frame = table(runs)
    for version in VERSIONS:
        for group in ("pooled", "whole"):  # the supplement dating count behind the note's date-supplement sentence (WR-06)
            assert int(number(runs, version, group, "n_supplement_dated_nodes")) >= 0
            assert int(number(runs, version, group, "n_supplement_dated_nodes_placeholder")) >= 0  # IN-02: the second variant is counted too
        for run_name in RUN_ORDER:
            for series in SERIES:
                row = pooled(frame, run_name, series, version)
                assert number(runs, version, "pooled", f"{run_name}_edge_use_share", series) == row.edge_use_share
        for run_name in RUNS_GRID + RUNS_FAMILY + RUNS_POOLED:
            row = pooled(frame, run_name, "all", version)
            assert number(runs, version, "pooled", f"{run_name}_hits_removed", "all") == row.hits_removed
            assert number(runs, version, "pooled", f"{run_name}_hits_removed_share", "all") == row.hits_removed_share
            sub = frame[(frame.version == version) & (frame.run == run_name)]
            deltas = sub.delta_beta.map(num).dropna().abs()
            if len(deltas):
                assert float(number(runs, version, "", f"{run_name}_max_abs_delta_beta")) == pytest.approx(deltas.max(), rel=1e-6)


def test_note_contents(runs):
    """D-15 to D-19: the half_month run named as the fortnight and the half-month, the dedupe and merges semantics, the hits removed by the
    dedupe run per version, the start-of-month statement and the MIN_PARENTS rows; no claim of proof."""
    path = runs.res1 / "rq2" / "kernel_sensitivity.md"
    text = path.read_text(encoding="utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    assert "half_month" in text and "fortnight" in text and "half-month" in text and "day 16" in text
    assert "D-17" in text and "k still counts all children" in text and "(uploader, parent, UTC day)" in text
    assert "D-19" in text and "merge" in text and "exposure is unchanged" in text
    assert "no_swarm" in text and "D-02" in text
    assert "start-of-month" in text and "MIN_PARENTS" in text and "min_parents_10" in text and "min_parents_100" in text
    assert "interval excludes 0" in text and "paired difference" in text and "delta_beta [lo, hi]" in text  # IN-02
    assert "leaves the headline" not in text
    import kernel_sensitivity as stage
    for pattern in (r"runs that moved beta \(the paired delta_beta interval excludes 0 and \|delta_beta\| is at least \d+% of the half-width "
                    r"of the headline interval\): (.*?)\. Runs with", r"below that floor\): (.*?)\. The headline reads"):  # WR-02: moved and small
        listed = re.search(pattern, text).group(1)
        assert "all_k" not in listed.split(", ") and "headline" not in listed.split(", ")  # the reference rows are not sensitivity runs (IN-09)
        assert set(listed.split(", ")) <= (set(stage.RUN_CHOICES) | {"none"})
    assert "detectable" in text and "material" in text and f"{stage.MATERIAL_SHARE:.0%}" in text
    assert "kernel_sensitivity_start_of_month.png" in text and "kernel_sensitivity_beta.png" in text
    frame = table(runs)
    for version in VERSIONS:
        share = pooled(frame, "dedupe_uploader_parent_day", "all", version).hits_removed_share
        assert any(version in line and f"{float(share):.1%}" in line and "dedupe" in line for line in text.splitlines()), version
    assert "provisional" in text
    assert "date supplement" in text and not set(DROPPED_RUNS) & set(re.findall(r"^- `(\w+)`:", text, re.MULTILINE))
    for version in VERSIONS:  # the generated count of nodes the supplement dated on the pooled net, per version
        assert f"{version} {int(number(runs, version, 'pooled', 'n_supplement_dated_nodes')):,}" in text, version


# ---------------------------------------------------------------- the stage never edits what it reads
def test_stage_edits_no_other_stage():
    """The stage imports the headline stage's helpers (as 05-08 to 05-10 do) and never writes the files of another stage."""
    source = STAGE.read_text(encoding="utf-8")
    assert "params.read_params(" in source and "import kernel_families as families" in source
    written = set(re.findall(r"save_(?:table|fig)\([^,]+,\s*(?:f?['\"]([^'\"]+)['\"])", source))
    assert written and all(name.startswith(("kernel_sensitivity", "numbers_kernel_sensitivity")) for name in written), written


# ---------------------------------------------------------------- committed real results (marked data)
OFFICIAL_SIDECAR = ROOT / "rq2_growth" / "external" / "official_list.provenance.json"
SUPPLEMENT_SIDECAR = ROOT / "data_supplement" / "date_supplement.provenance.json"
N_BOOT, N_BOOT_SENS = "1000", "200"
DEDUPE_SHARE = {"full": 0.479, "no_swarm": 0.347}  # research: same-day groups remove 206,367 and 113,635 hits (KERN-08)
MIN_PARENTS_BETA = {"min_parents_10": {"full": 0.996, "no_swarm": 0.991, "quant_collapsed": 0.979},
                    "min_parents_100": {"full": 1.043, "no_swarm": 1.042, "quant_collapsed": 1.074}}  # research: pooled beta per step


def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD (list-form arguments, no shell): git on Windows may rewrite checkouts."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame_of(name):
    """A committed CSV as text cells (no type guessing)."""
    from io import StringIO
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.mark.data
def test_committed_robustness_table():
    """The committed robustness table: the row grid in the fixed order, an edge-use share on every row, reference rows equal to the
    committed params files, the md5 stamps and replicate counts, the expected dedupe removal and the MIN_PARENTS betas."""
    import json
    official = json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    supplement = json.loads(SUPPLEMENT_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    frame = frame_of("kernel_sensitivity.csv")
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert list(dict.fromkeys(frame.version)) == list(VERSIONS)
    want = expected_keys()
    group_order = {g: i for i, g in enumerate(FAMILIES + ("pooled",) + BASES + ("whole",))}
    for version in VERSIONS:
        sub = frame[frame.version == version]
        got = list(zip(sub.run, sub.group, sub.series, sub.window))
        assert len(got) == len(set(got)) == len(want) and set(got) == want, version
        order = [(RUN_ORDER.index(r), group_order[g], SERIES.index(s)) for r, g, s, _ in got]
        assert order == sorted(order), version
        assert (sub.edge_use_share != "").all() and (sub.hits_removed_share != "").all()
        assert set(sub.is_primary) == {"False"} and set(sub.provisional) == {"False"}
        new = sub[~sub.run.isin(REFERENCE)]
        assert set(new.n_boot) == {N_BOOT_SENS} and set(new.official_md5) == {official} and set(new.supplement_md5) == {supplement}
        assert set(sub[sub.run.isin(REFERENCE)].reference_n_boot) == {N_BOOT}
        ref = frame_of(f"params_{version}.csv")
        for _, row in sub[sub.run.isin(REFERENCE)].iterrows():
            same = ref[(ref.group == row.group) & (ref.series == row.series) & (ref.window == row.window) & (ref.fit == row.run)]
            assert len(same) == 1
            for column in PARAM_COLUMNS:
                if column != "is_primary":
                    assert row[column] == same.iloc[0][column], (version, row.group, row.series, row.run, column)
        pooled_all = {r: pooled(sub, r, "all") for r in RUN_ORDER}
        if version in DEDUPE_SHARE:
            assert abs(float(pooled_all["dedupe_uploader_parent_day"].hits_removed_share) - DEDUPE_SHARE[version]) < 0.005, version
        for run_name, values in MIN_PARENTS_BETA.items():
            assert abs(float(pooled_all[run_name].beta) - values[version]) < 0.005, (version, run_name)
        assert (sub[sub.group == "whole"].k_min == "1").all()
        assert (sub[sub.run == "k_ge_1"].k_min == "1").all()


@pytest.mark.data
def test_committed_sensitivity_note():
    """The committed note: the run definitions with the D-17 and D-19 semantics, the half_month naming, the dedupe share per version,
    no whole word of the wording rule, the figures committed and the run state final."""
    import json
    text = committed("kernel_sensitivity.md").decode("utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    for phrase in ("fortnight", "half-month", "half_month", "day 16", "k still counts all children", "(uploader, parent, UTC day)",
                   "exposure is unchanged", "D-02", "MIN_PARENTS", "interval excludes 0", "start-of-month", "detectable", "material"):
        assert phrase in text, phrase
    frame = frame_of("kernel_sensitivity.csv")
    for version in VERSIONS:
        share = float(pooled(frame, "dedupe_uploader_parent_day", "all", version).hits_removed_share)
        assert any(version in line and f"{share:.1%}" in line and "dedupe" in line for line in text.splitlines()), version
    assert "final (provisional: False)" in text
    assert json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"] in text
    for name in ("kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png"):
        assert committed(name)[:8] == b"\x89PNG\r\n\x1a\n"
