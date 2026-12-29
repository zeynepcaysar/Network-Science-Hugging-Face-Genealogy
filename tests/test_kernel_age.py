"""Tests for the age stage rq2_growth/kernel_age.py on the generated four-family dataset (KERN-06, D-01, D-07, D-13, SC4 / D-15), plan 05-09.

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds, a swarm hub, quantised copies,
merges, delayed parents), freezes an official list for it and runs the stage twice in subprocesses from a folder that is neither the
repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder: 10 replicates and 10 null draws,
run 1 with one worker and run 2 with two. The tests read the written files: the exact file names and byte identity (the output
must not depend on the number of worker processes), the row grid (pooled and the four bases x all parents and community x five
age bins and the conditioned row), the cut-off k_max against the k_trunc of the headline stage computed independently on the same
data, the null band, the Pi(k, age) table, the edge-use share of both tables and the wording of the note. Nothing is written to the
repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_age.py
The data-marked guards of the committed results are at the end of the file (added with the real run, plan 05-09 task 3).
"""
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kernel_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_age.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
GROUPS = ("pooled",) + BASES
SERIES = ("all", "community")
AGE_BINS = ("0-30d", "30-90d", "90-180d", "180-365d", "365d+")
FITS = tuple("age_bin:" + b for b in AGE_BINS) + ("conditioned",)
EXPECTED_OUTPUTS = tuple(sorted([f"kernel_age_{kind}_{v}.csv" for kind in ("fits", "table") for v in VERSIONS]
                                + ["kernel_age_pi_k.png", "numbers_kernel_age.csv", "kernel_age.md"]))
FITS_COLUMNS = ["version", "group", "series", "window", "fit", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "a_at_bound",
                "converged", "k_max", "n_hits", "n_edges_pool", "edge_use_share", "delayed_hit_share", "null_beta_mean", "null_beta_lo", "null_beta_hi",
                "n_boot", "n_boot_failed", "n_boot_unconverged", "n_null", "fit_note", "official_md5", "provisional"]
TABLE_COLUMNS = ["version", "group", "series", "window", "n_edges_pool", "edge_use_share", "class", "k_lo", "k_hi", "age_bin", "events",
                 "exposure_days", "n_parents", "pi_given_age", "age_profile"]
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
REPS, NULLS = 10, 10
REASONS = ("no hits", "no hit in the class of k = 1", "fewer than 5 non-thin classes",
           "no non-thin class (every class has fewer than 30 parents)")  # bins.MIN_PARENTS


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
    """A stage table as strings (no NA conversion), from the first run."""
    assert runs.first.returncode == 0, runs.first.stderr
    return pd.read_csv(runs.res1 / "rq2" / f"{name}.csv", dtype=str, keep_default_na=False)


def fits_row(frame, group, series, fit):
    rows = frame[(frame.group == group) & (frame.series == series) & (frame.fit == fit)]
    assert len(rows) == 1, (group, series, fit, len(rows))
    return rows.iloc[0]


def plain_headline(data, official_csv, version):
    """{(group, series): (k_trunc, n_hits, n_edges_pool)} of the plain headline rows (no age split), computed here from the data.

    The window comes from the full pooled net and the rows from bootstrap.row_data on exposure.kernel_pieces, as kernel_families
    does; nothing of the stage is used.
    """
    import load
    from rq2lib import bootstrap, events, exposure, groups, official, params
    saved = load.DATA
    load.DATA = Path(data)
    try:
        start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
        net = load.load_net(version, families=params.FAMILIES)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
        ctx = bootstrap.net_context(net, rep, bounds, months, version, "pooled4")
        flags = groups.official_flags(net, official.read_official(official_csv)[0])
        units = [("pooled", None, None)]
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], groups.month_mask(months, bounds, *span)))
        out = {}
        for group, base_mask, month_mask in units:
            for series in SERIES:
                mask = groups.series_mask(flags, series, base_mask)
                mask = None if mask is None or bool(np.all(mask)) else mask
                rd = bootstrap.row_data(ctx, truncate=True, node_mask=mask, month_mask=month_mask, k_min=0)
                out[(group, series)] = (rd["k_trunc"], rd["n_hits"], rd["n_edges_pool"])
        return out
    finally:
        load.DATA = saved


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the stage twice and compute the plain headline rows. Keeps results only."""
    base = tmp_path_factory.mktemp("kernel_age")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    args = ("--official", official_csv, "--reps-sens", REPS, "--n-null", NULLS, "--provisional")
    res1, res2 = base / "res1", base / "res2"
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    plain = {v: plain_headline(data, official_csv, v) for v in VERSIONS} if first.returncode == 0 else {}
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, official_csv=official_csv, first=first,
                           second=second, res1=res1, res2=res2, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS),
                           plain=plain)


# ---------------------------------------------------------------- the stage
def test_outputs_and_byte_identity(runs):
    """Exact file names; the two runs (1 worker, 2 workers) are byte for byte the same; nothing is written to the repo."""
    assert runs.freeze.returncode == 0, runs.freeze.stderr
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    for res in (runs.res1, runs.res2):
        assert sorted(p.name for p in (res / "rq2").iterdir()) == sorted(EXPECTED_OUTPUTS)
    for name in EXPECTED_OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before
    assert (runs.res1 / "rq2" / "kernel_age_pi_k.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_age_note_lines_report_unconverged_replicates(runs):
    """Every per-row note line of the stage counts the failed and the unconverged replicates (WR-02)."""
    assert runs.first.returncode == 0, runs.first.stderr
    lines = [line for line in runs.first.stdout.splitlines() if line.startswith("note:") and " beta = " in line]
    assert lines and all(" failed and " in line and " unconverged replicates" in line for line in lines)


def test_age_rows(runs):
    """Per version, group and series: the five age-bin rows and the conditioned row; k_max is the headline k_trunc; null band rules."""
    seen_fit = seen_na = False
    for version in VERSIONS:
        frame = table(runs, f"kernel_age_fits_{version}")
        assert list(frame.columns) == FITS_COLUMNS
        assert (frame.version == version).all() and set(frame.n_boot) == {str(REPS)} and set(frame.n_null) == {str(NULLS)}
        assert set(frame.provisional) == {"True"}
        assert set(frame.a_at_bound) <= {"True", "False"} and set(frame.converged) <= {"True", "False"}  # the fit flags (WR-04)
        assert (frame.n_boot_unconverged.str.isdigit()).all()  # the replicate quality of every row (WR-02)
        assert ((frame.n_boot_unconverged.astype(int) + frame.n_boot_failed.astype(int)) <= REPS).all()
        want = [(g, s, f) for g in GROUPS for s in SERIES for f in FITS]
        assert list(zip(frame.group, frame.series, frame.fit)) == want, version
        assert set(frame.window[frame.group == "pooled"]) == {"family"} and set(frame.window[frame.group != "pooled"]) == {"base_25m"}
        for _, row in frame.iterrows():
            k_trunc = runs.plain[version][(row.group, row.series)][0]
            assert row.k_max == ("" if k_trunc is None else str(k_trunc)), (version, row.group, row.series, row.fit)
            assert 0.0 <= float(row.delayed_hit_share or 0) <= 1.0
            if row.fit_note:
                seen_na = True
                assert row.fit_note in REASONS, row.fit_note
                assert row.a == "" and row.beta == "" and row.null_beta_lo == ""
            else:
                seen_fit = True
                assert np.isfinite(float(row.a)) and np.isfinite(float(row.beta)) and row.delayed_hit_share != ""
                assert row.a_at_bound == str(float(row.a) <= 1.0e-6 * (1 + 1e-9)), (version, row.group, row.fit)
                lo, mean, hi = float(row.null_beta_lo), float(row.null_beta_mean), float(row.null_beta_hi)
                assert lo <= mean <= hi
    assert seen_fit and seen_na  # the grid has fitted rows and rows that cannot be fitted (kept, never dropped)


def test_age_table(runs):
    """Pi(k | bin) is 1 at the class of k = 1 in every bin and the age profile is 1 in the 0-30 day bin of every class, where defined."""
    for version in VERSIONS:
        frame = table(runs, f"kernel_age_table_{version}")
        assert list(frame.columns) == TABLE_COLUMNS and (frame.version == version).all()
        assert set(frame.age_bin) <= set(AGE_BINS) and set(frame.group) == set(GROUPS) and set(frame.series) == set(SERIES)
        one = frame[(frame["class"] == "1") & (frame.pi_given_age != "")]
        assert len(one) > 0 and set(one.pi_given_age.astype(float).round(6)) == {1.0}
        first_bin = frame[(frame.age_bin == "0-30d") & (frame.age_profile != "")]
        assert len(first_bin) > 0 and set(first_bin.age_profile.astype(float).round(6)) == {1.0}
        assert (frame.k_lo.astype(int) <= frame.k_hi.astype(int)).all() and (frame.exposure_days.astype(float) > 0).all()
        assert (frame.events.astype(int) >= 0).all() and (frame.n_parents.astype(int) > 0).all()
        keys = list(zip(frame.group.map(GROUPS.index), frame.series.map(SERIES.index), frame["class"].astype(int),
                        frame.age_bin.map(AGE_BINS.index)))
        assert keys == sorted(keys) and len(set(keys)) == len(keys)


def test_edge_use_share(runs):
    """SC4, D-15: every fits and table row has n_edges_pool and edge_use_share; the bins add up to the conditioned row, whose share
    is the plain headline row's; the table's share times n_edges_pool is its summed events; the numbers file quotes the share."""
    numbers = table(runs, "numbers_kernel_age")
    for version in VERSIONS:
        frame = table(runs, f"kernel_age_fits_{version}")
        tab = table(runs, f"kernel_age_table_{version}")
        for _, row in frame.iterrows():
            assert row.n_edges_pool != "" and row.edge_use_share != "", row.to_dict()
            share = float(row.edge_use_share)
            assert 0 <= share <= 1
            assert share == pytest.approx(int(row.n_hits) / int(row.n_edges_pool), rel=1e-7)
        for group in GROUPS:
            for series in SERIES:
                k_trunc, n_hits, n_pool = runs.plain[version][(group, series)]
                rows = frame[(frame.group == group) & (frame.series == series)]
                bins_hits = sum(int(rows[rows.fit == f].n_hits.iloc[0]) for f in FITS[:-1])
                cond = rows[rows.fit == "conditioned"].iloc[0]
                assert bins_hits == int(cond.n_hits) == n_hits, (version, group, series)
                assert int(cond.n_edges_pool) == n_pool and set(rows.n_edges_pool) == {str(n_pool)}
                assert float(cond.edge_use_share) == pytest.approx(n_hits / n_pool, rel=1e-7)
                part = tab[(tab.group == group) & (tab.series == series)]
                assert len(part) > 0 and set(part.n_edges_pool) == {str(n_pool)} and len(set(part.edge_use_share)) == 1
                events = part.events.astype(int).sum()
                assert float(part.edge_use_share.iloc[0]) * n_pool == pytest.approx(events, rel=1e-6)
                assert events >= n_hits  # the table counts every hit, also above the cut-off
                quoted = numbers[(numbers.version == version) & (numbers.family == group) & (numbers.series == series)
                                 & (numbers["name"] == "conditioned_edge_use_share")]
                assert len(quoted) == 1 and float(quoted.value.iloc[0]) == pytest.approx(float(cond.edge_use_share), rel=1e-7)


def test_numbers_file(runs):
    """The numbers file quotes the conditioned beta, the separability share and its limits per (version, group, series)."""
    numbers = table(runs, "numbers_kernel_age")
    names = {"conditioned_beta", "conditioned_edge_use_share", "separability_share", "separability_share_lo", "separability_share_hi",
             "separability_share_outside_ci", "separability_d_degree", "separability_d_rank1", "separability_d_sat",
             "separability_interaction_df"}
    for version in VERSIONS:
        for group in GROUPS:
            for series in SERIES:
                have = set(numbers[(numbers.version == version) & (numbers.family == group) & (numbers.series == series)].name)
                assert names <= have, (version, group, series, names - have)
    assert numbers[(numbers.version == "") & (numbers["name"] == "n_boot")].value.iloc[0] == str(REPS)
    assert numbers[(numbers.version == "") & (numbers["name"] == "n_null")].value.iloc[0] == str(NULLS)
    shares = numbers[numbers["name"] == "separability_share"].value
    assert (shares[shares != ""].astype(float).between(-1e-6, 1 + 1e-6)).all()
    assert (shares != "").any()
    for name in ("scale", "scale_source", "stat", "p"):  # WR-01: no test is offered, so no scale, statistic or p-value is quoted
        assert not (numbers["name"] == f"separability_interaction_{name}").any(), name
    df = numbers[numbers["name"] == "separability_interaction_df"].value
    assert (df != "").any() and (df[df != ""].astype(float) >= 0).all()
    flag = numbers[numbers["name"] == "separability_share_outside_ci"].value
    assert set(flag) <= {"True", "False"}
    d = {n: numbers[numbers["name"] == f"separability_{n}"].set_index(["version", "family", "series"]).value for n in ("d_degree", "d_rank1", "d_sat")}
    have = d["d_sat"] != ""
    assert (d["d_degree"][have].astype(float) >= d["d_rank1"][have].astype(float) - 1e-6).all()  # nested models, so ordered deviances
    assert (d["d_rank1"][have].astype(float) >= d["d_sat"][have].astype(float) - 1e-6).all()


def test_note_wording(runs):
    """'after conditioning on age', the null-mean caveat, the age-bin edges, the delayed-entry flag, the conditioned pooled edge-use
    shares, the replicate counts, and none of the whole words of the wording rule (Pitfall 3)."""
    text = (runs.res1 / "rq2" / "kernel_age.md").read_text(encoding="utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    assert "after conditioning on age" in text
    assert re.search(r"mean beta is about 0 by construction and an observed beta outside the null band is expected", text)
    from rq2lib import bootstrap
    assert f"A bin with fewer than {bootstrap.MIN_FIT_CLASSES} non-thin degree classes has no fit" in text  # IN-06: from the constant
    assert "precision diagnostic" in text and "deferred to Phase 7" in text  # IN-01: the band is no test and no column says so
    assert "outside null" not in text and "outside_null" not in text and "age-only null (a mean beta" not in text
    assert "AGE_EDGES_DAYS = (30, 90, 180, 365)" in text and "0-30, 30-90, 90-180, 180-365 and 365 or more" in text
    assert "delayed_hit_share" in text and "enters the pool at its first child's second" in text
    assert re.search(rf"{REPS} two-way bootstrap replicates per row", text) and re.search(rf"{NULLS} null draws per row", text)
    assert "provisional" in text and "KERN-06" in text
    assert "month-and-degree" in text and "interaction deviance" in text  # WR-03
    assert "no test is offered" in text and "not a 95% interval for the share" in text  # WR-01
    assert "first-order approximation" not in text and "scaled" not in text and not re.search(r"p = ", text)
    assert re.search(r"(no row is flagged|\d+ of \d+ rows are flagged)", text) and "limits exclude the share" in text
    for version in VERSIONS:
        assert version in text
        frame = table(runs, f"kernel_age_fits_{version}")
        for series in SERIES:
            cond = fits_row(frame, "pooled", series, "conditioned")
            share = format(float(cond.edge_use_share), ".1%")
            assert any(share in line and "edge-use share" in line.lower() and version in line and f"series {series}" in line
                       for line in text.splitlines()), (version, series, share)
    for fit in AGE_BINS:
        assert fit in text
    assert "survive" not in text.lower()


def test_stage_source_rules():
    """The labelled null stream, the cut-off passed as k_max, edge-use share columns, and no edit of the shared pieces."""
    source = STAGE.read_text(encoding="utf-8") if STAGE.exists() else ""
    assert source, "kernel_age.py is missing"
    assert "kernel_age_null" in source and "k_max=" in source and "edge_use_share" in source and "n_edges_pool" in source
    assert "load.rng_for(" in source and "os.chdir" not in source


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a partial run or fewer replicates or draws than the defaults without --provisional exit 2 before anything is written."""
    for extra in (("--groups", "pooled"), ("--reps-sens", REPS), ("--n-null", NULLS)):
        results = tmp_path / ("res_" + "_".join(map(str, extra)))
        done = run(STAGE, "--official", runs.official_csv, *extra, data=runs.data, results=results, cwd=runs.elsewhere)
        assert done.returncode == 2, (extra, done.stderr)
        assert "error:" in done.stderr and "--provisional" in done.stderr and "usage:" not in done.stderr
        assert not any(p.is_file() for p in results.rglob("*"))


def test_refuses_changed_official_list(runs, tmp_path):
    """D-10: a changed frozen list stops the run before anything is loaded or written."""
    external = tmp_path / "external"
    external.mkdir()
    for name in ("official_list.csv", "official_list.provenance.json"):
        (external / name).write_bytes((runs.official_csv.parent / name).read_bytes())
    with open(external / "official_list.csv", "ab") as handle:
        handle.write(b"x")
    results = tmp_path / "res"
    done = run(STAGE, "--official", external / "official_list.csv", "--reps-sens", REPS, "--n-null", NULLS, "--provisional",
               data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 1 and "error:" in done.stderr and "md5" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


# ---------------------------------------------------------------- committed real results (marked data)
OFFICIAL_SIDECAR = ROOT / "rq2_growth" / "external" / "official_list.provenance.json"
N_BOOT, N_NULL = "200", "200"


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
def test_committed_age_tables():
    """The committed age tables: the row grid, official md5, replicate and null counts, final rows, the edge-use share rules of SC4 /
    D-15, k_max and the conditioned pooled share against the committed params headline rows, and fitted pooled rows with CIs."""
    import json
    official = json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    numbers = frame_of("numbers_kernel_age.csv")
    for version in VERSIONS:
        frame, tab, params = (frame_of(f"{name}_{version}.csv") for name in ("kernel_age_fits", "kernel_age_table", "params"))
        assert list(frame.columns) == FITS_COLUMNS and list(tab.columns) == TABLE_COLUMNS and (frame.version == version).all()
        assert list(zip(frame.group, frame.series, frame.fit)) == [(g, s, f) for g in GROUPS for s in SERIES for f in FITS]
        assert set(frame.official_md5) == {official} and set(frame.provisional) == {"False"}
        assert set(frame.n_boot) == {N_BOOT} and set(frame.n_null) == {N_NULL}
        pool = frame.n_edges_pool.astype(float)
        assert (pool > 0).all() and (frame.edge_use_share != "").all()
        assert np.allclose(frame.edge_use_share.astype(float), frame.n_hits.astype(float) / pool, rtol=1e-7)
        assert frame.edge_use_share.astype(float).between(0, 1).all() and tab.edge_use_share.astype(float).between(0, 1).all()
        assert (frame.fit_note[frame.fit_note != ""].isin(REASONS)).all()
        assert (frame.a[frame.fit_note != ""] == "").all() and (frame.beta[frame.fit_note != ""] == "").all()
        for series in SERIES:  # the pooled rows are the SC3 age check: fitted, finite, with a CI
            for fit in FITS:
                row = fits_row(frame, "pooled", series, fit)
                assert row.fit_note == "" and np.isfinite(float(row.beta)) and np.isfinite(float(row.beta_lo)) and np.isfinite(float(row.beta_hi))
                assert row.null_beta_lo != "" and row.n_boot_failed.isdigit()
        for group in GROUPS:
            for series in SERIES:
                rows = frame[(frame.group == group) & (frame.series == series)]
                cond = rows[rows.fit == "conditioned"].iloc[0]
                assert sum(int(r.n_hits) for _, r in rows[rows.fit != "conditioned"].iterrows()) == int(cond.n_hits)
                window = "family" if group == "pooled" else "base_25m"
                head = params[(params.group == group) & (params.series == series) & (params.fit == "headline") & (params.window == window)]
                assert len(head) == 1
                head = head.iloc[0]
                assert (cond.k_max, cond.n_hits, cond.n_edges_pool) == (head.k_trunc, head.n_hits, head.n_edges_pool), (version, group, series)
                assert float(cond.edge_use_share) == pytest.approx(float(head.edge_use_share), rel=1e-7)
                part = tab[(tab.group == group) & (tab.series == series)]
                assert len(part) > 0 and set(part.n_edges_pool) == {cond.n_edges_pool}
                assert float(part.edge_use_share.iloc[0]) * int(cond.n_edges_pool) == pytest.approx(part.events.astype(int).sum(), rel=1e-6)
        one = tab[(tab["class"] == "1") & (tab.pi_given_age != "")]
        assert set(one.pi_given_age.astype(float).round(6)) == {1.0}
        sep = numbers[(numbers.version == version) & (numbers.family == "pooled") & (numbers["name"] == "separability_share")]
        assert len(sep) == 2 and (sep.value != "").all()
    assert numbers[(numbers.version == "") & (numbers["name"] == "official_md5")].value.iloc[0] == official
    assert numbers[(numbers.version == "") & (numbers["name"] == "provisional")].value.iloc[0] == "False"


@pytest.mark.data
def test_committed_age_note():
    """The committed note: 'after conditioning on age', the null-mean caveat, the age-bin edges, the delayed-entry flag, the conditioned
    pooled edge-use shares, the replicate counts and none of the whole words of the wording rule; the figure is committed."""
    import json
    text = committed("kernel_age.md").decode("utf-8")
    assert "\r" not in text and text.endswith("\n") and FORBIDDEN.findall(text) == []
    assert "after conditioning on age" in text and "survive" not in text.lower()
    assert re.search(r"mean beta is about 0 by construction and an observed beta outside the null band is expected", text)
    assert "precision diagnostic" in text and "outside null" not in text  # IN-01
    assert "no test is offered" in text and "first-order approximation" not in text and not re.search(r"p = ", text)  # WR-01
    assert "AGE_EDGES_DAYS = (30, 90, 180, 365)" in text and "enters the pool at its first child's second" in text
    assert json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"] in text
    assert re.search(rf"{N_BOOT} two-way bootstrap replicates per row", text) and re.search(rf"{N_NULL} null draws per row", text)
    assert "final (provisional: False)" in text
    for version in VERSIONS:
        frame = frame_of(f"kernel_age_fits_{version}.csv")
        for series in SERIES:
            share = format(float(fits_row(frame, "pooled", series, "conditioned").edge_use_share), ".1%")
            assert any(share in line and "edge-use share" in line.lower() and version in line and f"series {series}" in line
                       for line in text.splitlines()), (version, series, share)
    assert committed("kernel_age_pi_k.png")[:8] == b"\x89PNG\r\n\x1a\n"
