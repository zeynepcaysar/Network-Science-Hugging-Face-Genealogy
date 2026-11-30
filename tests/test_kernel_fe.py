"""Tests for the within-node stage rq2_growth/kernel_fe.py on the generated four-family dataset (KERN-07, D-14, SC4 / D-15), plan 05-10.

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds, a swarm hub, quantised copies,
merges, delayed parents), freezes an official list for it and runs the stage twice in subprocesses from a folder that is neither the
repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder: 2 simulated seeds per rule, run 1 with
one worker and run 2 with two. The tests read the written files: the exact file names and byte identity (the output must not depend
on the number of worker processes), the row grid of the real table (pooled, the four families and the four bases x all parents and
community x three versions) and of the simulated table (3 versions x 2 rules x 2 seeds x 2 series), the edge-use share of both tables
(SC4 / D-15) against counts computed here from the data, one simulated row reproduced from its labelled stream, the numbers file and
the wording of the note. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_fe.py
The data-marked guards of the committed results are at the end of the file (added with the real run, plan 05-10 task 3).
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
STAGE = ROOT / "rq2_growth" / "kernel_fe.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
GROUPS = FAMILIES + ("pooled",) + BASES
SERIES = ("all", "community")
RULES = ("M1", "M2")
EXPECTED_OUTPUTS = tuple(sorted(["kernel_fe.csv", "kernel_fe_sim.csv", "kernel_fe_beta.png", "numbers_kernel_fe.csv", "kernel_fe.md"]))
FE_COLUMNS = ["version", "group", "series", "window", "fe_a", "fe_beta", "fe_loglik", "a_at_bound", "beta_at_bound", "a_weak",
              "converged", "n_nodes", "n_hits", "n_edges_pool", "edge_use_share", "pooled_beta", "pooled_edge_use_share", "k_trunc",
              "q_in_m1", "q_in_m2", "fit_note", "pooled_fit_note", "official_md5", "provisional"]
SIM_COLUMNS = ["version", "rule", "seed", "series", "fe_a", "fe_beta", "a_at_bound", "beta_at_bound", "a_weak", "converged", "n_nodes",
               "n_hits", "n_edges_pool", "edge_use_share", "pooled_beta", "fit_note"]
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
SEEDS = 2
FE_MIN_HITS = 10  # written here, not imported from fekernel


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


def num(text):
    return float(text) if text != "" else float("nan")


def expected_counts(data, official_csv, version):
    """{(group, series): (n_nodes, n_hits, n_edges_pool, trunc_n_hits)} computed here from the data: the FE-selected nodes and hits
    (fekernel.fe_data on the pooled net context) and the hits of the truncated headline row (bootstrap.row_data), with the window
    and masks of the headline stage (window from the full pooled net, date supplement, base_25m month masks)."""
    import load
    from rq2lib import bootstrap, events, exposure, fekernel, groups, official, params
    saved = load.DATA
    load.DATA = Path(data)
    try:
        start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
        net = load.load_net(version, families=params.FAMILIES)
        months, bounds = exposure.month_bounds(start, end)
        rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
        ctx = bootstrap.net_context(net, rep, bounds, months, version, "pooled4")
        flags = groups.official_flags(net, official.read_official(official_csv)[0])
        units = [(f, groups.family_mask(net, f), None) for f in FAMILIES] + [("pooled", None, None)]
        masks = groups.base_masks(net)
        for pair in groups.BASE_PAIRS:
            span = groups.base_window(rep["entry_sec"], net, pair, (start, end))["base_25m"]
            units.append(("base:" + pair[0], masks[pair[0]], groups.month_mask(months, bounds, *span)))
        out = {}
        for group, base_mask, month_mask in units:
            for series in SERIES:
                mask = groups.series_mask(flags, series, base_mask)
                mask = None if mask is None or bool(np.all(mask)) else mask
                fd = fekernel.fe_data(ctx, node_mask=mask, month_mask=month_mask)
                rd = bootstrap.row_data(ctx, truncate=True, node_mask=mask, month_mask=month_mask, k_min=0)
                out[(group, series)] = (fd["n_nodes"], fd["n_hits"], rd["n_edges_pool"], rd["n_hits"])
        return out
    finally:
        load.DATA = saved


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the stage twice and compute the expected counts. Keeps results only."""
    base = tmp_path_factory.mktemp("kernel_fe")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    args = ("--official", official_csv, "--n-seeds", SEEDS, "--provisional")
    res1, res2 = base / "res1", base / "res2"
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    counts = {v: expected_counts(data, official_csv, v) for v in VERSIONS} if first.returncode == 0 else {}
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, official_csv=official_csv, first=first,
                           second=second, res1=res1, res2=res2, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS),
                           counts=counts)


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
    assert (runs.res1 / "rq2" / "kernel_fe_beta.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_fe_rows(runs):
    """Per version a row for pooled, each family and each base (window base_25m) x series all and community; empty estimates only
    where no node qualifies; pooled_beta where the truncated fit qualifies; q_in_m1 and q_in_m2 on pooled rows only, in [0, 1]."""
    frame = table(runs, "kernel_fe")
    assert list(frame.columns) == FE_COLUMNS
    assert list(zip(frame.version, frame.group, frame.series)) == [(v, g, s) for v in VERSIONS for g in GROUPS for s in SERIES]
    assert set(frame.provisional) == {"True"} and len(set(frame.official_md5)) == 1
    window = frame.window[frame.group.str.startswith("base:")]
    assert set(window) == {"base_25m"} and set(frame.window[~frame.group.str.startswith("base:")]) == {"family"}
    seen_fit = False
    for _, row in frame.iterrows():
        n_nodes, n_hits = int(row.n_nodes), int(row.n_hits)
        want_nodes = runs.counts[row.version][(row.group, row.series)][0]
        assert n_nodes == want_nodes, (row.version, row.group, row.series)
        if n_nodes == 0:
            assert n_hits == 0 and row.fe_a == "" and row.fe_beta == "" and row.fe_loglik == "" and row.fit_note
            assert row.converged == "False" and row.a_at_bound == "False" and row.beta_at_bound == "False" and row.a_weak == "False"
        else:
            seen_fit = True
            assert n_hits >= n_nodes * FE_MIN_HITS and row.fit_note in ("", "not identified: no selected node has more than one piece")
            if row.fit_note == "":
                assert np.isfinite(num(row.fe_a)) and np.isfinite(num(row.fe_beta)) and np.isfinite(num(row.fe_loglik))
                assert row.beta_at_bound == str(abs(num(row.fe_beta) + 1) < 1e-8 or abs(num(row.fe_beta) - 4) < 1e-8)
                assert row.a_weak == str(num(row.fe_a) > 100.0)
        if row.pooled_fit_note == "":
            assert np.isfinite(num(row.pooled_beta)) and row.k_trunc != ""
        else:
            assert row.pooled_beta == ""
        if row.group == "pooled":
            for column in ("q_in_m1", "q_in_m2"):
                if row.fe_beta != "":
                    assert 0.0 <= float(getattr(row, column)) <= 1.0, (row.version, row.series, column)
                else:
                    assert getattr(row, column) == ""
        else:
            assert row.q_in_m1 == "" and row.q_in_m2 == ""
    assert seen_fit  # at least one row has qualifying nodes and a fit (rows that cannot be fitted are kept, never dropped)


def test_sim_rows(runs):
    """3 versions x 2 rules x 2 seeds x 2 series rows; one row reproduces from its labelled stream (the same seed gives the same beta)."""
    frame = table(runs, "kernel_fe_sim")
    assert list(frame.columns) == SIM_COLUMNS
    want = [(v, r, str(s), series) for v in VERSIONS for r in RULES for s in range(1, SEEDS + 1) for series in SERIES]
    assert list(zip(frame.version, frame.rule, frame.seed, frame.series)) == want
    assert len(frame) == 3 * 2 * SEEDS * 2
    assert (frame.n_nodes.astype(int) >= 0).all() and (frame.fit_note[frame.n_nodes.astype(int) == 0] != "").all()
    fitted = frame[frame.fit_note == ""]
    assert len(fitted) > 0 and fitted.fe_beta.map(num).map(np.isfinite).all()
    # reproduce full / M1 / seed 1 / all from the stream label ('kernel_fe', 'full', 'M1', 1), computed here with the library
    import load
    from rq2lib import bootstrap, events, exposure, fekernel, groups, params
    saved = load.DATA
    load.DATA = Path(runs.data)
    try:
        schedule = load.arrivals_like(load.load_net("full", families=params.FAMILIES))
        sim = load.simulate(schedule, "M1", a=1.0, seed=("kernel_fe", "full", "M1", 1))
        start, end = events.family_window(sim)
        months, bounds = exposure.month_bounds(start, end)
        ctx = bootstrap.net_context(sim, events.replay(sim, start, end), bounds, months, "full", "x")
        fit = fekernel.fit_fe(fekernel.fe_data(ctx))
    finally:
        load.DATA = saved
    row = frame[(frame.version == "full") & (frame.rule == "M1") & (frame.seed == "1") & (frame.series == "all")].iloc[0]
    assert int(row.n_nodes) == fit["n_nodes"] and int(row.n_hits) == fit["n_hits"]
    assert fit["fit_note"] == "", fit["fit_note"]  # a fit that could not be made must not let the comparison pass silently (IN-11)
    assert num(row.fe_beta) == pytest.approx(fit["beta"], rel=1e-7)


def test_edge_use_share(runs):
    """SC4, D-15: n_edges_pool and edge_use_share on every real and simulated row; the real share is n_hits / n_edges_pool (0 when no node
    qualifies), pooled_edge_use_share is row_data's n_hits / n_edges_pool of the truncated row; the numbers file quotes both."""
    real, sim = table(runs, "kernel_fe"), table(runs, "kernel_fe_sim")
    numbers = table(runs, "numbers_kernel_fe")
    for _, row in real.iterrows():
        n_nodes, n_hits, pool, trunc_hits = runs.counts[row.version][(row.group, row.series)]
        assert int(row.n_edges_pool) == pool and int(row.n_hits) == n_hits
        if pool > 0:
            assert row.edge_use_share != "" and 0 <= float(row.edge_use_share) <= 1
            assert float(row.edge_use_share) == pytest.approx(n_hits / pool, rel=1e-7, abs=1e-12)
            assert float(row.pooled_edge_use_share) == pytest.approx(trunc_hits / pool, rel=1e-7, abs=1e-12)
    assert (sim.n_edges_pool != "").all() and (sim.edge_use_share != "").all()
    assert sim.edge_use_share.astype(float).between(0, 1).all()
    assert np.allclose(sim.edge_use_share.astype(float), sim.n_hits.astype(float) / sim.n_edges_pool.astype(float), rtol=1e-7, atol=1e-12)
    for version in VERSIONS:
        for series in SERIES:
            quoted = numbers[(numbers.version == version) & (numbers.family == "pooled") & (numbers.series == series)
                             & (numbers["name"] == "edge_use_share")]
            row = real[(real.version == version) & (real.group == "pooled") & (real.series == series)].iloc[0]
            assert len(quoted) == 1 and float(quoted.value.iloc[0]) == pytest.approx(num(row.edge_use_share), rel=1e-7, abs=1e-12)
            pooled = numbers[(numbers.version == version) & (numbers.family == "pooled") & (numbers.series == series)
                             & (numbers["name"] == "pooled_edge_use_share")]
            assert len(pooled) == 1 and float(pooled.value.iloc[0]) == pytest.approx(num(row.pooled_edge_use_share), rel=1e-7, abs=1e-12)
            for rule in RULES:
                part = sim[(sim.version == version) & (sim.rule == rule) & (sim.series == series)]
                mean = numbers[(numbers.version == version) & (numbers.family == rule) & (numbers.series == series)
                               & (numbers["name"] == "edge_use_share_mean")]
                assert len(mean) == 1 and float(mean.value.iloc[0]) == pytest.approx(part.edge_use_share.astype(float).mean(), rel=1e-6)


def test_numbers_file(runs):
    """The numbers file quotes mean, sd and the 2.5 / 50 / 97.5% points of the simulated FE beta and pooled beta per version, rule and series."""
    numbers = table(runs, "numbers_kernel_fe")
    sim = table(runs, "kernel_fe_sim")
    names = {f"{col}_{stat}" for col in ("fe_beta", "pooled_beta") for stat in ("n", "mean", "sd", "p2_5", "p50", "p97_5")}
    for version in VERSIONS:
        for rule in RULES:
            for series in SERIES:
                have = set(numbers[(numbers.version == version) & (numbers.family == rule) & (numbers.series == series)].name)
                assert names <= have, (version, rule, series, names - have)
                part = sim[(sim.version == version) & (sim.rule == rule) & (sim.series == series)]
                values = part.fe_beta[part.fe_beta != ""].astype(float)
                got = numbers[(numbers.version == version) & (numbers.family == rule) & (numbers.series == series)
                              & (numbers["name"] == "fe_beta_n")].value.iloc[0]
                assert int(got) == len(values)
    assert numbers[(numbers.version == "") & (numbers["name"] == "n_sim_seeds")].value.iloc[0] == str(SEEDS)
    assert numbers[(numbers.version == "") & (numbers["name"] == "provisional")].value.iloc[0] == "True"


def test_note_wording(runs):
    """The statistic sentence with the M1 and M2 summaries and the real value's quantiles, the aging caveat, the threshold, the bases
    sentence, the real pooled edge-use shares, the simulated edge-use sentence, the 05-12 pointer, and none of the whole words
    of the wording rule (research Pitfall 1)."""
    text = (runs.res1 / "rq2" / "kernel_fe.md").read_text(encoding="utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    assert "is a statistic, not an estimate of beta" in text
    assert re.search(r"the same estimator gives .+ on networks grown with beta = 1 and no fitness, and .+ with beta = 1 and lognormal fitness", text)
    assert re.search(r"The real value .+ lies at the .+ quantile of the M1 distribution and the .+ quantile of the M2 distribution", text)
    assert "exponential aging is absorbed exactly" in text and "aging of any other shape is not absorbed" in text
    assert "at least 10 counted hits" in text and "a_weak" in text and "beta_at_bound" in text
    assert "no simulated distribution" in text and "base-model ancestry" in text
    assert "On simulated networks the edge-use share describes the simulated network, not the frozen data" in text
    assert "decided in plan 05-12" in text and "provisional" in text and "KERN-07" in text
    assert "kernel_fe_beta.png" in text
    frame = table(runs, "kernel_fe")
    for version in VERSIONS:
        assert version in text
        for series in SERIES:
            row = frame[(frame.version == version) & (frame.group == "pooled") & (frame.series == series)].iloc[0]
            share = format(num(row.edge_use_share), ".1%")
            pooled_share = format(num(row.pooled_edge_use_share), ".1%")
            assert any(share in line and pooled_share in line and "edge-use share" in line.lower() and version in line
                       and f"series {series}" in line for line in text.splitlines()), (version, series, share)
    assert "survive" not in text.lower()


def test_stage_source_rules():
    """The labelled stream, the simulate calls of both rules, the edge-use columns, no os.chdir, and no import of a stage into rq2lib."""
    source = STAGE.read_text(encoding="utf-8") if STAGE.exists() else ""
    assert source, "kernel_fe.py is missing"
    assert "load.simulate(" in source and "lognormal" in source and "load.arrivals_like(" in source
    assert "SIM_LABEL" in source and "n_edges_pool" in source and "pooled_edge_use_share" in source and "os.chdir" not in source
    import re as _re
    assert _re.search(r"^N_SIM_SEEDS = 20$", source, _re.MULTILINE)
    lib = (ROOT / "rq2_growth" / "rq2lib" / "fekernel.py").read_text(encoding="utf-8")
    assert "kernel_fe" not in lib.replace("kernel_fe.py", "")  # the library knows no stage


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a partial run or fewer seeds than the default without --provisional exit 2 before anything is written."""
    for extra in (("--groups", "pooled"), ("--versions", "full"), ("--n-seeds", SEEDS)):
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
    done = run(STAGE, "--official", external / "official_list.csv", "--n-seeds", SEEDS, "--provisional",
               data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 1 and "error:" in done.stderr and "md5" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


# ---------------------------------------------------------------- committed real results (marked data)
OFFICIAL_SIDECAR = ROOT / "rq2_growth" / "external" / "official_list.provenance.json"
N_SEEDS = 20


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
def test_committed_fe_tables():
    """The committed within-node tables: the row grids (54 real rows, 240 simulated rows), final rows, official md5, the edge-use share
    rules of SC4 / D-15, pooled_edge_use_share and pooled_beta against the committed params headline rows, and the quantiles."""
    import json
    official = json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    real, sim = frame_of("kernel_fe.csv"), frame_of("kernel_fe_sim.csv")
    assert list(real.columns) == FE_COLUMNS and list(sim.columns) == SIM_COLUMNS
    assert list(zip(real.version, real.group, real.series)) == [(v, g, s) for v in VERSIONS for g in GROUPS for s in SERIES]
    assert len(real) == 54 and len(sim) == 3 * 2 * N_SEEDS * 2 == 240
    assert list(zip(sim.version, sim.rule, sim.seed, sim.series)) == [
        (v, r, str(k), s) for v in VERSIONS for r in RULES for k in range(1, N_SEEDS + 1) for s in SERIES]
    assert set(real.official_md5) == {official} and set(real.provisional) == {"False"}
    pool = real.n_edges_pool.astype(float)
    assert (pool > 0).all() and (real.edge_use_share != "").all()
    assert np.allclose(real.edge_use_share.astype(float), real.n_hits.astype(float) / pool, rtol=1e-7, atol=1e-12)
    assert real.edge_use_share.astype(float).between(0, 1).all()
    assert (real.n_hits.astype(int) >= real.n_nodes.astype(int) * FE_MIN_HITS).all()
    empty = real.n_nodes.astype(int) == 0
    assert (real.fe_beta[empty] == "").all() and (real.fit_note[empty] != "").all() and (real.fe_beta[~empty & (real.fit_note == "")] != "").all()
    assert (sim.n_edges_pool != "").all() and (sim.edge_use_share != "").all() and sim.edge_use_share.astype(float).between(0, 1).all()
    assert np.allclose(sim.edge_use_share.astype(float), sim.n_hits.astype(float) / sim.n_edges_pool.astype(float), rtol=1e-7, atol=1e-12)
    for version in VERSIONS:
        params = frame_of(f"params_{version}.csv")
        for _, row in real[real.version == version].iterrows():
            head = params[(params.group == row.group) & (params.series == row.series) & (params.fit == "headline") & (params.window == row.window)]
            assert len(head) == 1, (version, row.group, row.series, row.window)
            head = head.iloc[0]
            assert row.n_edges_pool == head.n_edges_pool and row.k_trunc == head.k_trunc, (version, row.group, row.series)
            assert row.pooled_edge_use_share == head.edge_use_share, (version, row.group, row.series)
            assert row.pooled_beta == head.beta, (version, row.group, row.series)
            if row.group == "pooled":
                for column in ("q_in_m1", "q_in_m2"):
                    assert row.fe_beta == "" or 0.0 <= float(getattr(row, column)) <= 1.0
                for rule, column in (("M1", "q_in_m1"), ("M2", "q_in_m2")):
                    betas = sim[(sim.version == version) & (sim.rule == rule) & (sim.series == row.series) & (sim.fe_beta != "")].fe_beta.astype(float)
                    if row.fe_beta != "":
                        assert float(getattr(row, column)) == pytest.approx(float((betas <= float(row.fe_beta)).mean()), abs=1e-7)
            else:
                assert row.q_in_m1 == "" and row.q_in_m2 == ""
    numbers = frame_of("numbers_kernel_fe.csv")
    assert numbers[(numbers.version == "") & (numbers["name"] == "official_md5")].value.iloc[0] == official
    assert numbers[(numbers.version == "") & (numbers["name"] == "provisional")].value.iloc[0] == "False"
    for version in VERSIONS:
        for series in SERIES:
            assert len(numbers[(numbers.version == version) & (numbers.family == "pooled") & (numbers.series == series)
                               & (numbers["name"] == "edge_use_share")]) == 1
            for rule in RULES:
                assert len(numbers[(numbers.version == version) & (numbers.family == rule) & (numbers.series == series)
                                   & (numbers["name"] == "edge_use_share_mean")]) == 1


@pytest.mark.data
def test_committed_fe_note():
    """The committed note: the statistic sentence, the aging, threshold and bases caveats, the real pooled edge-use shares, the simulated
    edge-use sentence, the pointer to plan 05-12, no whole word of the wording rule; the figure is committed."""
    import json
    text = committed("kernel_fe.md").decode("utf-8")
    assert "\r" not in text and text.endswith("\n") and FORBIDDEN.findall(text) == []
    assert "is a statistic, not an estimate of beta" in text
    assert re.search(r"the same estimator gives .+ on networks grown with beta = 1 and no fitness, and .+ with beta = 1 and lognormal fitness", text)
    assert re.search(r"The real value .+ lies at the .+ quantile of the M1 distribution and the .+ quantile of the M2 distribution", text)
    assert "exponential aging is absorbed exactly" in text and "no simulated distribution" in text
    assert "On simulated networks the edge-use share describes the simulated network, not the frozen data" in text
    assert "decided in plan 05-12" in text and "final (provisional: False)" in text and f"{N_SEEDS} simulated networks per rule" in text
    assert json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"] in text
    frame = frame_of("kernel_fe.csv")
    for version in VERSIONS:
        for series in SERIES:
            row = frame[(frame.version == version) & (frame.group == "pooled") & (frame.series == series)].iloc[0]
            share, pooled_share = format(num(row.edge_use_share), ".1%"), format(num(row.pooled_edge_use_share), ".1%")
            assert any(share in line and pooled_share in line and "edge-use share" in line.lower() and version in line
                       and f"series {series}" in line for line in text.splitlines()), (version, series)
    assert committed("kernel_fe_beta.png")[:8] == b"\x89PNG\r\n\x1a\n"
