"""Tests for the official-versus-community stage rq2_growth/kernel_official.py on the generated four-family dataset (KERN-05, D-07, D-11,
D-12, SC4 / D-15), plan 05-08.

The module fixture builds the dataset of tests/kernel_fixture.py (official roots of the four organisations with children inside their
first 7 and 30 days, community arrivals, a swarm hub, quantised copies, merges), freezes an official list for it and runs the stage
twice in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a
temporary folder: 12 main-run replicates and 10 launch-run replicates (the two counts differ so the per-run rule is visible), run 1
with one worker and run 2 with two. The tests read the written files: the exact file names and byte identity, the row grid (main,
launch_7d and launch_30d runs by series and group), the launch clip (hits removed share), the official counts, the rows without a fit,
the joint official-versus-community tests, the edge-use share of every table and the wording of the note. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_kernel_official.py
The data-marked guards of the committed results are at the end of the file (added with the real run, plan 05-08 task 2).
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
STAGE = ROOT / "rq2_growth" / "kernel_official.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = tuple("base:" + label for label, _, _ in kernel_fixture.SEEDS)
GROUPS = FAMILIES + ("pooled",) + BASES
RUNS = ("main", "launch_7d", "launch_30d")
SKIP_DAYS = {"main": "0", "launch_7d": "7", "launch_30d": "30"}
SERIES_OF_RUN = {"main": ("all", "community", "official"), "launch_7d": ("all", "official"), "launch_30d": ("all", "official")}
EXPECTED_OUTPUTS = tuple(sorted([f"kernel_official_{v}.csv" for v in VERSIONS]
                                + ["kernel_official_tests.csv", "kernel_official_pi_k.png", "numbers_kernel_official.csv",
                                   "kernel_official.md"]))
PARAM_COLUMNS = [
    "version", "group", "series", "fit", "window", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "pi0", "pi0_lo", "pi0_hi",
    "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit", "thin_event_share",
    "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "n_boot", "n_boot_failed", "n_boot_unconverged",
    "ci_type", "beta_mean_boot", "beta_sd_boot", "point_outside_iqr", "lr_naive", "p_naive", "deff_beta", "lr_adj", "p_adj",
    "window_start", "window_end", "dates", "official_md5", "supplement_md5", "provisional", "is_primary"]
EXPECTED_COLUMNS = PARAM_COLUMNS + ["run", "skip_days", "hits_removed_share"]
TESTS_COLUMNS = ["version", "test", "groups", "df", "lr_naive", "p_naive", "delta", "delta_spread", "lr_adj", "p_adj",
                 "wald_boot", "p_wald", "verdict_split", "p_ratio", "note", "n_boot", "n_boot_failed", "n_boot_unconverged", "point_converged",
                 "n_hits", "n_edges_pool", "edge_use_share", "verdict"]
TEST_KINDS = ("official_vs_community_beta", "official_vs_community_a")
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
REPS, REPS_SENS = 12, 10
ORG = {"Llama": "meta-llama", "Mistral": "mistralai", "Qwen": "Qwen", "Gemma": "google"}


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


def number(runs, version, group, series, name):
    numbers = table(runs, "numbers_kernel_official")
    rows = numbers[(numbers.version == version) & (numbers.family == group) & (numbers.series == series) & (numbers.name == name)]
    assert len(rows) == 1, (version, group, series, name, len(rows))
    return rows.value.iloc[0]


def row_of(frame, run_name, group, series):
    rows = frame[(frame.run == run_name) & (frame.group == group) & (frame.series == series)]
    assert len(rows) == 1, (run_name, group, series, len(rows))
    return rows.iloc[0]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, run the stage twice. Keeps results only: each test asserts for itself."""
    base = tmp_path_factory.mktemp("kernel_official")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    args = ("--official", official_csv, "--reps", REPS, "--reps-sens", REPS_SENS, "--provisional")
    res1, res2 = base / "res1", base / "res2"
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, official_csv=official_csv, first=first,
                           second=second, res1=res1, res2=res2, elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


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
    assert (runs.res1 / "rq2" / "kernel_official_pi_k.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_row_grid(runs):
    """Main run: official, community and all for every group; launch runs: all and official only (no community row); D-07 counts."""
    for version in VERSIONS:
        frame = table(runs, f"kernel_official_{version}")
        assert list(frame.columns) == EXPECTED_COLUMNS
        assert (frame.version == version).all() and set(frame.fit) == {"headline"} and set(frame.is_primary) == {"False"}
        got = list(zip(frame.run, frame.group, frame.series))
        want = [(r, g, s) for g in GROUPS for s in ("all", "community", "official") for r in RUNS if s in SERIES_OF_RUN[r]]
        assert got == want, version  # the fixed order: group, series, run
        assert len(got) == 9 * 3 + 9 * 2 * 2 == 63
        assert not ((frame.run != "main") & (frame.series == "community")).any()  # the community series is not rerun
        for run_name in RUNS:
            sub = frame[frame.run == run_name]
            assert set(sub.skip_days) == {SKIP_DAYS[run_name]}
            assert set(sub.n_boot) == {str(REPS if run_name == "main" else REPS_SENS)}, (version, run_name)  # D-07
        main = frame[frame.run == "main"]
        assert set(main.hits_removed_share) == {"0"}
        windows = frame.groupby("group").window.agg(set)
        for group in FAMILIES + ("pooled",):
            assert windows[group] == {"family"}
        for group in BASES:
            assert windows[group] == {"base_25m"}
        assert set(frame.provisional) == {"True"}


def test_launch_runs(runs):
    """D-11: the launch clip removes hits of the official series only; the 30-day run removes at least what the 7-day run does."""
    launched = 12  # official parents with children on days 1, 3 and 16 of their own first month (kernel_fixture)
    for version in VERSIONS:
        frame = table(runs, f"kernel_official_{version}")
        main = row_of(frame, "main", "pooled", "official")
        l7, l30 = (row_of(frame, f"launch_{d}d", "pooled", "official") for d in (7, 30))
        assert int(l7.n_hits) <= int(main.n_hits) and int(l30.n_hits) <= int(l7.n_hits)
        s7, s30 = float(l7.hits_removed_share), float(l30.hits_removed_share)
        assert 0 < s7 <= s30 <= 1, (version, s7, s30)
        ev = {run_name: int(float(number(runs, version, "pooled", "official", f"{run_name}_events"))) for run_name in RUNS}
        assert ev["main"] - ev["launch_7d"] >= 2 * launched and ev["main"] - ev["launch_30d"] >= 3 * launched, (version, ev)
        assert float(l7.hits_removed_share) == pytest.approx(1 - ev["launch_7d"] / ev["main"], rel=1e-6)
        # only official nodes are clipped: every removed hit of the all series is a removed hit of the official series
        ev_all = {run_name: int(float(number(runs, version, "pooled", "all", f"{run_name}_events"))) for run_name in RUNS}
        for run_name in ("launch_7d", "launch_30d"):
            assert ev_all["main"] - ev_all[run_name] == ev["main"] - ev[run_name], (version, run_name)
        # the exposure of the community series is untouched: its pool is the same, the all row's pool is unchanged by the clip
        assert row_of(frame, "launch_7d", "pooled", "all").n_edges_pool == row_of(frame, "main", "pooled", "all").n_edges_pool
        main_pool = {s: int(row_of(frame, "main", "pooled", s).n_edges_pool) for s in ("all", "community", "official")}
        assert main_pool["official"] + main_pool["community"] == main_pool["all"]


def test_official_union_counts(runs):
    """A node official in any family is official once in the pooled series; the counts equal those of the dataset itself."""
    nodes = pd.read_csv(runs.data / "nodes.csv", dtype=str, keep_default_na=False)
    families = nodes.families.str.split(";")
    official = {family: set(nodes.id[[family in names and a == ORG[family] for names, a in zip(families, nodes.author)]])
                for family in FAMILIES}
    dropped = {"full": set(), "no_swarm": set(runs.expected["swarm_ids"]), "quant_collapsed": set(runs.expected["quant_ids"])}
    for version in VERSIONS:
        kept = {family: ids - dropped[version] for family, ids in official.items()}
        for family in FAMILIES:
            assert number(runs, version, family, "", "n_official_nodes") == str(len(kept[family])), (version, family)
        union = set().union(*kept.values())
        assert number(runs, version, "pooled", "", "n_official_nodes") == str(len(union)), version
    assert {f: number(runs, "full", f, "", "n_official_nodes") for f in FAMILIES} == {
        f: str(n) for f, n in runs.expected["official_by_family"].items()}


def test_na_rows(runs):
    """A row without a fit is written with empty a and beta and the reason in fit_note, never dropped; the note lists it as n/a."""
    text = (runs.res1 / "rq2" / "kernel_official.md").read_text(encoding="utf-8")
    seen_na = seen_fit = False
    reasons = set()
    for version in VERSIONS:
        frame = table(runs, f"kernel_official_{version}")
        for _, row in frame.iterrows():
            if row.fit_note:
                seen_na = True
                reasons.add(row.fit_note)
                assert row.a == "" and row.beta == "" and row.converged == "False" and row.a_at_bound == "False", row.to_dict()
            else:
                seen_fit = True
                assert np.isfinite(float(row.a)) and np.isfinite(float(row.beta)), row.to_dict()
        official = frame[(frame.run == "main") & (frame.series == "official")]
        assert (official.fit_note != "").any()  # the fixture's official parents are too few for a fit
    assert seen_na and seen_fit and reasons
    assert "n/a" in text
    for reason in reasons:
        assert reason in text, reason


def test_joint_tests(runs):
    """D-12: per version the pairs official_vs_community_beta and _a with df 1; the verdict is read from the adjusted p only."""
    tests = table(runs, "kernel_official_tests")
    assert list(tests.columns) == TESTS_COLUMNS
    assert list(zip(tests.version, tests.test)) == [(v, k) for v in VERSIONS for k in TEST_KINDS]
    assert set(tests.df) == {"1"} and set(tests.groups) == {"official;community"}
    for _, row in tests.iterrows():
        assert row.verdict in ("differ", "no detected difference", "not tested")
        assert row.point_converged in ("True", "False")
        if row.p_adj == "":
            assert row.verdict == "not tested" and row.lr_adj == "" and row.note != ""  # the reason is stated
        else:
            assert row.point_converged == "True"  # WR-04
            assert row.n_boot == str(REPS)
            assert row.verdict == ("differ" if float(row.p_adj) < 0.05 else "no detected difference")


def test_joint_rows_computed():
    """The row builder on a net where both groups fit: df 1, naive and adjusted values, the verdict from p_adj only, the summed edge
    use; and the not-tested rows when one series cannot be fitted."""
    import kernel_families as families
    import kernel_official as stage
    from test_joint_fit import group_rows, shared_uploader_net
    net, group = shared_uploader_net(3, n_groups=2, per_group=40)
    ctx, rds = group_rows(net, group, 2)
    rows = stage.joint_rows_official("full", ctx, rds, 30)
    assert [r["test"] for r in rows] == list(TEST_KINDS)
    hits, pool = sum(rd["n_hits"] for rd in rds), sum(rd["n_edges_pool"] for rd in rds)
    for row in rows:
        assert set(row) == set(TESTS_COLUMNS)
        assert (row["version"], row["groups"], row["df"]) == ("full", "official;community", 1)
        assert (row["n_hits"], row["n_edges_pool"]) == (hits, pool)
        assert row["edge_use_share"] == pytest.approx(hits / pool)
        assert row["n_boot"] == 30 and 0 <= row["n_boot_failed"] < 30 and 0 <= row["n_boot_unconverged"] <= 30
        assert row["delta"] > 0 and row["lr_adj"] == pytest.approx(row["lr_naive"] / row["delta"])
        assert row["delta_spread"] == pytest.approx(1.0)  # one degree of freedom: a single eigenvalue (WR-06)
        assert 0 <= row["p_adj"] <= 1 and 0 <= row["p_naive"] <= 1 and np.isfinite(row["wald_boot"])
        assert row["verdict"] == ("differ" if row["p_adj"] < 0.05 else "no detected difference") and row["point_converged"] is True
        assert row["verdict_split"] == families.is_verdict_split(row["p_adj"], row["p_wald"])
        assert row["p_ratio"] == families.p_ratio(row["p_adj"], row["p_wald"]) and row["p_ratio"] >= 1.0
    broken = [dict(rd) for rd in rds]
    broken[0]["fit_note"] = "no hits"
    for row in stage.joint_rows_official("full", ctx, broken, 30):
        assert row["verdict"] == "not tested" and "no hits" in row["note"] and row["df"] == 1 and row["point_converged"] is False
        assert np.isnan(row["lr_adj"]) and np.isnan(row["p_adj"]) and np.isnan(row["lr_naive"])
        assert (row["n_hits"], row["n_edges_pool"]) == (hits, pool)


def test_joint_rows_not_converged_point_fit_is_not_tested(monkeypatch):
    """WR-04: a point fit that did not converge makes the official-versus-community test 'not tested', whatever its p."""
    import kernel_official as stage
    from rq2lib import bootstrap
    from test_joint_fit import group_rows, shared_uploader_net
    net, group = shared_uploader_net(3, n_groups=2, per_group=40)
    ctx, rds = group_rows(net, group, 2)
    real = bootstrap.joint_test
    monkeypatch.setattr(bootstrap, "joint_test", lambda *a, **k: {**real(*a, **k), "point_converged": False,
                                                                   "point_converged_beta": False, "point_converged_a": False})
    for row in stage.joint_rows_official("full", ctx, rds, 10):
        assert row["point_converged"] is False and row["verdict"] == "not tested" and np.isnan(row["p_adj"])
        assert np.isfinite(row["lr_naive"]) and "did not converge" in row["note"]


def test_edge_use_share(runs):
    """SC4, D-15: every row has n_edges_pool and edge_use_share = n_hits / n_edges_pool; a launch row's share is at most the main
    row's; the joint tests carry the summed share of the pooled official and community main rows; the numbers file quotes it."""
    tests = table(runs, "kernel_official_tests")
    numbers = table(runs, "numbers_kernel_official")
    for version in VERSIONS:
        frame = table(runs, f"kernel_official_{version}")
        for _, row in frame[frame.n_edges_pool.astype(int) > 0].iterrows():
            assert row.edge_use_share != "", row.to_dict()
            share = float(row.edge_use_share)
            assert share == pytest.approx(int(row.n_hits) / int(row.n_edges_pool), rel=1e-7)
            assert (0 < share <= 1) if int(row.n_hits) > 0 else share == 0
        main = frame[frame.run == "main"].set_index(["group", "series"]).edge_use_share.astype(float)
        for _, row in frame[frame.run != "main"].iterrows():
            assert float(row.edge_use_share) <= main[(row.group, row.series)] + 1e-12, row.to_dict()
        official, community = (row_of(frame, "main", "pooled", s) for s in ("official", "community"))
        hits, pool = int(official.n_hits) + int(community.n_hits), int(official.n_edges_pool) + int(community.n_edges_pool)
        for _, row in tests[tests.version == version].iterrows():
            assert (int(row.n_hits), int(row.n_edges_pool)) == (hits, pool)
            assert float(row.edge_use_share) == pytest.approx(hits / pool, rel=1e-7)
        sub = numbers[(numbers.version == version) & numbers.name.str.endswith("_beta")]
        assert len(sub) > 0
        for _, row in sub.iterrows():
            prefix = row["name"][:-len("beta")]
            share = numbers[(numbers.version == version) & (numbers.family == row.family) & (numbers.series == row.series)
                            & (numbers["name"] == prefix + "edge_use_share")]
            assert len(share) == 1 and share.value.iloc[0] != "", (version, row.family, row.series, prefix)


def numbers_of_bases(runs):
    """The official nodes of every base pool of every version, from the numbers file (ints)."""
    numbers = table(runs, "numbers_kernel_official")
    rows = numbers[numbers.family.str.startswith("base:") & (numbers["name"] == "n_official_nodes")]
    assert len(rows) == 4 * len(VERSIONS)
    return [int(v) for v in rows.value]


def test_note_wording(runs):
    """The D-11 reading of 'root', the md5, the replicate counts per run, the pooled edge-use shares, the D-07 reading, the rule that
    only the joint test supports a difference statement, and none of the whole words of the wording rule."""
    text = (runs.res1 / "rq2" / "kernel_official.md").read_text(encoding="utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    assert "each official node's release" in text and "generation 1" in text and "KERN-05" in text
    assert "Qwen2.5-7B-Instruct" in text and "Llama-3.1-8B-Instruct" in text
    md5 = (runs.official_csv.parent / "official_list.provenance.json").read_text(encoding="utf-8")
    csv_md5 = re.search(r'"csv_md5":\s*"([0-9a-f]{32})"', md5).group(1)
    assert csv_md5 in text
    assert re.search(rf"main run[^.]*\b{REPS} bootstrap replicates", text)
    assert re.search(rf"launch runs[^.]*\b{REPS_SENS} bootstrap replicates", text)
    assert "does not name the official series" in text and "no row is reclassified" in text
    assert "only the joint test supports a difference statement" in text
    assert "provisional" in text
    base_counts = numbers_of_bases(runs)  # UAT test 6: why the base official series has no fit, with the counted range
    assert f"({min(base_counts)} to {max(base_counts)} official nodes per base," in text or f"({min(base_counts)} official nodes per base," in text
    assert "The official-versus-community comparison is therefore made per family and pooled, not per base." in text
    assert "delta spread" not in text and "delta_spread" not in text  # one degree of freedom: the spread is always 1 (IN-01)
    for version in VERSIONS:
        frame = table(runs, f"kernel_official_{version}")
        for series in ("official", "community"):
            share = format(float(row_of(frame, "main", "pooled", series).edge_use_share), ".1%")
            assert any(share in line and "edge-use share" in line.lower() and version in line and series in line
                       for line in text.splitlines()), (version, series, share)
    for version in VERSIONS:
        assert version in text
    assert "mirror" not in text.lower() or "mirrors stay community" in text


def test_stage_never_widens_the_official_list():
    """P2 D-09 (T-05-21): the frozen flag only; the stage source never reads the mirror column and never edits the list."""
    source = STAGE.read_text(encoding="utf-8") if STAGE.exists() else ""
    assert source, "kernel_official.py is missing"
    assert '"mirror_of"]' not in source and "['mirror_of']" not in source
    assert "official.read_official(" in source and "groups.official_flags(" in source and "write_official" not in source


def test_partial_needs_provisional(runs, tmp_path):
    """D-07: a partial run or fewer replicates than the defaults without --provisional exit 2 before anything is loaded or written."""
    for extra in (("--groups", "pooled"), ("--reps", REPS), ("--reps-sens", REPS_SENS)):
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
    done = run(STAGE, "--official", external / "official_list.csv", "--reps", REPS, "--reps-sens", REPS_SENS, "--provisional",
               data=runs.data, results=results, cwd=runs.elsewhere)
    assert done.returncode == 1 and "error:" in done.stderr and "md5" in done.stderr
    assert not any(p.is_file() for p in results.rglob("*"))


# ---------------------------------------------------------------- committed real results (marked data)
OFFICIAL_SIDECAR = ROOT / "rq2_growth" / "external" / "official_list.provenance.json"
SUPPLEMENT_SIDECAR = ROOT / "data_supplement" / "date_supplement.provenance.json"
OFFICIAL_ON_FULL = {"Llama": "61", "Mistral": "81", "Qwen": "405", "Gemma": "99"}  # official nodes per family on the full net
N_BOOT, N_BOOT_SENS = "1000", "200"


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
def test_committed_official_tables():
    """The committed official-split tables: the row grid, md5 stamps, replicate counts per run (D-07), final rows, the edge-use share
    rules of SC4 / D-15, the joint tests, and the official counts of the frozen list."""
    import json
    official = json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    supplement = json.loads(SUPPLEMENT_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    tests, numbers = frame_of("kernel_official_tests.csv"), frame_of("numbers_kernel_official.csv")
    assert list(tests.columns) == TESTS_COLUMNS and len(tests) == 6
    assert list(zip(tests.version, tests.test)) == [(v, k) for v in VERSIONS for k in TEST_KINDS]
    assert set(tests.df) == {"1"}
    for _, row in tests.iterrows():
        assert row.verdict in ("differ", "no detected difference", "not tested")
        if row.p_adj == "":
            assert row.verdict == "not tested" and row.note != ""
        else:
            assert row.n_boot == N_BOOT
            assert row.verdict == ("differ" if float(row.p_adj) < 0.05 else "no detected difference")
    for version in VERSIONS:
        frame = frame_of(f"kernel_official_{version}.csv")
        assert list(frame.columns) == EXPECTED_COLUMNS and (frame.version == version).all()
        want = [(r, g, s) for g in GROUPS for s in ("all", "community", "official") for r in RUNS if s in SERIES_OF_RUN[r]]
        assert list(zip(frame.run, frame.group, frame.series)) == want
        assert set(frame.provisional) == {"False"} and set(frame.is_primary) == {"False"}
        assert set(frame.official_md5) == {official} and set(frame.supplement_md5) == {supplement}
        assert set(frame.n_boot[frame.run == "main"]) == {N_BOOT}  # official, community and all rows alike (D-07)
        assert set(frame.n_boot[frame.run != "main"]) == {N_BOOT_SENS}
        assert set(frame.skip_days[frame.run == "launch_7d"]) == {"7"} and set(frame.skip_days[frame.run == "launch_30d"]) == {"30"}
        # SC4, D-15: edge_use_share = n_hits / n_edges_pool wherever there is a pool; a launch row's share is at most the main row's
        pool = frame.n_edges_pool.astype(float)
        use = pool > 0
        assert use.all() and (frame.edge_use_share != "").all()
        assert np.allclose(frame.edge_use_share.astype(float), frame.n_hits.astype(float) / pool, rtol=1e-7)
        main = frame[frame.run == "main"].set_index(["group", "series"]).edge_use_share.astype(float)
        for _, row in frame[frame.run != "main"].iterrows():
            assert float(row.edge_use_share) <= main[(row.group, row.series)] + 1e-12
            assert 0 <= float(row.hits_removed_share) <= 1
        off, com, allp = (row_of(frame, "main", "pooled", s) for s in ("official", "community", "all"))
        assert int(off.n_edges_pool) + int(com.n_edges_pool) == int(allp.n_edges_pool)
        notes = frame.fit_note[frame.fit_note != ""]  # both sides on the noted rows: | aligns on the index
        assert (notes.isin(["no hits", "no hit in the class of k = 1", "fewer than 5 non-thin classes"])
                | notes.str.startswith("no non-thin class (every class has fewer than ")).all()
        thin = frame[frame.fit_note.str.startswith("no non-thin class")]  # WR-01: all-thin rows have no estimate, so no hit is used
        assert (thin.n_hits.astype(int) == 0).all() and (thin.edge_use_share.astype(float) == 0).all()
        assert (frame.a[frame.fit_note != ""] == "").all() and (frame.beta[frame.fit_note != ""] == "").all()
        for series in ("official", "community"):  # the pooled series carry the KERN-05 comparison and must be fitted
            assert row_of(frame, "main", "pooled", series).fit_note == "", (version, series)
        hits, edges = int(off.n_hits) + int(com.n_hits), int(off.n_edges_pool) + int(com.n_edges_pool)
        for _, row in tests[tests.version == version].iterrows():
            assert (int(row.n_hits), int(row.n_edges_pool)) == (hits, edges)
            assert float(row.edge_use_share) == pytest.approx(hits / edges, rel=1e-7)
        sub = numbers[(numbers.version == version) & numbers.name.str.endswith("_beta") & (numbers.value != "")]
        assert len(sub) > 0
        for _, row in sub.iterrows():
            share = numbers[(numbers.version == version) & (numbers.family == row.family) & (numbers.series == row.series)
                            & (numbers["name"] == row["name"][:-4] + "edge_use_share")]
            assert len(share) == 1 and share.value.iloc[0] != ""
    full_counts = {f: numbers[(numbers.version == "full") & (numbers.family == f) & (numbers.name == "n_official_nodes")].value.iloc[0]
                   for f in FAMILIES}
    assert full_counts == OFFICIAL_ON_FULL
    assert numbers[(numbers.version == "") & (numbers.name == "official_md5")].value.iloc[0] == official
    assert numbers[(numbers.version == "") & (numbers.name == "provisional")].value.iloc[0] == "False"


@pytest.mark.data
def test_committed_official_note():
    """The committed note: the D-11 reading of 'root', the replicate counts per run, the pooled edge-use shares, the rule that only the
    joint test supports a difference statement, and none of the whole words of the wording rule; the figure is committed."""
    import json
    text = committed("kernel_official.md").decode("utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert FORBIDDEN.findall(text) == []
    assert "each official node's release" in text and "generation 1" in text and "KERN-05" in text
    assert json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"] in text
    assert re.search(rf"main run[^.]*\b{N_BOOT} bootstrap replicates", text)
    assert re.search(rf"launch runs[^.]*\b{N_BOOT_SENS} bootstrap replicates", text)
    assert "does not name the official series" in text and "only the joint test supports a difference statement" in text
    assert "final (provisional: False)" in text
    numbers = frame_of("numbers_kernel_official.csv")  # UAT test 6: the base official series has no fit, with the counted range
    base = numbers[numbers.family.str.startswith("base:") & (numbers["name"] == "n_official_nodes")].value.astype(int)
    assert len(base) == 4 * len(VERSIONS)
    assert f"({base.min()} to {base.max()} official nodes per base," in text and "empty by construction" in text
    assert "The official-versus-community comparison is therefore made per family and pooled, not per base." in text
    for version in VERSIONS:
        frame = frame_of(f"kernel_official_{version}.csv")
        for series in ("official", "community"):
            share = format(float(row_of(frame, "main", "pooled", series).edge_use_share), ".1%")
            assert any(share in line and "edge-use share" in line.lower() and version in line and series in line
                       for line in text.splitlines()), (version, series, share)
    assert committed("kernel_official_pi_k.png")[:8] == b"\x89PNG\r\n\x1a\n"
