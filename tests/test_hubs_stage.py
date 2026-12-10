"""Tests for the hub stage rq2_growth/hubs.py on the generated four-family dataset (AGE-02; D-07, D-15), plan 07-02.

The tracer fixture builds the dataset of tests/kernel_fixture.py and runs the stage in a subprocess from a folder that is neither the
repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder (list-form arguments, no PYTHONPATH).
It runs the real-network part only (--seeds 0 --provisional: no control network, so no parameter file is needed) and reads what the
stage wrote. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_hubs_stage.py
"""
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

import hubs_fixture
import kernel_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "hubs.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
MODES = ("new", "total")
TURNOVER_COLUMNS = ["version", "network", "mode", "month", "overlap", "lo", "hi", "n_seeds", "n_skipped"]
TOP20_COLUMNS = ["version", "mode", "month", "rank", "id", "new", "total"]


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


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def tracer(tmp_path_factory):
    """Build the dataset and run the real-network part of the stage for no_swarm."""
    base = tmp_path_factory.mktemp("hubs_tracer")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res = base / "res"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, "--provisional", data=data, results=res, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, done=done, res=res, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the tracer
def test_hubs_end_to_end(tracer):
    """The stage exits 0 and writes the turnover table and the numbers file with real rows for both rankings."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    turnover = read(tracer.res, "hub_turnover.csv")
    assert list(turnover.columns) == TURNOVER_COLUMNS
    real = turnover[turnover["network"] == "real"]
    assert set(real["mode"]) == set(MODES) and set(real["version"]) == {"no_swarm"}
    assert not (turnover["network"] != "real").any()  # no control network without seeds
    numbers = read(tracer.res, "numbers_hubs.csv")
    for mode in MODES:
        row = numbers[(numbers["version"] == "no_swarm") & (numbers["family"] == "real") & (numbers["series"] == mode)
                      & (numbers["name"] == "median_overlap")]
        assert len(row) == 1 and row["value"].iloc[0] != "", mode
    assert tracer.after == tracer.before  # nothing written to the repo's own results/rq2


def test_hub_lists_are_written_with_both_counts(tracer):
    """hub_top20.csv has the lists of the real network: rank 1 to 20 per listed month, both counts, no tie in rank."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    top = read(tracer.res, "hub_top20.csv")
    assert list(top.columns) == TOP20_COLUMNS
    assert set(top["mode"]) == set(MODES)
    for (mode, month), part in top.groupby(["mode", "month"]):
        assert sorted(part["rank"].astype(int)) == list(range(1, 21)), (mode, month)
        key = part["new"].astype(int) if mode == "new" else part["total"].astype(int)
        assert (key.diff().dropna() <= 0).all(), (mode, month)  # ranked by the count of the mode, largest first
    assert top["month"].min() >= "2024-01" and top["month"].max() <= "2026-10"


def test_overlap_rows_cover_february_2024_to_october_2026(tracer):
    """Overlaps are between consecutive months: one row per month from 2024-02 to 2026-10 and ranking, empty where a list is missing."""
    turnover = read(tracer.res, "hub_turnover.csv")
    real = turnover[turnover["network"] == "real"]
    for mode in MODES:
        rows = real[real["mode"] == mode]
        assert list(rows["month"]) == [f"{y}-{m:02d}" for y, m in
                                       [(2024, m) for m in range(2, 13)] + [(2025, m) for m in range(1, 13)]
                                       + [(2026, m) for m in range(1, 11)]]
        assert (rows["n_skipped"].astype(int) == (rows["overlap"] == "").astype(int)).all()
    finite = real[real["overlap"] != ""]["overlap"].astype(float)
    assert len(finite) > 0 and ((finite >= 0) & (finite <= 1)).all()
    assert real[real["mode"] == "total"]["overlap"].replace("", np.nan).astype(float).notna().sum() > 0


def test_partial_run_needs_provisional(tracer):
    """A --versions subset or fewer than 20 seeds without --provisional exits 2 and writes nothing."""
    res = tracer.base / "res_refused"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, data=tracer.data, results=res, cwd=tracer.elsewhere)
    assert done.returncode == 2 and "--provisional" in done.stderr
    assert not res.exists() or not any(res.rglob("*.*"))


# ================================================================ control networks, base rows, figure and note (Task 2)
NETWORKS = ("real", "M0", "M1", "M2_measured", "gamma")  # written independently of rq2lib.control_nets
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
PARTIAL_OUTPUTS = ("hub_turnover.csv", "hub_top20.csv", "numbers_hubs.csv", "hub_turnover.png")
INPUTS = tuple(f"{kind}_{v}.csv" for kind in ("params", "fitness_params") for v in VERSIONS)
SCALAR_NAMES = ("median_overlap", "n_months_listed", "n_months_skipped", "ever_in_top", "median_months_in_top", "one_month_models")
BASE_NAMES = ("count_last_month", "rank_last_month", "months_in_top")
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof|because|caused by)\b", re.IGNORECASE)


def rq2_files(results):
    folder = Path(results) / "rq2"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """The fixture dataset with its params files, and two provisional runs (2 seeds, all versions) with 1 and 2 workers."""
    base = tmp_path_factory.mktemp("hubs_full")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    runs = {}
    for name, workers in (("one", 1), ("two", 2)):
        res = base / f"res_{name}"
        shutil.copytree(results, res)
        runs[name] = (res, run(STAGE, "--seeds", 2, "--provisional", "--max-workers", workers, data=data, results=res, cwd=elsewhere))
    return SimpleNamespace(base=base, data=data, results=results, expected=expected, elsewhere=elsewhere, runs=runs, before=before,
                           after=listing(REPO_RESULTS))


def number(frame, version, family, series, name):
    """The one value of a numbers frame (text); fails when the row is missing or not unique."""
    rows = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["series"] == series) & (frame["name"] == name)]
    assert len(rows) == 1, (version, family, series, name, len(rows))
    return rows["value"].iloc[0]


def test_hubs_full_outputs(full):
    """--seeds 2 --provisional on all versions: the tables, the figure and every number of the design exist; no note (partial run)."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    assert sorted(set(rq2_files(res)) - set(INPUTS)) == sorted(PARTIAL_OUTPUTS)
    turnover = read(res, "hub_turnover.csv")
    for version in VERSIONS:
        assert set(turnover[turnover["version"] == version]["network"]) == set(NETWORKS)
    controls = turnover[turnover["network"] != "real"]
    assert (controls["n_seeds"] == "2").all()
    has = controls["overlap"] != ""
    assert has.any() and (controls[has]["lo"] != "").all() and (controls[has]["hi"] != "").all()
    assert (controls[has]["lo"].astype(float) <= controls[has]["overlap"].astype(float) + 1e-12).all()
    assert (controls[has]["overlap"].astype(float) <= controls[has]["hi"].astype(float) + 1e-12).all()
    numbers = read(res, "numbers_hubs.csv")
    for version in VERSIONS:
        for network in NETWORKS:
            for mode in MODES:
                for name in SCALAR_NAMES + (("median_overlap_lo", "median_overlap_hi") if network != "real" else ()):
                    number(numbers, version, network, mode, name)
    assert full.after == full.before  # nothing written to the repo's own results/rq2


def test_base_rows(full):
    """The four matched bases have rows on all three versions (children so far, last month, rank, months in the top 20, both ways)."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    numbers = read(res, "numbers_hubs.csv")
    for version in VERSIONS:
        for label in BASE_LABELS:
            group = "base:" + label
            assert int(number(numbers, version, group, "", "children_end")) >= 0
            for mode in MODES:
                for name in BASE_NAMES:
                    value = number(numbers, version, group, mode, name)
                    assert name != "months_in_top" or 0 <= int(value) <= 34
                    assert name != "rank_last_month" or value == "" or int(value) >= 1  # empty: no child in the ranking's count
    # an independent count of the children of each base: the edges.csv rows of that parent whose child is dated before 2026-11-01
    import csv
    created = {}
    with open(full.data / "nodes.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            created[row["id"]] = row["created_at"]
    for label, base_id in hubs_fixture.BASE_IDS.items():
        with open(full.data / "edges.csv", newline="", encoding="utf-8") as handle:
            kids = [r["child"] for r in csv.DictReader(handle) if r["parent"] == base_id]
        dated = [c for c in kids if created[c] and created[c] < "2026-11-01"]
        assert int(number(numbers, "full", "base:" + label, "", "children_end")) == len(dated), label


def test_hubs_byte_identical(full):
    """--max-workers 1 and 2 give identical bytes for every output."""
    (one, done_one), (two, done_two) = full.runs["one"], full.runs["two"]
    assert done_one.returncode == 0 and done_two.returncode == 0, done_one.stderr + done_two.stderr
    names = sorted(set(rq2_files(one)) - set(INPUTS))
    assert names == sorted(set(rq2_files(two)) - set(INPUTS)) == sorted(PARTIAL_OUTPUTS)
    for name in names:
        assert (one / "rq2" / name).read_bytes() == (two / "rq2" / name).read_bytes(), name


def test_failed_worker_leaves_no_output(full):
    """A run whose inputs are damaged (a params file removed) exits 1 with an error and writes no output file."""
    res = full.base / "res_broken"
    shutil.copytree(full.results, res)
    (res / "rq2" / "params_no_swarm.csv").unlink()
    done = run(STAGE, "--seeds", 2, "--provisional", "--max-workers", 2, data=full.data, results=res, cwd=full.elsewhere)
    assert done.returncode == 1 and "error" in done.stderr
    assert sorted(rq2_files(res)) == sorted(n for n in INPUTS if n != "params_no_swarm.csv")


@pytest.fixture(scope="module")
def complete(full):
    """A complete run (all versions, the default 20 seeds): the only kind that writes the note."""
    res = full.base / "res_complete"
    shutil.copytree(full.results, res)
    done = run(STAGE, "--max-workers", 2, data=full.data, results=res, cwd=full.elsewhere)
    return SimpleNamespace(res=res, done=done)


def numeric_tokens(text):
    """The numbers written in a text, as floats: dates, code spans, links and identifiers left out."""
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"\b\d{4}-\d{2}(-\d{2})?\b", " ", text)
    for label in BASE_LABELS:
        text = text.replace(label, " ")
    text = re.sub(r"\b(D|AGE|MODEL|T|Phase|Task|Plan)[- ]?\d+(-\d+)?\b", " ", text)
    return [float(t.replace(",", "")) for t in re.findall(r"(?<![\w.-])\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?", text)]


def test_hub_note(full, complete):
    """hubs.md quotes the declaration word for word, names both rankings and the four bases, and holds only numbers of numbers_hubs.csv."""
    from rq2lib import heldout
    assert complete.done.returncode == 0, complete.done.stderr
    assert "hubs.md" in rq2_files(complete.res)
    text = (complete.res / "rq2" / "hubs.md").read_text(encoding="utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    assert "## Held-out data" in text and "## Coverage" in text
    for phrase in ("new children in the month", "all children so far"):
        assert phrase in text, phrase
    for label in BASE_LABELS:
        assert label in text, label
    for version in VERSIONS:
        assert version in text
    assert not FORBIDDEN.search(text)
    assert "no Phase 8 parameter may be chosen from" in text  # the one-line warning
    numbers = read(complete.res, "numbers_hubs.csv")
    assert (numbers["value"] != "PROVISIONAL").all()
    assert number(numbers, "", "", "", "provisional") == "False"
    allowed = set()
    for value in numbers["value"]:
        try:
            v = float(value)
        except ValueError:
            continue
        allowed.update({v, float(format(v, ".3g"))})
    body = text.replace(heldout.HELD_OUT_DECLARATION, " ")
    stray = [t for t in numeric_tokens(body) if t not in allowed]
    assert not stray, f"numbers in the note that numbers_hubs.csv does not hold: {stray[:10]}"
    # the base rows say where a base outside the top 20 stands
    assert re.search(r"rank \d+", text) or "no child in" in text


def test_complete_run_is_final(complete):
    """A complete run's numbers file says it is not provisional and its table has 20 seeds on the control rows."""
    assert complete.done.returncode == 0, complete.done.stderr
    turnover = read(complete.res, "hub_turnover.csv")
    assert set(turnover[turnover["network"] != "real"]["n_seeds"]) == {"20"}
