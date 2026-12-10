"""Tests for the releases stage rq2_growth/releases.py on the generated four-family dataset (AGE-04; D-10, D-11), plan 07-06.

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds with the real names, a swarm
hub), freezes the official list of that dataset, writes provisional aging parameter files with rq2_growth/aging.py, and runs the
stage in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at
a temporary folder (list-form arguments, no PYTHONPATH). It checks the five outputs and their layout, that one and two workers
write the same bytes, that a version subset needs --provisional (exit 2) and that a foreign official list stops the run (exit 1),
and that the generated note names what the plan says it must and holds no word that claims a cause. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_releases_stage.py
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
STAGE = ROOT / "rq2_growth" / "releases.py"
AGING = ROOT / "rq2_growth" / "aging.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
OUTPUTS = ("release_generations.csv", "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")
AGING_OUTPUTS = ("aging_curve.csv", "aging_controls.csv", "aging_parametric.csv", "numbers_aging.csv", "aging_curve.png")  # the aging stage the fixture runs first
SHARE_COLUMNS = ["version", "pair", "side", "month", "rel_month", "observed", "predicted", "gap", "effect", "lo", "hi", "n_hits",
                 "n_hits_family", "coverage", "aging_point_id"]
GENERATION_COLUMNS = ["version", "family", "generation", "n_models", "children", "event_month", "qualifies"]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
SIDES = ("old", "new", "base:Llama-3.1-8B", "base:Qwen2.5-7B", "base:Gemma-2-9B", "base:Mistral-7B")
CAUSAL = re.compile(r"caused|because of the release|due to the release", re.IGNORECASE)
REPS = 5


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


def table(res, name):
    """A stage table as strings (the same read the team would do: no NA conversion)."""
    return pd.read_csv(res / "rq2" / name, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Build the dataset, freeze its official list, write the aging files, run the stage with 1 and 2 workers and the refusals."""
    base = tmp_path_factory.mktemp("releases_stage")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    external = base / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=base / "res_freeze", cwd=elsewhere)
    official_csv = external / "official_list.csv"
    res1, res2, res3 = base / "res1", base / "res2", base / "res3"
    aged = [run(AGING, "--reps", 0, "--seeds", 0, "--provisional", data=data, results=r, cwd=elsewhere) for r in (res1, res2, res3)]
    args = ("--official", official_csv, "--reps", REPS, "--provisional")
    first = run(STAGE, *args, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    second = run(STAGE, *args, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    refused = run(STAGE, "--official", official_csv, "--versions", "no_swarm", "--reps", REPS, data=data, results=res3, cwd=elsewhere)
    foreign = run(STAGE, "--reps", REPS, "--provisional", data=data, results=res3, cwd=elsewhere)  # the repo's frozen list, not this data's
    return SimpleNamespace(base=base, data=data, expected=expected, freeze=freeze, aged=aged, first=first, second=second,
                           refused=refused, foreign=foreign, res1=res1, res2=res2, res3=res3, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the stage
def test_outputs_and_byte_identity(runs):
    """The five outputs by name; one and two workers write the same bytes; the repo's own results are untouched."""
    assert runs.freeze.returncode == 0, runs.freeze.stderr
    for done in runs.aged:
        assert done.returncode == 0, done.stderr
    for done in (runs.first, runs.second):
        assert done.returncode == 0, done.stderr
    for res in (runs.res1, runs.res2):
        names = {p.name for p in (res / "rq2").iterdir()}
        assert set(OUTPUTS) <= names
        assert names - set(OUTPUTS) == {f"aging_params_{v}.csv" for v in VERSIONS} | set(AGING_OUTPUTS)
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes(), name
    assert runs.after == runs.before


def test_generations_table(runs):
    """One row per generation of the table and version, with the typed columns; the fixture's own generations have models."""
    frame = table(runs.res1, "release_generations.csv")
    assert list(frame.columns) == GENERATION_COLUMNS
    assert set(frame["version"]) == set(VERSIONS)
    from rq2lib import release
    assert len(frame) == len(VERSIONS) * len(release.GENERATIONS)
    no_swarm = frame[frame["version"] == "no_swarm"].set_index("generation")
    for label in ("Llama 3", "Llama 3.1", "Qwen 2", "Qwen 2.5", "Gemma 1", "Gemma 2", "Mistral 7B v0.1", "Mistral 7B v0.2"):
        assert int(no_swarm.loc[label, "n_models"]) >= 1, label
    assert set(frame["qualifies"]) <= {"True", "False"}
    assert (frame.loc[frame["qualifies"] == "True", "children"].astype(int) >= 1000).all()


def test_shares_layout(runs):
    """The share rows: the plan's columns, 13 months from -6 to +6 per side, the sides of the two pairs and four matched bases."""
    frame = table(runs.res1, "release_shares.csv")
    assert list(frame.columns) == SHARE_COLUMNS
    assert set(frame["version"]) <= set(VERSIONS) and "no_swarm" in set(frame["version"])
    from rq2lib import release
    assert set(frame["pair"]) <= {release.pair_name(p) for _, p in release.BASE_RELEASE} | {release.pair_name(p) for p in release.DETAIL_PAIRS}
    assert set(frame["side"]) <= set(SIDES)
    for (_, _, _), part in frame.groupby(["version", "pair", "side"]):
        assert part["rel_month"].astype(int).tolist() == list(range(-6, 7))
        months = pd.to_datetime(part["month"] + "-01")
        assert (months.diff().dropna().dt.days.between(28, 31)).all()
    # the base rows of Gemma-2-9B and Mistral-7B come with no old or new rows of their pair
    for label, pair in release.BASE_RELEASE[2:]:
        sides = set(frame.loc[frame["pair"] == release.pair_name(pair), "side"])
        assert sides <= {f"base:{label}"}
    pre = frame[frame["rel_month"].astype(int) < 0]
    finite = pre[pre["effect"] != ""].groupby(["version", "pair", "side"])["effect"].apply(lambda s: s.astype(float).mean())
    assert (finite.abs() < 1e-7).all()   # the effect is the gap relative to the mean gap before the event: 0 before, by construction


def test_replicates_fill_the_limits(runs):
    """With replicates the limits are filled for months that have a share; the point id is the 32-character stamp of the aging rows."""
    frame = table(runs.res1, "release_shares.csv")
    shown = frame[frame["effect"] != ""]
    assert (shown["lo"] != "").mean() > 0.5 and (shown["hi"] != "").mean() > 0.5
    assert set(frame["aging_point_id"].str.len()) == {32}
    from rq2lib import aging_params
    for version in VERSIONS:
        rows = aging_params.fit_rows(aging_params.read_aging_params(version, path=runs.res1 / "rq2" / f"aging_params_{version}.csv"), "joint")
        assert set(frame.loc[frame["version"] == version, "aging_point_id"]) <= {aging_params.point_id(rows)}


def test_needs_provisional(runs):
    """A version subset or fewer replicates than the default without --provisional exits 2 and writes no release file."""
    assert runs.refused.returncode == 2, runs.refused.stderr
    assert "--provisional" in runs.refused.stderr
    assert not any((runs.res3 / "rq2" / name).exists() for name in OUTPUTS)


def test_foreign_official_list_stops_the_run(runs):
    """The frozen list of the real data does not belong to this dataset: exit 1, and no release file is written."""
    assert runs.foreign.returncode == 1, runs.foreign.stderr
    assert "official" in runs.foreign.stderr.lower() or "md5" in runs.foreign.stderr.lower()
    assert not any((runs.res3 / "rq2" / name).exists() for name in OUTPUTS)


def test_note_wording(runs):
    """The note names the no_swarm headline, the event, the fixed curve, the four matched bases and the other releases; it claims no cause."""
    text = (runs.res1 / "rq2" / "releases.md").read_text(encoding="utf-8")
    for phrase in ("no_swarm", "first dated child", "another account", "held fixed", "matched base", "Llama-3.1-8B", "Qwen2.5-7B",
                   "Gemma-2-9B", "Mistral-7B", "other releases", "describes what happened", "provisional"):
        assert phrase in text, phrase
    # two models: both Poisson(1) weights are 0 in exp(-2) = 13.5 percent of the draws, so a base's limits contain 0 by construction
    for phrase in ("13.5 percent", "contain 0 whatever the data show", "not evidence that nothing happened"):
        assert phrase in text, phrase
    assert not CAUSAL.search(text), CAUSAL.search(text)
    assert "\r" not in text and text.endswith("\n")
    assert "releases.png" in text


def test_left_out_lists_the_delayed_models():
    """The delayed models of a side come back with their children, most children first; a side of dated models gives none."""

    import releases
    net = SimpleNamespace(n_nodes=5, ids=np.array(["o/a", "o/b", "o/c", "x/1", "x/2"], dtype=object),
                          parent=np.array([0, 1, 1, 2]), child=np.array([3, 3, 4, 4]))
    delayed = np.array([True, True, False, False, False])
    old, new = np.array([1, 1, 1, 0, 0], bool), np.array([0, 0, 1, 0, 0], bool)
    assert releases.left_out(net, delayed, old) == [("o/b", 2), ("o/a", 1)]
    assert releases.left_out(net, delayed, new) == []



def test_figure_is_a_png(runs):
    """The figure is written through load.save_fig: a PNG file of some size."""
    data = (runs.res1 / "rq2" / "releases.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 5000


def test_numbers_file(runs):
    """The numbers file has the six columns, holds the run stamps and no value is a bare NaN text."""
    frame = table(runs.res1, "numbers_releases.csv")
    assert list(frame.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert set(frame["stage"]) == {"releases"}
    names = set(frame["name"])
    assert {"official_md5", "supplement_md5", "n_reps", "provisional", "window_start", "window_end", "min_children"} <= names
    assert not (frame["value"] == "nan").any()
