"""Checks of the committed real-data release study (marked `data`; AGE-04; D-10, D-11), plan 07-06.

rq2_growth/releases.py is tested on a fixture in tests/test_releases_stage.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the release rule, applied to the committed no_swarm generation table, gives exactly the eleven pairs fixed in
rq2lib.release before any share was computed; that the observed shares of the two detailed pairs on no_swarm are the ones a plain
numpy count over the loaded network gives (parents of the sides over the family's dated hits, the sides from the frozen official list);
that all three versions carry old and new rows of both pairs and a base row of each of the four matched bases, with 13 months each;
and that the aging point id of every row is the one of the committed aging parameter file. No number of the study is asserted here
(D-16): the values are whatever the committed run measured.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_releases_real.py -m data -q -rs
"""
import functools
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import aging_params, events, groups, official, params, release

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = load.VERSIONS


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed_table(name):
    """A committed results/rq2 table as text columns (no NA conversion)."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    """The committed generation, share and numbers tables (text) and the committed aging parameter frames, all as committed at HEAD."""
    base = tmp_path_factory.mktemp("releases_committed")
    frames = {}
    for version in VERSIONS:
        path = base / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"results/rq2/aging_params_{version}.csv"))
        frames[version] = aging_params.read_aging_params(version, path=path)
    return {"generations": committed_table("release_generations.csv"), "shares": committed_table("release_shares.csv"),
            "numbers": committed_table("numbers_releases.csv"), "aging": frames}


def test_rule_gives_the_frozen_pairs(committed):
    """The rule on the committed no_swarm table is RELEASE_PAIRS, and every version has one row per generation of the rule."""
    frame = committed["generations"]
    assert list(frame.columns) == ["version", "family", "generation", "n_models", "children", "event_month", "qualifies"]
    for version in VERSIONS:
        part = frame[frame["version"] == version]
        assert part["generation"].tolist() == [release.label_of(f, g) for f, g, _ in release.GENERATIONS], version
    table = frame[frame["version"] == "no_swarm"].copy()
    table["children"] = table["children"].astype(int)
    got = release.release_pairs(table[list(release.TABLE_COLUMNS)].to_dict("records"))
    assert got == list(release.RELEASE_PAIRS)
    assert len(got) == 11
    assert (table["qualifies"] == (table["children"] >= release.MIN_CHILDREN).map({True: "True", False: "False"})).all()


def month_numbers(text):
    """Month indices (months since 1970-01) of an array of 'YYYY-MM' texts."""
    return np.array([release.month_index(t) for t in text], np.int64)


def test_shares_recomputed(committed):
    """The observed shares of both detailed pairs on no_swarm equal a numpy count: hits on the side / dated hits on the family, per month."""
    numbers, shares, generations = committed["numbers"], committed["shares"], committed["generations"]
    start = int(pd.Timestamp(numbers.loc[numbers["name"] == "window_start", "value"].iloc[0]).timestamp())
    end = int(pd.Timestamp(numbers.loc[numbers["name"] == "window_end", "value"].iloc[0]).timestamp())
    net = load.load_net("no_swarm", families=params.FAMILIES)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ids = release.generation_ids(official.read_official()[0])
    hit = rep["hit"]
    hit_month = load.month_of(net.t[hit])
    hit_parent = net.parent[hit].astype(np.int64)
    dated = ~rep["delayed"]
    checked = 0
    for pair in release.DETAIL_PAIRS:
        family = groups.family_mask(net, pair[0])
        in_family = family[hit_parent] & dated[hit_parent]
        for side, label in (("old", pair[1]), ("new", pair[2])):
            where = net.index_of(np.asarray(ids[label], dtype=object))
            mask = np.zeros(net.n_nodes, bool)
            mask[where[where >= 0]] = True
            rows = shares[(shares["version"] == "no_swarm") & (shares["pair"] == release.pair_name(pair)) & (shares["side"] == side)]
            months = month_numbers(rows["month"])
            for month, text in zip(months, rows["observed"]):
                total = int((in_family & (hit_month == month)).sum())
                got = float(text) if text != "" else float("nan")
                if total == 0:
                    assert np.isnan(got), (pair, side, month)
                    continue
                want = int((in_family & mask[hit_parent] & (hit_month == month)).sum()) / total
                assert got == pytest.approx(want, rel=1e-6, abs=1e-9), (pair, side, release.month_text(month))
                checked += 1
    assert checked > 12   # months with a share were actually compared


def test_versions_pairs_and_bases(committed):
    """Three versions; old and new rows of both pairs; a base row of each matched base; 13 months from -6 to +6 each; the run is final."""
    shares, numbers = committed["shares"], committed["numbers"]
    assert set(shares["version"]) == set(VERSIONS)
    for version in VERSIONS:
        part = shares[shares["version"] == version]
        for pair in release.DETAIL_PAIRS:
            assert {"old", "new"} <= set(part.loc[part["pair"] == release.pair_name(pair), "side"]), (version, pair)
        for label, pair in release.BASE_RELEASE:
            assert f"base:{label}" in set(part.loc[part["pair"] == release.pair_name(pair), "side"]), (version, label)
        for (_, _), rows in part.groupby(["pair", "side"]):
            assert rows["rel_month"].astype(int).tolist() == list(range(-release.WINDOW_MONTHS, release.WINDOW_MONTHS + 1))
    stamp = {row["name"]: row["value"] for _, row in numbers[numbers["version"] == ""].iterrows()}
    assert stamp["n_reps"] == "1000" and stamp["provisional"] == "False"


def test_note_names_the_models_left_out():
    """The delayed parents of a side are in no share: the note names the one matched base and the two large Qwen 2.5 models, with counts."""
    text = blob("results/rq2/releases.md").decode("utf-8")
    part = text.split("## Models left out", 1)[1].split("\n## ", 1)[0]
    for name in ("`google/gemma-2-9b`", "`Qwen/Qwen2.5-1.5B-Instruct`", "`Qwen/Qwen2.5-3B-Instruct`"):
        assert name in part, name
    assert "instruct model alone" in part


def test_point_id_matches_params(committed):
    """Every row names the point of the committed joint aging row of its version, and the numbers file names the same point."""
    shares, numbers = committed["shares"], committed["numbers"]
    for version in VERSIONS:
        want = aging_params.point_id(aging_params.fit_rows(committed["aging"][version], "joint"))
        assert set(shares.loc[shares["version"] == version, "aging_point_id"]) == {want}, version
        got = numbers[(numbers["version"] == version) & (numbers["name"] == "aging_point_id") & (numbers["series"] == "")]
        assert got["value"].tolist() == [want], version
