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


# ---------------------------------------------------------------- plan 07-11: the nine smaller pairs (--set small)
SMALL = tuple(pair for pair in release.RELEASE_PAIRS if pair not in release.DETAIL_PAIRS)
# written here from the plan: the five smaller pairs that hold a matched base model, and the model that is in them
SMALL_BASE = {("Qwen", "Qwen 2.5", "Qwen 3"): "Qwen2.5-7B", ("Gemma", "Gemma 1", "Gemma 2"): "Gemma-2-9B", ("Gemma", "Gemma 2", "Gemma 3"): "Gemma-2-9B",
              ("Mistral", "Mistral 7B v0.1", "Mistral 7B v0.2"): "Mistral-7B", ("Mistral", "Mistral 7B v0.2", "Mistral 7B v0.3"): "Mistral-7B"}


@pytest.fixture(scope="module")
def small_committed():
    """The committed tables of the smaller pairs as text, and their note."""
    return {"shares": committed_table("release_small_shares.csv"), "numbers": committed_table("numbers_release_small.csv"),
            "note": blob("results/rq2/release_small.md").decode("utf-8")}


def test_small_pairs_complete(committed, small_committed):
    """All nine smaller pairs have old and new rows on every version, a base row in exactly the five pairs that hold a matched base model
    (and in no other), 13 months each, the aging point of the committed file, and the final run's stamps."""
    shares, numbers = small_committed["shares"], small_committed["numbers"]
    assert set(shares["version"]) == set(VERSIONS)
    assert set(shares["pair"]) == {release.pair_name(p) for p in SMALL}
    for version in VERSIONS:
        part = shares[shares["version"] == version]
        for pair in SMALL:
            sides = set(part.loc[part["pair"] == release.pair_name(pair), "side"])
            want = {"old", "new"} | ({f"base:{SMALL_BASE[pair]}"} if pair in SMALL_BASE else set())
            assert sides == want, (version, pair)
        for (_, _), rows in part.groupby(["pair", "side"]):
            assert rows["rel_month"].astype(int).tolist() == list(range(-release.WINDOW_MONTHS, release.WINDOW_MONTHS + 1))
        point = aging_params.point_id(aging_params.fit_rows(committed["aging"][version], "joint"))
        assert set(part["aging_point_id"]) == {point}, version
    stamp = {row["name"]: row["value"] for _, row in numbers[numbers["version"] == ""].iterrows()}
    assert stamp["n_reps"] == "1000" and stamp["provisional"] == "False" and stamp["pair_set"] == "small"
    # the base rows are the pairs whose old or new generation holds the id of a matched base model (found with release.generation_of)
    held = {label: {release.generation_of(i.split("/", 1)[-1]) for i in (b, inst)} for label, b, inst in groups.BASE_PAIRS}
    assert {pair for pair in SMALL if any(g & {pair[1], pair[2]} for g in held.values())} == set(SMALL_BASE)


def test_small_observed_shares_recomputed(small_committed):
    """The observed shares of every smaller pair, side and base row on no_swarm equal a numpy count over the loaded network."""
    shares, numbers = small_committed["shares"], small_committed["numbers"]
    start = int(pd.Timestamp(numbers.loc[numbers["name"] == "window_start", "value"].iloc[0]).timestamp())
    end = int(pd.Timestamp(numbers.loc[numbers["name"] == "window_end", "value"].iloc[0]).timestamp())
    net = load.load_net("no_swarm", families=params.FAMILIES)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ids = release.generation_ids(official.read_official()[0])
    hit_month = load.month_of(net.t[rep["hit"]])
    hit_parent = net.parent[rep["hit"]].astype(np.int64)
    dated = ~rep["delayed"]
    base_ids = {label: (b, i) for label, b, i in groups.BASE_PAIRS}
    checked = 0
    for pair in SMALL:
        in_family = groups.family_mask(net, pair[0])[hit_parent] & dated[hit_parent]
        sides = {"old": ids[pair[1]], "new": ids[pair[2]]}
        if pair in SMALL_BASE:
            sides[f"base:{SMALL_BASE[pair]}"] = list(base_ids[SMALL_BASE[pair]])
        for side, node_ids in sides.items():
            where = net.index_of(np.asarray(node_ids, dtype=object))
            mask = np.zeros(net.n_nodes, bool)
            mask[where[where >= 0]] = True
            rows = shares[(shares["version"] == "no_swarm") & (shares["pair"] == release.pair_name(pair)) & (shares["side"] == side)]
            for month, text in zip(month_numbers(rows["month"]), rows["observed"]):
                total = int((in_family & (hit_month == month)).sum())
                got = float(text) if text != "" else float("nan")
                if total == 0:
                    assert np.isnan(got), (pair, side, month)
                    continue
                want = int((in_family & mask[hit_parent] & (hit_month == month)).sum()) / total
                assert got == pytest.approx(want, rel=1e-6, abs=1e-9), (pair, side, release.month_text(month))
                checked += 1
    assert checked > 100


def test_small_limits_by_construction(small_committed):
    """A side of at most three models with a weight has limits that contain 0 (as the note says), no side has more weighted models than
    the generation has models left in, and the note marks exactly those sides."""
    numbers, text = small_committed["numbers"], small_committed["note"]
    rows = numbers[numbers["series"] != ""].pivot_table(index=["version", "series"], columns="name", values="value", aggfunc="first")
    flagged = 0
    for (version, series), row in rows.iterrows():
        weighted = int(float(row["n_models_weighted"]))
        assert weighted >= 1, (version, series)
        mean = float(row["effect_mean_after"]) if row["effect_mean_after"] != "" else float("nan")
        if weighted <= 3 and np.isfinite(mean):
            assert float(row["effect_mean_after_lo"]) <= 0 <= float(row["effect_mean_after_hi"]), (version, series)
            flagged += 1
    assert flagged >= 9
    assert text.count("(0 by construction)") >= flagged   # the version table and the headline table mark every flagged side


def test_small_note_models_left_out_and_cut(committed, small_committed):
    """The note names the delayed parents of every generation on no_swarm (the five largest, with counts) recomputed from the data, and
    states the cut of the aging curve with the k_trunc and the share of the committed aging file."""
    text = small_committed["note"]
    start = int(pd.Timestamp(small_committed["numbers"].loc[small_committed["numbers"]["name"] == "window_start", "value"].iloc[0]).timestamp())
    end = int(pd.Timestamp(small_committed["numbers"].loc[small_committed["numbers"]["name"] == "window_end", "value"].iloc[0]).timestamp())
    net = load.load_net("no_swarm", families=params.FAMILIES)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ids = release.generation_ids(official.read_official()[0])
    degree = np.bincount(net.parent, minlength=net.n_nodes)
    part = text.split("## Models left out", 1)[1].split("\n## ", 1)[0]
    seen = set()
    for pair in SMALL:
        for label in (pair[1], pair[2]):
            if label in seen:
                continue
            seen.add(label)
            where = net.index_of(np.asarray(ids[label], dtype=object))
            nodes = where[where >= 0]
            gone = sorted(((str(net.ids[n]), int(degree[n])) for n in nodes[rep["delayed"][nodes]]), key=lambda r: (-r[1], r[0]))
            if not gone:
                assert f"- {label} (" not in part, label
                continue
            line = next(l for l in part.splitlines() if l.startswith(f"- {label} (in "))
            assert f"{len(gone)} model" in line and f"{sum(c for _, c in gone):,} child" in line, (label, line)
            for name, children in gone[:5]:
                assert f"`{name}` ({children:,})" in line, (label, name)
    for version in VERSIONS:
        row = committed["aging"][version]
        row = aging_params.fit_rows(row, "joint").iloc[0]
        assert f"{int(row['k_trunc']):,} children on `{version}`, holding {float(row['hit_share']):.1%}" in text, version
    assert "where it was not fitted" in text


def test_plan_07_11_keeps_the_committed_files_of_07_03_and_07_06():
    """No commit of plan 07-11 touches a committed file of plans 07-03 and 07-06: the plain Unsloth files and the detailed release files."""
    out = subprocess.run(["git", "log", "--format=", "--name-only", "--grep=(07-11)"], capture_output=True, cwd=ROOT, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    touched = {line.strip() for line in out.stdout.splitlines() if line.strip()}
    kept = {f"results/rq2/{n}" for n in ("unsloth_top20.csv", "numbers_unsloth.csv", "unsloth_top20.png", "unsloth.md", "release_generations.csv",
                                          "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")}
    assert touched & {"results/rq2/unsloth_mirrors.csv", "results/rq2/release_small.md"}   # the log does list this plan's commits
    assert not touched & kept, sorted(touched & kept)
