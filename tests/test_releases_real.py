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

import git_history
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
    if not touched:
        pytest.skip("no commit that this test inspects is in the history of HEAD (a shallow clone, a squash merge or a rebase takes them "
                    "away): what they touched cannot be checked here")
    kept = {f"results/rq2/{n}" for n in ("unsloth_top20.csv", "numbers_unsloth.csv", "unsloth_top20.png", "unsloth.md", "release_generations.csv",
                                          "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")}
    assert touched & {"results/rq2/unsloth_mirrors.csv", "results/rq2/release_small.md"}   # the log does list this plan's commits
    assert not touched & kept, sorted(touched & kept)


# ---------------------------------------------------------------- the uploader-only check and the degree cut (added after the results were seen)
UPLOADER_COMMIT = "feat(07-16): release notes with the uploader-only check and the degree cut"  # the commit that added the check to the release files
UPLOADER_HEADING = "## Uploader-only check (added after the results were seen)"
MARK = "(at most three uploaders)"


def text_frame(name, ref="HEAD"):
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}", ref)), dtype=str, keep_default_na=False)


@pytest.mark.parametrize("shares, numbers", [("release_shares.csv", "numbers_releases.csv"), ("release_small_shares.csv", "numbers_release_small.csv")])
def test_two_way_columns_kept(shares, numbers):
    """In the commit that added the uploader-only check, every column of the share table of its parent equals the same column of the commit,
    row for row, the new columns come after them, and every (version, family, series, name, value) row of the parent's numbers file is in the
    commit's unchanged. The commit is compared with its own parent, never with HEAD, so a later rerun of a stage cannot break the test; it
    skips with a reason when the history does not have the commit."""
    commit = git_history.require_commit(UPLOADER_COMMIT)
    parent = git_history.parent_of(commit)
    before, now = text_frame(shares, parent), text_frame(shares, commit)
    assert list(now.columns) == list(before.columns) + ["lo_uploader", "hi_uploader"]
    assert len(now) == len(before)
    for column in before.columns:
        assert now[column].tolist() == before[column].tolist(), column
    old, new = text_frame(numbers, parent), text_frame(numbers, commit)
    assert list(old.columns) == list(new.columns)
    keep = set(map(tuple, old.itertuples(index=False)))
    have = set(map(tuple, new.itertuples(index=False)))
    assert keep <= have, sorted(keep - have)[:5]
    added = {name for _, _, _, _, name, _ in have - keep}
    assert added == {"effect_mean_after_lo_uploader", "effect_mean_after_hi_uploader", "n_uploaders_after"}


def note_rows(text):
    """{(version, pair, side label): (two-way text, uploader-only text, uploaders)} of the tables of the uploader-only section of a note."""
    section = text.split(UPLOADER_HEADING + "\n", 1)[1].split("\n## ", 1)[0]
    out = {}
    for part in section.split("\n### ")[1:]:
        version, body = part.split("\n", 1)
        for line in body.splitlines():
            if line.startswith("| ") and not line.startswith("| pair |"):
                pair, side, two, up, n = (c.strip() for c in line.strip().strip("|").split("|"))
                out[(version.strip(), pair, side)] = (two, up, n)
    return out


@pytest.mark.parametrize("numbers, note, small", [("numbers_releases.csv", "releases.md", False), ("numbers_release_small.csv", "release_small.md", True)])
def test_uploader_limits_every_side(numbers, note, small):
    """Every side with an effect has finite uploader-only limits that contain its effect or sit on one side of it as the draws give, and every
    side that the two-way limits flag as 0 by construction either has uploader-only limits that are not both 0 or is marked as a side of at most
    three uploaders in the note; the mark is on exactly the sides whose hits after the release come from at most three uploaders."""
    frame = text_frame(numbers)
    pairs = {release.pair_name(p): p for p in release.RELEASE_PAIRS}
    pairs.update({release.pair_name(p): p for _, p in release.BASE_RELEASE})
    wide = frame[frame["series"] != ""].pivot_table(index=["version", "series"], columns="name", values="value", aggfunc="first")
    table = note_rows(blob(f"results/rq2/{note}").decode("utf-8"))
    sides = wide[(wide["effect_mean_after"] != "") & (wide["n_uploaders_after"].astype(float) <= 3)]
    few_count = len(sides)  # the sides of at most three uploaders that the numbers file holds, counted here and not in the loop below
    flagged = checked = 0
    for (version, series), row in wide.iterrows():
        pair_text = next(p for p in sorted(pairs, key=len, reverse=True) if series.startswith(p + " "))
        side = series[len(pair_text) + 1:]
        pair = pairs[pair_text]
        label = pair[1] if side == "old" else pair[2] if side == "new" else f"{side.split(':', 1)[1]} (matched base)"
        two, up, n = table[(version, pair_text, label)]
        assert n == f"{int(float(row['n_uploaders_after'])):,}", (version, series)
        if row["effect_mean_after"] == "":
            assert up == "n/a", (version, series)
            continue
        lo, hi = float(row["effect_mean_after_lo_uploader"]), float(row["effect_mean_after_hi_uploader"])
        assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi, (version, series)
        few = int(float(row["n_uploaders_after"])) <= 3
        assert (MARK in up) == few, (version, series, up)
        checked += 1
        by_construction = "(0 by construction)" in two
        if small:   # the small numbers file holds the models with a weight of every side, so the mark can be checked against it
            assert by_construction == (int(float(row["n_models_weighted"])) <= 3), (version, series)
        if by_construction:
            flagged += 1
            assert (lo, hi) != (0.0, 0.0) or few, (version, series)
    marked = sum(MARK in up for _, up, _ in table.values())
    assert marked == few_count, (marked, few_count)  # the mark is on the sides of at most three uploaders and on no other side
    assert checked >= 20 and len(table) >= checked and flagged >= 12


def test_cut_sentence_real():
    """releases.md holds the sentence on the degree cut with the k_trunc of the committed numbers_aging.csv (2,051 on full and no_swarm, 3,077
    on quant_collapsed) and their hit shares, and says the curve is extrapolated for the largest hubs; release_small.md keeps its own sentence."""
    text = blob("results/rq2/releases.md").decode("utf-8")
    numbers = text_frame("numbers_aging.csv")
    want = {"full": 2051, "no_swarm": 2051, "quant_collapsed": 3077}
    for version, k in want.items():
        rows = numbers[(numbers["version"] == version) & (numbers["family"] == "joint") & (numbers["series"] == "headline")].set_index("name")["value"]
        assert int(rows["k_trunc"]) == k
        assert f"{k:,} children on `{version}`, holding {float(rows['hit_share']):.1%} of the edges of the dated parents" in text, version
    assert text.count("is fitted only on parent-moments with at most k_trunc children") == 1
    assert "extrapolated for the largest hubs" in text and "where it was not fitted" in text
    small = blob("results/rq2/release_small.md").decode("utf-8")
    assert small.count("where it was not fitted") == 1 and "extrapolated for the largest hubs" not in small


# ---------------------------------------------------------------- plan 07-23: the release notes after the recovery rerun
RERUN_COMMITS = (("docs(07-23): releases.md quotes the rerun of the recovery check", "releases.md"),
                 ("docs(07-23): release_small.md quotes the rerun of the recovery check", "release_small.md"))
# the sentence of the committed recovery run (stage_passes 1, no asserted step bin failed), written out here
RECOVERY_PASSED = ("`results/rq2/aging_recovery.md` records that the recovery check of the step curve passed, with no more misses than chance "
                   "allows (the note has the counts).")
STATUS_LEAD = "The aging parameter file is final. "


def test_recovery_sentence_is_the_committed_run():
    """The sentence the release notes carry is the one for the committed recovery run: its numbers file says the stage passed and no asserted
    step bin is marked failed, so the passed sentence (written out above) is the right one."""
    numbers = committed_table("numbers_aging_recovery.csv")
    wide = (numbers["version"] == "") & (numbers["family"] == "") & (numbers["series"] == "")
    assert numbers.loc[wide & (numbers["name"] == "stage_passes"), "value"].tolist() == ["1"]
    table = committed_table("aging_recovery.csv")
    bins = table[(table["role"] == "asserted") & (table["quantity"] == "bin")]
    assert len(bins) > 0 and (bins["passed"] == "True").all()
    for _, name in RERUN_COMMITS:
        text = blob(f"results/rq2/{name}").decode("utf-8")
        assert text.count(RECOVERY_PASSED) == 1 and STATUS_LEAD + RECOVERY_PASSED in text, name


@pytest.mark.parametrize("subject, name", RERUN_COMMITS)
def test_only_recovery_sentence_changed(subject, name):
    """The rerun commit of a release note changed only that note, in exactly one paragraph, the status paragraph that holds the recovery
    sentence, which is the passed sentence written out above. The commit is compared with its own parent, never with HEAD; the test skips
    with a reason when the history does not have the commit."""
    commit = git_history.require_commit(subject)
    parent = git_history.parent_of(commit)
    assert git_history.files_changed(commit) == [f"results/rq2/{name}"]
    old = git_history.blob_at(parent, f"results/rq2/{name}").decode("utf-8").split("\n\n")
    new = git_history.blob_at(commit, f"results/rq2/{name}").decode("utf-8").split("\n\n")
    assert len(old) == len(new), name
    changed = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
    assert len(changed) == 1, (name, changed)
    before, after = old[changed[0]], new[changed[0]]
    tail = before[before.index(" The replicate limits"):] if " The replicate limits" in before else ""   # what follows the sentence
    assert before.startswith(STATUS_LEAD) and before.endswith(tail) and RECOVERY_PASSED not in before, name
    assert after == STATUS_LEAD + RECOVERY_PASSED + tail, name
