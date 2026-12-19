"""Tests for the releases stage rq2_growth/releases.py on the generated four-family dataset (AGE-04; D-10, D-11), plan 07-06.

The module fixture builds the dataset of tests/kernel_fixture.py (four families, the eight base seeds with the real names, a swarm
hub), freezes the official list of that dataset, writes provisional aging parameter files with rq2_growth/aging.py, and runs the
stage in subprocesses from a folder that is neither the repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at
a temporary folder (list-form arguments, no PYTHONPATH). It checks the five outputs and their layout, that one and two workers
write the same bytes, that a version subset needs --provisional (exit 2) and that a foreign official list stops the run (exit 1),
and that the generated note names what the plan says it must and holds no word that claims a cause. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_releases_stage.py
"""
import io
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
STAGE = ROOT / "rq2_growth" / "releases.py"
AGING = ROOT / "rq2_growth" / "aging.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
OUTPUTS = ("release_generations.csv", "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")
AGING_OUTPUTS = ("aging_curve.csv", "aging_controls.csv", "aging_parametric.csv", "numbers_aging.csv", "aging_curve.png")  # the aging stage the fixture runs first
COMMITTED_SHARE_COLUMNS = ["version", "pair", "side", "month", "rel_month", "observed", "predicted", "gap", "effect", "lo", "hi", "n_hits",
                           "n_hits_family", "coverage", "aging_point_id"]
UPLOADER_COLUMNS = ["lo_uploader", "hi_uploader"]   # the uploader-only limits, appended to the committed columns
SHARE_COLUMNS = COMMITTED_SHARE_COLUMNS + UPLOADER_COLUMNS
COMMITTED_STAT_NAMES = ("event_month", "effect_mean_after", "effect_mean_after_lo", "effect_mean_after_hi", "effect_at_event", "gap_mean_before",
                        "gap_mean_after", "observed_mean_before", "observed_mean_after", "predicted_mean_before", "predicted_mean_after",
                        "n_months_before", "n_months_after", "n_hits_after", "coverage_mean", "n_models_left_out", "children_left_out")
UPLOADER_NAMES = ("effect_mean_after_lo_uploader", "effect_mean_after_hi_uploader", "n_uploaders_after")
UPLOADER_HEADING = "## Uploader-only check (added after the results were seen)"
UPLOADER_HEADER = "| pair | side | two-way limits | uploader-only limits | uploaders in months 0 to +6 |"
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



# ---------------------------------------------------------------- the fixed sentences of the notes (review WR-03)
def committed_bytes(name):
    """results/rq2/<name> as committed at HEAD (list-form arguments, no shell); the working tree is not read."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed_frame(name):
    return pd.read_csv(io.BytesIO(committed_bytes(name)), dtype=str, keep_default_na=False)


def committed_recovery():
    """releases.recovery_of the committed recovery table, with stage_passes taken from the committed numbers file."""
    import releases
    numbers = committed_frame("numbers_aging_recovery.csv")
    wide = (numbers["version"] == "") & (numbers["family"] == "") & (numbers["series"] == "")
    passes = numbers.loc[wide & (numbers["name"] == "stage_passes"), "value"].iloc[0] == "1"
    return releases.recovery_of(committed_frame("aging_recovery.csv"), passes)


def committed_generations():
    """release_generations.csv as committed, with the counts as integers (the columns the notes read)."""
    frame = committed_frame("release_generations.csv")
    frame[["n_models", "children"]] = frame[["n_models", "children"]].astype(int)
    return frame


def note_paragraphs(text, *starts):
    """The paragraphs of a note that begin with one of the given texts, in the order of the note."""
    return [p for p in text.split("\n\n") if p.startswith(starts)]


def empty_stats():
    return pd.DataFrame(columns=["version", "family", "pair", "side", "left_out", "children_left_out", "event_month", "gap_mean_before",
                                 "gap_mean_after", "observed_mean_after", "predicted_mean_after", "n_months_before", "n_months_after",
                                 "effect_mean_after", "effect_mean_after_lo", "effect_mean_after_hi", "n_models_weighted"])


AGING_FACTS = {v: {"aging_provisional": False, "aging_n_boot": 1000, "aging_k_trunc": 1, "aging_hit_share": 0.5} for v in VERSIONS}


def test_release_note_sentences_follow_the_inputs_and_keep_the_committed_text():
    """The lead, the count of models of the smallest generation, the pairs read and the recovery sentence of releases.md are built from the
    pairs, the generation table and the recovery table; on the committed facts they are the committed paragraphs, word for word."""
    import releases
    from rq2lib import release
    text = committed_bytes("releases.md").decode("utf-8")
    generations = committed_generations()
    recovery = committed_recovery()
    rendered = releases.render_note(empty_stats(), generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS, recovery=recovery)
    starts = ("For the Llama 3 to 3.1", "The limits of a matched base", "The gap describes", "The aging parameter file is")
    mine, theirs = note_paragraphs(rendered, *starts), note_paragraphs(text, *starts)
    assert len(mine) == 4 and mine == theirs

    other = releases.render_note(empty_stats(), generations, release.RELEASE_PAIRS[4:7], list(VERSIONS), 1000, False, AGING_FACTS, recovery=recovery)
    lead = note_paragraphs(other, "For the")[0]
    assert lead.startswith("For the Qwen 2.5 to 3, Qwen 3 to 3.5 and Gemma 1 to 2 releases, and for the four matched base models")
    assert "Llama 3" not in lead and "(Llama 3 has five official models" not in other
    assert "(Gemma 2 has eight official models in the list)" in other  # the smallest generation of these pairs on no_swarm
    assert "The other eight pairs of the rule are in plan 07-11's cut list (D-13); only the three pairs above and the four" in other


def test_recovery_sentence_of_the_release_notes_follows_the_recovery_table():
    """The sentence on the recovery check says what the table says: the committed notes carry the sentence of the committed table whether it
    passed or failed, and each branch (no failure, failure on the youngest bins, failure spread over the ages, no bin, table not read) is
    checked on a hand-made table, so no branch depends on what the committed table says."""
    import releases
    recovery = committed_recovery()
    assert recovery["n_bins"] > 0
    sentence = releases.recovery_sentence(recovery)
    assert sentence in committed_bytes("releases.md").decode("utf-8")
    assert sentence in committed_bytes("release_small.md").decode("utf-8")
    assert "aging_recovery.md" in sentence

    passed = releases.recovery_sentence({"n_bins": 100, "n_failed": 0, "n_young": 0, "stage_passes": True})
    assert "failed" not in passed and "came back in every age bin" not in passed
    assert "recovery check of the step curve passed" in passed and "no more misses than chance allows" in passed and "aging_recovery.md" in passed
    young = releases.recovery_sentence({"n_bins": 100, "n_failed": 3, "n_young": 2, "stage_passes": False})
    assert "failed in part, most clearly on the youngest age bins" in young and "least well recovered" in young and "passed" not in young
    spread = releases.recovery_sentence({"n_bins": 100, "n_failed": 3, "n_young": 1, "stage_passes": False})
    assert "failed in part" in spread and "most clearly on the youngest" not in spread and "not mostly on the youngest age bins" in spread
    assert "passed" not in spread
    empty = releases.recovery_sentence({"n_bins": 0, "n_failed": 0, "n_young": 0, "stage_passes": True})
    assert "records no bin of the step curve" in empty and "passed" not in empty and "failed" not in empty
    unread = releases.recovery_sentence(None)
    assert "aging_recovery.csv" in unread and "failed" not in unread and "was not read" in unread


def test_a_stage_that_failed_without_a_failed_bin_is_not_described_as_passed():
    """A recovery stage can fail on a shape parameter (tau, nu, the joint beta), on a flagged quantity or on a network without an estimate with
    every step bin passed: the sentence takes the verdict from stage_passes, says the count rule was not passed and that no bin is marked failed,
    and does not say passed."""
    import releases
    shape = releases.recovery_sentence({"n_bins": 100, "n_failed": 0, "n_young": 0, "stage_passes": False})
    assert "did not pass its count rule" in shape and "no bin of the step curve is marked failed" in shape and "aging_recovery.md" in shape
    assert "passed" not in shape and "no more misses than chance allows" not in shape
    passed = releases.recovery_sentence({"n_bins": 100, "n_failed": 0, "n_young": 0, "stage_passes": True})
    assert "passed" in passed and shape != passed


def test_recovery_reader_refuses_a_provisional_table_and_follows_stage_passes(tmp_path, monkeypatch):
    """releases.read_recovery is the shared reader: a provisional aging_recovery.csv or numbers file, or a numbers file without stage_passes, stops
    it with a ValueError that names the file (the stage prints it and exits 1); a stage that failed on a shape parameter is not described as passed."""
    import releases
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    folder = tmp_path / "rq2"
    folder.mkdir()
    assert releases.read_recovery() is None
    table = "role,quantity,bin,passed,provisional\n" + "".join(f"asserted,bin,{b},True,{{}}\n" for b in range(12)) + "asserted,tau,,False,{}\n"
    (folder / "aging_recovery.csv").write_text(table.format(*["False"] * 13), encoding="utf-8")
    numbers = "stage,version,family,series,name,value\naging_recovery,,,,provisional,False\n"
    (folder / "numbers_aging_recovery.csv").write_text(numbers, encoding="utf-8")
    with pytest.raises(ValueError, match="stage_passes"):
        releases.read_recovery()
    (folder / "numbers_aging_recovery.csv").write_text(numbers + "aging_recovery,,,,stage_passes,0\n", encoding="utf-8")
    got = releases.read_recovery()
    assert got["stage_passes"] is False and got["n_failed"] == 0 and "did not pass" in releases.recovery_sentence(got)
    (folder / "aging_recovery.csv").write_text(table.format(*["True"] * 13), encoding="utf-8")
    with pytest.raises(ValueError, match="aging_recovery.csv.*provisional|provisional.*aging_recovery.csv"):
        releases.read_recovery()
    (folder / "aging_recovery.csv").write_text(table.format(*["False"] * 13), encoding="utf-8")
    (folder / "numbers_aging_recovery.csv").write_text(numbers.replace("provisional,False", "provisional,True") + "aging_recovery,,,,stage_passes,1\n",
                                                       encoding="utf-8")
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*provisional|provisional.*numbers_aging_recovery.csv"):
        releases.read_recovery()


def test_small_release_note_recovery_paragraph_keeps_the_committed_text():
    """The status paragraph of release_small.md is the committed one on the committed recovery table, and says so when the table was not read."""
    import releases
    from rq2lib import release
    text = committed_bytes("release_small.md").decode("utf-8")
    generations = committed_generations()
    recovery = committed_recovery()
    pairs = releases.SMALL_PAIRS
    base_release = releases.base_release_of(pairs)
    args = (empty_stats(), generations, pairs, list(VERSIONS), 1000, False, AGING_FACTS, base_release)
    mine = note_paragraphs(releases.render_small_note(*args, recovery=recovery), "The aging parameter file is")
    assert mine == note_paragraphs(text, "The aging parameter file is") and len(mine) == 1
    unread = note_paragraphs(releases.render_small_note(*args, recovery=None), "The aging parameter file is")[0]
    assert "failed in part" not in unread and "was not read" in unread and unread.endswith("conditional on the curve held fixed.")


def small_text(generations, pairs):
    """The note of --set small for these pairs on empty statistics (the sentences that do not read the statistics)."""
    import releases
    return releases.render_small_note(empty_stats(), generations, pairs, list(VERSIONS), 1000, False, AGING_FACTS,
                                      releases.base_release_of(pairs), recovery=None)


def with_event(generations, label, month):
    """A copy of the generation table in which the generation has this event month on every version."""
    out = generations.copy()
    out.loc[out["generation"] == label, "event_month"] = month
    return out


# ---------------------------------------------------------------- review RWR-01: the base rows that releases.md repeats
def test_small_note_names_the_base_rows_that_releases_md_repeats():
    """The sentence on the base rows that repeat rows of releases.md is built from the base rows of the two runs, not typed: on the committed
    facts it names Gemma 1 to 2 and Mistral 7B v0.1 to 7B v0.2 (Gemma-2-9B and Mistral-7B are read around the same release in both runs, the
    pair Gemma 2 to 3 is read around another), for fewer pairs it names fewer, and the count word, title, alt text and heading follow len(pairs)."""
    import releases
    from rq2lib import release
    generations = committed_generations()

    def sentence(pairs):
        found = note_paragraphs(small_text(generations, pairs), "The pairs hold a matched base model")
        assert len(found) == 1
        return found[0]

    both = sentence(releases.SMALL_PAIRS)
    assert ("Two of the base rows (Gemma 1 to 2 and Mistral 7B v0.1 to 7B v0.2) repeat the rows of the same name in `releases.md`." in both)
    assert "Gemma 2 to 3" not in both and "Mistral 7B v0.1 to v0.2" not in both

    # independent of the stage: the base rows of the small run whose base and event month are also in the default run's base rows
    month = {r["generation"]: r["event_month"] for _, r in generations[generations["version"] == "no_swarm"].iterrows()}
    default = {(label, month[pair[2]]) for label, pair in release.BASE_RELEASE}
    repeated = [release.pair_name(pair) for label, pair in releases.base_release_of(releases.SMALL_PAIRS) if (label, month[pair[2]]) in default]
    assert repeated == ["Gemma 1 to 2", "Mistral 7B v0.1 to 7B v0.2"]

    gemma = releases.SMALL_PAIRS[4:5]
    assert gemma == (("Gemma", "Gemma 1", "Gemma 2"),)
    one = sentence(gemma)
    assert "One of the base rows (Gemma 1 to 2) repeats the row of the same name in `releases.md`." in one and "Mistral" not in one
    none = sentence(releases.SMALL_PAIRS[:4])   # Qwen 2.5 to 3 holds a base, but it is read around the release of Qwen 3, not Qwen 2.5
    assert "repeat" not in none and "releases.md" not in none and none.rstrip().endswith("no other of these pairs holds one.")

    four = small_text(generations, releases.SMALL_PAIRS[:4])
    assert four.splitlines()[0].startswith("# Release pulses of the four smaller pairs:")
    assert "![Effect of the release month for the four smaller pairs](release_small.png)" in four
    assert "\n## The four pairs\n" in four and "for the four other pairs of the release rule" in four
    assert "nine" not in four and "Nine" not in four
    nine = small_text(generations, releases.SMALL_PAIRS)
    assert nine.splitlines()[0].startswith("# Release pulses of the nine smaller pairs:") and "\n## The nine pairs\n" in nine


# ---------------------------------------------------------------- review RWR-02: a release in the month of the event is another release
def test_other_releases_keep_a_generation_released_in_the_month_of_the_event():
    """The list of other releases inside a window leaves out the newer generation of the pair by its label, not every generation at offset 0:
    on the committed data Mistral Mixtral has the event month of Mistral 7B v0.2 and is in the list of Mistral 7B v0.1 to 7B v0.2 at +0 months;
    the same holds in the detailed note and in the dotted lines of the figure."""
    import releases
    from rq2lib import release
    generations = committed_generations()
    small = small_text(generations, releases.SMALL_PAIRS)
    line = next(l for l in small.splitlines() if l.startswith("- Mistral 7B v0.1 to 7B v0.2:"))
    assert "Mistral Mixtral (+0 months, 608 children)" in line
    assert "Mistral 7B v0.2 (" not in line and "Mistral 7B v0.1 (-3 months, 4,902 children)" in line and "Mistral 7B v0.3 (+5 months, 2,721 children)" in line
    other = next(l for l in small.splitlines() if l.startswith("- Mistral 7B v0.2 to 7B v0.3:"))
    assert "Mistral Mixtral (-5 months, 608 children)" in other and "Mistral 7B v0.3 (" not in other

    llama = with_event(generations, "Llama 3.2", "2024-07")   # the month of Llama 3.1, the newer generation of Llama 3 to 3.1
    detail = releases.render_note(empty_stats(), llama, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS)
    line = next(l for l in detail.splitlines() if l.startswith("- Llama 3 to 3.1:"))
    assert "Llama 3.2 (+0 months, 9,610 children)" in line and "Llama 3.1 (" not in line and "Llama 3 (-3 months, 5,115 children)" in line
    alone = with_event(with_event(llama, "Llama 3.3", ""), "Llama 3", "")
    line = next(l for l in releases.render_note(empty_stats(), alone, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS).splitlines()
                if l.startswith("- Llama 3 to 3.1:"))
    assert "Llama 3.2 (+0 months" in line and "no other release" not in line

    event = release.month_index("2024-07")
    shares = pd.DataFrame([{"version": "no_swarm", "pair": "Llama 3 to 3.1", "side": side, "rel_month": rel, "month": release.month_text(event + rel),
                            "observed": 0.1, "predicted": 0.1, "effect": 0.0, "lo": -0.1, "hi": 0.1}
                           for side in ("old", "new") for rel in range(-6, 7)])
    fig = releases.figure(shares, llama, release.DETAIL_PAIRS[:1], ["no_swarm"])
    try:
        left = fig.axes[0]
        dotted = sorted(float(line.get_xdata()[0]) for line in left.lines if line.get_linestyle() == ":")
        names = [t.get_text().strip() for t in left.texts]
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)
    part = llama[(llama["version"] == "no_swarm") & (llama["family"] == "Llama") & (llama["event_month"] != "") & (llama["generation"] != "Llama 3.1")]
    want = sorted(float(release.month_index(m) - event) for m in part["event_month"] if abs(release.month_index(m) - event) <= 6)
    assert 0.0 in want and dotted == want
    assert "Llama 3.2" in names and "Llama 3.1" not in names


# ---------------------------------------------------------------- review RWR-03: a missing pair, side or month stops the run
def synthetic_results(pairs, base_release, drop_side=None, drop_month=None):
    """What the tasks of a run hand back, as far as the completeness check reads it: the generation rows of the committed table, a stats row
    per side and 13 share rows per side (the side drop_side = (version, pair text, side) is left out of both, the month drop_month = (version,
    pair text, side, rel_month) out of the share rows)."""
    generations = committed_generations()
    from rq2lib import release
    keys = [(release.pair_name(p), s) for p in pairs for s in ("old", "new")] + [(release.pair_name(p), f"base:{label}") for label, p in base_release]
    out = {}
    for v in VERSIONS:
        have = [(a, b) for a, b in keys if (v, a, b) != drop_side]
        out[v] = {"gen_rows": generations[generations["version"] == v].to_dict("records"),
                  "stats": [{"version": v, "pair": a, "side": b} for a, b in have],
                  "share_rows": [{"version": v, "pair": a, "side": b, "rel_month": r} for a, b in have for r in range(-6, 7)
                                 if (v, a, b, r) != drop_month]}
    return out


def test_completeness_check_names_what_is_missing():
    """A complete set of rows has no problem; a side that one version lacks, a month that a side lacks and a generation table whose rule does
    not give the frozen pairs are each named in a problem, and a set of rows without any side is named per version."""
    import releases
    from rq2lib import release
    pairs, base_release = releases.SMALL_PAIRS, releases.base_release_of(releases.SMALL_PAIRS)
    assert releases.completeness_problems(synthetic_results(pairs, base_release), list(VERSIONS), pairs, base_release) == []
    detail = synthetic_results(release.DETAIL_PAIRS, release.BASE_RELEASE)
    assert releases.completeness_problems(detail, list(VERSIONS), release.DETAIL_PAIRS, release.BASE_RELEASE) == []

    gone = ("quant_collapsed", "Gemma 1 to 2", "new")
    problems = releases.completeness_problems(synthetic_results(pairs, base_release, drop_side=gone), list(VERSIONS), pairs, base_release)
    assert len(problems) == 1 and "quant_collapsed" in problems[0] and "Gemma 1 to 2 new" in problems[0] and "full" not in problems[0]

    month = ("no_swarm", "Qwen 3 to 3.5", "old", 4)
    problems = releases.completeness_problems(synthetic_results(pairs, base_release, drop_month=month), list(VERSIONS), pairs, base_release)
    assert len(problems) == 1 and "no_swarm" in problems[0] and "Qwen 3 to 3.5 old" in problems[0] and "12" in problems[0] and "13" in problems[0]

    base_gone = ("full", "Mistral 7B v0.1 to 7B v0.2", "base:Mistral-7B")
    problems = releases.completeness_problems(synthetic_results(pairs, base_release, drop_side=base_gone), list(VERSIONS), pairs, base_release)
    assert len(problems) == 1 and "Mistral 7B v0.1 to 7B v0.2 base:Mistral-7B" in problems[0]

    moved = synthetic_results(pairs, base_release)
    for row in moved["no_swarm"]["gen_rows"]:
        if row["generation"] == "Qwen 3.5":
            row["children"] = 10   # below MIN_CHILDREN: the rule no longer gives Qwen 3 to 3.5
    problems = releases.completeness_problems(moved, list(VERSIONS), pairs, base_release)
    assert len(problems) == 1 and "Qwen 3 to 3.5" in problems[0] and "RELEASE_PAIRS" in problems[0]
    empty = releases.completeness_problems({v: {"gen_rows": [], "stats": [], "share_rows": []} for v in VERSIONS}, list(VERSIONS), pairs, base_release)
    assert len(empty) == len(VERSIONS) + 1 and all("no rows" in text for text in empty[:len(VERSIONS)]) and "RELEASE_PAIRS" in empty[-1]


class FakePool:
    """A stand-in for ProcessPoolExecutor that hands back one canned result per version in this process."""

    def __init__(self, **kwargs):
        pass

    def submit(self, fn, spec):
        done = {"gen_rows": [], "share_rows": [], "stats": [], "seconds": 0.0, "peak_mb": None,
                "aging": {"aging_point_id": "p", "aging_provisional": False, "aging_n_boot": 1000}}
        return SimpleNamespace(result=lambda: done)

    def shutdown(self, **kwargs):
        pass


def stub_the_inputs(monkeypatch, releases):
    """Replace the reads of main() that need the real data and the worker pool, so that main() runs on empty task results."""
    monkeypatch.setattr(releases.official, "read_official", lambda path: (pd.DataFrame(), "md5"))
    monkeypatch.setattr(releases.official, "check_inputs", lambda path: [])
    monkeypatch.setattr(releases.official, "check_counts", lambda *a: [])
    monkeypatch.setattr(releases.stagekit, "supplement_md5", lambda: "md5")
    monkeypatch.setattr(releases.aging_params, "read_aging_params", lambda version: None)
    monkeypatch.setattr(releases.load, "load_net", lambda *a, **k: object())
    monkeypatch.setattr(releases.events, "family_window", lambda net: (0, 86400))
    monkeypatch.setattr(releases, "read_recovery", lambda: None)
    monkeypatch.setattr(releases.aging_caveats, "read_cut", lambda versions: {v: dict(AGING_FACTS[v]) for v in versions})
    monkeypatch.setattr(releases, "ProcessPoolExecutor", FakePool)


def test_main_stops_before_writing_when_rows_are_missing(monkeypatch, tmp_path, capsys):
    """A run whose tasks bring no row for the pairs it promised exits 1 and writes nothing, for the detailed and the small pairs, and names
    what is missing; with --provisional it only warns and goes on to build the tables; the exit codes are in the docstring."""
    import releases
    stub_the_inputs(monkeypatch, releases)
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    for args, named in (((), "Llama 3 to 3.1 old"), (("--set", "small"), "Gemma 1 to 2 old")):
        monkeypatch.setattr(sys, "argv", ["releases.py", *args])
        assert releases.main() == 1
        err = capsys.readouterr().err
        assert "error:" in err and "no rows" in err and named in err and "RELEASE_PAIRS" in err
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def reached(rows):
        raise RuntimeError("reached the tables")
    monkeypatch.setattr(releases, "generations_frame", reached)
    monkeypatch.setattr(sys, "argv", ["releases.py", "--provisional"])
    with pytest.raises(RuntimeError, match="reached the tables"):
        releases.main()
    err = capsys.readouterr().err
    assert "warning:" in err and "no rows" in err and "error:" not in err

    exits = releases.__doc__.split("Exit codes:", 1)[1]
    assert "missing" in exits and "--provisional" in exits


def test_other_release_lists_and_base_sentence_are_the_committed_text():
    """On the committed generation table the sentence on the repeated base rows and the lists of other releases of both notes are the committed
    text, line for line (these sections read no statistics)."""
    import releases
    from rq2lib import release
    generations = committed_generations()

    def section(text):
        return [l for l in text.split("## Other releases inside the windows\n", 1)[1].split("\n\n")[0].splitlines() if l]

    small = committed_bytes("release_small.md").decode("utf-8")
    mine = small_text(generations, releases.SMALL_PAIRS)
    assert section(mine) == section(small) and len(section(mine)) == 9
    starts = ("The pairs hold a matched base model",)
    assert note_paragraphs(mine, *starts) == note_paragraphs(small, *starts) and len(note_paragraphs(small, *starts)) == 1
    detail = releases.render_note(empty_stats(), generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS)
    assert section(detail) == section(committed_bytes("releases.md").decode("utf-8")) and len(section(detail)) == 2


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


# ---------------------------------------------------------------- plan 07-11: the nine smaller pairs (--set small; D-10, D-13 cut list)
SMALL_OUTPUTS = ("release_small_shares.csv", "numbers_release_small.csv", "release_small.png", "release_small.md")
# written here from the plan, not derived from the stage: the five smaller pairs whose older or newer generation holds a matched base model
SMALL_WITH_BASE = {("Qwen", "Qwen 2.5", "Qwen 3"): "Qwen2.5-7B", ("Gemma", "Gemma 1", "Gemma 2"): "Gemma-2-9B",
                   ("Gemma", "Gemma 2", "Gemma 3"): "Gemma-2-9B", ("Mistral", "Mistral 7B v0.1", "Mistral 7B v0.2"): "Mistral-7B",
                   ("Mistral", "Mistral 7B v0.2", "Mistral 7B v0.3"): "Mistral-7B"}
SMALL_WITHOUT_BASE = (("Llama", "Llama 2", "Llama 3"), ("Qwen", "Qwen 1.5", "Qwen 2"), ("Qwen", "Qwen 3", "Qwen 3.5"),
                      ("Gemma", "Gemma 3", "Gemma 4"))


def test_small_set_is_the_rest():
    """`--set small` is exactly RELEASE_PAIRS without DETAIL_PAIRS (nine pairs, in rule order) and `--set detail` is unchanged."""
    import releases
    from rq2lib import release
    assert releases.SETS["small"] == tuple(p for p in release.RELEASE_PAIRS if p not in release.DETAIL_PAIRS)
    assert len(releases.SETS["small"]) == 9 and len(release.RELEASE_PAIRS) == 11
    assert releases.SETS["detail"] == release.DETAIL_PAIRS
    assert not set(releases.SETS["small"]) & set(releases.SETS["detail"])


def test_small_base_rows():
    """The pairs with a base row are those whose old or new generation holds a base or instruct id of groups.BASE_PAIRS (found with
    release.generation_of), and they are the five written in this test; the four others hold none."""
    import releases
    from rq2lib import groups, release
    got = releases.base_release_of(releases.SETS["small"])
    assert {pair: label for label, pair in got} == SMALL_WITH_BASE and len(got) == 5
    held = {label: {release.generation_of(i.split("/", 1)[-1]) for i in (base, instruct)} for label, base, instruct in groups.BASE_PAIRS}
    for pair in releases.SETS["small"]:
        has = {label for label, gens in held.items() if gens & {pair[1], pair[2]}}
        assert has == ({SMALL_WITH_BASE[pair]} if pair in SMALL_WITH_BASE else set()), pair
    assert set(releases.SETS["small"]) - set(SMALL_WITH_BASE) == set(SMALL_WITHOUT_BASE)


def test_zero_by_construction():
    """A side of one to three weighted models has every weight 0 in at least 2.5 percent of the draws; four or more do not."""
    import releases
    assert [releases.zero_by_construction(n) for n in (1, 2, 3, 4, 8)] == [True, True, True, False, False]


@pytest.fixture(scope="module")
def small(runs):
    """`--set small` into a copy of the folder of the detail run, twice (one and two workers)."""
    assert runs.first.returncode == 0, runs.first.stderr
    out = {}
    for name, workers in (("one", 1), ("two", 2)):
        res = runs.base / f"res_small_{name}"
        shutil.copytree(runs.res1, res)
        args = ("--set", "small", "--official", runs.base / "external" / "official_list.csv", "--reps", REPS, "--provisional", "--max-workers", workers)
        out[name] = (res, run(STAGE, *args, data=runs.data, results=res, cwd=runs.elsewhere))
    return out


def test_small_set_writes_own_files(runs, small):
    """`--set small` writes the four release_small files and leaves the five files of `--set detail` byte-identical; one and two workers
    write the same bytes; the repo's own results are untouched."""
    (one, done_one), (two, done_two) = small["one"], small["two"]
    assert done_one.returncode == 0, done_one.stderr
    assert done_two.returncode == 0, done_two.stderr
    names = {p.name for p in (one / "rq2").iterdir()}
    assert set(SMALL_OUTPUTS) <= names
    assert names - set(SMALL_OUTPUTS) == {p.name for p in (runs.res1 / "rq2").iterdir()}
    for name in OUTPUTS:
        assert (one / "rq2" / name).read_bytes() == (runs.res1 / "rq2" / name).read_bytes(), name
    for name in SMALL_OUTPUTS:
        assert (one / "rq2" / name).read_bytes() == (two / "rq2" / name).read_bytes(), name
    assert (one / "rq2" / "release_small.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert listing(REPO_RESULTS) == runs.before


def test_small_tables(small):
    """The share rows have the columns of the detail table, belong to the smaller pairs only and hold 13 months per side; the numbers file
    adds the weighted models of every side and the cut of the aging curve."""
    import releases
    from rq2lib import release
    res, done = small["one"]
    assert done.returncode == 0, done.stderr
    shares = table(res, "release_small_shares.csv")
    assert list(shares.columns) == SHARE_COLUMNS
    allowed = {release.pair_name(p) for p in releases.SETS["small"]}
    assert set(shares["pair"]) <= allowed and not set(shares["pair"]) & {release.pair_name(p) for p in release.DETAIL_PAIRS}
    for (_, _, _), part in shares.groupby(["version", "pair", "side"]):
        assert part["rel_month"].astype(int).tolist() == list(range(-6, 7))
    bases = shares[shares["side"].str.startswith("base:")]
    assert set(zip(bases["pair"], bases["side"])) <= {(release.pair_name(p), f"base:{label}") for p, label in
                                                      ((p, l) for p, l in ((pair, SMALL_WITH_BASE[pair]) for pair in SMALL_WITH_BASE))}
    numbers = table(res, "numbers_release_small.csv")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    assert set(numbers["stage"]) == {"release_small"} or set(numbers["stage"]) == {"releases"}
    weighted = numbers[numbers["name"] == "n_models_weighted"]
    assert len(weighted) > 0 and (weighted["value"].astype(float) >= 0).all()
    for name in ("aging_k_trunc", "aging_hit_share", "aging_point_id", "n_reps", "provisional"):
        assert name in set(numbers["name"]), name


def test_small_note(small):
    """The note names the nine pairs, which hold a matched base model and which do not, that the two detailed pairs are in releases.md,
    the limits that contain 0 by construction, the models left out and that the curve is applied above the cut it was fitted on."""
    import releases
    from rq2lib import release
    res, done = small["one"]
    assert done.returncode == 0, done.stderr
    text = (res / "rq2" / "release_small.md").read_text(encoding="utf-8")
    for pair in releases.SETS["small"]:
        assert release.pair_name(pair) in text, pair
    with_base = text.split("## The nine pairs", 1)[1].split("\n## ", 1)[0]
    assert "hold a matched base model" in with_base and "hold none" in with_base
    assert "releases.md" in text and "Llama 3 to 3.1" in text and "Qwen 2 to 2.5" in text
    for phrase in ("by construction", "## Models left out", "where it was not fitted", "no other of these pairs holds one", "release_small.png",
                   "describes what happened", "provisional"):
        assert phrase in text, phrase
    assert not CAUSAL.search(text), CAUSAL.search(text)
    assert not re.search(r"\bbecause\b", text, re.IGNORECASE)
    assert "\r" not in text and text.endswith("\n")


# ---------------------------------------------------------------- the uploader-only check beside the two-way limits (added after the results)
def tiny_study(n_months=30, n_nodes=6, n_uploaders=6):
    """A hand-made study: six models with a weight in every month, 600 hits; the hits of model 0 in months 10 to 16 come from two uploaders."""
    rng = np.random.default_rng(7)
    hit_parent = rng.integers(1, n_nodes, 600)
    hit_month = rng.integers(0, n_months, 600)
    hit_uploader = rng.integers(2, n_uploaders, 600)
    hit_parent[:14], hit_month[:14], hit_uploader[:14] = 0, np.tile(np.arange(10, 17), 2), np.repeat([0, 1], 7)
    study = {"n_nodes": n_nodes, "n_months": n_months, "months": np.arange(n_months, dtype=np.int64) + 600,
             "node": np.repeat(np.arange(n_nodes), n_months), "month": np.tile(np.arange(n_months), n_nodes),
             "w": rng.uniform(0.5, 2.0, n_nodes * n_months), "hit_parent": hit_parent, "hit_month": hit_month, "hit_uploader": hit_uploader,
             "hits_all": np.bincount(hit_month, minlength=n_months).astype(float)}
    ctx = {"version": "full", "net_key": "pooled4", "n_nodes": n_nodes, "n_uploaders": n_uploaders}
    sides = [{"pair": ("Llama", "Llama 3", "Llama 3.1"), "side": "old", "mask": np.array([1, 0, 0, 0, 0, 0], bool), "event_index": 10},
             {"pair": ("Llama", "Llama 3", "Llama 3.1"), "side": "new", "mask": np.array([0, 1, 1, 1, 0, 0], bool), "event_index": 10}]
    return study, ctx, sides


def test_uploader_draws_fix_parent_weights():
    """The uploader-only draws are bootstrap.draw_weights(ctx, r, mode="uploader"): every model weighs 1 and the uploader weights are those of
    the two-way draw of the same replicate."""
    import releases
    from rq2lib import bootstrap
    _, ctx, _ = tiny_study()
    got = list(releases.uploader_draws(ctx, 5))
    assert len(got) == 5
    for r, (wp, wu) in enumerate(got):
        two_wp, two_wu = bootstrap.draw_weights(ctx, r)
        assert (wp == 1).all() and len(wp) == ctx["n_nodes"]
        assert np.array_equal(wu, two_wu) and not np.array_equal(wp, two_wp)


def test_two_way_unchanged_by_the_check():
    """The second set of draws leaves the headline alone: the limits and the mean effect of the two-way draws are those of release.run_sides
    with the two-way draws alone, and the uploader-only limits are those of run_sides with the uploader-only draws alone."""
    import releases
    from rq2lib import bootstrap, release
    study, ctx, sides = tiny_study()
    reps = 12
    alone = release.run_sides(study, sides, (bootstrap.draw_weights(ctx, r) for r in range(reps)))
    only = release.run_sides(study, sides, (bootstrap.draw_weights(ctx, r, mode="uploader") for r in range(reps)))
    both = releases.run_both(study, sides, ctx, reps)
    for one, two, up, got in zip(alone, only, only, both):
        for key in one:
            assert np.array_equal(one[key], got[key], equal_nan=True), key
        assert np.array_equal(two["lo"], got["lo_uploader"], equal_nan=True) and np.array_equal(two["hi"], got["hi_uploader"], equal_nan=True)
        assert up["after_lo"] == got["after_lo_uploader"] and up["after_hi"] == got["after_hi_uploader"]
        assert len(got["lo_uploader"]) == release.N_REL
    assert np.isfinite([r["after_lo_uploader"] for r in both]).all()


def test_uploaders_counted_in_the_months_of_the_mean():
    """n_uploaders_after is the number of distinct uploaders of the side's hits in the months 0 to +6 after its event (the months of the
    mean effect): two for the old side (its hits of months 10 to 16 come from uploaders 0 and 1), none of its earlier or later hits count."""
    import releases
    study, ctx, sides = tiny_study()
    study["hit_parent"] = np.append(study["hit_parent"], [0, 0])   # a hit of the old side in month 9 and one in month 17: outside the months
    study["hit_month"] = np.append(study["hit_month"], [9, 17])
    study["hit_uploader"] = np.append(study["hit_uploader"], [5, 5])
    study["hits_all"] = np.bincount(study["hit_month"], minlength=study["n_months"]).astype(float)
    got = releases.run_both(study, sides, ctx, 3)
    assert got[0]["n_uploaders_after"] == 2
    inside = np.isin(study["hit_parent"], [1, 2, 3]) & (study["hit_month"] >= 10) & (study["hit_month"] <= 16)
    assert got[1]["n_uploaders_after"] == len(set(study["hit_uploader"][inside].tolist()))


def stat_row(version, pair, side, **over):
    """A statistics row of a side as the stage hands it to the note: a side of many models and uploaders, with limits that contain 0."""
    from rq2lib import release
    row = {"version": version, "family": pair[0], "pair": release.pair_name(pair), "side": side, "event_month": "2024-07",
           "gap_mean_before": 0.01, "gap_mean_after": 0.02, "observed_mean_before": 0.1, "observed_mean_after": 0.12,
           "predicted_mean_before": 0.09, "predicted_mean_after": 0.1, "n_months_before": 6, "n_months_after": 7,
           "effect_mean_after": 0.012, "effect_mean_after_lo": -0.01, "effect_mean_after_hi": 0.03,
           "effect_mean_after_lo_uploader": -0.005, "effect_mean_after_hi_uploader": 0.02, "n_uploaders_after": 40,
           "n_models_weighted": 12, "left_out": [], "children_left_out": 0, "n_models_left_out": 0}
    row.update(over)
    return row


def stats_for(pairs, base_release, change=lambda row: row):
    """The statistics frame of a note: every side of the pairs and the base rows on the three versions, each row passed through change."""
    rows = []
    for v in VERSIONS:
        for pair in pairs:
            rows += [stat_row(v, pair, side) for side in ("old", "new")]
        rows += [stat_row(v, pair, f"base:{label}") for label, pair in base_release]
    return pd.DataFrame([change(row) for row in rows])


def uploader_section(text):
    """The lines of the uploader-only section of a note, up to the next heading."""
    assert text.count(UPLOADER_HEADING) == 1
    return text.split(UPLOADER_HEADING + "\n", 1)[1].split("\n## ", 1)[0]


def test_few_uploaders_marked():
    """A side whose hits after the release come from at most three uploaders is marked in the uploader-only column and the section says why;
    a side that is flagged 0 by construction under the two-way limits but has more uploaders is not marked, and none of the others is."""
    import releases
    from rq2lib import release
    generations = committed_generations()

    def change(row):
        if row["version"] == "no_swarm" and row["pair"] == "Llama 3 to 3.1" and row["side"] == "old":
            return {**row, "n_models_weighted": 2, "n_uploaders_after": 2}
        if row["version"] == "no_swarm" and row["pair"] == "Qwen 2 to 2.5" and row["side"] == "new":
            return {**row, "n_models_weighted": 2, "n_uploaders_after": 31}
        return row

    stats = stats_for(release.DETAIL_PAIRS, release.BASE_RELEASE, change)
    text = releases.render_note(stats, generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS)
    section = uploader_section(text)
    rows = [line for line in section.split("### no_swarm", 1)[1].split("###", 1)[0].splitlines() if line.startswith("| ")]
    marked = [line for line in rows if "(at most three uploaders)" in line]
    assert len(marked) == 1 and marked[0].startswith("| Llama 3 to 3.1 | Llama 3 |") and marked[0].rstrip().endswith("| 2 |")
    flagged = next(line for line in rows if line.startswith("| Qwen 2 to 2.5 | Qwen 2.5 |"))
    assert "(0 by construction)" in flagged and "(at most three uploaders)" not in flagged and flagged.rstrip().endswith("| 31 |")
    assert "at most three uploaders" in section.split("###", 1)[0] and "no hit" in section.split("###", 1)[0]
    other = section.split("### full", 1)[1].split("###", 1)[0]
    assert "(at most three uploaders)" not in other and "(0 by construction)" not in other


def test_uploader_section_labelled():
    """Both notes carry the section headed as a check added after the results were seen, one paragraph on what each set of limits resamples,
    and a table per version with the five columns; releases.md puts it before 'What this is and is not', release_small.md after 'Limits of this
    reading', and the paragraphs that other tests pin stay their own paragraphs."""
    import releases
    from rq2lib import release
    generations = committed_generations()
    recovery = committed_recovery()
    detail = releases.render_note(stats_for(release.DETAIL_PAIRS, release.BASE_RELEASE), generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False,
                                  AGING_FACTS, recovery=recovery)
    pairs = releases.SMALL_PAIRS
    base_release = releases.base_release_of(pairs)
    small = releases.render_small_note(stats_for(pairs, base_release), generations, pairs, list(VERSIONS), 1000, False, AGING_FACTS, base_release)
    for text, rows in ((detail, 2 * 2 + 4), (small, 2 * 9 + 5)):
        section = uploader_section(text)
        first = section.split("\n\n")[0].strip()
        for phrase in ("added after the results were seen", "Poisson(1) weight to every model and every uploader", "keeps the weight of every model at 1",
                       "draws only the uploaders", "no longer 0 by construction", "changes no headline number"):
            assert phrase in first, phrase
        assert section.count(UPLOADER_HEADER) == len(VERSIONS)
        assert [line.strip() for line in section.splitlines() if line.startswith("### ")] == [f"### {v}" for v in VERSIONS]
        assert len([line for line in section.splitlines() if line.startswith("| ") and line != UPLOADER_HEADER]) == len(VERSIONS) * rows
        assert not CAUSAL.search(section) and not re.search(r"\bbecause\b", section, re.IGNORECASE)
    assert detail.index(UPLOADER_HEADING) < detail.index("## What this is and is not")
    assert detail.index("## Other releases inside the windows") < detail.index(UPLOADER_HEADING)
    assert small.index("## Limits of this reading") < small.index(UPLOADER_HEADING) < small.index("## The nine pairs")
    starts = ("For the Llama 3 to 3.1", "The limits of a matched base", "The gap describes", "The aging parameter file is")
    committed = note_paragraphs(committed_bytes("releases.md").decode("utf-8"), *starts)
    assert note_paragraphs(detail, *starts) == committed


def test_uploader_columns_for_every_side(runs, small):
    """A fixture run of both sets writes lo_uploader and hi_uploader in every share row and the three new names for every side; the committed
    columns and names keep their order at the front of the tuples of the stage."""
    import releases
    assert list(releases.SHARE_COLUMNS[:len(COMMITTED_SHARE_COLUMNS)]) == COMMITTED_SHARE_COLUMNS and list(releases.SHARE_COLUMNS) == SHARE_COLUMNS
    assert releases.STAT_NAMES[:len(COMMITTED_STAT_NAMES)] == COMMITTED_STAT_NAMES
    assert set(releases.STAT_NAMES[len(COMMITTED_STAT_NAMES):]) == set(UPLOADER_NAMES)
    assert set(releases.SHARE_FLOATS) >= set(UPLOADER_COLUMNS)
    for res, shares_name, numbers_name, note_name in ((runs.res1, "release_shares.csv", "numbers_releases.csv", "releases.md"),
                                                      (small["one"][0], "release_small_shares.csv", "numbers_release_small.csv", "release_small.md")):
        shares, numbers = table(res, shares_name), table(res, numbers_name)
        assert list(shares.columns) == SHARE_COLUMNS
        sides = shares.groupby(["version", "pair", "side"])
        for _, part in sides:
            assert part["rel_month"].astype(int).tolist() == list(range(-6, 7))
            shown = part[part["effect"] != ""]
            assert len(shown) == 0 or (shown["lo_uploader"] != "").any()   # a side without any month with a gap has no limits to write
        series = numbers[numbers["name"] == "effect_mean_after"].set_index(["version", "family", "series"]).index
        for name in UPLOADER_NAMES:
            assert set(numbers.loc[numbers["name"] == name].set_index(["version", "family", "series"]).index) == set(series), name
        counts = numbers[numbers["name"] == "n_uploaders_after"]["value"].astype(int)
        assert len(counts) == len(series) == sides.ngroups and (counts >= 0).all()
        text = (res / "rq2" / note_name).read_text(encoding="utf-8")
        assert UPLOADER_HEADING in text and text.count(UPLOADER_HEADER) == len(VERSIONS)


# ---------------------------------------------------------------- the degree cut of the aging curve in releases.md
def committed_cut():
    """The cut of the aging curve of every version as the committed numbers_release_small.csv holds it (written by the stage from the fit rows)."""
    frame = committed_frame("numbers_release_small.csv")
    out = {}
    for v in VERSIONS:
        part = frame[(frame["version"] == v) & (frame["series"] == "") & (frame["family"] == "")].set_index("name")["value"]
        out[v] = {"aging_k_trunc": int(part["aging_k_trunc"]), "aging_hit_share": float(part["aging_hit_share"])}
    return out


def test_release_note_has_cut_sentence():
    """render_note given the cut holds aging_caveats.cut_sentence as its own paragraph directly after the paragraph 'The gap describes' under
    'What this is and is not'; without the cut there is none; the bullet 'Degree cut.' of release_small.md is the committed one."""
    import releases
    from rq2lib import aging_caveats, release
    generations = committed_generations()
    recovery = committed_recovery()
    cut = committed_cut()
    sentence = aging_caveats.cut_sentence("the predicted shares", cut, list(VERSIONS))
    text = releases.render_note(empty_stats(), generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS, recovery=recovery, cut=cut)
    paragraphs = text.split("\n\n")
    where = next(i for i, p in enumerate(paragraphs) if p.startswith("The gap describes"))
    assert paragraphs[where + 1] == sentence and paragraphs.count(sentence) == 1
    assert text.index("## What this is and is not") < text.index(sentence) < text.index("## Inputs and status")
    assert "2,051 children on `full`" in sentence and "3,077 children on `quant_collapsed`" in sentence and "k_trunc" in sentence
    bare = releases.render_note(empty_stats(), generations, release.DETAIL_PAIRS, list(VERSIONS), 1000, False, AGING_FACTS, recovery=recovery)
    assert sentence not in bare and bare.replace("\n\n" + sentence, "") == text.replace("\n\n" + sentence, "")
    pinned = ("For the Llama 3 to 3.1", "The limits of a matched base", "The gap describes", "The aging parameter file is")
    assert note_paragraphs(text, *pinned) == note_paragraphs(committed_bytes("releases.md").decode("utf-8"), *pinned)

    pairs = releases.SMALL_PAIRS
    facts = {v: {**AGING_FACTS[v], **cut[v]} for v in VERSIONS}
    small = releases.render_small_note(empty_stats(), generations, pairs, list(VERSIONS), 1000, False, facts, releases.base_release_of(pairs),
                                       recovery=recovery)
    mine = [line for line in small.splitlines() if line.startswith("- Degree cut. ")]
    theirs = [line for line in committed_bytes("release_small.md").decode("utf-8").splitlines() if line.startswith("- Degree cut. ")]
    assert len(mine) == 1 and mine == theirs


def test_main_stops_before_writing_when_the_cut_cannot_be_read(monkeypatch, tmp_path, capsys):
    """A numbers_aging.csv without the cut of a version stops main() with exit 1 and a message that names the file, before any task starts and
    before anything is written, for both sets."""
    import releases
    stub_the_inputs(monkeypatch, releases)

    def broken(versions):
        raise ValueError("numbers_aging.csv has no k_trunc row of the joint headline fit on full")
    monkeypatch.setattr(releases.aging_caveats, "read_cut", broken)
    started = []
    monkeypatch.setattr(releases, "ProcessPoolExecutor", lambda **kwargs: started.append(kwargs))
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    for args in ((), ("--set", "small")):
        monkeypatch.setattr(sys, "argv", ["releases.py", *args])
        assert releases.main() == 1
        assert "error:" in capsys.readouterr().err
        assert not started and not [p for p in tmp_path.rglob("*") if p.is_file()]
