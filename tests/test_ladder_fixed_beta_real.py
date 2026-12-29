"""Checks of the committed run of the optional rung, M1' at the upper limit of the measured beta (marked `data`; MODEL-01, MODEL-02; D-02, D-03, D-07), plan 08-18.

rq2_growth/ladder_fixed_beta.py and the rung are tested on fixtures in tests/test_ladder_fixed_beta.py; this module reads what was committed (results/rq2/
ladder_params.csv, numbers_ladder_fixed_beta.csv and the ladder tables) as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree). It checks that the refit
gives back the measured a at the measured beta for the pooled network and the four families of every version, that the beta of the file is the upper limit of the measured
one and nothing else, and that the ladder with eight rungs is the ladder of plans 08-07 and 08-08 with rows added: the rows of the seven required rungs, the rows of the four
matched base models and the verdict of D-07 are, byte for byte, those of the commits that first held them.

The tests of the tables skip while the committed table holds the seven rungs only (the run is on the cut list of D-02); a skip here means that it was not made.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_fixed_beta_real.py -m data -q -rs
"""
import sys
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import git_history

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
GROUPS = ("pooled", "Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
UPPER = "M1p_upper"
NETWORKS_COMMIT = "feat(08-07): 100 networks per rung, version and group"
TABLE_COMMIT = "feat(08-08): validation table of the ladder on the three versions"


@lru_cache(maxsize=None)
def text(name, ref="HEAD"):
    return git_history.blob_at(ref, f"results/rq2/{name}").decode("utf-8")


def frame(name):
    return pd.read_csv(StringIO(text(name)), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def eight():
    """Lines of the committed ladder_table.csv; skips when the optional rung is not in it."""
    lines = text("ladder_table.csv").splitlines()
    if not any(f",{UPPER}," in line for line in lines):
        pytest.skip(f"{UPPER} is not in the committed ladder_table.csv: the optional run of plan 08-18 was not made (D-02)")
    return lines


def without(lines):
    return [line for line in lines if f",{UPPER}," not in line]


def kernel_of(version, group):
    """The free-beta headline row of a group in the committed params file, picked here."""
    rows = frame(f"params_{version}.csv")
    rows = rows[(rows["group"] == group) & (rows["series"] == "all") & (rows["fit"] == "headline") & (rows["window"] == "family")]
    assert len(rows) == 1
    return rows.iloc[0]


# ---------------------------------------------------------------- the refit
@pytest.mark.parametrize("version", VERSIONS)
def test_point_a_is_recovered(version):
    """The refit run again on the real network gives the measured a at the measured beta (1e-5 relative) for five groups, and the committed a at the upper limit."""
    if str(ROOT / "rq2_growth") not in sys.path:
        sys.path.insert(0, str(ROOT / "rq2_growth"))
    import ladder_fixed_beta
    done = {rows[1]["group"]: (rows[1], rows[0], {name: value for *_, name, value in numbers}) for rows, numbers in ladder_fixed_beta.refit_version(version)}
    assert tuple(done) == GROUPS
    table = frame("ladder_params.csv")
    for group, (row, one, value) in done.items():
        measured = kernel_of(version, group)
        assert value["a_refit_at_measured_beta"] == pytest.approx(float(measured["a"]), rel=1e-5), group
        assert row["n_hits"] == int(measured["n_hits"]) and row["k_trunc"] == int(measured["k_trunc"]), group
        for got in (row, one):
            mine = table[(table["version"] == version) & (table["group"] == group) & (table["row"] == got["row"])]
            assert len(mine) == 1 and float(mine["a"].iloc[0]) == pytest.approx(got["a"], rel=1e-6), group
        spread = frame(f"fitness_params_{version}.csv").set_index("group").loc[group, "lognormal_sigma"]
        assert value["sigma_refit_under_measured_kernel"] == pytest.approx(float(spread), rel=1e-5) and float(mine["sigma"].iloc[0]) == pytest.approx(one["sigma"], rel=1e-6), group
        assert one["beta"] == 1.0 and value["loglik_gain"] > 0, group   # the measured a is not the best one at beta 1


def test_beta_is_the_upper_limit():
    """15 rows of M1p_upper, each at the beta_hi of its own kernel row, above the measured beta and far below the joint fit's, with a larger a than the measured one and none on a bound."""
    table = frame("ladder_params.csv")
    assert list(zip(table["version"], table["group"], table["row"])) == [(v, g, r) for v in VERSIONS for g in GROUPS for r in ("m1_m2", "m1p_upper")]
    table = table[table["row"] == "m1p_upper"]
    assert set(table["provisional"]) == {"False"} and set(table["a_at_bound"]) == {"False"} and set(table["note"]) == {""}
    joint = {v: frame(f"aging_params_{v}.csv") for v in VERSIONS}
    for row in table.to_dict("records"):
        kernel, key = kernel_of(row["version"], row["group"]), (row["version"], row["group"])
        assert row["beta"] == kernel["beta_hi"] and float(row["beta"]) > float(kernel["beta"]), key
        assert float(row["a"]) > float(kernel["a"]) and f"params_{row['version']}.csv" in row["beta_source"] and "beta_hi" in row["beta_source"], key
        if row["group"] == "pooled":
            other = joint[row["version"]]
            assert float(row["beta"]) < other.loc[other["fit"] == "joint", "beta"].astype(float).min() - 0.05, key
    numbers = frame("numbers_ladder_fixed_beta.csv")
    numbers = numbers[numbers["series"] == "m1p_upper"].set_index(["version", "family", "name"])["value"]
    for row in table.to_dict("records"):
        at = (row["version"], row["group"])
        assert float(numbers[(*at, "a_refit_at_measured_beta")]) == pytest.approx(float(numbers[(*at, "a_measured")]), rel=1e-5) and numbers[(*at, "a_upper")] == row["a"]


# ---------------------------------------------------------------- the ladder with eight rungs
def test_required_rows_unchanged(eight):
    """The rows of the required rungs but M1 and M2, which were corrected after the first score, are those of the commits of plans 08-07 and 08-08; the optional rung adds 11 rows a
    version and 500 networks a version."""
    same = lambda lines: [line for line in lines if ",M1," not in line and ",M2," not in line]  # noqa: E731
    networks, table = git_history.require_commit(NETWORKS_COMMIT), git_history.require_commit(TABLE_COMMIT)
    for name, commit, added in (("ladder_networks.csv", networks, 1500), ("ladder_table.csv", table, 33), ("ladder_shape.csv", table, None)):
        now, then = text(name).splitlines(), text(name, commit).splitlines()
        assert same(without(now)) == same(then) and len(same(then)) < len(then), name
        assert len(now) - len(then) == added if added else len(now) > len(then), name
    ladder, nets = frame("ladder_table.csv"), frame("ladder_networks.csv")
    mine = ladder[ladder["rung"] == UPPER]
    assert set(mine["n_networks"]) == {"100"} and set(mine["status"]) == {"scored"} and set(mine["provisional"]) == {"False"}
    cells = nets[nets["rung"] == UPPER].groupby(["version", "group"])["seed"].nunique()
    assert len(cells) == 15 and set(cells) == {100}


def test_base_rows_unchanged(eight):
    """The four matched base models have the real rows of the 08-08 commit on every version, and one simulated cell, n/a, that holds for all eight rungs."""
    from rq2lib import score_table
    base = lambda lines: [line for line in lines if ",base:" in line]  # noqa: E731
    assert base(eight) == base(text("ladder_table.csv", git_history.require_commit(TABLE_COMMIT)).splitlines()) and len(base(eight)) == 3 * 4 * 6
    rows = frame("ladder_table.csv")
    rows = rows[rows["group"].str.startswith("base:")]
    assert set(rows["rung"]) == {"n/a"} and set(rows["median"]) == {""} and rows["note"].str.contains(score_table.BASE_REASON, regex=False).all()
    note = text("ladder_table.md")
    for version in VERSIONS:
        for label in BASES:
            found = [line for line in note.splitlines() if line.startswith(f"| {version} | {label} |")]
            assert len(found) == 1 and found[0].endswith("| n/a |"), (version, label)
    assert score_table.BASE_REASON in note


def test_verdict_unchanged(eight):
    """The votes, the wins and the verdict of D-07 are the lines of the 08-08 commit: the optional rung has no part in them."""
    pick = lambda lines: [line for line in lines if ",verdict," in line or ",vote," in line]  # noqa: E731
    now, then = (pick(text("numbers_ladder_table.csv", ref).splitlines()) for ref in ("HEAD", git_history.require_commit(TABLE_COMMIT)))
    assert now == then and len(now) > 15
    said = next(line for line in now if ",verdict,text," in line)
    verdict = pd.read_csv(StringIO(text("numbers_ladder_table.csv").splitlines()[0] + "\n" + said))["value"].iloc[0]
    assert f"Verdict: {verdict}" in text("ladder_table.md")


def test_note_says_it_was_run(eight):
    """The note says that the run was made, gives the limits it was made at, and counts 120 comparisons and 12,000 networks."""
    from rq2lib import score_table
    note, table = text("ladder_table.md"), frame("ladder_params.csv")
    assert score_table.DONE_UPPER in note and score_table.CUT_UPPER not in note
    for version in VERSIONS:
        beta = table[(table["version"] == version) & (table["group"] == "pooled")]["beta"].iloc[0]
        assert f"{version} {float(beta):.3g}" in note.split("M1′ upper is the same rule")[1].split("\n")[0], version
    assert note.startswith("Of 120 comparisons") and "of the 12,000 networks that were read" in note
    fails = frame("ladder_table.csv")
    for version in VERSIONS:
        mine = fails[(fails["version"] == version) & (fails["rung"] == UPPER) & (fails["role"] == "counted")]
        line = [x for x in note.split("\n\n")[0].split("\n") if x.startswith(f"On {version}, M1' at the upper limit of beta ")]
        assert len(mine) == 5 and len(line) == 1 and line[0].count("; miss ") == (mine["fails"] == "True").sum(), version
    assert np.isfinite(fails.loc[fails["rung"] == UPPER, "median"].astype(float)).all()
