"""Checks of the committed choice of the simulator step (marked `data`; MODEL-03; D-07, D-08), plan 08-06.

rq2_growth/ladder_step.py is tested on a fixture in tests/test_ladder_step.py; this module reads what the real run committed
(results/rq2/ladder_step.csv, numbers_ladder_step.csv and ladder_step.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree). It
checks that the table is complete (every rung, statistic and step on no_swarm; the candidate step and the next finer one on full and quant_collapsed),
that the choice follows from the committed ratios by the rule written out again here (no import of the stage), that no value of the real network is in
the files, and that the commit that closed the degree-shape rule is an ancestor of the commit that added the table. Nothing is judged about the step.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_step_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["version", "class", "rung", "statistic", "counted", "divisor", "against", "shift", "band", "ratio", "tolerance", "passes"]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
CHECKS = ("full", "quant_collapsed")
DIVISORS = {"aged": (1, 2, 4, 8, 16, 32), "aging_free": (1, 2, 4)}
RUNGS = {"aged": ("M3", "joint"), "aging_free": ("M0", "M1", "M1p", "M2", "gamma")}
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SHOWN = ("top20_overlap_median", "young_share", "kmax_over_n")
TOLERANCE = 0.25
STEP = 0.000625
STAMP = "e5bf8b025724d101df98add20c3e38f0"


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def table():
    got = frame("ladder_step.csv")
    for column in ("divisor", "against"):
        got[column] = got[column].astype(int)
    for column in ("shift", "band", "ratio", "tolerance"):
        got[column] = got[column].astype(float)
    got["counted"], got["passes"] = got["counted"] == "True", got["passes"] == "True"
    return got


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_ladder_step.csv")


def pairs(divisors):
    """(step, next finer) and (step, finest) for every step but the finest, once each."""
    out = []
    for i, d in enumerate(divisors[:-1]):
        out.append((d, divisors[i + 1]))
        if divisors[i + 1] != divisors[-1]:
            out.append((d, divisors[-1]))
    return out


def passing(rows):
    return bool((rows[rows["counted"]]["ratio"] < TOLERANCE).all())


def decide(table, cls):
    """(divisor, checked_on, tried) of one class from the committed ratios: the rule of the plan, written out again.

    tried lists the candidates (steps that pass on no_swarm against the next finer and the finest step) that were looked at, coarsest first; every
    one but the finest has its shift to the next finer step read on full and quant_collapsed.
    """
    ds = DIVISORS[cls]
    base = table[(table["version"] == "no_swarm") & (table["class"] == cls)]
    cands = [d for i, d in enumerate(ds[:-1]) if passing(base[(base["divisor"] == d) & base["against"].isin({ds[i + 1], ds[-1]})])]
    tried = []
    for d in cands:
        nxt = ds[ds.index(d) + 1]
        tried.append((d, nxt))
        ok = all(passing(table[(table["version"] == v) & (table["class"] == cls) & (table["divisor"] == d) & (table["against"] == nxt)]) for v in CHECKS)
        if ok:
            return d, "no_swarm, full, quant_collapsed", tried
    return ds[-1], "not checked: the finest step that was run", tried


def test_rows_complete(table, numbers):
    """Every rung, statistic and step on no_swarm; the tried candidates with the next finer step on full and quant_collapsed; 30 seeds, not provisional."""
    assert list(table.columns) == COLUMNS
    assert set(table["version"]) <= set(VERSIONS) and (table["tolerance"] == TOLERANCE).all()
    value = dict(zip(numbers[numbers["version"] == ""]["name"], numbers[numbers["version"] == ""]["value"]))
    assert value["n_seeds"] == "30" and value["provisional"] == "False" and int(value["n_rows"]) == len(table)
    assert list(numbers["stage"].unique()) == ["ladder_step"]
    for cls in DIVISORS:
        mine = table[table["class"] == cls]
        assert set(mine["rung"]) == set(RUNGS[cls])
        want = {(v, r, s, d, a) for v in ("no_swarm",) for r in RUNGS[cls] for s in COUNTED + SHOWN for d, a in pairs(DIVISORS[cls])}
        _, _, tried = decide(table, cls)
        want |= {(v, r, s, d, a) for v in CHECKS for r in RUNGS[cls] for s in COUNTED + SHOWN for d, a in tried}
        got = list(zip(mine["version"], mine["rung"], mine["statistic"], mine["divisor"], mine["against"]))
        assert len(got) == len(set(got)) and set(got) == want, cls
        assert set(mine[mine["statistic"].isin(COUNTED)]["counted"]) == {True} and set(mine[mine["statistic"].isin(SHOWN)]["counted"]) == {False}
    rank = list(table["version"].map({v: i for i, v in enumerate(VERSIONS)}))
    assert rank == sorted(rank)


def test_choice_recomputed(table, numbers):
    """The rule written out again on the committed ratios gives the committed steps, the check versions and the passes column."""
    value = dict(zip(numbers[numbers["version"] == ""]["name"], numbers[numbers["version"] == ""]["value"]))
    for cls in DIVISORS:
        divisor, checked_on, _ = decide(table, cls)
        assert int(value[f"chosen_divisor_{cls}"]) == divisor and value[f"checked_on_{cls}"] == checked_on, cls
        assert float(value[f"chosen_step_{cls}"]) == pytest.approx(STEP / divisor, rel=1e-7)
    off = table[(table["ratio"] < TOLERANCE) != table["passes"]]   # only a ratio that the 8 written digits round to 0.25 may differ from its flag
    assert ((off["ratio"] - TOLERANCE).abs() < 1e-7).all() and not off["counted"].any(), off.to_string()
    live = table[table["band"] > 0]
    assert (live["ratio"] - live["shift"] / live["band"]).abs().max() < 1e-6
    assert (table[table["band"] == 0]["ratio"].isin([0.0, float("inf")])).all()
    assert value["rule_stamp"] == STAMP and value["tolerance"] == "0.25" and float(value["sim_step_default"]) == pytest.approx(STEP)


def test_no_real_value_committed(table, numbers):
    """The table has the columns of the design, the numbers file names no real value or median, and the note has no statistic of the real network."""
    assert list(table.columns) == COLUMNS
    assert not [n for n in numbers["name"] if "real" in n or "median" in n], sorted(set(numbers["name"]))
    assert set(numbers["family"]) == {""} and set(numbers["stage"]) == {"ladder_step"}
    text = blob("ladder_step.md").decode("utf-8")
    assert "never reads the real network" in text and "Largest ratio per version, rung and step" in text
    for base in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert base in text
    assert "ladder_table" not in text and "Provisional run" not in text and STAMP in text
    from rq2lib import validation_rule
    assert validation_rule.rule_stamp() == STAMP


def test_note_says_where_the_scored_median_does_not_pass(table):
    """The check read the mean of the monthly overlaps, the scores their median (WR-02): the note says so and lists every row of the median that does not pass."""
    text = blob("ladder_step.md").decode("utf-8")
    part = text.split("## The overlap: the mean here, the median in the scores", 1)[1].split("\n## ", 1)[0]
    lost = table[(table["statistic"] == "top20_overlap_median") & ~table["passes"]]
    said = [line for line in part.split("\n") if line.startswith("- ")]
    assert len(said) == max(len(lost), 1)
    for r in lost.to_dict("records"):
        assert any(line.startswith(f"- {r['version']} {r['rung']}: step 1/{r['divisor']} against 1/{r['against']}, ratio {r['ratio']:.3g}") for line in said), r


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)


def test_order_of_commits():
    """The commit that wrote the owner's decision into SHAPE_DECISION is an ancestor of the commit that added ladder_step.csv."""
    closed = git("log", "--reverse", "--format=%H", "-S2026-12-20, the owner", "--", "rq2_growth/rq2lib/validation_rule.py")
    added = git("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/ladder_step.csv")
    assert closed.returncode == 0 and added.returncode == 0
    first, table_commit = closed.stdout.split()[0], added.stdout.split()[-1]
    assert first != table_commit
    assert git("merge-base", "--is-ancestor", first, table_commit).returncode == 0
    assert git("log", "-1", "--format=%s", first).stdout.startswith("feat(08-05)")
