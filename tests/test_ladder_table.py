"""Tests of the validation table of the growth-model ladder (MODEL-03; D-06, D-07, D-08, D-09, D-15), plan 08-08.

rq2lib/score_table.py turns the replicate arrays of the networks of every rung and the real values into rows, votes and the fixed sentences of
the note; rq2_growth/ladder_table.py reads the replicate files, scores them, and writes the table, the note and two figures. The rule itself
(rq2lib/validation_rule.py) is tested in tests/test_validation_rule.py and not changed here.

The tests build their own small world: hand-made replicate arrays with known values, written under the stamp of hand-made tasks into a temporary
data folder, and hand-made real values. The rule is written out again in the tests (numpy percentiles, the largest gap of the curves).

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_table.py -m "not data and not slow"
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
AGED = ("M3", "joint")
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SHOWN = ("young_share", "depth:Llama", "depth:Mistral", "depth:Qwen", "depth:Gemma")
ORDER = COUNTED + SHOWN + ("tail_slope",)
N_SEEDS = 6                      # networks per cell of the hand-made world
RULE_STAMP = "stamp-of-the-closed-rule"


def lazy():
    """The two modules under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from rq2lib import score_table
    import ladder_table
    return score_table, ladder_table


# ---------------------------------------------------------------- the hand-made world
def rng_of(*key):
    """A numpy generator whose stream is the md5 of the key, so every value of the world is fixed and independent of the code under test."""
    return np.random.default_rng(int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:12], 16))


CENTRE = {"M0": 0.30, "M1": 0.42, "M1p": 0.42, "M2": 0.46, "M3": 0.50, "joint": 0.55, "gamma": 0.70}   # where the ensembles of a rung sit
REAL_LEAF = 0.48


def hist_of(rung, version, group, index):
    """(k, n): the models with k children, k = 0 to 59; the tail of a rung is a little heavier or lighter, with noise per network."""
    rng = rng_of("hist", rung, version, group, index)
    k = np.arange(60)
    decay = 2.5 + 3.0 * CENTRE[rung]
    n = np.maximum(1, np.round(5000.0 * np.exp(-k / decay) * (1.0 + 0.02 * rng.standard_normal(60)))).astype(np.int64)
    return k.astype(np.int64), n


def arrays_of(version, group, rung, index, depth=None, overlap_nan=False):
    """The replicate arrays of one hand-made network, the names of ladder_runs.measure that the table reads."""
    rng = rng_of("net", version, group, rung, index)
    k, n = hist_of(rung, version, group, index)
    series = np.clip(CENTRE[rung] + 0.05 * rng.standard_normal(34), 0, 1)
    series[0] = np.nan
    if overlap_nan:
        series[:] = np.nan
    return {"hist_k": k, "hist_n": n, "n_nodes": np.array(1000 + index), "n_edges": np.array(900),
            "leaf_share": np.array(CENTRE[rung] + 0.01 * rng.standard_normal()), "top10_share": np.array(0.1 + 0.2 * CENTRE[rung] + 0.005 * rng.standard_normal()),
            "overlap_new": series, "young": np.array(int(50 + 100 * CENTRE[rung])), "young_hits": np.array(400),
            "mean_depth": np.array((2.0 + CENTRE[rung] + 0.02 * rng.standard_normal()) if depth is None else depth),
            "alpha5": np.array(2.0 + CENTRE[rung] + 0.01 * rng.standard_normal()), "alpha5_tail": np.array(80 + index),
            "n_m_capped": np.array(0), "n_edges_short": np.array(0), "n_fallback_slots": np.array(0)}


def real_of(version):
    """Hand-made real values of a version, in the structure of ladder_table.real_values."""
    k, n = hist_of("M2", version, "real", 0)
    return {"hist": (k, n), "leaf_share": REAL_LEAF, "top10_share": 0.27, "top20_overlap": 0.6, "young_share": 0.25, "tail_slope": 2.7,
            "depth": {f: 2.5 + 0.1 * i for i, f in enumerate(FAMILIES)}, "n_nodes": 90_000,
            "n_nodes_family": {f: 20_000 + 1000 * i for i, f in enumerate(FAMILIES)}}


def networks_of(versions=VERSIONS, rungs=RUNGS, n=N_SEEDS):
    """{(version, group, rung): [arrays, ...]} for the pooled group and the four families."""
    return {(v, g, r): [arrays_of(v, g, r, i) for i in range(n)] for v in versions for g in ("pooled",) + FAMILIES for r in rungs}


def steps_of(rungs=RUNGS):
    return {r: (0.000625 if r in AGED else 0.00015625) for r in rungs}


def rows_of(**kwargs):
    score_table, _ = lazy()
    versions = kwargs.pop("versions", VERSIONS)
    rungs = kwargs.pop("rungs", RUNGS)
    absent = kwargs.pop("absent", None)
    nets = kwargs.pop("networks", None) or networks_of(versions, rungs)
    return score_table.score_rows({v: real_of(v) for v in versions}, nets, steps_of(rungs), rungs=rungs, absent=absent)


def cell(rows, version, rung, statistic):
    found = [r for r in rows if (r["version"], r["rung"], r["statistic"]) == (version, rung, statistic)]
    assert len(found) == 1, (version, rung, statistic, len(found))
    return found[0]


# ---------------------------------------------------------------- Task 1: rows
def test_rows_complete():
    """Per version, rung and statistic exactly one row, with its role; the order is fixed; the columns are SCORE_COLUMNS."""
    score_table, _ = lazy()
    rows = rows_of()
    assert len(rows) == 3 * 7 * 11
    expected = [(v, r, s) for v in VERSIONS for r in RUNGS for s in ORDER]
    assert [(x["version"], x["rung"], x["statistic"]) for x in rows] == expected
    roles = {s: "counted" for s in COUNTED} | {s: "shown" for s in SHOWN} | {"tail_slope": "diagnostic"}
    assert all(x["role"] == roles[x["statistic"]] for x in rows)
    assert all(x["status"] == "scored" and x["n_networks"] == N_SEEDS for x in rows)
    assert tuple(score_table.SCORE_COLUMNS) == ("version", "group", "rung", "statistic", "role", "status", "step", "n_networks", "real", "median", "lo", "hi",
                                                "fails", "direction", "miss", "miss_rel", "closeness", "note", "provisional")
    assert all(set(x) == set(score_table.SCORE_COLUMNS) for x in rows)
    pooled = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "young_share", "tail_slope")
    for x in rows:
        want = "pooled" if x["statistic"] in pooled else "families" if x["statistic"] == "depth" else x["statistic"].split(":")[-1]
        assert x["group"] == want, x["statistic"]
    frame = score_table.table_frame(rows)
    assert list(frame.columns) == list(score_table.SCORE_COLUMNS) and len(frame) == len(rows)


def test_scores_from_replicates(tmp_path, monkeypatch):
    """Median, band, fail and direction of every counted and shown row equal the rule of D-06 written out here, on replicate files read back from disk."""
    score_table, ladder_table = lazy()
    import load
    from rq2lib import ladder_runs, validation_rule
    monkeypatch.setattr(load, "DATA", tmp_path)
    monkeypatch.setattr(validation_rule, "rule_stamp", lambda source=None: RULE_STAMP)
    monkeypatch.setattr(ladder_table, "task_of", fake_task_of(7))
    monkeypatch.setattr(ladder_table, "chosen_steps", lambda rungs: steps_of(rungs))
    write_world(("no_swarm",), ("M1", "M3"), 7)
    got = {}
    for rung in ("M1", "M3"):
        for group in ("pooled",) + FAMILIES:
            task, found = ladder_table.read_cell("no_swarm", group, rung)
            assert sorted(found) == list(range(7)) and ladder_runs.missing_seeds(task) == []
            got[("no_swarm", group, rung)] = [found[i] for i in range(7)]
    real = {"no_swarm": real_of("no_swarm")}
    rows = score_table.score_rows(real, got, steps_of(("M1", "M3")), rungs=("M1", "M3"))
    for rung in ("M1", "M3"):
        nets = got[("no_swarm", "pooled", rung)]
        for statistic, value, truth in (("leaf_share", [float(a["leaf_share"]) for a in nets], REAL_LEAF),
                                        ("top10_share", [float(a["top10_share"]) for a in nets], 0.27),
                                        ("top20_overlap", [float(np.nanmedian(a["overlap_new"])) for a in nets], 0.6),
                                        ("young_share", [float(a["young"]) / float(a["young_hits"]) for a in nets], 0.25)):
            lo, hi = np.percentile(value, [2.5, 97.5])
            row = cell(rows, "no_swarm", rung, statistic)
            assert row["median"] == pytest.approx(np.median(value), rel=1e-12) and row["lo"] == pytest.approx(lo, rel=1e-12) and row["hi"] == pytest.approx(hi, rel=1e-12)
            outside = truth < lo or truth > hi
            assert row["real"] == truth and row["direction"] == ("above" if truth > hi else "below" if truth < lo else "inside"), (rung, statistic)
            assert row["miss"] == pytest.approx(truth - np.median(value), rel=1e-12) and row["miss_rel"] == pytest.approx((truth - np.median(value)) / truth, rel=1e-12)
            assert row["fails"] == (bool(outside) if row["role"] == "counted" else None), (rung, statistic)
        # degree shape: the largest gap of the CCDF to the median CCDF of the rung's own networks, one-sided 95th percentile of the simulated distances
        curves = np.vstack([ccdf(a["hist_k"], a["hist_n"], 59) for a in nets])
        real_curve = ccdf(*real["no_swarm"]["hist"], 59)
        d_real = np.abs(real_curve - np.median(curves, axis=0)).max()
        d_sim = np.array([np.abs(curves[i] - np.median(np.delete(curves, i, axis=0), axis=0)).max() for i in range(len(curves))])
        row = cell(rows, "no_swarm", rung, "degree_shape")
        assert row["real"] == pytest.approx(d_real, rel=1e-12) and row["median"] == pytest.approx(np.median(d_sim), rel=1e-12)
        assert row["hi"] == pytest.approx(np.percentile(d_sim, 95), rel=1e-12) and row["fails"] == bool(d_real > np.percentile(d_sim, 95))
        assert row["closeness"] == pytest.approx(d_real, rel=1e-12)


def ccdf(k, n, kmax):
    """P(K >= x | K >= 1) for x = 1 to kmax, from a histogram: written out here, padded with 0."""
    at = np.zeros(kmax + 2)
    at[np.asarray(k)] = n
    at[0] = 0
    tail = at[::-1].cumsum()[::-1]
    return tail[1:kmax + 1] / tail[1]


def test_depth_vote():
    """The counted depth is the mean over the four families, seed by seed; the real value the mean over the four real family depths; a family with fewer networks is refused."""
    score_table, _ = lazy()
    nets = networks_of(("no_swarm",), ("M1",))
    for g, f in zip(FAMILIES, (1.0, 2.0, 3.0, 5.0)):
        nets[("no_swarm", g, "M1")] = [arrays_of("no_swarm", g, "M1", i, depth=f + 0.1 * i) for i in range(N_SEEDS)]
    rows = score_table.score_rows({"no_swarm": real_of("no_swarm")}, nets, steps_of(("M1",)), rungs=("M1",))
    row = cell(rows, "no_swarm", "M1", "depth")
    per_seed = [np.mean([f + 0.1 * i for f in (1.0, 2.0, 3.0, 5.0)]) for i in range(N_SEEDS)]
    real = np.mean([2.5, 2.6, 2.7, 2.8])
    assert row["group"] == "families" and row["real"] == pytest.approx(real) and row["median"] == pytest.approx(np.median(per_seed))
    assert row["lo"] == pytest.approx(np.percentile(per_seed, 2.5)) and row["n_networks"] == N_SEEDS and row["role"] == "counted"
    for g, f in zip(FAMILIES, (1.0, 2.0, 3.0, 5.0)):
        one = cell(rows, "no_swarm", "M1", f"depth:{g}")
        assert one["group"] == g and one["role"] == "shown" and one["fails"] is None and one["median"] == pytest.approx(f + 0.1 * np.median(range(N_SEEDS)))
    short = dict(nets)
    short[("no_swarm", "Qwen", "M1")] = short[("no_swarm", "Qwen", "M1")][:-1]
    with pytest.raises(ValueError, match="Qwen"):
        score_table.score_rows({"no_swarm": real_of("no_swarm")}, short, steps_of(("M1",)), rungs=("M1",))


def hand_rows(closeness):
    """Rows of M3 and the joint fit with the given closeness, {version: {statistic: (m3, joint)}}, as the votes read them."""
    out = []
    for version, per in closeness.items():
        for statistic, pair in per.items():
            for rung, value in zip(("M3", "joint"), pair):
                out.append({"version": version, "group": "pooled", "rung": rung, "statistic": statistic, "role": "counted", "status": "scored", "closeness": value})
    return out


def sweep(m3, joint):
    return {v: {s: (m3, joint) for s in COUNTED} for v in VERSIONS}


@pytest.mark.parametrize("case,winner,sentence", [
    ("winner", "M3", "M3 is closer to the real network than the joint fit on at least 3 counted statistics on every version (full 5 of 5, no_swarm 5 of 5, quant_collapsed 5 of 5)."),
    ("winner_joint", "joint", "The joint fit is closer to the real network than M3 on at least 3 counted statistics on every version (full 5 of 5, no_swarm 5 of 5, quant_collapsed 5 of 5)."),
    ("split", None, "the held-out data do not separate them"),
    ("two_versions", None, "the held-out data do not separate them"),
    ("all_ties", None, "the held-out data do not separate them"),
])
def test_verdict_text(case, winner, sentence):
    """Votes from the rows of M3 and the joint fit give the sentence of the rule; no winner reads exactly the sentence of D-07."""
    score_table, _ = lazy()
    from rq2lib import validation_rule
    close = {"winner": sweep(0.1, 0.4), "winner_joint": sweep(0.4, 0.1), "all_ties": sweep(0.2, 0.2)}.get(case)
    if case == "split":   # M3 closer on two statistics, the joint fit on two, one tie, on every version: neither has three
        pairs = [(0.1, 0.4), (0.1, 0.4), (0.4, 0.1), (0.4, 0.1), (0.2, 0.2)]
        close = {v: dict(zip(COUNTED, pairs)) for v in VERSIONS}
    if case == "two_versions":
        close = sweep(0.1, 0.4)
        close["quant_collapsed"] = sweep(0.4, 0.1)["quant_collapsed"]
    votes = score_table.votes_of(hand_rows(close))
    assert set(votes) == set(VERSIONS) and all(set(per) == set(COUNTED) for per in votes.values())
    got = validation_rule.verdict(votes)
    assert got["winner"] == winner and got["text"] == sentence
    if winner is None:
        assert got["text"] == validation_rule.NOT_SEPARATED


def test_rows_without_a_score():
    """A family absent for M3: its depth row reads no estimate, the counted depth of M3 reads not scored and names the family; the vote is not scored."""
    score_table, _ = lazy()
    base = rows_of(versions=("no_swarm",), rungs=("M1", "M3"))
    absent = {("no_swarm", "Qwen", "M3"): "the replicate files of this family were not produced"}
    nets = networks_of(("no_swarm",), ("M1", "M3"))
    nets[("no_swarm", "Qwen", "M3")] = []
    rows = rows_of(versions=("no_swarm",), rungs=("M1", "M3"), absent=absent, networks=nets)
    one = cell(rows, "no_swarm", "M3", "depth:Qwen")
    assert one["status"] == "no estimate" and one["n_networks"] == 0 and one["median"] is None and "not produced" in one["note"]
    assert one["fails"] is None and one["direction"] in ("", None, "none")
    counted = cell(rows, "no_swarm", "M3", "depth")
    assert counted["status"] == "not scored" and "Qwen" in counted["note"] and "not produced" in counted["note"]
    assert all(counted[c] in (None, "") for c in ("fails", "direction", "miss", "closeness"))
    assert counted["real"] == pytest.approx(np.mean([2.5, 2.6, 2.7, 2.8]))
    before = {(r["version"], r["rung"], r["statistic"]): r for r in base}
    for r in rows:   # every other row keeps its bytes
        key = (r["version"], r["rung"], r["statistic"])
        if key not in (("no_swarm", "M3", "depth:Qwen"), ("no_swarm", "M3", "depth")):
            assert r == before[key], key
    votes = score_table.votes_of(rows)
    assert votes["no_swarm"]["depth"] == "not scored"
    pooled = {("no_swarm", "pooled", "M1"): "the pooled network was not grown"}
    rows = rows_of(versions=("no_swarm",), rungs=("M1", "M3"), absent=pooled, networks={k: v for k, v in networks_of(("no_swarm",), ("M1", "M3")).items() if k != ("no_swarm", "pooled", "M1")})
    for statistic in ("degree_shape", "leaf_share", "top10_share", "top20_overlap"):
        row = cell(rows, "no_swarm", "M1", statistic)
        assert row["status"] == "no estimate" and row["n_networks"] == 0 and "pooled network was not grown" in row["note"]
    with pytest.raises(ValueError, match="reason"):
        rows_of(versions=("no_swarm",), rungs=("M1",), absent={("no_swarm", "pooled", "M1"): ""})


def test_tail_slope_is_diagnostic():
    """The tail slope row has no fail, no closeness and no vote, names x_min 5 and its population, and shows direction and size of the miss."""
    score_table, _ = lazy()
    rows = rows_of(versions=("no_swarm",), rungs=("M1", "M3"))
    for rung in ("M1", "M3"):
        row = cell(rows, "no_swarm", rung, "tail_slope")
        assert row["role"] == "diagnostic" and row["fails"] is None and row["closeness"] in (None, "") and row["status"] == "scored"
        assert row["direction"] in ("above", "below", "inside") and row["miss"] == pytest.approx(row["real"] - row["median"])
        assert "x_min 5" in row["note"] and "pooled" in row["note"] and "diagnostic" in row["note"]
    votes = score_table.votes_of(rows)
    assert all("tail_slope" not in per for per in votes.values())


def test_base_rows(tmp_path, monkeypatch):
    """Four bases, real values equal to a hand count on the fixture, the simulated cells empty with the reason."""
    score_table, _ = lazy()
    import kernel_fixture
    import load
    from rq2lib import params
    data, expected = kernel_fixture.build(tmp_path)
    monkeypatch.setattr(load, "DATA", data)
    net = load.load_net("no_swarm", families=params.FAMILIES)
    rows = score_table.base_rows(net, (0, 1), net.node_sec)
    labels = [label for label, _, _ in kernel_fixture.SEEDS]
    nodes, edges = load.load_tables("no_swarm", families=params.FAMILIES)
    children = {}
    for p, c in zip(edges["parent"], edges["child"]):
        children.setdefault(p, []).append(c)
    for label, base, instruct in kernel_fixture.SEEDS:
        seen, stack = set(), [base, instruct]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(children.get(n, []))
        links = sum(1 for p, c in zip(edges["parent"], edges["child"]) if p in seen and c in seen)
        counts = {n: sum(1 for c in children.get(n, []) if c in seen) for n in seen}
        mine = {r["statistic"]: r for r in rows if r["group"] == f"base:{label}"}
        assert mine["models"]["real"] == len(seen) and mine["links"]["real"] == links
        assert mine["leaf_share"]["real"] == pytest.approx(np.mean([v == 0 for v in counts.values()]))
        if len(seen) >= 10:
            assert mine["top10_share"]["real"] == pytest.approx(sum(sorted(counts.values())[-10:]) / links)
        else:
            assert mine["top10_share"]["real"] is None and "fewer than 10" in mine["top10_share"]["note"]
        for row in mine.values():
            assert row["median"] is None and row["lo"] is None and row["hi"] is None and row["status"] == "not scored" and row["n_networks"] == 0
            assert score_table.BASE_REASON in row["note"] or "fewer than 10" in row["note"]
    assert {r["group"] for r in rows} == {f"base:{label}" for label in labels} and len(rows) == 4 * 6
    assert "matched-base" in score_table.BASE_REASON


def test_shape_table_matches_row():
    """The largest gap between the real and the median column of the shape table is the distance of the row; the exact value stays in the row."""
    score_table, _ = lazy()
    nets = networks_of(("no_swarm",), ("M1", "M3"))
    real = {"no_swarm": real_of("no_swarm")}
    rows = score_table.score_rows(real, nets, steps_of(("M1", "M3")), rungs=("M1", "M3"))
    shape = pd.DataFrame(score_table.shape_rows(real, nets, rungs=("M1", "M3")))
    assert list(shape.columns) == ["version", "rung", "x", "real", "median", "lo", "hi"]
    for rung in ("M1", "M3"):
        part = shape[shape["rung"] == rung]
        gap = (part["real"] - part["median"]).abs().max()
        assert gap == pytest.approx(cell(rows, "no_swarm", rung, "degree_shape")["real"], rel=1e-12)
        assert (part["lo"] <= part["median"]).all() and (part["median"] <= part["hi"]).all() and part["x"].is_monotonic_increasing


# ---------------------------------------------------------------- the stage on hand-made replicate files
def fake_task_of(n_seeds):
    """A task of the hand-made world: the key of a real task with n_seeds seeds and a spec that is aging for M3 and the joint fit."""
    def task_of(version, group, rung):
        from rq2lib import ladder
        seeds = (ladder.POOLED_SEEDS if group == "pooled" else ladder.FAMILY_SEEDS)[:n_seeds]
        spec = {"rung": rung, "rule": None, "a": 0.05, "beta": 1.0, "eta": None, "aging": ({"bins": [0, 30], "factors": [1.0, 0.5]} if rung in AGED else None),
                "sigma": None, "source": {}}
        return {"block": "ladder", "version": version, "group": group, "rung": rung, "seeds": tuple(seeds), "spec": spec, "step": steps_of((rung,))[rung]}
    return task_of


def write_world(versions, rungs, n_seeds, rule_stamp=None, skip=()):
    """Replicate files of the hand-made world under load.DATA, aged rungs with the rule stamp; skip is a set of (version, group, rung, index) left out."""
    from rq2lib import ladder_runs
    task_of = fake_task_of(n_seeds)
    for v in versions:
        for g in ("pooled",) + FAMILIES:
            for r in rungs:
                task = task_of(v, g, r)
                for i, seed in enumerate(task["seeds"]):
                    if (v, g, r, i) in skip:
                        continue
                    arrays = arrays_of(v, g, r, i)
                    if r in AGED:
                        arrays["rule_stamp"] = np.array(rule_stamp or RULE_STAMP)
                    ladder_runs.write(ladder_runs.path_for(task, seed), arrays, ladder_runs.stamp_for(task, seed))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Hand-made replicate files for three versions and seven rungs, real values, the step file and the closed rule's stamp, ready for ladder_table.main."""
    score_table, ladder_table = lazy()
    import load
    from rq2lib import validation_rule
    monkeypatch.setattr(load, "DATA", tmp_path / "data")
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(ladder_table, "task_of", fake_task_of(N_SEEDS))
    monkeypatch.setattr(ladder_table, "chosen_steps", lambda rungs: steps_of(rungs))
    monkeypatch.setattr(ladder_table, "real_values", real_of)
    monkeypatch.setattr(validation_rule, "rule_stamp", lambda source=None: RULE_STAMP)
    folder = tmp_path / "results" / "rq2"
    folder.mkdir(parents=True)
    pd.DataFrame([("ladder_step", "", "", "", "checked_on_aged", "no_swarm, full, quant_collapsed"), ("ladder_step", "", "", "", "checked_on_aging_free", "not checked: the finest step that was run"),
                  ("ladder_step", "", "", "", "chosen_divisor_aged", "1"), ("ladder_step", "", "", "", "chosen_divisor_aging_free", "4"),
                  ("ladder_step", "", "", "", "chosen_step_aged", "0.000625"), ("ladder_step", "", "", "", "chosen_step_aging_free", "0.00015625")],
                 columns=["stage", "version", "family", "series", "name", "value"]).to_csv(folder / "numbers_ladder_step.csv", index=False)
    return tmp_path


def test_stamp_mismatch_stops(world, capsys):
    """Networks with aging stored under another rule stamp stop the stage with exit 1 and write nothing."""
    score_table, ladder_table = lazy()
    write_world(VERSIONS, RUNGS, N_SEEDS, rule_stamp="another rule")
    assert ladder_table.main(["--provisional"]) == 1
    assert "rule" in capsys.readouterr().err
    assert not (world / "results" / "rq2" / "ladder_table.csv").exists()


def test_missing_replicate_stops(world, capsys):
    """A missing family file of one seed stops the stage before anything is written (exit 1, naming the stage to run)."""
    score_table, ladder_table = lazy()
    write_world(VERSIONS, RUNGS, N_SEEDS, skip={("no_swarm", "Qwen", "M1", 3)})
    assert ladder_table.main([]) == 1
    err = capsys.readouterr().err
    assert "ladder_run.py" in err and "no_swarm" in err and "Qwen" in err
    for name in ("ladder_table.csv", "ladder_shape.csv", "numbers_ladder_table.csv", "ladder_table.md", "ladder_stats.png", "ladder_ccdf.png"):
        assert not (world / "results" / "rq2" / name).exists()
