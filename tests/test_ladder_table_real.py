"""Checks of the committed validation table of the ladder (marked `data`; MODEL-02, MODEL-03; D-06, D-07, D-08, D-15), plan 08-08.

rq2_growth/ladder_table.py is tested on hand-made replicate files in tests/test_ladder_table.py; this module reads what the real run committed
(results/rq2/ladder_table.csv, ladder_shape.csv, numbers_ladder_table.csv and the note ladder_table.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the
working tree, so a local rerun stays invisible until it is committed). It checks that every row has its 100 networks and none is provisional, that the real values are
recomputed here with numpy only (the leaf share, the top-10 edge share, the depth of each family by a breadth-first search, the overlap against the published one of
numbers_hubs.csv), that median, band, fail and direction of every row follow from the per-network values of ladder_networks.csv by the rule of D-06 written out again, that
the verdict of D-07 follows from the closeness values, that the first paragraph of the note names every fail, that the declaration stands word for word, and that the
commits follow the order decision, step, networks, table. Nothing is judged about whether a rung fails: that is the result.

Run from the repo root after activating the venv:  python -m pytest tests/test_ladder_table_real.py -m data -q -rs
"""
import re
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import shape_by_hand

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
OPTIONAL = "M1p_upper"   # plan 08-18, on the cut list of D-02: the table holds it when the run was made, and nothing else changes
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SHOWN = ("young_share", "depth:Llama", "depth:Mistral", "depth:Qwen", "depth:Gemma")
ORDER = COUNTED + SHOWN + ("tail_slope",)
LABELS = {"degree_shape": "degree shape", "leaf_share": "leaf share", "top10_share": "top-10 edge share", "top20_overlap": "month-to-month top-20 overlap",
          "depth": "depth (mean over the four families)"}
COLUMNS = ["version", "group", "rung", "statistic", "role", "status", "step", "n_networks", "real", "median", "lo", "hi", "fails", "direction", "miss", "miss_rel",
           "closeness", "note", "provisional"]
SCALAR = {"leaf_share": "leaf_share", "top10_share": "top10_share", "top20_overlap": "overlap_new_median", "young_share": "young_share", "tail_slope": "alpha5"}


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def table():
    return frame("ladder_table.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_ladder_table.csv")


@pytest.fixture(scope="module")
def note():
    return blob("ladder_table.md").decode("utf-8")


@pytest.fixture(scope="module")
def networks():
    """ladder_networks.csv (plan 08-07) as numbers: one row per simulated network."""
    got = frame("ladder_networks.csv")
    for column in ("seed", "leaf_share", "top10_share", "overlap_new_median", "young_share", "mean_depth", "alpha5", "n_fallback_slots"):
        got[column] = pd.to_numeric(got[column].replace("", np.nan))
    return got


def rungs_of(table):
    """The seven required rungs, and the optional one when the committed table has it."""
    return RUNGS + ((OPTIONAL,) if OPTIONAL in set(table["rung"]) else ())


def scored(table):
    return table[~table["group"].str.startswith("base:")]


def test_rows_and_seeds(table, networks):
    """Three versions, seven rungs (eight with the optional one), eleven rows each in a fixed order, 100 networks behind every scored row, no row provisional, the four bases with real rows only."""
    assert list(table.columns) == COLUMNS
    mine, rungs = scored(table), rungs_of(table)
    assert len(mine) == 3 * len(rungs) * 11 and list(zip(mine["version"], mine["rung"], mine["statistic"])) == [(v, r, s) for v in VERSIONS for r in rungs for s in ORDER]
    assert set(table["provisional"]) == {"False"} and set(mine["n_networks"]) == {"100"} and set(mine["status"]) == {"scored"}
    assert set(mine["role"][mine["statistic"].isin(COUNTED)]) == {"counted"} and set(mine["role"][mine["statistic"] == "tail_slope"]) == {"diagnostic"}
    assert set(mine["fails"][mine["role"] != "counted"]) == {""} and set(mine["fails"][mine["role"] == "counted"]) <= {"True", "False"}
    cells = networks.groupby(["version", "group", "rung"]).size()
    assert len(cells) == 15 * len(rungs) and set(cells) == {100} and (networks.groupby(["version", "group", "rung"])["seed"].nunique() == 100).all()
    steps = frame("numbers_ladder_step.csv")
    steps = dict(zip(steps["name"], steps["value"]))
    for rung, step in ((r, float(steps["chosen_step_aged" if r in ("M3", "joint") else "chosen_step_aging_free"])) for r in rungs):
        assert (mine["step"][mine["rung"] == rung].astype(float).round(10) == round(step, 10)).all(), rung
    bases = table[table["group"].str.startswith("base:")]
    assert len(bases) == 3 * 4 * 6 and set(bases["status"]) == {"not scored"} and set(bases["median"]) == {""} and set(bases["rung"]) == {"n/a"}
    assert bases["note"].str.contains("no matched-base subtrees").all() and set(bases["n_networks"]) == {"0"}


def depth_by_search(nodes, edges):
    """Mean breadth-first distance to the nearest node without a parent, numpy only, over the nodes of a network."""
    ids = np.sort(nodes["id"].to_numpy(object))
    where = pd.Series(np.arange(len(ids)), index=ids)
    parent, child = where[edges["parent"]].to_numpy(), where[edges["child"]].to_numpy()
    depth = np.full(len(ids), -1)
    has_parent = np.zeros(len(ids), bool)
    has_parent[child] = True
    depth[~has_parent] = 0
    frontier, level = ~has_parent, 0
    while frontier.any():
        reached = np.zeros(len(ids), bool)
        reached[child[frontier[parent]]] = True
        reached &= depth < 0
        level += 1
        depth[reached] = level
        frontier = reached
    assert (depth >= 0).all()
    return float(depth.mean())


@pytest.fixture(scope="module")
def real_values():
    """Per version the real leaf share, top-10 edge share, and the mean over the four families of the depth of each family's network, by numpy on the tables only."""
    import load
    out = {}
    for version in VERSIONS:
        nodes, edges = load.load_tables(version, families=FAMILIES)
        children = np.bincount(pd.Series(np.arange(len(nodes)), index=np.sort(nodes["id"].to_numpy(object)))[edges["parent"]].to_numpy(), minlength=len(nodes))
        depth = {}
        for family in FAMILIES:
            n, e = load.load_tables(version, families=(family,))
            depth[family] = depth_by_search(n, e)
        out[version] = {"leaf_share": float(np.mean(children == 0)), "top10_share": float(np.sort(children)[-10:].sum() / len(edges)), "depth": depth}
    return out


def test_real_values_recomputed(table, real_values):
    """The real leaf share, top-10 edge share and depth of every row are recomputed here; the overlap of the real network is the one published in numbers_hubs.csv."""
    hubs = frame("numbers_hubs.csv")
    for _, row in scored(table).iterrows():
        truth, version = real_values[row["version"]], row["version"]
        if row["statistic"] in ("leaf_share", "top10_share"):
            assert float(row["real"]) == pytest.approx(truth[row["statistic"]], rel=1e-7), (version, row["rung"], row["statistic"])
        elif row["statistic"] == "depth":
            assert float(row["real"]) == pytest.approx(np.mean(list(truth["depth"].values())), rel=1e-7)
        elif row["statistic"].startswith("depth:"):
            assert float(row["real"]) == pytest.approx(truth["depth"][row["statistic"].split(":")[1]], rel=1e-7)
        elif row["statistic"] == "top20_overlap":
            published = hubs[(hubs["version"] == version) & (hubs["family"] == "real") & (hubs["series"] == "new") & (hubs["name"] == "median_overlap")]["value"]
            assert len(published) == 1 and float(row["real"]) == pytest.approx(float(published.iloc[0]), rel=1e-7)


def rule(real, values):
    """D-06 written out again: median, the 2.5 and 97.5 percentiles, fail and direction."""
    values = values[np.isfinite(values)]
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(np.median(values)), float(lo), float(hi), ("above" if real > hi else "below" if real < lo else "inside")


def test_outcomes_recomputed(table, networks):
    """Median, band, direction, fail and miss of every row except the degree shape equal the rule applied to the per-network values of ladder_networks.csv."""
    nets = networks
    for _, row in scored(table).iterrows():
        version, rung, statistic = row["version"], row["rung"], row["statistic"]
        if statistic == "degree_shape":
            continue
        if statistic in SCALAR:
            part = nets[(nets["version"] == version) & (nets["group"] == "pooled") & (nets["rung"] == rung)].sort_values("seed")
            values = part[SCALAR[statistic]].to_numpy(float)
        elif statistic == "depth":
            fam = [nets[(nets["version"] == version) & (nets["group"] == f) & (nets["rung"] == rung)].sort_values("seed")["mean_depth"].to_numpy(float) for f in FAMILIES]
            values = np.mean(fam, axis=0)
        else:
            part = nets[(nets["version"] == version) & (nets["group"] == statistic.split(":")[1]) & (nets["rung"] == rung)].sort_values("seed")
            values = part["mean_depth"].to_numpy(float)
        assert len(values) == 100
        real = float(row["real"])
        median, lo, hi, direction = rule(real, values)
        assert float(row["median"]) == pytest.approx(median, rel=1e-6, abs=1e-12) and float(row["lo"]) == pytest.approx(lo, rel=1e-6, abs=1e-12)
        assert float(row["hi"]) == pytest.approx(hi, rel=1e-6, abs=1e-12) and row["direction"] == direction, (version, rung, statistic)
        cut = 1e-7 * max(abs(real), abs(median))   # the files hold 8 significant digits, so a difference of two stored values is only this exact
        assert float(row["miss"]) == pytest.approx(real - median, rel=1e-6, abs=cut + 1e-12)
        if row["role"] == "counted":
            assert row["fails"] == str(direction != "inside") and float(row["closeness"]) == pytest.approx(abs(real - median) / abs(real), rel=1e-6, abs=cut / abs(real) + 1e-12)
        if row["role"] == "diagnostic":
            assert row["fails"] == "" and row["closeness"] == ""
    shape = scored(table)[scored(table)["statistic"] == "degree_shape"]
    assert len(shape) == 3 * len(rungs_of(table)) and shape["fails"].isin(["True", "False"]).all()
    for _, row in shape.iterrows():   # the one-sided rule written out again on the row's own numbers
        assert row["fails"] == str(float(row["real"]) > float(row["hi"])) and float(row["miss"]) == pytest.approx(float(row["real"]) - float(row["median"]), rel=1e-6, abs=1e-12)
        assert row["closeness"] == row["real"] and row["lo"] == "" and row["direction"] in ("real tail heavier", "real tail lighter", "equal")


def test_verdict_recomputed(table, numbers, note):
    """The votes, wins and the verdict of D-07 follow from the closeness of M3 and the joint fit written out again; the note and the numbers file give the same sentence."""
    mine = scored(table)
    wins = {}
    for version in VERSIONS:
        wins[version] = {"M3": 0, "joint": 0, "tie": 0}
        for statistic in COUNTED:
            c = {r: float(mine[(mine["version"] == version) & (mine["rung"] == r) & (mine["statistic"] == statistic)]["closeness"].iloc[0]) for r in ("M3", "joint")}
            a, b = (float(format(c[r], ".2e")) for r in ("M3", "joint"))
            wins[version]["tie" if a == b else "M3" if a < b else "joint"] += 1
    winner = next((r for r in ("M3", "joint") if all(wins[v][r] >= 3 for v in VERSIONS)), None)
    got = numbers[numbers["series"] == "verdict"].set_index(["version", "name"])["value"]
    assert got[("", "winner")] == (winner or "none")
    for version in VERSIONS:
        for rung in ("M3", "joint", "tie"):
            assert int(got[(version, f"wins_{rung}")]) == wins[version][rung]
    if winner is None:
        assert got[("", "text")] == "the held-out data do not separate them"
    else:
        assert got[("", "text")].startswith("M3 is closer" if winner == "M3" else "The joint fit is closer")
    assert f"Verdict: {got[('', 'text')]}" in note


def test_firmness_recomputed(table, networks, numbers, note):
    """How often a vote stays when the networks are drawn again (WR-01), for the statistics whose per-network values are committed, with draws of this test: a share of 5,000 draws
    has a random error under 0.01, so 0.03 is wide. The note gives the share of the verdict and calls it a reading beside the rule."""
    mine, rng = scored(table), np.random.default_rng(20261227)
    got = numbers[numbers["series"] == "resampling"].set_index(["version", "name"])["value"]
    assert got[("", "draws")] == "5000"
    for version in VERSIONS:
        for statistic in ("leaf_share", "top10_share", "top20_overlap", "depth"):
            close = {}
            for rung in ("M3", "joint"):
                real = float(mine[(mine["version"] == version) & (mine["rung"] == rung) & (mine["statistic"] == statistic)]["real"].iloc[0])
                cell = networks[(networks["version"] == version) & (networks["rung"] == rung)].sort_values("seed")
                values = (np.mean([cell[cell["group"] == f]["mean_depth"].to_numpy(float) for f in FAMILIES], axis=0) if statistic == "depth"
                          else cell[cell["group"] == "pooled"][SCALAR[statistic]].to_numpy(float))
                medians = np.median(values[rng.integers(0, 100, size=(5000, 100))], axis=1)
                close[rung] = np.array([float(format(v, ".2e")) for v in np.abs(real - medians) / abs(real)])
            for vote, share in (("M3", close["M3"] < close["joint"]), ("joint", close["M3"] > close["joint"]), ("tie", close["M3"] == close["joint"])):
                assert float(got[(version, f"{statistic}_{vote}")]) == pytest.approx(share.mean(), abs=0.03), (version, statistic, vote)
        wins = max(int(numbers[(numbers["version"] == version) & (numbers["series"] == "verdict") & (numbers["name"] == f"wins_{r}")]["value"].iloc[0]) for r in ("M3", "joint"))
        assert int(got[(version, "wins_above_needed")]) == wins - 3
    said = next(p for p in note.split("\n\n") if p.startswith("How firm this is."))
    same = float(got[("", "verdict_same")])
    assert "beside the rule" in said and "added after the scores were seen" in said
    assert same in (0.0, 1.0) or not 0.001 <= same <= 0.999 or f"In {same:.1%} of the draws the verdict stays as it is" in said


def test_first_paragraph(table, note):
    """The first paragraph names every failing version, rung and counted statistic with the real value and the median; a rung without a fail is named as such."""
    first = note.split("\n\n")[0].split("\n")
    mine = scored(table)
    counted = mine[mine["role"] == "counted"]
    labels = {"M0": "M0 uniform", "M1": "M1 Price", "M1p": "M1' superlinear", "M2": "M2 fitness", "M3": "M3 fitness + aging", "joint": "joint fit (popularity + aging)",
              "gamma": "fitness without popularity", OPTIONAL: "M1' at the upper limit of beta"}
    total_fail = int((counted["fails"] == "True").sum())
    assert first[0].startswith(f"Of {len(counted)} comparisons") and f"{total_fail} fail" in first[0]
    for version in VERSIONS:
        for rung in rungs_of(table):
            line = [l for l in first if l.startswith(f"On {version}, ") and labels[rung] in l[:70]]
            assert len(line) == 1, (version, rung)
            part = counted[(counted["version"] == version) & (counted["rung"] == rung)]
            failing = part[part["fails"] == "True"]
            if not len(failing):
                assert "fails no counted statistic" in line[0]
            for _, row in failing.iterrows():
                clause = line[0][line[0].index(LABELS[row["statistic"]]):]
                assert format(float(row["real"]), ".3g") in clause and format(float(row["median"]), ".3g") in clause, (version, rung, row["statistic"])
                assert row["direction"] in clause or "real tail" in clause
            assert line[0].count("; miss") + line[0].count(" miss ") >= len(failing)


def test_declaration_word_for_word(note, networks, table):
    """The declaration of Phase 7 stands word for word, with what Phase 8 knew, the two findings of plan 08-07 and the cut items as the table has them."""
    from rq2lib import heldout, validation_rule
    assert heldout.HELD_OUT_DECLARATION in note and validation_rule.SHAPE_DECISION in note
    assert "hubs.md and first_movers.md" in note and "all but name" not in note
    assert "every parameter" not in note.split("## The rule")[1].split("\n## ")[0] and "The a of M1 and M2 and the spread of M2 were corrected after it" in note
    section = note.split("## Corrected after the first score")[1].split("\n## ")[0]
    assert "45be1d0" in section and all(f"| {version} | {rung} |" in section for version in VERSIONS for rung in ("M1", "M2")) and "| M3 |" not in section
    assert "The bands leave out parameter uncertainty (D-10)" in note
    assert ("was not made: it is second on the cut list of D-02" in note) == (OPTIONAL not in set(table["rung"]))
    assert ("The run of M1′ at the upper 95% limit of its beta (D-03) was made" in note) == (OPTIONAL in set(table["rung"]))
    assert "was not made: it is first on the cut list of D-02" in note
    assert "ladder_step.md" in note and "no_swarm, full, quant_collapsed" in note
    slots, nets = int(networks["n_fallback_slots"].sum()), int((networks["n_fallback_slots"] > 0).sum())
    assert len(networks) == 1500 * len(rungs_of(table))
    assert f"In {nets:,} of the {len(networks):,} networks that were read, {slots:,} slots" in note
    lost = int(networks["alpha5"].isna().sum())
    assert f"Networks without a tail slope. {lost:,} of the {len(networks):,} networks" in note
    for word in ("causes", "caused by", "proves", "best model"):
        assert word not in note.lower()


def test_m1p_sentence_is_that_of_the_rows(table, note):
    """What the note says of M1′ and M1 agrees with their rows (CR-01): every counted statistic on which they differ in a fail or a direction is named, and no other one."""
    said = [p for p in note.split("\n\n") if p.startswith("M1′ is grown with the measured headline beta of each group")]
    assert len(said) == 1 and "Each has the offset a that belongs to its exponent" in said[0] and "differ in nothing else" in said[0]
    mine = scored(table)
    apart = 0
    for version in VERSIONS:
        row = {r: mine[(mine["version"] == version) & (mine["rung"] == r)].set_index("statistic") for r in ("M1", "M1p")}
        differ = [s for s in COUNTED if (row["M1"].loc[s, "fails"], row["M1"].loc[s, "direction"]) != (row["M1p"].loc[s, "fails"], row["M1p"].loc[s, "direction"])]
        line = said[0].split(f"On {version}, ")[1].split(". On ")[0].split(". By fails")[0] if differ else ""
        assert [s for s in COUNTED if LABELS[s] in line] == differ, version
        apart += len(differ)
        beta = pd.read_csv(StringIO(blob(f"params_{version}.csv").decode("utf-8")), dtype=str, keep_default_na=False)
        beta = beta[(beta["group"] == "pooled") & (beta["series"] == "all") & (beta["fit"] == "headline") & (beta["window"] == "family")]["beta"]
        assert len(beta) == 1 and f"{version} {float(beta.iloc[0]):.2f}" in said[0]
    assert ("the two rungs are not the same network" in said[0]) == bool(apart)


def git_first(*args):
    out = git(*args)
    assert out.returncode == 0 and out.stdout.split(), out.stderr
    return out.stdout.split()[-1]


def test_order_of_gates(numbers):
    """Decision commit, then step commit, then the networks table, then this table; the rule stamp of HEAD is the one of the numbers file and of the decision commit's file."""
    from rq2lib import validation_rule
    decision = git("log", "--reverse", "--format=%H", "-S2026-12-20, the owner", "--", "rq2_growth/rq2lib/validation_rule.py").stdout.split()[0]
    step_file = git_first("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/numbers_ladder_step.csv")
    networks_table = git_first("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/ladder_networks.csv")
    this_table = git_first("log", "--diff-filter=A", "--format=%H", "--", "results/rq2/ladder_shape.csv")
    chain = [decision, step_file, networks_table, this_table]
    assert len(set(chain)) == 4
    for earlier, later in zip(chain, chain[1:]):
        assert git("merge-base", "--is-ancestor", earlier, later).returncode == 0, (earlier, later)
    assert git("log", "-1", "--format=%s", this_table).stdout.startswith("feat(08-08)")
    stamp = validation_rule.rule_stamp()
    value = dict(zip(numbers[numbers["version"] == ""]["name"], numbers[numbers["version"] == ""]["value"]))
    assert value["rule_stamp_code"] == value["rule_stamp_replicates"] == stamp
    old = git("show", f"{decision}:rq2_growth/rq2lib/validation_rule.py")
    assert old.returncode == 0 and validation_rule.rule_stamp(old.stdout) == stamp   # the rule has not changed since it was closed
    assert value["provisional"] == "False" and value["n_rows"] == str(len(frame("ladder_table.csv")))


def test_band_recomputed_from_the_replicate_files(table):
    """When the replicate files of the run are in data/.cache/ladder, the pooled leaf share, top-10 share and young share of every row are recomputed from them with np.load only."""
    import load
    folder = load.DATA / ".cache" / "ladder"
    mine = scored(table)
    checked = 0
    for version in VERSIONS:
        for rung in RUNGS:
            names = [folder / f"rep_ladder_{version}_pooled_{rung}_{seed}.npz" for seed in range(1001, 1101)]
            if not all(n.is_file() for n in names):
                continue   # a machine without the git-ignored cache is covered by test_outcomes_recomputed, which reads ladder_networks.csv
            data = []
            for name in names:
                with np.load(name, allow_pickle=False) as found:
                    data.append((float(found["leaf_share"]), float(found["top10_share"]), float(found["young"]) / float(found["young_hits"])))
            for column, statistic in enumerate(("leaf_share", "top10_share", "young_share")):
                row = mine[(mine["version"] == version) & (mine["rung"] == rung) & (mine["statistic"] == statistic)].iloc[0]
                values = np.array([d[column] for d in data])
                lo, hi = np.percentile(values, [2.5, 97.5])
                assert float(row["median"]) == pytest.approx(float(np.median(values)), rel=1e-7)
                assert float(row["lo"]) == pytest.approx(float(lo), rel=1e-7) and float(row["hi"]) == pytest.approx(float(hi), rel=1e-7)
                checked += 1
    if not checked:
        pytest.skip("no complete set of replicate files in data/.cache/ladder")
    assert checked == 3 * len(VERSIONS) * len(RUNGS)


@pytest.mark.parametrize("version,rung", [("no_swarm", "M3"), ("full", "joint"), ("quant_collapsed", "M1p")])
def test_degree_shape_recomputed(table, version, rung):
    """The distance of the real network, the median and the limit of the degree shape, from the histograms of the replicate files and the child counts of the tables."""
    import load
    nodes, edges = load.load_tables(version, families=FAMILIES)
    children = np.bincount(pd.Series(np.arange(len(nodes)), index=nodes["id"].to_numpy(object))[edges["parent"]].to_numpy(), minlength=len(nodes))
    row = table[(table["version"] == version) & (table["rung"] == rung) & (table["statistic"] == "degree_shape")].iloc[0]
    shape_by_hand.check(row, shape_by_hand.recomputed(load.DATA, "ladder", version, "pooled", rung, range(1001, 1101), children))
