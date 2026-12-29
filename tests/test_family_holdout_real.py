"""Checks of the committed family hold-out (marked `data`; MODEL-04; D-06, D-13), plan 08-12.

rq2_growth/family_holdout.py is tested on a simulated network in tests/test_family_holdout.py; this module reads what the real run committed
(results/rq2/family_holdout_params.csv, family_holdout_networks.csv, family_holdout.csv, numbers_family_holdout.csv and family_holdout.md) as git blobs
(`git show HEAD:results/rq2/<file>`, not the working tree). Every version in the committed tables is checked. The refits are made again here
(refit.leave_out), the leaf share and top-10 edge share of each family are recomputed with numpy, the depth and the matched base models are set against
the committed ladder table, median, band, fail and direction follow from the per-network values by the rule of D-06 written out again, and the first
paragraph of the note must name every fail and every missing estimate. Nothing is judged about whether a rung fails: that is the result. Until the run has
been made and committed, every test here is skipped and says so.

Run from the repo root after activating the venv:  python -m pytest tests/test_family_holdout_real.py -m data -q -rs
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
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
RUNGS = ("M0", "M1", "M2", "M3", "joint")
SEEDS = range(1301, 1401)  # ladder.HOLDOUT_SEEDS, written out
STATISTICS = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth", "young_share", "tail_slope")
COUNTED = STATISTICS[:5]
SCALAR = {"leaf_share": "leaf_share", "top10_share": "top10_share", "top20_overlap": "overlap_new_median", "depth": "mean_depth",
          "young_share": "young_share", "tail_slope": "alpha5"}
LABELS = {"degree_shape": "degree shape", "leaf_share": "leaf share", "top10_share": "top-10 edge share", "top20_overlap": "month-to-month top-20 overlap"}
RUNG_LABELS = {"M0": "M0 uniform", "M1": "M1 Price", "M2": "M2 fitness", "M3": "M3 fitness + aging", "joint": "joint fit (popularity + aging)"}


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Text of results/rq2/<name> at a commit (list-form arguments, no shell); the test is skipped when the file is not committed."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    if out.returncode != 0:
        pytest.skip(f"results/rq2/{name} is not committed: the run of rq2_growth/family_holdout.py has not been made")
    return out.stdout.decode("utf-8")


def frame(name):
    return pd.read_csv(StringIO(blob(name)), dtype=str, keep_default_na=False)


def versions_of(table):
    import load
    return [v for v in load.VERSIONS if (table["version"] == v).any()]


def family_rows(table):
    return table[table["group"].isin(FAMILIES)]


@lru_cache(maxsize=None)
def refits(version):
    """{family: the refits on the training network of that family left out}, made again here."""
    from rq2lib import refit
    inp = refit.inputs(version)
    return {family: refit.leave_out(inp, family) for family in FAMILIES}


def steps():
    got = frame("numbers_ladder_step.csv")
    got = dict(zip(got["name"], got["value"]))
    return {rung: float(got["chosen_step_aged" if rung in ("M3", "joint") else "chosen_step_aging_free"]) for rung in RUNGS}


def test_rows_and_seeds():
    """Per version four families and five rungs: 100 networks on seeds 1301 to 1400 at the committed step, or "no estimate" that the refit gives again."""
    from rq2lib import refit
    table, networks, params = frame("family_holdout.csv"), frame("family_holdout_networks.csv"), frame("family_holdout_params.csv")
    versions = versions_of(table)
    assert "no_swarm" in versions and versions_of(networks) == versions and versions_of(params) == versions
    mine = family_rows(table)
    assert list(zip(mine["version"], mine["group"], mine["rung"], mine["statistic"])) == [(v, f, r, s) for v in versions for f in FAMILIES for r in RUNGS
                                                                                         for s in STATISTICS]
    assert set(table["provisional"]) == {"False"} and set(networks["provisional"]) == {"False"}
    assert list(zip(params["version"], params["left_out"], params["rung"])) == [(v, f, r) for v in versions for f in FAMILIES for r in RUNGS]
    want, checked = steps(), 0
    for row in params.to_dict("records"):
        version, family, rung = row["version"], row["left_out"], row["rung"]
        cell = networks[(networks["version"] == version) & (networks["group"] == family) & (networks["rung"] == rung)]
        rows = mine[(mine["version"] == version) & (mine["group"] == family) & (mine["rung"] == rung)]
        assert rows["step"].astype(float).to_numpy() == pytest.approx(want[rung], rel=1e-7), (version, family, rung)
        if row["status"] == "no estimate":
            ok, reason = refit.usable(refits(version)[family], rung)
            assert not ok and reason == row["reason"] and not len(cell) and set(rows["n_networks"]) == {"0"} and set(rows["status"]) == {"no estimate"}
            continue
        assert list(cell["seed"].astype(int)) == list(SEEDS) and set(rows["n_networks"]) == {str(len(SEEDS))}, (version, family, rung)
        assert cell["step"].astype(float).to_numpy() == pytest.approx(want[rung], rel=1e-7)
        checked += 1
    assert checked and len(networks) == len(SEEDS) * checked  # no network of another cell


def test_params_recomputed():
    """The refits, what is grown from them, the family's own values beside them and the counts of what was cut."""
    from rq2lib import groups, ladder, params as params_of, refit
    import load
    params, numbers = frame("family_holdout_params.csv"), frame("numbers_family_holdout.csv")

    def same(text, value, what):
        if value is None or not np.isfinite(value):
            assert text == "", what
        else:
            assert float(text) == pytest.approx(value, rel=1e-7), what

    for version in versions_of(params):
        net = load.load_net(version, families=params_of.FAMILIES)
        for family in FAMILIES:
            member = groups.family_mask(net, family)
            cut = {name: int(float(value)) for name, value in numbers[(numbers["version"] == version) & (numbers["family"] == family)
                                                                      & numbers["name"].str.startswith("cut_")][["name", "value"]].to_numpy()}
            assert cut["cut_models"] == int(member.sum()) and cut["cut_links"] == int((member[net.parent] | member[net.child]).sum()), (version, family)
            for rung in RUNGS:
                row = params[(params["version"] == version) & (params["left_out"] == family) & (params["rung"] == rung)].iloc[0]
                ok, reason = refit.usable(refits(version)[family], rung)
                assert (row["status"], row["reason"]) == (("estimate", "") if ok else ("no estimate", reason)), (version, family, rung)
                if ok:
                    spec = refit.settings_from(refits(version)[family], rung, "check")
                    for column in ("a", "beta", "sigma"):
                        same(row[column], spec[column], (version, family, rung, column))
                if not row["own_reason"]:
                    own = ladder.settings(version, family, rung)
                    for column in ("a", "beta", "sigma"):
                        same(row[f"own_{column}"], own[column], (version, family, rung, "own", column))


def test_real_side():
    """The real value of each family: leaf share and top-10 share recomputed with numpy, depth and the base models as in the committed ladder table."""
    import load
    table, ladder_table = frame("family_holdout.csv"), frame("ladder_table.csv")
    for version in versions_of(table):
        for family in FAMILIES:
            nodes, edges = load.load_tables(version, families=(family,))
            children = np.bincount(pd.Series(np.arange(len(nodes)), index=nodes["id"].to_numpy(object))[edges["parent"]].to_numpy(), minlength=len(nodes))
            want = {"leaf_share": float(np.mean(children == 0)), "top10_share": float(np.sort(children)[-10:].sum() / len(edges))}
            mine = table[(table["version"] == version) & (table["group"] == family)]
            for statistic, value in want.items():
                assert mine.loc[mine["statistic"] == statistic, "real"].astype(float).to_numpy() == pytest.approx(value, rel=1e-7), (version, family, statistic)
            depth = ladder_table[(ladder_table["version"] == version) & (ladder_table["statistic"] == f"depth:{family}")]["real"]
            assert depth.nunique() == 1 and set(mine.loc[mine["statistic"] == "depth", "real"]) == set(depth), (version, family)
        columns = ["group", "statistic", "status", "real"]
        bases = [t[(t["version"] == version) & t["group"].str.startswith("base:")][columns].reset_index(drop=True) for t in (table, ladder_table)]
        assert len(bases[0]) == 24
        pd.testing.assert_frame_equal(bases[0], bases[1])


def test_outcomes_recomputed():
    """Median, band, direction, fail and miss of every row follow from the per-network values by the rule of D-06; degree shape by its one-sided rule."""
    table, networks = frame("family_holdout.csv"), frame("family_holdout_networks.csv")
    for column in set(SCALAR.values()):
        networks[column] = pd.to_numeric(networks[column].replace("", np.nan))
    checked = 0
    for row in family_rows(table).to_dict("records"):
        key = (row["version"], row["group"], row["rung"], row["statistic"])
        if row["status"] != "scored":
            assert row["fails"] == "" and row["median"] == "", key
            continue
        if row["statistic"] == "degree_shape":
            assert row["fails"] == str(float(row["real"]) > float(row["hi"])) and row["closeness"] == row["real"] and row["lo"] == "", key
            continue
        cell = networks[(networks["version"] == row["version"]) & (networks["group"] == row["group"]) & (networks["rung"] == row["rung"])]
        values = cell[SCALAR[row["statistic"]]].to_numpy(float)
        values = values[np.isfinite(values)]
        assert len(values), key
        real, median = float(row["real"]), float(np.median(values))
        lo, hi = np.percentile(values, [2.5, 97.5])
        assert float(row["median"]) == pytest.approx(median, rel=1e-6, abs=1e-12), key
        if row["role"] == "diagnostic":
            assert row["fails"] == "", key
            continue
        assert float(row["lo"]) == pytest.approx(float(lo), rel=1e-6, abs=1e-12) and float(row["hi"]) == pytest.approx(float(hi), rel=1e-6, abs=1e-12), key
        # the files hold 8 significant digits, so a difference of two stored values is only this exact
        cut = 1e-7 * max(abs(real), abs(median))
        assert float(row["miss"]) == pytest.approx(real - median, rel=1e-6, abs=cut + 1e-12), key
        # a real value on a limit is inside; the limits are recomputed from stored values, so only a clear side is asserted
        clear = min(abs(real - lo), abs(real - hi)) > cut
        if clear:
            direction = "above" if real > hi else "below" if real < lo else "inside"
            assert row["direction"] == direction and row["fails"] == (str(direction != "inside") if row["role"] == "counted" else ""), key
            checked += 1
    assert checked


def test_first_paragraph_and_cuts():
    """Every fail and every missing estimate is named in the first paragraph; every version was run or is named as not run."""
    import load
    from rq2lib import heldout
    table, note = frame("family_holdout.csv"), blob("family_holdout.md")
    first = note.split("\n\n")[0].split("\n")
    counted = family_rows(table)[family_rows(table)["role"] == "counted"]
    fails, gaps = int((counted["fails"] == "True").sum()), int((counted["status"] != "scored").sum())
    assert first[0].startswith(f"Of {len(counted)} comparisons") and re.search(rf"(?<!\d){fails} fails?\b", first[0])
    assert (f"{gaps} ha" in first[0]) == bool(gaps)
    for (version, family, rung), part in counted.groupby(["version", "group", "rung"], sort=False):
        head = f"On {version} with {family} left out, {RUNG_LABELS[rung]} "
        line = [l for l in first if l.startswith(head)]
        assert len(line) == 1, (version, family, rung)
        failing = part[part["fails"] == "True"]
        if not len(failing) and (part["status"] == "scored").all():
            assert line[0] == head + "fails no counted statistic."
        for row in failing.to_dict("records"):
            label = LABELS.get(row["statistic"], f"depth of {family}")
            clause = line[0][line[0].index(label):]
            assert format(float(row["real"]), ".3g") in clause and format(float(row["median"]), ".3g") in clause, (version, family, rung, row["statistic"])
        missing = part[part["status"] != "scored"]
        if len(missing) == len(part):
            assert "has no estimate: " in line[0], (version, family, rung)
        else:
            for row in missing.to_dict("records"):
                assert "has no estimate for " in line[0] and LABELS.get(row["statistic"], f"depth of {family}") in line[0].split("has no estimate for ")[1]
    present = versions_of(table)
    for version in load.VERSIONS:
        assert (f"- `{version}`: run" if version in present else f"- `{version}`: not run") in note, version
    assert heldout.HELD_OUT_DECLARATION in note
    subject = subprocess.run(["git", "log", "-1", "--format=%s", "--", "results/rq2/family_holdout.csv"], capture_output=True, text=True, cwd=ROOT).stdout
    assert subject.startswith(("feat(08-12)", "feat(08-17)", "fix(08-fix)")), subject


def test_the_family_with_the_most_fails():
    """The note names, per version, the family with the most fails from the committed scores, and calls no family the hardest case (WR-05)."""
    table, note = frame("family_holdout.csv"), blob("family_holdout.md")
    assert "hardest" not in note
    counted = family_rows(table)[(family_rows(table)["role"] == "counted") & (family_rows(table)["status"] == "scored")]
    for version in versions_of(table):
        fails = (counted[counted["version"] == version]["fails"] == "True").groupby(counted["group"]).sum()
        line = next(l for l in note.split("\n") if l.startswith(f"On `{version}` the scores below hold the most fails for "))
        assert [f for f in FAMILIES if f in line.split("(")[0]] == [f for f in FAMILIES if fails[f] == fails.max()], version


@pytest.mark.parametrize("version,family,rung", [("no_swarm", "Qwen", "M3"), ("quant_collapsed", "Mistral", "M1"), ("full", "Gemma", "joint")])
def test_degree_shape_recomputed(version, family, rung):
    """The distance of the family's own network, the median and the limit of the degree shape, from the histograms of the replicate files and the child counts of the tables."""
    import load
    table = frame("family_holdout.csv")
    if version not in versions_of(table):
        pytest.skip(f"{version} is not in the committed table")
    nodes, edges = load.load_tables(version, families=(family,))
    children = np.bincount(pd.Series(np.arange(len(nodes)), index=nodes["id"].to_numpy(object))[edges["parent"]].to_numpy(), minlength=len(nodes))
    row = table[(table["version"] == version) & (table["group"] == family) & (table["rung"] == rung) & (table["statistic"] == "degree_shape")].iloc[0]
    shape_by_hand.check(row, shape_by_hand.recomputed(load.DATA, "family_holdout", version, family, rung, SEEDS, children))


def test_real_overlap_recomputed():
    """The real overlap of each family: the median over 34 months of the share of a month's top 20 that was in the top 20 of the month before, from the tables.
    A tie goes to the model that came first, as in a grown network: the roots by the second they enter, then the others by their upload second (WR-03)."""
    import load
    table = frame("family_holdout.csv")
    months = pd.period_range("2024-01", "2026-10", freq="M")
    for version in versions_of(table):
        for family in FAMILIES:
            net = load.load_net(version, families=(family,))
            dated = net.t != load.NO_TIME
            month = pd.to_datetime(net.t[dated], unit="s").to_period("M")
            entry, _ = load.pool_entry(net)
            is_child = pd.Series(range(net.n_nodes)).isin(net.child)
            came = pd.DataFrame({"is_child": is_child, "second": np.where(is_child, net.node_sec, entry)}).sort_values(["is_child", "second"], kind="stable")
            place = pd.Series(range(net.n_nodes), index=came.index)
            counts = pd.DataFrame({"month": month, "parent": net.parent[dated]}).value_counts().reset_index()
            counts["place"] = counts["parent"].map(place)
            lists = {m: set(part.sort_values(["count", "place"], ascending=[False, True])["parent"][:20]) for m, part in counts.groupby("month") if len(part) >= 20}
            overlaps = [len(lists[m] & lists[m - 1]) / 20 for m in months[1:] if m in lists and m - 1 in lists]
            real = set(table[(table["version"] == version) & (table["group"] == family) & (table["statistic"] == "top20_overlap")]["real"])
            assert len(real) == 1 and float(real.pop()) == pytest.approx(np.median(overlaps), rel=1e-7), (version, family)
