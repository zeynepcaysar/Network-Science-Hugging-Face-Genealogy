"""Checks of the committed forecast (marked `data`; MODEL-04; D-06, D-11, D-12), plan 08-11.

rq2_growth/forecast.py is tested on a simulated network in tests/test_forecast.py; this module reads what the real run committed
(results/rq2/forecast_params.csv, forecast_networks.csv, forecast.csv, numbers_forecast.csv and forecast.md) as git blobs
(`git show HEAD:results/rq2/<file>`, not the working tree). The refits are made again here (refit.pre_cutoff), the start state is put together again from
the loaded network and set against a count of its own with numpy, the leaf share and top-10 share of the observed side are recomputed with numpy, the
counted depth is formed again from the four family forecasts, median, band, fail and direction follow from the per-network values by the rule of D-06
written out again, and the first paragraph of the note must name every fail and every missing score. Nothing is judged about whether a rung fails: that is
the result. Until the run has been made and committed, every test here is skipped and says so.

Run from the repo root after activating the venv:  python -m pytest tests/test_forecast_real.py -m data -q -rs
"""
import re
import subprocess
import sys
from datetime import datetime, timezone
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
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M2", "M3", "joint")
AGED = ("M3", "joint")
SEEDS = range(1201, 1301)  # ladder.FORECAST_SEEDS, written out
CUT = int(datetime(2025, 11, 1, tzinfo=timezone.utc).timestamp())  # D-11, written out
END = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")
SCALAR = {"leaf_share": "leaf_share", "top10_share": "top10_share", "top20_overlap": "overlap_new_median", "depth": "mean_depth",
          "young_share": "young_share", "tail_slope": "alpha5"}
LABELS = {"degree_shape": "degree shape", "leaf_share": "leaf share", "top10_share": "top-10 edge share", "top20_overlap": "month-to-month top-20 overlap",
          "depth": "depth (mean over the four families)"}
RUNG_LABELS = {"M0": "M0 uniform", "M1": "M1 Price", "M2": "M2 fitness", "M3": "M3 fitness + aging", "joint": "joint fit (popularity + aging)"}


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Text of results/rq2/<name> at a commit (list-form arguments, no shell); the test is skipped when the file is not committed."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    if out.returncode != 0:
        pytest.skip(f"results/rq2/{name} is not committed: the run of rq2_growth/forecast.py has not been made")
    return out.stdout.decode("utf-8")


def frame(name):
    return pd.read_csv(StringIO(blob(name)), dtype=str, keep_default_na=False)


def versions_of(table):
    import load
    return [v for v in load.VERSIONS if (table["version"] == v).any()]


def number(numbers, version, group, name):
    found = numbers[(numbers["version"] == version) & (numbers["family"] == group) & (numbers["series"] == "") & (numbers["name"] == name)]["value"]
    assert len(found) == 1, (version, group, name)
    return found.iloc[0]


@lru_cache(maxsize=None)
def refits(version):
    """{(group, rung): (spec, fitness of the old models, why there is none)} from the links before the cutoff, made again here, with the outcome of the check on planted networks."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import forecast
    from rq2lib import acceptance, refit
    inp, out = refit.inputs(version), {}
    for group in GROUPS:
        got = refit.pre_cutoff(inp, group)
        for rung in RUNGS:
            why = acceptance.refusal(rung) if rung in acceptance.JUDGED else ""
            out[(group, rung)] = (None, None, why) if why else forecast.settings_of(inp, got, rung, group, "check")
    return out


@lru_cache(maxsize=None)
def loaded(version, group):
    import load
    return load.load_net(version, families=FAMILIES if group == "pooled" else (group,))


def steps():
    got = frame("numbers_ladder_step.csv")
    got = dict(zip(got["name"], got["value"]))
    return {rung: float(got["chosen_step_aged" if rung in AGED else "chosen_step_aging_free"]) for rung in RUNGS}


def cut_of(net):
    """A count of its own of the start state: which models are there at the cutoff, which links are the history, the forecast and left out, and which
    roots appear after the cutoff (and of them when their first child does)."""
    import load
    n, t = net.n_nodes, net.t
    created = net.node_sec
    before = t < CUT
    first, first_before = np.full(n, load.NO_TIME), np.full(n, load.NO_TIME)
    np.minimum.at(first, net.parent, t)
    np.minimum.at(first_before, net.parent[before], t[before])
    history = np.minimum(created, first_before) < CUT
    parentless = np.ones(n, bool)
    parentless[net.child] = False
    new_roots = parentless & ~history & (np.minimum(created, first) < END)
    undated = t == load.NO_TIME
    window = (t >= CUT) & (t < END)
    slot_links = window & ~history[net.child]
    slots = np.zeros(n, bool)
    slots[net.child[slot_links]] = True
    counts = {"history_models": int(history.sum()), "history_links": int(before.sum()), "new_roots": int(new_roots.sum()),
              "new_roots_at_first_child": int((new_roots & (created > first)).sum()), "slots": int(slots.sum()), "slot_links": int(slot_links.sum()),
              "undated_links": int(undated.sum()), "later_links": int(((t >= END) & ~undated).sum()),
              "history_child_later_links": int((window & history[net.child]).sum())}
    return counts, slot_links, slots | new_roots


def test_rows_and_seeds():
    """75 cells: 100 networks on seeds 1201 to 1300, or listed "no estimate" with a reason; never both and never neither."""
    table, networks, params = frame("forecast.csv"), frame("forecast_networks.csv"), frame("forecast_params.csv")
    versions = versions_of(params)
    assert versions == ["full", "no_swarm", "quant_collapsed"] and versions_of(table) == versions and versions_of(networks) == versions
    assert list(zip(params["version"], params["group"], params["rung"])) == [(v, g, r) for v in versions for g in GROUPS for r in RUNGS]
    assert set(table["provisional"]) == {"False"} and set(networks["provisional"]) == {"False"}
    listed = 0
    for row in params.to_dict("records"):
        cell = networks[(networks["version"] == row["version"]) & (networks["group"] == row["group"]) & (networks["rung"] == row["rung"])]
        if row["status"] == "no estimate":
            assert row["reason"].startswith("no estimate: ") and not len(cell) and (row["a"], row["beta"], row["sigma"]) == ("", "", ""), row
        else:
            assert row["status"] == "estimate" and row["reason"] == "" and list(cell["seed"].astype(int)) == list(SEEDS), row
            listed += 1
    assert listed and len(networks) == len(SEEDS) * listed


def test_absences_recomputed():
    """The cells without an estimate and their reasons are those of the refits; the counted depth of a rung with such a family reads "not scored"."""
    table, params = frame("forecast.csv"), frame("forecast_params.csv")
    versions = versions_of(params)
    assert versions
    for version in versions:
        absent = set()
        for group in GROUPS:
            for rung in RUNGS:
                row = params[(params["version"] == version) & (params["group"] == group) & (params["rung"] == rung)].iloc[0]
                reason = refits(version)[(group, rung)][2]
                ok = not reason
                assert (row["status"], row["reason"]) == (("estimate", "") if ok else ("no estimate", reason)), (version, group, rung)
                if not ok:
                    absent.add((group, rung))
        for rung in RUNGS:
            depth = table[(table["version"] == version) & (table["rung"] == rung) & (table["statistic"] == "depth")].iloc[0]
            lost = [f for f in FAMILIES if (f, rung) in absent]
            assert depth["group"] == "families" and (depth["status"] == "not scored") == bool(lost), (version, rung)
            assert all(f in depth["note"] for f in lost) and (not lost or depth["median"] == ""), (version, rung)
            pooled = table[(table["version"] == version) & (table["rung"] == rung) & (table["group"] == "pooled")]
            assert len(pooled) and (set(pooled["status"]) == {"no estimate"}) == (("pooled", rung) in absent), (version, rung)


def test_steps():
    """Every row and network is at the committed step of its class."""
    table, networks = frame("forecast.csv"), frame("forecast_networks.csv")
    want = steps()
    for data in (table[table["rung"].isin(RUNGS)], networks):
        assert len(data)
        grown = set(frame("forecast_params.csv").query("status == 'estimate'")["rung"])
        for rung in [r for r in RUNGS if r in grown]:
            found = data[data["rung"] == rung]["step"].astype(float).to_numpy()
            assert len(found) and found == pytest.approx(want[rung], rel=1e-7), rung


def test_counts():
    """The start state on the real network: history, slots and left-out links add up to the links of the version, and every count of the numbers file is
    the one of forward_sim.start_state and of a count of its own, the roots that enter at their first child's second included."""
    from rq2lib import forward_sim
    numbers = frame("numbers_forecast.csv")
    versions = versions_of(frame("forecast.csv"))
    assert versions
    for version in versions:
        for group in GROUPS:
            net = loaded(version, group)
            start = forward_sim.start_state(net, CUT, END)
            counts = start["counts"]
            own = cut_of(net)[0]
            assert {name: counts[name] for name in own} == own, (version, group)
            parts = ("history_links", "slot_links", "later_links", "undated_links", "history_child_later_links")
            assert sum(counts[name] for name in parts) == net.n_edges, (version, group)
            for name, value in counts.items():
                assert int(float(number(numbers, version, group, name))) == value, (version, group, name)


def test_models_whose_label_came_later():
    """The one Mistral model with a parent after the cutoff: it has no other parent and no label of its own, and both of its links before the cutoff reach the refit."""
    import load
    from rq2lib import groups, refit
    note = blob("forecast.md")
    for version in versions_of(frame("forecast.csv")):
        net = loaded(version, "pooled")
        first = np.full(net.n_nodes, load.NO_TIME)
        np.minimum.at(first, net.parent, net.t)
        late = np.unique(net.child[(net.t >= CUT) & (net.t < END) & (first[net.child] < CUT)])
        assert len(late) == 1 and int(number(frame("numbers_forecast.csv"), version, "pooled", "history_child_later_links")) == 1, version
        model = int(late[0])
        assert (net.child == model).sum() == 1 and str(net.ids[model]).split("/")[0] not in ("Qwen", "meta-llama", "mistralai", "google")
        assert [f for f in FAMILIES if groups.family_mask(net, f)[model]] == ["Mistral"]
        member = groups.family_mask(net, "Mistral")
        links = member[net.parent] & member[net.child] & (net.t < CUT)
        mine = int((links & (net.parent == model)).sum())
        assert f"{version}, Mistral: 1 model with {mine} of the {int(links.sum()):,} links of the family before the cutoff" in note, version
        ctx = refit.inputs(version)["ctx"]
        entry = int(ctx["entry_sec"][model])   # it is dated after its children: the first of the two links puts it in the pool and counts in its degree, the second is a hit
        assert mine == 2 and entry == net.t[net.parent == model].min() < CUT and int(((ctx["hit_parent"] == model) & (ctx["hit_t"] < CUT)).sum()) == mine - 1, version


def test_params_before_cutoff():
    """What was grown is what the refits on the links before the cutoff give, for the five groups."""
    params = frame("forecast_params.csv")
    checked = 0
    for version in versions_of(params):
        for row in params[params["version"] == version].to_dict("records"):
            if row["status"] != "estimate":
                continue
            spec = refits(version)[(row["group"], row["rung"])][0]
            assert row["rung"] != "M2" or spec["a"] != refits(version)[(row["group"], "M1")][0]["a"]   # M2's a is read together with its fitness
            for column in ("a", "beta", "sigma"):
                value = spec[column]
                if value is None or not np.isfinite(value):
                    assert row[column] == "", (version, row["group"], row["rung"], column)
                else:
                    assert float(row[column]) == pytest.approx(value, rel=1e-7), (version, row["group"], row["rung"], column)
            checked += 1
    assert checked


def test_outcomes_recomputed():
    """The observed leaf share and top-10 share with numpy; median, band, direction, fail and miss by the rule of D-06, the depth from the four family
    groups seed by seed; degree shape by its one-sided rule."""
    table, networks = frame("forecast.csv"), frame("forecast_networks.csv")
    for column in set(SCALAR.values()):
        networks[column] = pd.to_numeric(networks[column].replace("", np.nan))
    for version in versions_of(table):
        net = loaded(version, "pooled")
        _, slot_links, arrivals = cut_of(net)
        children = np.bincount(net.parent[slot_links], minlength=net.n_nodes)
        want = {"leaf_share": float(np.mean(children[arrivals] == 0)), "top10_share": float(np.sort(children)[-10:].sum() / slot_links.sum())}
        for statistic, value in want.items():
            found = table[(table["version"] == version) & (table["group"] == "pooled") & (table["statistic"] == statistic)]["real"].astype(float)
            assert len(found) == len(RUNGS) and found.to_numpy() == pytest.approx(value, rel=1e-7), (version, statistic)
    checked = 0
    for row in table[table["rung"].isin(RUNGS)].to_dict("records"):
        key = (row["version"], row["group"], row["rung"], row["statistic"])
        if row["status"] != "scored":
            assert row["fails"] == "" and row["median"] == "", key
            continue
        if row["statistic"] == "degree_shape":
            assert row["fails"] == str(float(row["real"]) > float(row["hi"])) and row["closeness"] == row["real"] and row["lo"] == "", key
            continue
        statistic, group = row["statistic"].split(":")[0], row["group"]
        cell = networks[(networks["version"] == row["version"]) & (networks["rung"] == row["rung"])]
        if group == "families":
            per = [cell[cell["group"] == f].sort_values("seed", key=lambda s: s.astype(int))["mean_depth"].to_numpy(float) for f in FAMILIES]
            assert all(len(values) == len(SEEDS) for values in per), key
            values = np.mean(per, axis=0)
        else:
            values = cell[cell["group"] == group][SCALAR[statistic]].to_numpy(float)
        values = values[np.isfinite(values)]
        assert len(values), key
        real, median = float(row["real"]), float(np.median(values))
        lo, hi = np.percentile(values, [2.5, 97.5])
        assert float(row["median"]) == pytest.approx(median, rel=1e-6, abs=1e-12), key
        if row["role"] == "diagnostic":
            assert row["fails"] == "", key
            continue
        # the files hold 8 significant digits, so a difference of two stored values is only this exact
        cut = 1e-7 * max(abs(real), abs(median))
        assert float(row["lo"]) == pytest.approx(float(lo), rel=1e-6, abs=1e-12) and float(row["hi"]) == pytest.approx(float(hi), rel=1e-6, abs=1e-12), key
        assert float(row["miss"]) == pytest.approx(real - median, rel=1e-6, abs=cut + 1e-12), key
        # a real value on a limit is inside; the limits are recomputed from stored values, so only a clear side is asserted
        if min(abs(real - lo), abs(real - hi)) > cut:
            direction = "above" if real > hi else "below" if real < lo else "inside"
            assert row["direction"] == direction and row["fails"] == (str(direction != "inside") if row["role"] == "counted" else ""), key
            checked += 1
    assert checked


def test_first_paragraph():
    """Every fail and every missing score is named in the first paragraph, every cell that was not grown too; the note says what the plan asks for."""
    from rq2lib import heldout
    table, params, note = frame("forecast.csv"), frame("forecast_params.csv"), blob("forecast.md")
    first = note.split("\n\n")[0].split("\n")
    counted = table[table["role"] == "counted"]
    fails, gaps = int((counted["fails"] == "True").sum()), int((counted["status"] != "scored").sum())
    assert first[0].startswith(f"Of {len(counted)} comparisons") and re.search(rf"(?<!\d){fails} fails?\b", first[0])
    assert (f"{gaps} ha" in first[0]) == bool(gaps)
    for (version, rung), part in counted.groupby(["version", "rung"], sort=False):
        head = f"On {version}, {RUNG_LABELS[rung]} "
        line = [l for l in first if l.startswith(head)]
        assert len(line) == 1, (version, rung)
        failing = part[part["fails"] == "True"]
        if not len(failing) and (part["status"] == "scored").all():
            assert line[0] == head + "fails no counted statistic."
        for row in failing.to_dict("records"):
            clause = line[0][line[0].index(LABELS[row["statistic"]]):]
            assert format(float(row["real"]), ".3g") in clause and format(float(row["median"]), ".3g") in clause, (version, rung, row["statistic"])
        missing = part[part["status"] != "scored"]
        if len(missing) == len(part):
            assert "has no score on any counted statistic: " in line[0], (version, rung)
        if len(missing) == len(part) and missing["note"].str.contains("forecast_check.md").all():   # the reason stands once, at the end of the paragraph
            assert line[0] == head + "has no score on any counted statistic: it was not grown, for the reason at the end of this paragraph.", (version, rung)
            continue
        for row in missing.to_dict("records"):
            assert "has no score on" in line[0] and (len(missing) == len(part) or LABELS[row["statistic"]] in line[0].split("has no score on", 1)[1])
            assert row["note"] in line[0], (version, rung, row["statistic"])
    for row in params[params["status"] == "no estimate"].to_dict("records"):
        if "forecast_check.md" in row["reason"]:   # a rung that the check on planted networks kept out is said once
            assert f"{RUNG_LABELS[row['rung']]} was grown on no version and for no family: {row['reason']}." in first, row
            continue
        assert f"Not grown on {row['version']}: {row['group']}, {RUNG_LABELS[row['rung']]}: {row['reason']}." in first, row
    assert "\n".join(first).count("did not pass the check on planted networks") == params[params["reason"].str.contains("forecast_check.md")]["rung"].nunique()
    assert "2025-11-01" in note and "not a prediction of the future of the Hub" in note and "not circular" in note
    assert "M1′ is not run here: the two hold-out tests carry the rungs M0, M1, M2, M3 and the joint fit" in note and "The steps were not checked on forecast networks" in note
    assert heldout.HELD_OUT_DECLARATION in note
    subject = subprocess.run(["git", "log", "-1", "--format=%s", "--", "results/rq2/forecast.csv"], capture_output=True, text=True, cwd=ROOT).stdout
    assert subject.startswith(("feat(08-11)", "fix(08-fix)")), subject
    section = note.split("## Corrected after the first score")[1].split("\n## ")[0]
    assert "45be1d0" in section and all(f"| {version} | {rung} |" in section for version in versions_of(table) for rung in ("M1", "M2", "M3"))
    formed = "Not formed" not in note.split("## M3 against the joint fit")[1].split("\n## ")[0]
    assert formed == (not params[(params["rung"] == "M3")]["reason"].str.contains("forecast_check.md").any())   # the second reading is for an accepted rung only


def children_after(version):
    """(children received by each model from the forecast's links, per model of the pooled network)."""
    net = loaded(version, "pooled")
    return np.bincount(net.parent[cut_of(net)[1]], minlength=net.n_nodes)


@pytest.mark.parametrize("version,rung", [("no_swarm", "M1"), ("full", "joint"), ("quant_collapsed", "M1")])
def test_degree_shape_recomputed(version, rung):
    """The distance of the observed network, the median and the limit of the degree shape after the cutoff, from the histograms of the replicate files and a count of the links."""
    import load
    table = frame("forecast.csv")
    row = table[(table["version"] == version) & (table["rung"] == rung) & (table["statistic"] == "degree_shape")].iloc[0]
    shape_by_hand.check(row, shape_by_hand.recomputed(load.DATA, "forecast", version, "pooled", rung, SEEDS, children_after(version)))


def test_real_overlap_and_depth_recomputed():
    """The observed overlap over the twelve months (the first against October 2025) and the depth of the models that arrive after the cutoff, the mean of the four families."""
    table = frame("forecast.csv")
    months = pd.period_range("2025-10", "2026-10", freq="M")
    for version in versions_of(table):
        net = loaded(version, "pooled")
        kept = cut_of(net)[1] | (net.t < CUT)
        counts = pd.DataFrame({"month": pd.to_datetime(net.t[kept], unit="s").to_period("M"), "parent": net.parent[kept]}).value_counts().reset_index()
        lists = {}
        for m in months:
            part = counts[counts["month"] == m].sort_values(["count", "parent"], ascending=[False, True])
            assert len(part) >= 20, (version, m)
            lists[m] = set(part["parent"][:20])
        overlap = float(np.median([len(lists[m] & lists[m - 1]) / 20 for m in months[1:]]))
        depth = {}
        for family in FAMILIES:
            mine = loaded(version, family)
            _, slot_links, arrivals = cut_of(mine)
            keep = slot_links | (mine.t < CUT)
            parent, child = mine.parent[keep], mine.child[keep]
            level = np.full(mine.n_nodes, -1)
            has_parent = np.zeros(mine.n_nodes, bool)
            has_parent[child] = True
            level[~has_parent] = 0
            for at in range(mine.n_nodes):
                reached = child[(level[parent] == at) & (level[child] < 0)]
                if not len(reached):
                    break
                level[reached] = at + 1
            assert (level[arrivals] >= 0).all()
            depth[family] = float(level[arrivals].mean())
        rows = table[(table["version"] == version) & table["rung"].isin(RUNGS)]
        want = {"top20_overlap": overlap, "depth": float(np.mean(list(depth.values()))), **{f"depth:{f}": depth[f] for f in FAMILIES}}
        for statistic, value in want.items():
            real = rows[rows["statistic"] == statistic]["real"].astype(float).to_numpy()
            assert len(real) == len(RUNGS) and real == pytest.approx(value, rel=1e-7), (version, statistic)
