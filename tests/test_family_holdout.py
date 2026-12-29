"""The family hold-out: every family grown from the rules of the other three (MODEL-04; D-13), plan 08-12.

rq2_growth/family_holdout.py fits everything on the training network of a left-out family (rq2lib.refit.leave_out), grows that family on its own real roots
and arrivals and scores the result against the family's own network. The tests run the stage on the simulated four-family network of tests/test_refit.py
(14,000 models, merges of two families, dated, undated and late-dated parents), written to the CSV files that load.py reads, with eight of its first models
renamed to the matched base models and with the parameter files of tests/test_ladder_params.py as the families' own measured values. Two seeds stand in for
the 100 of ladder.HOLDOUT_SEEDS. Nothing here reads the real data.

Run from the repo root:  .venv/Scripts/python.exe -m pytest tests/test_family_holdout.py -q -m "not data and not slow"
"""
import contextlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fitness_fixture
import kernel_fixture
import load
import test_ladder_params
import test_ladder_stage
import test_refit

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "rq2_growth" / "family_holdout.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
RUNGS = ("M0", "M1", "M2", "M3", "joint")
AGED = ("M3", "joint")
STATISTICS = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth", "young_share", "tail_slope")
COUNTED = STATISTICS[:5]
SEEDS = (1301, 1302)
DIVISORS = {"aged": 2, "aging_free": 4}  # both differ from load.SIM_STEP
FILES = ("family_holdout_params.csv", "family_holdout_networks.csv", "family_holdout.csv", "numbers_family_holdout.csv", "family_holdout.md",
         "family_holdout.png")
BASE_IDS = {0: "meta-llama/Llama-3.1-8B", 4: "meta-llama/Llama-3.1-8B-Instruct", 1: "mistralai/Mistral-7B-v0.1", 5: "mistralai/Mistral-7B-Instruct-v0.2",
            2: "Qwen/Qwen2.5-7B", 6: "Qwen/Qwen2.5-7B-Instruct", 3: "google/gemma-2-9b", 7: "google/gemma-2-9b-it"}


def lazy():
    """The two modules under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import family_holdout
    from rq2lib import score_table
    return family_holdout, score_table


# ---------------------------------------------------------------- the data
def model_ids():
    n = len(test_refit.fixture()[0])
    return [BASE_IDS.get(i, f"m{i:05d}") for i in range(n)]


def family_members(family):
    return {name for name, row in zip(model_ids(), test_refit.fixture()[1]) if row[FAMILIES.index(family)]}


def write_data(folder, parent, child):
    """nodes.csv and the edge files of the fixture's models with the given links."""
    node_sec, fam, _, _ = test_refit.fixture()
    ids = model_ids()
    nodes = [[ids[i], ";".join(f for j, f in enumerate(FAMILIES) if fam[i, j]), 0, 0,
              kernel_fixture.stamp(None if node_sec[i] == load.NO_TIME else int(node_sec[i])), "False", "False", "False", "True", "False", 0, 0, "", "",
              f"u{i % 40}", "", ""] for i in range(len(ids))]
    edges = [(ids[p], ids[c], "finetune", "finetune") for p, c in zip(parent, child)]
    Path(folder).mkdir(parents=True, exist_ok=True)
    kernel_fixture.write_csv(Path(folder) / "nodes.csv", kernel_fixture.NODE_COLUMNS, nodes)
    for name in ("edges.csv", "edges_quant_collapsed.csv"):
        kernel_fixture.write_csv(Path(folder) / name, kernel_fixture.EDGE_COLUMNS, edges)
    kernel_fixture.write_csv(Path(folder) / "edges_aliases.csv", kernel_fixture.EDGE_COLUMNS, [])


def put_steps(results):
    """numbers_ladder_step.csv with two divisors other than 1 and the checked versions, as rq2_growth/ladder_step.py writes them."""
    from rq2lib.numbers import numbers_frame
    checked = {"aged": "no_swarm, full, quant_collapsed", "aging_free": "not checked: the finest step that was run"}
    rows = []
    for cls, divisor in DIVISORS.items():
        rows += [("ladder_step", "", "", "", f"chosen_divisor_{cls}", divisor), ("ladder_step", "", "", "", f"chosen_step_{cls}", load.SIM_STEP / divisor),
                 ("ladder_step", "", "", "", f"checked_on_{cls}", checked[cls])]
    numbers_frame(rows).to_csv(Path(results) / "rq2" / "numbers_ladder_step.csv", index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(data, results): the fixture network as CSV files, the parameter files and the step file; no run has been made in it."""
    base = tmp_path_factory.mktemp("family_holdout")
    data, results = base / "data", base / "results"
    _, _, parent, child = test_refit.fixture()
    write_data(data, parent, child)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HFG_RESULTS", str(results))
        test_ladder_params.write_results(results)
        put_steps(results)
    return data, results


def copy_of(source, folder):
    data, results = Path(folder) / "data", Path(folder) / "results"
    shutil.copytree(source[0], data, ignore=shutil.ignore_patterns(".cache"))
    shutil.copytree(source[1], results)
    return data, results


@contextlib.contextmanager
def pointed(data, results, run=None):
    """This process reads `data` and writes `results`, two seeds count as the full request and no worker process is started."""
    from rq2lib import ladder, ladder_runs
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(load, "DATA", Path(data))
        mp.setenv("HFG_DATA", str(data))
        mp.setenv("HFG_RESULTS", str(results))
        mp.setattr(ladder, "HOLDOUT_SEEDS", SEEDS)
        mp.setattr(ladder_runs, "run", test_ladder_stage.serial_run() if run is None else run)
        yield mp


def read(results, name):
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


def note_of(results):
    return (Path(results) / "rq2" / "family_holdout.md").read_text(encoding="utf-8")


def number(results, version, family, name, series=""):
    frame = read(results, "numbers_family_holdout.csv")
    found = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["series"] == series) & (frame["name"] == name)]["value"]
    assert len(found) == 1, (version, family, series, name, len(found))
    return found.iloc[0]


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    """One complete run of no_swarm, and what it asked of the simulator, the schedules and the refits."""
    family_holdout, _ = lazy()
    from rq2lib import ladder, refit
    data, results = copy_of(world, tmp_path_factory.mktemp("base"))
    grown, schedules, fits = [], [], []
    with pointed(data, results) as mp:
        real_grow, real_schedule, real_bundle = ladder.grow, ladder.schedule_of, refit.bundle

        def grow(schedule, spec, labels, step=load.SIM_STEP):
            net = real_grow(schedule, spec, labels, step)
            grown.append({"version": labels[2], "family": labels[3], "rung": labels[4], "seed": labels[5], "step": step, "meta_step": net.meta["step"]})
            return net

        def schedule_of(version, group):
            schedules.append((version, group))
            return real_schedule(version, group)

        def bundle(inp, node_mask=None, **kwargs):
            fits.append((inp, node_mask))
            return real_bundle(inp, node_mask=node_mask, **kwargs)

        mp.setattr(ladder, "grow", grow)
        mp.setattr(ladder, "schedule_of", schedule_of)
        mp.setattr(refit, "bundle", bundle)
        assert family_holdout.main(["--versions", "no_swarm"]) == 0
    return {"data": data, "results": results, "grown": grown, "schedules": schedules, "fits": fits}


# ---------------------------------------------------------------- the leak control
def rewired(family, seed=12):
    """(parent, child): every link with an end in the family given another parent, so that the family's own arrival schedule is the one it was.

    The new parent is dated before the child and before its own first child, and it is in the family exactly when the old one was; the links of
    the family's multi-family models onto parents of other families are among those moved.
    """
    node_sec, fam, parent, child = test_refit.fixture()
    member = fam[:, FAMILIES.index(family)]
    first_child = np.full(len(node_sec), load.NO_TIME)
    np.minimum.at(first_child, parent, node_sec[child])
    normal = (node_sec != load.NO_TIME) & (node_sec < first_child)
    rng = np.random.default_rng(seed)
    out, taken = parent.copy(), set(zip(parent.tolist(), child.tolist()))
    for e in np.flatnonzero(member[parent] | member[child]):
        c, p = int(child[e]), int(parent[e])
        if not normal[p] or node_sec[c] == load.NO_TIME:
            continue
        pool = np.flatnonzero(normal & (member == member[p]) & (node_sec < node_sec[c]))
        for new in rng.choice(pool, size=min(len(pool), 20), replace=False):
            if (int(new), c) not in taken and int(new) != c:
                out[e] = new
                taken.add((int(new), c))
                break
    return out, child


def test_left_out_parameters_are_not_used(base, world, tmp_path):
    """Changing every link of Qwen changes what Qwen is scored against and nothing that its simulated networks are grown from."""
    family_holdout, _ = lazy()
    data, results = copy_of(world, tmp_path)
    parent, child = rewired("Qwen")
    _, fam, before, _ = test_refit.fixture()
    moved = parent != before
    assert (moved & fam[child, 2] & ~fam[parent, 2]).sum() > 20 and (moved & fam[parent, 2]).sum() > 500
    write_data(data, parent, child)
    with pointed(data, results):
        assert family_holdout.main(["--versions", "no_swarm"]) == 0

    def rows(folder, name, key, family):
        frame = read(folder, name)
        return frame[frame[key] == family].reset_index(drop=True)

    used = ["version", "left_out", "rung", "status", "a", "beta", "sigma", "curve_id", "n_hits", "kernel_beta"]
    pd.testing.assert_frame_equal(rows(results, "family_holdout_params.csv", "left_out", "Qwen")[used],
                                  rows(base["results"], "family_holdout_params.csv", "left_out", "Qwen")[used])
    pd.testing.assert_frame_equal(rows(results, "family_holdout_networks.csv", "group", "Qwen"),
                                  rows(base["results"], "family_holdout_networks.csv", "group", "Qwen"))
    new, old = (rows(f, "family_holdout.csv", "group", "Qwen").set_index(["rung", "statistic"])["real"] for f in (results, base["results"]))
    assert new["M1", "top10_share"] != old["M1", "top10_share"]  # the real side did change
    other = rows(results, "family_holdout_params.csv", "left_out", "Llama")
    assert list(other["a"]) != list(rows(base["results"], "family_holdout_params.csv", "left_out", "Llama")["a"])  # Llama's training does see Qwen's links


# ---------------------------------------------------------------- the training pools
def test_training_pools(world, tmp_path):
    """Twelve pairs of version and family: three families, no multi-family model as a parent, no model of the left-out family."""
    family_holdout, _ = lazy()
    from rq2lib import refit
    data, results = copy_of(world, tmp_path)
    fits = []
    with pointed(data, results) as mp:
        real_bundle = refit.bundle

        def bundle(inp, node_mask=None, **kwargs):
            fits.append((inp, node_mask))
            return real_bundle(inp, node_mask=node_mask, **kwargs)

        mp.setattr(refit, "bundle", bundle)
        assert family_holdout.main(["--versions", *VERSIONS, "--status"]) == 3  # nothing is grown, nothing is there
    assert sorted((inp["version"], inp["family"]) for inp, _ in fits) == sorted((v, f) for v in VERSIONS for f in FAMILIES)
    _, fam, parent, child = test_refit.fixture()
    for inp, node_mask in fits:
        ids = set(inp["net"].ids)
        k = FAMILIES.index(inp["family"])
        assert not ids & family_members(inp["family"])
        assert all(ids & family_members(f) for f in FAMILIES if f != inp["family"])
        multi = {name for name, row in zip(model_ids(), fam) if row.sum() > 1}
        assert not set(inp["net"].ids[node_mask]) & multi and node_mask.sum() > 0
        assert set(inp["net"].ids[~node_mask]) == ids & multi
        out = fam[:, k]
        assert inp["cut"] == {"models": int(out.sum()), "models_multi": int((out & (fam.sum(axis=1) > 1)).sum()),
                              "links": int((out[parent] | out[child]).sum()), "links_onto_training_parents": int(((out[parent] | out[child]) & ~out[parent]).sum())}
        assert inp["cut"]["models"] > 0 and inp["cut"]["links"] > 0 and inp["cut"]["models_multi"] > 0


# ---------------------------------------------------------------- roots, arrivals, scores
def test_roots_and_arrivals_are_real(base):
    """Each family is grown on the schedule of its own network: as many models, and every arrival brings its real number of links."""
    networks = read(base["results"], "family_holdout_networks.csv")
    assert set(base["schedules"]) == {("no_swarm", f) for f in FAMILIES}
    with pointed(base["data"], base["results"]):
        for family in FAMILIES:
            real = load.load_net("no_swarm", families=(family,))
            mine = networks[networks["group"] == family]
            assert len(mine) == len(RUNGS) * len(SEEDS)
            assert set(mine["n_nodes"].astype(int)) == {real.n_nodes}
            assert set((mine["n_edges"].astype(int) + mine["n_edges_short"].astype(int))) == {real.n_edges}


def test_scores_per_family(base):
    """Four groups, five rungs, the five counted statistics of each family's own network, with the young share shown and the tail slope beside them."""
    _, score_table = lazy()
    from rq2lib import validation
    table = read(base["results"], "family_holdout.csv")
    assert list(table.columns) == list(score_table.SCORE_COLUMNS)
    mine = table[table["group"].isin(FAMILIES)]
    assert list(zip(mine["group"], mine["rung"], mine["statistic"])) == [(f, r, s) for f in FAMILIES for r in RUNGS for s in STATISTICS]
    assert set(mine.loc[mine["statistic"].isin(COUNTED), "role"]) == {"counted"}
    assert set(mine.loc[mine["statistic"] == "young_share", "role"]) == {"shown"} and set(mine.loc[mine["statistic"] == "tail_slope", "role"]) == {"diagnostic"}
    scored = (mine["role"] == "counted") & (mine["status"] == "scored")
    assert set(mine.loc[scored, "fails"]) <= {"True", "False"} and set(mine.loc[~scored, "fails"]) == {""}
    assert set(mine["n_networks"]) == {str(len(SEEDS))} and set(mine["provisional"]) == {"False"}
    networks = read(base["results"], "family_holdout_networks.csv")
    with pointed(base["data"], base["results"]):
        for family in FAMILIES:
            row = mine[(mine["group"] == family) & (mine["rung"] == "M1") & (mine["statistic"] == "depth")].iloc[0]
            assert float(row["real"]) == pytest.approx(validation.mean_depth(load.load_net("no_swarm", families=(family,))), rel=1e-7)
            own = networks[(networks["group"] == family) & (networks["rung"] == "M1")]["mean_depth"].astype(float)
            assert float(row["median"]) == pytest.approx(np.median(own), rel=1e-6)
    bases = table[table["group"].str.startswith("base:")]
    assert len(bases) == 4 * len(score_table.BASE_STATISTICS) and set(bases["status"]) == {"not scored"} and set(bases["median"]) == {""}


def toy_arrays(overlap):
    return {"hist_k": np.array([0, 1, 2, 5]), "hist_n": np.array([60, 20, 10, 2]), "leaf_share": np.array(0.65), "top10_share": np.array(0.4),
            "overlap_new": np.asarray(overlap, float), "young": np.array(3), "young_hits": np.array(10), "mean_depth": np.array(1.5), "alpha5": np.array(2.1)}


def test_overlap_without_a_list_is_no_estimate():
    """A family whose months have no top-20 list has no overlap to compare: the row says so and is not a fail."""
    _, score_table = lazy()
    real = {"hist": (np.array([0, 1, 3]), np.array([50, 30, 5])), "leaf_share": 0.6, "top10_share": 0.5, "top20_overlap": float("nan"), "young_share": 0.2,
            "tail_slope": 2.0, "depth": 1.2}
    rows = score_table.group_rows(real, [toy_arrays([np.nan] * 34), toy_arrays([np.nan] * 34)], 0.001, "no_swarm", "Gemma", "M1")
    by = {r["statistic"]: r for r in rows}
    assert [r["statistic"] for r in rows] == list(STATISTICS) and {r["group"] for r in rows} == {"Gemma"}
    overlap = by["top20_overlap"]
    assert overlap["status"] == "no estimate" and overlap["fails"] is None and "top-20 list" in overlap["note"]
    assert by["depth"]["role"] == "counted" and by["depth"]["real"] == 1.2 and by["depth"]["median"] == 1.5 and by["depth"]["fails"] is True
    with pytest.raises(ValueError, match="no networks"):
        score_table.group_rows(real, [], 0.001, "no_swarm", "Gemma", "M1")
    lost = score_table.group_rows(real, [], 0.001, "no_swarm", "Gemma", "M1", absent="joint fit: fit did not converge")
    assert {(r["status"], r["n_networks"], r["fails"]) for r in lost} == {("no estimate", 0, None)} and {r["note"] for r in lost} == {"joint fit: fit did not converge"}


# ---------------------------------------------------------------- a refit that is not usable
def llama_joint_fails(mp):
    from rq2lib import refit
    real_bundle = refit.bundle

    def bundle(inp, node_mask=None, **kwargs):
        got = real_bundle(inp, node_mask=node_mask, **kwargs)
        if inp.get("family") == "Llama":
            got["joint"].update(note="fit did not converge", spec=None, a=float("nan"), beta=float("nan"))
        return got

    mp.setattr(refit, "bundle", bundle)


def test_unusable_refit_is_not_replaced(base, world, tmp_path):
    """A refit that did not converge gives "no estimate" with its reason and no network; the other rungs are what they were."""
    family_holdout, _ = lazy()
    data, results = copy_of(world, tmp_path)
    with pointed(data, results) as mp:
        llama_joint_fails(mp)
        assert family_holdout.main(["--versions", "no_swarm"]) == 0
    params = read(results, "family_holdout_params.csv")
    lost = params[(params["left_out"] == "Llama") & (params["rung"] == "joint")].iloc[0]
    assert lost["status"] == "no estimate" and "fit did not converge" in lost["reason"] and (lost["a"], lost["beta"], lost["curve_id"]) == ("", "", "")
    assert set(params.drop(lost.name)["status"]) == {"estimate"}
    assert not list((data / ".cache" / "ladder").glob("rep_family_holdout_no_swarm_Llama_joint_*"))
    table, old = read(results, "family_holdout.csv"), read(base["results"], "family_holdout.csv")
    gone = (table["group"] == "Llama") & (table["rung"] == "joint")
    assert set(table.loc[gone, "status"]) == {"no estimate"} and set(table.loc[gone, "n_networks"]) == {"0"} and set(table.loc[gone, "fails"]) == {""}
    assert gone.sum() == len(STATISTICS)
    pd.testing.assert_frame_equal(table[~gone].reset_index(drop=True), old[~((old["group"] == "Llama") & (old["rung"] == "joint"))].reset_index(drop=True))
    first = note_of(results).split("\n\n")[0]
    assert "with Llama left out, joint fit (popularity + aging) has no estimate" in first and "fit did not converge" in first


def test_missing_network_of_a_usable_cell_stops(world, tmp_path, capsys):
    """"No estimate" is for a refit that is not usable; a network that should be there and is not stops the stage and nothing is written."""
    family_holdout, _ = lazy()
    from rq2lib import ladder_runs
    data, results = copy_of(world, tmp_path)

    def short_run(tasks, max_workers, replicate=None, chunk=None):
        for task in tasks:
            for seed in ladder_runs.missing_seeds(task):
                if (task["group"], task["rung"], seed) != ("Gemma", "M0", SEEDS[-1]):
                    ladder_runs._work(task, (seed,), replicate)
        return {"grown": 0, "complete": 0}

    with pointed(data, results, run=short_run):
        assert family_holdout.main(["--versions", "no_swarm"]) == 1
    assert "Gemma M0" in capsys.readouterr().err
    assert not [name for name in FILES if (results / "rq2" / name).exists()]


# ---------------------------------------------------------------- the steps
@pytest.mark.parametrize("rung", RUNGS)
def test_step_of_each_rung(base, rung):
    """Every network is grown at the committed step of its class, and the note names both steps and what each was checked on."""
    want = load.SIM_STEP / DIVISORS["aged" if rung in AGED else "aging_free"]
    mine = [g for g in base["grown"] if g["rung"] == rung]
    assert len(mine) == len(FAMILIES) * len(SEEDS) and {(g["step"], g["meta_step"]) for g in mine} == {(want, want)}
    for name, key in (("family_holdout_networks.csv", "group"), ("family_holdout.csv", "group")):
        frame = read(base["results"], name)
        found = frame[(frame["rung"] == rung) & frame[key].isin(FAMILIES)]["step"].astype(float)
        assert found.to_numpy() == pytest.approx(want, rel=1e-7)
    note = note_of(base["results"])
    assert f"{load.SIM_STEP / DIVISORS['aged']:g}" in note and f"{load.SIM_STEP / DIVISORS['aging_free']:g}" in note
    assert "no_swarm, full, quant_collapsed" in note and "the step is not checked against a finer one" in note
    assert "none with the parameters of a family hold-out" in note


# ---------------------------------------------------------------- versions that add up
def lines_of(results, name, prefix):
    return [line for line in (Path(results) / "rq2" / name).read_bytes().split(b"\n") if line.startswith(prefix)]


def test_versions_add_up(base, tmp_path):
    """A run of one version is complete; adding a second keeps the rows of the first byte for byte, and the note says what was run and what was cut."""
    family_holdout, _ = lazy()
    note = note_of(base["results"])
    assert "Provisional" not in note
    assert "`no_swarm`: run" in note and "`full`: not run" in note and "`quant_collapsed`: not run" in note and "plan 08-17" in note
    data, results = copy_of((base["data"], base["results"]), tmp_path)
    with pointed(data, results):
        assert family_holdout.main(["--versions", "full"]) == 0
    for name, prefix in (("family_holdout_params.csv", b"no_swarm,"), ("family_holdout_networks.csv", b"no_swarm,"), ("family_holdout.csv", b"no_swarm,"),
                         ("numbers_family_holdout.csv", b"family_holdout,no_swarm,")):
        old = lines_of(base["results"], name, prefix)
        assert old and lines_of(results, name, prefix) == old, name
        assert lines_of(results, name, prefix.replace(b"no_swarm", b"full")), name
        header = (results / "rq2" / name).read_bytes().split(b"\n")[0]
        assert header == (base["results"] / "rq2" / name).read_bytes().split(b"\n")[0]
    assert list(read(results, "family_holdout.csv")["version"].unique()) == ["full", "no_swarm"]  # load.VERSIONS order
    note = note_of(results)
    assert "`no_swarm`: run" in note and "`full`: run" in note and "`quant_collapsed`: not run" in note


def change(results, name, where, column, value):
    """Put another value into the cells of one column of a committed table."""
    frame = read(results, name)
    rows = where(frame)
    assert rows.any() and (frame.loc[rows, column] != value).all()
    frame.loc[rows, column] = value
    frame.to_csv(Path(results) / "rq2" / name, index=False, lineterminator="\n")


@pytest.mark.parametrize("name,where,column,value,word", [
    ("family_holdout_networks.csv", lambda f: f["rung"] == "M3", "step", "0.000999", "step"),
    ("family_holdout_networks.csv", lambda f: f["rung"] == "M0", "stamp", "0" * 32, "stamp"),
    ("numbers_family_holdout.csv", lambda f: f["name"] == "rule_stamp", "value", "0" * 32, "rule"),
    ("family_holdout_params.csv", lambda f: (f["rung"] == "M1") & (f["left_out"] == "Qwen"), "own_a", "0.5", "Qwen M1"),
])
def test_stale_rows_of_another_version_are_not_kept(base, tmp_path, capsys, name, where, column, value, word):
    """Rows of a version that this run does not grow are kept only when their step, statistics, rule and parameters are the present ones (WR-04)."""
    family_holdout, _ = lazy()
    data, results = copy_of((base["data"], base["results"]), tmp_path)
    change(results, name, where, column, value)
    before = {n: (results / "rq2" / n).read_bytes() for n in FILES}
    with pointed(data, results):
        assert family_holdout.main(["--versions", "full"]) == 1
    err = capsys.readouterr().err
    assert "no_swarm" in err and word in err and "run these versions again" in err, err
    assert {n: (results / "rq2" / n).read_bytes() for n in FILES} == before
    assert not list((data / ".cache" / "ladder").glob("rep_family_holdout_full_*"))   # found before a network is grown


def test_version_lines_do_not_call_the_headline_version_cut():
    """no_swarm is never on the cut list of D-02: a results folder without it says that it is missing."""
    family_holdout, _ = lazy()
    lines = family_holdout.version_lines(["full"])
    headline = next(line for line in lines if line.startswith("- `no_swarm`: not run"))
    assert "cut" not in headline and "headline version" in headline
    assert "third on the cut list" in next(line for line in lines if line.startswith("- `quant_collapsed`: not run"))


# ---------------------------------------------------------------- the stage as a program
def test_stage_fixture(world, tmp_path):
    """End to end in a process of its own: a killed or repeated run grows what is missing, and one or two workers give the same bytes."""
    first, second = copy_of(world, tmp_path / "a"), copy_of(world, tmp_path / "b")

    def stage(where, *args):
        return fitness_fixture.run(RUN, "--versions", "no_swarm", "--seeds", 2, *args, data=where[0], results=where[1], cwd=tmp_path)

    done = stage(first, "--max-workers", 2)
    assert done.returncode == 0, done.stderr
    assert "no table written" in done.stdout and not [name for name in FILES if (first[1] / "rq2" / name).exists()]  # 2 of 100 seeds
    done = stage(first, "--max-workers", 2, "--provisional")
    assert done.returncode == 0 and "0 networks to grow (40 complete)" in done.stdout, done.stderr + done.stdout
    assert set(read(first[1], "family_holdout.csv").query("not group.str.startswith('base:')")["provisional"]) == {"True"}
    assert note_of(first[1]).startswith("Provisional run: no_swarm has 2 of 100 networks per rung")
    wrote = {name: (first[1] / "rq2" / name).read_bytes() for name in FILES}
    again = stage(first, "--max-workers", 1, "--provisional")
    assert again.returncode == 0 and {name: (first[1] / "rq2" / name).read_bytes() for name in FILES} == wrote
    other = stage(second, "--max-workers", 1, "--provisional")
    assert other.returncode == 0, other.stderr
    for name in FILES:
        assert (second[1] / "rq2" / name).read_bytes() == wrote[name], name
    status = stage(second, "--status")
    assert status.returncode == 0 and "40 of 40 networks complete" in status.stdout


def test_rungs_with_aging_wait_for_the_step_file(world, tmp_path):
    data, results = copy_of(world, tmp_path)
    (results / "rq2" / "numbers_ladder_step.csv").unlink()
    done = fitness_fixture.run(RUN, "--seeds", 2, data=data, results=results, cwd=tmp_path)
    assert done.returncode == 1 and "ladder_step.py" in done.stderr
    assert not (data / ".cache" / "ladder").exists()
    bad = fitness_fixture.run(RUN, "--seeds", 101, data=data, results=results, cwd=tmp_path)
    assert bad.returncode == 2


# ---------------------------------------------------------------- the note
def test_note(base):
    """What the note must say, read from the tables of the run."""
    family_holdout, score_table = lazy()
    from rq2lib import heldout, ladder
    note = note_of(base["results"])
    shares = {f: float(number(base["results"], "no_swarm", f, "link_share")) for f in FAMILIES}
    for family, share in shares.items():
        assert f"{share:.1%}" in note
        assert f"{int(number(base['results'], 'no_swarm', family, 'cut_models')):,}" in note
        assert f"{int(number(base['results'], 'no_swarm', family, 'cut_links')):,}" in note
        assert f"| no_swarm | {family} | the other three |" in note and f"| no_swarm | {family} | {family} itself |" in note
    top = max(shares, key=shares.get)
    assert "hardest" not in note and f"Leaving out {top} takes the most data away from the fits on `no_swarm`" in note   # a statement on the data (WR-05)
    assert f"holds {shares[top]:.0%} of the `no_swarm` links" in note
    assert heldout.HELD_OUT_DECLARATION in note
    for label in ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B"):
        assert any(line.startswith(f"| no_swarm | {label} |") and line.endswith("| n/a |") for line in note.split("\n"))
    assert score_table.BASE_REASON in note
    table = read(base["results"], "family_holdout.csv")
    counted = table[(table["role"] == "counted") & (table["status"] == "scored")]
    fails = {f: int((counted[counted["group"] == f]["fails"] == "True").sum()) for f in FAMILIES}
    most = [f for f in FAMILIES if fails[f] == max(fails.values())]
    said = next(line for line in note.split("\n") if line.startswith("On `no_swarm` the scores below hold the most fails for "))
    assert all(f in said.split("(")[0] for f in most) and all(f"{f} {fails[f]} of {(counted['group'] == f).sum()}" in said for f in FAMILIES)
    first = note.split("\n\n")[0].split("\n")
    for row in table[(table["fails"] == "True") | ((table["status"] == "no estimate") & (table["role"] == "counted"))].to_dict("records"):
        label = family_holdout.statistic_label(row["statistic"], row["group"])
        said = [s for s in first if s.startswith(f"On {row['version']} with {row['group']} left out, {ladder.RUNG_LABELS[row['rung']]} ")]
        assert len(said) == 1 and label in said[0], (row["group"], row["rung"], row["statistic"])


def test_the_a_of_m3_is_qualified(monkeypatch):
    """The limits of the bands say that the fit behind M3's a gives back too little on planted networks (rq2lib.acceptance.planted_a)."""
    family_holdout, _ = lazy()
    from rq2lib import acceptance
    monkeypatch.setattr(acceptance, "planted_a", lambda: {"planted": 0.029, "mean": 0.0187, "lo": 0.0176, "hi": 0.0196, "networks": 12})
    text = family_holdout.ladder_table.low_a_text(family_holdout.LOW_A_HERE)
    assert "a = 0.029" in text and "gave 0.0187 on average" in text and "three training families and is not corrected" in text and "ladder_table.md" in text and "is not known" in text


def test_first_paragraph_names_every_fail_and_every_gap():
    family_holdout, _ = lazy()
    rows = []
    for rung in RUNGS:
        for statistic in COUNTED:
            row = {"version": "no_swarm", "group": "Qwen", "rung": rung, "statistic": statistic, "role": "counted", "status": "scored", "fails": False,
                   "real": 0.5, "median": 0.4, "lo": 0.3, "hi": 0.45, "direction": "above", "miss": 0.1, "note": ""}
            if rung == "M1" and statistic in ("top10_share", "depth"):
                row["fails"] = True
            if rung == "M2" and statistic == "top20_overlap":
                row.update(status="no estimate", fails=None, note="the family has no two months in a row with a top-20 list")
            if rung == "joint":
                row.update(status="no estimate", fails=None, note="no estimate: joint fit: fit did not converge")
            rows.append(row)
    text = family_holdout.finding(pd.DataFrame(rows), ("no_swarm",), provisional=False).split("\n")
    assert text[0].startswith("Of 25 comparisons") and "2 fail" in text[0] and "6 have no estimate" in text[0]
    assert len(text) == 1 + len(RUNGS)  # one sentence per rung
    m1 = [l for l in text if "M1 Price" in l][0]
    assert "fails two of five counted statistics" in m1 and "top-10 edge share" in m1 and "depth of Qwen" in m1
    m2 = [l for l in text if "M2 fitness" in l][0]
    assert "fails no counted statistic" in m2 and "has no estimate for month-to-month top-20 overlap" in m2
    joint = [l for l in text if "joint fit" in l][0]
    assert joint.endswith("has no estimate: joint fit: fit did not converge.")


# ---------------------------------------------------------------- the figure
def test_stats_figure(monkeypatch):
    """Five statistics by four left-out families; the real network is a line, and for degree shape one short mark per rung (its distance is per rung)."""
    family_holdout, _ = lazy()
    rows = [{"version": "no_swarm", "group": f, "rung": r, "statistic": s, "status": "scored", "median": 0.1, "lo": 0.05, "hi": 0.2,
             "real": (0.3 + 0.1 * i if s == "degree_shape" else 0.7)} for f in FAMILIES for s in COUNTED for i, r in enumerate(RUNGS)]
    fig = family_holdout.stats_figure(pd.DataFrame(rows), ("no_swarm",))
    try:
        axes = np.array(fig.axes).reshape(len(COUNTED), len(FAMILIES))
        assert [ax.get_title() for ax in axes[0]] == [f"{f} left out" for f in FAMILIES]
        for i, statistic in enumerate(COUNTED):
            for ax in axes[i]:
                marks = [seg for c in ax.collections if c.get_label() == "real network" for seg in c.get_segments()]
                lines = [float(line.get_ydata()[0]) for line in ax.lines if line.get_label() == "real network"]
                if statistic == "degree_shape":
                    found = sorted((float(seg[:, 0].mean()), float(seg[0, 1])) for seg in marks)
                    assert found == [pytest.approx((x, 0.3 + 0.1 * x)) for x in range(len(RUNGS))] and not lines
                else:
                    assert not marks and lines == [0.7]
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_provisional_flag_on_a_complete_run(base, tmp_path):
    """--provisional on a run that lacks nothing does not say that networks are missing (WR-07)."""
    family_holdout, _ = lazy()
    data, results = copy_of((base["data"], base["results"]), tmp_path)
    with pointed(data, results):
        assert family_holdout.main(["--versions", "no_swarm", "--provisional"]) == 0
    first = note_of(results).split("\n")[0]
    assert first.startswith("Provisional run: nothing is missing, the flag --provisional was given") and "fewer" not in first
