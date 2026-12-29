"""Tests for the young-share and first-mover stage rq2_growth/first_movers.py on the generated four-family dataset (AGE-02, AGE-03;
D-08, D-09, D-15), plan 07-12.

The tracer fixture builds the dataset of tests/kernel_fixture.py and runs the stage in a subprocess from a folder that is neither the
repo root nor rq2_growth/, with HFG_DATA at the dataset and HFG_RESULTS at a temporary folder (list-form arguments, no PYTHONPATH).
It runs the real-network part only (--seeds 0 --provisional) and compares what the stage wrote with the library functions applied to
the same data in a second process. The full fixture runs the four aging-free controls with 2 seeds (1 and 2 workers) and a complete
run with the default 20 seeds writes the note. Nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_first_movers_stage.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hubs_fixture
import kernel_fixture
from test_hubs_stage import listing, numeric_tokens, read, rq2_files, run

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "first_movers.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
NETWORKS = ("real", "M0", "M1", "M2_measured", "gamma")
MOVER_NETWORKS = ("real", "M1")
DAYS = ("30", "90", "365")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
YOUNG_COLUMNS = ["version", "network", "days", "month", "share", "lo", "hi", "n_seeds"]
MOVER_COLUMNS = ["version", "network", "upload_month", "n_models", "mean_final_children", "mean_first_year_children", "final_lo",
                 "final_hi", "first_year_lo", "first_year_hi", "n_seeds"]
TRAJECTORY_COLUMNS = ["version", "id", "upload_month", "month", "children"]
BASE_COLUMNS = ["version", "base", "upload_month", "children", "rank", "months_in_top_new", "months_in_top_total",
                "first_year_children"]
OUTPUTS = ("hub_young.csv", "hub_first_movers.csv", "hub_trajectories.csv", "hub_bases.csv", "numbers_first_movers.csv",
           "hub_young.png", "hub_first_movers.png", "hub_trajectories.png")
INPUTS = tuple(f"{kind}_{v}.csv" for kind in ("params", "fitness_params") for v in VERSIONS)
HUB_FILES = ("hub_turnover.csv", "hub_top20.csv", "numbers_hubs.csv", "hub_turnover.png", "hubs.md")  # plan 07-02's outputs
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof|because|caused by)\b", re.IGNORECASE)


def number(frame, version, family, series, name):
    """The one value of a numbers frame (text); fails when the row is missing or not unique."""
    rows = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["series"] == series) & (frame["name"] == name)]
    assert len(rows) == 1, (version, family, series, name, len(rows))
    return rows["value"].iloc[0]


RECOMPUTE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "rq2_growth")]
import numpy as np
import load
from rq2lib import events, fitness_real, params, turnover
version = sys.argv[2]
start, end = fitness_real.window()
net = load.load_net(version, families=params.FAMILIES)
rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
months = turnover.window_months()
out = {"young": {str(d): [None if np.isnan(x) else x for x in turnover.young_share_by_month(net, rep, months, d)["share"]]
                 for d in (30, 90, 365)}}
frame = turnover.first_movers(net, rep, end)
count = np.bincount(frame["upload_month"].to_numpy() - frame["upload_month"].min())
out["n_models"] = {turnover.month_label(int(frame["upload_month"].min()) + i): int(c) for i, c in enumerate(count) if c}
out["n_delayed"] = frame.attrs["n_delayed"]
print(json.dumps(out))
"""


def recompute(tracer_base, data, version):
    """The young shares, the models per upload month and the delayed count of one version, from the library in a second process."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env["HFG_DATA"] = str(data)
    done = subprocess.run([sys.executable, "-c", RECOMPUTE, str(ROOT), version], capture_output=True, text=True, encoding="utf-8",
                          cwd=tracer_base, env=env)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def tracer(tmp_path_factory):
    """Build the dataset and run the real-network part of the stage for no_swarm."""
    base = tmp_path_factory.mktemp("movers_tracer")
    before = listing(REPO_RESULTS)
    data, expected = kernel_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    res = base / "res"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, "--provisional", data=data, results=res, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, expected=expected, done=done, res=res, elsewhere=elsewhere, before=before,
                           after=listing(REPO_RESULTS))


# ---------------------------------------------------------------- the tracer
def test_first_movers_end_to_end(tracer):
    """The stage exits 0 and writes every table and figure for the real network; nothing is written to the repo."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    assert sorted(rq2_files(tracer.res)) == sorted(OUTPUTS)
    young = read(tracer.res, "hub_young.csv")
    assert list(young.columns) == YOUNG_COLUMNS
    assert set(young["network"]) == {"real"} and set(young["days"]) == set(DAYS) and set(young["version"]) == {"no_swarm"}
    movers = read(tracer.res, "hub_first_movers.csv")
    assert list(movers.columns) == MOVER_COLUMNS and set(movers["network"]) == {"real"}
    assert list(read(tracer.res, "hub_trajectories.csv").columns) == TRAJECTORY_COLUMNS
    assert list(read(tracer.res, "hub_bases.csv").columns) == BASE_COLUMNS
    assert tracer.after == tracer.before


def test_real_rows_equal_the_library(tracer):
    """The real young shares and the models per upload month equal turnover.* on the same data (the stage adds no arithmetic)."""
    assert tracer.done.returncode == 0, tracer.done.stderr
    want = recompute(tracer.base, tracer.data, "no_swarm")
    young = read(tracer.res, "hub_young.csv")
    for days in DAYS:
        rows = young[young["days"] == days]
        assert len(rows) == 34 and rows["month"].iloc[0] == "2024-01" and rows["month"].iloc[-1] == "2026-10"
        got = [None if v == "" else float(v) for v in rows["share"]]
        assert len(got) == len(want["young"][days])
        for a, b in zip(got, want["young"][days]):
            assert (a is None and b is None) or abs(a - b) < 1e-6
    movers = read(tracer.res, "hub_first_movers.csv")
    assert {m: int(n) for m, n in zip(movers["upload_month"], movers["n_models"])} == want["n_models"]
    numbers = read(tracer.res, "numbers_first_movers.csv")
    assert int(number(numbers, "no_swarm", "real", "", "n_delayed_left_out")) == want["n_delayed"]


def test_hub_files_untouched(tracer):
    """A results folder that already holds the five files of plan 07-02 keeps them byte for byte through a run."""
    res = tracer.base / "res_with_hubs"
    (res / "rq2").mkdir(parents=True)
    before = {}
    for name in HUB_FILES:
        source = REPO_RESULTS / name
        if source.is_file():
            shutil.copy2(source, res / "rq2" / name)
            before[name] = (res / "rq2" / name).read_bytes()
    assert before, "the committed files of plan 07-02 are missing"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, "--provisional", data=tracer.data, results=res, cwd=tracer.elsewhere)
    assert done.returncode == 0, done.stderr
    for name, data in before.items():
        assert (res / "rq2" / name).read_bytes() == data, name


def test_partial_needs_provisional(tracer):
    """A --versions subset or fewer than 20 seeds without --provisional exits 2 and writes nothing."""
    res = tracer.base / "res_refused"
    done = run(STAGE, "--versions", "no_swarm", "--seeds", 0, data=tracer.data, results=res, cwd=tracer.elsewhere)
    assert done.returncode == 2 and "--provisional" in done.stderr
    assert not res.exists() or not any(res.rglob("*.*"))


# ================================================================ control networks, base rows, figures and note
@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """The fixture dataset with its params files, and two provisional runs (2 seeds, all versions) with 1 and 2 workers."""
    base = tmp_path_factory.mktemp("movers_full")
    before = listing(REPO_RESULTS)
    data, results, expected = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    runs = {}
    for name, workers in (("one", 1), ("two", 2)):
        res = base / f"res_{name}"
        shutil.copytree(results, res)
        runs[name] = (res, run(STAGE, "--seeds", 2, "--provisional", "--max-workers", workers, data=data, results=res, cwd=elsewhere))
    return SimpleNamespace(base=base, data=data, results=results, expected=expected, elsewhere=elsewhere, runs=runs, before=before,
                           after=listing(REPO_RESULTS))


def test_first_movers_full_outputs(full):
    """--seeds 2 --provisional on all versions: the tables, figures and numbers exist; young share has four controls, first movers only M1."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    assert sorted(set(rq2_files(res)) - set(INPUTS)) == sorted(OUTPUTS)  # no note for a partial run
    young = read(res, "hub_young.csv")
    for version in VERSIONS:
        part = young[young["version"] == version]
        assert set(part["network"]) == set(NETWORKS) and set(part["days"]) == set(DAYS)
    controls = young[young["network"] != "real"]
    assert (controls["n_seeds"] == "2").all() and (young[young["network"] == "real"]["n_seeds"] == "1").all()
    has = controls["share"] != ""
    assert has.any() and (controls[has]["lo"] != "").all() and (controls[has]["hi"] != "").all()
    assert (controls[has]["lo"].astype(float) <= controls[has]["share"].astype(float) + 1e-12).all()
    assert (controls[has]["share"].astype(float) <= controls[has]["hi"].astype(float) + 1e-12).all()
    shares = young[young["share"] != ""]["share"].astype(float)
    assert ((shares >= 0) & (shares <= 1)).all()
    movers = read(res, "hub_first_movers.csv")
    for version in VERSIONS:
        assert set(movers[movers["version"] == version]["network"]) == set(MOVER_NETWORKS)  # D-09: popularity only, no other control
    sim = movers[movers["network"] == "M1"]
    assert (sim["n_seeds"] == "2").all()
    finite = sim[sim["mean_final_children"] != ""]
    assert (finite["final_lo"].astype(float) <= finite["mean_final_children"].astype(float) + 1e-12).all()
    numbers = read(res, "numbers_first_movers.csv")
    for version in VERSIONS:
        for network in NETWORKS:
            for days in DAYS:
                for name in ("young_share_recent", "young_share_early"):
                    number(numbers, version, network, f"{days}d", name)
                    if network != "real":
                        number(numbers, version, network, f"{days}d", name + "_lo")
        for network in MOVER_NETWORKS:
            for name in ("spearman_final_children", "spearman_first_year_children", "n_with_child", "n_with_first_year_child"):
                number(numbers, version, network, "", name)
    assert full.after == full.before  # nothing written to the repo's own results/rq2


def test_young_limits_and_controls_are_ordered(full):
    """For the real network and every control the share at 30 days is at most that at 90, which is at most that at 365."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    young = read(res, "hub_young.csv")
    young = young[young["share"] != ""].copy()
    young["share"] = young["share"].astype(float)
    wide = young.pivot_table(index=["version", "network", "month"], columns="days", values="share")
    both = wide.dropna()
    assert len(both) > 0
    assert (both["30"] <= both["90"] + 1e-9).all() and (both["90"] <= both["365"] + 1e-9).all()


def test_base_rows(full):
    """The four matched bases have rows on all three versions: upload month, children, rank, months in the top 20 both ways, first year."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    bases = read(res, "hub_bases.csv")
    assert set(bases["version"]) == set(VERSIONS)
    for version in VERSIONS:
        part = bases[bases["version"] == version]
        assert list(part["base"]) == list(BASE_LABELS)
        assert (part["rank"].astype(int) >= 1).all()
        assert ((part["months_in_top_new"].astype(int) >= 0) & (part["months_in_top_new"].astype(int) <= 34)).all()
        assert ((part["months_in_top_total"].astype(int) >= 0) & (part["months_in_top_total"].astype(int) <= 34)).all()
    # an independent count of the children of each base: the edges.csv rows of that parent whose child is dated before 2026-11-01
    import csv
    created = {}
    with open(full.data / "nodes.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            created[row["id"]] = row["created_at"]
    for label, base_id in hubs_fixture.BASE_IDS.items():
        with open(full.data / "edges.csv", newline="", encoding="utf-8") as handle:
            kids = [r["child"] for r in csv.DictReader(handle) if r["parent"] == base_id]
        dated = [c for c in kids if created[c] and created[c] < "2026-11-01"]
        row = bases[(bases["version"] == "full") & (bases["base"] == label)].iloc[0]
        assert int(row["children"]) == len(dated), label


def children_at_the_end(data, version, end="2026-11-01"):
    """{id: children dated before `end`} of the pooled four-family network of one version, from the fixture csv files alone.

    Written independently of load.py: the nodes of the version (no swarm nodes for no_swarm, no quantised copies for quant_collapsed)
    in one of the four families, the edges of the version's file between two such nodes, a child counted when its created_at is dated
    before `end` (ISO text compares in time order).
    """
    import csv
    families = {"Llama", "Mistral", "Qwen", "Gemma"}
    created = {}
    with open(data / "nodes.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if version == "no_swarm" and row["is_swarm"] == "True":
                continue
            if version == "quant_collapsed" and row["is_quant_copy"] == "True":
                continue
            if families & set(row["families"].split(";")):
                created[row["id"]] = row["created_at"]
    count = dict.fromkeys(created, 0)
    with open(data / ("edges_quant_collapsed.csv" if version == "quant_collapsed" else "edges.csv"), newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["parent"] in created and row["child"] in created and created[row["child"]] and created[row["child"]] < end:
                count[row["parent"]] += 1
    return count


def test_trajectories_end_at_the_final_children(full):
    """hub_trajectories.csv holds 20 models per version with k_i(t) non-decreasing; the last value is the model's final children."""
    res, done = full.runs["one"]
    assert done.returncode == 0, done.stderr
    table = read(res, "hub_trajectories.csv")
    for version in VERSIONS:
        part = table[table["version"] == version]
        assert part["id"].nunique() == 20
        for _, one in part.groupby("id"):
            children = one.sort_values("month")["children"].astype(int).to_numpy()
            assert (np.diff(children) >= 0).all()
            assert one["month"].max() == "2026-10"
    top = table[(table["version"] == "full") & (table["month"] == "2026-10")]
    assert (top["children"].astype(int) > 0).all()
    # the last value of every model's trajectory is its children dated before 2026-11-01, counted from the fixture files
    for version in VERSIONS:
        count = children_at_the_end(full.data, version)
        part = table[table["version"] == version]
        last = part[part["month"] == "2026-10"].set_index("id")["children"].astype(int)
        assert len(last) == 20 and set(last.index) <= set(count), version
        assert {i: int(c) for i, c in last.items()} == {i: count[i] for i in last.index}, version
        top20 = sorted(count.values(), reverse=True)[:20]
        assert sorted(last, reverse=True) == top20, version  # the 20 models are the 20 with the most children


def test_first_movers_byte_identical(full):
    """--max-workers 1 and 2 give identical bytes for every output."""
    (one, done_one), (two, done_two) = full.runs["one"], full.runs["two"]
    assert done_one.returncode == 0 and done_two.returncode == 0, done_one.stderr + done_two.stderr
    names = sorted(set(rq2_files(one)) - set(INPUTS))
    assert names == sorted(set(rq2_files(two)) - set(INPUTS)) == sorted(OUTPUTS)
    for name in names:
        assert (one / "rq2" / name).read_bytes() == (two / "rq2" / name).read_bytes(), name


def test_failed_worker_leaves_no_output(full):
    """A run whose inputs are damaged (a params file removed) exits 1 with an error and writes no output file."""
    res = full.base / "res_broken"
    shutil.copytree(full.results, res)
    (res / "rq2" / "params_no_swarm.csv").unlink()
    done = run(STAGE, "--seeds", 2, "--provisional", "--max-workers", 2, data=full.data, results=res, cwd=full.elsewhere)
    assert done.returncode == 1 and "error" in done.stderr
    assert sorted(rq2_files(res)) == sorted(n for n in INPUTS if n != "params_no_swarm.csv")


@pytest.fixture(scope="module")
def complete(full):
    """A complete run (all versions, the default 20 seeds): the only kind that writes the note."""
    res = full.base / "res_complete"
    shutil.copytree(full.results, res)
    done = run(STAGE, "--max-workers", 2, data=full.data, results=res, cwd=full.elsewhere)
    return SimpleNamespace(res=res, done=done)


def test_first_movers_note(full, complete):
    """first_movers.md quotes the declaration, names the limits, the bases and the panel that corrects for late models, and holds only numbers of numbers_first_movers.csv."""
    from rq2lib import heldout
    assert complete.done.returncode == 0, complete.done.stderr
    assert "first_movers.md" in rq2_files(complete.res)
    text = (complete.res / "rq2" / "first_movers.md").read_text(encoding="utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    assert "## Held-out data" in text and "## Coverage" in text
    for label in BASE_LABELS:
        assert label in text, label
    for version in VERSIONS:
        assert version in text
    assert not FORBIDDEN.search(text)
    assert "no Phase 8 parameter may be chosen from" in text  # the one-line warning
    # late models have had less time: the note says which panel does not correct for it and which does
    assert "does not correct" in text and "equal-age" in text
    for limit in ("30 days", "90 days", "365 days"):
        assert limit in text, limit
    numbers = read(complete.res, "numbers_first_movers.csv")
    assert (numbers["value"] != "PROVISIONAL").all()
    assert number(numbers, "", "", "", "provisional") == "False"
    allowed = set()
    for value in numbers["value"]:
        try:
            v = float(value)
        except ValueError:
            continue
        allowed.update({v, float(format(v, ".3g"))})
    body = text.replace(heldout.HELD_OUT_DECLARATION, " ")
    stray = [t for t in numeric_tokens(body) if t not in allowed]
    assert not stray, f"numbers in the note that numbers_first_movers.csv does not hold: {stray[:10]}"


def test_complete_run_is_final(complete):
    """A complete run's table has 20 seeds on the control rows, and only the real network and M1 in the first-mover table."""
    assert complete.done.returncode == 0, complete.done.stderr
    young = read(complete.res, "hub_young.csv")
    assert set(young[young["network"] != "real"]["n_seeds"]) == {"20"}
    movers = read(complete.res, "hub_first_movers.csv")
    assert set(movers["network"]) == set(MOVER_NETWORKS) and set(movers[movers["network"] == "M1"]["n_seeds"]) == {"20"}


def test_no_aging_network_in_the_tables(complete):
    """Every network named in the tables is the real one or an aging-free control (D-15)."""
    from rq2lib import control_nets
    allowed = {"real", *control_nets.CONTROLS}
    assert set(read(complete.res, "hub_young.csv")["network"]) == allowed
    assert set(read(complete.res, "hub_first_movers.csv")["network"]) == {"real", control_nets.POPULARITY_ONLY}
    numbers = read(complete.res, "numbers_first_movers.csv")
    assert {f for f in numbers["family"] if f and not f.startswith("base:")} <= allowed
    assert not any("aging" in name for name in numbers["name"])
