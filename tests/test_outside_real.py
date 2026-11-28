"""Real-data checks of the frozen RQ2 outside tables and their committed reports (marked `data`; OUT-01, OUT-02, D-02, D-06 to D-09, D-16).

The tables are rq2_growth/external/model_size.parquet and outside_measures.parquet, built once from the out-of-band raw Hub fetch by
rq2_growth/build_outside_measures.py. They are read through rq2lib.outside (md5-checked against their sidecars); the expectations
below are written here, not imported from the builder. test_report_reproduces_committed regenerates the results tables into a
temporary folder (HFG_RESULTS) and compares every file byte for byte with the git blob at HEAD, or with the working-tree file before
the files are committed. test_check_cli_real runs the builder's --check, which re-derives both tables from the raw; it is skipped when
the out-of-band raw is not on this machine.
test_rebuilt_size_rules_real pins the WR-01 and WR-02 fixes in the rebuilt size table (headline ids, the exemption invariant, the sidecar).
test_wr06_rescue_real pins the scope C rescue rule (plan 04-11): the rescued rows, showo2, the residual misses, the granite guard,
the either-reading invariant and the sidecar rules text.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_outside_real.py -m data -q

The report and --check runs take about a minute each.
"""
import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rq2_growth"))

from rq2lib import official, outside, sizes  # noqa: E402

pytestmark = pytest.mark.data

BUILDER = ROOT / "rq2_growth" / "build_outside_measures.py"
SUPPLEMENT_SIDECAR = ROOT / "data_supplement" / "date_supplement.provenance.json"
RESULTS = ROOT / "results" / "rq2"
OFFICIAL_LIST_MD5 = "01d6d1243b17a5a6a1990ad15b636fac"  # the list frozen for the pilot (plan 02-07)
FAMILIES = ("Qwen", "Llama", "Mistral", "Gemma")
REPORTS = [f"outside_coverage_{version}.csv" for version in ("full", "no_swarm", "quant_collapsed")] + [
    "outside_size_regex_check_full.csv", "outside_size_regex_worst_full.csv", "outside_children_check_full.csv",
    "numbers_outside.csv"]


@pytest.fixture(scope="module")
def size():
    return outside.read_size_table()[0]


@pytest.fixture(scope="module")
def meas():
    return outside.read_outside_measures()[0]


@pytest.fixture(scope="module")
def nodes():
    """The full network's nodes plus the alias-only ids, as the tables are keyed."""
    return load.load_tables("full", aliases=True)[0]


@pytest.fixture(scope="module")
def full_nodes():
    return load.load_tables("full")[0]


def prov_of(path):
    return json.loads(outside.sidecar_path(path).read_text(encoding="utf-8"))


def in_family(families, family):
    return (";" + families.fillna("") + ";").str.contains(f";{family};", regex=False)


def committed_or_working(name):
    """Bytes of results/rq2/<name> at HEAD when committed there, else the working-tree file (list-form git, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    return out.stdout if out.returncode == 0 else (RESULTS / name).read_bytes()


def test_frozen_md5():
    supplement_raw = json.loads(SUPPLEMENT_SIDECAR.read_text(encoding="utf-8"))["raw_md5"]
    for path in (outside.SIZE_PARQUET, outside.OUTSIDE_PARQUET):
        prov = prov_of(path)
        assert prov["parquet_md5"] == official.file_md5(path), path.name
        assert prov["raw_md5"] == supplement_raw, path.name
        assert prov["raw_fetch"]["test_run"] is False, path.name
    assert outside.read_size_table()[1] == prov_of(outside.SIZE_PARQUET)["parquet_md5"]
    assert outside.read_outside_measures()[1] == prov_of(outside.OUTSIDE_PARQUET)["parquet_md5"]


def test_rows_and_ids(size, meas, nodes):
    ids = set(nodes["id"])
    for name, table in (("size", size), ("outside", meas)):
        assert len(table) == len(ids), name
        assert set(table["id"]) == ids, name
        assert not table["id"].duplicated().any(), name


def test_tiers_sum(size):
    counts = size["size_source"].value_counts()
    assert int(counts.sum()) == len(size)
    assert set(counts.index) <= set(sizes.SIZE_SOURCES)
    assert (size["size_source"] == "missing").equals(size["params"].isna())  # unknown sizes are NA, nothing else is
    assert {k: int(v) for k, v in counts.items()} == {k: v for k, v in prov_of(outside.SIZE_PARQUET)["counts"].items() if k != "n_rows"}


def test_family_coverage(size, full_nodes):
    sized = size.set_index("id")["params"].notna().reindex(full_nodes["id"]).to_numpy(bool)
    families = full_nodes["families"].reset_index(drop=True)
    table = pd.read_csv(RESULTS / "outside_coverage_full.csv", index_col="group")
    for family in FAMILIES:
        mask = in_family(families, family).to_numpy(bool)
        share = sized[mask].mean()
        assert share >= 0.99, (family, share)
        assert int(table.loc[family, "nodes"]) == int(mask.sum()), family
        assert int(table.loc[family, "sized"]) == int(sized[mask].sum()), family
        assert table.loc[family, "sized_share"] == pytest.approx(share, abs=1e-9), family
    assert sized.mean() >= 0.90
    assert int(table.loc["all", "nodes"]) == len(full_nodes)
    assert int(table.loc["all", "sized"]) == int(sized.sum())
    assert table.loc["all", "sized_share"] >= 0.90


def test_rebuilt_size_rules_real(size):
    """The size table rebuilt by plan 04-09 carries the WR-01 and WR-02 rules (D-02, D-03 as amended on 2026-11-28)."""
    by_id = size.set_index("id")
    for name, params in (("Cognute02/llama_3_1_8B_16bit", 8_000_000_000), ("19uez/GRPO_llama3_2_3B_16_005_2k", 3_000_000_000),
                         ("AnishV004/MedFT_Llama3_3_70B_16bit", 70_000_000_000)):  # WR-01: underscore-joined versions
        assert int(by_id.loc[name, "params"]) == params, name
        assert by_id.loc[name, "size_source"] == "regex", name
    for name in ("ConicCat/NemoPlotter-12B", "6shmqshy7q-dot/OLMo3-190M-zh-sft", "Cambridge-KAIST2/SmolLM-14m-Dolma-v0.4-zloss"):
        row = by_id.loc[name]  # WR-02: the name corroborates the own safetensors count, so it is kept
        assert int(row["params"]) == int(row["own_params_safetensors"]), name
        assert row["size_source"] == "safetensors", name
        assert not bool(row["is_untyped_adapter"]), name
    own = size["own_params_safetensors"].where(size["own_params_safetensors"] > 0, size["own_params_gguf"])
    flagged = size["is_untyped_adapter"] & (own > 0) & size["regex_params"].notna()
    ratio = (size.loc[flagged, "regex_params"].astype("float64") / own[flagged].astype("float64") - 1).abs()
    assert not (ratio <= 0.35).any()  # no flagged node has a name within 35% of its own count
    prov = prov_of(outside.SIZE_PARQUET)
    assert prov["untyped_adapter_share"] == 0.1  # D-03 threshold unchanged
    assert prov["untyped_adapter_name_tolerance"] == 0.35
    assert prov["n_untyped_adapter"] == int(size["is_untyped_adapter"].sum())
    numbers = pd.read_csv(RESULTS / "numbers_outside.csv", dtype=str, keep_default_na=False)
    exempt = numbers.loc[numbers["name"] == "n_untyped_adapter_exempt", "value"]
    assert len(exempt) == 1 and prov["n_untyped_adapter_exempt"] >= 1
    assert str(prov["n_untyped_adapter_exempt"]) == exempt.iloc[0]


def test_wr06_rescue_real(size):
    """The size table rebuilt by plan 04-11 carries the WR-06 scope C rescue rule (D-02, D-03 as amended on 2026-11-28)."""
    by_id = size.set_index("id")
    for name, params, source in (("Alannikos768/BanterBot_1_8b-chat", 1_800_000_000, "regex"),
                                 ("popup1/qwen25_1_5b_korean_unsloth", 1_500_000_000, "regex"),
                                 ("glouriousgautam/qwen2_1_5b_lvn_chat", 1_500_000_000, "regex"),
                                 ("Alannikos768/BanterBot_1_8b-chat-w4a16-4bit", 1_800_000_000, "parent:quantized"),
                                 ("mradermacher/BanterBot_1_8b-chat-GGUF", 1_800_000_000, "parent:quantized"),
                                 ("mradermacher/BanterBot_1_8b-chat-i1-GGUF", 1_800_000_000, "parent:quantized")):  # rescued rows
        assert int(by_id.loc[name, "params"]) == params, name
        assert by_id.loc[name, "size_source"] == source, name
    banter = by_id.loc["Alannikos768/BanterBot_1_8b-chat"]
    assert banter["size_confidence"] == "MEDIUM"
    assert int(banter["regex_params"]) == 8_000_000_000  # the primary reading stays in regex_params
    showo = by_id.loc["gatilin/showo2_1_5b_visual_flow_components"]  # either reading corroborates the own count (WR-02)
    assert int(showo["params"]) == int(showo["own_params_safetensors"]) == 1_287_472_864
    assert showo["size_source"] == "safetensors" and not bool(showo["is_untyped_adapter"])
    for name, params in (("GitBag/sft_tldr_pythia_1_4b", 4_000_000_000), ("Alannikos768/BoostBot_1_8b-chat", 8_000_000_000),
                         ("zeromodels/granite_speech_3_3_2b", 2_000_000_000)):  # residual misses and the guard stay as before
        assert int(by_id.loc[name, "params"]) == params, name
        assert by_id.loc[name, "size_source"] == "regex", name
    own = size["own_params_safetensors"].where(size["own_params_safetensors"] > 0, size["own_params_gguf"])
    flagged = size[size["is_untyped_adapter"] & (own > 0)]
    for repo_id, count in zip(flagged["id"], own[flagged.index].astype("float64")):
        readings = [flagged.set_index("id").loc[repo_id, "regex_params"], sizes.alternative_name_size(repo_id)]
        assert not any(pd.notna(x) and abs(float(x) / count - 1) <= 0.35 for x in readings), repo_id  # neither reading within 35%
    prov = prov_of(outside.SIZE_PARQUET)
    assert prov["rules"] == sizes.RULES
    numbers = pd.read_csv(RESULTS / "numbers_outside.csv", dtype=str, keep_default_na=False)
    rescued = numbers.loc[numbers["name"] == "n_regex_rescued", "value"]
    assert prov["n_regex_rescued"] >= 1 and len(rescued) == 1 and str(prov["n_regex_rescued"]) == rescued.iloc[0]
    rx = prov["rules"]["regex"]  # the residual misses, each stated with the reading the table stores
    reads = lambda v: f"{v / 1e9:g}b"  # noqa: E731
    pythia = int(by_id.loc["GitBag/sft_tldr_pythia_1_4b", "params"])
    assert "sft_tldr_pythia_1_4b reads as " + reads(pythia) in rx
    parent = int(by_id.loc["internlm/internlm2_5-7b-chat", "params"])
    boost = int(by_id.loc["Alannikos768/BoostBot_1_8b-chat", "params"])
    assert parent == 7_737_708_544
    assert "boostbot_1_8b-chat under a " + f"{parent / 1e9:.1f}b" + " parent reads as " + reads(boost) in rx
    orca = by_id.loc["pankajmathur/orca_mini_v8_0_70b"]
    assert int(orca["regex_params"]) == 700_000_000 and int(orca["params"]) == int(orca["own_params_safetensors"])
    assert "orca_mini_v8_0_70b reads as " + reads(int(orca["regex_params"])) in rx
    assert pd.isna(by_id.loc["4ndr3w/mistral7b_instruct_generation", "regex_params"])
    assert "mistral7b gives no size" in rx
    tolerance = prov["untyped_adapter_name_tolerance"]
    assert "n_regex_rescued" in rx and f"more than {tolerance:g} off" in rx and f"{tolerance:g} is UNTYPED_ADAPTER_NAME_TOLERANCE" in rx


def test_regex_validation():
    table = pd.read_csv(RESULTS / "outside_size_regex_check_full.csv", index_col="subset")
    assert table.loc["non_quant", "share_within_35"] >= 0.85  # RESEARCH A5
    assert table.loc["non_quant", "n_both"] > 50000


def test_official_real(meas, nodes, full_nodes):
    listed, md5 = official.read_official()
    assert md5 == OFFICIAL_LIST_MD5
    assert prov_of(outside.OUTSIDE_PARQUET)["official_list_md5"] == OFFICIAL_LIST_MD5
    by_id = meas.set_index("id")
    # expected flags per listed id, collapsed over its families (written here, not taken from the builder)
    expected = {}
    for family in FAMILIES:
        for row in listed[listed["family"] == family].itertuples():
            e = expected.setdefault(row.id, {"official": False, "is_root": False, "mirror_of": ""})
            e["official"] |= row.official
            e["is_root"] |= row.is_root
            e["mirror_of"] = e["mirror_of"] or row.mirror_of
    assert expected and set(expected) <= set(by_id.index)
    got = by_id.loc[list(expected)]
    assert not got["official"].isna().any() and not got["is_root"].isna().any()
    assert got["official"].astype(bool).tolist() == [expected[i]["official"] for i in got.index]
    assert got["is_root"].astype(bool).tolist() == [expected[i]["is_root"] for i in got.index]
    assert got["mirror_of"].tolist() == [expected[i]["mirror_of"] for i in got.index]
    # NA outside the four families: no family at all, and alias-only ids
    none = set(full_nodes.loc[full_nodes["families"] == "", "id"]) | (set(nodes["id"]) - set(full_nodes["id"]))
    assert none and not (none & set(expected))
    na = by_id.loc[sorted(none)]
    assert na["official"].isna().all() and na["is_root"].isna().all()
    assert (na["mirror_of"] == "").all()
    assert int(by_id["official"].fillna(False).sum()) == prov_of(outside.OUTSIDE_PARQUET)["counts"]["n_official"]


def test_semantics_real(meas):
    prov = prov_of(outside.OUTSIDE_PARQUET)
    both = meas[meas["downloads_30d"].notna() & meas["downloads_all_time"].notna()]
    share = float((both["downloads_30d"] <= both["downloads_all_time"]).mean())
    assert prov["downloads_le_all_time_share"] == pytest.approx(share, abs=1e-12)
    assert share >= 0.99
    assert prov["primary_popularity_correlate"] == "downloads_all_time"  # D-06
    assert prov["secondary_popularity_correlates"] == ["downloads_30d", "likes"]


def test_fetch_window_real(meas):
    prov = prov_of(outside.OUTSIDE_PARQUET)
    window = outside.fetch_window(meas)
    assert window == prov["fetch_window"]
    assert window["span_days"] <= outside.MAX_FETCH_SPAN_DAYS  # D-16
    assert prov["fetch_date"] == window["first"][:10]
    raw_sidecar = outside.sidecar_path(outside.RAW_DEFAULT)
    if raw_sidecar.is_file():  # the out-of-band raw is not on every machine; only this comparison depends on it
        assert window == json.loads(raw_sidecar.read_text(encoding="utf-8"))["fetch_window"]


@pytest.mark.slow
def test_report_reproduces_committed(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    run = subprocess.run([sys.executable, str(BUILDER), "--report"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                         env={**env, "HFG_RESULTS": str(tmp_path)})
    assert run.returncode == 0, run.stderr
    written = sorted(p.name for p in (tmp_path / "rq2").iterdir())
    assert written == sorted(REPORTS)
    for name in REPORTS:
        assert (tmp_path / "rq2" / name).read_bytes() == committed_or_working(name), name


@pytest.mark.slow
def test_check_cli_real():
    if not outside.RAW_DEFAULT.is_file():
        pytest.skip("out-of-band raw not present")
    run = subprocess.run([sys.executable, str(BUILDER), "--check"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "ALL CHECKS PASSED" in run.stdout
    assert not any(line.startswith("note:") for line in run.stdout.splitlines())
    assert "the size table equals the table re-derived from the raw" in run.stdout
    assert "the outside table equals the table re-derived from the raw" in run.stdout
