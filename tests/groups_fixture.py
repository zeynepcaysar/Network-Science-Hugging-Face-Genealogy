"""Generated dataset for the group-table freeze tests (FIT-05, D-10, D-11): the Phase 5 kernel fixture plus model records.

build(root) starts from kernel_fixture.build(root) and adds, under root:
- three extra nodes in nodes.csv, edges.csv and edges_quant_collapsed.csv: two uploads of one author (quant-fan) of which one is
  a quantized copy (a quantized share of exactly 0.5) and the only node of lone-user;
- data/models.jsonl with one record for most nodes: the first license tag drawn from a fixed list that covers every licence
  class and at least one each of cc-by-sa-4.0, cc-by-nd-4.0, cc0-1.0 and unlicense, some records without a licence tag, one
  record with two license tags, and some nodes without a record;
- data/MANIFEST.txt rewritten in the real format with the md5 of every file including models.jsonl;
- external/official_list.csv with its sidecar (the rule of rq2lib.official on the fixture's nodes) and
  external/model_size.parquet with its sidecar (parameter counts at every size-class edge, NaN, and two mixture-of-experts rows).

    data_dir, external_dir, expected = groups_fixture.build(tmp_path)

expected is written by hand from the builder's own lists, never from rq2lib.groupsfreeze: licence (id -> (literal class, wide class)),
licence_source (id -> source), uploader (id -> type), size (id -> (size_class, size_class_active)), line (id -> (line, distance)
under line scheme two), n_nodes, ids (nodes.csv order) and no_record (ids without a record).
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import kernel_fixture as kf
from rq2lib import official, outside, sizes

NO_RECORD = object()
HAND_LICENCE = {  # id -> first license tag; None is a record without a licence tag, NO_RECORD means no record at all
    "meta-llama/Llama-3.1-8B": "llama3.1", "meta-llama/Llama-3.1-8B-Instruct": "llama3.1",
    "Qwen/Qwen2.5-7B": "other", "Qwen/Qwen2.5-7B-Instruct": "apache-2.0", "mistralai/Mistral-7B-v0.1": "apache-2.0",
    "google/gemma-2-9b": "gemma", "google/gemma-2-9b-it": None,
    "merge-lab/llama-mistral-merge": "cc-by-sa-4.0", "merge-lab/qwen25-merge": "cc-by-nd-4.0", "merge-lab/qwen-merge": "cc0-1.0",
    "lateuser/qwen-late": "unlicense", "quant-fan/model-a": "cc-by-nc-4.0", "quant-fan/model-b-GPTQ": "mit",
    "lone-user/lone-model": "cc-by-4.0", "olduser/llama-undated": NO_RECORD, "olduser/orphan-root": NO_RECORD,
}
CYCLE = ("apache-2.0", "mit", "cc-by-4.0", "openrail", None, "gpl-3.0", "bsd-3-clause", "llama3.2", "cc-by-nc-sa-4.0", "gemma")
TWO_LICENCES = "merge-lab/qwen25-merge"  # written with a second license tag after the first (first wins)
HAND_SIZE = {  # id -> (params, params_active, is_moe)
    "meta-llama/Llama-3.1-8B": (8_030_261_248, None, False), "Qwen/Qwen1.5-0.5B": (999_999_999, None, False),
    "mistralai/Mistral-7B-v0.1": (1_000_000_000, None, False), "google/gemma-7b": (40_000_000_000, None, False),
    "google/gemma-2-9b": (None, None, False), "mistralai/Mixtral-8x7B-v0.1": (46_700_000_000, 12_900_000_000, True),
    "lateuser/qwen-late": (30_000_000_000, 3_000_000_000, True),
}
SIZE_CYCLE = (500_000_000, 1_500_000_000, 7_000_000_000, 13_000_000_000, 30_000_000_000, 70_000_000_000)
EXTRA_NODES = (("quant-fan/model-a", "Llama", 2, "quant-fan", False, "meta-llama/Llama-3.1-8B", "finetune"),
               ("quant-fan/model-b-GPTQ", "Llama", 3, "quant-fan", True, "meta-llama/Llama-3.1-8B-Instruct", "quantized"),
               ("lone-user/lone-model", "Llama", 2, "lone-user", False, "meta-llama/Llama-3.1-8B", "finetune"))


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def class_of(size):
    edges = (1e9, 3e9, 9e9, 20e9, 40e9)
    names = ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B")
    if size is None:
        return "unknown"
    return names[sum(1 for e in edges if size >= e)]


def build(root):
    """Write the dataset under root and return (data_dir, external_dir, expected)."""
    data, _ = kf.build(root)
    created = kf.stamp(kf.sec(2025, 3, 1, 12))
    header, rows = read_rows(data / "nodes.csv")
    for node_id, families, generation, author, quant, _, _ in EXTRA_NODES:
        rows.append([node_id, families, str(generation), str(generation), created, "False", "False", str(quant), "True", "False",
                     "1", "0", families, str(generation), author, "5", "1"])
    kf.write_csv(data / "nodes.csv", header, rows)
    node_rows = rows
    for name, keep_quant in (("edges.csv", True), ("edges_quant_collapsed.csv", False)):
        header, edge_rows = read_rows(data / name)
        for node_id, _, _, _, quant, parent, rel in EXTRA_NODES:
            if keep_quant or not quant:
                edge_rows.append([parent, node_id, rel, rel])
        kf.write_csv(data / name, header, edge_rows)
    ids = [r[0] for r in node_rows]

    # ---- model records and their licences
    expected_licence, expected_source, no_record = {}, {}, []
    lines = []
    for i, node_id in enumerate(ids):
        want = HAND_LICENCE.get(node_id, "cycle")
        if want == "cycle":
            want = NO_RECORD if i % 17 == 16 else CYCLE[i % len(CYCLE)]
        if want is NO_RECORD:
            no_record.append(node_id)
            expected_source[node_id] = "no_record"
            expected_licence[node_id] = ("none", "none")
            continue
        tags = ["transformers", "safetensors", f"base_model:{ids[0]}"]
        if want is not None:
            tags.append(f"license:{want}")
            if node_id == TWO_LICENCES:
                tags.append("license:mit")
        tags.append("region:us")
        record = {"id": node_id, "created_at": "2025-03-01T12:00:00+00:00", "author": node_id.split("/")[0], "downloads": i, "likes": 0,
                  "pipeline_tag": None, "library_name": None, "tags": tags}
        lines.append(json.dumps(record, ensure_ascii=False))
        expected_source[node_id] = "no_tag" if want is None else "tag"
        expected_licence[node_id] = LICENCE_CLASS[want]
    (data / "models.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    # ---- MANIFEST in the real format, with models.jsonl
    manifest = ["built 2026-11-29T00:00:00 by data_pipeline/analyse.py", "edge types from model files: yes", ""]
    for name in ("models.jsonl",) + kf.FILES:
        content = (data / name).read_bytes()
        manifest.append(f"{hashlib.md5(content).hexdigest()}    {len(content.splitlines()):>9,} rows  data/{name}")
    (data / "MANIFEST.txt").write_bytes(("\n".join(manifest) + "\n").encode("utf-8"))

    # ---- frozen official list and size table
    external = Path(root) / "external"
    nodes = pd.read_csv(data / "nodes.csv", dtype=str, keep_default_na=False)
    nodes["generation"] = pd.to_numeric(nodes["generation"].mask(nodes["generation"] == "")).astype("Int64")
    listed = official.build_official(nodes)
    prov = official.provenance(listed, data, "2026-12-09")
    external.mkdir(parents=True, exist_ok=True)
    official.write_official(listed, prov, external / "official_list.csv")

    n = len(ids)
    params, active, moe = [], [], []
    expected_size = {}
    for i, node_id in enumerate(ids):
        p, a, m = HAND_SIZE.get(node_id, (SIZE_CYCLE[i % len(SIZE_CYCLE)], None, False))
        params.append(p)
        active.append(a)
        moe.append(m)
        expected_size[node_id] = (class_of(p), class_of(a if a is not None else p))
    size = pd.DataFrame({
        "id": ids, "params": pd.array(params, dtype="Int64"), "params_active": pd.array(active, dtype="Int64"),
        "is_moe": moe, "size_source": ["safetensors"] * n, "size_confidence": ["HIGH"] * n,
        "own_params_safetensors": pd.array(params, dtype="Int64"), "own_params_gguf": pd.array([None] * n, dtype="Int64"),
        "regex_params": pd.array([None] * n, dtype="Int64"), "is_untyped_adapter": [False] * n, "status": ["ok"] * n})
    assert tuple(size.columns) == sizes.SIZE_COLUMNS
    outside.write_frozen(size, external / "model_size.parquet", {"note": "fixture size table"})

    # ---- expected uploader types and lines (by hand)
    per_author = {}
    for r in node_rows:
        per_author[r[14]] = per_author.get(r[14], 0) + 1
    heavy = next(r[0] for r in node_rows if r[14] == kf.HEAVY)
    assert per_author[kf.HEAVY] >= 100 and per_author["swarm-bot"] == 80
    expected_uploader = {
        "meta-llama/Llama-3.1-8B": "official", "Qwen/Qwen2.5-7B-Instruct": "official", "mistralai/Mistral-7B-v0.1": "official",
        "google/gemma-2-9b-it": "official", "quant-fan/model-a": "quantiser", "quant-fan/model-b-GPTQ": "quantiser",
        "lone-user/lone-model": "single", "swarm-bot/qwen-adapter-000": "regular", heavy: "bulk", "lateuser/qwen-late": "regular",
        "merge-lab/llama-mistral-merge": "regular"}
    expected_line = {
        "meta-llama/Llama-3.1-8B": ("base", 0), "meta-llama/Llama-3.1-8B-Instruct": ("instruct", 0),
        "google/gemma-2-9b": ("base", 0), "google/gemma-2-9b-it": ("instruct", 0),
        "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4": ("instruct", 0),
        "merge-lab/llama-mistral-merge": ("mixed", 1), "merge-lab/qwen25-merge": ("mixed", 1), "merge-lab/qwen-merge": ("base", 1),
        "swarm-bot/qwen-adapter-000": ("base", 1), "olduser/llama-undated": ("base", 1),
        "nonfam-org/base-a": ("unknown", -1), "olduser/orphan-root": ("unknown", -1), "lone-user/lone-model": ("base", 1),
        "quant-fan/model-b-GPTQ": ("instruct", 1)}
    expected = {"licence": expected_licence, "licence_source": expected_source, "uploader": expected_uploader, "size": expected_size,
                "line": expected_line, "n_nodes": len(ids), "ids": ids, "no_record": no_record, "heavy": heavy}
    return data, external, expected


LICENCE_CLASS = {  # raw tag -> (class under literal, class under wide), written by hand
    None: ("none", "none"), "llama3.1": ("family", "family"), "llama3.2": ("family", "family"), "gemma": ("family", "family"),
    "other": ("family", "family"), "apache-2.0": ("permissive", "permissive"), "mit": ("permissive", "permissive"),
    "bsd-3-clause": ("permissive", "permissive"), "cc-by-4.0": ("permissive", "permissive"),
    "cc-by-nc-4.0": ("non_commercial", "non_commercial"), "cc-by-nc-sa-4.0": ("non_commercial", "non_commercial"),
    "cc-by-sa-4.0": ("rest", "permissive"), "cc-by-nd-4.0": ("rest", "rest"), "cc0-1.0": ("rest", "permissive"),
    "unlicense": ("rest", "permissive"), "openrail": ("rest", "rest"), "gpl-3.0": ("rest", "rest"),
}
