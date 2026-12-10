"""Fixture data for the Phase 6 fitness stage tests (plan 06-02): the generated four-family dataset, a frozen official list and
synthetic params files for the three versions.

build(root) -> (data_dir, results_dir, external_dir, expected):
- data_dir: tests/kernel_fixture.build(root), the four-family dataset (never the committed tests/fixtures/data_mini).
- external_dir: the folder rq2_growth/freeze_official.py --out writes (official_list.csv and its sidecar), run in a subprocess
  from a folder that is neither the repo root nor rq2_growth/, as tests/test_kernel_stage.py does.
- results_dir: a results root that holds rq2/params_{version}.csv for the three versions, written through params.params_frame and
  params.write_params. HFG_RESULTS points at this folder only while build writes them; the caller sets it for its own runs.
  The rows (built with tests/test_params.make_row): pooled, the four families and the four matched bases, series all and community,
  fits headline and all_k, window family. Headline rows carry a = 1.0 and beta = 1.0, all_k rows a = 1.2 and beta = 0.95, and the
  one primary row (pooled, all, headline, family) its own a per version (PRIMARY_A), so a stage that reads it can be told from one
  that falls back to a default of 1.0.
- expected: {"primary_a": {version: a}, "family_nodes": {family: nodes of nodes.csv in that family}, "kernel": the expected dict of
  kernel_fixture.build}. It is computed from the builder's own lists and the written files, never from load.py or rq2lib.

Plans 06-05 and 06-08 add writers to this module (group table, hold-out inputs); what build writes now never changes.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import kernel_fixture
import test_params

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
PRIMARY_A = {"full": 0.7, "no_swarm": 0.6, "quant_collapsed": 0.8}
HEADLINE = {"a": 1.0, "beta": 1.0}
ALL_K = {"a": 1.2, "beta": 0.95}


def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", cwd=cwd, env=env)


def params_rows(version):
    """The synthetic rows of params_{version}.csv: dicts for params.params_frame, one primary row."""
    rows = []
    for group in ("pooled",) + FAMILIES + tuple("base:" + label for label in BASE_LABELS):
        for series in ("all", "community"):
            for fit, values in (("headline", HEADLINE), ("all_k", ALL_K)):
                primary = (group, series, fit) == ("pooled", "all", "headline")
                a = PRIMARY_A[version] if primary else values["a"]
                rows.append(test_params.make_row(version=version, group=group, series=series, fit=fit, window="family", a=a,
                                                 beta=values["beta"], is_primary=primary))
    return rows


def family_node_counts(data_dir):
    """{family: number of nodes of nodes.csv whose ';'-joined families hold it}, counted here from the file."""
    counts = {family: 0 for family in FAMILIES}
    with open(Path(data_dir) / "nodes.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for family in row["families"].split(";"):
                if family in counts:
                    counts[family] += 1
    return counts


def build(root):
    """Write the dataset, the frozen official list and the three params files under root; see the module docstring."""
    from rq2lib import params

    root = Path(root)
    data, kernel_expected = kernel_fixture.build(root)
    elsewhere = root / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    external = root / "external"
    freeze = run(FREEZE, "--out", external, data=data, results=root / "res_freeze", cwd=elsewhere)
    if freeze.returncode != 0:
        raise RuntimeError(f"freeze_official.py failed: {freeze.stderr}")
    results = root / "results"
    before = os.environ.get("HFG_RESULTS")
    os.environ["HFG_RESULTS"] = str(results)
    try:
        for version in VERSIONS:
            params.write_params(params.params_frame(params_rows(version)), version)
    finally:
        if before is None:
            os.environ.pop("HFG_RESULTS", None)
        else:
            os.environ["HFG_RESULTS"] = before
    expected = {"primary_a": dict(PRIMARY_A), "family_nodes": family_node_counts(data), "kernel": kernel_expected}
    return data, results, external, expected


# ---------------------------------------------------------------- plan 06-05: outside tables and the stage inputs of the real chain
FETCHED_AT = "2026-11-05T12:00:00+00:00"  # the one fetch date of the fixture's outside table
NULL_ARGS = ("--versions", "no_swarm", "--seeds", 2, "--provisional")  # the small null the rule table is tied to


def _node_ids_and_children(data_dir):
    """(ids of nodes.csv in file order, {id: number of children in edges.csv}) counted here from the files."""
    data_dir = Path(data_dir)
    with open(data_dir / "nodes.csv", newline="", encoding="utf-8") as handle:
        ids = [row["id"] for row in csv.DictReader(handle)]
    children = {}
    with open(data_dir / "edges.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            children[row["parent"]] = children.get(row["parent"], 0) + 1
    return ids, children


def write_outside(external_dir, data_dir):
    """Write outside_measures.parquet and model_size.parquet (with their sidecars) for the ids of data_dir into external_dir.

    The tables carry exactly OUTSIDE_COLUMNS and SIZE_COLUMNS, written through outside.write_frozen. Downloads, likes and the 30-day
    count are planted to rise with a node's child count (plus noise), all fetched at FETCHED_AT; every 13th node has no likes, every
    17th no 30-day count, every 19th no all-time count, and every 9th node has no params, so the missing-value paths are real. The
    official columns are NA (the stage takes the official flag from the frozen list, not from this table). Returns the two paths.
    """
    import numpy as np
    import pandas as pd
    from rq2lib import outside
    from rq2lib.sizes import SIZE_COLUMNS

    ids, children = _node_ids_and_children(data_dir)
    n = len(ids)
    rng = np.random.default_rng(20261209)
    kids = np.array([children.get(i, 0) for i in ids], np.int64)
    index = np.arange(n)
    all_time = pd.array(1000 * kids + rng.integers(0, 500, n), dtype="Int64")
    all_time[index % 19 == 5] = pd.NA
    last_30d = pd.array(40 * kids + rng.integers(0, 30, n), dtype="Int64")
    last_30d[index % 17 == 3] = pd.NA
    likes = pd.array(kids + rng.integers(0, 3, n), dtype="Int64")
    likes[index % 13 == 7] = pd.NA
    measures = pd.DataFrame({
        "id": ids, "status": "ok", "resolved_id": ids, "downloads_30d": last_30d, "downloads_all_time": all_time, "likes": likes,
        "children_model_count": pd.array([pd.NA] * n, dtype="Int64"), "official": pd.array([pd.NA] * n, dtype="boolean"),
        "is_root": pd.array([pd.NA] * n, dtype="boolean"), "mirror_of": "", "official_families": "", "fetched_at": FETCHED_AT})
    params = pd.array((10 ** 8 * (1 + (kids % 7)) * (1 + rng.integers(0, 3, n))).astype(np.int64), dtype="Int64")
    params[index % 9 == 4] = pd.NA
    size = pd.DataFrame({
        "id": ids, "params": params, "params_active": pd.array([pd.NA] * n, dtype="Int64"), "is_moe": False,
        "size_source": "safetensors", "size_confidence": "HIGH", "own_params_safetensors": params,
        "own_params_gguf": pd.array([pd.NA] * n, dtype="Int64"), "regex_params": pd.array([pd.NA] * n, dtype="Int64"),
        "is_untyped_adapter": False, "status": "ok"})[list(SIZE_COLUMNS)]
    external_dir = Path(external_dir)
    paths = (external_dir / "outside_measures.parquet", external_dir / "model_size.parquet")
    outside.write_frozen(measures[list(outside.OUTSIDE_COLUMNS)], paths[0], {"note": "fixture outside measures"})
    outside.write_frozen(size, paths[1], {"note": "fixture size table"})
    return paths


def _calibration():
    """Synthetic calibration arrays that separate cleanly, so build_thresholds (fitness-rule-3, same thresholds as fitness-rule-2) gives separated True everywhere.

    The arguments of build_thresholds in order: the M1 null, M0, fitness-only, M2, the M1 calibration (kernel_beta_lo) and the two
    sigma 0.25 cells (their phi gives the phi floor).
    """
    def cell(phi, gain, kernel_beta, fe_beta, kernel_beta_lo=None):
        out = {"phi": phi, "gain": gain, "kernel_beta": kernel_beta, "fe_beta": fe_beta}
        if kernel_beta_lo is not None:
            out["kernel_beta_lo"] = kernel_beta_lo
        return out
    m0 = cell([1e-5, 2e-5, 3e-5], [-0.002, 0.0, 0.002], [0.0, 0.1, 0.2], [-1.0, -1.0, -1.0], [-0.9, -0.5, -0.2])
    m1 = cell([1e-5, 2e-5, 3e-5, 2.5e-5], [-0.002, 0.0, 0.002, 0.001], [0.9, 1.0, 1.1], [-0.8, -0.7, -0.9])
    fitness_only = cell([0.2, 0.3, 0.25], [0.3, 0.4, 0.35], [1.0, 1.1], [-1.0, -1.0, -1.0])
    m2 = cell([0.2, 0.3, 0.25], [0.3, 0.4, 0.35], [1.0, 1.1], [0.0, 0.1, 0.2])
    m1_calibration = cell([1e-5, 2e-5, 3e-5], [0.0, 0.0, 0.0], [0.9, 1.0, 1.1], [-0.8, -0.7, -0.9], [0.9, 0.95, 0.99])
    weak = {"fitness_only_lognormal_s0.25": cell([0.12, 0.15, 0.13], [0.1, 0.1, 0.1], [1.0], [-1.0]),
            "M2_s0.25": cell([0.14, 0.16, 0.15], [0.1, 0.1, 0.1], [1.0], [0.1])}
    return m1, m0, fitness_only, m2, m1_calibration, weak


def stage_inputs(root, data_dir, results_dir, external_dir):
    """Everything a real fitness stage needs before it may run (D-08), on the fixture: the small null, the rule table, the group stub.

    Runs fitness_null.py (NULL_ARGS: no_swarm, 2 seeds, --provisional) into results_dir, writes a passing fitness_rule.csv there for
    all three versions through fitness_rule.build_thresholds, rule_frame and write_rule (thresholds from synthetic calibration cells,
    null_md5 = the md5 of the null file just written, no provisional row), and a stub groups.parquet (an id column, written through
    outside.write_frozen) into external_dir. Returns {"rule": path, "null": path, "groups": path, "null_md5": md5}.
    """
    import pandas as pd
    from rq2lib import fitness_rule, outside, official

    root = Path(root)
    run_null = run(ROOT / "rq2_growth" / "fitness_null.py", *NULL_ARGS, data=data_dir, results=results_dir, cwd=root / "elsewhere")
    if run_null.returncode != 0:
        raise RuntimeError(f"fitness_null.py failed on the fixture: {run_null.stderr}")
    null_path = Path(results_dir) / "rq2" / "fitness_null.csv"
    null_md5 = official.file_md5(null_path)
    rows = []
    for version in VERSIONS:
        for row in fitness_rule.build_thresholds(*_calibration()):
            rows.append({"version": version, "rule_version": fitness_rule.RULE_VERSION, **row, "cutoff": fitness_rule.CUTOFF,
                         "score": fitness_rule.SCORE, "statistics": ";".join(fitness_rule.STATISTICS),
                         "min_hits": fitness_rule.MIN_HITS, "calibration_seeds": 3, "test_seeds": 3, "null_md5": null_md5,
                         "provisional": False})
    before = os.environ.get("HFG_RESULTS")
    os.environ["HFG_RESULTS"] = str(results_dir)
    try:
        rule_path = fitness_rule.write_rule(fitness_rule.rule_frame(rows))
    finally:
        if before is None:
            os.environ.pop("HFG_RESULTS", None)
        else:
            os.environ["HFG_RESULTS"] = before
    ids, _ = _node_ids_and_children(data_dir)
    groups_path = Path(external_dir) / "groups.parquet"
    outside.write_frozen(pd.DataFrame({"id": ids}), groups_path, {"note": "fixture stub of the frozen group table"})
    return {"rule": rule_path, "null": null_path, "groups": groups_path, "null_md5": null_md5}


# ---------------------------------------------------------------- plan 06-11: a group table for the FIT-05 stage
def write_groups(external_dir, data_dir, name="groups_fixture.parquet"):
    """Write a frozen group table (every groupsfreeze.GROUP_COLUMNS column) for the node ids of data_dir; return its path.

    Classes are assigned from the node index alone (deterministic, different strides per variable so the variables are not
    confounded): licence_class cycles through every class of LICENCE_CLASSES except the last ("rest", left empty on purpose), the
    other variables through every class of their tuple. Every 11th node is a mixture-of-experts row whose size_class_active is the
    next size class (so the two size columns differ there), unless its size class is unknown. The table goes through
    outside.write_frozen with a provenance dict in the layout of freeze_groups.py (parquet_name and parquet_md5 are added), so the
    preflight and outside.read_frozen accept it. The stub groups.parquet of stage_inputs is a different file and is not touched.
    """
    import numpy as np
    import pandas as pd
    from rq2lib import groupsfreeze, outside

    ids, _ = _node_ids_and_children(data_dir)
    n = len(ids)
    index = np.arange(n)

    def cycle(classes, stride):
        return np.array(classes, dtype=object)[(index // stride) % len(classes)]

    licence = cycle(groupsfreeze.LICENCE_CLASSES[:-1], 1)
    size = cycle(groupsfreeze.SIZE_CLASSES, 5)
    moe = (index % 11 == 0) & (size != "unknown")
    order = {cls: k for k, cls in enumerate(groupsfreeze.SIZE_CLASSES)}
    active = size.copy()
    active[moe] = [groupsfreeze.SIZE_CLASSES[(order[s] + 1) % (len(groupsfreeze.SIZE_CLASSES) - 1)] for s in size[moe]]
    frame = pd.DataFrame({
        "id": ids, "licence_raw": np.where(licence == "none", "", licence), "licence_source": np.where(licence == "none", "no_tag", "tag"),
        "licence_class": licence, "uploader": [i.split("/")[0] for i in ids], "uploader_type": cycle(groupsfreeze.UPLOADER_TYPES, 2),
        "n_uploads": 1, "quant_share": 0.0, "line": cycle(groupsfreeze.LINE_CLASSES, 3), "line_seed": False, "line_distance": 1,
        "size_class": size, "size_class_active": active, "is_moe": pd.array(moe, dtype="boolean")})
    frame = frame.astype({"id": "str", "licence_raw": "str", "licence_source": "str", "licence_class": "str", "uploader": "str",
                          "uploader_type": "str", "line": "str", "size_class": "str", "size_class_active": "str",
                          "is_moe": "boolean"})[list(groupsfreeze.GROUP_COLUMNS)]
    path = Path(external_dir) / name
    outside.write_frozen(frame, path, {"note": "fixture group table for the FIT-05 stage", "script": "tests/fitness_fixture.py",
                                       "licence_scheme": "literal", "line_scheme": "three", "n_nodes": n})
    return path
