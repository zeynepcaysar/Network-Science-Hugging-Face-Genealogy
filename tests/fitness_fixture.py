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
