"""Fixture data for the Phase 7 hub stage and control-network tests (plan 07-02): the generated four-family dataset with the two
parameter files the control networks read.

build(root) -> (data_dir, results_dir, expected):
- data_dir: tests/kernel_fixture.build(root), the four-family dataset (never the committed tests/fixtures/data_mini).
- results_dir: a results root that holds rq2/params_{version}.csv (tests/fitness_fixture: one primary row per version with its own a,
  PRIMARY_A) and rq2/fitness_params_{version}.csv (one pooled row per version with its own phi, PHI) for the three versions, written
  through the writers of rq2lib.params and rq2lib.fitness_params. HFG_RESULTS points at this folder only while build writes them.
- expected: {"primary_a": {version: a}, "sigma": {version: sqrt(log(1 + phi))}, "phi": {version: phi}}, computed here and not by
  the library under test.
"""
import math
import os
from pathlib import Path

import fitness_fixture
import kernel_fixture
import test_fitness_params

PHI = {"full": 0.04, "no_swarm": 0.05, "quant_collapsed": 0.06}  # the overdispersion of each version's pooled fitness row
BASE_LABELS = fitness_fixture.BASE_LABELS
BASE_IDS = {label: base for label, base, _ in kernel_fixture.SEEDS}  # the id of each matched base model


def build(root):
    """Write the dataset and the params and fitness_params files of the three versions under root; see the module docstring."""
    from rq2lib import fitness_params, params

    root = Path(root)
    data, kernel_expected = kernel_fixture.build(root)
    results = root / "results"
    before = os.environ.get("HFG_RESULTS")
    os.environ["HFG_RESULTS"] = str(results)
    try:
        for version in fitness_fixture.VERSIONS:
            params.write_params(params.params_frame(fitness_fixture.params_rows(version)), version)
            rows = [test_fitness_params.make_row(group, version, phi=PHI[version]) for group in fitness_params.GROUPS]
            fitness_params.write_fitness_params(fitness_params.fitness_params_frame(rows), version)
    finally:
        if before is None:
            os.environ.pop("HFG_RESULTS", None)
        else:
            os.environ["HFG_RESULTS"] = before
    expected = {"primary_a": dict(fitness_fixture.PRIMARY_A), "phi": dict(PHI),
                "sigma": {version: math.sqrt(math.log(1.0 + phi)) for version, phi in PHI.items()}, "kernel": kernel_expected}
    return data, results, expected
