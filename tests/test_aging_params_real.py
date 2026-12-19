"""Checks of the committed real-data aging parameter files (marked `data`; AGE-01; D-01, D-02, D-03; T-07-01), plan 07-01.

rq2_growth/aging.py is tested on a fixture in tests/test_aging_stage.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the three files pass the typed reader with 2 fits x 12 bins and give a spec that load.simulate accepts, that the coverage
is stated (hit_share in (0, 1] and the same on every row of a fit, the supplement md5 and the window of the data), that the no_swarm
point refits to the committed numbers on the frozen data (the file is not hand-edited and the estimator did not drift), and that this
plan changed no byte of the Phase 5 kernel files. The rows are provisional at first (200 replicates); no check asserts either
way, because plan 07-09 rewrites the files with the same point values. No number of the curve is quoted or asserted here (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_params_real.py -m data -q -rs
"""
import functools
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

import load
from rq2lib import agefit, aging_params, events, exposure, params, stagekit

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
# md5 of the headline kernel files of Phase 5 as they were when this phase started (D-01): the files are frozen, so the test holds their bytes and
# does not need that commit in the history
PHASE5_KERNEL_MD5 = {"full": "2be8331f4e5734ef634d98562cc417b1", "no_swarm": "40fbf0421f2b28f7025333a4c708bdbf",
                     "quant_collapsed": "01799974442c47d3ef623ed04f39da28"}


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    """{version: typed frame} of the three files as committed at HEAD, read through the typed reader."""
    base = tmp_path_factory.mktemp("aging_committed")
    out = {}
    for version in load.VERSIONS:
        path = base / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"results/rq2/aging_params_{version}.csv"))
        out[version] = aging_params.read_aging_params(version, path=path)
    return out


# ---------------------------------------------------------------- the committed files
def test_layout_and_spec(committed):
    """Each committed file passes the reader with 2 x 12 rows, and the spec of both fits is accepted by a load.simulate run."""
    for version, frame in committed.items():
        assert len(frame) == len(aging_params.FITS) * agefit.N_BINS, version
        assert list(frame.columns) == list(aging_params.AGING_PARAM_COLUMNS)
        for fit in aging_params.FITS:
            rows = aging_params.fit_rows(frame, fit)
            assert list(rows["bin"]) == list(range(agefit.N_BINS))
            spec, point = aging_params.aging_spec(rows), aging_params.kernel_point(rows)
            assert spec[1] == (0.0,) + tuple(float(e) for e in agefit.AGE_EDGES_DAYS_FINE)
            net = load.simulate(load.synthetic_arrivals(400), None, a=point["a"], beta=point["beta"], aging=spec,
                                seed=("aging_params_real", version, fit))
            assert net.meta["aging"] == spec


def test_coverage_stated(committed):
    """hit_share is in (0, 1] and equal on every row of one fit; the supplement md5 and the window are those of the data."""
    for version, frame in committed.items():
        for fit in aging_params.FITS:
            rows = aging_params.fit_rows(frame, fit)
            assert (rows["hit_share"] > 0).all() and (rows["hit_share"] <= 1).all()
            assert rows["hit_share"].nunique() == 1 and rows["n_hits"].nunique() == 1
            assert int(rows["hits"].sum()) == int(rows["n_hits"].iloc[0])  # the bins add up to the hits of the fit
            assert rows["parents"].iloc[0] == "dated"
            assert rows["supplement_md5"].iloc[0] == stagekit.supplement_md5()
            assert rows["window_end"].iloc[0] == "2026-11-01T00:00:00Z"
            assert rows["estimator"].iloc[0] == agefit.ESTIMATOR
        assert aging_params.fit_rows(frame, "joint")["hit_share"].iloc[0] == aging_params.fit_rows(frame, "beta1")["hit_share"].iloc[0]


def test_headline_row_matches_refit(committed):
    """Refitting the no_swarm point on the frozen data gives the committed a, beta and every value to 1e-6 relative, for both fits."""
    start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
    net = load.load_net("no_swarm", families=params.FAMILIES)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ctx, ages = agefit.age_context(net, rep, bounds, months, "no_swarm", "pooled4")
    rd = agefit.age_row(ctx, ages, node_mask=stagekit.all_true_to_none(agefit.dated_mask(rep)))
    p = agefit.prepare(rd, ages["n_bins"])
    for fit, beta in (("joint", None), ("beta1", 1.0)):
        now = agefit.fit(p, beta=beta)
        rows = aging_params.fit_rows(committed["no_swarm"], fit)
        assert now["converged"] and now["fit_note"] == ""
        assert now["a"] == pytest.approx(float(rows["a"].iloc[0]), rel=1e-6)
        assert now["beta"] == pytest.approx(float(rows["beta"].iloc[0]), rel=1e-6)
        np.testing.assert_allclose(now["values"], rows["value"].to_numpy(float), rtol=1e-6, equal_nan=True)
        assert int(rd["n_hits"]) == int(rows["n_hits"].iloc[0]) and int(rd["k_trunc"]) == int(rows["k_trunc"].iloc[0])


def test_phase5_kernel_untouched():
    """The headline kernel files of Phase 5 (params_{version}.csv) at HEAD have the md5 they had when this phase started (D-01)."""
    for version in load.VERSIONS:
        name = f"results/rq2/params_{version}.csv"
        assert hashlib.md5(blob(name)).hexdigest() == PHASE5_KERNEL_MD5[version], name
