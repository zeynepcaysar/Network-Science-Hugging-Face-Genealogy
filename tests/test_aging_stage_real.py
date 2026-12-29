"""Checks of the committed real-data results of the aging stage (marked `data`; AGE-01; D-01, D-02, D-04, D-15; T-07-17, T-07-18), plan 07-09.

rq2_growth/aging.py is tested on a fixture in tests/test_aging_stage.py; this module reads what the final run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the three parameter files are final (1,000 replicates, not provisional), that their point values are those of the
provisional files of plan 07-01 (the point stamp of the commit that first added each file equals the final one, so every stage that
read the provisional files read the same curve), that the claim column of the headline and of the all_parents row is what the
committed rule gives on the committed control values and that the bins whose verdict differs are the ones listed, and that all three
versions carry the four controls with 20 seeds and the three smooth shapes. No number of the curve is quoted or asserted (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_stage_real.py -m data -q -rs
"""
import functools
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import age_claim, ageparam, aging_params, control_nets, heldout

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
FITS = ("joint", "beta1")
EDGES_LO_DAYS = (0, 1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730)
REF_BIN = 5
CLAIM_ROWS = ("headline", "all_parents")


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


def first_commit(path):
    """The commit that first added a path (the oldest one that adds it)."""
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    commits = out.stdout.split()
    assert commits, f"{path} has no commit that adds it"
    return commits[-1]


def committed_table(name):
    """A committed results/rq2 table as strings (no NA conversion), read from the HEAD blob."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def parameter_files(tmp_path_factory):
    """{version: typed frame} of the three parameter files as committed at HEAD, read through the typed reader."""
    base = tmp_path_factory.mktemp("aging_final")
    out = {}
    for version in load.VERSIONS:
        path = base / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"results/rq2/aging_params_{version}.csv"))
        out[version] = aging_params.read_aging_params(version, path=path)
    return out


@pytest.fixture(scope="module")
def tables():
    """The committed curve, controls and parametric tables and the numbers file."""
    return {name: committed_table(f"{name}.csv") for name in ("aging_curve", "aging_controls", "aging_parametric", "numbers_aging")}


def floats(column):
    return column.replace("", np.nan).astype(float).to_numpy()


# ---------------------------------------------------------------- the final parameter files
def test_final_not_provisional(parameter_files):
    """Every row of the three files is final: 1,000 replicates per fit, no provisional mark, every fit converged and every limit present."""
    for version, frame in parameter_files.items():
        assert not frame["provisional"].any(), version
        for fit in FITS:
            rows = aging_params.fit_rows(frame, fit)
            assert (rows["n_boot"] == 1000).all(), (version, fit)
            assert (rows["n_boot_failed"] <= 20).all(), (version, fit)  # a failed replicate has no estimate; more than 2% would thin the limits
            assert rows["converged"].all(), (version, fit)
            assert rows["value_lo"].notna().all() and rows["value_hi"].notna().all(), (version, fit)
            assert (rows["value_lo"] <= rows["value"] + 1e-9).all() and (rows["value"] <= rows["value_hi"] + 1e-9).all(), (version, fit)
            assert np.isfinite(rows["a_lo"].iloc[0]) and rows["a_lo"].iloc[0] <= rows["a"].iloc[0] <= rows["a_hi"].iloc[0], (version, fit)
    for version, frame in parameter_files.items():
        joint = aging_params.fit_rows(frame, "joint")
        assert joint["beta_lo"].iloc[0] <= joint["beta"].iloc[0] <= joint["beta_hi"].iloc[0], version


def test_point_values_kept(parameter_files, tmp_path):
    """The point stamp of every (version, fit) equals that of the file in the commit that first added it (the provisional rows of plan 07-01)."""
    for version, frame in parameter_files.items():
        path = f"results/rq2/aging_params_{version}.csv"
        first = tmp_path / f"first_{version}.csv"
        first.write_bytes(blob(path, first_commit(path)))
        earlier = aging_params.read_aging_params(version, path=first)
        assert earlier["provisional"].all(), f"{version}: the first committed file should be the provisional one"
        for fit in FITS:
            assert (aging_params.point_id(aging_params.fit_rows(frame, fit))
                    == aging_params.point_id(aging_params.fit_rows(earlier, fit))), (version, fit)


# ---------------------------------------------------------------- the claim
def test_claim_recomputed(tables):
    """below_all on the committed control values gives the committed claim of the headline and of the all_parents row; changed_bins gives the listed bins.

    Also the order of the commits (T-07-17): the claim rule was committed before the curve table it is applied to.
    """
    rule, curve_commit = first_commit("rq2_growth/rq2lib/age_claim.py"), first_commit("results/rq2/aging_curve.csv")
    assert rule != curve_commit
    assert subprocess.run(["git", "merge-base", "--is-ancestor", rule, curve_commit], cwd=ROOT).returncode == 0
    curve, controls, numbers = tables["aging_curve"], tables["aging_controls"], tables["numbers_aging"]
    controls = controls.assign(value=floats(controls["value"]), bin=controls["bin"].astype(int), seed=controls["seed"].astype(int))
    for version in load.VERSIONS:
        for fit in FITS:
            matrices = {}
            for control in control_nets.CONTROLS:
                part = controls[(controls["version"] == version) & (controls["fit"] == fit) & (controls["control"] == control)]
                matrices[control] = np.vstack([g.sort_values("bin")["value"].to_numpy() for _, g in part.groupby("seed")])
            flags = {}
            for row in CLAIM_ROWS:
                part = curve[(curve["version"] == version) & (curve["fit"] == fit) & (curve["row"] == row)]
                part = part.assign(bin=part["bin"].astype(int)).sort_values("bin")
                assert list(part["bin"]) == list(range(len(EDGES_LO_DAYS)))
                flags[row] = age_claim.below_all(floats(part["value"]), matrices, REF_BIN)
                assert list(part["claim"]) == ["" if f is None else str(f) for f in flags[row]], (version, fit, row)
                span = numbers[(numbers["version"] == version) & (numbers["family"] == fit) & (numbers["series"] == row)
                               & (numbers["name"] == "claimed_span")]["value"]
                assert list(span) == [age_claim.claimed_span(flags[row], EDGES_LO_DAYS)], (version, fit, row)
            for row in ("k_ge_1", "first_bin_reference"):
                part = curve[(curve["version"] == version) & (curve["fit"] == fit) & (curve["row"] == row)]
                assert len(part) == len(EDGES_LO_DAYS) and (part["claim"] == "").all(), (version, fit, row)
            changed = age_claim.changed_bins(flags["headline"], flags["all_parents"])
            listed = numbers[(numbers["version"] == version) & (numbers["family"] == fit) & (numbers["series"] == "headline")
                             & (numbers["name"] == "claim_changed_bins")]["value"]
            assert list(listed) == [";".join(str(b) for b in changed)], (version, fit)
            assert all(f is None for f in flags["headline"][:REF_BIN + 1])  # the reference bin and the younger bins are never claimed


# ---------------------------------------------------------------- coverage of the tables
def test_versions_and_controls(tables):
    """Three versions, four controls with the 20 seeds 701 to 720 and both fits, three smooth shapes with the tested estimator, no held-out name."""
    controls, parametric, numbers = tables["aging_controls"], tables["aging_parametric"], tables["numbers_aging"]
    assert set(controls["version"]) == set(load.VERSIONS)
    seeds = [str(s) for s in control_nets.CONTROL_SEEDS]
    for version in load.VERSIONS:
        for control in control_nets.CONTROLS:
            part = controls[(controls["version"] == version) & (controls["control"] == control)]
            assert sorted(set(part["seed"]), key=int) == seeds, (version, control)
            for (seed, fit), rows in part.groupby(["seed", "fit"]):
                assert sorted(rows["bin"].astype(int)) == list(range(len(EDGES_LO_DAYS))), (version, control, seed, fit)
            assert set(part["fit"]) == set(FITS)
    assert sorted(parametric["kind"].unique()) == sorted(ageparam.KINDS)
    for version in load.VERSIONS:
        part = parametric[parametric["version"] == version]
        assert sorted(part["kind"]) == sorted(ageparam.KINDS), version
        assert (part["estimator"] == ageparam.ESTIMATOR).all()
        assert (part["fit_note"] == "").all(), version
    for name in numbers["name"]:
        assert not any(part in name.lower() for part in heldout.FORBIDDEN_NAMES), name
    assert not (numbers[(numbers["name"] == "provisional") & (numbers["version"] == "")]["value"] != "False").any()
