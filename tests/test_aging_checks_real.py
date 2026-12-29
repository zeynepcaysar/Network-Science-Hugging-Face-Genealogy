"""Checks of the committed real-data results of the aging checks (marked `data`; AGE-01; D-03, D-04, D-13, T-07-19), plan 07-10.

rq2_growth/aging_checks.py is tested on a fixture in tests/test_aging_checks.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the fifth control (M2 at sigma 1) has its rows on all three versions and both fits, that the claim with four controls and
the claim with five are what the committed rule gives on the committed values (the four controls of plan 07-09 and the fifth's 2.5
percentile and lowest seed), that the numbers file lists the claimed span, the changed bins and the removed bins that follow from
them, and that the committed aging.md states the claim on five controls and no longer on four. No number of a curve is quoted or
asserted (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_checks_real.py -m data -q -rs
"""
import functools
import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import age_claim, aging_note, control_nets

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FITS = ("joint", "beta1")
EDGES_LO_DAYS = (0, 1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730)
REF_BIN = 5
N_BINS = 12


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


def committed_table(name):
    """A committed results/rq2 table as strings (no NA conversion), read from the HEAD blob."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}")), dtype=str, keep_default_na=False)


def floats(series):
    return pd.to_numeric(series.replace("", np.nan), errors="coerce").to_numpy(float)


def flags_of(series):
    return [{"True": True, "False": False, "": None}[c] for c in series]


def text_of(flags):
    return ["" if f is None else str(f) for f in flags]


def rows_of(frame, **where):
    keep = pd.Series(True, index=frame.index)
    for column, value in where.items():
        keep &= frame[column] == value
    part = frame[keep].copy()
    part["bin"] = part["bin"].astype(int)
    return part.sort_values("bin")


def number(version, fit, series, name):
    nums = committed_table("numbers_aging_checks.csv")
    rows = nums[(nums["version"] == version) & (nums["family"] == fit) & (nums["series"] == series) & (nums["name"] == name)]
    assert len(rows) == 1, (version, fit, series, name)
    return rows["value"].iloc[0]


def committed_inputs():
    """The committed curve, controls and aging_checks tables, and the four control matrices of a (version, fit)."""
    controls = committed_table("aging_controls.csv")
    controls["value"] = floats(controls["value"])
    controls["seed"], controls["bin"] = controls["seed"].astype(int), controls["bin"].astype(int)

    def matrices(version, fit):
        out = {}
        for name in control_nets.CONTROLS:
            part = controls[(controls["version"] == version) & (controls["fit"] == fit) & (controls["control"] == name)]
            out[name] = part.pivot(index="seed", columns="bin", values="value").sort_index().to_numpy(float)
        return out

    return committed_table("aging_curve.csv"), committed_table("aging_checks.csv"), matrices


# ---------------------------------------------------------------- tests
def test_three_versions_both_fits():
    """The fifth control has 12 final rows on every version and both fits: 20 seeds, 200 check replicates, not provisional, all labelled sigma1."""
    frame = committed_table("aging_checks.csv")
    sigma = frame[frame["check"] == "sigma1"]
    assert set(sigma["group"]) == {"pooled"} and set(sigma["provisional"]) == {"False"}
    for version in VERSIONS:
        for fit in FITS:
            rows = rows_of(sigma, version=version, fit=fit)
            assert list(rows["bin"]) == list(range(N_BINS)), (version, fit)
            assert np.isfinite(floats(rows["value"])[REF_BIN:]).all()
    nums = committed_table("numbers_aging_checks.csv")
    run = nums[(nums["version"] == "") & (nums["family"] == "")].set_index("name")["value"]
    assert run["n_seeds"] == "20" and run["n_reps"] == "200" and run["provisional"] == "False" and run["sigma1_sigma"] == "1"
    for version in VERSIONS:
        for fit in FITS:
            assert number(version, fit, "M2_sigma1", "n_seeds") == "20"
            assert int(number(version, fit, "M2_sigma1", "n_converged")) == 20  # a network that did not converge would be named in the note


def test_claim_recomputed():
    """The claim with four controls is that of aging_curve.csv; the claim with five adds the fifth's 2.5 percentile; the numbers file follows from both."""
    curve, frame, matrices = committed_inputs()
    for version in VERSIONS:
        for fit in FITS:
            mats = matrices(version, fit)
            head = rows_of(curve, version=version, row="headline", fit=fit)
            allp = rows_of(curve, version=version, row="all_parents", fit=fit)
            rows = rows_of(frame, version=version, fit=fit, check="sigma1")
            real, lo = floats(head["value"]), floats(rows["lo"])
            np.testing.assert_array_equal(floats(rows["headline_value"]), real)
            four = age_claim.below_all(real, mats, REF_BIN)
            assert text_of(four) == list(head["claim"]) == list(rows["claim_four"]), (version, fit)
            fifth = {"M2_sigma1": np.tile(lo, (2, 1))}  # the 2.5 percentile of a constant column is that constant
            five = age_claim.below_all(real, {**mats, **fifth}, REF_BIN)
            assert text_of(five) == list(rows["claim_five"]), (version, fit)
            assert all(not (b is True and a is not True) for a, b in zip(four, five))  # a fifth control can only remove a claim
            removed = [b for b in range(N_BINS) if four[b] is True and five[b] is not True]
            all_five = age_claim.below_all(floats(allp["value"]), {**mats, **fifth}, REF_BIN)
            changed = age_claim.changed_bins(five, all_five)
            assert number(version, fit, "headline", "bins_removed") == ";".join(str(b) for b in removed)
            assert number(version, fit, "headline", "claim_changed_bins") == ";".join(str(b) for b in changed)
            assert number(version, fit, "headline", "claimed_span") == age_claim.claimed_span(five, EDGES_LO_DAYS)
            assert number(version, fit, "headline", "claimed_bins") == age_claim.claimed_bins(five)
            lowest = np.vstack([m.min(axis=0) for m in mats.values()] + [floats(rows["seed_min"])]).min(axis=0)
            not_every = [b for b in range(N_BINS) if five[b] is True and not real[b] < lowest[b]]
            assert number(version, fit, "headline", "bins_not_below_every_seed") == ";".join(str(b) for b in not_every)


def test_three_checks():
    """Both launch checks have 12 rows on every version and fit beside the headline, with no claim; no_first_week has no value in bins 0 to 2; the own-uploader check
    also has five-bin rows of the four matched bases, flagged wide, and no other check has a base row; the note names the left-out model."""
    curve, frame, _ = committed_inputs()
    assert set(frame["provisional"]) == {"False"} and set(frame["check"]) == {"sigma1", "no_own_uploader", "no_first_week"}
    assert set(frame.loc[frame["check"] != "sigma1", "claim_four"]) == {""} and set(frame.loc[frame["check"] != "sigma1", "claim_five"]) == {""}
    for version in VERSIONS:
        for fit in FITS:
            head = floats(rows_of(curve, version=version, row="headline", fit=fit)["value"])
            for check in ("no_own_uploader", "no_first_week"):
                rows = rows_of(frame, version=version, fit=fit, check=check, group="pooled")
                assert list(rows["bin"]) == list(range(N_BINS)), (version, fit, check)
                np.testing.assert_array_equal(floats(rows["headline_value"]), head)
                value = floats(rows["value"])
                assert np.isfinite(value[3:]).all() and set(rows["wide"]) == {"False"}
                assert np.isfinite(value[:3]).all() == (check == "no_own_uploader"), (version, fit, check)
                assert np.isfinite(floats(rows["k_trunc"])).all() and np.isfinite(floats(rows["headline_k_trunc"])).all()
                assert 0.0 < floats(rows["n_hits"])[0]
            own = rows_of(frame, version=version, fit=fit, check="no_own_uploader", group="pooled")
            first = rows_of(frame, version=version, fit=fit, check="no_first_week", group="pooled")
            assert floats(own["n_hits"])[0] > floats(first["n_hits"])[0] > 0  # the first week holds more hits than the own uploads
    bases = frame[frame["group"].str.startswith("base:")]
    assert set(bases["check"]) == {"no_own_uploader"} and set(bases["wide"]) == {"True"}
    assert len(bases) == 3 * 4 * 2 * 5 and set(bases["bin"]) == {"0", "1", "2", "3", "4"}
    assert set(bases["group"]) == {"base:Llama-3.1-8B", "base:Mistral-7B", "base:Qwen2.5-7B", "base:Gemma-2-9B"}
    text = blob("results/rq2/aging_checks.md").decode("utf-8")
    assert "google/gemma-2-9b" in text and re.search(r"\bnan\b", text) is None


def test_aging_note_states_the_claim():
    """The committed aging.md holds the five-control sentence and not the four-control one, and quotes each version's span and removed bins from the numbers file."""
    text = blob("results/rq2/aging.md").decode("utf-8")
    assert aging_note.FIVE_CONTROLS in text and aging_note.FOUR_CONTROLS not in text
    first = text.split("\n\n")[2]  # the paragraph under "What was found"
    for version in VERSIONS:
        assert f"{version} {number(version, 'joint', 'headline', 'claimed_span')}" in first
        assert f"{version} {number(version, 'beta1', 'headline', 'claimed_span')}" in text
        for fit, word in (("joint", "joint fit"), ("beta1", "beta = 1 fit")):
            removed = number(version, fit, "headline", "bins_removed")
            names = "none" if removed == "" else None
            if names:
                assert f"{version} ({word}): none" in first
            else:
                labels = ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d", "90-180d", "180-270d", "270-365d", "365-730d", "730d+"]
                assert all(labels[int(b)] in first for b in removed.split(";"))
