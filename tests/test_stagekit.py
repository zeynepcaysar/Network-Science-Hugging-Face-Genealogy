"""Tests for the shared run and note helpers of the RQ2 stages, rq2_growth/rq2lib/stagekit.py (plan 06-01, round-3 IN-03, D-17).

The nine helpers (iso, supplement_md5, or_nan, peak_memory_mb, all_true_to_none, number_of, select, pick, or_dash) moved out of
rq2_growth/kernel_families.py so the Phase 6 stages import them from rq2lib. kernel_families re-exports them under the same names,
because kernel_fe, kernel_age, kernel_official and kernel_sensitivity call them as families.<name>; test_reexport_identity pins
that the two names are one object. The other tests pin the behaviour of each helper on small inputs. The byte identity of the
stage outputs is pinned by tests/test_kernel_stage.py.

Run from the repo root after activating the venv:  python -m pytest tests/test_stagekit.py
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

import kernel_families
import load
from rq2lib import stagekit

HELPERS = ("iso", "supplement_md5", "or_nan", "peak_memory_mb", "all_true_to_none", "number_of", "select", "pick", "or_dash")


@pytest.mark.parametrize("name", HELPERS)
def test_reexport_identity(name):
    """kernel_families.<name> is the stagekit function itself, so families.<name> keeps working in the other kernel stages."""
    assert getattr(kernel_families, name) is getattr(stagekit, name)


def test_iso():
    assert stagekit.iso(0) == "1970-01-01T00:00:00Z"
    assert stagekit.iso(1793491200) == "2026-11-01T00:00:00Z"


def test_or_nan():
    assert math.isnan(stagekit.or_nan(None))
    assert stagekit.or_nan(3) == 3


def test_all_true_to_none():
    assert stagekit.all_true_to_none(None) is None
    assert stagekit.all_true_to_none(np.ones(4, bool)) is None
    mixed = np.array([True, False, True])
    out = stagekit.all_true_to_none(mixed)
    assert out.dtype == bool and out.tolist() == mixed.tolist()
    as_int = np.array([1, 0, 1])
    out = stagekit.all_true_to_none(as_int)
    assert out is not as_int and out.dtype == bool and out.tolist() == [True, False, True]


@pytest.fixture
def frame():
    return pd.DataFrame({"version": ["full", "full", "no_swarm"], "group": ["a", "b", "a"], "value": [1, 2, 3]})


def test_select_pick(frame):
    both = stagekit.select(frame, version="full", group="a")
    assert both["value"].tolist() == [1]
    assert stagekit.select(frame, group="a")["value"].tolist() == [1, 3]
    assert stagekit.pick(frame, version="no_swarm", group="a")["value"] == 3
    with pytest.raises(KeyError):
        stagekit.pick(frame, version="quant_collapsed", group="a")
    with pytest.raises(KeyError):
        stagekit.pick(frame, group="a")


def test_number_of():
    numbers = pd.DataFrame({"version": ["full", "full", "full"], "family": ["pooled", "pooled", "pooled"], "series": ["", "", "all"],
                            "name": ["n_nodes", "n_nodes", "n_nodes"], "value": ["10", "11", "12"]})
    assert stagekit.number_of(numbers, "full", "pooled", "n_nodes", series="all") == "12"
    with pytest.raises(KeyError):  # missing row
        stagekit.number_of(numbers, "full", "pooled", "n_edges", series="all")
    with pytest.raises(KeyError):  # duplicate row
        stagekit.number_of(numbers, "full", "pooled", "n_nodes")


def test_or_dash():
    assert stagekit.or_dash(float("nan"), str) == "n/a"
    assert stagekit.or_dash(float("inf"), str) == "n/a"
    assert stagekit.or_dash(0.5, lambda v: f"<{v:.1f}>") == "<0.5>"


def test_peak_memory_mb():
    peak = stagekit.peak_memory_mb()
    assert peak is None or (isinstance(peak, float) and peak > 0)


def test_supplement_md5(tmp_path, monkeypatch):
    supplement = tmp_path / "date_supplement.csv"
    supplement.write_text("id,date\n", encoding="utf-8")
    sidecar = tmp_path / "date_supplement.provenance.json"
    monkeypatch.setattr(load, "SUPPLEMENT", supplement)
    sidecar.write_text(json.dumps({"csv_md5": "abc"}), encoding="utf-8")
    assert stagekit.supplement_md5() == "abc"
    sidecar.write_text(json.dumps({"rows": 3}), encoding="utf-8")
    with pytest.raises(ValueError, match="date_supplement.provenance.json"):
        stagekit.supplement_md5()
