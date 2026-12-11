"""Tests for the Phase 8 aging parameter file rq2_growth/rq2lib/aging_params.py (AGE-01; D-01, D-02; T-07-01), plan 07-01.

A valid two-fit file is built here from plain numbers (no stage run), written through write_aging_params and read back. The reader
must refuse every damaged copy (unknown or missing column, another version, a duplicate or missing bin, a reference value other
than 1, a beta1 row whose beta is not 1, edges that do not start at 0 or increase, an unknown fit, a per-fit column that changes
within a fit); aging_spec returns the plain tuple load.simulate accepts, with a bin without value filled from the next younger bin;
point_id stamps a, beta and the values and nothing else.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_params.py
"""
import pandas as pd
import pytest

import load
from rq2lib import aging_params

EDGES = (0.0, 1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.0, 730.0)
VALUES = (4.4, 2.9, 2.7, 1.7, 1.4, 1.0, 0.85, 0.63, 0.57, 0.43, 0.39, 0.27)
VERSION = "no_swarm"


def make_rows(version=VERSION):
    """One dict per (fit, bin) with every column, joint and beta1."""
    rows = []
    labels = aging_params.bin_labels(EDGES)
    for fit, beta, fixed in (("joint", 1.26, False), ("beta1", 1.0, True)):
        for b, (lo, value) in enumerate(zip(EDGES, VALUES)):
            rows.append({
                "version": version, "group": "pooled", "fit": fit, "bin": b, "age_bin": labels[b], "edge_lo_days": lo,
                "edge_hi_days": EDGES[b + 1] if b + 1 < len(EDGES) else float("nan"), "value": value, "value_lo": value * 0.9,
                "value_hi": value * 1.1, "hits": 100 + b, "n_parents": 50 + b, "a": 0.9 if not fixed else 0.55, "a_lo": 0.5, "a_hi": 1.3,
                "beta": beta, "beta_lo": float("nan") if fixed else 1.1, "beta_hi": float("nan") if fixed else 1.4,
                "beta_fixed": fixed, "ref_bin": 5, "k_trunc": 8, "n_hits": 1000, "hit_share": 0.8, "parents": "dated", "n_boot": 200,
                "n_boot_failed": 0, "converged": True, "window_start": "2023-09-01T00:00:00Z", "window_end": "2026-11-01T00:00:00Z",
                "supplement_md5": "0" * 32, "estimator": "agefit-1", "provisional": True})
    return rows


@pytest.fixture
def written(tmp_path, monkeypatch):
    """The path of a valid aging_params_no_swarm.csv written through the writer into a temporary results folder."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "res"))
    return aging_params.write_aging_params(aging_params.aging_params_frame(make_rows()), VERSION)


def raw_of(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def save_raw(raw, tmp_path):
    out = tmp_path / "damaged.csv"
    raw.to_csv(out, index=False, lineterminator="\n")
    return out


# ---------------------------------------------------------------- writer and reader
def test_roundtrip(written):
    """The written file reads back as typed rows in file order, with the accessors of the contract."""
    frame = aging_params.read_aging_params(VERSION)
    assert list(frame.columns) == list(aging_params.AGING_PARAM_COLUMNS)
    assert len(frame) == 24 and list(frame["fit"][:12].unique()) == ["joint"] and list(frame["bin"][:12]) == list(range(12))
    joint = aging_params.fit_rows(frame, "joint")
    assert aging_params.kernel_point(joint) == {"a": 0.9, "beta": 1.26}
    assert aging_params.kernel_point(aging_params.fit_rows(frame, "beta1")) == {"a": 0.55, "beta": 1.0}
    assert raw_of(written)["value_lo"].iloc[0] == "3.96"  # 8 significant digits, no trailing zeros
    spec = aging_params.aging_spec(joint)
    assert spec == ("piecewise", EDGES, VALUES)
    assert all(type(x) is float for x in spec[1] + spec[2])


def test_frame_refuses_bad_rows():
    """aging_params_frame refuses a missing or unknown key, a group or fit outside the vocabulary and a (group, fit, bin) twice."""
    rows = make_rows()
    with pytest.raises(ValueError, match="missing"):
        aging_params.aging_params_frame([{k: v for k, v in r.items() if k != "estimator"} for r in rows])
    with pytest.raises(ValueError, match="unknown"):
        aging_params.aging_params_frame([dict(r, extra=1) for r in rows])
    with pytest.raises(ValueError, match="group"):
        aging_params.aging_params_frame([dict(r, group="Llama") for r in rows])
    with pytest.raises(ValueError, match="fit"):
        aging_params.aging_params_frame([dict(r, fit="gamma") for r in rows])
    with pytest.raises(ValueError, match="twice"):
        aging_params.aging_params_frame(rows + rows[:1])


def test_writer_refuses_a_damaged_frame(tmp_path, monkeypatch):
    """The writer runs the reader's checks, so the stage never writes a file the reader would refuse."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "res"))
    rows = [dict(r, value=1.5) if (r["bin"] == 5 and r["fit"] == "joint") else r for r in make_rows()]
    with pytest.raises(ValueError, match="reference"):
        aging_params.write_aging_params(aging_params.aging_params_frame(rows), VERSION)
    assert not (tmp_path / "res").exists() or not list((tmp_path / "res").rglob("*.csv"))


def damage_unknown_column(raw):
    raw["extra"] = "1"
    return raw


def damage_missing_column(raw):
    return raw.drop(columns=["estimator"])


def damage_other_version(raw):
    raw["version"] = "full"
    return raw


def damage_duplicate_bin(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "7"), "bin"] = "6"
    return raw


def damage_missing_bin(raw):
    return raw[~((raw["fit"] == "beta1") & (raw["bin"] == "11"))]


def damage_reference_value(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "5"), "value"] = "1.5"
    return raw


def damage_beta1_beta(raw):
    raw.loc[raw["fit"] == "beta1", "beta"] = "1.1"
    return raw


def damage_beta1_not_fixed(raw):
    raw.loc[raw["fit"] == "beta1", "beta_fixed"] = "False"
    return raw


def damage_edges_start(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "0"), "edge_lo_days"] = "0.5"
    return raw


def damage_edges_order(raw):
    for fit in ("joint", "beta1"):
        raw.loc[(raw["fit"] == fit) & (raw["bin"] == "4"), "edge_lo_days"] = "2"
    return raw


def damage_unknown_fit(raw):
    raw.loc[raw["fit"] == "beta1", "fit"] = "gamma"
    return raw


def damage_fit_column_varies(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "3"), "a"] = "0.91"
    return raw


def damage_age_bin_text(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "2"), "age_bin"] = "3-8d"
    return raw


def damage_parents(raw):
    raw["parents"] = "all"
    return raw


def damage_negative_value(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "3"), "value"] = "-0.5"
    return raw


def damage_edge_hi(raw):
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "2"), "edge_hi_days"] = "9"
    return raw


def damage_ref_bin_range(raw):
    raw.loc[raw["fit"] == "joint", "ref_bin"] = "99"
    return raw


def damage_edges_differ_between_fits(raw):
    """The joint fit gets a last edge of 731 days (its edges, hi edge and label stay consistent); the beta1 fit keeps 730."""
    edges = [str(e) if e != EDGES[-1] else "731" for e in EDGES]
    labels = aging_params.bin_labels([float(e) for e in edges])
    for b in (10, 11):
        row = (raw["fit"] == "joint") & (raw["bin"] == str(b))
        raw.loc[row, "age_bin"] = labels[b]
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "10"), "edge_hi_days"] = "731"
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "11"), "edge_lo_days"] = "731"
    return raw


def damage_unknown_group(raw):
    raw["group"] = "Llama"
    return raw


def damage_missing_fit_rows(raw):
    return raw[raw["fit"] != "beta1"]


# (damage, a fragment of the message of the check it targets); the fragment is a regular expression
DAMAGES = [
    (damage_unknown_column, r"unknown \['extra'\]"),
    (damage_missing_column, r"missing \['estimator'\]"),
    (damage_other_version, r"holds version"),
    (damage_duplicate_bin, r"has a bin twice"),
    (damage_missing_bin, r"has bins .* expected 0\.\.11"),
    (damage_reference_value, r"reference bin 5 .* must have value 1"),
    (damage_beta1_beta, r"beta1 fit of 'pooled' must have beta exactly 1"),
    (damage_beta1_not_fixed, r"beta_fixed of 'pooled' 'beta1' must be True"),
    (damage_edges_start, r"must start at 0 and increase strictly"),
    (damage_edges_order, r"must start at 0 and increase strictly"),
    (damage_unknown_fit, r"outside FITS"),
    (damage_fit_column_varies, r"column 'a' changes within"),
    (damage_age_bin_text, r"age_bin of 'pooled' 'joint' does not follow from the edges"),
    (damage_parents, r"parents must be 'dated', not 'all'"),
    (damage_negative_value, r"a value of 'pooled' 'joint' is negative"),
    (damage_edge_hi, r"edge_hi_days of 'pooled' 'joint' must be the next lower edge"),
    (damage_ref_bin_range, r"ref_bin 99 is outside the bins"),
    (damage_edges_differ_between_fits, r"the two fits of group 'pooled' have different edges"),
    (damage_unknown_group, r"has group \['Llama'\] outside GROUPS"),
    (damage_missing_fit_rows, r"has no 'beta1' rows for group 'pooled'"),
]


@pytest.mark.parametrize("damage, message", DAMAGES, ids=[d.__name__ for d, _ in DAMAGES])
def test_reader_refuses(written, tmp_path, damage, message):
    """Every damaged copy of a valid file is refused by the check that targets that damage (the message says which); the undamaged file reads."""
    aging_params.read_aging_params(VERSION, path=written)
    path = save_raw(damage(raw_of(written)), tmp_path)
    with pytest.raises(ValueError, match=message):
        aging_params.read_aging_params(VERSION, path=path)


def test_reader_names_the_stage_when_the_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="aging.py"):
        aging_params.read_aging_params(VERSION, path=tmp_path / "nothing.csv")
    with pytest.raises(ValueError, match="version"):
        aging_params.read_aging_params("nope")


# ---------------------------------------------------------------- the spec
def test_aging_spec_fills_nan(written, tmp_path):
    """A bin without a value takes the next younger bin's value; load.simulate accepts the spec; a first bin without value is refused."""
    raw = raw_of(written)
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "8"), "value"] = ""
    frame = aging_params.read_aging_params(VERSION, path=save_raw(raw, tmp_path))
    spec = aging_params.aging_spec(aging_params.fit_rows(frame, "joint"))
    assert spec[2][8] == spec[2][7] == VALUES[7] and spec[2][9] == VALUES[9]
    assert spec[1] == EDGES
    net = load.simulate(load.synthetic_arrivals(300), None, a=0.9, beta=1.2, aging=spec, seed=("aging_params_test",))
    assert net.meta["aging"] == spec
    raw.loc[(raw["fit"] == "joint") & (raw["bin"] == "0"), "value"] = ""
    frame = aging_params.read_aging_params(VERSION, path=save_raw(raw, tmp_path))
    with pytest.raises(ValueError, match="first age bin"):
        aging_params.aging_spec(aging_params.fit_rows(frame, "joint"))


def test_aging_spec_takes_one_fit(written):
    frame = aging_params.read_aging_params(VERSION)
    with pytest.raises(ValueError, match="one"):
        aging_params.aging_spec(frame)
    with pytest.raises(ValueError, match="fit"):
        aging_params.fit_rows(frame, "gamma")


# ---------------------------------------------------------------- the point stamp
def test_point_id_stable(written, tmp_path):
    """Changing value_lo or n_boot keeps the id; changing one value, a or beta changes it; the two fits have different ids."""
    frame = aging_params.read_aging_params(VERSION)
    joint = aging_params.fit_rows(frame, "joint")
    base = aging_params.point_id(joint)
    assert len(base) == 32 and base != aging_params.point_id(aging_params.fit_rows(frame, "beta1"))

    def with_change(column, value, bin_=None):
        raw = raw_of(written)
        rows = (raw["fit"] == "joint") if bin_ is None else (raw["fit"] == "joint") & (raw["bin"] == str(bin_))
        raw.loc[rows, column] = value
        return aging_params.fit_rows(aging_params.read_aging_params(VERSION, path=save_raw(raw, tmp_path)), "joint")

    assert aging_params.point_id(with_change("value_lo", "0.1", 3)) == base
    assert aging_params.point_id(with_change("n_boot", "1000")) == base
    assert aging_params.point_id(with_change("provisional", "False")) == base
    assert aging_params.point_id(with_change("value", "1.4000001", 4)) != base
    assert aging_params.point_id(with_change("a", "0.91")) != base
    assert aging_params.point_id(with_change("beta", "1.27")) != base
