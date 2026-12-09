"""Tests of the pre-registered fitness decision rule rq2lib/fitness_rule.py (D-07, D-08; FIT-02, FIT-03, DELIV-04), plan 06-06.

The module has no model of its own: it turns calibration values (the signals of simulated M0, M1, fitness-only and M2 nets) into four
thresholds with separation checks, classifies a cell from its signals, and stores the thresholds as a typed rule table. The tests
build small synthetic bands by hand, so no simulation and no real data are involved, and the only file written is the rule table in
a temporary HFG_RESULTS folder.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_rule.py
"""
import numpy as np
import pandas as pd
import pytest

SIGNALS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle")


# ---------------------------------------------------------------- helpers
def band(**columns):
    """{signal: array of calibration values} for one cell; a signal not named is one finite placeholder value."""
    return {name: np.asarray(columns.get(name, [0.0, 0.0, 0.0, 0.0]), dtype=float) for name in SIGNALS}


def bands(kernel_m0=(0.0, 0.02, 0.04, 0.05)):
    """Four synthetic calibration bands in the order of the research prototype (M0, M1, fitness-only, M2), well separated."""
    m0 = band(kernel_beta=kernel_m0, fe_beta=[-1.0, -1.0, -1.0, -1.0], phi=[1e-6, 2e-6, 3e-6, 4e-6], gain=[-1e-3, 0.0, 1e-4, 2e-4])
    m1 = band(kernel_beta=[0.95, 0.98, 1.0, 1.02], fe_beta=[-1.0, -0.8, -0.6, -0.4], phi=[1e-5, 2e-5, 3e-5, 2.5e-5],
              gain=[-1e-3, 0.0, 5e-4, 1e-3])
    fitness_only = band(kernel_beta=[0.5, 0.7, 0.9, 0.92], fe_beta=[-1.0, -1.0, -1.0, -1.0], phi=[0.12, 0.14, 0.18, 0.2],
                        gain=[0.008, 0.009, 0.01, 0.011])
    m2 = band(kernel_beta=[1.2, 1.25, 1.3, 1.35], fe_beta=[0.8, 0.85, 0.89, 0.9], phi=[0.3, 0.32, 0.34, 0.35],
              gain=[0.008, 0.012, 0.015, 0.017])
    return m1, m0, fitness_only, m2


def thresholds(**kwargs):
    from rq2lib import fitness_rule
    return {row["threshold"]: row["value"] for row in fitness_rule.build_thresholds(*bands(**kwargs))}


def signals(**over):
    row = {"kernel_beta": 0.0, "kernel_beta_lo": 0.0, "fe_beta": -1.0, "phi": 3e-6, "gain": 0.0, "gain_shuffle": 0.0}
    row.update(over)
    return row


CELL_SIGNALS = {
    "M0": signals(kernel_beta=0.01, kernel_beta_lo=-0.02, fe_beta=-1.0, phi=3e-6, gain=0.0, gain_shuffle=0.0),
    "M1": signals(kernel_beta=1.0, kernel_beta_lo=0.9, fe_beta=-0.5, phi=2e-5, gain=0.0005, gain_shuffle=-0.0002),
    "fitness_only": signals(kernel_beta=0.92, kernel_beta_lo=0.85, fe_beta=-1.0, phi=0.185, gain=0.009, gain_shuffle=-0.004),
    "M2": signals(kernel_beta=1.29, kernel_beta_lo=1.1, fe_beta=0.89, phi=0.345, gain=0.012, gain_shuffle=-0.003),
}


def rule_rows(version="full", **over):
    """One full rule-table row dict per threshold of a version, built from the synthetic bands."""
    from rq2lib import fitness_rule
    rows = []
    for built in fitness_rule.build_thresholds(*bands()):
        row = {"version": version, "rule_version": fitness_rule.RULE_VERSION, **built, "cutoff": fitness_rule.CUTOFF,
               "score": fitness_rule.SCORE, "statistics": ";".join(fitness_rule.STATISTICS), "min_hits": 10,
               "calibration_seeds": 20, "test_seeds": 10, "null_md5": "a" * 32, "provisional": False}
        row.update(over)
        rows.append(row)
    return rows


def good_frame(versions=("full", "no_swarm", "quant_collapsed"), **over):
    from rq2lib import fitness_rule
    return fitness_rule.rule_frame([row for version in versions for row in rule_rows(version, **over)])


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder: write_rule and read_rule resolve results/rq2 inside it."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    return tmp_path / "rq2"


# ---------------------------------------------------------------- thresholds
def test_null_edge():
    from rq2lib import fitness_rule
    assert fitness_rule.null_edge([1, 2, 3]) == pytest.approx(6.0)  # mean 2 + 4 x sd 1 beats the maximum 3
    assert fitness_rule.null_edge([5, 5, 5]) == 5.0  # sd 0: the maximum
    assert fitness_rule.null_edge([5.0, np.nan, 5.0, 5.0]) == 5.0  # non-finite values are left out
    assert np.isnan(fitness_rule.null_edge([1.0])) and np.isnan(fitness_rule.null_edge([1.0, np.nan]))


def test_build_separated():
    from rq2lib import fitness_rule
    rows = {row["threshold"]: row for row in fitness_rule.build_thresholds(*bands())}
    assert tuple(rows) == fitness_rule.THRESHOLDS == ("phi", "gain", "kernel_beta", "fe_beta")
    assert all(row["separated"] for row in rows.values())
    assert rows["kernel_beta"]["value"] == pytest.approx((0.05 + 0.95) / 2)
    assert rows["fe_beta"]["value"] == pytest.approx((-1.0 + 0.8) / 2)
    m1 = bands()[0]
    assert rows["phi"]["value"] == pytest.approx(fitness_rule.null_edge(m1["phi"]))
    assert rows["gain"]["value"] == pytest.approx(fitness_rule.null_edge(m1["gain"]))
    assert rows["phi"]["lower_classes"] == "M0;M1" and rows["phi"]["upper_classes"] == "fitness_only;M2"
    assert rows["kernel_beta"]["lower_classes"] == "M0" and rows["kernel_beta"]["upper_classes"] == "M1"
    assert rows["fe_beta"]["lower_classes"] == "fitness_only" and rows["fe_beta"]["upper_classes"] == "M2"
    assert rows["phi"]["lower_edge"] == pytest.approx(3e-5) and rows["phi"]["upper_edge"] == pytest.approx(0.12)
    assert rows["kernel_beta"]["n_lower"] == 4 and rows["phi"]["n_lower"] == 8 and rows["phi"]["n_upper"] == 8


def test_build_overlap_reported():
    """An overlap is reported as separated False and the value is not moved (D-08: a failed check is never retuned)."""
    from rq2lib import fitness_rule
    clean = {row["threshold"]: row for row in fitness_rule.build_thresholds(*bands())}
    overlap = {row["threshold"]: row for row in fitness_rule.build_thresholds(*bands(kernel_m0=(0.0, 0.5, 0.9, 0.97)))}
    assert overlap["kernel_beta"]["separated"] is False
    assert overlap["kernel_beta"]["value"] == pytest.approx((0.97 + 0.95) / 2)  # the stated formula, not retuned to separate
    for name in ("phi", "gain", "fe_beta"):
        assert overlap[name]["separated"] is True and overlap[name]["value"] == clean[name]["value"]


# ---------------------------------------------------------------- classifier
@pytest.mark.parametrize("cell", ["M0", "M1", "fitness_only", "M2"])
def test_classify_cells(cell):
    from rq2lib import fitness_rule
    result = fitness_rule.classify(CELL_SIGNALS[cell], thresholds())
    assert result["label"] == cell
    assert result["fitness"] == (cell in ("fitness_only", "M2")) and result["pa"] == (cell in ("M1", "M2"))
    assert isinstance(result["reason"], str) and result["reason"]


def test_classify_kernel_interval():
    """With no fitness the lower limit of the kernel beta interval decides, not the point estimate."""
    from rq2lib import fitness_rule
    point_high_interval_low = signals(kernel_beta=0.9, kernel_beta_lo=0.3)
    point_high_interval_high = signals(kernel_beta=0.9, kernel_beta_lo=0.7)
    assert fitness_rule.classify(point_high_interval_low, thresholds())["label"] == "M0"
    assert fitness_rule.classify(point_high_interval_high, thresholds())["label"] == "M1"


def test_classify_trap():
    """Fitness without PA shows a kernel beta near 1 (Polya-Lundberg); the FE statistic decides there, so it stays fitness_only."""
    from rq2lib import fitness_rule
    trap = signals(kernel_beta=0.92, kernel_beta_lo=0.85, fe_beta=-1.0, phi=0.185, gain=0.009, gain_shuffle=-0.004)
    assert 0.85 > thresholds()["kernel_beta"] and 0.92 > thresholds()["kernel_beta"]
    assert fitness_rule.classify(trap, thresholds())["label"] == "fitness_only"


def test_classify_shuffle_guard():
    """phi and gain above their thresholds are not fitness when the gain does not beat the within-cohort shuffle control."""
    from rq2lib import fitness_rule
    guarded = signals(phi=0.2, gain=0.009, gain_shuffle=0.02, kernel_beta_lo=0.1)
    result = fitness_rule.classify(guarded, thresholds())
    assert result["fitness"] is False and result["label"] == "M0"


def test_classify_one_signal_is_not_enough():
    from rq2lib import fitness_rule
    assert fitness_rule.classify(signals(phi=0.2, gain=0.0), thresholds())["fitness"] is False
    assert fitness_rule.classify(signals(phi=3e-6, gain=0.009, gain_shuffle=-0.004), thresholds())["fitness"] is False


def test_classify_undetermined():
    from rq2lib import fitness_rule
    cell = CELL_SIGNALS["fitness_only"]
    no_fe = fitness_rule.classify({**cell, "fe_beta": np.nan}, thresholds())
    assert no_fe["label"] == fitness_rule.UNDETERMINED == "undetermined" and "fe_beta" in no_fe["reason"]
    assert no_fe["fitness"] is True and no_fe["pa"] is None
    no_lo = fitness_rule.classify({**CELL_SIGNALS["M1"], "kernel_beta_lo": np.nan}, thresholds())
    assert no_lo["label"] == "undetermined" and "kernel_beta_lo" in no_lo["reason"]
    for name in ("phi", "gain", "gain_shuffle"):
        result = fitness_rule.classify({**cell, name: np.nan}, thresholds())
        assert result["label"] == "undetermined" and name in result["reason"] and result["fitness"] is None
    unused = fitness_rule.classify({**cell, "kernel_beta_lo": np.nan, "kernel_beta": np.nan}, thresholds())
    assert unused["label"] == "fitness_only"  # the kernel beta is not read when fitness is detected


def test_classify_needs_all_thresholds():
    from rq2lib import fitness_rule
    partial = thresholds()
    del partial["fe_beta"]
    with pytest.raises(ValueError, match="fe_beta"):
        fitness_rule.classify(CELL_SIGNALS["M2"], partial)


# ---------------------------------------------------------------- rule table
def test_rule_table_roundtrip(results):
    from rq2lib import fitness_rule
    frame = good_frame()
    path = fitness_rule.write_rule(frame)
    assert path == results / "fitness_rule.csv"
    first = path.read_bytes()
    back = fitness_rule.read_rule()
    assert list(back.columns) == list(fitness_rule.RULE_COLUMNS) and len(back) == 12
    pd.testing.assert_frame_equal(back, frame)
    assert back["separated"].dtype == bool and back["provisional"].dtype == bool
    assert str(back["n_lower"].dtype) == "Int64" and back["value"].dtype == np.float64
    fitness_rule.write_rule(back)
    assert path.read_bytes() == first
    assert fitness_rule.thresholds_for(back, "no_swarm") == pytest.approx(thresholds())
    assert list(fitness_rule.thresholds_for(back, "full")) == list(fitness_rule.THRESHOLDS)
    fitness_rule.check_rule(back)  # a good table passes


def test_check_rule_refusals():
    from rq2lib import fitness_rule
    with pytest.raises(ValueError, match="rule_version"):
        fitness_rule.check_rule(good_frame(rule_version="fitness-rule-0"))
    with pytest.raises(ValueError, match="quant_collapsed"):
        fitness_rule.check_rule(good_frame(versions=("full", "no_swarm")))
    unseparated = good_frame()
    unseparated.loc[unseparated.index[0], "separated"] = False
    with pytest.raises(ValueError, match="separat"):
        fitness_rule.check_rule(unseparated)
    with pytest.raises(ValueError, match="provisional"):
        fitness_rule.check_rule(good_frame(provisional=True))
    partial = good_frame()
    partial = partial[~((partial["version"] == "full") & (partial["threshold"] == "fe_beta"))]
    with pytest.raises(ValueError, match="fe_beta"):
        fitness_rule.check_rule(partial)


def test_read_rule_refusals(results):
    from rq2lib import fitness_rule
    path = fitness_rule.write_rule(good_frame())
    text = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([text[0] + ",extra"] + [line + ",x" for line in text[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        fitness_rule.read_rule()
    path.write_text("\n".join(line.rsplit(",", 1)[0] for line in text) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="provisional"):
        fitness_rule.read_rule()


def test_rule_text_names_thresholds():
    from rq2lib import fitness_rule
    text = fitness_rule.RULE_TEXT
    for part in ("phi", "gain", "kernel beta", "interval", "FE beta", "2026-05-01"):
        assert part in text
    assert fitness_rule.CUTOFF == "2026-05-01T00:00:00Z" and fitness_rule.RULE_VERSION == "fitness-rule-1"
    assert fitness_rule.SCORE == "heldout_loglik_gain_per_hit" and fitness_rule.STATISTICS == ("phi_nb2", "sd_log_eta_min10hits")
