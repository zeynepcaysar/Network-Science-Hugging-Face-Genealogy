"""Tests of the pre-registered fitness decision rule rq2lib/fitness_rule.py (D-07, D-08, U-4, U-5; FIT-02, FIT-03, DELIV-04), plans 06-06 and 06-07.

The module has no model of its own: it turns calibration values (the signals of simulated M0, M1, fitness-only and M2 nets) into four
thresholds with separation checks, classifies a cell from its signals, and stores the thresholds as a typed rule table. The tests
build small synthetic bands by hand, so no simulation and no real data are involved, and the only file written is the rule table in
a temporary HFG_RESULTS folder.

The rule is fitness-rule-3 (U-5, on top of U-4): the kernel beta threshold reads the lower limits of the M0 and M1 calibration seeds,
T_phi is the larger of a null edge and a phi floor taken from the weakest planted fitness, the shuffle control is the 95th percentile
of 200 shuffles (the signal gain_shuffle_p95), a fitness class passes a separation check with PASS_SHARE (80%) of its seeds above, and
the two fitness signals (the phi test and the hold-out test) must agree: when exactly one is yes the label is undetermined, with the
cause "signals_disagree" (a signal that is not finite has the cause "not_finite").

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_rule.py
"""
import numpy as np
import pandas as pd
import pytest

SIGNALS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle_p95")


# ---------------------------------------------------------------- helpers
def band(**columns):
    """{signal: array of calibration values} for one cell; a signal not named is four finite placeholder values."""
    return {name: np.asarray(columns.get(name, [0.0, 0.0, 0.0, 0.0]), dtype=float) for name in SIGNALS}


def bands(lo_m0=(-0.9, -0.5, -0.2, -0.005), lo_m1=(0.99, 0.992, 0.995, 0.997), phi_fo=(0.12, 0.14, 0.18, 0.2),
          gain_fo=(0.008, 0.009, 0.01, 0.011), weak_phi=(0.03, 0.05, 0.08, 0.1), m0_gain=(-1e-3, 0.0, 1e-4, 2e-4)):
    """The calibration cells of build_thresholds in its argument order: (m1 null, m0, fitness_only, m2, m1_calibration, weak), well separated.

    m1 is the committed null (no kernel interval); m0 and m1_calibration carry the kernel_beta_lo of the calibration seeds;
    weak is {cell name: {signal: values}} of the two sigma 0.25 cells (only their phi is read).
    """
    m1 = band(kernel_beta=[0.95, 0.98, 1.0, 1.02], fe_beta=[-1.0, -0.8, -0.6, -0.4], phi=[1e-5, 2e-5, 3e-5, 2.5e-5],
              gain=[-1e-3, 0.0, 5e-4, 1e-3])
    m0 = band(kernel_beta=[0.0, 0.02, 0.04, 0.05], kernel_beta_lo=lo_m0, fe_beta=[-1.0, -1.0, -1.0, -1.0], phi=[1e-6, 2e-6, 3e-6, 4e-6],
              gain=m0_gain)
    fitness_only = band(kernel_beta=[0.5, 0.7, 0.9, 0.92], fe_beta=[-1.0, -1.0, -1.0, -1.0], phi=phi_fo, gain=gain_fo)
    m2 = band(kernel_beta=[1.2, 1.25, 1.3, 1.35], fe_beta=[0.8, 0.85, 0.89, 0.9], phi=[0.3, 0.32, 0.34, 0.35],
              gain=[0.008, 0.012, 0.015, 0.017])
    m1_calibration = band(kernel_beta=[0.95, 0.98, 1.0, 1.02], kernel_beta_lo=lo_m1)
    weak = {"fitness_only_lognormal_s0.25": band(phi=weak_phi), "M2_s0.25": band(phi=[v + 0.01 for v in weak_phi])}
    return m1, m0, fitness_only, m2, m1_calibration, weak


def built(**kwargs):
    from rq2lib import fitness_rule
    return {row["threshold"]: row for row in fitness_rule.build_thresholds(*bands(**kwargs))}


def thresholds(**kwargs):
    return {name: row["value"] for name, row in built(**kwargs).items()}


def signals(**over):
    row = {"kernel_beta": 0.0, "kernel_beta_lo": -0.4, "fe_beta": -1.0, "phi": 3e-6, "gain": 0.0, "gain_shuffle_p95": 0.0}
    row.update(over)
    return row


CELL_SIGNALS = {
    "M0": signals(kernel_beta=0.01, kernel_beta_lo=-0.4, fe_beta=-1.0, phi=3e-6, gain=0.0, gain_shuffle_p95=0.0),
    "M1": signals(kernel_beta=1.0, kernel_beta_lo=0.99, fe_beta=-0.5, phi=2e-5, gain=0.0005, gain_shuffle_p95=0.0012),
    "fitness_only": signals(kernel_beta=0.92, kernel_beta_lo=0.85, fe_beta=-1.0, phi=0.185, gain=0.009, gain_shuffle_p95=0.004),
    "M2": signals(kernel_beta=1.29, kernel_beta_lo=1.1, fe_beta=0.89, phi=0.345, gain=0.012, gain_shuffle_p95=0.005),
}


def rule_rows(version="full", **over):
    """One full rule-table row dict per threshold of a version, built from the synthetic bands."""
    from rq2lib import fitness_rule
    rows = []
    for row in fitness_rule.build_thresholds(*bands()):
        out = {"version": version, "rule_version": fitness_rule.RULE_VERSION, **row, "cutoff": fitness_rule.CUTOFF,
               "score": fitness_rule.SCORE, "statistics": ";".join(fitness_rule.STATISTICS), "min_hits": 10,
               "calibration_seeds": 20, "test_seeds": 10, "null_md5": "a" * 32, "provisional": False}
        out.update(over)
        rows.append(out)
    return rows


def good_frame(versions=("full", "no_swarm", "quant_collapsed"), **over):
    from rq2lib import fitness_rule
    return fitness_rule.rule_frame([row for version in versions for row in rule_rows(version, **over)])


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder: write_rule and read_rule resolve results/rq2 inside it."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    return tmp_path / "rq2"


# ---------------------------------------------------------------- constants
def test_rule_constants():
    from rq2lib import fitness_rule
    assert fitness_rule.RULE_VERSION == "fitness-rule-3"
    assert fitness_rule.PASS_SHARE == 0.8
    assert fitness_rule.SIGNALS == SIGNALS
    assert fitness_rule.CUTOFF == "2026-05-01T00:00:00Z"
    assert fitness_rule.SCORE == "heldout_loglik_gain_per_hit" and fitness_rule.STATISTICS == ("phi_nb2", "sd_log_eta_min10hits")
    assert fitness_rule.CAUSES == ("", "signals_disagree", "not_finite")


def test_share_ok():
    """share_ok is the one place of the 80% pass mark: 8 of 10 passes, 7 of 10 does not, a share needs at least one seed."""
    from rq2lib import fitness_rule
    assert fitness_rule.share_ok(8, 10) and fitness_rule.share_ok(10, 10) and fitness_rule.share_ok(4, 5)
    assert not fitness_rule.share_ok(7, 10) and not fitness_rule.share_ok(3, 5) and not fitness_rule.share_ok(0, 0)
    assert fitness_rule.share_ok(12, 15) and not fitness_rule.share_ok(11, 15)


# ---------------------------------------------------------------- thresholds
def test_null_edge():
    from rq2lib import fitness_rule
    assert fitness_rule.null_edge([1, 2, 3]) == pytest.approx(6.0)  # mean 2 + 4 x sd 1 beats the maximum 3
    assert fitness_rule.null_edge([5, 5, 5]) == 5.0  # sd 0: the maximum
    assert fitness_rule.null_edge([5.0, np.nan, 5.0, 5.0]) == 5.0  # non-finite values are left out
    assert np.isnan(fitness_rule.null_edge([1.0])) and np.isnan(fitness_rule.null_edge([1.0, np.nan]))


def test_build_separated():
    from rq2lib import fitness_rule
    rows = built()
    assert tuple(rows) == fitness_rule.THRESHOLDS == ("phi", "gain", "kernel_beta", "fe_beta")
    assert all(row["separated"] for row in rows.values())
    m1, m0, fitness_only, m2, m1_calibration, weak = bands()
    # kernel beta: the midpoint of the largest M0 and the smallest M1 calibration LOWER LIMIT, not of the point estimates
    assert rows["kernel_beta"]["value"] == pytest.approx((-0.005 + 0.99) / 2)
    assert rows["kernel_beta"]["lower_classes"] == "M0" and rows["kernel_beta"]["upper_classes"] == "M1"
    assert rows["kernel_beta"]["lower_edge"] == pytest.approx(-0.005) and rows["kernel_beta"]["upper_edge"] == pytest.approx(0.99)
    assert rows["fe_beta"]["value"] == pytest.approx((-1.0 + 0.8) / 2)
    assert rows["fe_beta"]["lower_classes"] == "fitness_only" and rows["fe_beta"]["upper_classes"] == "M2"
    # gain: the null edge of the M1 null seeds alone, unchanged
    assert rows["gain"]["value"] == pytest.approx(fitness_rule.null_edge(m1["gain"]))
    assert rows["gain"]["set_by"] == "null_edge"
    assert rows["phi"]["lower_classes"] == "M0;M1" and rows["phi"]["upper_classes"] == "fitness_only;M2"
    assert rows["phi"]["lower_edge"] == pytest.approx(3e-5) and rows["phi"]["upper_edge"] == pytest.approx(0.12)
    assert rows["kernel_beta"]["n_lower"] == 4 and rows["phi"]["n_lower"] == 8 and rows["phi"]["n_upper"] == 8
    assert all(row["upper_share"] == 1.0 for row in rows.values())


def test_phi_is_null_edge_of_m0_and_m1_pooled():
    """Without a binding floor T_phi is the null edge of the M0 calibration seeds and the M1 null seeds taken together."""
    from rq2lib import fitness_rule
    m1, m0, *_ = bands(weak_phi=(1e-6, 2e-6, 3e-6, 4e-6))  # a floor far below the null edge
    expected = fitness_rule.null_edge(np.concatenate([m0["phi"], m1["phi"]]))
    row = built(weak_phi=(1e-6, 2e-6, 3e-6, 4e-6))["phi"]
    assert row["value"] == pytest.approx(expected) and row["set_by"] == "null_edge"
    # the M0 values enter the pool: a noisy M0 phi lifts the edge above the M1-only edge
    noisy = bands(weak_phi=(1e-6, 2e-6, 3e-6, 4e-6))
    noisy[1]["phi"] = np.array([1e-4, 5e-4, 1e-3, 2e-3])
    only_m1 = fitness_rule.null_edge(noisy[0]["phi"])
    row = {r["threshold"]: r for r in fitness_rule.build_thresholds(*noisy)}["phi"]
    assert row["value"] > only_m1 and row["value"] == pytest.approx(fitness_rule.null_edge(np.concatenate([noisy[1]["phi"], noisy[0]["phi"]])))


def test_phi_floor_binds_and_names_its_cell():
    """The phi floor is the smallest phi of the sigma 0.25 calibration seeds of fitness-only and M2; when it exceeds the null edge it is T_phi."""
    row = built(weak_phi=(0.03, 0.05, 0.08, 0.1))["phi"]
    assert row["value"] == pytest.approx(0.03) and row["set_by"] == "phi_floor:fitness_only_lognormal_s0.25"
    # the M2 cell holds the smallest value: the note names it
    m1, m0, fitness_only, m2, m1_calibration, weak = bands()
    weak["M2_s0.25"] = band(phi=[0.02, 0.05, 0.08, 0.1])
    from rq2lib import fitness_rule
    row = {r["threshold"]: r for r in fitness_rule.build_thresholds(m1, m0, fitness_only, m2, m1_calibration, weak)}["phi"]
    assert row["value"] == pytest.approx(0.02) and row["set_by"] == "phi_floor:M2_s0.25"


def test_phi_floor_uses_finite_values_only():
    from rq2lib import fitness_rule
    m1, m0, fitness_only, m2, m1_calibration, weak = bands()
    weak["M2_s0.25"] = band(phi=[np.nan, 0.06, 0.08, 0.1])
    row = {r["threshold"]: r for r in fitness_rule.build_thresholds(m1, m0, fitness_only, m2, m1_calibration, weak)}["phi"]
    assert row["value"] == pytest.approx(0.03)


def test_build_kernel_threshold_strict():
    """The kernel threshold separates strictly: a largest M0 lower limit equal to the smallest M1 lower limit does not separate."""
    tied = built(lo_m0=(-0.9, -0.5, -0.2, 0.99))["kernel_beta"]
    assert tied["separated"] is False and tied["value"] == pytest.approx(0.99)
    crossed = built(lo_m0=(-0.9, -0.5, -0.2, 1.1))["kernel_beta"]
    assert crossed["separated"] is False and crossed["value"] == pytest.approx((1.1 + 0.99) / 2)  # the stated formula, not retuned


def test_no_fitness_values_at_or_below_threshold():
    """Every no-fitness value (M0 calibration, M1 null) must lie at or below T_phi and T_gain; equal is allowed, above is not."""
    from rq2lib import fitness_rule
    base = built()
    value = base["gain"]["value"]
    at_edge = built(m0_gain=(-1e-3, 0.0, 1e-4, value))["gain"]
    assert at_edge["separated"] is True and at_edge["value"] == base["gain"]["value"]
    above = built(m0_gain=(-1e-3, 0.0, 1e-4, value + 1e-6))["gain"]
    assert above["separated"] is False and above["value"] == base["gain"]["value"]  # reported, not moved
    assert fitness_rule.PASS_SHARE == 0.8


def test_fitness_class_needs_pass_share_above():
    """At least 80% of the seeds of each sigma 1 fitness cell must be above T_phi and T_gain (the share is reported), not all of them."""
    ten = [0.2] * 10
    t_phi = built()["phi"]["value"]
    nine = built(phi_fo=[0.2] * 9 + [t_phi / 2])["phi"]
    assert nine["separated"] is True and nine["upper_share"] == pytest.approx(0.9)
    eight = built(phi_fo=[0.2] * 8 + [t_phi / 2] * 2)["phi"]
    assert eight["separated"] is True and eight["upper_share"] == pytest.approx(0.8)
    seven = built(phi_fo=[0.2] * 7 + [t_phi / 2] * 3)["phi"]
    assert seven["separated"] is False and seven["upper_share"] == pytest.approx(0.7)
    assert built(phi_fo=ten)["phi"]["upper_share"] == 1.0
    # gain: the weaker of the two fitness cells counts
    t_gain = built()["gain"]["value"]
    gain = built(gain_fo=[0.01] * 7 + [t_gain] * 3)["gain"]  # equal to the threshold is not above it
    assert gain["separated"] is False and gain["upper_share"] == pytest.approx(0.7)


def test_non_finite_fitness_seeds_do_not_count_as_above():
    t_phi = built()["phi"]["value"]
    row = built(phi_fo=[0.2] * 7 + [np.nan] * 3)["phi"]
    assert row["separated"] is False and row["upper_share"] == pytest.approx(0.7) and t_phi > 0


def test_fe_beta_stays_a_strict_midpoint():
    from rq2lib import fitness_rule
    m1, m0, fitness_only, m2, m1_calibration, weak = bands()
    fitness_only["fe_beta"] = np.array([-1.0, -0.9, 0.85, 0.9])  # one fitness-only value above the smallest M2 value
    row = {r["threshold"]: r for r in fitness_rule.build_thresholds(m1, m0, fitness_only, m2, m1_calibration, weak)}["fe_beta"]
    assert row["separated"] is False and row["value"] == pytest.approx((0.9 + 0.8) / 2)


def test_build_overlap_reported():
    """An overlap is reported as separated False and the value is not moved (D-08: a failed check is never retuned)."""
    clean = built()
    overlap = built(lo_m0=(-0.9, 0.5, 0.9, 1.1))
    assert overlap["kernel_beta"]["separated"] is False
    assert overlap["kernel_beta"]["value"] == pytest.approx((1.1 + 0.99) / 2)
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
    t = thresholds()
    assert 0.2 < t["kernel_beta"] < 0.6
    point_high_interval_low = signals(kernel_beta=0.9, kernel_beta_lo=0.1)
    point_high_interval_high = signals(kernel_beta=0.9, kernel_beta_lo=0.7)
    assert fitness_rule.classify(point_high_interval_low, t)["label"] == "M0"
    assert fitness_rule.classify(point_high_interval_high, t)["label"] == "M1"


def test_classify_trap():
    """Fitness without PA shows a kernel beta near 1 (Polya-Lundberg); the FE statistic decides there, so it stays fitness_only."""
    from rq2lib import fitness_rule
    trap = signals(kernel_beta=0.92, kernel_beta_lo=0.85, fe_beta=-1.0, phi=0.185, gain=0.009, gain_shuffle_p95=0.004)
    assert 0.85 > thresholds()["kernel_beta"] and 0.92 > thresholds()["kernel_beta"]
    assert fitness_rule.classify(trap, thresholds())["label"] == "fitness_only"


def test_classify_shuffle_guard():
    """phi above T_phi and the gain above T_gain, but not above the 95th percentile of the shuffles: the hold-out test says no while the
    phi test says yes, so the two fitness signals disagree and the label is undetermined (fitness-rule-3), not M0."""
    from rq2lib import fitness_rule
    guarded = signals(phi=0.2, gain=0.009, gain_shuffle_p95=0.02, kernel_beta_lo=0.1)
    result = fitness_rule.classify(guarded, thresholds())
    assert result["label"] == "undetermined" and result["cause"] == "signals_disagree"
    assert result["fitness"] is None and result["pa"] is None
    tied = signals(phi=0.2, gain=0.009, gain_shuffle_p95=0.009)  # equal is not above
    result = fitness_rule.classify(tied, thresholds())
    assert result["label"] == "undetermined" and result["cause"] == "signals_disagree"


def test_classify_reads_the_p95_signal_only():
    """The single-draw gain_shuffle of a row is not read by the rule: only gain_shuffle_p95 is."""
    from rq2lib import fitness_rule
    cell = {**CELL_SIGNALS["fitness_only"], "gain_shuffle": 99.0}
    assert fitness_rule.classify(cell, thresholds())["label"] == "fitness_only"
    no_p95 = {k: v for k, v in CELL_SIGNALS["fitness_only"].items() if k != "gain_shuffle_p95"}
    assert fitness_rule.classify({**no_p95, "gain_shuffle": 0.0}, thresholds())["label"] == "undetermined"


def test_classify_phi_yes_holdout_no_is_undetermined():
    """phi above T_phi with a gain below T_gain: one fitness signal yes, one no. The label is undetermined whatever the PA signals say."""
    from rq2lib import fitness_rule
    for extra in (dict(kernel_beta_lo=0.9, fe_beta=-1.0), dict(kernel_beta_lo=-0.4, fe_beta=0.9)):
        result = fitness_rule.classify(signals(phi=0.2, gain=0.0, gain_shuffle_p95=-0.001, **extra), thresholds())
        assert result["label"] == "undetermined" and result["cause"] == "signals_disagree", extra
        assert result["fitness"] is None and result["pa"] is None, extra


def test_classify_holdout_yes_phi_no_is_undetermined():
    """The other direction: the hold-out test says yes (gain above T_gain and above its shuffles) and phi is at the null level."""
    from rq2lib import fitness_rule
    result = fitness_rule.classify(signals(phi=3e-6, gain=0.009, gain_shuffle_p95=-0.004), thresholds())
    assert result["label"] == "undetermined" and result["cause"] == "signals_disagree"
    assert result["fitness"] is None and result["pa"] is None


def test_classify_disagreement_reason_names_both_tests_and_both_pa_signals():
    """The reason of a disagreement carries the numbers of both fitness tests and, as information only, both PA signals."""
    from rq2lib import fitness_rule
    t = thresholds()
    result = fitness_rule.classify(signals(phi=0.2, gain=0.0123, gain_shuffle_p95=0.02, kernel_beta_lo=0.77, fe_beta=-0.31), t)
    reason = result["reason"]
    fmt = lambda v: format(float(v), ".4g")
    for part in ("phi test yes", "hold-out test no", fmt(0.2), fmt(t["phi"]), fmt(0.0123), fmt(t["gain"]), fmt(0.02), "T_phi", "T_gain",
                 "shuffle p95", "kernel_beta_lo", fmt(0.77), fmt(t["kernel_beta"]), "fe_beta", fmt(-0.31), fmt(t["fe_beta"]), "not read"):
        assert part in reason, (part, reason)
    other = fitness_rule.classify(signals(phi=3e-6, gain=0.009, gain_shuffle_p95=-0.004), t)["reason"]
    assert "phi test no" in other and "hold-out test yes" in other


def test_classify_disagreement_with_non_finite_pa_signal_is_still_a_disagreement():
    """A PA signal that is not finite is printed as n/a in the reason of a disagreement; the cause stays signals_disagree."""
    from rq2lib import fitness_rule
    result = fitness_rule.classify(signals(phi=0.2, gain=0.0, kernel_beta_lo=np.nan, fe_beta=np.nan), thresholds())
    assert result["label"] == "undetermined" and result["cause"] == "signals_disagree" and "n/a" in result["reason"]


def test_classify_agreement_has_no_cause():
    """Both tests yes or both no is a reading: the cause is empty."""
    from rq2lib import fitness_rule
    for cell in ("M0", "M1", "fitness_only", "M2"):
        assert fitness_rule.classify(CELL_SIGNALS[cell], thresholds())["cause"] == ""


def test_classify_undetermined():
    from rq2lib import fitness_rule
    cell = CELL_SIGNALS["fitness_only"]
    no_fe = fitness_rule.classify({**cell, "fe_beta": np.nan}, thresholds())
    assert no_fe["label"] == fitness_rule.UNDETERMINED == "undetermined" and "fe_beta" in no_fe["reason"]
    assert no_fe["fitness"] is True and no_fe["pa"] is None and no_fe["cause"] == "not_finite"
    no_lo = fitness_rule.classify({**CELL_SIGNALS["M1"], "kernel_beta_lo": np.nan}, thresholds())
    assert no_lo["label"] == "undetermined" and "kernel_beta_lo" in no_lo["reason"] and no_lo["cause"] == "not_finite"
    for name in ("phi", "gain", "gain_shuffle_p95"):
        result = fitness_rule.classify({**cell, name: np.nan}, thresholds())
        assert result["label"] == "undetermined" and name in result["reason"] and result["fitness"] is None
        assert result["cause"] == "not_finite"  # a signal that is not finite is not a disagreement, and it counts as wrong in the matrix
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
    assert "upper_share" in back.columns and "set_by" in back.columns
    pd.testing.assert_frame_equal(back, frame)
    assert back["separated"].dtype == bool and back["provisional"].dtype == bool
    assert str(back["n_lower"].dtype) == "Int64" and back["value"].dtype == np.float64 and back["upper_share"].dtype == np.float64
    fitness_rule.write_rule(back)
    assert path.read_bytes() == first
    assert fitness_rule.thresholds_for(back, "no_swarm") == pytest.approx(thresholds())
    assert list(fitness_rule.thresholds_for(back, "full")) == list(fitness_rule.THRESHOLDS)
    fitness_rule.check_rule(back)  # a good table passes
    assert set(back.loc[back["threshold"] == "phi", "set_by"]) == {"phi_floor:fitness_only_lognormal_s0.25"}


def test_check_rule_refusals():
    from rq2lib import fitness_rule
    with pytest.raises(ValueError, match="rule_version"):
        fitness_rule.check_rule(good_frame(rule_version="fitness-rule-0"))
    with pytest.raises(ValueError, match="fitness-rule-1"):  # the amended-away rule is refused by name
        fitness_rule.check_rule(good_frame(rule_version="fitness-rule-1"))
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


def test_rule_text_names_the_amended_rule():
    """RULE_TEXT is shown verbatim at the next checkpoint: it must name every part of fitness-rule-3."""
    from rq2lib import fitness_rule
    text = fitness_rule.RULE_TEXT
    for part in ("phi", "gain", "kernel beta", "lower limit", "FE beta", "2026-05-01", "95th percentile", "200 shuffles", "phi floor",
                 "sigma 0.25", "80%", "weakest", "M1 null", "never retuned"):
        assert part in text, part
    for part in ("phi test", "hold-out test", "undetermined", "in either direction", "neither fitness nor preferential attachment is read",
                 "signals disagree", "not finite", "wrong", "power"):
        assert part in text, part
    assert "fitness-rule-1" not in text and "fitness-rule-2" not in text
    assert "8 of 10" not in text and "M2 needs at least 80%" not in text  # the U-4 mark of M2 is gone
