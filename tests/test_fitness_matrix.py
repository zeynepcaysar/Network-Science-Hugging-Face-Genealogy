"""Tests of the planted cells and the FE statistic in the simulated fitness chain, and of the rule on a small synthetic 2x2 matrix
(DELIV-04, FIT-03; D-07, D-08, D-09, U-5), plan 06-07.

rq2lib.fitness_sim carries the nine planted cells of the recovery matrix (CELL_SPECS: M0, M1, fitness-only lognormal sigma 1 and
gamma shape 2, M2 lognormal sigma 1, and the four power cells), gamma_eta, simulate_cell, PLANTS and the keys that
reading_signals adds when asked: the within-node FE statistic (fe=True), the two-way bootstrap interval of the pooled kernel row
(kernel_ci_reps > 0) and the Spearman correlation of the estimated eta with the planted eta. Nothing is read from the real data
and nothing is written.

- test_gamma_eta_deterministic, test_cell_specs_simulate: the planted fitness is one stream per label and has mean 1; every cell
  runs load.simulate on a small synthetic schedule and the fitness cells store their planted eta.
- test_reading_fe_keys, test_reading_kernel_interval: the new keys, and that the existing keys keep their values.
- test_reading_shuffle_p95_*: the 200-shuffle control of U-4 (fitness-rule-2) is opt-in (n_shuffles, default 0 gives NaN), is the 95th
  percentile of holdout.shuffle_gains from the stream ("fitness_shuffle_p95", version, net_key), and leaves every existing key, the
  single-draw gain_shuffle included, bit-identical (the committed fitness_null.csv stays valid).
- test_synthetic_matrix_labels (slow): the pre-registered rule of rq2lib.fitness_rule (fitness-rule-3) on a synthetic schedule. Calibration
  seeds 1 to 5 of M0 and M1 (with the kernel interval from 50 bootstrap replicates), fitness-only lognormal, M2 and the two sigma 0.25
  cells set the four thresholds through fitness_rule.build_thresholds, and the test seeds 101 to 103 of the five asserted cells, with the
  kernel interval and the 200 shuffles, are read by the rule. A seed is wrong when its label is neither the label of its plant nor an
  undetermined caused by the two fitness signals disagreeing (the matrix criterion of U-5); no seed may be wrong. Calibration and test
  seeds are disjoint. Every separation check is asserted: if one fails under the rule it is reported, and the rule is not changed to
  make the synthetic layout pass.
- test_synthetic_phi_threshold_formula (slow): T_phi is max(null edge of the M0 calibration and M1 null seeds pooled, phi floor), and its
  separation flag is the honest result of the check. Under fitness-rule-1 the M0 phi was noisy at the 1e-3 level (no hubs) and sat above
  the M1-only edge (measured on this schedule, 20,000 nodes: M0 maximum 1.4e-3, M1 edge 1.1e-4); the pooled edge of fitness-rule-2
  covers that.

The schedule is load.synthetic_arrivals re-timed to a growing arrival rate over 36 months (the observed schedules grow, so the hazard of a
node stays about constant) with a pool of 200 roots at the start and 6 parents per slot. Measured before this choice, on the literal
plan layout (a constant arrival rate, 50 roots, 1 parent per slot): the early pool is tiny and the hazard of a node falls by a factor of
ten inside the first months, which the month factors cannot absorb, so M0 showed a phi 3 to 10 times above M1 and a kernel beta that sat
on its bound; with one parent per slot a node holds about 2 hits and the held-out gain of fitness-only cells is 0 or negative. The
growth schedule and 6 hits per node (all 15 test seeds labelled as planted) are measured choices, never a tuned threshold or rule.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_matrix.py
"""
import numpy as np
import pytest

SYN_ARRIVALS, SYN_ROOTS, SYN_M = 20000, 200, 6
SYN_MONTHS = 36
SYN_GROWTH = 3.0                      # arrival rate at the end over the rate at the start is about exp(3)
SYN_END = "1973-01-01T00:00:00Z"      # 1970-01 plus SYN_MONTHS months
SYN_CUTOFF = "1972-01-01T00:00:00Z"   # a month bound 12 months before the end
SYN_CALIB_SEEDS = tuple(range(1, 6))
SYN_TEST_SEEDS = (101, 102, 103)
SYN_REPS = 50
SMALL_N = 4000
SMALL_END = "1971-07-01T00:00:00Z"
SMALL_CUTOFF = "1971-01-01T00:00:00Z"
NINE_CELLS = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2", "fitness_only_lognormal_s0.5",
              "fitness_only_lognormal_s0.25", "M2_s0.5", "M2_s0.25")
ASSERTED = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2")
EXPECTED_PLANTS = {"M0": "M0", "M1": "M1", "fitness_only_lognormal": "fitness_only", "fitness_only_gamma2": "fitness_only",
                   "M2": "M2", "fitness_only_lognormal_s0.5": "fitness_only", "fitness_only_lognormal_s0.25": "fitness_only",
                   "M2_s0.5": "M2", "M2_s0.25": "M2"}


# ---------------------------------------------------------------- helpers
def stretched(n, n_roots, months, m=1):
    """load.synthetic_arrivals(n, n_roots=n_roots) with every arrival second stretched so the slots span about `months` months."""
    import load
    base = load.synthetic_arrivals(n, n_roots=n_roots, m=m)
    factor = int(months * 2_592_000 / max(len(base.slot_sec), 1))
    return load.Schedule(base.root_sec, base.slot_sec * factor, base.slot_m, meta=base.meta)


def growing(n, n_roots, months, m, growth):
    """load.synthetic_arrivals(n, n_roots=n_roots, m=m) with the slot seconds re-timed so the arrival rate grows by exp(growth) over `months`."""
    import load
    base = load.synthetic_arrivals(n, n_roots=n_roots, m=m)
    share = np.arange(1, len(base.slot_sec) + 1) / len(base.slot_sec)
    slot_sec = np.maximum(1, (np.log1p(share * np.expm1(growth)) / growth * months * 2_592_000).astype(np.int64))
    return load.Schedule(base.root_sec, slot_sec, base.slot_m, meta=base.meta)


_SCHEDULES = {}


def schedule(key):
    if key not in _SCHEDULES:
        _SCHEDULES[key] = (growing(SYN_ARRIVALS, SYN_ROOTS, SYN_MONTHS, SYN_M, SYN_GROWTH) if key == "big"
                           else stretched(SMALL_N, 20, 12))
    return _SCHEDULES[key]


def signals(cell, seed, key, end, cutoff, reps=0, fe=True, dedupe=False, n_shuffles=0):
    """reading_signals of one planted cell on a synthetic schedule (a = 1)."""
    from rq2lib import fitness_sim
    sim = fitness_sim.simulate_cell(schedule(key), cell, 1.0, ("test_fitness_matrix", cell, seed))
    prep = fitness_sim.prepare(sim, "synthetic", f"matrix:{cell}:{seed}", end=end)
    return fitness_sim.reading_signals(prep, cutoff=cutoff, dedupe=dedupe, fe=fe, kernel_ci_reps=reps, n_shuffles=n_shuffles)


# ---------------------------------------------------------------- planted cells
def test_gamma_eta_deterministic():
    """gamma_eta repeats for the same labels, differs for others, has mean 1 within 3% over 20,000 nodes and is positive."""
    import load
    from rq2lib import fitness_sim
    sched = load.synthetic_arrivals(20000, n_roots=5)
    first = fitness_sim.gamma_eta(sched, 2.0, ("gamma_test", 1))
    again = fitness_sim.gamma_eta(sched, 2.0, ("gamma_test", 1))
    other = fitness_sim.gamma_eta(sched, 2.0, ("gamma_test", 2))
    assert first.shape == (20000,)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert (first > 0).all() and abs(first.mean() - 1.0) < 0.03


def test_cell_specs_simulate():
    """The nine cells are named as the plan says; each runs load.simulate on 500 nodes and the fitness cells store a planted eta."""
    import load
    from rq2lib import fitness_sim
    assert tuple(fitness_sim.CELL_SPECS) == NINE_CELLS
    assert fitness_sim.PLANTS == EXPECTED_PLANTS
    small = load.synthetic_arrivals(500, n_roots=10)
    for cell in NINE_CELLS:
        sim = fitness_sim.simulate_cell(small, cell, 1.0, ("cell_test", cell))
        assert sim.n_nodes == 500, cell
        if cell in ("M0", "M1"):
            continue
        eta = sim.nodes["eta"].to_numpy(float)
        assert np.isfinite(eta).all() and (eta > 0).all(), cell
        assert eta.std() > 0, cell
    # the gamma cell plants exactly the per-node array of gamma_eta, the lognormal cells the simulator's own draw
    gamma = fitness_sim.simulate_cell(small, "fitness_only_gamma2", 1.0, ("cell_test", "g"))
    np.testing.assert_array_equal(gamma.nodes["eta"].to_numpy(float), fitness_sim.gamma_eta(small, 2.0, ("cell_test", "g")))
    narrow = fitness_sim.simulate_cell(small, "fitness_only_lognormal_s0.25", 1.0, ("cell_test", "n"))
    wide = fitness_sim.simulate_cell(small, "fitness_only_lognormal", 1.0, ("cell_test", "n"))
    assert np.log(narrow.nodes["eta"].to_numpy(float)).std() < np.log(wide.nodes["eta"].to_numpy(float)).std()


def test_reading_fe_keys():
    """fe=True adds fe_beta, fe_at_bound and spearman_planted; every key that exists without it keeps its value."""
    from rq2lib import fitness_sim
    sim = fitness_sim.simulate_cell(schedule("small"), "M2", 1.0, ("fe_keys", 1))
    prep = fitness_sim.prepare(sim, "synthetic", "fe_keys:1", end=SMALL_END)
    plain = fitness_sim.reading_signals(prep, cutoff=SMALL_CUTOFF, dedupe=False)
    with_fe = fitness_sim.reading_signals(prep, cutoff=SMALL_CUTOFF, dedupe=False, fe=True)
    for key in ("fe_a", "fe_beta", "fe_converged", "fe_at_bound", "fe_n_nodes", "fe_fit_note", "spearman_planted",
                "kernel_beta_lo", "kernel_beta_hi", "kernel_n_boot"):
        assert key in plain and key in with_fe, key
    assert np.isnan(plain["fe_beta"]) and plain["fe_n_nodes"] == 0 and plain["fe_at_bound"] is False
    assert np.isfinite(with_fe["fe_beta"]) and with_fe["fe_n_nodes"] > 0, with_fe["fe_fit_note"]
    assert with_fe["fe_at_bound"] in (True, False)
    for key, value in plain.items():
        if key.startswith("fe_"):
            continue
        np.testing.assert_array_equal(np.asarray(value), np.asarray(with_fe[key]), err_msg=key)
    # the planted eta is stored on the net, so the estimated eta can be correlated with it (over the few selected nodes of a
    # 4,000-node net the value is noisy and range-restricted, so only that it is a correlation is asserted)
    assert np.isfinite(plain["spearman_planted"]) and -1.0 <= plain["spearman_planted"] <= 1.0
    m1 = fitness_sim.simulate_cell(schedule("small"), "M1", 1.0, ("fe_keys", 2))
    m1_signals = fitness_sim.reading_signals(fitness_sim.prepare(m1, "synthetic", "fe_keys:2", end=SMALL_END), cutoff=SMALL_CUTOFF,
                                             dedupe=False)
    assert np.isnan(m1_signals["spearman_planted"])  # no planted eta


def test_reading_kernel_interval():
    """kernel_ci_reps=20 gives limits around the point, kernel_n_boot 20 and the same values twice; 0 gives NaN limits and 0."""
    from rq2lib import fitness_sim
    sim = fitness_sim.simulate_cell(schedule("small"), "M1", 1.0, ("interval", 1))
    prep = fitness_sim.prepare(sim, "synthetic", "interval:1", end=SMALL_END)
    off = fitness_sim.reading_signals(prep, cutoff=SMALL_CUTOFF, dedupe=False)
    on = fitness_sim.reading_signals(prep, cutoff=SMALL_CUTOFF, dedupe=False, kernel_ci_reps=20)
    again = fitness_sim.reading_signals(prep, cutoff=SMALL_CUTOFF, dedupe=False, kernel_ci_reps=20)
    assert np.isnan(off["kernel_beta_lo"]) and np.isnan(off["kernel_beta_hi"]) and off["kernel_n_boot"] == 0
    assert on["kernel_n_boot"] == 20
    assert on["kernel_beta_lo"] <= on["kernel_beta"] <= on["kernel_beta_hi"]
    assert on["kernel_beta_lo"] < on["kernel_beta_hi"]
    for key in ("kernel_beta_lo", "kernel_beta_hi", "kernel_n_boot"):
        assert on[key] == again[key], key
    assert on["kernel_beta"] == off["kernel_beta"]


# ---------------------------------------------------------------- the 200-shuffle control (U-4)
PIN_CELL, PIN_SEED = "M2", 7
PIN_GAIN, PIN_SHUFFLE = 0.08071256459213501, 0.0033085358168091807  # measured with the code before the p95 control existed


def test_reading_shuffle_p95_is_opt_in():
    """The 200 shuffles are not run by default: the key is there and NaN without n_shuffles, and n_shuffles=0 is the same."""
    default = signals(PIN_CELL, PIN_SEED, "big", SYN_END, SYN_CUTOFF)
    zero = signals(PIN_CELL, PIN_SEED, "big", SYN_END, SYN_CUTOFF, n_shuffles=0)
    assert "gain_shuffle_p95" in default and np.isnan(default["gain_shuffle_p95"]) and np.isnan(zero["gain_shuffle_p95"])


def test_reading_single_draw_gain_shuffle_unchanged():
    """The existing keys keep their meaning and value: gain and the single-draw gain_shuffle equal the numbers measured before U-4 (gain to
    a relative 1e-6, gain_shuffle to 1e-5), whether or not the p95 control runs, and no other key moves when it runs."""
    plain = signals(PIN_CELL, PIN_SEED, "big", SYN_END, SYN_CUTOFF)
    with_p95 = signals(PIN_CELL, PIN_SEED, "big", SYN_END, SYN_CUTOFF, n_shuffles=20)
    for got in (plain, with_p95):
        # the last digits of log and exp differ between systems, and fit_phi searches log phi with xatol 1e-6, so phi and the
        # gains that shrink with it are no sharper than that; results are printed with 3 digits
        assert got["gain"] == pytest.approx(PIN_GAIN, rel=1e-6) and got["gain_shuffle"] == pytest.approx(PIN_SHUFFLE, rel=1e-5)
    for key, value in plain.items():
        if key == "gain_shuffle_p95":
            continue
        np.testing.assert_array_equal(np.asarray(value), np.asarray(with_p95[key]), err_msg=key)
    assert np.isfinite(with_p95["gain_shuffle_p95"])


def test_reading_shuffle_p95_is_the_95th_percentile_of_the_named_stream():
    """gain_shuffle_p95 is np.percentile(holdout.shuffle_gains(...), 95) of the stream ("fitness_shuffle_p95", version, net_key)."""
    from rq2lib import fitness_sim, holdout
    got = signals(PIN_CELL, PIN_SEED, "big", SYN_END, SYN_CUTOFF, n_shuffles=25)
    sim = fitness_sim.simulate_cell(schedule("big"), PIN_CELL, 1.0, ("test_fitness_matrix", PIN_CELL, PIN_SEED))
    prep = fitness_sim.prepare(sim, "synthetic", f"matrix:{PIN_CELL}:{PIN_SEED}", end=SYN_END)
    ctx = prep["ctx"]
    pre, post = holdout.cutoff_masks(ctx, SYN_CUTOFF)
    fit = holdout.pre_kernel(ctx, None, pre)
    pe = holdout.eta_pre(ctx, fit["a"], fit["beta"], pre, None, None, prep["cohort_family"])
    table = holdout.holdout_table(ctx, fit["a"], fit["beta"], post)
    gains = holdout.shuffle_gains(table, pe["eta"], pe["estimate"]["cohort"], ("fitness_shuffle_p95", "synthetic", f"matrix:{PIN_CELL}:{PIN_SEED}"), 25)
    assert got["gain_shuffle_p95"] == pytest.approx(float(np.percentile(gains, 95)), rel=1e-12)
    assert got["gain"] > got["gain_shuffle_p95"]  # planted fitness beats its shuffles


def test_reading_shuffle_p95_without_holdout_is_nan():
    """cutoff None skips the hold-out, so n_shuffles has nothing to score and the key stays NaN."""
    from rq2lib import fitness_sim
    sim = fitness_sim.simulate_cell(schedule("small"), "M1", 1.0, ("p95_none", 1))
    prep = fitness_sim.prepare(sim, "synthetic", "p95_none:1", end=SMALL_END)
    got = fitness_sim.reading_signals(prep, cutoff=None, dedupe=False, n_shuffles=10)
    assert np.isnan(got["gain_shuffle_p95"])


# ---------------------------------------------------------------- the small synthetic matrix
_CALIBRATION = {}
WEAK_CELLS = ("fitness_only_lognormal_s0.25", "M2_s0.25")


def calibration():
    """(rows of build_thresholds, {threshold: value}) from calibration seeds 1 to 5 of the six calibration cells, computed once.

    M0 and M1 carry the kernel interval (SYN_REPS replicates); M1 also serves as the null (point values), the two sigma 0.25 cells give the phi floor.
    """
    if "rows" not in _CALIBRATION:
        from rq2lib import fitness_rule
        calib = {}
        for cell in ("M0", "M1", "fitness_only_lognormal", "M2") + WEAK_CELLS:
            reps = SYN_REPS if cell in ("M0", "M1") else 0
            rows = [signals(cell, seed, "big", SYN_END, SYN_CUTOFF, reps=reps) for seed in SYN_CALIB_SEEDS]
            calib[cell] = {name: np.array([r[name] for r in rows], float) for name in fitness_rule.SIGNALS if name != "gain_shuffle_p95"}
        rows = fitness_rule.build_thresholds(calib["M1"], calib["M0"], calib["fitness_only_lognormal"], calib["M2"], calib["M1"],
                                             {cell: calib[cell] for cell in WEAK_CELLS})
        _CALIBRATION["rows"] = rows
        _CALIBRATION["calib"] = calib
        _CALIBRATION["values"] = {row["threshold"]: row["value"] for row in rows}
    return _CALIBRATION["rows"], _CALIBRATION["values"]


@pytest.mark.slow
def test_synthetic_matrix_labels():
    """Test seeds 101 to 103 of the five asserted cells: none is wrong (U-5: the label of the plant, or undetermined because the two fitness
    signals disagree); every check separates."""
    from rq2lib import fitness_rule
    assert not set(SYN_CALIB_SEEDS) & set(SYN_TEST_SEEDS)
    rows, thresholds = calibration()
    assert [row["threshold"] for row in rows] == list(fitness_rule.THRESHOLDS)
    unseparated = {row["threshold"]: (row["lower_edge"], row["value"], row["upper_edge"], row["upper_share"]) for row in rows if not row["separated"]}
    assert not unseparated, f"separation failed (reported, the rule is not changed): {unseparated}"
    wrong = []
    for cell in ASSERTED:
        for seed in SYN_TEST_SEEDS:
            got = signals(cell, seed, "big", SYN_END, SYN_CUTOFF, reps=SYN_REPS, n_shuffles=200)
            assert got["kernel_n_boot"] == SYN_REPS and np.isfinite(got["gain_shuffle_p95"])
            verdict = fitness_rule.classify(got, thresholds)
            if verdict["label"] != EXPECTED_PLANTS[cell] and verdict["cause"] != "signals_disagree":
                wrong.append((cell, seed, verdict["label"], verdict["cause"], verdict["reason"]))
    assert not wrong, f"wrong labels (reported, the rule is not changed): {wrong}"


@pytest.mark.slow
def test_synthetic_phi_threshold_formula():
    """T_phi is max(null edge of the M0 calibration and M1 null seeds pooled, phi floor) and its flag is the honest result of the check (D-08)."""
    from rq2lib import fitness_rule
    rows, _ = calibration()
    calib = _CALIBRATION["calib"]
    phi = next(row for row in rows if row["threshold"] == "phi")
    edge = fitness_rule.null_edge(np.concatenate([calib["M0"]["phi"], calib["M1"]["phi"]]))
    floor = min(float(np.min(calib[cell]["phi"])) for cell in WEAK_CELLS)
    assert phi["value"] == pytest.approx(max(edge, floor), rel=1e-12)
    assert phi["set_by"] == ("null_edge" if edge >= floor else "phi_floor:" + min(WEAK_CELLS, key=lambda c: calib[c]["phi"].min()))
    lower_ok = phi["lower_edge"] <= phi["value"]
    assert phi["separated"] == bool(lower_ok and phi["upper_share"] >= fitness_rule.PASS_SHARE)
