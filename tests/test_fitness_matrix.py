"""Tests of the planted cells and the FE statistic in the simulated fitness chain, and of the rule on a small synthetic 2x2 matrix
(DELIV-04, FIT-03; D-07, D-08, D-09), plan 06-07.

rq2lib.fitness_sim carries the nine planted cells of the recovery matrix (CELL_SPECS: M0, M1, fitness-only lognormal sigma 1 and
gamma shape 2, M2 lognormal sigma 1, and the four power cells), gamma_eta, simulate_cell, PLANTS and the keys that
reading_signals adds when asked: the within-node FE statistic (fe=True), the two-way bootstrap interval of the pooled kernel row
(kernel_ci_reps > 0) and the Spearman correlation of the estimated eta with the planted eta. Nothing is read from the real data
and nothing is written.

- test_gamma_eta_deterministic, test_cell_specs_simulate: the planted fitness is one stream per label and has mean 1; every cell
  runs load.simulate on a small synthetic schedule and the fitness cells store their planted eta.
- test_reading_fe_keys, test_reading_kernel_interval: the new keys, and that the existing keys keep their values.
- test_synthetic_matrix (slow): the pre-registered rule of rq2lib.fitness_rule on a synthetic schedule. Calibration seeds 1 to 5 of
  M0, M1, fitness-only lognormal and M2 set the four thresholds through fitness_rule.build_thresholds (all separated), and the test
  seeds 101 to 103 of the five asserted cells, with the kernel interval from 50 bootstrap replicates, each get the label of their
  plant. Calibration and test seeds are disjoint. The schedule is load.synthetic_arrivals stretched to about 36 months (the
  month factors of the models then absorb the falling hazard, as tests/test_kernel_recovery.py explains), and the cutoff is the
  month bound 12 months before the end. The arrival count is a measured choice, never a tuned threshold; the rule and its
  thresholds are not moved to make a cell pass.

Run from the repo root after activating the venv:  python -m pytest tests/test_fitness_matrix.py
"""
import numpy as np
import pytest

SYN_ARRIVALS, SYN_ROOTS = 20000, 50
SYN_MONTHS = 36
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


_SCHEDULES = {}


def schedule(key):
    if key not in _SCHEDULES:
        _SCHEDULES[key] = stretched(SYN_ARRIVALS, SYN_ROOTS, SYN_MONTHS) if key == "big" else stretched(SMALL_N, 20, 12)
    return _SCHEDULES[key]


def signals(cell, seed, key, end, cutoff, reps=0, fe=True, dedupe=False):
    """reading_signals of one planted cell on a synthetic schedule (a = 1)."""
    from rq2lib import fitness_sim
    sim = fitness_sim.simulate_cell(schedule(key), cell, 1.0, ("test_fitness_matrix", cell, seed))
    prep = fitness_sim.prepare(sim, "synthetic", f"matrix:{cell}:{seed}", end=end)
    return fitness_sim.reading_signals(prep, cutoff=cutoff, dedupe=dedupe, fe=fe, kernel_ci_reps=reps)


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
    # the planted eta is stored on the net, so the estimated eta can be correlated with it (positive on a fitness cell)
    assert np.isfinite(plain["spearman_planted"]) and plain["spearman_planted"] > 0.2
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


# ---------------------------------------------------------------- the small synthetic matrix
@pytest.mark.slow
def test_synthetic_matrix():
    """Thresholds from calibration seeds 1 to 5 separate; test seeds 101 to 103 of the five asserted cells get the label of their plant."""
    from rq2lib import fitness_rule
    assert not set(SYN_CALIB_SEEDS) & set(SYN_TEST_SEEDS)
    calib = {}
    for cell in ("M0", "M1", "fitness_only_lognormal", "M2"):
        rows = [signals(cell, seed, "big", SYN_END, SYN_CUTOFF) for seed in SYN_CALIB_SEEDS]
        calib[cell] = {name: np.array([r[key] for r in rows], float) for name, key in
                       (("phi", "phi"), ("gain", "gain"), ("gain_shuffle", "gain_shuffle"), ("kernel_beta", "kernel_beta"),
                        ("kernel_beta_lo", "kernel_beta"), ("fe_beta", "fe_beta"))}
    rows = fitness_rule.build_thresholds(calib["M1"], calib["M0"], calib["fitness_only_lognormal"], calib["M2"])
    thresholds = {row["threshold"]: row["value"] for row in rows}
    assert [row["threshold"] for row in rows] == list(fitness_rule.THRESHOLDS)
    failed = [(row["threshold"], row["lower_edge"], row["value"], row["upper_edge"]) for row in rows if not row["separated"]]
    assert not failed, f"separation failed: {failed}"
    wrong = []
    for cell in ASSERTED:
        for seed in SYN_TEST_SEEDS:
            got = signals(cell, seed, "big", SYN_END, SYN_CUTOFF, reps=SYN_REPS)
            verdict = fitness_rule.classify(got, thresholds)
            if verdict["label"] != EXPECTED_PLANTS[cell]:
                wrong.append((cell, seed, verdict["label"], verdict["reason"]))
    assert not wrong, f"cells labelled other than planted: {wrong}"
