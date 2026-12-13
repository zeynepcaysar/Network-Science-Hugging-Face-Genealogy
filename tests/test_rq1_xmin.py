"""Tests of the xmin sweep (rq1_structure/xmin_sensitivity.py) on generated children counts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rq1_structure"))
from xmin_sensitivity import sweep  # noqa: E402


def discrete_power_law(alpha, n, rng):
    """n draws from a discrete power law with exponent alpha and xmin 1 (rounded continuous approximation)."""
    u = rng.random(n)
    return np.floor((1 - u) ** (-1 / (alpha - 1))).astype(np.int64).clip(1)


def test_pure_power_law_gives_flat_alpha():
    rng = np.random.default_rng(1)
    k = discrete_power_law(2.5, 200_000, rng)
    rows = sweep(k, xmins=(5, 10, 20, 50))
    alphas = [r["alpha"] for r in rows]
    assert len(rows) == 4
    assert max(alphas) - min(alphas) < 0.15
    assert all(abs(a - 2.5) < 0.15 for a in alphas)


def test_small_tails_are_skipped():
    k = np.array([1] * 100 + [10] * 20 + [100] * 5)
    rows = sweep(k, xmins=(1, 10, 100), min_tail=50)
    assert [r["xmin"] for r in rows] == [1]


def test_bent_distribution_gives_changing_alpha():
    rng = np.random.default_rng(2)
    k = np.maximum(1, np.round(rng.lognormal(0.5, 1.5, 200_000))).astype(np.int64)
    rows = sweep(k, xmins=(2, 20, 200))
    alphas = [r["alpha"] for r in rows]
    assert alphas[-1] - alphas[0] > 0.3   # a lognormal steepens as xmin grows


def test_simulated_rich_get_richer_stays_above_two():
    """Linear preferential attachment (rule M1, one parent per model) does not give a hub exponent below 2."""
    from load import simulate, synthetic_arrivals
    sim = simulate(synthetic_arrivals(50_000), rule="M1", seed=("test_rq1", "sim_alpha"))
    k = np.bincount(sim.parent, minlength=sim.n_nodes)
    rows = sweep(k[k > 0], xmins=(5, 10, 20))
    assert rows and all(r["alpha"] > 2 for r in rows)
