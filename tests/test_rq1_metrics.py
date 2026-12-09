"""Tests of the RQ1 measures (rq1_structure/rq1_metrics.py) on hand-built and generated networks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from load import Net, price_tree, random_recursive_tree, simulate, synthetic_arrivals

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rq1_structure"))
from rq1_metrics import (depth_from_roots, depth_profile, family_mask, family_shape, gini, in_degree,  # noqa: E402
                         out_degree)


@pytest.fixture
def small_net():
    """r1 and r2 are roots; c has two parents (a at depth 1, r2 at depth 0), so its depth is 1, not 2.

        r1 -> a -> b
        r1 -> a -> c <- r2
        r1 -> d
    """
    ids = ["a", "b", "c", "d", "r1", "r2"]
    idx = {x: i for i, x in enumerate(ids)}
    edges = [("r1", "a"), ("a", "b"), ("a", "c"), ("r2", "c"), ("r1", "d")]
    nodes = pd.DataFrame({"id": ids, "families": ["Llama", "Llama", "Llama;Qwen", "Llama", "Llama", "Qwen"]})
    return Net(ids, np.arange(len(ids)), [idx[p] for p, _ in edges], [idx[c] for _, c in edges], nodes=nodes)


def test_degrees_and_depth(small_net):
    order = list(small_net.ids)
    assert dict(zip(order, out_degree(small_net))) == {"a": 2, "b": 0, "c": 0, "d": 0, "r1": 2, "r2": 1}
    assert dict(zip(order, in_degree(small_net))) == {"a": 1, "b": 1, "c": 2, "d": 1, "r1": 0, "r2": 0}
    assert dict(zip(order, depth_from_roots(small_net))) == {"a": 1, "b": 2, "c": 1, "d": 1, "r1": 0, "r2": 0}


def test_family_mask(small_net):
    assert list(small_net.ids[family_mask(small_net, "Qwen")]) == ["c", "r2"]
    assert family_mask(small_net, "Llama").sum() == 5
    assert family_mask(small_net, "Gemma").sum() == 0


def test_family_shape(small_net):
    net = small_net
    s = family_shape(net, "Llama", depth_from_roots(net), out_degree(net), in_degree(net))
    # Llama: a, b, c, d, r1 -> leaves b, c, d at depths 2, 1, 1
    assert s["nodes"] == 5 and s["roots"] == 1 and s["max_children"] == 2
    assert s["leaf_share"] == pytest.approx(3 / 5)
    assert s["mean_leaf_depth"] == pytest.approx(4 / 3)
    assert s["sackin"] == 4 and s["max_depth"] == 2
    assert s["multi_parent_share"] == pytest.approx(1 / 5)
    assert family_shape(net, "Gemma", depth_from_roots(net), out_degree(net), in_degree(net)) is None


def test_depth_profile(small_net):
    p = depth_profile(small_net, "Llama", depth_from_roots(small_net))
    assert p.nodes.tolist() == [1, 3, 1]


def test_gini():
    assert gini([1, 1, 1, 1]) == pytest.approx(0)
    assert gini([0, 0, 0, 4]) == pytest.approx(0.75)
    assert np.isnan(gini([0, 0]))


@pytest.mark.parametrize("make", [random_recursive_tree, price_tree])
def test_depth_matches_generated_trees(make):
    tree = make(3000, n_roots=3, seed=("test_rq1", make.__name__))
    assert np.array_equal(depth_from_roots(tree), tree.nodes["depth"].to_numpy())


def test_depth_matches_simulate_with_several_parents():
    sim = simulate(synthetic_arrivals(2000, n_roots=4, m=2), rule="M0", seed=("test_rq1", "m2"))
    assert (in_degree(sim) == 2).sum() > 1000
    assert np.array_equal(depth_from_roots(sim), sim.nodes["depth"].to_numpy())
