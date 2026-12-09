"""Tests of the RQ1 null trees (rq1_structure/rq1_nulls.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from load import Net, price_tree, rng_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rq1_structure"))
from rq1_metrics import depth_from_roots  # noqa: E402
from rq1_nulls import (branching, children_count_null, forest_depth, forest_measures, spanning_forest,  # noqa: E402
                       yule_expected_sackin, yule_tree)


def test_spanning_forest_keeps_the_closest_parent():
    # r1 -> a -> c and r2 -> c: c keeps r2 (depth 0), not a (depth 1)
    ids = ["a", "c", "r1", "r2"]
    net = Net(ids, np.arange(4), [2, 0, 3], [0, 1, 1], nodes=pd.DataFrame({"id": ids, "families": ["Llama"] * 4}))
    depth = depth_from_roots(net)
    parent = spanning_forest(net, depth)
    assert parent.tolist() == [2, 3, -1, -1]
    assert np.array_equal(forest_depth(parent), depth)


@pytest.mark.parametrize("seed", range(5))
def test_children_count_null_keeps_roots_and_children(seed):
    tree = price_tree(2000, n_roots=4, seed=("test_rq1_nulls", seed))
    parent = np.full(tree.n_nodes, -1, np.int64)
    parent[tree.child] = tree.parent
    k = np.bincount(parent[parent >= 0], minlength=len(parent))
    new_parent, new_depth = children_count_null(parent, rng_for("test_rq1_nulls", seed))
    assert np.array_equal(np.bincount(new_parent[new_parent >= 0], minlength=len(parent)), k)
    assert np.array_equal(new_parent < 0, parent < 0)
    assert np.array_equal(forest_depth(new_parent), new_depth)          # a valid forest, depths consistent
    assert not np.array_equal(new_parent, parent)


def test_children_count_null_is_reproducible():
    tree = price_tree(500, seed=("test_rq1_nulls", "repro"))
    parent = np.full(tree.n_nodes, -1, np.int64)
    parent[tree.child] = tree.parent
    a, _ = children_count_null(parent, rng_for("x", 1))
    b, _ = children_count_null(parent, rng_for("x", 1))
    assert np.array_equal(a, b)


def test_children_count_null_is_uniform_on_a_small_case():
    # root with 2 children, nodes a (1 child) and b, c (leaves): 3 distinct forests up to child order, each must appear
    parent = np.array([-1, 0, 0, 1])           # 0 root; 1 = a (child of root, parent of 3); 2 = b; 3 = c
    seen = {}
    for i in range(3000):
        p, _ = children_count_null(parent, rng_for("uniform", i))
        key = tuple(p)
        seen[key] = seen.get(key, 0) + 1
    # a must keep one child: the forest is fixed by which leaf hangs under a (b or c): 2 shapes, equally likely
    assert len(seen) == 2
    counts = np.array(list(seen.values()))
    assert abs(counts[0] - counts[1]) < 0.1 * counts.sum()


def test_yule_tree_shape_and_expected_sackin():
    sackins = []
    for i in range(300):
        depth, kids = yule_tree(99, rng_for("yule_test", i))
        assert len(depth) == 99 and (kids == 0).sum() == 50 and set(np.unique(kids)) == {0, 2}
        sackins.append(depth[kids == 0].sum())
    expected = yule_expected_sackin(50)
    assert abs(np.mean(sackins) - expected) < 0.03 * expected


def test_forest_measures_and_branching():
    depth = np.array([0, 1, 1, 2])
    kids = np.array([2, 1, 0, 0])
    m = forest_measures(depth, kids, np.array([True, False, False, False]))
    assert m["leaf_share"] == 0.5 and m["sackin"] == 3 and m["max_depth"] == 2
    nodes, mean_children = branching(depth, kids)
    assert nodes.tolist() == [1, 2, 1] and mean_children.tolist() == [2.0, 0.5, 0.0]
