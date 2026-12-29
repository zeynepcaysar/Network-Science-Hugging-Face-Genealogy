"""Tests of rq2_growth/rq2lib/root_trees.py (MODEL-07), plan 08-15: the number of models below every root, a model below two roots counting in both.

The expected sizes come from a search from every root (groups.subtree_mask) and from a hand-made network whose trees are written down here.

Run from the repo root after activating the venv:  python -m pytest tests/test_root_trees.py -q
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
STAGE_FILES = (ROOT / "rq2_growth" / "rq2lib" / "root_trees.py", ROOT / "rq2_growth" / "prior_work.py")


def lazy():
    """The module under test, imported inside the tests (a missing module is then a failing test, not a failing collection)."""
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from rq2lib import root_trees
    return root_trees


def net_of(ids, edges):
    return sim_helpers.make_net([(i, 0, "", "user", False) for i in ids], [(p, c, "finetune") for p, c in edges])


def sizes_of(net):
    roots, sizes = lazy().tree_sizes(net)
    return [(str(net.ids[r]), int(s)) for r, s in zip(roots, sizes)]


def searched(net):
    """[(root id, size)] by one search per root, largest first and then by id."""
    from rq2lib import groups
    has_parent, has_child = np.zeros(net.n_nodes, bool), np.zeros(net.n_nodes, bool)
    has_parent[net.child], has_child[net.parent] = True, True
    names = [str(net.ids[i]) for i in np.flatnonzero(~has_parent & has_child)]
    return sorted(((name, int(groups.subtree_mask(net, [name]).sum())) for name in names), key=lambda row: (-row[1], row[0]))


def random_net(seed, n=400, share_roots=0.15, share_merges=0.2):
    """A network without cycles: a model has no parent, one, or two to four earlier ones; the node order is shuffled, so no parent has to come before its child."""
    rng = np.random.default_rng(seed)
    names = [f"m{i:04d}" for i in rng.permutation(n)]
    edges = []
    for i in range(1, n):
        u = rng.random()
        k = 0 if u < share_roots else int(rng.integers(2, 5)) if u < share_roots + share_merges else 1
        edges += [(names[int(p)], names[i]) for p in rng.choice(i, size=min(k, i), replace=False)]
    return net_of(sorted(names, key=lambda x: x[::-1]), edges)


# ---------------------------------------------------------------- the sizes
def test_tree_sizes_hand_net():
    """A child of two roots and what is below it count in both trees; a root without a child is no tree; trees of equal size are ordered by id."""
    net = net_of(["z", "a", "b", "alone", "x", "a1", "b1", "merge", "below", "z1", "x1"],
                 [("a", "a1"), ("a1", "merge"), ("b", "merge"), ("b", "b1"), ("merge", "below"), ("b", "a1"), ("z", "z1"), ("x", "x1")])
    # a: a, a1, merge, below; b: b, b1, a1, merge, below; x and z: two models each, z first in the node order
    assert sizes_of(net) == [("b", 5), ("a", 4), ("x", 2), ("z", 2)]


def test_deep_chain_below_a_merge():
    """A long chain below a merge of merges carries all the roots above it."""
    chain = [f"c{i:03d}" for i in range(300)]
    edges = [("r1", "m1"), ("r2", "m1"), ("r3", "m2"), ("m1", "m2"), ("m2", chain[0])] + list(zip(chain, chain[1:]))
    net = net_of(["r1", "r2", "r3", "m1", "m2"] + chain, edges)
    assert sizes_of(net) == [("r1", 303), ("r2", 303), ("r3", 302)]


@pytest.mark.parametrize("seed", range(6))
def test_tree_sizes_equal_subtree_masks(seed):
    """Every size is the number of models that a search from that root reaches, for networks with many merges."""
    lazy()
    net = random_net(seed)
    want = searched(net)
    assert len(want) > 20 and sum(size for _, size in want) > net.n_nodes   # merges count more than once
    assert sizes_of(net) == want


def test_no_links_and_no_cycles():
    """A network without a link has no tree; a cycle has no root, so it stops the count with a message instead of losing models."""
    module = lazy()
    roots, sizes = module.tree_sizes(net_of(["a", "b"], []))
    assert len(roots) == 0 and len(sizes) == 0 and module.models_in_trees(net_of(["a", "b"], [])) == 0
    with pytest.raises(ValueError, match="cycle"):
        module.tree_sizes(net_of(["r", "a", "b", "c"], [("r", "a"), ("a", "b"), ("b", "c"), ("c", "a")]))


# ---------------------------------------------------------------- the summary
def test_tree_summary():
    """Count, mean, largest, the trees of at most 5 and 10 and above 1,000 models: a tree of exactly 5, 10 or 1,000 models is on the lower side."""
    got = lazy().tree_summary(np.array([1001, 1000, 11, 10, 6, 5, 2, 2]), 1500)
    assert got == {"trees": 8, "mean": pytest.approx(2037 / 8), "largest": 1001, "at_most_5": 3, "at_most_10": 5, "share_at_most_5": pytest.approx(3 / 8),
                   "share_at_most_10": pytest.approx(5 / 8), "above_1000": 1, "models_summed": 2037, "models_distinct": 1500}
    empty = lazy().tree_summary(np.array([], dtype=np.int64), 0)
    assert empty["trees"] == 0 and empty["models_summed"] == 0 and np.isnan(empty["mean"]) and np.isnan(empty["share_at_most_5"]) and np.isnan(empty["largest"])


def test_models_in_trees():
    """The distinct models of all trees are the union of the searches, not the sum of the sizes."""
    module = lazy()
    from rq2lib import groups
    net = random_net(11)
    names = [name for name, _ in searched(net)]
    assert module.models_in_trees(net) == int(groups.subtree_mask(net, names).sum()) < sum(size for _, size in searched(net))


# ---------------------------------------------------------------- the imports
def test_no_networkx():
    """Neither the helper nor the stage imports networkx: a network of a million models is counted on integer arrays."""
    for path in STAGE_FILES:
        names = [a.name for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, ast.Import) for a in node.names]
        names += [node.module or "" for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, ast.ImportFrom)]
        assert names and not [n for n in names if n.split(".")[0] == "networkx"], path.name
        assert "to_networkx" not in path.read_text(encoding="utf-8"), path.name
