"""Null trees for RQ1 that keep the children counts, plus the Yule reference tree.

A family is a DAG with a few multi-parent models (merges). For the children-count null it is reduced to a forest:
every model keeps one parent, the one through which it is closest to a root (so depths do not change). The null
keeps the roots and the number of children of every model in that forest, and places the models at random:
a uniform random forest with these children counts, drawn with the cycle lemma (Dvoretzky & Motzkin 1947;
Pitman 2006, ch. 6). It answers: given who has how many children, do the hubs sit closer to the roots than chance?

Forests are parent arrays: parent[v] is the index of v's parent, -1 for a root.
"""
import numpy as np
from scipy.stats import spearmanr


def spanning_forest(net, depth):
    """Parent array keeping, for every model with parents, the parent with the smallest depth (ties: lowest index)."""
    parent = np.full(net.n_nodes, -1, np.int64)
    order = np.lexsort((net.parent, depth[net.parent], net.child))       # by child, then parent depth, then parent
    child_sorted = net.child[order]
    first = np.ones(len(order), bool)
    first[1:] = child_sorted[1:] != child_sorted[:-1]
    parent[child_sorted[first]] = net.parent[order][first]
    return parent


def forest_depth(parent):
    """Depth of every node of a forest (roots 0)."""
    depth = np.where(parent < 0, 0, -1)
    while (depth < 0).any():
        todo = (depth < 0) & (depth[np.maximum(parent, 0)] >= 0) & (parent >= 0)
        if not todo.any():
            raise ValueError("parent array is not a forest (a cycle or a missing parent)")
        depth[todo] = depth[parent[todo]] + 1
    return depth


def children_count_null(parent, rng):
    """Uniform random forest with the same roots and the same number of children for every node.

    The roots keep their children counts and stay roots; the other nodes are shuffled. Their children counts x
    form the Lukasiewicz code of a forest with R = (children of all roots) trees: by the cycle lemma exactly R
    rotations of a random order are valid codes; one of them is drawn uniformly. Each tree of that forest then
    hangs on a random free child slot of a root. Returns (new parent array, its depths).
    """
    n = len(parent)
    k = np.bincount(parent[parent >= 0], minlength=n)
    roots = np.flatnonzero(parent < 0)
    slots = rng.permutation(np.repeat(roots, k[roots]))                  # one entry per child of a root
    R = len(slots)
    order = rng.permutation(np.flatnonzero(parent >= 0))
    M = len(order)
    if M == 0:
        return parent.copy(), forest_depth(parent)
    x = k[order]
    s = np.concatenate([[0], np.cumsum(x - 1)])                          # walk, s[M] = -R
    assert s[M] == -R, "children counts do not form a forest"
    pre = np.concatenate([[np.iinfo(np.int64).max], np.minimum.accumulate(s[:M - 1])])   # min of s[0:j]
    suf = np.concatenate([np.minimum.accumulate(s[1:M][::-1])[::-1], [np.iinfo(np.int64).max]])  # min of s[j+1:M]
    valid = np.flatnonzero((s[:M] < pre) & (suf > s[:M] - R))
    assert len(valid) == R, f"cycle lemma: expected {R} valid rotations, found {len(valid)}"
    j = valid[rng.integers(R)]
    order = np.concatenate([order[j:], order[:j]])

    new_parent = parent.copy()
    depth = np.zeros(n, np.int64)
    stack, remaining, next_slot = [], {}, 0
    for v, kv in zip(order.tolist(), k[order].tolist()):                 # preorder decoding of the code
        if stack:
            p = stack[-1]
            remaining[p] -= 1
            if remaining[p] == 0:
                stack.pop()
        else:
            p = int(slots[next_slot]); next_slot += 1
        new_parent[v] = p
        depth[v] = depth[p] + 1
        if kv > 0:
            stack.append(v); remaining[v] = kv
    assert next_slot == R and not stack
    return new_parent, depth


def yule_tree(n_nodes, rng):
    """Yule tree with (n_nodes + 1) // 2 leaves: a random leaf splits into two until that many leaves exist.
    Returns (depth, number of children) arrays; every internal node has exactly two children."""
    n_leaves = max(1, (n_nodes + 1) // 2)
    size = 2 * n_leaves - 1
    depth = np.zeros(size, np.int64)
    kids = np.zeros(size, np.int64)
    leaves = [0]
    new = 1
    for _ in range(n_leaves - 1):
        i = int(rng.integers(len(leaves)))
        v = leaves[i]
        kids[v] = 2
        depth[new] = depth[new + 1] = depth[v] + 1
        leaves[i] = new
        leaves.append(new + 1)
        new += 2
    return depth, kids


def yule_expected_sackin(n_leaves):
    """Expected Sackin index of a Yule tree with n leaves: 2 n sum_{i=2}^{n} 1/i (Kirkpatrick & Slatkin 1993)."""
    return 2 * n_leaves * (1 / np.arange(2, n_leaves + 1)).sum() if n_leaves > 1 else 0.0


def forest_measures(depth, kids, is_root):
    """Shape of a forest: depth, leaves and where the hubs sit (top 1% of non-root models by children)."""
    leaves = kids == 0
    nonroot = ~is_root
    k_nr, d_nr = kids[nonroot], depth[nonroot]
    top = max(1, int(np.ceil(0.01 * nonroot.sum())))
    hubs = np.argsort(k_nr, kind="stable")[-top:]
    rho = spearmanr(k_nr, d_nr).statistic if nonroot.sum() > 2 and k_nr.std() > 0 and d_nr.std() > 0 else np.nan
    return {
        "nodes": len(depth),
        "roots": int(is_root.sum()),
        "leaf_share": leaves.mean(),
        "mean_depth": depth.mean(),
        "mean_leaf_depth": depth[leaves].mean(),
        "max_depth": int(depth.max()),
        "sackin": int(depth[leaves].sum()),
        "hub_mean_depth": d_nr[hubs].mean(),
        "spearman_children_depth": rho,
    }


def branching(depth, kids):
    """Per depth: number of models and their mean number of children."""
    nodes = np.bincount(depth)
    children = np.bincount(depth, weights=kids, minlength=len(nodes))
    return nodes, np.divide(children, nodes, out=np.full(len(nodes), np.nan), where=nodes > 0)
