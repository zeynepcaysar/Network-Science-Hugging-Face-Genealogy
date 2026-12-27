"""The tree below every root of a network: how many models descend from each model without a parent (MODEL-07; D-14).

This is the "cluster" of Chen et al. 2026 (section 4.3.1): all dependency chains that start at one base model. A root is a model without a parent that has a
child; its tree is the root and every model below it. A model below two roots (a merge, and everything below it) counts in both trees, as in the paper, so the
sizes add up to more than the number of models. A root without a child is no tree.

One search per root would visit the merged parts again and again. Here every model with one parent takes over the root set of that parent, a model with several
parents takes the union, and equal sets are stored once, so a network of a million models takes seconds and no graph object is built.

    roots, sizes = root_trees.tree_sizes(net)                                     # node positions and sizes, largest tree first, equal sizes by id
    got = root_trees.tree_summary(sizes, root_trees.models_in_trees(net))         # count, mean, largest, shares of small trees, number above 1,000
"""
from graphlib import TopologicalSorter

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

SMALL = (5, 10)      # Chen et al. 2026: shares of clusters with at most 5 and at most 10 models
LARGE = 1000         # and the number of clusters with more than 1,000


def links_matrix(net):
    """CSR parent -> child matrix (n x n, int8 ones)."""
    return sparse.csr_matrix((np.ones(net.n_edges, np.int8), (net.parent, net.child)), shape=(net.n_nodes, net.n_nodes))


def _anchors(net, n_parents):
    """Per model the nearest one at or above it that does not have exactly one parent: a root or a model with several parents (pointer jumping along single parents)."""
    up = np.arange(net.n_nodes, dtype=np.int64)
    single = n_parents[net.child] == 1
    up[net.child[single]] = net.parent[single]
    while True:
        further = up[up]
        if np.array_equal(further, up):
            return up
        up = further


def tree_sizes(net):
    """(roots, sizes): the node positions of the models without a parent that have a child, and the number of models of their trees, the root included.

    Sorted by size, largest first, and then by id. ValueError when the links hold a cycle: its models would be below no root.
    """
    n = net.n_nodes
    if net.n_edges and csgraph.connected_components(links_matrix(net), directed=True, connection="strong")[0] != n:
        raise ValueError("the links hold a cycle: its models are below no root, so the trees cannot be counted")
    n_parents, n_children = np.bincount(net.child, minlength=n), np.bincount(net.parent, minlength=n)
    anchor = _anchors(net, n_parents)
    held = np.bincount(anchor, minlength=n)          # models that hang on each anchor by single parents, itself included
    size = np.where(n_parents == 0, held, 0)

    # the models with several parents, parents before children; every distinct set of roots is kept once with the models that carry it
    above = {}
    several = n_parents[net.child] > 1
    for child, up in zip(net.child[several].tolist(), anchor[net.parent[several]].tolist()):
        above.setdefault(child, set()).add(up)
    known, root_set, models = {}, {}, {}
    for node in TopologicalSorter({child: [a for a in ups if a in above] for child, ups in above.items()}).static_order():
        roots = frozenset().union(*(root_set[a] if a in above else (a,) for a in above[node]))
        root_set[node] = known.setdefault(roots, roots)
        models[root_set[node]] = models.get(root_set[node], 0) + int(held[node])
    for roots, count in models.items():
        size[list(roots)] += count

    roots = np.flatnonzero((n_parents == 0) & (n_children > 0))
    order = np.lexsort((net.ids[roots].astype(str), -size[roots]))
    return roots[order], size[roots][order].astype(np.int64)


def models_in_trees(net):
    """Number of distinct models in all trees: every model with a link (without cycles each model with a parent is below some root)."""
    linked = np.zeros(net.n_nodes, bool)
    linked[net.parent], linked[net.child] = True, True
    return int(linked.sum())


def tree_summary(sizes, n_distinct):
    """The figures of Chen et al. for a list of tree sizes, with the models summed over the trees and the distinct ones; NaN for a mean, share or maximum of no trees."""
    sizes = np.asarray(sizes, np.int64)
    n, nan = len(sizes), float("nan")
    out = {"trees": n, "mean": float(sizes.mean()) if n else nan, "largest": int(sizes.max()) if n else nan}
    for limit in SMALL:
        out[f"at_most_{limit}"] = int((sizes <= limit).sum())
        out[f"share_at_most_{limit}"] = float((sizes <= limit).mean()) if n else nan
    out[f"above_{LARGE}"] = int((sizes > LARGE).sum())
    return dict(out, models_summed=int(sizes.sum()), models_distinct=int(n_distinct))
