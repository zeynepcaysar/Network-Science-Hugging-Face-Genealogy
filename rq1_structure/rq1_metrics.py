"""RQ1 measures, computed the same way on the real network and on simulated networks (both are load.Net objects).

depth: distance to the nearest parentless node, with a multi-parent node taking 1 + its smallest parent depth.
This is the depth simulate() stores for simulated nodes, so real and simulated trees are measured alike.
"""
import numpy as np
import pandas as pd

FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")


def out_degree(net):
    """Number of children of every node."""
    return np.bincount(net.parent, minlength=net.n_nodes)


def in_degree(net):
    """Number of parents of every node."""
    return np.bincount(net.child, minlength=net.n_nodes)


def depth_from_roots(net):
    """Depth of every node: 0 for parentless nodes, otherwise 1 + the smallest depth among its parents."""
    big = np.iinfo(np.int64).max // 2
    depth = np.where(in_degree(net) == 0, 0, big).astype(np.int64)
    while True:
        cand = np.full(net.n_nodes, big, np.int64)
        np.minimum.at(cand, net.child, depth[net.parent] + 1)
        new = np.minimum(depth, cand)
        if np.array_equal(new, depth):
            return depth
        depth = new


def family_mask(net, family):
    """Boolean mask of the nodes that belong to a family (the families column is ';'-joined)."""
    fams = net.nodes["families"].astype(str).to_numpy(object)
    return pd.Series(";" + fams + ";").str.contains(f";{family};", regex=False).to_numpy()


def gini(x):
    """Gini coefficient of non-negative values (0 = equal, 1 = one node has everything)."""
    x = np.sort(np.asarray(x, np.float64))
    if len(x) == 0 or x.sum() == 0:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def family_shape(net, family, depth, outdeg, indeg):
    """Size, concentration and shape of one family. depth, outdeg and indeg are full-network arrays."""
    m = family_mask(net, family)
    k, d, p = outdeg[m], depth[m], indeg[m]
    n = int(m.sum())
    if n == 0:
        return None
    leaves = k == 0
    top = max(1, int(np.ceil(0.01 * n)))
    return {
        "nodes": n,
        "edges_out": int(k.sum()),
        "roots": int((p == 0).sum()),
        "leaf_share": leaves.mean(),
        "max_children": int(k.max()),
        "mean_children_nonleaf": k[~leaves].mean() if (~leaves).any() else np.nan,
        "gini_children": gini(k),
        "top1pct_children_share": np.sort(k)[-top:].sum() / k.sum() if k.sum() else np.nan,
        "multi_parent_share": (p > 1).mean(),
        "mean_depth": d.mean(),
        "mean_leaf_depth": d[leaves].mean() if leaves.any() else np.nan,
        "max_depth": int(d.max()),
        "sackin": int(d[leaves].sum()),
    }


def depth_profile(net, family, depth):
    """Number of family nodes at each depth."""
    d = depth[family_mask(net, family)]
    counts = np.bincount(d)
    return pd.DataFrame({"depth": np.arange(len(counts)), "nodes": counts})
