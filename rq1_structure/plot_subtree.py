"""RQ1 illustration: draw one real family subtree.

Picks an official root of the family whose descendants (no-swarm version) number between MIN_SIZE and MAX_SIZE,
or the root given with --root, and draws all its descendants as a radial tree: the root in the centre, each ring
one generation further out. Each model hangs from its closest parent (as in the depth measure); links to further
parents (merges) are drawn as thin dashed lines. Link colours give the link type, node size the number of children.

Run from the repository root:  python rq1_structure/plot_subtree.py                  (picks Mistral)
                                python rq1_structure/plot_subtree.py --family Llama
                                python rq1_structure/plot_subtree.py --root google/gemma-2b
Writes results/rq1/subtree_<family>.png and prints the candidate roots it considered.
"""
import argparse
from collections import deque

import numpy as np

from load import REL_CODES, load_net, save_fig, use_style
from rq1_metrics import FAMILIES

MIN_SIZE, MAX_SIZE = 60, 250          # descendants of the root, so the drawing stays readable
REL_COLORS = {"finetune": "#4C72B0", "adapter": "#DD8452", "quantized": "#55A868",
              "merge": "#C44E52", "unknown": "#999999", "reupload": "#999999"}
N_LABELS = 4                          # label the root and the largest hubs in the drawing


def descendants(root, kids):
    """BFS from root; returns depth per reached node and the closest parent (first one reached)."""
    depth, tree_parent = {root: 0}, {root: -1}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in kids.get(u, ()):
            if v not in depth:
                depth[v], tree_parent[v] = depth[u] + 1, u
                queue.append(v)
    return depth, tree_parent


def radial_layout(root, tree_kids, depth):
    """Classic radial tree layout: every leaf gets an equal angle, a parent sits in the middle of its leaves."""
    leaves = {}
    def count(u):
        leaves[u] = sum(count(c) for c in tree_kids.get(u, ())) or 1
        return leaves[u]
    count(root)
    pos = {}
    def place(u, a0, a1):
        a = (a0 + a1) / 2
        pos[u] = (depth[u] * np.cos(a), depth[u] * np.sin(a))
        start = a0
        for c in sorted(tree_kids.get(u, ()), key=lambda c: -leaves[c]):
            span = (a1 - a0) * leaves[c] / leaves[u]
            place(c, start, start + span)
            start += span
    place(root, 0, 2 * np.pi)
    return pos


def find_id(ids, model_id):
    """Index of model_id in ids (Hub ids ignore upper and lower case), or None."""
    hits = np.flatnonzero(np.char.lower(ids.astype(str)) == model_id.lower())
    return int(hits[0]) if len(hits) else None


def short(model_id):
    return model_id.split("/", 1)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="Mistral", choices=FAMILIES)
    ap.add_argument("--root", default=None, help="model id of the root to draw (default: picked automatically)")
    ap.add_argument("--version", default="no_swarm")
    args = ap.parse_args()
    use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    family = args.family
    net = load_net(args.version, families=[family])
    if args.root and find_id(net.ids, args.root) is None:      # root from another family: look it up there
        for fam in FAMILIES:
            if fam != family:
                other = load_net(args.version, families=[fam])
                if find_id(other.ids, args.root) is not None:
                    family, net = fam, other
                    print(f"{args.root} is in {fam}, drawing it from the {fam} family")
                    break
        else:
            raise SystemExit(f"{args.root} is not in any of the four families ({args.version} version); "
                             "check the spelling, e.g. google/gemma-2b")
    args.family = family
    ids = net.ids
    kids, parents = {}, {}
    rel_of = {}
    for p, c, r in zip(net.parent.tolist(), net.child.tolist(), net.rel.tolist()):
        kids.setdefault(p, []).append(c)
        parents.setdefault(c, []).append(p)
        rel_of[(p, c)] = REL_CODES[r]

    if args.root:
        root = find_id(ids, args.root)
    else:
        roots = [n for n in range(net.n_nodes) if n not in parents and n in kids]
        sizes = {r: len(descendants(r, kids)[0]) - 1 for r in roots}
        cands = sorted((r for r in roots if MIN_SIZE <= sizes[r] <= MAX_SIZE), key=lambda r: -sizes[r])
        print("candidate roots (descendants):", ", ".join(f"{ids[r]} ({sizes[r]})" for r in cands[:10]) or "none")
        if not cands:
            raise SystemExit(f"no root with {MIN_SIZE}-{MAX_SIZE} descendants in {args.family}; pass --root")
        root = cands[0]

    depth, tree_parent = descendants(root, kids)
    nodes = set(depth)
    tree_kids = {}
    for v, p in tree_parent.items():
        if p >= 0:
            tree_kids.setdefault(p, []).append(v)
    pos = radial_layout(root, tree_kids, depth)
    n_children = {v: len(kids.get(v, ())) for v in nodes}

    fig, ax = plt.subplots(figsize=(8, 8))
    for v, p in tree_parent.items():                      # tree links: closest parent
        if p < 0:
            continue
        (x0, y0), (x1, y1) = pos[p], pos[v]
        ax.plot([x0, x1], [y0, y1], color=REL_COLORS[rel_of[(p, v)]], lw=1.0, zorder=1)
    extra = 0
    for v in nodes:                                       # further parents inside the drawing (merges)
        for p in parents.get(v, ()):
            if p in nodes and p != tree_parent[v]:
                (x0, y0), (x1, y1) = pos[p], pos[v]
                ax.plot([x0, x1], [y0, y1], color=REL_COLORS[rel_of[(p, v)]], lw=0.6, ls="--", alpha=0.6, zorder=1)
                extra += 1
    xs, ys = zip(*(pos[v] for v in nodes))
    sizes = [12 + 25 * np.sqrt(n_children[v]) for v in nodes]
    leaf = [n_children[v] == 0 for v in nodes]
    ax.scatter(xs, ys, s=sizes, c=["white" if l else "#333333" for l in leaf], edgecolors="#333333",
               linewidths=0.6, zorder=2)
    ax.scatter(*pos[root], s=220, c="gold", edgecolors="black", zorder=3)
    for v in [v for v in sorted(nodes, key=lambda v: -n_children[v])[:N_LABELS] if v == root or n_children[v] >= 5]:
        x, y = pos[v]
        r = np.hypot(x, y)
        dx, dy = (0.0, -1.0) if r == 0 else (x / r, y / r)      # push labels outwards, root label below
        ax.annotate(f"{short(ids[v])} ({n_children[v]} children)", (x, y), xytext=(28 * dx, 28 * dy),
                    textcoords="offset points", ha="left" if dx >= 0 else "right", va="center", fontsize=7,
                    zorder=4, arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.9))
    max_d = max(depth.values())
    for d in range(1, max_d + 1):                         # faint rings, one per generation
        ax.add_patch(plt.Circle((0, 0), d, fill=False, color="#dddddd", lw=0.6, zorder=0))
    used = sorted({rel_of[(p, v)] for v, p in tree_parent.items() if p >= 0})
    handles = [Line2D([0], [0], color=REL_COLORS[r], lw=2, label=r) for r in used]
    handles += [Line2D([0], [0], marker="o", ls="", mfc="white", mec="#333333", label="no children"),
                Line2D([0], [0], marker="o", ls="", mfc="#333333", mec="#333333", label="has children")]
    if extra:
        handles.append(Line2D([0], [0], color="#777777", ls="--", lw=1, label="further parent (merge)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, 1.0), fontsize=7, frameon=False)
    ax.set_aspect("equal")
    ax.axis("off")
    leaf_share = np.mean([n_children[v] == 0 for v in nodes])
    ax.set_title(f"{ids[root]} and its {len(nodes) - 1} descendants ({args.version})\n"
                 f"rings = generations 1-{max_d}; {leaf_share:.0%} of models have no children", fontsize=9)
    save_fig(fig, f"subtree_{args.family}", "rq1")
    plt.close(fig)
    print(f"root {ids[root]}: {len(nodes) - 1} descendants, depth {max_d}, {extra} further-parent links, "
          f"leaf share {leaf_share:.2f}")


if __name__ == "__main__":
    main()
