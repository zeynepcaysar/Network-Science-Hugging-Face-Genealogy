"""RQ4: when models are removed at random, or the biggest hubs first, how much of each family
loses its link to the original base model?

Run from the repo folder:   python rq4_robustness/rq4.py
Results go to results/rq4/.

How it works (Lecture 7, random failure vs. attack):
  - Take one family. Its base models (the roots, generation 0) are never removed.
  - Remove a fraction f of the other models: either at random (average of 20 runs) or the models with
    the most children first ("hubs first").
  - A remaining model is "still linked" if a path of remaining models leads from a root to it.
  - Measure: share of the remaining models that are still linked.
  - Do it with all edges, and again with the merge edges deleted. A model that only has merge parents is
    then cut off from the start, so the no-merge curve can start below 100%.
  - Missing-link check: some real parent links may not be declared on the Hub.
    Delete 10% and 30% of all edges at random first, then repeat the removal. If the ranking
    random vs. hubs first stays the same, the result does not depend on the links we happen to see.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import load_tables, VERSIONS

OUT = Path(__file__).resolve().parents[1] / "results" / "rq4"
FAMILIES = ["Llama", "Mistral", "Qwen", "Gemma"]
FRACTIONS = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
HUB_COUNTS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
RUNS = 20
MISSING = [0.1, 0.3]      # share of edges deleted for the missing-link check
MISSING_RUNS = 10


class FamilyNet:
    """One family as arrays, so that the many removal runs are fast."""

    def __init__(self, nodes, edges):
        self.ids = nodes.id.to_numpy()
        self.n = len(self.ids)
        index = {m: i for i, m in enumerate(self.ids)}
        self.parent = edges.parent.map(index).to_numpy()
        self.child = edges.child.map(index).to_numpy()
        self.is_merge = (edges.rel == "merge").to_numpy()
        self.is_root = (nodes.generation == 0).to_numpy()
        # layer = length of the longest path from a start node; parents always sit in earlier layers
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(zip(self.parent, self.child))
        layer = np.zeros(self.n, dtype=int)
        for i, gen in enumerate(nx.topological_generations(g)):
            layer[list(gen)] = i
        self.layer = layer

    def drop_edges(self, share, rng):
        """Copy of the network in which a random share of the edges is missing."""
        keep = rng.random(len(self.parent)) >= share
        new = object.__new__(FamilyNet)
        new.__dict__.update(self.__dict__)
        new.parent, new.child, new.is_merge = self.parent[keep], self.child[keep], self.is_merge[keep]
        return new

    def edge_groups(self, with_merges):
        """Edges grouped by the layer of the child, in order."""
        keep = np.ones(len(self.parent), bool) if with_merges else ~self.is_merge
        p, c = self.parent[keep], self.child[keep]
        order = np.argsort(self.layer[c], kind="stable")
        p, c = p[order], c[order]
        cut = np.searchsorted(self.layer[c], np.arange(1, self.layer.max() + 2))
        return [(p[a:b], c[a:b]) for a, b in zip(np.r_[0, cut[:-1]], cut) if b > a]

    def out_degree(self, with_merges):
        keep = np.ones(len(self.parent), bool) if with_merges else ~self.is_merge
        return np.bincount(self.parent[keep], minlength=self.n)


def still_linked(net, groups, removed):
    """Number of remaining models that can be reached from a root through remaining models."""
    present = ~removed
    reached = present & net.is_root
    for p, c in groups:
        hit = c[reached[p] & present[c]]
        reached[hit] = True
    return int(reached.sum())


def curve(net, groups, order, ks):
    """Share of the remaining models that are still linked after removing the first k of `order`."""
    shares = []
    for k in ks:
        removed = np.zeros(net.n, bool)
        removed[order[:k]] = True
        shares.append(still_linked(net, groups, removed) / (net.n - k))
    return np.array(shares)


def run_family(net, rng, n_runs=RUNS):
    removable = np.flatnonzero(~net.is_root)
    ks = sorted({min(int(f * net.n), len(removable)) for f in FRACTIONS} | {k for k in HUB_COUNTS if k < len(removable)})
    rows = []
    for with_merges in (True, False):
        groups = net.edge_groups(with_merges)
        deg = net.out_degree(with_merges)
        # hubs first: most children first, ties broken at random
        shuffled = rng.permutation(removable)
        hubs = shuffled[np.argsort(-deg[shuffled], kind="stable")]
        targeted = curve(net, groups, hubs, ks)
        runs = np.array([curve(net, groups, rng.permutation(removable), ks) for _ in range(n_runs)])
        for i, k in enumerate(ks):
            base = {"merge_edges": "with" if with_merges else "without", "removed_models": k, "removed_fraction": k / net.n}
            rows.append({**base, "strategy": "hubs first", "share_still_linked": targeted[i], "sd": 0.0})
            rows.append({**base, "strategy": "random", "share_still_linked": runs[:, i].mean(), "sd": runs[:, i].std()})
    return pd.DataFrame(rows)


def plot(res, version):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    style = {("random", "with"): ("#4C78A8", "-"), ("random", "without"): ("#4C78A8", "--"),
             ("hubs first", "with"): ("#E45756", "-"), ("hubs first", "without"): ("#E45756", "--")}
    for ax, fam in zip(axes, FAMILIES):
        d = res[res.family == fam]
        for (strategy, merges), (color, ls) in style.items():
            s = d[(d.strategy == strategy) & (d.merge_edges == merges)]
            ax.plot(s.removed_fraction, s.share_still_linked * 100, color=color, ls=ls,
                    label=f"{strategy}, {merges} merge edges")
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_title(fam)
        ax.set_xlabel("fraction of models removed")
    axes[0].set_ylabel("% of remaining models still linked to a base model")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Robustness ({version})")
    plt.tight_layout()
    plt.savefig(OUT / f"{version}_robustness.png", dpi=150)
    plt.close()


def missing_link_check(net, rng):
    """Same removal experiment on copies of the family with 10% / 30% of the edges missing."""
    parts = []
    for share in MISSING:
        # layer stays valid: a subset of edges cannot break the order of the layers
        parts.append(run_family(net.drop_edges(share, rng), rng, MISSING_RUNS).assign(missing_edges=share))
    return pd.concat(parts, ignore_index=True)


def plot_missing(res, miss, version):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    shades = {0.0: 1.0, **{m: 0.6 - 0.25 * i for i, m in enumerate(MISSING)}}
    for ax, fam in zip(axes, FAMILIES):
        base = res[(res.family == fam) & (res.merge_edges == "with")].assign(missing_edges=0.0)
        d = pd.concat([base, miss[(miss.family == fam) & (miss.merge_edges == "with")]])
        for (share, strategy), s in d.groupby(["missing_edges", "strategy"]):
            color = "#4C78A8" if strategy == "random" else "#E45756"
            ax.plot(s.removed_fraction, s.share_still_linked * 100, color=color, alpha=shades[share],
                    label=f"{strategy}, {int(share * 100)}% of edges missing")
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_title(fam)
        ax.set_xlabel("fraction of models removed")
    axes[0].set_ylabel("% of remaining models still linked")
    axes[0].legend(fontsize=6, loc="lower left")
    fig.suptitle(f"Robustness with missing links ({version}, all edge types)")
    plt.tight_layout()
    plt.savefig(OUT / f"{version}_robustness_missing_links.png", dpi=150)
    plt.close()


def summary(res):
    """A few easy-to-read numbers per family."""
    rows = []
    for (fam, strategy, merges), d in res.groupby(["family", "strategy", "merge_edges"]):
        d = d.sort_values("removed_models").set_index("removed_models")
        row = {"family": fam, "strategy": strategy, "merge_edges": merges,
               "start_%": round(d.share_still_linked.iloc[0] * 100, 1)}
        for k in (10, 100):
            row[f"after_removing_{k}_models_%"] = round(d.share_still_linked.get(k, np.nan) * 100, 1)
        for f in (0.01, 0.1, 0.5):
            near = d.iloc[(d.removed_fraction - f).abs().argmin()]
            row[f"after_removing_{int(f * 100)}%_models_%"] = round(near.share_still_linked * 100, 1)
        below = d[d.share_still_linked < 0.5]
        row["removed_fraction_when_below_50%"] = round(below.removed_fraction.iloc[0], 4) if len(below) else "never"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for version in VERSIONS:
        print(f"=== {version}")
        parts, miss_parts = [], []
        for fam in FAMILIES:
            nodes, edges = load_tables(version, families=[fam])
            net = FamilyNet(nodes, edges)
            print(f"{fam}: {net.n:,} models, {len(net.parent):,} edges, {net.is_root.sum()} base models, "
                  f"{net.is_merge.sum():,} merge edges")
            parts.append(run_family(net, rng).assign(family=fam))
            miss_parts.append(missing_link_check(net, rng).assign(family=fam))
        res = pd.concat(parts, ignore_index=True)
        res.to_csv(OUT / f"{version}_curves.csv", index=False)
        s = summary(res)
        s.to_csv(OUT / f"{version}_summary.csv", index=False)
        print(s.to_string(index=False), "\n")
        plot(res, version)

        miss = pd.concat(miss_parts, ignore_index=True)
        miss.to_csv(OUT / f"{version}_missing_links_curves.csv", index=False)
        ms = pd.concat([summary(d).assign(missing_edges=share) for share, d in miss.groupby("missing_edges")])
        ms = pd.concat([s.assign(missing_edges=0.0), ms])
        ms.to_csv(OUT / f"{version}_missing_links_summary.csv", index=False)
        print(ms[ms.merge_edges == "with"].to_string(index=False), "\n")
        plot_missing(res, miss, version)


if __name__ == "__main__":
    main()
