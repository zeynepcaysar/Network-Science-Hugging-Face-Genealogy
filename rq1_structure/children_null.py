"""RQ1 part 3: given how many children each model has, do the hubs sit closer to the roots than chance?

For every version and family:
  observed        the family as a forest (each model keeps its closest-to-root parent; merges drop their other
                  parent edges, 1-5% of the edges)
  children null   uniform random forests with the same roots and the same number of children for every model
                  (rq1_nulls.children_count_null); only the positions of the models are random
  Yule            Yule trees with as many nodes (every split makes two children), the classic phylogenetic null,
                  for reference: it ignores the real children counts, so it is not a fair test by itself

Run from the repository root:
    python rq1_structure/children_null.py              # 10 null forests and 10 Yule trees per family and version (~2 min)
    python rq1_structure/children_null.py --runs 2     # quick check
Writes to results/rq1/:
    children_null_observed.csv      shape of the real families as forests
    children_null_runs.csv          the same for every null forest
    children_null_vs_observed.csv   observed vs null mean and sd
    yule_reference.csv              Yule trees: mean over runs and the expected Sackin index
    branching.csv                   per depth: models and mean children, observed and null mean
    branching_<version>.png
"""
import argparse

import numpy as np
import pandas as pd

from load import FAMILY_COLORS, VERSIONS, load_net, rng_for, save_fig, save_table, use_style
from rq1_metrics import FAMILIES, depth_from_roots
from rq1_nulls import (branching, children_count_null, forest_measures, spanning_forest, yule_expected_sackin,
                       yule_tree)

METRICS = ("leaf_share", "mean_depth", "mean_leaf_depth", "max_depth", "sackin", "hub_mean_depth",
           "spearman_children_depth")


def branching_rows(depth, kids, **labels):
    nodes, mean_children = branching(depth, kids)
    return [{**labels, "depth": d, "nodes": int(nodes[d]), "mean_children": mean_children[d]} for d in range(len(nodes))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="null forests and Yule trees per family and version")
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    args = ap.parse_args()

    observed, runs, yule, branch = [], [], [], []
    for version in args.versions:
        for family in FAMILIES:
            net = load_net(version, families=[family])
            parent = spanning_forest(net, depth_from_roots(net))
            depth = depth_from_roots(net)
            kids = np.bincount(parent[parent >= 0], minlength=len(parent))
            is_root = parent < 0
            labels = {"version": version, "family": family}
            observed.append({**labels, "edges_dropped": net.n_edges - int((parent >= 0).sum()),
                             **forest_measures(depth, kids, is_root)})
            branch += branching_rows(depth, kids, **labels, source="observed", run=-1)

            for run in range(args.runs):
                new_parent, new_depth = children_count_null(parent, rng_for("rq1", "children_null", version, family, run))
                new_kids = np.bincount(new_parent[new_parent >= 0], minlength=len(new_parent))
                assert np.array_equal(new_kids, kids) and np.array_equal(new_parent < 0, is_root)
                runs.append({**labels, "run": run, **forest_measures(new_depth, new_kids, is_root)})
                branch += branching_rows(new_depth, new_kids, **labels, source="children_null", run=run)

                y_depth, y_kids = yule_tree(len(depth), rng_for("rq1", "yule", version, family, run))
                y = forest_measures(y_depth, y_kids, np.arange(len(y_depth)) == 0)
                yule.append({**labels, "run": run, **{m: y[m] for m in ("nodes", "leaf_share", "mean_depth",
                                                                         "mean_leaf_depth", "max_depth", "sackin")}})
            print(f"{version:16s} {family:8s} {args.runs} null forests and Yule trees", flush=True)

    observed, runs, yule = pd.DataFrame(observed), pd.DataFrame(runs), pd.DataFrame(yule)
    save_table(observed, "children_null_observed", "rq1")
    save_table(runs, "children_null_runs", "rq1")

    rows = []
    for _, obs in observed.iterrows():
        sel = runs[(runs.version == obs.version) & (runs.family == obs.family)]
        for metric in METRICS:
            vals = sel[metric].astype(float)
            mean, sd = vals.mean(), vals.std(ddof=1)
            rows.append({"version": obs.version, "family": obs.family, "metric": metric, "observed": obs[metric],
                         "null_mean": mean, "null_sd": sd, "z": (obs[metric] - mean) / sd if sd > 0 else np.nan})
    save_table(pd.DataFrame(rows), "children_null_vs_observed", "rq1")

    ysum = yule.groupby(["version", "family"], as_index=False).mean(numeric_only=True).drop(columns="run")
    ysum["sackin_expected"] = [yule_expected_sackin((n + 1) // 2) for n in ysum.nodes]
    save_table(ysum, "yule_reference", "rq1")

    branch = pd.DataFrame(branch)
    bsum = branch.groupby(["version", "family", "source", "depth"], as_index=False)[["nodes", "mean_children"]].mean()
    save_table(bsum, "branching", "rq1")

    use_style()
    import matplotlib.pyplot as plt
    for version in args.versions:
        fig, axes = plt.subplots(1, len(FAMILIES), figsize=(12, 3.2), sharey=True)
        for ax, family in zip(axes, FAMILIES):
            b = bsum[(bsum.version == version) & (bsum.family == family)]
            for source, style, color, label in (("observed", "-o", FAMILY_COLORS[family], "observed"),
                                                ("children_null", "--", "0.35", "same children, random places")):
                q = b[(b.source == source) & (b.nodes >= 1)]
                ax.plot(q.depth, q.mean_children, style, color=color, ms=3, label=label)
            ax.set_yscale("log")
            ax.set_title(family)
            ax.set_xlabel("depth")
        axes[0].set_ylabel("mean children per model")
        axes[-1].legend(fontsize=8, loc="upper right")
        fig.suptitle(f"Branching by depth, observed vs children-count null ({version})")
        save_fig(fig, f"branching_{version}", "rq1")
        plt.close(fig)
    print("wrote results/rq1/children_null_*.csv, yule_reference.csv, branching.csv and branching_*.png")


if __name__ == "__main__":
    main()
