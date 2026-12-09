"""RQ1 part 2: do the families branch out wide or grow in long chains?

Measures the shape of every family (depth, leaves, concentration of children, imbalance) and compares it with
null networks grown on the same arrival schedule (load.arrivals_like + load.simulate). Each family is simulated
on its own (load_net(version, families=[family])): the same roots, models, arrival seconds and number of parents
per model as the real family, but parents drawn at random among the family's earlier models. Simulating the
whole network at once would let random attachment move models between families and change their sizes.
  M0: uniform attachment (every earlier model equally likely)
  M1: linear preferential attachment, weight k + 1 (Price model)
A single-root tree of the same size is no fair comparison, since a family has many roots (see README).
Single-root reference trees (random recursive and Price) are still written for orientation.

Run from the repository root:
    python rq1_structure/tree_shape.py               # 10 null networks per rule and version (~10 min)
    python rq1_structure/tree_shape.py --runs 2      # quick check
Writes to results/rq1/:
    tree_shape_observed.csv    one row per version and family
    tree_shape_null_runs.csv   one row per version, rule, run and family
    tree_shape_vs_null.csv     observed vs null mean and sd, with z = (observed - mean) / sd
    depth_profile.csv          nodes per depth: observed and null mean
    reference_trees.csv        single-root random recursive and Price trees of each family's size
    depth_profile_<version>.png
"""
import argparse
import time

import numpy as np
import pandas as pd

from load import (FAMILY_COLORS, VERSIONS, arrivals_like, load_net, price_tree, random_recursive_tree, save_fig,
                  save_table, simulate, use_style)
from rq1_metrics import FAMILIES, depth_from_roots, depth_profile, family_shape, in_degree, out_degree

RULES = ("M0", "M1")
METRICS = ("leaf_share", "max_children", "mean_children_nonleaf", "gini_children", "top1pct_children_share",
           "multi_parent_share", "mean_depth", "mean_leaf_depth", "max_depth", "sackin")


def measure(net, family):
    """family_shape (one-row DataFrame) and depth_profile of one family in a Net."""
    depth, outdeg, indeg = depth_from_roots(net), out_degree(net), in_degree(net)
    shape = family_shape(net, family, depth, outdeg, indeg)
    return pd.DataFrame([{"family": family, **shape}]), depth_profile(net, family, depth).assign(family=family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="null networks per rule and version")
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    args = ap.parse_args()

    observed, null_runs, profiles = [], [], []
    for version in args.versions:
        for family in FAMILIES:
            t0 = time.time()
            net = load_net(version, families=[family])
            shape, prof = measure(net, family)
            observed.append(shape.assign(version=version))
            profiles.append(prof.assign(version=version, source="observed", run=-1))
            schedule = arrivals_like(net)
            for rule in RULES:
                for run in range(args.runs):
                    sim = simulate(schedule, rule=rule, seed=("rq1", version, family, rule, run))
                    shape, prof = measure(sim, family)
                    null_runs.append(shape.assign(version=version, rule=rule, run=run,
                                                  n_edges_short=sim.meta.get("n_edges_short", 0)))
                    profiles.append(prof.assign(version=version, source=rule, run=run))
            print(f"{version:16s} {family:8s} {len(RULES)} rules x {args.runs} null networks ({time.time() - t0:.0f}s)",
                  flush=True)

    observed = pd.concat(observed, ignore_index=True)
    null_runs = pd.concat(null_runs, ignore_index=True)
    lead = ["version", "family"]
    save_table(observed[lead + [c for c in observed.columns if c not in lead]], "tree_shape_observed", "rq1")
    lead = ["version", "rule", "run", "family"]
    save_table(null_runs[lead + [c for c in null_runs.columns if c not in lead]], "tree_shape_null_runs", "rq1")

    # observed vs null: mean, sd and z per metric
    rows = []
    for (version, family), obs in observed.groupby(["version", "family"], sort=False):
        obs = obs.iloc[0]
        for metric in METRICS:
            row = {"version": version, "family": family, "metric": metric, "observed": obs[metric]}
            for rule in RULES:
                vals = null_runs.loc[(null_runs.version == version) & (null_runs.family == family)
                                     & (null_runs.rule == rule), metric].astype(float)
                mean, sd = vals.mean(), vals.std(ddof=1)
                row[f"{rule}_mean"], row[f"{rule}_sd"] = mean, sd
                row[f"{rule}_z"] = (obs[metric] - mean) / sd if sd > 0 else np.nan
            rows.append(row)
    save_table(pd.DataFrame(rows), "tree_shape_vs_null", "rq1")

    # depth profiles: observed counts and the mean count of each null rule
    prof = pd.concat(profiles, ignore_index=True)
    filled = (prof.pivot_table(index=["version", "family", "source", "run"], columns="depth", values="nodes", fill_value=0)
              .stack().rename("nodes").reset_index())
    prof_mean = filled.groupby(["version", "family", "source", "depth"], as_index=False)["nodes"].mean()
    save_table(prof_mean, "depth_profile", "rq1")

    # single-root reference trees of each family's size (orientation only)
    refs = []
    for _, obs in observed[observed.version == args.versions[0]].iterrows():
        for name, make in (("random_recursive", random_recursive_tree), ("price_a1", price_tree)):
            tree = make(int(obs["nodes"]), seed=("rq1", "reference", obs["family"]))
            depth = tree.nodes["depth"].to_numpy()
            leaves = out_degree(tree) == 0
            refs.append({"family": obs["family"], "tree": name, "nodes": int(obs["nodes"]), "mean_depth": depth.mean(),
                         "mean_leaf_depth": depth[leaves].mean(), "max_depth": int(depth.max()),
                         "leaf_share": leaves.mean(), "max_children": int(out_degree(tree).max())})
    save_table(pd.DataFrame(refs), "reference_trees", "rq1")

    # figure: share of family models at each depth, observed vs nulls
    use_style()
    import matplotlib.pyplot as plt
    for version in args.versions:
        fig, axes = plt.subplots(1, len(FAMILIES), figsize=(12, 3.2), sharey=True)
        for ax, family in zip(axes, FAMILIES):
            p = prof_mean[(prof_mean.version == version) & (prof_mean.family == family)]
            for source, style, label in (("observed", "-o", "observed"), ("M0", "--", "M0 uniform"),
                                         ("M1", ":", "M1 pref. attachment")):
                q = p[p.source == source]
                share = q.nodes / q.nodes.sum()
                ax.plot(q.depth, share, style, color=FAMILY_COLORS[family] if source == "observed" else "0.35",
                        ms=3, label=label)
            ax.set_yscale("log")
            ax.set_title(family)
            ax.set_xlabel("depth")
        axes[0].set_ylabel("share of family models")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Models per depth, observed vs null networks ({version})")
        save_fig(fig, f"depth_profile_{version}", "rq1")
        plt.close(fig)
    print("wrote results/rq1/tree_shape_*.csv, depth_profile.csv, reference_trees.csv and depth_profile_*.png")


if __name__ == "__main__":
    main()
