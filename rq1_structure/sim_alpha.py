"""RQ1 part 1c: does a simulated "rich get richer" family reach the hub exponent of the real one?

Linear preferential attachment with one parent per model (Price model) gives a degree exponent of at least 2.
This script checks that on our own null networks: each family is regrown with rule M1 (weight k + 1) on its own
arrival schedule, exactly as in tree_shape.py, and the children counts of the simulated family are fitted with
the same xmin sweep as the real one (xmin_sensitivity.sweep). If the simulated alphas stay at or above 2 for every
cutoff while the real hub alphas fall below 2, the heavy hub tail is something linear attachment does not produce.

Run from the repository root:  python rq1_structure/sim_alpha.py               (no_swarm, 5 runs)
                                python rq1_structure/sim_alpha.py --runs 2 --versions no_swarm full
Writes results/rq1/sim_alpha.csv (one row per version, family, source, run and xmin; source = observed or M1)
and results/rq1/sim_alpha_<version>.png
"""
import argparse
import time

import numpy as np
import pandas as pd

from load import FAMILY_COLORS, VERSIONS, arrivals_like, load_net, save_fig, save_table, simulate, use_style
from rq1_metrics import FAMILIES, family_mask, out_degree
from xmin_sensitivity import XMINS, sweep

RULE = "M1"


def children(net, family):
    """Children counts (>= 1) of the family's models in a Net, real or simulated."""
    k = out_degree(net)[family_mask(net, family)]
    return k[k > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5, help="simulated families per family and version")
    ap.add_argument("--versions", nargs="+", default=["no_swarm"], choices=VERSIONS)
    args = ap.parse_args()
    use_style()
    import matplotlib.pyplot as plt

    rows = []
    for version in args.versions:
        fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3.6 * len(FAMILIES), 3.6), sharey=True)
        for ax, family in zip(axes, FAMILIES):
            t0 = time.time()
            net = load_net(version, families=[family])
            k = children(net, family)
            obs = pd.DataFrame(sweep(k))
            rows += [{"version": version, "family": family, "source": "observed", "run": -1,
                      "max_children": int(k.max()), **r} for r in obs.to_dict("records")]

            schedule = arrivals_like(net)
            sims = []
            for run in range(args.runs):
                sim = simulate(schedule, rule=RULE, seed=("rq1", "sim_alpha", version, family, RULE, run))
                k_sim = children(sim, family)
                res = pd.DataFrame(sweep(k_sim)).assign(run=run)
                sims.append(res)
                rows += [{"version": version, "family": family, "source": RULE, "run": run,
                          "max_children": int(k_sim.max()), **r} for r in res.drop(columns="run").to_dict("records")]
            sims = pd.concat(sims, ignore_index=True)
            band = sims.groupby("xmin")["alpha"].agg(["mean", "min", "max"]).reindex(XMINS).dropna()

            color = FAMILY_COLORS[family]
            ax.plot(obs.xmin, obs.alpha, "o-", ms=3, lw=1.2, color=color, label="real")
            ax.fill_between(obs.xmin, obs.alpha_lo, obs.alpha_hi, color=color, alpha=0.15, lw=0)
            ax.plot(band.index, band["mean"], "s--", ms=3, lw=1, color="black", label=f"{RULE} (mean)")
            ax.fill_between(band.index, band["min"], band["max"], color="grey", alpha=0.25, lw=0,
                            label=f"{RULE} (min-max of {args.runs} runs)")
            ax.axhline(2, color="grey", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xlabel("xmin (children)")
            ax.set_title(family)
            print(f"{version:16s} {family:8s} real " + " ".join(f"{x}:{a:.2f}" for x, a in zip(obs.xmin, obs.alpha))
                  + f" | {RULE} " + " ".join(f"{x}:{a:.2f}" for x, a in band["mean"].items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        axes[0].set_ylabel("power-law alpha")
        axes[-1].legend(loc="upper right", fontsize=7)
        fig.suptitle(f"Real vs simulated rich-get-richer ({RULE}) families, {version}; dotted: alpha = 2")
        save_fig(fig, f"sim_alpha_{version}", "rq1")
        plt.close(fig)

    lead = ["version", "family", "source", "run", "xmin"]
    df = pd.DataFrame(rows)
    path = save_table(df[lead + [c for c in df.columns if c not in lead]], "sim_alpha", "rq1")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
