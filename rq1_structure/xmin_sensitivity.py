"""RQ1 part 1b: how much does the children-count exponent depend on xmin?

degree_fits.py reports two fits per family: "all" (xmin chosen automatically, ends up at 1-5) and "tail"
(xmin searched from 20 children up). This script checks that the split is not an artefact of the cutoff 20:
for every network version and family it fits a discrete power law with xmin FIXED at each value of XMINS
and records alpha with its standard error. If alpha falls steadily as xmin grows, the distribution bends
(as a truncated power law or lognormal would), and the hub exponent below 2 does not hinge on one cutoff.

A fit is kept only when at least MIN_TAIL models lie at or above xmin; smaller tails give unstable alphas.

Run from the repository root:  python rq1_structure/xmin_sensitivity.py
Writes results/rq1/xmin_sensitivity.csv and results/rq1/xmin_sensitivity.png
"""
import warnings

import numpy as np
import pandas as pd
import powerlaw

from load import FAMILY_COLORS, VERSIONS, load_net, save_fig, save_table, use_style
from rq1_metrics import FAMILIES, family_mask, out_degree

XMINS = (1, 2, 5, 10, 20, 50, 100, 200)
MIN_TAIL = 50       # same minimum tail size as the tail fit in degree_fits.py


def sweep(k, xmins=XMINS, min_tail=MIN_TAIL):
    """Power-law alpha of the children counts k (k >= 1) with xmin fixed at each value; tails below min_tail are skipped."""
    rows = []
    for xmin in xmins:
        n_tail = int((k >= xmin).sum())
        if n_tail < min_tail:
            continue
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            fit = powerlaw.Fit(k, discrete=True, xmin=xmin, verbose=False)
            alpha, se = fit.power_law.alpha, fit.power_law.sigma
            R_tpl, p_tpl = fit.distribution_compare("power_law", "truncated_power_law", normalized_ratio=True)
        rows.append({"xmin": xmin, "n_tail": n_tail, "alpha": alpha, "alpha_se": se,
                     "alpha_lo": alpha - 1.96 * se, "alpha_hi": alpha + 1.96 * se,
                     "z_vs_2": (alpha - 2) / se, "R_vs_truncated_power_law": R_tpl, "p_vs_truncated_power_law": p_tpl})
    return rows


def main():
    use_style()
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(1, len(VERSIONS), figsize=(4.2 * len(VERSIONS), 4), sharey=True)
    for ax, version in zip(axes, VERSIONS):
        net = load_net(version)
        k_all = out_degree(net)
        for family in FAMILIES:
            k_fam = k_all[family_mask(net, family)]
            k = k_fam[k_fam > 0]
            fam_rows = [{"version": version, "family": family, **r} for r in sweep(k)]
            rows += fam_rows
            if not fam_rows:
                continue
            df = pd.DataFrame(fam_rows)
            color = FAMILY_COLORS[family]
            ax.plot(df.xmin, df.alpha, "o-", ms=3, lw=1, color=color, label=family)
            ax.fill_between(df.xmin, df.alpha_lo, df.alpha_hi, color=color, alpha=0.15, lw=0)
            print(f"{version:16s} {family:8s} " + "  ".join(f"{r['xmin']}:{r['alpha']:.2f}" for r in fam_rows), flush=True)
        ax.axhline(2, color="grey", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("xmin (children)")
        ax.set_title(version)
    axes[0].set_ylabel("power-law alpha (95% interval)")
    axes[-1].legend(loc="upper right")
    fig.suptitle("Exponent of the children counts against the cutoff xmin; dashed: alpha = 2")
    save_fig(fig, "xmin_sensitivity", "rq1")
    plt.close(fig)

    path = save_table(pd.DataFrame(rows), "xmin_sensitivity", "rq1")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
