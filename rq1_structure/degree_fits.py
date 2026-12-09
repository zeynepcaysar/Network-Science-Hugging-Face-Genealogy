"""RQ1 part 1: how are children counts distributed?

For every network version and family, fits the number of children of models with at least one child
with a discrete power law and compares it with a lognormal, a truncated power law and an exponential by
likelihood ratio (Vuong test). Two fits per family:
  fit = "all":  xmin chosen by the Clauset-Shalizi-Newman method (minimum KS distance) over all k >= 1.
               The many small models dominate this choice, so xmin ends up at 1-5.
  fit = "tail": the same, but xmin searched only from TAIL_MIN children up, i.e. the hubs.
               The tail above ~50 children is visibly heavier than the "all" fit, so both are reported.

Under linear preferential attachment with one parent per model (Price model) the exponent is 2 + a >= 2,
so an alpha below 2 cannot come from linear preferential attachment alone. z_vs_2 and z_vs_wei_1_92 give the
distance of alpha from 2 and from Wei et al.'s 1.92 in standard errors (|z| > 1.96: significant at 5%).

Run from the repository root:  python rq1_structure/degree_fits.py
Writes results/rq1/degree_fits.csv and results/rq1/ccdf_<version>.png
"""
import warnings

import numpy as np
import pandas as pd
import powerlaw

from load import FAMILY_COLORS, VERSIONS, load_net, save_fig, save_table, use_style
from rq1_metrics import FAMILIES, family_mask, out_degree

ALTERNATIVES = ("lognormal", "truncated_power_law", "exponential")
TAIL_MIN = 20       # lowest xmin of the tail fit (children)
TAIL_N = 50         # the tail fit keeps at least this many models above xmin
WEI_ALPHA = 1.92    # exponent of the out-degree distribution reported by Wei et al. (2026) for the whole Hub


def fit_family(k, xmin=None):
    """Power-law fit and comparisons for the children counts k (only k >= 1); xmin = None or a (low, high) search range."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        fit = powerlaw.Fit(k, discrete=True, xmin=xmin, verbose=False)
        row = {"alpha": fit.power_law.alpha, "alpha_se": fit.power_law.sigma, "xmin": int(fit.power_law.xmin),
               "n_tail": int((k >= fit.power_law.xmin).sum()), "ks_distance": fit.power_law.D,
               "lognormal_mu": fit.lognormal.mu, "lognormal_sigma": fit.lognormal.sigma,
               "tpl_alpha": fit.truncated_power_law.alpha, "tpl_lambda": fit.truncated_power_law.Lambda}
        for alt in ALTERNATIVES:
            R, p = fit.distribution_compare("power_law", alt, normalized_ratio=True)
            row[f"R_vs_{alt}"], row[f"p_vs_{alt}"] = R, p
    return row, fit


def preferred(row):
    """Which model the likelihood ratios support at p < 0.1 (R > 0: power law better, R < 0: the alternative)."""
    better = [alt for alt in ALTERNATIVES if row[f"R_vs_{alt}"] < 0 and row[f"p_vs_{alt}"] < 0.1]
    if better:
        return min(better, key=lambda alt: row[f"R_vs_{alt}"])
    if all(row[f"R_vs_{alt}"] > 0 and row[f"p_vs_{alt}"] < 0.1 for alt in ALTERNATIVES):
        return "power_law"
    return "undecided"


def main():
    use_style()
    import matplotlib.pyplot as plt

    rows = []
    for version in VERSIONS:
        net = load_net(version)
        k_all = out_degree(net)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for family in FAMILIES:
            k_fam = k_all[family_mask(net, family)]
            k = k_fam[k_fam > 0]
            x = np.sort(k)
            ccdf = 1 - np.arange(len(x)) / len(x)
            color = FAMILY_COLORS[family]
            fitted = {}
            tail_high = max(TAIL_MIN, int(x[-TAIL_N])) if len(x) >= TAIL_N else TAIL_MIN
            for which, xmin in (("all", None), ("tail", (TAIL_MIN, tail_high))):
                row, _ = fit_family(k, xmin)
                row = {"version": version, "family": family, "fit": which, "nodes": len(k_fam),
                       "nodes_with_children": len(k), "max_children": int(k.max()), **row}
                row["alpha_below_2"] = row["alpha"] < 2
                row["z_vs_2"] = (row["alpha"] - 2) / row["alpha_se"]               # < -1.96: significantly below 2
                row["z_vs_wei_1_92"] = (row["alpha"] - WEI_ALPHA) / row["alpha_se"]
                row["differs_from_wei"] = abs(row["z_vs_wei_1_92"]) > 1.96
                row["preferred_model"] = preferred(row)
                rows.append(row)
                fitted[which] = row
                print(f"{version:16s} {family:8s} {which:4s} alpha={row['alpha']:.3f} (xmin={row['xmin']}, "
                      f"n_tail={row['n_tail']:,}) -> {row['preferred_model']}", flush=True)

            # empirical CCDF of models with >= 1 child, plus both fitted power laws from their xmin
            ax.loglog(x, ccdf, ".", ms=2, color=color,
                      label=f"{family} (alpha {fitted['all']['alpha']:.2f} all, {fitted['tail']['alpha']:.2f} tail)")
            for which, style in (("all", "-"), ("tail", "--")):
                r = fitted[which]
                xs = np.unique(x[x >= r["xmin"]])
                ax.loglog(xs, r["n_tail"] / len(x) * (xs / r["xmin"]) ** (1 - r["alpha"]), style, lw=1, color=color)
        ax.set_xlabel("children k")
        ax.set_ylabel("P(K >= k), models with at least one child")
        ax.set_title(f"Children counts by family ({version}); solid: all, dashed: tail fit")
        ax.legend()
        save_fig(fig, f"ccdf_{version}", "rq1")
        plt.close(fig)

    path = save_table(pd.DataFrame(rows), "degree_fits", "rq1")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
