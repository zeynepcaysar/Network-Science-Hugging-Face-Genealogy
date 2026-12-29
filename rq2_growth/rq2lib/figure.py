"""The Phase 2 pilot figure (D-15) and the Phase 5 families figure: Pi(k)/Pi(1) per degree class with the fitted (k + a)^beta.

The pilot figure is one panel per network version.

One row of panels (full | no_swarm) with a shared y axis, both axes logarithmic. Filled markers are the all-Qwen series, open
markers the community series (official parents removed, D-12); the series that are in the frames are drawn, so the same
function draws the reduced pilot and the full one. The class of k = 0 is a diamond at X0, the left edge of the log axis. Solid
lines are the main fit ((k + a)/(1 + a))^beta of each series, a dotted grey line is linear preferential attachment (beta = 1,
normalised at k = 1), and thin classes (fewer than MIN_PARENTS distinct parents) are not drawn. The footnote carries the naive
CI label, the thin-class rule and the share of edges used per version.

    fig = figure.pilot_figure(bins, params)       # frames as written by pilot_qwen.py
    load.save_fig(fig, "pilot_qwen_pi_k", "rq2")

Columns read: bins version, series, k_lo, k_rep, pi, thin; params version, series, fit, a, a_lo, a_hi, a_at_bound, beta,
beta_lo, beta_hi, share_used. The boolean columns (thin, a_at_bound) may be typed or the text True/False, as a CSV read with
dtype=str holds them (numbers.as_bool); the numeric columns must be numeric.

families_figure (KERN-02, D-01) is a grid of five rows (Llama, Mistral, Qwen, Gemma and pooled) by the network versions, built from
the frames of the kernel_families stage: all-parents series filled and community series open, in the family colour (pooled in grey),
shared axes, a dotted linear-PA reference and the fitted curve of the truncated headline fit. kernel_panel is the drawing of one
series in one panel: non-thin classes as markers, k = 0 as a diamond at X0, thin classes as small open grey markers (they are in
the likelihood and stay in the tables), and the curve when the fit row has a finite beta. pilot_figure keeps its own drawing.

    fig = figure.families_figure(bins, params, versions)     # bins and params frames as written by kernel_families.py
    load.save_fig(fig, "kernel_families_pi_k", "rq2")
"""
import numpy as np

import load
from rq2lib import bins as degree_bins
from rq2lib import kernel
from rq2lib.numbers import as_bool

X0 = 0.5  # x position of the Pi(0) diamond on the log axis (a log axis cannot show k = 0), ticked "0"
SERIES_DRAWN = (("all", "all Qwen", True, 1.8), ("community", "community", False, 1.0))  # series, legend text, filled, line width


def _text(value):
    return format(float(value), ".3g")


def pilot_figure(bins, params, versions=("full", "no_swarm")):
    """Return the figure for the given versions (one panel each); never shows it."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, len(versions), sharey=True, figsize=(9, 4), squeeze=False)
    color = load.FAMILY_COLORS["Qwen"]
    for ax, version in zip(axes[0], versions):
        panel = []  # (series, legend text, filled, line width, drawn rows, fit row)
        for series, text, filled, width in SERIES_DRAWN:
            rows = bins[(bins["version"] == version) & (bins["series"] == series)]
            fit = params[(params["version"] == version) & (params["series"] == series) & (params["fit"] == "all_k")]
            if len(rows) and len(fit):
                panel.append((series, text, filled, width, rows[~as_bool(rows["thin"])], fit.iloc[0]))
        drawn_k = [float(k) for entry in panel for k in entry[4].loc[(entry[4]["k_lo"] >= 1) & (entry[4]["pi"] > 0), "k_rep"]]
        k_top = max(drawn_k + [10.0])
        grid = np.geomspace(1.0, k_top, 120)
        handles = []
        for series, text, filled, width, rows, fit in panel:
            face = color if filled else "none"
            body = rows[(rows["k_lo"] >= 1) & (rows["pi"] > 0)]
            zero = rows[(rows["k_lo"] == 0) & (rows["pi"] > 0)]
            ax.plot(body["k_rep"], body["pi"], linestyle="none", marker="o", color=color, markerfacecolor=face)
            ax.plot([X0] * len(zero), zero["pi"], linestyle="none", marker="D", color=color, markerfacecolor=face)
            a, beta = float(fit["a"]), float(fit["beta"])
            ax.plot(grid, ((grid + a) / (1 + a)) ** beta, linestyle="-", color=color, linewidth=width)
            label = f"{text}: a = {_text(a)}{' (at bound)' if as_bool(fit['a_at_bound']) else ''}, beta = {_text(beta)} " \
                    f"[{_text(fit['beta_lo'])}, {_text(fit['beta_hi'])}]"
            handles.append(Line2D([0], [0], color=color, linewidth=width, marker="o", markerfacecolor=face, label=label))
        ax.plot(grid, grid, linestyle=":", color="grey", linewidth=1.2)
        handles.append(Line2D([0], [0], color="grey", linestyle=":", linewidth=1.2, label="linear PA (beta = 1)"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [10 ** i for i in range(int(np.ceil(np.log10(k_top))) + 1)]
        ax.set_xticks([X0, *ticks])
        ax.set_xticklabels(["0", *[str(t) for t in ticks]])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(X0 / 1.4, k_top * 1.6)
        ax.set_title(version)
        ax.set_xlabel("degree k (children so far)")
        ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)
    axes[0][0].set_ylabel(r"$\Pi(k)\,/\,\Pi(1)$")
    shares = ", ".join(f"{version} {float(params.loc[params['version'] == version, 'share_used'].iloc[0]):.2%}"
                       for version in versions if (params["version"] == version).any())
    fig.text(0.01, 0.01, f"CI: {kernel.CI_LABEL}. Thin classes (fewer than {degree_bins.MIN_PARENTS} distinct parents) are "
             f"not drawn. Edges used: {shares}.", fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# ---------------------------------------------------------------- Phase 5: families figure
FIGURE_GROUPS = ("Llama", "Mistral", "Qwen", "Gemma", "pooled")  # the five rows of families_figure
POOLED_COLOR = "#6E6E6E"
SERIES_STYLE = (("all", True, 1.6, "all parents"), ("community", False, 1.0, "community"))  # series, filled, line width, legend text


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def kernel_panel(ax, bins_rows, fit_row, color, filled, label, width=1.5):
    """Draw one series into ax and return its legend handle (a Line2D).

    bins_rows: the class rows of one (group, series, window) with columns k_lo, k_rep, pi, thin. Non-thin classes with a positive
    Pi are markers (k >= 1 at k_rep, k = 0 as a diamond at X0); thin classes are small open grey markers. fit_row (a mapping with a,
    beta, or None) adds the curve ((k + a)/(1 + a))^beta up to the largest drawn degree when both are finite. The caller sets the
    logarithmic scales and the limits (the x axis is ticked "0" at X0).
    """
    from matplotlib.lines import Line2D

    face = color if filled else "none"
    n = len(bins_rows)
    thin = as_bool(bins_rows["thin"]).to_numpy(bool) if n else np.zeros(0, bool)
    k_lo = bins_rows["k_lo"].astype(float).to_numpy() if n else np.zeros(0)
    k_rep = bins_rows["k_rep"].astype(float).to_numpy() if n else np.zeros(0)
    pi = bins_rows["pi"].astype(float).to_numpy() if n else np.zeros(0)
    ok = np.isfinite(pi) & (pi > 0)
    body, zero = ok & (k_lo >= 1), ok & (k_lo < 1)
    grey = dict(linestyle="none", markersize=2.5, markerfacecolor="none", markeredgecolor="#9A9A9A", markeredgewidth=0.6)
    ax.plot(k_rep[body & thin], pi[body & thin], marker="o", **grey)
    ax.plot([X0] * int((zero & thin).sum()), pi[zero & thin], marker="D", **grey)
    ax.plot(k_rep[body & ~thin], pi[body & ~thin], linestyle="none", marker="o", color=color, markerfacecolor=face)
    ax.plot([X0] * int((zero & ~thin).sum()), pi[zero & ~thin], linestyle="none", marker="D", color=color, markerfacecolor=face)
    drawn = k_rep[body & ~thin]
    if fit_row is not None and _finite(fit_row["a"]) and _finite(fit_row["beta"]) and len(drawn):
        a, beta = float(fit_row["a"]), float(fit_row["beta"])
        grid = np.geomspace(1.0, max(float(drawn.max()), 2.0), 100)
        ax.plot(grid, ((grid + a) / (1 + a)) ** beta, linestyle="-", color=color, linewidth=width)
    return Line2D([0], [0], color=color, linewidth=width, marker="o", markerfacecolor=face, label=label)


def _beta_label(text, fit_row):
    if fit_row is None or not _finite(fit_row["beta"]):
        return f"{text}: no fit"
    limits = f" [{_text(fit_row['beta_lo'])}, {_text(fit_row['beta_hi'])}]" if _finite(fit_row["beta_lo"]) else ""
    return f"{text}: beta = {_text(fit_row['beta'])}{limits}"


def families_figure(bins, params, versions=("full", "no_swarm", "quant_collapsed")):
    """Return the Phase 5 families figure (five rows by the given versions); never shows it.

    bins: frame with version, group, series, window and the class_summary columns; params: the parameter rows. Each panel draws the
    family-window rows of its group; the curve is the truncated headline fit, so the curve and the in-fit points agree.
    """
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(len(FIGURE_GROUPS), len(versions), sharex=True, sharey=True,
                             figsize=(3.6 * len(versions) + 0.6, 2.7 * len(FIGURE_GROUPS)), squeeze=False)
    k_top = 10.0
    for i, group in enumerate(FIGURE_GROUPS):
        color = POOLED_COLOR if group == "pooled" else load.FAMILY_COLORS[group]
        for j, version in enumerate(versions):
            ax = axes[i][j]
            handles = []
            for series, filled, width, text in SERIES_STYLE:
                sel = bins[(bins["version"] == version) & (bins["group"] == group) & (bins["series"] == series)
                           & (bins["window"] == "family")]
                fit = params[(params["version"] == version) & (params["group"] == group) & (params["series"] == series)
                             & (params["fit"] == "headline") & (params["window"] == "family")]
                fit_row = fit.iloc[0] if len(fit) else None
                handles.append(kernel_panel(ax, sel, fit_row, color, filled, _beta_label(text, fit_row), width))
                if len(sel):
                    k_top = max(k_top, float(sel["k_rep"].astype(float).max()))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.legend(handles=handles, loc="upper left", fontsize=6, frameon=False)
            if i == 0:
                ax.set_title(version)
            if j == 0:
                ax.set_ylabel(f"{group}\n" + r"$\Pi(k)\,/\,\Pi(1)$")
            if i == len(FIGURE_GROUPS) - 1:
                ax.set_xlabel("degree k (children so far)")
    ticks = [10 ** n for n in range(int(np.ceil(np.log10(k_top))) + 1)]
    grid = np.geomspace(1.0, k_top, 50)
    for ax in axes.ravel():
        ax.plot(grid, grid, linestyle=":", color="grey", linewidth=1.0)
        ax.set_xticks([X0, *ticks])
        ax.set_xticklabels(["0", *[str(t) for t in ticks]])
        ax.set_xlim(X0 / 1.4, k_top * 1.6)
    fig.legend(handles=[Line2D([0], [0], color="grey", linestyle=":", linewidth=1.0, label="linear PA (beta = 1)")],
               loc="upper right", fontsize=7, frameon=False)
    fig.text(0.01, 0.005, "CI: 95% percentile limits of the two-way cluster bootstrap (parent and uploader). Classes with fewer than "
             f"{degree_bins.MIN_PARENTS} distinct parents are thin: small open grey markers. beta is from the truncated fit "
             "(k <= k_trunc). Filled markers: all parents; open markers: community (official parents removed).",
             fontsize=6, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    return fig
