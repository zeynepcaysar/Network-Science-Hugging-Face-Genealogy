"""RQ2 growth-model ladder, diagnostic 1: can popularity alone look like an exponent of 1.9 at this network size? (MODEL-05; D-14, D-15, D-16, D-17)

Run:   python rq2_growth/alpha_diag.py [--versions full no_swarm quant_collapsed] [--seeds 100] [--max-workers 20] [--status] [--provisional]
       The full run is the three versions with 100 networks per cell. A smaller one grows its networks and writes no table without --provisional; with it every
       row is marked provisional. There is no argument that sets a parameter, a step, a seed range or an x_min.
Input: the replicate files of the rung M1 of rq2_growth/ladder_run.py (data/.cache/ladder, block "ladder"; they are read here and never grown); the frozen
       network through load.py for the real values and for the arrival schedules (HFG_DATA replaces data/); ladder_params.csv for the measured a (at beta 1) and
       numbers_ladder_step.csv for the step, in results/rq2/ (HFG_RESULTS replaces results/); before_correction.csv for the exponents from before the correction.
Steps: per version the pooled four-family network and each family on its own roots and arrivals are grown 100 times under popularity alone (M1, beta 1): with
       the measured a (the networks of the ladder: the answer, D-16) and with a = 1 (block "alpha", seeds 1601 to 1700: the link to RQ1's sim_alpha, which used
       that value). The shared fixed-x_min fit (rq2lib.tail_fit, RQ1's method, D-14) is made on the child counts of every network at x_min 5 and, for the
       hubs, 20, and on the real network: the whole network, the pooled four families, each family and the four matched base models. The simulated values are
       given as median and central 95% beside the real value of the same population. The whole network is the population of Wei et al. 2026 and has a real value
       only. The exponent is a diagnostic (D-15): the table has no fail and no vote.
Output: results/rq2/alpha_diag.csv (version, population, source, x_min, n_networks, alpha = the real value or the median, lo, hi, se of a real value, n_tail =
       models with at least x_min children, the median over the networks for a simulated row, share_at_or_below_real = share of the networks whose exponent is at
       or below the real one, exponent_infinite_tree = 2 + a, provisional), numbers_alpha_diag.csv, alpha_diag.md and alpha_diag.png. 8 significant digits, no
       date or time of the run, replicates read by key in seed order, so the bytes do not depend on --max-workers. --status prints the complete and missing
       networks and grows nothing.
Runtime: 1,500 networks at a = 1. The same cells at the measured a took 3.2 CPU-hours on 20 workers in plan 08-07, about 10 minutes, at up to 0.9 GB per worker.
Exit codes: 0 done; 1 an input or a network of the ladder is missing, or a task failed (finished files stay); 2 a bad argument; 3 --status found networks missing.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ladder_run  # noqa: E402
import ladder_table  # noqa: E402
import load  # noqa: E402
from rq2lib import correction, groups, ladder, ladder_runs, note, params, score_table, tail_fit, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "alpha_diag"
RQ = "rq2"
A_ONE = 1.0                # D-16: a setting of this diagnostic (RQ1's sim_alpha used it), not a measured parameter, so it is not in ladder.py
A_ONE_RUNG = "M1_a1"       # its name in the file names and labels; ladder.settings does not know it
NEAR = 1.9                 # the exponent of the question (MODEL-05); "near" is a 95% band that holds it
XMINS = (tail_fit.XMIN, 20)   # D-14: the x_min of Wei et al. and the one of the hubs
ALPHA_MAX = 3.0            # powerlaw searches a discrete exponent up to 3 and no further
WEI = {"alpha": 1.92, "xmin": 5, "models": 685_139}   # Wei et al. 2026, https://arxiv.org/abs/2604.11618
WHOLE, POOLED = "whole network", "four families pooled"
REAL, MEASURED, A1 = "real", "M1, measured a", "M1, a = 1"
GROUPS = {POOLED: "pooled", **{f: f for f in params.FAMILIES}}   # the populations with networks and their group in the ladder
BASES = tuple(f"base:{label}" for label in params.BASE_LABELS)
POPULATIONS = (WHOLE,) + tuple(GROUPS) + BASES
COLUMNS = ("version", "population", "source", "x_min", "n_networks", "alpha", "lo", "hi", "se", "n_tail", "share_at_or_below_real", "exponent_infinite_tree",
           "provisional")
TEXT = ("version", "population", "source")
COLORS = {MEASURED: ladder_table.RUNG_COLORS["M1"], A1: "#882255"}   # black is the real network


# ---------------------------------------------------------------- the networks
def a_one_spec(version, group):
    """The M1 settings of a group with a = A_ONE under the name M1_a1: what the networks of the block "alpha" are grown from and stamped with."""
    return dict(ladder.settings(version, group, "M1"), rung=A_ONE_RUNG, a=A_ONE, source={"a": f"set to {A_ONE:g} for the diagnostic (D-16), not measured"})


def a_one_tasks(versions, n):
    """One task per version and group for the first n seeds of ladder.ALPHA_SEEDS, at the committed step of the rungs without aging."""
    return [ladder_runs.make_task("alpha", version, group, A_ONE_RUNG, ladder.ALPHA_SEEDS[:n], spec=a_one_spec(version, group),
                                  step=ladder_runs.chosen_step("M1")) for version in versions for group in GROUPS.values()]


def measured_tasks(versions, n):
    """The tasks of the ladder's own M1 networks (measured a); this stage reads their files and never grows them."""
    return ladder_run.tasks_of([(version, group, "M1", seed) for version in versions for group in GROUPS.values() for seed in ladder_run.seeds_of(group, n)])


def collect(tasks):
    """{(version, group): [arrays in seed order]} of tasks whose files are all there; ladder_run.Missing otherwise."""
    out = {}
    for task in tasks:
        nets = [ladder_runs.read_of(task, seed) for seed in task["seeds"]]
        if any(got is None for got in nets):
            raise ladder_run.Missing(f"{sum(got is None for got in nets)} networks are missing or stale: {ladder_runs.key_text(task, task['seeds'])}")
        out[(task["version"], task["group"])] = nets
    return out


# ---------------------------------------------------------------- the real network
def real_hists(version):
    """({population: (k, n)}, {x_min: share of the whole network's tail that lies outside the four families}, {population: number of models})."""
    whole, pooled = load.load_net(version), load.load_net(version, families=params.FAMILIES)
    nets = {WHOLE: whole, POOLED: pooled, **{f: load.load_net(version, families=(f,)) for f in params.FAMILIES}}
    nets.update({f"base:{label}": validation.subnet(pooled, mask) for label, mask in groups.base_masks(pooled).items()})
    counts = validation.child_counts(whole)
    outside = ~pd.Series(whole.ids).isin(pooled.ids).to_numpy()
    shares = {x: float(outside[counts >= x].mean()) if (counts >= x).any() else float("nan") for x in XMINS}
    return {p: validation.degree_hist(validation.child_counts(net)) for p, net in nets.items()}, shares, {p: net.n_nodes for p, net in nets.items()}


# ---------------------------------------------------------------- the rows
def _row(version, population, source, x, provisional, **values):
    row = {name: float("nan") for name in COLUMNS}
    row.update(version=version, population=population, source=source, x_min=x, provisional=bool(provisional), **values)
    return row


def real_row(version, population, hist, x, provisional):
    """The exponent of a real population at one x_min with its standard error; NaN and the tail size when fewer than tail_fit.MIN_TAIL models reach x_min."""
    alpha, se, n_tail = tail_fit.alpha_of_hist(hist, x)
    return _row(version, population, REAL, x, provisional, alpha=alpha, se=se, n_tail=n_tail)


def sim_row(version, population, source, nets, x, real_alpha, a, provisional):
    """(row, counts): median and 95% band of the exponents of the networks of a cell, and how many have no fit or end at the upper end of the search.

    A network without a fit has no exponent: the median, the band and the share are over the others. n_tail is the median tail size of all the networks.
    """
    fits = [tail_fit.alpha_of_hist((got["hist_k"], got["hist_n"]), x) for got in nets]
    alphas, tails = np.array([f[0] for f in fits]), np.array([f[2] for f in fits])
    found = alphas[np.isfinite(alphas)]
    counts = {"without_fit": len(alphas) - len(found), "at_upper_end": int((found >= ALPHA_MAX - 1e-6).sum())}
    row = _row(version, population, source, x, provisional, n_networks=len(nets), n_tail=float(np.median(tails)), exponent_infinite_tree=2 + a)
    if len(found):
        lo, hi = np.percentile(found, validation_rule.BAND)
        row.update(alpha=float(np.median(found)), lo=float(lo), hi=float(hi))
        if np.isfinite(real_alpha):
            row["share_at_or_below_real"] = float((found <= real_alpha).mean())
    return row, counts


def typed_frame(rows):
    """alpha_diag.csv as a typed frame in the order of the rows; every float has 8 digits, so the note and the figure say what the file says."""
    frame = pd.DataFrame([{c: r.get(c) for c in COLUMNS} for r in rows], columns=list(COLUMNS))
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column == "provisional":
            frame[column] = frame[column].astype(bool)
        elif column in ("x_min", "n_networks"):
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def read_table():
    """The table in the results folder with the types of typed_frame."""
    frame = pd.read_csv(load.results_dir(RQ) / "alpha_diag.csv", dtype=str, keep_default_na=False)
    return typed_frame([{c: v == "True" if c == "provisional" else v if c in TEXT else float(v) if v else float("nan") for c, v in r.items()}
                        for r in frame.to_dict("records")])


def rows_of(version, nets, provisional):
    """(table rows, numbers rows) of one version; nets[source][(version, group)] are the replicate arrays in seed order."""
    hists, outside, sizes = real_hists(version)
    a_of = {source: {p: float(a) for p, a in values.items()} for source, values in
            ((MEASURED, {p: ladder.settings(version, g, "M1")["a"] for p, g in GROUPS.items()}), (A1, dict.fromkeys(GROUPS, A_ONE)))}
    rows, numbers = [], []
    for population in POPULATIONS:
        numbers.append((version, population, REAL, "n_models", sizes[population]))
        for x in XMINS:
            real = real_row(version, population, hists[population], x, provisional)
            rows.append(real)
            for source in (MEASURED, A1) if population in GROUPS else ():
                row, counts = sim_row(version, population, source, nets[source][(version, GROUPS[population])], x, real["alpha"], a_of[source][population], provisional)
                rows.append(row)
                numbers += [(version, population, source, f"{name}_xmin{x}", value) for name, value in counts.items()]
        if population in GROUPS:
            numbers += [(version, population, source, "a", a_of[source][population]) for source in (MEASURED, A1)]
            for name in ladder_run.COUNTERS:
                numbers.append((version, population, A1, name, sum(int(got[name]) for got in nets[A1][(version, GROUPS[population])])))
    numbers += [(version, WHOLE, REAL, f"tail_share_outside_families_xmin{x}", outside[x]) for x in XMINS]
    return rows, numbers


# ---------------------------------------------------------------- the answer
def pick(frame, version, population, source, x):
    """One row of the table, None when it is not there."""
    found = frame[(frame["version"] == version) & (frame["population"] == population) & (frame["source"] == source) & (frame["x_min"] == x)]
    return found.iloc[0] if len(found) else None


def side(value, row):
    """Where a value lies against the band of a simulated row: "inside", "above", "below", or "" when there is no value or no band."""
    if not (np.isfinite(value) and np.isfinite(row["lo"])):
        return ""
    return "above" if value > row["hi"] else "below" if value < row["lo"] else "inside"


def models(value):
    """A tail size as text; the median of an even number of networks can end in .5."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"


def band_text(row, value=NEAR):
    """The clause of one version: the band and the median with the tail size, and how the band lies against `value`."""
    at = {"inside": "holds", "above": "lies below", "below": "lies above"}[side(value, row)]   # the value above the band: the band lies below it
    return f"the 95% band {row['lo']:.3f} to {row['hi']:.3f} (median {row['alpha']:.3f}, median tail of {models(row['n_tail'])} models) {at} {value:g}"


def real_text(real, row):
    """How the real value lies against the band of a simulated row."""
    where = side(real["alpha"], row)
    if not where:
        return f"the real network has no fit (tail of {models(real['n_tail'])} models)"
    return f"the real value {real['alpha']:.3f} (tail of {models(real['n_tail'])} models) lies {'inside' if where == 'inside' else where} the band"


def answer(frame, versions):
    """The first paragraph as a list of sentences, every one chosen by the numbers of the table; the first answers MODEL-05 at the measured a."""
    x, pooled = tail_fit.XMIN, f"(x_min {tail_fit.XMIN}, the {POOLED})"

    def clauses(source):
        near, far, text = [], [], []
        for v in versions:
            row, real = pick(frame, v, POOLED, source, x), pick(frame, v, POOLED, REAL, x)
            if not np.isfinite(row["lo"]):
                text.append(f"on {v} no network has a fit (median tail of {models(row['n_tail'])} models, {tail_fit.MIN_TAIL} are needed)")
                continue
            (near if side(NEAR, row) == "inside" else far).append(v)
            text.append(f"on {v} {band_text(row)}, and {real_text(real, row)}")
        return near, far, "; ".join(text)

    near, far, text = clauses(MEASURED)
    where = f"on {ladder_table.names(near or far)}" if near or far else "on any version"
    head = f"{'gives' if near else 'does not give'} an apparent exponent near {NEAR:g} at this network size {where}" + (
        f" but not on {ladder_table.names(far)}" if near and far else "")
    out = [f"On the observed arrivals popularity alone (M1, beta 1) with the measured a {head} {pooled}: {text}."]
    out.append(f"The networks with the measured a are the answer (D-16), and \"near {NEAR:g}\" means that their 95% band holds {NEAR:g}.")
    shifts = []
    for v in versions:
        row = pick(frame, v, POOLED, MEASURED, x)
        if np.isfinite(row["alpha"]):
            gap = row["alpha"] - row["exponent_infinite_tree"]
            shifts.append(f"{abs(gap):.2f} {'below' if gap < 0 else 'above'} the {row['exponent_infinite_tree']:.2f} of {v}")
    if shifts:
        out.append(f"An infinite tree grown by this rule, with one parent per model, has the exponent 2 + a, and the median of the networks lies {ladder_table.names(shifts)}: that is the "
                   "distance between the rule and what this fit reads off networks of this size and these arrivals.")
    out.append(f"With a = 1, which is the link to RQ1's sim_alpha and not the answer, the same fit reads {pooled}: {clauses(A1)[2]}.")
    out.append("The exponent is a diagnostic (D-15) and never a target: no rung is judged by it, a real value inside a band is no support for a rung and one "
               "outside it is no case against one.")
    out.append(f"The shared fit is {tail_fit.AGREEMENT} (D-17).")
    return out


# ---------------------------------------------------------------- the note
def alpha_cell(row):
    """The exponent of a row as text, with its error for a real one, or n/a and the tail size."""
    if not np.isfinite(row["alpha"]):
        return f"n/a (tail of {models(row['n_tail'])}, {tail_fit.MIN_TAIL} are needed)"
    return f"{row['alpha']:.3f}" + (f" (se {row['se']:.3f})" if np.isfinite(row["se"]) else "")


def table_lines(frame, version):
    """The markdown table of one version for the populations that have networks."""
    lines = [f"Table: apparent exponents on {version}; the fit is {tail_fit.AGREEMENT} (D-17), a diagnostic without a fail or a vote. A simulated alpha is the "
             "median of the networks, its tail size the median tail.", "",
             "| population | x_min | source | alpha | 95% band | models in the tail | networks | at or below the real value | 2 + a |", "|---|---:|---|---:|---|---:|---:|---:|---:|"]
    for population in GROUPS:
        for x in XMINS:
            for source in (REAL, MEASURED, A1):
                row = pick(frame, version, population, source, x)
                sim = source != REAL
                band = f"{row['lo']:.3f} to {row['hi']:.3f}" if np.isfinite(row["lo"]) else "n/a" if sim else ""
                share = "" if not sim else "n/a" if pd.isna(row["share_at_or_below_real"]) else f"{row['share_at_or_below_real']:.0%}"
                lines.append(f"| {population} | {x} | {source} | {alpha_cell(row)} | {band} | {models(row['n_tail'])} | {row['n_networks'] if sim else ''} | {share} | "
                             + (f"{row['exponent_infinite_tree']:.2f} |" if sim else "|"))
    return lines + [""]


def real_only_lines(frame, versions, populations, caption, last=()):
    """The markdown table of populations that have real values only; `last` is (header, cell) of a closing column."""
    lines = [f"Table: {caption}; the fit is {tail_fit.AGREEMENT} (D-17).", "",
             "| version | population | x_min | alpha | models in the tail |" + (f" {last[0]} |" if last else ""), "|---|---|---:|---:|---:|" + ("---|" if last else "")]
    for version in versions:
        for population in populations:
            for x in XMINS:
                row = pick(frame, version, population, REAL, x)
                lines.append(f"| {version} | {population.removeprefix('base:')} | {x} | {alpha_cell(row)} | {models(row['n_tail'])} |" + (f" {last[1]} |" if last else ""))
    return lines + [""]


def value_of(numbers, version, population, source, name):
    """One value of the numbers table as a float."""
    found = numbers[(numbers["version"] == version) & (numbers["family"] == population) & (numbers["series"] == source) & (numbers["name"] == name)]["value"]
    if len(found) != 1:
        raise ValueError(f"the numbers table has {len(found)} rows for {version} {population} {source} {name}, expected 1")
    return float(found.iloc[0])


def total(numbers, name, source):
    """{(version, population): count} of the cells where a counter of the numbers table is not 0."""
    mine = numbers[(numbers["name"] == name) & (numbers["series"] == source)]
    return {(r["version"], r["family"]): int(r["value"]) for r in mine.to_dict("records") if int(r["value"])}


def fit_findings(numbers, versions, n):
    """What the fits could not do: networks without a tail of 50 models and fits that end at 3; the fallback counters of the networks grown here."""
    lines = []
    for name, what, none in (("without_fit", f"have no fit, because fewer than {tail_fit.MIN_TAIL} models reach x_min; they are left out of the median and the band",
                              f"Every network has a fit at x_min {XMINS[0]} and at x_min {XMINS[1]}."),
                             ("at_upper_end", f"end at {ALPHA_MAX:g}, the end of the range that powerlaw searches, so a median or a band limit at {ALPHA_MAX:g} means {ALPHA_MAX:g} or more",
                              f"No fit ends at {ALPHA_MAX:g}, the end of the range that powerlaw searches.")):
        cells = [f"{v} {p}, {source}, x_min {x}: {count} of {n}" for source in (MEASURED, A1) for x in XMINS for (v, p), count in total(numbers, f"{name}_xmin{x}", source).items()]
        lines.append(f"- Some networks {what}: " + "; ".join(cells) + "." if cells else f"- {none}")
    counted = {name: sum(total(numbers, name, A1).values()) for name in ladder_run.COUNTERS}
    return lines + [f"- In the {n * len(GROUPS) * len(versions):,} networks with a = 1, {counted['n_fallback_slots']:,} slots took the fallback of load.simulate, "
                    f"{counted['n_m_capped']:,} were capped and {counted['n_edges_short']:,} edges are short. The networks with the measured a are those of "
                    "ladder_table.md, which gives their counts.", ""]


def whole_lines(frame, numbers, versions):
    """The whole network beside Wei et al., and why no simulated network stands beside it."""
    x = WEI["xmin"]
    said = []
    for v in versions:
        row = pick(frame, v, WHOLE, REAL, x)
        said.append(f"{alpha_cell(row)} on {v} with {models(row['n_tail'])} models in the tail")
    outside = [f"{value_of(numbers, v, WHOLE, REAL, f'tail_share_outside_families_xmin{x}'):.0%} on {v}" for v in versions]
    measured_a = "; ".join(f"{v} " + ", ".join(f"{p} {value_of(numbers, v, p, MEASURED, 'a'):.4g}" for p in GROUPS) for v in versions)
    return ["## The whole network and Wei et al.", "",
            f"Wei et al. 2026 report {WEI['alpha']} at x_min {x} on their whole network of {WEI['models']:,} models (arXiv 2604.11618). The like-for-like value is that of our "
            f"{WHOLE}, at x_min {x} with the shared fit: {ladder_table.names(said)}.", "",
            f"It is a real value and no simulated network stands beside it: the networks are grown on the arrivals of the four families, and of the models of the {WHOLE} "
            f"that have {x} or more children, {ladder_table.names(outside)} lie outside the four families. The pooled value is compared with the pooled networks and each "
            "family with its own networks, never across.", ""] + real_only_lines(frame, versions, (WHOLE,), "real exponents of the whole network") + [
            "## The parameter a", "", f"The measured a of each group, fitted with beta held at 1, the beta that M1 grows with (ladder_params.csv; until 2026-12-27 it was the a of the fit with a free beta): {measured_a}. The value a = 1 is a setting of this diagnostic and was not measured.", ""]


def corrected(frame, versions):
    """(lines, sentence) of correction.reading_section for the exponents of M1 at the measured a, with the answer of the first line as it was before."""
    old = correction.read("alpha_diag")
    extra = []
    if old is not None:
        mine = old[(old["group"] == POOLED) & (old["statistic"] == f"alpha_xmin{tail_fit.XMIN}") & old["version"].isin(versions)]
        held = {r["version"]: correction.place(NEAR, r["lo"], r["hi"]) == "inside" for r in mine.to_dict("records")}
        now = {v: side(NEAR, pick(frame, v, POOLED, MEASURED, tail_fit.XMIN)) == "inside" for v in held}
        said = lambda which: f"on {ladder_table.names(v for v, inside in which.items() if inside)}" if any(which.values()) else "on no version"  # noqa: E731
        extra = [f"The answer of the first line, that the 95% band of the {POOLED} at x_min {tail_fit.XMIN} holds {NEAR:g} {said(now)}, "
                 + ("is the same as before." if held == now else f"was another one: before the correction it held {NEAR:g} {said(held)}."),
                 "The a of every group before the correction was that of its headline kernel row, fitted together with a free beta (params_full.csv, params_no_swarm.csv and "
                 "params_quant_collapsed.csv); the present one is under \"The parameter a\"."]
    text = frame.assign(**{c: frame[c].map(lambda v: "" if pd.isna(v) else repr(float(v))) for c in ("alpha", "lo", "hi")}, x_min=frame["x_min"].astype(int).astype(str))
    return correction.reading_section("alpha_diag", correction.alpha_rows(text), {"M1": "M1"}, lambda statistic: f"exponent, x_min {statistic.removeprefix('alpha_xmin')}", extra)


def render_note(frame, numbers, ctx):
    """The text of alpha_diag.md (LF line ends, final newline) from the typed table, the numbers table and ctx: versions, provisional, n_seeds and step."""
    versions, n = ctx["versions"], ctx["n_seeds"]
    first = ["Provisional run: fewer networks or versions than the full run has, so this is not the committed result."] if ctx["provisional"] else []
    section, said = corrected(frame, versions)
    lines = ["\n".join(first + answer(frame, versions) + ([said] if said else [])), "",
             "# The apparent exponent of popularity alone (MODEL-05, a diagnostic)", "",
             f"Popularity alone is the rung M1 of the ladder: a new model links to a model with weight k + a, k being its children so far. {n} networks per version and "
             "population are grown on the observed arrivals (the pooled four-family network, and each family on its own roots and arrivals), once with the measured a and "
             "once with a = 1, and the same fit is made on them and on the real network. Generated by `rq2_growth/alpha_diag.py` from the frozen v1 data; nothing in it "
             "depends on when it was made.", "",
             "## The fit", "",
             f"The fit is RQ1's: a discrete power law on the numbers of children, x_min fixed at {XMINS[0]} (the choice of Wei et al.) and, for the hubs, at {XMINS[1]}, the "
             f"exponent by maximum likelihood (powerlaw). It is made only when at least {tail_fit.MIN_TAIL} models reach x_min; otherwise the cell reads n/a with the size of "
             "the tail. The error (se) of a real value is the standard error of the fit. A band runs from the 2.5 to the 97.5 percentile of the networks. \"At or below the "
             "real value\" is the share of the networks whose exponent is not above the real one.", "",
             "## Results", ""]
    for version in versions:
        lines += [f"### {version}", ""] + table_lines(frame, version)
    lines += section
    lines += whole_lines(frame, numbers, versions)
    lines += ["## The matched base models", "",
              f"Each row is the subtree of a base model and its paired instruct model in the four-family network. The simulated cells read n/a: {score_table.BASE_REASON}.", ""]
    lines += real_only_lines(frame, versions, BASES, "real exponents of the four matched base models", ("simulated", "n/a"))
    lines += ["## Findings of the run", ""] + fit_findings(numbers, versions, n)
    checked = f"; {ctx['checked']}" if ctx["checked"] else ""
    lines += ["## Simulator step", "", f"All networks were grown at the step {ctx['step']:g}, the committed step of the rungs without aging{checked} (ladder_step.md). RQ1's sim_alpha used the "
              f"default step {load.SIM_STEP:g} and its own seeds; tests/test_alpha_real.py sets its committed runs beside the bands with a = 1.", "",
              "## What the bands leave out (D-10)", "", "A band is the spread of the networks of one parameter value; it holds no uncertainty of a.", ""]
    lines += score_table.held_out_section()
    lines += ["## Wording", "", "The note says which exponents this fit reads off networks of a known rule. It does not say why models gain children.", "",
              "## Run", "", "`python rq2_growth/ladder_run.py` (the networks with the measured a), then `python rq2_growth/alpha_diag.py`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the figure
def figure(frame, versions):
    """One column per version, x_min 5 above the hubs: per population the real value with its 95% interval, the bands for both a, and the lines at 2 and 1.92."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(XMINS), len(versions), sharex=True, sharey=True, figsize=(4.6 * len(versions) + 0.8, 8.2), squeeze=False)
    labels = [WHOLE, "four families\npooled"] + list(params.FAMILIES) + list(params.BASE_LABELS)
    for i, x in enumerate(XMINS):
        for j, version in enumerate(versions):
            ax = axes[i][j]
            ax.axhline(2.0, color="#444444", linewidth=1.0, linestyle=":", zorder=1)
            if x == WEI["xmin"]:
                ax.axhline(WEI["alpha"], color="#009E73", linewidth=1.2, linestyle="--", zorder=1)
            for at, population in enumerate(POPULATIONS):
                for source, shift in ((MEASURED, 0.0), (A1, 0.25)):
                    row = pick(frame, version, population, source, x)
                    if row is not None and np.isfinite(row["alpha"]):
                        ax.vlines(at + shift, row["lo"], row["hi"], color=COLORS[source], linewidth=5.0, zorder=2)
                        ax.plot([at + shift], [row["alpha"]], marker="_", markersize=11, markeredgewidth=1.6, color=COLORS[source], zorder=3)
                real = pick(frame, version, population, REAL, x)
                if np.isfinite(real["alpha"]):
                    ax.errorbar([at - 0.25], [real["alpha"]], yerr=1.96 * real["se"], color="black", marker="o", markersize=4.5, linewidth=1.2, zorder=4)
                else:
                    ax.annotate("n/a", (at - 0.25, 0.02), xycoords=("data", "axes fraction"), ha="center", fontsize=8)
            ax.set_xticks(range(len(POPULATIONS)))
            ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
            ax.set_xlim(-0.6, len(POPULATIONS) - 0.4)
            ax.set_title(f"{version} (x_min {x})")
            if j == 0:
                ax.set_ylabel(f"apparent exponent, models with\n{x} or more children")
    handles = [Line2D([], [], color="black", marker="o", markersize=4.5, linewidth=1.2, label="real, 95% interval of the fit")]
    handles += [Line2D([], [], color=COLORS[s], linewidth=5.0, label=f"{s}: median and 95% of the networks") for s in (MEASURED, A1)]
    handles += [Line2D([], [], color="#444444", linestyle=":", linewidth=1.0, label="exponent 2"),
                Line2D([], [], color="#009E73", linestyle="--", linewidth=1.2, label=f"Wei et al. 2026: {WEI['alpha']}, whole network, x_min {WEI['xmin']}")]
    fig.suptitle("Diagnostic, not scored: the apparent exponent of popularity alone (M1) beside the real network")
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.008, f"RQ1's fixed-x_min fit, {tail_fit.AGREEMENT}; the whole network and the base models have real values only; n/a: fewer than {tail_fit.MIN_TAIL} models in the tail",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    return fig


# ---------------------------------------------------------------- the stage
def build_parser():
    """The argument parser: which versions, how many networks and workers; nothing that could move a parameter, a step or an x_min."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=None, help=f"networks per version, population and a, the first N of the seeds (default: all {len(ladder.ALPHA_SEEDS)})")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {ladder_run.MAX_WORKERS})")
    ap.add_argument("--status", action="store_true", help="print the complete and missing networks and grow nothing (exit 0 or 3)")
    ap.add_argument("--provisional", action="store_true", help="write the tables of a run with fewer seeds or versions, every row marked provisional")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    full = len(ladder.ALPHA_SEEDS)
    n_seeds = full if args.seeds is None else args.seeds
    if not 1 <= n_seeds <= full:
        ap.error(f"--seeds must be between 1 and {full}")
    if not 1 <= args.max_workers <= ladder_run.MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {ladder_run.MAX_WORKERS}")
    versions = [v for v in load.VERSIONS if v in args.versions]
    provisional = bool(args.provisional)
    try:
        measured, ones = measured_tasks(versions, n_seeds), a_one_tasks(versions, n_seeds)
        if args.status:
            return ladder_run.status(measured + ones)
        nets = {MEASURED: collect(measured)}   # before anything is grown
    except ladder_run.Missing as e:
        print(f"error: {e}; run rq2_growth/ladder_run.py, then this stage again", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        done = ladder_runs.run(ones, args.max_workers)
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: done, {done['grown']} networks grown, {done['complete']} were complete", flush=True)
    if (n_seeds < full or len(versions) < len(load.VERSIONS)) and not provisional:
        print(f"note: no table written: {n_seeds} of {full} seeds per cell on {len(versions)} of {len(load.VERSIONS)} versions; pass --provisional to write tables "
              "marked provisional", flush=True)
        return 0

    try:
        nets[A1] = collect(ones)
        rows, extra = [], [("", "", "", "provisional", provisional), ("", "", "", "n_seeds", n_seeds), ("", "", "", "seed_first", ladder.ALPHA_SEEDS[0]),
                           ("", "", "", "seed_last", ladder.ALPHA_SEEDS[n_seeds - 1]), ("", "", "", "step", ladder_runs.chosen_step("M1")), ("", "", "", "near", NEAR),
                           ("", "", "", "band_low", validation_rule.BAND[0]), ("", "", "", "band_high", validation_rule.BAND[1]), ("", "", "", "fit_label", tail_fit.AGREEMENT)]
        for version in versions:
            got, numbers = rows_of(version, nets, provisional)
            rows, extra = rows + got, extra + numbers
    except (ladder_run.Missing, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    frame = typed_frame(rows)
    for r in frame.to_dict("records"):
        fields = {"alpha": r["alpha"], "n_tail": r["n_tail"], **({"se": r["se"]} if r["source"] == REAL else
                  {"lo": r["lo"], "hi": r["hi"], "n_networks": int(r["n_networks"]), "share_at_or_below_real": r["share_at_or_below_real"]})}
        extra += [(r["version"], r["population"], r["source"], f"{name}_xmin{r['x_min']}", value) for name, value in fields.items()]
    numbers = numbers_frame([(STAGE, *row) for row in extra])
    text = render_note(frame, numbers, {"versions": versions, "provisional": provisional, "n_seeds": n_seeds, "step": ladder_runs.chosen_step("M1"),
                                       "checked": score_table.checked_on_free()})
    drawn = figure(frame, versions)
    print(f"wrote {load.save_table(frame, 'alpha_diag', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_alpha_diag', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'alpha_diag.md')}")
    print(f"wrote {load.save_fig(drawn, 'alpha_diag', RQ)}")
    print(f"result: {answer(frame, versions)[0]}{' (provisional)' if provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
