"""RQ2 growth-model ladder: our exponent, components and trees beside Wei et al. 2026 and Chen et al. 2026 (MODEL-07; D-14, D-17).

Run:   python rq2_growth/prior_work.py
       No arguments: it always covers the three versions, so no partial table can look final.
Input: the frozen network of each version through load.load_net (the whole network, not only the four families; HFG_DATA replaces data/). The figures of the two
       papers and the exponents that RQ1 committed are constants of this file (WEI, CHEN, RQ1_ALPHA), each with its section or commit; nothing is fetched.
Steps: per version (a) the tail exponent of the children counts with x_min fixed at 5 and 20 (rq2lib.tail_fit, RQ1's method) for the whole network and for the models
       of each family; (b) the connected components, links read without direction; (c) the tree below every model without a parent (rq2lib.root_trees, the clusters
       of Chen et al.); (d) size and rank of the tree of each matched base model.
Output: results/rq2/prior_work.csv, one row per quantity, source, version, population and x_min; value is text: a number, "n/a" (no fit), "not reported" (the paper
       gives no such figure) or "not compared" (it gives a figure whose definition was not matched to ours). numbers_prior_work.csv holds the same values in the
       layout of every numbers file (family = population, series = source), prior_work.md is the note. 8 significant digits, no date or time of the run: a rerun
       gives the same bytes.
Exit codes: 0 done; 1 the frozen data are missing or a base model is not in them; 2 an argument was given.

The text of Chen et al. gives a total and a percentage for its ten largest clusters that disagree with the ten rows of its Table 5: the total is the sum of the first
nine. Neither figure stands in this file or in an output (TABLE5_SUM is the sum of the ten rows). The label of the shared fit is tail_fit.AGREEMENT; when it changes, run this stage again.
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
from scipy.sparse import csgraph  # noqa: E402

import load  # noqa: E402
from rq2lib import groups, note, params, root_trees, tail_fit  # noqa: E402
from rq2lib.numbers import fmt, numbers_frame  # noqa: E402

STAGE = "prior_work"
RQ = "rq2"
OURS, RQ1 = "this study", "RQ1"
WHOLE = "whole network"
XMINS = (tail_fit.XMIN, 20)                    # D-14: the x_min of Wei et al. and the one of the hubs
NOT_REPORTED, NOT_COMPARED, NO_FIT = "not reported", "not compared", "n/a"
SNAPSHOT = "5 November 2026"                   # data/README.md
COLUMNS = ("quantity", "definition", "source", "version", "population", "x_min", "value", "unit", "snapshot", "note")

# ---------------------------------------------------------------- the papers
WEI = {
    "source": "Wei et al. 2026", "snapshot": "3 February 2026", "section": "section 4.1", "url": "https://arxiv.org/abs/2604.11618", "xmin": 5,
    "figures": {"models": 685_139, "links": 682_785, "average_degree": 1.99, "components": 29_362, "largest_component": 299_490, "largest_component_share": 0.4370},
    "fit": {"alpha": 1.92, "goodness_of_fit_d": 0.0198},
}
CHEN = {
    "source": "Chen et al. 2026", "snapshot": "25 June 2025", "section": "section 4.3.1", "url": "https://chenbihuan.github.io/paper/icse26-chen-model-supply-chain.pdf",
    "figures": {"trees": 25_184, "tree_mean": 29, "tree_largest": 32_554, "trees_at_most_5": 20_208, "trees_at_most_5_share": 0.802, "trees_at_most_10": 22_271,
                "trees_at_most_10_share": 0.884, "trees_above_1000": 117},
}
TABLE5_SUM = 182_854    # Chen et al. 2026, Table 5: the sum of its ten rows, the only figure on the ten largest clusters that stands in the note

# RQ1's committed exponents: branch rq1-structure, results/rq1/xmin_sensitivity.csv (whole network of the version, models of the family); tests hold them against tests/fixtures/rq1_alpha.csv
RQ1_COMMIT = "7faadf3"
RQ1_ALPHA = {   # (version, family): ((x_min, models in the tail, alpha, standard error), ...)
    ("full", "Llama"): ((5, 1001, 1.998786938, 0.03156863585), (20, 203, 1.769757197, 0.05402636387)),
    ("full", "Mistral"): ((5, 812, 2.035774745, 0.03634856776), (20, 163, 1.939374883, 0.07357751937)),
    ("full", "Qwen"): ((5, 2035, 1.886670682, 0.01965532104), (20, 505, 1.693774954, 0.03087258025)),
    ("full", "Gemma"): ((5, 633, 1.924198703, 0.03673360061), (20, 142, 1.670370052, 0.05625620505)),
    ("no_swarm", "Llama"): ((5, 1001, 1.998786938, 0.03156863585), (20, 203, 1.769757197, 0.05402636387)),
    ("no_swarm", "Mistral"): ((5, 812, 2.035774745, 0.03634856776), (20, 163, 1.939374883, 0.07357751937)),
    ("no_swarm", "Qwen"): ((5, 2035, 1.893919863, 0.01981601767), (20, 505, 1.711898387, 0.03167906246)),
    ("no_swarm", "Gemma"): ((5, 633, 1.936336116, 0.03721601946), (20, 142, 1.699621505, 0.05871093249)),
    ("quant_collapsed", "Llama"): ((5, 556, 1.89417889, 0.03792163179), (20, 133, 1.705901766, 0.06120944589)),
    ("quant_collapsed", "Mistral"): ((5, 398, 1.889778939, 0.04460058817), (20, 107, 1.96075598, 0.09287978628)),
    ("quant_collapsed", "Qwen"): ((5, 866, 1.685585476, 0.02329714286), (20, 270, 1.522567613, 0.03180245216)),
    ("quant_collapsed", "Gemma"): ((5, 258, 1.693875906, 0.04319882699), (20, 88, 1.590815221, 0.0629811142)),
}

# ---------------------------------------------------------------- the quantities: (name in the note, definition, unit)
QUANTITIES = {
    "alpha": ("alpha", "exponent of a discrete power law fitted to the children counts of at least 1 with x_min fixed", "exponent"),
    "alpha_se": ("standard error of alpha", "standard error of that exponent, (alpha - 1) / sqrt(models in the tail)", "exponent"),
    "alpha_tail": ("models in the tail", "models with at least x_min children; a count equal to x_min is in the tail", "models"),
    "goodness_of_fit_d": ("goodness of fit D", "largest distance between the fitted and the observed distribution of the tail", "distance"),
    "models": ("models", "models of the network", "models"),
    "links": ("links", "parent to child links of the network", "links"),
    "average_degree": ("average degree", "twice the links over the models", "links per model"),
    "components": ("connected components", "groups of models joined by links in either direction; a model without a link is one", "components"),
    "largest_component": ("models in the largest component", "models of the largest connected component", "models"),
    "largest_component_share": ("share of models in the largest component", "models of the largest connected component over all models", "share"),
    "largest_component_share_linked": ("the same share among models with a link", "models of the largest connected component over the models with at least one link", "share"),
    "models_without_link": ("models without a link", "models with neither a parent nor a child", "models"),
    "trees": ("trees", "models without a parent that have a child: each is the root of one tree (a cluster of Chen et al.)", "trees"),
    "tree_mean": ("mean tree size", "models per tree, the root included; a model below two roots counts in both", "models"),
    "tree_largest": ("largest tree", "models of the largest tree, the root included", "models"),
    "trees_at_most_5": ("trees with at most 5 models", "trees with at most 5 models, the root included", "trees"),
    "trees_at_most_5_share": ("share of trees with at most 5 models", "trees with at most 5 models over all trees", "share"),
    "trees_at_most_10": ("trees with at most 10 models", "trees with at most 10 models, the root included", "trees"),
    "trees_at_most_10_share": ("share of trees with at most 10 models", "trees with at most 10 models over all trees", "share"),
    "trees_above_1000": ("trees with more than 1,000 models", "trees with more than 1,000 models, the root included", "trees"),
    "tree_models_summed": ("models summed over the trees", "sum of the tree sizes; a model below two roots counts in both", "models"),
    "tree_models_distinct": ("distinct models in the trees", "models that are in at least one tree", "models"),
    "tree_largest_root": ("root of the largest tree", "id of the root of the largest tree (equal sizes are ordered by id)", "model id"),
    "base_tree_size": ("models in its tree", "models below the matched base model, itself included", "models"),
    "base_tree_rank": ("rank by size", "place of that tree among all trees, largest first, equal sizes by id", "rank"),
    "base_tree_holds_instruct": ("holds its instruct model", "whether the paired instruct model is below the base model", "True or False"),
}
SUMMARY = {"trees": "trees", "tree_mean": "mean", "tree_largest": "largest", "trees_at_most_5": "at_most_5", "trees_at_most_5_share": "share_at_most_5",
           "trees_at_most_10": "at_most_10", "trees_at_most_10_share": "share_at_most_10", "trees_above_1000": "above_1000",
           "tree_models_summed": "models_summed", "tree_models_distinct": "models_distinct"}   # quantity -> key of root_trees.tree_summary
SIZES = ("models", "links", "average_degree")
COMPARED = SIZES + ("components", "largest_component", "largest_component_share") + tuple(CHEN["figures"])   # the rows of the second table


# ---------------------------------------------------------------- the network
def component_rows(net):
    """[(quantity, population, x_min, value)]: size of the network and its connected components, links read without direction."""
    _, label = csgraph.connected_components(root_trees.links_matrix(net), directed=False)
    size, linked = np.bincount(label), root_trees.models_in_trees(net)
    largest = int(size.max())
    values = {"models": net.n_nodes, "links": net.n_edges, "average_degree": 2 * net.n_edges / net.n_nodes, "components": len(size), "largest_component": largest,
              "largest_component_share": largest / net.n_nodes, "largest_component_share_linked": largest / linked if linked else float("nan"),
              "models_without_link": net.n_nodes - linked}
    return [(quantity, WHOLE, "", value) for quantity, value in values.items()]


def tree_rows(net, roots, sizes):
    """[(quantity, population, x_min, value)]: the figures of Chen et al. for our trees, the double counting and the root of the largest tree."""
    got = root_trees.tree_summary(sizes, root_trees.models_in_trees(net))
    return [(quantity, WHOLE, "", got[key]) for quantity, key in SUMMARY.items()] + [("tree_largest_root", WHOLE, "", str(net.ids[roots[0]]) if len(roots) else float("nan"))]


def base_rows(net, roots, sizes):
    """[(quantity, population, x_min, value)]: size and rank of the tree of each matched base model, and whether its instruct model is in it.

    ValueError when a base model is not in the network. A base model that has a parent itself has no rank.
    """
    place = {int(root): i + 1 for i, root in enumerate(roots)}
    graph, out = root_trees.links_matrix(net), []
    for label, base, instruct in groups.BASE_PAIRS:
        below = groups.subtree_mask(net, [base], graph)
        here, there = net.index_of(np.asarray([base, instruct], dtype=object)).tolist()
        population = f"base:{label}"
        out += [("base_tree_size", population, "", int(below.sum())), ("base_tree_rank", population, "", place.get(here, "not a root")),
                ("base_tree_holds_instruct", population, "", bool(there >= 0 and below[there]))]
    return out


def alpha_rows(net):
    """[(quantity, population, x_min, value)]: the fixed-x_min fit on the children counts of the whole network and of the models of each family (RQ1's populations)."""
    counts = np.bincount(net.parent, minlength=net.n_nodes)
    out = []
    for population in (WHOLE,) + tuple(params.FAMILIES):
        mine = counts if population == WHOLE else counts[groups.family_mask(net, population)]
        for x in XMINS:
            out += [(quantity, population, x, value) for quantity, value in zip(("alpha", "alpha_se", "alpha_tail"), tail_fit.tail_alpha(mine, x))]
    return out


# ---------------------------------------------------------------- the table
def _row(quantity, source, version, population, x_min, value, snapshot, text=""):
    _, definition, unit = QUANTITIES[quantity]
    value = NO_FIT if isinstance(value, (float, np.floating)) and np.isnan(value) else fmt(value)
    return dict(zip(COLUMNS, (quantity, definition, source, version, population, str(x_min), value, unit, snapshot, text)))


def our_rows(version, net):
    """The rows of one version: ours, and the exponents that RQ1 committed for the same populations."""
    roots, sizes = root_trees.tree_sizes(net)
    out = []
    for quantity, population, x, value in alpha_rows(net) + component_rows(net) + tree_rows(net, roots, sizes) + base_rows(net, roots, sizes):
        text = ""
        if quantity.startswith("alpha"):
            missing = isinstance(value, float) and np.isnan(value)
            text = f"fewer than {tail_fit.MIN_TAIL} models in the tail: no fit" if missing else f"shared fit: {tail_fit.AGREEMENT}"
        out.append(_row(quantity, OURS, version, population, x, value, SNAPSHOT, text))
    for family in params.FAMILIES:
        for x, n_tail, alpha, se in RQ1_ALPHA[(version, family)]:
            out += [_row(quantity, RQ1, version, family, x, value, SNAPSHOT, f"results/rq1/xmin_sensitivity.csv at commit {RQ1_COMMIT}")
                    for quantity, value in (("alpha", alpha), ("alpha_se", se), ("alpha_tail", n_tail))]
    return out


def paper_rows():
    """The rows of the two papers: the figures they give, and the words for those they do not give or that were not matched."""
    out = []
    for paper in (WEI, CHEN):
        given, x = paper.get("fit", {}), paper.get("xmin", NOT_REPORTED)
        for quantity in ("alpha", "alpha_se", "alpha_tail", "goodness_of_fit_d"):
            text = paper["section"] if quantity in given else ""
            out.append(_row(quantity, paper["source"], "", WHOLE, x, given.get(quantity, NOT_REPORTED), paper["snapshot"], text))
        for quantity in COMPARED:
            known = quantity in paper["figures"]
            value = paper["figures"][quantity] if known else NOT_COMPARED if paper is CHEN and quantity in SIZES else NOT_REPORTED
            out.append(_row(quantity, paper["source"], "", WHOLE, "", value, paper["snapshot"], paper["section"] if known else ""))
    return out


def number_rows(table):
    """The rows of numbers_prior_work.csv: every value of the table (family = population, series = source) and the settings of the run."""
    rows = [(r.version, r.population, r.source, r.quantity + (f"_x{r.x_min}" if r.x_min.isdigit() else ""), r.value) for r in table.itertuples(index=False)]
    return rows + [("", "", "", "fit_label", tail_fit.AGREEMENT), ("", "", "", "min_tail", tail_fit.MIN_TAIL), ("", "", "", "chen_table5_sum", TABLE5_SUM)]


# ---------------------------------------------------------------- the note
def lookup(table):
    """get(quantity, source, version, population, x_min) -> text of a value of the table."""
    values = {(r.quantity, r.source, r.version, r.population, r.x_min): r.value for r in table.itertuples(index=False)}
    return lambda quantity, source=OURS, version="", population=WHOLE, x_min="": values[(quantity, source, version, population, str(x_min))]


def shown(quantity, value, source=OURS):
    """The text of a value in the note: words as they are, counts with separators, shares in percent; a figure of a paper with the digits that the paper gives."""
    if value in (NOT_REPORTED, NOT_COMPARED, NO_FIT) or QUANTITIES[quantity][2] in ("model id", "True or False") or value == "not a root":
        return value
    if QUANTITIES[quantity][2] == "share":
        return format(float(value), ".2%" if quantity.startswith("largest") else ".1%")
    if quantity == "tree_mean" or not value.isdigit():
        own = {"alpha": ".3f", "alpha_se": ".3f", "average_degree": ".2f", "tree_mean": ".1f"}
        return format(float(value), own[quantity] if source in (OURS, RQ1) else "g")
    return note.count(value)


def per_version(get, quantity, population=WHOLE, x_min=""):
    """'1.934 on full, ... and ... on quant_collapsed'."""
    parts = [f"{shown(quantity, get(quantity, OURS, v, population, x_min))} on {v}" for v in load.VERSIONS]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def finding(get):
    """The first paragraph: exponent, largest component and trees beside the paper that reports each."""
    wei, chen = (lambda q, x="": shown(q, get(q, WEI["source"], x_min=x), WEI["source"])), (lambda q: shown(q, get(q, CHEN["source"]), CHEN["source"]))
    return "\n".join([
        f"At x_min = {WEI['xmin']} the tail exponent of our whole network is {per_version(get, 'alpha', x_min=WEI['xmin'])}; Wei et al. report {wei('alpha', WEI['xmin'])} for theirs at the same "
        f"x_min (the fit we use is {tail_fit.AGREEMENT}).",
        f"The largest connected component holds {per_version(get, 'largest_component_share')} of our models, against {wei('largest_component_share')} in Wei et al.",
        f"Chen et al. count {chen('trees')} trees below a root, {chen('trees_at_most_5_share')} of them with at most 5 models, a mean of {chen('tree_mean')} and a largest one of {chen('tree_largest')} models; we "
        f"count {per_version(get, 'trees')}, with at most 5 models {per_version(get, 'trees_at_most_5_share')}, a mean of {per_version(get, 'tree_mean')} and a largest one of "
        f"{per_version(get, 'tree_largest')}.",
        "The three snapshots lie months apart, so a difference can come from growth, from cleaning or from the method."])


def whole_table(get):
    """The markdown table of the exponents of whole networks: the two papers, then ours at both x_min."""
    lines = ["| source | snapshot | version | population | x_min | models in the tail | alpha | standard error |", "|---|---|---|---|---:|---:|---:|---:|"]

    def add(source, snapshot, version, x):
        cells = [shown(q, get(q, source, version, WHOLE, x), source) for q in ("alpha_tail", "alpha", "alpha_se")]
        lines.append(f"| {source} | {snapshot} | {version or '-'} | {WHOLE} | {x} | " + " | ".join(cells) + " |")
    for paper in (WEI, CHEN):
        add(paper["source"], paper["snapshot"], "", paper.get("xmin", NOT_REPORTED))
    for x in XMINS:
        for version in load.VERSIONS:
            add(OURS, SNAPSHOT, version, x)
    return lines


def family_table(get):
    """The markdown table of the exponents of the families: ours beside RQ1's committed value."""
    lines = ["| version | population | x_min | models in the tail | alpha, this study | standard error | alpha, RQ1 |", "|---|---|---:|---:|---:|---:|---:|"]
    for version in load.VERSIONS:
        for family in params.FAMILIES:
            for x in XMINS:
                cells = [shown(q, get(q, source, version, family, x), source) for q, source in (("alpha_tail", OURS), ("alpha", OURS), ("alpha_se", OURS), ("alpha", RQ1))]
                lines.append(f"| {version} | {family} | {x} | " + " | ".join(cells) + " |")
    return lines


def concentration_table(get):
    """The markdown table of network size, components and trees: our three versions and the two papers."""
    lines = [f"| quantity | {' | '.join(load.VERSIONS)} | {WEI['source']} | {CHEN['source']} |", "|---|" + "---:|" * (len(load.VERSIONS) + 2),
             f"| snapshot | {' | '.join([SNAPSHOT] * len(load.VERSIONS))} | {WEI['snapshot']} | {CHEN['snapshot']} |"]
    for quantity in COMPARED:
        cells = [shown(quantity, get(quantity, OURS, v)) for v in load.VERSIONS] + [shown(quantity, get(quantity, p["source"]), p["source"]) for p in (WEI, CHEN)]
        lines.append(f"| {QUANTITIES[quantity][0]} | " + " | ".join(cells) + " |")
    return lines


def base_table(get):
    """The markdown table of the matched base models: size and rank of the tree, and whether the instruct model is in it."""
    lines = ["| version | base model | models in its tree | rank by size | holds its instruct model |", "|---|---|---:|---:|---|"]
    for version in load.VERSIONS:
        for label in params.BASE_LABELS:
            size, rank, holds = (get(q, OURS, version, f"base:{label}") for q in ("base_tree_size", "base_tree_rank", "base_tree_holds_instruct"))
            lines.append(f"| {version} | {label} | {shown('base_tree_size', size)} | {shown('base_tree_rank', rank)} | {'yes' if holds == 'True' else 'no'} |")
    return lines


def render_note(table):
    """The text of prior_work.md (LF line ends, final newline) from the table."""
    get = lookup(table)
    label = f"The fit of our rows is RQ1's method with x_min fixed, as the shared fit of the team **{tail_fit.AGREEMENT}**"
    lines = [finding(get), "",
             "# Our numbers beside Wei et al. 2026 and Chen et al. 2026 (MODEL-07)", "",
             "Generated by `rq2_growth/prior_work.py` from the frozen v1 data; nothing in it depends on when it was made. The figures of the papers are copied from their texts: "
             f"Wei et al. ({WEI['url']}), {WEI['section']}; Chen et al. ({CHEN['url']}), {CHEN['section']}.", "",
             f"\"{NOT_REPORTED}\" means that we found no such figure in the paper. \"{NOT_COMPARED}\" means that the paper states a size of its data, but its definition has not been matched "
             f"to ours, so the figure is not taken over. \"{NO_FIT}\" means that fewer than {tail_fit.MIN_TAIL} models are in the tail, too few for a fit.", "",
             "## Tail exponent", "",
             "Wei et al. draw their links from the child to the parent, so their in-degree is our number of children. Their exponent describes a whole network, so it is compared with the "
             "exponent of our whole network at the same x_min, and never with the exponent of a family or at another x_min. The paper names no fitting library, so the comparison is by method "
             f"and x_min, not by software. It gives a goodness of fit D of {shown('goodness_of_fit_d', get('goodness_of_fit_d', WEI['source'], x_min=WEI['xmin']), WEI['source'])}; we computed none.", "",
             f"Table 1. Tail exponent of whole networks. {label}. The x_min of 20 reads the hubs only.", ""] + whole_table(get)
    lines += ["", f"Table 2. Tail exponent of the four families, a different population from Table 1: the models of one family and all their children. {label}. RQ1's values are the ones it "
              f"committed (`results/rq1/xmin_sensitivity.csv`, commit {RQ1_COMMIT}).", ""] + family_table(get)
    lines += ["", "What popularity alone gives at this network size stands in [alpha_diag.md](alpha_diag.md), with the same real exponents.", "",
              "## Components and trees", "",
              "A tree is what Chen et al. call a cluster: a model without a parent and every model below it. A model below two roots, for example a merge, counts in both trees, as in the paper; "
              "a root without a child is no tree. Trees of equal size are ordered by id. A connected component joins models by links in either direction, so trees that share a model are in one "
              "component.", "",
              "Table 3. Size, connected components and trees of the whole network.", ""] + concentration_table(get)
    lines += ["", f"The double counting in our trees: the sizes add up to {per_version(get, 'tree_models_summed')}, for {per_version(get, 'tree_models_distinct')} distinct models. "
              f"Our network also holds models without any link ({per_version(get, 'models_without_link')}), which count in the models and as components of one; among models with a link the largest "
              f"component holds {per_version(get, 'largest_component_share_linked')}. The root of the largest tree is "
              + "; ".join(f"`{get('tree_largest_root', OURS, v)}` on {v}" for v in load.VERSIONS) + ".", "",
              "How much of the new links goes to one model month by month stands in [condensation.md](condensation.md).", "",
              "## What is left out from Chen et al.", "",
              f"The text of the paper gives a total and a percentage for its ten largest clusters. The ten rows of its Table 5 add up to {TABLE5_SUM:,} models, and the total in the text is another "
              "number, so text and table disagree. The total in the text equals the sum of the first nine rows, so it seems to miss the tenth, and the percentage rests on the same "
              "total. Both are left out here, because they describe nine clusters and not ten.", "",
              "## What can explain a difference", "",
              "The three networks are not the same object, and this comparison cannot separate the reasons:", "",
              f"- growth: the snapshots are of {CHEN['snapshot']} (Chen et al.), {WEI['snapshot']} (Wei et al.) and {SNAPSHOT} (ours), and models are added and deleted every day;",
              "- cleaning: each study repairs and removes links by its own rules (Wei et al. remove links that they call anomalous; ours are in `data/README.md`), and only our `full` version keeps "
              "every model: `no_swarm` leaves out automated adapter uploads and `quant_collapsed` leaves out quantised copies, on purpose, so they hold fewer models and links by construction;",
              "- method: the exponent depends on x_min, the share of the largest component on whether models without a link are counted, and the tree sizes on how models below two roots are "
              "counted.", "",
              "A number close to a paper's therefore does not show that both studies measured the same thing, and a distant one does not show that either is wrong.", "",
              "## The matched base models", "",
              "The tree of each matched base model and its place among all trees of the version. The tree is that of the base model alone; other notes of this project join it with the tree of its "
              "instruct model, which matters where the last column reads no.", "",
              "Table 4. Trees of the matched base models.", ""] + base_table(get)
    lines += ["", "## Run", "", "`python rq2_growth/prior_work.py` (no arguments).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- run
def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    rows = []
    try:
        for version in load.VERSIONS:
            rows += our_rows(version, load.load_net(version))
            print(f"{version}: counted", flush=True)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    table = pd.DataFrame(rows + paper_rows(), columns=list(COLUMNS))
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(table)])
    text = render_note(table)
    print(f"wrote {load.save_table(table, STAGE, RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, f'numbers_{STAGE}', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / f'{STAGE}.md')}")
    print(f"result: {len(table):,} rows, {len(load.VERSIONS)} versions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
