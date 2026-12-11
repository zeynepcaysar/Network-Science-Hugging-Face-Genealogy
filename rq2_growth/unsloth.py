"""RQ2 Unsloth case study: how the list of the 20 models with the most children changes when quantised copies are merged into their
source model, full against quant_collapsed, with the no_swarm list beside them (CASE-01; D-12).

Run:   python rq2_growth/unsloth.py
       (needs results/rq2/params_{full,no_swarm,quant_collapsed}.csv, written by python rq2_growth/kernel_families.py; the plain run
       has no partial mode)
       python rq2_growth/unsloth.py --mirrors   (the third count, below; does not need the params files; --official PATH names another
       frozen official list, for tests)
Input: the frozen network through load.py (HFG_DATA replaces data/): per version the pooled four-family network (the universe of the
       Phase 5 kernel that is quoted beside it, and of every Phase 5 to 7 stage). The primary row of results/rq2/params_{version}.csv
       (pooled, all parents, headline fit, family window) through rq2lib.params.primary_row: a, beta and their 95% intervals are quoted
       as they are, nothing is refitted here (D-12: quoting the committed Phase 5 rows of both versions is how CASE-01's re-estimate of
       the kernel on both versions is met).
Steps: per version the children of every model are counted from the edges (np.bincount of the parent array) and the models are ranked
       by that count, largest first, ties by node index (the position in the sorted id order, so a rerun gives the same list). Rows:
       the top 20 of every version, then each matched base model that is outside it (in_top20 is False), with its rank among all
       models. Per row: the children by edge type (finetune, adapter, quantized, merge, unknown), and the same model's rank and children
       in the other version (quant_collapsed for a full row; full for a no_swarm or quant_collapsed row; empty when the model is not in
       that network, as a quantised copy is not in quant_collapsed). rank_change is the rank in full minus the rank in the version of
       the list for a no_swarm or quant_collapsed row, and the rank in full minus the rank in quant_collapsed for a full row: positive
       means the model stands higher in the second network. Also per version the nodes, the edges, the models of the unsloth account,
       their children and the share of all edges that those children are, and the quoted kernel. The third count that also adds mirrors to
       their original (D-12) is the extra `--mirrors` (below); the plain run does not build it.
Output (results/rq2/, HFG_RESULTS replaces results/): unsloth_top20.csv (COLUMNS), numbers_unsloth.csv, unsloth_top20.png (a slope chart
       of the rank in full against the rank in quant_collapsed with the moved models labelled) and unsloth.md. Written only through
       load.save_table, load.save_fig and note.write_note, after all three networks and the three parameter rows have been read, with
       8 significant digits and no date or time of the run, so a rerun gives the same bytes. The stage never calls os.chdir.
Coverage: three versions; the four matched base models in every version (also outside the top 20).
Mirrors (--mirrors, plan 07-11, D-12 cut list): a labelled third hub count, "third count, mirrors added to their original". Input: the
       same three pooled four-family networks and the mirror_of column of the frozen official list (rq2lib.official.read_official,
       md5-checked, and check_inputs against the data in use). Steps: per version every model with a mirror_of that is in the network
       hands its children to the end of its mirror chain (an original that is itself a mirror is followed to its end; an original that is
       not in the network leaves the mirror as it is); the mirror leaves the list, the sum of children does not change, and the models
       are ranked again by the new count (ties by node index). Rows: the top 20 of every version and each matched base model outside
       it, with the children with and without mirrors, the mirrors added, the rank in the plain count and the change of rank. It is a hub
       table only: no kernel is fitted on a network with mirrors added. Output (results/rq2/): unsloth_mirrors.csv (MIRROR_COLUMNS) and
       unsloth_mirrors.md; the four files of the plain run are not read or written.
Exit codes: 0 done; 1 an input is missing or invalid (nothing is written).
"""
import argparse
import gc
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import groups, note, official, params, turnover  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import number_of  # noqa: E402

STAGE = "unsloth"
RQ = "rq2"
TOP = 20
UNSLOTH_AUTHOR = "unsloth"
TYPES = tuple(load.REL_CODES[:5])  # the five edge types of the loaded networks; "reupload" only exists with aliases
REUPLOAD = load.REL_CODES.index("reupload")
OTHER = {"full": "quant_collapsed", "no_swarm": "full", "quant_collapsed": "full"}  # the version a row's rank_in_other refers to
COLUMNS = (("version", "rank", "id", "author", "children") + TYPES + ("in_top20", "rank_in_other", "rank_change", "other_children")
           + tuple(f"other_{t}" for t in TYPES) + ("is_unsloth", "base"))
TEXT_COLUMNS = ("version", "id", "author", "base")
BOOL_COLUMNS = ("in_top20", "is_unsloth")
INT_COLUMNS = tuple(c for c in COLUMNS if c not in TEXT_COLUMNS + BOOL_COLUMNS)
OUTPUTS = ("unsloth_top20.csv", "numbers_unsloth.csv", "unsloth_top20.png", "unsloth.md")
KERNEL_COLUMNS = ("a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi")
MIRROR_LABEL = "third count, mirrors added to their original"
MIRROR_COLUMNS = ("version", "rank", "id", "author", "children_with_mirrors", "children_own", "mirror_children", "n_mirrors",
                  "children_after_window", "in_top20", "rank_plain", "rank_change", "base")
MIRROR_TEXT_COLUMNS = ("version", "id", "author", "base")
MIRROR_INT_COLUMNS = tuple(c for c in MIRROR_COLUMNS if c not in MIRROR_TEXT_COLUMNS + ("in_top20",))
MIRROR_OUTPUTS = ("unsloth_mirrors.csv", "unsloth_mirrors.md")
MAX_CHAIN = 100  # a mirror chain longer than this is read as a cycle


# ---------------------------------------------------------------- ranking
def hub_order(net):
    """(order, children): the node indices from rank 1 down and the children of every node, counted from the edges; ties by node index."""
    children = np.bincount(net.parent, minlength=net.n_nodes)
    return np.lexsort((np.arange(net.n_nodes), -children)), children


def rel_counts(net, node):
    """The children of one node by edge type: an int array in the order of TYPES. A child through a reupload edge is an error."""
    counts = np.bincount(net.rel[net.parent == node], minlength=len(load.REL_CODES))
    if counts[REUPLOAD]:
        raise ValueError(f"{net.ids[node]} has {int(counts[REUPLOAD])} reupload edges: the case study reads the networks without aliases")
    return counts[:len(TYPES)]


def view_of(net):
    """The ranking of a network: net, order, children and rank (1 for the model with the most children) of every node."""
    order, children = hub_order(net)
    rank = np.empty(net.n_nodes, np.int64)
    rank[order] = np.arange(1, net.n_nodes + 1)
    return {"net": net, "order": order, "children": children, "rank": rank}


def author_of(net, node):
    """The author column of a node, or an empty text for a network without a node table."""
    return "" if net.nodes is None else str(net.nodes["author"].iloc[node])


def row_of(version, view, node, other, top, base):
    """One row of unsloth_top20.csv (a dict in COLUMNS) for a node of the network `view`; other is the view of OTHER[version] or None."""
    net = view["net"]
    ident = str(net.ids[node])
    rank = int(view["rank"][node])
    counts = rel_counts(net, node)
    row = {"version": version, "rank": rank, "id": ident, "author": author_of(net, node), "children": int(view["children"][node]),
           "in_top20": rank <= top, "rank_in_other": None, "rank_change": None, "other_children": None, "base": base}
    row.update({t: int(c) for t, c in zip(TYPES, counts)})
    row.update({f"other_{t}": None for t in TYPES})
    at = -1 if other is None else int(other["net"].index_of(np.array([ident], dtype=object))[0])
    if at >= 0:
        rank_other = int(other["rank"][at])
        row["rank_in_other"] = rank_other
        row["rank_change"] = rank - rank_other if version == "full" else rank_other - rank
        row["other_children"] = int(other["children"][at])
        row.update({f"other_{t}": int(c) for t, c in zip(TYPES, rel_counts(other["net"], at))})
    row["is_unsloth"] = row["author"] == UNSLOTH_AUTHOR
    return row


def hub_rows(nets, top=TOP, bases=None):
    """The rows of unsloth_top20.csv as a typed frame in COLUMNS order, versions in load.VERSIONS order.

    nets maps a version to its Net. Per version: the `top` models with the most children (rank 1 down), then each model of `bases`
    (pairs (label, id); default the four matched base models) that is outside the top, with its rank among all models. A model's
    base column holds its label. A base model that is not in a network raises ValueError naming it.
    """
    bases = tuple((p[0], p[1]) for p in groups.BASE_PAIRS) if bases is None else tuple(bases)
    views = {version: view_of(nets[version]) for version in load.VERSIONS if version in nets}
    rows = []
    for version, view in views.items():
        net = view["net"]
        other = views.get(OTHER[version])
        labels = {}
        for label, ident in bases:
            at = int(net.index_of(np.array([ident], dtype=object))[0])
            if at < 0:
                raise ValueError(f"matched base model {ident!r} is not in the {version} network")
            labels[at] = label
        nodes = [int(i) for i in view["order"][:top]]
        nodes += [at for at in labels if at not in set(nodes)]
        rows += [row_of(version, view, at, other, top, labels.get(at, "")) for at in nodes]
    return typed_rows(rows)


def typed_rows(rows):
    """A frame in COLUMNS order from row dicts: text, bool and Int64 columns (an empty cell is <NA>)."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    for column in BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    for column in INT_COLUMNS:
        frame[column] = pd.array([None if v is None or pd.isna(v) else int(v) for v in frame[column]], dtype="Int64")
    return frame


# ---------------------------------------------------------------- the third count: mirrors added to their original (--mirrors)
def mirror_targets(net, mirror_of):
    """int64 array, one entry per node: the node whose count the children of this node join (itself when it is not a mirror).

    mirror_of is an object array aligned to net.ids that holds the id of the original of a mirror and '' otherwise. A mirror whose
    original is not in the network stays its own target; a chain (an original that is itself a mirror) is followed to its end. A cycle
    (or a chain longer than MAX_CHAIN) is a ValueError.
    """
    mirror_of = np.asarray(mirror_of, dtype=object)
    if len(mirror_of) != net.n_nodes:
        raise ValueError(f"mirror_of has {len(mirror_of)} entries for {net.n_nodes} nodes")
    step = np.arange(net.n_nodes, dtype=np.int64)
    named = np.flatnonzero(mirror_of != "")
    if len(named):
        at = net.index_of(mirror_of[named])
        step[named[at >= 0]] = at[at >= 0]
    end = step
    for _ in range(MAX_CHAIN):
        if (step[end] == end).all():
            return end
        end = step[end]
    cycle = np.flatnonzero(step[end] != end)[:3]
    raise ValueError(f"mirror_of has a cycle or a chain longer than {MAX_CHAIN}, for example at {[str(net.ids[i]) for i in cycle]}")


def mirror_children(net, mirror_of):
    """The children of every node when the children of its mirrors are added: an int array; a mirror holds none, the sum is unchanged."""
    return np.bincount(mirror_targets(net, mirror_of)[net.parent], minlength=net.n_nodes)


def mirror_view(net, mirror_of):
    """The third count of a network: target, kept (not a mirror), own, merged, n_mirrors, rank_plain, rank (0 for a mirror), order, late
    (own children dated after the window of the hub stage) and named (models that the list names as a mirror)."""
    target = mirror_targets(net, mirror_of)
    kept = target == np.arange(net.n_nodes)
    order_plain, own = hub_order(net)
    rank_plain = np.empty(net.n_nodes, np.int64)
    rank_plain[order_plain] = np.arange(1, net.n_nodes + 1)
    merged = np.bincount(target[net.parent], minlength=net.n_nodes)
    order = np.lexsort((np.arange(net.n_nodes), -merged))
    order = order[kept[order]]
    rank = np.zeros(net.n_nodes, np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    late = own - load.outdeg_before(net, window_end_sec())  # own children dated after the window of the hub stage
    return {"net": net, "target": target, "kept": kept, "own": own, "merged": merged, "n_mirrors": np.bincount(target[~kept], minlength=net.n_nodes),
            "rank_plain": rank_plain, "rank": rank, "order": order, "plain_order": order_plain, "late": late,
            "named": int((np.asarray(mirror_of, dtype=object) != "").sum())}


def window_end_sec():
    """The first second after the window of the hub stage (the end of its last month): the children dated from then on are not in hubs.md."""
    return int(load.month_start_sec(int(turnover.window_months()[-1]) + 1))


def mirror_row(version, view, node, top, base):
    """One row of unsloth_mirrors.csv (a dict in MIRROR_COLUMNS) for a node that is not a mirror."""
    net = view["net"]
    own = int(view["own"][node])
    after = int(view["late"][node])
    rank = int(view["rank"][node])
    return {"version": version, "rank": rank, "id": str(net.ids[node]), "author": author_of(net, node), "children_with_mirrors": int(view["merged"][node]),
            "children_own": own, "mirror_children": int(view["merged"][node]) - own, "n_mirrors": int(view["n_mirrors"][node]),
            "children_after_window": after, "in_top20": rank <= top, "rank_plain": int(view["rank_plain"][node]),
            "rank_change": int(view["rank_plain"][node]) - rank, "base": base}


def mirror_frame(rows):
    """A frame in MIRROR_COLUMNS order from row dicts: text, bool and Int64 columns."""
    frame = pd.DataFrame(rows, columns=list(MIRROR_COLUMNS))
    for column in MIRROR_TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    frame["in_top20"] = frame["in_top20"].astype(bool)
    for column in MIRROR_INT_COLUMNS:
        frame[column] = pd.array([int(v) for v in frame[column]], dtype="Int64")
    return frame


def mirror_rows(nets, mirror_of, top=TOP, bases=None):
    """The rows of unsloth_mirrors.csv as a typed frame in MIRROR_COLUMNS order, versions in load.VERSIONS order.

    nets maps a version to its Net and mirror_of a version to its object array (see mirror_targets). Per version: the `top` models
    with the most children under the third count (mirrors left out of the list), then each model of `bases` (pairs (label, id);
    default the four matched base models) that is outside the top, with its rank among the models that are not mirrors. A base model
    that is not in a network, or that is itself a mirror there, raises ValueError naming it.
    """
    bases = tuple((p[0], p[1]) for p in groups.BASE_PAIRS) if bases is None else tuple(bases)
    rows = []
    for version in load.VERSIONS:
        if version not in nets:
            continue
        view = mirror_view(nets[version], mirror_of[version])
        labels = {}
        for label, ident in bases:
            at = int(view["net"].index_of(np.array([ident], dtype=object))[0])
            if at < 0:
                raise ValueError(f"matched base model {ident!r} is not in the {version} network")
            if not view["kept"][at]:
                raise ValueError(f"matched base model {ident!r} is a mirror in the {version} network and would leave the list")
            labels[at] = label
        nodes = [int(i) for i in view["order"][:top]]
        nodes += [at for at in labels if at not in set(nodes)]
        rows += [mirror_row(version, view, at, top, labels.get(at, "")) for at in nodes]
    return mirror_frame(rows)


def mirror_summary(view, top=TOP):
    """Counts of one version for the note: models that name an original, folded mirrors, the children they hand over, the unsloth
    share of both, the models of the plain top list that leave it and the models that enter the top list."""
    net, kept = view["net"], view["kept"]
    moved = ~kept
    mine = np.zeros(net.n_nodes, bool) if net.nodes is None else (net.nodes["author"].to_numpy(object) == UNSLOTH_AUTHOR)
    leaving = [int(i) for i in view["plain_order"][:top] if moved[i]]
    entering = [int(i) for i in view["order"][:top] if view["rank_plain"][i] > top]
    return {"folded": int(moved.sum()), "children_moved": int(view["own"][moved].sum()), "unsloth_folded": int((moved & mine).sum()),
            "unsloth_children_moved": int(view["own"][moved & mine].sum()), "leaving": leaving, "entering": entering}


# ---------------------------------------------------------------- numbers
def version_numbers(net):
    """Nodes, edges, models of the unsloth account, their children and the share of all edges that those children are (NaN, no edges)."""
    children = np.bincount(net.parent, minlength=net.n_nodes)
    mine = np.zeros(net.n_nodes, bool) if net.nodes is None else (net.nodes["author"].to_numpy(object) == UNSLOTH_AUTHOR)
    held = int(children[mine].sum())
    return {"n_nodes": int(net.n_nodes), "n_edges": int(net.n_edges), "unsloth_models": int(mine.sum()), "unsloth_children": held,
            "unsloth_share": held / net.n_edges if net.n_edges else float("nan")}


def pair_table(frame, top=TOP):
    """The models of the top lists of full and quant_collapsed, one dict each, ordered by rank in full then in quant_collapsed.

    Keys: id, rank_full, rank_quant_collapsed (None when the model is not in that network), children_{version} and
    {type}_{version} (None likewise). A model that is in one top list is completed from the other version's row (its other_ columns).
    """
    entries = {}
    for version in ("full", "quant_collapsed"):
        other = OTHER[version]
        for row in frame[(frame["version"] == version) & frame["in_top20"]].to_dict("records"):
            e = entries.setdefault(row["id"], {"id": row["id"], "unsloth": bool(row["is_unsloth"])})
            e[f"rank_{version}"] = int(row["rank"])
            e[f"children_{version}"] = int(row["children"])
            e.update({f"{t}_{version}": int(row[t]) for t in TYPES})
            if not pd.isna(row["rank_in_other"]):
                e.setdefault(f"rank_{other}", int(row["rank_in_other"]))
                e.setdefault(f"children_{other}", int(row["other_children"]))
                for t in TYPES:
                    e.setdefault(f"{t}_{other}", int(row[f"other_{t}"]))
    keys = [f"{name}_{v}" for v in ("full", "quant_collapsed") for name in ("rank", "children") + TYPES]
    out = [{**{k: None for k in keys}, **e} for e in entries.values()]
    out.sort(key=lambda e: (e["rank_full"] if e["rank_full"] is not None else 10 ** 9,
                            e["rank_quant_collapsed"] if e["rank_quant_collapsed"] is not None else 10 ** 9, e["id"]))
    for e in out:
        e["moved"] = e["rank_full"] != e["rank_quant_collapsed"]
        e["in_full"] = e["rank_full"] is not None and e["rank_full"] <= top
        e["in_collapsed"] = e["rank_quant_collapsed"] is not None and e["rank_quant_collapsed"] <= top
    return out


def comparison_numbers(frame, top=TOP):
    """Run-level counts of the two lists: (name, value). Models in both top lists, in only one of them, and how many moved."""
    pairs = pair_table(frame, top)
    both = [e for e in pairs if e["in_full"] and e["in_collapsed"]]
    return [("top20_in_both", len(both)), ("top20_only_full", sum(e["in_full"] and not e["in_collapsed"] for e in pairs)),
            ("top20_only_quant_collapsed", sum(e["in_collapsed"] and not e["in_full"] for e in pairs)),
            ("top20_moved_within_both", sum(e["rank_full"] != e["rank_quant_collapsed"] for e in both)),
            ("top20_models_listed", len(pairs))]


def kernel_numbers(version, row):
    """The quoted kernel of one version: (family, series, name, value) rows from its primary params row."""
    out = [("pooled", "all", f"kernel_{c}", float(row[c])) for c in KERNEL_COLUMNS]
    return out + [("pooled", "all", "kernel_n_hits", int(row["n_hits"])), ("pooled", "all", "kernel_provisional", bool(row["provisional"]))]


def overlap(lo_a, hi_a, lo_b, hi_b):
    """True when the intervals [lo_a, hi_a] and [lo_b, hi_b] share a point, False when they do not, None when a limit is missing (not finite)."""
    if not np.isfinite([lo_a, hi_a, lo_b, hi_b]).all():
        return None
    return bool(lo_a <= hi_b and lo_b <= hi_a)


def overlap_phrase(value):
    """The words of the note for the text of an overlap number: 'True', 'False' or '' (the intervals could not be compared)."""
    if value == "":
        return "cannot be compared (an interval limit is missing)"
    return {"True": "overlap", "False": "do not overlap"}[value]


# ---------------------------------------------------------------- the figure
FIGURE_CAPTION = (
    "The models of the top 20 of full (left) or of quant_collapsed (right), joined by a line: the rank among all models of the pooled "
    "four-family network of each version, ranked by children, ties by node index. A model outside the top 20 of a version stands in the "
    "band below the dotted line, ordered by its rank, with that rank in the label; a model that is not in the network (a quantised copy "
    "in quant_collapsed) stands at the bottom. Orange: models of the unsloth account; blue: other models whose rank changes; grey: "
    "models with the same rank. Labels are shown for the models that move.")
COLORS = {"unsloth": "#E69F00", "moved": "#0072B2", "same": "#999999"}  # Okabe-Ito, colour-blind safe
LABEL_WIDTH = 42


def short(text):
    """A model id cut to LABEL_WIDTH characters (the label is drawn as plain text, never parsed as mathtext, T-07-05)."""
    return text if len(text) <= LABEL_WIDTH else text[:LABEL_WIDTH - 3] + "..."


def slot_positions(ranks, top):
    """{index: y} for the entries of one side: rank <= top at y = rank; outside ones below the band line by rank, absent ones last."""
    y = {}
    outside = sorted((i for i, r in enumerate(ranks) if r is not None and r > top), key=lambda i: (ranks[i], i))
    absent = [i for i, r in enumerate(ranks) if r is None]
    for i, r in enumerate(ranks):
        if r is not None and r <= top:
            y[i] = float(r)
    for j, i in enumerate(outside + absent):
        y[i] = top + 1.5 + j
    return y


def slope_figure(pairs, top=TOP):
    """A slope chart of the rank in full (left) against the rank in quant_collapsed (right) of the models of the two top lists."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    left = slot_positions([e["rank_full"] for e in pairs], top)
    right = slot_positions([e["rank_quant_collapsed"] for e in pairs], top)
    n_below = max(max(left.values(), default=top), max(right.values(), default=top)) - top
    fig, ax = plt.subplots(figsize=(9.5, 0.34 * (top + max(n_below, 1) + 2) + 2.0))
    for i, e in enumerate(pairs):
        kind = "unsloth" if e["unsloth"] else ("moved" if e["moved"] else "same")
        edge_outside = not (e["in_full"] and e["in_collapsed"])
        ax.plot([0, 1], [left[i], right[i]], color=COLORS[kind], linewidth=2.2 if kind == "unsloth" else 1.4, linestyle="--" if edge_outside else "-",
                marker="o", markersize=3.5, zorder=3 if kind != "same" else 2)
        if not e["moved"]:
            continue
        for x, ha, rank, pos in ((-0.03, "right", e["rank_full"], left[i]), (1.03, "left", e["rank_quant_collapsed"], right[i])):
            label = short(e["id"])
            if rank is None:
                label += "  (not in the network)"
            elif rank > top:
                label += f"  (rank {rank:,})"
            ax.text(x, pos, label, ha=ha, va="center", fontsize=6.5, color="black", parse_math=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["full", "quant_collapsed"])
    ax.set_yticks(range(1, top + 1))
    ax.yaxis.set_ticks_position("both")
    ax.tick_params(axis="y", labelleft=True, labelright=True, labelsize=7)
    ax.axhline(top + 0.75, color="black", linestyle=":", linewidth=0.8)
    ax.text(-1.12, top + 0.75, f"outside the top {top} of the version", ha="left", va="bottom", fontsize=6.5, parse_math=False)
    ax.set_xlim(-1.15, 2.15)
    ax.set_ylim(top + max(n_below, 1) + 1.0, 0.4)
    ax.set_ylabel("rank (children, ties by node index)")
    ax.xaxis.set_ticks_position("top")
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([0], [0], color=COLORS["unsloth"], linewidth=2.2, label="unsloth account"),
               Line2D([0], [0], color=COLORS["moved"], linewidth=1.4, label="other model, rank changes"),
               Line2D([0], [0], color=COLORS["same"], linewidth=1.4, label="same rank"),
               Line2D([0], [0], color="black", linewidth=1.2, linestyle="--", label="outside the top 20 of one version")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7, frameon=False)
    fig.text(0.01, 0.005, FIGURE_CAPTION, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.99))
    return fig


# ---------------------------------------------------------------- the generated note
VERSION_SENTENCES = {
    "full": "`full` is the pooled four-family network of the frozen v1 data as it was built: every model and every declared parent edge, "
            "with {n_nodes} models and {n_edges} edges.",
    "no_swarm": "`no_swarm` is `full` without the automated adapter swarms (the models flagged is_swarm), with {n_nodes} models and "
                "{n_edges} edges.",
    "quant_collapsed": "`quant_collapsed` is `full` with the quantised copies (the models flagged is_quant_copy) merged into their source "
                       "model, so that a copy's children are counted at its source, with {n_nodes} models and {n_edges} edges.",
}
WORDING = ("Wording: the note counts the children that the frozen data hold and how the list changes when quantised copies are merged; it does "
           "not say why a model has the children it has.")
MIRROR_TEXT = ("A third count that also adds the mirrors of an official model to their original (D-12) is a possible extra that the "
               "mirror study of Plan 07-11 may add; it is not part of this note, and no network with mirrors added is built here.")


def escape_id(text):
    """A model id as a Markdown code span with the pipe character escaped (ids are uploader-chosen text, T-07-05)."""
    return "`" + str(text).replace("|", "\\|").replace("`", "'") + "`"


def count_or_dash(value):
    """A count with thousands separators, or a dash for a missing value."""
    return "-" if value is None or pd.isna(value) else note.count(value)


def versions_text(numbers, versions):
    """The one-sentence description of each version, with its node and edge counts read from the numbers frame."""
    return [VERSION_SENTENCES[v].format(n_nodes=note.count(number_of(numbers, v, "", "n_nodes")),
                                        n_edges=note.count(number_of(numbers, v, "", "n_edges"))) for v in versions]


def list_table(frame, versions, top):
    """The top lists of all versions side by side: one row per rank, model and children per version."""
    lines = ["| rank | " + " | ".join(f"{v}: model | children" for v in versions) + " |", "|---:|" + "---|---:|" * len(versions)]
    by = {v: {int(r["rank"]): r for r in frame[(frame["version"] == v) & frame["in_top20"]].to_dict("records")} for v in versions}
    for rank in range(1, top + 1):
        cells = [str(rank)]
        for v in versions:
            r = by[v].get(rank)
            cells += ["-", "-"] if r is None else [escape_id(r["id"]) + (" (unsloth)" if r["is_unsloth"] else ""), note.count(r["children"])]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def moved_table(pairs, top):
    """The models whose rank differs between full and quant_collapsed (or that are in one list only), with children by type in both."""
    lines = ["| model | rank in full | rank in quant_collapsed | children | " + " | ".join(TYPES) + " |", "|---|---:|---:|---|" + "---|" * len(TYPES)]
    for e in pairs:
        if not e["moved"]:
            continue
        both = lambda name: f"{count_or_dash(e[name + '_full'])} to {count_or_dash(e[name + '_quant_collapsed'])}"
        lines.append(f"| {escape_id(e['id'])} | {count_or_dash(e['rank_full'])} | {count_or_dash(e['rank_quant_collapsed'])} | {both('children')} | "
                     + " | ".join(both(t) for t in TYPES) + " |")
    return lines


def base_table(frame, versions):
    """The four matched base models: rank among all models and children in every version, and whether they are in its top list."""
    head = ["base model"] + [f"{v}: rank | children | in top list" for v in versions]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|---:|---|" * len(versions)]
    for label in params.BASE_LABELS:
        cells = [label]
        for v in versions:
            r = frame[(frame["version"] == v) & (frame["base"] == label)].iloc[0]
            cells += [note.count(r["rank"]), note.count(r["children"]), "yes" if r["in_top20"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_note(ctx):
    """The note as text (LF line ends, final newline) from ctx: top (the rows of unsloth_top20.csv), numbers (frame of text), versions."""
    frame, numbers, versions, top = ctx["top"], ctx["numbers"], ctx["versions"], ctx["top_n"]
    pairs = pair_table(frame, top)

    def get(version, name, group="", series=""):
        return number_of(numbers, version, group, name, series)

    def kernel(version, name):
        return get(version, f"kernel_{name}", "pooled", "all")

    def interval(version, name):
        return f"{note.g3(kernel(version, name))} [{note.g3(kernel(version, name + '_lo'))}, {note.g3(kernel(version, name + '_hi'))}]"

    both, only_full, only_collapsed = (get("", f"top20_{name}") for name in ("in_both", "only_full", "only_quant_collapsed"))
    lines = ["# Unsloth case study: the hub list with and without quantised copies (CASE-01)", "",
             f"The {top} models with the most children in the pooled four-family network of the `full` version, set against the {top} of "
             f"`quant_collapsed`, where quantised copies are merged into their source model, with the `no_swarm` list beside them. The "
             "figure and every number below are generated by `rq2_growth/unsloth.py` from the frozen v1 data and the committed Phase 5 "
             "parameter files.", "",
             "![Rank in full against rank in quant_collapsed for the models of the two top lists](unsloth_top20.png)", "",
             "## The two versions", ""]
    lines += [f"- {text}" for text in versions_text(numbers, versions)]
    lines += ["", f"Children are the out-degree of a model in the version, counted from its edges; models are ranked by that count, largest "
              f"first, and a tie goes to the model with the lower node index.", "",
              "## The two lists", "",
              f"Of the {note.count(get('', 'top20_models_listed'))} models in the top list of `full` or of `quant_collapsed`, {note.count(both)} "
              f"are in both, {note.count(only_full)} only in the `full` list and {note.count(only_collapsed)} only in the `quant_collapsed` "
              f"list; {note.count(get('', 'top20_moved_within_both'))} of the models in both lists have a different rank. The `no_swarm` list "
              "stands beside them.", ""]
    lines += list_table(frame, versions, top)
    lines += ["", "## Models that move", "",
              "Every model that is in one of the two lists and does not have the same rank in both. A rank beyond the table's top "
              f"{top} is the model's rank among all models of that version; a dash means the model is not in that network. Each count "
              "of children is shown as the number in `full` to the number in `quant_collapsed`.", ""]
    lines += moved_table(pairs, top)
    lines += ["", "## The unsloth account", "",
              f"Children held by the models whose author is `{UNSLOTH_AUTHOR}`, and the share of all edges of the version that they are.", "",
              "| version | models | children | share of all edges | in the top list |", "|---|---:|---:|---:|---:|"]
    for v in versions:
        lines.append(f"| {v} | {note.count(get(v, 'unsloth_models'))} | {note.count(get(v, 'unsloth_children'))} | "
                     f"{note.percent(get(v, 'unsloth_share'))} | {note.count(get(v, 'unsloth_in_top20'))} |")
    lines += ["", "## The four matched base models", "",
              "The rank among all models of each version and the children of the four matched base models, also where a model is outside the "
              f"top {top}.", ""]
    lines += base_table(frame, versions)
    lines += ["", "## The kernel on both versions", "",
              "The attachment kernel of the pooled four families, all parents, headline fit, family window, as Phase 5 estimated it on "
              f"each version's own network: a and beta with their {get('', 'kernel_ci_percent')}% percentile limits of the two-way cluster bootstrap. The values are quoted "
              "from the committed parameter files and nothing is refitted here (D-12).", "",
              "| version | a [lo, hi] | beta [lo, hi] | source |", "|---|---|---|---|"]
    for v in versions:
        lines.append(f"| {v} | {interval(v, 'a')} | {interval(v, 'beta')} | `results/rq2/params_{v}.csv` |")
    lines += ["", f"The intervals of a of `full` and `quant_collapsed` {overlap_phrase(get('', 'kernel_a_intervals_overlap'))}; the intervals of beta "
              f"{overlap_phrase(get('', 'kernel_beta_intervals_overlap'))}.", "",
              MIRROR_TEXT, "",
              "## Coverage", "",
              f"- Versions: {', '.join(versions)}; the universe of each is its pooled four-family network ({', '.join(params.FAMILIES)}).",
              f"- Lists: the top {top} of every version, and the four matched base models in every version whether or not they are in it.",
              "- Ties in a ranking go to the lower node index, so a rerun gives the same list.",
              f"- {WORDING}", "", "## Run", "", "`python rq2_growth/unsloth.py`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the note of the third count
MIRROR_WORDING = ("Wording: the note counts the children that the frozen data hold and how the list changes when mirrors are added to their "
                  "original; it does not say why a model has the children it has.")
WINDOW_TEXT = "October 2026"  # the last month of the window of the hub stage (turnover.LAST_MONTH)


def mirror_details(view, top=TOP):
    """What the note needs of one version beyond the csv: the summary counts and the plain top-list models that leave as mirrors."""
    net = view["net"]
    out = mirror_summary(view, top)
    out["leaving_rows"] = [{"id": str(net.ids[i]), "rank_plain": int(view["rank_plain"][i]), "children": int(view["own"][i]),
                            "original": str(net.ids[view["target"][i]]), "original_rank": int(view["rank"][view["target"][i]]),
                            "original_children": int(view["merged"][view["target"][i]])} for i in out["leaving"]]
    out["n_named"] = view["named"]  # the folded mirrors and those whose original is not in the network
    return out


def mirror_table(frame, version, top):
    """The top list of one version under the third count as Markdown lines."""
    lines = [f"| rank | model | children, {MIRROR_LABEL} | children of its own | mirrors (number) | children of the mirrors | rank in the plain count | change of rank |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in frame[(frame["version"] == version) & frame["in_top20"]].sort_values("rank").to_dict("records"):
        change = int(r["rank_change"])
        lines.append(f"| {r['rank']} | {escape_id(r['id'])}{' (unsloth)' if r['author'] == UNSLOTH_AUTHOR else ''} | {note.count(r['children_with_mirrors'])} | "
                     f"{note.count(r['children_own'])} | {note.count(r['n_mirrors'])} | {note.count(r['mirror_children'])} | "
                     f"{note.count(r['rank_plain'])} | {change:+d} |")
    return lines


def leaving_table(rows):
    """The models of the plain top list that are mirrors, with the original that takes their children."""
    lines = ["| mirror | rank in the plain count | its children | original | rank of the original | children of the original |",
             "|---|---:|---:|---|---:|---:|"]
    for r in sorted(rows, key=lambda r: r["rank_plain"]):
        lines.append(f"| {escape_id(r['id'])} | {note.count(r['rank_plain'])} | {note.count(r['children'])} | {escape_id(r['original'])} | "
                     f"{note.count(r['original_rank'])} | {note.count(r['original_children'])} |")
    return lines


def mirror_base_table(frame, versions):
    """The four matched base models: rank (plain rank), children without and with mirrors and the mirrors added, per version."""
    head = ["base model"] + [f"{v}: rank (plain rank) | children of its own | children with mirrors | mirrors (number)" for v in versions]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---|---:|---:|---:|" * len(versions)]
    for label in params.BASE_LABELS:
        cells = [label]
        for v in versions:
            r = frame[(frame["version"] == v) & (frame["base"] == label)].iloc[0]
            cells += [f"{note.count(r['rank'])} ({note.count(r['rank_plain'])})", note.count(r["children_own"]), note.count(r["children_with_mirrors"]),
                      note.count(r["n_mirrors"])]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_mirror_note(ctx):
    """The note of the third count as text (LF line ends, final newline) from ctx: frame (the rows of unsloth_mirrors.csv), details
    (version -> mirror_details), versions, top_n and md5 (of the frozen official list)."""
    frame, details, versions, top = ctx["frame"], ctx["details"], ctx["versions"], ctx["top_n"]
    full_bases = frame[(frame["version"] == "full") & (frame["base"] != "")].set_index("base")
    example = full_bases.loc["Llama-3.1-8B"]
    lines = ["# Unsloth case study: the hub list with mirrors counted for their original (CASE-01, D-12, cut list)", "",
             f"The {top} models with the most children when the children of every mirror are added to the model it mirrors, on the three "
             f"versions: the **{MIRROR_LABEL}**. It is generated by `rq2_growth/unsloth.py --mirrors` from the frozen v1 data and the frozen "
             f"official list `rq2_growth/external/official_list.csv` (md5 {ctx['md5']}), and it stands beside `unsloth.md`, whose plain count "
             f"and merged quantised copies it does not change.", "",
             "## What is counted", "",
             f"- {MIRROR_LABEL}: a model that the official list names as a mirror of another model (the mirror_of column) hands its children to "
             "that original, a chain of mirrors ends at its last original, and the mirror leaves the list. A mirror whose original is not in "
             "the network of the version stays where it is. The sum of children over all models is the same as in the plain count, and every "
             "model is ranked again by the new count (ties by node index).",
             "- It is a hub table only: no kernel is fitted on a network with mirrors added (deferred), and no row of the Phase 5 kernel changes.",
             "- A mirror is a re-upload that the frozen official list knows (same repo name under another account); re-uploads that the list "
             "does not know stay separate models.",
             f"- Children are counted from the edges of the version, as in `unsloth.md`, so every edge counts; `hubs.md` counts the children "
             f"dated before the end of {WINDOW_TEXT}, the end of its window. For the four matched base models the difference between the two "
             f"counts is the children dated after {WINDOW_TEXT}: Llama-3.1-8B has {note.count(example['children_own'])} children in the network, "
             f"{note.count(example['children_after_window'])} of them dated after {WINDOW_TEXT}, and {note.count(example['children_own'] - example['children_after_window'])} "
             "in `hubs.md`. This note uses the count of `unsloth.md`.", "",
             "## Mirrors in the three versions", "",
             "| version | models that the list names as mirrors | folded into their original | original not in the network | children handed over | "
             "unsloth models folded | their children | models of the plain top list that leave | models that enter the top list |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in versions:
        d = details[v]
        lines.append(f"| {v} | {note.count(d['n_named'])} | {note.count(d['folded'])} | {note.count(d['n_named'] - d['folded'])} | "
                     f"{note.count(d['children_moved'])} | {note.count(d['unsloth_folded'])} | {note.count(d['unsloth_children_moved'])} | "
                     f"{note.count(len(d['leaving']))} | {note.count(len(d['entering']))} |")
    lines += ["", f"## The top {top} with mirrors added", "",
              f"Per version the {top} models with the most children under the {MIRROR_LABEL}. The change of rank is the rank in the plain count "
              "minus the rank here: positive means the model stands higher once the mirrors are added.", ""]
    for v in versions:
        listed = frame[(frame["version"] == v) & frame["in_top20"]]
        moved = int((listed["rank_change"].astype(int) != 0).sum())
        lines += [f"### {v}", "",
                  f"Models whose rank differs from the plain count: {note.count(moved)} of {top}. Models that were outside the plain top {top}: "
                  f"{note.count(len(details[v]['entering']))}. Models of the plain top {top} that are mirrors and leave the list: "
                  f"{note.count(len(details[v]['leaving']))}.", ""]
        lines += mirror_table(frame, v, top)
        if details[v]["leaving_rows"]:
            lines += ["", f"Models of the plain top {top} of `{v}` that leave the list as mirrors:", ""] + leaving_table(details[v]["leaving_rows"])
        lines.append("")
    lines += ["## The four matched base models", "",
              "Rank among the models that are not mirrors (rank in the plain count in brackets), children of the model itself, children with "
              f"its mirrors added and the number of mirrors, also where a model is outside the top {top}.", ""]
    lines += mirror_base_table(frame, versions)
    lines += ["", "## Coverage", "",
              f"- Versions: {', '.join(versions)}; the universe of each is its pooled four-family network ({', '.join(params.FAMILIES)}).",
              f"- Lists: the top {top} of every version, and the four matched base models in every version whether or not they are in it.",
              f"- {MIRROR_WORDING}", "", "## Run", "", "`python rq2_growth/unsloth.py --mirrors`", ""]
    return "\n".join(lines)


def main_mirrors(args):
    """The extra run: read the frozen list and the three networks, then write unsloth_mirrors.csv and unsloth_mirrors.md only."""
    try:
        official_df, md5 = official.read_official(args.official)
        failed = [text for ok, text in official.check_inputs(args.official) if not ok]
        if failed:
            raise ValueError("; ".join(failed))
        nets, flags = {}, {}
        for version in load.VERSIONS:
            nets[version] = load.load_net(version, families=params.FAMILIES)
            flags[version] = groups.official_flags(nets[version], official_df)["mirror_of"]
            print(f"note: {version}: {nets[version].n_nodes:,} nodes, {nets[version].n_edges:,} edges", flush=True)
        frame = mirror_rows(nets, flags, TOP)
        details = {}
        for version in load.VERSIONS:
            view = mirror_view(nets[version], flags[version])
            details[version] = mirror_details(view, TOP)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del nets
    gc.collect()
    print(f"wrote {load.save_table(frame, 'unsloth_mirrors', RQ, float_format=params.FLOAT_FORMAT)}")
    text = render_mirror_note({"frame": frame, "details": details, "versions": list(load.VERSIONS), "top_n": TOP, "md5": md5})
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'unsloth_mirrors.md')}")
    return 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mirrors", action="store_true", help="write the third count (mirrors added to their original) to unsloth_mirrors.csv "
                    "and unsloth_mirrors.md instead of the plain case study; the four files of the plain run are left alone")
    ap.add_argument("--official", default=str(official.OFFICIAL_CSV), help="frozen official list for --mirrors (default: the one of the project)")
    args = ap.parse_args()
    if args.official != str(official.OFFICIAL_CSV) and not args.mirrors:
        ap.error("--official is only read with --mirrors")
    if args.mirrors:
        return main_mirrors(args)

    # (a) the quoted kernel first: a missing or damaged parameter file stops the run before anything is loaded or written
    try:
        kernels = {v: params.primary_row(v) for v in load.VERSIONS}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (b) the three networks, read once each; nothing is written until all of them have been read
    nets = {}
    try:
        for version in load.VERSIONS:
            nets[version] = load.load_net(version, families=params.FAMILIES)
            print(f"note: {version}: {nets[version].n_nodes:,} nodes, {nets[version].n_edges:,} edges", flush=True)
        frame = hub_rows(nets, TOP)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (c) the numbers
    numbers = [("", "", "", name, value) for name, value in (("top", TOP), ("n_bases", len(params.BASE_LABELS)), ("kernel_ci_percent", 95))]
    numbers += [("", "", "", name, value) for name, value in comparison_numbers(frame, TOP)]
    for version in load.VERSIONS:
        numbers += [(version, "", "", name, value) for name, value in version_numbers(nets[version]).items()]
        listed = frame[(frame["version"] == version) & frame["in_top20"]]
        numbers.append((version, "", "", "unsloth_in_top20", int(listed["is_unsloth"].sum())))
        numbers += [(version, family, series, name, value) for family, series, name, value in kernel_numbers(version, kernels[version])]
    full, collapsed = kernels["full"], kernels["quant_collapsed"]
    shared = [overlap(full["a_lo"], full["a_hi"], collapsed["a_lo"], collapsed["a_hi"]),
              overlap(full["beta_lo"], full["beta_hi"], collapsed["beta_lo"], collapsed["beta_hi"])]
    numbers += [("", "", "", name, "" if value is None else value)  # an empty value: the intervals could not be compared
                for name, value in zip(("kernel_a_intervals_overlap", "kernel_beta_intervals_overlap"), shared)]
    del nets
    gc.collect()

    # (d) the tables, the figure and the note
    print(f"wrote {load.save_table(frame, 'unsloth_top20', RQ, float_format=params.FLOAT_FORMAT)}")
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
    print(f"wrote {load.save_table(numbers_df, 'numbers_unsloth', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_fig(slope_figure(pair_table(frame, TOP), TOP), 'unsloth_top20', RQ)}")
    text = render_note({"top": frame, "numbers": numbers_df, "versions": list(load.VERSIONS), "top_n": TOP})
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'unsloth.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
