"""The release study of the aging phase: which releases are studied, when a release happens, and the share of a family's new
children that goes to a generation against what popularity and age predict (AGE-04; D-10, D-11).

The rule (D-10), fixed in this file and pinned by tests/test_release.py before any share or gap was computed on the real data. A
generation is the set of official models (the frozen list rq2_growth/external/official_list.csv, official True) of one general line
of a family: GENERATIONS is an ordered table of anchored patterns over the repo name without the account, Llama 2, 3, 3.1, 3.2, 3.3
and 4, Qwen 1, 1.5, 2, 2.5, 3, 3.5, 3.6 and 3.8, Gemma 1 to 4, and for Mistral the three 7B versions, Mixtral, Nemo, Small 3 and
Ministral 3. A name that holds one of the words of SPECIALISED (Coder, Math, VL, Vision, Audio, Omni, Embedding, Reranker, Guard,
Image, ASR, TTS, Forced, Next, 3n) is in no generation: the study follows the general line, not the models of one task. A pair of
generations is the successor after its neighbour in the table among those with at least MIN_CHILDREN = 1,000 children on no_swarm (the
out-degree of the generation's models, every dated or undated child), when the successor's event lies at least MIN_MONTHS_APART = 3
calendar months after the neighbour's and at least WINDOW_MONTHS = 6 complete months before the end of the window (LAST_MONTH).
release_pairs applies this to a table of (family, generation, children, event_month).

The frozen list. RELEASE_PAIRS is the result of the rule on the sizes and first-child dates of the frozen data, written down here
before any observed or predicted share, gap or effect was computed. The sizes and dates were looked at while the plan was written; no
share and no gap was. Eleven successors qualify; CONTEXT asks for about 12 and the rule is not bent to reach twelve. A test pins the
list, and the stage's data test checks that the rule applied to the committed generation table gives it again. If the table disagrees
with the list the study stops and reports both: neither the list, nor the rule, nor the window nor the event definition is edited to
match, and a change of mind after results exist is a logged deviation. DETAIL_PAIRS (Llama 3 to 3.1 and Qwen 2 to 2.5) are studied in
detail here; the other nine are on the cut list of D-13 and belong to plan 07-11. BASE_RELEASE names the pair in which each of the four
matched base models is read; for Gemma-2-9B and Mistral-7B only the base rows are computed in this plan.

The event (D-10). The release of a generation is the calendar month (UTC) of the first dated child of one of its models whose author
differs from the publisher account (official.ORG), on every version: the upload date of the model can be days or weeks before the
public launch, and the publisher's own launch uploads do not show that anybody else used the model. event_month gives the month as
months since 1970-01 (None when there is none).

The shares (D-11, second half of this file). A side is a set of models of one family: the older or the newer generation of a pair,
or a matched base model (the base and its paired instruct model, rq2lib.groups.BASE_PAIRS). For a month m, observed is the share of the
family's counted hits (attachments of new children) that go to the side, and predicted is W_side / W_family with
W = sum over the exposure pieces of the models in m of (k + a)^beta x g[age bin] x seconds, from the joint row of the aging parameter
file (the kernel point and the 12-step curve of the same fit). Both the numerator and the denominator contain every dated parent of the
family, so the generations compete with each other and with every other model; the delayed parents (undated, or created after their
first child) are left out of both, as in the fit of the curve, and coverage says what share of the family's hits is left. The gap is
observed minus predicted and the effect at a month is the gap minus the mean gap of the six months before the event (the aged kernel
without fitness leaves a gap for official models before any release). The intervals are percentile limits of the effect over
two-way Poisson weight draws of rq2lib.bootstrap (one weight per parent node and per uploader), with the curve and the kernel held
fixed at the committed point: they say how much the observed counts could move, not how uncertain the curve is. The prediction
conditions on the models' realised child counts and ages; it is what popularity and age give from there on, not a forecast made
before the release, and a gap is a description of what happened in a month, not an explanation of it.

    ids = release.generation_ids(official_df)               # label -> official ids of the generation
    month = release.event_month(net, net.index_of(ids["Llama 3.1"]), official.ORG["Llama"])
    pairs = release.release_pairs(table)                    # must equal release.RELEASE_PAIRS on the committed table
    study = release.study_data(ages, ctx, rep, point, groups.family_mask(net, "Llama"))
    sides = release.sides_for(net, ids, {label: month}, release.DETAIL_PAIRS)
    out = release.run_sides(study, [{"mask": s["mask"], "event_index": i} for s in sides], draws)
"""
import re
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

import load
from rq2lib import events, groups, official

MIN_CHILDREN = 1000        # a generation needs this many children on no_swarm to be in a pair
MIN_MONTHS_APART = 3       # calendar months between the two events of a pair
WINDOW_MONTHS = 6          # months before and after the event; the event needs this many complete months after it
LAST_MONTH = str(np.datetime64(events.WINDOW_END[:7], "M") - np.timedelta64(1, "M"))  # last complete month of the window, "2026-10"

# family, generation, anchored pattern over the repo name without the account; in release order inside a family. Only general lines.
GENERATIONS = (
    ("Llama", "2", r"^Llama-2-"),
    ("Llama", "3", r"^(Meta-)?Llama-3-"),
    ("Llama", "3.1", r"^(Meta-)?Llama-3\.1-"),
    ("Llama", "3.2", r"^(Meta-)?Llama-3\.2-"),
    ("Llama", "3.3", r"^(Meta-)?Llama-3\.3-"),
    ("Llama", "4", r"^Llama-4-"),
    ("Qwen", "1", r"^Qwen-\d+(_\d+)?B(-|$)"),
    ("Qwen", "1.5", r"^Qwen1\.5-"),
    ("Qwen", "2", r"^Qwen2-"),
    ("Qwen", "2.5", r"^Qwen2\.5-"),
    ("Qwen", "3", r"^Qwen3-"),
    ("Qwen", "3.5", r"^Qwen3\.5-"),
    ("Qwen", "3.6", r"^Qwen3\.6-"),
    ("Qwen", "3.8", r"^Qwen3\.8-"),
    ("Gemma", "1", r"^gemma-(1\.1-)?(2b|7b)(-|$)"),
    ("Gemma", "2", r"^gemma-2-"),
    ("Gemma", "3", r"^gemma-3-"),
    ("Gemma", "4", r"^gemma-4-"),
    ("Mistral", "7B v0.1", r"^Mistral-7B-(Instruct-)?v0\.1$"),
    ("Mistral", "7B v0.2", r"^Mistral-7B-(Instruct-)?v0\.2$"),
    ("Mistral", "7B v0.3", r"^Mistral-7B-(Instruct-)?v0\.3$"),
    ("Mistral", "Mixtral", r"^Mixtral-"),
    ("Mistral", "Nemo", r"^Mistral-Nemo-"),
    ("Mistral", "Small 3", r"^Mistral-Small-(24B-|3\.\d-)"),
    ("Mistral", "Ministral 3", r"^Ministral-3-"),
)
SPECIALISED = re.compile(r"Coder|Math|VL|Vision|Audio|Omni|Embedding|Reranker|Guard|Image|ASR|TTS|Forced|Next|3n")

# D-10: the releases that the rule gives on the frozen data, as (family, older generation label, newer generation label)
RELEASE_PAIRS = (
    ("Llama", "Llama 2", "Llama 3"), ("Llama", "Llama 3", "Llama 3.1"),
    ("Qwen", "Qwen 1.5", "Qwen 2"), ("Qwen", "Qwen 2", "Qwen 2.5"), ("Qwen", "Qwen 2.5", "Qwen 3"), ("Qwen", "Qwen 3", "Qwen 3.5"),
    ("Gemma", "Gemma 1", "Gemma 2"), ("Gemma", "Gemma 2", "Gemma 3"), ("Gemma", "Gemma 3", "Gemma 4"),
    ("Mistral", "Mistral 7B v0.1", "Mistral 7B v0.2"), ("Mistral", "Mistral 7B v0.2", "Mistral 7B v0.3"),
)
DETAIL_PAIRS = (RELEASE_PAIRS[1], RELEASE_PAIRS[3])  # Llama 3 to 3.1 and Qwen 2 to 2.5, studied in detail by plan 07-06
# the pair in which each matched base model is read (a BASE_PAIRS label of rq2lib.groups): the base and its paired instruct model
BASE_RELEASE = (
    ("Llama-3.1-8B", RELEASE_PAIRS[1]), ("Qwen2.5-7B", RELEASE_PAIRS[3]), ("Gemma-2-9B", RELEASE_PAIRS[6]), ("Mistral-7B", RELEASE_PAIRS[9]),
)
TABLE_COLUMNS = ("family", "generation", "children", "event_month")


# ---------------------------------------------------------------- names and months
def label_of(family, generation):
    """The full label of a generation, "Llama 3.1" or "Mistral 7B v0.2"."""
    return f"{family} {generation}"


def generation_of(name):
    """The generation label of a repo name without the account, or None (a specialised name, or one of no general line)."""
    if SPECIALISED.search(name):
        return None
    for family, generation, pattern in GENERATIONS:
        if re.search(pattern, name):
            return label_of(family, generation)
    return None


def pair_name(pair):
    """Short text of a pair, "Llama 3 to 3.1": the older label, then the newer generation without the family."""
    family, old, new = pair
    return f"{old} to {new[len(family) + 1:]}"


def month_index(text):
    """Months since 1970-01 of a 'YYYY-MM' text (the unit of load.month_of)."""
    return int(np.datetime64(text, "M").astype(np.int64))


def month_text(month):
    """'YYYY-MM' of a month index (months since 1970-01)."""
    return str(np.datetime64(int(month), "M"))


def publisher_of(family):
    """The publisher account of a family (rq2lib.official.ORG)."""
    return official.ORG[family]


# ---------------------------------------------------------------- generations of a net
def generation_ids(official_df):
    """{label: sorted official ids of the generation} from the frozen list, in GENERATIONS order; no key for an empty generation.

    Only rows with official True count, and a name must belong to the generation of its own family: a community upload with a
    general name is not a model of the generation, and nor is an official model of another family.
    """
    rows = official_df[official_df["official"].astype(bool)]
    found = {}
    for node_id, family in zip(rows["id"], rows["family"]):
        label = generation_of(str(node_id).split("/", 1)[-1])
        if label is not None and label.split(" ", 1)[0] == family:
            found.setdefault(label, []).append(str(node_id))
    return {label_of(f, g): sorted(found[label_of(f, g)]) for f, g, _ in GENERATIONS if label_of(f, g) in found}


def event_month(net, nodes, publisher):
    """Month index of the first dated child of the nodes whose author is not the publisher account, or None (D-10).

    nodes are node indices of net (a generation), publisher the account text of the family (official.ORG). A child without a date
    cannot start the event, and a child of the publisher's own account does not either.
    """
    nodes = np.asarray(nodes, np.int64)
    if len(nodes) == 0 or net.n_edges == 0 or net.nodes is None:
        return None
    in_generation = np.zeros(net.n_nodes, bool)
    in_generation[nodes] = True
    author = net.nodes["author"].to_numpy(object)
    outside = in_generation[net.parent] & (net.t != load.NO_TIME) & (author[net.child] != publisher)
    if not outside.any():
        return None
    return int(load.month_of(int(net.t[outside].min())))


def release_pairs(table, last_month=LAST_MONTH):
    """The pairs of the rule (D-10) on a table of generations, in GENERATIONS order: a list of (family, older label, newer label).

    table has the columns TABLE_COLUMNS: generation is the full label, children the number of children on no_swarm, event_month the
    'YYYY-MM' text of event_month (empty when there is none). Generations with fewer than MIN_CHILDREN children or without an event
    are not in a pair; each remaining generation is paired with the one before it in the table, and the pair is kept when the two
    events are at least MIN_MONTHS_APART months apart and the newer event is at least WINDOW_MONTHS before last_month.
    """
    frame = pd.DataFrame(table)
    missing = [c for c in TABLE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"the generation table needs the columns {list(TABLE_COLUMNS)}, missing {missing}")
    rows = {str(r["generation"]): r for _, r in frame.iterrows()}
    last = month_index(last_month)
    pairs = []
    for family in dict.fromkeys(f for f, _, _ in GENERATIONS):
        kept = []
        for f, g, _ in GENERATIONS:
            label = label_of(f, g)
            row = rows.get(label)
            if f != family or row is None or int(row["children"]) < MIN_CHILDREN or str(row["event_month"]) in ("", "nan"):
                continue
            kept.append((label, month_index(str(row["event_month"]))))
        for (old, old_month), (new, new_month) in zip(kept[:-1], kept[1:]):
            if new_month - old_month >= MIN_MONTHS_APART and new_month + WINDOW_MONTHS <= last:
                pairs.append((family, old, new))
    return pairs


# ---------------------------------------------------------------- generation table of a version
def generation_rows(net, ids_by_label, version):
    """One dict per generation of GENERATIONS for one version (release_generations.csv): version, family, generation, n_models, children, event_month, qualifies.

    n_models counts the generation's models that are in the net, children the out-degree of those models (every edge, dated or
    not), event_month the 'YYYY-MM' of event_month (empty when there is none) and qualifies whether children reaches MIN_CHILDREN.
    Rows of a generation without models are there with zeros, so the table has the same rows on every version.
    """
    degree = np.bincount(net.parent, minlength=net.n_nodes)
    rows = []
    for family, generation, _ in GENERATIONS:
        label = label_of(family, generation)
        nodes = net.index_of(np.asarray(ids_by_label.get(label, []), dtype=object))
        nodes = nodes[nodes >= 0]
        children = int(degree[nodes].sum())
        month = event_month(net, nodes, publisher_of(family))
        rows.append({"version": version, "family": family, "generation": label, "n_models": int(len(nodes)), "children": children,
                     "event_month": "" if month is None else month_text(month), "qualifies": bool(children >= MIN_CHILDREN)})
    return rows


# ---------------------------------------------------------------- shares (D-11)
REL_MONTHS = np.arange(-WINDOW_MONTHS, WINDOW_MONTHS + 1)  # months relative to the event, -6 .. +6
N_REL = len(REL_MONTHS)


def study_data(ages, ctx, rep, point, in_family):
    """The family's part of the study as plain arrays: the weight of every (node, month) and the counted hits.

    ages is rq2lib.agekernel.age_pieces of the net (the pieces split at the 12 age edges of the aging file), ctx the bootstrap
    context built on them, rep the replay (rep["delayed"] marks the parents that are left out), point a dict with a, beta and spec
    (rq2lib.aging_sim.aging_point: the plain ("piecewise", edges, values) tuple whose values are the aging factors of the age
    bins), in_family a bool per node. A piece of a dated family node weighs (k + a)^beta x g[age bin] x seconds. Keys: n_nodes,
    n_months, months (month index of every calendar month of the window), node, month and w (per piece), hit_parent, hit_month
    and hit_uploader (per counted hit on a dated family parent) and hits_all (counted hits of every family parent per month,
    delayed ones included).
    """
    values = np.asarray(point["spec"][2], np.float64)
    if len(values) != int(ages["n_bins"]):
        raise ValueError(f"the aging curve has {len(values)} values, the age pieces {int(ages['n_bins'])} bins")
    n_months = len(ages["calendar_months"])
    in_family = np.asarray(in_family, bool)
    dated = ~np.asarray(rep["delayed"], bool)
    node = np.asarray(ages["node"], np.int64)
    keep = in_family[node] & dated[node]
    k = np.asarray(ages["k"], np.float64)[keep]
    w = (np.exp(float(point["beta"]) * np.log(k + float(point["a"]))) * values[np.asarray(ages["age_bin"], np.int64)[keep]]
         * np.asarray(ages["seconds"], np.float64)[keep])
    hit_parent = np.asarray(ctx["hit_parent"], np.int64)
    hit_month = np.asarray(ages["hit_calendar_month"], np.int64)
    in_family_hit = in_family[hit_parent]
    dated_hit = in_family_hit & dated[hit_parent]
    return {"n_nodes": int(ctx["n_nodes"]), "n_months": n_months, "months": np.asarray(ages["calendar_months"], np.int64),
            "node": node[keep], "month": np.asarray(ages["calendar_month"], np.int64)[keep], "w": w,
            "hit_parent": hit_parent[dated_hit], "hit_month": hit_month[dated_hit],
            "hit_uploader": np.asarray(ctx["hit_uploader"], np.int64)[dated_hit],
            "hits_all": np.bincount(hit_month[in_family_hit], minlength=n_months).astype(np.float64)}


def monthly(study, mask):
    """(hits, weight) per month of the models in mask (a bool per node): the counted hits on them and the sum of their piece weights."""
    mask = np.asarray(mask, bool)
    n = study["n_months"]
    in_pieces, in_hits = mask[study["node"]], mask[study["hit_parent"]]
    return (np.bincount(study["hit_month"][in_hits], minlength=n).astype(np.float64),
            np.bincount(study["month"][in_pieces], weights=study["w"][in_pieces], minlength=n))


def _share(part, total):
    """part / total per month, NaN where the total is 0."""
    part, total = np.asarray(part, np.float64), np.asarray(total, np.float64)
    return np.divide(part, total, out=np.full(len(total), np.nan), where=total > 0)


def point_series(study, mask):
    """The monthly series of a side: observed, predicted, gap (observed - predicted), n_hits (hits on the side), n_hits_family and coverage.

    observed is the side's share of the family's dated counted hits, predicted its share of the family's weight; both are NaN in a
    month where the family has no hit or no exposure. coverage is the dated share of the family's counted hits (NaN without any).
    """
    h_side, w_side = monthly(study, mask)
    h_family, w_family = monthly(study, np.ones(study["n_nodes"], bool))
    observed, predicted = _share(h_side, h_family), _share(w_side, w_family)
    return {"observed": observed, "predicted": predicted, "gap": observed - predicted, "n_hits": h_side, "n_hits_family": h_family,
            "coverage": _share(h_family, study["hits_all"])}


def rel_slice(values, event_index):
    """The 13 months -6 .. +6 around the calendar index event_index of a monthly series; NaN for a month outside the series."""
    values = np.asarray(values, np.float64)
    out = np.full(N_REL, np.nan)
    index = int(event_index) + REL_MONTHS
    inside = (index >= 0) & (index < len(values))
    out[inside] = values[index[inside]]
    return out


def relative_effect(gap):
    """The gap of the 13 months minus the mean gap of the first 6 (the months before the event); all NaN when none of them has a gap."""
    gap = np.asarray(gap, np.float64)
    before = gap[:WINDOW_MONTHS]
    finite = before[np.isfinite(before)]
    return gap - (float(finite.mean()) if len(finite) else float("nan"))


def _limits(values):
    """(2.5%, 97.5%) percentiles of the finite values along axis 0 by linear interpolation; NaN where a column has no finite value."""
    values = np.asarray(values, np.float64)
    if values.shape[0] == 0:
        return np.full(values.shape[1:], np.nan), np.full(values.shape[1:], np.nan)
    finite = np.where(np.isfinite(values), values, np.nan)
    with warnings.catch_warnings():  # an all-NaN column has no limits: NaN, no warning
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(finite, [2.5, 97.5], axis=0, method="linear")
    none = ~np.isfinite(values).any(axis=0)
    return np.where(none, np.nan, lo), np.where(none, np.nan, hi)


def run_sides(study, sides, draws):
    """The result of every side over the 13 months around its event, with the replicate limits of the effect: a list of dicts.

    sides are dicts with mask (bool per node) and event_index (calendar index of the event month, which may lie outside the
    window: those months are NaN). draws is an iterable of (w_parent, w_uploader) weight pairs, one per replicate (an empty one
    gives NaN limits). Keys per result: rel_month, month (month index), observed, predicted, gap, effect, lo, hi (limits of the
    effect), n_hits, n_hits_family, coverage (all 13 long) and after_mean, after_lo, after_hi (mean effect of the months 0 to +6 and
    its replicate limits).
    """
    n = study["n_months"]
    matrix = sparse.csr_matrix((study["w"], (study["month"], study["node"])), shape=(n, study["n_nodes"]))
    family_cols = np.unique(study["node"])
    family_matrix = matrix[:, family_cols]
    prepared = []
    for side in sides:
        mask = np.asarray(side["mask"], bool)
        cols = np.intersect1d(np.flatnonzero(mask), family_cols)
        prepared.append({"cols": cols, "matrix": matrix[:, cols], "hits": np.flatnonzero(mask[study["hit_parent"]])})
    effects = [[] for _ in sides]
    for wp, wu in draws:
        hit_weight = wp[study["hit_parent"]] * wu[study["hit_uploader"]]
        h_family = np.bincount(study["hit_month"], weights=hit_weight, minlength=n)
        w_family = family_matrix @ wp[family_cols]
        for i, (side, got) in enumerate(zip(sides, prepared)):
            h_side = np.bincount(study["hit_month"][got["hits"]], weights=hit_weight[got["hits"]], minlength=n)
            gap = _share(h_side, h_family) - _share(got["matrix"] @ wp[got["cols"]], w_family)
            effects[i].append(relative_effect(rel_slice(gap, side["event_index"])))
    out = []
    for side, replicate in zip(sides, effects):
        series = point_series(study, side["mask"])
        event = int(side["event_index"])
        effect = relative_effect(rel_slice(series["gap"], event))
        stack = np.asarray(replicate, np.float64).reshape(len(replicate), N_REL)
        lo, hi = _limits(stack)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            after = np.nanmean(stack[:, WINDOW_MONTHS:], axis=1) if len(stack) else np.zeros(0)
        after_lo, after_hi = _limits(after.reshape(-1, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            after_mean = float(np.nanmean(effect[WINDOW_MONTHS:])) if np.isfinite(effect[WINDOW_MONTHS:]).any() else float("nan")
        out.append({"rel_month": REL_MONTHS.copy(), "month": study["months"][0] + event + REL_MONTHS, "observed": rel_slice(series["observed"], event),
                    "predicted": rel_slice(series["predicted"], event), "gap": rel_slice(series["gap"], event), "effect": effect,
                    "lo": lo, "hi": hi, "n_hits": rel_slice(series["n_hits"], event), "n_hits_family": rel_slice(series["n_hits_family"], event),
                    "coverage": rel_slice(series["coverage"], event), "after_mean": after_mean, "after_lo": float(after_lo[0]),
                    "after_hi": float(after_hi[0])})
    return out


# ---------------------------------------------------------------- the sides of a pair
def _ids_in_net(net, ids, what):
    """Node indices of the ids; ValueError naming the ids that are not in the net."""
    where = net.index_of(np.asarray(list(ids), dtype=object))
    missing = [i for i, w in zip(ids, where) if w < 0]
    if missing:
        raise ValueError(f"{what}: model(s) not in the net: {', '.join(missing)}")
    return where


def sides_for(net, ids_by_label, events_by_label, pairs, base_release=BASE_RELEASE):
    """The sides of a study as dicts (pair, side, mask, event): old and new for every pair, then base:<label> for every base_release entry.

    A pair's old and new side are the nodes of the official ids of the two generations that are in this net; a generation without
    ids has an empty mask. A matched base side is the base model and its paired instruct model (rq2lib.groups.BASE_PAIRS), and a
    ValueError names the one that is not in the net. event is the month index of the event of the pair's newer generation
    (events_by_label[label]; None when it has none), the same for old, new and base. A base of a pair outside pairs gets its base
    row and no old or new row.
    """
    base_ids = {label: (base, instruct) for label, base, instruct in groups.BASE_PAIRS}
    out = []
    for pair in pairs:
        _, old, new = pair
        for side, label in (("old", old), ("new", new)):
            mask = np.zeros(net.n_nodes, bool)
            where = net.index_of(np.asarray(ids_by_label.get(label, []), dtype=object))
            mask[where[where >= 0]] = True
            out.append({"pair": pair, "side": side, "mask": mask, "event": events_by_label.get(new)})
    for label, pair in base_release:
        mask = np.zeros(net.n_nodes, bool)
        mask[_ids_in_net(net, base_ids[label], f"matched base {label}")] = True
        out.append({"pair": pair, "side": f"base:{label}", "mask": mask, "event": events_by_label.get(pair[2])})
    return out
