"""The four grouping variables of FIT-05 (D-10), derived once for the frozen group table (D-11).

freeze_groups.py is the only script that reads the model records of the frozen v1 files; it passes the licence tag of every
node, the nodes and edges of the full network, the frozen official list and the size table to build_groups, and writes the
result with a provenance sidecar before any fitness number on the real data exists. This module holds only the rules, as
pure functions over arrays and frames, so every boundary is testable without a file.

- Licence (5 classes): permissive (apache*, mit, bsd*, plain cc-by-N.N), family (llama*, gemma*, qwen*, other), non_commercial
  (cc-by-nc*), none (no licence tag or no model record; licence_source keeps no_tag and no_record apart) and rest.
  Two licence schemes: literal is D-10's lists as written and the default (cc-by-sa*, cc-by-nd*, cc0*, unlicense in rest);
  wide is the labelled alternative that moves cc-by-sa*, cc0* and unlicense to permissive (cc-by-nd* stays rest). The user
  chooses at the review; the review prints the departure with node counts.
- Uploader type per author, applied to every node of the author: official > quantiser (at least QUANT_SHARE_MIN of the
  author's nodes have an incoming quantized edge) > bulk (at least BULK_MIN nodes) > regular (2 to 99) > single.
- Base / instruct line. The official nodes get a label from their repo name (name_class); two line schemes: two is D-10 as
  locked (instruct when the name has an instruct token, base otherwise), three is the research recommendation (adds other for
  embedding, guard, image, speech and every Qwen3.x hybrid release, and instruct for QwQ, Magistral and Devstral). The line
  rule is the literal reading the user decided on 2026-12-09 (U-1, nearest_lines): official nodes keep their name-rule label; a merge node (merge_nodes) whose official
  ancestors carry both lines reads mixed, whatever the distances; every other node takes the line of its nearest official
  ancestor (unweighted shortest path along parent -> child edges of the full network, every edge type), equal smallest
  distances on two lines read mixed, and no official ancestor reads unknown. The user sees LINE_RULE, the merge counts and the
  licence-departure line at the review before the freeze.
- Size class on total params (SIZE_EDGES), with a second column that reclasses by params_active where present.

    frame, counts = groupsfreeze.build_groups(nodes, edges, licences, official_df, size_frame, "two", "literal")
"""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph

# ---------------------------------------------------------------- licence
LICENCE_CLASSES = ("permissive", "family", "non_commercial", "none", "rest")
LICENCE_SOURCES = ("tag", "no_tag", "no_record")  # no_tag: a record without a license tag; no_record: no record for the node (Pitfall 10)
LICENCE_SCHEMES = ("literal", "wide")
DEFAULT_LICENCE_SCHEME = "literal"  # D-10's lists as written
WIDE_PERMISSIVE = ("cc-by-sa", "cc0", "unlicense")  # prefixes that the wide scheme moves from rest to permissive
DEPARTURE_STRINGS = ("cc-by-sa", "cc-by-nd", "cc0", "unlicense")  # prefixes the review prints with counts and both classes
FAMILY_PREFIXES = ("llama", "gemma", "qwen")
PERMISSIVE_PREFIXES = ("apache", "bsd")
PLAIN_CC_BY = re.compile(r"^cc-by(-\d+(\.\d+)?)?$")  # cc-by-4.0 but not -sa, -nd or -nc
LICENCE_RULE = {
    "literal": ("Licence is the first license: tag of the node's model record, matched lower-cased. permissive: apache*, mit, "
                "bsd*, plain cc-by-N.N; family: llama*, gemma*, qwen*, other; non_commercial: cc-by-nc*; none: no license tag "
                "or no record (licence_source tells no_tag and no_record apart); rest: everything else, including cc-by-sa*, "
                "cc-by-nd*, cc0*, unlicense and openrail. Licence scheme literal: D-10's lists as written."),
    "wide": ("Licence is the first license: tag of the node's model record, matched lower-cased. permissive: apache*, mit, "
             "bsd*, plain cc-by-N.N, and, departing from the literal D-10 lists, cc-by-sa*, cc0* and unlicense; family: "
             "llama*, gemma*, qwen*, other; non_commercial: cc-by-nc*; none: no license tag or no record (licence_source "
             "tells no_tag and no_record apart); rest: everything else, including cc-by-nd* and openrail. Licence scheme wide."),
}


def licence_rule(scheme):
    if scheme not in LICENCE_SCHEMES:
        raise ValueError(f"licence scheme must be one of {LICENCE_SCHEMES}, not {scheme!r}")
    return LICENCE_RULE[scheme]


def licence_class(raw, source, scheme=DEFAULT_LICENCE_SCHEME):
    """The licence class of one raw tag text; source is tag, no_tag or no_record, and the last two are class none."""
    if scheme not in LICENCE_SCHEMES:
        raise ValueError(f"licence scheme must be one of {LICENCE_SCHEMES}, not {scheme!r}")
    low = str(raw).strip().lower()
    if source != "tag" or not low:
        return "none"
    if low.startswith("cc-by-nc"):
        return "non_commercial"
    if low.startswith(FAMILY_PREFIXES) or low == "other":
        return "family"
    if low.startswith(PERMISSIVE_PREFIXES) or low == "mit" or PLAIN_CC_BY.match(low):
        return "permissive"
    if scheme == "wide" and low.startswith(WIDE_PERMISSIVE):
        return "permissive"
    return "rest"


# ---------------------------------------------------------------- uploader type
def _isin(values, wanted):
    """Bool per value: is it in the set wanted (hash lookup; np.isin on object arrays compares element by element)."""
    return pd.Index(values).isin(set(wanted))


UPLOADER_TYPES = ("official", "quantiser", "bulk", "regular", "single")
BULK_MIN = 100  # an author with at least this many nodes on full is bulk
QUANT_SHARE_MIN = 0.5  # at least this share of the author's nodes with an incoming quantized edge makes a quantiser
UPLOADER_RULE = ("Uploader type is read per author on the full network and applied to every node of the author, first match: "
                 "official (the author has a node the frozen official list marks official), quantiser (at least 50% of the "
                 "author's nodes have an incoming quantized edge), bulk (at least 100 nodes), regular (2 to 99 nodes), single "
                 "(1 node). n_uploads is the author's node count, quant_share the quantized share.")


def uploader_types(author_of_node, has_quant_in, official_authors):
    """(type, n_uploads, quant_share) per node: the author's type, node count and share of nodes with a quantized in-edge."""
    authors = pd.Series(np.asarray(author_of_node, dtype=object)).fillna("").astype(str)
    codes, uniques = pd.factorize(authors)
    quant = np.asarray(has_quant_in, dtype=bool)
    n = np.bincount(codes, minlength=len(uniques))
    q = np.bincount(codes, weights=quant.astype(float), minlength=len(uniques))
    share = q / n
    kind = np.select([_isin(uniques, official_authors), share >= QUANT_SHARE_MIN, n >= BULK_MIN, n >= 2],
                     ["official", "quantiser", "bulk", "regular"], default="single").astype(object)
    return kind[codes], n[codes].astype(np.int64), share[codes]


# ---------------------------------------------------------------- name rule
LINE_CLASSES = ("base", "instruct", "other", "mixed", "unknown")
LINE_SEED_CLASSES = ("base", "instruct", "other")  # the labels a name rule gives to an official node
LINE_SCHEMES = ("two", "three")
DEFAULT_SCHEME = "two"  # D-10 as locked
INSTRUCT_TOKENS = ("instruct", "it", "chat", "thinking", "reasoning", "assistant")
BASE_TOKENS = ("base", "pt")
OTHER_TOKENS = ("guard", "embedding", "reranker", "image", "tts", "asr", "audio", "omni")
POST_TRAINED_TOKENS = ("qwq", "magistral", "devstral")  # named post-trained releases without an instruct token; scheme three only
QWEN3_RELEASE = re.compile(r"^qwen3(\.\d+)?(-|$)")  # Qwen3-8B, Qwen3.5-9B, Qwen3.6-27B-FP8, Qwen3.8-27B: every Qwen3.x release name
TOKEN_SPLIT = re.compile(r"[-_.\s]+")
LINE_RULE_NAME = {
    "two": ("Name rule (scheme two, D-10 as locked): an official node is instruct when its repo name, split on - _ . and spaces "
            "and lower-cased, has an instruct token (instruct, it, chat, thinking, reasoning, assistant), and base otherwise."),
    "three": ("Name rule (scheme three, research recommendation with the Qwen3.x/QwQ/Magistral/Devstral fix of 2026-12-09): an "
              "official node, with its repo name split on - _ . and spaces and lower-cased, is instruct when the name has an "
              "instruct token (instruct, it, chat, thinking, reasoning, assistant); else base when it has a base token (base, "
              "pt); else other when it has an other token (guard, embedding, reranker, image, tts, asr, audio, omni); else "
              "instruct when it has a post-trained token (qwq, magistral, devstral); else other when the repo name starts with "
              "qwen3 or qwen3.N followed by - or the end, every Qwen3.x release of every minor version, quantised and format "
              "copies (FP8, GGUF, AWQ, GPTQ, MLX, MTP) included, because the pretrained Qwen3.x releases are published with a -Base name; "
              "else base."),
}
LINE_RULE_TAIL = (" Official nodes keep their name-rule label; a merge node (an incoming merge edge or two or more distinct parents) "
                  "whose official ancestors carry {both} is mixed, whatever the distances; any other node takes the line of its "
                  "nearest official ancestor along parent -> child edges, and equally near ancestors of two lines make it mixed; "
                  "a node with no official ancestor is unknown.")
LINE_RULE = {  # the U-1 line rule (user decision 2026-12-09) after the name rule of each scheme
    "two": LINE_RULE_NAME["two"] + LINE_RULE_TAIL.format(both="both the base and the instruct line"),
    "three": LINE_RULE_NAME["three"] + LINE_RULE_TAIL.format(both="two or more line classes"),
}


def line_rule(scheme):
    if scheme not in LINE_SCHEMES:
        raise ValueError(f"line scheme must be one of {LINE_SCHEMES}, not {scheme!r}")
    return LINE_RULE[scheme]


def name_match(model_id, scheme=DEFAULT_SCHEME):
    """(class, matched token) of the name rule for one id; the token is '' when the class is the default."""
    if scheme not in LINE_SCHEMES:
        raise ValueError(f"line scheme must be one of {LINE_SCHEMES}, not {scheme!r}")
    repo = str(model_id).split("/", 1)[-1].lower()
    tokens = [t for t in TOKEN_SPLIT.split(repo) if t]
    for token in tokens:
        if token in INSTRUCT_TOKENS:
            return "instruct", token
    if scheme == "two":
        return "base", ""
    for token in tokens:
        if token in BASE_TOKENS:
            return "base", token
    for token in tokens:
        if token in OTHER_TOKENS:
            return "other", token
    for token in tokens:
        if token in POST_TRAINED_TOKENS:
            return "instruct", token
    if QWEN3_RELEASE.match(repo):
        return "other", "qwen3-release"
    return "base", ""


def name_class(model_id, scheme=DEFAULT_SCHEME):
    return name_match(model_id, scheme)[0]


# ---------------------------------------------------------------- merge nodes and the line rule
def _unique_pairs(n_nodes, parent_idx, child_idx):
    """Unique (parent, child) pairs without self loops, as two arrays."""
    p = np.asarray(parent_idx, dtype=np.int64)
    c = np.asarray(child_idx, dtype=np.int64)
    keep = p != c
    key = np.unique(p[keep] * np.int64(n_nodes) + c[keep])
    return key // n_nodes, key % n_nodes


def merge_nodes(n_nodes, parent_idx, child_idx, edge_is_merge):
    """(is_merge, by_rel, by_parents) per node: an incoming merge edge, two or more distinct parents, either."""
    p = np.asarray(parent_idx, dtype=np.int64)
    c = np.asarray(child_idx, dtype=np.int64)
    by_rel = np.zeros(n_nodes, dtype=bool)
    flagged = np.asarray(edge_is_merge, dtype=bool) & (p != c)
    by_rel[c[flagged]] = True
    _, unique_child = _unique_pairs(n_nodes, p, c)
    by_parents = np.bincount(unique_child, minlength=n_nodes) >= 2
    return by_rel | by_parents, by_rel, by_parents


def line_detail(n_nodes, parent_idx, child_idx, edge_is_merge, seed_label):
    """The U-1 line rule with everything the review needs: a dict of arrays (see nearest_lines for the rule).

    Keys: code (int8 per node: 0 base, 1 instruct, 2 other, 3 mixed, 4 unknown), dist (int64, -1 unknown), d (3 x n distances to
    the nearest seed of base, instruct, other; inf when none), n_reach, is_seed, is_merge, by_rel, by_parents, tie, pair_parent,
    pair_child.
    """
    label = np.asarray(seed_label, dtype=object)
    bad = set(np.unique(label[label != ""]).tolist()) - set(LINE_SEED_CLASSES)
    if bad:
        raise ValueError(f"seed labels must be one of {LINE_SEED_CLASSES}, got {sorted(bad)}")
    pair_p, pair_c = _unique_pairs(n_nodes, parent_idx, child_idx)
    matrix = sparse.csr_matrix((np.ones(len(pair_p)), (pair_p, pair_c)), shape=(n_nodes, n_nodes))
    d = np.full((len(LINE_SEED_CLASSES), n_nodes), np.inf)
    for k, cls in enumerate(LINE_SEED_CLASSES):
        seeds = np.flatnonzero(label == cls)
        if len(seeds):
            d[k] = csgraph.dijkstra(matrix, directed=True, indices=seeds, unweighted=True, min_only=True,
                                    return_predecessors=False)
    is_seed = label != ""
    reach = np.isfinite(d)
    n_reach = reach.sum(axis=0)
    dmin = d.min(axis=0)
    n_at_min = (reach & (d == dmin)).sum(axis=0)
    nearest = d.argmin(axis=0)
    is_merge, by_rel, by_parents = merge_nodes(n_nodes, parent_idx, child_idx, edge_is_merge)
    merge = is_merge & ~is_seed
    reached = (n_reach >= 1) & ~is_seed
    code = np.full(n_nodes, 4, dtype=np.int8)
    one = merge & reached & (n_reach == 1)
    code[one] = nearest[one]
    code[merge & reached & (n_reach >= 2)] = 3
    other = ~merge & reached
    tie = other & (n_at_min >= 2)
    code[other & ~tie] = nearest[other & ~tie]
    code[tie] = 3
    for k, cls in enumerate(LINE_SEED_CLASSES):
        code[label == cls] = k
    dist = np.where(is_seed, 0, np.where(reached, dmin, -1)).astype(np.int64)
    return {"code": code, "dist": dist, "d": d, "n_reach": n_reach, "is_seed": is_seed, "is_merge": is_merge, "by_rel": by_rel,
            "by_parents": by_parents, "merge": merge, "tie": tie, "reached": reached, "pair_parent": pair_p, "pair_child": pair_c}


def line_counts(detail):
    """Class counts and the merge counts of the review, from line_detail."""
    code, merge, tie, reached = detail["code"], detail["merge"], detail["tie"], detail["reached"]
    n_nodes = len(code)
    pp, pc = detail["pair_parent"], detail["pair_child"]
    mixed_merge = merge & reached & (code == 3)
    low = np.full(n_nodes, 99, dtype=np.int64)
    high = np.full(n_nodes, -1, dtype=np.int64)
    np.minimum.at(low, pc, code[pp])
    np.maximum.at(high, pc, code[pp])
    same_parent_line = mixed_merge & (low == high) & (low < 3)
    nonmerge_one_line = ~merge & reached & ~tie & (code < 3)
    parent_is_mixed_merge = np.zeros(n_nodes, dtype=bool)
    below = mixed_merge[pp]
    parent_is_mixed_merge[pc[below]] = True
    n_below = nonmerge_one_line & parent_is_mixed_merge
    far = detail["dist"][reached & (detail["dist"] > 0)]
    quartiles = ({"min": 0.0, "q1": 0.0, "median": 0.0, "q3": 0.0, "max": 0.0} if not len(far) else
                 dict(zip(("min", "q1", "median", "q3", "max"), (float(x) for x in np.percentile(far, [0, 25, 50, 75, 100])))))
    counts = {cls: int((code == k).sum()) for k, cls in enumerate(LINE_CLASSES[:3])}
    counts["mixed"] = int((code == 3).sum())
    counts["unknown"] = int((code == 4).sum())
    counts["seeds"] = {cls: int((detail["is_seed"] & (code == k)).sum()) for k, cls in enumerate(LINE_SEED_CLASSES)}
    counts.update(
        n_merge=int(merge.sum()), n_merge_by_rel=int((detail["by_rel"] & ~detail["is_seed"]).sum()),
        n_merge_by_parents=int((detail["by_parents"] & ~detail["is_seed"]).sum()), n_mixed_merge=int(mixed_merge.sum()),
        n_merge_one_line=int((merge & reached & (detail["n_reach"] == 1)).sum()),
        n_merge_unknown=int((merge & ~reached).sum()),
        n_mixed_merge_same_parent_line=int(same_parent_line.sum()), n_mixed_tie=int(tie.sum()),
        n_below_mixed=int(n_below.sum()), distance_quartiles=quartiles)
    detail["mixed_merge"], detail["same_parent_line"], detail["below_mixed"] = mixed_merge, same_parent_line, n_below
    return counts


def nearest_lines(n_nodes, parent_idx, child_idx, edge_is_merge, seed_label):
    """The U-1 line rule: (line per node, distance per node, counts).

    seed_label is '' for a node that is not an official seed and base, instruct or other for a seed. A seed keeps its label at
    distance 0. For every other node the distance to the nearest seed of each class is the unweighted shortest path along
    parent -> child edges (every edge type; inf when no seed of that class sits above the node). A merge node (merge_nodes)
    reached by two or more classes reads mixed, whatever the distances; one reached by a single class takes it. Any other node
    takes the class at its smallest distance, two or more classes at the same smallest distance read mixed, and a node reached
    by no class reads unknown with distance -1. line_distance is the smallest distance for every reached node, mixed included.
    """
    detail = line_detail(n_nodes, parent_idx, child_idx, edge_is_merge, seed_label)
    counts = line_counts(detail)
    names = np.array(LINE_CLASSES, dtype=object)[detail["code"].astype(np.int64)]
    return names, detail["dist"], counts


# ---------------------------------------------------------------- size class
SIZE_EDGES = (1e9, 3e9, 9e9, 20e9, 40e9)  # left-closed: exactly 1e9 is 1-3B and exactly 40e9 is >=40B
SIZE_CLASSES = ("<1B", "1-3B", "3-9B", "9-20B", "20-40B", ">=40B", "unknown")
SIZE_RULE = ("Size class on total params from the frozen size table: <1B, 1-3B, 3-9B, 9-20B, 20-40B, >=40B with left-closed edges "
             "1e9, 3e9, 9e9, 20e9, 40e9; unknown without params. size_class_active reclasses by params_active where present "
             "(mixture-of-experts models); is_moe is carried from the size table.")


def size_class(params):
    """Size class per value: an object array of SIZE_CLASSES labels, NaN is unknown."""
    values = np.asarray(params, dtype=float)
    idx = np.searchsorted(SIZE_EDGES, values, side="right")
    idx = np.where(np.isnan(values), len(SIZE_CLASSES) - 1, idx)
    return np.array(SIZE_CLASSES, dtype=object)[idx]


# ---------------------------------------------------------------- the table
GROUP_COLUMNS = ("id", "licence_raw", "licence_source", "licence_class", "uploader", "uploader_type", "n_uploads",
                 "quant_share", "line", "line_seed", "line_distance", "size_class", "size_class_active", "is_moe")


def line_inputs(nodes, edges, official_df, line_scheme):
    """(n_nodes, parent_idx, child_idx, edge_is_merge, seed_label) of the full network for the line rule."""
    ids = nodes["id"].astype(str).to_numpy(object)
    index = pd.Index(ids)
    p = index.get_indexer(edges["parent"].astype(str))
    c = index.get_indexer(edges["child"].astype(str))
    ok = (p >= 0) & (c >= 0)
    merge = (edges["rel"].to_numpy(object) == "merge")[ok]
    official_ids = set(official_df.loc[official_df["official"], "id"])
    label = np.full(len(ids), "", dtype=object)
    for i in np.flatnonzero(_isin(ids, official_ids)):
        label[i] = name_class(ids[i], line_scheme)
    return len(ids), p[ok], c[ok], merge, label


def _count(values, keys):
    got = pd.Series(values).value_counts()
    return {k: int(got.get(k, 0)) for k in keys}


def build_groups(nodes, edges, licences, official_df, size_frame, line_scheme, licence_scheme):
    """(frame with GROUP_COLUMNS in nodes order, counts dict) for the full network.

    licences maps a node id to its first license tag ('' for a record without one); a node absent from it has no record.
    """
    licence_rule(licence_scheme)
    line_rule(line_scheme)
    ids = nodes["id"].astype(str).to_numpy(object)
    n = len(ids)
    # licence
    found = [licences.get(i) for i in ids]
    source = np.array(["no_record" if v is None else ("tag" if v else "no_tag") for v in found], dtype=object)
    raw = np.array(["" if v is None else v for v in found], dtype=object)
    pairs = {(r, s) for r, s in zip(raw, source)}
    table = {pair: licence_class(pair[0], pair[1], licence_scheme) for pair in pairs}
    lic_class = np.array([table[(r, s)] for r, s in zip(raw, source)], dtype=object)
    departure = {}
    for prefix in DEPARTURE_STRINGS:
        hit = pd.Series(raw).str.lower().str.startswith(prefix).to_numpy(bool) & (source == "tag")
        sample = str(raw[np.flatnonzero(hit)[0]]) if hit.any() else prefix
        departure[prefix] = {"n_nodes": int(hit.sum()), "literal": licence_class(sample, "tag", "literal"),
                             "wide": licence_class(sample, "tag", "wide")}
    # uploader type
    ids_index = pd.Index(ids)
    author = nodes["author"].fillna("").astype(str).to_numpy(object)
    child_pos = ids_index.get_indexer(edges["child"].astype(str))
    has_quant = np.zeros(n, dtype=bool)
    quant_child = child_pos[(edges["rel"].to_numpy(object) == "quantized") & (child_pos >= 0)]
    has_quant[quant_child] = True
    official_ids = set(official_df.loc[official_df["official"], "id"])
    official_authors = set(author[_isin(ids, official_ids)].tolist())
    kind, n_uploads, share = uploader_types(author, has_quant, official_authors)
    # line
    n_nodes, parent_idx, child_idx, merge_edge, label = line_inputs(nodes, edges, official_df, line_scheme)
    line, distance, line_stats = nearest_lines(n_nodes, parent_idx, child_idx, merge_edge, label)
    # size
    by_id = size_frame.drop_duplicates("id").set_index("id").reindex(ids)
    params = by_id["params"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    active = by_id["params_active"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    frame = pd.DataFrame({
        "id": ids, "licence_raw": raw, "licence_source": source, "licence_class": lic_class, "uploader": author,
        "uploader_type": kind, "n_uploads": n_uploads, "quant_share": share, "line": line, "line_seed": label != "",
        "line_distance": distance, "size_class": size_class(params),
        "size_class_active": size_class(np.where(np.isnan(active), params, active)),
        "is_moe": by_id["is_moe"].astype("boolean").to_numpy()})
    frame = frame.astype({"id": "str", "licence_raw": "str", "licence_source": "str", "licence_class": "str", "uploader": "str",
                          "uploader_type": "str", "line": "str", "size_class": "str", "size_class_active": "str",
                          "is_moe": "boolean"})[list(GROUP_COLUMNS)]
    counts = {
        "n_nodes": n, "licence_class": _count(lic_class, LICENCE_CLASSES), "licence_source": _count(source, LICENCE_SOURCES),
        "uploader_type": _count(kind, UPLOADER_TYPES), "line": _count(line, LINE_CLASSES),
        "size_class": _count(frame["size_class"], SIZE_CLASSES), "size_class_active": _count(frame["size_class_active"], SIZE_CLASSES),
        "n_size_reclassed": int((frame["size_class"] != frame["size_class_active"]).sum()),
        "licence_departure": departure, "lines": line_stats,
    }
    return frame, counts
