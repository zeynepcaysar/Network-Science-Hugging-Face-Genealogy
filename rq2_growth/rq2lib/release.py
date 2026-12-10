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

The shares (D-11, second half of this file). observed is the share of the family's counted hits (attachments of new children, dated
parents) in a month that go to the models of a side; predicted is the same share that the aging curve and popularity give from the
models' own ages and child counts. See share_study.

    ids = release.generation_ids(official_df)               # label -> official ids of the generation
    month = release.event_month(net, net.index_of(ids["Llama 3.1"]), official.ORG["Llama"])
    pairs = release.release_pairs(table)                    # must equal release.RELEASE_PAIRS on the committed table
"""
import re

import numpy as np
import pandas as pd

import load
from rq2lib import events, official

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
