"""Generated four-family dataset for the Phase 5 kernel stage tests: deterministic, small, never touching tests/fixtures/data_mini/.

build(root) writes root/data/ with nodes.csv, edges.csv, edges_quant_collapsed.csv, a header-only edges_aliases.csv and a
MANIFEST.txt in the real format, and returns (data_dir, expected). expected is computed from the builder's own lists, never from
load.py or rq2lib, so a test comparing a stage with it is an independent check.

Content (author = the id prefix):
- Official roots of the four organisations, among them the eight matched base seeds of D-08 with their real relations and dates
  (see SEEDS): Llama-3.1-8B-Instruct a child of its base four days later, Mistral-7B-Instruct-v0.2 a separate root about three
  months after the base, Qwen2.5-7B-Instruct a child one day later and gemma-2-9b-it a child created five minutes BEFORE
  gemma-2-9b (a contradicted parent that enters at its first child). Official quantised copies of two instruct models.
- Official parents with children inside their first 7 days (one and three days after entry) and their first 30 days (day 16).
- 1,400 community arrivals from 2023-09-28 to 2026-10-31 that attach to a family node already in the net: a family is picked
  uniformly among those present, then a parent with probability proportional to (k + 1); 15% of them come from one heavy uploader; 5% are quantised leaf copies (is_quant_copy, rel quantized).
- A swarm hub (Qwen/Qwen1.5-0.5B) with 80 is_swarm adapter leaves dated 2024-08 to 2024-10 (the swarm months), outside every
  base subtree.
- A merge child of Llama-3.1-8B-Instruct and Mistral-7B-v0.1 (families "Llama;Mistral", in two base subtrees: overlap 1) and two
  same-family merge children.
- An undated parent (Llama) and a contradicted parent (Qwen, first child four hours before it) with children; a three-child
  same-second tie; one uploader with three children of one parent on one UTC day.
- A non-family world (families empty): a dated root from 2023-06, an undated parentless root with 35 children, 250 arrivals.
  The whole-network window therefore starts earlier (2023-06-01) than the pooled one (2023-09-01).

    data_dir, expected = kernel_fixture.build(tmp_path)

expected keys: units (version -> label -> sorted member ids), overlap (version -> nodes in more than one unit), counts (version ->
(n_nodes, n_edges)), official_by_family (family -> count of org-authored nodes), n_reset (parentless undated non-family nodes),
n_merge_edges, same_day_duplicate_edges (dated edges in a (parent, uploader, UTC day) group of more than one edge), edges_in_swarm_months
(edges whose child is dated 2024-08 to 2024-10, all versions' full table), window_start and whole_window_start (ISO text), seeds,
quant_ids, swarm_ids and the ids of the special nodes.
"""
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 20261129
N_ARRIVALS = 1400
N_NONFAMILY = 250
N_USERS = 40
HEAVY_SHARE = 0.15
QUANT_SHARE = 0.05
N_SWARM = 80
N_ORPHAN_CHILDREN = 35
HEAVY = "heavy-user"
NODE_COLUMNS = ("id", "families", "generation", "generation_collapsed", "created_at", "date_backfilled", "is_swarm",
                "is_quant_copy", "has_metadata", "alias_only", "in_deg", "out_deg", "families_alias", "generation_alias",
                "author", "downloads", "likes")
EDGE_COLUMNS = ("parent", "child", "rel", "rel_declared")
FILES = ("nodes.csv", "edges.csv", "edges_quant_collapsed.csv", "edges_aliases.csv")
VERSIONS = ("full", "no_swarm", "quant_collapsed")
ORG = {"Llama": "meta-llama", "Mistral": "mistralai", "Qwen": "Qwen", "Gemma": "google"}
# label, base id, instruct id: the same eight ids as checks/family_counts.py BASES (D-08)
SEEDS = (("Llama-3.1-8B", "meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
         ("Mistral-7B", "mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2"),
         ("Qwen2.5-7B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
         ("Gemma-2-9B", "google/gemma-2-9b", "google/gemma-2-9b-it"))


def sec(year, month, day, hour=0, minute=0, second=0):
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp())


def stamp(seconds):
    """Created-at text as nodes.csv writes it; empty for an undated node."""
    return "" if seconds is None else datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def iso_z(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_csv(path, header, rows):
    """Write a CSV with LF line ends and no index."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def window_start_of(first_event):
    """First of the month of the first event, one month earlier when the event is exactly at a month start (D-07 amended)."""
    d = datetime.fromtimestamp(first_event, timezone.utc)
    start = int(d.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp())
    if start == first_event:
        year, month = (d.year - 1, 12) if d.month == 1 else (d.year, d.month - 1)
        start = sec(year, month, 1)
    return start


def distinct_seconds(rng, lo, hi, count, taken):
    """count sorted distinct seconds in [lo, hi) that are not in taken (a set), drawn without building the whole range."""
    out = set()
    while len(out) < count:
        draw = rng.integers(lo, hi, size=2 * count)
        out.update(int(x) for x in draw.tolist() if int(x) not in taken)
    return np.array(sorted(rng.permutation(sorted(out))[:count].tolist()), dtype=np.int64)


def build(root):
    """Write the dataset under root/data and return (data_dir, expected)."""
    rng = np.random.default_rng(SEED)
    nodes, edges = {}, []  # id -> dict, list of (parent, child, rel); insertion order is the file order
    reserved = set()  # seconds taken by hand-placed nodes: arrivals avoid them, so a second means one thing
    candidate = set()  # ids an arrival may attach to

    def add(node_id, families, generation, created, author, swarm=False, quant=False, metadata=True):
        nodes[node_id] = {"families": families, "generation": generation, "created": created, "author": author,
                          "swarm": swarm, "quant": quant, "metadata": metadata}
        if created is not None:
            reserved.add(created)

    def link(parent, child, rel="finetune"):
        edges.append((parent, child, rel))

    def child_of(parent, child, created, author, rel="finetune", swarm=False, quant=False, usable=False):
        """A child of one parent: inherits the parent's families, one generation deeper. usable: arrivals may attach to it."""
        add(child, nodes[parent]["families"], nodes[parent]["generation"] + 1, created, author, swarm, quant)
        link(parent, child, rel)
        if usable:
            candidate.add(child)
        return child

    def root_node(node_id, families, created, usable=True, metadata=True):
        add(node_id, families, 0, created, node_id.split("/")[0], metadata=metadata)
        if usable:
            candidate.add(node_id)

    # ---- official roots and the matched base seeds (real dates, real relations)
    roots = (("mistralai/Mistral-7B-v0.1", "Mistral", sec(2023, 9, 27, 12)),
             ("mistralai/Mistral-7B-Instruct-v0.2", "Mistral", sec(2023, 12, 11, 10)),
             ("mistralai/Mixtral-8x7B-v0.1", "Mistral", sec(2023, 12, 11, 14)),
             ("Qwen/Qwen1.5-0.5B", "Qwen", sec(2024, 2, 5, 10)),
             ("google/gemma-7b", "Gemma", sec(2024, 2, 21, 9)),
             ("meta-llama/Meta-Llama-3-8B", "Llama", sec(2024, 4, 18, 15)),
             ("Qwen/Qwen2-7B", "Qwen", sec(2024, 6, 6, 9)),
             ("google/gemma-2-9b", "Gemma", sec(2024, 6, 27, 12, 5)),
             ("meta-llama/Llama-3.1-8B", "Llama", sec(2024, 7, 23, 14)),
             ("Qwen/Qwen2.5-7B", "Qwen", sec(2024, 9, 15, 8)))
    for node_id, family, created in roots:
        root_node(node_id, family, created, usable=node_id != "Qwen/Qwen1.5-0.5B")
    child_of("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", sec(2024, 7, 27, 9), "meta-llama", usable=True)
    child_of("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", sec(2024, 9, 16, 8), "Qwen", usable=True)
    child_of("google/gemma-2-9b", "google/gemma-2-9b-it", sec(2024, 6, 27, 12, 0), "google", usable=True)  # 5 minutes before its parent
    child_of("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct-FP8", sec(2024, 8, 20, 10), "meta-llama",
             "quantized", quant=True)
    child_of("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", sec(2024, 10, 2, 10), "Qwen", "quantized", quant=True)

    # ---- official parents with children in their first 7 days (day 1 and 3) and first 30 days (day 16)
    n_launch = 0
    launched = [i for i, _, _ in roots if i != "Qwen/Qwen1.5-0.5B"] + [
        "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "google/gemma-2-9b-it"]
    for parent in launched:
        base = nodes[parent]["created"]
        for days in (1, 3, 16):
            created = base + days * 86400 + 600 * n_launch % 3600
            child_of(parent, f"launch-{n_launch % 7}/{parent.split('/')[1].lower()}-ft-{days}d", created, f"launch-{n_launch % 7}",
                     usable=True)
            n_launch += 1

    # ---- swarm hub: automated adapter leaves in the swarm months, outside every base subtree
    swarm_times = distinct_seconds(rng, sec(2024, 8, 1) + 1, sec(2024, 11, 1) - 1, N_SWARM, reserved)
    swarm_ids = []
    for i, t in enumerate(swarm_times.tolist()):
        swarm_ids.append(child_of("Qwen/Qwen1.5-0.5B", f"swarm-bot/qwen-adapter-{i:03d}", t, "swarm-bot", "adapter", swarm=True))

    # ---- hand-placed edge cases (none of them is a candidate for an arrival)
    child_of("meta-llama/Meta-Llama-3-8B", "olduser/llama-undated", None, "olduser")  # an undated parent with dated children
    nodes["olduser/llama-undated"]["metadata"] = False
    for i, when in enumerate((sec(2024, 8, 12, 8), sec(2024, 8, 20, 8), sec(2024, 9, 2, 8))):
        child_of("olduser/llama-undated", f"olduser2/llama-from-undated-{i}", when, "olduser2")
    late_created = sec(2025, 1, 10, 12)
    child_of("Qwen/Qwen2-7B", "lateuser/qwen-late", late_created, "lateuser")
    child_of("lateuser/qwen-late", "lateuser/qwen-late-child-0", late_created - 4 * 3600, "lateuser")  # four hours before its parent
    child_of("lateuser/qwen-late", "lateuser/qwen-late-child-1", sec(2025, 1, 11, 8), "lateuser")
    child_of("lateuser/qwen-late", "lateuser/qwen-late-child-2", sec(2025, 1, 12, 8), "lateuser")
    tie_second = sec(2024, 5, 2, 10, 0, 0)  # two children of one parent in one second, two uploaders
    for i, who in enumerate(("tie-a", "tie-b")):
        add(f"{who}/llama-tie", "Llama", nodes["meta-llama/Meta-Llama-3-8B"]["generation"] + 1, tie_second, who)
        link("meta-llama/Meta-Llama-3-8B", f"{who}/llama-tie")
    dup_children = [child_of("mistralai/Mixtral-8x7B-v0.1", f"dup-user/mixtral-dup-{i}", when, "dup-user")
                    for i, when in enumerate((sec(2024, 3, 5, 9), sec(2024, 3, 5, 11, 30), sec(2024, 3, 5, 17, 45)))]

    merge_child = "merge-lab/llama-mistral-merge"  # two parents in two families: in two base subtrees
    add(merge_child, "Llama;Mistral", 2, sec(2024, 9, 10, 9), "merge-lab")
    link("meta-llama/Llama-3.1-8B-Instruct", merge_child, "merge")
    link("mistralai/Mistral-7B-v0.1", merge_child, "merge")
    for child, family, parents, when in (("merge-lab/qwen25-merge", "Qwen", ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"), sec(2024, 11, 2, 9)),
                                         ("merge-lab/qwen-merge", "Qwen", ("Qwen/Qwen2-7B", "lateuser/qwen-late"), sec(2025, 3, 3, 9))):
        add(child, family, 2, when, "merge-lab")
        for parent in parents:
            link(parent, child, "merge")

    # ---- the non-family world: a dated root, an undated parentless root with many children
    add("nonfam-org/base-a", "", 0, sec(2023, 6, 10, 10), "nonfam-org")
    candidate.add("nonfam-org/base-a")
    add("olduser/orphan-root", "", 0, None, "olduser", metadata=False)
    orphan_times = distinct_seconds(rng, sec(2023, 11, 1), sec(2024, 6, 1), N_ORPHAN_CHILDREN, reserved)
    for i, t in enumerate(orphan_times.tolist()):
        child_of("olduser/orphan-root", f"orphan-fan-{i % 9}/orphan-ft-{i:03d}", int(t), f"orphan-fan-{i % 9}", usable=True)
    candidate.add("olduser/orphan-root")

    # ---- arrivals: parents drawn with probability proportional to (k + 1) among the candidates visible at that second
    def arrivals(count, lo, hi, family_world):
        """Add count arrivals in [lo, hi) to the family world or to the non-family world."""
        times = distinct_seconds(rng, lo, hi, count, reserved)
        reserved.update(times.tolist())
        in_world = lambda n: (nodes[n]["families"] != "") == family_world
        events = [(int(t), 2, "arrival", None) for t in times.tolist()]
        for n in candidate:
            if in_world(n) and nodes[n]["created"] is not None:
                events.append((nodes[n]["created"], 0, "node", n))  # a candidate becomes visible at its own second
        for parent, child, _ in edges:  # hand-placed edges raise the parent's degree at the child's second
            if in_world(parent) and parent in candidate and nodes[child]["created"] is not None:
                events.append((nodes[child]["created"], 1, "edge", parent))
        if not family_world:
            events.append((int(orphan_times[0]) - 1, 0, "node", "olduser/orphan-root"))  # the undated root shows at its first child
        events.sort(key=lambda e: e[:2] + (e[3] or "",))
        visible, degree = {}, {}  # visible: family text -> candidates; an arrival first picks a family, then a parent in it
        for t, _, kind, who in events:
            if kind == "node":
                if who not in degree:
                    visible.setdefault(nodes[who]["families"], []).append(who)
                degree.setdefault(who, 0)
            elif kind == "edge":
                degree[who] = degree.get(who, 0) + 1
            else:
                names = sorted(visible)
                pool = visible[names[int(rng.integers(len(names)))]]
                weight = np.array([degree[n] + 1.0 for n in pool])
                parent = pool[int(rng.choice(len(pool), p=weight / weight.sum()))]
                author = HEAVY if rng.random() < HEAVY_SHARE else f"user-{int(rng.integers(N_USERS)):02d}"
                quant = bool(rng.random() < QUANT_SHARE)
                rel = "quantized" if quant else ("finetune", "adapter", "quantized")[int(rng.choice(3, p=(0.6, 0.3, 0.1)))]
                child = child_of(parent, f"{author}/{'model' if family_world else 'nonfam'}-{len(nodes):05d}", t, author, rel,
                                 quant=quant)
                degree[parent] += 1
                if not quant:
                    visible[nodes[child]["families"]].append(child)
                    degree[child] = 0

    arrivals(N_ARRIVALS, sec(2023, 9, 28), sec(2026, 11, 1), True)
    arrivals(N_NONFAMILY, sec(2023, 6, 15), sec(2026, 11, 1), False)

    # ---- write the CSVs
    quant_ids = {n for n, v in nodes.items() if v["quant"]}
    swarm_set = {n for n, v in nodes.items() if v["swarm"]}
    in_deg, out_deg = {}, {}
    for parent, child, _ in edges:
        out_deg[parent] = out_deg.get(parent, 0) + 1
        in_deg[child] = in_deg.get(child, 0) + 1
    node_rows = []
    for i, (node_id, n) in enumerate(nodes.items()):
        node_rows.append((node_id, n["families"], n["generation"], n["generation"], stamp(n["created"]), False, n["swarm"], n["quant"],
                          n["metadata"], False, in_deg.get(node_id, 0), out_deg.get(node_id, 0), n["families"], n["generation"],
                          n["author"], 10 * len(node_id) + i % 7, i % 11))
    collapsed = [(p, c, r) for p, c, r in edges if p not in quant_ids and c not in quant_ids]
    data = Path(root) / "data"
    data.mkdir(parents=True)
    write_csv(data / "nodes.csv", NODE_COLUMNS, node_rows)
    write_csv(data / "edges.csv", EDGE_COLUMNS, [(p, c, r, r) for p, c, r in edges])
    write_csv(data / "edges_quant_collapsed.csv", EDGE_COLUMNS, [(p, c, r, r) for p, c, r in collapsed])
    write_csv(data / "edges_aliases.csv", EDGE_COLUMNS, [])
    lines = ["built 2026-11-29T00:00:00 by data_pipeline/analyse.py", "edge types from model files: yes", ""]
    for name in FILES:
        content = (data / name).read_bytes()
        lines.append(f"{hashlib.md5(content).hexdigest()}    {len(content.splitlines()):>9,} rows  data/{name}")
    (data / "MANIFEST.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    # ---- expected values from the builder's own lists
    def units_of(version):
        keep = set(nodes) - (swarm_set if version == "no_swarm" else quant_ids if version == "quant_collapsed" else set())
        used = [(p, c) for p, c, _ in (collapsed if version == "quant_collapsed" else edges) if p in keep and c in keep]
        children = {}
        for p, c in used:
            children.setdefault(p, []).append(c)
        units = {}
        for label, base, instruct in SEEDS:
            seen, stack = set(), [base, instruct]
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                stack.extend(children.get(n, []))
            units[label] = sorted(seen)
        return units, keep, used

    units, overlap, counts = {}, {}, {}
    for version in VERSIONS:
        units[version], keep, used = units_of(version)
        member = {}
        for label, ids in units[version].items():
            for n in ids:
                member[n] = member.get(n, 0) + 1
        overlap[version] = sum(1 for k in member.values() if k > 1)
        counts[version] = (len(keep), len(used))
    official_by_family = {family: sum(1 for n, v in nodes.items() if family in v["families"].split(";") and v["author"] == org)
                          for family, org in ORG.items()}
    dated_edges = [(p, c) for p, c, _ in edges if nodes[c]["created"] is not None]
    groups = {}
    for p, c in dated_edges:
        key = (p, nodes[c]["author"], nodes[c]["created"] // 86400)
        groups[key] = groups.get(key, 0) + 1
    first_family = min(nodes[c]["created"] for p, c, _ in edges if nodes[c]["created"] is not None and nodes[c]["families"] != ""
                       and nodes[p]["families"] != "")
    first_whole = min(nodes[c]["created"] for p, c, _ in edges if nodes[c]["created"] is not None)
    n_reset = sum(1 for n, v in nodes.items() if in_deg.get(n, 0) == 0 and v["families"] == "" and v["created"] is None)
    expected = {
        "units": units, "overlap": overlap, "counts": counts, "official_by_family": official_by_family, "n_reset": n_reset,
        "n_merge_edges": sum(1 for _, _, r in edges if r == "merge"),
        "same_day_duplicate_edges": sum(n for n in groups.values() if n > 1),
        "edges_in_swarm_months": sum(1 for _, c in dated_edges if sec(2024, 8, 1) <= nodes[c]["created"] < sec(2024, 11, 1)),
        "window_start": iso_z(window_start_of(first_family)), "whole_window_start": iso_z(window_start_of(first_whole)),
        "seeds": {label: (base, instruct) for label, base, instruct in SEEDS},
        "seed_created": {n: iso_z(nodes[n]["created"]) for _, b, i in SEEDS for n in (b, i)},
        "quant_ids": sorted(quant_ids), "swarm_ids": sorted(swarm_set), "swarm_hub": "Qwen/Qwen1.5-0.5B",
        "undated_parent": "olduser/llama-undated", "contradicted_parent": "lateuser/qwen-late",
        "nonfamily_undated_root": "olduser/orphan-root", "nonfamily_dated_root": "nonfam-org/base-a",
        "merge_child": merge_child, "heavy_uploader": HEAVY, "dup_parent": "mistralai/Mixtral-8x7B-v0.1",
        "dup_children": dup_children, "tie_parent": "meta-llama/Meta-Llama-3-8B",
    }
    return data, expected
