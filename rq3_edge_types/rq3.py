"""RQ3: how do fine-tune, adapter, quantisation and merge links differ, and do merges connect families?

Run from the repo folder:   python rq3_edge_types/rq3.py
Results go to results/rq3/ (one set of files per network version).

Parts:
  1. Edge mix           how many edges of each type, overall and per family
  2. Edge type profile  what the children of each edge type look like (dead ends? one parent for all?)
  3. Merges             do the parents of a merge come from different families?
  4. Communities        Louvain communities vs. the family labels, with NMI / ARI and a shuffled baseline
  5. Layers             each edge type as its own layer (multiplex view): degrees, depth, overlap
  6. Merge effect       what merges change: in-degree, triangles, k-core, components, betweenness
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import load_tables, VERSIONS

OUT = Path(__file__).resolve().parents[1] / "results" / "rq3"
FAMILIES = ["Llama", "Mistral", "Qwen", "Gemma"]
TYPES = ["finetune", "adapter", "quantized", "merge", "unknown"]


def fam_set(s):
    """'Llama;Qwen' -> {'Llama', 'Qwen'}, '' -> set()"""
    return set(f for f in s.split(";") if f)


# 1. Edge mix ---------------------------------------------------------------------------------
def edge_mix(nodes, edges):
    """Edge counts per type. An edge counts for a family if its parent is in that family."""
    fam = dict(zip(nodes.id, nodes.families))
    rows = {"all edges": edges.rel.value_counts()}
    parent_fam = edges.parent.map(fam)
    for f in FAMILIES:
        rows[f] = edges[parent_fam.map(lambda s: f in fam_set(s))].rel.value_counts()
    rows["outside the 4 families"] = edges[parent_fam == ""].rel.value_counts()
    counts = pd.DataFrame(rows).T.reindex(columns=TYPES).fillna(0).astype(int)
    counts["total"] = counts.sum(axis=1)
    shares = (counts[TYPES].div(counts.total, axis=0) * 100).round(1)
    return counts, shares


# 2. What the children of each edge type look like ---------------------------------------------
def type_profile(nodes, edges):
    """One row per edge type: do the children get children of their own, and is it concentrated?"""
    out_deg = edges.parent.value_counts()
    gen = dict(zip(nodes.id, nodes.generation.astype(float)))   # models outside the families: NaN
    rows = []
    for t in TYPES:
        e = edges[edges.rel == t]
        if len(e) == 0:
            continue
        child_kids = e.child.map(out_deg).fillna(0)
        per_parent = e.parent.value_counts()
        # the layer of this edge type on its own: how many separate pieces does it form?
        g = nx.Graph()
        g.add_edges_from(zip(e.parent, e.child))
        biggest = max(len(c) for c in nx.connected_components(g))
        rows.append({
            "edge_type": t,
            "edges": len(e),
            "different_parents": len(per_parent),
            "children_with_no_children_%": round((child_kids == 0).mean() * 100, 1),
            "mean_children_of_the_children": round(child_kids.mean(), 2),
            "biggest_parent_children": int(per_parent.iloc[0]),
            "top10_parents_share_of_edges_%": round(per_parent.iloc[:10].sum() / len(e) * 100, 1),
            "mean_generation_of_child": round(e.child.map(gen).mean(), 2),
            "layer_pieces": nx.number_connected_components(g),
            "layer_biggest_piece_%": round(biggest / g.number_of_nodes() * 100, 1),
        })
    return pd.DataFrame(rows)


# 3. Merges as bridges ---------------------------------------------------------------------------
def merges(nodes, edges):
    """For every merge child, look at the families of its merge parents."""
    fam = dict(zip(nodes.id, nodes.families))
    m = edges[edges.rel == "merge"].copy()
    m["parent_fam"] = m.parent.map(fam).map(fam_set)
    groups = m.groupby("child").parent_fam.agg(list)
    rows = []
    for child, plist in groups.items():
        n_parents = len(plist)
        in_fam = [p for p in plist if p]                       # parents inside one of the 4 families
        all_fams = set().union(*plist)
        if not in_fam:
            kind = "no parent in the 4 families"
        elif len(in_fam) < n_parents:
            kind = "some parents outside the 4 families"
        elif len(all_fams) == 1:
            kind = "all parents in the same family"
        else:
            kind = "parents in different families"
        rows.append((child, n_parents, kind, ";".join(sorted(all_fams))))
    per_child = pd.DataFrame(rows, columns=["child", "merge_parents", "kind", "parent_families"])
    summary = per_child.kind.value_counts().rename("merge_children").to_frame()
    summary["%"] = (summary.merge_children / summary.merge_children.sum() * 100).round(1)

    # by family: merges whose parents are all in that one family
    same = per_child[per_child.kind == "all parents in the same family"].parent_families.value_counts()
    # models that belong to two or more families: are they merge children?
    multi = nodes[nodes.families.str.contains(";")]
    multi_info = {
        "models_in_2+_families": len(multi),
        "of_them_merge_children": int(multi.id.isin(per_child.child).sum()),
        "merge_children_total": len(per_child),
        "merge_children_with_parents_in_2+_families": int((per_child.kind == "parents in different families").sum()),
    }
    return summary, same, multi_info, per_child


def agreement(a, b):
    """Normalised mutual information and adjusted Rand index of two labelings (no sklearn needed)."""
    ai, bi = pd.factorize(a)[0], pd.factorize(b)[0]
    table = pd.crosstab(ai, bi).to_numpy().astype(float)
    n = table.sum()
    pi, pj = table.sum(1) / n, table.sum(0) / n
    pij = table / n
    nz = pij > 0
    mi = (pij[nz] * np.log(pij[nz] / np.outer(pi, pj)[nz])).sum()
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    nmi = mi / ((h(pi) + h(pj)) / 2) if h(pi) + h(pj) > 0 else 1.0
    c2 = lambda x: x * (x - 1) / 2
    sum_ij, sum_i, sum_j = c2(table).sum(), c2(table.sum(1)).sum(), c2(table.sum(0)).sum()
    expected = sum_i * sum_j / c2(n)
    ari = (sum_ij - expected) / ((sum_i + sum_j) / 2 - expected)
    return nmi, ari


# 4. Communities vs. family labels ---------------------------------------------------------------
def communities(nodes, edges, seed=1):
    """Louvain on the undirected network; compare with the family label of single-family models."""
    g = nx.Graph()
    g.add_nodes_from(nodes.id)
    g.add_edges_from(zip(edges.parent, edges.child))
    comms = nx.community.louvain_communities(g, seed=seed)
    comm_of = {n: i for i, c in enumerate(comms) for n in c}
    lab = nodes[nodes.families.isin(FAMILIES)][["id", "families"]]       # exactly one family
    lab = lab.assign(comm=lab.id.map(comm_of))
    # per community: how many labelled models, and how many belong to its most common family
    stats = lab.groupby("comm").families.agg(size="size", main=lambda s: s.value_counts().iloc[0], n_fam="nunique")
    rng = np.random.default_rng(seed)
    nmi, ari = agreement(lab.comm.to_numpy(), lab.families.to_numpy())
    shuffled = [agreement(lab.comm.to_numpy(), rng.permutation(lab.families.to_numpy())) for _ in range(5)]
    return {
        "nmi_communities_vs_families": round(nmi, 4),
        "ari_communities_vs_families": round(ari, 4),
        "nmi_with_shuffled_labels": round(float(np.mean([x[0] for x in shuffled])), 4),
        "ari_with_shuffled_labels": round(float(np.mean([x[1] for x in shuffled])), 4),
        "louvain_communities": len(comms),
        "modularity": round(nx.community.modularity(g, comms), 4),
        "labelled_models": len(lab),
        "labelled_models_in_a_community_of_their_own_family_%": round(stats.main.sum() / stats["size"].sum() * 100, 1),
        "communities_with_labelled_models": len(stats),
        "of_them_with_more_than_one_family": int((stats.n_fam > 1).sum()),
    }


# 5. Edge types as layers (multiplex view) ----------------------------------------------------------
def layers(edges):
    """Structure of each edge type on its own, and how much the layers overlap."""
    rows, parents = [], {}
    for t in TYPES:
        e = edges[edges.rel == t]
        if len(e) == 0:
            continue
        out = e.parent.value_counts()
        parents[t] = set(out.index)
        g = nx.DiGraph(list(zip(e.parent, e.child)))
        rows.append({
            "edge_type": t,
            "edges": len(e),
            "parents": len(out),
            "children": e.child.nunique(),
            "mean_children_per_parent": round(len(e) / len(out), 2),
            "parents_with_10+_children_%": round((out >= 10).mean() * 100, 2),
            "99th_percentile_children": int(out.quantile(0.99)),
            "max_children": int(out.iloc[0]),
            "children_with_2+_parents_of_this_type_%": round((e.child.value_counts() > 1).mean() * 100, 2),
            "longest_chain_in_layer": nx.dag_longest_path_length(g),
        })
    prof = pd.DataFrame(rows)
    names = list(parents)
    # share of the parents of layer A that are also parents in layer B
    overlap = pd.DataFrame([[round(len(parents[a] & parents[b]) / len(parents[a]) * 100, 1) for b in names] for a in names],
                           index=names, columns=names)
    in_layers = pd.Series([t for t in names for _ in parents[t]]).groupby(pd.Series([m for t in names for m in parents[t]]).values).size()
    multi = {"parents_total": len(in_layers), "parents_with_children_in_2+_types": int((in_layers >= 2).sum()),
             "%": round((in_layers >= 2).mean() * 100, 1)}
    return prof, overlap, multi


# 6. What merges change in the structure -----------------------------------------------------------------
def merge_effect(nodes, edges, seed=1, k=100):
    """Compare the undirected network with and without merge edges."""
    fam = dict(zip(nodes.id, nodes.families))
    indeg = edges.child.value_counts()
    rows = {"models_with_1_parent": int((indeg == 1).sum()), "models_with_2_parents": int((indeg == 2).sum()),
            "models_with_3+_parents": int((indeg >= 3).sum()), "max_parents": int(indeg.max())}
    # in-degree > 1 comes only from merges?
    multi = indeg[indeg > 1].index
    rows["models_with_2+_parents_%_of_them_with_a_merge_edge"] = round(
        edges[edges.child.isin(multi)].groupby("child").rel.apply(lambda s: (s == "merge").any()).mean() * 100, 1)

    res = {}
    for label, e in (("with_merges", edges), ("without_merges", edges[edges.rel != "merge"])):
        g = nx.Graph()
        g.add_nodes_from(nodes.id)
        g.add_edges_from(zip(e.parent, e.child))
        comps = list(nx.connected_components(g))
        # components that contain models of 2+ of the 4 families
        multi_fam = sum(len({f for m in c for f in fam[m].split(";") if f}) > 1 for c in comps if len(c) > 1)
        res[label] = {
            "components": len(comps),
            "biggest_component_models": max(len(c) for c in comps),
            "components_with_2+_families": multi_fam,
            "triangles": sum(nx.triangles(g).values()) // 3,
            "max_k_core": max(nx.core_number(g).values()),
        }
        if label == "with_merges":
            # betweenness (sampled): are merge children on more shortest paths than other models?
            big = g.subgraph(max(comps, key=len))
            bc = nx.betweenness_centrality(big, k=k, seed=seed)
            merge_child = set(edges[edges.rel == "merge"].child)
            m_bc = np.mean([v for n, v in bc.items() if n in merge_child] or [0])
            o_bc = np.mean([v for n, v in bc.items() if n not in merge_child])
            res[label]["mean_betweenness_merge_children"] = float(f"{m_bc:.3g}")
            res[label]["mean_betweenness_other_models"] = float(f"{o_bc:.3g}")
            res[label]["betweenness_ratio"] = round(m_bc / o_bc, 1) if o_bc else np.nan
    return pd.Series(rows), pd.DataFrame(res)


# Run -----------------------------------------------------------------------------------------------
def plot_mix(shares, version):
    ax = shares[TYPES[:4]].plot.barh(stacked=True, figsize=(8, 4), color=["#4C78A8", "#F58518", "#54A24B", "#E45756"])
    ax.set_xlabel("% of edges")
    ax.set_title(f"Edge types per family ({version})")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / f"{version}_edge_mix.png", dpi=150)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for version in VERSIONS:
        print(f"=== {version}")
        nodes, edges = load_tables(version)
        counts, shares = edge_mix(nodes, edges)
        counts.to_csv(OUT / f"{version}_edge_mix_counts.csv")
        shares.to_csv(OUT / f"{version}_edge_mix_percent.csv")
        plot_mix(shares, version)
        print(shares, "\n")

        profile = type_profile(nodes, edges)
        profile.to_csv(OUT / f"{version}_edge_type_profile.csv", index=False)
        print(profile.T, "\n")

        summary, same, multi_info, per_child = merges(nodes, edges)
        summary.to_csv(OUT / f"{version}_merge_bridges.csv")
        same.to_csv(OUT / f"{version}_merge_same_family.csv")
        pd.Series(multi_info).to_csv(OUT / f"{version}_merge_multi_family_models.csv", header=False)
        print(summary, "\n", same, "\n", multi_info, "\n")

        lay, overlap, multi_layer = layers(edges)
        lay.to_csv(OUT / f"{version}_layers.csv", index=False)
        overlap.to_csv(OUT / f"{version}_layer_overlap_parents_%.csv")
        pd.Series(multi_layer).to_csv(OUT / f"{version}_layer_parents_in_several_types.csv", header=False)
        print(lay.T, "\n", overlap, "\n", multi_layer, "\n")

        indeg_info, effect = merge_effect(nodes, edges)
        indeg_info.to_csv(OUT / f"{version}_in_degree.csv", header=False)
        effect.to_csv(OUT / f"{version}_merge_effect.csv")
        print(indeg_info, "\n", effect, "\n")
        per_child[per_child.kind == "parents in different families"].to_csv(
            OUT / f"{version}_merge_cross_family_children.csv", index=False)

        comm = communities(nodes, edges)
        pd.Series(comm).to_csv(OUT / f"{version}_communities.csv", header=False)
        print(comm, "\n")


if __name__ == "__main__":
    main()
