"""RQ3 network pictures (full network). Run from the repo folder:   python rq3_edge_types/rq3_networks.py

Results go to results/rq3/:
  full_network_cross_family_merges.png  the merged models whose parents come from different families
  full_network_merge_effect.png         pieces of the network without / with merge links
  full_network_link_type_sample.png     sample of the Mistral family, links coloured by type (illustration)

The full network has about a million models, so these are focused pieces or samples, not the whole network.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import load_tables

OUT = Path(__file__).resolve().parents[1] / "results" / "rq3"
OUT.mkdir(parents=True, exist_ok=True)
FCOL = {"Llama": "#0072B2", "Mistral": "#E69F00", "Qwen": "#009E73", "Gemma": "#CC79A7",
        "several families": "#000000", "outside the 4 families": "#BBBBBB"}
TCOL = {"finetune": "#4C78A8", "adapter": "#F58518", "quantized": "#54A24B", "merge": "#E45756", "unknown": "#999999"}

nodes, edges = load_tables("full")
fam = dict(zip(nodes.id, nodes.families))


def fam_label(m):
    f = [x for x in fam.get(m, "").split(";") if x]
    return "outside the 4 families" if not f else (f[0] if len(f) == 1 else "several families")


# 1. Cross-family merges ----------------------------------------------------------------------
merge = edges[edges.rel == "merge"]
pf = merge.assign(pf=merge.parent.map(lambda m: frozenset(x for x in fam.get(m, "").split(";") if x)))
per_child = pf.groupby("child").pf.agg(list)
cross = [c for c, lst in per_child.items() if all(lst) and len(frozenset().union(*lst)) > 1]
print("cross-family merge models:", len(cross))
sub = merge[merge.child.isin(cross)]
g = nx.DiGraph(list(zip(sub.parent, sub.child)))
fig, ax = plt.subplots(figsize=(13, 8))
pos = nx.spring_layout(g.to_undirected(), seed=3, k=0.35, iterations=300)
nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#555555", alpha=0.8, arrows=True, arrowsize=9, width=0.9)
cset = set(cross)
nx.draw_networkx_nodes(g, pos, nodelist=[n for n in g if n in cset], ax=ax, node_color="#FFFFFF", edgecolors="#222222",
                       linewidths=1.2, node_size=110, node_shape="s")
for lab, col in FCOL.items():
    ns = [n for n in g if n not in cset and fam_label(n) == lab]
    if ns:
        nx.draw_networkx_nodes(g, pos, nodelist=ns, ax=ax, node_color=col, node_size=45, edgecolors="white", linewidths=0.4)
ax.set_axis_off()
handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in FCOL.items()]
handles += [Line2D([], [], marker="o", ls="", color="#666", ms=4, label="parent model"),
            Line2D([], [], marker="s", ls="", mfc="white", mec="#222", ms=8, label="merged model (child)")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, frameon=False, title="Parent models: colour = family")
ax.set_title(f"The {len(cross)} merged models whose parents come from different families (full network)\n"
             f"{g.number_of_nodes()} models, {g.number_of_edges()} merge links; arrows point from parent to merged model")
plt.tight_layout(); plt.savefig(OUT / "full_network_cross_family_merges.png", dpi=170); plt.close()

# 2. Merge effect on connectivity -------------------------------------------------------------
def comp_map(e):
    gg = nx.Graph(); gg.add_nodes_from(nodes.id); gg.add_edges_from(zip(e.parent, e.child))
    return {n: i for i, c in enumerate(sorted(nx.connected_components(gg), key=min)) for n in c}   # fixed order

comp_nom, comp_all = comp_map(edges[edges.rel != "merge"]), comp_map(edges)
size_nom = pd.Series(comp_nom).value_counts()
lab = pd.Series({n: fam_label(n) for n in nodes.id}).groupby(pd.Series(comp_nom)).agg(lambda s: s.value_counts().index[0])
m = merge.assign(a=merge.parent.map(comp_nom), b=merge.child.map(comp_nom))
m = m[m.a != m.b]
P = nx.Graph(); P.add_edges_from(zip(m.a, m.b))
main = max(nx.connected_components(P), key=len)
keep = sorted(c for c in main if size_nom[c] >= 2)
Q = P.subgraph(keep).copy()
print("pieces drawn:", Q.number_of_nodes(), "links between them:", Q.number_of_edges())
pos = nx.spring_layout(Q, seed=1, k=1.5 / np.sqrt(Q.number_of_nodes()), iterations=120)
sz = lambda c: 1.5 + 14 * np.log10(size_nom[c])
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax, with_links, title in ((axes[0], False, "Without merge links: separate pieces"),
                              (axes[1], True, "With merge links: one connected web")):
    if with_links:
        nx.draw_networkx_edges(Q, pos, ax=ax, edge_color="#E45756", alpha=0.25, width=0.35)
    for l, col in FCOL.items():
        ns = [c for c in Q if lab[c] == l]
        if ns:
            nx.draw_networkx_nodes(Q, pos, nodelist=ns, ax=ax, node_color=col, node_size=[sz(c) for c in ns], linewidths=0)
    ax.set_axis_off(); ax.set_title(title, fontsize=12)
axes[0].text(0.0, 0.0, f"largest single piece: {size_nom.iloc[0]:,} models", transform=axes[0].transAxes, fontsize=10)
axes[1].text(0.0, 0.0, f"largest merged piece: {int(size_nom[list(main)].sum()):,} models", transform=axes[1].transAxes, fontsize=10)
handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in FCOL.items()]
handles.append(Line2D([], [], color="#E45756", label="merge link between two pieces"))
axes[0].legend(handles=handles, loc="upper left", fontsize=8, frameon=False, title="Colour = main family of the piece")
fig.suptitle(f"Pieces of the network: models linked by fine-tune, adapter and quantisation links form separate pieces; merge links join them\n"
             f"(the {Q.number_of_nodes():,} pieces with at least 2 models that end up in the largest merged piece; dot size = number of models)", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "full_network_merge_effect.png", dpi=170); plt.close()

# 3. Link-type sample (Mistral) ---------------------------------------------------------------
fm = nodes[nodes.families == "Mistral"]
ids = set(fm.id)  # only used for membership tests
fe = edges[edges.parent.isin(ids) & edges.child.isin(ids)]
rng = np.random.default_rng(4)
outdeg = fe.parent.value_counts()
keep_edges = []
hubs = list(outdeg.index[:6])
for h in hubs:
    ch = fe[fe.parent == h]
    for t in ch.rel.unique():           # the same number of children of each type, so that every type is visible
        keep_edges.append(ch[ch.rel == t].sample(min(10, (ch.rel == t).sum()), random_state=1))
first = pd.concat(keep_edges)
# one more generation: children that have children themselves
nxt = []
for c in first.child.unique():
    ch = fe[fe.parent == c]
    if len(ch):
        nxt.append(ch.sample(min(4, len(ch)), random_state=1))
# some merge models with all their parents
mm = fe[fe.rel == "merge"]
mc = rng.choice(mm.child.unique(), 12, replace=False)
sample = pd.concat([first] + nxt + [mm[mm.child.isin(mc)]]).drop_duplicates(["parent", "child"])
g = nx.DiGraph()
for r in sample.itertuples():
    g.add_edge(r.parent, r.child, rel=r.rel)
deg = dict(outdeg)
pos = nx.kamada_kawai_layout(g.to_undirected()) if g.number_of_nodes() < 700 else nx.spring_layout(g.to_undirected(), seed=1)
fig, ax = plt.subplots(figsize=(11, 9))
for t, col in TCOL.items():
    es = [(u, v) for u, v, d in g.edges(data=True) if d["rel"] == t]
    if es:
        nx.draw_networkx_edges(g, pos, edgelist=es, ax=ax, edge_color=col, alpha=0.8, arrows=True, arrowsize=5, width=0.8)
nx.draw_networkx_nodes(g, pos, ax=ax, node_color="#444444", edgecolors="white", linewidths=0.3,
                       node_size=[8 + 6 * np.sqrt(deg.get(n, 0)) for n in g])
ax.set_axis_off()
ax.legend(handles=[Line2D([], [], color=c, lw=2, label=t.replace("quantized", "quantisation").replace("finetune", "fine-tune"))
                   for t, c in TCOL.items() if t != "unknown"] + [Line2D([], [], marker="o", ls="", color="#444", ms=4, label="node size = number of children")],
          loc="lower left", fontsize=9, frameon=False, title="Link type")
ax.set_title(f"Sample of the Mistral family: {g.number_of_nodes()} models, {g.number_of_edges()} links\n"
             "(illustration: the biggest parents with up to 10 children per type, plus some merged models)")
plt.tight_layout(); plt.savefig(OUT / "full_network_link_type_sample.png", dpi=170); plt.close()

