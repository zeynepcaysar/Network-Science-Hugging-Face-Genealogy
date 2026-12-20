"""RQ4 network picture (full network). Run from the repo folder:   python rq4_robustness/rq4_networks.py

Result: results/rq4/full_network_hub_removal_sample.png
A sample of the Mistral family (random models plus all their ancestors, so that the paths to the base models
are kept), drawn intact, after removing the 10 biggest hubs, and after removing 10 random models. The
percentages in the titles are computed on the whole family; the drawing is only an illustration.
"""
from pathlib import Path
import sys
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import load_tables

OUT = Path(__file__).resolve().parents[1] / "results" / "rq4"
OUT.mkdir(parents=True, exist_ok=True)

nodes, edges = load_tables("full")
fm = nodes[nodes.families == "Mistral"]
ids = sorted(fm.id)                     # sorted, so that the sample is the same in every run
fe = edges[edges.parent.isin(set(ids)) & edges.child.isin(set(ids))]
outdeg = fe.parent.value_counts()
rng = np.random.default_rng(4)

G = nx.DiGraph(); G.add_nodes_from(ids); G.add_edges_from(zip(fe.parent, fe.child))
roots = set(fm[fm.generation == 0].id)

def linked(removed):
    keep = G.subgraph(set(G) - removed)
    reach = set()
    for r in roots - removed:
        reach.add(r)
    seen = set(reach)
    stack = list(reach)
    while stack:
        u = stack.pop()
        for v in G.successors(u):
            if v not in removed and v not in seen:
                seen.add(v); stack.append(v)
    return seen, len(seen) / (G.number_of_nodes() - len(removed))

K = 10
cand = [n for n in outdeg.index if n not in roots]
hubs10 = set(cand[:K])
rnd10 = set(rng.choice(sorted(n for n in G if n not in roots), K, replace=False))
_, share_h = linked(hubs10); _, share_r = linked(rnd10)
print("Mistral: still linked after 10 hubs:", round(share_h * 100, 1), "after 10 random:", round(share_r * 100, 1))
# sample: random models plus all their ancestors, so that reachability is kept
nonroot = sorted(n for n in G if n not in roots)
pick = list(rng.choice(nonroot, 450, replace=False))
vis = set(pick)
for p in pick:
    vis |= nx.ancestors(G, p)
vis |= hubs10
H = G.subgraph(vis)
print("sample drawn:", H.number_of_nodes(), "models")
pos = nx.spring_layout(H.to_undirected(), seed=5, k=0.12, iterations=150)
hubs_in = hubs10 & set(H)
# random panel: 10 random models taken from the drawn sample, so that the effect on the picture is visible
rnd_draw = set(rng.choice(sorted(n for n in H if n not in roots and n not in hubs10), K, replace=False))
_, share_r = linked(rnd_draw)   # share for exactly the models that are drawn as removed
print('random panel, whole family:', round(share_r*100,1))
panels = [("Intact network", set(), None), (f"After removing the {K} biggest hubs", hubs10, share_h),
          (f"After removing {K} random models", rnd_draw, share_r)]
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, (title, removed, share) in zip(axes, panels):
    reach, _ = linked(removed)
    nx.draw_networkx_edges(H.subgraph(set(H) - removed), pos, ax=ax, edge_color="#BBBBBB", alpha=0.5, arrows=False, width=0.4)
    ok = [n for n in H if n in reach and n not in roots]
    cut = [n for n in H if n not in reach and n not in removed]
    nx.draw_networkx_nodes(H, pos, nodelist=cut, ax=ax, node_color="#D55E00", node_size=7, linewidths=0)
    nx.draw_networkx_nodes(H, pos, nodelist=ok, ax=ax, node_color="#0072B2", node_size=7, linewidths=0)
    nx.draw_networkx_nodes(H, pos, nodelist=list(roots & set(H) - removed), ax=ax, node_color="black", node_size=40, node_shape="*")
    if removed:
        nx.draw_networkx_nodes(H, pos, nodelist=list(removed), ax=ax, node_color="white", edgecolors="black", node_size=45, node_shape="X", linewidths=0.9)
    n_cut, n_all = len(cut), len(set(H) - removed)
    sub = f"{n_cut} of {n_all} drawn models cut off"
    if share is not None:
        sub += f"\nwhole family (all {G.number_of_nodes():,} models): {share*100:.0f}% of the remaining models still linked"
    ax.set_title(f"{title}\n{sub}", fontsize=10); ax.set_axis_off()
axes[0].legend(handles=[Line2D([], [], marker="*", ls="", color="black", label="base model"),
                        Line2D([], [], marker="o", ls="", color="#0072B2", label="still linked to a base model"),
                        Line2D([], [], marker="o", ls="", color="#D55E00", label="cut off from every base model"),
                        Line2D([], [], marker="X", ls="", color="black", mfc="white", label="removed")],
               loc="lower left", fontsize=8, frameon=False)
fig.suptitle(f"Mistral family: a sample of {H.number_of_nodes()} models and the paths that lead to them from the base models", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "full_network_hub_removal_sample.png", dpi=170); plt.close()
print("done")
