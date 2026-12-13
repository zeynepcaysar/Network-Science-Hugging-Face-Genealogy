"""RQ1: who are the hubs? Top models by children per family, marked official or community.

A model is "official" when it is uploaded by its family's own organisation (meta-llama, mistralai, Qwen, google),
the same organisations whose models form data/roots.jsonl. For every version and family the script lists the TOP_N
models with the most children, and summarises the hubs: of the top-1% models by children, how many are official
and what share of the hubs' children they hold.

Run from the repository root:  python rq1_structure/top_hubs.py
Writes results/rq1/top_hubs.csv (TOP_N rows per version and family) and results/rq1/top_hubs_summary.csv
"""
import numpy as np
import pandas as pd

from load import VERSIONS, load_net, save_table
from rq1_metrics import FAMILIES, depth_from_roots, family_mask, in_degree, out_degree

TOP_N = 10
OFFICIAL_ORGS = {"Llama": "meta-llama", "Mistral": "mistralai", "Qwen": "Qwen", "Gemma": "google"}


def is_official(ids, family):
    """True for ids uploaded by the family's own organisation."""
    return pd.Series(ids).str.split("/").str[0].eq(OFFICIAL_ORGS[family]).to_numpy()


def summarise(k, official, top_share=0.01):
    """Official share among the top `top_share` models by children (models with >= 1 child), by count and by children."""
    order = np.argsort(-k, kind="stable")
    n_top = max(1, int(np.ceil(top_share * (k > 0).sum())))
    top = order[:n_top]
    return {"hubs_top1pct": n_top, "hubs_official": int(official[top].sum()),
            "hubs_official_share": official[top].mean(),
            "hub_children_official_share": k[top][official[top]].sum() / k[top].sum(),
            "family_children_official_share": k[official].sum() / k.sum(),
            "official_models_share": official.mean()}


def main():
    top_rows, summary = [], []
    for version in VERSIONS:
        net = load_net(version)
        ids = net.nodes["id"].to_numpy(object)
        k_all, parents, depth = out_degree(net), in_degree(net), depth_from_roots(net)
        for family in FAMILIES:
            idx = np.flatnonzero(family_mask(net, family))
            k, official = k_all[idx], is_official(ids[idx], family)
            total = k.sum()
            for rank, j in enumerate(np.argsort(-k, kind="stable")[:TOP_N], start=1):
                top_rows.append({"version": version, "family": family, "rank": rank, "id": ids[idx[j]],
                                 "children": int(k[j]), "share_of_family_children": k[j] / total,
                                 "official": bool(official[j]), "root": bool(parents[idx[j]] == 0),
                                 "depth": int(depth[idx[j]])})
            s = summarise(k, official)
            top = [r for r in top_rows if r["version"] == version and r["family"] == family]
            summary.append({"version": version, "family": family, "top10_official": sum(r["official"] for r in top),
                            "top10_children_share": sum(r["share_of_family_children"] for r in top), **s})
            print(f"{version:16s} {family:8s} top-10 official {summary[-1]['top10_official']}/10, "
                  f"top-1% hubs official {s['hubs_official']}/{s['hubs_top1pct']}, "
                  f"their share of hub children {s['hub_children_official_share']:.2f}", flush=True)

    save_table(pd.DataFrame(top_rows), "top_hubs", "rq1")
    path = save_table(pd.DataFrame(summary), "top_hubs_summary", "rq1")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
