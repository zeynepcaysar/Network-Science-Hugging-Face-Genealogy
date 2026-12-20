# RQ3 Edge types

How do fine-tune, adapter, quantisation and merge links differ, and do merges connect families?

Uses edge attribute `rel` (corrected type); `rel_declared` is the tag as uploaded. `unknown` is a
small fifth type (< 0.5% of edges): links whose tag and model files do not tell the type.

Run from the repo folder (about 20 minutes for the three versions, the betweenness step is the slow part):

```
python rq3_edge_types/rq3.py
```

Every result is computed on all three versions (`full`, `no_swarm`, `quant_collapsed`) and saved to
`results/rq3/` as `<version>_<name>.csv`.

| Part | What it computes | Output |
| --- | --- | --- |
| 1. Edge mix | Edge types overall and per family (an edge counts for a family if its parent is in it) | `edge_mix_counts`, `edge_mix_percent`, `edge_mix.png` |
| 2. Edge-type profile | Per type: parents, children without children, top-10 parent share, pieces the type forms alone | `edge_type_profile` |
| 3. Merges as bridges | Families of the merge parents of each merge model; models in 2+ families | `merge_bridges`, `merge_same_family`, `merge_multi_family_models`, `merge_cross_family_children` |
| 4. Communities | Louvain vs family labels: share in own family, Normalized Mutual Information (NMI), Adjusted Rand Index (ARI), shuffled-label baseline | `communities` |
| 5. Layers | Each type as its own layer: degree tail, longest chain, overlap of parents between layers | `layers`, `layer_overlap_parents_%`, `layer_parents_in_several_types` |
| 6. Merge effect | Parents per model, triangles, max k-core, components and sampled betweenness, with and without merge edges | `merge_effect`, `in_degree` |

Network pictures (full network only; about 5 minutes):

```
python rq3_edge_types/rq3_networks.py
```

| Output in `results/rq3/` | What it shows |
| --- | --- |
| `full_network_cross_family_merges.png` | The merged models whose parents come from different families, with their parents coloured by family |
| `full_network_merge_effect.png` | The pieces of the network without and with merge links (pieces of 2+ models in the largest merged piece) |
| `full_network_link_type_sample.png` | Sample of the Mistral family with links coloured by type (illustration, not representative proportions) |

Main findings (full network, edge types corrected from the model files):

- Edge mix: adapters 42.0%, fine-tunes 31.8%, quantisations 20.9%, merges 5.3%. Adapters dominate Gemma (64%) and Qwen (57%); merges are most common in Mistral (18%) and Llama (12%).
- Adapters (99.4%) and quantisations (98.4%) are almost always dead ends; merge models keep having children (41% dead ends).
- Only 40 of 17,336 merge models have parents in different families; 71% have a parent outside the four families.
- Merge edges join the largest piece of the undirected network from 44,366 to 491,262 models and put all four families in one piece.
- Louvain communities stay inside families (99.7%), but there are about 45,000 of them, so ARI is low (0.07) while NMI is 0.40 (shuffled: 0.0004).

