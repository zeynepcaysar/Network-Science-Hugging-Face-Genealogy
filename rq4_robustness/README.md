# RQ4 Robustness

When models are removed at random, or the biggest hubs first, how much of each family loses its link to the original base model?

Run from the repo folder (about 1.5 minutes for the three versions):

```
python rq4_robustness/rq4.py
```

Every result is computed on all three versions (`full`, `no_swarm`, `quant_collapsed`) and saved to
`results/rq4/`.

How it works:

- One family at a time. Its base models (generation 0) are never removed.
- Remove a share of the other models, either at random (mean and sd of 20 runs) or the models with the
  most children first (ties broken at random).
- A remaining model is *still linked* if a path of remaining models leads from a base model to it.
  Measure: share of the remaining models that are still linked.
- Done with all edges and again without merge edges (a model with only merge parents is then cut off
  from the start, so that curve can begin below 100%).
- **Missing-link check:** some real parent links may not be declared on the Hub, so 10% and 30%
  of all edges are deleted at random first and the experiment is repeated (10 random runs).

| Output | Content |
| --- | --- |
| `<version>_curves.csv`, `<version>_summary.csv`, `<version>_robustness.png` | Main experiment: full curves, key numbers per family, plot |
| `<version>_missing_links_curves.csv`, `<version>_missing_links_summary.csv`, `<version>_robustness_missing_links.png` | Missing-link check (`missing_edges` = 0, 0.1, 0.3) |

Network picture (full network only, about 1 minute):

```
python rq4_robustness/rq4_networks.py
```

`results/rq4/full_network_hub_removal_sample.png` draws a sample of the Mistral family (random models plus all
their ancestors) intact, after removing its 10 biggest hubs and after removing 10 random models. The percentages in
its titles are computed on the whole family; the drawing itself is only an illustration.

Main findings (full network): a random 10% removal leaves about 90% of the remaining models linked, but
removing the 10 biggest hubs leaves 62-80% and 1% of the models (hubs first) leaves 38-60%. Merge edges
matter most for Llama and Mistral (start at 88% and 78% without them). The ranking random vs hubs first is
the same with 10% or 30% of the edges missing.

