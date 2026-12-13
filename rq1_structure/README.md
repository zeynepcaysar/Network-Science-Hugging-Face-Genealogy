# RQ1 Structure

How are children counts distributed, and do the families branch out wide or grow in long chains?

## Scripts

Run from the repository root with the environment active:

```
python rq1_structure/degree_fits.py        # ~1 min
python rq1_structure/xmin_sensitivity.py   # ~2 min
python rq1_structure/sim_alpha.py          # ~2 min (no_swarm, 5 simulated families per family)
python rq1_structure/top_hubs.py           # ~1 min
python rq1_structure/tree_shape.py         # ~5 min (10 null networks per rule, family and version)
python rq1_structure/children_null.py      # ~1 min (10 null forests and 10 Yule trees per family and version)
python rq1_structure/tree_shape.py --runs 2 --versions no_swarm   # quick check
```

| File | Content |
| --- | --- |
| `rq1_metrics.py` | Measures used on real and simulated networks alike: children, parents, depth, family shape, depth profile, Gini |
| `degree_fits.py` | Part 1: discrete power-law fits of the children counts, compared with lognormal, truncated power law and exponential |
| `xmin_sensitivity.py` | Part 1b: alpha with xmin fixed at 1, 2, 5, 10, 20, 50, 100, 200, to check the tail fit does not hinge on the cutoff 20 |
| `sim_alpha.py` | Part 1c: the same xmin sweep on families regrown with linear preferential attachment (M1), compared with the real ones |
| `top_hubs.py` | Who the hubs are: top 10 models by children per family, marked official (uploaded by the family's own organisation) or not |
| `tree_shape.py` | Part 2: family shape compared with null networks grown on each family's own arrival schedule |
| `rq1_nulls.py` | Children-count null forest (cycle lemma) and Yule tree |
| `children_null.py` | Part 3: do the hubs sit closer to the roots than their children counts alone imply? Plus the Yule reference |

Tests: `python -m pytest tests/test_rq1_metrics.py tests/test_rq1_nulls.py tests/test_rq1_xmin.py`.

## Definitions

- **Children** of a model: its out-degree in the loaded version. Fits use models with at least one child.
- **Depth**: 0 for a family root, otherwise 1 + the smallest depth among the model's parents within the family.
  This is the depth `simulate` stores, so real and simulated families are measured alike. The pipeline's
  `generation` uses the nearest root of any family, so a few cross-family models differ (Sackin of Llama: 125,700
  here, 125,693 in `family_summary.csv`).
- **Multi-parent share**: models with two or more parents inside the family.
- **Sackin**: sum of the depths of all leaves; `mean_leaf_depth` is Sackin divided by the number of leaves.
- **Gini / top-1% share**: how unequally children are spread over the family's models.

## Degree fits (`degree_fits.py`)

Discrete power law with the Clauset-Shalizi-Newman method (`powerlaw` package). Two fits per family and version:

- `fit = all`: xmin chosen by minimum KS distance over all models with a child. The many small models set it (1-5).
- `fit = tail`: xmin searched from 20 children up, with at least 50 models above it. The CCDF bends upward above
  about 50 children, so the tail is reported separately.

`R_vs_*` > 0 favours the power law, < 0 the alternative; `p_vs_*` is the significance of the sign (Vuong).
`preferred_model` names the alternative with the strongest significant lead (p < 0.1), `power_law` if it beats all
three, otherwise `undecided`. Under linear preferential attachment with one parent per model the exponent is
2 + a > 2 (Price model), so `alpha_below_2` marks exponents that linear preferential attachment cannot produce.

`xmin_sensitivity.py` refits alpha with xmin fixed at each of 1, 2, 5, 10, 20, 50, 100 and 200 children (only when at
least 50 models lie above it). For a pure power law alpha stays flat; if it drifts with xmin, the distribution bends,
and a single alpha depends on where the fit starts. The plot shows whether the hub alpha falls below 2 over a range of
cutoffs rather than at 20 alone.

`sim_alpha.py` runs the same sweep on each family regrown with rule M1 (weight k + 1) on its own arrival schedule, as
in `tree_shape.py`. Linear preferential attachment should keep alpha at or above 2; a real hub alpha below the
simulated band is a tail that linear attachment alone does not produce.

## Null networks (`tree_shape.py`)

Each family is simulated on its own: `simulate(arrivals_like(load_net(version, families=[family])), rule, seed)`.
The null family has the same models, roots, arrival seconds and number of parents per model as the real one; only
the choice of parents is random among the family's earlier models.

- `M0`: uniform attachment.
- `M1`: linear preferential attachment, weight k + 1 (Price model).

Simulating the whole network at once would let random attachment move models between families and change their
sizes. `z = (observed - null mean) / null sd` over the runs; with sd = 0 (a null that never varies) z is empty.
`reference_trees.csv` gives single-root random recursive and Price trees of each family's size, for orientation only:
real families have 33-158 roots.

Seeds are label tuples (`("rq1", version, family, rule, run)`), so every run is reproducible with the pinned numpy.

## Children-count null and Yule (`children_null.py`)

The growth nulls above ask whether a simple growth rule produces families like ours. The children-count null asks
a different question: **given how many children every model has, are the hubs placed closer to the roots than
chance?** Each family is reduced to a forest (every model keeps the parent through which it is closest to a root, so
depths are unchanged; merges lose their other parent edges, 1-5% of the edges, see `edges_dropped`). The null forests
keep the roots and every model's number of children and place the other models uniformly at random (cycle lemma,
Dvoretzky & Motzkin 1947; Pitman 2006). `hub_mean_depth` is the mean depth of the top 1% non-root models by
children; `spearman_children_depth` the rank correlation of children and depth among non-root models.

The Yule tree (every split makes two children; Yule 1925) is the standard phylogenetic null and is reported for
reference only: it cannot have a model with thousands of children, so the real families are trivially flatter. Its
simulated Sackin index is checked against the expectation 2n sum_{i=2..n} 1/i (Kirkpatrick & Slatkin 1993).

Degree fits also give `z_vs_2` and `z_vs_wei_1_92`: the distance of alpha from 2 (the lower limit of linear
preferential attachment) and from Wei et al.'s 1.92, in standard errors.

## Outputs (`results/rq1/`)

| File | Content |
| --- | --- |
| `degree_fits.csv` | One row per version, family and fit (all / tail) |
| `ccdf_<version>.png` | Children CCDF per family with both fitted power laws |
| `top_hubs.csv`, `top_hubs_summary.csv` | Top 10 hubs per version and family; official share of the hubs and of all children |
| `sim_alpha.csv`, `sim_alpha_<version>.png` | Alpha per xmin for the real family and each M1 run |
| `xmin_sensitivity.csv`, `xmin_sensitivity.png` | Alpha with its 95% interval at each fixed xmin, per version and family |
| `tree_shape_observed.csv` | Shape measures of the real families |
| `tree_shape_null_runs.csv` | The same measures for every null network |
| `tree_shape_vs_null.csv` | Observed vs null mean and sd, with z, per measure |
| `depth_profile.csv`, `depth_profile_<version>.png` | Models per depth, observed vs null mean |
| `reference_trees.csv` | Single-root reference trees |
| `children_null_observed.csv`, `children_null_runs.csv`, `children_null_vs_observed.csv` | Real families as forests vs the children-count null |
| `yule_reference.csv` | Yule trees of each family's size, with the expected Sackin index |
| `branching.csv`, `branching_<version>.png` | Mean children per model at each depth, observed vs children-count null |
