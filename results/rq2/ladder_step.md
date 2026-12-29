# The simulator step of the ladder (plan 08-06)

The batch-size check of Phase 3 was run again under the measured parameters of the ladder. Every rung was grown at the default step (0.000625) divided by 1, 2, 4, ... (the rungs with an age curve up to 32, the others up to 4), pooled and per family, on no_swarm. A step passes a statistic when the shift of its median from the next finer step and from the finest one is strictly below a quarter of the 2.5 to 97.5% band of the finer ensemble, for every rung of its class and every counted statistic (degree shape, leaf share, top-10 share, mean of the monthly top-20 overlaps, depth). The step is then compared with the next finer one on full and quant_collapsed as well. The step follows from the rule in `choose()`, which was committed before the run; it was not picked by hand and not after a score.

## Chosen steps

| class | divisor | step | checked on |
|---|---|---|---|
| rungs with aging (M3 and the joint fit) | 1 | 0.000625 | no_swarm, full, quant_collapsed |
| rungs without aging (M0, M1, M1', M2, fitness without popularity) | 4 | 0.00015625 | not checked: the finest step that was run |

- rungs with aging (M3 and the joint fit): step 1/1 of the default; the default step passes.
- rungs without aging (M0, M1, M1', M2, fitness without popularity): step 1/4 of the default; every coarser step (1/1, 1/2) failed a counted statistic of a rung against a finer step on one of the versions; no step passed, so the finest one that was run (1/4) is used and it has no finer one beside it, which means that convergence is not shown.
  Rows that failed (counted statistics, ratio not below 0.25):
  - full M0 top20_overlap: step 1/2 against 1/4, ratio 0.25
  - quant_collapsed M0 top20_overlap: step 1/1 against 1/2, ratio 0.333
  Largest counted ratio among all other rows of the class: 0.194 (full M1 degree_shape, step 1/1 against 1/2).

## Largest ratio per version, rung and step

Ratio of the shift to the finer band; the rule needs every counted ratio below 0.25.

| version | class | rung | step | against | largest counted ratio | statistic |
|---|---|---|---|---|---|---|
| full | aged | M3 | 1/1 | 1/2 | 0.0532 | top20_overlap |
| full | aged | joint | 1/1 | 1/2 | 0.0864 | degree_shape |
| full | aging_free | M0 | 1/1 | 1/2 | 0.167 | top20_overlap |
| full | aging_free | M0 | 1/2 | 1/4 | 0.25 | top20_overlap |
| full | aging_free | M1 | 1/1 | 1/2 | 0.194 | degree_shape |
| full | aging_free | M1 | 1/2 | 1/4 | 0.081 | degree_shape |
| full | aging_free | M1p | 1/1 | 1/2 | 0.0353 | degree_shape |
| full | aging_free | M1p | 1/2 | 1/4 | 0.102 | top20_overlap |
| full | aging_free | M2 | 1/1 | 1/2 | 0.0651 | top20_overlap |
| full | aging_free | M2 | 1/2 | 1/4 | 0.0777 | top20_overlap |
| full | aging_free | gamma | 1/1 | 1/2 | 0.186 | leaf_share |
| full | aging_free | gamma | 1/2 | 1/4 | 0.157 | degree_shape |
| no_swarm | aged | M3 | 1/1 | 1/2 | 0.118 | top10_share |
| no_swarm | aged | M3 | 1/1 | 1/32 | 0.16 | top10_share |
| no_swarm | aged | M3 | 1/2 | 1/4 | 0.0685 | degree_shape |
| no_swarm | aged | M3 | 1/2 | 1/32 | 0.121 | leaf_share |
| no_swarm | aged | M3 | 1/4 | 1/8 | 0.08 | top10_share |
| no_swarm | aged | M3 | 1/4 | 1/32 | 0.137 | leaf_share |
| no_swarm | aged | M3 | 1/8 | 1/16 | 0.0996 | degree_shape |
| no_swarm | aged | M3 | 1/8 | 1/32 | 0.109 | leaf_share |
| no_swarm | aged | M3 | 1/16 | 1/32 | 0.0936 | leaf_share |
| no_swarm | aged | joint | 1/1 | 1/2 | 0.115 | top10_share |
| no_swarm | aged | joint | 1/1 | 1/32 | 0.186 | leaf_share |
| no_swarm | aged | joint | 1/2 | 1/4 | 0.112 | top20_overlap |
| no_swarm | aged | joint | 1/2 | 1/32 | 0.209 | degree_shape |
| no_swarm | aged | joint | 1/4 | 1/8 | 0.0771 | top20_overlap |
| no_swarm | aged | joint | 1/4 | 1/32 | 0.0966 | degree_shape |
| no_swarm | aged | joint | 1/8 | 1/16 | 0.115 | leaf_share |
| no_swarm | aged | joint | 1/8 | 1/32 | 0.083 | leaf_share |
| no_swarm | aged | joint | 1/16 | 1/32 | 0.0335 | leaf_share |
| no_swarm | aging_free | M0 | 1/1 | 1/2 | 0.0309 | depth |
| no_swarm | aging_free | M0 | 1/1 | 1/4 | 0.0432 | depth |
| no_swarm | aging_free | M0 | 1/2 | 1/4 | 0.0257 | leaf_share |
| no_swarm | aging_free | M1 | 1/1 | 1/2 | 0.153 | degree_shape |
| no_swarm | aging_free | M1 | 1/1 | 1/4 | 0.0592 | leaf_share |
| no_swarm | aging_free | M1 | 1/2 | 1/4 | 0.0412 | leaf_share |
| no_swarm | aging_free | M1p | 1/1 | 1/2 | 0.107 | degree_shape |
| no_swarm | aging_free | M1p | 1/1 | 1/4 | 0.131 | degree_shape |
| no_swarm | aging_free | M1p | 1/2 | 1/4 | 0.0335 | leaf_share |
| no_swarm | aging_free | M2 | 1/1 | 1/2 | 0.0688 | top20_overlap |
| no_swarm | aging_free | M2 | 1/1 | 1/4 | 0.0809 | top20_overlap |
| no_swarm | aging_free | M2 | 1/2 | 1/4 | 0.0146 | degree_shape |
| no_swarm | aging_free | gamma | 1/1 | 1/2 | 0.13 | top20_overlap |
| no_swarm | aging_free | gamma | 1/1 | 1/4 | 0.107 | top20_overlap |
| no_swarm | aging_free | gamma | 1/2 | 1/4 | 0.0399 | degree_shape |
| quant_collapsed | aged | M3 | 1/1 | 1/2 | 0.0682 | leaf_share |
| quant_collapsed | aged | joint | 1/1 | 1/2 | 0.112 | degree_shape |
| quant_collapsed | aging_free | M0 | 1/1 | 1/2 | 0.333 | top20_overlap |
| quant_collapsed | aging_free | M0 | 1/2 | 1/4 | 0.0987 | degree_shape |
| quant_collapsed | aging_free | M1 | 1/1 | 1/2 | 0.0837 | degree_shape |
| quant_collapsed | aging_free | M1 | 1/2 | 1/4 | 0.125 | leaf_share |
| quant_collapsed | aging_free | M1p | 1/1 | 1/2 | 0.097 | top20_overlap |
| quant_collapsed | aging_free | M1p | 1/2 | 1/4 | 0.035 | top20_overlap |
| quant_collapsed | aging_free | M2 | 1/1 | 1/2 | 0.0727 | degree_shape |
| quant_collapsed | aging_free | M2 | 1/2 | 1/4 | 0.167 | degree_shape |
| quant_collapsed | aging_free | gamma | 1/1 | 1/2 | 0.0394 | leaf_share |
| quant_collapsed | aging_free | gamma | 1/2 | 1/4 | 0.136 | degree_shape |

## The overlap: the mean here, the median in the scores

The top-20 overlap of a network enters this check as the mean of the monthly overlaps, because their median moves on a coarse grid. The validation table and the two hold-out tests score the median. In ladder_step.csv the median is shown and not counted (top20_overlap_median). Its rows that do not pass (tolerance 0.25):

- no_swarm M3: step 1/1 against 1/2, ratio 0.392 (shift 0.025)
- no_swarm M3: step 1/2 against 1/4, ratio 0.323 (shift 0.025)

So with the median in place of the mean, the rungs with aging would not have passed at the committed step 1/1. This was seen after the scores; the step was not changed and no network was grown again because of it.

## Which offset M1 and M2 had here

M1 and M2 were grown for this check with the offset a of the headline kernel row, which was fitted together with a free beta, and M2 with the fitness spread read under that kernel. On 2026-12-27, after the scores, both were corrected to the a that is fitted at beta 1, the beta they grow with (ladder_params.csv). The check was not run again: its networks and its tables are those of the earlier offset, and the step it chose is used for the corrected rungs without a check of their own.

## What this table is and is not

- The design is 30 seeds per step (1401 to 1430). They calibrate the simulator and report no rung, so this stage does not claim the 100-seed requirement: 30 are enough for a shift criterion, because the random error of the difference between two medians of 30 networks is about 9% of the band while the tolerance is 25%, and a chance fail can only choose a finer step. No result of the run is reported as an ensemble. This run used 30 seeds.
- This stage never reads the real network and prints no value of it: it holds shifts, bands and ratios of simulated statistics only (D-07).
- The four matched base models (Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Gemma-2-9B) have no rows here: a simulated network has no base subtrees, and the stage never reads the real network that would define them. The step is checked on the pooled network and on the four family networks.
- A step that is chosen because it is the finest one that was run has no finer one beside it; the note above says when that happened. A class that passes at a coarser step shows convergence against the next finer step and against the finest one.
- One step per class is used for all three versions, the hold-out tests and the diagnostics; the hold-out networks get no check of their own.
- Rule stamp of the closed degree-shape rule: e5bf8b025724d101df98add20c3e38f0.
