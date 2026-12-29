# Do the main results hold on all three versions of the network?

The network is studied in three versions: all models (full), without the automated adapter uploads (no_swarm), and with quantised copies merged into the model they copy (quant_collapsed). The first table has one row per result, with its value on each version. This note computes no new estimate: every value is read from a result file that another script wrote.

"Same reading?" asks whether the question in "How it was compared" gets the same answer on all three versions.

## Words used in the tables

- **Beta**: how strongly the chance of a new child grows with the children a model already has (1 = in proportion).
- **Fitness**: something about a model itself that goes with more children than its popularity explains. **Aging**: older models gain children more slowly.
- The **limit** of phi comes from simulated networks: above it, the rule reads fitness.
- **Intervals** in square brackets are 95% intervals. **p** is a p-value.
- A **band** is the range that 95% of the simulated networks of one growth model give.
- **Growth models** are rules to grow a simulated network: M0 = random choice, M1 = popularity alone, M1' = popularity with its measured exponent, M2 = popularity and fitness, M3 = popularity, fitness and aging, joint = popularity and aging (the joint fit), gamma = fitness alone, without popularity.
- A growth model **fails** a statistic when the real network lies outside what its simulated networks give. The five statistics are the shape of the children counts, the share of models without children, the share of links to the top 10 models, the month-to-month overlap of the top 20, and the depth of the trees.
- **One family left out**: a growth model gets its values from the other families and is then compared with the family that was left out. **Forecast**: the values come from the data before a cutoff date, and the model is compared with the twelve months after it.
- A **redraw** takes the simulated networks again at random, to see whether a result stays.

## The main results

| Result | full | no_swarm | quant_collapsed | Same reading? | How it was compared | Where |
|---|---|---|---|---|---|---|
| Kernel exponent beta, four families pooled (1 means: in proportion to popularity) | 1.01 [0.922, 1.09], p 0.781 | 1.01 [0.919, 1.09], p 0.844 | 1 [0.955, 1.06], p 0.955 | yes | Is p below 0.05? (p tests whether beta differs from 1) | [kernel_families.md](kernel_families.md) |
| Kernel exponent beta with the age of the parent held fixed | 1.25 [1.18, 1.34] | 1.26 [1.19, 1.33] | 1.22 [1.17, 1.3] | yes | Is the whole interval above 1? | [kernel_age.md](kernel_age.md) |
| Beta of official parents against beta of community parents | differ: official 0.775, community 0.993 (p 0.0264) | differ: official 0.754, community 1 (p 0.00646) | differ: official 0.752, community 1.01 (p 4.79e-06) | yes | The verdict written in the result file | [kernel_official.md](kernel_official.md) |
| Label of the fitness rule on the real network | popularity and fitness (M2), read together with the row on networks that age | popularity and fitness (M2), read together with the row on networks that age | popularity and fitness (M2), read together with the row on networks that age | yes | The label written in the result file | [fitness.md](fitness.md) |
| Fitness spread phi (how much more models differ in new children than popularity explains) | 0.0416 (limit 0.0253) | 0.0503 (limit 0.0218) | 0.0667 (limit 0.0269) | yes | Is phi above its limit? | [fitness.md](fitness.md) |
| Gain in predicting later children from a model's earlier fitness | 0.0777 [0.0343, 0.121]; shuffled 0.0416 | 0.0738 [0.038, 0.109]; shuffled 0.00481 | 0.0888 [0.044, 0.13]; shuffled 0.0393 | yes | Is the gain above what shuffled fitness values give (95th percentile)? | [fitness.md](fitness.md) |
| Fitness goes with downloads per day (rank correlation) | 0.345 [0.307, 0.383] | 0.344 [0.303, 0.381] | 0.333 [0.276, 0.389] | yes | Is the whole interval above 0? | [fitness_outside.md](fitness_outside.md) |
| Aging with beta free: ages at which models gain children more slowly than in nearly all simulated networks without aging | from 60 days on | from 60 days on | from 60 days on | yes | The same ages? | [aging.md](aging.md) |
| Aging with beta fixed at 1: the same claim | from 60 to 90 days | in no age bin | from 60 to 90 days | no | The same ages? | [aging.md](aging.md) |
| The fitness rule on simulated networks that age and have no fitness | 9 of 10 read as fitness: the rule is fooled | 9 of 10 read as fitness: the rule is fooled | 10 of 10 read as fitness: the rule is fooled | yes | Is at least one such network read as fitness? | [aging_rule.md](aging_rule.md) |
| Hub turnover: share of a month's top 20 that was in the top 20 the month before (median) | 0.6; popularity alone 0.85 to 0.95, fitness alone 0.1 to 0.226 | 0.6; popularity alone 0.85 to 0.95, fitness alone 0.1 to 0.176 | 0.65; popularity alone 0.748 to 0.95, fitness alone 0.25 to 0.376 | yes | Is the real value below popularity alone and above fitness alone? | [hubs.md](hubs.md) |
| Share of new links that go to models younger than 90 days, last 12 months | 27.6% (without aging at most 11.6%) | 27.7% (without aging at most 16.7%) | 14.5% (without aging at most 10.7%) | yes | Is the real value above all four networks without aging? | [first_movers.md](first_movers.md) |
| Growth models: statistics that each model fails, of 5 | M0 5, M1 5, M1' 5, M2 4, M3 5, joint 5, gamma 5 | M0 5, M1 5, M1' 5, M2 4, M3 5, joint 4, gamma 5 | M0 5, M1 5, M1' 5, M2 3, M3 5, joint 4, gamma 5 | yes | Does some model pass all five? | [ladder_table.md](ladder_table.md) |
| Popularity and aging (joint fit) against popularity, fitness and aging (M3): which is closer | joint fit closer, 3 to 2; kept in 100.0% of redraws | joint fit closer, 3 to 2; weak: kept in 71.1% of redraws | joint fit closer, 4 to 1; kept in 100.0% of redraws | yes | Which model wins at least 3 of 5? Weak: it has only 3 wins and some redraws lose one | [ladder_table.md](ladder_table.md) |
| One family left out: comparisons that each model fails, of 20 | M0 20, M1 16, M2 13, M3 15, joint 15 | M0 20, M1 15, M2 13, M3 14, joint 16 | M0 20, M1 16, M2 10, M3 15, joint 15 | yes | Which model fails least? | [family_holdout.md](family_holdout.md) |
| Forecast of twelve months: statistics that each model fails, of 5 | M0 5, M1 5, joint 5; M2, M3: no forecast | M0 5, M1 5, joint 3; M2, M3: no forecast | M0 5, M1 5, joint 5; M2, M3: no forecast | yes | Does some model with a forecast pass all five? | [forecast.md](forecast.md) |
| Tail exponent of the children counts, beside popularity alone | 1.94, inside 1.93 to 1.99 | 1.95, below 1.97 to 2.01 | 1.77, below 1.86 to 1.95 | no | Is the real value below, inside or above the band? | [alpha_diag.md](alpha_diag.md) |

"Same reading" is not the same number: a "yes" says only that the question in "How it was compared" has the same answer on all three versions. The results say what the data are consistent with, not why models gain children.

**No: aging with beta fixed at 1.** What differs: the ages at which the claim holds are "from 60 to 90 days" on full, "in no age bin" on no_swarm and "from 60 to 90 days" on quant_collapsed. With beta free they are "from 60 days on" on all three versions. What it means: with beta held at 1 the claim is smaller and not the same everywhere. The claim that older models gain children more slowly needs beta to be free. Quote it only with this condition. With beta fixed at 1 there is no age at which it holds on all three versions.

**No: tail exponent.** The tail exponent says how fast the number of models falls as the number of children grows. What differs: compared with the band of popularity alone, the real value is inside it on full, below it on no_swarm and below it on quant_collapsed. The real values are 1.94 on full, 1.95 on no_swarm and 1.77 on quant_collapsed. What it means: we cannot say for all three versions that popularity alone gives this exponent, and we cannot say that it does not. The exponent is a diagnostic: a value inside the band is no support for a model, and a value outside it is no case against one. The fit of the exponent carries the label "shared fit: agreed within the team".

**The label of the fitness rule.** The fitness rule also reads fitness in simulated networks that only age and have no fitness. So the label does not show that fitness is there: we cannot separate fitness from aging.

**Young models.** The answer in the table is the same on all three versions, but the change over time is not. From 2024 to the last 12 months of the data, the share of new links to models younger than 90 days went from 20.3% to 27.6% on full, from 57.8% to 27.7% on no_swarm and from 14.1% to 14.5% on quant_collapsed.

**On no_swarm, the result that the joint fit is closer than M3 is weak.** One vote decides it: the joint fit is closer on 3 of the five statistics and needs 3. When the simulated networks are drawn again at random, it keeps enough wins in 71.1% of the redraws. The forecast cannot support it: in a test on simulated networks, networks grown by the joint fit miss their own forecast in 29 of 60 comparisons.

**No forecast for M2 and M3, the two growth models with fitness.** The reason: the fitness of the models at the cutoff did not pass the check on planted networks. The cutoff is the date where the forecast starts. A planted network is a simulated network whose values we know.

## Families and matched base models

The first four rows are model families. The last four are the matched base models: each base model, its instruct version and everything built below them.

- **Beta at a fixed age**: the kernel beta with the age of the parent held fixed. **Held-out gain**: how much better later children are predicted when the earlier fitness of each model is known.
- **Hubs**: for a family, the share of its own monthly top 20 that was in the top 20 the month before (median). For a base model row, the number of months in which the base model itself, without its instruct version, was in the monthly top 20 of the four families together. The top 20 counts new children.
- **Fails of 5, family left out**: one number per growth model, in the order M0, M1, M2, M3, joint.
- **Tail exponent**: how fast the number of models falls as the number of children grows. The way of fitting it carries the label "shared fit: agreed within the team".

### full

| Group | Kernel beta | Beta at a fixed age | Fitness spread phi | Held-out gain | Beta, joint fit with age | Hubs | Fails of 5, family left out | Tail exponent |
|---|---|---|---|---|---|---|---|---|
| Llama | 1.06 [0.899, 1.21] | not computed (a) | 0.0542 | 0.0772 [0.0242, 0.124] | 1.35 [1.22, 1.46] | 0.75 | 5, 4, 3, 3, 4 | 2 |
| Mistral | 1.03 [0.758, 1.27] | not computed (a) | 0.0372 | 0.0506 [-0.0085, 0.108] | 1.31 [0.971, 1.56] | 0.5 | 5, 5, 4, 5, 4 | 2.04 |
| Qwen | 1.02 [0.921, 1.11] | not computed (a) | 0.0358 | 0.0571 [0.00756, 0.102] | 1.35 [1.28, 1.41] | 0.65 | 5, 4, 3, 4, 4 | 1.89 |
| Gemma | 1.09 [0.916, 1.26] | not computed (a) | 0.0189 | 0.0213 [-0.0316, 0.0535] | 1.37 [1.21, 1.51] | 0.7 | 5, 3, 3, 3, 3 | 1.92 |
| Llama-3.1-8B | 0.829 [0.383, 1.38] | 1.13 [0.633, 1.7] | 0.0596 | 0.0932 [0.0329, 0.207] | 1.17 [0.626, 1.72] | 16 months | not computed (b) | 2.14 |
| Mistral-7B | 0.981 [0.693, 1.43] | 1.3 [0.862, 1.98] | 0.0445 | 0.0231 [-0.0478, 0.0627] | 1.3 [0.862, 1.98] | 12 months | not computed (b) | 1.99 |
| Qwen2.5-7B | 0.676 [0.191, 1.2] | 0.984 [0.484, 1.5] | 0.0348 | 0.0956 [0.0347, 0.177] | 1.1 [0.547, 1.66] | 8 months | not computed (b) | 1.97 |
| Gemma-2-9B | 1.15 [0.194, 2.48] | 1.97 [0.204, 3.58] | 0.0126 | 0.0937 [-0.153, 0.144] | 2.06 [0.192, 3.63] | 0 months | not computed (b) | 2.07 |

### no_swarm

| Group | Kernel beta | Beta at a fixed age | Fitness spread phi | Held-out gain | Beta, joint fit with age | Hubs | Fails of 5, family left out | Tail exponent |
|---|---|---|---|---|---|---|---|---|
| Llama | 1.06 [0.915, 1.22] | not computed (a) | 0.0542 | 0.0772 [0.026, 0.122] | 1.35 [1.23, 1.46] | 0.75 | 5, 3, 3, 3, 5 | 2 |
| Mistral | 1.03 [0.775, 1.27] | not computed (a) | 0.0372 | 0.0506 [-0.00553, 0.101] | 1.31 [0.951, 1.57] | 0.5 | 5, 4, 3, 4, 4 | 2.04 |
| Qwen | 1.02 [0.921, 1.12] | not computed (a) | 0.0629 | 0.0523 [0.00917, 0.0902] | 1.34 [1.27, 1.4] | 0.65 | 5, 4, 4, 4, 3 | 1.89 |
| Gemma | 1.09 [0.917, 1.28] | not computed (a) | 0.0243 | 0.00894 [-0.0177, 0.0373] | 1.36 [1.22, 1.5] | 0.7 | 5, 4, 3, 3, 4 | 1.94 |
| Llama-3.1-8B | 0.829 [0.409, 1.4] | 1.13 [0.642, 1.8] | 0.0596 | 0.0932 [0.035, 0.214] | 1.17 [0.654, 1.85] | 17 months | not computed (b) | 2.14 |
| Mistral-7B | 0.981 [0.708, 1.42] | 1.3 [0.91, 1.94] | 0.0445 | 0.0231 [-0.0535, 0.0657] | 1.3 [0.897, 1.96] | 13 months | not computed (b) | 1.99 |
| Qwen2.5-7B | 0.676 [0.197, 1.19] | 0.984 [0.504, 1.48] | 0.068 | 0.121 [0.0153, 0.212] | 1.1 [0.554, 1.65] | 9 months | not computed (b) | 1.97 |
| Gemma-2-9B | 1.15 [0.196, 2.46] | 1.97 [0.208, 3.8] | 0.00942 | 0.114 [-0.0487, 0.157] | 2.06 [0.243, 4] | 0 months | not computed (b) | 2.07 |

### quant_collapsed

| Group | Kernel beta | Beta at a fixed age | Fitness spread phi | Held-out gain | Beta, joint fit with age | Hubs | Fails of 5, family left out | Tail exponent |
|---|---|---|---|---|---|---|---|---|
| Llama | 1.05 [0.95, 1.18] | not computed (a) | 0.0688 | 0.0282 [-0.0234, 0.0843] | 1.33 [1.25, 1.41] | 0.7 | 5, 3, 2, 4, 3 | 1.89 |
| Mistral | 1.11 [0.998, 1.25] | not computed (a) | 0.0447 | 0.0438 [-0.0365, 0.114] | 1.34 [1.25, 1.48] | 0.55 | 5, 5, 4, 5, 4 | 1.89 |
| Qwen | 0.994 [0.937, 1.05] | not computed (a) | 0.0759 | 0.0836 [0.0356, 0.13] | 1.28 [1.23, 1.32] | 0.7 | 5, 4, 1, 3, 3 | 1.69 |
| Gemma | 1.21 [1.11, 1.37] | not computed (a) | 0.0403 | 0.0378 [-0.124, 0.137] | 1.44 [1.35, 1.57] | 0.8 | 5, 4, 3, 3, 5 | 1.69 |
| Llama-3.1-8B | 0.944 [0.664, 1.3] | 1.11 [0.792, 1.52] | 0.0664 | 0.0413 [-0.0134, 0.225] | 1.11 [0.797, 1.54] | 19 months | not computed (b) | 2.05 |
| Mistral-7B | 1.2 [0.979, 1.53] | 1.67 [1.29, 2.22] | 0.0396 | 0.00924 [-0.112, 0.0572] | 1.68 [1.37, 2.11] | 13 months | not computed (b) | 1.78 |
| Qwen2.5-7B | 0.702 [0.496, 0.936] | 0.971 [0.764, 1.19] | 0.0768 | 0.085 [0.0211, 0.179] | 1.02 [0.822, 1.25] | 10 months | not computed (b) | 1.83 |
| Gemma-2-9B | 2.8 [1.45, 4] | 4 [1.51, 4] | 0.0176 | 0.0098 [-0.141, 0.205] | not computed (c) | 5 months | not computed (b) | 1.9 |

- (a) the kernel by age was run for the pooled network and the four base models only
- (b) a simulated network has no matched-base subtrees: which model a slot attaches to is drawn
- (c) joint fit: beta 4 is on a bound of the kernel fit (-1 to 4)

**Where beta differs from 1** (p below 0.05). Among the four families, it differs only for Gemma on quant_collapsed (p 0.000788). Among the base models, it differs for Qwen2.5-7B on quant_collapsed (p 0.0124) and Gemma-2-9B on quant_collapsed (p 1.39e-07).

**The intervals of the base models are wide**, so one base value says little on its own. The fit does not allow a beta above 4. A value or an interval ends at this upper bound for Gemma-2-9B on no_swarm (joint fit) and Gemma-2-9B on quant_collapsed (kernel beta and beta at a fixed age). The joint fit of Gemma-2-9B on quant_collapsed has no value because its beta lies on a bound of the fit.

**Not computed for any row of these tables:** the label of the fitness rule (its limits are set for the pooled network), a forecast for the two growth models with fitness, simulated networks for the base models, and the kernel of official parents for a base model. The reason for the last one is that there are too few official models: "no non-thin class (every class has fewer than 30 parents)".

## Files and run

[robustness.csv](robustness.csv) holds every value of this note, with the file, the key and the column it is read from, and the values that the note leaves out.

`python rq2_growth/robustness.py`
