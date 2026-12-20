# RQ2 at checkpoint 2: questions and answers for the TA session

As of 14 Dec 2026, the date of the checkpoint session. The notes it links to may have changed since; the recovery check of the aging curve has passed since then (aging_recovery.md).

This file is a plain-language companion to the checkpoint-2 pack, written to be talked from in the TA session. The full pack is [checkpoint2.md](checkpoint2.md), and [checkpoint2_sources.md](checkpoint2_sources.md) lists the source cell of every number in it. This file computes nothing: every number is copied from the results file linked on the same line. As in the pack, kernel numbers are final and fitness numbers are preliminary ([checkpoint2.md](checkpoint2.md)).

## The 60-second version

- **The question.** Do models on Hugging Face gain children because they are already popular, or because of something about the model itself? A child is a model that names another model as its base.
- **Popularity.** The chance of a new child grows roughly in proportion to the children a model already has. The exponent that says how fast it grows, beta, is 1.01 [0.919, 1.09] on the headline version (no_swarm), and the other two versions agree ([checkpoint2.md](checkpoint2.md)).
- **Fitness.** Models also differ from each other more than popularity alone explains. A rule that we fixed before the first real fitness run reads "popularity with fitness" on all three versions. This part is preliminary ([checkpoint2.md](checkpoint2.md)).
- **The caveat.** Aging can look like fitness. We grew 30 networks that age but have no fitness and read them with the same rule: it read fitness in 28 of them and 2 were undetermined. So the finding reads: popularity, plus fitness or aging that we cannot separate ([checkpoint2.md](checkpoint2.md)).
- **What is final.** The attachment kernel is final. Fitness, hub turnover, Unsloth and the release results are preliminary, the aging curve is under review and the growth-model ladder is not started (status table below).
- **What we bring.** Four questions from the pack and a fifth, new one on how far the aging curve can be trusted.

## Words we use

- **Parent, child, edge.** An edge goes from a parent to a child; the child declares the parent as its base model ([checkpoint2.md](checkpoint2.md)).
- **Hit.** One new child that attaches to a model ([checkpoint2.md](checkpoint2.md)).
- **Popularity (preferential attachment).** The chance of a model to gain a child grows with the children it already has ([checkpoint2.md](checkpoint2.md)).
- **Attachment kernel Pi(k).** Pi(k) is proportional to (k + a) to the power beta, where k is the number of children a model has, a is an offset that lets a model without children still attract one, and beta is the exponent: one is linear, below one is sublinear and above one is superlinear ([checkpoint2.md](checkpoint2.md)).
- **Fitness eta.** A model's hits relative to what the kernel predicts for its degree, within models of the same age and family. We estimate it only for models with at least 10 hits ([checkpoint2.md](checkpoint2.md)).
- **phi.** How much more the models differ in their number of new children than popularity explains (the overdispersion of the hit counts) ([checkpoint2.md](checkpoint2.md)).
- **Null model and labels.** M0 is neither attachment nor fitness, M1 is attachment without fitness (the null that the real network is compared with), M2 is both, fitness_only is fitness without attachment, and undetermined means that the two fitness tests disagree ([checkpoint2.md](checkpoint2.md)).
- **Held-out gain per hit and shuffle p95.** The gain says how much better later children are predicted when each model's earlier fitness is known. It has to beat the shuffle p95, the same gain with the fitness values shuffled between models ([checkpoint2.md](checkpoint2.md)).
- **Swarm.** Automated bulk uploads of adapters from one account.
- **Quantised copy.** A re-upload of a model in a compressed form; in quant_collapsed these copies are merged into the model they copy ([checkpoint2.md](checkpoint2.md)).
- **The three versions.** full is every model; no_swarm leaves out the swarms and is the headline; quant_collapsed merges the quantised copies ([checkpoint2.md](checkpoint2.md)).
- **Official and community parent.** An official parent is a model of the frozen list of publisher releases; every other parent is a community parent ([kernel_official.md](kernel_official.md)).
- **Matched base models.** One base model per family: Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and Gemma-2-9B. They are compared in every block ([checkpoint2.md](checkpoint2.md)).
- **Aging.** A model attracts fewer children as it gets older ([checkpoint2.md](checkpoint2.md)).
- **Two-way cluster bootstrap.** Repeated resampling of parents and uploaders together, so that many children of one parent or one account do not count as independent evidence ([checkpoint2.md](checkpoint2.md)).

## The question

**Q: What does RQ2 ask?**

Do models gain children because they are already popular (preferential attachment), or because of something about the model itself (fitness)? We measure how the chance of a new child depends on the children a model already has, estimate a fitness per model, and read both with a rule that was fixed before the first real fitness run ([checkpoint2.md](checkpoint2.md)).

**Q: Why is it hard to tell the two apart?**

A model with a fixed gamma-distributed fitness and no attachment gains children like a model whose attraction grows linearly with its children and fades with its age (the Polya-Lundberg equivalence), so a kernel beta near one does not by itself show attachment ([checkpoint2.md](checkpoint2.md)).

**Q: How does it connect to the rest of the project?**

Linear preferential attachment gives a degree-tail exponent alpha of at least two. The tail fits are a teammate's RQ1 work and not an RQ2 output ([checkpoint2.md](checkpoint2.md)).

## The data

**Q: What network do you analyse?**

The four families Llama, Mistral, Qwen and Gemma pooled, from one frozen snapshot of the Hub. In models and edges the three versions have these sizes: full 419,058 and 433,551; no_swarm 316,423 and 330,916; quant_collapsed 333,215 and 347,643 ([unsloth.md](unsloth.md)).

**Q: Why three versions, and why is no_swarm the headline?**

The swarms are bulk uploads of adapters by a few accounts, which are not independent choices of builders, so we take the version without them as the headline. The other two versions are checks, and every result is shown on all three ([checkpoint2.md](checkpoint2.md)).

**Q: Which children count, and how are they dated?**

A child is dated by its own upload date. Hits that belong to parents without a date are left out of the aging fit. On no_swarm that fit uses 268,349 hits, which is 86.7% of the edges of the dated parents, and only models below a cut of 2,051 children ([aging.md](aging.md)).

**Q: What are the matched base models for?**

They are a like-for-like check: one base model per family, compared in every block. Their kernels are wide; for Qwen2.5-7B on no_swarm the interval is 0.676 [0.197, 1.19] ([checkpoint2.md](checkpoint2.md)).

## The method

**Q: How do you measure popularity?**

We fit the attachment kernel Pi(k), proportional to (k + a)^beta, to the observed arrivals of children by degree, with two-way cluster-bootstrap intervals. Clustering matters: on no_swarm the naive test of beta = 1 gives p = 8.11e-23, and the adjusted test gives p = 0.844 ([kernel_families.md](kernel_families.md)).

**Q: How do you measure fitness?**

For every model with at least 10 hits we estimate eta. Two readings follow. First, phi, the overdispersion beyond the kernel, is set against the M1 null. Second, a held-out gain per hit: eta is fitted on the months before the cutoff 2026-05-01 and scored on the months after it, and the gain has to beat the shuffle p95 ([checkpoint2.md](checkpoint2.md)).

**Q: How do you decide between the answers?**

Fitness is found when both tests agree: phi exceeds its threshold, and the held-out gain exceeds its threshold and beats nearly all shuffles. If only one test says yes, the label is undetermined. Popularity is then read from the within-node beta if fitness is found, and from the lower limit of the kernel beta interval if it is not. Every threshold comes from simulated networks only ([checkpoint2.md](checkpoint2.md)).

**Q: Did you tune the rule to the data?**

The rule and its thresholds were fixed and approved before the first real fitness run. Three things are disclosed. While prototyping, the research agent saw the spread of fitness, the overdispersion and the hold-out gains on real no_swarm data before any rule was committed; those throwaway scripts are not in the repository and their numbers are quoted nowhere. The rule was amended twice, after it failed on simulated networks and before the first real fitness run. The attachment half of the rule is not blind, because both attachment signals were already known from the committed kernel results ([checkpoint2.md](checkpoint2.md)).

**Q: Does the rule work when you know the answer?**

We grew networks on the observed no_swarm arrival schedule with attachment and fitness each planted or not, and read them with the rule. No seed was wrong in any cell. In the M1 cell 9 seeds were right and 1 undetermined, and in the M2 cell 9 were right and 1 undetermined, out of 10 seeds per cell. An undetermined seed of a cell with planted fitness is fitness that was planted and not found, so the count of right labels there is the power of the rule ([checkpoint2.md](checkpoint2.md)).

**Q: Is fitness not circular?**

Partly. Eta is computed from growth, so a correlation with popularity is partly built in. Outside measures such as downloads, likes and model size are correlates, not a measure of quality, and what we report is an association ([checkpoint2.md](checkpoint2.md)).

## The answer so far

**Q: Is there preferential attachment?**

The pooled kernel exponent beta is close to one on every version, which is consistent with linear preferential attachment. On no_swarm the test of beta = 1 gives an adjusted p of 0.844 ([kernel_families.md](kernel_families.md)). Pooled beta with its interval:

| version | beta [interval] | source |
|---|---|---|
| full | 1.01 [0.922, 1.09] | [checkpoint2.md](checkpoint2.md) |
| no_swarm | 1.01 [0.919, 1.09] | [checkpoint2.md](checkpoint2.md) |
| quant_collapsed | 1 [0.955, 1.06] | [checkpoint2.md](checkpoint2.md) |

**Q: Is there fitness?**

The rule reads the label M2, popularity with fitness, on all three versions, and this is preliminary. On no_swarm phi is 0.0503 against 0.000379 as the largest value of simulated networks without fitness, and the held-out gain per hit is 0.0738 against a shuffle p95 of 0.00481. This is consistent with fitness; it is not a statement about why models gain children ([checkpoint2.md](checkpoint2.md)).

**Q: Could aging explain the fitness signal?**

In part, possibly. The rule read fitness in 28 of 30 networks grown with popularity and aging but without fitness, and 2 were undetermined, so the finding reads: popularity, plus fitness or aging that we cannot separate ([aging.md](aging.md)). A second reading puts the measured aging curve in the kernel: phi and the held-out gain of the real network then lie above the largest value of all 20 networks grown without fitness in 6 of the 6 rows, but this reading carries no label ([aging.md](aging.md)). It has a limit: the simulated networks are not close to the real one on phi. On no_swarm the mean phi is 0.28 without fitness and 0.124 with fitness, against 0.0503 for the real network ([aging.md](aging.md)).

**Q: Does beta stay near one once age is taken into account?**

No. After conditioning on age the fitted beta on no_swarm is 1.26 [1.19, 1.33] ([kernel_age.md](kernel_age.md)), and the joint fit of the aging estimator gives 1.31 [1.25, 1.37] beside the Phase 5 value 1.01 [0.919, 1.09] ([aging.md](aging.md)). The Phase 5 kernel stays the headline kernel, and these are second readings with age in the model. We do not say that one reading causes the other. The growth-model ladder of Phase 8 is planned to include a superlinear popularity rung beside the linear one ([checkpoint2.md](checkpoint2.md)).

**Q: Do official releases behave differently?**

Official parents attach more weakly than linear. On no_swarm the official beta is 0.754 [0.688, 0.84] against 1 [0.84, 1.14] for community parents, and the adjusted joint test says they differ (adjusted p 0.00646) ([checkpoint2.md](checkpoint2.md)). In the group fitness reading on no_swarm the official uploader (646 nodes) is the one class called different from the average model: 1.61 [1.57, 1.66], with a bootstrap interval of [1.08, 1.26]. The robustness reading keeps none of these calls, so this one is fragile ([fitness_groups.md](fitness_groups.md)).

**Q: Does fitness line up with outside measures?**

Somewhat, as an association only. On no_swarm the partial Spearman correlation of eta with downloads per day since creation is 0.344 [0.303, 0.381], and with the log of the parameter count it is -0.13 [-0.173, -0.0846], controlling for entry month and family ([checkpoint2.md](checkpoint2.md)).

**Q: Do the top hubs stay on top?**

Hub turnover is description only. On no_swarm, ranked by the new children of the month, the median overlap of the monthly top 20 with the previous month is 0.6 for the real network, 0.9 [0.85, 0.95] for networks grown with popularity only and 0.15 [0.1, 0.176] for networks grown with fitness only. The real network lies below the first and above the second ([hubs.md](hubs.md)).

**Q: What do quantised copies do to the hub list?**

Of the 23 models in the top list of full or quant_collapsed, 17 are in both, 3 are only in the full list and 3 only in the quant_collapsed list ([unsloth.md](unsloth.md)). The models of the unsloth account hold 55,064 children on full, which is 12.7% of all edges of that version ([unsloth.md](unsloth.md)).

**Q: Do new releases pull children from the older generation?**

The release-pulse note sets the share of children that go to the older and the newer generation against what popularity and aging predict. It describes the gap and does not explain it, and it is preliminary. The aging curve behind the prediction is least well recovered in the youngest bins, so a gap in the launch month rests on the weakest part of the curve ([releases.md](releases.md)).

## What is final, what is preliminary, what is not done yet

| Part of RQ2 | Status | Where to read it | Note |
|---|---|---|---|
| Attachment kernel | Final | [kernel_families.md](kernel_families.md), [kernel_official.md](kernel_official.md), [kernel_age.md](kernel_age.md), [kernel_fe.md](kernel_fe.md), [kernel_sensitivity.md](kernel_sensitivity.md), [kernel_recovery.md](kernel_recovery.md) | Phase 5; the notes carry the run state final ([checkpoint2.md](checkpoint2.md)). |
| Fitness and the decision rule | Preliminary | [fitness.md](fitness.md), [fitness_null.md](fitness_null.md), [fitness_recovery.md](fitness_recovery.md), [fitness_outside.md](fitness_outside.md), [fitness_groups.md](fitness_groups.md), [fitness_sensitivity.md](fitness_sensitivity.md) | Preliminary until the outputs of Thu 17 Dec ([checkpoint2.md](checkpoint2.md)). |
| Hub turnover, young share and first movers | Preliminary | [hubs.md](hubs.md), [first_movers.md](first_movers.md), [hub_families.md](hub_families.md) | Done after the pack; Phase 7 is due final by Thu 17 Dec ([checkpoint2.md](checkpoint2.md)). |
| Unsloth and quantised copies | Preliminary | [unsloth.md](unsloth.md), [unsloth_mirrors.md](unsloth_mirrors.md) | Done after the pack; Phase 7 is due final by Thu 17 Dec ([checkpoint2.md](checkpoint2.md)). |
| Release pulses | Preliminary | [releases.md](releases.md), [release_small.md](release_small.md) | Done after the pack; rests on the aging curve, whose youngest bins are under review ([checkpoint2.md](checkpoint2.md)). |
| Aging curve and its synthetic test | Under review | [aging.md](aging.md), [aging_recovery.md](aging_recovery.md), [aging_rule.md](aging_rule.md), [aging_spread.md](aging_spread.md), [aging_beta.md](aging_beta.md), [aging_checks.md](aging_checks.md) | The synthetic test is committed as failed, 17 of 36 checks passed ([aging.md](aging.md)); it is being re-judged against an exact target. |
| Growth-model ladder | Not started | Not written yet | Phase 8, due Sat 19 Dec ([checkpoint2.md](checkpoint2.md)). |

## Assumptions we make

**Data**

- The data are one frozen snapshot of the Hub that is never refreshed, so models deleted before the snapshot are invisible.
- The declared parent of a model is taken as its true parent.
- A child's upload date dates the edge. Parents without an upload date enter late, and their hits leave the aging fit ([aging.md](aging.md)). Missing parent dates were fetched once and frozen beside the untouched snapshot.
- The list of official models was frozen before any kernel was fitted ([kernel_official.md](kernel_official.md)).

**Network versions**

- no_swarm is the headline and the other two versions are checks. Every result is shown on all three versions ([checkpoint2.md](checkpoint2.md)).

**Kernel**

- The kernel has the form (k + a)^beta and is fitted up to a truncation degree; verdicts come from cluster-adjusted tests and not from naive ones ([kernel_families.md](kernel_families.md)).
- The within-node beta is a statistic that is read against simulated networks; it is not an estimate of beta ([checkpoint2.md](checkpoint2.md)).

**Fitness and the rule**

- There is one fitness value per model, relative to the kernel within models of the same age and family, and only for models with at least 10 hits ([checkpoint2.md](checkpoint2.md)).
- Fitness is blind to the official flag, which then serves as a check ([checkpoint2.md](checkpoint2.md)).
- The held-out cutoff is 2026-05-01 ([checkpoint2.md](checkpoint2.md)).
- The null networks have no upload bursts, so a phi above the null is necessary and not sufficient for fitness. Counting each burst once, phi and the gain stay above the largest null value on every version ([checkpoint2.md](checkpoint2.md)).
- All thresholds come from simulated networks, and the rule was amended twice before the first real fitness run, as disclosed above ([checkpoint2.md](checkpoint2.md)).
- Simulated networks replay the observed arrival schedule of each version ([checkpoint2.md](checkpoint2.md)).

**Aging**

- The aging in our simulated networks is one curve for every degree, so they cannot show whether an aging curve that differs by degree would read as fitness ([checkpoint2.md](checkpoint2.md)).
- The aging curve is fitted below a cut of 2,051 children on full and no_swarm, so it says nothing about the largest hubs ([aging.md](aging.md)).

**Interpretation**

- A label says what the data are consistent with. It is not a proof and not a statement about why models gain children ([checkpoint2.md](checkpoint2.md)).
- Downloads, likes and model size are correlates, not a measure of quality ([checkpoint2.md](checkpoint2.md)).
- The degree-tail exponent comes from a teammate's RQ1 fits and not from RQ2 ([checkpoint2.md](checkpoint2.md)).

## Open questions for the TAs

### Question 1: preferential attachment or gamma fitness?

**What we ask.** "Is the rule still an acceptable way to separate popularity from fitness, and what further evidence would you ask for?" In plain words: can a kernel beta near one and a fitness signal be read as two separate things with our rule?

**Why it matters.** Gamma fitness without attachment grows like linear attachment that fades with age, and when we grew 30 networks that age and have no fitness, the rule read fitness in 28 of them ([checkpoint2.md](checkpoint2.md)).

**The numbers behind it.**

- full: on the real network the pooled truncated beta is 1.01 and the within-node beta 0.683; on networks simulated with lognormal fitness they average 1.37 and 0.894. The fitness-only cell, which plants no attachment, gives a pooled kernel beta of 0.916 ([checkpoint2.md](checkpoint2.md)).
- no_swarm: the real network has 1.01 and 0.908, the simulated networks with lognormal fitness average 1.32 and 0.949, and the fitness-only cell gives 0.918 ([checkpoint2.md](checkpoint2.md)).
- quant_collapsed: the real network has 1 and 0.652, the simulated networks with lognormal fitness average 1.34 and 0.877, and the fitness-only cell gives 0.917 ([checkpoint2.md](checkpoint2.md)).

**What your answer would change.** If you accept the rule, the report keeps the label and the finding sentence as they stand. If you name further evidence, we plan it before the analysis freeze. If you say the rule does not separate the two, the report presents the fitness reading as a description of what the data are consistent with and not as a separation.

### Question 2: the degree tail against a kernel beta near one

**What we ask.** "Is reading the heavy hub tail as condensation from fitness and official releases acceptable, and which alpha fit should the report use?" Condensation here means a few models collecting a large share of all new children.

**Why it matters.** Linear attachment gives a tail exponent alpha of at least two and the pooled beta is near one, but over the hubs alone alpha is below two for most families ([checkpoint2.md](checkpoint2.md)).

**The numbers behind it.**

- no_swarm: pooled beta 1.01 [0.919, 1.09]; alpha 2.04 to 2.11 over all models with children, 1.66 to 1.94 over the hubs ([checkpoint2.md](checkpoint2.md)).
- quant_collapsed: pooled beta 1 [0.955, 1.06]; alpha 1.79 to 1.85 over all models with children, 1.55 to 2.04 over the hubs ([checkpoint2.md](checkpoint2.md)).

**What your answer would change.** It decides which alpha fit the report quotes and whether the report reads the hub tail as condensation or only describes it.

### Question 3: the official-release effect

**What we ask.** "Fitness is blind to the official flag, yet the official release is the positive control: is that framing sound?"

**Why it matters.** Official parents attach more weakly than linear, while the official uploader is the one class of the group fitness reading that is called different ([checkpoint2.md](checkpoint2.md), [fitness_groups.md](fitness_groups.md)).

**The numbers behind it.**

- full: official beta 0.775 [0.7, 0.875] against community beta 0.993 [0.812, 1.13]; adjusted joint test: differ (adjusted p 0.0264) ([checkpoint2.md](checkpoint2.md)).
- no_swarm: official beta 0.754 [0.688, 0.84] against community beta 1 [0.84, 1.14]; adjusted joint test: differ (adjusted p 0.00646) ([checkpoint2.md](checkpoint2.md)).
- quant_collapsed: official beta 0.752 [0.671, 0.85] against community beta 1.01 [0.953, 1.08]; adjusted joint test: differ (adjusted p 4.79e-06) ([checkpoint2.md](checkpoint2.md)).

**What your answer would change.** It decides whether the report words official releases as a control for the fitness reading or as a finding of their own.

### Question 4: the matched-base reading

**What we ask.** "Should the base kernels be reported as descriptive only?"

**Why it matters.** The matched-base kernels are wide, and their official series is empty by construction, so it has no fit ([checkpoint2.md](checkpoint2.md)).

**The numbers behind it.**

- Equality of the four matched base betas on no_swarm: no detected difference (adjusted p 0.441); on quant_collapsed: differ (adjusted p 6.85e-06) ([checkpoint2.md](checkpoint2.md)).
- Beta of Gemma-2-9B on no_swarm: 1.15 [0.196, 2.46] ([checkpoint2.md](checkpoint2.md)).
- Official nodes in the Qwen2.5-7B base pool: 17 on full and no_swarm, 9 on quant_collapsed ([checkpoint2.md](checkpoint2.md)).

**What your answer would change.** If the base kernels are descriptive only, the report shows them in a table without tests of equality; if not, the report keeps the test across the four bases.

### Question 5 (added since the pack): how far can the aging curve be trusted?

**What we ask.** Is an aging claim that rests only on the older age bins acceptable, given that the synthetic test of the aging curve is committed as failed? This question is new; it is not in the pack.

**Why it matters.** The curve feeds the second fitness reading, the release pulses and the aging model of Phase 8, and its youngest bins are under review after the pack ([checkpoint2.md](checkpoint2.md)).

**The numbers behind it.**

- The test on synthetic data failed: 17 of 36 checks passed. The planted decay time, the planted power and the joint beta came back in 27 of 27 checks. The planted step curve did not come back in 44 of 297 age bins, and 28 of those lie in the three youngest bins, so no claim is made for them ([aging.md](aging.md)).
- The joint fit claims aging from 60 days on. With beta fixed at 1, the fit that the Phase 8 aging model reads, the claim on no_swarm is in no age bin ([aging.md](aging.md)).
- aging_recovery.md words the failure as 19 of 36 (version, setting, seed) checks on the asserted seeds failed ([aging_recovery.md](aging_recovery.md)). The test is being re-judged against an exact target.

**What your answer would change.** If a claim from the older bins only is acceptable, the report states it that way and shows the failed test beside it. If it is not, the report shows the aging curve as a description and builds no claim on it, and the finding sentence stays as it is.

## What comes next

- Phase 7 is due final by Thu 17 Dec: the aging re-check, and the notes that depend on it ([checkpoint2.md](checkpoint2.md)).
- Phase 8 is due by Sat 19 Dec: a ladder of growth models, each tested against the observed network ([checkpoint2.md](checkpoint2.md)). The planned rungs are M0 uniform attachment, M1 popularity, a superlinear popularity rung, M2 popularity with fitness and M3 with aging. Each is built only from measured parameters and judged on statistics that were not used to fit it: the degree distribution, concentration, hub turnover and depth per family.
- After that come the analysis freeze, with every script run clean, and the report. Your answers to the five questions decide how the report words the fitness, official-release, matched-base and aging parts.
