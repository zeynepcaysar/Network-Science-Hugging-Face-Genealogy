# Aging of attachment

## What was found

The test on synthetic data passed in all 36 setting-and-seed groups, on networks grown at 1/32 of the simulator's default step and judged against the value the estimator returns on the planted curve without noise, not against the planted bin average. It does not show that the real curve is right or that the planted bin averages came back. Keeping all parents, as the networks grown without aging do, changes the verdict in no age bin on any version. The claim rests on all five networks grown without aging, the fifth having stronger fitness than we measured. Bins that the fifth control removed from the claim: full (joint fit): none; full (beta = 1 fit): none; no_swarm (joint fit): none; no_swarm (beta = 1 fit): none; quant_collapsed (joint fit): none; quant_collapsed (beta = 1 fit): none. With beta free (the joint fit) the rate at which a model gains children falls with its age faster than in every network grown without aging, in these ages: full from 60 days on; no_swarm from 60 days on; quant_collapsed from 60 days on.

The claim depends on beta being free. With beta fixed at 1, the fit that M3 of Phase 8 reads, the claim is smaller: full from 60 to 90 days; no_swarm in no age bin; quant_collapsed from 60 to 90 days. In the age bins left open the control that comes closest is gamma (fitness without attachment), which falls as far as the real curve or further, in the lower part of its seed range.

In 4 claimed bins the real upper limit is not below the closest control, so the claim there rests on the point value (full (beta = 1 fit): 60-90d; quant_collapsed (joint fit): 180-270d and 365-730d; quant_collapsed (beta = 1 fit): 60-90d); the figures and the rule are under How it was decided.

Per version, the age curve at a few bins (relative to the reference bin; with bootstrap limits; the youngest bin carries launch activity and no claim) and the beta of the joint fit beside the beta of the Phase 5 kernel:

- full: 0-1d 212 [123, 319]; 14-30d 2.1 [1.86, 2.36]; 60-90d 0.568 [0.478, 0.641]; 180-270d 0.211 [0.169, 0.262]; 730d+ 0.0181 [0.0126, 0.0248]. Joint beta 1.32 [1.26, 1.38], Phase 5 beta 1.01 [0.922, 1.09].
- no_swarm: 0-1d 197 [117, 289]; 14-30d 2.06 [1.84, 2.29]; 60-90d 0.594 [0.528, 0.656]; 180-270d 0.19 [0.157, 0.226]; 730d+ 0.0189 [0.0134, 0.0262]. Joint beta 1.31 [1.25, 1.37], Phase 5 beta 1.01 [0.919, 1.09].
- quant_collapsed: 0-1d 97.2 [72, 131]; 14-30d 2.3 [2.04, 2.59]; 60-90d 0.559 [0.437, 0.678]; 180-270d 0.238 [0.155, 0.324]; 730d+ 0.0187 [0.0106, 0.0313]. Joint beta 1.23 [1.17, 1.32], Phase 5 beta 1 [0.955, 1.06].

The Phase 5 kernel stays the headline kernel; the joint beta is a second reading, with age in the model.

## How it was decided

A bin older than the reference bin (30-60d) is claimed where the real value lies below the 2.5 percentile of every control. A control is a network grown on the observed arrivals of the version without aging, 20 seeds each, read by the same chain as the real network: M0, M1, M2 at the measured strength and gamma (fitness without attachment). The rule was fixed and tested before the final run and was not changed after seeing a result. A claim says that the rate per model falls with age faster than in any of these networks; it does not say why.

The control that comes closest, bin by bin:

- joint fit: of 18 claimed bins on all versions, the closest is gamma (fitness without attachment) in 18.
- beta = 1 fit: of 2 claimed bins on all versions, the closest is gamma (fitness without attachment) in 2.

M0 and M1 stay near one in every bin older than the reference: their seeds range from 0.899 to 1.07 in all these bins on all versions. M2 at the measured strength falls to 0.652 to 0.937 in the oldest bin. The closest control is the one the real curve has to lie below.

The rule compares the real point value with the controls, not its interval. In these claimed bins the real upper limit is not below every control:

- full, beta = 1 fit, 60-90d: point 0.678, upper limit 0.753, lowest control 2.5 percentile 0.698 (gamma); the point lies 0.0199 below it; on planted step curves, at the recovery step, the estimate in this bin came back -0.00241 from the planted bin average (estimate minus bin average), which does not remove the margin
- quant_collapsed, joint fit, 180-270d: point 0.238, upper limit 0.324, lowest control 2.5 percentile 0.241 (gamma); the point lies 0.00264 below it; on planted step curves, at the recovery step, the estimate in this bin came back -0.00755 from the planted bin average (estimate minus bin average), which is more than the margin, so a bias of that size and sign would remove it
- quant_collapsed, joint fit, 365-730d: point 0.0612, upper limit 0.0836, lowest control 2.5 percentile 0.0741 (gamma); the point lies 0.0129 below it; on planted step curves, at the recovery step, the estimate in this bin came back -0.00293 from the planted bin average (estimate minus bin average), which does not remove the margin
- quant_collapsed, beta = 1 fit, 60-90d: point 0.653, upper limit 0.762, lowest control 2.5 percentile 0.68 (gamma); the point lies 0.0267 below it; on planted step curves, at the recovery step, the estimate in this bin came back -0.0386 from the planted bin average (estimate minus bin average), which is more than the margin, so a bias of that size and sign would remove it

These bins are claimed by the rule as it stands; the rule was not changed after seeing them.

## What it means for the fitness finding

The finding, agreed before any network was labelled: popularity, plus fitness or aging that we cannot separate. The rule called fitness in 28 of 30 networks grown with popularity and aging but without fitness; 2 were undetermined.

A second reading puts age in the kernel. It was made on 6 rows (three versions, two kernel fits). With age in the kernel, the phi and the held-out gain of the real network lie above the largest value of all 20 networks grown without fitness in 6 of the 6 rows; its phi lies between 0.169 and 0.277.

These are two different tests. The rule of the first reads networks in which age is not in the kernel; the second puts age in the kernel. The second is a secondary reading, it has no label, and it does not change the agreed sentence.

The first test has a limit. The networks it reads are not close to the real network on phi, the signal the rule reads (mean phi of the simulated networks beside phi of the real network):

- full: no fitness 0.411, with fitness 0.166, real network 0.0416.
- no_swarm: no fitness 0.28, with fitness 0.124, real network 0.0503.
- quant_collapsed: no fitness 0.352, with fitness 0.198, real network 0.0667.

So the test shows that aging of this kind can be read as fitness by the rule, not that the phi of the real network comes from aging.

The aging of these simulated networks is the same for every degree and uses the twelve age bins of the estimator, so neither test can show whether aging that differs by degree would read as fitness.

For the real curve, the share of what age adds to the model of month and degree that one age profile accounts for is: full 0.982, no_swarm 0.984, quant_collapsed 0.936.

Growing networks from the fitted rows and reading beta on them as on the real network: of 27 comparisons, 9 hit and 18 miss. 3 of the hits are the joint candidate returning the joint beta that was planted in it; that is the estimator giving back its own input, not independent support.

## Recovery of planted curves, judged against the estimator's value without noise

Networks were grown on the observed arrivals of each version with a known aging curve, and the estimators were asked to return it. The planted decay time was 120 days and the planted power 1. Groups passed (one group per asserted seed), by version and setting:

| setting | full | no_swarm | quant_collapsed |
|---|---|---|---|
| exp_tau120 | 3 of 3 | 3 of 3 | 3 of 3 |
| power_nu1 | 3 of 3 | 3 of 3 | 3 of 3 |
| step_beta1 | 3 of 3 | 3 of 3 | 3 of 3 |
| step_joint | 3 of 3 | 3 of 3 | 3 of 3 |

In all, 36 of 36 groups passed. The shape parameters and the step curve passed with no more misses than chance allows. The counts are in aging_recovery.md.

The owner chose 1/32 of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe.

The step estimator holds one factor per calendar month, and the arrivals come in bursts within a month: the month-factor bias. On the planted networks the value the estimator returns without noise therefore differs from the planted bin average in the three youngest bins (target over bin average minus one, over both step settings; in wide bins the shape of the curve, which a step model does not reproduce, contributes too): full 1.9% to 9.4%; no_swarm 0.8% to 5.4%; quant_collapsed 1.8% to 11.1%. A step bin is judged against that value, not against the bin average. On the real data, a refit with one factor per UTC day moves the headline curve by: full, joint fit: the three youngest bins by at most 3.4%, any bin by at most 3.4%, at most 17.9% of the half-width of the 95% interval; full, beta = 1 fit: the three youngest bins by at most 2.7%, any bin by at most 2.7%, at most 10.5% of the half-width of the 95% interval; no_swarm, joint fit: the three youngest bins by at most 2.2%, any bin by at most 2.2%, at most 9.3% of the half-width of the 95% interval; no_swarm, beta = 1 fit: the three youngest bins by at most 1.9%, any bin by at most 1.9%, at most 4.5% of the half-width of the 95% interval; quant_collapsed, joint fit: the three youngest bins by at most 6.6%, any bin by at most 6.6%, at most 22.0% of the half-width of the 95% interval; quant_collapsed, beta = 1 fit: the three youngest bins by at most 5.8%, any bin by at most 5.8%, at most 20.3% of the half-width of the 95% interval. The committed curve is the month-factor fit and is not refitted.

The pass rule of this check was changed after the first recovery run failed (the owner's decision of 13 Dec 2026). That run asked every tau, nu and beta to lie inside its interval and its tolerance, every bin inside its tolerance, and at most one bin per setting and seed outside its interval. For this run's 423 tolerance checks an unbiased estimate would pass the tolerance part of that rule alone with probability about 26.8%; the first run had its own number of checks, and aging_recovery.md gives the figure for them. The check now asks for no quantity flagged by the guard (a test of the mean error of each quantity at a family-wise level), at most 4 of the 423 tolerance checks missed and at most 30 of the 423 interval checks missed; the bounds were fixed before the run. An unbiased estimate passes this rule with probability about 91.9%, a figure the owner accepted before this run and not a target the rule was tuned to. The figure is an independence approximation: we treat the checks as independent, while the checks of one fit on one network share that network, so a large miss count is somewhat more likely than it says; the calibration errors of one version and setting had a mean correlation of 0.241. In this run 0 of 141 asserted quantities were flagged by the guard, 0 tolerance misses and 0 interval misses were counted, so the stage passed. With the planted bin average as the target, the same rule gives 49 flags and fails.

## Check rows and smooth shapes

The headline curve is printed beside its check rows: all parents (the delayed parents kept), parents that already have a child, and the curve relative to the youngest bin. Joint fit, value per age bin:

full:

| row | 0-1d | 1-3d | 3-7d | 7-14d | 14-30d | 30-60d | 60-90d | 90-180d | 180-270d | 270-365d | 365-730d | 730d+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| headline | 212 | 34.3 | 10.7 | 4.56 | 2.1 | 1 | 0.568 | 0.349 | 0.211 | 0.112 | 0.0618 | 0.0181 |
| all_parents | 213 | 35 | 11 | 4.96 | 2.18 | 1 | 0.577 | 0.359 | 0.256 | 0.127 | 0.0696 | 0.0236 |
| k_ge_1 | 167 | 32.8 | 11 | 4.63 | 2.13 | 1 | 0.562 | 0.354 | 0.22 | 0.115 | 0.0654 | 0.0194 |
| first_bin_reference | 1 | 0.162 | 0.0506 | 0.0215 | 0.0099 | 0.00472 | 0.00268 | 0.00165 | 0.000996 | 0.000527 | 0.000291 | 8.56e-05 |

no_swarm:

| row | 0-1d | 1-3d | 3-7d | 7-14d | 14-30d | 30-60d | 60-90d | 90-180d | 180-270d | 270-365d | 365-730d | 730d+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| headline | 197 | 32.2 | 10.2 | 4.4 | 2.06 | 1 | 0.594 | 0.323 | 0.19 | 0.115 | 0.0635 | 0.0189 |
| all_parents | 200 | 33 | 10.4 | 4.69 | 2.07 | 1 | 0.612 | 0.335 | 0.198 | 0.12 | 0.0647 | 0.0193 |
| k_ge_1 | 158 | 31.1 | 10.5 | 4.48 | 2.07 | 1 | 0.587 | 0.322 | 0.191 | 0.114 | 0.063 | 0.0187 |
| first_bin_reference | 1 | 0.163 | 0.0515 | 0.0223 | 0.0104 | 0.00506 | 0.00301 | 0.00164 | 0.000963 | 0.000582 | 0.000321 | 9.56e-05 |

quant_collapsed:

| row | 0-1d | 1-3d | 3-7d | 7-14d | 14-30d | 30-60d | 60-90d | 90-180d | 180-270d | 270-365d | 365-730d | 730d+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| headline | 97.2 | 19 | 9.98 | 4.8 | 2.3 | 1 | 0.559 | 0.335 | 0.238 | 0.109 | 0.0612 | 0.0187 |
| all_parents | 96.2 | 19 | 9.91 | 4.76 | 2.29 | 1 | 0.563 | 0.336 | 0.238 | 0.111 | 0.0602 | 0.0181 |
| k_ge_1 | 53.3 | 17.7 | 10.2 | 4.89 | 2.35 | 1 | 0.556 | 0.336 | 0.245 | 0.111 | 0.0635 | 0.0195 |
| first_bin_reference | 1 | 0.196 | 0.103 | 0.0494 | 0.0237 | 0.0103 | 0.00575 | 0.00345 | 0.00245 | 0.00112 | 0.00063 | 0.000192 |

Three smooth shapes were fitted to the same pieces by the estimator ageparam-1: exponential (tau, in days), power law (nu) and lognormal. They describe the curve and Phase 8 reads the step curve whichever is closest. The deviance is against the step model; a smaller deviance is closer.

| version | exponential tau | power law nu | lognormal mu and sigma | closest |
|---|---|---|---|---|
| full | 260 | 0.726 | 5.11 and 1.87 | power |
| no_swarm | 287 | 0.909 | 4.89 and 3.04 | power |
| quant_collapsed | 256 | 0.76 | 5.15 and 1.72 | power |

## Matched base models

The four matched base models on their first twenty-five calendar months, on the five-bin grid and flagged wide. Their curves are in aging_groups.png and their rows in aging_groups.csv.

| version | group | grid | joint beta [limits] | hits |
|---|---|---|---|---|
| full | base:Llama-3.1-8B | 5 bins (wide) | 1.17 [0.626, 1.72] | 5,636 |
| full | base:Mistral-7B | 5 bins (wide) | 1.3 [0.862, 1.98] | 3,843 |
| full | base:Qwen2.5-7B | 5 bins (wide) | 1.1 [0.547, 1.66] | 4,442 |
| full | base:Gemma-2-9B | 5 bins (wide) | 2.06 [0.192, 3.63] | 2,846 |
| no_swarm | base:Llama-3.1-8B | 5 bins (wide) | 1.17 [0.654, 1.85] | 5,636 |
| no_swarm | base:Mistral-7B | 5 bins (wide) | 1.3 [0.897, 1.96] | 3,843 |
| no_swarm | base:Qwen2.5-7B | 5 bins (wide) | 1.1 [0.554, 1.65] | 4,442 |
| no_swarm | base:Gemma-2-9B | 5 bins (wide) | 2.06 [0.243, 4] | 2,846 |
| quant_collapsed | base:Llama-3.1-8B | 5 bins (wide) | 1.11 [0.797, 1.54] | 2,228 |
| quant_collapsed | base:Mistral-7B | 5 bins (wide) | 1.68 [1.37, 2.11] | 2,085 |
| quant_collapsed | base:Qwen2.5-7B | 5 bins (wide) | 1.02 [0.822, 1.25] | 1,563 |
| quant_collapsed | base:Gemma-2-9B | 5 bins (wide) | n/a (joint fit: beta 4 is on a bound of the kernel fit (-1 to 4)) | 1,520 |

Base models left out: google/gemma-2-9b (Gemma-2-9B), on full, no_swarm and quant_collapsed. It is a delayed parent (undated, or created after its first child), and delayed parents leave hits and exposure, so the row of that group rests on the other model of its pair.

No group row carries a claim that models age. The networks grown without aging are pooled networks, so a group is described here and not tested, and Phase 8 reads the pooled parameter files only.

## Families

Each family on the whole window, on the twelve bins of the headline when every bin has at least 100 hits and 30 parents with a hit, else on the five bins (flagged wide). The rule was set before any family row was computed.

| version | group | grid | joint beta [limits] | hits |
|---|---|---|---|---|
| full | Llama | 12 bins | 1.35 [1.22, 1.46] | 36,220 |
| full | Mistral | 5 bins (wide) | 1.31 [0.971, 1.56] | 19,859 |
| full | Qwen | 12 bins | 1.35 [1.28, 1.41] | 129,229 |
| full | Gemma | 5 bins (wide) | 1.37 [1.21, 1.51] | 23,340 |
| no_swarm | Llama | 12 bins | 1.35 [1.23, 1.46] | 36,220 |
| no_swarm | Mistral | 5 bins (wide) | 1.31 [0.951, 1.57] | 19,859 |
| no_swarm | Qwen | 12 bins | 1.34 [1.27, 1.4] | 125,241 |
| no_swarm | Gemma | 5 bins (wide) | 1.36 [1.22, 1.5] | 23,184 |
| quant_collapsed | Llama | 12 bins | 1.33 [1.25, 1.41] | 19,632 |
| quant_collapsed | Mistral | 5 bins (wide) | 1.34 [1.25, 1.48] | 9,530 |
| quant_collapsed | Qwen | 12 bins | 1.28 [1.23, 1.32] | 94,468 |
| quant_collapsed | Gemma | 5 bins (wide) | 1.44 [1.35, 1.57] | 9,004 |

No group row carries a claim that models age. The networks grown without aging are pooled networks, so a group is described here and not tested, and Phase 8 reads the pooled parameter files only.

## Coverage

The headline curve is fitted on part of the hits, and it is cut twice. First, only dated parents are used. The hits that belong to dated parents: full 95.2% of 430,492 hits; no_swarm 93.7% of 327,857 hits; quant_collapsed 98.0% of 345,665 hits. The other hits belong to delayed parents, which leave hits and exposure; their degrees stay as they are.

Second, the fit keeps a parent only while it has no more children than the cut, the upper edge of the highest degree class that still has enough distinct parents; every parent-moment above the cut is dropped, hits and exposure alike. What the curve is fitted on, by version (hits, their share of all edges of the dated parents, the cut): full 278,091 hits, 67.4% of the edges of the dated parents, cut at 2,051 children; no_swarm 268,349 hits, 86.7% of the edges of the dated parents, cut at 2,051 children; quant_collapsed 225,741 hits, 66.3% of the edges of the dated parents, cut at 3,077 children. So the curve says nothing about the rate of a model while it has more children than the cut, which means the very largest hubs. The claim above holds for models below the cut; it is not a finding that the largest hubs do or do not age.

The headline counts launch activity: children uploaded by the parent's own account in its first days are in the curve, which is one reason for the height of the youngest bins.

The curve is an average over degrees: one value per age bin for every parent, whatever its number of children. The check rows above print beside it the same curve with all parents kept, with parents that already have a child, and relative to the youngest bin.

## Cut list

Cut-list work that this note does not depend on: the control with stronger fitness than we measured and the two check runs of the curve without launch activity (aging_checks.md), the count of unsloth mirrors (unsloth_mirrors.md), the smaller releases (release_small.md), and the family rows of the hub and spread blocks (hub_families.md and aging_spread_families.md). Each of them exists only if it was run. When aging_checks.csv exists, this note states the claim on five controls instead of four; no other cut-list file changes it.

## Held-out data

Held-out data already seen: while this phase was discussed on 10 Dec 2026 the top-1 and top-10 shares of the real network and of four aging networks (beta 1 with lognormal sigma 0.5 and 0.75; beta 1.15 and 1.26 without fitness) were printed by accident. They were not used for a decision, and Phase 8 declares the same. No stage of this phase computes the top-20 overlap, the top-10 share or the young share for a network grown with aging: turnover and young share are compared with the aging-free networks of D-04 and D-09 only, and no parameter is chosen from them.

## What Phase 8 reads

The pooled parameter files aging_params_{version}.csv: for each version the twelve-step curve of the joint fit and of the fit with beta fixed at 1, with the kernel offset a and beta. Model M3 reads the beta = 1 row. The claim, the group rows of the matched bases and families, and this note are not read.

A network grown from the step curve at the default step ages differently from the curve, mostly in the youngest bins: against the value the estimator returns on the planted curve without noise, the mean relative error of the step value is -16.0% to -10.2% in age bin 0 and 5.1% to 13.6% in age bin 1, over full, no_swarm and quant_collapsed and the settings step_beta1 and step_joint. The simulator reads a model's age at the first second of a batch. The recovery check grows its networks at a step of 1.95313e-05 (the default step 0.000625 divided by 32) and grows comparison networks at the default step. On no_swarm, with three seeds, the mean absolute error of the step values was 2.09 at the default step and 0.0896 at the recovery step, which is smaller. For the power-law bins it was 0.286 and 0.0493, which is smaller. For nu (absolute value) the error is about the same at the two steps, with no direction that three seeds can show: on no_swarm it was 0.00907 at the default step and 0.00837 at the recovery step, which is smaller; averaged over full, no_swarm and quant_collapsed it was 0.00599 and 0.00766, which is larger, and the difference of 0.00167 is within the spread between seeds (the standard deviation of the error of nu over the calibration seeds is 0.00622 to 0.016).

All networks grown with the step curve at the default step carry the youngest-bin shift that the recovery check measures: among them the networks of the Phase 7 second fitness reading, the rule test (D-06), the beta check and the M3 networks of Phase 8. load.py is owned by Person A and is not changed in this phase. aging_recovery.md gives the exact in-batch draws that remove the shift.

Generated by `rq2_growth/aging.py --note` from the committed files of results/rq2/: numbers_aging.csv, aging_curve.csv, aging_parametric.csv, numbers_aging_recovery.csv, aging_recovery.csv, numbers_aging_rule.csv, aging_rule.csv, aging_fitness.csv, numbers_aging_spread.csv, numbers_aging_beta.csv, aging_groups.csv, numbers_aging_groups.csv, numbers_aging_month_bias.csv, params_{version}.csv, aging_checks.csv, numbers_aging_checks.csv.
