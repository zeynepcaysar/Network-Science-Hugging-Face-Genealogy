# 2x2 recovery matrix and the pre-registered fitness rule (D-07, D-08, D-09, U-4)

On networks simulated by load.simulate on the observed arrival schedule of no_swarm (the primary row's a), the pre-registered rule (fitness-rule-2) labels 47 of 50 asserted test seeds as planted: M2 does not meet the pass mark (every test seed, 80% for M2); the misses are listed in fitness_recovery.csv (passed False). The thresholds that do it all pass their separation checks, and the rule table is not written. No fitness number of the real network is in this file (D-08).

## The rule

Fitness is found when three things hold: the NB2 overdispersion phi beyond the kernel exceeds T_phi; the held-out gain per hit (Poisson log-likelihood of kernel x eta against the kernel alone, eta fitted before 2026-05-01 and scored on the months after it) exceeds T_gain; and the gain exceeds the 95th percentile of the same gain over 200 shuffles of eta within cohort. T_gain is the larger of the maximum and the mean plus 4 sd of the M1 null seeds of the version. T_phi is the larger of two values: the same edge (maximum, or mean plus 4 sd) taken over the M0 calibration seeds and the M1 null seeds together, and the phi floor, the smallest phi among the calibration seeds of the weakest planted fitness (lognormal sigma 0.25, fitness-only and with attachment), so that fitness means at least as strong as the weakest planted fitness used for calibration. With no fitness, preferential attachment is found when the lower limit of the kernel beta interval (two-way parent x uploader cluster bootstrap) exceeds T_kernel_beta, the midpoint between the largest M0 and the smallest M1 calibration lower limit. With fitness, the kernel beta is not used (gamma fitness without attachment mimics beta near 1) and preferential attachment is found when the within-node FE beta exceeds T_fe_beta, the midpoint between the largest fitness-only and the smallest M2 calibration FE beta. The label is (PA, fitness): (no, no) M0, (yes, no) M1, (no, yes) fitness_only, (yes, yes) M2; a needed signal that is not finite gives the label undetermined. Every threshold comes from calibration seeds only and carries a separation check that is reported when it fails and never retuned: the two midpoint thresholds need the lower class strictly below the upper class, and T_phi and T_gain need every no-fitness value (M0 calibration seeds, M1 null seeds) at or below the threshold and at least 80% of the calibration seeds of each lognormal sigma 1 fitness cell (fitness-only and M2) above it. In the recovery matrix every test seed of M0, M1 and the two fitness-only cells must get the label of its plant, and M2 needs at least 80% of its test seeds.

## Amendment (U-4): fitness-rule-1 became fitness-rule-2

The rule was amended once, by the user's decision U-4 (06-CONTEXT.md), after it failed on simulated networks and before any real fitness number was computed (D-08). The failed run is commit ec040d3: fitness-rule-1 labelled 46 of 50 asserted test seeds as planted (every miss was an M2 seed read as M1) and 8 of 12 separation checks held; no seed was falsely given an attachment or a fitness that was not planted. The four changes:

1. The kernel beta threshold is the midpoint of the largest M0 and the smallest M1 calibration lower limit of the kernel beta interval, the statistic that the rule tests, and no longer of the point estimates. The M0 and M1 calibration seeds therefore run the interval, and M1 became a calibration cell of this stage.
2. T_phi is the larger of the null edge over the M0 calibration seeds and the M1 null seeds together and a phi floor, the smallest phi of the calibration seeds of the weakest planted fitness (lognormal sigma 0.25, fitness-only and M2). The cell that holds the floor is named in the thresholds table (set by).
3. The shuffle control is the 95th percentile of 200 within-cohort shuffles of eta (gain_shuffle_p95), not one shuffle.
4. The pass mark: M0, M1 and both fitness-only cells still need every test seed labelled as planted; M2 (sigma 1) needs 8 of 10. In the separation checks of T_phi and T_gain every no-fitness value must be at or below the threshold and at least 80% of the calibration seeds of each sigma 1 fitness cell above it; the FE threshold and the kernel threshold stay strict checks.

Change 4 loosens the pass mark after a failure. Change 1 is not blind: the real kernel beta was already known from Phase 5 (pooled about 1.01, lower limit 0.92 to 0.95) when it was chosen. T_gain, T_fe_beta, the D-05 cutoff and score and the D-06 statistics are unchanged. The test seeds moved from 101 to 110, which were viewed in the failed run, to 201 to 210; the calibration seeds stay 1 to 10. Nothing was retuned after this run was seen.

Why M2 at sigma 1 is hard (a diagnosis on the calibration networks, not a result): one parent takes most of the held-out hits (42% to 96% on the calibration seeds), so the gain rests on one model and is sometimes negative or no better than its shuffles.

## Seeds

Calibration seeds 1 to 10 (M0, M1, fitness-only lognormal sigma 1, M2 and the two sigma 0.25 cells, per version; M0 and M1 with the kernel interval, the others point fits only) and the committed M1 null (results/rq2/fitness_null.csv, pooled rows) set the thresholds. The test seeds are 201, 202, 203, 204, 205, 206, 207, 208, 209, 210; they are disjoint from the calibration seeds, so a seed that sets a threshold never tests it. Streams are labels, so a rerun is bit-identical.

## Thresholds and their separation checks

| version | threshold | value | set by | lower classes | lower edge | upper classes | upper edge | share of fitness seeds above | separated |
|---|---|---:|---|---|---:|---|---:|---:|---|
| full | phi | 0.0253 | phi_floor:M2_s0.25 | M0;M1 (n 30) | 0.000765 | fitness_only;M2 (n 20) | 0.179 | 1 | yes |
| full | gain | 0.000154 | null_edge | M0;M1 (n 30) | 6.37e-05 | fitness_only;M2 (n 20) | 0.00486 | 1 | yes |
| full | kernel_beta | 0.493 | midpoint | M0 (n 10) | -0.00474 | M1 (n 10) | 0.991 | 1 | yes |
| full | fe_beta | -0.0484 | midpoint | fitness_only (n 10) | -0.782 | M2 (n 10) | 0.685 | 1 | yes |
| no_swarm | phi | 0.0218 | phi_floor:M2_s0.25 | M0;M1 (n 30) | 0.00205 | fitness_only;M2 (n 20) | 0.179 | 1 | yes |
| no_swarm | gain | 7.78e-05 | null_edge | M0;M1 (n 30) | 3.35e-05 | fitness_only;M2 (n 20) | 0.00246 | 1 | yes |
| no_swarm | kernel_beta | -0.0031 | midpoint | M0 (n 10) | -1 | M1 (n 10) | 0.994 | 1 | yes |
| no_swarm | fe_beta | 0.0571 | midpoint | fitness_only (n 10) | -0.767 | M2 (n 10) | 0.881 | 1 | yes |
| quant_collapsed | phi | 0.0269 | phi_floor:fitness_only_lognormal_s0.25 | M0;M1 (n 30) | 0.00331 | fitness_only;M2 (n 20) | 0.179 | 1 | yes |
| quant_collapsed | gain | 0.000472 | null_edge | M0;M1 (n 30) | 0.0002 | fitness_only;M2 (n 20) | -0.00277 | 0.9 | yes |
| quant_collapsed | kernel_beta | 0.492 | midpoint | M0 (n 10) | -0.00667 | M1 (n 10) | 0.991 | 1 | yes |
| quant_collapsed | fe_beta | -0.0708 | midpoint | fitness_only (n 10) | -0.745 | M2 (n 10) | 0.603 | 1 | yes |

T_phi and T_gain pass when every no-fitness value (M0 calibration seeds, M1 null seeds) is at or below the value and at least 80% of the seeds of each sigma 1 fitness cell are above it (the share column is the smaller of the two cells; for the two midpoint thresholds it is the share of the upper class above the midpoint). The lower and upper edges are the largest no-fitness and the smallest fitness value. A failed check is stored and reported and the threshold is not moved.

## Asserted matrix (no_swarm, label counts over 10 test seeds)

| cell | planted | M0 | M1 | fitness_only | M2 | undetermined | passed | pass mark | met |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| M0 | M0 | 10 | 0 | 0 | 0 | 0 | 10 of 10 | every seed | yes |
| M1 | M1 | 0 | 10 | 0 | 0 | 0 | 10 of 10 | every seed | yes |
| fitness_only_lognormal | fitness_only | 0 | 0 | 10 | 0 | 0 | 10 of 10 | every seed | yes |
| fitness_only_gamma2 | fitness_only | 0 | 0 | 10 | 0 | 0 | 10 of 10 | every seed | yes |
| M2 | M2 | 0 | 3 | 0 | 7 | 0 | 7 of 10 | 80% of the seeds | NO |

## Per-estimator numbers (means over seeds; reported, not asserted)

| version | role | cell | seeds | kernel beta | kernel beta lower limit | FE beta | phi | gain per hit | shuffle p95 | share on the FE bound |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | calibration | M0 | 10 | 0.275 | -0.9 | -1 | 0.00015 | -2.54e-07 | n/a | 1 |
| full | calibration | M1 | 10 | 0.999 | 0.994 | 0.214 | 0.000266 | -4.13e-06 | n/a | 0 |
| full | calibration | fitness_only_lognormal | 10 | 0.916 | n/a | -0.947 | 0.181 | 0.0118 | n/a | 0.3 |
| full | calibration | M2 | 10 | 1.38 | n/a | 0.832 | 0.446 | 0.0246 | n/a | 0 |
| full | calibration | fitness_only_lognormal_s0.25 | 10 | 1.26 | n/a | -1 | 0.0289 | 0.000373 | n/a | 1 |
| full | calibration | M2_s0.25 | 10 | 1.05 | n/a | 0.782 | 0.0291 | 0.0137 | n/a | 0 |
| no_swarm | calibration | M0 | 10 | -0.235 | -1 | -1 | 0.000291 | 1.24e-06 | n/a | 1 |
| no_swarm | calibration | M1 | 10 | 1 | 0.996 | -0.429 | 0.000124 | -2.02e-06 | n/a | 0 |
| no_swarm | calibration | fitness_only_lognormal | 10 | 0.918 | n/a | -0.946 | 0.184 | 0.00986 | n/a | 0.2 |
| no_swarm | calibration | M2 | 10 | 1.4 | n/a | 0.93 | 0.442 | 0.0202 | n/a | 0 |
| no_swarm | calibration | fitness_only_lognormal_s0.25 | 10 | 1.49 | n/a | -1 | 0.0293 | 0.000304 | n/a | 1 |
| no_swarm | calibration | M2_s0.25 | 10 | 1.04 | n/a | 0.66 | 0.0288 | 0.0113 | n/a | 0 |
| no_swarm | asserted | M0 | 10 | 0.0105 | -0.931 | -1 | 0.000239 | 1.37e-07 | 9.64e-07 | 1 |
| no_swarm | asserted | M1 | 10 | 1 | 0.996 | -0.442 | 7.15e-05 | 8.43e-06 | 5.97e-06 | 0 |
| no_swarm | asserted | fitness_only_lognormal | 10 | 0.92 | 0.889 | -0.921 | 0.185 | 0.00966 | -0.0038 | 0.4 |
| no_swarm | asserted | fitness_only_gamma2 | 10 | 0.532 | 0.49 | -1 | 0.139 | 0.00608 | -0.00468 | 1 |
| no_swarm | asserted | M2 | 10 | 1.32 | 1.25 | 0.907 | 0.326 | 0.00623 | 0.00847 | 0 |
| no_swarm | power | fitness_only_lognormal_s0.5 | 10 | 0.983 | 0.774 | -1 | 0.0951 | 0.00303 | -0.00251 | 1 |
| no_swarm | power | fitness_only_lognormal_s0.25 | 10 | 1.39 | 0.199 | -1 | 0.0293 | 0.000375 | -0.000193 | 1 |
| no_swarm | power | M2_s0.5 | 10 | 1.15 | 1.12 | 0.924 | 0.0628 | 0.0179 | 0.00711 | 0 |
| no_swarm | power | M2_s0.25 | 10 | 1.05 | 1.04 | 0.701 | 0.027 | 0.0104 | 0.00314 | 0 |
| quant_collapsed | calibration | M0 | 10 | 0.284 | -0.901 | -1 | 0.00066 | -4.29e-07 | n/a | 1 |
| quant_collapsed | calibration | M1 | 10 | 1 | 0.993 | 0.483 | 0.00191 | 0.000139 | n/a | 0 |
| quant_collapsed | calibration | fitness_only_lognormal | 10 | 0.917 | n/a | -0.946 | 0.182 | 0.0127 | n/a | 0.4 |
| quant_collapsed | calibration | M2 | 10 | 1.36 | n/a | 0.814 | 0.631 | 0.028 | n/a | 0 |
| quant_collapsed | calibration | fitness_only_lognormal_s0.25 | 10 | 1.53 | n/a | -1 | 0.0283 | 0.000373 | n/a | 1 |
| quant_collapsed | calibration | M2_s0.25 | 10 | 1.04 | n/a | 0.827 | 0.0347 | 0.0172 | n/a | 0 |

## The kernel beta of the fitness-only cells is spurious

The fitness-only cells plant no attachment (beta = 0 with a per-node fitness), yet the pooled kernel beta of their test seeds has mean 0.726 (lower interval limit mean 0.689): a spurious kernel beta, because gamma fitness without attachment is a birth process with intensity (k + s) / (b + t) and looks like linear attachment with hyperbolic aging. The kernel beta is reported for these cells and not asserted (D-07); the rule reads the within-node FE beta once fitness is found.

## Share of seeds on the FE bound (research open question 3)

The FE beta sits on its lower bound for many seeds of the cells without attachment; the share per version, cell and role is in the per-estimator table and in the numbers file as fe_at_bound_share. This is why the FE threshold is the midpoint between the largest fitness-only and the smallest M2 calibration value and not the fitness-only maximum plus its sd.

## Kernel interval

The asserted and power seeds, and the M0 and M1 calibration seeds, also run the two-way parent x uploader cluster bootstrap of the pooled kernel row with 200 replicates (rough percentile limits, as in the kernel sensitivity rows); the real data use the 1,000-replicate interval of Phase 5. Simulated attachments are independent given the kernel, so these intervals have the width of an independent world. The asserted and power seeds also score 200 within-cohort shuffles of eta (the shuffle p95 column).

## Power rows (secondary, not asserted)

Fitness-only and M2 with planted lognormal sigma 0.5 and 0.25, labelled by the same rule.

| cell | planted | seeds | share labelled fitness | M0 | M1 | fitness_only | M2 | undetermined |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fitness_only_lognormal_s0.5 | fitness_only | 10 | 1 | 0 | 0 | 10 | 0 | 0 |
| fitness_only_lognormal_s0.25 | fitness_only | 10 | 1 | 0 | 0 | 10 | 0 | 0 |
| M2_s0.5 | M2 | 10 | 0.9 | 0 | 1 | 0 | 9 | 0 |
| M2_s0.25 | M2 | 10 | 1 | 0 | 0 | 0 | 10 | 0 |

## Scope

This stage delivers the 2×2 part of DELIV-04; the known-tau aging recovery is delivered in Phase 7 with AGE-01.

The four matched bases, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and Gemma-2-9B, are not applicable to this block: simulated nets carry no matched-base subtrees, so there is nothing to read per base here; their real-data fitness rows are plan 06-12's.

The simulated attachments are independent draws, so this matrix says what the estimators and the rule do in a world without uploader clustering. A label on the real data is read against these results, and is not proof of fitness or of attachment.
