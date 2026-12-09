# 2x2 recovery matrix and the pre-registered fitness rule (D-07, D-08, D-09)

On networks simulated by load.simulate on the observed arrival schedule of no_swarm (the primary row's a), the pre-registered rule labels 46 of 50 asserted test seeds as planted: 4 asserted seeds are labelled other than planted and are listed in fitness_recovery.csv (passed False). The thresholds that do it do not all pass their separation checks (see the table below), and the rule table is not written. No fitness number of the real network is in this file (D-08).

## The rule

Fitness is found when the NB2 overdispersion phi beyond the kernel exceeds its threshold T_phi, the held-out gain per hit (Poisson log-likelihood of kernel x eta against the kernel alone, eta fitted before 2026-05-01 and scored on the months after it) exceeds its threshold T_gain, and the gain beats the same gain with eta shuffled within cohort; T_phi and T_gain are the larger of the maximum and the mean plus 4 sd of the M1 null seeds of the version. With no fitness, preferential attachment is found when the lower limit of the kernel beta interval (two-way parent x uploader cluster bootstrap) exceeds T_kernel_beta, the midpoint between the largest M0 and the smallest M1 calibration kernel beta. With fitness, the kernel beta is not used (gamma fitness without attachment mimics beta near 1) and preferential attachment is found when the within-node FE beta exceeds T_fe_beta, the midpoint between the largest fitness-only and the smallest M2 calibration FE beta. The label is (PA, fitness): (no, no) M0, (yes, no) M1, (no, yes) fitness_only, (yes, yes) M2; a needed signal that is not finite gives the label undetermined. Every threshold comes from calibration seeds only and carries a separation check that is reported when it fails and never retuned.

## Seeds

Calibration seeds 1 to 10 (M0, fitness-only lognormal sigma 1 and M2, per version; point fits only) and the committed M1 null (results/rq2/fitness_null.csv, pooled rows) set the thresholds. The test seeds are 101, 102, 103, 104, 105, 106, 107, 108, 109, 110; they are disjoint from the calibration seeds, so a seed that sets a threshold never tests it. Streams are labels, so a rerun is bit-identical.

## Thresholds and their separation checks

| version | threshold | value | lower classes | lower edge | upper classes | upper edge | separated |
|---|---|---:|---|---:|---|---:|---|
| full | phi | 0.00102 | M0;M1 (n 30) | 0.000765 | fitness_only;M2 (n 20) | 0.179 | yes |
| full | gain | 0.000154 | M0;M1 (n 30) | 6.37e-05 | fitness_only;M2 (n 20) | 0.00486 | yes |
| full | kernel_beta | 1.79 | M0 (n 10) | 2.58 | M1 (n 20) | 0.997 | NO |
| full | fe_beta | -0.0484 | fitness_only (n 10) | -0.782 | M2 (n 10) | 0.685 | yes |
| no_swarm | phi | 0.000488 | M0;M1 (n 30) | 0.00205 | fitness_only;M2 (n 20) | 0.179 | NO |
| no_swarm | gain | 7.78e-05 | M0;M1 (n 30) | 3.35e-05 | fitness_only;M2 (n 20) | 0.00246 | yes |
| no_swarm | kernel_beta | 0.555 | M0 (n 10) | 0.113 | M1 (n 20) | 0.997 | yes |
| no_swarm | fe_beta | 0.0571 | fitness_only (n 10) | -0.767 | M2 (n 10) | 0.881 | yes |
| quant_collapsed | phi | 0.00461 | M0;M1 (n 30) | 0.00331 | fitness_only;M2 (n 20) | 0.179 | yes |
| quant_collapsed | gain | 0.000472 | M0;M1 (n 30) | 0.0002 | fitness_only;M2 (n 20) | -0.00277 | NO |
| quant_collapsed | kernel_beta | 1.66 | M0 (n 10) | 2.32 | M1 (n 20) | 0.996 | NO |
| quant_collapsed | fe_beta | -0.0708 | fitness_only (n 10) | -0.745 | M2 (n 10) | 0.603 | yes |

T_phi and T_gain are placed from the M1 null alone and the check asks that the M0 calibration seeds lie below them too; a failed check is stored and reported and the threshold is not moved.

## Asserted matrix (no_swarm, label counts over 10 test seeds)

| cell | planted | M0 | M1 | fitness_only | M2 | undetermined | passed |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 | M0 | 10 | 0 | 0 | 0 | 0 | 10 of 10 |
| M1 | M1 | 0 | 10 | 0 | 0 | 0 | 10 of 10 |
| fitness_only_lognormal | fitness_only | 0 | 0 | 10 | 0 | 0 | 10 of 10 |
| fitness_only_gamma2 | fitness_only | 0 | 0 | 10 | 0 | 0 | 10 of 10 |
| M2 | M2 | 0 | 4 | 0 | 6 | 0 | 6 of 10 |

## Per-estimator numbers (means over seeds; reported, not asserted)

| version | role | cell | seeds | kernel beta | kernel beta lower limit | FE beta | phi | gain per hit | share on the FE bound |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| full | calibration | M0 | 10 | 0.275 | n/a | -1 | 0.00015 | -2.54e-07 | 1 |
| full | calibration | fitness_only_lognormal | 10 | 0.916 | n/a | -0.947 | 0.181 | 0.0118 | 0.3 |
| full | calibration | M2 | 10 | 1.38 | n/a | 0.832 | 0.446 | 0.0246 | 0 |
| no_swarm | calibration | M0 | 10 | -0.235 | n/a | -1 | 0.000291 | 1.24e-06 | 1 |
| no_swarm | calibration | fitness_only_lognormal | 10 | 0.918 | n/a | -0.946 | 0.184 | 0.00986 | 0.2 |
| no_swarm | calibration | M2 | 10 | 1.4 | n/a | 0.93 | 0.442 | 0.0202 | 0 |
| no_swarm | asserted | M0 | 10 | 0.139 | -1 | -1 | 0.00083 | -3.11e-07 | 1 |
| no_swarm | asserted | M1 | 10 | 0.999 | 0.994 | -0.443 | 0.000101 | -1.14e-05 | 0 |
| no_swarm | asserted | fitness_only_lognormal | 10 | 0.919 | 0.888 | -0.941 | 0.185 | 0.00996 | 0.2 |
| no_swarm | asserted | fitness_only_gamma2 | 10 | 0.542 | 0.499 | -1 | 0.138 | 0.00602 | 1 |
| no_swarm | asserted | M2 | 10 | 1.38 | 1.3 | 0.885 | 0.407 | 0.00979 | 0 |
| no_swarm | power | fitness_only_lognormal_s0.5 | 10 | 1.03 | 0.796 | -1 | 0.0957 | 0.00294 | 1 |
| no_swarm | power | fitness_only_lognormal_s0.25 | 10 | 1.82 | 0.23 | -1 | 0.0295 | 0.000314 | 1 |
| no_swarm | power | M2_s0.5 | 10 | 1.14 | 1.11 | 0.913 | 0.0605 | 0.0119 | 0 |
| no_swarm | power | M2_s0.25 | 10 | 1.04 | 1.03 | 0.636 | 0.0268 | 0.0105 | 0 |
| quant_collapsed | calibration | M0 | 10 | 0.284 | n/a | -1 | 0.00066 | -4.29e-07 | 1 |
| quant_collapsed | calibration | fitness_only_lognormal | 10 | 0.917 | n/a | -0.946 | 0.182 | 0.0127 | 0.4 |
| quant_collapsed | calibration | M2 | 10 | 1.36 | n/a | 0.814 | 0.631 | 0.028 | 0 |

## The kernel beta of the fitness-only cells is spurious

The fitness-only cells plant no attachment (beta = 0 with a per-node fitness), yet the pooled kernel beta of their test seeds has mean 0.73 (lower interval limit mean 0.693): a spurious kernel beta, because gamma fitness without attachment is a birth process with intensity (k + s) / (b + t) and looks like linear attachment with hyperbolic aging. The kernel beta is reported for these cells and not asserted (D-07); the rule reads the within-node FE beta once fitness is found.

## Share of seeds on the FE bound (research open question 3)

The FE beta sits on its lower bound for many seeds of the cells without attachment; the share per version, cell and role is in the per-estimator table and in the numbers file as fe_at_bound_share. This is why the FE threshold is the midpoint between the largest fitness-only and the smallest M2 calibration value and not the fitness-only maximum plus its sd.

## Kernel interval

The asserted and power seeds also run the two-way parent x uploader cluster bootstrap of the pooled kernel row with 200 replicates (rough percentile limits, as in the kernel sensitivity rows); the real data use the 1,000-replicate interval of Phase 5. Simulated attachments are independent given the kernel, so these intervals have the width of an independent world.

## Power rows (secondary, not asserted)

Fitness-only and M2 with planted lognormal sigma 0.5 and 0.25, labelled by the same rule.

| cell | planted | seeds | share labelled fitness | M0 | M1 | fitness_only | M2 | undetermined |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fitness_only_lognormal_s0.5 | fitness_only | 10 | 1 | 0 | 0 | 10 | 0 | 0 |
| fitness_only_lognormal_s0.25 | fitness_only | 10 | 1 | 0 | 0 | 10 | 0 | 0 |
| M2_s0.5 | M2 | 10 | 1 | 0 | 0 | 0 | 10 | 0 |
| M2_s0.25 | M2 | 10 | 1 | 0 | 0 | 0 | 10 | 0 |

## Scope

This stage delivers the 2×2 part of DELIV-04; the known-tau aging recovery is delivered in Phase 7 with AGE-01.

The four matched bases, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and Gemma-2-9B, are not applicable to this block: simulated nets carry no matched-base subtrees, so there is nothing to read per base here; their real-data fitness rows are plan 06-12's.

The simulated attachments are independent draws, so this matrix says what the estimators and the rule do in a world without uploader clustering. A label on the real data is read against these results, and is not proof of fitness or of attachment.
