# Recovery of a known aging curve (DELIV-04, D-02)

Known-tau half of DELIV-04 (handed over by fitness_recovery.md): on networks that load.simulate grows on the observed arrival schedule of each version with a planted aging curve, the stage passes its count rule (36 of 36 setting-and-seed groups on the asserted seeds have every row passed).

What was planted. exp_tau120: an exponential aging with tau 120 days, the version's primary kernel offset a and beta 1. power_nu1: a power-law aging with nu 1, same a and beta. step_beta1 and step_joint: the 12-step tables of the committed aging parameter files (the beta1 row with its a and beta 1, the joint row with its a and beta), the interface Phase 8 reads; every row of these two settings carries the aging_point_id of the rows it planted, so the round trip can be checked against the final values. The planted tau and nu are test values, not read from the real curve.

Which estimator gave what. Tau and nu come from rq2lib.ageparam.profile (ageparam-1): the kernel fitted on the (calendar month, k) table with the exposure of a piece replaced by the exact integral of the aging function over it, so the value does not depend on the bin edges. The step values and the joint beta come from rq2lib.agefit.fit (agefit-1), the step curve of the real data with the same edges, reference bin (30-60 days), dated-parent mask and truncation rule.

Target. A step value is compared with what the estimator returns on the planted model without noise: the expected hits of every age piece on the network's own arrivals and degrees, fitted by the same estimator (exact for the step tables, the exponential and the power law, so the bins of power_nu1 are judged too). The weighted bin average of the planted curve, which the first recovery run used, is kept in the column bin_average. The target differs from it for two reasons. The month-factor bias: the estimator holds one factor per calendar month and the arrivals come in bursts within a month, so it reads the youngest bins too high on a bursty schedule. The wide-bin shape of the curve: a step model in wide bins does not reproduce a smooth curve's bin average. On these simulated networks the target relative to the bin average (target / bin average - 1, mean over the asserted seeds) is:

| version | setting | bin 0 | bin 1 | bin 2 | largest elsewhere |
|---|---|---|---|---|---|
| full | exp_tau120 | 4.8% | 2.7% | 2.1% | 3.4% (bin 11) |
| full | power_nu1 | 5.9% | 4.6% | 3.9% | 4.3% (bin 11) |
| full | step_beta1 | 9.4% | 7.7% | 6.2% | 4.7% (bin 3) |
| full | step_joint | 5.5% | 3.0% | 1.9% | -3.7% (bin 6) |
| no_swarm | exp_tau120 | 2.7% | -0.1% | -0.2% | 3.7% (bin 11) |
| no_swarm | power_nu1 | 3.1% | 0.5% | 0.1% | 2.1% (bin 11) |
| no_swarm | step_beta1 | 5.3% | 2.2% | 1.0% | 0.4% (bin 3) |
| no_swarm | step_joint | 5.4% | 2.1% | 0.8% | -0.9% (bin 10) |
| quant_collapsed | exp_tau120 | 6.1% | 3.5% | 2.8% | -6.0% (bin 10) |
| quant_collapsed | power_nu1 | 7.8% | 6.3% | 4.6% | 4.3% (bin 11) |
| quant_collapsed | step_beta1 | 11.1% | 8.6% | 6.5% | -5.9% (bin 6) |
| quant_collapsed | step_joint | 7.5% | 7.0% | 1.8% | -7.9% (bin 4) |

On the real data the committed aging curve is not refitted. numbers_aging_month_bias.csv holds what a refit with one factor per UTC day instead of one per calendar month changes in the headline curve: full, joint fit: the largest shift in the youngest three bins is 3.4% and the largest share of the half-width of its real 95% interval, in any bin, is 17.9%; full, beta1 fit: the largest shift in the youngest three bins is 2.7% and the largest share of the half-width of its real 95% interval, in any bin, is 10.5%; no_swarm, joint fit: the largest shift in the youngest three bins is 2.2% and the largest share of the half-width of its real 95% interval, in any bin, is 9.3%; no_swarm, beta1 fit: the largest shift in the youngest three bins is 1.9% and the largest share of the half-width of its real 95% interval, in any bin, is 4.5%; quant_collapsed, joint fit: the largest shift in the youngest three bins is 6.6% and the largest share of the half-width of its real 95% interval, in any bin, is 22.0%; quant_collapsed, beta1 fit: the largest shift in the youngest three bins is 5.8% and the largest share of the half-width of its real 95% interval, in any bin, is 20.3%.

Seeds and tolerance. TOL = 4 x the sample standard deviation (ddof 1) of the error over the calibration seeds 1 to 10 of the same version, setting and quantity, rounded up to two significant digits; it is in aging_recovery_tolerances.csv. The asserted seeds are 101, 102, 103, with a two-way Poisson(1) bootstrap of 200 replicates; they are disjoint from the calibration seeds, so a seed that sets a tolerance never tests it. A parameter row checks the planted value against its percentile interval and the estimate against TOL; a bin row checks the exact target the same way. A bin is asserted when every calibration seed has at least 30 hits in it, otherwise it is reported (no bin was reported for too few hits: the smallest hit count of an asserted bin on a calibration seed was 192). The bootstrap of a simulated network is conservative, as in Phase 5, so the tolerance carries the sharpness.

Bias guard. For every asserted quantity the mean error over the 10 calibration networks (estimate minus the planted value, for a bin minus the exact target of that network) and its standard error are in aging_recovery_tolerances.csv. A quantity is flagged when its mean error is more than c standard errors from zero, c = t(n - 1).isf(0.05 / (2 K)): K = 141 asserted quantities in this run, so c = 5.55 at n = 10. The family level is 0.05: if every target were unbiased, any flag would have probability at most 0.05 (Bonferroni, whatever the dependence between the quantities). 0 of 141 asserted quantities are flagged.

Pass rule. The first recovery run of this check (commit 46dacde, 10 Dec 2026) asked every tau, nu and beta to lie inside its interval and its tolerance, every bin to lie inside its tolerance, and at most one bin per setting and seed to lie outside its interval. It had 324 tolerance checks; this run has 423. An unbiased estimate passes the tolerance part of that rule alone with probability about 36% over 324 checks and about 27% over 423 checks, so that rule failed a correct estimator by chance in about 64% of runs of 324 checks. That run failed, and the rule was changed after it: it now counts misses (the owner's choice of 13 Dec 2026, fixed in code before this run). The stage passes when no quantity is flagged by the guard, when at most 4 of the 423 checks miss their 4-sd tolerance and when at most 30 of the 423 intervals miss the planted or target value. Each bound is the 97.5% point of a binomial count with the per-check miss chance: 0.00311 for a tolerance (twice the upper tail of t at 4 with 9 degrees of freedom) and 5% for a 95% interval. An unbiased estimate passes with probability about 92%: the guard's false-flag chance (at most the family level 0.05) leaves 95%, the tolerance count stays within its bound with probability 0.989 and the interval count within its bound with 0.977. The owner accepted before this run this pass probability, with the family level and both bound levels kept as they were; it is not a target the rule was tuned to. These binomial figures treat the checks as independent, while the checks of one fit on one network share that network and its bootstrap draws, so a large miss count is somewhat more likely than they say; the standardized calibration errors of the asserted quantities of one version and setting had a mean correlation of 0.24. This run: 0 of 141 asserted quantities flagged by the guard, 0 of 423 tolerance checks missed (bound 4), 0 of 423 interval checks missed (bound 30), so the stage passed. With the planted bin average as the target the same rule gives 49 flags and fails.

| version | setting | seeds | seeds with every row passed | parameter | planted | max abs error | TOL | asserted bins | bins outside interval |
|---|---|---|---|---|---|---|---|---|---|
| full | exp_tau120 | 3 | 3 | tau | 120 | 1.33 | 2.3 | 33 | 0 |
| full | power_nu1 | 3 | 3 | nu | 1 | 0.0162 | 0.031 | 33 | 0 |
| full | step_beta1 | 3 | 3 | none | n/a | n/a | n/a | 33 | 0 |
| full | step_joint | 3 | 3 | beta | 1.32107 | 0.0138 | 0.031 | 33 | 0 |
| no_swarm | exp_tau120 | 3 | 3 | tau | 120 | 1.97 | 4.4 | 33 | 0 |
| no_swarm | power_nu1 | 3 | 3 | nu | 1 | 0.0135 | 0.065 | 33 | 0 |
| no_swarm | step_beta1 | 3 | 3 | none | n/a | n/a | n/a | 33 | 0 |
| no_swarm | step_joint | 3 | 3 | beta | 1.31059 | 0.00363 | 0.018 | 33 | 0 |
| quant_collapsed | exp_tau120 | 3 | 3 | tau | 120 | 0.911 | 3.1 | 33 | 0 |
| quant_collapsed | power_nu1 | 3 | 3 | nu | 1 | 0.00574 | 0.025 | 33 | 0 |
| quant_collapsed | step_beta1 | 3 | 3 | none | n/a | n/a | n/a | 33 | 0 |
| quant_collapsed | step_joint | 3 | 3 | beta | 1.22979 | 0.00743 | 0.016 | 33 | 0 |

Reported and not asserted: 108 quantities (joint fit (beta free) of a network planted with beta 1 (a wide bin shifts a free beta a little)); 33 quantities (the beta = 1 fit of a network planted with the joint beta, not the planted kernel).

Simulator step. The recovery networks are grown at a step of 1.95313e-05, the default step 0.000625 divided by 32, through load.simulate's own step argument; load.py and its default step are unchanged. The comparison networks (seeds 1, 2, 3; step_beta1, step_joint, power_nu1) are grown at the default step and are in aging_recovery.csv with the role default_step. The simulator's in-batch lag is the reason for the smaller step: load.simulate reads a parent's age at the first second of a batch, keeps the nodes that enter during a batch out of the pool and raises degrees only after the batch, so a network grown from a step curve at the default step attaches less in the youngest bin and more in the next. The owner chose 1/32 of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe. Mean relative error of the step value against the target (bins with enough hits):

| version | setting | bin | default step | recovery step |
|---|---|---|---|---|
| full | step_beta1 | 0 | -12.0% | -1.7% |
| full | step_beta1 | 1 | 7.4% | 0.5% |
| full | step_beta1 | 2 | 1.9% | 0.7% |
| full | step_joint | 0 | -11.4% | -0.5% |
| full | step_joint | 1 | 13.2% | -0.5% |
| full | step_joint | 2 | 3.6% | 0.3% |
| full | power_nu1 | 0 | -10.1% | 0.0% |
| full | power_nu1 | 1 | 0.8% | -0.5% |
| full | power_nu1 | 2 | -0.3% | -0.3% |
| no_swarm | step_beta1 | 0 | -16.0% | 0.1% |
| no_swarm | step_beta1 | 1 | 13.6% | 0.4% |
| no_swarm | step_beta1 | 2 | 2.8% | 0.4% |
| no_swarm | step_joint | 0 | -15.7% | -0.5% |
| no_swarm | step_joint | 1 | 12.6% | 0.6% |
| no_swarm | step_joint | 2 | 1.8% | 0.6% |
| no_swarm | power_nu1 | 0 | -9.0% | -0.3% |
| no_swarm | power_nu1 | 1 | 1.4% | 1.0% |
| no_swarm | power_nu1 | 2 | 0.9% | -0.4% |
| quant_collapsed | step_beta1 | 0 | -10.2% | -0.1% |
| quant_collapsed | step_beta1 | 1 | 5.1% | 0.2% |
| quant_collapsed | step_beta1 | 2 | -0.6% | 0.4% |
| quant_collapsed | step_joint | 0 | -15.7% | -0.1% |
| quant_collapsed | step_joint | 1 | 6.8% | -1.2% |
| quant_collapsed | step_joint | 2 | -2.2% | 0.4% |
| quant_collapsed | power_nu1 | 0 | -9.2% | -1.5% |
| quant_collapsed | power_nu1 | 1 | 0.6% | 0.2% |
| quant_collapsed | power_nu1 | 2 | -0.2% | 0.0% |

Step comparison, step_beta1, bins: the mean absolute error of the bins is smaller at the recovery step (0.126) than at the default step (1.47) (mean over full, no_swarm, quant_collapsed).

Step comparison, step_joint, bins: the mean absolute error of the bins is smaller at the recovery step (0.336) than at the default step (2.61) (mean over full, no_swarm, quant_collapsed).

Step comparison, power_nu1, bins: the mean absolute error of the bins is smaller at the recovery step (0.067) than at the default step (0.299) (mean over full, no_swarm, quant_collapsed).

Step comparison, power_nu1, nu: the error of nu, in absolute value, is about the same at the two steps, with no direction that three seeds can show. Per version, at the recovery step against the default step, it is larger on full (0.00783 against 0.0075), smaller on no_swarm (0.00837 against 0.00907) and larger on quant_collapsed (0.00678 against 0.00141). Averaged over full, no_swarm, quant_collapsed it is larger at the recovery step (0.00766 against 0.00599), and the difference of 0.00167 is within the spread between seeds: the standard deviation of the error of nu over the calibration seeds is 0.00622 to 0.016.

## Simulator finding for load.py and Phase 8

load.simulate reads a parent's age at the first second of a batch, keeps the candidates of a batch to the pool before it, and raises degrees only after the batch, so a network grown from a step curve at the default step attaches less in the youngest bin and more in the next; the size is the default-step column of the table above. It is gone with exact in-batch draws: thin each draw by the aging curve's value at the draw's own time over its value at the batch start (both at the parent's age), make the nodes that enter within the batch candidates, and raise degrees within the batch. load.py is owned by Person A and is not changed in this phase; Phase 8 grows its M3 networks at the default step unless that changes, and the Phase 7 notes whose networks are grown at the default step say so.

Matched base models. This block reports no real-network quantity: every row is a simulated network, and a simulated network carries no matched-base subtrees, so a row for Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Gemma-2-9B is undefined here; their real rows are in aging_groups.csv.

Scope. This is recovery under the observed arrivals, not under real dependence; no turnover, top share or young share is computed on these networks (they are grown with aging, D-15).
