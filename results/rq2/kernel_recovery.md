# Simulator recovery of (a, beta) under the observed arrivals (SC2)

SC2: on networks simulated by load.simulate on the observed arrival schedule of the pooled four-family net of each version, the estimator of the headline (truncated Poisson fit at k_trunc, two-way Poisson(1) pigeonhole bootstrap with 200 replicates) recovers the planted (a, beta) in 45 of 45 asserted runs (full: 15 of 15; no_swarm: 15 of 15; quant_collapsed: 15 of 15); every asserted run passes both checks.

Two checks, both for a and for beta. The CI check: the planted value lies inside the 2.5% to 97.5% percentile limits of the bootstrap. The point check: the point estimate lies within TOL of the planted value. The point check is the sharper one: in a world without real dependence the bootstrap CI is about 2.5 times wider than the spread of the estimate over simulation seeds, so a CI alone would also accept a biased estimate. A run passes only when all four conditions hold.

Seeds and tolerance. TOL = 4 x the sample standard deviation (ddof 1) of the estimate over the calibration seeds 1 to 10 of the same version and setting (point fit only), rounded up to two significant digits; it is in kernel_recovery_tolerances.csv. The asserted seeds are 101, 102, 103; they are disjoint from the calibration seeds, so a seed that sets a tolerance never tests it. Every simulation and bootstrap stream is a label, so a rerun is bit-identical.

The five settings. M1 plants a = 1 and a = 3 (beta fixed at 1), M1' plants beta = 0.7 and beta = 1.3 at a = 1 and a = 0.2 at beta = 1. The planted beta stays in [0.7, 1.3]: beta of 1.5 and above condenses the network (one node takes a large share of all edges) and makes a simulation cost about 41 s, so no recovery is asserted there.

Scope. This is recovery under the observed arrivals, not under real dependence: the simulated children attach independently given the kernel, so the intervals here have the width of an independent world and say nothing about the clustering of real uploads by parent and by uploader that the bootstrap of the headline is for.

| version | setting | rule | planted a | planted beta | asserted | passed | max abs error a | max abs error beta | TOL a | TOL beta |
|---|---|---|---|---|---|---|---|---|---|---|
| full | M1_a1 | M1 | 1 | 1 | 3 | 3 | 0.00421 | 0.0025 | 0.023 | 0.0065 |
| full | M1_a3 | M1 | 3 | 1 | 3 | 3 | 0.142 | 0.0279 | 0.29 | 0.049 |
| full | M1p_b07 | M1p | 1 | 0.7 | 3 | 3 | 0.036 | 0.0131 | 0.071 | 0.021 |
| full | M1p_b13 | M1p | 1 | 1.3 | 3 | 3 | 0.0882 | 0.0552 | 0.29 | 0.19 |
| full | M1p_a02 | M1p | 0.2 | 1 | 3 | 3 | 0.00235 | 0.00111 | 0.0067 | 0.006 |
| no_swarm | M1_a1 | M1 | 1 | 1 | 3 | 3 | 0.0175 | 0.00396 | 0.04 | 0.013 |
| no_swarm | M1_a3 | M1 | 3 | 1 | 3 | 3 | 0.0507 | 0.00931 | 0.34 | 0.047 |
| no_swarm | M1p_b07 | M1p | 1 | 0.7 | 3 | 3 | 0.0167 | 0.00549 | 0.089 | 0.026 |
| no_swarm | M1p_b13 | M1p | 1 | 1.3 | 3 | 3 | 0.0659 | 0.0458 | 0.2 | 0.095 |
| no_swarm | M1p_a02 | M1p | 0.2 | 1 | 3 | 3 | 0.00307 | 0.00236 | 0.004 | 0.0024 |
| quant_collapsed | M1_a1 | M1 | 1 | 1 | 3 | 3 | 0.00894 | 0.00231 | 0.028 | 0.012 |
| quant_collapsed | M1_a3 | M1 | 3 | 1 | 3 | 3 | 0.111 | 0.0246 | 0.35 | 0.063 |
| quant_collapsed | M1p_b07 | M1p | 1 | 0.7 | 3 | 3 | 0.0281 | 0.00849 | 0.098 | 0.027 |
| quant_collapsed | M1p_b13 | M1p | 1 | 1.3 | 3 | 3 | 0.0126 | 0.0133 | 0.14 | 0.084 |
| quant_collapsed | M1p_a02 | M1p | 0.2 | 1 | 3 | 3 | 0.000891 | 0.00133 | 0.0049 | 0.0049 |
