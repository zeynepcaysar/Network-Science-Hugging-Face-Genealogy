# Recovery of a known aging curve (DELIV-04, D-02)

**Failed.** 19 of 36 (version, setting, seed) checks on the asserted seeds failed: full exp_tau120 seed 101; full step_beta1 seed 101; full step_beta1 seed 102; full step_beta1 seed 103; full step_joint seed 102; no_swarm exp_tau120 seed 103; no_swarm step_beta1 seed 101; no_swarm step_beta1 seed 102; no_swarm step_beta1 seed 103; no_swarm step_joint seed 101; no_swarm step_joint seed 102; no_swarm step_joint seed 103; quant_collapsed exp_tau120 seed 101; quant_collapsed exp_tau120 seed 102; quant_collapsed exp_tau120 seed 103; quant_collapsed step_beta1 seed 101; quant_collapsed step_beta1 seed 102; quant_collapsed step_beta1 seed 103; quant_collapsed step_joint seed 103. The rows are in aging_recovery.csv (setting_passed False) and the failed rows are listed below the table. No tolerance, planted value, bin edge or reference bin was changed after the failure; a failure is a result.

Known-tau half of DELIV-04 (handed over by fitness_recovery.md): on networks that load.simulate grows on the observed arrival schedule of each version with a planted aging curve, 17 of 36 setting checks on the asserted seeds pass.

What was planted. exp_tau120: an exponential aging with tau 120 days, the version's primary kernel offset a and beta 1. power_nu1: a power-law aging with nu 1, same a and beta. step_beta1 and step_joint: the 12-step tables of the committed aging parameter files (the beta1 row with its a and beta 1, the joint row with its a and beta), the interface Phase 8 reads; every row of these two settings carries the aging_point_id of the rows it planted, so the round trip can be checked against the final values. The planted tau and nu are test values, not read from the real curve.

Which estimator gave what. Tau and nu come from rq2lib.ageparam.profile (ageparam-1): the kernel fitted on the (calendar month, k) table with the exposure of a piece replaced by the exact integral of the aging function over it, so the value does not depend on the bin edges. The step values and the joint beta come from rq2lib.agefit.fit (agefit-1), the step curve of the real data with the same edges, reference bin (30-60 days), dated-parent mask and truncation rule. A step value is compared with the weighted average of the planted curve over its bin (weight of a piece: fitted month factor x planted (k + a)^beta x seconds), which is what the estimator can see, and never with the curve at a bin midpoint.

Seeds and tolerance. TOL = 4 x the sample standard deviation (ddof 1) of the error over the calibration seeds 1 to 10 of the same version, setting and quantity, rounded up to two significant digits; it is in aging_recovery_tolerances.csv. The asserted seeds are 101, 102, 103, with a two-way Poisson(1) bootstrap of 200 replicates; they are disjoint from the calibration seeds, so a seed that sets a tolerance never tests it. A parameter passes when the planted value lies inside its percentile interval and the estimate is within TOL. A setting passes on a seed when its parameter passes, every asserted bin is within TOL and at most 1 asserted bin misses its interval (eleven 95% intervals miss one by chance in about four seeds of ten; the tolerance has no exception). A bin is asserted when every calibration seed has at least 30 hits in it, otherwise it is reported (an exponential with tau 120 days leaves almost no hits after two years). The bootstrap of a simulated network is conservative, as in Phase 5, so the tolerance carries the sharpness.

| version | setting | seeds | passed | parameter | planted | max abs error | TOL | asserted bins | bins outside interval (max per seed) |
|---|---|---|---|---|---|---|---|---|---|
| full | exp_tau120 | 3 | 2 | tau | 120 | 1.31 | 1.9 | 11 | 1 |
| full | power_nu1 | 3 | 3 | nu | 1 | 0.00956 | 0.023 | 0 | 0 |
| full | step_beta1 | 3 | 0 | none | n/a | n/a | n/a | 11 | 4 |
| full | step_joint | 3 | 2 | beta | 1.32107 | 0.00599 | 0.033 | 11 | 2 |
| no_swarm | exp_tau120 | 3 | 2 | tau | 120 | 1.68 | 4 | 11 | 2 |
| no_swarm | power_nu1 | 3 | 3 | nu | 1 | 0.0214 | 0.055 | 0 | 0 |
| no_swarm | step_beta1 | 3 | 0 | none | n/a | n/a | n/a | 11 | 3 |
| no_swarm | step_joint | 3 | 0 | beta | 1.31059 | 0.00445 | 0.011 | 11 | 2 |
| quant_collapsed | exp_tau120 | 3 | 0 | tau | 120 | 1.33 | 1.9 | 11 | 1 |
| quant_collapsed | power_nu1 | 3 | 3 | nu | 1 | 0.0137 | 0.018 | 0 | 0 |
| quant_collapsed | step_beta1 | 3 | 0 | none | n/a | n/a | n/a | 11 | 3 |
| quant_collapsed | step_joint | 3 | 2 | beta | 1.22979 | 0.00957 | 0.019 | 11 | 1 |

Failed rows (asserted quantity outside its tolerance or interval):

| version | setting | seed | quantity | fit | bin | planted | estimate | lower | upper | TOL |
|---|---|---|---|---|---|---|---|---|---|---|
| full | exp_tau120 | 101 | bin | beta1 | 6 | 0.785 | 0.7624 | 0.7386 | 0.7842 | 0.017 |
| full | step_beta1 | 101 | bin | beta1 | 1 | 19.79 | 22.98 | 21.88 | 24.13 | 0.92 |
| full | step_beta1 | 101 | bin | beta1 | 2 | 6.788 | 7.405 | 7.013 | 7.752 | 0.24 |
| full | step_beta1 | 101 | bin | beta1 | 3 | 3.29 | 3.489 | 3.3 | 3.671 | 0.097 |
| full | step_beta1 | 101 | bin | beta1 | 4 | 1.793 | 1.843 | 1.735 | 1.927 | 0.042 |
| full | step_beta1 | 101 | bin | beta1 | 11 | 0.04989 | 0.05236 | 0.05031 | 0.05424 | 0.0021 |
| full | step_beta1 | 102 | bin | beta1 | 1 | 19.79 | 22.94 | 22.03 | 24.04 | 0.92 |
| full | step_beta1 | 102 | bin | beta1 | 2 | 6.788 | 7.264 | 6.965 | 7.593 | 0.24 |
| full | step_beta1 | 102 | bin | beta1 | 3 | 3.29 | 3.415 | 3.246 | 3.612 | 0.097 |
| full | step_beta1 | 103 | bin | beta1 | 1 | 19.79 | 22.85 | 21.96 | 23.75 | 0.92 |
| full | step_beta1 | 103 | bin | beta1 | 2 | 6.788 | 7.267 | 6.922 | 7.576 | 0.24 |
| full | step_beta1 | 103 | bin | beta1 | 3 | 3.29 | 3.436 | 3.219 | 3.648 | 0.097 |
| full | step_beta1 | 103 | bin | beta1 | 4 | 1.793 | 1.863 | 1.768 | 1.935 | 0.042 |
| full | step_joint | 102 | bin | joint | 1 | 34.27 | 42.46 | 38.84 | 46.3 | 6.2 |
| no_swarm | step_beta1 | 101 | bin | beta1 | 0 | 118.2 | 104.5 | 100.5 | 108.6 | 2.4 |
| no_swarm | step_beta1 | 101 | bin | beta1 | 1 | 19.15 | 22.14 | 21.43 | 22.93 | 0.82 |
| no_swarm | step_beta1 | 101 | bin | beta1 | 2 | 6.587 | 6.807 | 6.527 | 7.1 | 0.2 |
| no_swarm | step_beta1 | 102 | bin | beta1 | 0 | 118.2 | 106.5 | 102.7 | 111.1 | 2.4 |
| no_swarm | step_beta1 | 102 | bin | beta1 | 1 | 19.15 | 22.27 | 21.48 | 23.14 | 0.82 |
| no_swarm | step_beta1 | 103 | bin | beta1 | 0 | 118.2 | 103.3 | 99.66 | 108 | 2.4 |
| no_swarm | step_beta1 | 103 | bin | beta1 | 1 | 19.15 | 21.98 | 21.24 | 22.87 | 0.82 |
| no_swarm | step_joint | 101 | bin | joint | 0 | 197.5 | 178.9 | 169.3 | 189 | 14 |
| no_swarm | step_joint | 101 | bin | joint | 1 | 32.2 | 36.87 | 34.8 | 39.08 | 1.6 |
| no_swarm | step_joint | 102 | bin | joint | 0 | 197.5 | 172.2 | 165.6 | 179.9 | 14 |
| no_swarm | step_joint | 102 | bin | joint | 1 | 32.2 | 36.88 | 35.37 | 38.88 | 1.6 |
| no_swarm | step_joint | 103 | bin | joint | 0 | 197.5 | 176.6 | 168.1 | 184.7 | 14 |
| no_swarm | step_joint | 103 | bin | joint | 1 | 32.2 | 37.61 | 35.52 | 39.38 | 1.6 |
| quant_collapsed | exp_tau120 | 101 | bin | beta1 | 10 | 0.02114 | 0.02 | 0.019 | 0.02093 | 0.00087 |
| quant_collapsed | exp_tau120 | 102 | bin | beta1 | 10 | 0.02121 | 0.0199 | 0.0191 | 0.02073 | 0.00087 |
| quant_collapsed | exp_tau120 | 103 | bin | beta1 | 2 | 1.409 | 1.521 | 1.409 | 1.651 | 0.084 |
| quant_collapsed | exp_tau120 | 103 | bin | beta1 | 10 | 0.02112 | 0.01995 | 0.01919 | 0.02078 | 0.00087 |
| quant_collapsed | step_beta1 | 101 | bin | beta1 | 1 | 11.47 | 13.1 | 12.33 | 14.12 | 0.63 |
| quant_collapsed | step_beta1 | 101 | bin | beta1 | 2 | 6.303 | 6.725 | 6.287 | 7.163 | 0.33 |
| quant_collapsed | step_beta1 | 101 | bin | beta1 | 3 | 3.43 | 3.595 | 3.29 | 3.9 | 0.12 |
| quant_collapsed | step_beta1 | 101 | bin | beta1 | 6 | 0.6533 | 0.617 | 0.5723 | 0.6567 | 0.032 |
| quant_collapsed | step_beta1 | 102 | bin | beta1 | 1 | 11.47 | 13.28 | 12.39 | 14.02 | 0.63 |
| quant_collapsed | step_beta1 | 102 | bin | beta1 | 2 | 6.303 | 6.807 | 6.418 | 7.247 | 0.33 |
| quant_collapsed | step_beta1 | 102 | bin | beta1 | 6 | 0.6533 | 0.6167 | 0.569 | 0.6647 | 0.032 |
| quant_collapsed | step_beta1 | 103 | bin | beta1 | 1 | 11.47 | 12.88 | 12.01 | 13.84 | 0.63 |
| quant_collapsed | step_beta1 | 103 | bin | beta1 | 2 | 6.303 | 6.815 | 6.462 | 7.17 | 0.33 |
| quant_collapsed | step_beta1 | 103 | bin | beta1 | 6 | 0.6533 | 0.6038 | 0.5492 | 0.6498 | 0.032 |
| quant_collapsed | step_beta1 | 103 | bin | beta1 | 7 | 0.4745 | 0.4562 | 0.436 | 0.476 | 0.016 |
| quant_collapsed | step_beta1 | 103 | bin | beta1 | 10 | 0.1217 | 0.1178 | 0.1123 | 0.1231 | 0.0037 |
| quant_collapsed | step_joint | 103 | bin | joint | 1 | 19.05 | 23.19 | 20.1 | 26.89 | 3.2 |

Bias the tolerance would hide. For every asserted quantity the mean error over the 10 calibration networks (estimate minus planted value, for a bin minus the planted bin average) and its standard error are in aging_recovery_tolerances.csv; they decide nothing, the pass rule and the tolerance stay as they are. 77 of 108 asserted quantities have a mean error beyond two standard errors; by chance about 8 in 100 would (8.3 of 108). 10 networks cannot show a bias below about 0.6 of one network's sd (two standard errors are 2 / sqrt(n) sd).

Beyond two standard errors: full exp_tau120 bin 0 (beta1) (mean error -0.0886, se 0.0132, TOL 0.17); full exp_tau120 bin 1 (beta1) (mean error 0.0436, se 0.00811, TOL 0.11); full exp_tau120 bin 2 (beta1) (mean error 0.0248, se 0.00814, TOL 0.11); full exp_tau120 bin 3 (beta1) (mean error 0.00946, se 0.00427, TOL 0.055); full exp_tau120 bin 4 (beta1) (mean error -0.00796, se 0.00283, TOL 0.036); full exp_tau120 bin 6 (beta1) (mean error -0.00949, se 0.0013, TOL 0.017); full exp_tau120 bin 7 (beta1) (mean error 0.002, se 0.000762, TOL 0.0097); full exp_tau120 bin 8 (beta1) (mean error 0.00389, se 0.000415, TOL 0.0053); full exp_tau120 bin 9 (beta1) (mean error 0.00101, se 0.000202, TOL 0.0026); full exp_tau120 bin 10 (beta1) (mean error -0.000178, se 4.86e-05, TOL 0.00062); full exp_tau120 bin 11 (beta1) (mean error 0.000107, se 1.54e-05, TOL 0.0002); full exp_tau120 tau (mean error 0.622, se 0.148, TOL 1.9); full power_nu1 nu (mean error -0.00665, se 0.00181, TOL 0.023); full step_beta1 bin 0 (beta1) (mean error -5.3, se 0.384, TOL 4.9); full step_beta1 bin 1 (beta1) (mean error 3.18, se 0.0723, TOL 0.92); full step_beta1 bin 2 (beta1) (mean error 0.549, se 0.0183, TOL 0.24); full step_beta1 bin 3 (beta1) (mean error 0.178, se 0.00765, TOL 0.097); full step_beta1 bin 4 (beta1) (mean error 0.0512, se 0.00331, TOL 0.042); full step_beta1 bin 7 (beta1) (mean error 0.00563, se 0.00116, TOL 0.015); full step_beta1 bin 8 (beta1) (mean error 0.00841, se 0.00139, TOL 0.018); full step_beta1 bin 9 (beta1) (mean error 0.00295, se 0.000965, TOL 0.013); full step_beta1 bin 10 (beta1) (mean error 0.00162, se 0.000413, TOL 0.0053); full step_beta1 bin 11 (beta1) (mean error 0.0019, se 0.000164, TOL 0.0021); full step_joint bin 0 (joint) (mean error -12.4, se 2.88, TOL 37); full step_joint bin 1 (joint) (mean error 5.07, se 0.482, TOL 6.2); full step_joint bin 2 (joint) (mean error 0.461, se 0.13, TOL 1.7); full step_joint bin 4 (joint) (mean error -0.0586, se 0.0199, TOL 0.26); full step_joint bin 6 (joint) (mean error -0.0316, se 0.00389, TOL 0.05); full step_joint bin 7 (joint) (mean error -0.00673, se 0.0029, TOL 0.037); full step_joint bin 8 (joint) (mean error -0.00437, se 0.0019, TOL 0.024); no_swarm exp_tau120 bin 0 (beta1) (mean error -0.108, se 0.012, TOL 0.16); no_swarm exp_tau120 bin 3 (beta1) (mean error -0.0158, se 0.00475, TOL 0.061); no_swarm exp_tau120 bin 4 (beta1) (mean error -0.00933, se 0.00418, TOL 0.053); no_swarm exp_tau120 bin 7 (beta1) (mean error 0.00492, se 0.000907, TOL 0.012); no_swarm exp_tau120 bin 8 (beta1) (mean error 0.00302, se 0.000587, TOL 0.0075); no_swarm exp_tau120 bin 9 (beta1) (mean error 0.00188, se 0.000393, TOL 0.005); no_swarm exp_tau120 bin 10 (beta1) (mean error 0.000547, se 7.14e-05, TOL 0.00091); no_swarm exp_tau120 bin 11 (beta1) (mean error 8.4e-05, se 3.14e-05, TOL 0.0004); no_swarm exp_tau120 tau (mean error 0.876, se 0.312, TOL 4); no_swarm step_beta1 bin 0 (beta1) (mean error -13.5, se 0.184, TOL 2.4); no_swarm step_beta1 bin 1 (beta1) (mean error 3.03, se 0.0641, TOL 0.82); no_swarm step_beta1 bin 2 (beta1) (mean error 0.254, se 0.0152, TOL 0.2); no_swarm step_beta1 bin 3 (beta1) (mean error 0.0261, se 0.0124, TOL 0.16); no_swarm step_beta1 bin 6 (beta1) (mean error 0.00607, se 0.00251, TOL 0.032); no_swarm step_joint bin 0 (joint) (mean error -22.2, se 1.05, TOL 14); no_swarm step_joint bin 1 (joint) (mean error 4.95, se 0.122, TOL 1.6); no_swarm step_joint bin 2 (joint) (mean error 0.33, se 0.048, TOL 0.61); quant_collapsed exp_tau120 bin 0 (beta1) (mean error -0.0661, se 0.018, TOL 0.23); quant_collapsed exp_tau120 bin 2 (beta1) (mean error 0.0394, se 0.00662, TOL 0.084); quant_collapsed exp_tau120 bin 3 (beta1) (mean error 0.0187, se 0.0085, TOL 0.11); quant_collapsed exp_tau120 bin 4 (beta1) (mean error -0.00845, se 0.00326, TOL 0.042); quant_collapsed exp_tau120 bin 6 (beta1) (mean error -0.0251, se 0.00253, TOL 0.032); quant_collapsed exp_tau120 bin 7 (beta1) (mean error -0.00345, se 0.00146, TOL 0.019); quant_collapsed exp_tau120 bin 8 (beta1) (mean error 0.00263, se 0.000581, TOL 0.0074); quant_collapsed exp_tau120 bin 9 (beta1) (mean error -0.00133, se 0.000428, TOL 0.0055); quant_collapsed exp_tau120 bin 10 (beta1) (mean error -0.00111, se 6.87e-05, TOL 0.00087); quant_collapsed exp_tau120 bin 11 (beta1) (mean error 9.09e-05, se 1.36e-05, TOL 0.00018); quant_collapsed exp_tau120 tau (mean error 0.67, se 0.15, TOL 1.9); quant_collapsed power_nu1 nu (mean error -0.00543, se 0.00134, TOL 0.018); quant_collapsed step_beta1 bin 1 (beta1) (mean error 1.62, se 0.0497, TOL 0.63); quant_collapsed step_beta1 bin 2 (beta1) (mean error 0.482, se 0.0259, TOL 0.33); quant_collapsed step_beta1 bin 3 (beta1) (mean error 0.104, se 0.00901, TOL 0.12); quant_collapsed step_beta1 bin 4 (beta1) (mean error -0.0126, se 0.00551, TOL 0.07); quant_collapsed step_beta1 bin 6 (beta1) (mean error -0.0338, se 0.00249, TOL 0.032); quant_collapsed step_beta1 bin 7 (beta1) (mean error -0.0143, se 0.00126, TOL 0.016); quant_collapsed step_beta1 bin 8 (beta1) (mean error -0.0062, se 0.000846, TOL 0.011); quant_collapsed step_beta1 bin 9 (beta1) (mean error -0.00458, se 0.000792, TOL 0.011); quant_collapsed step_beta1 bin 10 (beta1) (mean error -0.00313, se 0.000292, TOL 0.0037); quant_collapsed step_joint bin 0 (joint) (mean error -4.28, se 0.734, TOL 9.3); quant_collapsed step_joint bin 1 (joint) (mean error 2.8, se 0.252, TOL 3.2); quant_collapsed step_joint bin 2 (joint) (mean error 0.326, se 0.0979, TOL 1.3); quant_collapsed step_joint bin 4 (joint) (mean error -0.176, se 0.0221, TOL 0.28); quant_collapsed step_joint bin 6 (joint) (mean error -0.0474, se 0.00729, TOL 0.093); quant_collapsed step_joint bin 7 (joint) (mean error -0.0162, se 0.00346, TOL 0.044); quant_collapsed step_joint bin 8 (joint) (mean error -0.00907, se 0.00258, TOL 0.033); quant_collapsed step_joint bin 9 (joint) (mean error -0.00536, se 0.000989, TOL 0.013); quant_collapsed step_joint bin 10 (joint) (mean error -0.00253, se 0.000771, TOL 0.0098).

Reported and not asserted: 66 quantities (bins of the planted power law (the simulator reads that age at the start of a batch)); 75 quantities (joint fit (beta free) of a network planted with beta 1 (a wide bin shifts a free beta a little)); 33 quantities (the beta = 1 fit of a network planted with the joint beta, not the planted kernel).

Half step. The planted power law and step table are also grown at half the simulator step (load.SIM_STEP / 2) on no_swarm, seeds 1 to 3, because the simulator reads the age of a power-law or step network at the first second of a batch; reported beside the default step on the same seeds, not asserted.

| setting | quantity | seeds | mean error, default step | mean error, half step | mean abs error, default | mean abs error, half |
|---|---|---|---|---|---|---|
| power_nu1 | nu | 3 | -0.00532 | -0.00737 | 0.00589 | 0.0109 |
| power_nu1 | bin | 3 | -0.0347 | -0.0128 | 0.253 | 0.0651 |
| step_beta1 | bin | 3 | -0.305 | -0.247 | 0.912 | 0.629 |

Matched base models. This block reports no real-network quantity: every row is a simulated network, and a simulated network carries no matched-base subtrees, so a row for Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Gemma-2-9B is undefined here; their real rows are in aging_groups.csv (plan 07-13).

Scope. This is recovery under the observed arrivals, not under real dependence; no turnover, top share or young share is computed on these networks (they are grown with aging, D-15).
