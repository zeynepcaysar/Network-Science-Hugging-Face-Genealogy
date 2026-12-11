# Checks of the aging claim (cut list)

The fifth control, M2 at sigma 1, removes no claimed bin on any version or fit: the claimed span is the one with four controls. The launch check runs are shown beside the headline curve and carry no claim: without children from the parent's own uploader and without the parent's first 7 days.

## The fifth control: M2 at sigma 1

M2 at sigma 1 is grown like the other controls: 20 networks per version on the version's own arrivals, the version's primary kernel offset a, weight eta (k + a) with a lognormal eta of sigma 1, and no aging. The measured strength is far below that (lognormal sigma 0.2 to 0.25 on the pooled rows), so this control asks whether stronger fitness than we measured makes a network without aging fall as steeply as the real curve.

With all five controls aging is claimed, with the joint fit (beta free): full from 60 days on; no_swarm from 60 days on; quant_collapsed from 60 days on.
With beta fixed at 1: full from 60 to 90 days; no_swarm in no age bin; quant_collapsed from 60 to 90 days.

In every claimed bin the real value is also below the lowest seed of every one of the five controls, so "faster than in every network grown without aging" holds seed by seed.

Keeping all parents, as the networks grown without aging do, changes the verdict with five controls in no age bin on any version.

## Check run: without children from the parent's own uploader

This is a check run beside the headline, not a result: the headline curve counts every child, launch activity included (D-03). No claim rule is applied to it. A child counts as the parent's own when it was uploaded by the same account; those hits leave the numerator and the exposure stays.

Share of the counted hits of the dated parents that the check removed: full 4.6%; no_swarm 6.1%; quant_collapsed 3.6%.

- full, joint fit: 0-1d 150 [36.3, 286] (headline 212); 14-30d 2.07 [1.85, 2.31] (headline 2.1); 60-90d 0.575 [0.485, 0.651] (headline 0.568); 180-270d 0.219 [0.175, 0.292] (headline 0.211); 730d+ 0.0187 [0.0135, 0.0252] (headline 0.0181). Fitted on 259,257 hits (62.9% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 67.4%.
- full, beta = 1 fit: 0-1d 83.8 [18, 205] (headline 123); 14-30d 1.75 [1.57, 1.98] (headline 1.79); 60-90d 0.69 [0.609, 0.767] (headline 0.678); 180-270d 0.416 [0.332, 0.561] (headline 0.397); 730d+ 0.0526 [0.0351, 0.0693] (headline 0.0499). Fitted on 259,257 hits (62.9% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 67.4%.
- no_swarm, joint fit: 0-1d 141 [34.9, 273] (headline 197); 14-30d 2.02 [1.81, 2.29] (headline 2.06); 60-90d 0.602 [0.532, 0.678] (headline 0.594); 180-270d 0.195 [0.16, 0.233] (headline 0.19); 730d+ 0.019 [0.0136, 0.0256] (headline 0.0189). Fitted on 249,513 hits (80.6% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 86.7%.
- no_swarm, beta = 1 fit: 0-1d 80.9 [17.3, 178] (headline 118); 14-30d 1.73 [1.55, 1.89] (headline 1.77); 60-90d 0.703 [0.624, 0.789] (headline 0.69); 180-270d 0.361 [0.312, 0.435] (headline 0.347); 730d+ 0.0521 [0.0386, 0.0708] (headline 0.0503). Fitted on 249,513 hits (80.6% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 86.7%.
- quant_collapsed, joint fit: 0-1d 24.8 [10.6, 49.3] (headline 97.2); 14-30d 2.26 [1.97, 2.58] (headline 2.3); 60-90d 0.57 [0.468, 0.693] (headline 0.559); 180-270d 0.249 [0.162, 0.325] (headline 0.238); 730d+ 0.0193 [0.0115, 0.0322] (headline 0.0187). Fitted on 213,410 hits (62.7% of the dated parents' edges), k_trunc 3,077; the headline has k_trunc 3,077 and 66.3%.
- quant_collapsed, beta = 1 fit: 0-1d 14.8 [6.19, 30.2] (headline 60.8); 14-30d 1.88 [1.6, 2.12] (headline 1.93); 60-90d 0.668 [0.572, 0.78] (headline 0.653); 180-270d 0.4 [0.279, 0.54] (headline 0.38); 730d+ 0.0417 [0.0271, 0.0639] (headline 0.0397). Fitted on 213,410 hits (62.7% of the dated parents' edges), k_trunc 3,077; the headline has k_trunc 3,077 and 66.3%.

The degree cut k_trunc of the check run is the headline's on every version and fit. The fitted share of the edges is smaller than the headline's: the removed hits leave the numerator and the pool of edges stays.

### Matched bases

The four matched base models have a row for this check on the five-bin grid of aging_groups.csv (0-30d, 30-90d, 90-180d, 180-365d, 365d+; reference 30-90d), in the first 25 calendar months of each base unit, flagged wide. They are described and never tested: a base row rests on one base model, its instruct pair and their descendants.

- full, Llama-3.1-8B: joint fit: 0-30d 6.15 [2.6, 10.4] (headline 9.02); 365d+ 0.0773 [0.0324, 0.168] (headline 0.0801); beta = 1 fit: 0-30d 5.83 [2.1, 10.7] (headline 8.8); 365d+ 0.0836 [0.0374, 0.215] (headline 0.083).
- full, Mistral-7B: joint fit: 0-30d 3.93 [2.16, 7.37] (headline 7.07); 365d+ 0.531 [0.316, 2.15] (headline 0.479); beta = 1 fit: 0-30d 3.8 [1.8, 7.62] (headline 6.69); 365d+ 0.561 [0.327, 3.32] (headline 0.524).
- full, Qwen2.5-7B: joint fit: 0-30d 7.43 [3.16, 11.7] (headline 9.14); 365d+ 0.241 [0.126, 0.655] (headline 0.213); beta = 1 fit: 0-30d 7.16 [2.54, 12.7] (headline 8.92); 365d+ 0.257 [0.117, 0.97] (headline 0.222).
- full, Gemma-2-9B: joint fit: 0-30d 6.67 [2.2, 12.3] (headline 10.1); 365d+ 0.0444 [0.00133, 0.249] (headline 0.0732); beta = 1 fit: 0-30d 6.74 [1.55, 13.5] (headline 8.7); 365d+ 0.0445 [0.00135, 0.368] (headline 0.0708).
- no_swarm, Llama-3.1-8B: joint fit: 0-30d 6.15 [2.54, 10.2] (headline 9.02); 365d+ 0.0773 [0.04, 0.186] (headline 0.0801); beta = 1 fit: 0-30d 5.83 [2.02, 10.4] (headline 8.8); 365d+ 0.0836 [0.045, 0.253] (headline 0.083).
- no_swarm, Mistral-7B: joint fit: 0-30d 3.93 [2.06, 6.64] (headline 7.07); 365d+ 0.531 [0.33, 2.65] (headline 0.479); beta = 1 fit: 0-30d 3.8 [1.76, 6.64] (headline 6.69); 365d+ 0.561 [0.35, 3.39] (headline 0.524).
- no_swarm, Qwen2.5-7B: joint fit: 0-30d 7.43 [2.93, 12.4] (headline 9.14); 365d+ 0.241 [0.135, 0.715] (headline 0.213); beta = 1 fit: 0-30d 7.16 [2.42, 13.3] (headline 8.92); 365d+ 0.257 [0.127, 0.982] (headline 0.222).
- no_swarm, Gemma-2-9B: joint fit: 0-30d 6.67 [2.07, 11.8] (headline 10.1); 365d+ 0.0444 [0.00468, 0.569] (headline 0.0732); beta = 1 fit: 0-30d 6.74 [1.6, 13.2] (headline 8.7); 365d+ 0.0445 [0.00431, 0.799] (headline 0.0708).
- quant_collapsed, Llama-3.1-8B: joint fit: 0-30d 2.13 [1.32, 3.69] (headline 7.67); 365d+ 0.102 [0.0384, 0.337] (headline 0.112); beta = 1 fit: 0-30d 2.01 [1.19, 3.51] (headline 7.6); 365d+ 0.11 [0.0389, 0.349] (headline 0.113).
- quant_collapsed, Mistral-7B: joint fit: 0-30d 2.93 [1.8, 4.6] (headline 7.51); 365d+ 1.81 [0.321, 9.04] (headline 0.706); beta = 1 fit: 0-30d 2.53 [1.58, 3.86] (headline 6.5); 365d+ 2.55 [0.453, 15.2] (headline 0.862).
- quant_collapsed, Qwen2.5-7B: joint fit: 0-30d 3.77 [1.94, 7.06] (headline 6.48); 365d+ 0.405 [0.154, 1.29] (headline 0.22); beta = 1 fit: 0-30d 3.66 [1.92, 6.67] (headline 6.44); 365d+ 0.417 [0.157, 1.29] (headline 0.222).
- quant_collapsed, Gemma-2-9B: joint fit: 0-30d 2.08 [1.11, 3.94] (headline n/a); 365d+ 0.049 [0.000297, 13.3] (headline n/a); beta = 1 fit: 0-30d 1.38 [0.746, 2.71] (headline 7.22); 365d+ 0.0599 [0.000259, 24.3] (headline 0.174).

The check removed 2.8% to 39.7% of the counted hits of a base row. The degree cut k_trunc is that of the headline base row (aging_groups.csv) on every row; the fitted share of the edges is smaller, as for the pooled rows (the columns k_trunc, hit_share, headline_k_trunc and headline_hit_share hold both).

Models left out as delayed parents (their hits and exposure are not in these rows, as in aging_groups.csv): google/gemma-2-9b (Gemma-2-9B).

No base interval is degenerate: none has zero width in a bin other than the reference bin, and fewer than 10% of the replicates failed in every row. The base intervals are still wide and are read as ranges, not as evidence.


## Check run: without the parent's first 7 days

This is a check run beside the headline, not a result: the headline curve counts every child, launch activity included (D-03). No claim rule is applied to it. The age bins younger than 7 days (0-1d, 1-3d and 3-7d) leave hits and exposure; the other bins are refitted, with the reference bin 30-60d unchanged.

Share of the counted hits of the dated parents that the check removed: full 11.3%; no_swarm 15.1%; quant_collapsed 4.0%.

- full, joint fit: 0-1d n/a (headline 212); 14-30d 2.14 [1.92, 2.38] (headline 2.1); 60-90d 0.564 [0.479, 0.641] (headline 0.568); 180-270d 0.22 [0.175, 0.285] (headline 0.211); 730d+ 0.0194 [0.0142, 0.0268] (headline 0.0181). Fitted on 231,627 hits (56.2% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 67.4%.
- full, beta = 1 fit: 0-1d n/a (headline 123); 14-30d 1.83 [1.64, 2.04] (headline 1.79); 60-90d 0.669 [0.6, 0.739] (headline 0.678); 180-270d 0.399 [0.325, 0.533] (headline 0.397); 730d+ 0.0515 [0.034, 0.0687] (headline 0.0499). Fitted on 231,627 hits (56.2% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 67.4%.
- no_swarm, joint fit: 0-1d n/a (headline 197); 14-30d 2.08 [1.89, 2.35] (headline 2.06); 60-90d 0.591 [0.52, 0.66] (headline 0.594); 180-270d 0.193 [0.157, 0.229] (headline 0.19); 730d+ 0.0191 [0.0137, 0.0258] (headline 0.0189). Fitted on 221,885 hits (71.6% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 86.7%.
- no_swarm, beta = 1 fit: 0-1d n/a (headline 118); 14-30d 1.79 [1.61, 1.96] (headline 1.77); 60-90d 0.683 [0.608, 0.768] (headline 0.69); 180-270d 0.343 [0.296, 0.42] (headline 0.347); 730d+ 0.0494 [0.037, 0.0686] (headline 0.0503). Fitted on 221,885 hits (71.6% of the dated parents' edges), k_trunc 2,051; the headline has k_trunc 2,051 and 86.7%.
- quant_collapsed, joint fit: 0-1d n/a (headline 97.2); 14-30d 2.34 [2.06, 2.66] (headline 2.3); 60-90d 0.555 [0.46, 0.669] (headline 0.559); 180-270d 0.242 [0.16, 0.321] (headline 0.238); 730d+ 0.0192 [0.0113, 0.0318] (headline 0.0187). Fitted on 212,077 hits (62.3% of the dated parents' edges), k_trunc 3,077; the headline has k_trunc 3,077 and 66.3%.
- quant_collapsed, beta = 1 fit: 0-1d n/a (headline 60.8); 14-30d 1.97 [1.7, 2.21] (headline 1.93); 60-90d 0.644 [0.551, 0.755] (headline 0.653); 180-270d 0.376 [0.264, 0.506] (headline 0.38); 730d+ 0.0392 [0.0247, 0.06] (headline 0.0397). Fitted on 212,077 hits (62.3% of the dated parents' edges), k_trunc 3,077; the headline has k_trunc 3,077 and 66.3%.

The degree cut k_trunc of the check run is the headline's on every version and fit.


## Where a matched base has no row

sigma1: a simulated network carries no matched-base subtrees, so there is no base row; no_first_week: the first bin of the five-bin grid of the matched bases ends at 30 days, so the first 7 days lie inside it and the check cannot be cut on that grid.

## Run

`python rq2_growth/aging_checks.py`, then `python rq2_growth/aging.py --note`.
