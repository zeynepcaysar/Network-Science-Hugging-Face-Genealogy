What the monthly shares of the real network do from the first 12 to the last 12 months, and which rungs give the same share in the last 12.
On full, the four families pooled: the share of a month's links that goes to its top model falls (0.172 to 0.0713; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.614 to 0.275; the last value lies inside the band of no rung).
On full, Llama: the share of a month's links that goes to its top model falls (0.259 to 0.184; the last value lies inside the band of M1, M2 and M3), and the share of a month's links that goes to its top 10 stays level (0.713 to 0.664; the last value lies inside the band of M2 and M3).
On full, Mistral: the share of a month's links that goes to its top model stays level (0.159 to 0.132; the last value lies inside the band of M2 and M3), and the share of a month's links that goes to its top 10 falls (0.568 to 0.399; the last value lies inside the band of M3).
On full, Qwen: the share of a month's links that goes to its top model falls (0.261 to 0.102; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.81 to 0.377; the last value lies inside the band of no rung).
On full, Gemma: the share of a month's links that goes to its top model falls (0.511 to 0.122; the last value lies inside the band of M3), and the share of a month's links that goes to its top 10 falls (0.886 to 0.51; the last value lies inside the band of M3).
On no_swarm, the four families pooled: the share of a month's links that goes to its top model falls (0.141 to 0.0714; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.466 to 0.275; the last value lies inside the band of no rung).
On no_swarm, Llama: the share of a month's links that goes to its top model falls (0.259 to 0.184; the last value lies inside the band of M1, M2 and M3), and the share of a month's links that goes to its top 10 stays level (0.713 to 0.664; the last value lies inside the band of M2 and M3).
On no_swarm, Mistral: the share of a month's links that goes to its top model stays level (0.159 to 0.132; the last value lies inside the band of M2 and M3), and the share of a month's links that goes to its top 10 falls (0.568 to 0.399; the last value lies inside the band of M3).
On no_swarm, Qwen: the share of a month's links that goes to its top model falls (0.198 to 0.103; the last value lies inside the band of M3), and the share of a month's links that goes to its top 10 falls (0.689 to 0.377; the last value lies inside the band of M3).
On no_swarm, Gemma: the share of a month's links that goes to its top model falls (0.254 to 0.121; the last value lies inside the band of M2 and M3), and the share of a month's links that goes to its top 10 falls (0.768 to 0.509; the last value lies inside the band of M2 and M3).
On quant_collapsed, the four families pooled: the share of a month's links that goes to its top model falls (0.197 to 0.0859; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.696 to 0.346; the last value lies inside the band of no rung).
On quant_collapsed, Llama: the share of a month's links that goes to its top model falls (0.341 to 0.22; the last value lies inside the band of M2 and M3), and the share of a month's links that goes to its top 10 stays level (0.825 to 0.796; the last value lies inside the band of M2 and M3).
On quant_collapsed, Mistral: the share of a month's links that goes to its top model stays level (0.234 to 0.228; the last value lies inside the band of M2 and M3), and the share of a month's links that goes to its top 10 falls (0.729 to 0.57; the last value lies inside the band of M1, M2 and M3).
On quant_collapsed, Qwen: the share of a month's links that goes to its top model falls (0.298 to 0.124; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.867 to 0.465; the last value lies inside the band of no rung).
On quant_collapsed, Gemma: the share of a month's links that goes to its top model falls (0.544 to 0.143; the last value lies inside the band of no rung), and the share of a month's links that goes to its top 10 falls (0.924 to 0.647; the last value lies inside the band of no rung).
The rows of M1 and M2 were corrected on 2026-12-27, after the first version of this note had been read: the real value lies in another place against the band in 21 of 210 readings of M1 and M2 (section "Corrected after the first score").

# How much of the new links one model takes (MODEL-06)

Whether links pile up on one model as the network grows, per family and pooled, month by month from January 2024 to October 2026, next to what each rung of the ladder gives (100 networks per rung, group and version, the networks of `rq2_growth/ladder_run.py`; nothing was grown for this note). Generated by `rq2_growth/condensation.py` from the frozen v1 data; nothing in it depends on when it was made.

![Share of each month's links that goes to its top model and top 10 models, real network and rungs](condensation.png)

## What is counted

- The share of the month (the headline) is, of the links whose child is dated in a month, the part that goes to the one model, or to the ten models, with most new children in that month; the ranking starts afresh every month.
- The share so far is, of all links dated before the end of a month, the part that the one model, or the ten models, with most children by then hold; links from before January 2024 count in it.
- k_max over N is the number of children of the largest model divided by the number of models of the network, at the end of the window. 13,710 links (summed over the versions and groups) are dated after October 2026 or have no date; k_max over N counts them and the monthly series do not.
- Both are read on the group's own network: for a family the models of that family and the links between them (a model that belongs to two families counts in both), for the pooled row the four-family network, and for a rung the networks grown on the arrivals of the same group.
- Models with equal counts are ordered by node index, which decides who is named in the top and never changes a share.
- The question asks for the "top-1 and top-10 share of new edges over time", which can mean either share: this note reads it as the share of the month and puts the share so far beside it, so the other choice needs no new run.

## How to read it

To put 34 months into one number, the first 12 (January to December 2024) and the last 12 (November 2025 to October 2026) are averaged, each month with the same weight and months without links left out. A share rises or falls when the two means differ by at least 5 percentage points and stays level otherwise; this limit was fixed in code before the series were read, and it is a way of wording, not a test.

No network is called condensed here. Condensation means that one model keeps a fixed part of all links while the network grows; one month, one family, one simulated network or one value of k_max over N cannot show that, and these series describe one history of 34 months.

This comparison is a description: it adds no vote to the comparison of M3 with the joint fit (D-07), ranks no rung, and no parameter or rung was chosen or changed because of it.

A rung is shown by the median of its networks and, in brackets, their central 95% (2.5 to 97.5 percentile). The word after it says where the real value lies: above, inside or below that band. The bands leave out parameter uncertainty (D-10): every rung is grown from the point values of its parameters, and the 95% band is the spread of 100 networks of one parameter set. A real value outside a band says it is outside what these point values give; it does not say what the parameters could give.

## The real network

| version | group | share | first 12 months | last 12 months | change | reading |
|---|---|---|---:|---:|---:|---|
| full | pooled | of the month, top 1 | 0.172 | 0.0713 | -0.101 | falls |
| full | pooled | of the month, top 10 | 0.614 | 0.275 | -0.339 | falls |
| full | pooled | so far, top 1 | 0.175 | 0.0966 | -0.0786 | falls |
| full | pooled | so far, top 10 | 0.678 | 0.379 | -0.299 | falls |
| full | Llama | of the month, top 1 | 0.259 | 0.184 | -0.0743 | falls |
| full | Llama | of the month, top 10 | 0.713 | 0.664 | -0.049 | stays level |
| full | Llama | so far, top 1 | 0.26 | 0.0844 | -0.176 | falls |
| full | Llama | so far, top 10 | 0.776 | 0.448 | -0.328 | falls |
| full | Mistral | of the month, top 1 | 0.159 | 0.132 | -0.027 | stays level |
| full | Mistral | of the month, top 10 | 0.568 | 0.399 | -0.168 | falls |
| full | Mistral | so far, top 1 | 0.227 | 0.121 | -0.106 | falls |
| full | Mistral | so far, top 10 | 0.617 | 0.414 | -0.203 | falls |
| full | Qwen | of the month, top 1 | 0.261 | 0.102 | -0.159 | falls |
| full | Qwen | of the month, top 10 | 0.81 | 0.377 | -0.432 | falls |
| full | Qwen | so far, top 1 | 0.276 | 0.184 | -0.0925 | falls |
| full | Qwen | so far, top 10 | 0.817 | 0.523 | -0.294 | falls |
| full | Gemma | of the month, top 1 | 0.511 | 0.122 | -0.389 | falls |
| full | Gemma | of the month, top 10 | 0.886 | 0.51 | -0.376 | falls |
| full | Gemma | so far, top 1 | 0.541 | 0.385 | -0.156 | falls |
| full | Gemma | so far, top 10 | 0.96 | 0.683 | -0.277 | falls |
| no_swarm | pooled | of the month, top 1 | 0.141 | 0.0714 | -0.0692 | falls |
| no_swarm | pooled | of the month, top 10 | 0.466 | 0.275 | -0.191 | falls |
| no_swarm | pooled | so far, top 1 | 0.127 | 0.0273 | -0.1 | falls |
| no_swarm | pooled | so far, top 10 | 0.519 | 0.168 | -0.351 | falls |
| no_swarm | Llama | of the month, top 1 | 0.259 | 0.184 | -0.0743 | falls |
| no_swarm | Llama | of the month, top 10 | 0.713 | 0.664 | -0.049 | stays level |
| no_swarm | Llama | so far, top 1 | 0.26 | 0.0844 | -0.176 | falls |
| no_swarm | Llama | so far, top 10 | 0.776 | 0.448 | -0.328 | falls |
| no_swarm | Mistral | of the month, top 1 | 0.159 | 0.132 | -0.027 | stays level |
| no_swarm | Mistral | of the month, top 10 | 0.568 | 0.399 | -0.168 | falls |
| no_swarm | Mistral | so far, top 1 | 0.227 | 0.121 | -0.106 | falls |
| no_swarm | Mistral | so far, top 10 | 0.617 | 0.414 | -0.203 | falls |
| no_swarm | Qwen | of the month, top 1 | 0.198 | 0.103 | -0.0956 | falls |
| no_swarm | Qwen | of the month, top 10 | 0.689 | 0.377 | -0.312 | falls |
| no_swarm | Qwen | so far, top 1 | 0.168 | 0.0538 | -0.114 | falls |
| no_swarm | Qwen | so far, top 10 | 0.599 | 0.26 | -0.339 | falls |
| no_swarm | Gemma | of the month, top 1 | 0.254 | 0.121 | -0.133 | falls |
| no_swarm | Gemma | of the month, top 10 | 0.768 | 0.509 | -0.258 | falls |
| no_swarm | Gemma | so far, top 1 | 0.216 | 0.0527 | -0.163 | falls |
| no_swarm | Gemma | so far, top 10 | 0.798 | 0.363 | -0.436 | falls |
| quant_collapsed | pooled | of the month, top 1 | 0.197 | 0.0859 | -0.111 | falls |
| quant_collapsed | pooled | of the month, top 10 | 0.696 | 0.346 | -0.35 | falls |
| quant_collapsed | pooled | so far, top 1 | 0.191 | 0.117 | -0.0737 | falls |
| quant_collapsed | pooled | so far, top 10 | 0.759 | 0.462 | -0.297 | falls |
| quant_collapsed | Llama | of the month, top 1 | 0.341 | 0.22 | -0.121 | falls |
| quant_collapsed | Llama | of the month, top 10 | 0.825 | 0.796 | -0.0283 | stays level |
| quant_collapsed | Llama | so far, top 1 | 0.317 | 0.122 | -0.195 | falls |
| quant_collapsed | Llama | so far, top 10 | 0.854 | 0.604 | -0.249 | falls |
| quant_collapsed | Mistral | of the month, top 1 | 0.234 | 0.228 | -0.00515 | stays level |
| quant_collapsed | Mistral | of the month, top 10 | 0.729 | 0.57 | -0.159 | falls |
| quant_collapsed | Mistral | so far, top 1 | 0.25 | 0.164 | -0.086 | falls |
| quant_collapsed | Mistral | so far, top 10 | 0.743 | 0.606 | -0.137 | falls |
| quant_collapsed | Qwen | of the month, top 1 | 0.298 | 0.124 | -0.174 | falls |
| quant_collapsed | Qwen | of the month, top 10 | 0.867 | 0.465 | -0.402 | falls |
| quant_collapsed | Qwen | so far, top 1 | 0.294 | 0.215 | -0.0791 | falls |
| quant_collapsed | Qwen | so far, top 10 | 0.862 | 0.612 | -0.249 | falls |
| quant_collapsed | Gemma | of the month, top 1 | 0.544 | 0.143 | -0.401 | falls |
| quant_collapsed | Gemma | of the month, top 10 | 0.924 | 0.647 | -0.277 | falls |
| quant_collapsed | Gemma | so far, top 1 | 0.562 | 0.44 | -0.122 | falls |
| quant_collapsed | Gemma | so far, top 10 | 0.976 | 0.794 | -0.182 | falls |

## The rungs

- M0: M0 uniform
- M1: M1 Price
- M1′: M1' superlinear
- M2: M2 fitness
- M3: M3 fitness + aging
- joint: joint fit (popularity + aging)
- gamma: fitness without popularity

### Mean of the last 12 months

| version | group | share | real | M0 | M1 | M1′ | M2 | M3 | joint | gamma |
|---|---|---|---:|---|---|---|---|---|---|---|
| full | pooled | of the month, top 1 | 0.0713 | 0.00023 (0.00021 to 0.000247) above | 0.405 (0.245 to 0.538) below | 0.443 (0.255 to 0.622) below | 0.446 (0.138 to 0.803) below | 0.326 (0.0924 to 0.792) below | 0.839 (0.378 to 0.939) below | 0.000749 (0.000689 to 0.000841) above |
| full | pooled | of the month, top 10 | 0.275 | 0.00187 (0.00179 to 0.00194) above | 0.648 (0.606 to 0.676) below | 0.72 (0.69 to 0.747) below | 0.758 (0.538 to 0.87) below | 0.734 (0.452 to 0.904) below | 0.951 (0.905 to 0.96) below | 0.00593 (0.00571 to 0.00627) above |
| full | pooled | so far, top 1 | 0.0966 | 5.35e-05 (4.73e-05 to 6.24e-05) above | 0.431 (0.261 to 0.573) below | 0.457 (0.262 to 0.641) below | 0.455 (0.177 to 0.805) below | 0.264 (0.0762 to 0.65) inside | 0.648 (0.268 to 0.844) below | 0.00137 (0.000968 to 0.00236) above |
| full | pooled | so far, top 10 | 0.379 | 0.00047 (0.000433 to 0.0005) above | 0.683 (0.642 to 0.711) below | 0.742 (0.71 to 0.771) below | 0.779 (0.574 to 0.87) below | 0.645 (0.416 to 0.836) below | 0.86 (0.738 to 0.916) below | 0.00993 (0.00831 to 0.0118) above |
| full | Llama | of the month, top 1 | 0.184 | 0.00135 (0.00124 to 0.0015) above | 0.255 (0.145 to 0.393) inside | 0.508 (0.249 to 0.746) below | 0.398 (0.132 to 0.804) inside | 0.294 (0.111 to 0.713) inside | 0.874 (0.446 to 0.935) below | 0.00272 (0.00249 to 0.00296) above |
| full | Llama | of the month, top 10 | 0.664 | 0.0124 (0.012 to 0.0126) above | 0.567 (0.512 to 0.609) above | 0.815 (0.789 to 0.834) below | 0.729 (0.532 to 0.875) inside | 0.658 (0.473 to 0.882) inside | 0.955 (0.895 to 0.964) below | 0.0209 (0.0201 to 0.0218) above |
| full | Llama | so far, top 1 | 0.0844 | 0.000248 (0.000216 to 0.000294) above | 0.277 (0.156 to 0.428) below | 0.486 (0.239 to 0.714) below | 0.403 (0.152 to 0.76) below | 0.24 (0.0832 to 0.568) inside | 0.69 (0.309 to 0.794) below | 0.00301 (0.00207 to 0.00534) above |
| full | Llama | so far, top 10 | 0.448 | 0.0021 (0.00193 to 0.00225) above | 0.612 (0.551 to 0.653) below | 0.8 (0.773 to 0.821) below | 0.736 (0.572 to 0.849) below | 0.56 (0.415 to 0.793) inside | 0.849 (0.708 to 0.879) below | 0.0201 (0.0167 to 0.025) above |
| full | Mistral | of the month, top 1 | 0.132 | 0.00299 (0.00275 to 0.00318) above | 0.298 (0.169 to 0.369) below | 0.421 (0.261 to 0.5) below | 0.277 (0.106 to 0.557) inside | 0.153 (0.0534 to 0.427) inside | 0.742 (0.455 to 0.771) below | 0.00531 (0.0047 to 0.00589) above |
| full | Mistral | of the month, top 10 | 0.399 | 0.0245 (0.0232 to 0.0259) above | 0.49 (0.449 to 0.533) below | 0.603 (0.573 to 0.633) below | 0.571 (0.429 to 0.693) below | 0.407 (0.252 to 0.606) inside | 0.785 (0.743 to 0.807) below | 0.0394 (0.0375 to 0.0417) above |
| full | Mistral | so far, top 1 | 0.121 | 0.000463 (0.000402 to 0.000562) above | 0.355 (0.194 to 0.444) below | 0.466 (0.283 to 0.555) below | 0.329 (0.132 to 0.594) below | 0.126 (0.0521 to 0.372) inside | 0.584 (0.329 to 0.642) below | 0.00512 (0.00341 to 0.00852) above |
| full | Mistral | so far, top 10 | 0.414 | 0.00393 (0.00367 to 0.00428) above | 0.554 (0.515 to 0.602) below | 0.651 (0.614 to 0.683) below | 0.626 (0.476 to 0.738) below | 0.372 (0.229 to 0.553) inside | 0.64 (0.551 to 0.676) below | 0.0336 (0.0276 to 0.0399) above |
| full | Qwen | of the month, top 1 | 0.102 | 0.000355 (0.000331 to 0.000392) above | 0.582 (0.317 to 0.725) below | 0.766 (0.399 to 0.837) below | 0.536 (0.26 to 0.868) below | 0.359 (0.138 to 0.859) below | 0.903 (0.502 to 0.96) below | 0.00159 (0.0014 to 0.00184) above |
| full | Qwen | of the month, top 10 | 0.377 | 0.00295 (0.00284 to 0.00306) above | 0.793 (0.767 to 0.816) below | 0.877 (0.863 to 0.887) below | 0.841 (0.71 to 0.918) below | 0.783 (0.525 to 0.933) below | 0.974 (0.968 to 0.976) below | 0.0121 (0.0114 to 0.013) above |
| full | Qwen | so far, top 1 | 0.184 | 9.59e-05 (8.48e-05 to 0.000111) above | 0.606 (0.329 to 0.756) below | 0.768 (0.399 to 0.846) below | 0.561 (0.263 to 0.872) below | 0.289 (0.119 to 0.785) inside | 0.813 (0.457 to 0.926) below | 0.00308 (0.00218 to 0.00491) above |
| full | Qwen | so far, top 10 | 0.523 | 0.000825 (0.000776 to 0.00089) above | 0.82 (0.794 to 0.845) below | 0.886 (0.87 to 0.897) below | 0.856 (0.748 to 0.926) below | 0.715 (0.481 to 0.903) inside | 0.957 (0.929 to 0.968) below | 0.0209 (0.0179 to 0.0256) above |
| full | Gemma | of the month, top 1 | 0.122 | 0.00127 (0.00117 to 0.00138) above | 0.707 (0.435 to 0.777) below | 0.926 (0.642 to 0.937) below | 0.624 (0.277 to 0.892) below | 0.268 (0.119 to 0.729) inside | 0.614 (0.396 to 0.861) below | 0.0039 (0.00356 to 0.00463) above |
| full | Gemma | of the month, top 10 | 0.51 | 0.0114 (0.0111 to 0.0116) above | 0.851 (0.828 to 0.873) below | 0.956 (0.948 to 0.964) below | 0.873 (0.747 to 0.934) below | 0.637 (0.463 to 0.869) inside | 0.959 (0.938 to 0.969) below | 0.0294 (0.0278 to 0.0314) above |
| full | Gemma | so far, top 1 | 0.385 | 0.000257 (0.000225 to 0.00031) above | 0.74 (0.453 to 0.816) below | 0.932 (0.632 to 0.949) below | 0.665 (0.308 to 0.908) inside | 0.291 (0.123 to 0.719) inside | 0.479 (0.32 to 0.77) inside | 0.00636 (0.0043 to 0.0107) above |
| full | Gemma | so far, top 10 | 0.683 | 0.00216 (0.00202 to 0.00231) above | 0.881 (0.859 to 0.9) below | 0.961 (0.955 to 0.969) below | 0.898 (0.785 to 0.947) below | 0.667 (0.485 to 0.889) inside | 0.902 (0.825 to 0.95) below | 0.0398 (0.0325 to 0.0513) above |
| no_swarm | pooled | of the month, top 1 | 0.0714 | 0.000248 (0.000227 to 0.000259) above | 0.193 (0.125 to 0.339) below | 0.25 (0.117 to 0.408) below | 0.315 (0.132 to 0.766) below | 0.199 (0.0727 to 0.665) below | 0.554 (0.195 to 0.821) below | 0.000669 (0.000613 to 0.000741) above |
| no_swarm | pooled | of the month, top 10 | 0.275 | 0.0021 (0.00204 to 0.00216) above | 0.459 (0.422 to 0.493) below | 0.508 (0.475 to 0.545) below | 0.631 (0.467 to 0.804) below | 0.462 (0.277 to 0.771) below | 0.773 (0.556 to 0.885) below | 0.00535 (0.00508 to 0.00558) above |
| no_swarm | pooled | so far, top 1 | 0.0273 | 7.8e-05 (6.78e-05 to 9.68e-05) above | 0.212 (0.137 to 0.374) below | 0.266 (0.124 to 0.436) below | 0.319 (0.144 to 0.755) below | 0.162 (0.0617 to 0.516) below | 0.313 (0.117 to 0.671) below | 0.0012 (0.000847 to 0.00215) above |
| no_swarm | pooled | so far, top 10 | 0.168 | 0.000669 (0.000629 to 0.000725) above | 0.501 (0.461 to 0.54) below | 0.542 (0.505 to 0.581) below | 0.642 (0.501 to 0.802) below | 0.439 (0.269 to 0.73) below | 0.622 (0.415 to 0.759) below | 0.00854 (0.00733 to 0.0103) above |
| no_swarm | Llama | of the month, top 1 | 0.184 | 0.00135 (0.00127 to 0.00151) above | 0.274 (0.157 to 0.396) inside | 0.51 (0.257 to 0.749) below | 0.406 (0.135 to 0.741) inside | 0.176 (0.0639 to 0.645) inside | 0.829 (0.433 to 0.937) below | 0.00274 (0.00247 to 0.00296) above |
| no_swarm | Llama | of the month, top 10 | 0.664 | 0.0124 (0.0121 to 0.0127) above | 0.561 (0.511 to 0.598) above | 0.815 (0.782 to 0.83) below | 0.732 (0.569 to 0.847) inside | 0.495 (0.297 to 0.767) inside | 0.951 (0.914 to 0.961) below | 0.0209 (0.02 to 0.0217) above |
| no_swarm | Llama | so far, top 1 | 0.0844 | 0.000248 (0.000207 to 0.000292) above | 0.294 (0.162 to 0.435) below | 0.485 (0.244 to 0.721) below | 0.404 (0.152 to 0.73) below | 0.135 (0.0465 to 0.505) inside | 0.611 (0.325 to 0.798) below | 0.00283 (0.00219 to 0.00539) above |
| no_swarm | Llama | so far, top 10 | 0.448 | 0.00209 (0.00192 to 0.00228) above | 0.603 (0.549 to 0.64) below | 0.797 (0.764 to 0.82) below | 0.734 (0.576 to 0.836) below | 0.425 (0.269 to 0.654) inside | 0.834 (0.734 to 0.871) below | 0.0204 (0.0169 to 0.0247) above |
| no_swarm | Mistral | of the month, top 1 | 0.132 | 0.00296 (0.00279 to 0.00325) above | 0.284 (0.166 to 0.373) below | 0.422 (0.216 to 0.497) below | 0.274 (0.114 to 0.588) inside | 0.126 (0.0417 to 0.361) inside | 0.74 (0.569 to 0.767) below | 0.00535 (0.00479 to 0.00587) above |
| no_swarm | Mistral | of the month, top 10 | 0.399 | 0.0244 (0.0232 to 0.0258) above | 0.493 (0.449 to 0.533) below | 0.602 (0.571 to 0.636) below | 0.565 (0.432 to 0.727) below | 0.338 (0.21 to 0.597) inside | 0.787 (0.75 to 0.804) below | 0.0394 (0.0378 to 0.0415) above |
| no_swarm | Mistral | so far, top 1 | 0.121 | 0.000463 (0.000402 to 0.000599) above | 0.344 (0.195 to 0.455) below | 0.464 (0.24 to 0.561) below | 0.32 (0.148 to 0.641) below | 0.109 (0.0312 to 0.313) inside | 0.587 (0.396 to 0.64) below | 0.0048 (0.00339 to 0.00959) above |
| no_swarm | Mistral | so far, top 10 | 0.414 | 0.00393 (0.00365 to 0.00433) above | 0.559 (0.512 to 0.604) below | 0.649 (0.613 to 0.683) below | 0.618 (0.494 to 0.769) below | 0.311 (0.203 to 0.561) inside | 0.638 (0.577 to 0.676) below | 0.0329 (0.0274 to 0.0408) above |
| no_swarm | Qwen | of the month, top 1 | 0.103 | 0.000399 (0.000364 to 0.000434) above | 0.256 (0.15 to 0.402) below | 0.374 (0.159 to 0.544) below | 0.341 (0.119 to 0.787) below | 0.254 (0.081 to 0.666) inside | 0.868 (0.403 to 0.925) below | 0.00117 (0.00106 to 0.00136) above |
| no_swarm | Qwen | of the month, top 10 | 0.377 | 0.00336 (0.00326 to 0.00348) above | 0.517 (0.466 to 0.549) below | 0.634 (0.587 to 0.67) below | 0.693 (0.474 to 0.873) below | 0.601 (0.359 to 0.828) inside | 0.932 (0.866 to 0.94) below | 0.00924 (0.00879 to 0.00991) above |
| no_swarm | Qwen | so far, top 1 | 0.0538 | 0.000155 (0.000139 to 0.000193) above | 0.279 (0.164 to 0.44) below | 0.379 (0.161 to 0.552) below | 0.368 (0.151 to 0.775) below | 0.229 (0.0641 to 0.603) below | 0.749 (0.319 to 0.868) below | 0.00214 (0.0016 to 0.00326) above |
| no_swarm | Qwen | so far, top 10 | 0.26 | 0.00135 (0.00127 to 0.00145) above | 0.56 (0.505 to 0.593) below | 0.651 (0.601 to 0.689) below | 0.7 (0.514 to 0.859) below | 0.591 (0.352 to 0.803) below | 0.895 (0.782 to 0.917) below | 0.015 (0.0127 to 0.0181) above |
| no_swarm | Gemma | of the month, top 1 | 0.121 | 0.00153 (0.00139 to 0.00167) above | 0.33 (0.193 to 0.444) below | 0.692 (0.352 to 0.799) below | 0.335 (0.112 to 0.624) inside | 0.1 (0.0463 to 0.28) inside | 0.617 (0.267 to 0.703) below | 0.00331 (0.00299 to 0.00368) above |
| no_swarm | Gemma | of the month, top 10 | 0.509 | 0.0124 (0.012 to 0.0127) above | 0.551 (0.52 to 0.586) below | 0.84 (0.822 to 0.857) below | 0.642 (0.464 to 0.771) inside | 0.327 (0.207 to 0.534) inside | 0.741 (0.591 to 0.806) below | 0.0248 (0.0239 to 0.0262) above |
| no_swarm | Gemma | so far, top 1 | 0.0527 | 0.000531 (0.000444 to 0.000625) above | 0.368 (0.212 to 0.489) below | 0.667 (0.34 to 0.778) below | 0.373 (0.147 to 0.646) below | 0.108 (0.042 to 0.34) inside | 0.487 (0.201 to 0.563) below | 0.00458 (0.00335 to 0.00705) above |
| no_swarm | Gemma | so far, top 10 | 0.363 | 0.00442 (0.0041 to 0.00483) above | 0.604 (0.572 to 0.643) below | 0.83 (0.81 to 0.856) below | 0.677 (0.524 to 0.788) below | 0.351 (0.218 to 0.537) inside | 0.635 (0.534 to 0.738) below | 0.0307 (0.0263 to 0.0384) above |
| quant_collapsed | pooled | of the month, top 1 | 0.0859 | 0.000296 (0.000269 to 0.000324) above | 0.583 (0.374 to 0.665) below | 0.607 (0.312 to 0.684) below | 0.551 (0.213 to 0.852) below | 0.46 (0.211 to 0.823) below | 0.735 (0.305 to 0.907) below | 0.00154 (0.00137 to 0.00182) above |
| quant_collapsed | pooled | of the month, top 10 | 0.346 | 0.00236 (0.00229 to 0.00244) above | 0.795 (0.741 to 0.828) below | 0.796 (0.745 to 0.83) below | 0.865 (0.71 to 0.938) below | 0.863 (0.668 to 0.953) below | 0.937 (0.861 to 0.95) below | 0.0119 (0.0112 to 0.0129) above |
| quant_collapsed | pooled | so far, top 1 | 0.117 | 6.47e-05 (5.75e-05 to 7.65e-05) above | 0.613 (0.39 to 0.699) below | 0.635 (0.324 to 0.717) below | 0.568 (0.236 to 0.851) below | 0.368 (0.165 to 0.75) below | 0.585 (0.238 to 0.814) below | 0.00328 (0.00217 to 0.00526) above |
| quant_collapsed | pooled | so far, top 10 | 0.462 | 0.00056 (0.000519 to 0.000593) above | 0.823 (0.771 to 0.854) below | 0.823 (0.774 to 0.855) below | 0.881 (0.743 to 0.937) below | 0.814 (0.574 to 0.924) below | 0.877 (0.745 to 0.923) below | 0.0222 (0.0179 to 0.0271) above |
| quant_collapsed | Llama | of the month, top 1 | 0.22 | 0.00161 (0.00151 to 0.00177) above | 0.429 (0.233 to 0.566) below | 0.647 (0.378 to 0.76) below | 0.505 (0.158 to 0.754) inside | 0.379 (0.134 to 0.79) inside | 0.827 (0.385 to 0.903) below | 0.00429 (0.00387 to 0.0049) above |
| quant_collapsed | Llama | of the month, top 10 | 0.796 | 0.0146 (0.0142 to 0.015) above | 0.705 (0.659 to 0.745) above | 0.85 (0.814 to 0.875) below | 0.807 (0.673 to 0.907) inside | 0.806 (0.59 to 0.935) inside | 0.964 (0.948 to 0.97) below | 0.0321 (0.0304 to 0.034) above |
| quant_collapsed | Llama | so far, top 1 | 0.122 | 0.000312 (0.00027 to 0.000386) above | 0.454 (0.246 to 0.599) below | 0.624 (0.367 to 0.733) below | 0.478 (0.193 to 0.739) below | 0.32 (0.128 to 0.691) below | 0.649 (0.295 to 0.756) below | 0.00576 (0.00432 to 0.01) above |
| quant_collapsed | Llama | so far, top 10 | 0.604 | 0.00268 (0.0025 to 0.00291) above | 0.735 (0.683 to 0.776) below | 0.837 (0.794 to 0.87) below | 0.81 (0.692 to 0.897) below | 0.729 (0.529 to 0.873) inside | 0.893 (0.86 to 0.913) below | 0.0388 (0.0324 to 0.045) above |
| quant_collapsed | Mistral | of the month, top 1 | 0.228 | 0.00478 (0.00417 to 0.00517) above | 0.356 (0.234 to 0.431) below | 0.66 (0.39 to 0.686) below | 0.373 (0.171 to 0.599) inside | 0.256 (0.126 to 0.544) inside | 0.747 (0.555 to 0.758) below | 0.00798 (0.007 to 0.00882) above |
| quant_collapsed | Mistral | of the month, top 10 | 0.57 | 0.0345 (0.0324 to 0.0374) above | 0.581 (0.537 to 0.626) inside | 0.789 (0.756 to 0.834) below | 0.683 (0.568 to 0.778) inside | 0.692 (0.493 to 0.802) inside | 0.826 (0.813 to 0.855) below | 0.0587 (0.0558 to 0.0621) above |
| quant_collapsed | Mistral | so far, top 1 | 0.164 | 0.000632 (0.000551 to 0.000811) above | 0.448 (0.277 to 0.541) below | 0.729 (0.417 to 0.756) below | 0.445 (0.188 to 0.684) below | 0.235 (0.0956 to 0.501) inside | 0.724 (0.503 to 0.742) below | 0.00696 (0.00432 to 0.0128) above |
| quant_collapsed | Mistral | so far, top 10 | 0.606 | 0.00535 (0.00497 to 0.00576) above | 0.664 (0.614 to 0.703) below | 0.832 (0.806 to 0.875) below | 0.748 (0.629 to 0.823) below | 0.663 (0.487 to 0.795) inside | 0.789 (0.77 to 0.807) below | 0.0443 (0.0357 to 0.0556) above |
| quant_collapsed | Qwen | of the month, top 1 | 0.124 | 0.000451 (0.000417 to 0.000492) above | 0.789 (0.467 to 0.847) below | 0.761 (0.502 to 0.842) below | 0.687 (0.239 to 0.926) below | 0.562 (0.224 to 0.932) below | 0.932 (0.493 to 0.961) below | 0.00451 (0.00377 to 0.00594) above |
| quant_collapsed | Qwen | of the month, top 10 | 0.465 | 0.00367 (0.00354 to 0.0038) above | 0.916 (0.9 to 0.93) below | 0.905 (0.89 to 0.918) below | 0.94 (0.853 to 0.968) below | 0.924 (0.762 to 0.977) below | 0.976 (0.968 to 0.982) below | 0.0331 (0.0298 to 0.0368) above |
| quant_collapsed | Qwen | so far, top 1 | 0.215 | 0.00011 (9.57e-05 to 0.000131) above | 0.812 (0.48 to 0.871) below | 0.789 (0.517 to 0.87) below | 0.74 (0.286 to 0.935) below | 0.499 (0.183 to 0.911) inside | 0.904 (0.464 to 0.955) below | 0.0101 (0.00628 to 0.0182) above |
| quant_collapsed | Qwen | so far, top 10 | 0.612 | 0.000941 (0.000895 to 0.00101) above | 0.933 (0.918 to 0.944) below | 0.925 (0.912 to 0.936) below | 0.952 (0.877 to 0.972) below | 0.918 (0.752 to 0.978) below | 0.972 (0.964 to 0.983) below | 0.0609 (0.05 to 0.0794) above |
| quant_collapsed | Gemma | of the month, top 1 | 0.143 | 0.00177 (0.00167 to 0.00192) above | 0.789 (0.559 to 0.844) below | 0.953 (0.794 to 0.955) below | 0.682 (0.292 to 0.902) below | 0.494 (0.193 to 0.857) below | 0.677 (0.461 to 0.918) below | 0.00463 (0.00429 to 0.00519) above |
| quant_collapsed | Gemma | of the month, top 10 | 0.647 | 0.0156 (0.0148 to 0.0164) above | 0.919 (0.903 to 0.932) below | 0.97 (0.964 to 0.979) below | 0.927 (0.846 to 0.96) below | 0.896 (0.747 to 0.957) below | 0.982 (0.977 to 0.987) below | 0.0347 (0.0335 to 0.0364) above |
| quant_collapsed | Gemma | so far, top 1 | 0.44 | 0.000284 (0.00025 to 0.000368) above | 0.831 (0.587 to 0.886) below | 0.972 (0.778 to 0.974) below | 0.738 (0.368 to 0.93) inside | 0.471 (0.178 to 0.871) inside | 0.594 (0.41 to 0.816) inside | 0.0061 (0.00442 to 0.0102) above |
| quant_collapsed | Gemma | so far, top 10 | 0.794 | 0.00244 (0.00228 to 0.00263) above | 0.942 (0.927 to 0.954) below | 0.98 (0.976 to 0.991) below | 0.95 (0.882 to 0.971) below | 0.903 (0.772 to 0.965) inside | 0.967 (0.937 to 0.978) below | 0.0414 (0.0346 to 0.0512) above |

### Change of the monthly share from the first to the last 12 months

| version | group | share | real | M0 | M1 | M1′ | M2 | M3 | joint | gamma |
|---|---|---|---:|---|---|---|---|---|---|---|
| full | pooled | of the month, top 1 | -0.101 | -0.000837 (-0.000953 to -0.000755) below | -0.0707 (-0.0959 to -0.0407) below | -0.0405 (-0.0616 to -0.0202) below | -0.0498 (-0.212 to 0.12) inside | 0.0822 (-0.262 to 0.41) inside | 0.427 (0.165 to 0.528) below | -0.00734 (-0.0108 to -0.00589) below |
| full | pooled | of the month, top 10 | -0.339 | -0.00691 (-0.00726 to -0.00658) below | -0.0996 (-0.107 to -0.0911) below | -0.0657 (-0.0724 to -0.0603) below | -0.0505 (-0.132 to -0.00199) below | 0.08 (-0.121 to 0.246) below | 0.263 (0.172 to 0.343) below | -0.0499 (-0.0584 to -0.0437) below |
| full | Llama | of the month, top 1 | -0.0743 | -0.00255 (-0.00324 to -0.00191) below | -0.0696 (-0.119 to -0.0372) inside | 0.0128 (-0.017 to 0.0309) below | -0.0615 (-0.198 to 0.188) inside | 0.0349 (-0.0923 to 0.412) inside | 0.334 (0.15 to 0.453) below | -0.0106 (-0.0161 to -0.00816) below |
| full | Llama | of the month, top 10 | -0.049 | -0.0191 (-0.0204 to -0.018) below | -0.13 (-0.152 to -0.107) above | -0.00768 (-0.0311 to 0.00913) below | -0.0707 (-0.139 to 0.0204) inside | 0.0404 (-0.0891 to 0.2) inside | 0.18 (0.12 to 0.301) below | -0.0684 (-0.0812 to -0.0591) above |
| full | Mistral | of the month, top 1 | -0.027 | -9.03e-05 (-0.000491 to 0.000189) below | -0.0916 (-0.126 to -0.0427) above | -0.0768 (-0.107 to -0.0383) above | -0.0877 (-0.144 to 0.025) inside | -0.0336 (-0.129 to 0.151) inside | 0.132 (0.0894 to 0.199) below | -0.0049 (-0.00717 to -0.00354) below |
| full | Mistral | of the month, top 10 | -0.168 | -0.000457 (-0.00209 to 0.000881) below | -0.117 (-0.132 to -0.0937) below | -0.0851 (-0.105 to -0.0648) below | -0.0903 (-0.123 to -0.0453) below | -0.0699 (-0.157 to 0.107) below | 0.105 (0.0684 to 0.154) below | -0.0314 (-0.0388 to -0.0259) below |
| full | Qwen | of the month, top 1 | -0.159 | -0.0241 (-0.0308 to -0.0203) below | -0.103 (-0.134 to -0.0464) below | -0.0335 (-0.0624 to -0.0038) below | -0.104 (-0.316 to 0.12) inside | 0.00768 (-0.191 to 0.303) inside | 0.294 (0.0334 to 0.378) below | -0.131 (-0.226 to -0.0912) inside |
| full | Qwen | of the month, top 10 | -0.432 | -0.163 (-0.178 to -0.142) below | -0.122 (-0.133 to -0.112) below | -0.0645 (-0.0705 to -0.0597) below | -0.0888 (-0.18 to -0.0453) below | -0.0572 (-0.22 to 0.0365) below | 0.0251 (0.0064 to 0.0538) below | -0.421 (-0.447 to -0.392) inside |
| full | Gemma | of the month, top 1 | -0.389 | -0.00952 (-0.0117 to -0.00818) below | -0.0772 (-0.0905 to -0.0411) below | 0.0143 (-0.00781 to 0.0579) below | -0.0853 (-0.243 to 0.0949) below | -0.156 (-0.383 to 0.202) below | -0.115 (-0.288 to 0.0997) below | -0.0677 (-0.113 to -0.0476) below |
| full | Gemma | of the month, top 10 | -0.376 | -0.065 (-0.0697 to -0.0602) below | -0.0792 (-0.088 to -0.0703) below | -0.0152 (-0.0198 to -0.00938) below | -0.0653 (-0.136 to -0.0333) below | -0.173 (-0.287 to -0.0262) below | 0.0191 (0.0041 to 0.0391) below | -0.285 (-0.327 to -0.249) below |
| no_swarm | pooled | of the month, top 1 | -0.0692 | -0.00106 (-0.0012 to -0.000953) below | -0.0611 (-0.118 to -0.0338) inside | -0.0543 (-0.101 to -0.0228) inside | -0.0363 (-0.171 to 0.167) inside | 0.0121 (-0.283 to 0.492) inside | 0.34 (0.0117 to 0.653) below | -0.00547 (-0.00736 to -0.00464) below |
| no_swarm | pooled | of the month, top 10 | -0.191 | -0.0087 (-0.00919 to -0.00839) below | -0.133 (-0.149 to -0.115) below | -0.108 (-0.122 to -0.0928) below | -0.0617 (-0.133 to 0.0138) below | -0.00754 (-0.219 to 0.283) inside | 0.292 (0.102 to 0.498) below | -0.0386 (-0.0439 to -0.0344) below |
| no_swarm | Llama | of the month, top 1 | -0.0743 | -0.00256 (-0.00329 to -0.00188) below | -0.0736 (-0.127 to -0.0351) inside | 0.0111 (-0.0172 to 0.0357) below | -0.0598 (-0.179 to 0.166) inside | -0.00722 (-0.102 to 0.284) inside | 0.344 (0.161 to 0.464) below | -0.0108 (-0.0143 to -0.00869) below |
| no_swarm | Llama | of the month, top 10 | -0.049 | -0.0191 (-0.0207 to -0.0181) below | -0.128 (-0.15 to -0.111) above | -0.00937 (-0.0282 to 0.0118) below | -0.0607 (-0.131 to 0.0176) inside | -0.0212 (-0.127 to 0.156) inside | 0.197 (0.12 to 0.301) below | -0.069 (-0.0786 to -0.0612) above |
| no_swarm | Mistral | of the month, top 1 | -0.027 | -0.00014 (-0.000553 to 0.000283) below | -0.0887 (-0.131 to -0.0425) above | -0.0773 (-0.103 to -0.0354) above | -0.098 (-0.136 to 0.0187) inside | -0.0378 (-0.128 to 0.138) inside | 0.135 (0.0945 to 0.185) below | -0.00493 (-0.00839 to -0.00329) below |
| no_swarm | Mistral | of the month, top 10 | -0.168 | -0.0006 (-0.00211 to 0.00104) below | -0.115 (-0.137 to -0.0961) below | -0.0837 (-0.101 to -0.0671) below | -0.0907 (-0.126 to -0.0406) below | -0.0739 (-0.145 to 0.0542) below | 0.109 (0.0756 to 0.147) below | -0.0313 (-0.0403 to -0.0264) below |
| no_swarm | Qwen | of the month, top 1 | -0.0956 | -0.0278 (-0.0363 to -0.0232) below | -0.161 (-0.284 to -0.0883) inside | -0.0952 (-0.158 to -0.0357) inside | -0.139 (-0.357 to 0.202) inside | -0.047 (-0.219 to 0.287) inside | 0.37 (0.0111 to 0.503) below | -0.0931 (-0.124 to -0.0711) inside |
| no_swarm | Qwen | of the month, top 10 | -0.312 | -0.185 (-0.202 to -0.17) below | -0.306 (-0.328 to -0.284) inside | -0.204 (-0.222 to -0.18) below | -0.173 (-0.309 to -0.0599) below | -0.208 (-0.412 to -0.00623) inside | 0.0494 (0.00823 to 0.0933) below | -0.402 (-0.435 to -0.371) above |
| no_swarm | Gemma | of the month, top 1 | -0.133 | -0.0169 (-0.0195 to -0.0142) below | -0.16 (-0.23 to -0.0834) inside | 0.0383 (0.00436 to 0.0858) below | -0.131 (-0.29 to 0.079) inside | -0.235 (-0.413 to -0.044) inside | -0.0495 (-0.215 to 0.051) inside | -0.0539 (-0.0816 to -0.0412) below |
| no_swarm | Gemma | of the month, top 10 | -0.258 | -0.115 (-0.124 to -0.107) below | -0.243 (-0.266 to -0.219) inside | -0.0368 (-0.054 to -0.00619) below | -0.187 (-0.285 to -0.093) inside | -0.404 (-0.516 to -0.215) inside | -0.0879 (-0.161 to 0.00778) below | -0.266 (-0.302 to -0.242) inside |
| quant_collapsed | pooled | of the month, top 1 | -0.111 | -0.000902 (-0.00105 to -0.000786) below | -0.0702 (-0.0832 to -0.0389) below | -0.0679 (-0.0808 to -0.0291) below | -0.0597 (-0.264 to 0.164) inside | 0.0594 (-0.253 to 0.358) inside | 0.282 (-0.035 to 0.44) below | -0.0156 (-0.0248 to -0.0112) below |
| quant_collapsed | pooled | of the month, top 10 | -0.35 | -0.00743 (-0.00777 to -0.00708) below | -0.0716 (-0.0796 to -0.0639) below | -0.0693 (-0.0776 to -0.0589) below | -0.0356 (-0.105 to 0.00662) below | 0.014 (-0.0754 to 0.11) below | 0.125 (0.0722 to 0.215) below | -0.0969 (-0.117 to -0.0806) below |
| quant_collapsed | Llama | of the month, top 1 | -0.121 | -0.0028 (-0.00355 to -0.00219) below | -0.105 (-0.157 to -0.0388) inside | -0.0407 (-0.0696 to -0.00387) below | -0.1 (-0.261 to 0.191) inside | -0.0376 (-0.216 to 0.389) inside | 0.181 (-0.0528 to 0.34) below | -0.0173 (-0.0255 to -0.0145) below |
| quant_collapsed | Llama | of the month, top 10 | -0.0283 | -0.0208 (-0.0221 to -0.0193) below | -0.117 (-0.147 to -0.0929) above | -0.0381 (-0.0619 to -0.0153) inside | -0.0672 (-0.124 to 0.0054) inside | -0.0106 (-0.137 to 0.168) inside | 0.0708 (0.0352 to 0.124) below | -0.106 (-0.122 to -0.0928) above |
| quant_collapsed | Mistral | of the month, top 1 | -0.00515 | 0.000687 (9.82e-05 to 0.00111) below | -0.13 (-0.169 to -0.0606) above | -0.113 (-0.129 to -0.0499) above | -0.132 (-0.19 to 0.0274) inside | -0.0872 (-0.195 to 0.0855) inside | -0.0336 (-0.0574 to 0.0169) inside | -0.00453 (-0.00769 to -0.00294) inside |
| quant_collapsed | Mistral | of the month, top 10 | -0.159 | 0.00174 (-0.00124 to 0.00461) below | -0.128 (-0.151 to -0.103) below | -0.0826 (-0.101 to -0.065) below | -0.0967 (-0.137 to -0.0366) below | -0.065 (-0.145 to 0.0506) below | -0.0174 (-0.0376 to 0.0072) below | -0.0272 (-0.0363 to -0.0214) below |
| quant_collapsed | Qwen | of the month, top 1 | -0.174 | -0.0315 (-0.0396 to -0.0268) below | -0.0793 (-0.0938 to -0.0376) below | -0.0939 (-0.108 to -0.0612) below | -0.0865 (-0.384 to 0.118) inside | -0.00889 (-0.256 to 0.235) inside | 0.187 (-0.0509 to 0.288) below | -0.266 (-0.385 to -0.168) inside |
| quant_collapsed | Qwen | of the month, top 10 | -0.402 | -0.194 (-0.206 to -0.174) below | -0.0543 (-0.0613 to -0.0462) below | -0.0625 (-0.0702 to -0.0539) below | -0.0384 (-0.0948 to -0.0185) below | -0.0356 (-0.124 to -0.00586) below | -0.00812 (-0.0117 to -0.000209) below | -0.51 (-0.531 to -0.488) above |
| quant_collapsed | Gemma | of the month, top 1 | -0.401 | -0.0104 (-0.0137 to -0.00875) below | -0.0607 (-0.0725 to -0.0404) below | 0.00231 (-0.00458 to 0.0809) below | -0.0924 (-0.292 to 0.0697) below | -0.116 (-0.33 to 0.212) below | -0.181 (-0.349 to 0.101) below | -0.0741 (-0.104 to -0.0512) below |
| quant_collapsed | Gemma | of the month, top 10 | -0.277 | -0.0707 (-0.0793 to -0.0638) below | -0.0481 (-0.0544 to -0.0399) below | -0.00684 (-0.0188 to -0.00419) below | -0.0417 (-0.0919 to -0.0238) below | -0.0521 (-0.172 to -0.0054) below | -0.00214 (-0.0112 to 0.0126) below | -0.283 (-0.319 to -0.253) inside |

### Months above / inside / below the band

In how many months the real monthly share lies above, inside and below the band that a rung gives for that month.

| version | group | share | M0 | M1 | M1′ | M2 | M3 | joint | gamma |
|---|---|---|---|---|---|---|---|---|---|
| full | pooled | of the month, top 1 | 34 / 0 / 0 | 0 / 2 / 32 | 0 / 2 / 32 | 0 / 3 / 31 | 0 / 12 / 22 | 0 / 9 / 25 | 34 / 0 / 0 |
| full | pooled | of the month, top 10 | 34 / 0 / 0 | 3 / 0 / 31 | 2 / 1 / 31 | 2 / 2 / 30 | 3 / 8 / 23 | 2 / 7 / 25 | 34 / 0 / 0 |
| full | Llama | of the month, top 1 | 34 / 0 / 0 | 0 / 20 / 14 | 0 / 8 / 26 | 0 / 21 / 13 | 0 / 28 / 6 | 0 / 7 / 27 | 34 / 0 / 0 |
| full | Llama | of the month, top 10 | 34 / 0 / 0 | 16 / 8 / 10 | 3 / 2 / 29 | 1 / 23 / 10 | 3 / 26 / 5 | 4 / 4 / 26 | 34 / 0 / 0 |
| full | Mistral | of the month, top 1 | 34 / 0 / 0 | 1 / 6 / 27 | 0 / 2 / 32 | 0 / 20 / 14 | 0 / 32 / 2 | 0 / 1 / 33 | 34 / 0 / 0 |
| full | Mistral | of the month, top 10 | 34 / 0 / 0 | 4 / 11 / 19 | 0 / 7 / 27 | 0 / 16 / 18 | 3 / 31 / 0 | 3 / 5 / 26 | 34 / 0 / 0 |
| full | Qwen | of the month, top 1 | 33 / 1 / 0 | 0 / 4 / 30 | 0 / 3 / 31 | 0 / 5 / 29 | 0 / 10 / 24 | 0 / 6 / 28 | 29 / 3 / 2 |
| full | Qwen | of the month, top 10 | 34 / 0 / 0 | 3 / 2 / 29 | 3 / 1 / 30 | 3 / 2 / 29 | 3 / 4 / 27 | 3 / 3 / 28 | 29 / 4 / 1 |
| full | Gemma | of the month, top 1 | 33 / 0 / 0 | 0 / 6 / 27 | 0 / 4 / 29 | 0 / 9 / 24 | 1 / 21 / 11 | 0 / 7 / 26 | 31 / 2 / 0 |
| full | Gemma | of the month, top 10 | 33 / 0 / 0 | 4 / 3 / 26 | 2 / 4 / 27 | 3 / 4 / 26 | 5 / 16 / 12 | 4 / 4 / 25 | 32 / 1 / 0 |
| no_swarm | pooled | of the month, top 1 | 34 / 0 / 0 | 0 / 8 / 26 | 0 / 9 / 25 | 0 / 9 / 25 | 0 / 15 / 19 | 0 / 11 / 23 | 34 / 0 / 0 |
| no_swarm | pooled | of the month, top 10 | 34 / 0 / 0 | 1 / 5 / 28 | 0 / 5 / 29 | 0 / 4 / 30 | 0 / 17 / 17 | 4 / 6 / 24 | 34 / 0 / 0 |
| no_swarm | Llama | of the month, top 1 | 34 / 0 / 0 | 0 / 19 / 15 | 0 / 8 / 26 | 0 / 22 / 12 | 0 / 33 / 1 | 0 / 7 / 27 | 34 / 0 / 0 |
| no_swarm | Llama | of the month, top 10 | 34 / 0 / 0 | 16 / 8 / 10 | 3 / 2 / 29 | 1 / 23 / 10 | 8 / 26 / 0 | 4 / 4 / 26 | 34 / 0 / 0 |
| no_swarm | Mistral | of the month, top 1 | 34 / 0 / 0 | 1 / 6 / 27 | 0 / 4 / 30 | 0 / 17 / 17 | 1 / 32 / 1 | 0 / 1 / 33 | 34 / 0 / 0 |
| no_swarm | Mistral | of the month, top 10 | 34 / 0 / 0 | 3 / 12 / 19 | 0 / 7 / 27 | 0 / 16 / 18 | 6 / 28 / 0 | 3 / 4 / 27 | 34 / 0 / 0 |
| no_swarm | Qwen | of the month, top 1 | 33 / 1 / 0 | 1 / 5 / 28 | 0 / 7 / 27 | 0 / 7 / 27 | 0 / 16 / 18 | 0 / 8 / 26 | 32 / 2 / 0 |
| no_swarm | Qwen | of the month, top 10 | 34 / 0 / 0 | 2 / 3 / 29 | 0 / 6 / 28 | 0 / 6 / 28 | 0 / 13 / 21 | 0 / 5 / 29 | 31 / 3 / 0 |
| no_swarm | Gemma | of the month, top 1 | 33 / 0 / 0 | 0 / 8 / 25 | 0 / 4 / 29 | 0 / 18 / 15 | 0 / 31 / 2 | 0 / 7 / 26 | 32 / 1 / 0 |
| no_swarm | Gemma | of the month, top 10 | 33 / 0 / 0 | 6 / 13 / 14 | 2 / 5 / 26 | 2 / 19 / 12 | 10 / 21 / 2 | 2 / 18 / 13 | 33 / 0 / 0 |
| quant_collapsed | pooled | of the month, top 1 | 34 / 0 / 0 | 0 / 1 / 33 | 0 / 1 / 33 | 0 / 3 / 31 | 0 / 12 / 22 | 0 / 10 / 24 | 34 / 0 / 0 |
| quant_collapsed | pooled | of the month, top 10 | 34 / 0 / 0 | 2 / 1 / 31 | 2 / 1 / 31 | 0 / 3 / 31 | 2 / 3 / 29 | 3 / 6 / 25 | 34 / 0 / 0 |
| quant_collapsed | Llama | of the month, top 1 | 34 / 0 / 0 | 0 / 12 / 22 | 0 / 7 / 27 | 0 / 25 / 9 | 0 / 31 / 3 | 0 / 8 / 26 | 34 / 0 / 0 |
| quant_collapsed | Llama | of the month, top 10 | 34 / 0 / 0 | 14 / 13 / 7 | 2 / 10 / 22 | 0 / 26 / 8 | 0 / 30 / 4 | 2 / 5 / 27 | 34 / 0 / 0 |
| quant_collapsed | Mistral | of the month, top 1 | 34 / 0 / 0 | 1 / 8 / 25 | 0 / 1 / 33 | 0 / 25 / 9 | 0 / 32 / 2 | 0 / 0 / 34 | 34 / 0 / 0 |
| quant_collapsed | Mistral | of the month, top 10 | 34 / 0 / 0 | 8 / 17 / 9 | 0 / 1 / 33 | 0 / 24 / 10 | 1 / 28 / 5 | 1 / 2 / 31 | 34 / 0 / 0 |
| quant_collapsed | Qwen | of the month, top 1 | 33 / 1 / 0 | 0 / 1 / 33 | 0 / 0 / 34 | 0 / 5 / 29 | 0 / 10 / 24 | 0 / 3 / 31 | 28 / 4 / 2 |
| quant_collapsed | Qwen | of the month, top 10 | 34 / 0 / 0 | 3 / 1 / 30 | 3 / 1 / 30 | 3 / 2 / 29 | 3 / 3 / 28 | 3 / 2 / 29 | 29 / 1 / 4 |
| quant_collapsed | Gemma | of the month, top 1 | 33 / 0 / 0 | 0 / 5 / 28 | 0 / 3 / 30 | 0 / 9 / 24 | 0 / 15 / 18 | 0 / 4 / 29 | 32 / 1 / 0 |
| quant_collapsed | Gemma | of the month, top 10 | 33 / 0 / 0 | 3 / 3 / 27 | 1 / 3 / 29 | 2 / 5 / 26 | 3 / 8 / 22 | 3 / 3 / 27 | 32 / 1 / 0 |

## k_max over N

| version | group | models | real | M0 | M1 | M1′ | M2 | M3 | joint | gamma |
|---|---|---:|---:|---|---|---|---|---|---|---|
| full | pooled | 419,058 | 0.0776 | 4.41e-05 (3.82e-05 to 5.14e-05) above | 0.44 (0.266 to 0.584) below | 0.47 (0.27 to 0.66) below | 0.457 (0.179 to 0.833) below | 0.284 (0.0799 to 0.7) below | 0.718 (0.291 to 0.895) below | 0.00117 (0.000829 to 0.00197) above |
| full | Llama | 69,634 | 0.106 | 0.00023 (0.000201 to 0.000273) above | 0.294 (0.165 to 0.453) below | 0.525 (0.258 to 0.771) below | 0.433 (0.162 to 0.82) below | 0.26 (0.0949 to 0.624) inside | 0.767 (0.358 to 0.872) below | 0.00287 (0.00198 to 0.00507) above |
| full | Mistral | 32,872 | 0.123 | 0.000456 (0.000395 to 0.000564) above | 0.387 (0.213 to 0.484) below | 0.512 (0.312 to 0.61) below | 0.356 (0.139 to 0.657) below | 0.144 (0.0585 to 0.424) inside | 0.67 (0.383 to 0.731) below | 0.00522 (0.00344 to 0.00854) above |
| full | Qwen | 242,474 | 0.134 | 7.01e-05 (6.19e-05 to 8.25e-05) above | 0.609 (0.33 to 0.76) below | 0.781 (0.406 to 0.859) below | 0.563 (0.267 to 0.886) below | 0.313 (0.121 to 0.821) inside | 0.853 (0.47 to 0.951) below | 0.00239 (0.00178 to 0.00374) above |
| full | Gemma | 74,187 | 0.324 | 0.000216 (0.000189 to 0.00027) above | 0.749 (0.459 to 0.825) below | 0.95 (0.647 to 0.966) below | 0.67 (0.313 to 0.923) inside | 0.29 (0.115 to 0.729) inside | 0.516 (0.345 to 0.803) below | 0.00563 (0.00385 to 0.00932) above |
| no_swarm | pooled | 316,423 | 0.0287 | 5.69e-05 (5.06e-05 to 7.27e-05) above | 0.215 (0.139 to 0.379) below | 0.272 (0.127 to 0.446) below | 0.332 (0.145 to 0.795) below | 0.172 (0.0603 to 0.603) below | 0.423 (0.151 to 0.747) below | 0.000942 (0.00067 to 0.00166) above |
| no_swarm | Llama | 69,634 | 0.106 | 0.00023 (0.000201 to 0.000273) above | 0.312 (0.172 to 0.461) below | 0.524 (0.263 to 0.778) below | 0.426 (0.164 to 0.785) below | 0.149 (0.0524 to 0.561) inside | 0.687 (0.369 to 0.876) below | 0.00273 (0.00208 to 0.00515) above |
| no_swarm | Mistral | 32,872 | 0.123 | 0.000487 (0.000395 to 0.000608) above | 0.375 (0.213 to 0.495) below | 0.51 (0.263 to 0.616) below | 0.349 (0.163 to 0.706) below | 0.124 (0.0351 to 0.355) inside | 0.675 (0.466 to 0.73) below | 0.00485 (0.00348 to 0.00965) above |
| no_swarm | Qwen | 173,061 | 0.0524 | 9.82e-05 (8.67e-05 to 0.000124) above | 0.274 (0.161 to 0.432) below | 0.386 (0.163 to 0.562) below | 0.361 (0.134 to 0.8) below | 0.232 (0.0676 to 0.64) below | 0.819 (0.367 to 0.911) below | 0.00144 (0.0011 to 0.00216) above |
| no_swarm | Gemma | 40,965 | 0.0459 | 0.000366 (0.000317 to 0.000452) above | 0.367 (0.211 to 0.487) below | 0.704 (0.357 to 0.816) below | 0.38 (0.135 to 0.66) below | 0.0967 (0.0366 to 0.315) inside | 0.561 (0.23 to 0.646) below | 0.00344 (0.0025 to 0.00516) above |
| quant_collapsed | pooled | 333,215 | 0.0976 | 5.4e-05 (4.8e-05 to 6.6e-05) above | 0.633 (0.404 to 0.722) below | 0.657 (0.336 to 0.742) below | 0.6 (0.232 to 0.889) below | 0.391 (0.173 to 0.795) below | 0.64 (0.261 to 0.867) below | 0.00286 (0.00193 to 0.00463) above |
| quant_collapsed | Llama | 53,064 | 0.152 | 0.000302 (0.000264 to 0.000358) above | 0.493 (0.267 to 0.651) below | 0.688 (0.404 to 0.808) below | 0.527 (0.2 to 0.811) below | 0.363 (0.135 to 0.774) inside | 0.741 (0.336 to 0.852) below | 0.00559 (0.00424 to 0.00965) above |
| quant_collapsed | Mistral | 22,077 | 0.176 | 0.000679 (0.000589 to 0.000861) above | 0.511 (0.318 to 0.618) below | 0.843 (0.483 to 0.874) below | 0.506 (0.215 to 0.785) below | 0.274 (0.112 to 0.594) inside | 0.85 (0.595 to 0.87) below | 0.0075 (0.00471 to 0.0136) above |
| quant_collapsed | Qwen | 196,913 | 0.165 | 8.63e-05 (7.62e-05 to 0.000102) above | 0.824 (0.487 to 0.884) below | 0.799 (0.524 to 0.881) below | 0.739 (0.27 to 0.953) below | 0.507 (0.193 to 0.932) below | 0.929 (0.477 to 0.975) below | 0.00837 (0.00518 to 0.0149) above |
| quant_collapsed | Gemma | 61,253 | 0.392 | 0.000261 (0.000229 to 0.000327) above | 0.845 (0.598 to 0.901) below | 0.993 (0.8 to 0.995) below | 0.747 (0.369 to 0.948) inside | 0.49 (0.174 to 0.892) inside | 0.619 (0.428 to 0.85) below | 0.00563 (0.00397 to 0.00932) above |

## Corrected after the first score

The networks of M1 and M2 in this note are not those of its first version. This note had been read when the review of the code found, on 2026-12-27, that the two rungs with beta 1 were grown with an a that does not belong to beta 1; they were grown again with the corrected a (what was wrong and what was decided is in the section of this name in ladder_table.md). All other networks of the note and the real values are the same as before. The values from before the correction are those of commit 45be1d0 (before_correction.csv).

The comparison covers the means of the last 12 months, the change of the monthly shares, and k_max over N. It leaves out the table of the months above, inside and below the band, whose M1 and M2 cells were corrected too.

What changed in the reading: the real value lies in another place against the band in 21 of 210 readings of M1 and M2.

| version | group | rung | reading | real | median, before | 95% band, before | real value lay | median, now | 95% band, now | real value lies |
|---|---|---|---|---:|---:|---|---|---:|---|---|
| full | Llama | M1 | so far, top 10, mean of the last 12 months | 0.4477 | 0.4942 | 0.4477 to 0.5415 | inside | 0.6118 | 0.551 to 0.6533 | below |
| full | Llama | M2 | so far, top 10, mean of the last 12 months | 0.4477 | 0.6305 | 0.433 to 0.7983 | inside | 0.7363 | 0.5716 to 0.8492 | below |
| full | pooled | M1 | of the month, top 1, change | -0.1008 | -0.06993 | -0.1008 to -0.04162 | inside | -0.07073 | -0.09591 to -0.04072 | below |
| no_swarm | Gemma | M1 | of the month, top 1, mean of the last 12 months | 0.1213 | 0.2038 | 0.1001 to 0.3033 | inside | 0.3299 | 0.1927 to 0.4435 | below |
| no_swarm | Gemma | M1 | of the month, top 10, mean of the last 12 months | 0.5095 | 0.4078 | 0.3691 to 0.4471 | above | 0.5513 | 0.5203 to 0.5865 | below |
| no_swarm | Llama | M1 | so far, top 10, mean of the last 12 months | 0.4477 | 0.4906 | 0.4325 to 0.5354 | inside | 0.6032 | 0.5486 to 0.6404 | below |
| no_swarm | Mistral | M2 | of the month, top 10, mean of the last 12 months | 0.3995 | 0.5383 | 0.3953 to 0.6661 | inside | 0.5655 | 0.4317 to 0.7273 | below |
| no_swarm | Mistral | M2 | so far, top 1, mean of the last 12 months | 0.1212 | 0.3039 | 0.105 to 0.5915 | inside | 0.3201 | 0.1478 to 0.6407 | below |
| no_swarm | Mistral | M2 | k_max over N | 0.1232 | 0.3337 | 0.1126 to 0.6509 | inside | 0.3487 | 0.163 to 0.7059 | below |
| no_swarm | Qwen | M2 | of the month, top 10, change | -0.3118 | -0.1757 | -0.3136 to -0.07321 | inside | -0.1727 | -0.309 to -0.05988 | below |
| quant_collapsed | Gemma | M1 | so far, top 1, mean of the last 12 months | 0.4405 | 0.6033 | 0.319 to 0.6943 | inside | 0.8308 | 0.5871 to 0.8858 | below |
| quant_collapsed | Gemma | M1 | so far, top 10, mean of the last 12 months | 0.7936 | 0.7768 | 0.7393 to 0.8068 | inside | 0.9423 | 0.9268 to 0.9539 | below |
| quant_collapsed | Gemma | M1 | k_max over N | 0.3918 | 0.6117 | 0.3236 to 0.7032 | inside | 0.8451 | 0.5977 to 0.9015 | below |
| quant_collapsed | Gemma | M2 | so far, top 10, mean of the last 12 months | 0.7936 | 0.8105 | 0.7094 to 0.9025 | inside | 0.9498 | 0.8819 to 0.9714 | below |
| quant_collapsed | Llama | M1 | of the month, top 1, mean of the last 12 months | 0.2202 | 0.3395 | 0.1875 to 0.4906 | inside | 0.4291 | 0.2332 to 0.5664 | below |
| quant_collapsed | Mistral | M1 | of the month, top 1, mean of the last 12 months | 0.2284 | 0.2621 | 0.1572 to 0.3412 | inside | 0.3565 | 0.234 to 0.431 | below |
| quant_collapsed | Mistral | M1 | of the month, top 10, mean of the last 12 months | 0.5698 | 0.4789 | 0.4442 to 0.5134 | above | 0.581 | 0.5375 to 0.6258 | inside |
| quant_collapsed | Mistral | M1 | so far, top 10, mean of the last 12 months | 0.606 | 0.5554 | 0.5118 to 0.5902 | above | 0.6643 | 0.6138 to 0.703 | below |
| quant_collapsed | Mistral | M2 | so far, top 1, mean of the last 12 months | 0.1639 | 0.3285 | 0.1009 to 0.5996 | inside | 0.4446 | 0.1875 to 0.6838 | below |
| quant_collapsed | Mistral | M2 | so far, top 10, mean of the last 12 months | 0.606 | 0.6201 | 0.484 to 0.7182 | inside | 0.7479 | 0.629 to 0.8225 | below |
| quant_collapsed | Mistral | M2 | k_max over N | 0.1759 | 0.3766 | 0.1144 to 0.6886 | inside | 0.5061 | 0.2147 to 0.7853 | below |

## The matched base models

Of the links inside the subtree of each matched base model and its instruct model, the share that goes to the top models of that subtree. The simulated cells read n/a: a simulated network has no matched-base subtrees: which model a slot attaches to is drawn.

| version | base model | models | links | month top 1, first 12 | month top 1, last 12 | month top 10, first 12 | month top 10, last 12 | so far top 1, last 12 | so far top 10, last 12 | k_max over N | simulated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full | Llama-3.1-8B | 21,946 | 23,015 | 0.236 | 0.466 | 0.77 | 0.88 | 0.294 | 0.703 | 0.337 | n/a |
| full | Mistral-7B | 15,107 | 15,926 | 0.219 | 0.417 | 0.644 | 0.912 | 0.254 | 0.689 | 0.268 | n/a |
| full | Qwen2.5-7B | 23,266 | 24,093 | 0.204 | 0.456 | 0.659 | 0.906 | 0.258 | 0.749 | 0.291 | n/a |
| full | Gemma-2-9B | 5,189 | 5,909 | 0.267 | 0.518 | 0.687 | 0.97 | 0.176 | 0.516 | 0.234 | n/a |
| no_swarm | Llama-3.1-8B | 21,946 | 23,015 | 0.236 | 0.466 | 0.77 | 0.88 | 0.294 | 0.703 | 0.337 | n/a |
| no_swarm | Mistral-7B | 15,107 | 15,926 | 0.219 | 0.417 | 0.644 | 0.912 | 0.254 | 0.689 | 0.268 | n/a |
| no_swarm | Qwen2.5-7B | 23,266 | 24,093 | 0.204 | 0.456 | 0.659 | 0.906 | 0.258 | 0.749 | 0.291 | n/a |
| no_swarm | Gemma-2-9B | 5,189 | 5,909 | 0.267 | 0.518 | 0.687 | 0.97 | 0.176 | 0.516 | 0.234 | n/a |
| quant_collapsed | Llama-3.1-8B | 16,841 | 17,910 | 0.478 | 0.55 | 0.899 | 0.958 | 0.438 | 0.841 | 0.478 | n/a |
| quant_collapsed | Mistral-7B | 12,782 | 13,600 | 0.299 | 0.481 | 0.816 | 0.975 | 0.285 | 0.814 | 0.304 | n/a |
| quant_collapsed | Qwen2.5-7B | 19,756 | 20,581 | 0.273 | 0.509 | 0.843 | 0.968 | 0.311 | 0.889 | 0.35 | n/a |
| quant_collapsed | Gemma-2-9B | 3,515 | 4,235 | 0.346 | 0.69 | 0.782 | 1 | 0.278 | 0.623 | 0.383 | n/a |

## Months without links

A month without links has no share: its cell is empty, the figure skips it, and no mean holds it. Such months, of 34: full: Gemma 1, Llama-3.1-8B 6, Qwen2.5-7B 8, Gemma-2-9B 5; no_swarm: Gemma 1, Llama-3.1-8B 6, Qwen2.5-7B 8, Gemma-2-9B 5; quant_collapsed: Gemma 1, Llama-3.1-8B 6, Qwen2.5-7B 8, Gemma-2-9B 5. In a month with at most ten links the top 10 share is 1 whatever the rule, and the top 1 share can never be below one over the number of links. Months with one to ten links: quant_collapsed: Gemma-2-9B 1.

## Simulator step

The rungs with aging (M3 and the joint fit) were grown at the step 0.000625, the default step divided by 1; the choice was checked on no_swarm, full, quant_collapsed. The other rungs were grown at the step 0.00015625, the default step divided by 4; the step is not checked against a finer one, it is the finest step that was run. The check took the mean of the monthly top-20 overlaps and the scores take their median; with the median M3 on no_swarm would not pass at the step it is grown at (ratio 0.392, tolerance 0.25). The check grew M1 and M2 with the offset a that they had before the correction of 2026-12-27 and was not run again afterwards. The check and its figures are in ladder_step.md.

## Held out

The declaration of Phase 7, word for word; "this phase" in it is Phase 7:

Held-out data already seen: while this phase was discussed on 10 Dec 2026 the top-1 and top-10 shares of the real network and of four aging networks (beta 1 with lognormal sigma 0.5 and 0.75; beta 1.15 and 1.26 without fitness) were printed by accident. They were not used for a decision, and Phase 8 declares the same. No stage of this phase computes the top-20 overlap, the top-10 share or the young share for a network grown with aging: turnover and young share are compared with the aging-free networks of D-04 and D-09 only, and no parameter is chosen from them.

What Phase 8 knew before its rule was closed: the real network's top-20 overlap and young share, and those of M0, M1, M2 and gamma, the controls without aging of Phase 7, were published in hubs.md and first_movers.md. No network with aging was read before the rule of plan 08-05 was closed (D-07), and no rule, step or seed was changed after the first score of the validation table. Parameters were: on 2026-12-27, after the scores had been read, the offset a of M1 and M2, the fitness spread of M2 and the fitness of the old models of M2 and M3 in the forecast were corrected, and so was the order of ties in the real monthly top-20 lists. What was wrong and the scores before and after are in the section "Corrected after the first score" of ladder_table.md, family_holdout.md and forecast.md; what changed in the readings of alpha_diag.md and condensation.md is in the section of that name there.

## Wording

Results are what the networks are consistent with under these comparisons, not statements about why models gain children.

## Run

`python rq2_growth/ladder_run.py` (all 12,000 networks of the 8 rungs of its request; this note reads the 10,500 of the 7 rungs above), then `python rq2_growth/condensation.py`.
