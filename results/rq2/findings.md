# Popularity or fitness? How models on Hugging Face gain children

## The answer in short

Our answer is this: **popularity is needed to explain the growth but is not enough; something else is at work, fitness or aging, and we cannot separate the two; no simple growth model we tried reproduces the network.** In one line, it is popularity, plus fitness or aging that we cannot separate. We wrote that line down before we ran the test that decides whether it applies. Popularity means the children that a model already has. Fitness means something about the model itself. Aging means that older models gain children more slowly. "Needed" is said of the models we tested: growth models, which are rules that grow a simulated network. Those without popularity miss the real network on all five statistics that we compare.

The chance of a new child grows about in proportion to the children that a model already has (beta 1.01 on the network without the automated uploads, where one means in proportion). Our rule for fitness reads fitness in the real network, but also in 28 of 30 simulated networks that age and have no fitness, so we cannot tell the two apart. And every growth model misses at least 3 of the five statistics on each version of the network.

The answer does not say why a builder picks one parent and not another. [robustness.md](robustness.md) compares the main results across the three versions of the network.

## Words we use

- **Parent, child, link.** A model can name another model as its base. The base is the parent, the new model is the child. We draw a link between them, dated by the upload of the child.
- **k.** The number of children that a model has at a given moment.
- **Hub.** A model with a large number of children.
- **Family.** Llama, Mistral, Qwen or Gemma. "Pooled" means the four together.
- **Base model.** One model per family that we compare closely: Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and Gemma-2-9B, each with its instruct version and everything built below them.
- **Version.** `full` has every model. `no_swarm` leaves out the swarms and is our headline. `quant_collapsed` merges each quantised (compressed) copy into the model that it copies.
- **Swarm.** Automated bulk uploads: one account adds a long series of adapters (small add-ons to a model).
- **Official and community parent.** An official parent is a release by the family's own publisher, from a fixed list. All other parents are community parents.
- **Kernel.** How fast a model with k children gains its next child, compared with models with another k.
- **Beta**, also called the exponent. How strongly the kernel grows with k. One means in proportion: ten times the children, ten times the speed.
- **Interval.** The two numbers in square brackets: the range of values that fit the data (95% level).
- **p.** The result of a test. Below 0.05, the data do not fit the tested value.

## Step two: Do models with many children gain new ones faster?

**What we asked.** Does a new child more often pick a parent that already has many children, and how much more often?

**What we did, and why.** For each new child we count the children its parent had at that moment. We also add up the time that models spent at each number of children, childless models included. New children divided by this waiting time gives the kernel. Each calendar month gets its own level, so a busy month does not look like a stronger kernel. Then we fit one smooth curve, (k + a) to the power beta, choosing a and beta to make the observed counts as likely as possible. The number a lets a childless model gain its first child.

We avoided two shortcuts. One is to read beta as the slope of a line through the points on a log-log plot. The last points rest on a few hubs, but the line would trust them as much as the others. The other is to count a parent's children only at the start of a month. A popular model can gain many within one month, and all would count as choices of a smaller model. As a check, this second shortcut gives beta 1.09 on `no_swarm`, with the whole interval above one. We would have reported "more than in proportion".

A class (a range of k) with fewer than 30 different parents is thin. The fit stops before the thin classes, at the cut. On `no_swarm` the cut is at 2,051 children, and the fit uses 85.7% of the links.

Links are not independent, because one account may upload a long series of adapters. So we draw whole parents and uploaders at random and repeat the fit 1,000 times. The middle 95% of the results is the interval (a bootstrap). The test of whether beta is one gets the same correction. A naive test, which treats each child as independent, gives p = 8.11e-23 and would say that beta is not one. The corrected test gives p = 0.844.

We also fit official and community parents apart and test the difference, because a new official release can collect many children within days.

Last, we tested the code on simulated networks with chosen values of a and beta, with beta below, at and above one. It found both again in 45 of 45 runs.

**What we found.**

![The kernel of each family and of the four together, on the three versions](kernel_families_pi_k.png)

Speed is measured against a model with one child, on logarithmic axes. Filled dots count all parents, open dots community parents. Solid lines are the fits, the dotted line is strict proportion, small grey circles are thin classes, and the diamond stands for childless models.

Pooled, beta is 1.01 [0.919, 1.09] on `no_swarm`. On `full` it is 1.01 and on `quant_collapsed` 1; both intervals include one. So the data are consistent with growth in proportion: ten times the children, about ten times the new ones. Apart from Gemma on `quant_collapsed`, with 1.21, each family alone is consistent with one too, on every version.

Official parents behave differently. On `no_swarm` their beta is 0.754, against 1 for community parents (p = 0.00646). The test finds a difference on all three versions.

The base models have fewer links, so their intervals are wide, and on `no_swarm` all four include one. Their beta is 0.829 for Llama-3.1-8B, 0.981 for Mistral-7B, 0.676 for Qwen2.5-7B and 1.15 for Gemma-2-9B, the last with an interval from 0.196 to 2.46. A joint test finds no difference between the four on `full` and `no_swarm`. It finds one on `quant_collapsed`, where Qwen2.5-7B and Gemma-2-9B also differ from one.

**What changed our mind.**

**The low exponent of the pilot.** Our first fit was a pilot on Qwen alone, with every number of children. On `full` it gave beta 0.816: popularity would help less than in proportion. Then we counted the parents behind each class. Above 1,367 children, each class held only 2 to 27 different parents, yet these classes held 43.2% of all new children. So a few hubs, some fed by the automated uploads, had a large weight. With the cut, the same data give 1.02 [0.921, 1.11].

Better intervals alone would not have saved us. Without the cut, the bootstrap gives 0.816 [0.747, 0.99], still below one. We made this change only after we had seen the pilot number.

**What this does not show.** The result holds below the cut, not for the largest hubs. On `quant_collapsed` the fit uses only 67.0% of the links. With every number of children, the pooled beta is 0.994 on `no_swarm`, but 0.884 on `full` and 0.858 on `quant_collapsed`. Both differ from one. Another choice also moves the pooled beta on `no_swarm` by more than a little. Without merge models (built from several parents) as new children it is 1.04, still consistent with one.

The smooth curve also misses the first step. On `no_swarm` a model with two children gains new ones 0.921 times as fast as a model with one, where strict proportion would give two. On `quant_collapsed` the value is 2.4, so this detail depends on how copies are counted.

A kernel by number of children alone cannot tell popularity apart from age or quality. In the simulated networks each child chooses on its own, so that test does not check the width of the intervals.

## Where every claim and number comes from

The first table links each claim to what shows it. The second links each number of the text to the file, the row and the column that it is read from, and a test reads every number again from there. A file without a folder stands beside this document in `results/rq2/`. `rq2_growth/findings.py` writes this document from `rq2_growth/findings_template.md`: change the template, not this file.

### Claims

| claim | step | figure or table | script | versions | file |
|---|---|---|---|---|---|
| Popularity is needed to explain the growth among the growth models we tested, and it is not enough: no model reproduces the network. | The answer in short | ladder_table.md | ladder_table.py | full, no_swarm, quant_collapsed | numbers_ladder_table.csv |
| The fitness rule reads fitness in the real network and also in simulated networks that age and have no fitness, so fitness and aging cannot be separated. | The answer in short | aging_rule.md | aging_rule.py, fitness.py | full, no_swarm, quant_collapsed | fitness_full.csv, fitness_no_swarm.csv, fitness_quant_collapsed.csv, numbers_aging_rule.csv |
| The chance of a new child grows about in proportion to the children a model already has. | The answer in short | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| Below the cut, the pooled kernel is consistent with growth in proportion, and so is every family but one on one version. | Step two | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| A fit with the degrees of the start of each month would have read as more than proportional. | Step two | kernel_sensitivity_start_of_month.png | kernel_sensitivity.py | no_swarm | kernel_sensitivity.csv |
| The estimator finds planted values again on simulated networks in which every child chooses on its own. | Step two | kernel_recovery.md | kernel_recovery.py | full, no_swarm, quant_collapsed | numbers_kernel_recovery.csv |
| Official parents have a weaker kernel than community parents. | Step two | kernel_official_pi_k.png | kernel_official.py | full, no_swarm, quant_collapsed | kernel_official_full.csv, kernel_official_no_swarm.csv, kernel_official_quant_collapsed.csv, kernel_official_tests.csv |
| The intervals of the matched base models are wide, and a difference between them is found only where quantised copies are merged. | Step two | kernel_families_bases.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv, kernel_families_tests.csv |
| The low exponent of the pilot came from thin classes. | Step two | pilot_qwen_pi_k.png | pilot_qwen.py, kernel_families.py | full | numbers_pilot_qwen.csv, pilot_qwen_bins.csv, params_full.csv |
| With every degree in the fit, the pooled kernel is weaker than proportional on two versions. | Step two | kernel_families.md | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| The fitted curve does not match the step from one child to two, and that step depends on how copies are counted. | Step two | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | kernel_families_bins_full.csv, kernel_families_bins_no_swarm.csv, kernel_families_bins_quant_collapsed.csv |
| Without merge models among the new children the pooled exponent is somewhat higher. | Step two | kernel_sensitivity.md | kernel_sensitivity.py | no_swarm | kernel_sensitivity.csv |

### Numbers

| n | text | slot | file | key | column | operation | format | script |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.01 | beta_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 2 | 28 | aging_called | numbers_aging_rule.csv | version=; family=; series=; name=n_nofitness_called | value | value | count | aging_rule.py |
| 3 | 30 | aging_networks | numbers_aging_rule.csv | version=; family=; series=; name=n_nofitness_networks | value | value | count | aging_rule.py |
| 4 | 3 | fails_least | numbers_ladder_table.csv | name=n_counted_fail | value | min | count | ladder_table.py |
| 5 | 1.09 | start_beta_no_swarm | kernel_sensitivity.csv | version=no_swarm; group=pooled; series=all; run=start_of_month_degree | beta | value | g3 | kernel_sensitivity.py |
| 6 | 30 | min_parents_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | min_parents | value | count | kernel_families.py |
| 7 | 2,051 | cut_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | k_trunc | value | count | kernel_families.py |
| 8 | 85.7% | use_share_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | edge_use_share | value | percent | kernel_families.py |
| 9 | 1,000 | boots_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | n_boot | value | count | kernel_families.py |
| 10 | 8.11e-23 | p_naive_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | p_naive | value | g3 | kernel_families.py |
| 11 | 0.844 | p_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | p_adj | value | g3 | kernel_families.py |
| 12 | 45 | planted_passed | numbers_kernel_recovery.csv | version=; family=; series=; name=n_passed | value | value | count | kernel_recovery.py |
| 13 | 45 | planted_runs | numbers_kernel_recovery.csv | version=; family=; series=; name=n_assert | value | value | count | kernel_recovery.py |
| 14 | 0.919 | beta_lo_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta_lo | value | g3 | kernel_families.py |
| 15 | 1.09 | beta_hi_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta_hi | value | g3 | kernel_families.py |
| 16 | 1.01 | beta_full | params_full.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 17 | 1 | beta_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 18 | 1.21 | gemma_beta_quant_collapsed | params_quant_collapsed.csv | group=Gemma; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 19 | 0.754 | official_beta_no_swarm | kernel_official_no_swarm.csv | group=pooled; window=family; run=main; fit=headline; series=official | beta | value | g3 | kernel_official.py |
| 20 | 1 | community_beta_no_swarm | kernel_official_no_swarm.csv | group=pooled; window=family; run=main; fit=headline; series=community | beta | value | g3 | kernel_official.py |
| 21 | 0.00646 | official_p_no_swarm | kernel_official_tests.csv | version=no_swarm; test=official_vs_community_beta | p_adj | value | g3 | kernel_official.py |
| 22 | 0.829 | llama_base_beta_no_swarm | params_no_swarm.csv | group=base:Llama-3.1-8B; series=all; fit=headline; window=base_25m | beta | value | g3 | kernel_families.py |
| 23 | 0.981 | mistral_base_beta_no_swarm | params_no_swarm.csv | group=base:Mistral-7B; series=all; fit=headline; window=base_25m | beta | value | g3 | kernel_families.py |
| 24 | 0.676 | qwen_base_beta_no_swarm | params_no_swarm.csv | group=base:Qwen2.5-7B; series=all; fit=headline; window=base_25m | beta | value | g3 | kernel_families.py |
| 25 | 1.15 | gemma_base_beta_no_swarm | params_no_swarm.csv | group=base:Gemma-2-9B; series=all; fit=headline; window=base_25m | beta | value | g3 | kernel_families.py |
| 26 | 0.196 | gemma_base_lo_no_swarm | params_no_swarm.csv | group=base:Gemma-2-9B; series=all; fit=headline; window=base_25m | beta_lo | value | g3 | kernel_families.py |
| 27 | 2.46 | gemma_base_hi_no_swarm | params_no_swarm.csv | group=base:Gemma-2-9B; series=all; fit=headline; window=base_25m | beta_hi | value | g3 | kernel_families.py |
| 28 | 0.816 | pilot_beta | numbers_pilot_qwen.csv | version=full; family=Qwen; series=all; name=beta | value | value | g3 | pilot_qwen.py |
| 29 | 1,367 | qwen_cut_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | k_trunc | value | count | kernel_families.py |
| 30 | 2 | thin_parents_min | pilot_qwen_bins.csv | version=full; series=all; thin=True | n_parents | min | count | pilot_qwen.py |
| 31 | 27 | thin_parents_max | pilot_qwen_bins.csv | version=full; series=all; thin=True | n_parents | max | count | pilot_qwen.py |
| 32 | 43.2% | thin_share_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | thin_event_share | value | percent | kernel_families.py |
| 33 | 1.02 | qwen_beta_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 34 | 0.921 | qwen_lo_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta_lo | value | g3 | kernel_families.py |
| 35 | 1.11 | qwen_hi_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta_hi | value | g3 | kernel_families.py |
| 36 | 0.816 | qwen_all_beta_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 37 | 0.747 | qwen_all_lo_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta_lo | value | g3 | kernel_families.py |
| 38 | 0.99 | qwen_all_hi_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta_hi | value | g3 | kernel_families.py |
| 39 | 67.0% | use_share_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=headline; window=family | edge_use_share | value | percent | kernel_families.py |
| 40 | 0.994 | all_beta_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 41 | 0.884 | all_beta_full | params_full.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 42 | 0.858 | all_beta_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 43 | 1.04 | merges_beta_no_swarm | kernel_sensitivity.csv | version=no_swarm; group=pooled; series=all; run=merges_excluded | beta | value | g3 | kernel_sensitivity.py |
| 44 | 0.921 | pi_two_no_swarm | kernel_families_bins_no_swarm.csv | version=no_swarm; group=pooled; series=all; window=family; k_lo=2; k_hi=2 | pi | value | g3 | kernel_families.py |
| 45 | 2.4 | pi_two_quant_collapsed | kernel_families_bins_quant_collapsed.csv | version=quant_collapsed; group=pooled; series=all; window=family; k_lo=2; k_hi=2 | pi | value | g3 | kernel_families.py |
