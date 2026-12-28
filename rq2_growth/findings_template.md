# Popularity or fitness? How models on Hugging Face gain children

## The answer in short

Our answer is this: **popularity is needed to explain the growth but is not enough; something else is at work, fitness or aging, and we cannot separate the two; no simple growth model we tried reproduces the network.** In one line, it is popularity, plus fitness or aging that we cannot separate. We wrote that line down before we ran the test that decides whether it applies. Popularity means the children that a model already has. Fitness means something about the model itself. Aging means that older models gain children more slowly. "Needed" is said of the models we tested: growth models, which are rules that grow a simulated network. Those without popularity miss the real network on all five statistics that we compare.

The chance of a new child grows about in proportion to the children that a model already has (beta {{beta_no_swarm}} on the network without the automated uploads, where one means in proportion). Our rule for fitness reads fitness in the real network, but also in {{aging_called}} of {{aging_networks}} simulated networks that age and have no fitness, so we cannot tell the two apart. And every growth model misses at least {{fails_least}} of the five statistics on each version of the network.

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
- **Simulated network.** A network that we grow by computer. Models arrive when the real ones did, and each new child picks its parent by a rule that we choose.

## Step one: What counts as a new child?

**What we asked.** Before we measure anything, we must say what counts as one model choosing another. Every later step uses these rules.

**What we did, and why.** A new child is one link from a parent to a child, dated by the day the child was uploaded. A merge model is built from several parents, so it adds one link to each of them. We read only the frozen data files of the project and never go back to the Hub for a newer state. A new snapshot would change the numbers each time.

We count links from July 2023 to the end of October 2026, in each of the three versions. `no_swarm` is our headline, because a swarm is the decision of one person and not of many separate builders. `full` shows what happens when we keep the swarms. `quant_collapsed` is there because some services make compressed copies of whatever is popular. Those copies could look like many people choosing.

We also need to know from when a parent could be chosen. Some parents have no upload date, or a date after their first child. Such a parent counts from the moment its first child arrives, and we do not count that child. Otherwise each of these parents would seem to have been chosen while it had no children.

The four base models came out at different times. So we compare each of them over its first 25 months only.

The official parents come from a fixed list: a model of one of the four families, uploaded by that family's own publisher. The rule does not look at downloads, likes or numbers of children. We froze the list after early trial fits that had used the same rule, and we did not change it.

Downloads, likes, model sizes and missing upload dates are not in the frozen files. We fetched them once from the Hub and froze them too.

**What we found.** These rules give us three networks. `no_swarm` has {{models_no_swarm}} models and {{links_no_swarm}} links. `full` has {{models_full}} models and {{links_full}} links. The official list holds {{official_no_swarm}} models.

**What changed our mind.**

**Model sizes read wrongly.** Where a model's files gave no size, we read it from the name. A name like llama_3_1_8B means Llama 3.1 with eight billion parameters, but we first read it as 1.8 billion. We fixed the rule and rebuilt the size table. The fix then misread some names where the underscore really is a decimal point, so we rebuilt the table again. Both rebuilds came before any fitness result used the sizes.

**What this does not show.** We have one snapshot of the Hub. Models that were deleted before it are missing, and their links with them. The date of a link is the upload of the child, not the moment when somebody named the base.

## Step two: Do models with many children gain new ones faster?

**What we asked.** Does a new child more often pick a parent that already has many children, and how much more often?

**What we did, and why.** For each new child we count the children its parent had at that moment. We also add up the time that models spent at each number of children, childless models included. New children divided by this waiting time gives the kernel. Each calendar month gets its own level, so a busy month does not look like a stronger kernel. Then we fit one smooth curve, (k + a) to the power beta, choosing a and beta to make the observed counts as likely as possible. The number a lets a childless model gain its first child.

We avoided two shortcuts. One is to read beta as the slope of a line through the points on a log-log plot. The last points rest on a few hubs, but the line would trust them as much as the others. The other is to count a parent's children only at the start of a month. A popular model can gain many within one month, and all would count as choices of a smaller model. As a check, this second shortcut gives beta {{start_beta_no_swarm}} on `no_swarm`, with the whole interval above one. We would have reported "more than in proportion".

A class (a range of k) with fewer than {{min_parents_no_swarm}} different parents is thin. The fit stops before the thin classes, at the cut. On `no_swarm` the cut is at {{cut_no_swarm}} children, and the fit uses {{use_share_no_swarm}} of the links.

Links are not independent, because one account may upload a long series of adapters. So we draw whole parents and uploaders at random and repeat the fit {{boots_no_swarm}} times. The middle 95% of the results is the interval (a bootstrap). The test of whether beta is one gets the same correction. A naive test, which treats each child as independent, gives p = {{p_naive_no_swarm}} and would say that beta is not one. The corrected test gives p = {{p_no_swarm}}.

We also fit official and community parents apart and test the difference, because a new official release can collect many children within days.

Last, we tested the code on simulated networks with chosen values of a and beta, with beta below, at and above one. It found both again in {{planted_passed}} of {{planted_runs}} runs.

**What we found.**

![The kernel of each family and of the four together, on the three versions](kernel_families_pi_k.png)

Speed is measured against a model with one child, on logarithmic axes. Filled dots count all parents, open dots community parents. Solid lines are the fits, the dotted line is strict proportion, small grey circles are thin classes, and the diamond stands for childless models.

Pooled, beta is {{beta_no_swarm}} [{{beta_lo_no_swarm}}, {{beta_hi_no_swarm}}] on `no_swarm`. On `full` it is {{beta_full}} and on `quant_collapsed` {{beta_quant_collapsed}}; both intervals include one. So the data are consistent with growth in proportion: ten times the children, about ten times the new ones. Apart from Gemma on `quant_collapsed`, with {{gemma_beta_quant_collapsed}}, each family alone is consistent with one too, on every version.

Official parents behave differently. On `no_swarm` their beta is {{official_beta_no_swarm}}, against {{community_beta_no_swarm}} for community parents (p = {{official_p_no_swarm}}). The test finds a difference on all three versions.

The base models have fewer links, so their intervals are wide, and on `no_swarm` all four include one. Their beta lies between {{base_beta_min_no_swarm}} and {{base_beta_max_no_swarm}}. The widest interval, for Gemma-2-9B, runs from {{gemma_base_lo_no_swarm}} to {{gemma_base_hi_no_swarm}}. A joint test finds no difference between the four on `full` and `no_swarm`. It finds one on `quant_collapsed`, where Qwen2.5-7B and Gemma-2-9B also differ from one.

**What changed our mind.**

**The low exponent of the pilot.** Our first fit was a pilot on Qwen alone, with every number of children. On `full` it gave beta {{pilot_beta}}: popularity would help less than in proportion. Then we counted the parents behind each class. Above {{qwen_cut_full}} children, each class held only {{thin_parents_min}} to {{thin_parents_max}} different parents, yet these classes held {{thin_share_full}} of all new children. So a few hubs, some fed by the automated uploads, had a large weight. With the cut, the same data give {{qwen_beta_full}} [{{qwen_lo_full}}, {{qwen_hi_full}}].

Better intervals alone would not have saved us. Without the cut, the bootstrap gives {{qwen_all_beta_full}} [{{qwen_all_lo_full}}, {{qwen_all_hi_full}}], still below one. We made this change only after we had seen the pilot number.

**What this does not show.** The result holds below the cut, not for the largest hubs. On `quant_collapsed` the fit uses only {{use_share_quant_collapsed}} of the links. With every number of children, the pooled beta is {{all_beta_no_swarm}} on `no_swarm`, but {{all_beta_full}} on `full` and {{all_beta_quant_collapsed}} on `quant_collapsed`. Both differ from one. Another choice also moves the pooled beta on `no_swarm` by more than a little. Without merge models (built from several parents) as new children it is {{merges_beta_no_swarm}}, still consistent with one.

The smooth curve also misses the first step. On `no_swarm` a model with two children gains new ones {{pi_two_no_swarm}} times as fast as a model with one, where strict proportion would give two. On `quant_collapsed` the value is {{pi_two_quant_collapsed}}, so this detail depends on how copies are counted.

A kernel by number of children alone cannot tell popularity apart from age or fitness. In the simulated networks each child chooses on its own, so that test does not check the width of the intervals.

## Step three: Is it really popularity?

**What we asked.** A rising kernel does not have to mean that popularity draws children. Popular models may simply be older, or better. We asked whether the rise stays when we take out age, and then the differences between models.

**What we did, and why.** First, age. We put each model's waiting time into five age classes, from under 30 days to over 365 days. Then we fit one beta that compares only models of the same age class. To see what chance would give, we also shuffle. Each new child goes at random to a model of the same age class and month, whatever its number of children. If age and month alone made the kernel rise, the shuffled data would rise too.

Second, the model itself. We give every model its own factor. Then each model is compared only with itself, at times when it had few children and times when it had more. We call this the within-model value. It is biased: even on simulated networks built with beta one, it does not give one. So we do not read it as an exponent. We read it by comparing it with the same value on simulated networks that have popularity, with and without fitness.

**What we found.** Within the age classes, beta on `no_swarm` is {{age_beta_no_swarm}} [{{age_lo_no_swarm}}, {{age_hi_no_swarm}}]. The shuffled data give only values from {{shuffle_lo_no_swarm}} to {{shuffle_hi_no_swarm}}. On `full` beta is {{age_beta_full}} and on `quant_collapsed` {{age_beta_quant_collapsed}}. So the rise does not come from age and month alone.

The within-model value is {{fe_no_swarm}} on `no_swarm`, {{fe_full}} on `full` and {{fe_quant_collapsed}} on `quant_collapsed`. On `no_swarm`, simulated networks without fitness give {{fe_sim_none}}, the lowest value the fit allows. Those with fitness give {{fe_sim_fit}} on average. On every version the real value is above all networks without fitness. On `no_swarm` it also lies inside the range of the networks with fitness. On the other two it lies below all of them.

**What changed our mind.** We read the kernel as growth in proportion. Once age is in the picture, beta is above one on all three versions. So "in proportion" describes the kernel by number of children alone, not the kernel among models of the same age.

**What this does not show.** The shuffle only shows that age and month alone do not make the rise. It says nothing about fitness. The age classes are wide, so some effect of age can remain inside a class. The within-model value is a number to compare, not an exponent.

## Step four: Do some models attract more than their popularity explains?

**What we asked.** Two models with the same number of children may not be equally attractive. Do models differ more than popularity and chance explain? And does the difference tell us who gains children later?

**What we did, and why.** For each model we count the children that it gained. We also count how many the kernel alone expects for it. We divide the first by the second, and compare only models of the same family that appeared in the same month. We call this ratio eta. An eta of two means twice as many children as popularity explains. The calculation never sees whether a model is official.

We then run two tests. The first asks how much the counts of children scatter between models beyond what the kernel expects. We call this extra scatter phi, and zero means none. The second is a hold-out test. We compute eta from the months before May 2026 only. Then we ask whether it forecasts the children of the later months better than popularity alone. We judge it on later children because a fitness that is fitted and judged on the same children always looks good.

Each test has a threshold that comes from simulated networks. The hold-out test must also beat nearly all of 200 shuffles, in which eta moves at random between models of the same family and month. If only one of the two tests says yes, the answer is "undetermined".

We wrote this rule into code before the first real fitness run. Fitness without popularity can look much like popularity, so we had to fix beforehand what would count as which. We also compare eta with downloads, model size and the official publisher. Downloads are not our measure of fitness, because they are a result of the same popularity.

**What we found.** On `no_swarm`, phi is {{phi_no_swarm}}. The largest phi of the simulated networks without fitness is {{phi_null_no_swarm}}. In the later months eta improves the score of the forecast by {{gain_no_swarm}} per new child (a higher score means a better forecast). Nearly all shuffles stay below {{shuffle_no_swarm}}.

Both tests say yes on all three versions, and the rule reads popularity beside fitness. So on `full`, `no_swarm` and `quant_collapsed` its answer is popularity and fitness. Step six shows why we do not stop there.

We give eta model by model only for models with at least 10 children. On `no_swarm` they receive {{hit_share_no_swarm}} of all new children. There, eta rises with downloads per day (rank correlation {{rho_downloads}}, where zero means no relation). It falls with model size ({{rho_size}}), and it is a little higher for official models ({{rho_official}}).

**What changed our mind.**

**The fitness rule was changed twice.** We checked the rule on simulated networks where we had built in the answer. The first version failed: it {{rule_one}} runs correctly. Every miss read popularity with fitness as popularity alone. We changed several things. One change made the check easier to pass, and another was chosen when we already knew beta on the real network.

The second version still failed: it {{rule_two}} runs correctly. We then made the rule say "undetermined" when its two tests disagree, and no longer counted such a run as a miss. We designed this after we had seen the missed runs. So we tested the third version on new random runs. It passed, with {{rule_right}} right, {{rule_undetermined}} undetermined and none wrong. All of this came before the first real fitness run. In no failed run did the rule claim popularity or fitness that was not there.

**What this does not show.** The rule was not written blind. Before it was fixed, an early trial had looked at phi and the forecast gain on the real network. The thresholds came only from simulated networks. We also knew the kernel results, so only the question of fitness was still open.

In the simulated networks each child chooses on its own. Real accounts often upload many children at once, which the thresholds do not allow for. The link between eta and downloads says little about why, since both follow popularity. The rule is made for the four families together, so it gives no answer for a single family or base model.
