# Popularity or fitness? How models on Hugging Face gain children

## The answer in short

Our answer is this: **popularity is needed to explain the growth but is not enough; something else is at work, fitness or aging, and we cannot separate the two; no simple growth model we tried reproduces the network.** In one line, it is popularity, plus fitness or aging that we cannot separate. We wrote that line down before we ran the test that decides whether it applies. Popularity means the children that a model already has. Fitness means something about the model itself. Aging means that older models gain children more slowly. "Needed" is said of the models we tested: growth models, which are rules that grow a simulated network. Those without popularity grow almost no hubs and miss the real network on all five statistics that we compare. Popularity alone misses all five too, but it grows hubs and comes close to the real share of models without children.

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

**What we asked.** Before we measure anything, we must say what counts as one model choosing another.

**What we did, and why.** A new child is one link from a parent to a child, dated by the day the child was uploaded. A merge model is built from several parents, so it adds one link to each of them. We study the four families together. We read only the frozen data files of the project and never go back to the Hub for a newer state. A new snapshot would change the numbers each time.

We count links from July 2023 to the end of October 2026, in each of the three versions. `no_swarm` is our headline, because a swarm is the decision of one person and not of many separate builders. `full` shows what happens when we keep the swarms. `quant_collapsed` is there because some accounts publish compressed copies of other people's models in large numbers. Those copies could look like many separate choices.

We also need to know from when a parent could be chosen. Some parents still have no upload date, or a date after their first child. Such a parent counts from the moment its first child arrives, and we do not count that child. Otherwise each of these parents would seem to have been chosen while it had no children.

The four base models came out at different times. So we compare each of them over its first 25 months only.

The official parents come from a fixed list: a model of one of the four families, uploaded by that family's own publisher. The rule does not look at downloads, likes or numbers of children. We froze the list after early trial fits that had used the same rule, and we did not change it.

For later steps we needed more than the frozen files hold: downloads of all time, model sizes and some missing upload dates. We fetched these once from the Hub and froze them too.

**What we found.** Taken together, the four families have {{models_no_swarm}} models and {{links_no_swarm}} links on `no_swarm`, and {{models_full}} models and {{links_full}} links on `full`. The official list holds {{official_no_swarm}} models.

**What changed our mind.**

**Model sizes read wrongly.** Where a model's files gave no size, we read it from the name. A name like llama_3_1_8B means Llama 3.1 with eight billion parameters, but we first read it as 1.8 billion. We fixed the rule and rebuilt the size table. The fix then misread some names where the underscore really is a decimal point, so we rebuilt the table again. Both rebuilds came before any fitness result used the sizes.

**What this does not show.** We have one snapshot of the Hub. Models that were deleted before it are missing, and their links with them. The date of a link is the upload of the child, not the moment when somebody named the base.

## Step two: Do models with many children gain new ones faster?

**What we asked.** Does a new child more often pick a parent that already has many children, and how much more often?

**What we did, and why.** For each new child we count the children its parent had at that moment. We also add up the time that models spent at each number of children, childless models included. New children divided by this waiting time gives the kernel. Each calendar month gets its own level, so a busy month does not look like a stronger kernel. Then we fit one smooth curve, (k + a) to the power beta, choosing a and beta to make the observed counts as likely as possible. The number a, the offset, lets a childless model gain its first child.

We avoided two shortcuts. One is to read beta as the slope of a line through the points on a log-log plot. The last points rest on a few hubs, but the line would trust them as much as the others. The other is to count a parent's children only at the start of a month. A popular model can gain many within one month, and all would count as choices of a smaller model. As a check, this second shortcut gives beta {{start_beta_no_swarm}} on `no_swarm`, with the whole interval above one. We would have reported "more than in proportion".

A class (a range of k) with fewer than {{min_parents_no_swarm}} different parents is thin. The fit stops before the thin classes, at the cut. On `no_swarm` the cut is at {{cut_no_swarm}} children, and the fit uses {{use_share_no_swarm}} of the links.

Links are not independent, because one account may upload a long series of adapters. So we draw whole parents and uploaders at random and repeat the fit {{boots_no_swarm}} times. The middle 95% of the results is the interval (a bootstrap). The test of whether beta is one gets the same correction. A naive test, which treats each child as independent, gives p = {{p_naive_no_swarm}} and would say that beta is not one. The corrected test gives p = {{p_no_swarm}}.

We also fit official and community parents apart and test the difference, because a new official release can collect many children within days.

Last, we tested the code on simulated networks with chosen values of a and beta, with beta below, at and above one. It found both again in {{planted_passed}} of {{planted_runs}} runs.

**What we found.**

![The kernel of each family and of the four together, on the three versions](kernel_families_pi_k.png)

Speed is relative to a model with one child, on logarithmic axes. Filled dots: all parents; open dots: community parents. Solid lines are fits, the dotted line strict proportion, grey circles thin classes, the diamond childless models.

Pooled, beta is {{beta_no_swarm}} [{{beta_lo_no_swarm}}, {{beta_hi_no_swarm}}] on `no_swarm`. On `full` it is {{beta_full}} and on `quant_collapsed` {{beta_quant_collapsed}}; both intervals include one. So the data are consistent with growth in proportion. Apart from Gemma on `quant_collapsed`, with {{gemma_beta_quant_collapsed}}, each family alone is consistent with one too, on every version.

Official parents behave differently. On `no_swarm` their beta is {{official_beta_no_swarm}}, against {{community_beta_no_swarm}} for community parents (p = {{official_p_no_swarm}}). The test finds a difference on all three versions.

The base models have fewer links, so their intervals are wide, and on `no_swarm` all four include one. Their beta lies between {{base_beta_min_no_swarm}} and {{base_beta_max_no_swarm}}. The widest interval, for Gemma-2-9B, runs from {{gemma_base_lo_no_swarm}} to {{gemma_base_hi_no_swarm}}. A joint test finds no difference in beta between the four on `full` and `no_swarm`, although their offsets a differ narrowly there. It finds one on `quant_collapsed`, where Qwen2.5-7B and Gemma-2-9B also differ from one.

**What changed our mind.**

**The low exponent of the pilot.** Our first fit was a pilot on Qwen alone, with every number of children. On `full` it gave beta {{pilot_beta}}: popularity would help less than in proportion. Then we counted the parents behind each class. Above {{qwen_cut_full}} children, each class held only {{thin_parents_min}} to {{thin_parents_max}} different parents, yet these classes held {{thin_share_full}} of Qwen's new children. So a few hubs, some fed by the automated uploads, had a large weight. With the cut, the same data give {{qwen_beta_full}} [{{qwen_lo_full}}, {{qwen_hi_full}}].

Better intervals alone would not have saved us. Without the cut, the bootstrap gives {{qwen_all_beta_full}} [{{qwen_all_lo_full}}, {{qwen_all_hi_full}}], still below one. We made this change only after we had seen the pilot number.

**What this does not show.** The result holds below the cut, not for the largest hubs. On `quant_collapsed` the fit uses only {{use_share_quant_collapsed}} of the links. With every number of children, the pooled beta is {{all_beta_no_swarm}} on `no_swarm`, but {{all_beta_full}} on `full` and {{all_beta_quant_collapsed}} on `quant_collapsed`. Both differ from one. Another choice also moves the pooled beta on `no_swarm` by more than a little. Without merge models (built from several parents) as new children it is {{merges_beta_no_swarm}}, still consistent with one.

The smooth curve also misses the first step. On `no_swarm` a model with two children gains new ones {{pi_two_no_swarm}} times as fast as a model with one, where strict proportion would give two. On `quant_collapsed` the value is {{pi_two_quant_collapsed}}, so this detail depends on how copies are counted.

A kernel by number of children alone cannot tell popularity apart from age or fitness. In the simulated networks each child chooses on its own, so that test does not check the width of the intervals.

## Step three: Is it really popularity?

**What we asked.** A rising kernel does not have to mean that popularity draws children. Popular models may simply be older, or better. We asked whether the rise stays when we take out age, and then the differences between models.

**What we did, and why.** First, age. We put each model's waiting time into five age bins (ranges of age), from under 30 days to over 365 days. Then we fit one beta that compares only models of the same age bin. To see what chance would give, we also shuffle. Each new child goes at random to a model of the same age bin and month, whatever its number of children. If age and month alone made the kernel rise, the shuffled data would rise too.

Second, the model itself. We give every model its own factor. Then each model is compared only with itself, at times when it had few children and times when it had more. We call this the within-model value. It is biased: even on simulated networks built with beta one, it does not give one. So we only compare it with the same value on simulated networks that have popularity, with and without fitness.

**What we found.** Within the age bins, beta on `no_swarm` is {{age_beta_no_swarm}} [{{age_lo_no_swarm}}, {{age_hi_no_swarm}}]. The shuffled data give only values from {{shuffle_lo_no_swarm}} to {{shuffle_hi_no_swarm}}. On `full` beta is {{age_beta_full}} and on `quant_collapsed` {{age_beta_quant_collapsed}}. So the rise does not come from age and month alone.

The within-model value is {{fe_no_swarm}} on `no_swarm`, {{fe_full}} on `full` and {{fe_quant_collapsed}} on `quant_collapsed`. On `no_swarm`, simulated networks without fitness give {{fe_sim_none}}, the lowest value the fit allows. Those with fitness give {{fe_sim_fit}} on average. On every version the real value is above all networks without fitness. On `no_swarm` it also lies inside the range of the networks with fitness. On the other two it lies below all of them.

**What changed our mind.** We read the kernel as growth in proportion. Once age is in the picture, beta is above one on all three versions. So "in proportion" describes the kernel by number of children alone, not the kernel among models of the same age.

**What this does not show.** The shuffle only shows that age and month alone do not make the rise. It says nothing about fitness. The age bins are wide, so some effect of age can remain inside a bin. The within-model value is a number to compare, not an exponent.

## Step four: Do some models attract more than their popularity explains?

**What we asked.** Two models with the same number of children may not be equally attractive. Do models differ more than popularity and chance explain? And does the difference tell us who gains children later?

**What we did, and why.** For each model we count the children that it gained. We also count how many the kernel alone expects for it. We divide the first by the second, and compare only models of the same family that appeared in the same month. We call this ratio eta. An eta of two means twice as many children as popularity explains. The calculation never sees whether a model is official.

We then run two tests. The first asks how much the counts of children scatter between models beyond what the kernel expects. We call this extra scatter phi, and zero means none. The second is a hold-out test. We compute eta from the months before May 2026 only. Then we ask whether it forecasts the children of the later months better than popularity alone. We judge it on later children because a fitness that is fitted and judged on the same children always looks good.

Each test has a threshold that comes from simulated networks. The hold-out test must also beat nearly all of 200 shuffles, in which eta moves at random between models of the same family and month. If only one of the two tests says yes, the answer is "undetermined".

We wrote this rule into code before the first real fitness run. Fitness without popularity can look much like popularity, so we had to fix beforehand what would count as which. We also compare eta with downloads, model size and the official publisher. Downloads are not our measure of fitness, because they may themselves follow from popularity.

**What we found.** On `no_swarm`, phi is {{phi_no_swarm}}. Its threshold, taken from simulated networks without fitness, is {{phi_limit}}. In the later months eta improves the score of the forecast by {{gain_no_swarm}} per new child (a higher score means a better forecast). Nearly all shuffles stay below {{shuffle_no_swarm}}.

Both tests say yes on all three versions, and the rule reads popularity beside fitness. So on `full`, `no_swarm` and `quant_collapsed` its answer is popularity and fitness. This is the answer of the rule, not yet ours, because the rule does not look at age.

We give eta model by model only for models with at least 10 children. On `no_swarm` they receive {{hit_share_no_swarm}} of all new children. There, eta rises with downloads per day since upload (rank correlation {{rho_downloads}}, where zero means no relation). It falls with model size ({{rho_size}}), and it is a little higher for official models ({{rho_official}}).

**What changed our mind.**

**The fitness rule was changed twice.** We checked the rule on simulated networks where we had built in the answer. The first version failed: it {{rule_one}} runs correctly. Every miss read popularity with fitness as popularity alone. We changed several things. One change made the check easier to pass, and another was chosen when we already knew beta on the real network.

The second version still failed: it {{rule_two}} runs correctly. We then made the rule say "undetermined" when its two tests disagree, and no longer counted such a run as a miss. We designed this after we had seen the missed runs. So we tested the third version on new random runs. It passed, with {{rule_right}} right, {{rule_undetermined}} undetermined and none wrong. All of this came before the first real fitness run. In no failed run did the rule claim popularity or fitness that was not there.

**What this does not show.** The rule was not written blind. Before it was fixed, an early trial had looked at phi and the forecast gain on the real network. The thresholds came only from simulated networks. We also knew the kernel results, so only the question of fitness was still open.

In the simulated networks each child chooses on its own. Real accounts often upload many children at once, which the thresholds do not allow for. The link between eta and downloads says little about why, since both may follow from popularity. The rule is made for the four families together, so it gives no answer for a single family or base model.

## Step five: Do older models gain children more slowly?

**What we asked.** Does a model gain new children more slowly as it gets older, beyond what its number of children explains? We call this aging.

**What we did, and why.** Counting the new children of young models would not answer this. Many models are young, so even random choices would often go to young models. As in step two, we therefore set new children against waiting time, now for each age and number of children.

We fit the kernel and an age curve together. The curve has one value for each of 12 age bins, from the first day to over two years. Each value tells how fast a model of that age gains children, compared with a model that is 30 to 60 days old, our reference.

Such a curve can fall even where nothing ages, as it does in a network with fitness and no popularity. So we grow simulated networks without aging, 20 of each kind, and fit the same curve to them. We claim aging for an age bin only where the real curve lies below nearly all networks of every kind. We test only bins older than the reference.

**What we found.**

![The age curve on the three versions, with simulated networks without aging](aging_curve.png)

Black: the real network (parents with an upload date); dashed orange: all parents, same claims. Coloured bands: networks without aging, grown by random choice (`M0`), popularity (`M1`), popularity and fitness (`M2_measured`) or fitness alone (`gamma`). Top row: beta fitted; bottom row: beta held at one. Bars mark the claimed ages.

With beta free, we claim aging {{span_joint_no_swarm}}, on all three versions. On `no_swarm` the fitted beta is then {{aging_beta_no_swarm}}, higher than in step two. Take the speed of a model at the reference age as one. A model of 60 to 90 days then has speed {{value_sixty}}, and one older than 730 days {{value_two_years}}.

With beta held at one, much less is left. We then claim aging {{span_fixed_full}} on `full` and `quant_collapsed`, and {{span_fixed_no_swarm}} on `no_swarm`.

The youngest bins stand far above the rest. The first days also hold the children that an uploader adds at launch, and we claim nothing there.

**What changed our mind.**

**The aging check failed first.** Before we trusted the curve, we built a known curve into simulated networks and asked our code to find it. The first run failed, mostly at the youngest ages. We found two reasons. Our simulator looked up ages only at the start of each time step, which concerns simulated networks alone. And we set one level per month, while uploads come in bursts. This touches the real curve too: a fit with one level per day moves it by at most {{month_shift}}. We kept the curve as it was.

After the failure, on 13 December, we changed the pass rule in two ways. It now counts misses and allows about as many as chance would give, because the old rule could fail a correct method by chance. It also compares with what our method returns on the built-in curve without noise, not with that curve itself. With the old target the check still fails. A first version of the real curve had been computed by then. We then ran the simulator with much finer time steps, and the check passed. Of {{tol_checks}} checked values, {{tol_misses}} missed by more than we allow.

**What this does not show.** The curve says that older models gain children more slowly. It does not say why. It covers models up to the cut of the kernel. Of the new children of parents with an upload date, these receive {{hit_share_aging_no_swarm}} on `no_swarm`, {{hit_share_aging_full}} on `full` and {{hit_share_aging_quant_collapsed}} on `quant_collapsed`. So it says nothing about the largest hubs. On `quant_collapsed`, one claimed bin in each fit passes by less than the error that our check found there. {{upper_not_below}}, the upper end of the real interval is not below the closest simulated networks. There the claim rests on the best value alone; [aging.md](aging.md) lists these bins.

## Step six: Fitness, or only aging?

**What we asked.** Step four found fitness, and step five found aging. Would our fitness rule read aging as fitness?

**What we did, and why.** We had checked the rule only on networks that do not age. So we grew simulated networks with popularity and the measured age curve, and no fitness at all. We ran the unchanged rule on them. Before the run we wrote down the sentence that we would give if the rule read fitness there: popularity, plus fitness or aging that we cannot separate. Writing it first kept us from choosing kinder words after we had seen the result.

We could have changed the rule to allow for age and reported its new answer. A rule changed at this point would not be a fair test, because we already knew its first answer. We do show a second reading with age in the kernel, but we give it no verdict.

**What we found.** The rule read fitness in {{aging_called}} of the {{aging_networks}} networks without fitness. The other {{nofit_undetermined}} came out undetermined. Each version has {{nets_per_version}} of these networks. The rule read fitness in {{called_full}} on `full`, {{called_no_swarm}} on `no_swarm` and {{called_quant_collapsed}} on `quant_collapsed`.

In the second reading, age is part of the kernel when we measure phi and the gain. On `no_swarm` phi is then {{aged_phi}}, against at most {{aged_phi_null}} in simulated networks without fitness. On all three versions, with beta free or at one, phi and the gain stay above those of such networks. This is consistent with differences between models that age does not explain. But the second reading has no verdict, and it does not change our sentence.

**What changed our mind.**

**Aging read as fitness.** Step four alone says popularity and fitness. This test showed that the rule gives the same answer for networks that only age. So we cannot claim fitness from that answer, and our main sentence says "fitness or aging".

**What this does not show.** The test does not show that the real network has no fitness. It also does not show that aging produces the real phi. The simulated networks are far from the real one there. On `no_swarm` their phi averages {{sim_phi}}, against {{phi_no_swarm}}, and it is higher on the other versions too. Their aging is the same for every number of children. So we have not tested aging that differs between small and large models. They were grown with coarser time steps than in the check of step five, and we did not run them again. Networks grown from our fitted curves also fail to give back the measured beta, in {{beta_miss}} of {{beta_compare}} comparisons.

## Step seven: Do the same models stay on top?

**What we asked.** If popularity alone ruled, today's leaders would mostly stay leaders. Do they?

**What we did, and why.** For each month we list the top 20 models by new children in that month. We count which share of the list was there the month before. We do the same on simulated networks without aging. We rank by the new children of the month, because a list by all children so far barely changes, even when children choose at random.

**What we found.**

![How much of the monthly top 20 stays from one month to the next](hub_turnover.png)

The top row ranks by the new children of the month, the bottom row by all children so far. Black is the real network.

On `no_swarm` the typical (median) share that stays is {{overlap_real}}. With popularity alone it is {{overlap_pop}}, and with fitness alone {{overlap_fit}}. Popularity together with fitness gives the same as popularity alone. So on all three versions the real list changes faster than popularity alone gives, and more slowly than fitness alone gives.

In the last 12 months on `no_swarm`, models younger than 90 days got {{young_real}} of the new children. With popularity alone they would get {{young_pop}}. Early models still end with more children. The rank correlation between upload month and final number of children is {{month_rho}}, where a negative value means that later models have fewer. With popularity alone this link is far stronger, at {{month_rho_pop}}.

Unsloth is one account, and many of its models are compressed copies of popular models. Its models are the parent in {{unsloth_share}} of the links on `full`. We compared the top 20 by all children on `full` and on `quant_collapsed`, where copies are merged. The two lists share {{top_both}} models. The first has {{top_only_full}} that the second lacks, and the second {{top_only_quant}} that the first lacks.

We also compared the step from Llama 3 to Llama 3.1, and from Qwen 2 to Qwen 2.5, with what popularity and age predict. On `no_swarm` all four intervals include zero, so we claim no shift there. On the other versions some do not.

**What changed our mind.** Nothing in this step changed our mind.

**What this does not show.** These are descriptions, with no verdict of their own. None of the simulated networks here ages, so we cannot say how much aging adds to the turnover.

## Step eight: Which growth model grows a network like the real one?

**What we asked.** Can the pieces of the steps before together build the network that we see? And which pieces are needed?

**What we did, and why.** We built a ladder of growth models, from simple to rich, each answering a question.

- Choosing a parent at random (M0): is popularity needed at all?
- Popularity alone (M1), with beta one: is popularity enough?
- Steeper popularity (M1'), with the measured beta: does that close the gap?
- Popularity and fitness (M2): does fitness help?
- Popularity, fitness and aging (M3): does aging help as well?
- Popularity and aging, fitted together as in step five (the joint fit): can aging do without fitness?
- Fitness alone (`gamma`): what do differences between models do without popularity?

Which parent a new model picks is drawn at random, and so is its fitness, from the measured spread. We grow 100 networks per growth model and version, with values from the steps before. We did not adjust a value until a network looked right. A good match would then show nothing.

We compare five statistics that no value was fitted to:

- the shape of the child counts: how many models have at least one, two or ten children, and so on;
- the share of models without children;
- the share of all links that go to the ten models with the most children;
- the share of the monthly top 20 that stays, as in step seven;
- the depth of the family trees: the average number of steps from a model up to a model without a parent.

A growth model fails a statistic when the real value lies outside the middle 95% of its simulated networks. For the shape, it fails when the real curve is farther from its typical curve than 95% of its own networks are. We fixed these rules in code before we scored any network with aging. We do not merge the five into one score, because that would hide where a model fails.

**What we found.** The table counts the fails of each growth model, out of five.

| growth model | `full` | `no_swarm` | `quant_collapsed` |
|---|---|---|---|
| Choosing at random (M0) | {{lad_random_full}} | {{lad_random_no_swarm}} | {{lad_random_quant_collapsed}} |
| Popularity alone (M1) | {{lad_pop_full}} | {{lad_pop_no_swarm}} | {{lad_pop_quant_collapsed}} |
| Steeper popularity (M1') | {{lad_steep_full}} | {{lad_steep_no_swarm}} | {{lad_steep_quant_collapsed}} |
| Popularity and fitness (M2) | {{lad_fit_full}} | {{lad_fit_no_swarm}} | {{lad_fit_quant_collapsed}} |
| Popularity, fitness and aging (M3) | {{lad_aged_full}} | {{lad_aged_no_swarm}} | {{lad_aged_quant_collapsed}} |
| Popularity and aging (joint fit) | {{lad_joint_full}} | {{lad_joint_no_swarm}} | {{lad_joint_quant_collapsed}} |
| Fitness alone (`gamma`) | {{lad_gamma_full}} | {{lad_gamma_no_swarm}} | {{lad_gamma_quant_collapsed}} |

An eighth model, added after the first score with a steeper beta, fails {{lad_upper_full}}, {{lad_upper_no_swarm}} and {{lad_upper_quant_collapsed}}; no verdict uses it.

![The five statistics of every growth model, next to the real network](ladder_stats.png)

One column per version, one row per statistic. Dot and bar: a growth model's typical value and middle 95%. Black line: the real network; in the top row, its distance from that model's typical curve.

Take the share of links that go to the ten largest hubs, on `no_swarm`. In the real network it is {{top_real}}. Choosing at random gives {{top_random}}, fitness alone {{top_gamma}}, popularity alone {{top_pop}}. The richer models also give too much.

The headline follows:

- Popularity is needed, on three grounds. Only growth models with popularity grow large hubs. Popularity alone also comes close to the share of models without children: on `no_swarm` {{leaf_pop}}, against {{leaf_real}} in the real network, {{leaf_random}} with random choice and {{leaf_gamma}} with fitness alone. It still just fails on this share, but on every version it is closer than those two. And only growth models with popularity pass any statistic at all.
- Popularity is not enough. Popularity alone also fails all five, and every model with popularity gives the ten largest hubs too large a share.
- No growth model that we tried reproduces the network.

**A weak side result.** Before we scored a network with aging, we also fixed how to compare the joint fit with popularity, fitness and aging. The one that comes closer to the real value on at least three statistics, on all three versions, wins. The joint fit wins, weakly, with {{wins_full}}, {{wins_no_swarm}} and {{wins_quant_collapsed}} of five. On `no_swarm` it has just the three it needs. One of them, on the monthly top 20, held in only {{redraw}} of redraws of the simulated networks. We added this redraw after seeing the scores; it changes no verdict.

**What changed our mind.**

**Two errors after the first score.** We had read the scores when a review of our code found two errors. First, popularity alone and popularity with fitness grow with beta one. But they used the offset a that had been fitted together with a free beta. a and beta move together, so that pair was not a fit of anything. Second, in a forecast test (step nine), old and new models had their fitness on two different scales.

We corrected both and grew the affected networks again. The rule, the statistics and the random seeds stayed. A third, smaller change: ties in the real monthly top 20 are now ordered as in the grown networks. For models not grown again, this changed one outcome of step nine, in favour of the joint fit. Before the correction, popularity alone failed {{before_full}}, {{before_no_swarm}} and {{before_quant_collapsed}} of five. Now it fails all five on every version. It lost the only statistic that it had passed, the depth of the trees. In this table, the counts of popularity with fitness did not change, and neither model of the side result was grown again. The old values are kept in [before_correction.csv](before_correction.csv).

**What this does not show.** These are simple rules. Their failures say that something is missing, not what it is. "Needed" does not rest on the number of fails, where popularity alone is no better than random choice. And for the share of the ten largest hubs, popularity alone is even farther from the real value than random choice: it overshoots where random choice falls short.

## Step nine: Do the growth models work on data they did not see?

**What we asked.** A growth model could look good only because its values come from the network that it is compared with. Does it still work on links that played no part in its values?

**What we did, and why.** We use two tests, with the five statistics and the fail rule of step eight.

- **One family left out.** We measure the values on three families and grow the fourth from its own arrivals. Each family is left out once, which gives 20 comparisons per growth model and version.
- **12 months ahead.** We measure all values again on the links before 1 November 2025. From that date we grow the network forward for 12 months, on the real arrivals. Then we compare only what came after. We fixed the date before we ran any forecast.

This forecast is not a prediction of the future of the Hub, because the arrivals come from the data. We did not split the links at random: later links would then help to predict earlier ones.

In a forecast, a model that already exists keeps the fitness that its earlier links show, and a new model draws one at random. Both must be on one scale, which was our second error. So after the correction, the two growth models with fitness had to pass a check first. We grew simulated networks with each of them and known values. We treated each such network like the real one: fit before the date, forecast, compare. A correct method should fail on them no more often than the refit of the values alone makes it fail. We measured that with popularity alone and with the joint fit, which have no fitness. This set a limit of {{check_limit}} fails in {{check_trials}} comparisons. The share of the ten largest hubs also had to come out right on average. We fixed both conditions before we ran the check.

**What we found.** The table counts fails: of 20 comparisons with a family left out, and of five in the forecast.

| growth model | left out, `full` | left out, `no_swarm` | left out, `quant_collapsed` | ahead, `full` | ahead, `no_swarm` | ahead, `quant_collapsed` |
|---|---|---|---|---|---|---|
| Choosing at random (M0) | {{out_random_full}} | {{out_random_no_swarm}} | {{out_random_quant_collapsed}} | {{ahead_random_full}} | {{ahead_random_no_swarm}} | {{ahead_random_quant_collapsed}} |
| Popularity alone (M1) | {{out_pop_full}} | {{out_pop_no_swarm}} | {{out_pop_quant_collapsed}} | {{ahead_pop_full}} | {{ahead_pop_no_swarm}} | {{ahead_pop_quant_collapsed}} |
| Popularity and fitness (M2) | {{out_fit_full}} | {{out_fit_no_swarm}} | {{out_fit_quant_collapsed}} | none | none | none |
| Popularity, fitness and aging (M3) | {{out_aged_full}} | {{out_aged_no_swarm}} | {{out_aged_quant_collapsed}} | none | none | none |
| Popularity and aging (joint fit) | {{out_joint_full}} | {{out_joint_no_swarm}} | {{out_joint_quant_collapsed}} | {{ahead_joint_full}} | {{ahead_joint_no_swarm}} | {{ahead_joint_quant_collapsed}} |

With a family left out, popularity and fitness fails the fewest on every version, but still at least half of the comparisons. In the forecast, no growth model passes all five statistics.

The two growth models with fitness failed the check, with {{check_fit_first}} and {{check_aged_first}} fails. We had allowed one revision of the method beforehand, tried on new simulated networks. Then popularity and fitness had {{check_fit_second}} fails, one above the limit. The model with aging had {{check_aged_second}}, within the limit. But one of its simulated networks could not be fitted, so the second condition could not be judged. The revision would also have changed this model itself. We did not loosen the limit. So neither model has a forecast.

The check also showed that the joint fit's own simulated networks missed their forecast in {{check_joint}} of {{check_trials}} comparisons, those of popularity alone in {{check_pop}}. So a fail of the joint fit in the forecast is weak evidence.

**What changed our mind.** Because of the second error, we withdrew an earlier forecast for the two growth models with fitness.

**What this does not show.** Neither test asks when models arrive or how many parents they take. The four families share one platform and one period, so they are not four separate tries. For a family, the number of age bins was chosen from counts that include the later months.

## Step ten: Does the tail exponent speak against popularity?

**What we asked.** Count the models with k children. For large k, this count falls about like k to the power of minus alpha. Alpha is the tail exponent. For our network and in earlier work, it is near or below two. Textbook growth by popularity gives more than two. Is this a sign against popularity?

**What we did, and why.** The exponent is a diagnostic only: no growth model is judged by it. To make it a target would be circular: we would tune a model to give the number and then count the match as support. And with about one parent per model, a tail exponent below two cannot go on for ever. The average number of children would then grow without limit.

We fit a power law to the child counts from 5 children on, as Wei et al. did. This way to fit it is {{fit_label}}. Then we grow networks by popularity alone and fit them in the same way.

**What we found.** For the four families:

| tail exponent | `full` | `no_swarm` | `quant_collapsed` |
|---|---|---|---|
| real network | {{alpha_full}} | {{alpha_no_swarm}} | {{alpha_quant_collapsed}} |
| popularity alone, middle 95% | {{alpha_lo_full}} to {{alpha_hi_full}} | {{alpha_lo_no_swarm}} to {{alpha_hi_no_swarm}} | {{alpha_lo_quant_collapsed}} to {{alpha_hi_quant_collapsed}} |

The real value is inside the range on `full` and below it on the other two. So popularity alone already gives exponents near or below two at this size. For the whole network on `full`, we get {{alpha_whole}}, and Wei et al. report {{alpha_wei}}.

We also asked whether links pile up on a few models over time. They do not. On `no_swarm`, the ten models with the most new children in a month took on average {{month_top_first}} of that month's links in 2024, and {{month_top_last}} in the last 12 months. No growth model's range holds the real value of the last 12 months.

**What changed our mind.** The correction of step eight moved one reading in this table and two of single families. Before it, the real exponent on `full` lay below the range of popularity alone. Now it lies inside.

**What this does not show.** A value inside a range is no support for a growth model, and a value outside it is no case against one. If we fit only the hubs, from a higher number of children on, the real value lies below the range of popularity alone on every version.

## What the whole project cannot say

**No full rerun.** A mismatch between two stages could stay unseen. Tests compare many results across stages, but they do not replace a rerun.

**One computer.** On another system we expect the numbers to agree to several digits, not in every digit. We have not checked on the real data that the answer stays the same.

**Bands without parameter uncertainty.** A growth model is grown from single values, so its range shows only the luck of growth. To save time, we cut a planned check at the ends of the interval of beta. A small miss may not be a miss, and we have not tested which fails or votes would change.

**No forecast for the two models with fitness.** They failed the check of step nine. So the test on later links says nothing about fitness and cannot help to separate it from aging.

**The forecast of the joint fit is weak evidence.** Its own simulated networks often miss their forecast (step nine). Its fails are no strong case against popularity with aging, and they cannot support the side result of step eight.

**The offset of M3 is too low.** The model with popularity, fitness and aging takes its offset a from a fit without fitness. On simulated networks with a of {{planted_a}}, that fit {{offset_back}}. New models then get too few first links. We did not correct this, so the fails and the votes of this model may be wrong.

**Fitness and aging cannot be separated.** Our rule reads fitness in networks that only age (step six). So the headline has to say "fitness or aging", and we cannot go further.

**The aging curve stops below the largest hubs.** Depending on the version, it covers from {{hit_share_aging_quant_collapsed}} to {{hit_share_aging_no_swarm}} of the new children of parents with an upload date. Aging among the largest hubs is unknown, and the headline does not speak for them.

**The aging claim depends on the fit.** With beta free, we claim aging {{span_joint_no_swarm}}. With beta held at one, we claim it only {{span_fixed_full}} on two versions, and {{span_fixed_no_swarm}} on `no_swarm`. So quote "older models gain children more slowly" only with the condition that beta is free.

**The tail exponent says little.** Popularity alone already gives values near the real one, and we chose the number of children where the fit starts. The rule that judges the growth models does not use the number, so the headline does not rest on it.

**Observational data.** We watched and changed nothing. So "popularity is needed" means that the data are consistent with it, among the models we tested. Whatever goes along with popularity, such as a good description page, could give the same patterns.

**One snapshot.** Models deleted before our snapshot are missing, with their links, and a parent may have been named long after the upload. We cannot say which way this moves the answer.

**The rule test has its own limits.** The fitness rule was changed after it had failed, and it was tested on networks where each child chooses alone. Real accounts upload in bursts. So its label is less certain than the passed check suggests, and we do not use it alone.

**Some real numbers were seen early.** An early trial looked at the fitness measures of the real network before the fitness rule was fixed. On 10 December, the link shares of the top one and top ten models were printed by accident, for the real network and four networks with aging. Before the rule for the growth models was complete, we knew the turnover of the top 20 and trial scores of three simple models. The list of official publishers was frozen after exploratory fits. As far as we know, none of the numbers named here set a threshold. But one part of the fitness rule was changed when we knew the kernel results (step four), so our rules were not written blind.

**Base models are wide.** Each base model has few links, so its intervals are wide. The four matched base models neither support nor weaken the headline on their own, and no growth model has simulated networks for them.

## How it was run and checked

Every result comes from scripts in `rq2_growth/` that start from the frozen data files, checked by their md5 sum (a fingerprint of a file). `run_all.py` there lists every stage in order and can run it.

Each stage was run and committed on its own, and the whole chain was never run in one go. By the recorded run times, a run from nothing would take about {{hours_all}} hours, or about {{hours_kept}} hours with the simulated networks that we keep.

The real results were computed on one Windows computer. GitHub's macOS and Linux machines ran the quick tests on made-up test data, and they passed. The first such run failed, because the last digits of logarithms and exponentials differ between systems. We repaired the tests. No result and no code of the analysis changed. The tests that compare the committed results with the real data ran only on our computer.

Our code reviews left some small points open on purpose. They are guards for cases that do not occur in the frozen data, wording, tidiness of tests, and a table that calls a shift "detectable but small". None of them is known to change a committed number.
