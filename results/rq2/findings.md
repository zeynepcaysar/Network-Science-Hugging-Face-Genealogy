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
- **Simulated network.** A network that we grow by computer. Models arrive when the real ones did, and each new child picks its parent by a rule that we choose.

## Step one: What counts as a new child?

**What we asked.** Before we measure anything, we must say what counts as one model choosing another. Every later step uses these rules.

**What we did, and why.** A new child is one link from a parent to a child, dated by the day the child was uploaded. A merge model is built from several parents, so it adds one link to each of them. We study the four families together. We read only the frozen data files of the project and never go back to the Hub for a newer state. A new snapshot would change the numbers each time.

We count links from July 2023 to the end of October 2026, in each of the three versions. `no_swarm` is our headline, because a swarm is the decision of one person and not of many separate builders. `full` shows what happens when we keep the swarms. `quant_collapsed` is there because some services make compressed copies of whatever is popular. Those copies could look like many people choosing.

We also need to know from when a parent could be chosen. Some parents still have no upload date, or a date after their first child. Such a parent counts from the moment its first child arrives, and we do not count that child. Otherwise each of these parents would seem to have been chosen while it had no children.

The four base models came out at different times. So we compare each of them over its first 25 months only.

The official parents come from a fixed list: a model of one of the four families, uploaded by that family's own publisher. The rule does not look at downloads, likes or numbers of children. We froze the list after early trial fits that had used the same rule, and we did not change it.

For later steps we needed more than the frozen files hold: downloads of all time, model sizes and some missing upload dates. We fetched these once from the Hub and froze them too.

**What we found.** Taken together, the four families have 316,423 models and 330,916 links on `no_swarm`, and 419,058 models and 433,551 links on `full`. The official list holds 646 models.

**What changed our mind.**

**Model sizes read wrongly.** Where a model's files gave no size, we read it from the name. A name like llama_3_1_8B means Llama 3.1 with eight billion parameters, but we first read it as 1.8 billion. We fixed the rule and rebuilt the size table. The fix then misread some names where the underscore really is a decimal point, so we rebuilt the table again. Both rebuilds came before any fitness result used the sizes.

**What this does not show.** We have one snapshot of the Hub. Models that were deleted before it are missing, and their links with them. The date of a link is the upload of the child, not the moment when somebody named the base.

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

The base models have fewer links, so their intervals are wide, and on `no_swarm` all four include one. Their beta lies between 0.676 and 1.15. The widest interval, for Gemma-2-9B, runs from 0.196 to 2.46. A joint test finds no difference between the four on `full` and `no_swarm`. It finds one on `quant_collapsed`, where Qwen2.5-7B and Gemma-2-9B also differ from one.

**What changed our mind.**

**The low exponent of the pilot.** Our first fit was a pilot on Qwen alone, with every number of children. On `full` it gave beta 0.816: popularity would help less than in proportion. Then we counted the parents behind each class. Above 1,367 children, each class held only 2 to 27 different parents, yet these classes held 43.2% of all new children. So a few hubs, some fed by the automated uploads, had a large weight. With the cut, the same data give 1.02 [0.921, 1.11].

Better intervals alone would not have saved us. Without the cut, the bootstrap gives 0.816 [0.747, 0.99], still below one. We made this change only after we had seen the pilot number.

**What this does not show.** The result holds below the cut, not for the largest hubs. On `quant_collapsed` the fit uses only 67.0% of the links. With every number of children, the pooled beta is 0.994 on `no_swarm`, but 0.884 on `full` and 0.858 on `quant_collapsed`. Both differ from one. Another choice also moves the pooled beta on `no_swarm` by more than a little. Without merge models (built from several parents) as new children it is 1.04, still consistent with one.

The smooth curve also misses the first step. On `no_swarm` a model with two children gains new ones 0.921 times as fast as a model with one, where strict proportion would give two. On `quant_collapsed` the value is 2.4, so this detail depends on how copies are counted.

A kernel by number of children alone cannot tell popularity apart from age or fitness. In the simulated networks each child chooses on its own, so that test does not check the width of the intervals.

## Step three: Is it really popularity?

**What we asked.** A rising kernel does not have to mean that popularity draws children. Popular models may simply be older, or better. We asked whether the rise stays when we take out age, and then the differences between models.

**What we did, and why.** First, age. We put each model's waiting time into five age bins (ranges of age), from under 30 days to over 365 days. Then we fit one beta that compares only models of the same age bin. To see what chance would give, we also shuffle. Each new child goes at random to a model of the same age bin and month, whatever its number of children. If age and month alone made the kernel rise, the shuffled data would rise too.

Second, the model itself. We give every model its own factor. Then each model is compared only with itself, at times when it had few children and times when it had more. We call this the within-model value. It is biased: even on simulated networks built with beta one, it does not give one. So we do not read it as an exponent. We read it by comparing it with the same value on simulated networks that have popularity, with and without fitness.

**What we found.** Within the age classes, beta on `no_swarm` is 1.26 [1.19, 1.33]. The shuffled data give only values from -0.21 to 0.162. On `full` beta is 1.25 and on `quant_collapsed` 1.22. So the rise does not come from age and month alone.

The within-model value is 0.908 on `no_swarm`, 0.683 on `full` and 0.652 on `quant_collapsed`. On `no_swarm`, simulated networks without fitness give -1, the lowest value the fit allows. Those with fitness give 0.949 on average. On every version the real value is above all networks without fitness. On `no_swarm` it also lies inside the range of the networks with fitness. On the other two it lies below all of them.

**What changed our mind.** We read the kernel as growth in proportion. Once age is in the picture, beta is above one on all three versions. So "in proportion" describes the kernel by number of children alone, not the kernel among models of the same age.

**What this does not show.** The shuffle only shows that age and month alone do not make the rise. It says nothing about fitness. The age bins are wide, so some effect of age can remain inside a bin. The within-model value is a number to compare, not an exponent.

## Step four: Do some models attract more than their popularity explains?

**What we asked.** Two models with the same number of children may not be equally attractive. Do models differ more than popularity and chance explain? And does the difference tell us who gains children later?

**What we did, and why.** For each model we count the children that it gained. We also count how many the kernel alone expects for it. We divide the first by the second, and compare only models of the same family that appeared in the same month. We call this ratio eta. An eta of two means twice as many children as popularity explains. The calculation never sees whether a model is official.

We then run two tests. The first asks how much the counts of children scatter between models beyond what the kernel expects. We call this extra scatter phi, and zero means none. The second is a hold-out test. We compute eta from the months before May 2026 only. Then we ask whether it forecasts the children of the later months better than popularity alone. We judge it on later children because a fitness that is fitted and judged on the same children always looks good.

Each test has a threshold that comes from simulated networks. The hold-out test must also beat nearly all of 200 shuffles, in which eta moves at random between models of the same family and month. If only one of the two tests says yes, the answer is "undetermined".

We wrote this rule into code before the first real fitness run. Fitness without popularity can look much like popularity, so we had to fix beforehand what would count as which. We also compare eta with downloads, model size and the official publisher. Downloads are not our measure of fitness, because they are a result of the same popularity.

**What we found.** On `no_swarm`, phi is 0.0503. The largest phi of the simulated networks without fitness is 0.000379. In the later months eta improves the score of the forecast by 0.0738 per new child (a higher score means a better forecast). Nearly all shuffles stay below 0.00481.

Both tests say yes on all three versions, and the rule reads popularity beside fitness. So on `full`, `no_swarm` and `quant_collapsed` its answer is popularity and fitness. Step six shows why we do not stop there.

We give eta model by model only for models with at least 10 children. On `no_swarm` they receive 83.9% of all new children. There, eta rises with downloads per day since upload (rank correlation 0.344, where zero means no relation). It falls with model size (-0.13), and it is a little higher for official models (0.127).

**What changed our mind.**

**The fitness rule was changed twice.** We checked the rule on simulated networks where we had built in the answer. The first version failed: it labelled 46 of 50 runs correctly. Every miss read popularity with fitness as popularity alone. We changed several things. One change made the check easier to pass, and another was chosen when we already knew beta on the real network.

The second version still failed: it labelled 47 of 50 runs correctly. We then made the rule say "undetermined" when its two tests disagree, and no longer counted such a run as a miss. We designed this after we had seen the missed runs. So we tested the third version on new random runs. It passed, with 48 right, 2 undetermined and none wrong. All of this came before the first real fitness run. In no failed run did the rule claim popularity or fitness that was not there.

**What this does not show.** The rule was not written blind. Before it was fixed, an early trial had looked at phi and the forecast gain on the real network. The thresholds came only from simulated networks. We also knew the kernel results, so only the question of fitness was still open.

In the simulated networks each child chooses on its own. Real accounts often upload many children at once, which the thresholds do not allow for. The link between eta and downloads says little about why, since both follow popularity. The rule is made for the four families together, so it gives no answer for a single family or base model.

## Step five: Do older models gain children more slowly?

**What we asked.** Does a model gain new children more slowly as it gets older, beyond what its number of children explains? We call this aging.

**What we did, and why.** Counting the new children of young models would not answer this. At any time most models are young, so even random choices would go mostly to young models. As in step two, we therefore set new children against waiting time, now for each age and number of children.

We fit the kernel and an age curve together. The curve has one value for each of 12 age bins, from the first day to over two years. Each value tells how fast a model of that age gains children, compared with a model that is 30 to 60 days old.

Such a curve can fall even where nothing ages. In a network with fitness and no popularity it falls too. So we grow simulated networks without aging, 20 of each kind, and fit the same curve to them. We claim aging for an age bin only where the real curve lies below nearly all networks of every kind. We test only bins older than 30 to 60 days.

**What we found.**

![The age curve on the three versions, with simulated networks without aging](aging_curve.png)

Black is the real network, counting only parents with an upload date. The dashed orange line counts all parents and leads to the same claims. The coloured bands are the networks without aging. `M0` chooses at random, `M1` has popularity only, `M2_measured` has popularity and fitness, and `gamma` has fitness only. The top row fits beta with the curve, the bottom row holds it at one. Bars at the bottom mark the claimed ages.

With beta free, we claim aging from 60 days on, on all three versions. On `no_swarm` the fitted beta is then 1.31 [1.25, 1.37], higher than in step two. Take the speed of a model aged 30 to 60 days as one. From 60 to 90 days it is 0.594, from 180 to 270 days 0.19, and after 730 days 0.0189.

With beta held at one, much less is left. We then claim aging from 60 to 90 days on `full` and `quant_collapsed`, and in no age bin on `no_swarm`. So the claim depends on letting beta move.

The youngest bins stand far above the rest. The first days also hold the children that an uploader adds at launch, and we claim nothing there.

**What changed our mind.**

**The aging check failed first.** Before we trusted the curve, we built a known curve into simulated networks and asked our code to find it. The first run failed, mostly at the youngest ages. We found two reasons. Our simulator looked up ages only at the start of each time step, which concerns simulated networks alone. And we set one level per month, while uploads come in bursts. This touches the real curve too: a fit with one level per day moves it by at most 6.6%. We kept the curve as it was.

After the failure, on 13 December, we changed the pass rule in two ways. It now counts misses and allows about as many as chance would give, because the old rule could fail a correct method by chance. It also compares with what our method returns on the built-in curve without noise, not with that curve itself. With the old target the check still fails. A first version of the real curve had been computed by then. We then ran the simulator with much finer time steps, and the check passed. Of 423 values, 0 missed by more than we allow, and 0 fell outside their intervals.

**What this does not show.** The curve says that older models gain children more slowly. It does not say why. It covers models up to the cut of the kernel. These receive 86.7% of new children on `no_swarm`, 67.4% on `full` and 66.3% on `quant_collapsed`. So it says nothing about the largest hubs. On `quant_collapsed`, one claimed bin in each fit passes by less than the error that our check found there.

## Step six: Fitness, or only aging?

**What we asked.** Step four found fitness, and step five found aging. Would our fitness rule read aging as fitness?

**What we did, and why.** We had checked the rule only on networks that do not age. So we grew simulated networks with popularity and the measured age curve, and no fitness at all. We ran the unchanged rule on them. Before the run we wrote down the sentence that we would give if the rule read fitness there: popularity, plus fitness or aging that we cannot separate. Writing it first kept us from choosing kinder words after we had seen the result.

We could have changed the rule to allow for age and reported its new answer. A rule changed at this point would not be a fair test, because we already knew its first answer. We do show a second reading with age in the kernel, but we give it no verdict.

**What we found.** The rule read fitness in 28 of the 30 networks without fitness. The other 2 came out undetermined. Each version has 10 of these networks. The rule read fitness in 9 on `full`, 9 on `no_swarm` and 10 on `quant_collapsed`.

In the second reading, age is part of the kernel when we measure phi and the gain. On `no_swarm` phi is then 0.169, against at most 0.00369 in simulated networks without fitness. On all three versions, with beta free or at one, phi and the gain stay above those of such networks. This is consistent with differences between models that age does not explain. But the second reading has no verdict, and it does not change our sentence.

**What changed our mind.**

**Aging read as fitness.** Step four alone says popularity and fitness. This test showed that the rule gives the same answer for networks that only age. So we cannot claim fitness from that answer, and our main sentence says "fitness or aging".

**What this does not show.** The test does not show that the real network has no fitness. It also does not show that aging produces the real phi. The simulated networks are far from the real one there. On `no_swarm` their phi averages 0.28, against 0.0503, and it is higher on the other versions too. Their aging is the same for every number of children. So we have not tested aging that differs between small and large models. They were grown with coarser time steps than in the check of step five, and we did not run them again. Networks grown from our fitted curves also fail to give back the measured beta, in 18 of 27 comparisons.

## Step seven: Do the same models stay on top?

**What we asked.** If popularity alone ruled, today's leaders would mostly stay leaders. Do they?

**What we did, and why.** For each month we list the top 20 models by new children in that month. We count which share of the list was there the month before. We do the same on simulated networks without aging. We rank by the new children of the month, because a list by all children so far barely changes, even when children choose at random.

We also look at who gets the new children, at one publisher of copies and at two new releases.

**What we found.**

![How much of the monthly top 20 stays from one month to the next](hub_turnover.png)

The top row ranks by the new children of the month, the bottom row by all children so far. Black is the real network.

On `no_swarm` the typical (median) share that stays is 0.6. With popularity alone it is 0.9, and with fitness alone 0.15. Popularity together with fitness gives the same as popularity alone. So on all three versions the real list changes faster than popularity alone gives, and more slowly than fitness alone gives.

In the last 12 months, models younger than 90 days got 27.7% of the new children. With popularity alone they would get 1.6%. Early models still end with more children. The rank correlation between upload month and final number of children is -0.12, where a negative value means that later models have fewer. With popularity alone this link is far stronger, at -0.498.

Unsloth is one account, and many of its models are compressed copies of popular models. Its models are the parent in 12.7% of the links on `full`. We compared the top 20 by all children on `full` and on `quant_collapsed`, where copies are merged. The two lists share 17 models. The first has 3 that the second lacks, and the second 3 that the first lacks.

We also compared the step from Llama 3 to Llama 3.1, and from Qwen 2 to Qwen 2.5, with what popularity and age predict. On `no_swarm` all four intervals include zero, so we claim no shift there. On the other versions some do not.

**What changed our mind.** Nothing in this step changed our mind.

**What this does not show.** These are descriptions, with no verdict of their own. None of the simulated networks here ages, so we cannot say how much aging adds to the turnover.

## Where every claim and number comes from

The first table links each claim to what shows it. The second links each number of the text to the file, the row and the column that it is read from, and a test reads every number again from there. A file without a folder stands beside this document in `results/rq2/`. `rq2_growth/findings.py` writes this document from `rq2_growth/findings_template.md`: change the template, not this file.

### Claims

| claim | step | figure or table | script | versions | file |
|---|---|---|---|---|---|
| Popularity is needed to explain the growth among the growth models we tested, and it is not enough: no model reproduces the network. | The answer in short | ladder_table.md | ladder_table.py | full, no_swarm, quant_collapsed | numbers_ladder_table.csv |
| The fitness rule reads fitness in the real network and also in simulated networks that age and have no fitness, so fitness and aging cannot be separated. | The answer in short | aging_rule.md | aging_rule.py, fitness.py | full, no_swarm, quant_collapsed | fitness_full.csv, fitness_no_swarm.csv, fitness_quant_collapsed.csv, numbers_aging_rule.csv |
| The chance of a new child grows about in proportion to the children a model already has. | The answer in short | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| The three versions of the frozen network are counted by the same rules. | Step one | condensation.md | condensation.py | full, no_swarm, quant_collapsed | numbers_condensation.csv |
| The official parents come from a fixed list that rests on the uploader alone. | Step one | pilot_qwen.md | pilot_qwen.py, fitness_outside.py | no_swarm | numbers_fitness_outside.csv |
| Below the cut, the pooled kernel is consistent with growth in proportion, and so is every family but one on one version. | Step two | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| A fit with the degrees of the start of each month would have read as more than proportional. | Step two | kernel_sensitivity_start_of_month.png | kernel_sensitivity.py | no_swarm | kernel_sensitivity.csv |
| The estimator finds planted values again on simulated networks in which every child chooses on its own. | Step two | kernel_recovery.md | kernel_recovery.py | full, no_swarm, quant_collapsed | numbers_kernel_recovery.csv |
| Official parents have a weaker kernel than community parents. | Step two | kernel_official_pi_k.png | kernel_official.py | full, no_swarm, quant_collapsed | kernel_official_full.csv, kernel_official_no_swarm.csv, kernel_official_quant_collapsed.csv, kernel_official_tests.csv |
| The intervals of the matched base models are wide, and a difference between them is found only where quantised copies are merged. | Step two | kernel_families_bases.png | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv, kernel_families_tests.csv |
| The low exponent of the pilot came from thin classes. | Step two | pilot_qwen_pi_k.png | pilot_qwen.py, kernel_families.py | full | numbers_pilot_qwen.csv, pilot_qwen_bins.csv, params_full.csv |
| With every degree in the fit, the pooled kernel is weaker than proportional on two versions. | Step two | kernel_families.md | kernel_families.py | full, no_swarm, quant_collapsed | params_full.csv, params_no_swarm.csv, params_quant_collapsed.csv |
| The fitted curve does not match the step from one child to two, and that step depends on how copies are counted. | Step two | kernel_families_pi_k.png | kernel_families.py | full, no_swarm, quant_collapsed | kernel_families_bins_full.csv, kernel_families_bins_no_swarm.csv, kernel_families_bins_quant_collapsed.csv |
| Without merge models among the new children the pooled exponent is somewhat higher. | Step two | kernel_sensitivity.md | kernel_sensitivity.py | no_swarm | kernel_sensitivity.csv |
| The kernel still rises when only models of the same age are compared. | Step three | kernel_age_pi_k.png | kernel_age.py | full, no_swarm, quant_collapsed | kernel_age_fits_full.csv, kernel_age_fits_no_swarm.csv, kernel_age_fits_quant_collapsed.csv |
| The within-model value of the real network is above that of simulated networks without fitness. | Step three | kernel_fe_beta.png | kernel_fe.py | full, no_swarm, quant_collapsed | kernel_fe.csv, kernel_fe_sim.csv |
| The fitness rule reads popularity and fitness in the real network on every version. | Step four | fitness_holdout.png | fitness.py | full, no_swarm, quant_collapsed | fitness_full.csv, fitness_no_swarm.csv, fitness_quant_collapsed.csv |
| The fitness rule failed twice on simulated networks before the version that passed. | Step four | fitness_recovery.md | fitness_recovery.py | no_swarm | numbers_fitness_recovery.csv |
| Models with a higher fitness value have more downloads and are smaller. | Step four | fitness_outside_forest.png | fitness_outside.py | no_swarm | fitness_outside.csv |
| With a free exponent, the rate at which an older model gains children falls with age faster than in networks without aging. | Step five | aging_curve.png | aging.py | full, no_swarm, quant_collapsed | numbers_aging.csv, aging_params_full.csv, aging_params_no_swarm.csv, aging_params_quant_collapsed.csv |
| The check of the aging method passed only after a change of its pass rule and with finer time steps. | Step five | aging_recovery.md | aging_recovery.py | full, no_swarm, quant_collapsed | numbers_aging_recovery.csv |
| The fitness rule reads fitness in simulated networks that age and have no fitness. | Step six | aging_rule.md | aging_rule.py | full, no_swarm, quant_collapsed | numbers_aging_rule.csv, aging_rule.csv |
| With age in the kernel, the real network still scatters more than simulated networks without fitness. | Step six | aging.md | aging.py, aging_spread.py | full, no_swarm, quant_collapsed | aging_fitness.csv |
| The monthly list of hubs changes faster than popularity alone gives and more slowly than fitness alone gives. | Step seven | hub_turnover.png | hubs.py | full, no_swarm, quant_collapsed | numbers_hubs.csv |
| Recently uploaded models get more of the new children than popularity alone gives. | Step seven | hub_young.png | first_movers.py | full, no_swarm, quant_collapsed | numbers_first_movers.csv |
| Merging quantised copies changes the list of the largest hubs only in part. | Step seven | unsloth_top20.png | unsloth.py | full, no_swarm, quant_collapsed | numbers_unsloth.csv |
| No shift around the two releases is claimed on the headline version. | Step seven | releases.png | releases.py | no_swarm | numbers_releases.csv |

### Numbers

| n | text | slot | file | key | column | operation | format | script |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.01 | beta_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 2 | 28 | aging_called | numbers_aging_rule.csv | version=; family=; series=; name=n_nofitness_called | value | value | count | aging_rule.py |
| 3 | 30 | aging_networks | numbers_aging_rule.csv | version=; family=; series=; name=n_nofitness_networks | value | value | count | aging_rule.py |
| 4 | 3 | fails_least | numbers_ladder_table.csv | name=n_counted_fail | value | min | count | ladder_table.py |
| 5 | 316,423 | models_no_swarm | numbers_condensation.csv | version=no_swarm; family=pooled; series=real; name=models | value | value | count | condensation.py |
| 6 | 330,916 | links_no_swarm | numbers_condensation.csv | version=no_swarm; family=pooled; series=real; name=links | value | value | count | condensation.py |
| 7 | 419,058 | models_full | numbers_condensation.csv | version=full; family=pooled; series=real; name=models | value | value | count | condensation.py |
| 8 | 433,551 | links_full | numbers_condensation.csv | version=full; family=pooled; series=real; name=links | value | value | count | condensation.py |
| 9 | 646 | official_no_swarm | numbers_fitness_outside.csv | version=no_swarm; family=; series=; name=n_official_family_nodes | value | value | count | fitness_outside.py |
| 10 | 1.09 | start_beta_no_swarm | kernel_sensitivity.csv | version=no_swarm; group=pooled; series=all; run=start_of_month_degree | beta | value | g3 | kernel_sensitivity.py |
| 11 | 30 | min_parents_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | min_parents | value | count | kernel_families.py |
| 12 | 2,051 | cut_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | k_trunc | value | count | kernel_families.py |
| 13 | 85.7% | use_share_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | edge_use_share | value | percent | kernel_families.py |
| 14 | 1,000 | boots_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | n_boot | value | count | kernel_families.py |
| 15 | 8.11e-23 | p_naive_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | p_naive | value | g3 | kernel_families.py |
| 16 | 0.844 | p_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | p_adj | value | g3 | kernel_families.py |
| 17 | 45 | planted_passed | numbers_kernel_recovery.csv | version=; family=; series=; name=n_passed | value | value | count | kernel_recovery.py |
| 18 | 45 | planted_runs | numbers_kernel_recovery.csv | version=; family=; series=; name=n_assert | value | value | count | kernel_recovery.py |
| 19 | 0.919 | beta_lo_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta_lo | value | g3 | kernel_families.py |
| 20 | 1.09 | beta_hi_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=headline; window=family | beta_hi | value | g3 | kernel_families.py |
| 21 | 1.01 | beta_full | params_full.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 22 | 1 | beta_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 23 | 1.21 | gemma_beta_quant_collapsed | params_quant_collapsed.csv | group=Gemma; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 24 | 0.754 | official_beta_no_swarm | kernel_official_no_swarm.csv | group=pooled; window=family; run=main; fit=headline; series=official | beta | value | g3 | kernel_official.py |
| 25 | 1 | community_beta_no_swarm | kernel_official_no_swarm.csv | group=pooled; window=family; run=main; fit=headline; series=community | beta | value | g3 | kernel_official.py |
| 26 | 0.00646 | official_p_no_swarm | kernel_official_tests.csv | version=no_swarm; test=official_vs_community_beta | p_adj | value | g3 | kernel_official.py |
| 27 | 0.676 | base_beta_min_no_swarm | params_no_swarm.csv | series=all; fit=headline; window=base_25m | beta | min | g3 | kernel_families.py |
| 28 | 1.15 | base_beta_max_no_swarm | params_no_swarm.csv | series=all; fit=headline; window=base_25m | beta | max | g3 | kernel_families.py |
| 29 | 0.196 | gemma_base_lo_no_swarm | params_no_swarm.csv | group=base:Gemma-2-9B; series=all; fit=headline; window=base_25m | beta_lo | value | g3 | kernel_families.py |
| 30 | 2.46 | gemma_base_hi_no_swarm | params_no_swarm.csv | group=base:Gemma-2-9B; series=all; fit=headline; window=base_25m | beta_hi | value | g3 | kernel_families.py |
| 31 | 0.816 | pilot_beta | numbers_pilot_qwen.csv | version=full; family=Qwen; series=all; name=beta | value | value | g3 | pilot_qwen.py |
| 32 | 1,367 | qwen_cut_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | k_trunc | value | count | kernel_families.py |
| 33 | 2 | thin_parents_min | pilot_qwen_bins.csv | version=full; series=all; thin=True | n_parents | min | count | pilot_qwen.py |
| 34 | 27 | thin_parents_max | pilot_qwen_bins.csv | version=full; series=all; thin=True | n_parents | max | count | pilot_qwen.py |
| 35 | 43.2% | thin_share_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | thin_event_share | value | percent | kernel_families.py |
| 36 | 1.02 | qwen_beta_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta | value | g3 | kernel_families.py |
| 37 | 0.921 | qwen_lo_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta_lo | value | g3 | kernel_families.py |
| 38 | 1.11 | qwen_hi_full | params_full.csv | group=Qwen; series=all; fit=headline; window=family | beta_hi | value | g3 | kernel_families.py |
| 39 | 0.816 | qwen_all_beta_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 40 | 0.747 | qwen_all_lo_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta_lo | value | g3 | kernel_families.py |
| 41 | 0.99 | qwen_all_hi_full | params_full.csv | group=Qwen; series=all; fit=all_k; window=family | beta_hi | value | g3 | kernel_families.py |
| 42 | 67.0% | use_share_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=headline; window=family | edge_use_share | value | percent | kernel_families.py |
| 43 | 0.994 | all_beta_no_swarm | params_no_swarm.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 44 | 0.884 | all_beta_full | params_full.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 45 | 0.858 | all_beta_quant_collapsed | params_quant_collapsed.csv | group=pooled; series=all; fit=all_k; window=family | beta | value | g3 | kernel_families.py |
| 46 | 1.04 | merges_beta_no_swarm | kernel_sensitivity.csv | version=no_swarm; group=pooled; series=all; run=merges_excluded | beta | value | g3 | kernel_sensitivity.py |
| 47 | 0.921 | pi_two_no_swarm | kernel_families_bins_no_swarm.csv | version=no_swarm; group=pooled; series=all; window=family; k_lo=2; k_hi=2 | pi | value | g3 | kernel_families.py |
| 48 | 2.4 | pi_two_quant_collapsed | kernel_families_bins_quant_collapsed.csv | version=quant_collapsed; group=pooled; series=all; window=family; k_lo=2; k_hi=2 | pi | value | g3 | kernel_families.py |
| 49 | 1.26 | age_beta_no_swarm | kernel_age_fits_no_swarm.csv | group=pooled; series=all; fit=conditioned | beta | value | g3 | kernel_age.py |
| 50 | 1.19 | age_lo_no_swarm | kernel_age_fits_no_swarm.csv | group=pooled; series=all; fit=conditioned | beta_lo | value | g3 | kernel_age.py |
| 51 | 1.33 | age_hi_no_swarm | kernel_age_fits_no_swarm.csv | group=pooled; series=all; fit=conditioned | beta_hi | value | g3 | kernel_age.py |
| 52 | -0.21 | shuffle_lo_no_swarm | kernel_age_fits_no_swarm.csv | group=pooled; series=all; fit=conditioned | null_beta_lo | value | g3 | kernel_age.py |
| 53 | 0.162 | shuffle_hi_no_swarm | kernel_age_fits_no_swarm.csv | group=pooled; series=all; fit=conditioned | null_beta_hi | value | g3 | kernel_age.py |
| 54 | 1.25 | age_beta_full | kernel_age_fits_full.csv | group=pooled; series=all; fit=conditioned | beta | value | g3 | kernel_age.py |
| 55 | 1.22 | age_beta_quant_collapsed | kernel_age_fits_quant_collapsed.csv | group=pooled; series=all; fit=conditioned | beta | value | g3 | kernel_age.py |
| 56 | 0.908 | fe_no_swarm | kernel_fe.csv | version=no_swarm; group=pooled; series=all | fe_beta | value | g3 | kernel_fe.py |
| 57 | 0.683 | fe_full | kernel_fe.csv | version=full; group=pooled; series=all | fe_beta | value | g3 | kernel_fe.py |
| 58 | 0.652 | fe_quant_collapsed | kernel_fe.csv | version=quant_collapsed; group=pooled; series=all | fe_beta | value | g3 | kernel_fe.py |
| 59 | -1 | fe_sim_none | kernel_fe_sim.csv | version=no_swarm; series=all; rule=M1 | fe_beta | mean | g3 | kernel_fe.py |
| 60 | 0.949 | fe_sim_fit | kernel_fe_sim.csv | version=no_swarm; series=all; rule=M2 | fe_beta | mean | g3 | kernel_fe.py |
| 61 | 0.0503 | phi_no_swarm | fitness_no_swarm.csv | reading=pooled | phi | value | g3 | fitness.py |
| 62 | 0.000379 | phi_null_no_swarm | fitness_no_swarm.csv | reading=pooled | phi_null_max | value | g3 | fitness.py |
| 63 | 0.0738 | gain_no_swarm | fitness_no_swarm.csv | reading=pooled | gain | value | g3 | fitness.py |
| 64 | 0.00481 | shuffle_no_swarm | fitness_no_swarm.csv | reading=pooled | gain_shuffle_p95 | value | g3 | fitness.py |
| 65 | 83.9% | hit_share_no_swarm | fitness_no_swarm.csv | reading=pooled | hit_share | value | percent | fitness.py |
| 66 | 0.344 | rho_downloads | fitness_outside.csv | version=no_swarm; set=headline; measure=downloads_per_day | rho | value | g3 | fitness_outside.py |
| 67 | -0.13 | rho_size | fitness_outside.csv | version=no_swarm; set=headline; measure=log_params | rho | value | g3 | fitness_outside.py |
| 68 | 0.127 | rho_official | fitness_outside.csv | version=no_swarm; set=headline; measure=official | rho | value | g3 | fitness_outside.py |
| 69 | labelled 46 of 50 | rule_one | fitness_recovery.md |  |  | quote | text | fitness_recovery.py |
| 70 | labelled 47 of 50 | rule_two | fitness_recovery.md |  |  | quote | text | fitness_recovery.py |
| 71 | 48 | rule_right | numbers_fitness_recovery.csv | version=no_swarm; series=asserted; name=n_passed | value | sum | count | fitness_recovery.py |
| 72 | 2 | rule_undetermined | numbers_fitness_recovery.csv | version=no_swarm; series=asserted; name=n_undetermined | value | sum | count | fitness_recovery.py |
| 73 | from 60 days on | span_joint_no_swarm | numbers_aging.csv | version=no_swarm; family=joint; series=headline; name=claimed_span | value | value | text | aging.py |
| 74 | 1.31 | aging_beta_no_swarm | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=0 | beta | value | g3 | aging.py |
| 75 | 1.25 | aging_beta_lo_no_swarm | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=0 | beta_lo | value | g3 | aging.py |
| 76 | 1.37 | aging_beta_hi_no_swarm | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=0 | beta_hi | value | g3 | aging.py |
| 77 | 0.594 | value_sixty | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=6 | value | value | g3 | aging.py |
| 78 | 0.19 | value_half_year | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=8 | value | value | g3 | aging.py |
| 79 | 0.0189 | value_two_years | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=11 | value | value | g3 | aging.py |
| 80 | from 60 to 90 days | span_fixed_full | numbers_aging.csv | version=full; family=beta1; series=headline; name=claimed_span | value | value | text | aging.py |
| 81 | in no age bin | span_fixed_no_swarm | numbers_aging.csv | version=no_swarm; family=beta1; series=headline; name=claimed_span | value | value | text | aging.py |
| 82 | 6.6% | month_shift | numbers_aging_month_bias.csv | stage=aging_month_bias; series=headline; name=max_abs_shift | value | max | percent | aging_month_bias.py |
| 83 | 423 | tol_checks | numbers_aging_recovery.csv | version=; family=; series=; name=n_tol_checks | value | value | count | aging_recovery.py |
| 84 | 0 | tol_misses | numbers_aging_recovery.csv | version=; family=; series=; name=n_tol_misses | value | value | count | aging_recovery.py |
| 85 | 0 | interval_misses | numbers_aging_recovery.csv | version=; family=; series=; name=n_interval_misses | value | value | count | aging_recovery.py |
| 86 | 86.7% | hit_share_aging_no_swarm | aging_params_no_swarm.csv | group=pooled; fit=joint; bin=0 | hit_share | value | percent | aging.py |
| 87 | 67.4% | hit_share_aging_full | aging_params_full.csv | group=pooled; fit=joint; bin=0 | hit_share | value | percent | aging.py |
| 88 | 66.3% | hit_share_aging_quant_collapsed | aging_params_quant_collapsed.csv | group=pooled; fit=joint; bin=0 | hit_share | value | percent | aging.py |
| 89 | 2 | nofit_undetermined | numbers_aging_rule.csv | version=; family=; series=; name=n_nofitness_undetermined | value | value | count | aging_rule.py |
| 90 | 10 | nets_per_version | numbers_aging_rule.csv | version=no_swarm; family=pop_aging; series=; name=n_networks | value | value | count | aging_rule.py |
| 91 | 9 | called_full | numbers_aging_rule.csv | version=full; family=pop_aging; series=; name=n_called_fitness | value | value | count | aging_rule.py |
| 92 | 9 | called_no_swarm | numbers_aging_rule.csv | version=no_swarm; family=pop_aging; series=; name=n_called_fitness | value | value | count | aging_rule.py |
| 93 | 10 | called_quant_collapsed | numbers_aging_rule.csv | version=quant_collapsed; family=pop_aging; series=; name=n_called_fitness | value | value | count | aging_rule.py |
| 94 | 0.169 | aged_phi | aging_fitness.csv | version=no_swarm; group=pooled; kernel_fit=joint | phi | value | g3 | aging_spread.py |
| 95 | 0.00369 | aged_phi_null | aging_fitness.csv | version=no_swarm; group=pooled; kernel_fit=joint | phi_null_max | value | g3 | aging_spread.py |
| 96 | 0.28 | sim_phi | aging_rule.csv | version=no_swarm; cell=pop_aging | phi | mean | g3 | aging_rule.py |
| 97 | 18 | beta_miss | numbers_aging_beta.csv | version=; family=; series=; name=n_miss | value | value | count | aging_beta.py |
| 98 | 27 | beta_compare | numbers_aging_beta.csv | version=; family=; series=; name=n_comparisons | value | value | count | aging_beta.py |
| 99 | 0.6 | overlap_real | numbers_hubs.csv | version=no_swarm; family=real; series=new; name=median_overlap | value | value | g3 | hubs.py |
| 100 | 0.9 | overlap_pop | numbers_hubs.csv | version=no_swarm; family=M1; series=new; name=median_overlap | value | value | g3 | hubs.py |
| 101 | 0.15 | overlap_fit | numbers_hubs.csv | version=no_swarm; family=gamma; series=new; name=median_overlap | value | value | g3 | hubs.py |
| 102 | 27.7% | young_real | numbers_first_movers.csv | version=no_swarm; family=real; series=90d; name=young_share_recent | value | value | percent | first_movers.py |
| 103 | 1.6% | young_pop | numbers_first_movers.csv | version=no_swarm; family=M1; series=90d; name=young_share_recent | value | value | percent | first_movers.py |
| 104 | -0.12 | month_rho | numbers_first_movers.csv | version=no_swarm; family=real; series=; name=spearman_final_children | value | value | g3 | first_movers.py |
| 105 | -0.498 | month_rho_pop | numbers_first_movers.csv | version=no_swarm; family=M1; series=; name=spearman_final_children | value | value | g3 | first_movers.py |
| 106 | 12.7% | unsloth_share | numbers_unsloth.csv | version=full; family=; series=; name=unsloth_share | value | value | percent | unsloth.py |
| 107 | 17 | top_both | numbers_unsloth.csv | version=; family=; series=; name=top20_in_both | value | value | count | unsloth.py |
| 108 | 3 | top_only_full | numbers_unsloth.csv | version=; family=; series=; name=top20_only_full | value | value | count | unsloth.py |
| 109 | 3 | top_only_quant | numbers_unsloth.csv | version=; family=; series=; name=top20_only_quant_collapsed | value | value | count | unsloth.py |
