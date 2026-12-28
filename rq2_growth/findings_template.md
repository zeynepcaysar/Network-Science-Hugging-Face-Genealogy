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

The base models have fewer links, so their intervals are wide, and on `no_swarm` all four include one. Their beta is {{llama_base_beta_no_swarm}} for Llama-3.1-8B, {{mistral_base_beta_no_swarm}} for Mistral-7B, {{qwen_base_beta_no_swarm}} for Qwen2.5-7B and {{gemma_base_beta_no_swarm}} for Gemma-2-9B, the last with an interval from {{gemma_base_lo_no_swarm}} to {{gemma_base_hi_no_swarm}}. A joint test finds no difference between the four on `full` and `no_swarm`. It finds one on `quant_collapsed`, where Qwen2.5-7B and Gemma-2-9B also differ from one.

**What changed our mind.**

**The low exponent of the pilot.** Our first fit was a pilot on Qwen alone, with every number of children. On `full` it gave beta {{pilot_beta}}: popularity would help less than in proportion. Then we counted the parents behind each class. Above {{qwen_cut_full}} children, each class held only {{thin_parents_min}} to {{thin_parents_max}} different parents, yet these classes held {{thin_share_full}} of all new children. So a few hubs, some fed by the automated uploads, had a large weight. With the cut, the same data give {{qwen_beta_full}} [{{qwen_lo_full}}, {{qwen_hi_full}}].

Better intervals alone would not have saved us. Without the cut, the bootstrap gives {{qwen_all_beta_full}} [{{qwen_all_lo_full}}, {{qwen_all_hi_full}}], still below one. We made this change only after we had seen the pilot number.

**What this does not show.** The result holds below the cut, not for the largest hubs. On `quant_collapsed` the fit uses only {{use_share_quant_collapsed}} of the links. With every number of children, the pooled beta is {{all_beta_no_swarm}} on `no_swarm`, but {{all_beta_full}} on `full` and {{all_beta_quant_collapsed}} on `quant_collapsed`. Both differ from one. Another choice also moves the pooled beta on `no_swarm` by more than a little. Without merge models (built from several parents) as new children it is {{merges_beta_no_swarm}}, still consistent with one.

The smooth curve also misses the first step. On `no_swarm` a model with two children gains new ones {{pi_two_no_swarm}} times as fast as a model with one, where strict proportion would give two. On `quant_collapsed` the value is {{pi_two_quant_collapsed}}, so this detail depends on how copies are counted.

A kernel by number of children alone cannot tell popularity apart from age or quality. In the simulated networks each child chooses on its own, so that test does not check the width of the intervals.
