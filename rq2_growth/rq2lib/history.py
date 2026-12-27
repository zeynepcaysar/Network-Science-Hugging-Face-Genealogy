"""The fitness of the models that exist at the cutoff, read under the rule that is grown (MODEL-04; D-12, finding CR-01 of the Phase 8 review).

Written down and committed on 2026-12-27 before it was tried on any network. The acceptance test is rq2_growth/forecast_check.py; until a rung has passed it, the forecast
reads "no estimate" for that rung.

What was wrong. In the forecast of M2 and M3 a model that exists at the cutoff kept (n + s) / (mu + s), where mu was its expected hits times the ratio of hits to expected
hits of its own cohort (family and entry month), and where the month factors behind mu gave every model the fitness 1. That value is the fitness relative to the mean of the
cohort weighted by exposure. Hubs hold most of the exposure and are fitter than average, so that mean lies well above 1, while a new model draws with an unweighted mean of
1. The old models were too weak against the new ones, a dominant hub most of all, because it was most of its own cohort and was divided by itself.

The rule that is grown. At time t a model i with k children takes a new link with the rate c(t) eta_i (k_i + a) A(age_i): eta_i is lognormal with mean 1 and spread sigma,
drawn once per model, A is the age curve (M3; 1 for M2) and c(t) is what makes the rates of the pool add up to the links that arrive. This is a proportional hazards model
with one random effect per model, and everything the forecast needs is a part of it: the values of the old models are its random effects, the spread of the new models is its
sigma. So both are read from one likelihood, and not from two readings that each have a scale of their own.

The likelihood. c is one factor per calendar month, as in the kernel fits. With n_i the hits of a model before the cutoff and mu_i the sum over its exposure pieces of
c_m (k + a) A x seconds, the hits before the cutoff have the likelihood

    product over the hits of c_m (k + a) A   x   product over the models of  E[ eta^n_i exp(-eta mu_i) ],   eta lognormal(-sigma^2 / 2, sigma)

which is maximised over the month factors, sigma and what else the rung leaves open (below) by an EM iteration:

    E   eta_i = the mean of eta given n_i and mu_i under the lognormal (adaptive Gauss-Hermite quadrature around the mode)
    M   c_m = hits of month m / sum over the models of eta_i (k + a) A x seconds in month m: the fitness is in the month factors
        a   = the maximiser of the kernel likelihood of Phase 5 with every model's seconds multiplied by its eta_i
        sigma = a Newton step on the likelihood itself, because the EM step for a variance is slow when most models have no hit

The steps are repeated until no number moves by more than TOL in log (with the squared extrapolation of Varadhan and Roland 2008, taken only where it does not lower the
likelihood). A fit that does not get there within MAX_EVALS steps, or whose a or sigma ends on a bound, is no estimate.

Why the two scales agree. The prior mean of 1 is the mean over the models, not over the exposure, and it is the mean that new models draw with. No step divides a value by
anything read from the values: no cohort ratio, and no division of the values by their own mean either, because the likelihood itself settles the scale (a model without a
child is weak or unlucky, and the many models without a child say how large c is for a model of fitness 1).

The offset a. A kernel fitted without fitness reads the fitness of the hubs into the degree: models with children are the fitter ones, so the a that such a fit returns is
too small for a rule that has the fitness as well, by about the factor by which the mean fitness of the models with children exceeds 1. First links of new models are
proportional to a, so with that a the forecast has too few of them. The likelihood above holds a like any other number of the rule, and for M2 it is read from it:
this a replaces, in the forecast only, the a of refit.bundle (kernel1), which stays the parameter of M2 in the ladder and in the family hold-out.

M3. Its a and its age curve are those of the refit before the cutoff and are not changed here: the correction may change the fitness of the old models and what belongs to
it, and not the parameters of M3 (correction brief). The curve was fitted without fitness as well, so it holds part of the fitness of the old hubs in its late bins; the
values read here are relative to that curve, so the product of value and curve, which is what a rate needs, still follows a model's own links. What cannot follow is the
first link of a new model, which is proportional to the a that was fitted without fitness. Expected before the test: too few first links of new models under M3 (a too
small by about a third, judged from the planted networks of the review, where 0.029 came back as 0.018), and so a leaf share that is too high.

Models without exposure. A model that enters the pool after the cutoff, or never, has mu = 0 and keeps the prior mean, exactly 1. A model with exposure and no hit gets a
value below 1, the more the longer it was exposed.

Dominant hubs. A hub with thousands of hits has a value that its own data settle, n / mu. It is set against the month factors, and those are held by all the other models
and by the hub's own share of the links together: a month in which it takes nearly every link says little about c, and the iteration then needs more steps, not another rule.

A family. The network that is grown holds the models of that family and no other, so the reading uses the models that list the family and month factors from them alone, for
M2 and M3 alike.

What is kept. The point value of a model is the mean of its fitness given its links (D-12: learned from its own links, shrunk towards the average); it is not drawn again
per network, so the bands leave out its uncertainty, as they leave out that of the parameters. The window is that of the kernel fits, and the months are the calendar months
before refit.FORECAST_CUTOFF: no link of the forecast enters.

    got = refit.pre_cutoff(inp, "pooled")
    hist = history.read(inp, got, "M2", "pooled")   # {"eta": one value per model of inp["net"], "a", "sigma", "note", ...}
"""
