"""The revision of history.py: the parents of one model are distinct, and M3 reads a and its age curve with its fitness (MODEL-04; D-12, CR-01 of the Phase 8 review).

This is the one revision that the correction brief allows for a rung that was not accepted. It was written down and committed on 2026-12-27, after the outcome of the first
reading was committed and before the revision was tried on any network.

What the first reading left (forecast_check.md, attempt 1). It put old and new models on one scale and gave back the planted a and sigma of M2, but the top-10 share after the cutoff came out
too low in all 12 planted M2 networks, by 2.3% on average and by 6% where one model holds most of the links. In such a network the fitness of every model is right but that of the dominant hub,
which comes out at 0.76 to 0.80 of the planted value. The rest of the miss of M3 is the one that history.py expected: its a was fitted without fitness, comes back as 0.019 where 0.029 was
planted, and new models get too few first links.

Reason 1, distinct parents. A model with m parents draws them without replacement: a parent that has been drawn cannot be drawn again for the same child. The first reading, like every
kernel fit of this project, counts each of the m links as a draw at which every model is at risk. For a model with a small share of the weight that is the same thing. For a hub that takes
three of four links it is not: it can win one draw of the m, however fit it is, so its missing further links are read as a lower fitness (6% of the links belong to children with two or more
parents). The rule that is grown draws distinct parents, so the reading has to as well.

    The draws of one child are m rings of clocks: every model rings at the rate eta (k + a) A, and the first m models that ring are the parents. A model is at risk until it has rung, and
    the others until the m-th ring. In the likelihood of history.py this changes two sums and nothing else, given the shares p of the weight at the current step:

        the length of the slot      draw d takes 1 / (1 - share of the parents drawn before it) in units of the time of a single draw, so a month has the length L_m, the sum over
                                    its draws, in place of its number of links: c_m = L_m / sum of eta (k + a) A x seconds
        what a parent does not risk  the part of the slot after its own ring is taken out of its expected hits

    The order in which the parents of a child were drawn is not known. Its expectation is used: with p the largest share among the parents of a slot of m and g = 1 / (1 - p), that parent was
    drawn at place r with a probability proportional to g^(m - r), and the others at any of the remaining places alike. The other parents' shares are small beside 1 and are not taken out
    of the length (a second hub of 10% would make it wrong by about a tenth in the slots that hold both). The share of a model is its share of the month's exposure.

Reason 2, M3. For M2 the first reading takes a from the likelihood that holds the fitness. The rule gives no reason why M3 should not do the same, for a and for the value of every
age bin: value x hits in the bin / expected hits in the bin under the numbers of the same step, with the reference bin of the grid held at 1. The refit without fitness is the start, and
a bin without a hit keeps its value. Ages are counted as a grown network counts them, from the second a model enters the pool.

Everything else is history.py: the lognormal of mean 1, the posterior mean, the quadrature, the Newton step for sigma, the months, the pool of a family, 1 for a model without exposure. The
iteration runs until no number moves by more than history.TOL, extrapolated in pairs where that brings the numbers nearer to rest.

What this is not. The a and the curve that come out for M3 are numbers of the forecast alone. They are not the parameters of the rung M3 in the ladder or in the family hold-out, and the
correction brief does not let those change. Whether the forecast may use this reading for M3 is therefore not decided by the check alone: acceptance.IN_USE names the attempt that the
forecast takes, and says why.

    hist = history_slots.read(inp, got, "M2", "pooled")   # as history.read; for M3 "spec" is the step curve that belongs to "a" and "eta"
"""
