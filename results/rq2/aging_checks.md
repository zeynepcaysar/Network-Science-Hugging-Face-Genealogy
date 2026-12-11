# Checks of the aging claim (cut list)

The fifth control, M2 at sigma 1, removes no claimed bin on any version or fit: the claimed span is the one with four controls.

M2 at sigma 1 is grown like the other controls: 20 networks per version on the version's own arrivals, the version's primary kernel offset a, weight eta (k + a) with a lognormal eta of sigma 1, and no aging. The measured strength of the pooled rows is far below that (lognormal sigma 0.2 to 0.25 on the three versions), so this control asks whether stronger fitness than we measured makes the real curve look less steep than a network without aging can be.

With all five controls aging is claimed, with the joint fit (beta free): full from 60 days on; no_swarm from 60 days on; quant_collapsed from 60 days on.
With beta fixed at 1: full from 60 to 90 days; no_swarm in no age bin; quant_collapsed from 60 to 90 days.

In every claimed bin the real value is also below the lowest seed of every one of the five controls, so "faster than in every network grown without aging" holds seed by seed.

Keeping all parents, as the networks grown without aging do, changes the verdict with five controls in no age bin on any version.

## Checks that were not run

Cut-list checks not run in this run (D-13): no_own_uploader (the curve without children from the parent's own uploader); no_first_week (the curve without the parent's first 7 days). A check that was not run is not a result.

## Run

`python rq2_growth/aging_checks.py`, then `python rq2_growth/aging.py --note`.
