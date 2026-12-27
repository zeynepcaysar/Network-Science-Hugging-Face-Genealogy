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
iteration runs until no number moves by more than history.TOL; earlier steps are combined to get there sooner, because the month factors, the age curve and the
fitness by entry month trade off against each other slowly.

What this is not. The a and the curve that come out for M3 are numbers of the forecast alone. They are not the parameters of the rung M3 in the ladder or in the family hold-out, and the
correction brief does not let those change. Whether the forecast may use this reading for M3 is therefore not decided by the check alone: acceptance.IN_USE names the attempt that the
forecast takes, and says why.

    hist = history_slots.read(inp, got, "M2", "pooled")   # as history.read; for M3 "spec" is the step curve that belongs to "a" and "eta"
"""
import numpy as np
from scipy import optimize

from rq2lib import age_group_params, agefit, aging_fitness, aging_sim, groups, history, holdout, kernel, refit

MEMORY = 8          # earlier steps that the iteration combines
MAX_SHARE = 0.999   # a share of the weight above this is read as this: 1 / (1 - p) has to stay finite


# ---------------------------------------------------------------- the slots with two or more parents
def slots_of(t, net, ctx, months, members=None):
    """The hits of children with at least two hits in the pool, sorted by child, as arrays: row (of the tables), month, bin and size, and first, where each child begins."""
    parent, month = np.asarray(ctx["hit_parent"]), np.asarray(ctx["hit_month"])
    use = months[month] if members is None else months[month] & members[parent]
    child = np.asarray(net.child)[np.asarray(ctx["hit_edge"])][use]
    order = np.argsort(child, kind="stable")
    _, start, size = np.unique(child[order], return_index=True, return_counts=True)
    size_of = np.repeat(size, size)
    keep = size_of > 1
    row = np.full(int(ctx["n_nodes"]), -1, np.int64)
    row[t["node"]] = np.arange(len(t["node"]))
    bins = np.asarray(ctx["hit_bin"])[use] if t["bins"] > 1 else np.zeros(int(use.sum()), np.int64)
    size = size[size > 1]
    return {"row": row[parent[use]][order][keep], "month": month[use][order][keep], "bin": bins[order][keep], "size": size, "first": np.cumsum(size) - size}


def slot_clock(share, size, first):
    """(length of every slot, part of it after each parent's own draw), in draws at full weight, from the parents' shares of the weight (one value per hit, by slot).

    The largest share p of a slot was drawn at place r with probability proportional to g^(m - r), g = 1 / (1 - p); draws after it take g each, the others 1. Every other parent
    was drawn at any other place alike.
    """
    share = np.minimum(np.asarray(share, np.float64), MAX_SHARE)
    length, after = np.empty(len(size)), np.empty(len(share))
    for m in np.unique(size):
        slot = np.flatnonzero(size == m)
        at = first[slot][:, None] + np.arange(m)
        p = share[at]
        lead = p.argmax(axis=1)
        g = 1.0 / (1.0 - p[np.arange(len(slot)), lead])[:, None]
        place = np.arange(1, m + 1)
        chance = np.exp((m - place) * np.log(g) - (m - 1) * np.log(g))
        chance = chance / chance.sum(axis=1, keepdims=True)
        ends = place[None, :] + (g - 1)[:, :, None] * np.maximum(place[None, None, :] - place[None, :, None], 0)   # (slot, place r of the leader, draw d): the time at the end of draw d
        total = (chance * ends[:, :, -1]).sum(axis=1)
        rest = ends[:, :, -1:] - ends                                                                              # what is left after draw d
        own = np.einsum("srr->sr", rest)
        others = (rest.sum(axis=2) - own) / (m - 1)
        length[slot] = total
        out = np.repeat((chance * others).sum(axis=1)[:, None], m, axis=1)
        out[np.arange(len(slot)), lead] = (chance * own).sum(axis=1)
        after[at] = out
    return length, after


def _picked(matrix, row, column):
    """The entries of a sparse matrix at (row, column), as an array."""
    return np.asarray(matrix[row, column], np.float64).ravel() if len(row) else np.zeros(0)


# ---------------------------------------------------------------- the iteration
class _Fit(history._Fit):
    """history._Fit with the clock of the slots in the expected hits of a model, in the month factors, in a and in the age curve."""

    def __init__(self, t, slots, a, curve, read_curve, ref_bin):
        super().__init__(t, a, curve, True, read_curve, ref_bin)
        self.slots = slots
        self.at_slots = [(_picked(t["ks"], slots["row"], slots["month"] * t["bins"] + b), _picked(t["s"], slots["row"], slots["month"] * t["bins"] + b)) for b in range(t["bins"])]
        self.single = t["h_month"] - np.bincount(slots["month"], minlength=t["n_months"])   # links of children with one parent in the pool

    def clock(self, eta, a, curve):
        """(length of every month in draws, per hit of the slots the expected hits that its parent did not risk, and the part of them that a multiplies, over a)."""
        t, s = self.t, self.slots
        ks, sec = self._by_month(eta, curve)
        weight = (ks + a * sec)[s["month"]]
        k_part, a_part = (sum(value * parts[i] for value, parts in zip(curve, self.at_slots)) for i in (0, 1))   # the exposure of a parent in its month, over its age bins there
        of = np.divide(eta[s["row"]], weight, out=np.zeros(len(weight)), where=weight > 0)
        share = np.minimum(of * (k_part + a * a_part), MAX_SHARE)
        length, after = slot_clock(share, s["size"], s["first"])
        return self.single + np.bincount(s["month"][s["first"]], weights=length, minlength=t["n_months"]), after * share, after * of * a_part

    def fitness(self, theta):
        """(eta, mean of (log eta)^2, expected hits per unit of fitness, clock) at theta. The shares of the weight need the fitness and the fitness needs the shares, so the two
        are repeated until they agree."""
        t = self.t
        c, v, a, curve = self.split(theta)
        whole = self.expected(c, a, curve)
        eta, second, _ = history.posterior(t["n"], whole, v)
        for _ in range(200):
            clock = self.clock(eta, a, curve)
            mu = np.maximum(whole - np.bincount(self.slots["row"], weights=clock[1], minlength=len(whole)) / eta, 1e-3 * whole)
            new, second, _ = history.posterior(t["n"], mu, v)
            moved = np.abs(np.log(new / eta)).max()
            eta = new
            if moved < 0.1 * history.TOL:
                break
        return eta, second, mu, clock

    def step(self, theta):
        """(the vector after one step, minus the largest move of a log in it): the steps of history._Fit.step with the clock of the slots."""
        t, s = self.t, self.slots
        _, v, a, curve = self.split(theta)
        eta, second, mu, (months, lost, lost_a) = self.fitness(theta)
        n_models, ahead = len(t["node"]), v * np.exp(0.05)
        slope = history._variance_score(second.sum(), n_models, v)
        bend = (history._variance_score(history.posterior(t["n"], mu, ahead)[1].sum(), n_models, ahead) - slope) / 0.05
        move = -slope / bend if bend < 0 else np.sign(slope) * 0.5
        new_v = float(np.clip(v * np.exp(np.clip(move, -0.7, 0.7)), *history.VARIANCE_BOUNDS))
        new_curve = curve
        if self.read_curve:
            shape = (t["n_months"], t["bins"])
            weight = (t["ks"].T @ eta).reshape(shape) + a * (t["s"].T @ eta).reshape(shape)
            per_month = weight @ curve
            rate = np.divide(months, per_month, out=np.zeros(t["n_months"]), where=per_month > 0)
            hits = curve * (rate @ weight) - np.bincount(s["bin"], weights=lost, minlength=t["bins"])
            use = (hits > 0) & (t["h_bin"] > 0)
            new_curve = curve * np.divide(t["h_bin"], hits, out=np.ones(t["bins"]), where=use)
            new_curve = new_curve / new_curve[self.ref]
        ks, sec = self._by_month(eta, new_curve)
        new_a = self._offset(ks, sec, months, lost_a.sum())
        parts = [np.log(months[self.used] / (ks + new_a * sec)[self.used]), [np.log(new_v)], [np.log(new_a)]] + ([np.log(new_curve)] if self.read_curve else [])
        new = np.concatenate(parts)
        return new, -float(np.abs(new - theta).max())

    def _offset(self, ks, sec, months, not_risked):
        """The a at which the hits per unit of k + a equal what the exposure says: history._offset with the length of the months, less what the parents of a slot did not risk."""
        t, use = self.t, self.used

        def slope(log_a):
            a = np.exp(log_a)
            return a * ((t["h_degree"] / (t["degree"] + a)).sum() - (months[use] * sec[use] / (ks[use] + a * sec[use])).sum() + not_risked)

        lo, hi = np.log(kernel.A_MIN), np.log(kernel.A_MAX)
        if slope(lo) <= 0:
            return kernel.A_MIN
        if slope(hi) >= 0:
            return kernel.A_MAX
        return float(np.exp(optimize.brentq(slope, lo, hi, xtol=1e-12)))

    def run(self):
        """(vector, steps, arrived). Every step starts from the combination of the last MEMORY results whose moves cancel best (Anderson mixing); after a combination that moves
        the numbers more than the step before did, the plain result is taken and the memory is empty again. It changes the way to the numbers at rest and not the numbers."""
        theta, m = self.theta, int(self.used.sum())
        given, moves, last = [], [], np.inf
        for steps in range(1, history.MAX_EVALS + 1):
            new, rest = self.step(theta)
            if -rest < history.TOL:
                return new, steps, True
            if -rest > 2 * last:
                given, moves = [], []
            last = -rest
            given, moves = [*given[-MEMORY:], new], [*moves[-MEMORY:], new - theta]
            theta = new
            if len(moves) > 1:
                turn = np.array([moves[-1] - move for move in moves[:-1]]).T
                weight = np.linalg.lstsq(turn, moves[-1], rcond=1e-10)[0]
                mixed = new - np.array([given[-1] - g for g in given[:-1]]).T @ weight
                if np.abs(mixed - new).max() < 1:
                    theta = mixed
                    theta[m] = np.clip(theta[m], *np.log(history.VARIANCE_BOUNDS))
        return theta, history.MAX_EVALS, False


# ---------------------------------------------------------------- a rung before the cutoff
def fit(t, slots, a, curve=(1.0,), read_curve=False, ref_bin=0):
    """{"eta", "a", "sigma", "curve", "mu", "steps", "note"} of the tables of a pool and its slots, as history.fit; a is read in any case, the curve when read_curve."""
    if not t["h_month"].any():
        nan = float("nan")
        return {"eta": np.full(len(t["node"]), nan), "a": nan, "sigma": nan, "curve": None, "mu": None, "steps": 0, "note": "no hits"}
    rule = _Fit(t, slots, a, curve, read_curve, ref_bin)
    theta, steps, arrived = rule.run()
    _, v, a, curve = rule.split(theta)
    eta, _, mu, _ = rule.fitness(theta)
    sigma = float(np.sqrt(v))
    note = "" if arrived else f"the reading of the fitness did not converge in {history.MAX_EVALS} steps"
    if not note and min(np.log(a / kernel.A_MIN), np.log(kernel.A_MAX / a)) <= refit.LOG_A_BOUND_TOL:
        note = "a is on a bound of the kernel fit"
    if not note and sigma < aging_sim.SIGMA_PLANT_MIN:
        note = f"sigma {sigma:.4g} is under {aging_sim.SIGMA_PLANT_MIN}, too small to plant"
    if not note and v >= history.VARIANCE_BOUNDS[1] * (1 - 1e-6):
        note = "sigma is on a bound"
    return {"eta": eta, "a": float(a), "sigma": sigma, "curve": curve, "mu": mu, "steps": steps, "note": note}


def read(inp, got, rung, group):
    """The fitness of every model of inp["net"] at the cutoff under rung M2 or M3 of a group, with the a, the sigma and, for M3, the age curve of the same likelihood.

    Arguments, refusals and result as history.read; "spec" is the step curve that load.simulate takes for M3, None for M2.
    """
    if rung not in history.RUNGS:
        raise ValueError(f"only {history.RUNGS} draw a fitness, not {rung!r}")
    part = {"M2": "kernel1", "M3": "beta1"}[rung]
    if not np.isfinite(got[part]["a"]) or (rung == "M3" and got[part]["spec"] is None):
        raise ValueError(f"{inp['version']} {group}: rung {rung} has no estimate: {refit.PART_NAMES[part]}: {got[part]['note']}")
    ctx, spec, curve, ref_bin = inp["ctx"], None, np.ones(1), 0
    if rung == "M3":
        spec = got[part]["spec"]
        curve = np.maximum(np.asarray(spec[2], np.float64), 1e-6)
        ref_bin = age_group_params.GRIDS[refit.grid_of(inp["version"], group)][1]
        _, ages = agefit.age_context(inp["net"], inp["rep"], inp["bounds"], inp["months"], inp["version"], refit.NET_KEY, edges_days=spec[1][1:])
        ctx = dict(aging_fitness.aged_ctx(ctx, ages, np.ones(len(curve))), hit_bin=ages["hit_age_bin"])   # the seconds as they are, with the age bin beside them
    members = None if group == "pooled" else groups.family_mask(inp["net"], group)
    months = holdout.cutoff_masks(inp["ctx"], refit.FORECAST_CUTOFF)[0]
    t = history.tables(ctx, months, members, bins=len(curve))
    out = fit(t, slots_of(t, inp["net"], ctx, months, members), got[part]["a"], curve, rung == "M3", ref_bin)
    eta = np.ones(inp["net"].n_nodes)
    eta[t["node"]] = out["eta"]
    if spec is not None and out["curve"] is not None:
        spec = (spec[0], spec[1], tuple(float(value) for value in out["curve"]))
    return dict(out, eta=eta, node=t["node"], spec=spec)
