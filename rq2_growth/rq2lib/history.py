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
import numpy as np
from scipy import optimize, sparse

from rq2lib import agefit, aging_fitness, aging_sim, groups, holdout, kernel, refit

RUNGS = ("M2", "M3")          # the rungs with fitness
TOL = 1e-6                    # largest move of the log of any number in one step at which the iteration has arrived
MAX_EVALS = 600               # steps of the iteration; without arriving by then there is no estimate
NODES = 15                    # points of the quadrature around the mode of a model's fitness
VARIANCE_BOUNDS = (1e-5, 9.0)  # of sigma^2; at a bound there is no estimate
START_VARIANCE = 0.1
_Z, _W = np.polynomial.hermite.hermgauss(NODES)
_LOG_W = np.log(_W) + _Z ** 2


# ---------------------------------------------------------------- one model: the lognormal fitness given its hits
def posterior(n, mu, variance):
    """(mean of eta, mean of (log eta)^2, log E[eta^n exp(-eta mu)]) per model, for eta lognormal with mean 1 and variance of its log `variance`."""
    n, mu, v = np.asarray(n, np.float64), np.asarray(mu, np.float64), float(variance)
    s = 1.0 / np.expm1(v)
    x = np.log((n + s) / (mu + s))                   # the gamma prior of the same mean and variance: close to the mode, which the Newton steps then find
    for _ in range(60):
        e = mu * np.exp(x)
        step = np.clip((n - e - (x + v / 2) / v) / (e + 1 / v), -2.0, 2.0)
        x += step
        if np.abs(step).max(initial=0.0) < 1e-10:
            break
    width = np.sqrt(2.0 / (mu * np.exp(x) + 1 / v))
    log_f = np.empty((NODES, len(x)))
    points = x + width * _Z[:, None]
    for q in range(NODES):
        y = points[q]
        log_f[q] = _LOG_W[q] + n * y - mu * np.exp(y) - (y + v / 2) ** 2 / (2 * v)
    top = log_f.max(axis=0)
    f = np.exp(log_f - top)
    total = f.sum(axis=0)
    log_lik = top + np.log(total) + np.log(width) - 0.5 * np.log(2 * np.pi * v)
    return (f * np.exp(points)).sum(axis=0) / total, (f * points ** 2).sum(axis=0) / total, log_lik


def _variance_score(second, n_models, v):
    """The slope of the log-likelihood in log(variance), from the mean of (log eta)^2 (Fisher's identity for a lognormal of mean 1)."""
    return second / (2 * v) - n_models / 2 - n_models * v / 8


# ---------------------------------------------------------------- the tables
def tables(ctx, months, members=None, bins=1):
    """The arrays the iteration reads, from the pieces and hits of a net context in the months and among the models given (None: all).

    Rows are the models with exposure ("node"), columns the cells (month, age bin): ks the sum of k x seconds and s the sum of seconds; hits per model, per month,
    per degree and per age bin. bins is 1 when the seconds already carry the age curve, else the number of age bins of the pieces.
    """
    pieces = ctx["pieces"]
    n_months = len(ctx["months"])
    node, month = np.asarray(pieces["node"]), np.asarray(pieces["month"])
    keep, hit = months[month], months[np.asarray(ctx["hit_month"])]
    if members is not None:
        keep, hit = keep & members[node], hit & members[np.asarray(ctx["hit_parent"])]
    pool = np.flatnonzero(np.bincount(node[keep], minlength=int(ctx["n_nodes"])))
    row = np.full(int(ctx["n_nodes"]), -1, np.int64)
    row[pool] = np.arange(len(pool))
    seconds = np.asarray(pieces["seconds"], np.float64)[keep]
    cell = month[keep] * bins + (np.asarray(pieces["age_bin"])[keep] if bins > 1 else 0)
    shape = (len(pool), n_months * bins)
    at = (row[node[keep]], cell)
    k = np.asarray(pieces["k"], np.float64)[keep]
    parent, hit_month = np.asarray(ctx["hit_parent"])[hit], np.asarray(ctx["hit_month"])[hit]
    degree, count = np.unique(np.asarray(ctx["hit_k"])[hit], return_counts=True)
    out = {"node": pool, "bins": bins, "n_months": n_months, "ks": sparse.csr_matrix((k * seconds, at), shape=shape), "s": sparse.csr_matrix((seconds, at), shape=shape),
           "n": np.bincount(row[parent], minlength=len(pool)).astype(np.float64), "h_month": np.bincount(hit_month, minlength=n_months).astype(np.float64),
           "degree": degree.astype(np.float64), "h_degree": count.astype(np.float64)}
    if bins > 1:
        out["h_bin"] = np.bincount(np.asarray(ctx["hit_bin"])[hit], minlength=bins).astype(np.float64)
    return out


# ---------------------------------------------------------------- the iteration
def _offset(t, ks, s):
    """The a that maximises sum of log(k + a) over the hits minus sum over the months of hits x log(ks + a s): the likelihood of Phase 5 at beta 1, month factors profiled."""
    use = t["h_month"] > 0
    h, ks, s = t["h_month"][use], ks[use], s[use]

    def slope(log_a):
        a = np.exp(log_a)
        return a * ((t["h_degree"] / (t["degree"] + a)).sum() - (h * s / (ks + a * s)).sum())

    lo, hi = np.log(kernel.A_MIN), np.log(kernel.A_MAX)
    if slope(lo) <= 0:
        return kernel.A_MIN
    if slope(hi) >= 0:
        return kernel.A_MAX
    return float(np.exp(optimize.brentq(slope, lo, hi, xtol=1e-12)))


class _Fit:
    """The numbers of the rule as one vector of logs: the month factors of the months with hits, sigma^2, a when it is read, the age curve when it is read."""

    def __init__(self, t, a, curve, read_a, read_curve, ref_bin):
        self.t, self.read_a, self.read_curve, self.ref = t, read_a, read_curve, ref_bin
        self.a, self.curve = float(a), np.asarray(curve, np.float64)
        self.used = t["h_month"] > 0
        ks, s = self._by_month(np.ones(len(t["node"])), self.curve)
        c = t["h_month"][self.used] / (ks + self.a * s)[self.used]
        parts = [np.log(c), [np.log(START_VARIANCE)]]
        if read_a:
            parts.append([np.log(self.a)])
        if read_curve:
            parts.append(np.log(self.curve))
        self.theta = np.concatenate(parts)

    def split(self, theta):
        m = int(self.used.sum())
        c = np.zeros(self.t["n_months"])
        c[self.used] = np.exp(theta[:m])
        a = float(np.exp(theta[m + 1])) if self.read_a else self.a
        curve = np.exp(theta[-self.t["bins"]:]) if self.read_curve else self.curve
        return c, float(np.exp(theta[m])), a, curve

    def _by_month(self, eta, curve):
        """(sum of eta k x seconds x curve, sum of eta x seconds x curve) per month."""
        shape = (self.t["n_months"], self.t["bins"])
        return (self.t["ks"].T @ eta).reshape(shape) @ curve, (self.t["s"].T @ eta).reshape(shape) @ curve

    def expected(self, c, a, curve):
        cell = (c[:, None] * curve).ravel()
        return self.t["ks"] @ cell + a * (self.t["s"] @ cell)

    def step(self, theta):
        """(the vector after one step, the log-likelihood at theta)."""
        t = self.t
        c, v, a, curve = self.split(theta)
        mu = self.expected(c, a, curve)
        eta, second, log_lik = posterior(t["n"], mu, v)
        total = (log_lik.sum() + (t["h_month"][self.used] * np.log(c[self.used])).sum() + (t["h_degree"] * np.log(t["degree"] + a)).sum())
        if t["bins"] > 1:
            total += (t["h_bin"][t["h_bin"] > 0] * np.log(curve[t["h_bin"] > 0])).sum()
        # sigma: one Newton step in log(sigma^2) with the slope of the likelihood itself
        n_models = len(t["node"])
        ahead = v * np.exp(0.05)
        slope = _variance_score(second.sum(), n_models, v)
        bend = (_variance_score(posterior(t["n"], mu, ahead)[1].sum(), n_models, ahead) - slope) / 0.05
        move = -slope / bend if bend < 0 else np.sign(slope) * 0.5
        new_v = float(np.clip(v * np.exp(np.clip(move, -0.7, 0.7)), *VARIANCE_BOUNDS))
        # the kernel and the month factors, with every model's seconds multiplied by its fitness
        new_curve = curve
        if self.read_curve:
            shape = (t["n_months"], t["bins"])
            weight = (t["ks"].T @ eta).reshape(shape) + a * (t["s"].T @ eta).reshape(shape)
            per_month = weight @ curve
            rate = np.divide(t["h_month"], per_month, out=np.zeros(t["n_months"]), where=per_month > 0)
            expected = rate @ weight
            new_curve = np.divide(t["h_bin"], expected, out=curve.copy(), where=(expected > 0) & (t["h_bin"] > 0))
            new_curve = new_curve / new_curve[self.ref]
        ks, s = self._by_month(eta, new_curve)
        new_a = _offset(t, ks, s) if self.read_a else a
        parts = [np.log(t["h_month"][self.used] / (ks + new_a * s)[self.used]), [np.log(new_v)]]
        if self.read_a:
            parts.append([np.log(new_a)])
        if self.read_curve:
            parts.append(np.log(new_curve))
        return np.concatenate(parts), float(total)

    def run(self):
        """(vector, log-likelihood, steps, arrived): the steps, extrapolated in pairs (SQUAREM) where that does not lower the likelihood."""
        theta, evals = self.theta, 0
        while evals < MAX_EVALS:
            one, before = self.step(theta)
            evals += 1
            if np.abs(one - theta).max() < TOL:
                return one, before, evals, True
            two, middle = self.step(one)
            evals += 1
            r, bend = one - theta, two - 2 * one + theta
            size = np.sqrt((bend ** 2).sum())
            if size == 0:
                theta = two
                continue
            alpha = -max(np.sqrt((r ** 2).sum()) / size, 1.0)
            guess = theta - 2 * alpha * r + alpha ** 2 * bend
            limit = len(self.t["h_month"][self.used])
            guess[limit] = np.clip(guess[limit], *np.log(VARIANCE_BOUNDS))
            three, there = self.step(guess) if np.abs(guess - two).max() < 5 else (None, -np.inf)
            evals += 1
            theta = three if np.isfinite(there) and there >= middle - 1e-9 * abs(middle) else two
        return theta, float("nan"), evals, False


# ---------------------------------------------------------------- a rung before the cutoff
def fit(t, a, curve=(1.0,), read_a=True, read_curve=False, ref_bin=0):
    """{"eta", "a", "sigma", "curve", "c", "mu", "loglik", "steps", "note"} of the tables of a pool; eta and mu in the order of t["node"]. note is "" for an estimate."""
    if not t["h_month"].any():
        nan = float("nan")
        return {"eta": np.full(len(t["node"]), nan), "a": nan, "sigma": nan, "curve": None, "c": None, "mu": None, "loglik": nan, "steps": 0, "note": "no hits"}
    rule = _Fit(t, a, curve, read_a, read_curve, ref_bin)
    theta, loglik, steps, arrived = rule.run()
    c, v, a, curve = rule.split(theta)
    mu = rule.expected(c, a, curve)
    eta = posterior(t["n"], mu, v)[0]
    note = "" if arrived else f"the reading of the fitness did not converge in {MAX_EVALS} steps"
    if not note and read_a and min(np.log(a / kernel.A_MIN), np.log(kernel.A_MAX / a)) <= refit.LOG_A_BOUND_TOL:
        note = "a is on a bound of the kernel fit"
    sigma = float(np.sqrt(v))
    if not note and not (sigma >= aging_sim.SIGMA_PLANT_MIN and v < VARIANCE_BOUNDS[1]):
        note = f"sigma {sigma:.4g} is under {aging_sim.SIGMA_PLANT_MIN}, too small to plant" if sigma < aging_sim.SIGMA_PLANT_MIN else "sigma is on a bound"
    return {"eta": eta, "a": float(a), "sigma": sigma, "curve": curve, "c": c, "mu": mu, "loglik": loglik, "steps": steps, "note": note}


def read(inp, got, rung, group):
    """The fitness of every model of inp["net"] at the cutoff under rung M2 or M3 of a group, and the numbers that belong to it.

    got is refit.pre_cutoff(inp, group). Returns fit() of the group's models with "eta" as one value per model of inp["net"], exactly 1 for a model without exposure before
    the cutoff or outside the group, and "a" and "sigma" for the forecast of the rung: for M2 both are read here, for M3 a stays the one of its refit. "note" is "" when the
    reading is an estimate. ValueError for a rung without fitness and for a group whose kernel refit is not an estimate.
    """
    if rung not in RUNGS:
        raise ValueError(f"only {RUNGS} draw a fitness, not {rung!r}")
    part = {"M2": "kernel1", "M3": "beta1"}[rung]
    if not np.isfinite(got[part]["a"]) or (rung == "M3" and got[part]["spec"] is None):
        raise ValueError(f"{inp['version']} {group}: rung {rung} has no estimate: {refit.PART_NAMES[part]}: {got[part]['note']}")
    ctx = inp["ctx"]
    if rung == "M3":
        spec = got[part]["spec"]
        _, ages = agefit.age_context(inp["net"], inp["rep"], inp["bounds"], inp["months"], inp["version"], refit.NET_KEY, edges_days=spec[1][1:])
        ctx = aging_fitness.aged_ctx(ctx, ages, spec[2])
    members = None if group == "pooled" else groups.family_mask(inp["net"], group)
    t = tables(ctx, holdout.cutoff_masks(inp["ctx"], refit.FORECAST_CUTOFF)[0], members)
    out = fit(t, got[part]["a"], read_a=rung == "M2")
    eta = np.ones(inp["net"].n_nodes)
    eta[t["node"]] = out["eta"]
    return dict(out, eta=eta, node=t["node"])
