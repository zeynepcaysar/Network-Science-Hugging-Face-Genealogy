"""The no-noise target of the step aging estimator: what rq2lib.agefit returns on the planted model when nothing is random (AGE-01; D-02).

Why a target and not the planted curve. The estimator of rq2lib.agefit is a Poisson model with a free factor per calendar month
and one factor per age bin. On a network grown from a planted kernel and aging curve it does not return the planted values even
with unlimited data, for two reasons that belong to the estimator and not to the data. (1) The month factor is a constant per
calendar month, but the chance that one hit lands on a given parent is the parent's weight over the pool's weight at that
second, and the pool grows inside the month: on a bursty arrival schedule this alone moves the young bins by several percent.
(2) The curve is a step function, so a smooth planted curve (an exponential, a power law) is only seen as a weighted average of
the curve over each bin, with weights that the fit itself decides. A bin is therefore judged against the value the estimator
gives on the planted model with no noise, not against the planted curve at a point of the bin.

The target. Under the planted model the hit at second t lands on the candidate p, a piece of one parent at degree k and age a,
with probability  w_p / W(t - 1),  w_p = (k + a0)^beta x A(age),  W the sum of w over every piece alive at that second (every
candidate parent, no mask, no degree cut: the pool the simulator draws from). The expected number of hits of a piece is the sum
of these probabilities over the counted hits inside the piece's seconds (the compensator of the counting process, on the
network's own arrivals and degrees, so the clustering of arrivals is in it). expected_piece_hits computes it for every piece.
no_noise_fit sums it into the cells of the fit table (the same cells as the data, month x degree inside each age bin, kept
degrees only), replaces the hits of the table by these expected hits and fits it with agefit.fit: the result is the value the
estimator would give if the realised hits equalled their expectation. On a network grown with exact draws (load.simulate with
step=0) the estimate has mean zero around this target; on the default step the simulator's own batch lags (a stale clock, a stale
degree and a stale pool inside a batch) remain a separate and visible difference.

Three curves are exact. A step table whose edges are the age edges of the pieces is constant on every piece, so its weight is
(k + a0)^beta x the value of the piece's age bin, and W is a running sum (a difference array over the piece starts and ends). The
exponential exp(-age / tau) factorises, exp(-(t - e) / tau) = exp(e / tau) x exp(-t / tau): the second factor is the same for
every candidate of a hit and cancels in the probability, so only the entry seconds enter. The power law (1 + age in days)^-nu is
written as a sum of decaying exponentials, (1 + x)^-nu = sum_m w_m exp(-r_m x), with the weights and rates of power_terms (a
trapezoid rule on the Gamma integral, its relative error checked every time the terms are built); every term factorises like the
exponential, and the terms are summed per hit. Time is cut into blocks and each block is rebased, so that no exponent leaves the
range of float64: a single exponential is rebased on the newest parent alive at the start of its block, even when the pool holds
only parents decades older than the window; a term of the power law is cut at calendar months and at 30 / r_m days, and a
(piece, term) pair stops counting once its factor is below e^-50 of its start (the slow terms carry the old parents). A step
table reads the age at the second before the hit, as the estimator does; the exponential and the power law read it at the event
second, the clock of load.simulate (one second later, which changes a weight by 1e-5 at most and a ratio of weights by less).

    ctx, ages = agefit.age_context(net, rep, bounds, months, version, net_key)
    rd = agefit.age_row(ctx, ages, node_mask=None)
    table = agefit.prepare(rd, ages["n_bins"])
    planted = {"a": 1.0, "beta": 1.0, "aging": ("exp", 120.0)}
    target = agebias.no_noise_fit(ctx, ages, rd, table, planted, 1.0, t0=int(ages["bounds"][0]))   # agefit.fit's dict
    expected = agebias.expected_piece_hits(ages, ctx["hit_t"], ctx["entry_sec"], 1.0, 1.0, planted["aging"])

Arrays only, no network access, no os.chdir. The module works on networks grown with aging, so it is on the held-out guard list
(rq2lib.heldout) and imports none of the held-out modules.
"""
import numpy as np
from scipy import special

from rq2lib import agefit, exposure

SECONDS_PER_DAY = 86400
BLOCK_EXPONENT = 30.0  # a block of time is at most this many e-folds of one term long, so exp(rate x time inside a block) stays far from overflow
DROP_EXPONENT = 50.0   # a (piece, term) pair of a multi-term curve stops counting when its factor is below e^-50 of its start
POWER_TOL = 1e-8       # largest relative error of the expansion of (1 + x)^-nu over the ages of a network, checked on every build
POWER_STEPS = (0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15)  # step h of the trapezoid rule in log rate, coarse to fine
POWER_MAX_TERMS = 2000  # a nu so small that the expansion needs more terms than this is refused


# ---------------------------------------------------------------- the curve
def _check_curve(aging, ages):
    """The kind of a planted aging spec ("piecewise", "exp" or "power") after checking it against the pieces; ValueError for anything else.

    A piecewise spec is ("piecewise", edges_days, values) as load.simulate takes it: its edges (days, the first 0) must be the age
    edges the pieces were cut at, in seconds, so that its value is constant on every piece (the weight is exact only then).
    """
    if not isinstance(aging, (tuple, list)) or len(aging) == 0 or not isinstance(aging[0], str):
        raise ValueError(f"aging must be a tuple ('piecewise', edges_days, values), ('exp', tau_days) or ('power', nu), not {aging!r}")
    kind = aging[0]
    if kind == "piecewise":
        if len(aging) != 3:
            raise ValueError("aging ('piecewise', edges_days, values) takes two sequences")
        edges = np.rint(np.asarray(aging[1], np.float64) * SECONDS_PER_DAY).astype(np.int64)
        want = np.concatenate([[0], np.asarray(ages["edges_seconds"], np.int64)])
        if len(edges) != len(want) or (edges != want).any():
            raise ValueError(f"the edges of the piecewise curve, {list(aging[1])} days, are not the age edges of the pieces, "
                             f"{[0.0] + [float(e) / SECONDS_PER_DAY for e in want[1:]]} days")
        values = np.asarray(aging[2], np.float64)
        if len(values) != len(want) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("the values of the piecewise curve must be finite, not negative and one per age bin")
        return kind
    if kind == "exp":
        if len(aging) != 2 or not (np.isfinite(float(aging[1])) and float(aging[1]) > 0):
            raise ValueError(f"aging ('exp', tau_days) needs a finite tau > 0, got {aging!r}")
        return kind
    if kind == "power":
        if len(aging) != 2 or not (np.isfinite(float(aging[1])) and float(aging[1]) >= 0):
            raise ValueError(f"aging ('power', nu) needs a finite nu >= 0, got {aging!r}")
        return kind
    raise ValueError(f"aging kind {kind!r} has no exact target (known: 'piecewise', 'exp', 'power')")


def power_terms(nu, max_age_days, tol=POWER_TOL):
    """(weights, rates per day) with  sum_m weights[m] exp(-rates[m] x) = (1 + x)^-nu  for x in days from 0 to max_age_days.

    From (1 + x)^-nu = (1 / Gamma(nu)) x the integral over t of exp(nu t - e^t (1 + x)) the trapezoid rule in t gives the weights
    h exp(nu t_m - e^(t_m)) / Gamma(nu) and the rates e^(t_m) (per day). The range of t covers both tails to a hundredth of tol and
    the step h is taken from POWER_STEPS, the coarsest that keeps the largest relative error on a dense logarithmic grid of x from
    0 to max_age_days at or below tol (the error is checked every time the terms are built; about 70 to 130 terms for nu between
    0.5 and 2 over 25,000 days). ValueError when no step reaches tol (naming the tolerance and the best error), for nu < 0 or not
    finite, and for a nu that would need more than POWER_MAX_TERMS terms. nu = 0 is one term of weight 1 and rate 0.
    """
    nu, top = float(nu), max(float(max_age_days), 0.0)
    if not (np.isfinite(nu) and nu >= 0):
        raise ValueError(f"the power law needs a finite nu >= 0, got nu = {nu}")
    if nu == 0:
        return np.array([1.0]), np.array([0.0])
    scale = tol * 1e-2
    t_lo = np.log(scale * special.gamma(nu + 1.0)) / nu - np.log1p(top)  # below it the integral is under scale x its value at any age
    t_hi = max(np.log(nu), 0.0)
    while nu * t_hi - np.exp(t_hi) > np.log(scale * special.gamma(nu)) and t_hi < 700:
        t_hi += 0.25
    days = np.concatenate([[0.0], np.geomspace(1e-6, max(top, 1e-6), 4000)])
    exact = (1.0 + days) ** -nu
    best = float("inf")
    for h in POWER_STEPS:
        n = int(np.ceil((t_hi - t_lo) / h)) + 1
        if n > POWER_MAX_TERMS:
            raise ValueError(f"nu = {nu:g} needs {n} terms over {top:g} days, more than the {POWER_MAX_TERMS} allowed")
        t = t_lo + h * np.arange(n)
        rates = np.exp(t)
        weights = h * np.exp(nu * t - rates - special.gammaln(nu))
        error = float(np.max(np.abs(np.exp(-np.outer(days, rates)) @ weights / exact - 1.0)))
        best = min(best, error)
        if error <= tol:
            return weights, rates
    raise ValueError(f"the expansion of (1 + x)^-{nu:g} over 0 .. {top:g} days reaches a relative error of {best:.2e}, "
                     f"not the tolerance {tol:g}")


def _terms(aging, max_age_days):
    """(weights, rates per day, single): the aging function as a sum of decaying exponentials; single when it is one exponential."""
    if aging[0] == "exp":
        return np.array([1.0]), np.array([1.0 / float(aging[1])]), True
    weights, rates = power_terms(float(aging[1]), max_age_days)
    return weights, rates, len(weights) == 1


# ---------------------------------------------------------------- the step table
def _alive_sum(lo, hi, weight, at):
    """For each second in at (sorted or not): the sum of the weights of the pieces with lo <= second < hi (a difference array)."""
    times = np.concatenate([lo, hi])
    delta = np.concatenate([weight, -weight])
    order = np.argsort(times, kind="stable")
    total = np.cumsum(delta[order])
    last = np.searchsorted(times[order], at, side="right")
    return np.where(last > 0, total[np.maximum(last - 1, 0)], 0.0)


def _suffix_sums(q):
    """Suffix sums of q with a trailing zero: suffix[i] = q[i:].sum(), so a short late span is a difference of two small numbers."""
    return np.append(np.cumsum(q[::-1])[::-1], 0.0)


def _step_hits(lo, hi, weight, hit_s):
    """Expected hits of every piece when the weight of a piece is constant on it: weight x the sum of 1 / W over the hits inside it."""
    pool = _alive_sum(lo, hi, weight, hit_s)
    if not (pool > 0).all():
        raise ValueError(f"no candidate parent is alive at second {int(hit_s[np.flatnonzero(~(pool > 0))[0]])}: a hit needs a pool")
    suffix = _suffix_sums(1.0 / pool)
    first = np.searchsorted(hit_s, lo, side="left")
    last = np.searchsorted(hit_s, hi, side="left")
    return weight * (suffix[first] - suffix[last])


# ---------------------------------------------------------------- sums of exponentials
def _block_edges(bounds, rate):
    """Block edges (seconds): the month bounds, each month cut into equal parts no longer than BLOCK_EXPONENT / rate seconds."""
    if rate <= 0:
        return bounds
    length = np.diff(bounds)
    n_sub = np.maximum(1, np.ceil(length * rate / BLOCK_EXPONENT)).astype(np.int64)
    month = np.repeat(np.arange(len(length)), n_sub)
    j = np.arange(int(n_sub.sum())) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
    return np.append(bounds[month] + (length[month] * j) // n_sub[month], bounds[-1])


def _seconds(x):
    """x seconds as a whole number of seconds, at most 1e15 (a rate of 1e-30 per second reaches farther than any network is old)."""
    return int(min(np.ceil(x), 1e15))


def _newest_edges(bounds, rate, entry):
    """Block edges of a single exponential: a block runs until a parent enters more than BLOCK_EXPONENT / rate seconds after the
    newest parent alive at the block's start; that entry second starts the next block (so no factor exceeds e^30, and the pool
    at the start of a block is never lost to underflow even when it holds only parents far older than the window)."""
    start, stop = int(bounds[0]), int(bounds[-1])
    if rate <= 0:
        return np.array([start, stop], np.int64)
    reach = _seconds(BLOCK_EXPONENT / rate)
    later = np.unique(entry)
    later = later[(later > start) & (later < stop)]
    alive = entry[entry <= start]
    base = int(alive.max()) if len(alive) else start
    edges = [start]
    while True:
        i = int(np.searchsorted(later, base + reach, side="right"))
        if i == len(later):
            break
        base = int(later[i])
        edges.append(base)
    edges.append(stop)
    return np.array(edges, np.int64)


def _parts(lo, hi, entry, c, bounds, rate, single):
    """The (piece, block) parts of one term: piece index, part start and end, block, the block edges and bases, and u.

    rate is per second. Each piece is cut at the block edges (_block_edges, or _newest_edges for a single exponential); for a
    multi-term curve a piece also ends once its age passes DROP_EXPONENT / rate (its factor is then below e^-50 of its start).
    u = (k + a)^beta x exp(rate x (entry - base)) with the block's base second: the block start, or for a single exponential
    the newest entry among the parents alive at the block start (so the factors of the pool at the start are at most 1, and the
    pool is never lost to underflow). Parts come sorted by block.
    """
    hi_eff = hi
    if rate > 0 and not single:
        hi_eff = np.minimum(hi, entry + _seconds(DROP_EXPONENT / rate))
    piece = np.flatnonzero(hi_eff > lo)
    edges = _newest_edges(bounds, rate, entry) if single else _block_edges(bounds, rate)
    first = np.searchsorted(edges, lo[piece], side="right") - 1
    last = np.searchsorted(edges, hi_eff[piece] - 1, side="right") - 1
    count = last - first + 1
    which = np.repeat(np.arange(len(piece)), count)
    block = first[which] + (np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count))
    order = np.argsort(block, kind="stable")
    which, block = which[order], block[order]
    piece = piece[which]
    part_lo = np.maximum(lo[piece], edges[block])
    part_hi = np.minimum(hi_eff[piece], edges[block + 1])
    base = edges[:-1].copy()
    if single:
        at_start = part_lo == edges[block]
        newest = np.full(len(base), np.iinfo(np.int64).min)
        np.maximum.at(newest, block[at_start], entry[piece][at_start])
        base = np.where(newest > np.iinfo(np.int64).min, newest, base)
    with np.errstate(over="ignore"):
        u = c[piece] * np.exp(rate * (entry[piece] - base[block]))
    if not np.isfinite(u).all():
        raise ValueError("the weights of the pool overflow: the gap between a block start and the newest parent is too long for this rate")
    return {"piece": piece, "lo": part_lo, "hi": part_hi, "block": block, "edges": edges, "base": base, "u": u}


def _block_slices(sorted_keys, n_blocks):
    """Start index of every block (and the end) in an array sorted by block: n_blocks + 1 values."""
    return np.searchsorted(sorted_keys, np.arange(n_blocks + 1), side="left")


def _term_pool(parts, hit_s, hit_clock, weight, rate, single, pool):
    """Add the pool weight of one term at every hit to pool: weight x exp(-rate x (clock - base)) x the sum of u of the alive parts."""
    edges, base = parts["edges"], parts["base"]
    n_blocks = len(edges) - 1
    at_end = parts["hi"] < edges[parts["block"] + 1]  # a part that ends at its block's end needs no end event: nothing is read after it
    times = np.concatenate([parts["lo"], parts["hi"][at_end]])
    delta = np.concatenate([parts["u"], -parts["u"][at_end]])
    order = np.argsort(times, kind="stable")
    times, delta = times[order], delta[order]
    event_start = np.searchsorted(times, edges, side="left")
    hit_start = np.searchsorted(hit_s, edges, side="left")
    for b in np.flatnonzero(hit_start[1:] > hit_start[:-1]):
        e0, e1, h0, h1 = event_start[b], event_start[b + 1], hit_start[b], hit_start[b + 1]
        if e1 == e0:
            continue
        total = np.cumsum(delta[e0:e1])
        last = np.searchsorted(times[e0:e1], hit_s[h0:h1], side="right")
        alive = np.where(last > 0, total[np.maximum(last - 1, 0)], 0.0)
        alive = np.maximum(alive, 0.0)
        if single:
            pool[h0:h1] += alive
        else:
            pool[h0:h1] += weight * np.exp(-rate * (hit_clock[h0:h1] - base[b])) * alive


def _term_hits(parts, hit_s, hit_clock, pool, weight, rate, single, n_pieces):
    """The expected hits one term adds to every piece: weight x u x the sum over the part's hits of exp(-rate (clock - base)) / pool."""
    edges, base = parts["edges"], parts["base"]
    part_sum = np.zeros(len(parts["piece"]))
    block_start = _block_slices(parts["block"], len(edges) - 1)
    hit_start = np.searchsorted(hit_s, edges, side="left")
    for b in np.flatnonzero((hit_start[1:] > hit_start[:-1]) & (block_start[1:] > block_start[:-1])):
        h0, h1, p0, p1 = hit_start[b], hit_start[b + 1], block_start[b], block_start[b + 1]
        q = 1.0 / pool[h0:h1] if single else np.exp(-rate * (hit_clock[h0:h1] - base[b])) / pool[h0:h1]
        suffix = _suffix_sums(q)
        first = np.searchsorted(hit_s[h0:h1], parts["lo"][p0:p1], side="left")
        last = np.searchsorted(hit_s[h0:h1], parts["hi"][p0:p1], side="left")
        part_sum[p0:p1] = suffix[first] - suffix[last]
    gain = parts["u"] * part_sum * (1.0 if single else weight)
    return np.bincount(parts["piece"], weights=gain, minlength=n_pieces)


def _exponential_hits(lo, hi, entry, c, bounds, hit_s, weights, rates_per_day, single):
    """Expected hits of every piece for an aging function that is a sum of decaying exponentials (see the module docstring)."""
    hit_clock = hit_s + 1  # the event second: the clock of load.simulate
    rates = np.asarray(rates_per_day, np.float64) / SECONDS_PER_DAY
    pool = np.zeros(len(hit_s))
    for weight, rate in zip(weights, rates):
        _term_pool(_parts(lo, hi, entry, c, bounds, rate, single), hit_s, hit_clock, float(weight), float(rate), single, pool)
    if not (np.isfinite(pool).all() and (pool > 0).all()):
        bad = np.flatnonzero(~(np.isfinite(pool) & (pool > 0)))[0]
        raise ValueError(f"no candidate parent has a positive weight at second {int(hit_s[bad])}: a hit needs a pool")
    expected = np.zeros(len(lo))
    for weight, rate in zip(weights, rates):
        parts = _parts(lo, hi, entry, c, bounds, rate, single)
        expected += _term_hits(parts, hit_s, hit_clock, pool, float(weight), float(rate), single, len(lo))
    return expected


# ---------------------------------------------------------------- the target
def expected_piece_hits(ages, hit_t, entry_sec, a, beta, aging, t0=None):
    """The expected number of hits of every age piece under the planted kernel (k + a)^beta and aging curve, one value per piece.

    ages is agekernel.age_pieces' dict (node, k, lo, seconds, age_bin, bounds, edges_seconds, n_bins; a piece covers the seconds
    lo .. lo + seconds - 1); hit_t the event seconds of the counted hits (ctx["hit_t"]); entry_sec the pool entry second of every
    node (ctx["entry_sec"]); aging ("piecewise", edges_days, values), ("exp", tau_days) or ("power", nu) as load.simulate takes
    them; t0 the window start, checked against ages["bounds"][0]. A hit at second t is placed at t - 1, where its parent was last at
    risk (the estimator's convention); the pool at that second is every piece alive then, with no node mask and no degree cut. The
    pieces keep the order of ages. The values add up to the number of hits. ValueError for a curve the target does not know, a
    piecewise curve whose edges are not the age edges, a hit outside the window or at a second without a candidate, and
    weights that are not finite.
    """
    node = np.asarray(ages["node"], np.int64)
    lo = np.asarray(ages["lo"], np.int64)
    hi = lo + np.asarray(ages["seconds"], np.int64)
    bounds = np.asarray(ages["bounds"], np.int64)
    entry = np.asarray(entry_sec, np.int64)[node]
    if t0 is not None and int(t0) != int(bounds[0]):
        raise ValueError(f"t0 = {int(t0)} is not the window start {int(bounds[0])}")
    if not (np.isfinite(a) and a > 0 and np.isfinite(beta)):
        raise ValueError(f"the kernel needs a finite a > 0 and a finite beta, got a = {a}, beta = {beta}")
    kind = _check_curve(aging, ages)
    hit_s = np.sort(np.asarray(hit_t, np.int64)) - 1
    if len(hit_s) == 0:
        return np.zeros(len(lo))
    if hit_s[0] < bounds[0] or hit_s[-1] >= bounds[-1]:
        raise ValueError(f"a hit lies outside the window {int(bounds[0])} .. {int(bounds[-1])}")
    with np.errstate(over="ignore", invalid="ignore"):
        c = (np.asarray(ages["k"], np.float64) + float(a)) ** float(beta)
    if not np.isfinite(c).all():
        raise ValueError(f"the kernel (k + a)^beta is not finite (a = {a}, beta = {beta})")
    if kind == "piecewise":
        values = np.asarray(aging[2], np.float64)
        return _step_hits(lo, hi, c * values[np.asarray(ages["age_bin"], np.int64)], hit_s)
    oldest = (int(hit_s[-1]) + 1 - int(entry.min())) / SECONDS_PER_DAY if len(entry) else 0.0
    weights, rates, single = _terms(aging, oldest + 1.0)
    return _exponential_hits(lo, hi, entry, c, bounds, hit_s, weights, rates, single)


def no_noise_fit(ctx, ages, rd, table, planted, beta, t0=None, node_mask=None):
    """The step estimator's value on the planted model with no noise: agefit.fit of the table with the hits replaced by their expectation.

    ctx, ages and rd are the net_context, age pieces and age_row of the network (rd built with the same node_mask, None when the
    network has no delayed parent), table = agefit.prepare(rd, n_bins), planted a dict with a, beta and aging (the spec the
    network was grown with), beta the fit's beta (1.0 or None for the joint fit) and t0 the window start. The expected hits of the
    pieces are summed into the cells of rd and the kept cells (k <= rd["k_trunc"]) replace the hits of table; the exposure is the
    data's own. The cells built here must equal rd["cells"] row for row (ValueError otherwise: a different node mask or window).
    Returns agefit.fit's dict (values, a, beta, converged, fit_note, ...); a table that cannot be fitted gives its fit_note.
    """
    expected = expected_piece_hits(ages, ctx["hit_t"], ctx["entry_sec"], planted["a"], planted["beta"], planted["aging"], t0)
    piece_keep = hit_keep = None
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        piece_keep, hit_keep = node_mask[np.asarray(ages["node"], np.int64)], node_mask[ctx["hit_parent"]]
        expected = expected[piece_keep]
    cells, _, piece_cell, _ = exposure.aggregate_pieces(ages, piece_keep, hit_keep)
    want = rd["cells"]
    if len(cells) != len(want) or any(not np.array_equal(cells[name].to_numpy(), want[name].to_numpy())
                                      for name in ("month", "k", "hits", "exposure_s")):
        raise ValueError("the cells of the expected hits are not the cells of the row: use the node mask of the row")
    in_cell = np.bincount(piece_cell, weights=expected, minlength=len(cells))
    return agefit.fit(agefit.reweight(table, in_cell[rd["kept_idx"]], table["expo"]), beta=beta)
