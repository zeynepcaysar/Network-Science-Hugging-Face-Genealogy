"""The rule that says whether a rung fails a statistic (D-06, D-08, D-09, D-15), and the gate for networks with aging (D-07).

D-06: a rung fails a statistic when the real value lies outside the central 95% of the values of its simulated networks. The limits are
the 2.5 and the 97.5 percentile (numpy's linear interpolation, BAND); a real value exactly on a limit is inside. Alongside the verdict
score() gives the direction of the real value against the band and the size of the miss against the ensemble median, so rungs can be
compared when all of them fail. A value that is not finite is counted out (n_nan); when none is finite there is no estimate, and that is
never a pass (fails is None, direction "none").

D-08, D-15: COUNTED names the five statistics that count; SHOWN the ones that are shown and do not count; DIAGNOSTIC the tail slope, which
diagnostic() returns with median, band and direction and nothing that could be read as a fail or a vote.

D-09 with D-06 (a WORKING ASSUMPTION, NOT confirmed by the owner; plan 08-05 asks): degree shape is a distance between two CCDFs, so the
real network's distance to itself would be 0 and D-06 has nothing to read. score_shape() therefore measures every network against a
reference, SHAPE_REFERENCE: the pointwise median CCDF of the rung's own networks (each simulated network against the median of the
others, the real one against the median of all), and the rung fails when the real network's distance lies strictly above the SHAPE_PCT
percentile of the simulated distances. SHAPE_REFERENCE and SHAPE_PCT are the only places that name the reading; if the owner decides
otherwise, only these two constants and score_shape() change.

D-07 (closed in plan 08-05): which of M3 and the joint fit is closer to the real value, and the degree-shape statistic, are fixed in code
before the first aged network is scored. SHAPE_DECISION is empty until that plan writes it. While it is empty require_decision refuses a
network grown with aging, and refuses the call without a network, so no statistic of a network with aging can be read by accident.

    got = validation_rule.score(real, values)    # n_valid, n_nan, median, lo, hi, fails, direction, miss, miss_rel
    got = validation_rule.score_shape(real_curve, curves)   # n_valid, n_nan, median, limit, d_real, fails, direction, x, closeness, d_sim
    validation_rule.require_decision(net)        # ValueError naming D-07 for a network with aging while SHAPE_DECISION is empty
"""
import numpy as np

COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")  # D-08: depth is the mean over the four families, one vote
SHOWN = ("young_share", "depth:Llama", "depth:Mistral", "depth:Qwen", "depth:Gemma")  # D-08: shown, not counted (the age curve nearly fixes the young share)
DIAGNOSTIC = ("tail_slope",)                         # D-15: a row of the table, never a fail and never a vote
VERSIONS = ("full", "no_swarm", "quant_collapsed")   # the three network versions; every verdict needs all of them (load.VERSIONS, not imported)
BAND = (2.5, 97.5)                                   # D-06: percentiles of the central 95%
SHAPE_REFERENCE = "median of the rung's own networks"  # D-09 with D-06, working assumption: the CCDF that distances are measured from
SHAPE_PCT = 95.0                                     # D-09 with D-06, working assumption: one-sided, the same 5% error rate as the two-sided band
MIN_WINS = 3                                         # D-07: "most" of the five counted statistics, on every version
TIE_DIGITS = 3                                       # D-07: two closeness values equal to this many significant digits give no vote
NOT_SEPARATED = "the held-out data do not separate them"  # D-07: the text of a verdict without a winner, exactly
SHAPE_DECISION = ""                                  # D-07: empty until plan 08-05 closes the rule; then the text of the decision


def score(real, values):
    """The verdict of one real value against the simulated values of one rung and statistic.

    Returns {n_valid, n_nan, median, lo, hi, fails, direction, miss, miss_rel}: lo and hi the BAND percentiles of the finite values;
    fails True when real < lo or real > hi, False otherwise, None when no value is finite; direction "above" or "below" when real is
    outside the band, "inside" when it is not, "none" without an estimate; miss = real - median (signed, so the direction of the miss
    is visible) and miss_rel = miss / |real| (NaN for a real value of 0). ValueError when the real value is not finite.
    """
    real = float(real)
    if not np.isfinite(real):
        raise ValueError(f"the real value must be finite, got {real}")
    values = np.asarray(values, np.float64).ravel()
    valid = values[np.isfinite(values)]
    out = {"n_valid": int(len(valid)), "n_nan": int(len(values) - len(valid))}
    if len(valid) == 0:
        nan = float("nan")
        out.update(median=nan, lo=nan, hi=nan, fails=None, direction="none", miss=nan, miss_rel=nan)
        return out
    lo, hi = (float(x) for x in np.percentile(valid, BAND))
    median = float(np.median(valid))
    direction = "above" if real > hi else "below" if real < lo else "inside"
    miss = real - median
    out.update(median=median, lo=lo, hi=hi, fails=bool(direction != "inside"), direction=direction, miss=miss,
               miss_rel=miss / abs(real) if real != 0.0 else float("nan"))
    return out


def diagnostic(real, values):
    """The tail slope (D-15): {role, n_valid, n_nan, median, lo, hi, direction, miss, miss_rel}, and no fail, no closeness, no vote."""
    got = score(real, values)
    return {"role": "diagnostic", **{key: got[key] for key in ("n_valid", "n_nan", "median", "lo", "hi", "direction", "miss", "miss_rel")}}


def _padded(rows, width):
    """The rows as one array of the given width; a curve ends where its largest x ends, so the rest is 0 (no mass beyond it)."""
    grid = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        grid[i, :len(row)] = row
    return grid


def _median_without_each(grid):
    """Row s of the result is the pointwise median of the rows of grid without row s (n >= 2), from one sort per column."""
    n = len(grid)
    order = np.argsort(grid, axis=0, kind="stable")
    ordered = np.take_along_axis(grid, order, axis=0)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(n)[:, None], grid.shape), axis=0)
    # place i of the rows left over is place i of the sorted rows when it lies before the removed one, and place i + 1 otherwise
    if n % 2 == 0:
        i = (n - 2) // 2
        return np.take_along_axis(ordered, i + (rank <= i), axis=0)
    k = (n - 1) // 2
    low, high = np.take_along_axis(ordered, k - 1 + (rank <= k - 1), axis=0), np.take_along_axis(ordered, k + (rank <= k), axis=0)
    return (low + high) / 2


def score_shape(real_curve, curves):
    """Degree shape of one real curve against the curves of one rung's networks (D-09 with D-06, a working assumption; see the module text).

    A curve is P(K >= x | K >= 1) for x = 1 to its largest x; shorter curves are padded with 0. Each simulated network's distance d_sim is
    the largest absolute gap to the pointwise median of the other networks; the real network's d_real is the largest gap to the median of
    all of them. Returns {n_valid, n_nan, median, limit, d_real, fails, direction, x, closeness, miss, miss_rel, d_sim}: median the
    median of d_sim, limit its SHAPE_PCT percentile, fails True when d_real is strictly above the limit (equal is no fail), direction
    "real tail heavier" or "real tail lighter" at the place x (1-based) of the largest gap ("equal" when d_real is 0), closeness = d_real,
    miss = d_real - median. A curve that is empty or not finite is counted out; fewer than two valid curves give no estimate (fails None,
    direction "none"). ValueError when the real curve is empty or not finite.
    """
    real = np.asarray(real_curve, np.float64).ravel()
    if len(real) == 0 or not np.isfinite(real).all():
        raise ValueError("the real curve must be finite and not empty")
    rows = [np.asarray(curve, np.float64).ravel() for curve in curves]
    valid = [row for row in rows if len(row) and np.isfinite(row).all()]
    out = {"n_valid": len(valid), "n_nan": len(rows) - len(valid)}
    if len(valid) < 2:
        nan = float("nan")
        out.update(median=nan, limit=nan, d_real=nan, fails=None, direction="none", x=0, closeness=nan, miss=nan, miss_rel=nan, d_sim=np.array([]))
        return out
    width = max(len(real), max(len(row) for row in valid))
    grid = _padded(valid, width)
    gap = _padded([real], width)[0] - np.median(grid, axis=0)
    x = int(np.argmax(np.abs(gap)))
    d_real = float(abs(gap[x]))
    d_sim = np.abs(grid - _median_without_each(grid)).max(axis=1)
    median, limit = float(np.median(d_sim)), float(np.percentile(d_sim, SHAPE_PCT))
    direction = "equal" if d_real == 0.0 else "real tail heavier" if gap[x] > 0 else "real tail lighter"
    out.update(median=median, limit=limit, d_real=d_real, fails=bool(d_real > limit), direction=direction, x=x + 1, closeness=d_real,
               miss=d_real - median, miss_rel=(d_real - median) / d_real if d_real != 0.0 else float("nan"), d_sim=d_sim)
    return out


def require_decision(net=None):
    """Return None when the statistics of this network may be read; ValueError naming D-07 otherwise.

    Allowed: any network once SHAPE_DECISION is written; before that, a network without aging (meta["aging"] is None or absent, as on
    a loaded network). Refused before that: a network with aging, and no network at all.
    """
    if SHAPE_DECISION:
        return None
    if net is not None and net.meta.get("aging") is None:
        return None
    what = "no network" if net is None else f"a network grown with aging {net.meta['aging']!r}"
    raise ValueError(f"D-07: {what}: the statistics of a network with aging are read only after the rule of plan 08-05 is closed "
                     "(validation_rule.SHAPE_DECISION is empty)")
