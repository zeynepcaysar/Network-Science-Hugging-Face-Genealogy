"""The rule that says whether a rung fails a statistic (D-06), and the gate for networks with aging (D-07).

D-06: a rung fails a statistic when the real value lies outside the central 95% of the values of its simulated networks. The limits are
the 2.5 and the 97.5 percentile (numpy's linear interpolation, BAND); a real value exactly on a limit is inside. Alongside the verdict
score() gives the direction of the real value against the band and the size of the miss against the ensemble median, so rungs can be
compared when all of them fail. A value that is not finite is counted out (n_nan); when none is finite there is no estimate, and that is
never a pass (fails is None, direction "none").

D-07 (closed in plan 08-05): which of M3 and the joint fit is closer to the real value, and the degree-shape statistic, are fixed in code
before the first aged network is scored. SHAPE_DECISION is empty until that plan writes it. While it is empty require_decision refuses a
network grown with aging, and refuses the call without a network, so no statistic of a network with aging can be read by accident.

    got = validation_rule.score(real, values)    # n_valid, n_nan, median, lo, hi, fails, direction, miss, miss_rel
    validation_rule.require_decision(net)        # ValueError naming D-07 for a network with aging while SHAPE_DECISION is empty
"""
import numpy as np

BAND = (2.5, 97.5)       # D-06: percentiles of the central 95%
SHAPE_DECISION = ""      # D-07: empty until plan 08-05 closes the rule; then the text of the decision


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
