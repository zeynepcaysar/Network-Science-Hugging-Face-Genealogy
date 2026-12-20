"""The rule that says whether a rung fails a statistic (D-06, D-08, D-09, D-15), and the gate for networks with aging (D-07).

D-06: a rung fails a statistic when the real value lies outside the central 95% of the values of its simulated networks. The limits are
the 2.5 and the 97.5 percentile (numpy's linear interpolation, BAND); a real value exactly on a limit is inside. Alongside the verdict
score() gives the direction of the real value against the band and the size of the miss against the ensemble median, so rungs can be
compared when all of them fail. A value that is not finite is counted out (n_nan); when none is finite there is no estimate, and that is
never a pass (fails is None, direction "none").

D-08, D-15: COUNTED names the five statistics that count; SHOWN the ones that are shown and do not count; DIAGNOSTIC the tail slope, which
diagnostic() returns with median, band and direction and nothing that could be read as a fail or a vote.

D-09 with D-06 (confirmed by the owner on 2026-12-20, plan 08-05, before any degree-shape value existed): degree shape is a distance
between two CCDFs, so the real network's distance to itself would be 0 and D-06 has nothing to read. score_shape() therefore measures every
network against a reference, SHAPE_REFERENCE: the pointwise median CCDF of the rung's own networks (each simulated network against the
median of the others, the real one against the median of all), and the rung fails when the real network's distance lies strictly above the
SHAPE_PCT percentile of the simulated distances. The answer is written out in SHAPE_DECISION. The rule is closed: a change of
SHAPE_REFERENCE, SHAPE_PCT or score_shape() changes rule_stamp() and needs a new decision of the owner (D-07).

D-07 (rule fixed here, degree shape closed in plan 08-05, rule_stamp() of the closed module is the stamp that every scoring run shows): M3 against the joint fit. closeness() is |real - ensemble median| over |real|
(the distance itself for degree shape, the absolute difference when the real value is 0); the width of a rung's own band never enters
it. vote() gives a statistic to the closer rung, or to neither when the two are equal to TIE_DIGITS significant digits. verdict() names
a rung only when it wins at least MIN_WINS of the five COUNTED statistics on all three versions, and otherwise returns NOT_SEPARATED, and
it refuses an incomplete table. second_reading() is the same count for a forecast, which can lack a statistic: a statistic that was not
scored gives no vote and is named with its reason, MIN_WINS stays as it is (so a missing statistic never makes a win easier), and a
version with fewer than MIN_WINS scored statistics reads as not comparable. rule_stamp() identifies the code of this module, so that a
later change shows.

Which statistics of a network with aging may be read is a second matter, fixed here too: SHAPE_DECISION holds the owner's answer on degree
shape, written by plan 08-05. While it is empty require_decision refuses a network grown with aging, and refuses the call without a
network, so no statistic of a network with aging can be read by accident; with the text written the gate is open.

    got = validation_rule.score(real, values)    # n_valid, n_nan, median, lo, hi, fails, direction, miss, miss_rel
    got = validation_rule.score_shape(real_curve, curves)   # n_valid, n_nan, median, limit, d_real, fails, direction, x, closeness, d_sim
    validation_rule.vote(closeness(real, m3_median), closeness(real, joint_median))    # "M3", "joint" or "tie"
    validation_rule.verdict(votes)               # votes[version][statistic]: {winner, wins, text}
    validation_rule.require_decision(net)        # ValueError naming D-07 for a network with aging while SHAPE_DECISION is empty
"""
import ast
import hashlib
from pathlib import Path

import numpy as np

COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")  # D-08: depth is the mean over the four families, one vote
SHOWN = ("young_share", "depth:Llama", "depth:Mistral", "depth:Qwen", "depth:Gemma")  # D-08: shown, not counted (the age curve nearly fixes the young share)
DIAGNOSTIC = ("tail_slope",)                         # D-15: a row of the table, never a fail and never a vote
VERSIONS = ("full", "no_swarm", "quant_collapsed")   # the three network versions; every verdict needs all of them (load.VERSIONS, not imported)
BAND = (2.5, 97.5)                                   # D-06: percentiles of the central 95%
SHAPE_REFERENCE = "median of the rung's own networks"  # D-09 with D-06, confirmed by the owner 2026-12-20: the CCDF that distances are measured from
SHAPE_PCT = 95.0                                     # D-09 with D-06, confirmed by the owner 2026-12-20: one-sided, the same 5% error rate as the two-sided band
MIN_WINS = 3                                         # D-07: "most" of the five counted statistics, on every version
TIE_DIGITS = 3                                       # D-07: two closeness values equal to this many significant digits give no vote
NOT_SEPARATED = "the held-out data do not separate them"  # D-07: the text of a verdict without a winner, exactly
NOT_COMPARABLE = f"the two cannot be compared: fewer than {MIN_WINS} counted statistics were scored on"  # second_reading: a version with too few
RUNGS = ("M3", "joint")                              # the two rungs that D-07 compares
VOTES = RUNGS + ("tie",)                             # what vote() returns
NOT_SCORED = "not scored"                            # a statistic that second_reading may be given without a value (a forecast can lack one)
SHAPE_DECISION = ("2026-12-20, the owner: a rung fails on degree shape when the largest gap of the real network's CCDF to the median of the "
                  "rung's own networks is larger than that of 95% of its simulated networks (the owner was asked \"Should a model fail on degree "
                  "shape when the real network is further from its median curve than 95% of its own simulations?\" and answered \"yes to all\").")  # D-07: the text of the decision; the gate for a network with aging opens with it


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
    """Degree shape of one real curve against the curves of one rung's networks (D-09 with D-06, as the owner confirmed it; see the module text).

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


# ---------------------------------------------------------------- closeness, votes, verdict (D-07)
def closeness(real, median):
    """How far an ensemble median is from the real value: |real - median| / |real|; the absolute difference when the real value is 0.

    NaN when either value is not finite. The spread of the ensemble does not enter: only its median does, so a wide band cannot look close.
    For degree shape the closeness is the distance d_real of score_shape and not this function.
    """
    real, median = float(real), float(median)
    if not (np.isfinite(real) and np.isfinite(median)):
        return float("nan")
    gap = abs(real - median)
    return gap / abs(real) if real != 0.0 else gap


def closeness_basis(real):
    """What closeness() divides by for this real value: "relative", or "absolute (the real value is 0)", to be stated beside the number."""
    return "absolute (the real value is 0)" if float(real) == 0.0 else "relative"


def _rounded(value):
    """The value to TIE_DIGITS significant digits."""
    return float(f"{value:.{TIE_DIGITS - 1}e}")


def vote(c_m3, c_joint):
    """"M3" or "joint" for the smaller closeness, "tie" when they are equal to TIE_DIGITS significant digits or either is not finite.

    ValueError for a negative closeness (a distance cannot be negative).
    """
    c_m3, c_joint = float(c_m3), float(c_joint)
    if not (np.isfinite(c_m3) and np.isfinite(c_joint)):
        return "tie"
    if c_m3 < 0 or c_joint < 0:
        raise ValueError(f"closeness is a distance and cannot be negative, got {c_m3} and {c_joint}")
    a, b = _rounded(c_m3), _rounded(c_joint)
    return "tie" if a == b else "M3" if a < b else "joint"


def _checked(votes, allow_not_scored):
    """The votes as {version: {statistic: vote}} after refusing a missing or unknown version or statistic and an unknown vote."""
    unknown = sorted(str(v) for v in votes if v not in VERSIONS)
    if unknown:
        raise ValueError(f"unknown version {unknown}: the three versions are {list(VERSIONS)}")
    for version in VERSIONS:
        if version not in votes:
            raise ValueError(f"the votes of version {version} are missing: a verdict needs all three versions")
        row = votes[version]
        for statistic in COUNTED:
            if statistic not in row:
                raise ValueError(f"the vote on {statistic} is missing for version {version}: all five counted statistics are needed")
        for statistic in row:
            if statistic not in COUNTED:
                raise ValueError(f"{statistic} is not a counted statistic ({list(COUNTED)}) and has no vote (version {version})")
        for statistic in COUNTED:
            if row[statistic] not in VOTES and not (allow_not_scored and row[statistic] == NOT_SCORED):
                raise ValueError(f"vote {row[statistic]!r} on {statistic} for version {version} is not one of {list(VOTES)}"
                                 + (f" or {NOT_SCORED!r}" if allow_not_scored else ""))
    return votes


def _counts(votes):
    """({version: {"M3": n, "joint": n, "tie": n}}, {version: number of statistics scored}) of checked votes."""
    wins = {v: {r: sum(1 for s in COUNTED if votes[v][s] == r) for r in VOTES} for v in VERSIONS}
    return wins, {v: sum(wins[v].values()) for v in VERSIONS}


def _winner(wins):
    """The rung with at least MIN_WINS wins on every version, or None (two rungs cannot both have it: MIN_WINS is more than half of five)."""
    for rung in RUNGS:
        if all(wins[v][rung] >= MIN_WINS for v in VERSIONS):
            return rung
    return None


def _winner_text(rung, wins, n_scored):
    other = RUNGS[1 - RUNGS.index(rung)]
    names = {"M3": "M3", "joint": "the joint fit"}
    per = ", ".join(f"{v} {wins[v][rung]} of {n_scored[v]}" for v in VERSIONS)
    text = f"{names[rung]} is closer to the real network than {names[other]} on at least {MIN_WINS} counted statistics on every version ({per})."
    return text[0].upper() + text[1:]


def verdict(votes):
    """The rule of D-07 on the complete table votes[version][statistic] ("M3", "joint" or "tie"): {winner, wins, text}.

    winner is "M3" or "joint" when that rung wins at least MIN_WINS of the five COUNTED statistics on every one of the three versions,
    otherwise None; wins is {version: {"M3": n, "joint": n, "tie": n}}; text is a sentence for a winner and exactly NOT_SEPARATED
    without one. ValueError when a version or a statistic is missing, when a statistic does not count, or when a vote is not one of
    "M3", "joint", "tie": a gap is never read as a tie.
    """
    votes = _checked(votes, False)
    wins, n_scored = _counts(votes)
    winner = _winner(wins)
    return {"winner": winner, "wins": wins, "text": NOT_SEPARATED if winner is None else _winner_text(winner, wins, n_scored)}


def second_reading(votes, reasons):
    """The same count for a table that may lack statistics (the forecast): {winner, wins, n_scored, not_scored, comparable, text}.

    An entry may also be "not scored", with its text in reasons[version][statistic] (ValueError without one); it gives no vote. The rule
    stays MIN_WINS wins on every version, however many statistics were scored. A version with fewer than MIN_WINS scored statistics
    makes the two not comparable: winner None and the text NOT_COMPARABLE with that version and its number. The text always ends with
    what was not scored and why (nothing is added when everything was scored, so the text then equals that of verdict).
    """
    votes = _checked(votes, True)
    not_scored = []
    for version in VERSIONS:
        for statistic in COUNTED:
            if votes[version][statistic] == NOT_SCORED:
                reason = reasons.get(version, {}).get(statistic)
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"{statistic} was not scored for version {version} and gives no reason: say why")
                not_scored.append({"version": version, "statistic": statistic, "reason": reason})
    wins, n_scored = _counts(votes)
    short = [v for v in VERSIONS if n_scored[v] < MIN_WINS]
    winner = None if short else _winner(wins)
    if short:
        text = NOT_COMPARABLE + " " + ", ".join(f"{v} ({n_scored[v]} scored)" for v in short)
    else:
        text = NOT_SEPARATED if winner is None else _winner_text(winner, wins, n_scored)
    if not_scored:
        text += ". What was not scored: " + "; ".join(f"{e['version']} {e['statistic']} ({e['reason']})" for e in not_scored) + "."
    return {"winner": winner, "wins": wins, "n_scored": n_scored, "not_scored": not_scored, "comparable": not short, "text": text}


def rule_stamp(source=None):
    """md5 over the syntax tree of this module without its docstrings: a change of code or of a constant changes it, a comment does not.

    source is the text of the module (the file itself when None); it is a parameter so that the stamp can be tested on an edited copy.
    """
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8") if source is None else source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return hashlib.md5(ast.dump(tree).encode("utf-8"), usedforsecurity=False).hexdigest()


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
