"""Which rungs with fitness the forecast may grow: the outcome of the check on planted networks, read from its numbers file (MODEL-04; CR-01 and WR-01 of the Phase 8 review).

rq2_growth/forecast_check.py plants networks, forecasts them as rq2_growth/forecast.py forecasts the real one and writes results/rq2/numbers_forecast_check.csv. forecast.py
asks here before it makes a task of M2 or M3: a rung that is not accepted reads "no estimate" with its figures as the reason. The rule was fixed before any code or result
(correction brief, 2026-12-27) and is applied by accept() alone:

    a rung is accepted when its fails, of N_NETWORKS x 5 counted statistics, are at most the 97.5% point of a binomial with that number of trials and the pooled fail rate of
    the two controls (at least MIN_RATE), and when the mean over its networks of (planted - forecast median) / planted for the top-10 share lies within MAX_ERROR of 0
"""
import numpy as np
import pandas as pd
from scipy import stats

import load

RQ = "rq2"
NAME = "numbers_forecast_check"
STAGE = "rq2_growth/forecast_check.py"
JUDGED = ("M2", "M3")            # the rungs with fitness
CONTROLS = ("M1", "joint")       # the rungs without fitness: their fail rate is what the refit of the parameters alone costs
N_NETWORKS = 12
N_FORECASTS = 40
MIN_RATE = 0.05
QUANTILE = 0.975
MAX_ERROR = 0.10
IN_USE = {"M2": 2, "M3": 1}      # the attempt of forecast_check.ATTEMPTS that the forecast of a rung would take. For M2 that is the last one. The second attempt for M3 reads its a and its
#                                  age curve again, and the correction brief of 2026-12-27 does not let the parameters of M3 change. No attempt was accepted, so neither rung is forecast
CONTROL_ATTEMPT = 1              # the controls have no fitness, so the revision did not touch them: they were planted once


def limit_of(control_fails, trials, n):
    """(rate, limit): the pooled fail rate of the controls, at least MIN_RATE, and the 97.5% point of a binomial of n trials with it."""
    rate = max(MIN_RATE, control_fails / trials)
    return rate, int(stats.binom.ppf(QUANTILE, n, rate))


def error_text(error):
    """The mean error of the top-10 share in words; it cannot be formed when a planted network has no estimate."""
    return f"the top-10 share is off by {error:+.1%} on average" if np.isfinite(error) else "the mean error of the top-10 share cannot be formed, because a planted network has no estimate"


def accept(fails, limit, error):
    """(accepted, why not) of one rung."""
    why = []
    if not fails <= limit:
        why.append(f"{fails} fails are more than {limit}")
    if not abs(error) <= MAX_ERROR:   # a missing error is no pass
        why.append(error_text(error) + (f", more than {MAX_ERROR:.0%}" if np.isfinite(error) else ""))
    return not why, "; ".join(why)


def path_of_file():
    return load.results_dir(RQ) / f"{NAME}.csv"


def outcome(rung, attempt=None):
    """{"accepted", "attempt", "fails", "trials", "limit", "error", "why"} of an attempt of a rung in the committed file; None: the one in use (IN_USE).

    FileNotFoundError naming the stage when the check has not run; ValueError for a file of a test run or without the rung.
    """
    if rung not in JUDGED:
        raise ValueError(f"only {JUDGED} are judged, not {rung!r}")
    path = path_of_file()
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run {STAGE}: a rung with fitness is forecast only after the check on planted networks")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(frame.loc[frame["name"] == "provisional", "value"]) != {"False"}:
        raise ValueError(f"{path} is the output of a test run; run {STAGE} without --provisional")
    attempt = IN_USE[rung] if attempt is None else attempt
    value = frame[(frame["series"] == rung) & (frame["family"] == f"attempt {attempt}")].set_index("name")["value"]
    if "accepted" not in value.index:
        raise ValueError(f"{path} has no outcome for attempt {attempt} of {rung}; run {STAGE}")
    return {"accepted": value["accepted"] == "True", "attempt": attempt, "fails": int(value["fails"]), "trials": int(value["trials"]),
            "limit": int(value["limit"]), "error": float(value["top10_error"] or np.nan), "why": value["why"]}


def attempts_text(rung):
    """Every attempt of a rung in the committed file, in words: "attempt 1: 34 of 60 comparisons fail, at most 26 may: not accepted (...)"."""
    frame = pd.read_csv(path_of_file(), dtype=str, keep_default_na=False)
    names = frame.loc[(frame["series"] == rung) & (frame["name"] == "accepted"), "family"]
    out = []
    for attempt in sorted(int(name.split()[-1]) for name in names):
        got = outcome(rung, attempt)
        out.append(f"attempt {attempt}: {got['fails']} of {got['trials']} comparisons fail, at most {got['limit']} may: " + ("accepted" if got["accepted"] else f"not accepted ({got['why']})"))
    return ", ".join(out)


def _numbers(frame=None):
    """The committed numbers of the check, or the ones that the check is about to write; None when it has not run or only a test run is there."""
    if frame is None:
        if not path_of_file().is_file():
            return None
        frame = pd.read_csv(path_of_file(), dtype=str, keep_default_na=False)
    return None if set(frame.loc[frame["name"] == "provisional", "value"].astype(str)) != {"False"} else frame


def _of(frame, rung, attempt):
    """{name: value} of one attempt of one rung."""
    mine = frame[(frame["series"] == rung) & (frame["family"] == f"attempt {attempt}")]
    return dict(zip(mine["name"], mine["value"]))


def control_fails():
    """{control: (fails, comparisons)}: how often networks that were grown by a rung without fitness miss their own forecast. ValueError when the file does not have them."""
    path = path_of_file()
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run {STAGE}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    got = {rung: _of(frame, rung, CONTROL_ATTEMPT) for rung in CONTROLS}
    if not all({"fails", "trials"} <= set(value) for value in got.values()):
        raise ValueError(f"{path} has no fails of the controls {CONTROLS}; run {STAGE}")
    return {rung: (int(value["fails"]), int(value["trials"])) for rung, value in got.items()}


def planted_a(rung="M3", attempt=1):
    """{"planted", "mean", "lo", "hi", "networks"} of the offset a of a rung in the check: what the networks were grown with and what the refit gave back; None without the file.

    In attempt 1 the a of M3 is that of the age curve with beta fixed at 1, which is fitted without fitness, as in every table of the ladder.
    """
    frame = _numbers()
    got = {} if frame is None else _of(frame, rung, attempt)
    values = [float(value) for name, value in got.items() if name.startswith("refit_a_")]
    if not values or "planted_a" not in got:
        return None
    return {"planted": float(got["planted_a"]), "mean": float(np.mean(values)), "lo": min(values), "hi": max(values), "networks": len(values)}


def closed_text(frame=None):
    """Both reasons why M3 has no forecast: attempt 2 was not accepted, and it was not open to the forecast whatever its outcome; "" when attempt 2 is not in the numbers.

    frame: the numbers that forecast_check.py is about to write; None for the committed ones.
    """
    if frame is None:
        frame = _numbers()
    used, last = ({}, {}) if frame is None else (_of(frame, "M3", IN_USE["M3"]), _of(frame, "M3", 2))
    if "accepted" not in used or "accepted" not in last or IN_USE["M3"] == 2 or str(used["accepted"]) == "True":
        return ""
    fails = lambda got: f"{got['fails']} of {got['trials']} comparisons fail, at most {got['limit']} may"  # noqa: E731
    lost = [name for name in last if name.startswith("refit_note_")]
    if str(last["accepted"]) == "True":
        first = f"was accepted ({fails(last)})"
    elif int(last["fails"]) <= int(last["limit"]) and lost:
        first = (f"was not accepted: {fails(last)}, but the refit of {len(lost)} of its {N_NETWORKS} planted networks did not converge, so the mean error of the top-10 share, which the "
                 "acceptance needs, was not formed")
    else:
        first = f"was not accepted: {fails(last)}"
    also = "But it" if str(last["accepted"]) == "True" else "And it"
    return (f"M3 has no forecast although its revised reading was tried. The forecast would take attempt {IN_USE['M3']} for M3, which was not accepted ({fails(used)}). Attempt 2 {first}. "
            f"{also} could not have been used in any case: it reads the a and the age curve of M3 again, which changes the parameters of M3, and the decision of 2026-12-27 on the correction did "
            "not allow that. For M3 attempt 2 was a test of the method only.")


def refusal(rung):
    """"" when the forecast may grow the rung, else the reason of its "no estimate" rows."""
    if outcome(rung)["accepted"]:
        return ""
    return f"no estimate: the fitness of the models at the cutoff did not pass the check on planted networks ({attempts_text(rung)}, forecast_check.md)"
