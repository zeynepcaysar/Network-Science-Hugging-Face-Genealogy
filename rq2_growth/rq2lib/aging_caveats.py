"""Shared caveat sentences of the Phase 7 notes that apply the aging curve; read from committed numbers files, never fitted.

Two sentences that every note which grows or predicts from the 12-step aging curve states in the same words:

- the degree cut: the curve is fitted only on parent-moments with at most k_trunc children, so it is extrapolated above the cut, for the
  largest hubs. read_cut reads k_trunc and hit_share of the joint headline rows of numbers_aging.csv; cut_sentence builds the sentence.
- the step lag: networks grown with the step curve at the simulator's default step carry the shift of the youngest age bins that the recovery
  check measures there. step_lag_sentence reads the stage-wide default_step and recovery_step and the mean relative error of bins 0 and 1 at the
  default step (step_beta1 and step_joint, every version) from numbers_aging_recovery.csv.

Every number comes from the numbers file and none is fixed in code. A missing file, version, name or row raises a ValueError that names the
file, so a stage that states the sentence stops before it writes anything.

    cut = read_cut(("full", "no_swarm", "quant_collapsed"))                               # {version: {"aging_k_trunc", "aging_hit_share"}}
    cut_sentence("the predicted shares", cut, ("full", "no_swarm", "quant_collapsed"))    # one sentence
    step_lag_sentence("the second fitness reading", ("full", "no_swarm", "quant_collapsed"))
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import note, stagekit

RQ = "rq2"
AGING_NUMBERS = "numbers_aging.csv"
RECOVERY_NUMBERS = "numbers_aging_recovery.csv"
CUT_FIT = "joint"       # the fit whose cut the notes state
CUT_SERIES = "headline"
STEP_SETTINGS = ("step_beta1", "step_joint")   # the settings of the recovery check that grow networks from the step curve
STEP_GROUP = "pooled"


def read_numbers(name, results=None):
    """The numbers file results/rq2/<name> (results: the folder instead of the results helper's rq2 folder) as a frame of text; ValueError
    naming the file when it is not there."""
    folder = Path(results) if results is not None else load.results_dir(RQ)
    path = folder / name
    if not path.is_file():
        raise ValueError(f"{name} not found in {folder} - run the stage that writes it first")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def number(frame, file_name, version, group, name, series=""):
    """The float of one numbers-file value; ValueError naming the file and the row when it is missing, not unique or not a number."""
    try:
        text = stagekit.number_of(frame, version, group, name, series)
        value = float(text)
    except (KeyError, ValueError) as e:
        raise ValueError(f"{file_name}: no usable value for {name} (version {version!r}, group {group!r}, series {series!r}): {e}") from e
    if not np.isfinite(value):
        raise ValueError(f"{file_name}: {name} (version {version!r}, group {group!r}, series {series!r}) is not finite")
    return value


def read_cut(versions, results=None):
    """{version: {"aging_k_trunc": int, "aging_hit_share": float}} of the joint headline rows of numbers_aging.csv: the cut of the aging curve
    (the largest degree the fit keeps) and the share of the edges of the dated parents that the fit holds."""
    frame = read_numbers(AGING_NUMBERS, results)
    out = {}
    for version in versions:
        out[version] = {"aging_k_trunc": int(number(frame, AGING_NUMBERS, version, CUT_FIT, "k_trunc", CUT_SERIES)),
                        "aging_hit_share": number(frame, AGING_NUMBERS, version, CUT_FIT, "hit_share", CUT_SERIES)}
    return out


def cut_sentence(subject, cut, versions):
    """One sentence on the degree cut of the aging curve behind subject (a noun phrase, e.g. 'the predicted shares'): fitted only at or below
    k_trunc children, applied above it where it was not fitted, so extrapolated for the largest hubs; cut is read_cut's result."""
    parts = [f"{cut[v]['aging_k_trunc']:,} children on `{v}`, holding {note.percent(cut[v]['aging_hit_share'])} of the edges of the dated parents"
             for v in versions]
    return (f"The aging curve behind {subject} is fitted only on parent-moments with at most k_trunc children (the cut of its fit: "
            + "; ".join(parts) + ") and is applied above the cut, where it was not fitted, so it is extrapolated for the largest hubs; "
            "this is stated here and changes no value of this note.")


def range_text(values):
    """'3.1% to 6.2%': the smallest and the largest value as percent ('3.1%' when they are equal to the printed digit)."""
    low, high = note.percent(min(values)), note.percent(max(values))
    return low if low == high else f"{low} to {high}"


def step_lag_sentence(subject, versions, results=None):
    """Two sentences on the step lag: networks grown for subject with the 12-step curve at the simulator's default step carry the youngest-bin
    shift of the recovery check, with the range over versions and settings of the mean relative error of the step value against the no-noise
    target in age bins 0 and 1, and a pointer to the exact in-batch draws in aging_recovery.md."""
    frame = read_numbers(RECOVERY_NUMBERS, results)
    default = number(frame, RECOVERY_NUMBERS, "", "", "default_step")
    recovery = number(frame, RECOVERY_NUMBERS, "", "", "recovery_step")
    errors = {b: [number(frame, RECOVERY_NUMBERS, v, STEP_GROUP, f"bin{b}_default_rel_error", s) for v in versions for s in STEP_SETTINGS]
              for b in (0, 1)}
    return (f"Networks grown for {subject} with the 12-step curve at the simulator's default step ({default:g}) carry the shift of the "
            f"youngest age bins that the recovery check measures there: the mean relative error of the step value against the no-noise target is "
            f"{range_text(errors[0])} in age bin 0 and {range_text(errors[1])} in age bin 1 over {', '.join(versions)} and the settings "
            f"{' and '.join(STEP_SETTINGS)}. The recovery check grows its networks at a step of {recovery:g}, and `results/rq2/aging_recovery.md` "
            "gives the exact in-batch draws.")
