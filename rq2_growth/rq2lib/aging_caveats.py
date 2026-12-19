"""Shared caveat sentences of the Phase 7 notes that apply the aging curve; read from committed numbers files, never fitted.

Two sentences that every note which grows or predicts from the 12-step aging curve states in the same words:

- the degree cut: the curve is fitted only on parent-moments with at most k_trunc children, so it is extrapolated above the cut, for the
  largest hubs. read_cut reads k_trunc and hit_share of the joint headline rows of numbers_aging.csv; cut_sentence builds the sentence.
- the step lag: networks grown with the step curve at the simulator's default step carry the shift of the youngest age bins that the recovery
  check measures there. step_lag_sentence reads the stage-wide default_step and recovery_step and the mean relative error of bins 0 and 1 at the
  default step (step_beta1 and step_joint, every version) from numbers_aging_recovery.csv.
- the recovery verdict: read_recovery is the one reader of the recovery check for the notes that say how it came out (releases.py,
  aging_groups.py): the counts of the asserted step bins of aging_recovery.csv and stage_passes of numbers_aging_recovery.csv, the stage's own
  verdict. A stage can fail on a shape parameter, a flagged quantity or a network without an estimate with every step bin passed, so "passed"
  is taken from stage_passes, never from the bins alone.

Every number comes from the numbers file and none is fixed in code. A missing file, version, name or row raises a ValueError that names the
file, so a stage that states the sentence stops before it writes anything. The recovery readers refuse a provisional table or numbers file
(a subset or a shortened run is not the outcome of the check) and a numbers file without stage_passes (an old file does not say whether the
stage passed; a missing verdict is an error, not a pass).

    cut = read_cut(("full", "no_swarm", "quant_collapsed"))                               # {version: {"aging_k_trunc", "aging_hit_share"}}
    cut_sentence("the predicted shares", cut, ("full", "no_swarm", "quant_collapsed"))    # one sentence
    step_lag_sentence("the second fitness reading", ("full", "no_swarm", "quant_collapsed"))
    read_recovery()          # None (no table), or {"n_bins", "n_failed", "n_young", "stage_passes"}
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import aging_note, note, stagekit
from rq2lib.numbers import as_bool

RQ = "rq2"
AGING_NUMBERS = "numbers_aging.csv"
RECOVERY_NUMBERS = "numbers_aging_recovery.csv"
RECOVERY_TABLE = "aging_recovery.csv"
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


def read_recovery_numbers(results=None):
    """numbers_aging_recovery.csv as a frame of text (results as in read_numbers), refused when it is not the outcome of a finished run.

    ValueError naming the file when it is missing, has no provisional row, is marked provisional, or has no stage_passes row (the verdict of
    the stage; an old file without it does not say whether the stage passed).
    """
    frame = read_numbers(RECOVERY_NUMBERS, results)
    try:
        provisional = as_bool(stagekit.number_of(frame, "", "", "provisional"))
    except (KeyError, ValueError) as e:
        raise ValueError(f"{RECOVERY_NUMBERS} has no usable provisional row: {e}") from e
    if provisional:
        raise ValueError(f"{RECOVERY_NUMBERS} is marked provisional - run aging_recovery.py in full first")
    try:
        stagekit.number_of(frame, "", "", "stage_passes")
    except KeyError as e:
        raise ValueError(f"{RECOVERY_NUMBERS} has no stage_passes row, so it does not say whether the check passed - run aging_recovery.py again: {e}") from e
    return frame


def recovery_passes(frame):
    """The verdict of the stage as a bool, from stage_passes of a read_recovery_numbers frame (1 or 0 as the stage writes it, or True and False)."""
    text = stagekit.number_of(frame, "", "", "stage_passes")
    if text in ("1", "True"):
        return True
    if text in ("0", "False"):
        return False
    raise ValueError(f"{RECOVERY_NUMBERS}: stage_passes is {text!r}, not 1 or 0")


def recovery_facts(frame, stage_passes):
    """{'n_bins', 'n_failed', 'n_young', 'stage_passes'}: the asserted step-curve bins of an aging_recovery.csv frame read as text, those that
    failed and those of them in the youngest bins (aging_note.step_failures, the count the aging note uses), and the verdict of the stage.

    ValueError naming the file when a column is missing, or when the stage passed and a bin is marked failed (the two files are not of one run).
    """
    missing = [c for c in ("role", "quantity", "passed", "bin") if c not in frame.columns]
    if missing:
        raise ValueError(f"{RECOVERY_TABLE} has no column {missing}")
    n_bins, n_failed, n_young = aging_note.step_failures(frame)
    if stage_passes and n_failed:
        raise ValueError(f"{RECOVERY_TABLE} has {n_failed} failed step bins, but stage_passes of {RECOVERY_NUMBERS} says the stage passed - the files are "
                         "not of one run")
    return {"n_bins": n_bins, "n_failed": n_failed, "n_young": n_young, "stage_passes": bool(stage_passes)}


def read_recovery(results=None):
    """recovery_facts of the aging_recovery.csv of the results folder (results as in read_numbers) and the stage_passes of its numbers file;
    None when the table is not there (a note then says it did not read it).

    ValueError naming the file when the table is marked provisional or the numbers file is refused (read_recovery_numbers).
    """
    folder = Path(results) if results is not None else load.results_dir(RQ)
    path = folder / RECOVERY_TABLE
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if "provisional" in frame.columns and (frame["provisional"] == "True").any():
        raise ValueError(f"{RECOVERY_TABLE} is marked provisional - run aging_recovery.py in full first")
    return recovery_facts(frame, recovery_passes(read_recovery_numbers(results)))


def step_lag_sentence(subject, versions, results=None):
    """Two sentences on the step lag: networks grown for subject with the 12-step curve at the simulator's default step carry the youngest-bin
    shift of the recovery check, with the range over versions and settings of the mean relative error of the step value against the no-noise
    target in age bins 0 and 1, and a pointer to the exact in-batch draws in aging_recovery.md."""
    frame = read_recovery_numbers(results)
    default = number(frame, RECOVERY_NUMBERS, "", "", "default_step")
    recovery = number(frame, RECOVERY_NUMBERS, "", "", "recovery_step")
    errors = {b: [number(frame, RECOVERY_NUMBERS, v, STEP_GROUP, f"bin{b}_default_rel_error", s) for v in versions for s in STEP_SETTINGS]
              for b in (0, 1)}
    return (f"Networks grown for {subject} with the 12-step curve at the simulator's default step ({default:g}) carry the shift of the "
            f"youngest age bins that the recovery check measures there: the mean relative error of the step value against the no-noise target is "
            f"{range_text(errors[0])} in age bin 0 and {range_text(errors[1])} in age bin 1 over {', '.join(versions)} and the settings "
            f"{' and '.join(STEP_SETTINGS)}. The recovery check grows its networks at a step of {recovery:g}, and `results/rq2/aging_recovery.md` "
            "gives the exact in-batch draws.")
