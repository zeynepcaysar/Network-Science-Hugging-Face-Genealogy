"""The rule that decides where aging is claimed (AGE-01; D-04, T-07-17): the real age curve against networks that do not age.

The rule is fixed here, in code, and tested on hand examples (tests/test_age_claim.py) before the final aging run compares any control
with the real curve. It reads values of the aging curve relative to the reference bin (the 30-60 day bin, value 1), one value per age
bin, of the real network and of the seeds of every control network (M0, M1, M2 at the measured strength, gamma fitness without
attachment; plan 07-09 runs 20 seeds each):

    In an age bin OLDER than the reference bin, aging is claimed (True) when the real value lies strictly below the LOW = 2.5
    percentile of the seeds of EVERY control in that bin. If it lies at or above the limit of any control it is not (False).
    A bin at or below the reference bin (a young bin is shown, not tested: the first days hold the uploader's own launch
    children, which no control has), a bin without a real value and a bin in which any control has no value give no claim (None,
    never True).

The percentile is numpy's linear one over the finite seeds of the control; 20 seeds resolve it to about 1/21. A claim says that the
rate per model falls with age faster than in any of these networks without aging. It does not say why. The module imports nothing
that simulates: it works on arrays handed to it.

    lo, hi = age_claim.control_band(seed_values)                       # 2.5 and 97.5 percentiles per bin of one control (seeds x bins)
    flags = age_claim.below_all(real_values, {"M0": m0, ...}, ref_bin)  # per bin: True, False or None
    age_claim.claimed_span(flags, edges_lo_days)                       # "from 60 days on", "from 90 to 365 days", "in no age bin"
    age_claim.changed_bins(flags_dated, flags_all_parents)             # the bins whose verdict differs between two rows
"""
import numpy as np

LOW = 2.5            # the percentile of the seeds of a control that the real value must lie below (D-04)
HIGH = 100.0 - LOW   # the upper limit of the control band that is drawn (the band is the central 95% of the seeds)


def control_band(values):
    """(lo, hi) per bin: the LOW and HIGH percentiles of the finite seed values of one control (array seeds x bins).

    A bin without a finite seed value has NaN limits. numpy's linear percentile; NaN seeds are left out of their bin only.
    """
    values = np.asarray(values, np.float64)
    if values.ndim != 2:
        raise ValueError("control values must be a 2-D array (seeds x bins)")
    lo = np.full(values.shape[1], np.nan)
    hi = np.full(values.shape[1], np.nan)
    for b in range(values.shape[1]):
        seeds = values[:, b]
        seeds = seeds[np.isfinite(seeds)]
        if len(seeds):
            lo[b], hi[b] = np.percentile(seeds, [LOW, HIGH])
    return lo, hi


def below_all(real_values, control_values, ref_bin):
    """Per bin of the real curve: True (aging claimed), False (not claimed) or None (no claim possible), a list of Python values.

    real_values: one value per bin (NaN where the real curve has none). control_values: {name: array seeds x bins} of every
    control; with no control at all there is no claim. ref_bin: the reference bin; bins at or below it are None. Strict
    inequality: a real value equal to a control's LOW percentile is False.
    """
    real = np.asarray(real_values, np.float64)
    n_bins = len(real)
    lows = []
    for name, values in control_values.items():
        values = np.asarray(values, np.float64)
        if values.ndim != 2 or values.shape[1] != n_bins:
            raise ValueError(f"control {name!r} must have {n_bins} bins, got shape {values.shape}")
        lows.append(control_band(values)[0])
    flags = [None] * n_bins
    if not lows:
        return flags
    lows = np.vstack(lows)
    for b in range(int(ref_bin) + 1, n_bins):
        if not np.isfinite(real[b]) or not np.isfinite(lows[:, b]).all():
            continue
        flags[b] = bool((real[b] < lows[:, b]).all())
    return flags


def _runs(flags):
    """The runs of consecutive True bins as (first, last) bin pairs."""
    runs, start = [], None
    for b, flag in enumerate(list(flags) + [None]):
        if flag is True and start is None:
            start = b
        elif flag is not True and start is not None:
            runs.append((start, b - 1))
            start = None
    return runs


def _days(value):
    return str(int(value)) if float(value) == int(value) else format(float(value), "g")


def claimed_span(flags, edges_lo_days):
    """The age range of the claimed bins in words: "from 60 days on", "from 90 to 365 days", "in no age bin".

    edges_lo_days: the lower edge of every bin in days (the first is 0); the last bin is open. Runs of claimed bins with a gap
    between them are named one after the other ("from 60 to 90 days, from 180 to 365 days and from 730 days on").
    """
    edges = [float(e) for e in edges_lo_days]
    if len(edges) != len(flags):
        raise ValueError("one lower edge per bin is needed")
    parts = []
    for first, last in _runs(flags):
        if last == len(edges) - 1:
            parts.append(f"from {_days(edges[first])} days on")
        else:
            parts.append(f"from {_days(edges[first])} to {_days(edges[last + 1])} days")
    if not parts:
        return "in no age bin"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def claimed_bins(flags):
    """The claimed bins as bin numbers: runs joined by a semicolon ("6-11", "6;8-9;11"), "none" for no claimed bin."""
    runs = _runs(flags)
    if not runs:
        return "none"
    return ";".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def changed_bins(flags, other):
    """The bins whose verdict differs between two rows (True, False and None are three verdicts), as a sorted list of bin numbers."""
    if len(flags) != len(other):
        raise ValueError("both rows need the same number of bins")
    return [b for b, (x, y) in enumerate(zip(flags, other)) if x is not y and x != y]
