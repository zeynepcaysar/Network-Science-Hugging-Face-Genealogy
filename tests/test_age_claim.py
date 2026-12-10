"""Tests of rq2lib.age_claim, the rule that decides where aging may be claimed (AGE-01; D-04, T-07-17), plan 07-09.

The rule is fixed in code and tested on hand examples before the final aging run compares any control with the real curve: in an age
bin older than the reference bin, aging is claimed when the real value lies strictly below the 2.5 percentile of the seeds of EVERY
control. A bin at or below the reference bin, a bin without a real value and a control without a value in the bin give no claim
(None, never True). The expected values below are written by hand and not computed with the library: with 41 seeds the linear 2.5
percentile is the second smallest seed value, so a control whose seeds are base + 0, 1, ..., 40 has the low limit base + 1 exactly.

Run from the repo root after activating the venv:  python -m pytest tests/test_age_claim.py
"""
import numpy as np
import pytest

EDGES = (0.0, 1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.0, 730.0)  # lower edges of the 12 bins of the aging stage
REF = 5
NAN = float("nan")


def seeds_of(*base):
    """One control: 41 seeds, bin b holds base[b] + 0, 1, ..., 40 (its low limit is base[b] + 1, its high limit base[b] + 39)."""
    return np.array([[b + i for b in base] for i in range(41)], dtype=float)


def hand_controls(n_bins=8):
    """Four hand controls of 41 seeds and n_bins bins; the low limits are 11 (M0), 21 (M1), 31 (M2_measured) and 1 (gamma) in every bin."""
    return {"M0": seeds_of(*[10.0] * n_bins), "M1": seeds_of(*[20.0] * n_bins), "M2_measured": seeds_of(*[30.0] * n_bins),
            "gamma": seeds_of(*[0.0] * n_bins)}


# ---------------------------------------------------------------- the constants
def test_constants():
    """LOW is 2.5, the band is symmetric, and the module imports nothing that simulates."""
    import ast
    from pathlib import Path

    from rq2lib import age_claim
    assert age_claim.LOW == 2.5 and age_claim.HIGH == 97.5
    source = Path(age_claim.__file__).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(part for alias in node.names for part in alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
    assert not names & {"load", "simulate", "control_nets", "fitness_sim", "agefit", "ageparam", "aging"}, names


def test_control_band_hand_example():
    """The band of 41 hand seeds is (base + 1, base + 39); a bin without a finite seed has NaN limits; NaN seeds are left out."""
    from rq2lib import age_claim
    values = seeds_of(100.0, 0.0)
    values[:, 1] = NAN
    lo, hi = age_claim.control_band(values)
    assert lo[0] == 101.0 and hi[0] == 139.0
    assert np.isnan(lo[1]) and np.isnan(hi[1])
    partial = seeds_of(0.0)
    partial[:1, 0] = NAN  # the seed with value 0 is missing: 40 finite seeds 1..40, linear 2.5 percentile is 1 + 0.025 * 39
    lo, hi = age_claim.control_band(partial)
    assert lo[0] == pytest.approx(1.975) and hi[0] == pytest.approx(39.025)


# ---------------------------------------------------------------- below_all
def test_below_all_hand_example():
    """Below all four limits is True; below three and inside the gamma range is False; equal to a limit is False; ref, younger, NaN are None."""
    from rq2lib import age_claim
    controls = hand_controls()
    # lows: M0 11, M1 21, M2_measured 31, gamma 1 (gamma's seeds run from 0 to 40); reference bin 2
    #        0    1    2(ref)  3    4     5    6     7
    real = [0.0, 0.0, 0.0,   0.5, 0.99, 5.0, 11.0, NAN]
    flags = age_claim.below_all(real, controls, 2)
    assert flags[:3] == [None, None, None]        # the reference bin and the younger bins are shown only
    assert flags[3] is True                       # 0.5 is below all four limits
    assert flags[4] is True                       # 0.99 is below the gamma limit 1
    assert flags[5] is False                      # 5 is below M0, M1 and M2_measured (11, 21, 31) but inside gamma's range: not below all
    assert flags[6] is False                      # 11 equals M0's limit and is above gamma's
    assert flags[7] is None                       # no real value
    assert all(f is None or isinstance(f, bool) for f in flags)

    at_gamma_limit = age_claim.below_all([1.0] * 8, controls, 2)   # exactly the lowest limit (gamma's 1): not strictly below
    assert at_gamma_limit[3:] == [False] * 5
    hair = age_claim.below_all([0.999999] * 8, controls, 2)
    assert hair[3:] == [True] * 5


def test_reference_and_younger_bins_are_none():
    """The reference bin and every bin younger than it are None however low the real value is; only older bins are tested."""
    from rq2lib import age_claim
    controls = hand_controls()
    flags = age_claim.below_all([0.0] * 8, controls, 4)
    assert flags == [None, None, None, None, None, True, True, True]
    flags = age_claim.below_all([0.0] * 8, controls, 7)  # reference bin last: nothing older, no claim anywhere
    assert flags == [None] * 8


def test_missing_control_is_no_claim():
    """A control without a value in a bin gives None for that bin, never True; a control missing in another bin does not affect it."""
    from rq2lib import age_claim
    controls = hand_controls()
    controls["gamma"] = controls["gamma"].copy()
    controls["gamma"][:, 6] = NAN             # gamma has no value in bin 6
    flags = age_claim.below_all([0.0] * 8, controls, 4)
    assert flags[5] is True and flags[6] is None and flags[7] is True
    assert age_claim.below_all([0.0] * 8, {}, 4) == [None] * 8   # no control at all: no claim anywhere


def test_one_control_above_the_real_value_blocks_the_claim():
    """With three controls far above the real value and one below it, the claim is False: below ALL, not below most."""
    from rq2lib import age_claim
    controls = hand_controls()
    controls["M1"] = controls["M1"] - 100.0   # M1 now has a low limit of -79, far below the real value
    flags = age_claim.below_all([0.0] * 8, controls, 4)
    assert flags[5] is False and flags[6] is False and flags[7] is False


# ---------------------------------------------------------------- the words
def test_claimed_span_words():
    """The three wordings, and two ranges named when there is a gap in the middle."""
    from rq2lib import age_claim
    none = [None] * 12
    assert age_claim.claimed_span(none, EDGES) == "in no age bin"
    assert age_claim.claimed_span([None] * 6 + [False] * 6, EDGES) == "in no age bin"
    to_the_end = [None] * 6 + [True] * 6                          # bins 6..11: from 60 days on
    assert age_claim.claimed_span(to_the_end, EDGES) == "from 60 days on"
    middle = [None] * 6 + [False, True, True, True, False, False]  # bins 7..9: 90 to 365 days
    assert age_claim.claimed_span(middle, EDGES) == "from 90 to 365 days"
    gap = [None] * 6 + [True, False, True, True, False, True]      # bins 6, 8..9, 11
    assert age_claim.claimed_span(gap, EDGES) == "from 60 to 90 days, from 180 to 365 days and from 730 days on"
    single = [None] * 6 + [False, False, True, False, False, False]  # bin 8 alone: 180 to 270 days
    assert age_claim.claimed_span(single, EDGES) == "from 180 to 270 days"


def test_claimed_bins_text():
    """The claimed bins as bin numbers: ranges joined by a semicolon, none for no claim."""
    from rq2lib import age_claim
    assert age_claim.claimed_bins([None] * 12) == "none"
    assert age_claim.claimed_bins([None] * 6 + [True] * 6) == "6-11"
    assert age_claim.claimed_bins([None] * 6 + [True, False, True, True, False, True]) == "6;8-9;11"
    assert age_claim.claimed_bins([None] * 7 + [True] + [None] * 4) == "7"


# ---------------------------------------------------------------- changed bins
def test_changed_bins():
    """The bins whose verdict differs between two rows are named; True, False and None are three verdicts; equal rows give none."""
    from rq2lib import age_claim
    a = [None, None, True, True, False, None, True]
    b = [None, None, True, False, False, True, None]
    assert age_claim.changed_bins(a, b) == [3, 5, 6]
    assert age_claim.changed_bins(a, a) == []
    assert age_claim.changed_bins([True, False, None], [True, False, None]) == []
    assert age_claim.changed_bins([None], [False]) == [0]
    with pytest.raises(ValueError):
        age_claim.changed_bins([True], [True, False])
