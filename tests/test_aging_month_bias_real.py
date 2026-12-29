"""Checks of the committed size of the month-factor bias on the real data (marked `data`; AGE-01), plan 07-18.

rq2_growth/aging_month_bias.py is tested on a fixture in tests/test_aging_month_bias.py; this module reads what the real run committed
(results/rq2/aging_month_bias.csv and numbers_aging_month_bias.csv) as git blobs (`git show HEAD:results/rq2/<file>`, not the working
tree, so a local rerun stays invisible until it is committed). It checks that every version and fit has its 12 bins and is final, that
the month-factor curve of the table is the committed aging parameter file to 8 significant digits (a, beta, every value and every
limit: the stage measures the committed curve and does not refit it), that the reference bin is 1 on both curves with no shift, that
the shift, the half-width and the share of the half-width follow from the columns, and that every number of the numbers file is
recomputed from the table. Nothing is judged about how large the bias is: that is a result.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_month_bias_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FITS = ("joint", "beta1")
N_BINS = 12
REF_BIN = 5
YOUNG = 3
PER_FIT_NUMBERS = ("max_abs_shift_young", "max_abs_shift", "max_shift_over_half_width", "a_rel_shift", "beta_shift")
FORBIDDEN = ("top1", "top10", "top20", "turnover", "young_share", "kmax")


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(StringIO(blob(name).decode("utf-8")), dtype=str, keep_default_na=False)


def floats(column):
    """A text column as floats, an empty cell as NaN."""
    return pd.to_numeric(column.replace("", np.nan)).to_numpy(float)


def digits8(x):
    return format(float(x), ".8g")


@pytest.fixture(scope="module")
def table():
    return frame("aging_month_bias.csv")


@pytest.fixture(scope="module")
def numbers():
    return frame("numbers_aging_month_bias.csv")


def rows_of(table, version, fit):
    part = table[(table["version"] == version) & (table["fit"] == fit)]
    part = part.iloc[np.argsort(part["bin"].astype(int).to_numpy())]
    assert list(part["bin"].astype(int)) == list(range(N_BINS)), (version, fit)
    return part


def test_rows_complete(table):
    """Three versions x two fits x 12 bins, none twice, nothing provisional, the estimator of the stage on every row."""
    assert list(table.columns) == ["version", "fit", "bin", "age_bin", "value_month", "value_day", "shift", "value_lo", "value_hi", "half_width",
                                   "shift_over_half_width", "a_month", "a_day", "beta_month", "beta_day", "k_trunc", "estimator", "provisional"]
    assert len(table) == len(VERSIONS) * len(FITS) * N_BINS
    assert set(zip(table["version"], table["fit"], table["bin"].astype(int))) == {(v, f, b) for v in VERSIONS for f in FITS for b in range(N_BINS)}
    assert set(table["provisional"]) == {"False"} and set(table["estimator"]) == {"monthbias-1"}
    for version in VERSIONS:
        for fit in FITS:
            part = rows_of(table, version, fit)
            for column in ("a_month", "a_day", "beta_month", "beta_day", "k_trunc"):
                assert part[column].nunique() == 1, (version, fit, column)
            assert np.isfinite(floats(part["a_day"])).all() and np.isfinite(floats(part["beta_day"])).all()


def test_month_fit_is_committed_curve(table):
    """Every value_month, a_month, beta_month, value_lo, value_hi and k_trunc is the committed aging_params_{version}.csv cell to 8 significant digits."""
    for version in VERSIONS:
        committed = frame(f"aging_params_{version}.csv")
        for fit in FITS:
            part = rows_of(table, version, fit)
            ref = committed[(committed["fit"] == fit) & (committed["group"] == "pooled")]
            ref = ref.iloc[np.argsort(ref["bin"].astype(int).to_numpy())]
            assert len(ref) == N_BINS
            for mine, theirs in (("value_month", "value"), ("value_lo", "value_lo"), ("value_hi", "value_hi")):
                got, want = floats(part[mine]), floats(ref[theirs])
                assert np.array_equal(np.isnan(got), np.isnan(want)), (version, fit, mine)
                assert [digits8(x) for x in got[~np.isnan(got)]] == [digits8(x) for x in want[~np.isnan(want)]], (version, fit, mine)
            for mine, theirs in (("a_month", "a"), ("beta_month", "beta")):
                assert digits8(part[mine].iloc[0]) == digits8(ref[theirs].iloc[0]), (version, fit, mine)
            assert set(part["k_trunc"]) == set(ref["k_trunc"]) and set(ref["provisional"]) == {"False"}
            if fit == "beta1":
                assert float(part["beta_day"].iloc[0]) == 1.0 and float(part["beta_month"].iloc[0]) == 1.0


def test_reference_bin_unshifted(table):
    """The reference bin (30-60 days) is 1 on the month curve and on the day curve, has shift 0 and no share, on every version and fit."""
    for version in VERSIONS:
        for fit in FITS:
            row = rows_of(table, version, fit).iloc[REF_BIN]
            assert row["age_bin"] == "30-60d"
            assert float(row["value_month"]) == 1.0 and float(row["value_day"]) == 1.0 and float(row["shift"]) == 0.0, (version, fit)
            assert row["shift_over_half_width"] == "", (version, fit)


def test_shift_and_share_recomputed(table):
    """shift = value_day / value_month - 1, half_width = (value_hi - value_lo) / 2 / value_month and share = |shift| / half_width, bin by bin."""
    for version in VERSIONS:
        for fit in FITS:
            part = rows_of(table, version, fit)
            month, day, shift, lo, hi, half, share = (floats(part[c]) for c in ("value_month", "value_day", "shift", "value_lo", "value_hi",
                                                                               "half_width", "shift_over_half_width"))
            ref = np.arange(N_BINS) == REF_BIN
            ok = np.isfinite(month) & (month > 0) & np.isfinite(day) & ~ref
            assert ok.sum() >= 8, (version, fit)  # a bin without exposure or without a hit has no shift; most bins have one
            assert shift[ok] == pytest.approx(day[ok] / month[ok] - 1, rel=1e-6, abs=1e-8), (version, fit)
            assert np.isnan(shift[~ok & ~ref]).all(), (version, fit)
            usable = np.isfinite(month) & (month > 0)
            assert half[usable] == pytest.approx((hi[usable] - lo[usable]) / 2 / month[usable], rel=1e-6, abs=1e-8), (version, fit)
            has = ok & np.isfinite(half) & (half > 0)
            assert share[has] == pytest.approx(np.abs(shift[has]) / half[has], rel=1e-6, abs=1e-8), (version, fit)
            assert np.isnan(share[~has]).all(), (version, fit)


def test_numbers_recomputed(table, numbers):
    """Every number of the numbers file is recomputed from the table: the five per (version, fit) and the constants of the run."""
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"] and set(numbers["stage"]) == {"aging_month_bias"}
    assert not [n for n in numbers["name"] if any(part in n.lower() for part in FORBIDDEN)]
    constants = numbers[numbers["version"] == ""].set_index("name")["value"].to_dict()
    assert constants == {"n_bins": str(N_BINS), "ref_bin": str(REF_BIN), "n_young_bins": str(YOUNG), "provisional": "False", "estimator": "monthbias-1"}
    per_fit = numbers[numbers["version"] != ""]
    assert len(per_fit) == len(VERSIONS) * len(FITS) * len(PER_FIT_NUMBERS) and set(per_fit["series"]) == {"headline"}
    assert len(numbers) == len(per_fit) + len(constants)
    for version in VERSIONS:
        for fit in FITS:
            part = rows_of(table, version, fit)
            shift, share = floats(part["shift"]), floats(part["shift_over_half_width"])
            peak = lambda v: float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else float("nan")
            expected = {"max_abs_shift_young": peak(shift[:YOUNG]), "max_abs_shift": peak(shift), "max_shift_over_half_width": peak(share),
                        "a_rel_shift": float(part["a_day"].iloc[0]) / float(part["a_month"].iloc[0]) - 1,
                        "beta_shift": float(part["beta_day"].iloc[0]) - float(part["beta_month"].iloc[0])}
            for name in PER_FIT_NUMBERS:
                cell = numbers[(numbers["version"] == version) & (numbers["family"] == fit) & (numbers["name"] == name)]
                assert len(cell) == 1, (version, fit, name)
                text = cell["value"].iloc[0]
                got = float("nan") if text == "" else float(text)
                assert got == pytest.approx(expected[name], rel=1e-6, abs=1e-8, nan_ok=True), (version, fit, name)
            if fit == "beta1":  # beta is fixed at 1 in both fits, so it cannot shift
                assert expected["beta_shift"] == 0.0
