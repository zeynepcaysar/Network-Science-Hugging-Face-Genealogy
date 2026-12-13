"""Tests of the month-factor bias stage rq2_growth/aging_month_bias.py (AGE-01; owner decision on cause B of the aging recovery), plan 07-18.

The aging estimator of the real data carries one free factor per calendar month: the arrival volume of a month is absorbed by it.
Inside a month the volume is not constant, and a young parent's exposure and hits are tied to the days of its first weeks, so the
month factor leaves a bias in the young bins. The stage measures its size on the real data: the headline step curve refitted with one
factor per UTC day beside the committed month-factor curve, never refitted itself, and the shift of every bin, of a and of beta, also
as a share of the half-width of the committed 95% interval.

What each group proves:

- day_table on hand pieces and hits: the cells of the fit table with one factor per UTC day, the hits and exposures computed here by
  hand (a piece that spans days, a masked parent, a degree above the cut-off), and the day of a UTC midnight that is not the start.
- day_cells on the generated four-family dataset: summed over the days of a calendar month the day cells give the month cells of
  agefit.age_row, hits and exposure, cell by cell.
- stage tests on that dataset (subprocess, HFG_DATA and HFG_RESULTS, run from a folder that is not the repo root): the columns and
  the numbers, the definitions of shift and of its share of the half-width, byte identity for one and two workers, the refusal to
  run when the month fit is not the committed curve (nothing is written) and the refusal of a partial run without --provisional.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_month_bias.py
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hubs_fixture

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "aging_month_bias.py"
AGING = ROOT / "rq2_growth" / "aging.py"
REPO_RESULTS = ROOT / "results" / "rq2"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FITS = ("joint", "beta1")
N_BINS = 12
OUTPUTS = ("aging_month_bias.csv", "numbers_aging_month_bias.csv")
COLUMNS = ["version", "fit", "bin", "age_bin", "value_month", "value_day", "shift", "value_lo", "value_hi", "half_width",
           "shift_over_half_width", "a_month", "a_day", "beta_month", "beta_day", "k_trunc", "estimator", "provisional"]
PER_FIT_NUMBERS = ("max_abs_shift_young", "max_abs_shift", "max_shift_over_half_width", "a_rel_shift", "beta_shift")
FORBIDDEN = ("top1", "top10", "top20", "turnover", "young_share", "kmax")  # numbers names of an aging stage (D-15)
DAY = 86400
INPUTS = tuple(f"{kind}_{v}.csv" for kind in ("params", "fitness_params") for v in VERSIONS)


# ---------------------------------------------------------------- helpers
def run(script, *args, data, results, cwd):
    """Run a script in a subprocess with HFG_DATA and HFG_RESULTS set and no PYTHONPATH; list-form arguments, no shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env.update(HFG_DATA=str(data), HFG_RESULTS=str(results))
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=env)


def listing(folder):
    """Sorted (relative path, size) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def read(results, name):
    """A written table as strings (no NA conversion), the way the team reads them."""
    return pd.read_csv(Path(results) / "rq2" / name, dtype=str, keep_default_na=False)


def written(folder):
    """The names under folder/rq2 that the aging stage and this stage wrote (the fixture's own input files left out), sorted."""
    return sorted(set(p.name for p in (Path(folder) / "rq2").iterdir()) - set(INPUTS))


def number(frame, version, family, name):
    part = frame[(frame["version"] == version) & (frame["family"] == family) & (frame["name"] == name)]
    assert len(part) == 1, (version, family, name)
    text = part["value"].iloc[0]
    return float("nan") if text == "" else float(text)


# ---------------------------------------------------------------- day_table on hand pieces
def hand_pieces(start):
    """Pieces and hits written out by hand around a window start at `start` (a UTC midnight): the dict ages needs and the other arrays.

    Two age bins, degree cut-off 1. Pieces (node, k, bin, lo, seconds):
      A node 0 k 1 bin 0, 500 s inside day 0                                -> day 0 cell (bin 0, k 1) 500 s
      B node 1 k 0 bin 1, 300 s from 100 s before the end of day 0          -> day 0 cell (bin 1, k 0) 100 s, day 1 cell (bin 1, k 0) 200 s
      C node 0 k 1 bin 0, 50 s of day 0, all of day 1 and 70 s of day 2     -> day 0 (bin 0, k 1) 50 s, day 1 (bin 0, k 1) 86400 s, day 2 (bin 0, k 1) 70 s
      D node 2 k 1 bin 0, 200 s of day 1 (node 2 is masked out)             -> no cell
      E node 0 k 2 bin 0, 100 s of day 0 (degree above the cut-off)         -> no cell
    Hits (t, parent, k, bin): H1 day 0 second 1000 node 0; H2 day 1 second 500 node 1; H3 day 2 second 0 node 0 (t - 1 is the
    clock of a hit, so t = start + 2 days + 1 is in day 2); H4 node 2 (masked); H5 degree 2 (above the cut-off).
    """
    pieces = [(0, 1, 0, start + 1000, 500), (1, 0, 1, start + DAY - 100, 300), (0, 1, 0, start + DAY - 50, 50 + DAY + 70),
              (2, 1, 0, start + DAY + 3000, 200), (0, 2, 0, start + 10, 100)]
    hits = [(start + 1001, 0, 1, 0), (start + DAY + 501, 1, 0, 1), (start + 2 * DAY + 1, 0, 1, 0), (start + DAY + 3001, 2, 1, 0),
            (start + 2 * DAY + 5, 0, 2, 0)]
    ages = {"n_bins": 2, "node": np.array([p[0] for p in pieces]), "k": np.array([p[1] for p in pieces]),
            "age_bin": np.array([p[2] for p in pieces]), "lo": np.array([p[3] for p in pieces], dtype=np.int64),
            "seconds": np.array([p[4] for p in pieces], dtype=np.int64),
            "hit_k": np.array([h[2] for h in hits]), "hit_age_bin": np.array([h[3] for h in hits])}
    hit_t = np.array([h[0] for h in hits], dtype=np.int64)
    hit_parent = np.array([h[1] for h in hits], dtype=np.int64)
    node_mask = np.array([True, True, False])
    return ages, hit_t, hit_parent, node_mask


def cells_of(table):
    """{(day index, bin, k): (hits, exposure)} of a fit table whose days are all present (the stratum index is the day)."""
    return {(int(mi), int(bn), int(k)): (float(h), float(e)) for mi, bn, k, h, e in
            zip(table["mi"], table["bn"], table["k"], table["hits"], table["expo"])}


def test_day_table_hand():
    """One factor per UTC day: the cells, hits and exposure seconds of the pieces above, a piece split over the days it touches."""
    import aging_month_bias
    start = 10 * DAY
    ages, hit_t, hit_parent, node_mask = hand_pieces(start)
    cls_of_k = np.array([0, 1, 1])
    table = aging_month_bias.day_table(ages, hit_t, hit_parent, start, start + 5 * DAY, node_mask, 1, cls_of_k)
    expected = {(0, 0, 1): (1.0, 550.0), (0, 1, 0): (0.0, 100.0), (1, 1, 0): (1.0, 200.0), (1, 0, 1): (0.0, float(DAY)),
                (2, 0, 1): (1.0, 70.0)}
    assert cells_of(table) == expected
    assert table["nm"] == 3 and table["nb"] == 2
    assert table["n_hits"] == 3.0 and float(table["expo"].sum()) == 550 + 100 + 200 + DAY + 70


def test_day_table_without_a_mask_keeps_every_node():
    """node_mask None keeps the parents of every piece and hit (node 2 now counts), the degree cut still applies."""
    import aging_month_bias
    start = 10 * DAY
    ages, hit_t, hit_parent, _ = hand_pieces(start)
    table = aging_month_bias.day_table(ages, hit_t, hit_parent, start, start + 5 * DAY, None, 1, np.array([0, 1, 1]))
    got = cells_of(table)
    assert got[(1, 0, 1)] == (1.0, DAY + 200.0)  # the hit of node 2 and its 200 s of exposure join the cell of day 1
    assert table["n_hits"] == 4.0


def test_day_table_uses_utc_days_not_days_from_the_start():
    """A window that starts at 01:00 UTC still counts UTC days: the second at 00:00 UTC of the next day opens day 1."""
    import aging_month_bias
    origin = 10 * DAY
    start = origin + 3600
    ages = {"n_bins": 1, "node": np.array([0, 0]), "k": np.array([0, 0]), "age_bin": np.array([0, 0]),
            "lo": np.array([start + 100, origin + DAY - 30], dtype=np.int64), "seconds": np.array([200, 130], dtype=np.int64),
            "hit_k": np.array([0, 0]), "hit_age_bin": np.array([0, 0])}
    hit_t = np.array([origin + DAY - 10, origin + DAY + 1], dtype=np.int64)  # clocks origin + 1 day - 11 s (day 0) and origin + 1 day (day 1)
    table = aging_month_bias.day_table(ages, hit_t, np.array([0, 0]), start, origin + 2 * DAY, None, 0, np.array([0]))
    assert cells_of(table) == {(0, 0, 0): (1.0, 200.0 + 30.0), (1, 0, 0): (1.0, 100.0)}


# ---------------------------------------------------------------- the fixture dataset and the stage runs
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The dataset of tests/kernel_fixture.py; the aging stage on it (all versions, 5 provisional replicates, no control network) gives
    the fixture's aging parameter files; the month-bias stage then runs with one and two workers, and a partial run without --provisional."""
    base = tmp_path_factory.mktemp("month_bias")
    before = listing(REPO_RESULTS)
    data, results, _ = hubs_fixture.build(base)
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    aged = base / "aged"
    shutil.copytree(results, aged)
    aging = run(AGING, "--reps", 5, "--seeds", 0, "--provisional", "--max-workers", 2, data=data, results=aged, cwd=elsewhere)
    res1, res2, res3 = (base / f"res{i}" for i in (1, 2, 3))
    for res in (res1, res2, res3):
        shutil.copytree(aged, res)
    one = run(STAGE, "--max-workers", 1, data=data, results=res1, cwd=elsewhere)
    two = run(STAGE, "--max-workers", 2, data=data, results=res2, cwd=elsewhere)
    partial = run(STAGE, "--versions", "no_swarm", data=data, results=res3, cwd=elsewhere)
    return SimpleNamespace(base=base, data=data, aged=aged, aging=aging, res1=res1, res2=res2, res3=res3, one=one, two=two, partial=partial,
                           elsewhere=elsewhere, before=before, after=listing(REPO_RESULTS))


def test_aging_fixture_ready(runs):
    assert runs.aging.returncode == 0, runs.aging.stderr
    assert all((runs.aged / "rq2" / f"aging_params_{v}.csv").is_file() for v in VERSIONS)


def test_month_bias_fixture_run(runs):
    """On the dataset with its aging parameter files the stage exits 0, writes its two files only (3 versions x 2 fits x 12 bins) and the
    same bytes for one and two workers; neither file holds a date or time of the run; the repo's own results are untouched."""
    assert runs.one.returncode == 0, runs.one.stderr
    assert runs.two.returncode == 0, runs.two.stderr
    assert written(runs.res1) == sorted(set(OUTPUTS) | {f"aging_params_{v}.csv" for v in VERSIONS} | {"aging_curve.csv", "aging_controls.csv",
                                                       "aging_parametric.csv", "numbers_aging.csv", "aging_curve.png"})
    assert runs.after == runs.before
    table = read(runs.res1, "aging_month_bias.csv")
    assert len(table) == len(VERSIONS) * len(FITS) * N_BINS
    for name in OUTPUTS:
        assert (runs.res1 / "rq2" / name).read_bytes() == (runs.res2 / "rq2" / name).read_bytes()
        text = (runs.res1 / "rq2" / name).read_text(encoding="utf-8")
        assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", text), name


def test_columns_and_names(runs):
    """The columns in order, one row per version, fit and bin, and the five numbers of every (version, fit) under allowed names."""
    assert runs.one.returncode == 0, runs.one.stderr
    table = read(runs.res1, "aging_month_bias.csv")
    assert list(table.columns) == COLUMNS
    assert set(zip(table["version"], table["fit"], table["bin"].astype(int))) == {(v, f, b) for v in VERSIONS for f in FITS for b in range(N_BINS)}
    numbers = read(runs.res1, "numbers_aging_month_bias.csv")
    assert list(numbers.columns) == ["stage", "version", "family", "series", "name", "value"]
    per_fit = numbers[numbers["version"] != ""]
    assert set(zip(per_fit["version"], per_fit["family"], per_fit["name"])) == {(v, f, n) for v in VERSIONS for f in FITS for n in PER_FIT_NUMBERS}
    assert not [n for n in numbers["name"] if any(part in n.lower() for part in FORBIDDEN)]


def test_rows_follow_the_definitions(runs):
    """shift = value_day / value_month - 1; half_width = (hi - lo) / 2 / value_month; the share is |shift| / half_width; the reference bin
    is 1 on both curves with no shift; the month curve is the aging parameter file's; the numbers are recomputed from the rows."""
    assert runs.one.returncode == 0, runs.one.stderr
    table = read(runs.res1, "aging_month_bias.csv")
    numbers = read(runs.res1, "numbers_aging_month_bias.csv")
    f = lambda col: pd.to_numeric(table[col].replace("", np.nan)).to_numpy(float)
    month, day, shift, lo, hi, half, share = (f(c) for c in ("value_month", "value_day", "shift", "value_lo", "value_hi", "half_width",
                                                              "shift_over_half_width"))
    ref = table["bin"].astype(int).to_numpy() == 5
    assert (month[ref] == 1).all() and (day[ref] == 1).all() and (shift[ref] == 0).all() and np.isnan(share[ref]).all()
    ok = np.isfinite(month) & (month > 0) & np.isfinite(day) & ~ref
    assert ok.any()
    assert shift[ok] == pytest.approx(day[ok] / month[ok] - 1, rel=1e-6, abs=1e-9)
    assert half[ok] == pytest.approx((hi[ok] - lo[ok]) / 2 / month[ok], rel=1e-6, abs=1e-9)
    has = ok & np.isfinite(half) & (half > 0)
    assert has.any()
    assert share[has] == pytest.approx(np.abs(shift[has]) / half[has], rel=1e-6, abs=1e-9)
    assert np.isnan(share[ok & ~(np.isfinite(half) & (half > 0))]).all()
    from rq2lib import aging_params
    for version in VERSIONS:
        committed = aging_params.read_aging_params(version, path=runs.res1 / "rq2" / f"aging_params_{version}.csv")
        for fit in FITS:
            rows = table[(table["version"] == version) & (table["fit"] == fit)].sort_values("bin", key=lambda s: s.astype(int))
            part = aging_params.fit_rows(committed, fit)
            assert pd.to_numeric(rows["value_month"]).to_numpy() == pytest.approx(part["value"].to_numpy(float), rel=1e-7, nan_ok=True)
            assert float(rows["a_month"].iloc[0]) == pytest.approx(float(part["a"].iloc[0]), rel=1e-7)
            assert float(rows["beta_month"].iloc[0]) == pytest.approx(float(part["beta"].iloc[0]), rel=1e-7)
            mine = rows.assign(s=pd.to_numeric(rows["shift"]), h=pd.to_numeric(rows["shift_over_half_width"].replace("", np.nan)))
            young = mine[mine["bin"].astype(int) <= 2]["s"].abs().max()
            assert number(numbers, version, fit, "max_abs_shift_young") == pytest.approx(young, rel=1e-6, abs=1e-9, nan_ok=True)
            assert number(numbers, version, fit, "max_abs_shift") == pytest.approx(mine["s"].abs().max(), rel=1e-6, abs=1e-9, nan_ok=True)
            assert number(numbers, version, fit, "a_rel_shift") == pytest.approx(float(rows["a_day"].iloc[0]) / float(rows["a_month"].iloc[0]) - 1,
                                                                                    rel=1e-6, abs=1e-9)
            assert number(numbers, version, fit, "beta_shift") == pytest.approx(float(rows["beta_day"].iloc[0]) - float(rows["beta_month"].iloc[0]),
                                                                                   rel=1e-6, abs=1e-9)


def test_partial_needs_provisional(runs):
    """A --versions subset without --provisional exits 2 and writes nothing."""
    assert runs.partial.returncode == 2, runs.partial.stderr
    assert "--provisional" in runs.partial.stderr
    assert not any(name in written(runs.res3) for name in OUTPUTS)


def changed_copy(runs, name, edit):
    """A copy of the fixture's results with the no_swarm aging parameter file edited by edit(frame) (strings); the folder is returned."""
    folder = runs.base / name
    shutil.copytree(runs.aged, folder)
    path = folder / "rq2" / "aging_params_no_swarm.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(frame)
    frame.to_csv(path, index=False)
    return folder


def scale_value(frame):
    rows = (frame["fit"] == "joint") & (frame["bin"] == "3")
    frame.loc[rows, "value"] = (frame.loc[rows, "value"].astype(float) * 1.001).map(lambda v: format(v, ".8g"))


def scale_a(frame):
    rows = frame["fit"] == "beta1"
    frame.loc[rows, "a"] = (frame.loc[rows, "a"].astype(float) * 1.001).map(lambda v: format(v, ".8g"))


def scale_beta(frame):
    rows = frame["fit"] == "joint"
    frame.loc[rows, "beta"] = (frame.loc[rows, "beta"].astype(float) * 1.001).map(lambda v: format(v, ".8g"))


@pytest.mark.parametrize("edit, fit, quantity", [(scale_value, "joint", "value"), (scale_a, "beta1", "a"), (scale_beta, "joint", "beta")])
def test_month_fit_must_reproduce(runs, edit, fit, quantity):
    """When the month fit differs from the aging parameter file in a value, a or beta beyond 8 significant digits the stage exits 1,
    names the version, the fit and the quantity, and writes nothing (the results are not refitted)."""
    assert runs.aging.returncode == 0, runs.aging.stderr
    folder = changed_copy(runs, f"changed_{quantity}", edit)
    before = listing(folder)
    done = run(STAGE, "--versions", "no_swarm", "--provisional", data=runs.data, results=folder, cwd=runs.elsewhere)
    assert done.returncode == 1, done.stderr
    assert "no_swarm" in done.stderr and fit in done.stderr and quantity in done.stderr, done.stderr
    assert listing(folder) == before  # nothing written


# ---------------------------------------------------------------- the day cells against the month cells
def test_day_cells_sum_to_the_month_cells(runs, monkeypatch):
    """Summed over the days of a calendar month the day cells give the cells of agefit.age_row (hits and exposure, cell by cell)."""
    import aging
    import aging_month_bias
    import load
    from rq2lib import agefit, events, exposure, params, stagekit
    monkeypatch.setattr(load, "DATA", Path(runs.data))
    net_full = load.load_net("full", families=params.FAMILIES)
    start, end = events.family_window(net_full)
    del net_full
    net, rep, ctx, ages = aging.real_context("no_swarm", start, end)
    node_mask = stagekit.all_true_to_none(agefit.dated_mask(rep))
    rd = agefit.age_row(ctx, ages, node_mask=node_mask)
    nb = int(ages["n_bins"])
    months, bounds = exposure.month_bounds(start, end)
    day, b, k, hits, expo = aging_month_bias.day_cells(ages, ctx["hit_t"], ctx["hit_parent"], start, end, node_mask, rd["k_trunc"])
    month_of_day = np.searchsorted(bounds, start + day * DAY, side="right") - 1  # a day lies inside one month: months start at 00:00 UTC
    assert ((start + (day + 1) * DAY - 1) < bounds[month_of_day + 1]).all()
    got = pd.DataFrame({"label": months[month_of_day].astype(np.int64) * nb + b, "k": k, "hits": hits, "expo": expo})
    got = got.groupby(["label", "k"], as_index=True)[["hits", "expo"]].sum()
    cells = rd["cells"].iloc[rd["kept_idx"]]
    want = pd.DataFrame({"label": cells["month"].to_numpy(np.int64), "k": cells["k"].to_numpy(np.int64),
                         "hits": cells["hits"].to_numpy(float), "expo": cells["exposure_s"].to_numpy(float)})
    want = want.groupby(["label", "k"], as_index=True)[["hits", "expo"]].sum()
    want = want[(want["hits"] > 0) | (want["expo"] > 0.5)]
    assert len(want) > 20
    assert got.index.equals(want.index)
    assert got["hits"].to_numpy() == pytest.approx(want["hits"].to_numpy(), abs=1e-9)
    assert got["expo"].to_numpy() == pytest.approx(want["expo"].to_numpy(), abs=1e-6)
    assert float(got["hits"].sum()) == rd["n_hits"]
