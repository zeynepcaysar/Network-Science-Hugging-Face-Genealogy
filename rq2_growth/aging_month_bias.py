"""RQ2 size of the month-factor bias of the aging curve on the real data: the committed step curve beside the same fit with one factor per UTC day (AGE-01).

The aging estimator (rq2lib.agefit) takes one free factor per calendar month, which absorbs the volume of arrivals of the month. A
month is not a constant: the arrivals of a month are spread over its days, and a young parent's exposure and hits sit in the days of
its first weeks, so the month factor leaves a bias in the young bins of the curve (the cause the aging recovery check traced it to).
The owner asked that aging.md and aging_recovery.md state this bias and its size on the real data. This stage measures the size: it
refits the headline step curve with one free factor per UTC day instead of one per calendar month (the same pieces, hits, dated
parents and degree cut-off, the same kernel and age bins) and puts the two curves side by side.

Run:   python rq2_growth/aging_month_bias.py [--versions full no_swarm quant_collapsed] [--max-workers 3] [--provisional]
       A --versions subset needs --provisional: the run then marks every row provisional and exits 2 without it, writing nothing.
       There is no argument that sets a curve, an a or a beta: the month-factor curve is the committed one and is never refitted.
Input: the frozen network through load.py (HFG_DATA replaces data/) and the date supplement (load.supplement_sec), as aging.py reads
       them, and the committed aging parameter files results/rq2/aging_params_{version}.csv (rq2lib.aging_params.read_aging_params):
       the point of each fit (a, beta, the 12 values) and its 95% limits. Window: events.family_window of the full pooled net, the
       same for every version (aging.py main).
Steps: per version one task in its own process: aging.real_context (the replay, the 12-bin age pieces) and the headline row (dated
       parents only, the headline k_trunc cut-off). For the two fits "joint" (beta free) and "beta1" (beta = 1): the month fit
       agefit.fit(agefit.prepare(rd, 12), beta) must equal the committed point of aging_params to 8 significant digits (a, beta and
       every value), or the stage exits 1 naming the version, the fit and the quantity, before it writes anything; then the day fit
       agefit.fit(day_table(...), beta), where day_table is the fit table with one factor per UTC day (day_cells: the pieces cut at
       UTC midnights by difference arrays, no per-day pieces). Both curves are relative to the 30-60 day bin (value 1).
Output (results/rq2/, HFG_RESULTS replaces results/): aging_month_bias.csv (version, fit, bin, age_bin, value_month, value_day, shift
       = value_day / value_month - 1, value_lo and value_hi of the committed limits, half_width = (value_hi - value_lo) / 2 /
       value_month, shift_over_half_width = |shift| / half_width, a and beta of both fits, k_trunc, estimator, provisional; the
       reference bin has no shift and no share) and numbers_aging_month_bias.csv (per version and fit: max_abs_shift_young over bins
       0 to 2, max_abs_shift over all bins, max_shift_over_half_width, a_rel_shift = a_day / a_month - 1, beta_shift = beta_day -
       beta_month). Written only through load.save_table and the numbers writer with 8 significant digits; no file holds a date or
       time of the run, so a rerun gives the same bytes whatever --max-workers is. A bin without an estimate has empty cells.
Coverage: three versions x two fits x 12 bins; a day fit that does not converge or has no estimate stops the run (exit 1).
Runtime and memory: one task per version in its own worker process (max_tasks_per_child=1), about 2.5 GB each at the peak (the dense
       day table is 12 bins x (k_trunc + 1) degrees x about 1,200 days of float64); no bootstrap, so the whole run takes about 30 s at
       --max-workers 3.
Exit codes: 0 done, 1 an input or a task failed or the month fit is not the committed curve (nothing is written), 2 a partial run
       without --provisional or a bad argument.
"""
import argparse
import gc
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import aging  # noqa: E402  (the stage that fitted the committed curve: its window, its context and its fit names are used as they are)
import load  # noqa: E402
from rq2lib import agefit, aging_params, events, heldout, params, stagekit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_month_bias"
RQ = "rq2"
ESTIMATOR = "monthbias-1"  # month-factor curve of agefit-1 beside the same fit with one factor per UTC day
SECONDS_PER_DAY = 86400
YOUNG_BINS = 3  # bins 0 to 2: 0-1, 1-3 and 3-7 days
FIT_BETA = aging.FIT_BETA
FITS = aging.FITS
N_BINS = aging.N_BINS
REF_BIN = agefit.REF_BIN
DEFAULT_WORKERS = 3
OUTPUTS = ("aging_month_bias.csv", "numbers_aging_month_bias.csv")
COLUMNS = ("version", "fit", "bin", "age_bin", "value_month", "value_day", "shift", "value_lo", "value_hi", "half_width",
           "shift_over_half_width", "a_month", "a_day", "beta_month", "beta_day", "k_trunc", "estimator", "provisional")
DIGITS = ".8g"  # the digits of the committed parameter file: the month fit has to agree to them
NAN = float("nan")


# ---------------------------------------------------------------- the fit table with one factor per UTC day
def day_cells(ages, hit_t, hit_parent, start, end, node_mask, k_trunc):
    """(day, bin, k, hits, expo): the cells of the headline fit with one factor per UTC day, as arrays in (day, bin, k) order.

    The cells are those of the month table (pieces of the dated parents with k <= k_trunc, hits of the same parents and degrees) cut at
    UTC midnights: day counts UTC days from the midnight at or before start. A piece spans its first and last partial day and the full
    days between them, which are added by a difference array along the days, so no per-day piece exists. A hit's day is that of the
    second before it (t - 1), the clock of its age. Only cells with exposure of at least one second or a hit are returned; expo is
    seconds, hits counts. ValueError for a piece or a hit outside the window.
    """
    nb = int(ages["n_bins"])
    origin = int(start) - int(start) % SECONDS_PER_DAY
    n_days = (int(end) - origin + SECONDS_PER_DAY - 1) // SECONDS_PER_DAY
    width = nb * (k_trunc + 1)
    size = (n_days + 1) * width
    keep = ages["k"] <= k_trunc
    if node_mask is not None:
        keep &= node_mask[ages["node"]]
    lo = np.asarray(ages["lo"])[keep].astype(np.int64) - origin
    hi = lo + np.asarray(ages["seconds"])[keep].astype(np.int64)
    col = np.asarray(ages["age_bin"])[keep].astype(np.int64) * (k_trunc + 1) + np.asarray(ages["k"])[keep].astype(np.int64)
    d0, d1 = lo // SECONDS_PER_DAY, (hi - 1) // SECONDS_PER_DAY
    if len(lo) and (lo.min() < 0 or d1.max() >= n_days):
        raise ValueError("a piece lies outside the window, so its days cannot be counted")
    same = d0 == d1
    other = ~same
    inner = other & (d1 > d0 + 1)
    # exposure of a piece inside one day, and of the first and last partial day of a piece that spans several
    expo = np.bincount(
        np.concatenate([d0[same] * width + col[same], d0[other] * width + col[other], d1[other] * width + col[other]]),
        weights=np.concatenate([(hi - lo)[same], (d0[other] + 1) * SECONDS_PER_DAY - lo[other], hi[other] - d1[other] * SECONDS_PER_DAY]
                               ).astype(np.float64), minlength=size)
    # the full days d0 + 1 ... d1 - 1: a difference array along the days, summed over them
    full = np.bincount(np.concatenate([(d0[inner] + 1) * width + col[inner], d1[inner] * width + col[inner]]),
                       weights=np.concatenate([np.full(int(inner.sum()), float(SECONDS_PER_DAY)), np.full(int(inner.sum()), -float(SECONDS_PER_DAY))]),
                       minlength=size).reshape(n_days + 1, width)
    np.cumsum(full, axis=0, out=full)
    expo += full.ravel()
    del full
    hit_ok = np.asarray(ages["hit_k"]) <= k_trunc
    if node_mask is not None:
        hit_ok &= node_mask[np.asarray(hit_parent)]
    hit_day = (np.asarray(hit_t)[hit_ok].astype(np.int64) - 1 - origin) // SECONDS_PER_DAY
    if len(hit_day) and (hit_day.min() < 0 or hit_day.max() >= n_days):
        raise ValueError("a hit lies outside the window, so its day cannot be counted")
    hit_col = np.asarray(ages["hit_age_bin"])[hit_ok].astype(np.int64) * (k_trunc + 1) + np.asarray(ages["hit_k"])[hit_ok].astype(np.int64)
    hits = np.bincount(hit_day * width + hit_col, minlength=size).astype(np.float64)
    cell = np.flatnonzero((expo > 0.5) | (hits > 0))
    rest = cell % width
    return cell // width, rest // (k_trunc + 1), rest % (k_trunc + 1), hits[cell], np.rint(expo[cell])


def day_table(ages, hit_t, hit_parent, start, end, node_mask, k_trunc, cls_of_k):
    """The fit table (agefit.prepare_arrays) of the headline cells with one free factor per UTC day instead of one per calendar month."""
    day, b, k, hits, expo = day_cells(ages, hit_t, hit_parent, start, end, node_mask, k_trunc)
    return agefit.prepare_arrays(day * int(ages["n_bins"]) + b, k, hits, expo, cls_of_k, ages["n_bins"])


# ---------------------------------------------------------------- the committed curve
def committed_fits(version):
    """{fit: {a, beta, values, lo, hi, provisional}} of the aging parameter file of a version (arrays over the 12 bins)."""
    frame = aging_params.read_aging_params(version)
    out = {}
    for fit in FITS:
        rows = aging_params.fit_rows(frame, fit)
        out[fit] = {"a": float(rows["a"].iloc[0]), "beta": float(rows["beta"].iloc[0]), "values": rows["value"].to_numpy(float),
                    "lo": rows["value_lo"].to_numpy(float), "hi": rows["value_hi"].to_numpy(float),
                    "provisional": bool(rows["provisional"].any())}
    return out


def same_digits(x, y):
    """True when the two numbers agree in the 8 significant digits the parameter file carries (two NaN agree)."""
    x, y = float(x), float(y)
    if np.isnan(x) or np.isnan(y):
        return bool(np.isnan(x) and np.isnan(y))
    return format(x, DIGITS) == format(y, DIGITS)


def check_month_fit(version, fit, point, committed):
    """Raise ValueError naming the version, the fit and the quantity unless the month fit is the committed point to 8 digits."""
    if point["fit_note"]:
        raise ValueError(f"{version} {fit}: the month fit has no estimate ({point['fit_note']}), so it is not the committed curve")
    for quantity in ("a", "beta"):
        if not same_digits(point[quantity], committed[quantity]):
            raise ValueError(f"{version} {fit}: the month fit differs from aging_params_{version}.csv in {quantity}: "
                             f"{point[quantity]:{DIGITS}} against {committed[quantity]:{DIGITS}}; this stage does not refit the committed curve")
    for b, (mine, theirs) in enumerate(zip(point["values"], committed["values"])):
        if not same_digits(mine, theirs):
            raise ValueError(f"{version} {fit}: the month fit differs from aging_params_{version}.csv in value (bin {b}): "
                             f"{mine:{DIGITS}} against {theirs:{DIGITS}}; this stage does not refit the committed curve")


# ---------------------------------------------------------------- tasks (one worker process each)
def version_task(spec):
    """One version: the month fit checked against the committed point and the day fit, for both fits. Key: fits {fit: {month, day, k_trunc}}."""
    version = spec["version"]
    net, rep, ctx, ages = aging.real_context(version, spec["start"], spec["end"])
    node_mask = stagekit.all_true_to_none(agefit.dated_mask(rep))
    rd = agefit.age_row(ctx, ages, node_mask=node_mask)
    n_bins = ages["n_bins"]
    month_table = agefit.prepare(rd, n_bins)
    table = day_table(ages, ctx["hit_t"], ctx["hit_parent"], spec["start"], spec["end"], node_mask, rd["k_trunc"], rd["cls_of_k"])
    print(f"note: {version}: {table['nm']:,} days with a cell, {len(table['k']):,} cells, k_trunc {rd['k_trunc']}", flush=True)
    out = {}
    for fit, beta in FIT_BETA:
        month = agefit.fit(month_table, beta=beta)
        check_month_fit(version, fit, month, spec["committed"][fit])
        day = agefit.fit(table, beta=beta)
        if day["fit_note"] or not day["converged"]:
            raise ValueError(f"{version} {fit}: the day fit has {'no estimate (' + day['fit_note'] + ')' if day['fit_note'] else 'not converged'}")
        keys = ("a", "beta", "values")
        out[fit] = {"month": {k: month[k] for k in keys}, "day": {k: day[k] for k in keys}, "k_trunc": int(rd["k_trunc"])}
        print(f"note: {version} {fit}: month a = {month['a']:.5g}, beta = {month['beta']:.5g}; day a = {day['a']:.5g}, beta = {day['beta']:.5g}", flush=True)
    return {"fits": out}


def run_task(spec):
    """Entry point of one worker process: the result of the task of spec plus its seconds and peak memory."""
    t0 = time.time()
    out = version_task(spec)
    gc.collect()
    out["seconds"] = time.time() - t0
    out["peak_mb"] = stagekit.peak_memory_mb()
    return out


# ---------------------------------------------------------------- assembly
def fit_rows(version, fit, done, committed, provisional):
    """The 12 rows (dicts) of one (version, fit) and its numbers: month and day curves with the shift of every bin.

    Everything is rounded to the 8 digits the files carry before a quotient is formed, so the shift and its share can be recomputed
    from the committed table.
    """
    month, day = aging.round8(done["month"]["values"]), aging.round8(done["day"]["values"])
    lo, hi = aging.round8(committed["lo"]), aging.round8(committed["hi"])
    a_month, a_day = aging.round8([done["month"]["a"]])[0], aging.round8([done["day"]["a"]])[0]
    beta_month, beta_day = aging.round8([done["month"]["beta"]])[0], aging.round8([done["day"]["beta"]])[0]
    usable = np.isfinite(month) & (month > 0) & np.isfinite(day)
    ref = np.arange(N_BINS) == REF_BIN
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(usable & ~ref, day / month - 1.0, NAN)
        half = np.where(np.isfinite(month) & (month > 0), (hi - lo) / 2.0 / month, NAN)
    shift = np.where(ref & usable, 0.0, shift)
    shift, half = aging.round8(shift), aging.round8(half)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(np.isfinite(shift) & np.isfinite(half) & (half > 0) & ~ref, np.abs(shift) / half, NAN)
    share = aging.round8(share)
    labels = aging_params.bin_labels(aging.EDGES_LO_DAYS)
    rows = [{"version": version, "fit": fit, "bin": b, "age_bin": labels[b], "value_month": month[b], "value_day": day[b], "shift": shift[b],
             "value_lo": lo[b], "value_hi": hi[b], "half_width": half[b], "shift_over_half_width": share[b], "a_month": a_month,
             "a_day": a_day, "beta_month": beta_month, "beta_day": beta_day, "k_trunc": done["k_trunc"], "estimator": ESTIMATOR,
             "provisional": provisional} for b in range(N_BINS)]
    absolute = np.abs(shift)
    biggest = lambda values: float(np.max(values[np.isfinite(values)])) if np.isfinite(values).any() else NAN
    numbers = [(version, fit, "headline", "max_abs_shift_young", biggest(absolute[:YOUNG_BINS])),
               (version, fit, "headline", "max_abs_shift", biggest(absolute)),
               (version, fit, "headline", "max_shift_over_half_width", biggest(share)),
               (version, fit, "headline", "a_rel_shift", a_day / a_month - 1.0),
               (version, fit, "headline", "beta_shift", beta_day - beta_month)]
    return rows, numbers


def typed(rows):
    """The rows as a typed DataFrame in COLUMNS order."""
    frame = pd.DataFrame(rows)[list(COLUMNS)]
    for column in ("bin", "k_trunc"):
        frame[column] = frame[column].astype("Int64")
    frame["provisional"] = frame["provisional"].astype(bool)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to run (default: all three)")
    ap.add_argument("--max-workers", type=int, default=DEFAULT_WORKERS, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a subset of versions")
    args = ap.parse_args()
    if args.max_workers < 1:
        ap.error("--max-workers must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS)
    if partial and not args.provisional:
        print("error: a subset of versions would write final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) one window from the full pooled net, used unchanged for every version (as aging.py does), and the committed curves
    try:
        net_full = load.load_net("full", families=params.FAMILIES)
        start, end = events.family_window(net_full)
        committed = {v: committed_fits(v) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    del net_full
    gc.collect()
    print(f"note: window {stagekit.iso(start)} to {stagekit.iso(end)}{' (provisional)' if args.provisional else ''}", flush=True)
    provisional = bool(args.provisional or any(c["provisional"] for v in versions for c in committed[v].values()))

    # (b) one task per version, collected by key
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "committed": committed[v]}) for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the tables, built before the first write
    try:
        rows, numbers = [], [("", "", "", name, value) for name, value in (
            ("n_bins", N_BINS), ("ref_bin", REF_BIN), ("n_young_bins", YOUNG_BINS), ("provisional", provisional), ("estimator", ESTIMATOR))]
        for version in versions:
            for fit, _ in FIT_BETA:
                one_rows, one_numbers = fit_rows(version, fit, results[version]["fits"][fit], committed[version][fit], provisional)
                rows += one_rows
                numbers += one_numbers
                shares = {n[3]: n[4] for n in one_numbers}
                print(f"note: {version} {fit}: largest shift {shares['max_abs_shift']:.2%} (bins 0 to {YOUNG_BINS - 1}: {shares['max_abs_shift_young']:.2%}), "
                      f"largest share of the interval half-width {shares['max_shift_over_half_width']:.3g}, a {shares['a_rel_shift']:+.2%}, "
                      f"beta {shares['beta_shift']:+.4f}", flush=True)
        table = typed(rows)
        numbers_df = numbers_frame([(STAGE, *row) for row in numbers])
        bad = [n for n in numbers_df["name"].unique() if any(part in n.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"numbers named {bad} would be held-out statistics (D-15)")
        print(f"wrote {load.save_table(table, 'aging_month_bias', RQ, float_format=params.FLOAT_FORMAT)}")
        print(f"wrote {load.save_table(numbers_df, 'numbers_aging_month_bias', RQ, float_format=params.FLOAT_FORMAT)}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
