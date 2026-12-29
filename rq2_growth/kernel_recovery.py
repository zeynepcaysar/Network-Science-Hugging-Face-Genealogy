"""RQ2 recovery stage: does the headline estimator find a planted (a, beta) on networks grown under the observed arrivals? (SC2, KERN-04;
D-01, D-05, research flag 4).

Run:   python rq2_growth/kernel_recovery.py [--versions full no_swarm quant_collapsed] [--settings M1_a1 M1_a3 M1p_b07 M1p_b13 M1p_a02]
                                            [--n-calib 10] [--assert-seeds 101 102 103] [--reps 200] [--max-workers 1] [--provisional]
       A subset of versions or settings, another number of calibration seeds, other asserted seeds or fewer than 200 replicates need
       --provisional: the run then marks every row provisional and exits 2 without it. The asserted seeds may not be calibration seeds.
Input: the frozen network through load.py (HFG_DATA replaces data/). No official list and no date supplement is read: the simulated nets
       come from arrival schedules only (load.arrivals_like of the pooled four-family net of each version).
Steps: per (version, setting, seed) one run: load.simulate grows a network of the rule (M1: weight k + a; M1': (k + a)^beta) on the observed
       arrival schedule of the version, the window runs from the first simulated event to events.WINDOW_END, and the same chain as the
       headline fits it (events.replay, bootstrap.net_context, row_data, kernel.fit_prepared on the degrees up to k_trunc, D-01). Calibration
       seeds 1..N run the point fit only. The asserted seeds also run the two-way Poisson(1) bootstrap (D-05, --reps replicates, the
       sensitivity default) and summarise it. The simulation stream is the label ("kernel_recovery", version, setting, seed) and the
       bootstrap stream the net_key "recovery:<setting>:<seed>", so a rerun is bit-identical whatever --max-workers is (D-07).
Rule:  an asserted run passes only when BOTH checks hold for a and for beta: (1) the planted value lies inside the percentile CI, and
       (2) the point estimate is within TOL of it, TOL = 4 x the sample standard deviation (ddof 1) of the estimate over the calibration
       seeds of the same (version, setting), rounded up to two significant digits. In a world without real dependence the bootstrap CI is
       about 2.5 times conservative, so the point check carries the sharpness; the seeds that set a tolerance never test it (research
       flag 4). The planted beta stays in [0.7, 1.3]: beta >= 1.5 condenses the network (research Pitfall 2) and a simulation then
       costs about 41 s.
Output (results/rq2/, HFG_RESULTS replaces results/): kernel_recovery.csv (one row per version, setting, seed and role),
       kernel_recovery_tolerances.csv (calibration mean, sd and TOL per version and setting), numbers_kernel_recovery.csv (asserted and
       passed counts) and kernel_recovery.md (the note). Tables only through load.save_table, floats with 8 significant digits, no date
       or time of the run, so a rerun gives the same bytes.
Coverage: three versions, five settings (M1 with a = 1 and a = 3; M1' with beta 0.7 and 1.3 at a = 1, and a = 0.2 at beta = 1).
Time:  about 4 to 5 s for a simulation and 4 to 5 s for a fit per network: 195 runs plus 45 bootstraps, about 45 minutes in one process,
       minutes with --max-workers 8 (each worker holds one version's schedule and one simulated net).
Exit codes: 0 done; 1 an error (missing data, failed task, overlapping seeds); 2 a partial run without --provisional; 3 a run that
       wrote its tables and found an asserted row that failed (not for a --provisional run).
"""
import argparse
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

import load  # noqa: E402
from rq2lib import bootstrap, events, exposure, kernel, note, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "kernel_recovery"
RQ = "rq2"
RECOVERY_SETTINGS = (("M1_a1", "M1", 1.0, 1.0), ("M1_a3", "M1", 3.0, 1.0), ("M1p_b07", "M1p", 1.0, 0.7),
                     ("M1p_b13", "M1p", 1.0, 1.3), ("M1p_a02", "M1p", 0.2, 1.0))  # (setting, rule, a, beta); M1 fixes beta = 1
N_CALIB = 10             # calibration seeds 1..N_CALIB: point fit only, they set the tolerances
ASSERT_SEEDS = (101, 102, 103)  # asserted seeds, disjoint from the calibration seeds: point fit plus bootstrap
TOL_SD_MULTIPLE = 4      # TOL = this many sample standard deviations of the calibration estimates, rounded up to two significant digits
BETA_RANGE = (0.7, 1.3)  # planted beta stays inside (research Pitfall 2)
OUTPUTS = ("kernel_recovery.csv", "kernel_recovery_tolerances.csv", "numbers_kernel_recovery.csv", "kernel_recovery.md")
SIM_LABEL = "kernel_recovery"
RECOVERY_COLUMNS = ("version", "setting", "rule", "seed", "role", "a_true", "beta_true", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi",
                    "k_trunc", "n_hits", "a_at_bound", "converged", "fit_note", "n_boot", "n_boot_failed", "tol_a", "tol_beta",
                    "covered_a", "covered_beta", "within_tol_a", "within_tol_beta", "passed", "provisional")
TOLERANCE_COLUMNS = ("version", "setting", "rule", "a_true", "beta_true", "n_calib", "a_mean", "a_sd", "tol_a", "beta_mean", "beta_sd",
                     "tol_beta")
INT_COLUMNS = ("seed", "k_trunc", "n_hits", "n_boot", "n_boot_failed", "n_calib")
FLAG_COLUMNS = ("a_at_bound", "converged", "covered_a", "covered_beta", "within_tol_a", "within_tol_beta", "passed", "provisional")
TEXT_COLUMNS = ("version", "setting", "rule", "role", "fit_note")
SETTING_NAMES = tuple(s[0] for s in RECOVERY_SETTINGS)

_SCHEDULES = {}  # per process: the arrival schedule of the version this worker last used


# ---------------------------------------------------------------- helpers
def round_up_2sf(x):
    """x rounded up to two significant digits (0.8091 -> 0.81, 1.1356 -> 1.2); NaN, 0 and negative values come back as they are."""
    if not np.isfinite(x) or x <= 0:
        return float(x)
    exponent = int(np.floor(np.log10(x))) - 1
    return float(f"{int(np.ceil(round(x / 10.0 ** exponent, 9)))}e{exponent}")  # decimal text, so 12e-1 is exactly 1.2


def schedule_of(version):
    """load.arrivals_like of the pooled four-family net of the version, kept for the next run of this process."""
    if version not in _SCHEDULES:
        _SCHEDULES.clear()
        _SCHEDULES[version] = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    return _SCHEDULES[version]


def simulate_row(spec):
    """One run (a dict of the recovery columns up to n_boot_failed) for the spec of a (version, setting, seed, role)."""
    version, setting, rule, seed, role = spec["version"], spec["setting"], spec["rule"], spec["seed"], spec["role"]
    options = {"a": spec["a_true"]} if rule == "M1" else {"a": spec["a_true"], "beta": spec["beta_true"]}
    sim = load.simulate(schedule_of(version), rule, seed=(SIM_LABEL, version, setting, seed), **options)
    start, end = events.family_window(sim)
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)
    ctx = bootstrap.net_context(sim, rep, bounds, months, version, f"recovery:{setting}:{seed}")
    rd = bootstrap.row_data(ctx)
    nan = float("nan")
    row = {"version": version, "setting": setting, "rule": rule, "seed": seed, "role": role, "a_true": spec["a_true"],
           "beta_true": spec["beta_true"], "a": nan, "a_lo": nan, "a_hi": nan, "beta": nan, "beta_lo": nan, "beta_hi": nan,
           "k_trunc": rd["k_trunc"], "n_hits": rd["n_hits"], "a_at_bound": False, "converged": False, "fit_note": rd["fit_note"],
           "n_boot": 0, "n_boot_failed": 0}
    if rd["fit_note"]:
        return row
    if role == "assert":
        stats = bootstrap.summarise(rd, bootstrap.point_estimate(rd), bootstrap.run(ctx, [rd], spec["reps"])[0])
        row.update({name: stats[name] for name in ("a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "a_at_bound", "converged",
                                                   "n_boot", "n_boot_failed")})
    else:
        fit = kernel.fit_prepared(rd["p_fit"])
        row.update({"a": fit["a"], "beta": fit["beta"], "a_at_bound": bool(fit["a_at_bound"]), "converged": bool(fit["converged"])})
    return row


def run_task(spec):
    """Entry point of one worker process: the row of one run plus its seconds."""
    t0 = time.time()
    row = simulate_row(spec)
    return row, time.time() - t0


def tolerance_rows(rows):
    """One dict per (version, setting) with the calibration mean, sd (ddof 1) and TOL of a and beta, in RECOVERY_SETTINGS order."""
    out = []
    versions = sorted({r["version"] for r in rows}, key=load.VERSIONS.index)
    for version in versions:
        for setting, rule, a_true, beta_true in RECOVERY_SETTINGS:
            mine = [r for r in rows if r["version"] == version and r["setting"] == setting and r["role"] == "calibration"]
            if not mine:
                continue
            entry = {"version": version, "setting": setting, "rule": rule, "a_true": a_true, "beta_true": beta_true}
            for name in ("a", "beta"):
                values = np.array([r[name] for r in mine], np.float64)
                values = values[np.isfinite(values)]
                sd = float(np.std(values, ddof=1)) if len(values) >= 2 else float("nan")
                entry[f"{name}_mean"] = float(values.mean()) if len(values) else float("nan")
                entry[f"{name}_sd"] = sd
                entry[f"tol_{name}"] = round_up_2sf(TOL_SD_MULTIPLE * sd)
                entry["n_calib"] = int(len(values))
            out.append(entry)
    return out


def judge(row, tol):
    """The asserted row with tol_a, tol_beta and the flags: covered, within tolerance and passed (NaN anywhere counts as not passing)."""
    row["tol_a"], row["tol_beta"] = tol["tol_a"], tol["tol_beta"]
    for name in ("a", "beta"):
        truth, point, lo, hi, tolerance = row[f"{name}_true"], row[name], row[f"{name}_lo"], row[f"{name}_hi"], tol[f"tol_{name}"]
        row[f"covered_{name}"] = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= truth <= hi)
        row[f"within_tol_{name}"] = bool(np.isfinite(point) and np.isfinite(tolerance) and abs(point - truth) <= tolerance)
    row["passed"] = bool(row["covered_a"] and row["covered_beta"] and row["within_tol_a"] and row["within_tol_beta"])
    return row


def typed_frame(rows, columns, provisional=None):
    """DataFrame of the rows in the column order, with integer columns as Int64 and flag columns as objects (True, False or empty)."""
    frame = pd.DataFrame([{c: r.get(c) for c in columns} for r in rows], columns=list(columns))
    if provisional is not None:
        frame["provisional"] = provisional
    for c in columns:
        if c in INT_COLUMNS:
            frame[c] = frame[c].astype("Int64")
        elif c in FLAG_COLUMNS:
            frame[c] = frame[c].astype(object).where(frame[c].notna(), None)
        elif c not in TEXT_COLUMNS:
            frame[c] = frame[c].astype(np.float64)
    return frame


# ---------------------------------------------------------------- the note
def render_note(table, tolerances, args):
    """The text of kernel_recovery.md, built only from the two tables and the run's arguments (no time, no machine)."""
    asserted = table[table["role"] == "assert"]
    n_assert, n_passed = len(asserted), int(asserted["passed"].eq(True).sum())
    versions = [v for v in load.VERSIONS if v in set(table["version"])]
    per_version = "; ".join(f"{v}: {int(asserted[asserted['version'] == v]['passed'].eq(True).sum())} of {int((asserted['version'] == v).sum())}"
                            for v in versions)
    verdict = ("every asserted run passes both checks" if n_passed == n_assert
               else f"{n_assert - n_passed} asserted runs fail at least one check and are listed in kernel_recovery.csv (passed False)")
    seeds = ", ".join(str(s) for s in sorted(set(int(x) for x in asserted["seed"]))) or "none"
    lines = ["# Simulator recovery of (a, beta) under the observed arrivals (SC2)", ""]
    if args.provisional:
        lines += ["Provisional run: a subset of versions or settings, another seed split or fewer than 200 replicates; the counts below "
                  "are not the committed SC2 result.", ""]
    lines += [
        f"SC2: on networks simulated by load.simulate on the observed arrival schedule of the pooled four-family net of each version, the "
        f"estimator of the headline (truncated Poisson fit at k_trunc, two-way Poisson(1) pigeonhole bootstrap with {args.reps} replicates) "
        f"recovers the planted (a, beta) in {n_passed} of {n_assert} asserted runs ({per_version}); {verdict}.", "",
        "Two checks, both for a and for beta. The CI check: the planted value lies inside the 2.5% to 97.5% percentile limits of the bootstrap. "
        "The point check: the point estimate lies within TOL of the planted value. The point check is the sharper one: in a world without "
        "real dependence the bootstrap CI is about 2.5 times wider than the spread of the estimate over simulation seeds, so a CI alone would "
        "also accept a biased estimate. A run passes only when all four conditions hold.", "",
        f"Seeds and tolerance. TOL = {TOL_SD_MULTIPLE} x the sample standard deviation (ddof 1) of the estimate over the calibration seeds "
        f"1 to {args.n_calib} of the same version and setting (point fit only), rounded up to two significant digits; it is in "
        f"kernel_recovery_tolerances.csv. The asserted seeds are {seeds}; they are disjoint from the calibration seeds, so a seed that "
        "sets a tolerance never tests it. Every simulation and bootstrap stream is a label, so a rerun is bit-identical.", "",
        f"The five settings. M1 plants a = 1 and a = 3 (beta fixed at 1), M1' plants beta = 0.7 and beta = 1.3 at a = 1 and a = 0.2 at beta = 1. "
        f"The planted beta stays in [{BETA_RANGE[0]}, {BETA_RANGE[1]}]: beta of 1.5 and above condenses the network (one node takes a large "
        "share of all edges) and makes a simulation cost about 41 s, so no recovery is asserted there.", "",
        "Scope. This is recovery under the observed arrivals, not under real dependence: the simulated children attach independently given "
        "the kernel, so the intervals here have the width of an independent world and say nothing about the clustering of real uploads "
        "by parent and by uploader that the bootstrap of the headline is for.", "",
        "| version | setting | rule | planted a | planted beta | asserted | passed | max abs error a | max abs error beta | TOL a | TOL beta |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, t in tolerances.iterrows():
        mine = asserted[(asserted["version"] == t["version"]) & (asserted["setting"] == t["setting"])]
        error = {name: (mine[name].astype(float) - float(t[f"{name}_true"])).abs().max() if len(mine) else float("nan")
                 for name in ("a", "beta")}
        shown = lambda x, spec: "n/a" if not np.isfinite(x) else format(x, spec)
        lines.append(f"| {t['version']} | {t['setting']} | {t['rule']} | {float(t['a_true']):g} | {float(t['beta_true']):g} | {len(mine)} | "
                     f"{int(mine['passed'].eq(True).sum())} | {shown(error['a'], '.3g')} | {shown(error['beta'], '.3g')} | "
                     f"{shown(float(t['tol_a']), '.2g')} | {shown(float(t['tol_beta']), '.2g')} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS),
                    help="network versions whose observed arrivals are used (default: all three)")
    ap.add_argument("--settings", nargs="+", choices=SETTING_NAMES, default=list(SETTING_NAMES),
                    help="planted settings (default: all five)")
    ap.add_argument("--n-calib", type=int, default=N_CALIB, help=f"calibration seeds 1..N per setting (default {N_CALIB})")
    ap.add_argument("--assert-seeds", type=int, nargs="+", default=list(ASSERT_SEEDS),
                    help=f"asserted seeds, disjoint from the calibration seeds (default {' '.join(map(str, ASSERT_SEEDS))})")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"bootstrap replicates per asserted run (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="runs executed at a time, each worker in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a subset, another seed split or fewer replicates than the default")
    args = ap.parse_args()
    for name, least in (("n_calib", 2), ("reps", 1), ("max_workers", 1)):  # a standard deviation needs two calibration seeds
        if getattr(args, name) < least:
            ap.error(f"--{name.replace('_', '-')} must be at least {least}")
    args.assert_seeds = sorted(set(args.assert_seeds))
    overlap = sorted(set(args.assert_seeds) & set(range(1, args.n_calib + 1)))
    if overlap:
        print(f"error: the asserted seeds must be disjoint from the calibration seeds 1 to {args.n_calib}; {overlap} are in both "
              "(a seed that sets a tolerance may not test it)", file=sys.stderr)
        return 1
    partial = (set(args.versions) != set(load.VERSIONS) or set(args.settings) != set(SETTING_NAMES) or args.n_calib != N_CALIB
               or tuple(args.assert_seeds) != ASSERT_SEEDS or args.reps < bootstrap.N_BOOT_SENS)
    if partial and not args.provisional:
        print("error: a subset of versions or settings, another seed split or fewer than "
              f"{bootstrap.N_BOOT_SENS} replicates would overwrite the committed recovery results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    settings = [s for s in RECOVERY_SETTINGS if s[0] in args.settings]

    # (a) one task per (version, setting, seed): calibration seeds first, then the asserted ones; results are collected by key
    specs = [{"version": version, "setting": setting, "rule": rule, "a_true": a, "beta_true": beta, "seed": seed, "role": role,
              "reps": args.reps}
             for version in versions for setting, rule, a, beta in settings
             for role, seeds in (("calibration", range(1, args.n_calib + 1)), ("assert", args.assert_seeds)) for seed in seeds]
    print(f"note: {len(specs)} runs ({len(versions)} versions x {len(settings)} settings x {args.n_calib} calibration and "
          f"{len(args.assert_seeds)} asserted seeds), {args.reps} replicates per asserted run"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    rows, spec = [], specs[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers)
    try:
        futures = [pool.submit(run_task, s) for s in specs]
        for spec, future in zip(specs, futures):
            row, seconds = future.result()
            rows.append(row)
            shown = f"a = {row['a']:.3g}, beta = {row['beta']:.4g}" if not row["fit_note"] else row["fit_note"]
            print(f"note: {spec['version']} {spec['setting']} seed {spec['seed']} ({spec['role']}): {shown} (planted a = "
                  f"{spec['a_true']:g}, beta = {spec['beta_true']:g}), k_trunc {row['k_trunc']}, {seconds:.0f}s", flush=True)
    except Exception as e:  # a failed run stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: run {spec['version']} {spec['setting']} seed {spec['seed']} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (b) tolerances from the calibration seeds, then the verdict of every asserted row
    tolerances = tolerance_rows(rows)
    lookup = {(t["version"], t["setting"]): t for t in tolerances}
    rows = [judge(r, lookup[(r["version"], r["setting"])]) if r["role"] == "assert" else r for r in rows]
    table = typed_frame(rows, RECOVERY_COLUMNS, provisional=bool(args.provisional))
    tolerance_frame = typed_frame(tolerances, TOLERANCE_COLUMNS)
    asserted = table[table["role"] == "assert"]
    n_assert, n_passed = len(asserted), int(asserted["passed"].eq(True).sum())

    # (c) numbers: asserted and passed counts per version and setting, per version, and the run's settings
    numbers = [("", "", "", name, value) for name, value in (
        ("n_calib", args.n_calib), ("assert_seeds", ";".join(map(str, args.assert_seeds))), ("n_boot", args.reps),
        ("tol_sd_multiple", TOL_SD_MULTIPLE), ("beta_min_planted", BETA_RANGE[0]), ("beta_max_planted", BETA_RANGE[1]),
        ("n_assert", n_assert), ("n_passed", n_passed), ("provisional", bool(args.provisional)))]
    for version in versions:
        mine = asserted[asserted["version"] == version]
        numbers += [(version, "pooled", "", "n_assert", len(mine)), (version, "pooled", "", "n_passed", int(mine["passed"].eq(True).sum()))]
        for setting, _, a_true, beta_true in settings:
            sub = mine[mine["setting"] == setting]
            numbers += [(version, "pooled", setting, "n_assert", len(sub)), (version, "pooled", setting, "n_passed", int(sub["passed"].eq(True).sum())),
                        (version, "pooled", setting, "max_abs_error_a", float((sub["a"].astype(float) - a_true).abs().max())),
                        (version, "pooled", setting, "max_abs_error_beta", float((sub["beta"].astype(float) - beta_true).abs().max()))]
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])

    # (d) write: tables through load.save_table, the note from the tables
    print(f"wrote {load.save_table(table, 'kernel_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(tolerance_frame, 'kernel_recovery_tolerances', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_kernel_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(table, tolerance_frame, args), load.results_dir(RQ) / 'kernel_recovery.md')}")
    print(f"result: {n_passed} of {n_assert} asserted runs pass both checks")
    if n_passed < n_assert:
        failed = asserted[~asserted["passed"].eq(True)]
        print(f"{'warning' if args.provisional else 'FAIL'}: {len(failed)} asserted runs fail:\n"
              f"{failed[['version', 'setting', 'seed', 'a', 'a_lo', 'a_hi', 'beta', 'beta_lo', 'beta_hi', 'tol_a', 'tol_beta']].to_string(index=False)}")
        return 0 if args.provisional else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
