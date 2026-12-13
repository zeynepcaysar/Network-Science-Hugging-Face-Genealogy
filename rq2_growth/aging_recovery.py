"""RQ2 aging recovery stage: do the two aging estimators find a planted aging curve on networks grown under the observed arrivals?
(DELIV-04 second half, AGE-01; D-02)

Run:   python rq2_growth/aging_recovery.py [--versions full no_swarm quant_collapsed] [--settings exp_tau120 power_nu1 step_beta1 step_joint]
                                           [--n-calib 10] [--assert-seeds 101 102 103] [--reps 200] [--max-workers 1] [--provisional]
       A subset of versions or settings, another number of calibration seeds, other asserted seeds or fewer than 200 replicates need
       --provisional: the run then marks every row provisional and exits 2 without it, writing nothing. The asserted seeds may not be
       calibration seeds (exit 1).
Input: the frozen network through load.py (HFG_DATA replaces data/): only its arrival schedule (load.arrivals_like of the pooled
       four-family net of each version); the primary kernel offset a of results/rq2/params_{version}.csv (settings 1 and 2); and the
       committed step tables results/rq2/aging_params_{version}.csv of plan 07-01 through rq2lib.aging_params (settings 3 and 4).
Steps: per (version, setting, seed) load.simulate grows a network on the observed schedule of the version with a planted aging
       curve; the window runs from the first simulated event to events.WINDOW_END; the same chain as the real aging stage reads it:
       events.replay, rq2lib.agefit.age_context (12 age bins, edges AGE_EDGES_DAYS_FINE), the dated parents, the headline k_trunc.
       Two estimators are under test, each named in the estimator column:
         ageparam-1 (rq2lib.ageparam.profile): tau of an exponential or nu of a power law, the aging function integrated exactly over
         every exposure piece, (a, beta) refitted at each value; plan 07-09 calls the same function on the real network.
         agefit-1 (rq2lib.agefit.fit): the step curve of the real data (same edges, reference bin 30-60 days, dated-parent mask,
         truncation rule), the beta = 1 fit and the joint fit, and the joint beta.
       Settings: exp_tau120 (exponential, tau 120 days, the version's primary a, beta 1), power_nu1 (power law, nu 1, same a and beta),
       step_beta1 (the beta1 row of the committed aging parameter file: its a, beta 1 and 12-step table) and step_joint (the joint
       row: its a, beta and step table). Calibration seeds 1..N run point fits; the asserted seeds also run the two-way Poisson(1)
       bootstrap (--reps replicates, the shared weights of rq2lib.bootstrap.draw_weights) for every quantity. Streams are labels
       ("aging_recovery", version, setting, seed) and the net key aging_recovery:<setting>:<seed>, so a rerun is bit-identical
       whatever --max-workers is.
Target: a step value is compared with what the month-factor estimator returns on the planted model with no noise (rq2lib.agebias: the
       expected hits of every age piece on the network's own arrivals and degrees, fitted by the same estimator), never with the planted
       curve at a bin midpoint and no longer with the weighted bin average of the planted curve, which stays in the column bin_average.
       The month-factor bias (the estimator holds one factor per calendar month and the arrivals come in bursts within a month) and the
       wide-bin shape of the curve (a step model in wide bins does not reproduce a smooth curve's bin average) are in the target, so
       a bin passes or fails for what the estimator does with them removed from the comparison. The target is exact for the step tables, the
       exponential and the power law, so the beta = 1 bins of power_nu1 are asserted too. Tau, nu and the joint beta are checked against their
       planted values.
Rule:  a quantity is asserted when it is the planted tau or nu, the joint beta of step_joint, or a free bin of an asserted kind with at least
       MIN_BIN_HITS hits on every calibration seed (else it is reported). TOL = TOL_SD_MULTIPLE (4) x the sample standard deviation (ddof 1) of
       the error over the calibration seeds of the same version, setting and quantity, rounded up to two significant digits; the seeds that
       set a tolerance never test it. The stage is judged on counts, by the owner's choice:
         guard   no asserted quantity is flagged. With K asserted quantities in the run and n calibration errors each, a quantity is flagged
                 when |mean error| > c x its standard error, c = t(n - 1).isf(BIAS_FAMILY_ALPHA / (2 K)) (Bonferroni, family level 0.05: a run
                 whose every target is unbiased raises any flag with probability at most 0.05, 0.049 if the quantities were independent).
                 For a full run K = 141 and n = 10, so c = 5.55.
         tol     the checks outside their 4-sd tolerance (one per asserted quantity and asserted seed) number at most count_bound(n, p), the
                 smallest m with P(Binomial(n, p) <= m) >= TOL_MISS_LEVEL (0.975), where p = 2 x t(n_calib - 1).sf(TOL_SD_MULTIPLE) = 0.00311
                 is the chance that an unbiased estimate misses its tolerance (rounding the tolerance up only lowers it). At 423 checks
                 the bound is 4, and the chance of staying within it is 0.989.
         interval  the planted-or-target value lies outside the 95% bootstrap interval in at most count_bound(n, 0.05) of the checks, at the level
                 INTERVAL_MISS_LEVEL (0.975); at 423 checks the bound is 30, and the chance of staying within it is 0.977.
       An unbiased estimate therefore passes the stage with probability about 0.92 when the intervals have their nominal 95% coverage and
       about 0.94 at the conservative coverage the bootstrap showed in the first recovery run. The owner accepted this probability on
       13 December 2026, before the run, with the family level 0.05 and both bound levels 0.975 kept; it does not reach 0.95. Every binomial
       figure treats the checks as independent, although the checks of one fit on one network share that network and its bootstrap draws,
       so a large miss count is somewhat more likely than the binomial says. The rule replaced the first one after the first recovery run
       failed it: that rule asked every tolerance check and every interval to hold, and an unbiased estimate passes the 423 tolerance checks
       alone only about 27% of the time. The bounds and levels are fixed in code before any run and are not changed after one. Every
       asserted row keeps within_tol, covered and the quantity's bias_ok, so each single miss stays visible; its passed is False only for
       a reason the stage fails on (its quantity is flagged, or a miss when that count is over its bound), and stage_passed is the stage's
       verdict on every asserted row. A failed stage is written and reported (exit 3).
       Reported, not asserted: the joint fits of the smooth curves (a wide bin shifts a free beta a little), the bins of a fit that is not the
       planted kernel, thin bins, and, once at half the simulator step (HALF_STEP rows: power_nu1 and step_beta1 on no_swarm, seeds 1 to 3),
       the same quantities.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_recovery.csv (one row per version, setting, seed and checked quantity),
       aging_recovery_tolerances.csv (per quantity: asserted or reported with the reason, n_calib, mean_error, se_error, sd_error, TOL,
       and the guard's bias_t, bias_crit and bias_ok),
       numbers_aging_recovery.csv and aging_recovery.md (the note). Tables only through load.save_table, floats with 8 significant
       digits, no date or time of the run, so a rerun gives the same bytes. Matched base models: no row, a simulated network carries no
       matched-base subtrees (the real base rows are in aging_groups.csv, plan 07-13).
Coverage: three versions x four settings x (10 calibration + 3 asserted seeds) + 6 half-step networks.
Time:  a simulation costs 5 to 10 s and a fit about 1 s; a bootstrap of the step fits about 1 minute and of tau or nu a few minutes
       per asserted network, about 1.5 to 3 GB per worker.
Exit codes: 0 done; 1 an error (missing data, failed task, overlapping seeds); 2 a partial run without --provisional; 3 a run that wrote
       its tables and failed the count rule.
"""
import argparse
import gc
import math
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
from scipy import stats  # noqa: E402

import load  # noqa: E402
from kernel_recovery import round_up_2sf  # noqa: E402
from rq2lib import agebias, agefit, ageparam, aging_params, bootstrap, events, exposure, note, params, stagekit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "aging_recovery"
RQ = "rq2"
SETTING_NAMES = ("exp_tau120", "power_nu1", "step_beta1", "step_joint")
PLANTED_TAU_DAYS = 120.0  # test values chosen for this plan; neither is read from the real curve
PLANTED_NU = 1.0
N_CALIB = 10              # calibration seeds 1..N_CALIB: point fits, they set the tolerances
ASSERT_SEEDS = (101, 102, 103)  # asserted seeds, disjoint from the calibration seeds: point fits plus the bootstrap
TOL_SD_MULTIPLE = 4       # TOL = this many sample standard deviations of the calibration errors, rounded up to two significant digits
MIN_BIN_HITS = 30         # a free bin is asserted when every calibration seed has at least this many hits in it
BIAS_FAMILY_ALPHA = 0.05  # family level of the bias guard: Bonferroni over the asserted quantities of a run, fixed before any run
TOL_MISS_LEVEL = 0.975    # binomial level of the bound on the tolerance misses of the stage (fixed before any run)
INTERVAL_MISS_LEVEL = 0.975  # binomial level of the bound on the interval misses of the stage (fixed before any run)
INTERVAL_MISS_CHANCE = 0.05  # the nominal miss rate of a 95% interval
HALF_STEP_VERSION = "no_swarm"
HALF_STEP_SETTINGS = ("power_nu1", "step_beta1")
HALF_STEP_SEEDS = (1, 2, 3)
SIM_LABEL = "aging_recovery"
OUTPUTS = ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", "aging_recovery.md")
FITS = ("beta1", "joint")  # the two step fits of agefit; "param" is the ageparam profile of a parametric setting
FIT_BETA = {"beta1": 1.0, "joint": None}
# the quantities that are asserted (setting, fit, quantity); every other checked quantity is reported
ASSERTED_KINDS = frozenset({("exp_tau120", "param", "tau"), ("power_nu1", "param", "nu"), ("exp_tau120", "beta1", "bin"),
                            ("power_nu1", "beta1", "bin"), ("step_beta1", "beta1", "bin"), ("step_joint", "joint", "beta"),
                            ("step_joint", "joint", "bin")})
RECOVERY_COLUMNS = ("version", "setting", "seed", "role", "sim_step", "quantity", "fit", "bin", "estimator", "planted", "estimate", "lo", "hi",
                    "hits", "k_trunc", "converged", "fit_note", "n_boot", "n_boot_failed", "aging_point_id", "tol", "covered", "within_tol",
                    "passed", "stage_passed", "provisional", "bin_average")
TOLERANCE_COLUMNS = ("version", "setting", "quantity", "fit", "bin", "estimator", "asserted", "reason", "n_calib", "min_hits", "mean_error",
                     "se_error", "sd_error", "tol", "bias_t", "bias_crit", "bias_ok")
INT_COLUMNS = ("seed", "bin", "hits", "k_trunc", "n_boot", "n_boot_failed", "n_calib", "min_hits")
FLAG_COLUMNS = ("converged", "covered", "within_tol", "passed", "stage_passed", "provisional", "asserted", "bias_ok")
TEXT_COLUMNS = ("version", "setting", "role", "quantity", "fit", "estimator", "fit_note", "aging_point_id", "reason")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
NAN = float("nan")

_SCHEDULES = {}  # per process: the arrival schedule of the version this worker last used


# ---------------------------------------------------------------- planted curves
def is_asserted_kind(setting, fit, quantity):
    """True when a (setting, fit, quantity) is one of the asserted kinds of the design (a bin is then asserted only with enough hits)."""
    return (setting, fit, quantity) in ASSERTED_KINDS


def schedule_of(version):
    """load.arrivals_like of the pooled four-family net of the version, kept for the next run of this process."""
    if version not in _SCHEDULES:
        _SCHEDULES.clear()
        _SCHEDULES[version] = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    return _SCHEDULES[version]


def plant(version, setting):
    """{a, beta, aging, point_id} of a setting: the aging spec of load.simulate and the kernel it is planted with.

    exp_tau120 and power_nu1 use the version's primary offset a (results/rq2/params_{version}.csv) and beta = 1; the step settings
    read the beta1 or joint rows of the committed aging parameter file (their own a and beta, the spec of aging_params.aging_spec,
    and the point_id that stamps those rows).
    """
    if setting in ("exp_tau120", "power_nu1"):
        aging = ("exp", PLANTED_TAU_DAYS) if setting == "exp_tau120" else ("power", PLANTED_NU)
        return {"a": float(params.primary_row(version)["a"]), "beta": 1.0, "aging": aging, "point_id": ""}
    rows = aging_params.fit_rows(aging_params.read_aging_params(version), "beta1" if setting == "step_beta1" else "joint")
    point = aging_params.kernel_point(rows)
    return {"a": float(point["a"]), "beta": float(point["beta"]), "aging": aging_params.aging_spec(rows),
            "point_id": aging_params.point_id(rows)}


def curve_of(aging):
    """(kind, params) of a planted aging spec as ageparam.bin_average takes them."""
    if aging[0] == "piecewise":
        return "piecewise", (aging[1], aging[2])
    return aging[0], tuple(aging[1:])


# ---------------------------------------------------------------- one network
def percentile_limits(values):
    """(2.5%, 97.5%) percentiles of the finite values (linear interpolation), NaN when there are none."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return NAN, NAN
    lo, hi = np.percentile(values, [100 * (1 - bootstrap.CI_LEVEL) / 2, 100 * (1 + bootstrap.CI_LEVEL) / 2])
    return float(lo), float(hi)


def network_rows(spec, schedule, planted):
    """The raw rows (dicts of RECOVERY_COLUMNS up to aging_point_id, plus bin_average) of one simulated network: every checked quantity.

    spec: version, setting, seed, role ("calibration", "assert" or "half"), reps (bootstrap replicates, asserted seeds only), step (the
    simulator step), end_sec (optional window end). planted: plant()'s dict. The network is grown with the planted aging on the
    schedule, read by the chain of the real aging stage, and every quantity of the setting is one row (NaN with a fit_note when the
    network gives no estimate). The planted value of tau, nu and the joint beta is the planted parameter. The planted value of a step
    bin, of every setting and both fits, is the exact no-noise target: what agefit.fit returns on the expected hits of the planted model
    on this network (agebias.no_noise_fit, with the fit's beta and the window start), which carries the month-factor bias and the wide-bin
    shape of the curve; the weighted bin average of the planted curve that the first version of this check used is kept in bin_average
    (NaN on a row that is not a bin). A target that cannot be fitted leaves the planted value of the bins NaN and puts its note in fit_note.
    """
    version, setting, seed, role = spec["version"], spec["setting"], spec["seed"], spec["role"]
    step = spec.get("step", load.SIM_STEP)
    suffix = ("half_step",) if role == "half" else ()
    sim = load.simulate(schedule, None, a=planted["a"], beta=planted["beta"], aging=planted["aging"], step=step,
                        seed=(SIM_LABEL, version, setting, seed) + suffix)
    start, end = events.family_window(sim)
    if spec.get("end_sec") is not None:
        end = int(spec["end_sec"])
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)
    net_key = f"{STAGE}:{setting}:{seed}" + (":half" if role == "half" else "")
    ctx, ages = agefit.age_context(sim, rep, bounds, months, version, net_key)
    node_mask = stagekit.all_true_to_none(agefit.dated_mask(rep))
    rd = agefit.age_row(ctx, ages, node_mask=node_mask)
    n_bins = ages["n_bins"]
    reps = spec.get("reps", 0) if role == "assert" else 0
    kind, curve = curve_of(planted["aging"])
    ref = agefit.REF_BIN
    k_trunc = rd["k_trunc"]

    def row(quantity, fit, bin_, estimator, truth, estimate=NAN, lo=NAN, hi=NAN, hits=0, converged=False, fit_note="", n_boot=0, n_failed=0,
            average=NAN):
        return {"version": version, "setting": setting, "seed": seed, "role": role, "sim_step": step, "quantity": quantity, "fit": fit,
                "bin": bin_, "estimator": estimator, "planted": truth, "estimate": estimate, "lo": lo, "hi": hi, "hits": hits,
                "k_trunc": k_trunc, "converged": converged, "fit_note": fit_note, "n_boot": n_boot,
                "n_boot_failed": n_failed, "aging_point_id": planted["point_id"], "bin_average": average}

    rows = []
    free_bins = [b for b in range(n_bins) if b != ref]
    param_name = {"exp": "tau", "power": "nu"}.get(kind)
    if param_name is not None:  # (1) the parametric quantity, ageparam-1
        truth = float(curve[0])
        if rd["fit_note"]:
            rows.append(row(param_name, "param", None, ageparam.ESTIMATOR, truth, fit_note=rd["fit_note"]))
        else:
            out = ageparam.profile(ctx, ages, kind, node_mask=node_mask, k_max=k_trunc, with_deviance=False)
            lo = hi = NAN
            n_failed = 0
            if reps and not out["fit_note"]:
                pp = ageparam.prepare_pieces(ctx, ages, node_mask=node_mask, k_max=k_trunc)
                estimates = np.full(reps, NAN)
                for r in range(reps):
                    wp, wu = bootstrap.draw_weights(ctx, r)
                    estimates[r] = ageparam.replicate_profile(pp, kind, out, wp, wu)["params"][0]
                lo, hi = percentile_limits(estimates)
                n_failed = int((~np.isfinite(estimates)).sum())
                del pp
            text = out["fit_note"] or ("the estimate is on a bound of the search range" if out["at_bound"] else "")
            rows.append(row(param_name, "param", None, ageparam.ESTIMATOR, truth, out["params"][0], lo, hi, int(rd["n_hits"]),
                            bool(out["converged"]), text, reps, n_failed))
    # (2) the step fits, agefit-1: the bins of both fits and the joint beta
    table = None if rd["fit_note"] else agefit.prepare(rd, n_bins)
    for fit_name in FITS:
        beta = FIT_BETA[fit_name]
        point = agefit.fit(table, beta=beta) if table is not None else None
        note_text = rd["fit_note"] if point is None else point["fit_note"]
        if point is None or point["fit_note"]:
            for b in free_bins:
                rows.append(row("bin", fit_name, b, agefit.ESTIMATOR, NAN, fit_note=note_text))
            if beta is None:
                rows.append(row("beta", fit_name, None, agefit.ESTIMATOR, planted["beta"], fit_note=note_text))
            continue
        limits = None
        if reps:
            limits = agefit.summarise(point, agefit.replicates(ctx, rd, n_bins, point, reps, beta=beta))
        factor = ageparam.month_factors(rd, table, point, ages)
        keep = np.ones(len(ages["node"]), bool) if node_mask is None else node_mask[ages["node"]]
        keep &= ages["k"] <= k_trunc
        weights = ageparam.piece_weights(ages["k"], ages["seconds"], ages["calendar_month"], factor, planted["a"], planted["beta"]) * keep
        average = ageparam.bin_average(kind, curve, ages, weights, ctx["entry_sec"])
        target = agebias.no_noise_fit(ctx, ages, rd, table, planted, beta, t0=start, node_mask=node_mask)
        target_note = f"target: {target['fit_note']}" if target["fit_note"] else ""
        n_boot = limits["n_boot"] if limits else 0
        n_failed = limits["n_boot_failed"] if limits else 0
        flag = bool(point["converged"])
        if beta is None:
            rows.append(row("beta", fit_name, None, agefit.ESTIMATOR, planted["beta"], point["beta"],
                            limits["beta_lo"] if limits else NAN, limits["beta_hi"] if limits else NAN, int(rd["n_hits"]), flag, "",
                            n_boot, n_failed))
        for b in free_bins:
            rows.append(row("bin", fit_name, b, agefit.ESTIMATOR, NAN if target_note else float(target["values"][b]), float(point["values"][b]),
                            float(limits["values_lo"][b]) if limits else NAN, float(limits["values_hi"][b]) if limits else NAN,
                            int(rd["hits_bin"][b]), flag, target_note, n_boot, n_failed, float(average[b])))
    return rows


def run_task(spec):
    """Entry point of one worker process: (rows of one network, seconds)."""
    t0 = time.time()
    rows = network_rows(spec, schedule_of(spec["version"]), plant(spec["version"], spec["setting"]))
    gc.collect()
    return rows, time.time() - t0


# ---------------------------------------------------------------- tolerances and verdicts
def _key(r):
    return (r["version"], r["setting"], r["fit"], r["quantity"], -1 if r["bin"] is None or pd.isna(r["bin"]) else int(r["bin"]))


def _reason(setting, fit, quantity, asserted):
    """Why a quantity is only reported (empty for an asserted one): too few hits in the bin, the joint fit of a network planted with beta 1,
    or a beta = 1 fit of a network planted with the joint beta. A power-law bin is asserted like any other, its target being exact."""
    if asserted:
        return ""
    if is_asserted_kind(setting, fit, quantity):
        return f"reported: fewer than {MIN_BIN_HITS} hits in the bin on a calibration seed"
    if fit == "joint" and setting != "step_joint":
        return "reported: joint fit (beta free) of a network planted with beta 1 (a wide bin shifts a free beta a little)"
    return "reported: the beta = 1 fit of a network planted with the joint beta, not the planted kernel"


def tolerance_rows(rows):
    """One dict (TOLERANCE_COLUMNS) per checked quantity with calibration rows: the error statistics, TOL and the bias guard.

    The error of a seed is the estimate minus the planted value (for a bin, minus the exact target of that network); mean_error is their
    mean, sd_error their sample sd (ddof 1), se_error = sd_error / sqrt(n); TOL = TOL_SD_MULTIPLE x sd_error rounded up to two significant
    digits, only for an asserted quantity (empty otherwise). A bin is asserted when its setting, fit and quantity are asserted kinds and
    every calibration seed has at least MIN_BIN_HITS hits in it. The list ends with bias_guard over the asserted quantities, which adds
    bias_t, bias_crit and bias_ok.
    """
    mine = [r for r in rows if r["role"] == "calibration"]
    order = {}
    for r in mine:
        order.setdefault(_key(r), []).append(r)
    versions = {v: i for i, v in enumerate(load.VERSIONS)}
    settings = {s: i for i, s in enumerate(SETTING_NAMES)}
    out = []
    for key in sorted(order, key=lambda k: (versions.get(k[0], 9), settings.get(k[1], 9), k[2], k[3], k[4])):
        group = order[key]
        version, setting, fit, quantity, bin_ = key
        errors = np.array([r["estimate"] - r["planted"] for r in group], np.float64)
        errors = errors[np.isfinite(errors)]
        sd = float(np.std(errors, ddof=1)) if len(errors) >= 2 else NAN
        hits = [int(r["hits"] or 0) for r in group]
        min_hits = int(min(hits)) if hits else 0
        asserted = is_asserted_kind(setting, fit, quantity) and (quantity != "bin" or min_hits >= MIN_BIN_HITS)
        out.append({"version": version, "setting": setting, "quantity": quantity, "fit": fit, "bin": None if bin_ < 0 else bin_,
                    "estimator": group[0]["estimator"], "asserted": bool(asserted), "reason": _reason(setting, fit, quantity, asserted),
                    "n_calib": int(len(errors)), "min_hits": min_hits, "mean_error": float(errors.mean()) if len(errors) else NAN,
                    "se_error": sd / math.sqrt(len(errors)) if len(errors) >= 2 else NAN, "sd_error": sd,
                    "tol": round_up_2sf(TOL_SD_MULTIPLE * sd) if asserted and np.isfinite(sd) else NAN})
    return bias_guard(out)


def bias_guard(tolerances, alpha=BIAS_FAMILY_ALPHA):
    """The tolerance rows (new dicts) with the family-wise bias guard: bias_t, bias_crit and bias_ok of every asserted quantity.

    K is the number of asserted rows. For an asserted row with n finite calibration errors, bias_t = mean_error / se_error and
    bias_crit = t(n - 1).isf(alpha / (2 K)), the Bonferroni limit, so that a run whose every target is unbiased flags any quantity with
    probability at most alpha, whatever the dependence between the quantities. bias_ok is |bias_t| <= bias_crit; a quantity whose
    statistic cannot be formed (fewer than two errors) is flagged, never passed unseen. A reported row has NaN bias_t and bias_crit
    and no bias_ok. A mean error of zero with a standard error of zero is no bias.
    """
    k = sum(1 for t in tolerances if t["asserted"])
    out = []
    for t in tolerances:
        t = dict(t)
        t.update({"bias_t": NAN, "bias_crit": NAN, "bias_ok": None})
        if t["asserted"]:
            n, mean, se = int(t["n_calib"]), float(t["mean_error"]), float(t["se_error"])
            if n >= 2 and k:
                t["bias_crit"] = float(stats.t(n - 1).isf(alpha / (2 * k)))
            if np.isfinite(mean) and np.isfinite(se):
                t["bias_t"] = mean / se if se > 0 else (0.0 if mean == 0 else math.copysign(math.inf, mean))
            t["bias_ok"] = bool(abs(t["bias_t"]) <= t["bias_crit"])  # NaN on either side gives False
        out.append(t)
    return out


def tol_miss_chance(n_calib=N_CALIB):
    """The chance that an unbiased estimate misses its 4-sd tolerance: 2 x t(n_calib - 1).sf(TOL_SD_MULTIPLE), 0.00311 for ten seeds.

    The tolerance is rounded up to two significant digits, which only lowers the chance, so a bound built on this value errs on the
    side of passing an unbiased estimate.
    """
    return float(2 * stats.t(max(int(n_calib) - 1, 1)).sf(TOL_SD_MULTIPLE))


def count_bound(n, p, level=TOL_MISS_LEVEL):
    """The smallest m with P(Binomial(n, p) <= m) >= level, the most misses a count of n checks may show; 0 for n = 0.

    At 423 checks the bound is 4 for the tolerance (p = 0.00311) and 30 for a 95% interval (p = 0.05), both at the level 0.975. It is an
    independence approximation: checks of one fit on one network share that network, so large counts are somewhat more likely than this.
    """
    n = int(n)
    m = 0
    while m < n and stats.binom.cdf(m, n, p) < level:
        m += 1
    return m


def _calibration_size(tolerances):
    """The number of calibration errors of the asserted quantities (the largest of them; N_CALIB when none is given)."""
    sizes = [int(t["n_calib"]) for t in tolerances if t["asserted"] and t.get("n_calib") is not None and np.isfinite(float(t["n_calib"]))]
    return max(sizes) if sizes else N_CALIB


def stage_verdict(rows, tolerances):
    """The count rule of the stage on the judged rows (role, within_tol, covered) and the tolerance rows (asserted, bias_ok, n_calib).

    Over the asserted rows (the asserted quantities on the asserted seeds, one tolerance check and one interval check each): the
    tolerance misses (within_tol not True) and the interval misses (covered not True), each against count_bound of its number of checks
    (tol_miss_bound with tol_miss_chance and TOL_MISS_LEVEL, interval_miss_bound with INTERVAL_MISS_CHANCE and INTERVAL_MISS_LEVEL), and
    n_bias_flags, the asserted quantities that the guard flagged (bias_ok False). The stage passes when nothing is flagged and both counts
    are within their bounds. Returns n_tol_checks, n_tol_misses, tol_miss_bound, n_interval_checks, n_interval_misses,
    interval_miss_bound, n_asserted, n_bias_flags and passes. A reported row counts in nothing.
    """
    asserted = [r for r in rows if r["role"] == "asserted"]
    n_checks = len(asserted)
    n_tol_misses = sum(r["within_tol"] is not True for r in asserted)
    n_interval_misses = sum(r["covered"] is not True for r in asserted)
    tol_bound = count_bound(n_checks, tol_miss_chance(_calibration_size(tolerances)), TOL_MISS_LEVEL)
    interval_bound = count_bound(n_checks, INTERVAL_MISS_CHANCE, INTERVAL_MISS_LEVEL)
    n_flags = sum(1 for t in tolerances if t["asserted"] and t.get("bias_ok") is False)
    return {"n_tol_checks": n_checks, "n_tol_misses": int(n_tol_misses), "tol_miss_bound": tol_bound, "n_interval_checks": n_checks,
            "n_interval_misses": int(n_interval_misses), "interval_miss_bound": interval_bound,
            "n_asserted": sum(1 for t in tolerances if t["asserted"]), "n_bias_flags": int(n_flags),
            "passes": bool(n_flags == 0 and n_tol_misses <= tol_bound and n_interval_misses <= interval_bound)}


def judge(rows, tolerances):
    """The rows with TOL, the interval and tolerance checks and the verdict of the stage on every asserted row (new dicts).

    Calibration rows stay calibration; a half-step row becomes reported; an asserted-seed row becomes asserted when its quantity is
    asserted (tolerance table) and reported otherwise. An asserted row gets tol, covered (the planted or target value in [lo, hi]) and
    within_tol (the estimate within tol; NaN anywhere is False): every single miss stays visible. Its passed is False only for a reason
    the stage fails on: its quantity is flagged by the guard (bias_ok False), or it is a tolerance miss while the tolerance misses of the
    stage are over their bound, or an interval miss while the interval misses are over theirs (stage_verdict). stage_passed is the
    verdict of the stage on every asserted row. A reported asserted-seed row gets covered only.
    """
    lookup = {_key(t): t for t in ({**t, "bin": -1 if t["bin"] is None else t["bin"]} for t in tolerances)}
    out = []
    for r in rows:
        r = dict(r)
        r.update({"tol": NAN, "covered": None, "within_tol": None, "passed": None, "stage_passed": None})
        if r["role"] == "half":
            r["role"] = "reported"
        elif r["role"] == "assert":
            t = lookup.get(_key(r))
            asserted = bool(t and t["asserted"])
            r["role"] = "asserted" if asserted else "reported"
            r["covered"] = bool(np.isfinite(r["lo"]) and np.isfinite(r["hi"]) and np.isfinite(r["planted"]) and r["lo"] <= r["planted"] <= r["hi"])
            if asserted:
                r["tol"] = t["tol"]
                r["within_tol"] = bool(np.isfinite(r["estimate"]) and np.isfinite(r["planted"]) and np.isfinite(t["tol"])
                                       and abs(r["estimate"] - r["planted"]) <= t["tol"])
        out.append(r)
    verdict = stage_verdict(out, tolerances)
    tol_ok = verdict["n_tol_misses"] <= verdict["tol_miss_bound"]
    interval_ok = verdict["n_interval_misses"] <= verdict["interval_miss_bound"]
    for r in out:
        if r["role"] == "asserted":
            r["passed"] = bool(lookup[_key(r)].get("bias_ok") is not False and (r["within_tol"] or tol_ok) and (r["covered"] or interval_ok))
            r["stage_passed"] = verdict["passes"]
    return out


def typed_frame(rows, columns, provisional=None):
    """DataFrame of the rows in the column order: integer columns as Int64, flag columns as objects (True, False or empty), text as text."""
    frame = pd.DataFrame([{c: r.get(c) for c in columns} for r in rows], columns=list(columns))
    if provisional is not None:
        frame["provisional"] = provisional
    for c in columns:
        if c in INT_COLUMNS:
            frame[c] = pd.to_numeric(frame[c]).astype("Int64")
        elif c in FLAG_COLUMNS:
            frame[c] = frame[c].astype(object).where(frame[c].notna(), None)
        elif c in TEXT_COLUMNS:
            frame[c] = frame[c].fillna("").astype(str)
        else:
            frame[c] = pd.to_numeric(frame[c]).astype(np.float64)
    return frame


# ---------------------------------------------------------------- the note
def half_step_rows(table, tolerances):
    """Per half-step setting and quantity group: mean |error| and mean error at the default and at half the step, seeds 1 to 3."""
    half = table[table["sim_step"] < load.SIM_STEP]
    out = []
    for setting in HALF_STEP_SETTINGS:
        for fit, quantity in (("param", "tau"), ("param", "nu"), ("beta1", "bin")):
            mine = half[(half["setting"] == setting) & (half["fit"] == fit) & (half["quantity"] == quantity)]
            if mine.empty:
                continue
            seeds = sorted(mine["seed"].astype(int).unique())
            default = table[(table["setting"] == setting) & (table["fit"] == fit) & (table["quantity"] == quantity)
                            & (table["role"] == "calibration") & (table["seed"].isin(seeds)) & (table["sim_step"] >= load.SIM_STEP)]
            if quantity == "bin":  # only the bins with hits enough to be read: those asserted or thin-free in the tolerance table
                ok = tolerances[(tolerances["setting"] == setting) & (tolerances["fit"] == fit) & (tolerances["quantity"] == "bin")
                                & (tolerances["min_hits"] >= MIN_BIN_HITS)]
                keep = set(ok["bin"].dropna().astype(int))
                mine, default = (f[f["bin"].isin(keep)] for f in (mine, default))
            err = lambda f: (f["estimate"] - f["planted"]).to_numpy(np.float64)
            if mine.empty or default.empty or not np.isfinite(err(mine)).any() or not np.isfinite(err(default)).any():
                continue
            out.append({"setting": setting, "quantity": quantity, "n_seeds": len(seeds), "n_rows": int(len(mine)),
                        "default_mean_error": float(np.nanmean(err(default))), "half_mean_error": float(np.nanmean(err(mine))),
                        "default_abs_error": float(np.nanmean(np.abs(err(default)))), "half_abs_error": float(np.nanmean(np.abs(err(mine))))})
    return out


def beyond_two_se(tolerances):
    """(asserted rows of the tolerance table with |mean_error| beyond two standard errors, expected number by chance, 2 / sqrt(n_calib))."""
    asserted = tolerances[tolerances["asserted"].eq(True)]
    se = asserted["se_error"].astype(float)
    beyond = asserted[(asserted["mean_error"].astype(float).abs() > 2 * se) & se.notna() & (se > 0)]
    n_calib = int(asserted["n_calib"].max()) if len(asserted) else N_CALIB
    p = 2 * stats.t.sf(2.0, max(n_calib - 1, 1))
    return beyond, float(p) * len(asserted), 2.0 / math.sqrt(max(n_calib, 1))


def qname(row):
    """A short name of a quantity row of the tolerance table: tau, nu, beta (joint) or bin 3 (beta1)."""
    return f"{row['setting']} {row['quantity']}" + ("" if pd.isna(row["bin"]) else f" {int(row['bin'])}") + ("" if row["fit"] == "param" else f" ({row['fit']})")


def seed_verdicts(asserted):
    """Series indexed (version, setting, seed): True when every asserted row of that setting on that seed has passed True."""
    return asserted.groupby(["version", "setting", "seed"], sort=False)["passed"].apply(lambda s: bool(s.eq(True).all()))


def render_note(table, tolerances, args):
    """The text of aging_recovery.md, built only from the two tables and the run's arguments (no time, no machine)."""
    asserted = table[table["role"] == "asserted"]
    groups = seed_verdicts(asserted)
    n_groups, n_passed = int(len(groups)), int(groups.eq(True).sum())
    versions = [v for v in load.VERSIONS if v in set(table["version"])]
    settings = [s for s in SETTING_NAMES if s in set(table["setting"])]
    seeds = ", ".join(str(s) for s in sorted(set(int(x) for x in asserted["seed"]))) or "none"
    lines = ["# Recovery of a known aging curve (DELIV-04, D-02)", ""]
    if n_groups > n_passed:
        failed = [f"{v} {s} seed {k}" for (v, s, k), ok in groups.items() if ok is not True]
        lines += [f"**Failed.** {n_groups - n_passed} of {n_groups} (version, setting, seed) checks on the asserted seeds contain a failed row: "
                  f"{'; '.join(failed)}. The rows are in aging_recovery.csv (passed False) and the failed rows are listed below the "
                  "table. No tolerance, planted value, bin edge or reference bin was changed after the failure; a failure is a result.", ""]
    if args.provisional:
        lines += ["Provisional run: a subset of versions or settings, another seed split or fewer than 200 replicates; the counts below "
                  "are not the committed result.", ""]
    lines += [
        f"Known-tau half of DELIV-04 (handed over by fitness_recovery.md): on networks that load.simulate grows on the observed arrival "
        f"schedule of each version with a planted aging curve, {n_passed} of {n_groups} setting checks on the asserted seeds pass.", "",
        f"What was planted. exp_tau120: an exponential aging with tau {PLANTED_TAU_DAYS:g} days, the version's primary kernel offset a and "
        f"beta 1. power_nu1: a power-law aging with nu {PLANTED_NU:g}, same a and beta. step_beta1 and step_joint: the 12-step tables of "
        "the committed aging parameter files (the beta1 row with its a and beta 1, the joint row with its a and beta), the interface "
        "Phase 8 reads; every row of these two settings carries the aging_point_id of the rows it planted, so the round trip can be checked "
        "against the final values. The planted tau and nu are test values, not read from the real curve.", "",
        "Which estimator gave what. Tau and nu come from rq2lib.ageparam.profile (ageparam-1): the kernel fitted on the (calendar month, k) "
        "table with the exposure of a piece replaced by the exact integral of the aging function over it, so the value does not depend on "
        "the bin edges. The step values and the joint beta come from rq2lib.agefit.fit (agefit-1), the step curve of the real data with "
        "the same edges, reference bin (30-60 days), dated-parent mask and truncation rule. A step value is compared with what the "
        "estimator returns on the planted model without noise (the expected hits of every age piece on the network's own arrivals, fitted by "
        "the same estimator), never with the curve at a bin midpoint; the weighted bin average of the planted curve stays in the column "
        "bin_average.", "",
        f"Seeds and tolerance. TOL = {TOL_SD_MULTIPLE} x the sample standard deviation (ddof 1) of the error over the calibration seeds 1 to "
        f"{args.n_calib} of the same version, setting and quantity, rounded up to two significant digits; it is in "
        f"aging_recovery_tolerances.csv. The asserted seeds are {seeds}, with a two-way Poisson(1) bootstrap of {args.reps} replicates; "
        "they are disjoint from the calibration seeds, so a seed that sets a tolerance never tests it. A parameter passes when the planted "
        "value lies inside its percentile interval and the estimate is within TOL; the stage passes on counts (see the pass rule below). "
        "A bin is asserted when every calibration seed has at least "
        f"{MIN_BIN_HITS} hits in it, otherwise it is reported (an exponential with tau {PLANTED_TAU_DAYS:g} days leaves almost no hits after "
        "two years). The bootstrap of a simulated network is conservative, as in Phase 5, so the tolerance carries the sharpness.", "",
        "| version | setting | seeds | seeds with every row passed | parameter | planted | max abs error | TOL | asserted bins | bins outside interval (max per seed) |",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for version in versions:
        for setting in settings:
            mine = asserted[(asserted["version"] == version) & (asserted["setting"] == setting)]
            if mine.empty:
                continue
            verdict = seed_verdicts(mine)
            parameter = mine[mine["quantity"] != "bin"]
            name = parameter["quantity"].iloc[0] if len(parameter) else "none"
            planted = f"{float(parameter['planted'].iloc[0]):g}" if len(parameter) else "n/a"
            error = f"{(parameter['estimate'] - parameter['planted']).abs().max():.3g}" if len(parameter) else "n/a"
            tol = f"{float(parameter['tol'].iloc[0]):.2g}" if len(parameter) else "n/a"
            bins_ = mine[mine["quantity"] == "bin"]
            misses = int(bins_.groupby("seed")["covered"].apply(lambda s: int((~s.astype(bool)).sum())).max()) if len(bins_) else 0
            n_bins = int(bins_.groupby("seed").size().max()) if len(bins_) else 0
            lines.append(f"| {version} | {setting} | {len(verdict)} | {int(verdict.eq(True).sum())} | {name} | {planted} | {error} | {tol} | "
                         f"{n_bins} | {misses} |")
    bad = asserted[asserted["passed"].eq(False)]
    if len(bad):
        lines += ["", "Failed rows (asserted quantity outside its tolerance or interval):", "",
                  "| version | setting | seed | quantity | fit | bin | planted | estimate | lower | upper | TOL |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in bad.iterrows():
            lines.append(f"| {r['version']} | {r['setting']} | {int(r['seed'])} | {r['quantity']} | {r['fit']} | "
                         f"{'' if pd.isna(r['bin']) else int(r['bin'])} | {r['planted']:.4g} | {r['estimate']:.4g} | {r['lo']:.4g} | {r['hi']:.4g} | "
                         f"{r['tol']:.2g} |")
    quantities = tolerances[tolerances["asserted"].eq(True)]
    flagged = quantities[quantities["bias_ok"].eq(False)]
    verdict = stage_verdict(table.to_dict("records"), quantities.to_dict("records"))
    lines += ["", f"Bias guard. For every asserted quantity the mean error over the {args.n_calib} calibration networks (estimate minus the planted "
              "value, for a bin minus the exact target of that network) and its standard error are in aging_recovery_tolerances.csv. A quantity "
              f"is flagged when its mean error is more than c standard errors from zero, c = t(n - 1).isf({BIAS_FAMILY_ALPHA:g} / (2 K)), "
              f"which is {quantities['bias_crit'].astype(float).max():.2f} for the K = {len(quantities)} asserted quantities of this run "
              f"(Bonferroni: if every target were unbiased, any flag would have probability at most {BIAS_FAMILY_ALPHA:g}). "
              f"{len(flagged)} of {len(quantities)} asserted quantities are flagged."]
    if len(flagged):
        lines += ["", "Flagged: " + "; ".join(
            f"{r['version']} {qname(r)} (mean error {r['mean_error']:.3g}, se {r['se_error']:.3g}, {r['bias_t']:.1f} standard errors)"
            for _, r in flagged.iterrows()) + "."]
    lines += ["", f"Counts. Of {verdict['n_tol_checks']} tolerance checks {verdict['n_tol_misses']} miss their tolerance (bound {verdict['tol_miss_bound']}); "
              f"of {verdict['n_interval_checks']} interval checks {verdict['n_interval_misses']} miss the planted or target value "
              f"(bound {verdict['interval_miss_bound']}); the stage {'passes' if verdict['passes'] else 'fails'}."]
    reported = tolerances[tolerances["asserted"].eq(False)]
    if len(reported):
        reasons = reported.groupby("reason", sort=True).size()
        lines += ["", "Reported and not asserted: " + "; ".join(f"{count} quantities ({reason.replace('reported: ', '')})" for reason, count in reasons.items()) + "."]
    half = half_step_rows(table, tolerances)
    if half:
        lines += ["", f"Half step. The planted power law and step table are also grown at half the simulator step (load.SIM_STEP / 2) on {HALF_STEP_VERSION}, "
                  "seeds 1 to 3, because the simulator reads the age of a power-law or step network at the first second of a batch; reported beside "
                  "the default step on the same seeds, not asserted.", "",
                  "| setting | quantity | seeds | mean error, default step | mean error, half step | mean abs error, default | mean abs error, half |",
                  "|---|---|---|---|---|---|---|"]
        for h in half:
            lines.append(f"| {h['setting']} | {h['quantity']} | {h['n_seeds']} | {h['default_mean_error']:.3g} | {h['half_mean_error']:.3g} | "
                         f"{h['default_abs_error']:.3g} | {h['half_abs_error']:.3g} |")
    lines += ["", f"Matched base models. This block reports no real-network quantity: every row is a simulated network, and a simulated network "
              f"carries no matched-base subtrees, so a row for {', '.join(BASES)} is undefined here; their real rows are in aging_groups.csv "
              "(plan 07-13).", "",
              "Scope. This is recovery under the observed arrivals, not under real dependence; no turnover, top share or young share is computed on "
              "these networks (they are grown with aging, D-15)."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--settings", nargs="+", choices=SETTING_NAMES, default=list(SETTING_NAMES), help="planted settings (default: all four)")
    ap.add_argument("--n-calib", type=int, default=N_CALIB, help=f"calibration seeds 1..N per setting (default {N_CALIB})")
    ap.add_argument("--assert-seeds", type=int, nargs="+", default=list(ASSERT_SEEDS),
                    help=f"asserted seeds, disjoint from the calibration seeds (default {' '.join(map(str, ASSERT_SEEDS))})")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"bootstrap replicates per asserted network (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="networks run at a time, each worker in its own process")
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
    settings = [s for s in SETTING_NAMES if s in args.settings]

    # (a) one task per (version, setting, seed): calibration seeds, asserted seeds, then the half-step networks; results collected by key
    specs = [{"version": version, "setting": setting, "seed": seed, "role": role, "reps": args.reps, "step": load.SIM_STEP}
             for version in versions for setting in settings
             for role, seeds in (("calibration", range(1, args.n_calib + 1)), ("assert", args.assert_seeds)) for seed in seeds]
    if HALF_STEP_VERSION in versions:
        specs += [{"version": HALF_STEP_VERSION, "setting": setting, "seed": seed, "role": "half", "reps": 0, "step": load.SIM_STEP / 2}
                  for setting in settings if setting in HALF_STEP_SETTINGS for seed in HALF_STEP_SEEDS]
    print(f"note: {len(specs)} networks ({len(versions)} versions x {len(settings)} settings x {args.n_calib} calibration and "
          f"{len(args.assert_seeds)} asserted seeds, and the half-step rows), {args.reps} replicates per asserted network"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    rows, spec = [], specs[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers)
    try:
        futures = [pool.submit(run_task, s) for s in specs]
        for spec, future in zip(specs, futures):
            got, seconds = future.result()
            rows += got
            print(f"note: {spec['version']} {spec['setting']} seed {spec['seed']} ({spec['role']}): {len(got)} rows, {seconds:.0f}s", flush=True)
    except Exception as e:  # a failed network stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: network {spec['version']} {spec['setting']} seed {spec['seed']} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (b) tolerances from the calibration seeds, then the verdict of every asserted row
    tolerances = tolerance_rows(rows)
    judged = judge(rows, tolerances)
    verdict = stage_verdict(judged, tolerances)
    table = typed_frame(judged, RECOVERY_COLUMNS, provisional=bool(args.provisional))
    tolerance_frame = typed_frame(tolerances, TOLERANCE_COLUMNS)
    asserted = table[table["role"] == "asserted"]
    groups = seed_verdicts(asserted)
    n_groups, n_passed = int(len(groups)), int(groups.eq(True).sum())
    beyond, expected, blind = beyond_two_se(tolerance_frame)

    # (c) numbers: counts and the run's settings
    numbers = [("", "", "", name, value) for name, value in (
        ("n_calib", args.n_calib), ("assert_seeds", ";".join(map(str, args.assert_seeds))), ("n_boot", args.reps),
        ("tol_sd_multiple", TOL_SD_MULTIPLE), ("min_bin_hits", MIN_BIN_HITS), ("bias_family_alpha", BIAS_FAMILY_ALPHA),
        ("n_bias_flags", verdict["n_bias_flags"]), ("n_tol_checks", verdict["n_tol_checks"]), ("n_tol_misses", verdict["n_tol_misses"]),
        ("tol_miss_bound", verdict["tol_miss_bound"]), ("n_interval_checks", verdict["n_interval_checks"]),
        ("n_interval_misses", verdict["n_interval_misses"]), ("interval_miss_bound", verdict["interval_miss_bound"]),
        ("stage_passes", int(verdict["passes"])),
        ("planted_tau_days", PLANTED_TAU_DAYS), ("planted_nu", PLANTED_NU), ("n_checks", n_groups), ("n_checks_passed", n_passed),
        ("n_asserted_quantities", int(tolerance_frame["asserted"].eq(True).sum())), ("n_beyond_two_se", int(len(beyond))),
        ("expected_beyond_two_se", expected), ("blind_bias_in_sd", blind), ("provisional", bool(args.provisional)))]
    for version in versions:
        for setting in settings:
            mine = asserted[(asserted["version"] == version) & (asserted["setting"] == setting)]
            by_seed = seed_verdicts(mine)
            numbers += [(version, "pooled", setting, "n_assert_seeds", int(len(by_seed))), (version, "pooled", setting, "n_passed", int(by_seed.eq(True).sum()))]
            for name in ("tau", "nu", "beta"):
                sub = mine[mine["quantity"] == name]
                if len(sub):
                    numbers += [(version, "pooled", setting, f"max_abs_error_{name}", float((sub["estimate"] - sub["planted"]).abs().max())),
                                (version, "pooled", setting, f"tol_{name}", float(sub["tol"].iloc[0]))]
    for h in half_step_rows(table, tolerance_frame):
        for name in ("default_mean_error", "half_mean_error", "default_abs_error", "half_abs_error"):
            numbers.append((HALF_STEP_VERSION, "pooled", h["setting"], f"{h['quantity']}_{name}", h[name]))
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])

    # (d) write: tables through load.save_table, the note from the tables
    print(f"wrote {load.save_table(table, 'aging_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(tolerance_frame, 'aging_recovery_tolerances', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_aging_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(table, tolerance_frame, args), load.results_dir(RQ) / 'aging_recovery.md')}")
    print(f"result: {n_passed} of {n_groups} setting checks on the asserted seeds have every row passed; {verdict['n_bias_flags']} of "
          f"{verdict['n_asserted']} quantities flagged by the guard, {verdict['n_tol_misses']} of {verdict['n_tol_checks']} tolerance misses "
          f"(bound {verdict['tol_miss_bound']}), {verdict['n_interval_misses']} of {verdict['n_interval_checks']} interval misses "
          f"(bound {verdict['interval_miss_bound']})")
    if not verdict["passes"]:
        failed = asserted[asserted["within_tol"].eq(False) | asserted["covered"].eq(False) | asserted["passed"].eq(False)]
        shown = failed[["version", "setting", "seed", "quantity", "fit", "bin", "planted", "estimate", "lo", "hi", "tol", "within_tol", "covered", "passed"]]
        print(f"FAIL: the count rule fails; rows outside tolerance or interval:\n{shown.to_string(index=False)}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
