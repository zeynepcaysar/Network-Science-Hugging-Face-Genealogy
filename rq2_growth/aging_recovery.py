"""RQ2 aging recovery stage: do the two aging estimators find a planted aging curve on networks grown under the observed arrivals?
(DELIV-04 second half, AGE-01; D-02)

Run:   python rq2_growth/aging_recovery.py [--versions full no_swarm quant_collapsed] [--settings exp_tau120 power_nu1 step_beta1 step_joint]
                                           [--n-calib 10] [--assert-seeds 101 102 103] [--reps 200] [--step-divisor 32] [--max-workers 1]
                                           [--provisional]
       python rq2_growth/aging_recovery.py --note
       --note renders results/rq2/aging_recovery.md again from aging_recovery.csv, aging_recovery_tolerances.csv, numbers_aging_recovery.csv
       and numbers_aging_month_bias.csv: it grows no network (no data folder is read), takes no other argument and writes only the note.
       The run's settings (replicates, calibration seeds, asserted seeds, step divisor) are read from the numbers file, not from constants of
       the stage. It exits 1 naming the file when a table is missing or provisional, or when stage_passes of the numbers file is not the
       verdict the tables give, and 2 with another argument.
       A subset of versions or settings, another number of calibration seeds, other asserted seeds, fewer than 200 replicates or another
       step divisor need --provisional: the run then marks every row provisional and exits 2 without it, writing nothing. The asserted
       seeds may not be calibration seeds (exit 1).
Input: the frozen network through load.py (HFG_DATA replaces data/): only its arrival schedule (load.arrivals_like of the pooled
       four-family net of each version); the primary kernel offset a of results/rq2/params_{version}.csv (settings 1 and 2); and the
       committed step tables results/rq2/aging_params_{version}.csv of plan 07-01 through rq2lib.aging_params (settings 3 and 4); and
       results/rq2/numbers_aging_month_bias.csv (aging_month_bias.py), read through the results helper before any network is grown, for
       the month-factor bias on the real data that the note states (exit 1 when it is missing or provisional).
Steps: per (version, setting, seed) load.simulate grows a network on the observed schedule of the version with a planted aging
       curve, at RECOVERY_STEP = load.SIM_STEP / RECOVERY_STEP_DIVISOR (32) through its own step argument (load.py and its default step
       are unchanged). The simulator's in-batch lag is the reason: load.simulate reads a parent's age at the first second of a batch,
       keeps the nodes that enter during a batch out of its pool and raises degrees only after the batch, so at the default step a network
       grown from a step curve attaches less in the youngest bin and more in the next; the lag shrinks with the step and is measured here by
       regrowing step_beta1, step_joint and power_nu1 at the default step on seeds 1 to 3 (role default_step, no bootstrap, no verdict).
       The window runs from the first simulated event to events.WINDOW_END; the same chain as the real aging stage reads it:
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
       MIN_BIN_HITS hits on every calibration seed that has an estimate (else it is reported); a network without an estimate has no hits to
       count and never demotes a quantity. TOL = TOL_SD_MULTIPLE (4) x the sample standard deviation (ddof 1) of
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
       (FIRST_RUN_COMMIT) failed it: that rule asked every tau, nu and beta to lie inside its interval and its tolerance, every bin inside its
       tolerance, and at most one bin per setting and seed outside its interval. An unbiased estimate passes the tolerance part of it alone
       with probability (1 - p)^n: about 36% over the first run's 324 tolerance checks (FIRST_RUN_TOL_CHECKS) and about 27% over the 423 of
       this run; the note states each figure for its own count. The bounds and levels are fixed in code before any run and are not changed
       after one. Every
       asserted row keeps within_tol, covered and the quantity's bias_ok, so each single miss stays visible; its passed is False only for
       a reason the stage fails on (its quantity is flagged, a miss when that count is over its bound, or its own network gave no usable
       estimate), and stage_passed is the stage's verdict on every asserted row. A failed stage is written and reported (exit 3).
       Failed networks: a calibration or asserted-seed network of an asserted kind that gave no usable estimate (a fit_note, a NaN
       estimate or planted value, a fit that did not converge, or a no-noise target that could not be fitted or did not converge) is not
       a miss that the counts may absorb: it fails the stage whatever the counts are, and it neither shrinks the asserted set nor lowers
       n_calib unseen. The tables and the note are still written (a long run keeps its evidence), stderr names the number of rows without
       a usable estimate and the first of them, the note's Failed paragraph states how many there were, and the exit code is 3. A target
       that did not converge is written in the fit_note of its bin rows ("target: not converged") with a NaN planted value. The
       asserted set of the run is also compared with the design (design_keys: 47 quantities per version, 141 for a full run): a quantity
       with no row in the tolerance table fails the stage the same way. No column of the tables and no row of the numbers file records
       these counts: a stage that failed on them says stage_passes 0 there and gives the counts in the note and on stderr.
       Reported, not asserted: the joint fits of the smooth curves (a wide bin shifts a free beta a little), the bins of a fit that is not the
       planted kernel, and thin bins. The chance figures of the rule (per-check miss chances, check counts, bounds, the chance of staying
       within each, the guard's false-flag chance, the pass probability of an unbiased estimate, the first rule's tolerance part) and the
       measured sharing between checks (mean_error_corr) are in numbers_aging_recovery.csv and the note, together with the same rule
       applied to the weighted bin average as the target (n_bias_flags_bin_average, old_target_passes).
Output (results/rq2/, HFG_RESULTS replaces results/): aging_recovery.csv (one row per version, setting, seed and checked quantity),
       aging_recovery_tolerances.csv (per quantity: asserted or reported with the reason, n_calib, mean_error, se_error, sd_error, TOL,
       and the guard's bias_t, bias_crit and bias_ok),
       numbers_aging_recovery.csv and aging_recovery.md (the note). Tables only through load.save_table, floats with 8 significant
       digits, no date or time of the run, so a rerun gives the same bytes. Matched base models: no row, a simulated network carries no
       matched-base subtrees (the real base rows are in aging_groups.csv).
Coverage: three versions x four settings x (10 calibration + 3 asserted seeds) + 27 default-step networks (three settings, seeds 1 to 3).
Time:  a simulation costs 5 to 10 s at the default step and about 25 to 35 times that at the recovery step (the batches grow with the divisor), a fit about 1 s; a bootstrap of
       the step fits about 1 minute and of tau or nu a few minutes per asserted network, about 1.5 to 3 GB per worker; the exact target of
       a power-law network costs about as much as a simulation. The whole stage takes several hours at --max-workers 10 (about 4 to 7 hours).
Exit codes: 0 done; 1 an error (missing data, failed task, overlapping seeds); 2 a partial run without --provisional; 3 a run that wrote
       its tables and failed: the count rule, a network without a usable estimate, or a quantity of the design without a row.
"""
import argparse
import gc
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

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
from rq2lib.numbers import as_bool, numbers_frame  # noqa: E402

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
RECOVERY_STEP_DIVISOR = 32  # the networks are grown at load.SIM_STEP / this: the simulator's in-batch lag shrinks with the step (load.py unchanged)
RECOVERY_STEP = load.SIM_STEP / RECOVERY_STEP_DIVISOR  # passed to load.simulate's own step argument
DEFAULT_STEP_SETTINGS = ("step_beta1", "step_joint", "power_nu1")  # settings regrown at load.SIM_STEP, to measure the in-batch lag beside the recovery step
DEFAULT_STEP_SEEDS = (1, 2, 3)  # their seeds; the comparison is against the calibration networks of the same seeds at the recovery step
FIRST_RUN_COMMIT = "46dacde"    # the first full run of this check: its rule failed it and the count rule replaced the rule
FIRST_RUN_DATE = "10 Dec 2026"  # the day that run was committed
FIRST_RUN_TOL_CHECKS = 324     # its tolerance checks: 108 asserted quantities on 3 asserted seeds; tests/fixtures/first_recovery_asserted.csv holds its rows
PASS_RULE_DATE = "13 Dec 2026"   # the day the owner fixed the count rule, before the probe of coarser steps
STEP_CHOICE_DATE = "19 Dec 2026"  # the day the owner chose RECOVERY_STEP_DIVISOR, after a probe of coarser steps
EARLIER_RUNS = ()         # full runs of this check committed before the current one and replaced after they failed, as dicts of divisor, commit,
#                           n_bias_flags, n_tol_misses, n_interval_misses; filled only when a failed full run is followed by another, never to hide one
MONTH_BIAS_FILE = "numbers_aging_month_bias.csv"  # the month-factor bias on the real data (aging_month_bias.py), quoted in the note
MONTH_BIAS_FITS = ("joint", "beta1")
FIT_OF = {"exp_tau120": "beta1", "power_nu1": "beta1", "step_beta1": "beta1", "step_joint": "joint"}  # the fit of the planted kernel of a setting
SIM_LABEL = "aging_recovery"
OUTPUTS = ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", "aging_recovery.md")
FITS = ("beta1", "joint")  # the two step fits of agefit; "param" is the ageparam profile of a parametric setting
FIT_BETA = {"beta1": 1.0, "joint": None}
N_AGE_BINS = len(agefit.AGE_EDGES_DAYS_FINE) + 1  # the 12 age bins of the fine edges; the reference bin is fixed at 1 and is no quantity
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

    spec: version, setting, seed, role ("calibration", "assert" or "default_step"), reps (bootstrap replicates, asserted seeds only), step (the
    simulator step), end_sec (optional window end). planted: plant()'s dict. The network is grown with the planted aging on the
    schedule, read by the chain of the real aging stage, and every quantity of the setting is one row (NaN with a fit_note when the
    network gives no estimate). The planted value of tau, nu and the joint beta is the planted parameter. The planted value of a step
    bin, of every setting and both fits, is the exact no-noise target: what agefit.fit returns on the expected hits of the planted model
    on this network (agebias.no_noise_fit, with the fit's beta and the window start), which carries the month-factor bias and the wide-bin
    shape of the curve; the weighted bin average of the planted curve that the first version of this check used is kept in bin_average
    (NaN on a row that is not a bin). A target that cannot be fitted, or did not converge, leaves the planted value of the bins NaN and puts
    its note ("target: ...", "target: not converged") in fit_note.
    """
    version, setting, seed, role = spec["version"], spec["setting"], spec["seed"], spec["role"]
    step = spec.get("step", load.SIM_STEP)
    suffix = ("default_step",) if role == "default_step" else ()
    sim = load.simulate(schedule, None, a=planted["a"], beta=planted["beta"], aging=planted["aging"], step=step,
                        seed=(SIM_LABEL, version, setting, seed) + suffix)
    start, end = events.family_window(sim)
    if spec.get("end_sec") is not None:
        end = int(spec["end_sec"])
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(sim, start, end)
    net_key = f"{STAGE}:{setting}:{seed}" + (":default_step" if role == "default_step" else "")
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
        target_note = f"target: {target['fit_note']}" if target["fit_note"] else ("" if target["converged"] else "target: not converged")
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


def _finite(value):
    """True for a finite number (None, NaN and text give False)."""
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def has_estimate(row):
    """True when a row of a network carries an estimate to compare: no fit_note, and a finite estimate and planted value.

    A network that could not be fitted writes its rows with NaN estimate and planted value, no hits and a fit_note; a target that could not
    be fitted, or did not converge, leaves the planted value of its bins NaN with a fit_note that starts with "target:".
    """
    note = row.get("fit_note")
    return not (isinstance(note, str) and note) and _finite(row.get("estimate")) and _finite(row.get("planted"))


def is_usable(row):
    """True when a row can be judged: it has_estimate and its fit converged (converged False, which agefit.fit and ageparam.profile set with
    an empty fit_note, is not a usable row; a row that does not record convergence is not held to it)."""
    converged = row.get("converged")
    if converged is not None and not pd.isna(converged) and not bool(converged):
        return False
    return has_estimate(row)


def unusable_rows(rows):
    """The calibration and asserted-seed rows of an asserted kind that cannot be judged (is_usable False), in order.

    rows are raw rows (role calibration or assert) or judged rows (asserted or reported): every role but default_step, the comparison
    networks that carry no verdict. A kind that is only reported (the joint fit of a network planted with beta 1) does not count; a thin bin
    of an asserted kind does, because its network failed, not its quantity.
    """
    return [r for r in rows if r.get("role") != "default_step" and is_asserted_kind(r.get("setting"), r.get("fit"), r.get("quantity"))
            and not is_usable(r)]


def design_keys(versions, settings):
    """The quantities a run must have, as the keys of the tolerance table (version, setting, fit, quantity, bin or -1) in tolerance order:
    every asserted kind of each setting, and every free bin (not the reference bin) of the kinds that are bins.

    A full run has 47 per version: tau and 11 bins, nu and 11 bins, 11 bins, the joint beta and 11 bins; 141 for three versions.
    """
    free = [b for b in range(N_AGE_BINS) if b != agefit.REF_BIN]
    out = []
    for version in versions:
        for setting in settings:
            for fit, quantity in (("param", "tau"), ("param", "nu"), ("beta1", "bin"), ("joint", "beta"), ("joint", "bin")):
                if is_asserted_kind(setting, fit, quantity):
                    out += [(version, setting, fit, quantity, b) for b in (free if quantity == "bin" else [-1])]
    return out


def missing_quantities(tolerances, design):
    """The keys of design (design_keys) that have no row in the tolerance table, whether asserted or reported."""
    have = {_key(t) for t in tolerances}
    return [k for k in design if k not in have]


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
    every calibration seed that has an estimate has at least MIN_BIN_HITS hits in it (min_hits is over those seeds); a network without an
    estimate never demotes a quantity, and a bin whose every calibration network failed stays asserted by its kind (its n_calib is then 0
    and the guard flags it). The list ends with bias_guard over the asserted quantities, which adds bias_t, bias_crit and bias_ok.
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
        hits = [int(r["hits"] or 0) for r in group if has_estimate(r)]  # a network without an estimate has no hits to count, and says nothing of the bin
        min_hits = int(min(hits)) if hits else 0
        asserted = is_asserted_kind(setting, fit, quantity) and (quantity != "bin" or not hits or min_hits >= MIN_BIN_HITS)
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


def stage_verdict(rows, tolerances, design=None):
    """The verdict of the stage on the judged rows (role, within_tol, covered) and the tolerance rows (asserted, bias_ok, n_calib).

    Over the asserted rows (the asserted quantities on the asserted seeds, one tolerance check and one interval check each): the
    tolerance misses (within_tol not True) and the interval misses (covered not True), each against count_bound of its number of checks
    (tol_miss_bound with tol_miss_chance and TOL_MISS_LEVEL, interval_miss_bound with INTERVAL_MISS_CHANCE and INTERVAL_MISS_LEVEL), and
    n_bias_flags, the asserted quantities that the guard flagged (bias_ok False). The count rule holds (count_rule_holds) when nothing is
    flagged and both counts are within their bounds. The stage passes only when, besides, no network failed: n_unusable, the calibration
    and asserted-seed rows of an asserted kind without a usable estimate (unusable_rows: no estimate, a fit or target that did not
    converge), is 0, and n_missing, the quantities of design (design_keys, None: not checked) that have no row in the tolerance table, is
    0. A failed network is not a miss to be counted away: it shrinks nothing and passes nothing. Returns n_tol_checks, n_tol_misses,
    tol_miss_bound, n_interval_checks, n_interval_misses, interval_miss_bound, n_asserted, n_bias_flags, count_rule_holds, n_unusable,
    n_missing and passes. A reported row counts in no count.
    """
    asserted = [r for r in rows if r["role"] == "asserted"]
    n_checks = len(asserted)
    n_tol_misses = sum(r["within_tol"] is not True for r in asserted)
    n_interval_misses = sum(r["covered"] is not True for r in asserted)
    tol_bound = count_bound(n_checks, tol_miss_chance(_calibration_size(tolerances)), TOL_MISS_LEVEL)
    interval_bound = count_bound(n_checks, INTERVAL_MISS_CHANCE, INTERVAL_MISS_LEVEL)
    n_flags = sum(1 for t in tolerances if t["asserted"] and t.get("bias_ok") is False)
    count_rule_holds = bool(n_flags == 0 and n_tol_misses <= tol_bound and n_interval_misses <= interval_bound)
    n_unusable = len(unusable_rows(rows))
    n_missing = 0 if design is None else len(missing_quantities(tolerances, design))
    return {"n_tol_checks": n_checks, "n_tol_misses": int(n_tol_misses), "tol_miss_bound": tol_bound, "n_interval_checks": n_checks,
            "n_interval_misses": int(n_interval_misses), "interval_miss_bound": interval_bound,
            "n_asserted": sum(1 for t in tolerances if t["asserted"]), "n_bias_flags": int(n_flags), "count_rule_holds": count_rule_holds,
            "n_unusable": int(n_unusable), "n_missing": int(n_missing), "passes": bool(count_rule_holds and n_unusable == 0 and n_missing == 0)}


def judge(rows, tolerances, design=None):
    """The rows with TOL, the interval and tolerance checks and the verdict of the stage on every asserted row (new dicts).

    Calibration and default_step rows keep their role (the default-step rows carry no verdict); an asserted-seed row becomes asserted when its quantity is
    asserted (tolerance table) and reported otherwise. An asserted row gets tol, covered (the planted or target value in [lo, hi]) and
    within_tol (the estimate within tol; NaN anywhere is False): every single miss stays visible. Its passed is False only for a reason
    the stage fails on: its quantity is flagged by the guard (bias_ok False), or it is a tolerance miss while the tolerance misses of the
    stage are over their bound, or an interval miss while the interval misses are over theirs, or its own network gave no usable estimate
    (is_usable False) (stage_verdict). stage_passed is the verdict of the stage on every asserted row; a network without a usable
    estimate anywhere, calibration or asserted seed, or a quantity of design (design_keys, None: not checked) without a row in the
    tolerance table makes it False. A reported asserted-seed row gets covered only.
    """
    lookup = {_key(t): t for t in ({**t, "bin": -1 if t["bin"] is None else t["bin"]} for t in tolerances)}
    out = []
    for r in rows:
        r = dict(r)
        r.update({"tol": NAN, "covered": None, "within_tol": None, "passed": None, "stage_passed": None})
        if r["role"] == "assert":
            t = lookup.get(_key(r))
            asserted = bool(t and t["asserted"])
            r["role"] = "asserted" if asserted else "reported"
            r["covered"] = bool(np.isfinite(r["lo"]) and np.isfinite(r["hi"]) and np.isfinite(r["planted"]) and r["lo"] <= r["planted"] <= r["hi"])
            if asserted:
                r["tol"] = t["tol"]
                r["within_tol"] = bool(np.isfinite(r["estimate"]) and np.isfinite(r["planted"]) and np.isfinite(t["tol"])
                                       and abs(r["estimate"] - r["planted"]) <= t["tol"])
        out.append(r)
    verdict = stage_verdict(out, tolerances, design)
    tol_ok = verdict["n_tol_misses"] <= verdict["tol_miss_bound"]
    interval_ok = verdict["n_interval_misses"] <= verdict["interval_miss_bound"]
    for r in out:
        if r["role"] == "asserted":
            r["passed"] = bool(lookup[_key(r)].get("bias_ok") is not False and is_usable(r) and (r["within_tol"] or tol_ok)
                               and (r["covered"] or interval_ok))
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


# ---------------------------------------------------------------- numbers: the step comparison and the rule and chance figures
def _records(frame):
    """The rows of a typed frame as dicts, a missing integer (pd.NA) as None."""
    return [{k: (None if v is pd.NA else v) for k, v in r.items()} for r in frame.to_dict("records")]


def _bins_with_hits(tolerances, version, setting, fit):
    """The bins (sorted) of a (version, setting, fit) with at least MIN_BIN_HITS hits on every calibration seed."""
    mine = tolerances[(tolerances["version"] == version) & (tolerances["setting"] == setting) & (tolerances["fit"] == fit)
                      & (tolerances["quantity"] == "bin") & (tolerances["min_hits"].astype(float) >= MIN_BIN_HITS)]
    return sorted(int(b) for b in mine["bin"].dropna())


def step_rows(table, tolerances):
    """(version, "pooled", setting, name, value) tuples of the step comparison and of the target against the weighted bin average.

    Per version and setting, over the bins with at least MIN_BIN_HITS hits of the setting's fit (the joint fit for step_joint, the
    beta = 1 fit for the others): bin{b}_target_vs_average, the mean over the asserted seeds of target / bin_average - 1 (the month-factor
    bias and the wide-bin shape of the curve in the exact target); for the settings of DEFAULT_STEP_SETTINGS, bin{b}_default_rel_error and
    bin{b}_recovery_rel_error, the mean of (estimate - target) / target over the seeds DEFAULT_STEP_SEEDS of the networks grown at the
    default step (role default_step) and at the recovery step (calibration rows of the same seeds), and bin_default_abs_error and
    bin_recovery_abs_error, the mean absolute error over those bins and seeds; for power_nu1 also nu_default_error and nu_recovery_error,
    the mean error of nu at the two steps. A value that cannot be formed (no rows, NaN) is left out.
    """
    out = []
    versions = [v for v in load.VERSIONS if v in set(table["version"])]

    def mean(x):
        x = np.asarray(x, np.float64)
        return float(np.nanmean(x)) if len(x) and np.isfinite(x).any() else NAN

    def add(version, setting, name, value):
        if np.isfinite(value):
            out.append((version, "pooled", setting, name, value))

    for version in versions:
        for setting in SETTING_NAMES:
            fit = FIT_OF[setting]
            mine = table[(table["version"] == version) & (table["setting"] == setting)]
            if mine.empty:
                continue
            bins = _bins_with_hits(tolerances, version, setting, fit)
            of_fit = mine[(mine["fit"] == fit) & (mine["quantity"] == "bin") & mine["bin"].isin(bins)]
            asserted = of_fit[of_fit["role"] == "asserted"]
            for b in bins:
                a = asserted[asserted["bin"] == b]
                add(version, setting, f"bin{b}_target_vs_average", mean((a["planted"] / a["bin_average"] - 1).to_numpy(np.float64)))
            if setting not in DEFAULT_STEP_SETTINGS:
                continue
            default = of_fit[of_fit["role"] == "default_step"]
            recovery = of_fit[(of_fit["role"] == "calibration") & of_fit["seed"].isin(DEFAULT_STEP_SEEDS)]
            if default.empty or recovery.empty:
                continue
            for name, frame in (("default", default), ("recovery", recovery)):
                for b in bins:
                    f = frame[frame["bin"] == b]
                    add(version, setting, f"bin{b}_{name}_rel_error", mean(((f["estimate"] - f["planted"]) / f["planted"]).to_numpy(np.float64)))
                add(version, setting, f"bin_{name}_abs_error", mean((frame["estimate"] - frame["planted"]).abs().to_numpy(np.float64)))
            if setting == "power_nu1":
                nu = mine[(mine["quantity"] == "nu") & mine["seed"].isin(DEFAULT_STEP_SEEDS)]
                for name, role in (("default", "default_step"), ("recovery", "calibration")):
                    f = nu[nu["role"] == role]
                    add(version, setting, f"nu_{name}_error", mean((f["estimate"] - f["planted"]).to_numpy(np.float64)))
    return out


def mean_error_correlation(rows, quantities):
    """The mean pairwise correlation of the standardized calibration errors of the asserted quantities of one version and setting.

    rows are the raw or judged rows, quantities the asserted rows of the tolerance table. For every (version, setting) with at least two
    quantities, the errors of each quantity over the calibration seeds (estimate minus planted value, divided by the quantity's sd) are
    correlated pairwise over the seeds where every quantity has a finite error (at least three); the mean of the off-diagonal
    correlations is taken per group, then the mean over the groups. NaN when no group qualifies. It measures how far the checks of one
    network are from independent (the binomial figures of the rule assume they are).
    """
    errors = {}
    for r in rows:
        if r["role"] == "calibration":
            errors.setdefault(_key(r), {})[int(r["seed"])] = r["estimate"] - r["planted"]
    groups = {}
    for t in quantities:
        groups.setdefault((t["version"], t["setting"]), []).append(t)
    means = []
    for members in groups.values():
        if len(members) < 2:
            continue
        keys = [(t["version"], t["setting"], t["fit"], t["quantity"], -1 if t["bin"] is None or pd.isna(t["bin"]) else int(t["bin"])) for t in members]
        seeds = sorted(set.intersection(*(set(errors.get(k, {})) for k in keys)))
        matrix = np.array([[errors[k][s] for s in seeds] for k in keys], np.float64)
        matrix = matrix[:, np.isfinite(matrix).all(axis=0)] if matrix.size else matrix
        if matrix.shape[1] < 3:
            continue
        sd = np.array([float(t["sd_error"]) for t in members], np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(matrix / sd[:, None])
        off = corr[~np.eye(len(corr), dtype=bool)]
        if np.isfinite(off).any():
            means.append(float(np.nanmean(off)))
    return float(np.mean(means)) if means else NAN


def old_target_verdict(rows):
    """stage_verdict of the same rows judged against the weighted bin average (bin_average) instead of the exact target.

    The calibration errors, the tolerances, the guard, the intervals and the counts are all recomputed with the average as the planted value
    of every bin; the asserted quantities are those of the exact-target run (same hits). This is the negative control: the target the first
    recovery run used.
    """
    raw = []
    for r in rows:
        if r["role"] == "default_step":
            continue
        r = dict(r)
        if r["role"] in ("asserted", "reported"):
            r["role"] = "assert"
        if r["quantity"] == "bin" and r.get("bin_average") is not None and np.isfinite(r["bin_average"]):
            r["planted"] = r["bin_average"]
        raw.append(r)
    tolerances = tolerance_rows(raw)
    return stage_verdict(judge(raw, tolerances), tolerances)


def chance_rows(table, tolerances, design=None):
    """(name, value) pairs of the rule and the chance figures of a run, recomputed from the two tables.

    recovery_step and default_step (the simulator steps of the calibration and of the comparison networks); the guard (bias_family_alpha,
    n_asserted, bias_crit at the calibration size of the run, n_bias_flags, p_guard_false_flag = 1 - (1 - alpha / K)^K, the independence
    figure of a false flag, of which the family level is the bound); the tolerance count (n_tol_checks, tol_chance_per_check,
    tol_miss_level, tol_miss_bound, p_tol_within_bound = P(Binomial(n, p) <= bound), n_tol_misses); the interval count (the same five
    names with interval); p_pass_unbiased = (1 - p_guard_false_flag) x p_tol_within_bound x p_interval_within_bound, the chance that an
    unbiased estimate passes (an independence approximation); p_old_rule_tol_part = (1 - tol_chance_per_check)^n_tol_checks, the chance
    that an unbiased estimate passes the first rule's tolerance part alone; mean_error_corr, the measured sharing between checks;
    stage_passes (the stage's verdict: the count rule, no network without a usable estimate, no quantity of design missing); and, for the
    weighted bin average as the target, n_bias_flags_bin_average and old_target_passes (the count rule alone). design: design_keys of the run,
    or None.
    """
    rows, records = _records(table), _records(tolerances)
    quantities = [t for t in records if t["asserted"] is True]
    verdict = stage_verdict(rows, records, design)
    k, n_calib = verdict["n_asserted"], _calibration_size(quantities)
    p_tol, n_checks = tol_miss_chance(n_calib), verdict["n_tol_checks"]
    p_guard = 1 - (1 - BIAS_FAMILY_ALPHA / k) ** k if k else 0.0
    p_in_tol = float(stats.binom.cdf(verdict["tol_miss_bound"], n_checks, p_tol))
    p_in_interval = float(stats.binom.cdf(verdict["interval_miss_bound"], verdict["n_interval_checks"], INTERVAL_MISS_CHANCE))
    crit = [t["bias_crit"] for t in quantities if t["bias_crit"] is not None and np.isfinite(t["bias_crit"])]
    calibration = table[table["role"] == "calibration"]["sim_step"]
    old = old_target_verdict(rows)
    return [("recovery_step", float(calibration.iloc[0]) if len(calibration) else NAN), ("default_step", load.SIM_STEP),
            ("bias_family_alpha", BIAS_FAMILY_ALPHA), ("n_asserted", k), ("bias_crit", max(crit) if crit else NAN),
            ("n_bias_flags", verdict["n_bias_flags"]), ("p_guard_false_flag", p_guard),
            ("n_tol_checks", n_checks), ("tol_chance_per_check", p_tol), ("tol_miss_level", TOL_MISS_LEVEL),
            ("tol_miss_bound", verdict["tol_miss_bound"]), ("p_tol_within_bound", p_in_tol), ("n_tol_misses", verdict["n_tol_misses"]),
            ("n_interval_checks", verdict["n_interval_checks"]), ("interval_chance_per_check", INTERVAL_MISS_CHANCE),
            ("interval_miss_level", INTERVAL_MISS_LEVEL), ("interval_miss_bound", verdict["interval_miss_bound"]),
            ("p_interval_within_bound", p_in_interval), ("n_interval_misses", verdict["n_interval_misses"]),
            ("p_pass_unbiased", (1 - p_guard) * p_in_tol * p_in_interval), ("p_old_rule_tol_part", (1 - p_tol) ** n_checks),
            ("mean_error_corr", mean_error_correlation(rows, quantities)), ("stage_passes", int(verdict["passes"])),
            ("n_bias_flags_bin_average", old["n_bias_flags"]), ("old_target_passes", int(old["count_rule_holds"]))]


# ---------------------------------------------------------------- the note
def qname(row):
    """A short name of a quantity row of the tolerance table: tau, nu, beta (joint) or bin 3 (beta1)."""
    return f"{row['setting']} {row['quantity']}" + ("" if pd.isna(row["bin"]) else f" {int(row['bin'])}") + ("" if row["fit"] == "param" else f" ({row['fit']})")


def seed_verdicts(asserted):
    """Series indexed (version, setting, seed): True when every asserted row of that setting on that seed has passed True."""
    return asserted.groupby(["version", "setting", "seed"], sort=False)["passed"].apply(lambda s: bool(s.eq(True).all()))


def read_month_bias(versions):
    """The numbers of results/rq2/numbers_aging_month_bias.csv (the month-factor bias on the real data) as a text frame.

    Read from the results root of this run (load.results_dir: HFG_RESULTS at call time, else the repo's results/), never from a path built
    here. ValueError naming the file and the stage that writes it (aging_month_bias.py) when it is missing, provisional, or has no
    max_abs_shift_young or max_shift_over_half_width for a version and fit of this run.
    """
    path = load.results_dir(RQ) / MONTH_BIAS_FILE
    where = f"{MONTH_BIAS_FILE} (written by rq2_growth/aging_month_bias.py)"
    if not path.is_file():
        raise ValueError(f"{where} not found in {path.parent} - run aging_month_bias.py first")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    try:
        provisional = as_bool(stagekit.number_of(frame, "", "", "provisional"))
        for version in versions:
            for fit in MONTH_BIAS_FITS:
                for name in ("max_abs_shift_young", "max_shift_over_half_width"):
                    float(stagekit.number_of(frame, version, fit, name, "headline"))
    except (KeyError, ValueError) as e:
        raise ValueError(f"{where} has no usable value for a version and fit of this run: {e}") from e
    if provisional:
        raise ValueError(f"{where} is provisional - run aging_month_bias.py in full first")
    return frame


def row_text(row):
    """A row of a network in a sentence: 'no_swarm step_beta1 seed 4 (calibration), bin 1 (beta1): no estimate'."""
    where = "" if row.get("bin") is None or pd.isna(row.get("bin")) else f" {int(row['bin'])}"
    note_text = row.get("fit_note")
    reason = note_text if isinstance(note_text, str) and note_text else "no usable estimate" if not has_estimate(row) else "the fit did not converge"
    return f"{row['version']} {row['setting']} seed {int(row['seed'])} ({row['role']}), {row['quantity']}{where} ({row['fit']}): {reason}"


def failure_text(verdict, unusable, design):
    """The sentences on a stage that failed for a reason other than its counts: the rows without a usable estimate (how many, in how many
    networks, the first three) and the quantities of the design without a row; a list, empty when there is none."""
    parts = []
    if verdict["n_unusable"]:
        n, networks = verdict["n_unusable"], len({(r["version"], r["setting"], r["seed"], r["role"] == "calibration") for r in unusable})
        parts.append(f"{n} {'row' if n == 1 else 'rows'} had no usable estimate, in {networks} {'network' if networks == 1 else 'networks'} "
                     "of the calibration and asserted seeds (no estimate, a fit that did not converge, or a no-noise target that could not be "
                     "fitted or did not converge); the first: " + "; ".join(row_text(r) for r in unusable[:3]))
    if verdict["n_missing"]:
        m = verdict["n_missing"]
        parts.append(f"{m} of the {len(design)} quantities of the design {'has' if m == 1 else 'have'} no row in aging_recovery_tolerances.csv")
    return parts


def render_note(table, tolerances, args, month_bias, design=None):
    """The text of aging_recovery.md, built only from the two tables, the run's arguments and the month-bias numbers (no time, no machine).

    month_bias is read_month_bias's frame; design is design_keys of the run (None: the quantities are not compared with the design). The
    rule and chance figures come from chance_rows and the step comparison from step_rows, so the note and numbers_aging_recovery.csv state
    the same values. EARLIER_RUNS entries are stated as earlier full runs. A stage that failed with a network without a usable estimate
    says how many rows had none.
    """
    asserted = table[table["role"] == "asserted"]
    groups = seed_verdicts(asserted)
    n_groups, n_passed = int(len(groups)), int(groups.eq(True).sum())
    rules = dict(chance_rows(table, tolerances, design))
    verdict = stage_verdict(_records(table), _records(tolerances), design)
    steps = {(v, s, n): x for v, _, s, n, x in step_rows(table, tolerances)}
    versions = [v for v in load.VERSIONS if v in set(table["version"])]
    settings = [s for s in SETTING_NAMES if s in set(table["setting"])]
    seeds = ", ".join(str(s) for s in sorted(set(int(x) for x in asserted["seed"]))) or "none"
    pct = lambda p: f"{100 * p:.0f}%"
    divisor = getattr(args, "step_divisor", RECOVERY_STEP_DIVISOR)
    passes = bool(rules["stage_passes"])
    first_part = (1 - rules["tol_chance_per_check"]) ** FIRST_RUN_TOL_CHECKS  # the first rule's tolerance part over the first run's own checks
    lines = ["# Recovery of a known aging curve (DELIV-04, D-02)", ""]
    counts = (f"{rules['n_bias_flags']} of {rules['n_asserted']} asserted quantities flagged by the guard, {rules['n_tol_misses']} of "
              f"{rules['n_tol_checks']} tolerance checks missed (bound {rules['tol_miss_bound']}), {rules['n_interval_misses']} of "
              f"{rules['n_interval_checks']} interval checks missed (bound {rules['interval_miss_bound']})")
    if not passes:
        other = failure_text(verdict, unusable_rows(_records(table)), design)
        reason = f"The stage failed its count rule: {counts}." if not other else (
            f"The stage failed: {counts}; " + "; ".join(other) + ".")
        lines += [f"**Failed.** {reason} The rows are in aging_recovery.csv (passed False on the rows "
                  "that fail the stage) and the rows outside their tolerance or interval are listed below the table. No tolerance, planted value, "
                  "bin edge, reference bin, seed, level or bound was changed after the failure; a failure is a result.", ""]
    if args.provisional:
        lines += ["Provisional run: a subset of versions or settings, another seed split, fewer than 200 replicates or another step; the "
                  "counts below are not the committed result.", ""]
    for entry in EARLIER_RUNS:
        word = "smaller" if divisor > entry["divisor"] else "different"
        lines += [f"An earlier full run of this check, at 1/{entry['divisor']:g} of the default step (commit {entry['commit']}), failed with "
                  f"{entry['n_bias_flags']} flagged quantities, {entry['n_tol_misses']} tolerance misses and {entry['n_interval_misses']} "
                  f"interval misses; the step was made {word} after it (this run is at 1/{divisor:g} of the default step), so this run is not "
                  "the first attempt.", ""]
    lines += [
        f"Known-tau half of DELIV-04 (handed over by fitness_recovery.md): on networks that load.simulate grows on the observed arrival "
        f"schedule of each version with a planted aging curve, the stage {'passes' if passes else 'fails'} its count rule ({n_passed} of "
        f"{n_groups} setting-and-seed groups on the asserted seeds have every row passed).", "",
        f"What was planted. exp_tau120: an exponential aging with tau {PLANTED_TAU_DAYS:g} days, the version's primary kernel offset a and "
        f"beta 1. power_nu1: a power-law aging with nu {PLANTED_NU:g}, same a and beta. step_beta1 and step_joint: the 12-step tables of "
        "the committed aging parameter files (the beta1 row with its a and beta 1, the joint row with its a and beta), the interface "
        "Phase 8 reads; every row of these two settings carries the aging_point_id of the rows it planted, so the round trip can be checked "
        "against the final values. The planted tau and nu are test values, not read from the real curve.", "",
        "Which estimator gave what. Tau and nu come from rq2lib.ageparam.profile (ageparam-1): the kernel fitted on the (calendar month, k) "
        "table with the exposure of a piece replaced by the exact integral of the aging function over it, so the value does not depend on "
        "the bin edges. The step values and the joint beta come from rq2lib.agefit.fit (agefit-1), the step curve of the real data with "
        "the same edges, reference bin (30-60 days), dated-parent mask and truncation rule.", ""]
    lines += target_paragraphs(versions, settings, steps, month_bias)
    lines += [
        f"Seeds and tolerance. TOL = {TOL_SD_MULTIPLE} x the sample standard deviation (ddof 1) of the error over the calibration seeds 1 to "
        f"{args.n_calib} of the same version, setting and quantity, rounded up to two significant digits; it is in "
        f"aging_recovery_tolerances.csv. The asserted seeds are {seeds}, with a two-way Poisson(1) bootstrap of {args.reps} replicates; "
        "they are disjoint from the calibration seeds, so a seed that sets a tolerance never tests it. A parameter row checks the planted "
        "value against its percentile interval and the estimate against TOL; a bin row checks the exact target the same way. A bin is "
        f"asserted when every calibration seed has at least {MIN_BIN_HITS} hits in it, otherwise it is reported ({thin_text(tolerances)}). "
        "The bootstrap of a simulated network is conservative, as in Phase 5, so the tolerance carries the sharpness.", ""]
    quantities = tolerances[tolerances["asserted"].eq(True)]
    flagged = quantities[quantities["bias_ok"].eq(False)]
    lines += [f"Bias guard. For every asserted quantity the mean error over the {args.n_calib} calibration networks (estimate minus the planted "
              "value, for a bin minus the exact target of that network) and its standard error are in aging_recovery_tolerances.csv. A "
              f"quantity is flagged when its mean error is more than c standard errors from zero, c = t(n - 1).isf({BIAS_FAMILY_ALPHA:g} / "
              f"(2 K)): K = {rules['n_asserted']} asserted quantities in this run, so c = {rules['bias_crit']:.2f} at n = "
              f"{_calibration_size(_records(quantities))}. The family level is {BIAS_FAMILY_ALPHA:g}: if every target were unbiased, any flag "
              f"would have probability at most {BIAS_FAMILY_ALPHA:g} (Bonferroni, whatever the dependence between the quantities). "
              f"{len(flagged)} of {len(quantities)} asserted quantities are flagged.", ""]
    if len(flagged):
        lines += ["Flagged: " + "; ".join(
            f"{r['version']} {qname(r)} (mean error {r['mean_error']:.3g}, se {r['se_error']:.3g}, {abs(r['bias_t']):.1f} standard errors)"
            for _, r in flagged.iterrows()) + ".", ""]
    lines += [
        f"Pass rule. The first recovery run of this check (commit {FIRST_RUN_COMMIT}, {FIRST_RUN_DATE}) asked every tau, nu and beta to lie inside "
        "its interval and its tolerance, every bin to lie inside its tolerance, and at most one bin per setting and seed to lie outside its "
        f"interval. It had {FIRST_RUN_TOL_CHECKS} tolerance checks; this run has {rules['n_tol_checks']}. An unbiased estimate passes the tolerance "
        f"part of that rule alone with probability about {pct(first_part)} over {FIRST_RUN_TOL_CHECKS} checks and about "
        f"{pct(rules['p_old_rule_tol_part'])} over {rules['n_tol_checks']} checks, so that rule failed a correct estimator by chance in about "
        f"{pct(1 - first_part)} of runs of {FIRST_RUN_TOL_CHECKS} checks. That run failed, and the rule was changed after it: it now counts misses "
        f"(the owner's choice of {PASS_RULE_DATE}, fixed in code before this run). The "
        f"stage passes when no quantity is flagged by the guard, when at most {rules['tol_miss_bound']} of the {rules['n_tol_checks']} checks "
        f"miss their {TOL_SD_MULTIPLE}-sd tolerance and when at most {rules['interval_miss_bound']} of the {rules['n_interval_checks']} "
        f"intervals miss the planted or target value. Each bound is the 97.5% point of a binomial count with the per-check miss chance: "
        f"{rules['tol_chance_per_check']:.5f} for a tolerance (twice the upper tail of t at {TOL_SD_MULTIPLE} with {args.n_calib - 1} "
        f"degrees of freedom) and {INTERVAL_MISS_CHANCE:.0%} for a 95% interval. An unbiased estimate passes with probability about "
        f"{pct(rules['p_pass_unbiased'])}: the guard's false-flag chance (at most the family level {BIAS_FAMILY_ALPHA:g}) leaves "
        f"{pct(1 - rules['p_guard_false_flag'])}, the tolerance count stays within its bound with probability {rules['p_tol_within_bound']:.3f} "
        f"and the interval count within its bound with {rules['p_interval_within_bound']:.3f}. The owner accepted before this run this "
        "pass probability, with the family level and both bound levels kept as they were; it is not a target the rule was tuned to. These "
        "binomial figures treat the checks as independent, while the checks of one fit on one network share that network and its bootstrap "
        "draws, so a large miss count is somewhat more likely than they say; the standardized calibration errors of the asserted quantities of "
        f"one version and setting had a mean correlation of {rules['mean_error_corr']:.2f}. This run: {counts}, so the stage "
        f"{'passed' if passes else 'failed'}. With the planted bin average as the target the same rule gives {rules['n_bias_flags_bin_average']} "
        f"flags and {'passes' if rules['old_target_passes'] else 'fails'}.", "",
        "| version | setting | seeds | seeds with every row passed | parameter | planted | max abs error | TOL | asserted bins | bins outside interval |",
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
            misses = int((~bins_["covered"].astype(bool)).sum()) if len(bins_) else 0
            n_bins = int(len(bins_))
            lines.append(f"| {version} | {setting} | {len(verdict)} | {int(verdict.eq(True).sum())} | {name} | {planted} | {error} | {tol} | "
                         f"{n_bins} | {misses} |")
    bad = asserted[asserted["within_tol"].eq(False) | asserted["covered"].eq(False)]
    if len(bad):
        lines += ["", "Rows outside their tolerance or interval (a miss that the counts allow does not fail the stage; passed says which rows fail it):", "",
                  "| version | setting | seed | quantity | fit | bin | planted or target | estimate | lower | upper | TOL | passed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in bad.iterrows():
            lines.append(f"| {r['version']} | {r['setting']} | {int(r['seed'])} | {r['quantity']} | {r['fit']} | "
                         f"{'' if pd.isna(r['bin']) else int(r['bin'])} | {r['planted']:.4g} | {r['estimate']:.4g} | {r['lo']:.4g} | {r['hi']:.4g} | "
                         f"{r['tol']:.2g} | {r['passed']} |")
    reported = tolerances[tolerances["asserted"].eq(False)]
    if len(reported):
        reasons = reported.groupby("reason", sort=True).size()
        lines += ["", "Reported and not asserted: " + "; ".join(f"{count} quantities ({reason.replace('reported: ', '')})" for reason, count in reasons.items()) + "."]
    lines += [""] + step_paragraphs(versions, steps, rules, divisor, tolerances)
    lines += ["", f"Matched base models. This block reports no real-network quantity: every row is a simulated network, and a simulated network "
              f"carries no matched-base subtrees, so a row for {', '.join(BASES)} is undefined here; their real rows are in aging_groups.csv.", "",
              "Scope. This is recovery under the observed arrivals, not under real dependence; no turnover, top share or young share is computed on "
              "these networks (they are grown with aging, D-15)."]
    return "\n".join(lines) + "\n"


def target_paragraphs(versions, settings, steps, month_bias):
    """The paragraphs on the target: what it is, the month-factor bias and the wide-bin shape of the curve on the simulated networks and the
    month-factor bias on the real data (read from month_bias)."""
    pct = note.percent
    lines = [
        "Target. A step value is compared with what the estimator returns on the planted model without noise: the expected hits of every age "
        "piece on the network's own arrivals and degrees, fitted by the same estimator (exact for the step tables, the exponential and the power "
        "law, so the bins of power_nu1 are judged too). The weighted bin average of the planted curve, which the first recovery run used, is kept "
        "in the column bin_average. The target differs from it for two reasons. The month-factor bias: the estimator holds one factor per "
        "calendar month and the arrivals come in bursts within a month, so it reads the youngest bins too high on a bursty schedule. The "
        "wide-bin shape of the curve: a step model in wide bins does not reproduce a smooth curve's bin average. On these simulated networks "
        "the target relative to the bin average (target / bin average - 1, mean over the asserted seeds) is:", "",
        "| version | setting | bin 0 | bin 1 | bin 2 | largest elsewhere |", "|---|---|---|---|---|---|"]
    for version in versions:
        for setting in settings:
            values = {int(n[3:].split("_")[0]): x for (v, s, n), x in steps.items() if v == version and s == setting and n.endswith("_target_vs_average")}
            if not values:
                continue
            rest = {b: x for b, x in values.items() if b > 2}
            top = max(rest, key=lambda b: abs(rest[b])) if rest else None
            largest = "n/a" if top is None else f"{pct(rest[top])} (bin {top})"
            lines.append(f"| {version} | {setting} | " + " | ".join(pct(values[b]) if b in values else "n/a" for b in (0, 1, 2)) + f" | {largest} |")
    lines += ["", "On the real data the committed aging curve is not refitted. numbers_aging_month_bias.csv holds what a refit with one factor per "
              "UTC day instead of one per calendar month changes in the headline curve: "
              + "; ".join(f"{version}, {fit} fit: the largest shift in the youngest three bins is "
                          f"{pct(float(stagekit.number_of(month_bias, version, fit, 'max_abs_shift_young', 'headline')))} and the largest share "
                          f"of the half-width of its real 95% interval, in any bin, is "
                          f"{pct(float(stagekit.number_of(month_bias, version, fit, 'max_shift_over_half_width', 'headline')))}"
                          for version in versions for fit in MONTH_BIAS_FITS) + ".", ""]
    return lines


def thin_text(tolerances):
    """The clause on thin bins, from the tolerance table: whether any bin was reported for too few hits, and the smallest hit count of an asserted
    bin on a calibration seed."""
    thin = int(tolerances["reason"].astype(str).str.startswith(f"reported: fewer than {MIN_BIN_HITS} hits").sum())
    bins = tolerances[tolerances["asserted"].eq(True) & (tolerances["quantity"] == "bin")]
    smallest = f"the smallest hit count of an asserted bin on a calibration seed was {int(bins['min_hits'].min()):,}" if len(bins) else "no bin was asserted"
    if not thin:
        return f"no bin was reported for too few hits: {smallest}"
    return (f"{thin} {'bin was' if thin == 1 else 'bins were'} reported for too few hits, counted among the reported quantities below the table; "
            f"{smallest}")


def nu_comparison(versions, steps, tolerances):
    """The line that compares the error of nu at the two steps, or None when no version has both. The error of nu is the absolute value of the
    mean error over seeds 1 to 3. When the difference of the two means over the versions is within the spread between seeds (the smallest
    standard deviation of the error of nu over the calibration seeds, from the tolerance table) the line says that the error is about the same
    at both steps, with each version's pair and the average; otherwise it says smaller or larger and that the difference is larger than the spread."""
    per = {v: (abs(steps[(v, "power_nu1", "nu_default_error")]), abs(steps[(v, "power_nu1", "nu_recovery_error")])) for v in versions
           if (v, "power_nu1", "nu_default_error") in steps and (v, "power_nu1", "nu_recovery_error") in steps}
    if not per:
        return None
    default, recovery = (float(np.mean([p[i] for p in per.values()])) for i in (0, 1))
    mine = tolerances[(tolerances["setting"] == "power_nu1") & (tolerances["quantity"] == "nu") & tolerances["version"].isin(list(per))]
    spread = [float(x) for x in mine["sd_error"] if np.isfinite(float(x))]
    difference = abs(recovery - default)
    word = "smaller" if recovery < default else "larger"
    where = ", ".join(per)
    low, high = (f"{min(spread):.3g}", f"{max(spread):.3g}") if spread else ("", "")
    spread_text = low if low == high else f"{low} to {high}"
    head = "Step comparison, power_nu1, nu: the error of nu, in absolute value, is "
    if spread and difference <= min(spread):
        each = [f"{'larger' if r > d else 'smaller'} on {v} ({r:.3g} against {d:.3g})" for v, (d, r) in per.items()]
        each = each[0] if len(each) == 1 else ", ".join(each[:-1]) + " and " + each[-1]
        return (head + "about the same at the two steps, with no direction that three seeds can show. Per version, at the recovery step "
                f"against the default step, it is {each}. Averaged over {where} it is {word} at the recovery step ({recovery:.3g} against "
                f"{default:.3g}), and the difference of {difference:.3g} is within the spread between seeds: the standard deviation of the error "
                f"of nu over the calibration seeds is {spread_text}.")
    line = head + f"{word} at the recovery step ({recovery:.3g}) than at the default step ({default:.3g}) (mean over {where})"
    if spread:
        line += (f"; the difference of {difference:.3g} is larger than the spread between seeds (the standard deviation of the error of nu over "
                 f"the calibration seeds is {spread_text})")
    return line + "."


def step_paragraphs(versions, steps, rules, divisor, tolerances):
    """The paragraphs on the simulator step: the recovery and default steps, the in-batch lag, who chose the step and when, the comparison table
    and, per setting, the comparison of the bins (smaller or larger, read from the numbers) and of nu (nu_comparison), and the finding for
    load.py and Phase 8."""
    pct = note.percent
    lines = [
        f"Simulator step. The recovery networks are grown at a step of {rules['recovery_step']:.6g}, the default step {rules['default_step']:.6g} "
        f"divided by {divisor:g}, through load.simulate's own step argument; load.py and its default step are unchanged. The comparison "
        f"networks (seeds {', '.join(map(str, DEFAULT_STEP_SEEDS))}; {', '.join(DEFAULT_STEP_SETTINGS)}) are grown at the default step and are in "
        "aging_recovery.csv with the role default_step. The simulator's in-batch lag is the reason for the smaller step: load.simulate reads a "
        "parent's age at the first second of a batch, keeps the nodes that enter during a batch out of the pool and raises degrees only after "
        "the batch, so a network grown from a step curve at the default step attaches less in the youngest bin and more in the next. "
        f"The owner chose 1/{RECOVERY_STEP_DIVISOR} of the default step on {STEP_CHOICE_DATE}, after a probe of coarser steps suggested that "
        "they would probably leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on "
        f"{PASS_RULE_DATE}, before the probe. "
        "Mean relative error of the step value against the target (bins with enough hits):", "",
        "| version | setting | bin | default step | recovery step |", "|---|---|---|---|---|"]
    for version in versions:
        for setting in DEFAULT_STEP_SETTINGS:
            for b in (0, 1, 2):
                d, r = steps.get((version, setting, f"bin{b}_default_rel_error")), steps.get((version, setting, f"bin{b}_recovery_rel_error"))
                if d is not None and r is not None:
                    lines.append(f"| {version} | {setting} | {b} | {pct(d)} | {pct(r)} |")
    for setting in DEFAULT_STEP_SETTINGS:
        pairs = [(steps.get((v, setting, "bin_default_abs_error")), steps.get((v, setting, "bin_recovery_abs_error"))) for v in versions]
        pairs = [(d, r) for d, r in pairs if d is not None and r is not None]
        if pairs:
            default, recovery = (float(np.mean([abs(p[i]) for p in pairs])) for i in (0, 1))
            word = "smaller" if recovery < default else "larger"
            lines += ["", f"Step comparison, {setting}, bins: the mean absolute error of the bins is {word} at the recovery step ({recovery:.3g}) than at the "
                          f"default step ({default:.3g}) (mean over {', '.join(versions)})."]
        if setting == "power_nu1":
            line = nu_comparison(versions, steps, tolerances)
            if line:
                lines += ["", line]
    lines += ["", "## Simulator finding for load.py and Phase 8", "",
              "load.simulate reads a parent's age at the first second of a batch, keeps the candidates of a batch to the pool before it, and raises "
              "degrees only after the batch, so a network grown from a step curve at the default step attaches less in the youngest bin and "
              "more in the next; the size is the default-step column of the table above. It is gone with exact in-batch draws: thin each draw by "
              "the aging curve's value at the draw's own time over its value at the batch start (both at the parent's age), make the nodes "
              "that enter within the batch candidates, and raise degrees within the batch. load.py is owned by Person A and is not changed in "
              "this phase; Phase 8 grows its M3 networks at the default step unless that changes, and the Phase 7 notes whose networks are "
              "grown at the default step say so."]
    return lines


# ---------------------------------------------------------------- --note: the note from the written tables
def typed_rows(text_frame, columns, name):
    """The rows of a table read as text (dtype=str) as dicts of python values by column kind (typed_frame's kinds): an integer column as int or
    None, a flag column as True, False or None, a text column as text, anything else as a float (NaN for an empty cell).

    ValueError naming the file when a column is missing or a cell is not of its kind.
    """
    missing = [c for c in columns if c not in text_frame.columns]
    if missing:
        raise ValueError(f"{name} has no column {missing}")
    flags = {"True": True, "False": False, "": None}
    rows = []
    try:
        for record in text_frame.to_dict("records"):
            row = {}
            for c in columns:
                v = record[c]
                if c in INT_COLUMNS:
                    row[c] = None if v == "" else int(v)
                elif c in FLAG_COLUMNS:
                    row[c] = flags[v]
                elif c in TEXT_COLUMNS:
                    row[c] = v
                else:
                    row[c] = NAN if v == "" else float(v)
            rows.append(row)
    except (KeyError, ValueError) as e:
        raise ValueError(f"{name} has a cell that is not of its column's kind: {e!r}") from e
    return rows


def read_run(folder):
    """(table, tolerances, args) of the finished run whose tables are in folder: typed frames of aging_recovery.csv and
    aging_recovery_tolerances.csv, and the run's settings (provisional False, reps, n_calib, assert_seeds, step_divisor) read from
    numbers_aging_recovery.csv, the file the run wrote them to, never from a constant of this module.

    ValueError naming the file when one of the three files is missing or malformed, when the table or the numbers file is marked provisional
    (a subset or a shortened run is not the outcome of the check), or when the numbers file lacks a setting.
    """
    folder = Path(folder)
    text = {}
    for name in OUTPUTS[:3]:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"{name} not found in {folder} - run aging_recovery.py first")
        text[name] = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    table_text, tolerance_text, numbers = (text[n] for n in OUTPUTS[:3])
    if "provisional" in table_text.columns and (table_text["provisional"] == "True").any():
        raise ValueError(f"{OUTPUTS[0]} is marked provisional - run aging_recovery.py in full first")
    try:
        value = lambda name: stagekit.number_of(numbers, "", "", name)
        numbers_provisional = as_bool(value("provisional"))
        args = SimpleNamespace(provisional=False, reps=int(float(value("n_boot"))), n_calib=int(float(value("n_calib"))),
                               assert_seeds=[int(x) for x in value("assert_seeds").split(";")],
                               step_divisor=float(value("default_step")) / float(value("recovery_step")),
                               stage_passes=int(float(value("stage_passes"))))
    except (KeyError, ValueError) as e:
        raise ValueError(f"{OUTPUTS[2]} has no usable run setting: {e}") from e
    if numbers_provisional:
        raise ValueError(f"{OUTPUTS[2]} is marked provisional - run aging_recovery.py in full first")
    table = typed_frame(typed_rows(table_text, RECOVERY_COLUMNS, OUTPUTS[0]), RECOVERY_COLUMNS)
    tolerances = typed_frame(typed_rows(tolerance_text, TOLERANCE_COLUMNS, OUTPUTS[1]), TOLERANCE_COLUMNS)
    return table, tolerances, args


def note_main():
    """Render aging_recovery.md from the written tables of results/rq2/ (no network is grown, nothing else is written); 0 done, 1 a missing,
    provisional or inconsistent input: the numbers file's stage_passes has to be the verdict the tables give."""
    folder = load.results_dir(RQ)
    try:
        table, tolerances, args = read_run(folder)
        versions = [v for v in load.VERSIONS if v in set(table["version"])]
        settings = [s for s in SETTING_NAMES if s in set(table["setting"])]
        month_bias = read_month_bias(versions)
        design = design_keys(versions, settings)
        verdict = stage_verdict(_records(table), _records(tolerances), design)
        if args.stage_passes != int(verdict["passes"]):
            raise ValueError(f"{OUTPUTS[2]}: stage_passes is {args.stage_passes}, the tables give {int(verdict['passes'])} - the files are not of one run")
        text = render_note(table, tolerances, args, month_bias, design)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {note.write_note(text, folder / OUTPUTS[3])}")
    return 0


# ---------------------------------------------------------------- main
def build_specs(versions, settings, args):
    """The networks of a run, one dict per (version, setting, seed): calibration seeds 1..n_calib and the asserted seeds at the recovery
    step (load.SIM_STEP / args.step_divisor), then the comparison networks of DEFAULT_STEP_SETTINGS at load.SIM_STEP (seeds
    DEFAULT_STEP_SEEDS, no bootstrap, role default_step)."""
    step = load.SIM_STEP / args.step_divisor
    specs = [{"version": version, "setting": setting, "seed": seed, "role": role, "reps": args.reps, "step": step}
             for version in versions for setting in settings
             for role, seeds in (("calibration", range(1, args.n_calib + 1)), ("assert", args.assert_seeds)) for seed in seeds]
    return specs + [{"version": version, "setting": setting, "seed": seed, "role": "default_step", "reps": 0, "step": load.SIM_STEP}
                    for version in versions for setting in settings if setting in DEFAULT_STEP_SETTINGS for seed in DEFAULT_STEP_SEEDS]


def main():
    if "--note" in sys.argv[1:]:
        if len(sys.argv) != 2:
            print("error: --note takes no other argument (it reads the written tables and grows no network)", file=sys.stderr)
            return 2
        return note_main()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--settings", nargs="+", choices=SETTING_NAMES, default=list(SETTING_NAMES), help="planted settings (default: all four)")
    ap.add_argument("--n-calib", type=int, default=N_CALIB, help=f"calibration seeds 1..N per setting (default {N_CALIB})")
    ap.add_argument("--assert-seeds", type=int, nargs="+", default=list(ASSERT_SEEDS),
                    help=f"asserted seeds, disjoint from the calibration seeds (default {' '.join(map(str, ASSERT_SEEDS))})")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"bootstrap replicates per asserted network (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--step-divisor", type=float, default=RECOVERY_STEP_DIVISOR,
                    help=f"the networks are grown at load.SIM_STEP / this (default {RECOVERY_STEP_DIVISOR}; another value needs --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="networks run at a time, each worker in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a subset, another seed split, fewer replicates or another step than the default")
    ap.add_argument("--note", action="store_true", help="render results/rq2/aging_recovery.md from the written tables and exit (no other argument)")
    args = ap.parse_args()
    for name, least in (("n_calib", 2), ("reps", 1), ("max_workers", 1), ("step_divisor", 1)):  # a standard deviation needs two calibration seeds
        if getattr(args, name) < least:
            ap.error(f"--{name.replace('_', '-')} must be at least {least}")
    args.assert_seeds = sorted(set(args.assert_seeds))
    overlap = sorted(set(args.assert_seeds) & set(range(1, args.n_calib + 1)))
    if overlap:
        print(f"error: the asserted seeds must be disjoint from the calibration seeds 1 to {args.n_calib}; {overlap} are in both "
              "(a seed that sets a tolerance may not test it)", file=sys.stderr)
        return 1
    partial = (set(args.versions) != set(load.VERSIONS) or set(args.settings) != set(SETTING_NAMES) or args.n_calib != N_CALIB
               or tuple(args.assert_seeds) != ASSERT_SEEDS or args.reps < bootstrap.N_BOOT_SENS or args.step_divisor != RECOVERY_STEP_DIVISOR)
    if partial and not args.provisional:
        print("error: a subset of versions or settings, another seed split, another step or fewer than "
              f"{bootstrap.N_BOOT_SENS} replicates would overwrite the committed recovery results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    settings = [s for s in SETTING_NAMES if s in args.settings]
    try:  # the month-factor bias on the real data is part of the note: read before any network is grown
        month_bias = read_month_bias(versions)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (a) one task per (version, setting, seed): calibration seeds, asserted seeds, then the default-step networks; results collected by key
    specs = build_specs(versions, settings, args)
    n_default = sum(s["role"] == "default_step" for s in specs)
    print(f"note: {len(specs)} networks ({len(versions)} versions x {len(settings)} settings x {args.n_calib} calibration and "
          f"{len(args.assert_seeds)} asserted seeds at 1/{args.step_divisor:g} of the default step, and {n_default} default-step networks), "
          f"{args.reps} replicates per asserted network{' (provisional)' if args.provisional else ''}", flush=True)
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
    design = design_keys(versions, settings)
    tolerances = tolerance_rows(rows)
    judged = judge(rows, tolerances, design)
    verdict = stage_verdict(judged, tolerances, design)
    table = typed_frame(judged, RECOVERY_COLUMNS, provisional=bool(args.provisional))
    tolerance_frame = typed_frame(tolerances, TOLERANCE_COLUMNS)
    asserted = table[table["role"] == "asserted"]
    groups = seed_verdicts(asserted)
    n_groups, n_passed = int(len(groups)), int(groups.eq(True).sum())

    # (c) numbers: the run's settings, counts, the rule and chance figures, the step comparison
    numbers = [("", "", "", name, value) for name, value in (
        ("n_calib", args.n_calib), ("assert_seeds", ";".join(map(str, args.assert_seeds))), ("n_boot", args.reps),
        ("tol_sd_multiple", TOL_SD_MULTIPLE), ("min_bin_hits", MIN_BIN_HITS), ("planted_tau_days", PLANTED_TAU_DAYS),
        ("planted_nu", PLANTED_NU), ("n_checks", n_groups), ("n_checks_passed", n_passed), ("provisional", bool(args.provisional)))]
    numbers += [("", "", "", name, value) for name, value in chance_rows(table, tolerance_frame, design)]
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
    numbers += step_rows(table, tolerance_frame)
    numbers_df = numbers_frame([(STAGE, *row) for row in numbers])

    # (d) write: tables through load.save_table, the note from the tables
    print(f"wrote {load.save_table(table, 'aging_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(tolerance_frame, 'aging_recovery_tolerances', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers_df, 'numbers_aging_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(table, tolerance_frame, args, month_bias, design), load.results_dir(RQ) / 'aging_recovery.md')}")
    print(f"result: {n_passed} of {n_groups} setting-and-seed groups on the asserted seeds have every row passed; {verdict['n_bias_flags']} of "
          f"{verdict['n_asserted']} quantities flagged by the guard, {verdict['n_tol_misses']} of {verdict['n_tol_checks']} tolerance misses "
          f"(bound {verdict['tol_miss_bound']}), {verdict['n_interval_misses']} of {verdict['n_interval_checks']} interval misses "
          f"(bound {verdict['interval_miss_bound']})")
    if not verdict["passes"]:
        failed = asserted[asserted["within_tol"].eq(False) | asserted["covered"].eq(False) | asserted["passed"].eq(False)]
        shown = failed[["version", "setting", "seed", "quantity", "fit", "bin", "planted", "estimate", "lo", "hi", "tol", "within_tol", "covered", "passed"]]
        print(f"FAIL: the stage fails{'' if verdict['count_rule_holds'] else ' its count rule'}; rows outside tolerance or interval:\n"
              f"{shown.to_string(index=False)}")
        for line in failure_text(verdict, unusable_rows(judged), design):  # a failed network or a missing quantity is named where it is seen
            print(f"error: {line}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
