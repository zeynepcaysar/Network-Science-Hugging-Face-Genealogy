"""Hand-made input files of the aging note (plan 07-13): the tables of results/rq2/ that `aging.py --note` reads, with the columns it
reads and a few rows of round numbers, so a test can say what the note must contain without the real results.

    make_results(folder, recovery_failed=True, m3_flagged=(), changed=None, families=True, checks=None, interval_gap=False,
                 provisional_rule=False, triggered=True, phi_real=0.04, overrides=None, provisional_month_bias=False, nu_spread=0.01,
                 unusable_network=False)

triggered: False writes a rule verdict that was not triggered (no no-fitness network called fitness); phi_real is the plain phi of the
real network in aging_fitness.csv (0.04 is far below the simulated means 0.5 and 0.2; 0.15 is not). changed: {(version, fit): [bins]}
for claim_changed_bins; checks: None (no aging_checks.csv) or a dict with the claimed span, the bins the fifth control removed and
the provisional flag. interval_gap puts the real upper limit of the claimed bin 8 of quant_collapsed
above the lowest control, so the note has a bin that is claimed by its point value only. overrides: {(version, family, series, name): value}
replaces a row of numbers_aging_recovery.csv or numbers_aging_month_bias.csv (the stage-wide rows have version, family and series ""); a
failed recovery writes a stage that failed the count rule (stage_passes 0), a passed one a stage that passed it. provisional_month_bias
marks numbers_aging_month_bias.csv provisional. unusable_network (with recovery_failed False) writes a stage that failed only through a
calibration network without an estimate: stage_passes 0, no flagged quantity, the miss counts inside their bounds, and every row of
aging_recovery.csv marked passed. The target rows of the recovery table are one step apart from the bin average of the
planted curve in bin 8 (planted 0.31, bin_average 0.29), so a test can tell the two apart. nu_spread is the size of the error of nu on
each of the ten calibration seeds of power_nu1 in aging_recovery.csv (plus and minus, so their standard deviation is nu_spread x 1.054): the
spread between seeds that the note sets against the difference of the two steps.
"""
from pathlib import Path

import pandas as pd

VERSIONS = ("full", "no_swarm", "quant_collapsed")
FITS = ("joint", "beta1")
LABELS = ("0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d", "90-180d", "180-270d", "270-365d", "365-730d", "730d+")
CONTROLS = ("M0", "M1", "M2_measured", "gamma")
BASES = ("base:Llama-3.1-8B", "base:Mistral-7B", "base:Qwen2.5-7B", "base:Gemma-2-9B")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")


def write(folder, name, rows, columns):
    pd.DataFrame(rows, columns=list(columns)).astype(str).to_csv(Path(folder) / name, index=False, lineterminator="\n")


def numbers(folder, name, rows, stage):
    write(folder, name, [(stage, *row) for row in rows], ("stage", "version", "family", "series", "name", "value"))


# target / bin average - 1 of the three youngest bins, per version and step setting (the month-factor bias and the wide-bin shape)
TARGET_VS_AVERAGE = {"full": {"step_beta1": (0.12, 0.07, -0.03), "step_joint": (0.10, 0.06, -0.02)},
                     "no_swarm": {"step_beta1": (0.15, 0.08, -0.04), "step_joint": (0.13, 0.07, -0.05)},
                     "quant_collapsed": {"step_beta1": (0.09, 0.05, 0.01), "step_joint": (0.08, 0.04, 0.02)}}
# the mean error of nu at the default step and at the recovery step (seeds 1 to 3), per version: the difference of the averages of their absolute
# values is 0.004, so a spread between seeds of 0.0105 contains it and one of 0.00105 does not
NU_ERRORS = {"full": (0.004, -0.012), "no_swarm": (0.006, -0.011), "quant_collapsed": (0.002, 0.001)}
# the mean relative error of the step value against the target at the default step, bins 0 and 1, per version and step setting
DEFAULT_REL_ERROR = {"full": {"step_beta1": (-0.12, 0.074), "step_joint": (-0.114, 0.132)},
                     "no_swarm": {"step_beta1": (-0.16, 0.136), "step_joint": (-0.157, 0.126)},
                     "quant_collapsed": {"step_beta1": (-0.102, 0.051), "step_joint": (-0.157, 0.068)}}
# what a refit with one factor per UTC day moves in the headline curve: (max_abs_shift_young, max_abs_shift, max_shift_over_half_width)
MONTH_BIAS = {("full", "joint"): (0.034, 0.034, 0.18), ("full", "beta1"): (0.027, 0.041, 0.11),
              ("no_swarm", "joint"): (0.022, 0.022, 0.09), ("no_swarm", "beta1"): (0.019, 0.019, 0.04),
              ("quant_collapsed", "joint"): (0.066, 0.066, 0.22), ("quant_collapsed", "beta1"): (0.058, 0.058, 0.2)}


def curve_rows(interval_gap):
    rows = []
    for version in VERSIONS:
        for row in ("headline", "all_parents", "k_ge_1", "first_bin_reference"):
            for fit in FITS:
                for b, label in enumerate(LABELS):
                    value = 1.0 if b == 5 else (3.0 - 0.4 * b if b < 5 else 0.4 - 0.02 * (b - 6))
                    hi = value + 0.05
                    claim = ""
                    if row in ("headline", "all_parents"):
                        old_enough = b > 5
                        claim = str(bool(old_enough and not (fit == "beta1" and version == "no_swarm"))) if old_enough else "False"
                    if interval_gap and version == "quant_collapsed" and fit == "joint" and b == 8:
                        hi = 0.52
                    ctrl = {"M0": (0.95, 1.05), "M1": (0.92, 1.04), "M2_measured": (0.8, 1.0), "gamma": (0.5, 0.55)}
                    rows.append((version, row, fit, b, label, value, value - 0.05, hi, *[x for c in CONTROLS for x in ctrl[c]], claim))
    return rows


CURVE_COLUMNS = ("version", "row", "fit", "bin", "age_bin", "value", "lo", "hi", "M0_lo", "M0_hi", "M1_lo", "M1_hi", "M2_measured_lo",
                 "M2_measured_hi", "gamma_lo", "gamma_hi", "claim")


def make_results(folder, recovery_failed=True, m3_flagged=(), changed=None, families=True, checks=None, interval_gap=False,
                 provisional_rule=False, triggered=True, phi_real=0.04, overrides=None, provisional_month_bias=False, nu_spread=0.01,
                 unusable_network=False):
    folder = Path(folder)
    overrides = overrides or {}
    folder.mkdir(parents=True, exist_ok=True)
    changed = changed or {}
    rows = [("", "", "", "claim_low_percentile", 2.5), ("", "", "", "n_seeds", 20), ("", "", "", "ref_bin", 5), ("", "", "", "provisional", False)]
    for v in VERSIONS:
        for fit in FITS:
            span = "in no age bin" if (fit == "beta1" and v == "no_swarm") else ("from 60 to 90 days" if fit == "beta1" else "from 60 days on")
            rows += [(v, fit, "headline", "claimed_span", span),
                     (v, fit, "headline", "claim_changed_bins", ";".join(str(b) for b in changed.get((v, fit), [])))]
        rows += [(v, "joint", "headline", "beta", 1.3), (v, "joint", "headline", "beta_lo", 1.2), (v, "joint", "headline", "beta_hi", 1.4),
                 (v, "joint", "headline", "n_hits", 86420), (v, "joint", "headline", "hit_share", 0.7),
                 (v, "joint", "headline", "k_trunc", 3000 if v == "quant_collapsed" else 2000),
                 (v, "pooled", "", "dated_hit_share", 0.95), (v, "pooled", "", "n_hits_all", 123456),
                 (v, "pooled", "", "separability_share", 0.97)]
    numbers(folder, "numbers_aging.csv", rows, "aging")
    write(folder, "aging_curve.csv", curve_rows(interval_gap), CURVE_COLUMNS)
    write(folder, "aging_parametric.csv", [(v, k, "ageparam-1", p, a, b, d) for v in VERSIONS for k, p, a, b, d in
                                           (("exp", "tau_days", 250, "", 900), ("power", "nu", 0.75, "", 400), ("lognormal", "mu;sigma", 5.1, 1.8, 600))],
          ("version", "kind", "estimator", "parameters", "param_1", "param_2", "deviance_vs_step"))
    n_checks, n_passed = (36, 17) if recovery_failed else (36, 36)
    rows = [("", "", "", "n_checks", n_checks), ("", "", "", "n_checks_passed", n_passed), ("", "", "", "planted_tau_days", 120),
            ("", "", "", "planted_nu", 1), ("", "", "", "provisional", False)]
    for v in VERSIONS:
        rows += [(v, "pooled", s, "n_passed", 2) for s in ("exp_tau120", "power_nu1", "step_beta1", "step_joint")]
        rows += [(v, "pooled", s, "n_assert_seeds", 3) for s in ("exp_tau120", "power_nu1", "step_beta1", "step_joint")]
    rows += [("no_swarm", "pooled", "power_nu1", "bin_default_abs_error", 0.25), ("no_swarm", "pooled", "step_beta1", "bin_default_abs_error", 0.9),
             ("no_swarm", "pooled", "power_nu1", "bin_recovery_abs_error", 0.065), ("no_swarm", "pooled", "step_beta1", "bin_recovery_abs_error", 0.6)]
    for v, (default, recovery) in NU_ERRORS.items():
        rows += [(v, "pooled", "power_nu1", "nu_default_error", default), (v, "pooled", "power_nu1", "nu_recovery_error", recovery)]
    for v, settings in DEFAULT_REL_ERROR.items():
        for setting, (bin0, bin1) in settings.items():
            rows += [(v, "pooled", setting, "bin0_default_rel_error", bin0), (v, "pooled", setting, "bin1_default_rel_error", bin1)]
    for v in VERSIONS:
        for setting, values in TARGET_VS_AVERAGE[v].items():
            rows += [(v, "pooled", setting, f"bin{b}_target_vs_average", x) for b, x in enumerate(values)]
    passes = 0 if recovery_failed or unusable_network else 1
    rows += [("", "", "", "recovery_step", 0.01), ("", "", "", "default_step", 0.08), ("", "", "", "bias_family_alpha", 0.05), ("", "", "", "n_asserted", 108),
             ("", "", "", "n_bias_flags", 3 if recovery_failed else 0), ("", "", "", "n_tol_checks", 423), ("", "", "", "tol_miss_bound", 4),
             ("", "", "", "n_tol_misses", 9 if recovery_failed else 2), ("", "", "", "n_interval_checks", 423), ("", "", "", "interval_miss_bound", 30),
             ("", "", "", "n_interval_misses", 41 if recovery_failed else 11), ("", "", "", "p_pass_unbiased", 0.93), ("", "", "", "p_old_rule_tol_part", 0.27),
             ("", "", "", "mean_error_corr", 0.21), ("", "", "", "stage_passes", passes), ("", "", "", "n_bias_flags_bin_average", 12),
             ("", "", "", "old_target_passes", 0)]
    rows = [(v, f, s, n, overrides.get((v, f, s, n), x)) for v, f, s, n, x in rows]
    numbers(folder, "numbers_aging_recovery.csv", rows, "aging_recovery")
    rows = [("", "", "", "estimator", "monthbias-1"), ("", "", "", "n_bins", 12), ("", "", "", "n_young_bins", 3), ("", "", "", "provisional", provisional_month_bias),
            ("", "", "", "ref_bin", 5)]
    for (v, fit), (young, anywhere, share) in MONTH_BIAS.items():
        rows += [(v, fit, "headline", "max_abs_shift_young", young), (v, fit, "headline", "max_abs_shift", anywhere),
                 (v, fit, "headline", "max_shift_over_half_width", share), (v, fit, "headline", "a_rel_shift", -0.01), (v, fit, "headline", "beta_shift", 0.002)]
    rows = [(v, f, s, n, overrides.get((v, f, s, n), x)) for v, f, s, n, x in rows]
    numbers(folder, "numbers_aging_month_bias.csv", rows, "aging_month_bias")
    rec = []
    for v in VERSIONS:
        for seed in (101, 102):
            rec += [(v, "exp_tau120", seed, "asserted", "tau", "", 120.5, 120, True), (v, "power_nu1", seed, "asserted", "nu", "", 1.0, 1, True),
                    (v, "step_joint", seed, "asserted", "beta", "", 1.3, 1.3, True)]
            for b in range(12):
                failed = recovery_failed and b in (0, 1, 9)
                rec.append((v, "step_joint", seed, "asserted", "bin", b, 0.30 if b == 8 else 1.0, 0.31 if b == 8 else 1.0, 0.29 if b == 8 else 1.0, not failed))
    rec = [row if len(row) == 10 else (*row[:8], "", row[8]) for row in rec]
    for v in VERSIONS:  # the ten calibration seeds of the planted power law: the spread of the error of nu between seeds
        rec += [(v, "power_nu1", seed, "calibration", "nu", "", 1 + nu_spread * (-1) ** seed, 1, "", "") for seed in range(1, 11)]
    write(folder, "aging_recovery.csv", rec, ("version", "setting", "seed", "role", "quantity", "bin", "estimate", "planted", "bin_average", "passed"))
    rows = [("", "", "", "n_nofitness_called", 4 if triggered else 0), ("", "", "", "n_nofitness_networks", 6),
            ("", "", "", "n_nofitness_undetermined", 2), ("", "", "", "verdict_triggered", int(triggered)),
            ("", "", "", "provisional", provisional_rule)]
    numbers(folder, "numbers_aging_rule.csv", rows, "aging_rule")
    rule = [(v, cell, seed, "M2", 0.5 if cell == "pop_aging" else 0.2) for v in VERSIONS for cell in ("pop_aging", "pop_fitness_aging") for seed in (1, 2)]
    write(folder, "aging_rule.csv", rule, ("version", "cell", "seed", "label", "phi"))
    fit = [(v, "pooled", k, 0.3, 0.05, 0.02, 0.001, phi_real, 0.07) for v in VERSIONS for k in FITS]
    write(folder, "aging_fitness.csv", fit, ("version", "group", "kernel_fit", "phi", "gain", "phi_null_max", "gain_null_max", "phi_plain", "gain_plain"))
    numbers(folder, "numbers_aging_spread.csv", [("", "", "", "n_seeds", 20)], "aging_spread")
    rows = [("", "", "", "n_comparisons", 27), ("", "", "", "n_hit", 9), ("", "", "", "n_miss", 18)]
    for v in VERSIONS:
        rows += [(v, "M3", "", "m3_without_fitness", v in m3_flagged), (v, "joint", "beta_joint", "outcome", 0), (v, "M3", "beta_joint", "outcome", -1)]
    numbers(folder, "numbers_aging_beta.csv", rows, "aging_beta")
    groups = []
    group_columns = ("version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a", "beta",
                     "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "left_out", "fit_note", "wide", "provisional")
    for v in VERSIONS:
        for g in BASES + (FAMILIES if families else ()):
            is_base = g in BASES
            for fit_name in FITS:
                groups.append((v, g, "base_25m" if is_base else "family", "5 bins", 1, fit_name, 0, "0-30d", 5.0, 3.0, 8.0, 100, 40, 0.1,
                               1.5 if fit_name == "joint" else 1.0, 1.0 if fit_name == "joint" else "", 2.0 if fit_name == "joint" else "",
                               777, 0.5, "" if is_base else 90, "" if is_base else 40, "google/gemma-2-9b" if g == "base:Gemma-2-9B" else "", "",
                               is_base or g in ("Mistral", "Gemma"), False))
    write(folder, "aging_groups.csv", groups, group_columns)
    numbers(folder, "numbers_aging_groups.csv", [("", "", "", "grid_min_hits", 100), ("", "", "", "grid_min_parents", 30)], "aging_groups")
    for v in VERSIONS:
        write(folder, f"params_{v}.csv", [(v, "pooled", "all", "headline", 1.0, 0.9, 1.1), (v, "Llama", "all", "headline", 1.06, 0.9, 1.2)],
              ("version", "group", "series", "fit", "beta", "beta_lo", "beta_hi"))
    if checks is not None:
        write(folder, "aging_checks.csv", [(v, "pooled", "sigma1", "joint", 6, "60-90d", 0.5, 0.4, 0.6, checks.get("provisional", False)) for v in VERSIONS]
              if checks.get("sigma1", True) else [(v, "pooled", "no_own_uploader", "joint", 6, "60-90d", 0.5, 0.4, 0.6, False) for v in VERSIONS],
              ("version", "group", "check", "fit", "bin", "age_bin", "value", "lo", "hi", "provisional"))
        rows = []
        for v in VERSIONS:
            for fit_name in FITS:
                removed = checks.get("removed", {}).get((v, fit_name), [])
                rows += [(v, fit_name, "headline", "claimed_span", checks.get("span", "from 90 days on")),
                         (v, fit_name, "headline", "claim_changed_bins", ""), (v, fit_name, "headline", "bins_removed", ";".join(str(b) for b in removed))]
        numbers(folder, "numbers_aging_checks.csv", rows, "aging_checks")
    return folder
