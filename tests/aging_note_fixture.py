"""Hand-made input files of the aging note (plan 07-13): the tables of results/rq2/ that `aging.py --note` reads, with the columns it
reads and a few rows of round numbers, so a test can say what the note must contain without the real results.

    make_results(folder, recovery_failed=True, m3_flagged=(), changed=None, families=True, checks=None, interval_gap=False,
                 provisional_rule=False, triggered=True, phi_real=0.04)

triggered: False writes a rule verdict that was not triggered (no no-fitness network called fitness); phi_real is the plain phi of the
real network in aging_fitness.csv (0.04 is far below the simulated means 0.5 and 0.2; 0.15 is not). changed: {(version, fit): [bins]}
for claim_changed_bins; checks: None (no aging_checks.csv) or a dict with the claimed span, the bins the fifth control removed and
the provisional flag. interval_gap puts the real upper limit of the claimed bin 8 of quant_collapsed
above the lowest control, so the note has a bin that is claimed by its point value only.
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
                 provisional_rule=False, triggered=True, phi_real=0.04):
    folder = Path(folder)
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
    rows += [("no_swarm", "pooled", "power_nu1", "bin_default_abs_error", 0.25), ("no_swarm", "pooled", "power_nu1", "bin_half_abs_error", 0.065),
             ("no_swarm", "pooled", "step_beta1", "bin_default_abs_error", 0.9), ("no_swarm", "pooled", "step_beta1", "bin_half_abs_error", 0.6)]
    numbers(folder, "numbers_aging_recovery.csv", rows, "aging_recovery")
    rec = []
    for v in VERSIONS:
        for seed in (101, 102):
            rec += [(v, "exp_tau120", seed, "asserted", "tau", "", 120.5, 120, True), (v, "power_nu1", seed, "asserted", "nu", "", 1.0, 1, True),
                    (v, "step_joint", seed, "asserted", "beta", "", 1.3, 1.3, True)]
            for b in range(12):
                failed = recovery_failed and b in (0, 1, 9)
                rec.append((v, "step_joint", seed, "asserted", "bin", b, 0.30 if b == 8 else 1.0, 0.31 if b == 8 else 1.0, not failed))
    write(folder, "aging_recovery.csv", rec, ("version", "setting", "seed", "role", "quantity", "bin", "estimate", "planted", "passed"))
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
