"""Fixture outputs for the checkpoint-2 pack tests (plan 06-10): Phase 5 and Phase 6 stage outputs with known values.

write_phase5(results_dir) writes the Phase 5 inputs of rq2_growth/checkpoint_pack.py in the layouts of the committed files (the
columns the pack reads, plus decoy rows with other series, fits and windows so that a wrong key is caught): numbers_kernel_families.csv,
numbers_kernel_fe.csv, numbers_kernel_official.csv, params_{version}.csv, kernel_families_tests.csv, kernel_official_tests.csv and the
four Phase 5 figures (tiny PNGs). It returns the values written as text, as a dict that the tests compare the rendered pack with.

write_phase6(results_dir, provisional=False, labels=None, seeds=None) writes the Phase 6 inputs in the layouts of the stage writers
(fitness_rule.csv, numbers_fitness_recovery.csv, fitness_{version}.csv, fitness_outside.csv, the null maxima of the upload-burst check in
numbers_fitness_null.csv, the matched-base rows in fitness_sensitivity.csv and fitness_sensitivity_outside.csv, the two notes the pack links
to and the three Phase 6 figures) and returns the values written the same way. labels is {version: (label, rule_cause)} for the pooled reading of fitness_{version}.csv; seeds is
(n_calib, test seed list) of the recovery numbers (default 3 and 11, 12, 15, a list that is not a range).

write_phase7(results_dir, triggered=False, provisional=False) writes numbers_aging_rule.csv in the layout of rq2_growth/aging_rule.py (plan
07-07): run-wide settings, per version and cell the label counts, and (a complete run only) the verdict rows. triggered chooses whether
one network without fitness was called fitness; it returns the values written as text.

The numbers are fixture numbers with many distinct digits, never real results.
"""
from pathlib import Path

import pandas as pd

VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
PHASE5_FIGURES = ("kernel_families_pi_k.png", "kernel_families_bases.png", "kernel_fe_beta.png", "kernel_official_pi_k.png")
PHASE6_FIGURES = ("fitness_eta_ccdf.png", "fitness_holdout.png", "fitness_outside_forest.png")
PHASE6_NOTES = ("fitness_groups.md", "fitness_sensitivity.md")  # linked by the pack, never read
BASE_FILES = ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv")
NUMBER_COLUMNS = ("stage", "version", "family", "series", "name", "value")
THRESHOLDS = ("phi", "gain", "kernel_beta", "fe_beta")
READINGS = ("pooled",) + FAMILIES
MEASURES = (("downloads_per_day", "primary"), ("downloads_30d", "secondary"), ("likes", "secondary"), ("log_params", "primary"),
            ("official", "control"))
ASSERTED_CELLS = (("M0", "M0"), ("M1", "M1"), ("fitness_only_lognormal", "fitness_only"), ("fitness_only_gamma2", "fitness_only"),
                  ("M2", "M2"))
LABEL_SET = ("M0", "M1", "fitness_only", "M2", "undetermined")
CAUSES = ("signals_disagree", "not_finite")
DEFAULT_LABELS = {"full": ("M1", ""), "no_swarm": ("undetermined", "signals_disagree"), "quant_collapsed": ("M2", "")}


def text(value):
    """The text a numbers file or a table writes for a value: 8 significant digits for floats, plain text otherwise."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return format(value, ".8g")
    return str(value)


def number(i, scale=1.0, shift=0.0):
    """A fixture value with many digits that differs for every index i: shift + scale * (1 + i * 0.0137 + i * i * 0.000391)."""
    return shift + scale * (1 + i * 0.0137 + i * i * 0.000391)


def write_numbers(folder, name, rows):
    """Write a numbers file (NUMBER_COLUMNS) with LF line ends and without an index; rows are (stage, version, family, series, name, value)."""
    frame = pd.DataFrame([tuple(text(v) for v in row) for row in rows], columns=list(NUMBER_COLUMNS))
    frame.to_csv(Path(folder) / name, index=False, lineterminator="\n", encoding="utf-8")


def write_table(folder, name, frame):
    frame.to_csv(Path(folder) / name, index=False, lineterminator="\n", encoding="utf-8")


def write_figures(folder, names):
    """Tiny PNG files written with matplotlib (Agg)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in names:
        fig, ax = plt.subplots(figsize=(1, 1))
        ax.plot([0, 1], [0, 1])
        fig.savefig(Path(folder) / name, dpi=20)
        plt.close(fig)


# ---------------------------------------------------------------- Phase 5
def write_phase5(results_dir):
    """Write the Phase 5 inputs into results_dir and return the values written (see the module docstring)."""
    folder = Path(results_dir)
    folder.mkdir(parents=True, exist_ok=True)
    values = {"kernel_families": {}, "params": {}, "bases_test": {}, "fe": {}, "official": {}, "qwen_official": {}, "official_test": {}}
    families_rows, fe_rows, official_rows = [], [], []
    for v, version in enumerate(VERSIONS):
        pooled = {"a": text(number(v, 0.1, 0.01)), "beta": text(number(v, 1.0, 0.003)), "beta_lo": text(number(v, 0.9, 0.0071)),
                  "beta_hi": text(number(v, 1.1, 0.0113))}
        values["kernel_families"][version] = pooled
        families_rows += [("kernel_families", version, "pooled", "all", name, value) for name, value in pooled.items()]
        families_rows += [("kernel_families", version, "pooled", "all", "n_nodes", 4000 + v),
                          ("kernel_families", version, "pooled", "community", "beta", text(number(v + 7, 5.0)))]  # decoys
        fe = {"pooled_beta": text(number(v + 1, 1.0, 0.0021)), "fe_beta": text(number(v + 2, 0.9, 0.0017)),
              "m2_pooled_beta_mean": text(number(v + 3, 1.3, 0.0031)), "m2_fe_beta_mean": text(number(v + 4, 0.95, 0.0019))}
        values["fe"][version] = fe
        fe_rows += [("kernel_fe", version, "pooled", "all", "pooled_beta", fe["pooled_beta"]),
                    ("kernel_fe", version, "pooled", "all", "fe_beta", fe["fe_beta"]),
                    ("kernel_fe", version, "M2", "all", "pooled_beta_mean", fe["m2_pooled_beta_mean"]),
                    ("kernel_fe", version, "M2", "all", "fe_beta_mean", fe["m2_fe_beta_mean"]),
                    ("kernel_fe", version, "M2", "community", "fe_beta_mean", text(number(v + 9, 3.0))),  # decoys
                    ("kernel_fe", version, "M1", "all", "fe_beta_mean", text(number(v + 8, 4.0)))]
        official = {}
        for s, series in enumerate(("official", "community")):
            official[series] = {"main_beta": text(number(v + s, 0.8 + 0.2 * s, 0.0043)), "main_beta_lo": text(number(v + s, 0.6 + 0.2 * s, 0.0029)),
                                "main_beta_hi": text(number(v + s, 1.0 + 0.2 * s, 0.0061))}
            official_rows += [("kernel_official", version, "pooled", series, name, value) for name, value in official[series].items()]
        values["official"][version] = official
        official_rows += [("kernel_official", version, "pooled", "all", "main_beta", text(number(v + 5, 7.0)))]  # decoy
        qwen = (17, 17, 9)[v]
        values["qwen_official"][version] = str(qwen)
        official_rows += [("kernel_official", version, "base:Qwen2.5-7B", "", "n_official_nodes", qwen),
                          ("kernel_official", version, "base:Mistral-7B", "", "n_official_nodes", 3)]
        params_rows, params = [], {}
        groups = [("pooled", "all", "headline", "family")] + [(f, "all", "headline", "family") for f in FAMILIES] + [
            (f"base:{b}", "all", "headline", "base_25m") for b in BASES]
        for g, (group, series, fit, window) in enumerate(groups):
            row = {"a": text(number(g + v, 0.2, 0.001)), "beta": text(number(g + v, 1.0, 0.0023)), "beta_lo": text(number(g + v, 0.7, 0.0037)),
                   "beta_hi": text(number(g + v, 1.4, 0.0047))}
            params[group] = row
            params_rows.append({"version": version, "group": group, "series": series, "fit": fit, "window": window, **row,
                                "is_primary": str(group == "pooled")})
            for dseries, dfit, dwindow in (("community", fit, window), (series, "all_k", window)) + (
                    (("all", "headline", "lifetime"),) if group.startswith("base:") else ()):  # decoy rows
                params_rows.append({"version": version, "group": group, "series": dseries, "fit": dfit, "window": dwindow,
                                    "a": text(number(g + 40, 9.0)), "beta": text(number(g + 41, 9.0)), "beta_lo": text(number(g + 42, 9.0)),
                                    "beta_hi": text(number(g + 43, 9.0)), "is_primary": "False"})
        values["params"][version] = params
        write_table(folder, f"params_{version}.csv", pd.DataFrame(params_rows))
    tests = []
    official_tests = []
    for v, version in enumerate(VERSIONS):
        verdict = ("no detected difference", "no detected difference", "differ")[v]
        p_adj = text(number(v, 0.3, 0.0013))
        values["bases_test"][version] = {"verdict": verdict, "p_adj": p_adj}
        tests += [{"version": version, "test": "bases_beta_equal", "series": "all", "window": "base_25m", "verdict": verdict, "p_adj": p_adj},
                  {"version": version, "test": "bases_beta_equal", "series": "all", "window": "lifetime", "verdict": "differ", "p_adj": "0.5"},
                  {"version": version, "test": "bases_a_equal", "series": "all", "window": "base_25m", "verdict": "differ", "p_adj": "0.6"}]
        verdict2 = ("differ", "differ", "no detected difference")[v]
        p2 = text(number(v, 0.02, 0.0007))
        values["official_test"][version] = {"verdict": verdict2, "p_adj": p2}
        official_tests += [{"version": version, "test": "official_vs_community_beta", "verdict": verdict2, "p_adj": p2},
                           {"version": version, "test": "official_vs_community_a", "verdict": "differ", "p_adj": "0.7"}]
    write_numbers(folder, "numbers_kernel_families.csv", families_rows)
    write_numbers(folder, "numbers_kernel_fe.csv", fe_rows)
    write_numbers(folder, "numbers_kernel_official.csv", official_rows)
    write_table(folder, "kernel_families_tests.csv", pd.DataFrame(tests))
    write_table(folder, "kernel_official_tests.csv", pd.DataFrame(official_tests))
    write_figures(folder, PHASE5_FIGURES)
    return values


# ---------------------------------------------------------------- Phase 6
def reason_text(label, cause, v):
    """A rule reason in the wording of rq2lib.fitness_rule.classify, with fixture numbers (the pack shows it verbatim)."""
    tests = (f"phi test {'yes' if label != 'M1' else 'no'}: phi {number(v, 0.3):.3g} vs T_phi {number(v, 0.02):.3g}; hold-out test "
             f"{'no' if label != 'M2' else 'yes'}: gain {number(v, 0.001):.3g} vs T_gain {number(v, 0.0001):.3g} and shuffle p95 {number(v, 0.003):.3g}")
    if cause == "signals_disagree":
        return f"signals disagree: {tests}; fitness and PA are not read (PA signals, information only: kernel_beta_lo {number(v, 0.9):.3g} vs T_kernel_beta 0.49)"
    if cause == "not_finite":
        return "gain_shuffle_p95 is not finite, fitness cannot be read"
    return f"fitness {'yes' if label == 'M2' else 'no'}: {tests}; PA yes: kernel_beta_lo {number(v, 0.9):.3g} vs T_kernel_beta 0.49"


def write_phase6(results_dir, provisional=False, labels=None, seeds=None):
    """Write the Phase 6 inputs into results_dir and return the values written (see the module docstring)."""
    from rq2lib import fitness_rule

    folder = Path(results_dir)
    folder.mkdir(parents=True, exist_ok=True)
    labels = {**DEFAULT_LABELS, **(labels or {})}
    n_calib, test_seeds = seeds if seeds is not None else (3, [11, 12, 15])
    flag = text(bool(provisional))
    values = {"labels": labels, "n_calib": str(n_calib), "test_seeds": ";".join(map(str, test_seeds)), "rule": {}, "matrix": {},
              "fitness": {}, "outside": {}, "burst_null": {}, "bases": {}, "bases_outside": {}, "provisional": flag}

    # fitness_rule.csv
    rows = []
    for v, version in enumerate(VERSIONS):
        values["rule"][version] = {}
        for t, threshold in enumerate(THRESHOLDS):
            entry = {"value": text(number(v + t, 0.05, 0.0003)), "lower_edge": text(number(v + t, 0.01, -0.0021)),
                     "upper_edge": text(number(v + t, 0.2, 0.0007)), "separated": text(not (version == "quant_collapsed" and threshold == "gain")),
                     "set_by": "null_edge" if threshold == "gain" else "midpoint"}
            values["rule"][version][threshold] = entry
            rows.append({"version": version, "rule_version": fitness_rule.RULE_VERSION, "threshold": threshold, **entry, "lower_classes": "M0;M1",
                         "upper_classes": "fitness_only;M2", "upper_share": "1", "n_lower": 30, "n_upper": 20, "cutoff": fitness_rule.CUTOFF,
                         "score": fitness_rule.SCORE, "statistics": ";".join(fitness_rule.STATISTICS), "min_hits": 10,
                         "calibration_seeds": n_calib, "test_seeds": len(test_seeds), "null_md5": "0" * 32, "provisional": flag})
    columns = ["version", "rule_version", "threshold", "value", "set_by", "lower_classes", "upper_classes", "lower_edge", "upper_edge",
               "upper_share", "separated", "n_lower", "n_upper", "cutoff", "score", "statistics", "min_hits", "calibration_seeds",
               "test_seeds", "null_md5", "provisional"]
    write_table(folder, "fitness_rule.csv", pd.DataFrame(rows)[columns])

    # numbers_fitness_recovery.csv: asserted cells on no_swarm, calibration fitness-only rows on every version
    numbers = [("fitness_recovery", "", "", "", "n_calib", n_calib), ("fitness_recovery", "", "", "", "test_seeds", values["test_seeds"]),
               ("fitness_recovery", "", "", "", "provisional", flag), ("fitness_recovery", "", "", "", "rule_version", fitness_rule.RULE_VERSION)]
    n = len(test_seeds)
    plan = {"M0": {"M0": n}, "M1": {"M1": n - 1, "undetermined": 1}, "fitness_only_lognormal": {"fitness_only": n},
            "fitness_only_gamma2": {"fitness_only": n - 1, "undetermined": 1}, "M2": {"M2": n - 1, "undetermined": 1}}
    for v, version in enumerate(VERSIONS):
        values["matrix"][version] = {}
        cells = [("fitness_only_lognormal", "calibration")] + ([(c, "asserted") for c, _ in ASSERTED_CELLS] if version == "no_swarm" else [])
        for c, (cell, role) in enumerate(cells):
            entry = {"kernel_beta_mean": text(number(v + c, 0.7, 0.0011)), "fe_at_bound_share": text(round(0.1 * (v + c + 1) % 1.0, 3)),
                     "n_seeds": str(n_calib if role == "calibration" else n)}
            if role == "asserted":
                counts = plan[cell]
                planted = dict(ASSERTED_CELLS)[cell]
                entry.update({f"n_label_{label}": str(counts.get(label, 0)) for label in LABEL_SET})
                entry.update({"n_passed": str(counts.get(planted, 0)), "n_undetermined": str(counts.get("undetermined", 0)),
                              "n_wrong": "0", "pass_mark_met": "True"})
            values["matrix"][version][(cell, role)] = entry
            numbers += [("fitness_recovery", version, cell, role, name, raw) for name, raw in entry.items()]
        numbers += [("fitness_recovery", version, "", "", f"threshold_{t}", values["rule"][version][t]["value"]) for t in THRESHOLDS]
    write_numbers(folder, "numbers_fitness_recovery.csv", numbers)

    # fitness_{version}.csv: pooled and four families, the pooled row carries the rule's label
    for v, version in enumerate(VERSIONS):
        label, cause = labels[version]
        rows = []
        values["fitness"][version] = {}
        for r, reading in enumerate(READINGS):
            held_out = reading != "Qwen"  # the Qwen reading has no held-out hit: its gain cells are empty
            entry = {"version": version, "reading": reading, "role": "pooled" if reading == "pooled" else "family",
                     "n_selected": str(1000 + 111 * r + v), "hit_share": text(number(r + v, 0.2, 0.0009)), "sd_log_eta": text(number(r + v, 0.5, 0.0013)),
                     "phi": text(number(r + v, 0.3, 0.0017)), "phi_null_p97_5": text(number(r + v, 0.1, 0.0019)),
                     "phi_null_max": text(number(r + v, 0.12, 0.0023)), "phi_rank_p": text(number(r + v, 0.04, 0.0003)),
                     "gain": text(number(r + v, 0.01, 0.0005)) if held_out else "", "gain_lo": text(number(r + v, 0.005, 0.0006)) if held_out else "",
                     "gain_hi": text(number(r + v, 0.02, 0.0007)) if held_out else "",
                     "gain_shuffle": text(number(r + v, 0.003, 0.0004)) if held_out else "",
                     "gain_shuffle_p95": text(number(r + v, 0.006, 0.0008)) if held_out else "", "n_shuffles": "200" if held_out else "0",
                     "gain_null_max": text(number(r + v, 0.0002, 0.0000003)) if held_out else "", "phi_dedupe": text(number(r + v, 0.4, 0.0021)),
                     "gain_dedupe": text(number(r + v, 0.015, 0.0009)) if held_out else "",
                     "label": label if reading == "pooled" else "", "rule_cause": cause if reading == "pooled" else "",
                     "rule_reason": reason_text(label, cause, v) if reading == "pooled" else "", "rule_version": fitness_rule.RULE_VERSION,
                     "provisional": flag}
            values["fitness"][version][reading] = entry
            rows.append(entry)
        write_table(folder, f"fitness_{version}.csv", pd.DataFrame(rows))

    # fitness_outside.csv: the headline set (shown) and the shrunk set (decoy)
    rows = []
    for v, version in enumerate(VERSIONS):
        values["outside"][version] = {}
        for m, (measure, role) in enumerate(MEASURES):
            entry = {"role": role, "n": str(2000 + 10 * m + v), "rho": text(number(m + v, 0.1, -0.05)), "rho_lo": text(number(m + v, 0.05, -0.08)),
                     "rho_hi": text(number(m + v, 0.15, -0.02))}
            values["outside"][version][measure] = entry
            for s, name in enumerate(("headline", "shrunk_all_parents")):
                shown = entry if s == 0 else {"role": role, "n": "99", "rho": text(number(m + v + 20, 0.9)), "rho_lo": text(number(m + v + 21, 0.9)),
                                              "rho_hi": text(number(m + v + 22, 0.9))}
                rows.append({"version": version, "set": name, "measure": measure, **shown, "n_dropped": "0", "rho_unadjusted": "0.5",
                             "reps": "20", "provisional": flag})
    write_table(folder, "fitness_outside.csv", pd.DataFrame(rows))
    write_null_numbers(folder, values, flag)
    write_bases(folder, values, flag)
    for name in PHASE6_NOTES:
        (folder / name).write_text("# fixture note\n", encoding="utf-8")
    write_figures(folder, PHASE6_FIGURES)
    return values


def write_null_numbers(folder, values, flag="False"):
    """numbers_fitness_null.csv: the pooled null maxima of the deduplicated phi and gain (shown), with a family row and other names as decoys."""
    rows = [("fitness_null", "", "", "", "provisional", flag)]
    for v, version in enumerate(VERSIONS):
        entry = {"phi_dedupe_max": text(number(v, 0.013, 0.00017)), "gain_dedupe_max": text(number(v, 0.0071, 0.00019))}
        values["burst_null"][version] = entry
        rows += [("fitness_null", version, "pooled", "", name, raw) for name, raw in entry.items()]
        rows += [("fitness_null", version, "pooled", "", "phi_max", text(number(v + 30, 3.0))),  # decoys
                 ("fitness_null", version, "Llama", "", "phi_dedupe_max", text(number(v + 31, 3.0)))]
    write_numbers(folder, "numbers_fitness_null.csv", rows)


def write_bases(folder, values, flag="False"):
    """The matched-base rows: fitness_sensitivity.csv (run primary shown) and fitness_sensitivity_outside.csv (set headline shown)."""
    rows, outside = [], []
    for v, version in enumerate(VERSIONS):
        values["bases"][version], values["bases_outside"][version] = {}, {}
        for b, base in enumerate(BASES):
            entry = {"n_selected": str(40 + 13 * b + v), "hit_share": text(number(b + v, 0.6, 0.0007)), "sd_log_eta": text(number(b + v, 0.31, 0.0009)),
                     "phi": text(number(b + v, 0.051, 0.0004)), "gain": text(number(b + v, 0.031, 0.0006)), "gain_lo": text(number(b + v, -0.021, 0.0003)),
                     "gain_hi": text(number(b + v, 0.081, 0.0005)), "gain_shuffle_p95": text(number(b + v, 0.0031, 0.0002)), "n_shuffles": "200"}
            values["bases"][version][base] = entry
            rows.append({"version": version, "reading": f"base:{base}", "role": "base", "run": "primary", **entry, "provisional": flag})
            rows.append({"version": version, "reading": f"base:{base}", "role": "base", "run": "all_k", **{k: "77" for k in entry},  # decoy
                         "provisional": flag})
            values["bases_outside"][version][base] = {}
            for m, (measure, role) in enumerate(MEASURES):
                shown = {"n": str(50 + 7 * b + m + v), "rho": text(number(b + m + v, 0.41, -0.03)), "rho_lo": text(number(b + m + v, 0.21, -0.04)),
                         "rho_hi": text(number(b + m + v, 0.61, -0.01))}
                values["bases_outside"][version][base][measure] = shown
                for name in ("headline", "shrunk_all_parents"):
                    cells = shown if name == "headline" else {"n": "88", "rho": "0.88", "rho_lo": "0.87", "rho_hi": "0.89"}
                    outside.append({"version": version, "base": base, "set": name, "measure": measure, "role": role, **cells, "provisional": flag})
    write_table(folder, "fitness_sensitivity.csv", pd.DataFrame(rows))
    write_table(folder, "fitness_sensitivity_outside.csv", pd.DataFrame(outside))


# ---------------------------------------------------------------- Phase 7 (plan 07-07)
AGING_CELLS = ("pop_aging", "pop_fitness_aging")
AGING_PLAN = {  # (cell, version) -> label counts of the 10 networks; the no-fitness cell is called fitness only when triggered
    False: {("pop_aging", "full"): {"M1": 8, "M0": 1, "undetermined": 1}, ("pop_aging", "no_swarm"): {"M1": 7, "M0": 1, "undetermined": 2},
            ("pop_aging", "quant_collapsed"): {"M1": 10}, ("pop_fitness_aging", "full"): {"M2": 7, "undetermined": 3},
            ("pop_fitness_aging", "no_swarm"): {"M2": 8, "fitness_only": 1, "undetermined": 1},
            ("pop_fitness_aging", "quant_collapsed"): {"M2": 6, "M1": 1, "undetermined": 3}},
    True: {("pop_aging", "full"): {"M1": 9, "undetermined": 1}, ("pop_aging", "no_swarm"): {"M1": 6, "M2": 1, "M0": 1, "undetermined": 2},
           ("pop_aging", "quant_collapsed"): {"M1": 7, "fitness_only": 2, "M0": 1},
           ("pop_fitness_aging", "full"): {"M2": 7, "undetermined": 3}, ("pop_fitness_aging", "no_swarm"): {"M2": 8, "undetermined": 2},
           ("pop_fitness_aging", "quant_collapsed"): {"M2": 6, "M1": 1, "undetermined": 3}}}
CALLED = ("M2", "fitness_only")


def write_phase7(results_dir, triggered=False, provisional=False):
    """Write numbers_aging_rule.csv into results_dir and return the values written (see the module docstring)."""
    from rq2lib import fitness_rule

    folder = Path(results_dir)
    folder.mkdir(parents=True, exist_ok=True)
    flag = text(bool(provisional))
    values = {"triggered": bool(triggered), "provisional": flag, "cells": {}, "n_seeds": "10"}
    rows = [("aging_rule", "", "", "", "n_seeds", 10), ("aging_rule", "", "", "", "seed_first", 401), ("aging_rule", "", "", "", "seed_last", 410),
            ("aging_rule", "", "", "", "n_reps", 200), ("aging_rule", "", "", "", "n_shuffles", 200),
            ("aging_rule", "", "", "", "provisional", flag), ("aging_rule", "", "", "", "rule_version", fitness_rule.RULE_VERSION)]
    totals = {"n_networks": 0, "n_called": 0, "n_undetermined": 0}
    for (cell, version), counts in AGING_PLAN[bool(triggered)].items():
        entry = {"n_networks": str(sum(counts.values())), "n_undetermined": str(counts.get("undetermined", 0)),
                 "n_called_fitness": str(sum(n for label, n in counts.items() if label in CALLED)),
                 **{f"n_label_{label}": str(counts.get(label, 0)) for label in ("M0", "M1", "fitness_only", "M2")}}
        values["cells"][(cell, version)] = entry
        rows += [("aging_rule", version, cell, "", name, raw) for name, raw in entry.items()]
        if cell == "pop_aging":
            totals["n_networks"] += int(entry["n_networks"])
            totals["n_called"] += int(entry["n_called_fitness"])
            totals["n_undetermined"] += int(entry["n_undetermined"])
    values["totals"] = {k: str(v) for k, v in totals.items()}
    if not provisional:  # only a complete run decides the sentence
        rows += [("aging_rule", "", "", "", "verdict_triggered", int(bool(totals["n_called"]))),
                 ("aging_rule", "", "", "", "n_nofitness_networks", totals["n_networks"]),
                 ("aging_rule", "", "", "", "n_nofitness_called", totals["n_called"]),
                 ("aging_rule", "", "", "", "n_nofitness_undetermined", totals["n_undetermined"])]
    write_numbers(folder, "numbers_aging_rule.csv", rows)
    return values
