"""Fixture outputs for the checkpoint-2 pack tests (plan 06-10): Phase 5 and Phase 6 stage outputs with known values.

write_phase5(results_dir) writes the Phase 5 inputs of rq2_growth/checkpoint_pack.py in the layouts of the committed files (the
columns the pack reads, plus decoy rows with other series, fits and windows so that a wrong key is caught): numbers_kernel_families.csv,
numbers_kernel_fe.csv, numbers_kernel_official.csv, params_{version}.csv, kernel_families_tests.csv, kernel_official_tests.csv and the
four Phase 5 figures (tiny PNGs). It returns the values written as text, as a dict that the tests compare the rendered pack with.

write_phase6(results_dir, provisional=False, labels=None, seeds=None) writes the Phase 6 inputs in the layouts of the stage writers
(fitness_rule.csv, numbers_fitness_recovery.csv, fitness_{version}.csv, fitness_outside.csv and the three Phase 6 figures) and returns
the values written the same way. labels is {version: (label, rule_cause)} for the pooled reading of fitness_{version}.csv; seeds is
(n_calib, test seed list) of the recovery numbers (default 3 and 11, 12, 15, a list that is not a range).

The numbers are fixture numbers with many distinct digits, never real results.
"""
from pathlib import Path

import pandas as pd

VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
PHASE5_FIGURES = ("kernel_families_pi_k.png", "kernel_families_bases.png", "kernel_fe_beta.png", "kernel_official_pi_k.png")
PHASE6_FIGURES = ("fitness_eta_ccdf.png", "fitness_holdout.png", "fitness_outside_forest.png")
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
