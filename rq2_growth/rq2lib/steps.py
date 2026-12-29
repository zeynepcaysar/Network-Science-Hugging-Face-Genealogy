"""The one list of the RQ2 steps: which script makes which results, in which order, with which arguments and how long it took.

rq2_growth/run_all.py runs this list and tests/test_run_all.py holds it against the README, so the order is written down once.

A Step has:
    name     the name the runner takes (--only, --from); a script that is run twice gives two steps with two names
    script   the file in rq2_growth/
    args     its arguments, as in the README
    minutes  the recorded run time of the committed run (README and stage docstrings), None where none is recorded
    kept     True when the networks it simulates stay in data/.cache, so that a second run only reads them
    needs    the names of the steps whose results it reads; every one of them stands earlier in STEPS
    writes   the files it writes in results/rq2/; {version} stands for each of the three network versions

The order of STEPS is the run order. The times are copied, not measured again. NOT_RUN names the scripts of rq2_growth/ that
are in no step. ladder_fixed_beta.py and ladder_table.py stand in two steps: ladder_step.py reads the file that the first one
writes, and the note of the second one takes a paragraph from a stage that runs after it.

The same list says which script is behind each committed file of results/rq2/: owner_of(file) and outputs_of(script), held
against the files at HEAD by tests/test_results_owned.py. A file is in the outputs of one script or in BY_HAND.
"""
from collections import namedtuple

import load

Step = namedtuple("Step", "name script args minutes kept needs writes")


def total_minutes(steps, include_kept=True):
    """The recorded minutes of these steps together; a step without a recorded time counts as 0.

    include_kept=False leaves out the steps whose simulated networks can still be in data/.cache.
    """
    return sum(step.minutes or 0 for step in steps if include_kept or not step.kept)


def _expanded(names):
    """The names with {version} filled in for the three versions, each name once, in the order given."""
    return tuple(dict.fromkeys(name.format(version=version) for name in names
                               for version in (load.VERSIONS if "{version}" in name else (None,))))


def written_by(step):
    """The names of the files a step writes, with {version} filled in for the three versions."""
    return _expanded(step.writes)


def outputs_of(script):
    """The files of results/rq2/ that a script writes, over all its steps; KeyError for a script that is not in the lists."""
    return _expanded(OUTPUTS[script])


def owner_of(file):
    """The script behind a file name of results/rq2/, or the BY_HAND text; KeyError for a name that neither has."""
    if file in BY_HAND:
        return BY_HAND[file]
    for script in OUTPUTS:
        if file in outputs_of(script):
            return script
    raise KeyError(f"no script of rq2_growth/ writes {file}")


def _workers(n):
    return ("--max-workers", str(n))


# every kernel and later stage needs the official list; the families stage writes the params files that the fits after it read
_OFFICIAL = ("official_check",)
_FITNESS = ("kernel_families", "fitness")
_AGING = ("kernel_families", "fitness", "aging")
_SPREADS = ("aging", "aging_spread", "aging_groups", "aging_spread_families")   # what the growth model reads of the aging block
_GROWN = ("ladder_step", "ladder_fixed_beta")

STEPS = (
    # ------------------------------------------------ checks of the frozen tables, pilot and simulator
    Step("official_check", "freeze_official.py", ("--check",), None, False, (), ()),
    Step("outside_check", "build_outside_measures.py", ("--check",), None, False, _OFFICIAL, ()),
    Step("outside_report", "build_outside_measures.py", ("--report",), None, False, ("outside_check",),
         ("outside_coverage_{version}.csv", "outside_size_regex_check_full.csv", "outside_size_regex_worst_full.csv",
          "outside_children_check_full.csv", "numbers_outside.csv")),
    Step("pilot_qwen", "pilot_qwen.py", (), None, False, _OFFICIAL,
         ("pilot_qwen_pi_k.png", "pilot_qwen_bins.csv", "pilot_qwen_params.csv", "numbers_pilot_qwen.csv", "pilot_qwen.md")),
    Step("sim_convergence", "sim_convergence.py", (), 72, False, (),
         ("sim_convergence.csv", "numbers_sim_convergence.csv", "sim_convergence_timing.csv")),

    # ------------------------------------------------ attachment kernel
    Step("kernel_families", "kernel_families.py", _workers(6), 14, False, _OFFICIAL,
         ("params_{version}.csv", "kernel_families_bins_{version}.csv", "kernel_families_diag_{version}.csv",
          "numbers_kernel_families.csv", "kernel_families_pi_k.png", "kernel_families_tests.csv", "kernel_families_bases.png",
          "kernel_families.md")),
    Step("kernel_recovery", "kernel_recovery.py", _workers(8), 3, False, _OFFICIAL,
         ("kernel_recovery.csv", "kernel_recovery_tolerances.csv", "numbers_kernel_recovery.csv", "kernel_recovery.md")),
    Step("kernel_official", "kernel_official.py", _workers(3), 24, False, _OFFICIAL,
         ("kernel_official_{version}.csv", "kernel_official_tests.csv", "kernel_official_pi_k.png", "numbers_kernel_official.csv",
          "kernel_official.md")),
    Step("kernel_age", "kernel_age.py", _workers(6), 9, False, _OFFICIAL,
         ("kernel_age_fits_{version}.csv", "kernel_age_table_{version}.csv", "kernel_age_pi_k.png", "numbers_kernel_age.csv",
          "kernel_age.md")),
    Step("kernel_fe", "kernel_fe.py", _workers(8), 57, False, _OFFICIAL,
         ("kernel_fe.csv", "kernel_fe_sim.csv", "kernel_fe_beta.png", "numbers_kernel_fe.csv", "kernel_fe.md")),
    Step("kernel_sensitivity", "kernel_sensitivity.py", _workers(8), 17, False, ("official_check", "kernel_families"),
         ("kernel_sensitivity.csv", "kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png",
          "numbers_kernel_sensitivity.csv", "kernel_sensitivity.md")),

    # ------------------------------------------------ fitness
    Step("groups_check", "freeze_groups.py", ("--check",), None, False, ("official_check", "outside_check", "kernel_families"), ()),
    Step("fitness_null", "fitness_null.py", _workers(8), 4, False, ("kernel_families",),
         ("fitness_null.csv", "fitness_null_ccdf.csv", "numbers_fitness_null.csv", "fitness_null.md")),
    Step("fitness_recovery", "fitness_recovery.py", _workers(12), 41, False, ("kernel_families", "fitness_null"),
         ("fitness_recovery.csv", "fitness_rule.csv", "numbers_fitness_recovery.csv", "fitness_recovery.md")),
    Step("fitness", "fitness.py", _workers(3), 3.4, False, ("kernel_families", "groups_check", "fitness_null", "fitness_recovery"),
         ("fitness_{version}.csv", "fitness_nodes_{version}.csv", "fitness_cohorts_{version}.csv", "fitness_params_{version}.csv",
          "numbers_fitness.csv", "fitness.md", "fitness_eta_ccdf.png", "fitness_holdout.png")),
    Step("fitness_outside", "fitness_outside.py", _workers(3), 2.2, False,
         ("official_check", "outside_check", "kernel_families", "groups_check", "fitness_null", "fitness_recovery"),
         ("fitness_outside.csv", "numbers_fitness_outside.csv", "fitness_outside.md", "fitness_outside_forest.png")),
    Step("fitness_groups", "fitness_groups.py", _workers(3), 0.9, False,
         ("kernel_families", "groups_check", "fitness_null", "fitness_recovery", "fitness"),
         ("fitness_groups.csv", "numbers_fitness_groups.csv", "fitness_groups.md", "fitness_groups.png", "fitness_groups_bases.png")),
    Step("fitness_sensitivity", "fitness_sensitivity.py", _workers(3), 2, False,
         ("official_check", "outside_check", "kernel_families", "groups_check", "fitness_null", "fitness_recovery", "fitness"),
         ("fitness_sensitivity.csv", "fitness_sensitivity_outside.csv", "numbers_fitness_sensitivity.csv",
          "fitness_sensitivity.md", "fitness_sensitivity.png")),

    # ------------------------------------------------ aging, hubs, releases, unsloth
    Step("aging", "aging.py", _workers(8), 13, False, _FITNESS,
         ("aging_params_{version}.csv", "aging_curve.csv", "aging_controls.csv", "aging_parametric.csv", "numbers_aging.csv",
          "aging_curve.png")),
    Step("aging_month_bias", "aging_month_bias.py", _workers(3), 0.5, False, _AGING,
         ("aging_month_bias.csv", "numbers_aging_month_bias.csv")),
    Step("aging_recovery", "aging_recovery.py", _workers(10), 289, False, (*_AGING, "aging_month_bias"),
         ("aging_recovery.csv", "aging_recovery_tolerances.csv", "numbers_aging_recovery.csv", "aging_recovery.md")),
    Step("aging_spread", "aging_spread.py", _workers(8), 11, False, (*_AGING, "aging_recovery"),
         ("aging_fitness.csv", "aging_spread_null.csv", "numbers_aging_spread.csv", "aging_spread.md")),
    Step("aging_rule", "aging_rule.py", _workers(6), 23, False, (*_AGING, "fitness_recovery", "aging_recovery", "aging_spread"),
         ("aging_rule.csv", "numbers_aging_rule.csv", "aging_rule.md")),
    Step("aging_beta", "aging_beta.py", _workers(8), 6, False, ("kernel_age", *_AGING, "aging_recovery", "aging_spread"),
         ("aging_beta.csv", "numbers_aging_beta.csv", "aging_beta.md")),
    Step("aging_groups", "aging_groups.py", _workers(3), 4, False, (*_AGING, "aging_recovery"),
         ("aging_groups.csv", "numbers_aging_groups.csv", "aging_groups.png")),
    Step("aging_spread_families", "aging_spread.py", ("--families", "--max-workers", "3"), 7, False,
         (*_AGING, "aging_spread", "aging_groups"),
         ("aging_spread_families.csv", "numbers_aging_spread_families.csv", "aging_spread_families.md")),
    Step("aging_checks", "aging_checks.py", _workers(8), 4, False, (*_AGING, "aging_groups"),
         ("aging_checks.csv", "numbers_aging_checks.csv", "aging_checks.md")),
    Step("hubs", "hubs.py", _workers(8), 3, False, _FITNESS,
         ("hub_turnover.csv", "hub_top20.csv", "numbers_hubs.csv", "hub_turnover.png", "hubs.md")),
    Step("first_movers", "first_movers.py", _workers(8), 2, False, _FITNESS,
         ("hub_young.csv", "hub_first_movers.csv", "hub_trajectories.csv", "hub_bases.csv", "numbers_first_movers.csv",
          "hub_young.png", "hub_first_movers.png", "hub_trajectories.png", "first_movers.md")),
    Step("hub_families", "hub_families.py", (), 4, False, (*_FITNESS, "hubs", "first_movers"),
         ("hub_families.csv", "numbers_hub_families.csv", "hub_families.md")),
    Step("releases", "releases.py", _workers(3), 1, False, ("official_check", *_AGING, "aging_recovery"),
         ("release_generations.csv", "release_shares.csv", "numbers_releases.csv", "releases.png", "releases.md")),
    Step("release_small", "releases.py", ("--set", "small", "--max-workers", "3"), 1, False,
         ("official_check", *_AGING, "aging_recovery"),
         ("release_small_shares.csv", "numbers_release_small.csv", "release_small.png", "release_small.md")),
    Step("unsloth", "unsloth.py", (), 0.25, False, _FITNESS,
         ("unsloth_top20.csv", "numbers_unsloth.csv", "unsloth_top20.png", "unsloth.md")),
    Step("unsloth_mirrors", "unsloth.py", ("--mirrors",), 0.15, False, ("official_check", *_FITNESS),
         ("unsloth_mirrors.csv", "unsloth_mirrors.md")),
    Step("aging_note", "aging.py", ("--note",), None, False,
         (*_AGING, "aging_month_bias", "aging_recovery", "aging_spread", "aging_rule", "aging_beta", "aging_groups",
          "aging_spread_families", "aging_checks"),
         ("aging.md",)),
    # ladder_step.py takes the M1 and M2 rows of ladder_params.csv, so this has to be written once before it runs
    Step("ladder_fixed_beta", "ladder_fixed_beta.py", _workers(3), 0.25, False, _FITNESS,
         ("ladder_params.csv", "numbers_ladder_fixed_beta.csv")),

    # ------------------------------------------------ growth model, forecast, limits
    Step("ladder_step", "ladder_step.py", _workers(20), 210, True, (*_FITNESS, *_SPREADS, "ladder_fixed_beta"),
         ("ladder_step.csv", "numbers_ladder_step.csv", "ladder_step.md")),
    Step("ladder_fixed_beta_again", "ladder_fixed_beta.py", _workers(3), 0.25, False, (*_FITNESS, *_SPREADS),
         ("ladder_params.csv", "numbers_ladder_fixed_beta.csv")),
    Step("ladder_run", "ladder_run.py", _workers(20), 66, True, (*_FITNESS, *_SPREADS, *_GROWN),
         ("ladder_networks.csv", "numbers_ladder_run.csv")),
    Step("ladder_table", "ladder_table.py", (), 1, False, (*_SPREADS, "ladder_run"),
         ("ladder_table.csv", "ladder_shape.csv", "numbers_ladder_table.csv", "ladder_table.md", "ladder_stats.png",
          "ladder_ccdf.png")),
    Step("family_holdout", "family_holdout.py", _workers(20), 10, True, (*_FITNESS, *_SPREADS, *_GROWN),
         ("family_holdout_params.csv", "family_holdout_networks.csv", "family_holdout.csv", "numbers_family_holdout.csv",
          "family_holdout.md", "family_holdout.png")),
    Step("forecast_check", "forecast_check.py", _workers(20), 51, True, (*_FITNESS, *_SPREADS, *_GROWN),
         ("forecast_check.csv", "numbers_forecast_check.csv", "forecast_check.md")),
    Step("forecast", "forecast.py", _workers(20), 45, True, (*_FITNESS, *_SPREADS, "ladder_step", "forecast_check"),
         ("forecast_params.csv", "forecast_networks.csv", "forecast.csv", "numbers_forecast.csv", "forecast.md", "forecast.png")),
    Step("alpha_diag", "alpha_diag.py", _workers(20), 12, True, (*_FITNESS, *_SPREADS, *_GROWN, "ladder_run"),
         ("alpha_diag.csv", "numbers_alpha_diag.csv", "alpha_diag.md", "alpha_diag.png")),
    Step("condensation", "condensation.py", (), 1, False, (*_FITNESS, *_SPREADS, "ladder_step", "ladder_run"),
         ("condensation.csv", "numbers_condensation.csv", "condensation.md", "condensation.png")),
    Step("prior_work", "prior_work.py", (), 1, False, _SPREADS,
         ("prior_work.csv", "numbers_prior_work.csv", "prior_work.md")),
    Step("family_holdout_others", "family_holdout.py",
         ("--versions", "full", "quant_collapsed", "--max-workers", "20"), 20, True,
         (*_SPREADS, "family_holdout", "forecast_check"),
         ("family_holdout_params.csv", "family_holdout_networks.csv", "family_holdout.csv", "numbers_family_holdout.csv",
          "family_holdout.md", "family_holdout.png")),
    # the second run of ladder_table.py: its note takes a paragraph from the files of forecast_check.py
    Step("ladder_table_again", "ladder_table.py", (), 1, False,
         (*_SPREADS, "ladder_step", "ladder_run", "forecast_check", "family_holdout_others"),
         ("ladder_table.csv", "ladder_shape.csv", "numbers_ladder_table.csv", "ladder_table.md", "ladder_stats.png",
          "ladder_ccdf.png")),

    # ------------------------------------------------ what the results say: reads committed tables only
    Step("robustness", "robustness.py", (), 0.03, False,
         ("kernel_families", "kernel_age", "kernel_official", "fitness_recovery", "fitness", "fitness_outside",
          "fitness_sensitivity", "aging", "aging_rule", "aging_groups", "hubs", "first_movers", "hub_families",
          "ladder_table_again", "family_holdout_others", "forecast_check", "forecast", "alpha_diag", "prior_work"),
         ("robustness.csv", "numbers_robustness.csv", "robustness.md")),
    Step("findings", "findings.py", (), 0.03, False,
         ("pilot_qwen", "kernel_families", "kernel_official", "kernel_recovery", "kernel_age", "kernel_fe", "kernel_sensitivity",
          "fitness_recovery", "fitness", "fitness_outside", "aging", "aging_month_bias", "aging_recovery", "aging_spread",
          "aging_rule", "aging_beta", "hubs", "first_movers", "releases", "unsloth", "aging_note", "forecast_check", "forecast",
          "alpha_diag", "condensation", "prior_work", "family_holdout_others", "ladder_table_again"),
         ("findings.md", "numbers_findings.csv")),
)

NOT_RUN = {   # the scripts of rq2_growth/ that are in no step, and why
    "freeze_before_correction.py": "copied old scores out of one commit; run once",
    "checkpoint_pack.py": "writes a dated note of 14 December 2026",
}

_NOT_RUN_OUTPUTS = {"freeze_before_correction.py": ("before_correction.csv",),
                    "checkpoint_pack.py": ("checkpoint2.md", "checkpoint2_sources.md")}

# script -> the files it writes in results/rq2/ ({version}: each of the three), over all its steps and for the scripts of NOT_RUN
OUTPUTS = {script: tuple(dict.fromkeys(name for step in STEPS if step.script == script for name in step.writes))
           for script in dict.fromkeys(step.script for step in STEPS)}
OUTPUTS.update({script: _NOT_RUN_OUTPUTS.get(script, ()) for script in NOT_RUN})

BY_HAND = {   # the files that no script writes
    "checkpoint2_qa.md": "written by hand: the questions and answers for the checkpoint session of 14 December 2026",
}

NUMBERS_EXCEPTIONS = {   # the scripts that do not have exactly one numbers file, numbers_<script>.csv
    "freeze_official.py": "no numbers file: a one-shot freeze, it writes the official list to rq2_growth/external/",
    "freeze_groups.py": "no numbers file: a one-shot freeze, it writes the groups table to rq2_growth/external/",
    "freeze_before_correction.py": "no numbers file: a one-shot copy of old scores into before_correction.csv",
    "checkpoint_pack.py": "no numbers file: a dated note put together from the numbers of other stages",
    "build_outside_measures.py": "its numbers file is numbers_outside.csv, named after the stage and not the script",
    "aging_spread.py": "two numbers files: --families writes numbers_aging_spread_families.csv",
    "releases.py": "two numbers files: --set small writes numbers_release_small.csv",
}
