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

The order of STEPS is the run order. The times are copied, not measured again.
"""
from collections import namedtuple

import load

Step = namedtuple("Step", "name script args minutes kept needs writes")


def total_minutes(steps, include_kept=True):
    """The recorded minutes of these steps together; a step without a recorded time counts as 0.

    include_kept=False leaves out the steps whose simulated networks can still be in data/.cache.
    """
    return sum(step.minutes or 0 for step in steps if include_kept or not step.kept)


def written_by(step):
    """The names of the files a step writes, with {version} filled in for the three versions."""
    return tuple(name.format(version=version) for name in step.writes
                 for version in (load.VERSIONS if "{version}" in name else (None,)))


def _workers(n):
    return ("--max-workers", str(n))


STEPS = (
    Step("kernel_families", "kernel_families.py", _workers(6), 14, False, (),
         ("params_{version}.csv", "kernel_families_bins_{version}.csv", "kernel_families_diag_{version}.csv",
          "numbers_kernel_families.csv", "kernel_families_pi_k.png", "kernel_families_tests.csv", "kernel_families_bases.png",
          "kernel_families.md")),
    Step("kernel_recovery", "kernel_recovery.py", _workers(8), 3, False, (),
         ("kernel_recovery.csv", "kernel_recovery_tolerances.csv", "numbers_kernel_recovery.csv", "kernel_recovery.md")),
    Step("kernel_official", "kernel_official.py", _workers(3), 24, False, (),
         ("kernel_official_{version}.csv", "kernel_official_tests.csv", "kernel_official_pi_k.png", "numbers_kernel_official.csv",
          "kernel_official.md")),
    Step("kernel_age", "kernel_age.py", _workers(6), 9, False, (),
         ("kernel_age_fits_{version}.csv", "kernel_age_table_{version}.csv", "kernel_age_pi_k.png", "numbers_kernel_age.csv",
          "kernel_age.md")),
    Step("kernel_fe", "kernel_fe.py", _workers(8), 57, False, (),
         ("kernel_fe.csv", "kernel_fe_sim.csv", "kernel_fe_beta.png", "numbers_kernel_fe.csv", "kernel_fe.md")),
    Step("kernel_sensitivity", "kernel_sensitivity.py", _workers(8), 17, False, ("kernel_families",),
         ("kernel_sensitivity.csv", "kernel_sensitivity_start_of_month.png", "kernel_sensitivity_beta.png",
          "numbers_kernel_sensitivity.csv", "kernel_sensitivity.md")),
)
