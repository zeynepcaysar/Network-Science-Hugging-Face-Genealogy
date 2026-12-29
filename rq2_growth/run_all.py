"""RQ2: the chain of result scripts in run order, from one command.

Run:   python rq2_growth/run_all.py --list          every step with its recorded run time; starts nothing
       python rq2_growth/run_all.py                 the whole chain; prints it first and asks before it starts
       python rq2_growth/run_all.py --only NAME     one step
       python rq2_growth/run_all.py --from NAME     that step and all after it, for example to go on after a failure
       --yes                                        start a long selection without the question
Input: the step list rq2lib/steps.py. The steps read the frozen data in data/ (HFG_DATA replaces it) and the frozen tables in
       rq2_growth/external/; the runner passes the environment on to them and reads no data itself.
Steps: (1) Choose the steps and print them with their recorded run times, the expected total and the results folder. (2) Check that
       the files of the steps that are needed but not chosen are there. (3) Ask for the word run when the chosen steps have more
       than CONFIRM_ABOVE_MIN = 30 recorded minutes; without a terminal such a selection needs --yes. (4) Run the steps one after
       another, never two at a time, each as its own process, and stop at the first one that ends with a non-zero code.
Output: what the steps write, in results/rq2/ (HFG_RESULTS replaces results/). A run replaces the files there, committed ones too.
       The runner itself writes no file.
Exit codes: 0 done, or --list; 1 a step failed or a file it needs is missing; 2 a bad argument, an unknown step name, no step
       chosen, or a long selection that was not confirmed (nothing was started).

What this runner does not promise: the chain was never run in one go on the real data. Every committed result was made by running
its stage on its own. The runner itself was tested on small data only.

Frozen inputs are only checked (--check, --report) and never built again. Two scripts are in no step: freeze_before_correction.py
copied old scores out of one commit and is run once (its before_correction.csv stays committed and the later notes print it), and
checkpoint_pack.py writes a dated note of 14 December 2026.
"""
import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import load  # noqa: E402
from rq2lib import steps  # noqa: E402

RQ = "rq2"
CONFIRM_ABOVE_MIN = 30   # recorded minutes above which a start has to be confirmed; 30 itself still starts
CODES = {1: "an input is missing, or a task or a check failed",
         2: "a bad argument, or a partial run without --provisional",
         3: "a check failed or simulated networks are missing",
         4: "the fitness preflight refused"}
DEFAULT_STEPS = steps.STEPS


def command(step):
    return " ".join((step.script, *step.args))


def about(minutes):
    """A recorded duration in words."""
    if minutes < 1:
        return "less than 1 min"
    return f"about {minutes:.0f} min" if minutes < 90 else f"about {minutes / 60:.0f} h"


def table(chain, chosen):
    """One line per chosen step (its number in the chain, name, recorded minutes, command); under it the steps whose files it reads."""
    number = {step.name: i for i, step in enumerate(chain, 1)}
    wide = max(len(step.name) for step in chain)
    lines = ["minutes: recorded run time of the committed run. needs: the steps whose result files a step reads.", "",
             f" no  {'step':<{wide}}  {'minutes':>12}  command (run as python rq2_growth/...)"]
    for step in chosen:
        minutes = "not recorded" if step.minutes is None else f"{step.minutes:g}"
        lines.append(f"{number[step.name]:>3}  {step.name:<{wide}}  {minutes:>12}  {command(step)}")
        if step.needs:
            lines += textwrap.wrap("needs: " + ", ".join(step.needs), width=100, initial_indent=" " * 7,
                                   subsequent_indent=" " * 14, break_long_words=False, break_on_hyphens=False)
    return "\n".join(lines)


def totals(chosen):
    """The expected time of the chosen steps, and what the kept networks save."""
    total = steps.total_minutes(chosen)
    detail = f" ({total:,.0f} recorded minutes)" if total >= 90 else ""
    lines = [f"Steps: {len(chosen)}. Expected time: {about(total)}{detail}."]
    untimed = sum(step.minutes is None for step in chosen)
    if untimed:
        lines.append(f"Steps without a recorded time: {untimed}. They count as 0 minutes here.")
    rest = steps.total_minutes(chosen, include_kept=False)
    if rest < total:
        names = ", ".join(step.name for step in chosen if step.kept)
        lines += textwrap.wrap(f"Of that, {about(total - rest)} are steps that keep their simulated networks ({names}). While "
                               f"data/.cache still holds those networks, that time mostly falls away, which leaves {about(rest)}.",
                               width=100, break_long_words=False, break_on_hyphens=False)
    return "\n".join(lines)


def fault(chain):
    """What is wrong with a list of steps, or None."""
    seen = set()
    for step in chain:
        if step.name in seen:
            return f"the step name {step.name} is used twice"
        for need in step.needs:
            if need not in seen:
                return f"step {step.name} needs {need}, which does not stand before it"
        seen.add(step.name)
    return None


def missing_need(chain, chosen, results):
    """(step, needed step, missing files) for the first chosen step that needs a file which is neither there nor made before it."""
    before = set()
    for step in chosen:
        for need in chain:   # in run order, so that the step to run first is named
            if need.name in step.needs and need.name not in before:
                lost = [name for name in steps.written_by(need) if not (results / name).is_file()]
                if lost:
                    return step, need, lost
        before.add(step.name)
    return None


def typed_run():
    """True when the word run is typed at a terminal."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    try:
        return input("Type run and press Enter to start; anything else stops: ").strip() == "run"
    except (EOFError, KeyboardInterrupt):   # Windows calls the null device a terminal
        print()
        return False


def run(chain, chosen, folder):
    """Run the chosen steps one after another; 0 when every one ended with code 0, else 1 at the first that did not."""
    number = {step.name: i for i, step in enumerate(chain, 1)}
    for step in chosen:
        print(f"\n== step {number[step.name]} of {len(chain)}, {step.name}: python rq2_growth/{command(step)}", flush=True)
        again = f"python rq2_growth/run_all.py --from {step.name}"
        try:
            code = subprocess.run([sys.executable, str(folder / step.script), *step.args]).returncode
        except KeyboardInterrupt:
            print(f"\nerror: interrupted in step {step.name}. Go on with: {again}", file=sys.stderr, flush=True)
            return 1
        if code:
            print(f"error: step {step.name} ended with code {code} ({CODES.get(code, 'see the docstring of the script')}). "
                  f"Nothing after it was started. When the cause is fixed, go on with: {again}", file=sys.stderr, flush=True)
            return 1
    print(f"\ndone: {len(chosen)} step(s) ended with code 0", flush=True)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="print the steps with their recorded times and start nothing")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--only", metavar="NAME", help="run this step alone")
    which.add_argument("--from", dest="start", metavar="NAME", help="run this step and all after it")
    ap.add_argument("--yes", action="store_true", help=f"start more than {CONFIRM_ABOVE_MIN} recorded minutes without the question")
    return ap


def main(argv=None, steps=None, folder=None):
    """Run the runner; steps and folder replace the step list and the folder of the scripts, for the tests."""
    args = build_parser().parse_args(argv)
    chain = DEFAULT_STEPS if steps is None else tuple(steps)
    folder = HERE if folder is None else Path(folder)
    problem = fault(chain)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    names = [step.name for step in chain]
    wanted = args.only if args.only is not None else args.start
    if wanted is not None and wanted not in names:
        print(f"error: there is no step named {wanted}. The steps are: {', '.join(names)}", file=sys.stderr)
        return 2
    first = 0 if wanted is None else names.index(wanted)
    chosen = chain[first:first + 1] if args.only is not None else chain[first:]
    if not chosen:
        print("error: no step is chosen", file=sys.stderr)
        return 2
    if args.list:
        print(table(chain, chosen), totals(chosen), sep="\n\n")
        return 0

    results = load.results_dir(RQ).resolve()
    print(table(chain, chosen), totals(chosen), sep="\n\n")
    print(f"Results folder: {results}")
    print("A run replaces the files there that these steps write, committed ones included.", flush=True)
    lost = missing_need(chain, chosen, results)
    if lost:
        step, need, files = lost
        more = f" and {len(files) - 3} more" if len(files) > 3 else ""
        print(f"error: step {step.name} needs {need.name}, whose files are not in the results folder: {', '.join(files[:3])}{more}. "
              f"Run it first: python rq2_growth/run_all.py --only {need.name}", file=sys.stderr)
        return 1
    if not args.yes and sum(step.minutes or 0 for step in chosen) > CONFIRM_ABOVE_MIN and not typed_run():
        print(f"Nothing was started. More than {CONFIRM_ABOVE_MIN} recorded minutes start only after the word run is typed at "
              "a terminal, or with --yes.", file=sys.stderr)
        return 2
    return run(chain, chosen, folder)


if __name__ == "__main__":
    sys.exit(main())
