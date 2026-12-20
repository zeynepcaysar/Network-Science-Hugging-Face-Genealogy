"""RQ2 growth-model ladder, step 1: grow the networks of the rungs and keep their statistics, one file per network (MODEL-01, MODEL-02; D-01, D-04).

Run:   python rq2_growth/ladder_run.py [--versions full no_swarm quant_collapsed] [--groups pooled] [--rungs M0 M1 M2] [--seeds 100] [--max-workers 8]
       There is no argument that sets a parameter, a step, a seed range or a rule: the rungs come from the committed parameter files and a
       miss is a result, not a reason to change one (D-14 of Phase 7, carried into Phase 8).
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version; results/rq2/params_{version}.csv
       (the offset a of the primary kernel row) and results/rq2/fitness_params_{version}.csv (the pooled lognormal sigma), through
       rq2lib.ladder.settings; HFG_RESULTS replaces results/.
Steps: per version, group and rung one task with the first N of the seeds 1001 to 1100 (rq2lib.ladder_runs.make_task); a network is grown by
       load.simulate on the observed arrival schedule of the pooled four-family network under the stream ("ladder", "ladder", version,
       group, rung, seed), read for its leaf share and its top-10 edge share, and written to data/.cache/ladder/rep_ladder_{version}_
       {group}_{rung}_{seed}.npz (git-ignored) under a stamp of its settings, labels, step, numpy version and statistics code. A file that
       is complete and carries the stamp is kept: a repeated or restarted run grows only the networks that are missing, and a network whose
       parameters, step or statistics code changed counts as missing.
Output: the replicate files only; the console shows how many networks are to grow, seconds and a projected end, and never the value of a
       statistic. rq2_growth/ladder_table.py reads the files and scores them.
Coverage: three versions x one group (pooled) x three rungs (M0, M1, M2) x 100 seeds = 900 networks; the aged rungs and the other blocks of
       the phase come with later plans.
Runtime and memory: a network takes 1 to 3 s to grow on no_swarm, plus start-up per worker; each worker holds one network and its schedule.
Exit codes: 0 done (including nothing to grow); 1 an input file is missing or a task failed (finished files stay); 2 a bad argument.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import load  # noqa: E402
from rq2lib import ladder, ladder_runs  # noqa: E402

STAGE = "ladder_run"
MAX_WORKERS = 20   # other programs may share the machine


def build_parser():
    """The argument parser: what to grow and with how many workers, and nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--groups", nargs="+", choices=ladder.GROUPS, default=list(ladder.TRACER_GROUPS), help="groups of the network (default: pooled)")
    ap.add_argument("--rungs", nargs="+", choices=list(ladder.RUNGS), default=list(ladder.TRACER_RUNGS), help="rungs of the ladder (default: M0 M1 M2)")
    ap.add_argument("--seeds", type=int, default=len(ladder.POOLED_SEEDS),
                    help=f"networks per version, group and rung, the first N of the seeds {ladder.POOLED_SEEDS[0]} to {ladder.POOLED_SEEDS[-1]}"
                         f" (default {len(ladder.POOLED_SEEDS)})")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {MAX_WORKERS})")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.seeds <= len(ladder.POOLED_SEEDS):
        ap.error(f"--seeds must be between 1 and {len(ladder.POOLED_SEEDS)}")
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    seeds = ladder.POOLED_SEEDS[:args.seeds]
    try:  # every parameter file is read before the first network is grown
        tasks = [ladder_runs.make_task("ladder", version, group, rung, seeds)
                 for version in load.VERSIONS if version in args.versions
                 for group in ladder.GROUPS if group in args.groups
                 for rung in ladder.RUNGS if rung in args.rungs]
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        done = ladder_runs.run(tasks, args.max_workers)
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: done, {done['grown']} networks grown, {done['complete']} were complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
