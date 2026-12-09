"""RQ2 fitness null stage: the spread of the fitness estimate on networks grown by pure preferential attachment (M1), the reference
the observed overdispersion is read against (FIT-03; D-06, D-20). Minimal pooled reading of plan 06-02 (the tracer); plan 06-04
adds the per-family rows, the dedupe columns and the rank p-values against the real reading.

Run:   python rq2_growth/fitness_null.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--max-workers 1] [--provisional]
       A run that is not all three versions with 20 seeds needs --provisional: it then marks every row provisional, and exits 2
       without it, writing nothing. Needs results/rq2/params_{version}.csv of the kernel stage (only its primary row is read).
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version, and the primary row of
       params_{version}.csv through rq2lib.params.primary_row for the a of the simulated nets. Nothing is read from the official list:
       the fitness estimator is blind to it (FIT-01).
Steps: per version and seed, load.simulate grows an M1 net (weight k + a, beta = 1, no fitness) on load.arrivals_like of the
       version's four-family net, with a = the primary row's a, the stream of the seed being the label ('fitness_null', version,
       'M1', seed). rq2lib.fitness_sim.net_signals then runs the real chain on it: events.replay, bootstrap.net_context, the pooled
       truncated kernel refit (a, beta), fitness.estimate_eta with that refit, the NB2 overdispersion phi over all pool nodes, the
       sd of log eta over the nodes with at least 10 hits and the coverage of that selection. The month factors c_m are recomputed
       from (a, beta) on the net's own pieces because the params file carries (a, beta) but no month factors (research Pitfall 1).
       A simulated net has no real families: its families come from ancestry, and a simulated attachment is not restricted to a
       family, so the pooled reading is the headline and family cohorts on it are secondary (D-20).
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_null.csv (one row per version and seed, reading "pooled", the signals
       of rq2lib.fitness_sim.net_signals except the CCDF, and provisional) and numbers_fitness_null.csv (per version: n_seeds,
       a_planted, rank_p_resolution = 1 / (1 + n_seeds), and the band n, mean, sd, p2_5, p50, p97_5, min, max of phi and of
       sd_log_eta over the seeds). Written only through load.save_table with params.FLOAT_FORMAT (8 significant digits); no file
       holds a date or time of the run, and worker results are collected by key and assembled in version and seed order, so a rerun
       gives the same bytes whatever --max-workers is.
Time:  about 5 s to simulate and 10 s to run the chain and fits per net at the real size, so 20 seeds x 3 versions are 60 nets;
       one task per (version, chunk of SEEDS_PER_TASK seeds), each in its own worker process (max_tasks_per_child=1) with a gc
       after every seed. Peak memory of a task is printed when the platform can report it; set --max-workers by the memory of
       the machine divided by that figure.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional (nothing is written).
"""
import argparse
import gc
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

import load  # noqa: E402
from rq2lib import fitness, params  # noqa: E402
from rq2lib.fitness_sim import net_signals  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "fitness_null"
RQ = "rq2"
N_SEEDS = 20           # D-06: M1 seeds per version, the same count as the Phase 5 FE check
SEEDS_PER_TASK = 5     # seeds of one version that one worker process runs one after the other
RULE = "M1"
READING = "pooled"
OUTPUTS = ("fitness_null.csv", "numbers_fitness_null.csv")
SIGNAL_KEYS = ("kernel_a", "kernel_beta", "kernel_fit_note", "phi", "phi_converged", "sd_log_eta", "n_pool", "n_selected",
               "node_share", "n_hits", "hit_share", "n_multi_family", "n_cohorts", "n_merged_cohorts")  # net_signals keys but ccdf
COLUMNS = ("version", "seed", "reading") + SIGNAL_KEYS + ("provisional",)
TEXT = ("version", "reading", "kernel_fit_note")
BOOLS = ("phi_converged", "provisional")
INTS = ("seed", "n_pool", "n_selected", "n_hits", "n_multi_family", "n_cohorts", "n_merged_cohorts")
BAND_COLUMNS = ("phi", "sd_log_eta")  # the statistics whose band over the seeds is written to the numbers file


# ---------------------------------------------------------------- tasks (one worker process each)
def run_task(spec):
    """Rows of one version and some seeds: M1 nets on the observed arrival schedule through the chain, plus seconds and peak memory."""
    t0 = time.time()
    version, a = spec["version"], spec["a"]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    rows = []
    for seed in spec["seeds"]:
        sim = load.simulate(schedule, RULE, a=a, seed=(STAGE, version, RULE, seed))
        signals = net_signals(sim, version, f"{STAGE}:{seed}")
        rows.append({"version": version, "seed": seed, "reading": READING, **{key: signals[key] for key in SIGNAL_KEYS}})
        print(f"note: {version} seed {seed}: kernel beta = {signals['kernel_beta']:.4g}, phi = {signals['phi']:.4g}, "
              f"sd log eta = {signals['sd_log_eta']:.4g}, {signals['n_pool']:,} pool nodes, {signals['n_selected']:,} with >= "
              f"{fitness.MIN_HITS} hits", flush=True)
        del sim, signals
        gc.collect()
    return {"rows": rows, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, provisional):
    """fitness_null.csv as a typed frame ordered by version and seed: text as str, flags as bool, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**row, "provisional": provisional} for row in rows])[list(COLUMNS)].copy()
    order = np.lexsort([frame["seed"].to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()])
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].astype(str)
        elif column in BOOLS:
            frame[column] = frame[column].astype(bool)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def number_rows(frame, planted, provisional):
    """The numbers-file rows: per version n_seeds, a_planted, rank_p_resolution and the band of phi and of sd_log_eta over its seeds."""
    out = [("", "", "", "n_seeds_default", N_SEEDS), ("", "", "", "provisional", provisional), ("", "", "", "m1_rule", RULE)]
    for version in load.VERSIONS:
        part = frame[frame["version"] == version]
        if not len(part):
            continue
        out += [(version, READING, "", "n_seeds", len(part)), (version, READING, "", "a_planted", planted[version]),
                (version, READING, "", "rank_p_resolution", 1.0 / (1 + len(part)))]
        for column in BAND_COLUMNS:
            for name, value in fitness.band(part[column].to_numpy(float)).items():
                out.append((version, READING, "", f"{column}_{name}", value))
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help=f"M1 seeds per version (default {N_SEEDS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a --versions subset or fewer seeds than the default")
    args = ap.parse_args()
    for name in ("seeds", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    partial = set(args.versions) != set(load.VERSIONS) or args.seeds < N_SEEDS
    if partial and not args.provisional:
        print(f"error: a --versions subset or fewer than {N_SEEDS} seeds would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) the a of the simulated nets: the primary row of each version's params file, read before anything is run
    try:
        planted = {v: float(params.primary_row(v)["a"]) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for version in versions:
        print(f"note: {version}: M1 planted a = {planted[version]:.8g} (primary row of params_{version}.csv), {args.seeds} seeds"
              f"{' (provisional)' if args.provisional else ''}", flush=True)

    # (b) one task per (version, chunk of seeds); results are collected by key and assembled in order
    seeds = list(range(1, args.seeds + 1))
    chunks = [seeds[i:i + SEEDS_PER_TASK] for i in range(0, len(seeds), SEEDS_PER_TASK)]
    keys = [(version, j) for version in versions for j in range(len(chunks))]
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {key: pool.submit(run_task, {"version": key[0], "a": planted[key[0]], "seeds": chunks[key[1]]}) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key[0]} seeds {chunks[key[1]][0]}-{chunks[key[1]][-1]} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key[0]} chunk {key[1]} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (c) the tables
    frame = table_frame([row for key in keys for row in results[key]["rows"]], bool(args.provisional))
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, planted, bool(args.provisional))])
    print(f"wrote {load.save_table(frame, 'fitness_null', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_fitness_null', RQ, float_format=params.FLOAT_FORMAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
