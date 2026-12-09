"""RQ2 fitness null stage: the spread of the fitness statistics on networks grown by pure preferential attachment (M1), the reference
the observed values are read against (FIT-02, FIT-03; D-05, D-06, D-19, D-20). Plan 06-02 built the pooled tracer; plan 06-04 adds
the hold-out gain and its shuffle control, the dedupe columns, the per-family rows, the CCDF table and the note.

Run:   python rq2_growth/fitness_null.py [--versions full no_swarm quant_collapsed] [--seeds 20] [--max-workers 1] [--provisional]
       A run that is not all three versions with 20 seeds needs --provisional: it then marks every row provisional, and exits 2
       without it, writing nothing. Needs results/rq2/params_{version}.csv of the kernel stage (only its primary row is read).
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version, and the primary row of
       params_{version}.csv through rq2lib.params.primary_row for the a of the simulated nets. Nothing is read from the official list:
       the fitness estimator is blind to it (FIT-01), and no fitness number of the real network is computed here (D-08): the real
       data enter only as the arrival schedule that the simulated nets replay.
Steps: per version and seed, load.simulate grows an M1 net (weight k + a, beta = 1, no fitness) on load.arrivals_like of the
       version's four-family net, with a = the primary row's a, the stream of the seed being the label ('fitness_null', version,
       'M1', seed). rq2lib.fitness_sim.prepare then runs the real chain up to the net context (events.replay,
       bootstrap.net_context) and rq2lib.fitness_sim.reading_signals reads five readings of it: the pooled reading (role headline)
       and the four families (role secondary, groups.family_mask of the simulated net, kernel refit on that mask). A reading is the
       pooled truncated kernel refit (a, beta), fitness.estimate_eta with that refit, the NB2 overdispersion phi over all pool
       nodes, the sd of log eta over the nodes with at least 10 hits and its coverage, the hold-out of D-05 (kernel and eta fitted
       on the months before fitness_rule.CUTOFF, gain per hit on the months after it, and the gain with eta shuffled within
       cohort), and the same chain on the deduplicated hits (D-19: phi_dedupe, gain_dedupe, dedupe_kernel_beta; secondary, never in
       the rule). The month factors c_m are recomputed from (a, beta) on the net's own pieces because the params file carries (a,
       beta) but no month factors (research Pitfall 1). A simulated net has no real families: its families come from ancestry, and a
       simulated attachment is not restricted to a family, so the pooled reading is the headline and the family rows are secondary
       (D-20).
What the null is and is not: M1 has attachment by degree and no fitness, and its attachments are independent draws, so it has no
       uploader clustering on one parent (bulk uploads of one account to one parent, Pitfall 4). A real value above the null is
       therefore necessary, not sufficient, for fitness. The bands calibrate two of the four thresholds of the pre-registered rule
       (plan 06-07 reads them) and are the comparison band of FIT-03; they are not findings.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_null.csv (one row per version, seed and reading: version, seed,
       reading, role, kernel_a_planted, the signals of rq2lib.fitness_sim.reading_signals except the CCDF, and provisional);
       fitness_null_ccdf.csv (version, seed, reading, eta, share: the CCDF of the selected nodes' eta of the pooled reading on the 61
       points of fitness.ETA_GRID); numbers_fitness_null.csv (per version and reading: n_seeds, rank_p_resolution = 1 / (1 +
       n_seeds), a_planted for the pooled reading, and the band n, mean, sd, p2_5, p50, p97_5, min, max of phi, sd_log_eta, gain,
       gain_shuffle, phi_dedupe, gain_dedupe and kernel_beta over the seeds); fitness_null.md (the note generated from those
       tables). Written only through load.save_table and note.write_note with params.FLOAT_FORMAT (8 significant digits); no file
       holds a date, a time of the run or a run time, and worker results are collected by key and assembled in version, seed and
       reading order, so a rerun gives the same bytes whatever --max-workers is.
Time:  measured on the real data (3 versions x 20 seeds, 12 tasks of 5 seeds): a task takes 105 s (no_swarm), 130 s (quant_collapsed) or
       190 s (full), about 4 minutes of wall time at --max-workers 8 (a seed is about 21 to 38 s: 5 s to simulate, then five readings
       of about 4 kernel fits each). One task runs in its own worker process (max_tasks_per_child=1) with a gc after every seed, and
       its peak memory is printed when the platform can report it: 0.9 GB (no_swarm), 1.15 GB (quant_collapsed) and 1.35 GB (full), so
       set --max-workers by the memory of the machine divided by about 1.5 GB.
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
from rq2lib import fitness, groups, note, params  # noqa: E402
from rq2lib.fitness_rule import CUTOFF  # noqa: E402
from rq2lib.fitness_sim import prepare, reading_signals  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "fitness_null"
RQ = "rq2"
N_SEEDS = 20           # D-06: M1 seeds per version, the same count as the Phase 5 FE check
SEEDS_PER_TASK = 5     # seeds of one version that one worker process runs one after the other
RULE = "M1"
POOLED = "pooled"
READINGS = (POOLED,) + params.FAMILIES  # D-20: the pooled reading is the headline, the four families are secondary
OUTPUTS = ("fitness_null.csv", "fitness_null_ccdf.csv", "numbers_fitness_null.csv", "fitness_null.md")
SIGNAL_KEYS = ("kernel_a", "kernel_beta", "kernel_fit_note", "phi", "phi_converged", "sd_log_eta", "n_pool", "n_selected",
               "node_share", "n_hits", "hit_share", "n_multi_family", "n_cohorts", "n_merged_cohorts", "pre_kernel_a",
               "pre_kernel_beta", "n_post_hits", "gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "dedupe_kernel_beta")  # all but ccdf
COLUMNS = ("version", "seed", "reading", "role", "kernel_a_planted") + SIGNAL_KEYS + ("provisional",)
TEXT = ("version", "reading", "role", "kernel_fit_note")
BOOLS = ("phi_converged", "provisional")
INTS = ("seed", "n_pool", "n_selected", "n_hits", "n_multi_family", "n_cohorts", "n_merged_cohorts", "n_post_hits")
CCDF_COLUMNS = ("version", "seed", "reading", "eta", "share")
BAND_COLUMNS = ("phi", "sd_log_eta", "gain", "gain_shuffle", "phi_dedupe", "gain_dedupe", "kernel_beta")  # statistics with a band over the seeds


def role_of(reading):
    return "headline" if reading == POOLED else "secondary"


# ---------------------------------------------------------------- tasks (one worker process each)
def run_task(spec):
    """Rows of one version and some seeds: M1 nets on the observed arrival schedule through the chain, five readings each, plus seconds and peak memory."""
    t0 = time.time()
    version, a = spec["version"], spec["a"]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    rows = []
    for seed in spec["seeds"]:
        sim = load.simulate(schedule, RULE, a=a, seed=(STAGE, version, RULE, seed))
        prep = prepare(sim, version, f"{STAGE}:{seed}")
        for reading in READINGS:
            mask = None if reading == POOLED else groups.family_mask(sim, reading)
            signals = reading_signals(prep, node_mask=mask)
            row = {"version": version, "seed": seed, "reading": reading, "kernel_a_planted": a, **{key: signals[key] for key in SIGNAL_KEYS}}
            if reading == POOLED:
                row["ccdf"] = signals["ccdf"]
                print(f"note: {version} seed {seed}: kernel beta = {signals['kernel_beta']:.4g}, phi = {signals['phi']:.4g}, "
                      f"sd log eta = {signals['sd_log_eta']:.4g}, gain = {signals['gain']:.4g}, shuffle = {signals['gain_shuffle']:.4g}, "
                      f"{signals['n_pool']:,} pool nodes, {signals['n_post_hits']:,} held-out hits", flush=True)
            rows.append(row)
        del sim, prep
        gc.collect()
    return {"rows": rows, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, provisional):
    """fitness_null.csv as a typed frame ordered by version, seed and reading: text as str, flags as bool, counts as Int64, floats at 8 digits."""
    frame = pd.DataFrame([{**{k: v for k, v in row.items() if k != "ccdf"}, "role": role_of(row["reading"]), "provisional": provisional}
                          for row in rows])[list(COLUMNS)].copy()
    order = np.lexsort([frame["reading"].map(READINGS.index).to_numpy(), frame["seed"].to_numpy(),
                        frame["version"].map(load.VERSIONS.index).to_numpy()])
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


def ccdf_frame(rows):
    """fitness_null_ccdf.csv: one row per (version, seed) and point of the eta grid for the pooled reading, share of selected nodes at or above eta."""
    parts = []
    for row in rows:
        if row["reading"] == POOLED:
            parts.append(pd.DataFrame({"version": row["version"], "seed": row["seed"], "reading": POOLED, "eta": fitness.ETA_GRID,
                                       "share": np.asarray(row["ccdf"], np.float64)}))
    frame = pd.concat(parts, ignore_index=True)
    frame["version"] = frame["version"].astype(str)
    frame["seed"] = frame["seed"].astype("Int64")
    for column in ("eta", "share"):
        frame[column] = frame[column].astype(float).map(lambda v: float(format(v, ".8g")))
    order = np.lexsort([frame.index.to_numpy(), frame["seed"].to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()])
    return frame.iloc[order].reset_index(drop=True)[list(CCDF_COLUMNS)]


def number_rows(frame, planted, provisional):
    """The numbers-file rows: per version and reading n_seeds, rank_p_resolution and the band of each BAND_COLUMNS statistic over its seeds."""
    out = [("", "", "", "n_seeds_default", N_SEEDS), ("", "", "", "provisional", provisional), ("", "", "", "m1_rule", RULE),
           ("", "", "", "cutoff", CUTOFF)]
    for version in load.VERSIONS:
        for reading in READINGS:
            part = frame[(frame["version"] == version) & (frame["reading"] == reading)]
            if not len(part):
                continue
            out += [(version, reading, "", "n_seeds", len(part)), (version, reading, "", "rank_p_resolution", 1.0 / (1 + len(part)))]
            if reading == POOLED:
                out.append((version, reading, "", "a_planted", planted[version]))
            for column in BAND_COLUMNS:
                for name, value in fitness.band(part[column].to_numpy(float)).items():
                    out.append((version, reading, "", f"{column}_{name}", value))
    return out


# ---------------------------------------------------------------- note
def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or not np.isfinite(float(value)) else format(float(value), ".3g")


def number_of(numbers, version, reading, name):
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == reading) & (numbers["name"] == name)]
    if len(rows) != 1:
        raise KeyError(f"numbers file has {len(rows)} rows for version={version!r} reading={reading!r} name={name!r}")
    return float(rows["value"].iloc[0]) if rows["value"].iloc[0] != "" else float("nan")


def band_table(numbers, versions, readings):
    """Markdown table: per version and reading the mean, p97.5 and max over the seeds of the statistics of the null."""
    lines = ["| version | reading | seeds | statistic | mean | sd | p97.5 | max |", "|---|---|---:|---|---:|---:|---:|---:|"]
    for version in versions:
        for reading in readings:
            n = int(number_of(numbers, version, reading, "n_seeds"))
            for column in BAND_COLUMNS:
                lines.append(f"| {version} | {reading} | {n} | {column} | " + " | ".join(
                    g3(number_of(numbers, version, reading, f"{column}_{name}")) for name in ("mean", "sd", "p97_5", "max")) + " |")
    return lines


def render_note(numbers, versions, n_seeds, provisional):
    """The note as text (LF line ends, final newline) from the numbers frame; nothing in it depends on when or how long the run took."""
    resolution = f"1/{1 + n_seeds}"
    lines = ["# Fitness null: M1 networks with no fitness", "",
             f"{n_seeds} seeds of M1 (preferential attachment with weight k + a, no fitness) per version on the observed arrival "
             f"schedule, each read through the same chain as the real data will be: kernel refit, eta, NB2 phi, the sd of log eta, "
             f"the held-out gain per hit (eta and kernel fitted before {CUTOFF}, scored after it), the gain with eta shuffled within "
             f"cohort, and the same on the deduplicated hits. Generated by `rq2_growth/fitness_null.py` from the frozen v1 arrival "
             f"schedules; no fitness number of the real network is in this file." + (" This run is provisional." if provisional else ""), "",
             "## What the null is and is not", "",
             "- M1 has attachment by degree and no fitness, so these bands are what the chain returns when there is nothing but the "
             "kernel to find. They calibrate the thresholds T_phi and T_gain of the pre-registered rule (the larger of the band "
             "maximum and its mean plus 4 sd); they are calibration values, not findings.",
             "- The simulated attachments are independent draws. They have no uploader clustering on one parent (one account "
             "uploading many children of one parent in a batch, Pitfall 4), which the real data do have. A real value above this "
             "null is therefore necessary, not sufficient, for fitness, and it is not proof of fitness.",
             f"- Rank p: with {n_seeds} seeds the smallest attainable rank p of an observed value is {resolution}; a statement of "
             f"'above every null seed' is that and no more.",
             "- D-20: the family rows are secondary. A simulated attachment is not restricted to a family, and a simulated node "
             "gets its families by ancestry, so a family's parents on a simulated net are not the family pool the real stage reads.",
             "- D-19: phi_dedupe, gain_dedupe and dedupe_kernel_beta are the same statistics on the hits that remain after keeping "
             "one hit per uploader, parent and UTC day. They are secondary and never enter the rule.", "",
             "## Bands over the seeds, pooled reading (headline)", ""]
    lines += band_table(numbers, versions, (POOLED,))
    lines += ["", "## Bands over the seeds, family readings (secondary, D-20)", ""]
    lines += band_table(numbers, versions, params.FAMILIES)
    lines += ["", "## Planted a", ""]
    for version in versions:
        lines.append(f"- {version}: a = {g3(number_of(numbers, version, POOLED, 'a_planted'))} (primary row of params_{version}.csv), beta = 1.")
    lines += ["", "## Run", "", "`python rq2_growth/fitness_null.py` (after the kernel stage has written `results/rq2/params_{version}.csv`).", ""]
    return "\n".join(lines)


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

    # (c) the tables and the note
    rows = [row for key in keys for row in results[key]["rows"]]
    frame = table_frame(rows, bool(args.provisional))
    ccdf = ccdf_frame(rows)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, planted, bool(args.provisional))])
    print(f"wrote {load.save_table(frame, 'fitness_null', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(ccdf, 'fitness_null_ccdf', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_fitness_null', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(numbers, versions, args.seeds, bool(args.provisional)), load.results_dir(RQ) / 'fitness_null.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
