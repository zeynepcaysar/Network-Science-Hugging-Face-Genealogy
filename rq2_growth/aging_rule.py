"""RQ2 decision rule on networks that age: does fitness-rule-3 read fitness where there is only popularity and aging? (AGE-01; D-06)

Run:   python rq2_growth/aging_rule.py [--versions full no_swarm quant_collapsed] [--seeds 10] [--max-workers 6] [--provisional]
                                       [--reps 200] [--shuffles 200]
       A --versions subset or fewer than 10 seeds, 200 replicates or 200 shuffles need --provisional: the run then marks every row
       provisional and decides nothing (no verdict row, no verdict sentence); without it the run exits 2 and writes nothing.
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version; results/rq2/fitness_rule.csv
       (the pre-registered rule table of fitness-rule-3, read through rq2lib.fitness_rule.read_rule and check_rule, never changed here);
       results/rq2/aging_params_{version}.csv of plan 07-01 (the joint row and the beta = 1 row with their 12-step curves, through
       rq2lib.aging_sim); results/rq2/aging_fitness.csv of plan 07-05 (the spread of the second reading: the sigma planted in the networks
       with fitness, rq2lib.aging_sim.rule_test_sigma); results/rq2/fitness_{version}.csv (the committed label of the real pooled network,
       quoted and never recomputed, D-05); results/rq2/fitness_params_{version}.csv (the Phase 6 sigma, used when a spread is too small
       to plant); results/rq2/numbers_aging_recovery.csv (the default step of the simulator and the shift of the youngest age bins that the
       recovery check measures there), read for one sentence of the note only (rq2lib.aging_caveats): a table and the verdict do not
       depend on it, and a missing file or name, a provisional recovery numbers file or one without stage_passes stops the run with exit 1
       before any network is grown.
Steps: per version, 10 networks of each of two cells grown by load.simulate on the observed arrival schedule of the version's four-family net:
       pop_aging (popularity and aging, no fitness: the joint row of the aging parameter file, its a, beta and 12-step curve) and
       pop_fitness_aging (popularity, fitness and aging: the beta = 1 row with a lognormal fitness of the sigma that rule_test_sigma gives,
       the rule M3). Seeds 401 to 410, streams ("aging_rule", version, cell, seed). Every network is read through the chain of
       rq2lib.fitness_sim exactly as an asserted test seed of fitness_recovery.py (kernel refit with the two-way interval of 200 replicates,
       eta, NB2 phi, the held-out gain and the 95th percentile of 200 shuffles, the within-node FE beta) and labelled by
       fitness_rule.classify with the thresholds of its version (fitness_rule.thresholds_for). The stage defines no threshold and no
       label of its own, and no statistic of the held-out kind (D-15: rq2lib.heldout).
Verdict: rq2lib.aging_verdict, fixed and committed before the first label (D-06). If any network of pop_aging, on any version, is labelled
       M2 or fitness_only, the finding is "popularity, plus fitness or aging that we cannot separate"; undetermined does not trigger it and
       is counted and printed. Otherwise the note states counts only. The verdict is written only by a complete run.
Output (results/rq2/, HFG_RESULTS replaces results/): aging_rule.csv (one row per version, cell and seed: label, cause, the signals and
       the four thresholds, the planted sigma and its source, the kernel point and its aging_point_id, meta_aging), numbers_aging_rule.csv
       (per version and cell the label counts; run-wide the counts of the no-fitness networks and verdict_triggered, 0 or 1) and
       aging_rule.md (the note: the finding first, the table of labels with the committed label of the real pooled network beside it).
       Written only through load.save_table and note.write_note with 8 significant digits; no file holds a date or time of the run, and
       results are collected by key and assembled in order, so a rerun gives the same bytes whatever --max-workers is.
Coverage: three versions x two cells x 10 seeds = 60 networks. The four matched bases have no label here: simulated networks carry no base
       subtrees and the thresholds of the rule exist for the pooled four-family reading only.
Runtime and memory: 60 readings of 1 to 3 CPU minutes each (2 to 4 CPU hours), about 1.5 GB per worker; --max-workers 6 for the real run.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional or a bad argument.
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
from rq2lib import aging_caveats, aging_sim, aging_verdict, bootstrap, fitness_rule, fitness_sim, heldout, holdout, note, params  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "aging_rule"
RQ = "rq2"
SEEDS = aging_sim.RULE_SEEDS                 # 401 to 410
CELLS = aging_verdict.CELLS                  # pop_aging, pop_fitness_aging
STEP_SUBJECT = "the decision rule test of this note"   # what the step-lag sentence says networks were grown for
FIT_OF_CELL = {"pop_aging": "joint", "pop_fitness_aging": "beta1"}  # the kernel row each cell is grown from (D-06, 07-CONTEXT discretion)
OUTPUTS = ("aging_rule.csv", "numbers_aging_rule.csv", "aging_rule.md")
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")
SIGNAL_KEYS = ("kernel_a", "kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle_p95")
COLUMNS = ("version", "cell", "seed", "label", "cause", "kernel_a", "kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain",
           "gain_shuffle_p95", "t_phi", "t_gain", "t_kernel_beta", "t_fe_beta", "sigma", "sigma_source", "a", "beta", "aging_point_id",
           "meta_aging", "rule_version", "provisional")
TEXT = ("version", "cell", "label", "cause", "sigma_source", "aging_point_id", "meta_aging", "rule_version")
INTS = ("seed",)
FLAGS = ("provisional",)
LABEL_ORDER = aging_verdict.LABELS


# ---------------------------------------------------------------- one network
def grow_network(schedule, version, cell, seed):
    """(net, info) of one network of a cell on an arrival schedule: info holds sigma, sigma_source, a, beta, aging_point_id and meta_aging.

    pop_aging is grown from the joint row of the aging parameter file without fitness; pop_fitness_aging from the beta = 1 row with the
    lognormal sigma of aging_sim.rule_test_sigma (the Phase 6 sigma when the spread is too small to plant, which sigma_source says).
    The stream is ("aging_rule", version, cell, seed). ValueError for a cell that is not one of CELLS.
    """
    if cell not in FIT_OF_CELL:
        raise ValueError(f"unknown cell {cell!r}; the cells are {list(FIT_OF_CELL)}")
    point = aging_sim.aging_point(version, FIT_OF_CELL[cell])
    sigma, source = (None, "none") if cell == aging_verdict.NO_FITNESS_CELL else aging_sim.rule_test_sigma(version)
    net = aging_sim.simulate_aged(schedule, point, sigma, (STAGE, version, cell, int(seed)))
    spec = point["spec"]
    info = {"sigma": sigma, "sigma_source": source, "a": point["a"], "beta": point["beta"], "aging_point_id": point["point_id"],
            "meta_aging": f"{spec[0]}({len(spec[2])})"}
    return net, info


def read_network(net, version, cell, seed, thresholds, reps, shuffles):
    """The signals of one network through the chain of fitness_recovery.py and its label by fitness_rule.classify with the thresholds."""
    prep = fitness_sim.prepare(net, version, f"{STAGE}:{cell}:{seed}")
    signals = fitness_sim.reading_signals(prep, fe=True, kernel_ci_reps=reps, n_shuffles=shuffles)
    result = fitness_rule.classify({s: signals[s] for s in fitness_rule.SIGNALS}, thresholds)
    row = {key: signals[key] for key in SIGNAL_KEYS}
    row.update(label=result["label"], cause=result["cause"], t_phi=thresholds["phi"], t_gain=thresholds["gain"],
               t_kernel_beta=thresholds["kernel_beta"], t_fe_beta=thresholds["fe_beta"])
    return row


# ---------------------------------------------------------------- tasks (one worker process each)
def run_task(spec):
    """The row of one network (version, cell, seed) plus its seconds and peak memory."""
    t0 = time.time()
    version, cell, seed = spec["version"], spec["cell"], spec["seed"]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    net, info = grow_network(schedule, version, cell, seed)
    row = {"version": version, "cell": cell, "seed": seed, "rule_version": fitness_rule.RULE_VERSION, **info}
    row.update(read_network(net, version, cell, seed, spec["thresholds"], spec["reps"], spec["shuffles"]))
    print(f"note: {version} {cell} seed {seed}: {row['label']}{' (' + row['cause'] + ')' if row['cause'] else ''}, kernel beta lower limit "
          f"{row['kernel_beta_lo']:.4g}, fe beta {row['fe_beta']:.4g}, phi {row['phi']:.4g}, gain {row['gain']:.4g}, "
          f"shuffle p95 {row['gain_shuffle_p95']:.4g}", flush=True)
    del net
    gc.collect()
    return {"row": row, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, provisional):
    """aging_rule.csv as a typed frame ordered by version, cell and seed: text as str, counts as Int64, flags as bool, floats at 8 digits.

    A key a row lacks is empty (sigma of a network without fitness stays empty, its sigma_source is "none").
    """
    frame = pd.DataFrame([{c: r.get(c) for c in COLUMNS} for r in rows], columns=list(COLUMNS))
    frame["provisional"] = bool(provisional)
    order = np.lexsort((frame["seed"].to_numpy(), frame["cell"].map(CELLS.index).to_numpy(),
                        frame["version"].map(load.VERSIONS.index).to_numpy()))
    frame = frame.iloc[order].reset_index(drop=True)
    for column in COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].fillna("").astype(str)
        elif column in INTS:
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif column in FLAGS:
            frame[column] = frame[column].astype(bool)
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


def groups_of(table):
    """[(version, cell, rows)] in table order, one entry per (version, cell)."""
    return [(version, cell, part) for (version, cell), part in table.groupby(["version", "cell"], sort=False)]


def number_rows(table, n_seeds, reps, shuffles, provisional, sigmas):
    """The numbers-file rows (version, cell, series, name, value): counts per version and cell, the run's settings and (complete run only) the verdict."""
    out = [("", "", "", "n_seeds", n_seeds), ("", "", "", "seed_first", SEEDS[0]), ("", "", "", "seed_last", SEEDS[n_seeds - 1]),
           ("", "", "", "n_reps", reps), ("", "", "", "n_shuffles", shuffles), ("", "", "", "provisional", bool(provisional)),
           ("", "", "", "rule_version", fitness_rule.RULE_VERSION)]
    for version, (sigma, source) in sigmas.items():
        out += [(version, "pop_fitness_aging", "", "sigma", sigma), (version, "pop_fitness_aging", "", "sigma_source", source)]
    for version, cell, part in groups_of(table):
        out.append((version, cell, "", "n_networks", len(part)))
        for label in LABEL_ORDER:
            if label != aging_verdict.UNDETERMINED:
                out.append((version, cell, "", f"n_label_{label}", int(part["label"].eq(label).sum())))
        out += [(version, cell, "", "n_undetermined", int(part["label"].eq(aging_verdict.UNDETERMINED).sum())),
                (version, cell, "", "n_called_fitness", int(part["label"].isin(aging_verdict.CALLED_FITNESS).sum()))]
    if not provisional:
        result = aging_verdict.verdict(table.to_dict("records"))
        out += [("", "", "", "verdict_triggered", int(result["triggered"])), ("", "", "", "n_nofitness_networks", result["n_networks"]),
                ("", "", "", "n_nofitness_called", result["n_called"]), ("", "", "", "n_nofitness_undetermined", result["n_undetermined"])]
    return out


# ---------------------------------------------------------------- the note
def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or not np.isfinite(float(value)) else format(float(value), ".3g")


def label_table(table, real):
    """The markdown table of label counts per version and cell, with the committed label of the real pooled network in the last column."""
    lines = ["| version | cell | networks | " + " | ".join(LABEL_ORDER) + " | called fitness | real network (committed label) |",
             "|---|---|---:|" + "---:|" * len(LABEL_ORDER) + "---:|---|"]
    for version, cell, part in groups_of(table):
        counts = [str(int(part["label"].eq(label).sum())) for label in LABEL_ORDER]
        called = int(part["label"].isin(aging_verdict.CALLED_FITNESS).sum())
        lines.append(f"| {version} | {cell} | {len(part)} | " + " | ".join(counts) + f" | {called} | {real[version]} |")
    return lines


def render_note(table, real, sigmas, n_seeds, provisional, caveats=None):
    """The text of aging_rule.md from the typed table, the committed labels of the real pooled networks ({version: label}), the sigmas
    ({version: (sigma, source)}) and the run's settings. A complete run starts with the finding; nothing in it depends on when it was made.
    caveats: {"step_lag": sentence} of rq2lib.aging_caveats, which stands in the paragraph on the limits of the networks; left out when not given."""
    caveats = caveats or {}
    rows = table.to_dict("records")
    result = aging_verdict.verdict(rows)
    versions = sorted(set(table["version"]), key=load.VERSIONS.index)
    lines = []
    if provisional:
        lines += ["Provisional run: a subset of versions, fewer seeds, or fewer replicates and shuffles than the full run. The counts below are not "
                  "the committed result and no verdict is given.", ""]
    else:
        lines += [aging_verdict.finding(result), ""]
    lines += ["# The decision rule on networks that age (D-06)", "",
              f"fitness-rule-3 is run unchanged, with the thresholds committed before this run, on {n_seeds} networks per version and cell that have "
              "popularity and aging but no fitness (pop_aging) and on the same number that also have fitness (pop_fitness_aging). "
              "Generated by `rq2_growth/aging_rule.py` from the frozen v1 data, the aging parameter file and the spread of the second fitness reading.", ""]
    if not provisional:
        lines += ["## The verdict", "",
                  f"The rule called fitness (M2 or fitness_only) in {result['n_called']} of the {result['n_networks']} networks with popularity and "
                  f"aging but without fitness, on {', '.join(versions)}; {result['n_undetermined']} of them were undetermined. D-06 fixed the "
                  "trigger before the first label: one network labelled M2 or fitness_only on any version changes the wording of the finding "
                  "(the first line of this note); an undetermined label does not, and is counted.", ""]
        if not result["triggered"]:
            lines += [f"This is a count over {result['n_networks']} networks, {n_seeds} per version, and not a rate.", ""]
    lines += ["## Labels", "",
              "Each row counts the labels of fitness-rule-3 over the networks of one version and cell. The last column quotes, unchanged, the label "
              "that the same rule gave the real pooled network of that version (results/rq2/fitness_{version}.csv); no new label is given to the "
              "real network here.", ""] + label_table(table, real)
    lines += ["", "## What the networks are", "",
              "Each network is grown by load.simulate on the arrival schedule of the version (every node arrives when a real node did), the "
              "attachment weight being (k + a)^beta times the measured aging factor of the age of the parent, a 12-step curve. "
              "pop_aging uses the joint row of the aging parameter file (its a, its beta and its curve, estimated together on the real network) "
              "and no fitness. pop_fitness_aging uses the beta = 1 row (the rule M3: popularity, fitness and aging) with a lognormal fitness "
              "of the sigma below. Seeds 401 to 410; the stream of a network is its label, so a rerun gives the same network.", "",
              "Their aging is separable (one curve for every degree) and uses the same 12 age bins as the estimator, so these networks cannot show "
              "whether an aging curve that differs by degree would read as fitness. " + (caveats["step_lag"] + " " if caveats.get("step_lag") else "")
              + "These networks were grown at the simulator's default step and the check was not rerun at the finer step, so whether the "
              "shift changes any label has not been tested. The labels are reported as the rule gives them, and the limit on an aging curve "
              "that differs by degree stands.", "",
              "| version | sigma planted in pop_fitness_aging | source |", "|---|---:|---|"]
    for version in versions:
        sigma, source = sigmas[version]
        lines.append(f"| {version} | {g3(sigma)} | {source} |")
    lines += ["", "The source aging_fitness is the spread of the beta = 1 row of the second fitness reading (results/rq2/aging_fitness.csv); "
              "fitness_params is the Phase 6 pooled sigma, used only when that spread is below the smallest plantable sigma or its phi fit "
              "did not converge.", "",
              "## The rule", "",
              f"Rule {fitness_rule.RULE_VERSION}, read from results/rq2/fitness_rule.csv through fitness_rule.thresholds_for and applied by "
              "fitness_rule.classify; no threshold, no statistic and no label of the rule was changed or added for this test. The thresholds "
              "of each version are in aging_rule.csv (t_phi, t_gain, t_kernel_beta, t_fe_beta).", "",
              "## The matched base models", "",
              f"The four matched base models, {', '.join(BASES[:-1])} and {BASES[-1]}, have no label in this block: the simulated networks "
              "carry no base subtrees, and the thresholds of the rule exist for the pooled four-family reading only, so a label of a matched "
              "base is undefined here.", "",
              "## Held out", "", heldout.HELD_OUT_DECLARATION, "", "## Run", "",
              "`python rq2_growth/aging_rule.py` (after `rq2_growth/aging.py`, `rq2_growth/aging_spread.py` and `rq2_growth/fitness_recovery.py`).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help=f"networks per version and cell, the first N of seeds 401 to 410 (default {len(SEEDS)})")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT_SENS, help="bootstrap replicates of the kernel interval of every network")
    ap.add_argument("--shuffles", type=int, default=holdout.N_SHUFFLES, help="within-cohort shuffles of the gain control of every network")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional and decide nothing; required for a subset or smaller settings")
    args = ap.parse_args()
    if not 1 <= args.seeds <= len(SEEDS):
        ap.error(f"--seeds must be between 1 and {len(SEEDS)}")
    for name, least in (("reps", 1), ("shuffles", 1), ("max_workers", 1)):
        if getattr(args, name) < least:
            ap.error(f"--{name.replace('_', '-')} must be at least {least}")
    partial = (set(args.versions) != set(load.VERSIONS) or args.seeds < len(SEEDS) or args.reps < bootstrap.N_BOOT_SENS
               or args.shuffles < holdout.N_SHUFFLES)
    if partial and not args.provisional:
        print(f"error: a --versions subset, fewer than {len(SEEDS)} seeds, {bootstrap.N_BOOT_SENS} replicates or {holdout.N_SHUFFLES} shuffles "
              "would write a final-looking verdict; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (a) the inputs, all read before anything is run: the rule table, the sigmas, the quoted real labels
    try:
        rule = fitness_rule.read_rule()
        fitness_rule.check_rule(rule)
        limits = {v: fitness_rule.thresholds_for(rule, v) for v in versions}
        sigmas = {v: aging_sim.rule_test_sigma(v) for v in versions}
        for version in versions:
            aging_sim.aging_point(version, "joint")
            aging_sim.aging_point(version, "beta1")
        real = {v: real_label(v) for v in versions}
        caveats = {"step_lag": aging_caveats.step_lag_sentence(STEP_SUBJECT, versions)}  # for the note only: a missing name stops the run
    except FileNotFoundError as e:
        print(f"error: {e} (the stages that write the inputs: rq2_growth/aging.py, aging_spread.py and fitness_recovery.py)", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    seeds = list(SEEDS[:args.seeds])
    print(f"note: {len(versions)} version(s), {args.seeds} seeds per cell, {args.reps} replicates, {args.shuffles} shuffles"
          f"{' (provisional)' if args.provisional else ''}; sigma " + ", ".join(f"{v} {sigmas[v][0]:.6f} ({sigmas[v][1]})" for v in versions), flush=True)

    # (b) one task per (version, cell, seed), collected by key
    keys = [(v, cell, seed) for v in versions for cell in CELLS for seed in seeds]
    specs = {key: {"version": key[0], "cell": key[1], "seed": key[2], "thresholds": limits[key[0]], "reps": args.reps,
                   "shuffles": args.shuffles} for key in keys}
    results, key = {}, keys[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    t0 = time.time()
    try:
        futures = {key: pool.submit(run_task, specs[key]) for key in keys}
        for key in keys:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {' '.join(str(k) for k in key)} done in {results[key]['seconds']:.0f}s"
                  f"{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {' '.join(str(k) for k in key)} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)
    print(f"note: {len(keys)} networks read in {time.time() - t0:.0f}s wall time", flush=True)

    # (c) the tables and the note
    try:
        table = table_frame([results[key]["row"] for key in keys], bool(args.provisional))
        numbers = numbers_frame([(STAGE, *row) for row in number_rows(table, args.seeds, args.reps, args.shuffles, bool(args.provisional), sigmas)])
        bad = [name for name in numbers["name"] if any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)]
        if bad:
            raise ValueError(f"a number name holds a held-out name (D-15): {sorted(set(bad))}")
        text = render_note(table, real, sigmas, args.seeds, bool(args.provisional), caveats=caveats)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(table, 'aging_rule', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_aging_rule', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / 'aging_rule.md')}")
    result = aging_verdict.verdict(table.to_dict("records"))
    print(f"result: {result['n_called']} of {result['n_networks']} networks without fitness called fitness, {result['n_undetermined']} undetermined"
          + ("" if args.provisional else f"; verdict: {aging_verdict.finding(result)}"))
    return 0


def real_label(version):
    """The committed label of the real pooled network of a version, read from fitness_{version}.csv and never recomputed (D-05)."""
    path = load.results_dir(RQ) / f"fitness_{version}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/fitness.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in ("reading", "label") if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    pooled = frame[frame["reading"] == "pooled"]
    if len(pooled) != 1 or pooled["label"].iloc[0] not in aging_verdict.LABELS:
        raise ValueError(f"{path} must have exactly one pooled row with a label of fitness-rule-3")
    return str(pooled["label"].iloc[0])


if __name__ == "__main__":
    sys.exit(main())
