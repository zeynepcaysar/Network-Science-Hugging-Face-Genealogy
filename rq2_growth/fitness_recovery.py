"""RQ2 fitness recovery stage: the 2x2 matrix (preferential attachment yes/no x fitness yes/no) on the observed arrival schedule, and the
pre-registered rule table of fitness-rule-3 (DELIV-04 matrix part, FIT-03; D-07, D-08, D-09, U-4, U-5).

Run:   python rq2_growth/fitness_recovery.py [--versions full no_swarm quant_collapsed] [--n-calib 10] [--test-seeds 301 ... 310]
                                            [--reps 200] [--max-workers 1] [--provisional] [--null PATH]
       A subset of versions, another number of calibration seeds, other test seeds or fewer than 200 replicates need --provisional: the
       run then marks every row provisional and exits 2 without it, writing nothing. The test seeds may not be calibration seeds.
Input: the frozen network through load.py (HFG_DATA replaces data/) for the arrival schedule of each version; the primary row of
       params_{version}.csv for the a of the simulated nets; and results/rq2/fitness_null.csv (--null) for the M1 null: the pooled rows
       of the committed 20-seed M1 null of plan 06-04 (T_gain and the M1 part of T_phi; it is not rerun). The stage refuses a null file
       that is missing, provisional (in a full run) or short of 20 seeds. No fitness number of the real network is computed here (D-08):
       the real data enter only as the arrival schedule that the simulated nets replay.
Rule:  fitness-rule-3 (rq2lib.fitness_rule). The rule was amended twice, each time after it failed here and before the first real fitness
       run: fitness-rule-1 became fitness-rule-2 by U-4 (commit ec040d3: 46 of 50 asserted seeds, 8 of 12 separation
       checks) and fitness-rule-2 became fitness-rule-3 by U-5 (commit 85455d5: 47 of 50, 12 of 12, M2 7 of 10), which says
       "undetermined" when the two fitness signals disagree (06-CONTEXT.md).
Steps: (1) Calibration, per version, seeds 1..N: M0, M1, fitness-only (lognormal sigma 1), M2 (lognormal sigma 1) and the two weakest
       planted fitnesses, fitness-only and M2 with lognormal sigma 0.25 (CALIB_CELLS), are grown by load.simulate on
       load.arrivals_like of the version's four-family net (rq2lib.fitness_sim.simulate_cell) and read through the chain of
       rq2lib.fitness_sim (kernel refit, eta, NB2 phi, the D-05 hold-out gain and its single shuffle, the dedupe columns and the
       within-node FE statistic). M0 and M1 calibration seeds also run the two-way parent x uploader cluster bootstrap of the pooled
       kernel row (--reps replicates), because T_kernel_beta is placed between their lower limits; every other calibration seed is a
       point fit. With the pooled rows of the M1 null they set the four thresholds through rq2lib.fitness_rule.build_thresholds, each
       with its separation check and the share of the fitness seeds above it. (2) The asserted matrix, on MATRIX_VERSION (no_swarm,
       D-09) with the primary row's a: M0, M1, fitness-only lognormal sigma 1, fitness-only gamma shape 2 (the exact Polya case, a
       per-node eta from rng_for(labels, "gamma_eta")) and M2, 10 test seeds each (301 to 310). Every test seed is read like a
       calibration seed and also runs the kernel bootstrap (--reps replicates, the sensitivity default of kernel_recovery.py) and
       the shuffle control of the rule (rq2lib.holdout.N_SHUFFLES = 200 within-cohort shuffles, gain_shuffle_p95). (3) Power rows,
       secondary and not asserted: fitness-only and M2 with planted lognormal sigma 0.5 and 0.25, labelled by the same rule, on the
       same seeds. (4) Every test seed gets the label of the rule (rq2lib.fitness_rule.classify) with its version's thresholds.
       Streams are labels, ("fitness_recovery", version, cell, seed) for the simulation and the net key "fitness_recovery:<cell>:<seed>"
       for the bootstrap and the shuffles, so a rerun is bit-identical whatever --max-workers is.
Pass:  an asserted test seed is wrong when its label is neither the label of its plant nor an undetermined caused by the two fitness
       signals disagreeing (a disagreement is a miss of the plant, not a false claim); an undetermined caused by a signal that is not
       finite is wrong. The matrix passes when no asserted seed is wrong, in every cell, M2 included (the U-4 mark of 8 of 10 is gone).
       The number of right, undetermined and wrong seeds is reported per cell; an undetermined seed of M2 is fitness that was planted
       and not found, so the M2 right-count is the power of the rule at sigma 1. The per-estimator numbers, including the spurious
       kernel beta of the fitness-only cells, are reported and not asserted (D-07). fitness_rule.csv is written only when every
       separation check of every version holds (T_phi and T_gain with the 80% share of fitness_rule.PASS_SHARE) and no asserted seed is
       wrong. Otherwise the other tables are written, no rule table, and the exit code is 3: the rule is not retuned (D-08, U-4, U-5).
       Calibration and test seeds are disjoint (exit 1 on overlap), and no threshold reads a test seed or a real number.
Output (results/rq2/, HFG_RESULTS replaces results/): fitness_recovery.csv (one row per version, cell, role and seed; label, cause of an undetermined label, and for
       asserted rows passed and wrong), numbers_fitness_recovery.csv (thresholds, their separation checks, the share of fitness seeds
       above and what set each value, per version; per version, cell and role the seed counts, the means of the estimators, the share
       of seeds on the FE bound and the label counts; per asserted cell the right, undetermined and wrong counts),
       fitness_recovery.md (the note, generated from the tables, with the disclosure of both amendments) and, on full success only,
       fitness_rule.csv (the pre-registered rule table). Tables only through load.save_table, floats with 8 significant digits, no date
       or time of the run, so a rerun gives the same bytes.
       The rule table stores the numbers of calibration and test seeds in its integer columns (calibration_seeds, test_seeds); the seed
       ranges themselves are in the numbers file (test_seeds) and the note.
Coverage: calibration on three versions, the asserted matrix and the power rows on no_swarm. The known-tau aging recovery of DELIV-04 is
       delivered in Phase 7 with AGE-01. The four matched bases are not applicable here: simulated nets carry no matched-base subtrees.
Time:  about 41 minutes wall time with --max-workers 12 (54 tasks, 270 simulated nets, peak memory about 1.5 GB per worker; the slowest tasks are the
       full-version M1, M2 and sigma 0.25 calibration tasks at up to 21 minutes each, the asserted and power tasks take 3 to 14 minutes).
Exit codes: 0 done (rule table written); 1 an input or a task failed, or the seeds overlap (nothing is written); 2 a partial run without
       --provisional (nothing is written); 3 the tables were written and a separation check failed or an asserted seed is wrong (no rule table).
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
from rq2lib import bootstrap, fitness_rule, fitness_sim, holdout, kernel, note, official, params  # noqa: E402
from rq2lib.fitness_sim import PLANTS  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "fitness_recovery"
RQ = "rq2"
MATRIX_VERSION = "no_swarm"  # D-09: the asserted matrix and the power rows run on one version
CALIB_CELLS = ("M0", "M1", "fitness_only_lognormal", "M2", "fitness_only_lognormal_s0.25", "M2_s0.25")  # the gamma cell is asserted only
INTERVAL_CALIB = ("M0", "M1")      # calibration cells that run the kernel interval: T_kernel_beta is placed between their lower limits
WEAK_CELLS = ("fitness_only_lognormal_s0.25", "M2_s0.25")  # the weakest planted fitness: their smallest phi is the phi floor of T_phi
ASSERTED_CELLS = ("M0", "M1", "fitness_only_lognormal", "fitness_only_gamma2", "M2")
POWER_CELLS = ("fitness_only_lognormal_s0.5", "fitness_only_lognormal_s0.25", "M2_s0.5", "M2_s0.25")
N_CALIB = 10                       # calibration seeds 1..N_CALIB per version and calibration cell
TEST_SEEDS = tuple(range(301, 311))  # asserted and power seeds, disjoint from the calibration seeds (101 to 110 and 201 to 210 were read in the failed runs)
NULL_SEEDS = 20                    # M1 seeds per version in the committed fitness_null.csv (plan 06-04)
SEEDS_PER_TASK = 5                 # seeds of one cell that one worker process runs one after the other
ROLES = ("calibration", "asserted", "power")
OUTPUTS = ("fitness_recovery.csv", "fitness_rule.csv", "numbers_fitness_recovery.csv", "fitness_recovery.md")
CELL_ORDER = tuple(fitness_sim.CELL_SPECS)
LABELS = tuple(fitness_rule.LABELS.values()) + (fitness_rule.UNDETERMINED,)  # M0, M1, fitness_only, M2, undetermined
HANDOFF = "This stage delivers the 2×2 part of DELIV-04; the known-tau aging recovery is delivered in Phase 7 with AGE-01."
BASES = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")

COLUMNS = ("version", "cell", "seed", "role", "plant", "kernel_a", "kernel_beta", "kernel_beta_lo", "kernel_beta_hi", "kernel_n_boot",
           "fe_beta", "fe_converged", "fe_at_bound", "phi", "sd_log_eta", "n_selected", "hit_share", "gain", "gain_shuffle",
           "gain_shuffle_p95", "phi_dedupe", "gain_dedupe", "spearman_planted", "label", "cause", "fitness", "pa", "passed", "wrong",
           "provisional")
TEXT = ("version", "cell", "role", "plant", "label", "cause")
INTS = ("seed", "kernel_n_boot", "n_selected")
FLAGS = ("fe_converged", "fe_at_bound", "fitness", "pa", "passed", "wrong", "provisional")
SIGNAL_KEYS = ("kernel_a", "kernel_beta", "kernel_beta_lo", "kernel_beta_hi", "kernel_n_boot", "fe_beta", "fe_converged", "fe_at_bound",
               "phi", "sd_log_eta", "n_selected", "hit_share", "gain", "gain_shuffle", "gain_shuffle_p95", "phi_dedupe", "gain_dedupe",
               "spearman_planted")
MEAN_KEYS = ("kernel_beta", "kernel_beta_lo", "fe_beta", "phi", "gain", "gain_shuffle_p95")  # estimators whose per-(version, cell, role) mean is reported


# ---------------------------------------------------------------- tasks (one worker process each)
def run_task(spec):
    """Rows of one (version, cell, role) and some seeds: planted nets on the observed arrival schedule through the chain, plus seconds and peak memory."""
    t0 = time.time()
    version, cell, role = spec["version"], spec["cell"], spec["role"]
    schedule = load.arrivals_like(load.load_net(version, families=params.FAMILIES))
    # test seeds carry the kernel interval and the 200 shuffles; of the calibration seeds only M0 and M1 carry the interval (T_kernel_beta is
    # placed between their lower limits), the others are point fits
    reps = spec["reps"] if role != "calibration" or cell in INTERVAL_CALIB else 0
    n_shuffles = holdout.N_SHUFFLES if role != "calibration" else 0
    rows = []
    for seed in spec["seeds"]:
        sim = fitness_sim.simulate_cell(schedule, cell, spec["a"], (STAGE, version, cell, seed))
        prep = fitness_sim.prepare(sim, version, f"{STAGE}:{cell}:{seed}")
        signals = fitness_sim.reading_signals(prep, fe=True, kernel_ci_reps=reps, n_shuffles=n_shuffles)
        row = {"version": version, "cell": cell, "seed": seed, "role": role, "plant": PLANTS[cell], **{k: signals[k] for k in SIGNAL_KEYS}}
        print(f"note: {version} {cell} seed {seed} ({role}): kernel beta {signals['kernel_beta']:.4g}, fe beta {signals['fe_beta']:.4g}, "
              f"phi {signals['phi']:.4g}, gain {signals['gain']:.4g}, shuffle {signals['gain_shuffle']:.4g}, "
              f"shuffle p95 {signals['gain_shuffle_p95']:.4g}", flush=True)
        rows.append(row)
        del sim, prep
        gc.collect()
    return {"rows": rows, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- the null (M1 calibration)
def read_null(path, versions, full):
    """({version: pooled rows of the null as a DataFrame of floats}, md5 of the file); ValueError naming the problem.

    A full run needs every version with NULL_SEEDS seeds and no provisional row; a provisional run needs at least two pooled seeds.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path} not found - run rq2_growth/fitness_null.py first (the M1 null is the M1 calibration of the rule)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    need = ("version", "seed", "reading", "provisional", "kernel_beta", "phi", "gain", "gain_shuffle")
    absent = [c for c in need if c not in frame.columns]
    if absent:
        raise ValueError(f"{path} lacks the columns {absent}")
    pooled = frame[frame["reading"] == "pooled"]
    out = {}
    for version in versions:
        mine = pooled[pooled["version"] == version]
        if full and (mine["provisional"] != "False").any():
            raise ValueError(f"{path} has provisional rows for {version}; rerun fitness_null.py without --provisional")
        least = NULL_SEEDS if full else 2
        if len(mine) < least:
            raise ValueError(f"{path} has {len(mine)} pooled M1 seeds for {version}, {least} are needed")
        out[version] = mine[["seed", "kernel_beta", "phi", "gain", "gain_shuffle"]].apply(pd.to_numeric, errors="coerce").astype(float)
    return out, official.file_md5(path)


# ---------------------------------------------------------------- thresholds and labels
def calibration_cells(rows, null_rows, version):
    """(m1, m0, fitness_only, m2, m1_calibration, weak) for build_thresholds: {signal: array} per cell, from the calibration rows and the null rows."""
    cells = {}
    for cell in CALIB_CELLS:
        mine = [r for r in rows if r["version"] == version and r["role"] == "calibration" and r["cell"] == cell]
        cells[cell] = {s: np.array([r[s] for r in mine], np.float64) for s in fitness_rule.SIGNALS}
    m1 = {s: (null_rows[s].to_numpy(np.float64) if s in null_rows.columns else np.zeros(0)) for s in fitness_rule.SIGNALS}
    return (m1, cells["M0"], cells["fitness_only_lognormal"], cells["M2"], cells["M1"], {cell: cells[cell] for cell in WEAK_CELLS})


def label_row(row, thresholds):
    """The row with label, cause, fitness, pa and (for an asserted row) passed and wrong, read by the rule with the thresholds ({name: value}).

    passed is True when the label is the plant. wrong is True when the label is neither the plant nor an undetermined whose cause is
    signals_disagree (U-5): an undetermined from a signal that is not finite is wrong.
    """
    row.update(label="", cause="", fitness=None, pa=None, passed=None, wrong=None)
    if row["role"] == "calibration":
        return row
    if not all(np.isfinite(thresholds.get(name, np.nan)) for name in fitness_rule.THRESHOLDS):
        result = {"label": fitness_rule.UNDETERMINED, "cause": "not_finite", "fitness": None, "pa": None}
    else:
        result = fitness_rule.classify({s: row[s] for s in fitness_rule.SIGNALS}, thresholds)
    row.update(label=result["label"], cause=result["cause"], fitness=result["fitness"], pa=result["pa"])
    if row["role"] == "asserted":
        row["passed"] = bool(row["label"] == row["plant"])
        row["wrong"] = bool(not row["passed"] and row["cause"] != "signals_disagree")
    return row


def cell_counts(part):
    """(right, undetermined, wrong, seeds) of the asserted rows of one cell: right is the label of the plant, undetermined is an
    undetermined caused by the two fitness signals disagreeing, wrong is every other seed (including an undetermined from a signal that is
    not finite)."""
    return (int(part["passed"].eq(True).sum()), int(part["cause"].eq("signals_disagree").sum()), int(part["wrong"].eq(True).sum()), len(part))


def pass_marks(asserted):
    """{cell: (right, undetermined, wrong, seeds, met)} for the asserted cells of the table, in ASSERTED_CELLS order; met is no wrong seed."""
    out = {}
    for cell in ASSERTED_CELLS:
        right, undetermined, wrong, total = cell_counts(asserted[asserted["cell"] == cell])
        out[cell] = (right, undetermined, wrong, total, bool(total > 0 and wrong == 0))
    return out


# ---------------------------------------------------------------- tables
def typed_frame(rows, provisional):
    """fitness_recovery.csv as a typed frame: ordered by version, role, cell and seed; text as str, counts as Int64, flags as True/False/empty."""
    frame = pd.DataFrame([{c: r.get(c) for c in COLUMNS} for r in rows], columns=list(COLUMNS))
    frame["provisional"] = provisional
    order = np.lexsort((frame["seed"].to_numpy(), frame["cell"].map(CELL_ORDER.index).to_numpy(),
                        frame["role"].map(ROLES.index).to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()))
    frame = frame.iloc[order].reset_index(drop=True)
    for c in COLUMNS:
        if c in TEXT:
            frame[c] = frame[c].astype(str)
        elif c in INTS:
            frame[c] = pd.to_numeric(frame[c]).astype("Int64")
        elif c in FLAGS:
            frame[c] = frame[c].astype(object).where(frame[c].notna(), None)
        else:
            frame[c] = pd.to_numeric(frame[c]).astype(float)
    return frame


def groups_of(table):
    """[(version, cell, role, rows)] of the table in table order, one entry per (version, cell, role)."""
    out = []
    for (version, role, cell), part in table.groupby(["version", "role", "cell"], sort=False):
        out.append((version, cell, role, part))
    return out


def number_rows(table, rule_rows, args, rule_written, n_boot):
    """The numbers-file rows (version, family, series, name, value): thresholds, per-group summaries, pass counts and the run's settings."""
    out = [("", "", "", "n_calib", args.n_calib), ("", "", "", "test_seeds", ";".join(map(str, args.test_seeds))),
           ("", "", "", "n_boot", n_boot), ("", "", "", "rule_version", fitness_rule.RULE_VERSION),
           ("", "", "", "rule_written", bool(rule_written)), ("", "", "", "provisional", bool(args.provisional))]
    for version, rows in rule_rows.items():
        for row in rows:
            out += [(version, "", "", f"threshold_{row['threshold']}", row["value"]),
                    (version, "", "", f"separated_{row['threshold']}", row["separated"]),
                    (version, "", "", f"upper_share_{row['threshold']}", row["upper_share"]),
                    (version, "", "", f"set_by_{row['threshold']}", row["set_by"])]
    for version, cell, role, part in groups_of(table):
        out += [(version, cell, role, "n_seeds", len(part))]
        for key in MEAN_KEYS:
            out.append((version, cell, role, f"{key}_mean", float(pd.to_numeric(part[key]).mean(skipna=True)) if part[key].notna().any() else float("nan")))
        out.append((version, cell, role, "fe_at_bound_share", float(part["fe_at_bound"].eq(True).mean())))
        if role != "calibration":
            for label in LABELS:
                out.append((version, cell, role, f"n_label_{label}", int(part["label"].eq(label).sum())))
            for cause in fitness_rule.CAUSES[1:]:
                out.append((version, cell, role, f"n_cause_{cause}", int(part["cause"].eq(cause).sum())))
        if role == "asserted":
            right, undetermined, wrong, total = cell_counts(part)
            out += [(version, cell, role, "n_passed", right), (version, cell, role, "n_undetermined", undetermined),
                    (version, cell, role, "n_wrong", wrong), (version, cell, role, "pass_mark_met", bool(total > 0 and wrong == 0))]
        if role == "power":
            out.append((version, cell, role, "share_fitness", float(part["fitness"].eq(True).mean())))
    return out


# ---------------------------------------------------------------- the note
def bound_lines(rule_rows):
    """A sentence that names the versions whose kernel beta threshold rests on the lower bound of the kernel fit, or no lines."""
    on_bound = [version for version, rows in rule_rows.items()
                if any(r["threshold"] == "kernel_beta" and r["lower_edge"] <= kernel.BETA_MIN for r in rows)]
    if not on_bound:
        return []
    return [f"The kernel_beta threshold of {', '.join(on_bound)} is not comparable with that of the other versions: the interval of every M0 "
            f"calibration seed reaches the lower bound of the kernel fit (beta = {g3(kernel.BETA_MIN)}), so that bound is its lower edge. "
            "This threshold is read only when fitness is not found.", ""]


def g3(value):
    """Three significant digits, or 'n/a' for a missing value."""
    return "n/a" if value is None or not np.isfinite(float(value)) else format(float(value), ".3g")


AMENDMENT = (
    "## Amendments (U-4, U-5): fitness-rule-1 became fitness-rule-2, then fitness-rule-3", "",
    "The rule was amended twice, by the user's decisions U-4 and U-5 (06-CONTEXT.md), each time after it failed on simulated networks "
    "and before the first real fitness run (D-08; what the research had already seen of the real data by then is disclosed in "
    "checkpoint2.md, D-18). The failed runs are commit ec040d3, where fitness-rule-1 labelled 46 of 50 "
    "asserted test seeds as planted (every miss was an M2 seed read as M1) and 8 of 12 separation checks held, and commit 85455d5, "
    "where fitness-rule-2 labelled 47 of 50 as planted, all 12 separation checks held (12 of 12) and M2 stood at 7 of 10 against a mark "
    "of 8. In neither run was a seed falsely given an attachment or a fitness that was not planted.", "",
    "U-4, fitness-rule-1 to fitness-rule-2, four changes:", "",
    "1. The kernel beta threshold is the midpoint of the largest M0 and the smallest M1 calibration lower limit of the kernel beta "
    "interval, the statistic that the rule tests, and no longer of the point estimates. The M0 and M1 calibration seeds therefore run "
    "the interval, and M1 became a calibration cell of this stage.",
    "2. T_phi is the larger of the null edge over the M0 calibration seeds and the M1 null seeds together and a phi floor, the smallest "
    "phi of the calibration seeds of the weakest planted fitness (lognormal sigma 0.25, fitness-only and M2). The cell that holds the "
    "floor is named in the thresholds table (set by).",
    "3. The shuffle control is the 95th percentile of 200 within-cohort shuffles of eta (gain_shuffle_p95), not one shuffle.",
    "4. The pass mark: M0, M1 and both fitness-only cells needed every test seed labelled as planted; M2 (sigma 1) needed 8 of 10. "
    "In the separation checks of T_phi and T_gain every no-fitness value must be at or below the threshold and at least 80% of the "
    "calibration seeds of each sigma 1 fitness cell above it; the FE threshold and the kernel threshold stay strict checks. The test "
    "seeds moved from 101 to 110, which were viewed in the first failed run, to 201 to 210.", "",
    "Change 4 loosens the pass mark after a failure. Change 1 is not blind: the real kernel beta was already known from Phase 5 (pooled "
    "about 1.01, lower limit 0.92 to 0.95) when it was chosen. T_gain, T_fe_beta, the D-05 cutoff and score and the D-06 statistics were "
    "not changed by U-4.", "",
    "U-5, fitness-rule-2 to fitness-rule-3: in each of the three M2 misses of commit 85455d5 phi was above T_phi while the hold-out test "
    "failed, and fitness-rule-2 said attachment without fitness. fitness-rule-3 reads the two fitness signals as two tests, the phi "
    "test and the hold-out test. Both yes is fitness, both no is no fitness, and exactly one yes, in either direction, is "
    "undetermined: neither fitness nor attachment is read, and the reason names both tests and prints both attachment signals as "
    "information. The matrix passes when no asserted seed is wrong. An undetermined seed whose signals disagree is counted and reported "
    "per cell and is not wrong; an undetermined seed whose signal is not finite is wrong. The U-4 mark of 8 of 10 M2 seeds is gone. "
    "No threshold changed, and the separation checks, with their 80% share, are those of U-4. The calibration seeds stay 1 to 10 and the "
    "test seeds are 301 to 310, because 101 to 110 and 201 to 210 were viewed. U-5 was designed after seeing the misses of test seeds "
    "201 to 210 (seeds 203, 205 and 206), which is why it is tested on new seeds; it is also a change of what counts as a pass made "
    "after a failure. Nothing was retuned after this run was seen.", "",
    "What the undetermined count means: an undetermined M2 seed is fitness that was planted and not found, so the M2 right-count is the "
    "power of the rule at sigma 1; a rule that answers undetermined often is cautious, not powerful. The same holds for the "
    "fitness-only cells. In M0 and M1 an undetermined seed is a disagreement of the two signals on a net without fitness.", "",
    "Why M2 at sigma 1 is hard (a diagnosis on the calibration networks, not a result): one parent takes most of the held-out hits "
    "(42% to 96% on the calibration seeds), so the gain rests on one model and is sometimes negative or no better than its shuffles.", "")


def render_note(table, rule_rows, args, rule_written, n_boot):
    """The text of fitness_recovery.md, built only from the tables and the run's arguments (no time, no machine)."""
    asserted = table[table["role"] == "asserted"]
    n_assert, n_passed = len(asserted), int(asserted["passed"].eq(True).sum())
    n_undetermined, n_wrong = int(asserted["cause"].eq("signals_disagree").sum()), int(asserted["wrong"].eq(True).sum())
    marks = pass_marks(asserted)
    thresholds_ok = all(row["separated"] for rows in rule_rows.values() for row in rows)
    all_met = all(mark[4] for mark in marks.values())
    seeds = ", ".join(map(str, args.test_seeds))
    lines = ["# 2x2 recovery matrix and the pre-registered fitness rule (D-07, D-08, D-09, U-4, U-5)", ""]
    if args.provisional:
        lines += ["Provisional run: a subset of versions, another seed split or fewer than 200 replicates. The counts below are not the committed "
                  "result and a rule table written by it is refused by `rq2lib.fitness_rule.check_rule`.", ""]
    missed = [cell for cell, mark in marks.items() if not mark[4]]
    verdict = ("no asserted seed is wrong" if all_met
               else f"{', '.join(missed)} {'has' if len(missed) == 1 else 'have'} wrong seeds; they are listed in fitness_recovery.csv (wrong True)")
    lines += [f"On networks simulated by load.simulate on the observed arrival schedule of {MATRIX_VERSION} (the primary row's a), the "
              f"pre-registered rule ({fitness_rule.RULE_VERSION}) labels {n_passed} of {n_assert} asserted test seeds as planted, {n_undetermined} as "
              f"undetermined because the two fitness signals disagree, and {n_wrong} wrong: {verdict}. The "
              f"thresholds that do it {'all pass their separation checks' if thresholds_ok else 'do not all pass their separation checks (see the table below)'}, and "
              f"the rule table is {'written' if rule_written else 'not written'}. No fitness number of the real network is in this file (D-08).", "",
              "## The rule", "", fitness_rule.RULE_TEXT, ""]
    lines += list(AMENDMENT)
    lines += ["## Seeds", "",
              f"Calibration seeds 1 to {args.n_calib} (M0, M1, fitness-only lognormal sigma 1, M2 and the two sigma 0.25 cells, per version; M0 and "
              f"M1 with the kernel interval, the others point fits only) and the committed M1 null (results/rq2/fitness_null.csv, pooled rows) set "
              f"the thresholds. The test seeds are {seeds}; they are disjoint from the calibration seeds, so a seed that sets a threshold never "
              "tests it. Streams are labels, so a rerun is bit-identical.", "",
              "## Thresholds and their separation checks", "",
              "| version | threshold | value | set by | lower classes | lower edge | upper classes | upper edge | share of fitness seeds above | separated |",
              "|---|---|---:|---|---|---:|---|---:|---:|---|"]
    for version, rows in rule_rows.items():
        for r in rows:
            lines.append(f"| {version} | {r['threshold']} | {g3(r['value'])} | {r['set_by']} | {r['lower_classes']} (n {r['n_lower']}) | "
                         f"{g3(r['lower_edge'])} | {r['upper_classes']} (n {r['n_upper']}) | {g3(r['upper_edge'])} | {g3(r['upper_share'])} | "
                         f"{'yes' if r['separated'] else 'NO'} |")
    lines += ["", "T_phi and T_gain pass when every no-fitness value (M0 calibration seeds, M1 null seeds) is at or below the value and at least "
              "80% of the seeds of each sigma 1 fitness cell are above it (the share column is the smaller of the two cells; for the two "
              "midpoint thresholds it is the share of the upper class above the midpoint). The lower and upper edges are the largest "
              "no-fitness and the smallest fitness value. A failed check is stored and reported and the threshold is not moved.", ""]
    lines += bound_lines(rule_rows)
    lines += [f"## Asserted matrix ({MATRIX_VERSION}, label counts over {len(args.test_seeds)} test seeds)", "",
              "A seed is right when its label is the plant, undetermined when the two fitness signals disagree, and wrong otherwise "
              "(including an undetermined from a signal that is not finite). A cell meets its mark when it has no wrong seed.", "",
              "| cell | planted | " + " | ".join(LABELS) + " | right | undetermined (signals disagree) | wrong | met |",
              "|---|---|" + "---:|" * len(LABELS) + "---:|---:|---:|---|"]
    for cell in ASSERTED_CELLS:
        part = asserted[asserted["cell"] == cell]
        right, undetermined, wrong, n_seeds, met = marks[cell]
        lines.append(f"| {cell} | {PLANTS[cell]} | " + " | ".join(str(int(part["label"].eq(label).sum())) for label in LABELS)
                     + f" | {right} | {undetermined} | {wrong} | {'yes' if met else 'NO'} |")
    m2_right, _, _, m2_total, _ = marks["M2"]
    lines += ["", f"An undetermined M2 seed is fitness that was planted and not found, so the M2 right-count ({m2_right} of {m2_total}) is the power of "
              "the rule at sigma 1; it is not a success rate to read without the undetermined column.", ""]
    lines += ["", "## Per-estimator numbers (means over seeds; reported, not asserted)", "",
              "| version | role | cell | seeds | kernel beta | kernel beta lower limit | FE beta | phi | gain per hit | shuffle p95 | share on the FE bound |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for version, cell, role, part in groups_of(table):
        means = [g3(pd.to_numeric(part[k]).mean(skipna=True)) if part[k].notna().any() else "n/a" for k in MEAN_KEYS]
        lines.append(f"| {version} | {role} | {cell} | {len(part)} | {means[0]} | {means[1]} | {means[2]} | {means[3]} | {means[4]} | {means[5]} | "
                     f"{g3(part['fe_at_bound'].eq(True).mean())} |")
    fitness_only = asserted[asserted["cell"].isin(("fitness_only_lognormal", "fitness_only_gamma2"))]
    lines += ["", "## The kernel beta of the fitness-only cells is spurious", "",
              "The fitness-only cells plant no attachment (beta = 0 with a per-node fitness), yet the pooled kernel beta of their test seeds "
              f"has mean {g3(pd.to_numeric(fitness_only['kernel_beta']).mean())} (lower interval limit mean "
              f"{g3(pd.to_numeric(fitness_only['kernel_beta_lo']).mean())}): a spurious kernel beta, because gamma fitness without attachment is a "
              "birth process with intensity (k + s) / (b + t) and looks like linear attachment with hyperbolic aging. The kernel beta is "
              "reported for these cells and not asserted (D-07); the rule reads the within-node FE beta once fitness is found.", "",
              "## Share of seeds on the FE bound (research open question 3)", "",
              "The FE beta sits on its lower bound for many seeds of the cells without attachment; the share per version, cell and role is in "
              "the per-estimator table and in the numbers file as fe_at_bound_share. This is why the FE threshold is the midpoint between "
              "the largest fitness-only and the smallest M2 calibration value and not the fitness-only maximum plus its sd.", "",
              "## Kernel interval", "",
              f"The asserted and power seeds, and the M0 and M1 calibration seeds, also run the two-way parent x uploader cluster bootstrap of the pooled "
              f"kernel row with {n_boot} replicates (rough percentile limits, as in the kernel sensitivity rows); the real data use the 1,000-replicate "
              "interval of Phase 5. Simulated attachments are independent given the kernel, so these intervals have the width of an independent world. "
              "The asserted and power seeds also score 200 within-cohort shuffles of eta (the shuffle p95 column).", "",
              "## Power rows (secondary, not asserted)", "",
              "Fitness-only and M2 with planted lognormal sigma 0.5 and 0.25, labelled by the same rule.", "",
              "| cell | planted | seeds | share labelled fitness | " + " | ".join(LABELS) + " |", "|---|---|---:|---:|" + "---:|" * len(LABELS)]
    power = table[table["role"] == "power"]
    for cell in POWER_CELLS:
        part = power[power["cell"] == cell]
        lines.append(f"| {cell} | {PLANTS[cell]} | {len(part)} | {g3(part['fitness'].eq(True).mean()) if len(part) else 'n/a'} | "
                     + " | ".join(str(int(part["label"].eq(label).sum())) for label in LABELS) + " |")
    lines += ["", "## Scope", "", HANDOFF, "",
              f"The four matched bases, {', '.join(BASES[:-1])} and {BASES[-1]}, are not applicable to this block: simulated nets carry no "
              "matched-base subtrees, so there is nothing to read per base here; their real-data fitness rows are plan 06-12's.", "",
              "The simulated attachments are independent draws, so this matrix says what the estimators and the rule do in a world without "
              "uploader clustering. A label on the real data is read against these results, and is not proof of fitness or of attachment.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- thresholds, labels and output
def finish(rows, null_rows, null_md5, versions, args):
    """Thresholds from the calibration rows and the null, the label of every test seed, the tables and (on full success) the rule table.

    rows are the run rows (dicts with COLUMNS keys before label), null_rows {version: pooled null frame}, args needs n_calib, test_seeds,
    reps and provisional. Returns the exit code: 0 when the rule table was written, 3 when a separation check or an asserted cell failed.
    """
    rule_rows = {v: fitness_rule.build_thresholds(*calibration_cells(rows, null_rows[v], v)) for v in versions}
    values = {v: {r["threshold"]: r["value"] for r in rule_rows[v]} for v in versions}
    rows = [label_row(r, values[r["version"]]) for r in rows]
    table = typed_frame(rows, bool(args.provisional))
    asserted = table[table["role"] == "asserted"]
    n_assert, n_passed = len(asserted), int(asserted["passed"].eq(True).sum())
    n_undetermined, n_wrong = int(asserted["cause"].eq("signals_disagree").sum()), int(asserted["wrong"].eq(True).sum())
    marks = pass_marks(asserted)
    unseparated = [(v, r) for v in versions for r in rule_rows[v] if not r["separated"]]
    success = not unseparated and all(mark[4] for mark in marks.values())

    # write: the rule table only on full success, the other tables and the note always
    if success:
        extra = {"rule_version": fitness_rule.RULE_VERSION, "cutoff": fitness_rule.CUTOFF, "score": fitness_rule.SCORE,
                 "statistics": ";".join(fitness_rule.STATISTICS), "min_hits": fitness_rule.MIN_HITS, "calibration_seeds": args.n_calib,
                 "test_seeds": len(args.test_seeds), "null_md5": null_md5, "provisional": bool(args.provisional)}
        frame = fitness_rule.rule_frame([{"version": v, **r, **extra} for v in versions for r in rule_rows[v]])
        print(f"wrote {fitness_rule.write_rule(frame)}")
    n_boot = int(args.reps)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(table, rule_rows, args, success, n_boot)])
    print(f"wrote {load.save_table(table, 'fitness_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_fitness_recovery', RQ, float_format=params.FLOAT_FORMAT)}")
    print(f"wrote {note.write_note(render_note(table, rule_rows, args, success, n_boot), load.results_dir(RQ) / 'fitness_recovery.md')}")
    n_checks = sum(len(rows_) for rows_ in rule_rows.values())
    cells = ", ".join(f"{cell} {right} right/{undetermined} undetermined/{wrong} wrong" for cell, (right, undetermined, wrong, _, _) in marks.items())
    print(f"result: {n_passed} of {n_assert} asserted test seeds are labelled as planted, {n_undetermined} undetermined (signals disagree), "
          f"{n_wrong} wrong ({cells}); {n_checks - len(unseparated)} of {n_checks} separation checks hold")
    if success:
        return 0
    for version, r in unseparated:
        print(f"FAIL: {version} {r['threshold']}: threshold {r['value']:.4g} (set by {r['set_by']}) must lie between the {r['lower_classes']} maximum "
              f"{r['lower_edge']:.4g} and the {r['upper_classes']} minimum {r['upper_edge']:.4g}; share of fitness seeds above "
              f"{r['upper_share']:.3g}", file=sys.stderr)
    for cell, (right, undetermined, wrong, n_seeds, met) in marks.items():
        if not met:
            print(f"FAIL: {cell}: {wrong} of {n_seeds} asserted seeds are wrong ({right} right, {undetermined} undetermined)", file=sys.stderr)
    if n_wrong:
        failed = asserted[asserted["wrong"].eq(True)]
        print(f"note: {len(failed)} asserted seeds are wrong:\n"
              f"{failed[['version', 'cell', 'seed', 'plant', 'label', 'cause', 'kernel_beta_lo', 'fe_beta', 'phi', 'gain', 'gain_shuffle_p95']].to_string(index=False)}",
              file=sys.stderr)
    print("FAIL: no rule table written; the rule is not retuned (D-08, U-4, U-5)", file=sys.stderr)
    return 3


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions to calibrate (default: all three)")
    ap.add_argument("--n-calib", type=int, default=N_CALIB, help=f"calibration seeds 1..N per version and cell (default {N_CALIB})")
    ap.add_argument("--test-seeds", type=int, nargs="+", default=list(TEST_SEEDS),
                    help=f"asserted and power seeds, disjoint from the calibration seeds (default {TEST_SEEDS[0]} to {TEST_SEEDS[-1]})")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT_SENS,
                    help=f"bootstrap replicates of the kernel interval per test seed (default {bootstrap.N_BOOT_SENS}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="tasks run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true",
                    help="mark every row provisional; required for a subset, another seed split or fewer replicates than the default")
    ap.add_argument("--null", default=None, help="the M1 null table (default results/rq2/fitness_null.csv)")
    args = ap.parse_args()
    for name, least in (("n_calib", 2), ("reps", 1), ("max_workers", 1)):  # a threshold needs two calibration seeds
        if getattr(args, name) < least:
            ap.error(f"--{name.replace('_', '-')} must be at least {least}")
    args.test_seeds = sorted(set(args.test_seeds))
    if not args.test_seeds:
        ap.error("--test-seeds needs at least one seed")
    overlap = sorted(set(args.test_seeds) & set(range(1, args.n_calib + 1)))
    if overlap:
        print(f"error: the test seeds must be disjoint from the calibration seeds 1 to {args.n_calib}; {overlap} are in both "
              "(a seed that sets a threshold may not test it)", file=sys.stderr)
        return 1
    partial = (set(args.versions) != set(load.VERSIONS) or args.n_calib != N_CALIB or tuple(args.test_seeds) != TEST_SEEDS
               or args.reps < bootstrap.N_BOOT_SENS)
    if partial and not args.provisional:
        print("error: a subset of versions, another seed split or fewer than "
              f"{bootstrap.N_BOOT_SENS} replicates would write final-looking results; pass --provisional", file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]
    if MATRIX_VERSION not in versions:
        ap.error(f"--versions must include {MATRIX_VERSION}: the asserted matrix and the power rows run on it (D-09)")

    # (a) the inputs: the M1 null and the a of the simulated nets, read before anything is run
    null_path = Path(args.null) if args.null else load.results_dir(RQ) / "fitness_null.csv"
    try:
        null_rows, null_md5 = read_null(null_path, versions, full=not args.provisional)
        planted = {v: float(params.primary_row(v)["a"]) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # (b) one task per (version, cell, role, chunk of seeds); results are collected by key and assembled in order
    specs = []
    for version in versions:
        for cell in CALIB_CELLS:
            specs.append((version, cell, "calibration", list(range(1, args.n_calib + 1))))
    for cell in ASSERTED_CELLS:
        specs.append((MATRIX_VERSION, cell, "asserted", list(args.test_seeds)))
    for cell in POWER_CELLS:
        specs.append((MATRIX_VERSION, cell, "power", list(args.test_seeds)))
    tasks = [{"version": v, "cell": c, "role": r, "seeds": seeds[i:i + SEEDS_PER_TASK], "a": planted[v], "reps": args.reps}
             for v, c, r, seeds in specs for i in range(0, len(seeds), SEEDS_PER_TASK)]
    print(f"note: {len(tasks)} tasks, {sum(len(t['seeds']) for t in tasks)} simulated nets, {args.reps} replicates per test seed"
          f"{' (provisional)' if args.provisional else ''}", flush=True)
    results, task = {}, tasks[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = [pool.submit(run_task, t) for t in tasks]
        for task, future in zip(tasks, futures):
            result = future.result()
            results[(task["version"], task["cell"], task["role"], task["seeds"][0])] = result
            peak = result["peak_mb"]
            print(f"note: task {task['version']} {task['cell']} {task['role']} seeds {task['seeds'][0]}-{task['seeds'][-1]} done in "
                  f"{result['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}", flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {task['version']} {task['cell']} {task['role']} seeds {task['seeds']} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)
    rows = [row for result in results.values() for row in result["rows"]]

    return finish(rows, null_rows, null_md5, versions, args)


if __name__ == "__main__":
    sys.exit(main())
