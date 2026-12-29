"""RQ2 growth-model ladder, step 3: how fine must the simulator step for the rungs, under the measured parameters? (MODEL-03; D-07, D-08)

Run:   python rq2_growth/ladder_step.py [--max-workers 20]                     (the real run: 30 seeds, the default divisors)
       python rq2_growth/ladder_step.py --pilot --max-workers 20               (times one network per kind, prints the projection, grows nothing else)
       python rq2_growth/ladder_step.py --seeds 3 --divisors 1 2 --provisional  (a small trial; any other seeds or divisors need --provisional)
       There is no argument that sets a step, a rule or a parameter: the step follows from choose() below and a miss is a result (D-14 of Phase 7).
Input: the six committed parameter files of rq2lib.ladder (results/rq2/, HFG_RESULTS replaces results/) and the frozen network through load.py (HFG_DATA
       replaces data/) for the arrival schedule of each group. The real network is never measured: the only thing taken from it is the arrival
       schedule that every simulated network of the ladder is grown on. The stage refuses to start while validation_rule.SHAPE_DECISION is empty (D-07).
Steps: (a) every rung, grown at load.SIM_STEP divided by 1, 2, 4, ... for the rungs with an age curve (M3, the joint fit; divisors 1, 2, 4, 8, 16, 32)
       and by 1, 2, 4 for the five others, on no_swarm, pooled and per family, 30 seeds (ladder.STEP_SEEDS, 1401 to 1430), the same random labels at
       every divisor (a step and the next share their random numbers), one replicate file per network (block "step", rung "M3-d8" and so on);
       (b) per rung, step and statistic the shift of the median of the coarse ensemble from the finer one, over the 2.5 to 97.5% band of the finer
       ensemble (rq2lib.sim_stats.shift_ratio, the criterion of Phase 3): a step passes a statistic when the ratio is strictly below 1/4. Counted
       statistics: degree shape (distance of each network to the median curve of the finer ensemble, leave-one-out inside it), leaf share, top-10
       share, the mean of the monthly top-20 overlaps, and depth (the mean over the four families per seed). Shown, never counted: the shift of the
       median overlap, the young share and k_max over N. Each step is compared with the next finer one and with the finest one that was run;
       (c) choose(): per class the coarsest step whose shifts to the next finer and to the finest step pass for every rung of its class and every
       counted statistic on no_swarm, and whose shift to the next finer step passes on full and quant_collapsed too (only those two steps are grown
       there, and only for the candidate that is being tried); when no step passes, the finest one that was run, and the note says that no finer one
       stands beside it. One step per class is used for all three versions, the hold-out tests and the diagnostics.
Output: results/rq2/ladder_step.csv (version, class, rung, statistic, counted, divisor, against, shift, band, ratio, tolerance, passes), results/rq2/
       numbers_ladder_step.csv (chosen_divisor_{class}, chosen_step_{class}, checked_on_{class}, n_seeds, tolerance, rule_stamp, provisional, and per
       version and class the divisors that were run and the largest ratio), results/rq2/ladder_step.md; load.save_table, 8 significant digits, no date
       or time, rows in a fixed order, so the bytes do not depend on --max-workers. ladder_runs.chosen_step reads the numbers file for every later stage.
       Nothing here prints or writes a median or a value of the real network (D-07): the log holds counts, seconds, shifts and ratios of simulated
       statistics. The four matched base models have no rows: a simulated network has no base subtrees and this stage never reads the real network.
Coverage: seven rungs x five groups x three versions (full and quant_collapsed only at the candidate step and the next finer one) x 30 seeds.
Runtime and memory: seconds per no_swarm network with aging, measured in Phase 7: 7.7 at the default step, 14.8 at 1/2, 57 at 1/8; full about 1.4 times
       as long, quant_collapsed 1.05. --pilot times the real kinds on this machine and projects the CPU-hours and the peak memory before anything
       is grown. The run is resumable: a killed run continues from the finished replicate files (data/.cache/ladder/rep_step_*.npz).
Exit codes: 0 done; 1 an error (a parameter file or a replicate is missing, a task failed, the rule of D-07 is not closed); 2 a partial run without
       --provisional or a bad argument.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import ladder, ladder_runs, params, sim_stats, validation, validation_rule  # noqa: E402
from rq2lib.numbers import as_bool, numbers_frame  # noqa: E402

STAGE = "ladder_step"
RQ = "rq2"
FLOAT_FORMAT = "%.8g"       # written floats carry 8 significant digits, like the other RQ2 stages
MAX_WORKERS = 20            # other programs may share the machine
BASE_VERSION = "no_swarm"   # the step is chosen here and checked on the other two versions
CHECK_VERSIONS = ("full", "quant_collapsed")
CLASSES = ("aged", "aging_free")
CLASS_RUNGS = {"aged": ladder.AGED_RUNGS, "aging_free": tuple(r for r in ladder.RUNGS if r not in ladder.AGED_RUNGS)}
CLASS_LABELS = {"aged": "rungs with aging (M3 and the joint fit)", "aging_free": "rungs without aging (M0, M1, M1', M2, fitness without popularity)"}
AGED_DIVISORS = (1, 2, 4, 8, 16, 32)   # of load.SIM_STEP; 1/32 is the finest that is grown (about 200 to 250 s per network, extrapolated)
FREE_DIVISORS = (1, 2, 4)              # a rung without an age curve reads no clock at the first second of a batch, so it needs less
DEFAULT_DIVISORS = {"aged": AGED_DIVISORS, "aging_free": FREE_DIVISORS}
PILOT_RUNGS = {"aged": "M3", "aging_free": "M2"}   # the pilot times one rung of each class and scales by the number of rungs of the class
COUNTED = validation_rule.COUNTED   # degree_shape, leaf_share, top10_share, top20_overlap, depth
SHOWN = ("top20_overlap_median", "young_share", "kmax_over_n")   # written beside the counted ones, counted False
STATISTICS = COUNTED + SHOWN
COLUMNS = ("version", "class", "rung", "statistic", "counted", "divisor", "against", "shift", "band", "ratio", "tolerance", "passes")
NOT_CHECKED = "not checked: the finest step that was run"
CHECKED = "no_swarm, full, quant_collapsed"
BASES = params.BASE_LABELS   # the four matched base models


class Missing(RuntimeError):
    """A replicate file that the table needs is absent, unreadable or written under another stamp."""


# ---------------------------------------------------------------- classes, tasks, files
def class_of(rung):
    """"aged" for the rungs grown with an age curve (M3, the joint fit), "aging_free" for the others; ValueError for a rung that ladder.py does not define."""
    if rung not in ladder.RUNGS:
        raise ValueError(f"rung {rung!r} is not defined in ladder.py; the rungs are {ladder.RUNGS}")
    return "aged" if rung in ladder.AGED_RUNGS else "aging_free"


def step_tasks(version, rungs, divisors, seeds, groups=ladder.GROUPS):
    """The tasks of block "step" for these rungs, groups and divisors: file name rung "M3-d8", the random labels of rung "M3", step load.SIM_STEP / 8."""
    tasks = []
    for rung in rungs:
        for group in groups:
            spec = ladder.earlier_settings(version, group, rung)   # M1 and M2 as they were when the check was made; it was not run again after their correction
            for divisor in divisors:
                tasks.append(ladder_runs.make_task("step", version, group, f"{rung}-d{divisor}", seeds, spec=spec, step=load.SIM_STEP / divisor))
    return tasks


def first_tasks(seeds, divisors):
    """Every rung, group and divisor of both classes on no_swarm (divisors: {class: tuple})."""
    return [t for cls in CLASSES for t in step_tasks(BASE_VERSION, CLASS_RUNGS[cls], divisors[cls], seeds)]


def check_tasks(cls, divisor, finer, seeds):
    """The tasks for the check of a candidate on full and quant_collapsed: the rungs of its class, every group, the candidate and its next finer step."""
    return [t for version in CHECK_VERSIONS for t in step_tasks(version, CLASS_RUNGS[cls], (divisor, finer), seeds)]


def read_group(version, group, rung, divisor, seeds):
    """The replicate arrays of one (version, group, rung, divisor) in seed order; Missing when a file is absent or stale."""
    task = step_tasks(version, (rung,), (divisor,), seeds, groups=(group,))[0]
    found = [ladder_runs.read_of(task, s) for s in task["seeds"]]
    lost = [s for s, got in zip(task["seeds"], found) if got is None]
    if lost:
        raise Missing(f"{len(lost)} replicate file(s) missing for {ladder_runs.key_text(task, lost)} at step {task['step']:g}: run rq2_growth/ladder_step.py again")
    return found


def read_ensemble(version, rung, divisor, seeds):
    """The ensemble (see ensemble()) of one rung at one step on one version, from the replicate files of the pooled network and of the four families."""
    pooled = read_group(version, "pooled", rung, divisor, seeds)
    return ensemble(pooled, {family: read_group(version, family, rung, divisor, seeds) for family in params.FAMILIES})


# ---------------------------------------------------------------- statistics of one ensemble
def _finite_or_nan(function, values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    return float(function(values)) if len(values) else float("nan")


def ensemble(pooled, families):
    """{statistic: array with one value per seed, "curves": tail curves} of one rung at one step.

    pooled is the list of replicate arrays of the pooled network in seed order, families {family: list in the same order}. leaf_share, top10_share and
    kmax_over_n are read as they are; top20_overlap is the mean of the monthly overlaps (new children), top20_overlap_median their median (its median
    moves in steps of 0.05, which is why the mean counts); a network without a monthly list gives NaN, never 0. depth is the mean of mean_depth over the
    four families, per seed. young_share is young / young_hits, NaN without a hit. curves holds P(K >= x | K >= 1) of every network, padded with 0.
    """
    n = len(pooled)
    for family in params.FAMILIES:
        if len(families[family]) != n:
            raise ValueError(f"{family} has {len(families[family])} networks, the pooled group {n}")

    def scalar(reps, name):
        return np.array([float(rep[name]) for rep in reps], np.float64)

    hits = scalar(pooled, "young_hits")
    young = np.where(hits > 0, scalar(pooled, "young") / np.where(hits > 0, hits, 1.0), np.nan)
    return {"leaf_share": scalar(pooled, "leaf_share"), "top10_share": scalar(pooled, "top10_share"), "kmax_over_n": scalar(pooled, "kmax_over_n"),
            "top20_overlap": np.array([_finite_or_nan(np.mean, rep["overlap_new"]) for rep in pooled]),
            "top20_overlap_median": np.array([_finite_or_nan(np.median, rep["overlap_new"]) for rep in pooled]),
            "young_share": young, "depth": np.mean([scalar(families[f], "mean_depth") for f in params.FAMILIES], axis=0),
            "curves": validation.tail_curves([(rep["hist_k"], rep["hist_n"]) for rep in pooled])}


def shape_distances(coarse_curves, fine_curves):
    """(distances of the coarse networks, distances of the fine networks): the largest gap of each curve to the median curve of the finer ensemble.

    Curves are padded with 0 to a common length. A coarse network is measured against the median of all finer ones, a finer network against the median
    of the others (leave-one-out), as validation_rule.score_shape does for a simulated network (D-09): a network is never measured against a median that
    holds itself. Needs two finer networks at least.
    """
    coarse_curves, fine_curves = list(coarse_curves), list(fine_curves)
    if len(fine_curves) < 2:
        raise ValueError("the degree-shape distance needs at least two networks in the finer ensemble")
    width = max(len(row) for row in coarse_curves + fine_curves)
    coarse, fine = validation_rule._padded(coarse_curves, width), validation_rule._padded(fine_curves, width)
    median = np.median(fine, axis=0)
    return np.abs(coarse - median).max(axis=1), np.abs(fine - validation_rule._median_without_each(fine)).max(axis=1)


def compare(coarse, fine):
    """One dict per statistic (STATISTICS order): statistic, counted, shift, band, ratio, tolerance, passes, of the coarse ensemble against the finer one.

    shift, band and ratio are sim_stats.shift_ratio: the shift of the two medians over the 2.5 to 97.5% band of the finer ensemble. A value that is not
    finite is counted out (a network without a young hit); when none is left the ratio is NaN and the statistic does not pass.
    """
    rows = []
    for statistic in STATISTICS:
        if statistic == "degree_shape":
            c, f = shape_distances(coarse["curves"], fine["curves"])
        else:
            c, f = np.asarray(coarse[statistic], np.float64), np.asarray(fine[statistic], np.float64)
        c, f = c[np.isfinite(c)], f[np.isfinite(f)]
        shift, band, ratio = sim_stats.shift_ratio(c, f) if len(c) and len(f) else (float("nan"),) * 3
        rows.append({"statistic": statistic, "counted": statistic in COUNTED, "shift": shift, "band": band, "ratio": ratio,
                     "tolerance": sim_stats.TOLERANCE, "passes": sim_stats.passes(ratio)})
    return rows


def pairs_of(divisors):
    """The (divisor, against) pairs of one class on no_swarm: each step with the next finer one and with the finest one (once when they are the same)."""
    divisors = sorted(divisors)
    out = []
    for i, d in enumerate(divisors[:-1]):
        out.append((d, divisors[i + 1]))
        if divisors[i + 1] != divisors[-1]:
            out.append((d, divisors[-1]))
    return out


def table_rows(version, cls, pairs, seeds, cache):
    """The rows of the table for one version and class over the given (divisor, against) pairs, in rung and pair order; cache holds the ensembles."""
    def ens(rung, divisor):
        if (version, rung, divisor) not in cache:
            cache[(version, rung, divisor)] = read_ensemble(version, rung, divisor, seeds)
        return cache[(version, rung, divisor)]

    rows = []
    for rung in CLASS_RUNGS[cls]:
        for divisor, against in pairs:
            for row in compare(ens(rung, divisor), ens(rung, against)):
                rows.append({"version": version, "class": cls, "rung": rung, "divisor": divisor, "against": against, **row})
    return rows


# ---------------------------------------------------------------- the choice rule
def _clean(table):
    """A copy of the table with divisor and against as int, ratio as float and counted as bool (a table read from the csv has text everywhere)."""
    frame = pd.DataFrame(table).copy()
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"the table lacks the columns {missing}")
    frame["divisor"] = pd.to_numeric(frame["divisor"]).astype(int)
    frame["against"] = pd.to_numeric(frame["against"]).astype(int)
    frame["ratio"] = pd.to_numeric(frame["ratio"]).astype(float)
    frame["counted"] = frame["counted"].map(lambda v: as_bool(v))
    return frame


def _all_pass(rows):
    """True when every counted row of these rows has a ratio strictly below the tolerance (a ratio that is not a number does not pass)."""
    counted = rows[rows["counted"]]
    return bool(all(sim_stats.passes(r) for r in counted["ratio"]))


def _require(rows, version, cls, divisor, against):
    """ValueError naming the first (rung, counted statistic) that has no row for this version, class and pair."""
    for rung in CLASS_RUNGS[cls]:
        for statistic in COUNTED:
            hit = rows[(rows["rung"] == rung) & (rows["statistic"] == statistic) & (rows["divisor"] == divisor) & (rows["against"] == against)]
            if len(hit) != 1:
                raise ValueError(f"{version} {cls}: {len(hit)} rows for {rung} {statistic} at {divisor} against {against}, expected exactly 1")


def _rows(frame, version, cls, divisor=None, against=None):
    rows = frame[(frame["version"] == version) & (frame["class"] == cls)]
    if divisor is not None:
        rows = rows[(rows["divisor"] == divisor) & (rows["against"] == against)]
    return rows


def _divisors_of(frame, cls):
    base = _rows(frame, BASE_VERSION, cls)
    if base.empty:
        raise ValueError(f"the table has no row of {BASE_VERSION} for the {cls} rungs")
    return sorted(set(base["divisor"]) | set(base["against"]))


def candidates(table, cls):
    """The divisors of a class that pass on no_swarm, coarsest first, and the finest one last (it is the answer when none of the others stands).

    A step passes when, for every rung of the class and every counted statistic, its shift to the next finer step and its shift to the finest step stay
    below the tolerance. ValueError for a table that lacks one of those rows: a gap is never read as a pass.
    """
    frame = _clean(table)
    divisors = _divisors_of(frame, cls)
    out = []
    for i, d in enumerate(divisors[:-1]):
        needed = {divisors[i + 1], divisors[-1]}
        rows = _rows(frame, BASE_VERSION, cls)
        rows = rows[(rows["divisor"] == d) & rows["against"].isin(needed)]
        for against in needed:
            _require(rows, BASE_VERSION, cls, d, against)
        if _all_pass(rows):
            out.append(d)
    return out + [divisors[-1]]


def resolve(table, cls):
    """("chosen", divisor, checked_on) or ("check", divisor, next finer divisor) for one class.

    Goes through the candidates, coarsest first. The finest one is chosen without a check (checked_on says so). Any other candidate needs the shift to
    its next finer step on full and quant_collapsed: when a row of one of them fails, the candidate is dropped; when all pass, it is chosen; when rows
    are missing and none has failed, ("check", candidate, next finer) says which two steps are to be grown there.
    """
    frame = _clean(table)
    divisors = _divisors_of(frame, cls)
    for divisor in candidates(frame, cls):
        if divisor == divisors[-1]:
            return "chosen", divisor, NOT_CHECKED
        finer = divisors[divisors.index(divisor) + 1]
        seen = {v: _rows(frame, v, cls, divisor, finer) for v in CHECK_VERSIONS}
        for version, rows in seen.items():
            if not rows.empty:
                _require(rows, version, cls, divisor, finer)
        if any(not rows.empty and not _all_pass(rows) for rows in seen.values()):
            continue
        if all(not rows.empty for rows in seen.values()):
            return "chosen", divisor, CHECKED
        return "check", divisor, finer
    raise AssertionError("candidates() always ends with the finest step")


def decide(table):
    """{class: {"divisor": d, "checked_on": text}} from the rows of the three versions; ValueError when a candidate has not been checked yet."""
    out = {}
    for cls in CLASSES:
        status, divisor, extra = resolve(table, cls)
        if status == "check":
            raise ValueError(f"{cls}: step 1/{divisor} has not been compared with 1/{extra} on {' and '.join(CHECK_VERSIONS)} yet; the table is not complete")
        out[cls] = {"divisor": divisor, "checked_on": extra}
    return out


def choose(table):
    """{class: divisor of load.SIM_STEP}: the coarsest step that holds on no_swarm and against the next finer step on the other two versions (see resolve)."""
    return {cls: got["divisor"] for cls, got in decide(table).items()}


# ---------------------------------------------------------------- outputs
def _largest(frame, **where):
    """(ratio, row) of the counted row with the largest ratio (a ratio that is not a number counts as infinite); None for no rows."""
    rows = frame
    for column, value in where.items():
        rows = rows[rows[column] == value]
    rows = rows[rows["counted"]]
    if rows.empty:
        return None
    key = rows["ratio"].fillna(float("inf"))
    return rows.loc[key.idxmax()]


def table_frame(rows):
    """ladder_step.csv as a typed frame in the fixed order: version (load.VERSIONS), class, rung (ladder.RUNGS), statistic, divisor, against."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    order = {"version": {v: i for i, v in enumerate(load.VERSIONS)}, "class": {c: i for i, c in enumerate(CLASSES)},
             "rung": {r: i for i, r in enumerate(ladder.RUNGS)}, "statistic": {s: i for i, s in enumerate(STATISTICS)}}
    keys = pd.DataFrame({c: frame[c].map(order[c]) for c in order})
    keys["divisor"], keys["against"] = frame["divisor"], frame["against"]
    frame = frame.iloc[keys.sort_values(list(keys.columns), kind="stable").index].reset_index(drop=True)
    for column in ("divisor", "against"):
        frame[column] = frame[column].astype(int)
    for column in ("shift", "band", "ratio", "tolerance"):
        frame[column] = frame[column].astype(float)
    frame["counted"], frame["passes"] = frame["counted"].astype(bool), frame["passes"].astype(bool)
    return frame


def number_rows(frame, decided, n_seeds, provisional):
    """The numbers file: what ladder_runs.chosen_step reads, the settings, and per version and class the divisors that were run and the largest ratio."""
    rows = [("", "", "", "n_seeds", n_seeds), ("", "", "", "tolerance", sim_stats.TOLERANCE), ("", "", "", "sim_step_default", load.SIM_STEP),
            ("", "", "", "rule_stamp", validation_rule.rule_stamp()), ("", "", "", "provisional", bool(provisional)), ("", "", "", "n_rows", len(frame))]
    for cls in CLASSES:
        got = decided[cls]
        rows += [("", "", "", f"chosen_divisor_{cls}", got["divisor"]), ("", "", "", f"chosen_step_{cls}", load.SIM_STEP / got["divisor"]),
                 ("", "", "", f"checked_on_{cls}", got["checked_on"])]
        for version in load.VERSIONS:
            sub = frame[(frame["version"] == version) & (frame["class"] == cls)]
            if sub.empty:
                continue
            rows.append((version, "", cls, "divisors_run", " ".join(str(d) for d in sorted(set(sub["divisor"]) | set(sub["against"])))))
            top = _largest(frame, version=version, **{"class": cls})
            rows.append((version, "", cls, "largest_ratio", float(top["ratio"])))
            rows.append((version, "", cls, "largest_ratio_at", f"{top['rung']} {top['statistic']} {top['divisor']} against {top['against']}"))
    return rows


def listing(frame, cls):
    """Indented note lines for one class: every counted row of the table that does not pass, and the largest counted ratio among all other rows; no judgement."""
    rows = frame[(frame["class"] == cls) & frame["counted"]]
    failed = rows[[not sim_stats.passes(r) for r in rows["ratio"]]]
    lines = [f"  Rows that failed (counted statistics, ratio not below {sim_stats.TOLERANCE:g}):"]
    lines += [f"  - {r['version']} {r['rung']} {r['statistic']}: step 1/{r['divisor']} against 1/{r['against']}, ratio {r['ratio']:.3g}" for _, r in failed.iterrows()]
    if failed.empty:
        lines.append("  - none")
    rest = rows.drop(failed.index)
    if not rest.empty:
        top = rest.loc[rest["ratio"].idxmax()]
        lines.append(f"  Largest counted ratio among all other rows of the class: {top['ratio']:.3g} ({top['version']} {top['rung']} {top['statistic']}, "
                     f"step 1/{top['divisor']} against 1/{top['against']}).")
    return lines


def overlap_lines(frame, decided):
    """The section on the overlap: the criterion reads the mean of the monthly values, the scores their median; every shown row of the median that does not pass, from the table."""
    rows = frame[frame["statistic"] == "top20_overlap_median"]
    failed = rows[[not sim_stats.passes(r) for r in rows["ratio"]]]
    lines = ["## The overlap: the mean here, the median in the scores", "",
             "The top-20 overlap of a network enters this check as the mean of the monthly overlaps, because their median moves on a coarse grid. The validation table and the two "
             f"hold-out tests score the median. In ladder_step.csv the median is shown and not counted (top20_overlap_median). Its rows that do not pass (tolerance {sim_stats.TOLERANCE:g}):", ""]
    lines += [f"- {r['version']} {r['rung']}: step 1/{r['divisor']} against 1/{r['against']}, ratio {r['ratio']:.3g} (shift {r['shift']:.3g})" for _, r in failed.iterrows()] or ["- none"]
    lines.append("")
    for cls in CLASSES:
        mine = failed[(failed["class"] == cls) & (failed["divisor"] == decided[cls]["divisor"])]
        if len(mine):
            lines += [f"So with the median in place of the mean, the {CLASS_LABELS[cls].split(' (')[0]} would not have passed at the committed step 1/{decided[cls]['divisor']}. This was seen "
                      "after the scores; the step was not changed and no network was grown again because of it.", ""]
    return lines


def offset_lines():
    """The section that says with which a M1 and M2 were grown here (ladder.earlier_settings)."""
    return ["## Which offset M1 and M2 had here", "",
            "M1 and M2 were grown for this check with the offset a of the headline kernel row, which was fitted together with a free beta, and M2 with the fitness spread read under that kernel. On "
            "2026-12-27, after the scores, both were corrected to the a that is fitted at beta 1, the beta they grow with (ladder_params.csv). The check was not run again: its networks and its "
            "tables are those of the earlier offset, and the step it chose is used for the corrected rungs without a check of their own.", ""]


def render_note(frame, decided, n_seeds, provisional):
    """The text of ladder_step.md, from the table only: which class needs which step and why, the largest ratios, the checks, the caveats."""
    lines = ["# The simulator step of the ladder (plan 08-06)", ""]
    if provisional:
        lines += [f"**Provisional run: {n_seeds} seeds or a reduced list of steps; this table is not the committed choice.**", ""]
    lines += ["The batch-size check of Phase 3 was run again under the measured parameters of the ladder. Every rung was grown at the default step "
              f"({load.SIM_STEP:g}) divided by 1, 2, 4, ... (the rungs with an age curve up to 32, the others up to 4), pooled and per family, on no_swarm. "
              "A step passes a statistic when the shift of its median from the next finer step and from the finest one is strictly below a quarter of the "
              "2.5 to 97.5% band of the finer ensemble, for every rung of its class and every counted statistic (degree shape, leaf share, top-10 share, "
              "mean of the monthly top-20 overlaps, depth). The step is then compared with the next finer one on full and quant_collapsed as well. The step follows from the "
              "rule in `choose()`, which was committed before the run; it was not picked by hand and not after a score.", ""]
    lines += ["## Chosen steps", "", "| class | divisor | step | checked on |", "|---|---|---|---|"]
    for cls in CLASSES:
        got = decided[cls]
        lines.append(f"| {CLASS_LABELS[cls]} | {got['divisor']} | {load.SIM_STEP / got['divisor']:.6g} | {got['checked_on']} |")
    lines += [""]
    for cls in CLASSES:
        got = decided[cls]
        finest = max(set(frame[(frame["version"] == BASE_VERSION) & (frame["class"] == cls)]["against"]))
        coarse = [d for d in sorted(set(frame[(frame["version"] == BASE_VERSION) & (frame["class"] == cls)]["divisor"])) if d < got["divisor"]]
        why = (f"every coarser step ({', '.join(f'1/{d}' for d in coarse)}) failed a counted statistic of a rung against a finer step on one of the versions"
               if coarse else "the default step passes")
        if got["divisor"] == finest and coarse:
            why += f"; no step passed, so the finest one that was run (1/{finest}) is used and it has no finer one beside it, which means that convergence is not shown"
        lines.append(f"- {CLASS_LABELS[cls]}: step 1/{got['divisor']} of the default; {why}.")
        if coarse:
            lines += listing(frame, cls)
    lines += ["", "## Largest ratio per version, rung and step", "",
              "Ratio of the shift to the finer band; the rule needs every counted ratio below 0.25.", "",
              "| version | class | rung | step | against | largest counted ratio | statistic |", "|---|---|---|---|---|---|---|"]
    counted = frame[frame["counted"]]
    for (version, cls, rung, divisor, against), rows in counted.groupby(["version", "class", "rung", "divisor", "against"], sort=False):
        top = rows.loc[rows["ratio"].fillna(float("inf")).idxmax()]
        lines.append(f"| {version} | {cls} | {rung} | 1/{divisor} | 1/{against} | {top['ratio']:.3g} | {top['statistic']} |")
    lines += [""] + overlap_lines(frame, decided) + offset_lines() + ["## What this table is and is not", "",
              "- The design is 30 seeds per step (1401 to 1430). They calibrate the simulator and report no rung, so this stage does not claim the 100-seed "
              "requirement: 30 are enough for a shift criterion, because the random error of the difference between two medians of 30 networks is about 9% "
              "of the band while the tolerance is 25%, and a chance fail can only choose a finer step. No result of the run is reported as an ensemble."
              f" This run used {n_seeds} seeds.",
              "- This stage never reads the real network and prints no value of it: it holds shifts, bands and ratios of simulated statistics only (D-07).",
              f"- The four matched base models ({', '.join(BASES)}) have no rows here: a simulated network has no base subtrees, and the stage never "
              "reads the real network that would define them. The step is checked on the pooled network and on the four family networks.",
              "- A step that is chosen because it is the finest one that was run has no finer one beside it; the note above says when that happened. "
              "A class that passes at a coarser step shows convergence against the next finer step and against the finest one.",
              "- One step per class is used for all three versions, the hold-out tests and the diagnostics; the hold-out networks get no check of their own.",
              f"- Rule stamp of the closed degree-shape rule: {validation_rule.rule_stamp()}.", ""]
    return "\n".join(lines)


def result_line(cls, got, provisional):
    """The last log line of a class: its step, and either the versions it was checked on or that it was not checked."""
    where = got["checked_on"] if got["checked_on"] == NOT_CHECKED else f"checked on {got['checked_on']}"
    return (f"result: {cls}: step 1/{got['divisor']} of the default ({load.SIM_STEP / got['divisor']:.6g}), {where}"
            f"{' (provisional)' if provisional else ''}")


# ---------------------------------------------------------------- the run
def build_parser():
    """The argument parser: how many seeds, which divisors, how many workers; nothing that could set a step, a rule or a parameter."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=len(ladder.STEP_SEEDS), help=f"networks per cell, the first N of the seeds {ladder.STEP_SEEDS[0]} to "
                                                                              f"{ladder.STEP_SEEDS[-1]} (default {len(ladder.STEP_SEEDS)})")
    ap.add_argument("--divisors", type=int, nargs="+", default=None,
                    help=f"divisors of load.SIM_STEP to grow (default: {AGED_DIVISORS} with aging, {FREE_DIVISORS} without); a rung class takes those of its list")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {MAX_WORKERS})")
    ap.add_argument("--pilot", action="store_true", help="time one network per kind, print seconds, peak memory and projected hours, grow and write nothing else")
    ap.add_argument("--provisional", action="store_true", help="allow other seeds or divisors than the defaults; every output says it is provisional")
    return ap


def divisors_for(args, ap):
    """{class: divisors} for the arguments; a bad list ends the run through ap.error (exit 2)."""
    if args.divisors is None:
        return dict(DEFAULT_DIVISORS)
    if any(d < 1 for d in args.divisors) or len(set(args.divisors)) != len(args.divisors):
        ap.error("--divisors must be distinct positive whole numbers")
    out = {cls: tuple(d for d in sorted(args.divisors) if d in DEFAULT_DIVISORS[cls]) for cls in CLASSES}
    if any(len(v) < 2 for v in out.values()):
        ap.error(f"--divisors must leave at least two steps to compare for each class (allowed with aging: {AGED_DIVISORS}, without: {FREE_DIVISORS})")
    return out


def ordered(tasks):
    """The tasks with the finest steps first (the longest networks start first), otherwise in their order; the files do not depend on it."""
    return sorted(tasks, key=lambda t: -t["step"] ** -1)


def pilot_main(divisors, seeds, workers):
    """--pilot: one network per (version, class, group, divisor) of the representative rung of each class, and the projection of the whole run."""
    tasks = [t for version in load.VERSIONS for cls in CLASSES for t in step_tasks(version, (PILOT_RUNGS[cls],), divisors[cls], seeds)]
    got = ladder_runs.pilot(ordered(tasks), workers)
    seconds = {(k["version"], k["group"], k["rung"], round(1 / (k["step"] / load.SIM_STEP))): k for k in got["kinds"]}

    def cpu_hours(version, cls, divisor_list):
        rung, total = PILOT_RUNGS[cls], 0.0
        for group in ladder.GROUPS:
            for d in divisor_list:
                k = seconds[(version, group, f"{rung}-d{d}", d)]
                total += len(CLASS_RUNGS[cls]) * (len(seeds) * k["seconds"] + -(-len(seeds) // ladder_runs.CHUNK) * k["load_seconds"]) / 3600
        return total

    first = sum(cpu_hours(BASE_VERSION, cls, divisors[cls]) for cls in CLASSES)
    best = worst = 0.0
    for cls in CLASSES:
        ds = divisors[cls]
        for version in CHECK_VERSIONS:
            best += cpu_hours(version, cls, ds[:2])
            worst += sum(cpu_hours(version, cls, ds[i:i + 2]) for i in range(len(ds) - 1))
    print(f"note: projected, no_swarm first pass: {first:.1f} CPU-hours, {first / workers:.2f} hours on {workers} workers", flush=True)
    print(f"note: projected, checks on full and quant_collapsed: {best:.1f} CPU-hours when the default step passes, {worst:.1f} when every candidate "
          f"fails in turn; {best / workers:.2f} to {worst / workers:.2f} hours on {workers} workers", flush=True)
    print(f"note: projected, whole run: {first + best:.1f} to {first + worst:.1f} CPU-hours, {(first + best) / workers:.2f} to {(first + worst) / workers:.2f} "
          f"hours on {workers} workers, peak memory about {got['peak_gb']:.0f} GB (the {workers} largest pilot processes added)", flush=True)
    return 0


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.seeds <= len(ladder.STEP_SEEDS):
        ap.error(f"--seeds must be between 1 and {len(ladder.STEP_SEEDS)}")
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    divisors = divisors_for(args, ap)
    try:
        validation_rule.require_decision()   # D-07: no statistic of a network with aging is read before the rule of plan 08-05 is closed
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    seeds = ladder.STEP_SEEDS[:args.seeds]
    provisional = args.seeds != len(ladder.STEP_SEEDS) or divisors != DEFAULT_DIVISORS
    if provisional and not args.provisional and not args.pilot:
        print("error: fewer than 30 seeds or other steps than the defaults would write a final-looking table; pass --provisional", file=sys.stderr)
        return 2
    try:   # every parameter file is read before the first network is grown
        tasks = first_tasks(seeds, divisors)
        if args.pilot:
            return pilot_main(divisors, seeds, args.max_workers)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    cache, rows = {}, []
    try:
        ladder_runs.run(ordered(tasks), args.max_workers)
        for cls in CLASSES:
            rows += table_rows(BASE_VERSION, cls, pairs_of(divisors[cls]), seeds, cache)
        while True:   # one round per candidate that still has to be checked on full and quant_collapsed
            frame = table_frame(rows)
            asked = {cls: resolve(frame, cls) for cls in CLASSES}
            pending = {cls: (c, f) for cls, (status, c, f) in asked.items() if status == "check"}
            if not pending:
                break
            for cls, (candidate, finer) in pending.items():
                print(f"note: the {cls} step 1/{candidate} is checked against 1/{finer} on {' and '.join(CHECK_VERSIONS)}", flush=True)
            ladder_runs.run(ordered([t for cls, (c, f) in pending.items() for t in check_tasks(cls, c, f, seeds)]), args.max_workers)
            for cls, (candidate, finer) in pending.items():
                for version in CHECK_VERSIONS:
                    rows += table_rows(version, cls, [(candidate, finer)], seeds, cache)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Missing as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    decided = decide(frame)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(frame, decided, args.seeds, provisional)])
    note = render_note(frame, decided, args.seeds, provisional)
    for cls in CLASSES:
        for version in load.VERSIONS:
            top = _largest(frame, version=version, **{"class": cls})
            if top is not None:
                print(f"note: {cls} {version}: largest counted ratio {top['ratio']:.3g} ({top['rung']} {top['statistic']}, step 1/{top['divisor']} against "
                      f"1/{top['against']}), tolerance {sim_stats.TOLERANCE}", flush=True)
    print(f"wrote {load.save_table(frame, 'ladder_step', RQ, float_format=FLOAT_FORMAT)}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_step', RQ, float_format=FLOAT_FORMAT)}")
    path = load.results_dir(RQ) / "ladder_step.md"
    path.write_text(note, encoding="utf-8", newline="\n")
    print(f"wrote {path}")
    for cls in CLASSES:
        print(result_line(cls, decided[cls], provisional))
    return 0


if __name__ == "__main__":
    sys.exit(main())
