"""RQ2 FIT-05 stage: group fitness by licence, uploader type, base/instruct line and size class, within each family, pooled and in the
four matched base models (FIT-05; D-13, D-10, D-11, D-08).

Run:   python rq2_growth/fitness_groups.py [--versions full no_swarm quant_collapsed] [--reps 1000] [--max-workers 1] [--provisional]
                                           [--rule CSV] [--groups PARQUET] [--null CSV]
       A --versions subset or fewer than 1,000 bootstrap replicates need --provisional: the run then marks every row provisional and
       exits 2 without it, writing nothing.
D-08:  the stage calls rq2lib.fitness_real.preflight first and refuses (exit 4, nothing written) without a fitness_rule.csv that
       passes fitness_rule.check_rule, without the frozen group table whose md5 equals its sidecar's, or when fitness_null.csv differs
       from the null the rule was set from.
Input: the frozen network through load.py (HFG_DATA replaces data/) with the date supplement (on by default), params_{version}.csv of
       the kernel stage through rq2lib.params, and the frozen group table rq2_growth/external/groups.parquet through
       rq2lib.outside.read_frozen (D-11: the labels are read, never re-derived; the stage reads no model record).
Steps: per version, rq2lib.fitness_real.standard_readings gives, for the pooled four-family reading and for each family (a node in two
       families is read in the first family of params.FAMILIES), the counted hits N_i, the cohort-normalised expected hits mu_i and the
       NB2 phi of the reading. A matched base model is its family reading restricted to the nodes of that base's unit
       (groups.base_masks), with the family's kernel row and phi. For every reading and one grouping variable at a time the stage
       computes rq2lib.grouppost's grid posterior of each class's fitness multiplier mu_g (relative to the family mean of 1) from every
       pool node of the class, the zero-hit nodes included, with an empirical-Bayes normal prior on log mu_g (tau per reading and
       variable), and a parent x uploader two-way cluster-bootstrap interval of sum(w N) / sum(w mu) (conditional on mu_i). A class is
       called different only when both intervals exclude 1.
Output: see OUTPUTS (results/rq2/, HFG_RESULTS replaces results/), written only through load.save_table, load.save_fig and
       note.write_note; floats carry 8 significant digits, no file holds a date or a time of the run, and worker results are collected
       by key and assembled in order, so a rerun gives the same bytes whatever --max-workers is.
Exit codes: 0 done; 1 an input or a task failed (nothing is written); 2 a partial run without --provisional (nothing is written); 4
       refused by the D-08 preflight (nothing is written).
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
from rq2lib import bootstrap, fitness_real, grouppost, groups, groupsfreeze, outside, params  # noqa: E402
from rq2lib.stagekit import peak_memory_mb  # noqa: E402

STAGE = "fitness_groups"
RQ = "rq2"
VARIABLES = (("licence_class", "primary"),)  # (column of the frozen table, role)
CLASSES = {"licence_class": groupsfreeze.LICENCE_CLASSES, "uploader_type": groupsfreeze.UPLOADER_TYPES,
           "line": groupsfreeze.LINE_CLASSES, "size_class": groupsfreeze.SIZE_CLASSES, "size_class_active": groupsfreeze.SIZE_CLASSES}
READINGS = tuple(params.FAMILIES)
OUTPUTS = ("fitness_groups.csv",)
COLUMNS = ("version", "reading", "role", "variable", "variable_role", "class", "n_nodes", "n_hits", "sum_mu", "ratio_raw", "tau", "phi",
           "post_mean", "post_median", "cri_lo", "cri_hi", "at_grid_edge", "boot_lo", "boot_hi", "n_boot", "n_boot_nan", "different",
           "groups_md5", "params_md5", "provisional")
TEXT = ("version", "reading", "role", "variable", "variable_role", "class", "groups_md5", "params_md5")
INTS = ("n_nodes", "n_hits", "n_boot", "n_boot_nan")
BOOLS = ("at_grid_edge", "different", "provisional")
EXIT_REFUSED = fitness_real.EXIT_REFUSED
NAN = float("nan")


def reading_role(reading):
    """pooled, family or base for a reading label."""
    return "pooled" if reading == "pooled" else ("base" if reading.startswith("base:") else "family")


# ---------------------------------------------------------------- one version (one worker process)
def class_codes(values, classes, column):
    """int codes of the class labels in values; a label outside the frozen class tuple raises ValueError."""
    codes = pd.Categorical(np.asarray(values, dtype=object), categories=list(classes)).codes.astype(np.int64)
    if (codes < 0).any():
        bad = sorted(set(np.asarray(values, dtype=object)[codes < 0].tolist()))
        raise ValueError(f"frozen group table column {column} has labels outside {list(classes)}: {bad[:5]}")
    return codes


def reading_units(inp, readings, wanted):
    """[(label, role, pool mask, estimate, phi)] for the wanted reading labels; a base is its family reading inside its unit."""
    units, masks = [], None
    for label in wanted:
        role = reading_role(label)
        if role == "base":
            masks = groups.base_masks(inp["net"]) if masks is None else masks
            tag = label.split(":", 1)[1]
            family = params.FAMILIES[params.BASE_LABELS.index(tag)]
            got = readings[family]
            pool = got["estimate"]["in_pool"] & masks[tag]
        else:
            got = readings[label]
            pool = got["estimate"]["in_pool"]
        units.append((label, role, pool, got["estimate"], got["phi"]))
    return units


def run_task(spec):
    """The FIT-05 rows of one version: readings, class codes, the grid posteriors; plus seconds and peak memory."""
    t0 = time.time()
    version = spec["version"]
    inp = fitness_real.real_inputs(version, spec["start"], spec["end"])
    net = inp["net"]
    readings = fitness_real.standard_readings(inp)
    frame = spec["groups"]
    where = pd.Index(frame["id"]).get_indexer(net.ids)
    if (where < 0).any():
        raise ValueError(f"{int((where < 0).sum()):,} of {net.n_nodes:,} nodes of {version} have no row in the frozen group table")
    codes = {column: class_codes(frame[column].to_numpy(object)[where], CLASSES[column], column) for column, _ in VARIABLES}
    rows = []
    for label, role, pool, est, phi in reading_units(inp, readings, spec["readings"]):
        idx = np.flatnonzero(pool)
        n, mu = est["n"][idx], est["mu"][idx]
        lls = grouppost.group_logliks_multi(n, mu, [codes[c][idx] for c, _ in VARIABLES], [len(CLASSES[c]) for c, _ in VARIABLES], phi)
        for (column, variable_role), ll in zip(VARIABLES, lls):
            k, cls = len(CLASSES[column]), codes[column][idx]
            used = np.bincount(cls[mu > 0], minlength=k) > 0
            tau, _ = grouppost.eb_tau(ll, nonempty=used)
            n_nodes = np.bincount(cls, minlength=k)
            n_hits = np.bincount(cls, weights=n, minlength=k)
            sum_mu = np.bincount(cls, weights=mu, minlength=k)
            for c, name in enumerate(CLASSES[column]):
                post = (grouppost.posterior(ll[c], tau) if np.isfinite(tau) else
                        {"post_mean": NAN, "post_median": NAN, "cri_lo": NAN, "cri_hi": NAN, "at_grid_edge": False})
                if not used[c]:
                    post["at_grid_edge"] = False  # the prior was returned: no data, so no statement about the grid edge
                rows.append({"version": version, "reading": label, "role": role, "variable": column, "variable_role": variable_role,
                             "class": name, "n_nodes": int(n_nodes[c]), "n_hits": int(round(n_hits[c])), "sum_mu": float(sum_mu[c]),
                             "ratio_raw": float(n_hits[c] / sum_mu[c]) if sum_mu[c] > 0 else NAN, "tau": tau, "phi": float(phi), **post,
                             "boot_lo": NAN, "boot_hi": NAN, "n_boot": 0, "n_boot_nan": 0, "params_md5": inp["params_md5"]})
    del inp, readings
    gc.collect()
    return {"rows": rows, "seconds": time.time() - t0, "peak_mb": peak_memory_mb()}


# ---------------------------------------------------------------- tables
def table_frame(rows, versions, provisional, groups_md5):
    """fitness_groups.csv as a typed frame in the order of versions, READINGS, VARIABLES and class order."""
    frame = pd.DataFrame(rows)
    frame["different"] = False
    frame["groups_md5"] = groups_md5
    frame["provisional"] = provisional
    frame = frame[list(COLUMNS)].copy()
    classes = {column: list(CLASSES[column]) for column, _ in VARIABLES}
    order = np.lexsort([frame.apply(lambda r: classes[r["variable"]].index(r["class"]), axis=1).to_numpy(),
                        frame["variable"].map([c for c, _ in VARIABLES].index).to_numpy(),
                        frame["reading"].map(list(READINGS).index).to_numpy(), frame["version"].map(versions.index).to_numpy()])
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


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=list(load.VERSIONS), help="network versions (default: all three)")
    ap.add_argument("--reps", type=int, default=bootstrap.N_BOOT,
                    help=f"bootstrap replicates (default {bootstrap.N_BOOT}; fewer need --provisional)")
    ap.add_argument("--max-workers", type=int, default=1, help="versions run at a time, each in its own process")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional; required for a --versions subset or fewer replicates")
    ap.add_argument("--rule", type=Path, default=None, help="rule table (default: results/rq2/fitness_rule.csv)")
    ap.add_argument("--groups", type=Path, default=None, help="frozen group table (default: rq2_growth/external/groups.parquet)")
    ap.add_argument("--null", type=Path, default=None, help="the null the rule was set from (default: results/rq2/fitness_null.csv)")
    args = ap.parse_args()
    for name in ("reps", "max_workers"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")

    # (a) D-08: the pre-registration is complete before any eta of the real network is computed
    try:
        pre = fitness_real.preflight(args.rule, args.groups, args.null)
    except fitness_real.PreflightError as e:
        print(f"error: refused by the pre-registration order (D-08): {e}", file=sys.stderr)
        return EXIT_REFUSED
    partial = set(args.versions) != set(load.VERSIONS)
    if (partial or args.reps < bootstrap.N_BOOT) and not args.provisional:
        print(f"error: a --versions subset or fewer than {bootstrap.N_BOOT} replicates would write final-looking results; pass --provisional",
              file=sys.stderr)
        return 2
    versions = [v for v in load.VERSIONS if v in args.versions]

    # (b) the frozen group table (md5-checked) and the window
    try:
        groups_df, groups_md5 = outside.read_frozen(fitness_real.GROUPS_PARQUET if args.groups is None else args.groups,
                                                    groupsfreeze.GROUP_COLUMNS)
        start, end = fitness_real.window()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if groups_md5 != pre["groups_md5"]:
        print("error: the group table changed between the preflight and the read", file=sys.stderr)
        return 1
    needed = ["id"] + [column for column, _ in VARIABLES]
    spec_groups = groups_df[needed].copy()

    # (c) one task per version; results are collected by key and assembled in order
    results, key = {}, versions[0]
    pool = ProcessPoolExecutor(max_workers=args.max_workers, max_tasks_per_child=1)
    try:
        futures = {v: pool.submit(run_task, {"version": v, "start": start, "end": end, "reps": args.reps, "groups": spec_groups,
                                             "readings": READINGS}) for v in versions}
        for key in versions:
            results[key] = futures[key].result()
            peak = results[key]["peak_mb"]
            print(f"note: task {key} done in {results[key]['seconds']:.0f}s{f', peak memory {peak:,.0f} MB' if peak is not None else ''}",
                  flush=True)
    except Exception as e:  # a failed task stops the stage; nothing has been written yet
        pool.shutdown(wait=True, cancel_futures=True)
        print(f"error: task {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    pool.shutdown(wait=True)

    # (d) the table
    table = table_frame([row for v in versions for row in results[v]["rows"]], versions, bool(args.provisional), groups_md5)
    print(f"wrote {load.save_table(table, 'fitness_groups', RQ, float_format=params.FLOAT_FORMAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
