"""The per-version parameter file of the Phase 5 kernel stages (D-04): vocabulary, column layout, writer and typed reader.

results/rq2/params_{version}.csv is the contract that Phase 6 (fitness), Phase 7 (aging, Unsloth) and Phase 8 (the model
ladder) read. It is one long table: one row per fitted group x series x window x fit, in the fixed order of the vocabularies
below, with exactly one primary row per version: the pooled four-family network (multi-family nodes counted once), all parents,
the truncated headline fit, the family window (PRIMARY). That is the row load.simulate takes as its single (a, beta).

Reading of D-04 recorded here: the file holds every row the headline stage fits (the headline fit, the all-k sensitivity row
next to every headline row as D-01 asks, every group and series). The KERN-08 and D-15 sensitivity runs live in the one
robustness table of kernel_sensitivity, which read_sensitivity loads. This is a planner reading of D-04's "headline and
sensitivity fits" and is shown to the user for confirmation at the plan 05-12 checkpoint.

Columns (PARAM_COLUMNS, this order): the identifiers version, group, series, fit, window; the point estimates a, beta with their
percentile limits (two-way cluster bootstrap) and pi0 = Pi(0)/Pi(1) with its limits; a_at_bound and converged (False on a row
without a fit, which is not a failed fit: read them only where fit_note is empty, and filter on fit_note before counting
converged == False; fit_note says why a row has no fit, IN-04); k_min, k_trunc, min_parents (the thin-class cut-off),
n_classes_fit (classes with hits inside the fitted degrees), thin_event_share (events in thin classes over all events of the row), n_thin_below_k_trunc (thin
classes below k_trunc, the non-monotone case); n_hits (hits in the fit; 0 on a row whose every degree class is thin, which has no
estimate, fit_note says "no non-thin class ..."), n_edges_pool (edges whose parent is in the row's
pool, any date), edge_use_share (their ratio); the bootstrap: n_boot, n_boot_failed, n_boot_unconverged (replicates with a
finite beta whose fit failed the projected-gradient test; they stay in the limits), ci_type, beta_mean_boot, beta_sd_boot,
point_outside_iqr; the naive and design-effect-adjusted beta = 1 test: lr_naive, p_naive, deff_beta, lr_adj, p_adj; and the
stamps window_start, window_end, dates, official_md5, supplement_md5, provisional, is_primary. An empty cell is a missing number.

Read it only through read_params and primary_row: they convert every column explicitly (booleans through numbers.as_bool, so
the text "False" is never True), refuse a file with a missing or extra column and refuse a primary row count other than one.

The other tables of the stages are the same columns plus declared extra ones, and each has its own call (WR-02). read_params with
no extra columns refuses them, so a table with extras is read through the route that declares them, which still refuses any column
it does not declare:

    kernel_official_{version}.csv   read_official(version)      PARAM_COLUMNS + OFFICIAL_EXTRA
    kernel_sensitivity.csv          read_sensitivity()          PARAM_COLUMNS + SENSITIVITY_EXTRA, all three versions in one file
    any file with other extras      read_params(version, path, extra=(names of EXTRA_TYPES))

    rows = [dict(...)]                                # one dict per row, a value for every PARAM_COLUMNS name
    params.write_params(params.params_frame(rows), "full")
    row = params.primary_row("full")                  # pandas Series, typed; row["beta"], row["a"]
    official = params.read_official("full")           # official, community and all rows, main run and launch runs
    robustness = params.read_sensitivity()            # one row per version, group, series, window and run
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib.numbers import as_bool

RQ = "rq2"
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")  # the order of load.FAMILY_COLORS
BASE_LABELS = ("Llama-3.1-8B", "Mistral-7B", "Qwen2.5-7B", "Gemma-2-9B")  # the four matched base models
GROUP_ORDER = FAMILIES + ("pooled",) + tuple("base:" + label for label in BASE_LABELS) + ("whole",)
SERIES = ("all", "community", "official")
FITS = ("headline", "all_k", "k_ge_1")
WINDOWS = ("family", "base_25m", "lifetime")
PRIMARY = ("pooled", "all", "headline", "family")  # (group, series, fit, window) of the one primary row per version
FLOAT_FORMAT = "%.8g"  # the optimiser's last digits can differ across CPUs, so written floats carry 8 significant digits
PARAM_COLUMNS = (
    "version", "group", "series", "fit", "window", "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "pi0", "pi0_lo", "pi0_hi",
    "a_at_bound", "converged", "fit_note", "k_min", "k_trunc", "min_parents", "n_classes_fit", "thin_event_share",
    "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "edge_use_share", "n_boot", "n_boot_failed", "n_boot_unconverged",
    "ci_type", "beta_mean_boot", "beta_sd_boot", "point_outside_iqr", "lr_naive", "p_naive", "deff_beta", "lr_adj", "p_adj",
    "window_start", "window_end", "dates", "official_md5", "supplement_md5", "provisional", "is_primary")
TEXT_COLUMNS = ("version", "group", "series", "fit", "window", "fit_note", "ci_type", "window_start", "window_end", "dates",
                "official_md5", "supplement_md5")
BOOL_COLUMNS = ("a_at_bound", "converged", "point_outside_iqr", "provisional", "is_primary")
INT_COLUMNS = ("k_min", "k_trunc", "min_parents", "n_classes_fit", "n_thin_below_k_trunc", "n_hits", "n_edges_pool", "n_boot",
               "n_boot_failed", "n_boot_unconverged")
FLOAT_COLUMNS = tuple(c for c in PARAM_COLUMNS if c not in TEXT_COLUMNS + BOOL_COLUMNS + INT_COLUMNS)
OFFICIAL_EXTRA = ("run", "skip_days", "hits_removed_share")  # after PARAM_COLUMNS in kernel_official_{version}.csv
SENSITIVITY_EXTRA = ("run", "hits_removed", "hits_removed_share", "delta_beta", "delta_beta_lo", "delta_beta_hi",
                     "reference_n_boot")  # same, kernel_sensitivity.csv
EXTRA_TYPES = {"run": "text", "skip_days": "int", "hits_removed": "int", "reference_n_boot": "int", "hits_removed_share": "float",
               "delta_beta": "float", "delta_beta_lo": "float",
               "delta_beta_hi": "float"}  # the extra columns a reader may declare, and their types
ORDER_COLUMNS = (("group", GROUP_ORDER), ("series", SERIES), ("window", WINDOWS), ("fit", FITS))  # sort keys, in this order


def _round8(values):
    """Floats rounded to the 8 significant digits that are written, so a reader gets exactly what the CSV shows."""
    return values.astype(float).map(lambda v: float(format(v, ".8g")))


# ---------------------------------------------------------------- writer
def params_frame(rows):
    """DataFrame with PARAM_COLUMNS from one dict per row, typed, floats rounded to 8 digits, rows in the vocabulary order.

    Every dict needs a value for every column and no other key (ValueError naming the column); group, series, window and fit
    must be in their vocabularies. The sort is stable over group, series, window, fit.
    """
    frame = pd.DataFrame(list(rows))
    missing = [c for c in PARAM_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in PARAM_COLUMNS]
    if missing or extra:
        raise ValueError(f"params rows need exactly the PARAM_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(PARAM_COLUMNS)].copy()
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(str)
    for column in BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in FLOAT_COLUMNS:
        frame[column] = _round8(pd.to_numeric(frame[column]))
    keys = []
    for column, vocabulary in ORDER_COLUMNS:
        unknown = sorted(set(frame[column]) - set(vocabulary))
        if unknown:
            raise ValueError(f"{column} {unknown} is not in the vocabulary {list(vocabulary)}")
        keys.append(frame[column].map(vocabulary.index).to_numpy())
    order = np.lexsort(keys[::-1])  # lexsort sorts by its last key first, and it is stable
    return frame.iloc[order].reset_index(drop=True)


def write_params(frame, version):
    """Write params_{version}.csv to results/rq2 through load.save_table; exactly one primary row and one version in the frame."""
    if list(frame.columns) != list(PARAM_COLUMNS):
        raise ValueError("the frame must come from params_frame (PARAM_COLUMNS in order)")
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    if set(frame["version"]) != {version}:
        raise ValueError(f"every row of params_{version} must carry version {version!r}")
    primary_count = int(as_bool(frame["is_primary"]).sum())
    if primary_count != 1:
        raise ValueError(f"params_{version} needs exactly one primary row, the frame has {primary_count}")
    return load.save_table(frame, f"params_{version}", RQ, float_format=FLOAT_FORMAT)


# ---------------------------------------------------------------- reader
def _read_typed(path, extra):
    """The table at path with exactly PARAM_COLUMNS + extra, every column typed; ValueError for a missing or undeclared column."""
    unknown_declared = [c for c in extra if c not in EXTRA_TYPES]
    if unknown_declared:
        raise ValueError(f"extra columns {unknown_declared} are not declared in EXTRA_TYPES {sorted(EXTRA_TYPES)}")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/kernel_*.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    wanted = list(PARAM_COLUMNS) + list(extra)
    missing = [c for c in wanted if c not in frame.columns]
    undeclared = [c for c in frame.columns if c not in wanted]
    if missing or undeclared:
        what = "the PARAM_COLUMNS" if not extra else f"the PARAM_COLUMNS plus the declared extra {list(extra)}"
        raise ValueError(f"{path} does not have {what}: missing {missing}, unknown {undeclared}")
    frame = frame[wanted].copy()
    for column in BOOL_COLUMNS:
        frame[column] = as_bool(frame[column])
    for column in INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column])
    for column in extra:
        if EXTRA_TYPES[column] == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif EXTRA_TYPES[column] == "float":
            frame[column] = pd.to_numeric(frame[column])
    return frame


def read_params(version, path=None, extra=()):
    """The parameter file of a version as a typed DataFrame: text, bool, Int64 and float columns; an empty cell is NaN or <NA>.

    path None means results/rq2/params_{version}.csv (HFG_RESULTS applies). ValueError for a file with a missing or extra column
    or a boolean column that does not hold the text True or False. This is the supported way to read params_{version}.csv.
    extra is a tuple of declared extra columns (names in EXTRA_TYPES) that the file must carry after PARAM_COLUMNS; the default
    () keeps the behaviour of the plain file. A column that is not declared is still refused.
    """
    if path is None:
        if version not in load.VERSIONS:
            raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
        path = load.results_dir(RQ) / f"params_{version}.csv"
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found - run rq2_growth/kernel_families.py")
    return _read_typed(path, tuple(extra))


def read_official(version, path=None):
    """kernel_official_{version}.csv typed: PARAM_COLUMNS then run, skip_days (Int64) and hits_removed_share (float)."""
    if path is None:
        if version not in load.VERSIONS:
            raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
        path = load.results_dir(RQ) / f"kernel_official_{version}.csv"
    return _read_typed(path, OFFICIAL_EXTRA)


def read_sensitivity(path=None):
    """kernel_sensitivity.csv typed: PARAM_COLUMNS then run, hits_removed, hits_removed_share, delta_beta, delta_beta_lo, delta_beta_hi,
    reference_n_boot (the last two delta columns are the percentile limits of the paired difference to the headline row; IN-02).

    One file holds all three versions, so there is no version argument; ValueError for a version outside load.VERSIONS.
    """
    frame = _read_typed(load.results_dir(RQ) / "kernel_sensitivity.csv" if path is None else path, SENSITIVITY_EXTRA)
    unknown = sorted(set(frame["version"]) - set(load.VERSIONS))
    if unknown:
        raise ValueError(f"kernel_sensitivity has versions {unknown} outside {load.VERSIONS}")
    return frame


def primary_row(version, path=None):
    """The single is_primary row of a version as a Series; ValueError naming the count when it is not exactly one."""
    frame = read_params(version, path)
    rows = frame[frame["is_primary"]]
    if len(rows) != 1:
        raise ValueError(f"params_{version} has {len(rows)} primary rows, expected exactly 1")
    return rows.iloc[0]
