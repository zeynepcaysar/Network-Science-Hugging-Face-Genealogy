"""The Phase 8 aging parameter file (AGE-01; D-01, D-02): layout, writer, refusing reader, the aging spec for load.simulate, the point stamp.

results/rq2/aging_params_{version}.csv is the contract that Phase 8 (the model ladder) and the aging controls of this phase read, so
its layout is costly to change. It has one row per (group, fit, age bin): the group is "pooled" (the four families pooled, the
dated parents only), the fit is "joint" (the kernel (k + a)^beta and the aging curve fitted together, beta free) or "beta1" (beta
fixed at 1, a and the curve refitted: the row Phase 8's M3 reads), and the bins are the 12 steps of agefit.AGE_EDGES_DAYS_FINE. The
per-bin columns are bin, age_bin (text such as 30-60d), edge_lo_days, edge_hi_days (empty for the last bin), value (the aging factor
relative to the reference bin ref_bin, which is exactly 1), value_lo, value_hi (percentile limits), hits and n_parents (the hits of
the fit in the bin and the distinct parents that have one). The per-fit columns repeat on every row of a fit: a, a_lo, a_hi, beta,
beta_lo, beta_hi, beta_fixed, ref_bin, k_trunc (the headline cut-off of the degrees the fit uses), n_hits, hit_share (n_hits over
the edges of the pool of dated parents: the coverage the fit states, AGE-01), parents ("dated": the rep["delayed"] parents are
left out of hits and exposure, degrees untouched), n_boot, n_boot_failed, converged, window_start, window_end, supplement_md5,
estimator and provisional. A bin without exposure has an empty value; a bin with exposure and no hit has value 0.

Values are relative rates, not probabilities: only ratios between bins mean anything, and load.simulate ignores the overall scale.
The curve is an average over degrees, a step function: it is not the aging curve of every model.

    rows = read_aging_params("no_swarm")
    m3 = fit_rows(rows, "beta1")                                                                  # candidate 1: beta = 1 and aging
    net = load.simulate(schedule, "M3", a=kernel_point(m3)["a"], eta=eta, aging=aging_spec(m3), seed=labels)
    joint = fit_rows(rows, "joint")                                                               # candidate 2: the joint fit
    net = load.simulate(schedule, None, **kernel_point(joint), eta=eta, aging=aging_spec(joint), seed=labels)

point_id(rows) is an md5 of the a, beta and every value of one fit written with 8 significant digits: a stage that used the file
records it, so a later rewrite of the file (the final run with 1,000 replicates has the same point values; only the limits move)
can be told from a different curve. read_aging_params refuses a missing or unknown column, a file of another version, an unknown
group or fit, a (group, fit) with a duplicate or missing bin, edges that do not start at 0 or do not increase, a bin text or an
upper edge that does not follow from the edges, a reference value other than 1, a per-fit column that changes within a fit, a
beta1 row whose beta is not 1 or whose beta_fixed is not True, and a joint row with beta_fixed True. aging_spec raises
ValueError for a fit that cannot give a spec.
check_aging_params_frame(frame, version) is the check of write_aging_params without the write, so a stage can refuse a frame before its first write.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import agefit, params
from rq2lib.numbers import as_bool

RQ = "rq2"
GROUPS = ("pooled",)
FITS = ("joint", "beta1")
PARENTS = "dated"
N_BINS_OF = {"pooled": agefit.N_BINS}  # bins of a group: the 12 steps of agefit.AGE_EDGES_DAYS_FINE
AGING_PARAM_COLUMNS = (
    "version", "group", "fit", "bin", "age_bin", "edge_lo_days", "edge_hi_days", "value", "value_lo", "value_hi", "hits", "n_parents",
    "a", "a_lo", "a_hi", "beta", "beta_lo", "beta_hi", "beta_fixed", "ref_bin", "k_trunc", "n_hits", "hit_share", "parents", "n_boot",
    "n_boot_failed", "converged", "window_start", "window_end", "supplement_md5", "estimator", "provisional")
TYPES = {"version": "text", "group": "text", "fit": "text", "bin": "int", "age_bin": "text", "edge_lo_days": "float",
         "edge_hi_days": "float", "value": "float", "value_lo": "float", "value_hi": "float", "hits": "int", "n_parents": "int",
         "a": "float", "a_lo": "float", "a_hi": "float", "beta": "float", "beta_lo": "float", "beta_hi": "float",
         "beta_fixed": "bool", "ref_bin": "int", "k_trunc": "int", "n_hits": "int", "hit_share": "float", "parents": "text",
         "n_boot": "int", "n_boot_failed": "int", "converged": "bool", "window_start": "text", "window_end": "text",
         "supplement_md5": "text", "estimator": "text", "provisional": "bool"}
PER_BIN = ("bin", "age_bin", "edge_lo_days", "edge_hi_days", "value", "value_lo", "value_hi", "hits", "n_parents")
PER_FIT = tuple(c for c in AGING_PARAM_COLUMNS if c not in PER_BIN)  # repeated on every row of a fit; constant within it
POINT_DIGITS = ".8g"  # the digits of the point stamp: the digits the file carries


def _round8(values):
    """Floats rounded to the 8 significant digits that are written, so a reader gets exactly what the CSV shows."""
    return values.astype(float).map(lambda v: float(format(v, ".8g")))


def _number_text(value):
    return str(int(value)) if float(value) == int(value) else format(float(value), "g")


def bin_labels(edge_lo_days):
    """The text of every bin from its lower edges (days): 0-1d, 1-3d, ..., 730d+."""
    edges = [float(e) for e in edge_lo_days]
    return [f"{_number_text(lo)}-{_number_text(hi)}d" for lo, hi in zip(edges[:-1], edges[1:])] + [f"{_number_text(edges[-1])}d+"]


# ---------------------------------------------------------------- checks shared by writer and reader
def _check_frame(frame, version, where):
    """Refuse a typed frame that breaks the contract (see the module docstring); ValueError names `where`."""
    if set(frame["version"]) != {version}:
        raise ValueError(f"{where} holds version {sorted(set(frame['version']))}, expected {version!r}")
    unknown = sorted(set(frame["group"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"{where} has group {unknown} outside GROUPS {list(GROUPS)}")
    unknown = sorted(set(frame["fit"]) - set(FITS))
    if unknown:
        raise ValueError(f"{where} has fit {unknown} outside FITS {list(FITS)}")
    for group in sorted(set(frame["group"])):
        edges_seen = None
        for fit in FITS:
            part = frame[(frame["group"] == group) & (frame["fit"] == fit)]
            if not len(part):
                raise ValueError(f"{where} has no {fit!r} rows for group {group!r}")
            bins_found = sorted(part["bin"].astype(int))
            if len(bins_found) != len(set(bins_found)):
                raise ValueError(f"{where}: group {group!r} fit {fit!r} has a bin twice")
            if bins_found != list(range(N_BINS_OF[group])):
                raise ValueError(f"{where}: group {group!r} fit {fit!r} has bins {bins_found}, expected 0..{N_BINS_OF[group] - 1}")
            part = part.sort_values("bin")
            lo = part["edge_lo_days"].to_numpy(float)
            hi = part["edge_hi_days"].to_numpy(float)
            if not np.isfinite(lo).all() or lo[0] != 0 or (np.diff(lo) <= 0).any():
                raise ValueError(f"{where}: the edges of {group!r} {fit!r} must start at 0 and increase strictly")
            if not (np.array_equal(hi[:-1], lo[1:]) and np.isnan(hi[-1])):
                raise ValueError(f"{where}: edge_hi_days of {group!r} {fit!r} must be the next lower edge, empty for the last bin")
            if list(part["age_bin"]) != bin_labels(lo):
                raise ValueError(f"{where}: age_bin of {group!r} {fit!r} does not follow from the edges")
            if edges_seen is not None and not np.array_equal(edges_seen, lo):
                raise ValueError(f"{where}: the two fits of group {group!r} have different edges")
            edges_seen = lo
            for column in PER_FIT:
                if part[column].nunique(dropna=False) != 1:
                    raise ValueError(f"{where}: column {column!r} changes within group {group!r} fit {fit!r}")
            first = part.iloc[0]
            if first["parents"] != PARENTS:
                raise ValueError(f"{where}: parents must be {PARENTS!r}, not {first['parents']!r}")
            ref = int(first["ref_bin"])
            if not 0 <= ref < len(part):
                raise ValueError(f"{where}: ref_bin {ref} is outside the bins of {group!r} {fit!r}")
            if float(part["value"].iloc[ref]) != 1.0:
                raise ValueError(f"{where}: the reference bin {ref} of {group!r} {fit!r} must have value 1, not {part['value'].iloc[ref]}")
            if (part["value"].dropna() < 0).any():
                raise ValueError(f"{where}: a value of {group!r} {fit!r} is negative")
            if bool(first["beta_fixed"]) != (fit == "beta1"):
                raise ValueError(f"{where}: beta_fixed of {group!r} {fit!r} must be {fit == 'beta1'}")
            if fit == "beta1" and float(first["beta"]) != 1.0:
                raise ValueError(f"{where}: the beta1 fit of {group!r} must have beta exactly 1, not {first['beta']}")


# ---------------------------------------------------------------- writer
def aging_params_frame(rows):
    """DataFrame with AGING_PARAM_COLUMNS from one dict per (group, fit, bin), typed, floats rounded to 8 digits, rows in file order.

    ValueError for a missing or unknown key, a group or fit outside the vocabulary or a (group, fit, bin) twice. The order is
    group, fit, bin, so the file does not depend on how the rows were collected.
    """
    frame = pd.DataFrame(list(rows))
    missing = [c for c in AGING_PARAM_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in AGING_PARAM_COLUMNS]
    if missing or extra:
        raise ValueError(f"aging parameter rows need exactly {list(AGING_PARAM_COLUMNS)}: missing {missing}, unknown {extra}")
    unknown = sorted(set(frame["group"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"group {unknown} is not in GROUPS {list(GROUPS)}")
    unknown = sorted(set(frame["fit"]) - set(FITS))
    if unknown:
        raise ValueError(f"fit {unknown} is not in FITS {list(FITS)}")
    if frame.duplicated(["group", "fit", "bin"]).any():
        raise ValueError("a (group, fit, bin) is given twice")
    frame = frame[list(AGING_PARAM_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "text":
            frame[column] = frame[column].astype(str)
        elif kind == "bool":
            frame[column] = frame[column].astype(bool)
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = _round8(pd.to_numeric(frame[column]))
    order = np.lexsort((frame["bin"].to_numpy(np.int64), frame["fit"].map(FITS.index).to_numpy(), frame["group"].map(GROUPS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def check_aging_params_frame(frame, version):
    """Raise ValueError unless write_aging_params would accept the frame for the version; writes nothing (a stage calls it before its first write)."""
    if list(frame.columns) != list(AGING_PARAM_COLUMNS):
        raise ValueError("the frame must come from aging_params_frame (AGING_PARAM_COLUMNS in order)")
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    _check_frame(frame, version, f"aging_params_{version}")


def write_aging_params(frame, version):
    """Write aging_params_{version}.csv to results/rq2 through load.save_table; the frame must come from aging_params_frame and pass the reader's checks."""
    check_aging_params_frame(frame, version)
    return load.save_table(frame, f"aging_params_{version}", RQ, float_format=params.FLOAT_FORMAT)


# ---------------------------------------------------------------- reader
def read_aging_params(version, path=None):
    """The aging parameter file of a version as a typed DataFrame (text, bool, Int64, float; an empty cell is NaN).

    path None means results/rq2/aging_params_{version}.csv (HFG_RESULTS applies). ValueError for everything the module docstring
    lists; FileNotFoundError names the stage that writes the file. This is the supported way to read the file.
    """
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    path = load.results_dir(RQ) / f"aging_params_{version}.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/aging.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in AGING_PARAM_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in AGING_PARAM_COLUMNS]
    if missing or extra:
        raise ValueError(f"{path} does not have the AGING_PARAM_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(AGING_PARAM_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "bool":
            frame[column] = as_bool(frame[column])
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif kind == "float":
            frame[column] = pd.to_numeric(frame[column].replace("", np.nan)).astype(float)
    _check_frame(frame, version, str(path))
    return frame


def fit_rows(frame, fit, group="pooled"):
    """The rows of one (group, fit) of a read frame, in bin order with a fresh index; ValueError for an unknown or absent fit or group."""
    if fit not in FITS:
        raise ValueError(f"fit must be one of {FITS}, not {fit!r}")
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    part = frame[(frame["fit"] == fit) & (frame["group"] == group)]
    if not len(part):
        raise ValueError(f"the frame has no rows for group {group!r} fit {fit!r}")
    return part.sort_values("bin").reset_index(drop=True)


def kernel_point(rows):
    """{"a", "beta"} of one fit (the rows of fit_rows): the kernel the curve was estimated under."""
    if rows["fit"].nunique() != 1 or rows["group"].nunique() != 1:
        raise ValueError("kernel_point takes the rows of one (group, fit)")
    return {"a": float(rows["a"].iloc[0]), "beta": float(rows["beta"].iloc[0])}


def aging_spec(rows):
    """The plain tuple ("piecewise", edges_days, values) that load.simulate takes as aging, from the rows of one fit.

    The edges are edge_lo_days (the first is 0), the values the aging factors; a bin without an estimate (NaN) takes the value of
    the next younger bin that has one. Never a callable. ValueError when the first bin has no value, a value is negative or the
    values are all zero (the rule of load.simulate, which checks the spec again).
    """
    if rows["fit"].nunique() != 1 or rows["group"].nunique() != 1:
        raise ValueError("aging_spec takes the rows of one (group, fit)")
    rows = rows.sort_values("bin")
    edges = tuple(float(e) for e in rows["edge_lo_days"])
    values, last = [], float("nan")
    for v in rows["value"].astype(float):
        last = v if np.isfinite(v) else last
        values.append(last)
    if not np.isfinite(values).all():
        raise ValueError("the first age bin has no value, so the rows cannot give an aging spec")
    if edges[0] != 0 or any(b <= a for a, b in zip(edges[:-1], edges[1:])):
        raise ValueError("aging edges must start at 0 and increase strictly")
    if min(values) < 0 or max(values) <= 0:
        raise ValueError("aging values must be >= 0 and not all zero")
    return ("piecewise", edges, tuple(float(v) for v in values))


def point_id(rows):
    """md5 hex of the point of one fit: a, beta and every value written with 8 significant digits (limits and counts do not enter)."""
    if rows["fit"].nunique() != 1 or rows["group"].nunique() != 1:
        raise ValueError("point_id takes the rows of one (group, fit)")
    rows = rows.sort_values("bin")
    parts = [format(float(rows["a"].iloc[0]), POINT_DIGITS), format(float(rows["beta"].iloc[0]), POINT_DIGITS)]
    parts += [format(float(v), POINT_DIGITS) for v in rows["value"]]
    return hashlib.md5("|".join(parts).encode("ascii")).hexdigest()
