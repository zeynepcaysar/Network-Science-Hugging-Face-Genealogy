"""Typed readers of the family age curves and the family fitness spreads, the parameters of the four family groups of the ladder (MODEL-01; D-04).

Two committed files hold what a family's M3 and joint-fit rungs need beyond the pooled files:

    results/rq2/aging_groups.csv           one aging curve per version, family and kernel fit (plan 07-13), next to the curves of the matched base models
    results/rq2/aging_spread_families.csv  one fitness spread (phi, lognormal sigma) per version, family and kernel fit (plan 07-13)

A family's curve is a step function on the grid that was measured for it, read from the file and never chosen here: "12 bins" (the edges of
agefit.AGE_EDGES_DAYS_FINE, reference bin 5; Llama and Qwen) or "5 bins" (edges 30, 90, 180, 365 days, reference bin 1; Mistral and Gemma, whose
counts are too thin for the fine grid). The edges are constants here; the age_bin text of the file must be the text that those edges give, so a file
written on another grid is refused. The two fits are "joint" (kernel and curve fitted together, beta free) and "beta1" (beta = 1, a and the curve
refitted: the row that M3 reads).

The readers refuse, with a ValueError that names the file, the version, the family and the fit: a missing or unknown column, a group that is neither a
family nor a matched base model, a window other than "family" on a family row, a provisional row, a family without both fits (on a version that the
file holds), a grid outside GRIDS or one that differs between the two fits, bins that do not match the grid (missing, doubled, wrong text), a fit
that did not converge or carries a fit_note, a value that is not finite or is negative or not exactly 1 in the reference bin, a beta1 row whose beta is
not 1, a per-fit column that changes within a fit, and in the spread file moments that do not follow from phi. A missing file raises
FileNotFoundError naming the stage that writes it. Rows of the matched base models pass the column check and are not returned.

family_sigma gives the lognormal sigma of a spread, or raises when the spread cannot be planted (phi fit not converged, or sigma under
aging_sim.SIGMA_PLANT_MIN): a family's M3 is then refused, never grown without fitness under the same name. Given the point of a curve it also raises
when the two files do not belong together (a, beta or grid differ).

    curves = read_family_aging(); spreads = read_family_spread()
    point = family_point(curves, "no_swarm", "Mistral", "beta1")     # {version, group, fit, a, beta, spec, grid, wide, point_id}
    sigma = family_sigma(spreads, "no_swarm", "Mistral", "beta1", point=point)
    net = load.simulate(schedule, "M3", a=point["a"], eta=("lognormal", sigma), aging=point["spec"], seed=labels)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import agefit, aging_fitness, aging_params, aging_sim, fitness_params, params
from rq2lib.numbers import as_bool

RQ = "rq2"
FAMILY_FITS = ("joint", "beta1")
GRIDS = {"12 bins": (tuple(float(e) for e in agefit.AGE_EDGES_DAYS_FINE), 5),   # (inner edges in days, reference bin) as plan 07-13 fixed them
         "5 bins": ((30.0, 90.0, 180.0, 365.0), 1)}
GROUPS_NAME = "aging_groups"
SPREAD_NAME = "aging_spread_families"
GROUPS_STAGE = "rq2_growth/aging_groups.py"
SPREAD_STAGE = "rq2_growth/aging_spread.py --families"
GROUP_COLUMNS = ("version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a", "beta",
                 "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot", "n_boot_failed",
                 "converged", "wide", "left_out", "fit_note", "provisional")
GROUP_TYPES = {"version": "text", "group": "text", "window": "text", "grid": "text", "ref_bin": "int", "fit": "text", "bin": "int",
               "age_bin": "text", "value": "float", "lo": "float", "hi": "float", "hits": "int", "n_parents": "int", "a": "float",
               "beta": "float", "beta_lo": "float", "beta_hi": "float", "n_hits": "int", "hit_share": "float", "min_hits_fine": "int",
               "min_parents_fine": "int", "k_trunc": "int", "n_boot": "int", "n_boot_failed": "int", "converged": "bool", "wide": "bool",
               "left_out": "text", "fit_note": "text", "provisional": "bool"}
PER_FIT = ("grid", "ref_bin", "a", "beta", "n_hits", "converged", "wide", "left_out", "fit_note", "provisional")   # constant on every row of a fit
SPREAD_COLUMNS = tuple(aging_fitness.SPREAD_COLUMNS) + ("grid", "n_post_hits", "fit_note")
SPREAD_TYPES = {**aging_fitness.TYPES, "grid": "text", "n_post_hits": "int", "fit_note": "text"}
MOMENT_RTOL = aging_fitness.MOMENT_RTOL
KERNEL_RTOL = 1e-6   # the two files write a and beta with 8 significant digits


def _typed(raw, columns, types, path):
    """The frame with the declared columns only, converted explicitly (an empty number is NaN); ValueError names the file and the column."""
    missing = [c for c in columns if c not in raw.columns]
    extra = [c for c in raw.columns if c not in columns]
    if missing or extra:
        raise ValueError(f"{path} does not have the expected columns: missing {missing}, unknown {extra}")
    frame = raw[list(columns)].copy()
    for column, kind in types.items():
        try:
            if kind == "bool":
                frame[column] = as_bool(frame[column])
            elif kind == "int":
                frame[column] = pd.to_numeric(frame[column]).astype("Int64")
            elif kind == "float":
                frame[column] = pd.to_numeric(frame[column].replace("", np.nan)).astype(float)
        except (ValueError, TypeError) as e:
            raise ValueError(f"{path}: column {column!r} cannot be read as {kind}: {e}") from e
    return frame


def _read(path, name, stage):
    path = load.results_dir(RQ) / f"{name}.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run {stage}")
    return path, pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def _where(path, version, family, fit):
    return f"{path}: {version} {family} {fit}"


def _check_coverage(frame, group_col, fit_col, path):
    """Every version that the file holds has every family with both fits; ValueError names the first gap."""
    if not len(frame):
        raise ValueError(f"{path} holds no family row")
    for version in sorted(set(frame["version"])):
        part = frame[frame["version"] == version]
        for family in params.FAMILIES:
            fits = set(part.loc[part[group_col] == family, fit_col])
            for fit in FAMILY_FITS:
                if fit not in fits:
                    raise ValueError(f"{path}: {version} {family} has no {fit!r} rows (every family needs both fits {FAMILY_FITS})")


# ---------------------------------------------------------------- the curves
def read_family_aging(path=None):
    """The family rows of results/rq2/aging_groups.csv as a typed DataFrame, sorted by version, family, fit and bin; base-model rows are not returned.

    path None means results/rq2/aging_groups.csv (HFG_RESULTS applies). ValueError for everything the module docstring lists, FileNotFoundError
    (naming the stage) for a missing file.
    """
    path, raw = _read(path, GROUPS_NAME, GROUPS_STAGE)
    frame = _typed(raw, GROUP_COLUMNS, {"group": "text"}, path)   # the column check, before anything is read as a number
    bases = ["base:" + label for label in params.BASE_LABELS]
    unknown = sorted(set(frame["group"]) - set(params.FAMILIES) - set(bases))
    if unknown:
        raise ValueError(f"{path} has group {unknown}: the groups are the four families {params.FAMILIES} and the base models {bases}")
    family = frame["group"].isin(params.FAMILIES).to_numpy()
    frame = _typed(raw[family].reset_index(drop=True), GROUP_COLUMNS, GROUP_TYPES, path)
    if not len(frame):
        raise ValueError(f"{path} holds no family row")
    unknown = sorted(set(frame["version"]) - set(load.VERSIONS))
    if unknown:
        raise ValueError(f"{path} has version {unknown} outside {list(load.VERSIONS)}")
    if set(frame["window"]) != {"family"}:
        raise ValueError(f"{path}: the family rows must have window 'family', found {sorted(set(frame['window']))}")
    if frame["provisional"].any():
        raise ValueError(f"{path} holds provisional family rows; run {GROUPS_STAGE} as a complete run")
    if frame.duplicated(["version", "group", "fit", "bin"]).any():
        twice = frame[frame.duplicated(["version", "group", "fit", "bin"], keep=False)]
        raise ValueError(f"{path} has a (version, group, fit, bin) twice: {twice[['version', 'group', 'fit', 'bin']].drop_duplicates().values.tolist()}")
    unknown = sorted(set(frame["fit"]) - set(FAMILY_FITS))
    if unknown:
        raise ValueError(f"{path} has fit {unknown} outside {list(FAMILY_FITS)}")
    _check_coverage(frame, "group", "fit", path)
    for (version, fam, fit), part in frame.groupby(["version", "group", "fit"], sort=False):
        _check_curve(part.sort_values("bin"), _where(path, version, fam, fit), fit)
    order = np.lexsort((frame["bin"].to_numpy(np.int64), frame["fit"].map(FAMILY_FITS.index).to_numpy(),
                        frame["group"].map(params.FAMILIES.index).to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def _check_curve(part, where, fit):
    for column in PER_FIT:
        if part[column].nunique(dropna=False) != 1:
            raise ValueError(f"{where}: column {column!r} changes within the fit")
    first = part.iloc[0]
    if first["grid"] not in GRIDS:
        raise ValueError(f"{where}: grid {first['grid']!r} is not one of {list(GRIDS)}")
    inner, ref = GRIDS[first["grid"]]
    edges = (0.0,) + inner
    bins = [int(b) for b in part["bin"]]
    if bins != list(range(len(edges))):
        raise ValueError(f"{where}: the {first['grid']} grid needs the bins 0..{len(edges) - 1}, the file has {bins}")
    if list(part["age_bin"]) != aging_params.bin_labels(edges):
        raise ValueError(f"{where}: age_bin {list(part['age_bin'])} is not the text of the {first['grid']} grid {aging_params.bin_labels(edges)}")
    if int(first["ref_bin"]) != ref:
        raise ValueError(f"{where}: ref_bin {int(first['ref_bin'])} is not the reference bin {ref} of the {first['grid']} grid")
    if not bool(first["converged"]):
        raise ValueError(f"{where}: the fit did not converge, so the row has no usable curve")
    if first["fit_note"]:
        raise ValueError(f"{where}: the fit carries a note ({first['fit_note']!r}), so the row has no usable curve")
    a, beta = float(first["a"]), float(first["beta"])
    if not (np.isfinite(a) and a > 0 and np.isfinite(beta)):
        raise ValueError(f"{where}: a = {a} and beta = {beta} must be finite with a > 0")
    if fit == "beta1" and beta != 1.0:
        raise ValueError(f"{where}: the beta1 fit must have beta exactly 1, not {first['beta']}")
    values = part["value"].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{where}: a value is missing or not finite ({values.tolist()})")
    if (values < 0).any() or values.max() <= 0:
        raise ValueError(f"{where}: the values must be >= 0 and not all zero")
    if values[ref] != 1.0:
        raise ValueError(f"{where}: the reference bin {ref} must have value 1, not {values[ref]}")


def family_point(frame, version, family, fit):
    """{version, group, fit, a, beta, spec, grid, wide, point_id} of one family's fit from a frame of read_family_aging.

    spec is the plain tuple ("piecewise", edges_days, values) of load.simulate, edges from 0 in the grid of the family; point_id the md5 stamp
    of a, beta and the values (aging_params.point_id). ValueError, naming the version, family and fit, when the frame has no such rows.
    """
    if fit not in FAMILY_FITS:
        raise ValueError(f"fit must be one of {FAMILY_FITS}, not {fit!r}")
    rows = frame[(frame["version"] == version) & (frame["group"] == family) & (frame["fit"] == fit)].sort_values("bin")
    if not len(rows):
        raise ValueError(f"the family curves have no rows for version {version!r}, group {family!r}, fit {fit!r} (the groups are {params.FAMILIES})")
    first = rows.iloc[0]
    inner, _ = GRIDS[first["grid"]]
    spec = ("piecewise", (0.0,) + inner, tuple(float(v) for v in rows["value"]))
    return {"version": version, "group": family, "fit": fit, "a": float(first["a"]), "beta": float(first["beta"]), "spec": spec,
            "grid": str(first["grid"]), "wide": bool(first["wide"]), "point_id": aging_params.point_id(rows)}


# ---------------------------------------------------------------- the spreads
def read_family_spread(path=None):
    """The family rows of results/rq2/aging_spread_families.csv as a typed DataFrame, sorted by version, family and kernel fit.

    path None means results/rq2/aging_spread_families.csv (HFG_RESULTS applies). Refusals as in the module docstring; a row that is not a family
    is not returned. A spread that is too small to plant is not refused here (a family's other rungs do not need it): family_sigma refuses it.
    """
    path, raw = _read(path, SPREAD_NAME, SPREAD_STAGE)
    frame = _typed(raw, SPREAD_COLUMNS, {"group": "text"}, path)
    frame = _typed(raw[frame["group"].isin(params.FAMILIES).to_numpy()].reset_index(drop=True), SPREAD_COLUMNS, SPREAD_TYPES, path)
    if not len(frame):
        raise ValueError(f"{path} holds no family row")
    unknown = sorted(set(frame["version"]) - set(load.VERSIONS))
    if unknown:
        raise ValueError(f"{path} has version {unknown} outside {list(load.VERSIONS)}")
    unknown = sorted(set(frame["kernel_fit"]) - set(FAMILY_FITS))
    if unknown:
        raise ValueError(f"{path} has kernel_fit {unknown} outside {list(FAMILY_FITS)}")
    if frame["provisional"].any():
        raise ValueError(f"{path} holds provisional family rows; run {SPREAD_STAGE} as a complete run")
    twice = frame.duplicated(["version", "group", "kernel_fit"], keep=False)
    if twice.any():
        raise ValueError(f"{path} has a (version, group, kernel_fit) twice: {frame.loc[twice, ['version', 'group', 'kernel_fit']].drop_duplicates().values.tolist()}")
    _check_coverage(frame, "group", "kernel_fit", path)
    bad = sorted(set(frame["grid"]) - set(GRIDS))
    if bad:
        raise ValueError(f"{path} has grid {bad} outside {list(GRIDS)}")
    shape, sigma = fitness_params._moments(frame["phi"].to_numpy(float))
    for column, expected in (("gamma_shape", shape), ("lognormal_sigma", sigma)):
        if not np.isclose(frame[column].to_numpy(float), expected, rtol=MOMENT_RTOL, atol=0.0, equal_nan=True).all():
            raise ValueError(f"{path} has a {column} that does not follow from phi (gamma_shape = 1 / phi, lognormal_sigma = sqrt(log(1 + phi)))")
    order = np.lexsort((frame["kernel_fit"].map(FAMILY_FITS.index).to_numpy(), frame["group"].map(params.FAMILIES.index).to_numpy(),
                        frame["version"].map(load.VERSIONS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def family_sigma(frame, version, family, fit, point=None):
    """The lognormal sigma of one family's spread under a kernel fit; ValueError (naming version, family and fit) when it cannot be planted.

    A spread is plantable when its phi fit converged and its sigma is at least aging_sim.SIGMA_PLANT_MIN (the rule of plan 07-05, applied through
    aging_sim.plantable_sigma). With point (a family_point of the same version, family and fit) the spread must also have the same a, beta and grid
    as the curve (a to KERNEL_RTOL), or ValueError names what differs: a curve is only ever used with the fitness that was estimated under its kernel.
    """
    if fit not in FAMILY_FITS:
        raise ValueError(f"fit must be one of {FAMILY_FITS}, not {fit!r}")
    rows = frame[(frame["version"] == version) & (frame["group"] == family) & (frame["kernel_fit"] == fit)]
    if len(rows) != 1:
        raise ValueError(f"the family spreads have {len(rows)} rows for version {version!r}, group {family!r}, kernel_fit {fit!r}; expected 1")
    row = rows.iloc[0]
    where = f"{version} {family} {fit}"
    if point is not None:
        differs = []
        if not np.isclose(float(row["a"]), point["a"], rtol=KERNEL_RTOL, atol=0.0):
            differs.append(f"a (spread {row['a']:.8g}, curve {point['a']:.8g})")
        if not np.isclose(float(row["beta"]), point["beta"], rtol=KERNEL_RTOL, atol=0.0):
            differs.append(f"beta (spread {row['beta']:.8g}, curve {point['beta']:.8g})")
        if str(row["grid"]) != point["grid"]:
            differs.append(f"grid (spread {row['grid']!r}, curve {point['grid']!r})")
        if differs:
            raise ValueError(f"{where}: the curve and the spread files disagree on " + ", ".join(differs))
    sigma = aging_sim.plantable_sigma(row)
    if sigma is None:
        raise ValueError(f"{where}: the fitness spread cannot be planted (phi_converged {bool(row['phi_converged'])}, lognormal_sigma "
                         f"{float(row['lognormal_sigma']):.4g}, needed >= {aging_sim.SIGMA_PLANT_MIN}): M3 is refused for this row, not grown without fitness")
    return sigma
