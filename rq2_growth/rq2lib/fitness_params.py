"""The Phase 8 fitness parameter file (FIT-02): layout, writer, typed reader and the eta spec for load.simulate.

results/rq2/fitness_params_{version}.csv is the contract that Phase 8 (the model ladder) reads, so its layout is costly to change.
It has one row per group of GROUPS (the four families and the pooled network) and the columns FITNESS_PARAM_COLUMNS: the kernel
point (a, beta) the fitness was estimated under and which kernel fit it came from; phi, the NB2 overdispersion of node hit counts
BEYOND THE KERNEL (PHI_LABEL: it is not the spread of fitness itself, it is attenuated by estimation noise, Pitfall 3) with
whether its fit converged; the two moment-matched parameters of an eta distribution with mean 1 and variance phi,
gamma_shape = 1 / phi and lognormal_sigma = sqrt(log(1 + phi)); the sizes of the pool, the hits and the selected nodes with the
share of hits the selected nodes carry; the sd of log eta over the selected nodes and the M1 null of phi (97.5th percentile and
maximum); and the stamps cutoff (D-05), kernel_params_md5, groups_md5, rule_version and provisional.

The file stores distribution parameters, never per-node values: no column is a node id or an eta (Pitfall 13, MODEL-01). Phase 8 draws
a fresh eta for every simulated node from eta_spec, so a simulated network never reuses the fitness of an observed node.

    row = read_fitness_params("no_swarm").query("group == 'pooled'").iloc[0]
    net = load.simulate(schedule, "M2", a=row["a"], eta=eta_spec(row))             # lognormal, median 1
    net = load.simulate(schedule, "M2", a=row["a"], eta=eta_spec(row, "gamma"))    # 1,000 gamma quantiles as an empirical spec

fitness_params_frame fills the two moment columns from phi (a row must not carry them); read_fitness_params refuses a missing or
unknown column, a group outside GROUPS, a group twice, a file of another version and a gamma_shape or lognormal_sigma that does not
follow from phi. phi = 0 gives gamma_shape infinity and sigma 0 (no overdispersion); eta_spec refuses such a row.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import load
from rq2lib import params
from rq2lib.numbers import as_bool

RQ = "rq2"
GROUPS = ("Llama", "Mistral", "Qwen", "Gemma", "pooled")
FITNESS_PARAM_COLUMNS = (
    "version", "group", "a", "beta", "kernel_fit", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits",
    "n_selected", "hit_coverage", "sd_log_eta_selected", "phi_null_p97_5", "phi_null_max", "cutoff", "kernel_params_md5",
    "groups_md5", "rule_version", "provisional")
TYPES = {"version": "text", "group": "text", "a": "float", "beta": "float", "kernel_fit": "text", "phi": "float",
         "phi_converged": "bool", "gamma_shape": "float", "lognormal_sigma": "float", "n_pool": "int", "n_hits": "int",
         "n_selected": "int", "hit_coverage": "float", "sd_log_eta_selected": "float", "phi_null_p97_5": "float",
         "phi_null_max": "float", "cutoff": "text", "kernel_params_md5": "text", "groups_md5": "text", "rule_version": "text",
         "provisional": "bool"}
COMPUTED = ("gamma_shape", "lognormal_sigma")  # filled from phi by fitness_params_frame
N_QUANTILES = 1000  # the size of the empirical gamma eta spec
MOMENT_RTOL = 1e-6  # the moment columns are written with 8 significant digits
PHI_LABEL = "overdispersion beyond the kernel, not the spread of fitness itself (Pitfall 3)"


def _round8(values):
    """Floats rounded to the 8 significant digits that are written, so a reader gets exactly what the CSV shows."""
    return values.astype(float).map(lambda v: float(format(v, ".8g")))


def _moments(phi):
    """(gamma_shape, lognormal_sigma) of phi as arrays: 1 / phi (infinity at 0) and sqrt(log(1 + phi)); NaN stays NaN."""
    phi = np.asarray(phi, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / phi, np.sqrt(np.log1p(phi))


# ---------------------------------------------------------------- writer
def fitness_params_frame(rows):
    """DataFrame with FITNESS_PARAM_COLUMNS from one dict per row, typed, floats rounded to 8 digits, rows in GROUPS order.

    Every dict needs a value for every column except gamma_shape and lognormal_sigma, which are computed from phi (ValueError when
    a row supplies them, or has a missing or unknown key, a group outside GROUPS, a group twice, or a negative phi).
    """
    frame = pd.DataFrame(list(rows))
    supplied = [c for c in COMPUTED if c in frame.columns]
    if supplied:
        raise ValueError(f"{supplied} are computed from phi and must not be given")
    wanted = [c for c in FITNESS_PARAM_COLUMNS if c not in COMPUTED]
    missing = [c for c in wanted if c not in frame.columns]
    extra = [c for c in frame.columns if c not in wanted]
    if missing or extra:
        raise ValueError(f"fitness parameter rows need exactly {wanted}: missing {missing}, unknown {extra}")
    unknown = sorted(set(frame["group"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"group {unknown} is not in GROUPS {list(GROUPS)}")
    if frame["group"].duplicated().any():
        raise ValueError(f"group {sorted(frame['group'][frame['group'].duplicated()])} is given twice")
    phi = pd.to_numeric(frame["phi"])
    if (phi < 0).any():
        raise ValueError("phi must be >= 0 (an overdispersion), a row has a negative value")
    frame["phi"] = _round8(phi)
    frame["gamma_shape"], frame["lognormal_sigma"] = (_round8(pd.Series(v, index=frame.index)) for v in _moments(frame["phi"]))
    frame = frame[list(FITNESS_PARAM_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "text":
            frame[column] = frame[column].astype(str)
        elif kind == "bool":
            frame[column] = frame[column].astype(bool)
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif column not in COMPUTED and column != "phi":
            frame[column] = _round8(pd.to_numeric(frame[column]))
    order = frame["group"].map(GROUPS.index).argsort(kind="stable")
    return frame.iloc[order.to_numpy()].reset_index(drop=True)


def write_fitness_params(frame, version):
    """Write fitness_params_{version}.csv to results/rq2 through load.save_table; the frame must come from fitness_params_frame."""
    if list(frame.columns) != list(FITNESS_PARAM_COLUMNS):
        raise ValueError("the frame must come from fitness_params_frame (FITNESS_PARAM_COLUMNS in order)")
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    if set(frame["version"]) != {version}:
        raise ValueError(f"every row of fitness_params_{version} must carry version {version!r}")
    return load.save_table(frame, f"fitness_params_{version}", RQ, float_format=params.FLOAT_FORMAT)


# ---------------------------------------------------------------- reader
def read_fitness_params(version, path=None):
    """The fitness parameter file of a version as a typed DataFrame (text, bool, Int64, float; an empty cell is NaN).

    path None means results/rq2/fitness_params_{version}.csv (HFG_RESULTS applies). ValueError for a missing or unknown column, a
    group outside GROUPS, a group twice, a version other than the requested one, or a gamma_shape or lognormal_sigma that does not
    follow from phi (relative tolerance 1e-6). This is the supported way to read the file.
    """
    if version not in load.VERSIONS:
        raise ValueError(f"version must be one of {load.VERSIONS}, not {version!r}")
    path = load.results_dir(RQ) / f"fitness_params_{version}.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/fitness_real.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in FITNESS_PARAM_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in FITNESS_PARAM_COLUMNS]
    if missing or extra:
        raise ValueError(f"{path} does not have the FITNESS_PARAM_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(FITNESS_PARAM_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "bool":
            frame[column] = as_bool(frame[column])
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif kind == "float":
            frame[column] = pd.to_numeric(frame[column]).astype(float)  # a column of whole numbers stays float
    if set(frame["version"]) != {version}:
        raise ValueError(f"{path} holds version {sorted(set(frame['version']))}, expected {version!r}")
    unknown = sorted(set(frame["group"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"{path} has group {unknown} outside GROUPS {list(GROUPS)}")
    if frame["group"].duplicated().any():
        raise ValueError(f"{path} has group {sorted(frame['group'][frame['group'].duplicated()])} twice")
    shape, sigma = _moments(frame["phi"].to_numpy())
    for column, expected in (("gamma_shape", shape), ("lognormal_sigma", sigma)):
        if not np.isclose(frame[column].to_numpy(dtype=float), expected, rtol=MOMENT_RTOL, atol=0.0, equal_nan=True).all():
            raise ValueError(f"{path} has a {column} that does not follow from phi (gamma_shape = 1 / phi, "
                             f"lognormal_sigma = sqrt(log(1 + phi)))")
    return frame


# ---------------------------------------------------------------- eta spec
def eta_spec(row, kind="lognormal"):
    """A load.simulate eta spec with mean 1 and variance phi from a row (Series or dict) of the file; never per-node values.

    kind "lognormal" gives ("lognormal", lognormal_sigma). kind "gamma" gives ("empirical", values): the N_QUANTILES midpoint
    quantiles ppf((i + 0.5) / N_QUANTILES) of a gamma distribution with shape gamma_shape and scale 1 / gamma_shape, which the
    simulator resamples. ValueError for another kind, or a row whose phi is not finite and > 0 (no overdispersion to draw from).
    """
    if kind not in ("lognormal", "gamma"):
        raise ValueError(f"eta kind must be 'lognormal' or 'gamma', not {kind!r}")
    phi = float(row["phi"])
    if not np.isfinite(phi) or phi <= 0:
        raise ValueError(f"phi must be finite and > 0 to give an eta spec, the row has {phi}")
    if kind == "lognormal":
        return ("lognormal", float(row["lognormal_sigma"]))
    shape = float(row["gamma_shape"])
    values = stats.gamma.ppf((np.arange(N_QUANTILES) + 0.5) / N_QUANTILES, shape, scale=1.0 / shape)
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError(f"the gamma quantiles for shape {shape} are not all finite and > 0")
    return ("empirical", tuple(float(v) for v in values))
