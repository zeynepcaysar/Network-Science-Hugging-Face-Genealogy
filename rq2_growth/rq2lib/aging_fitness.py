"""The second fitness reading, with the measured aging curve in the kernel, and its typed spread file (AGE-01; D-05, T-07-08, T-07-09).

Question (D-05). The fitness read in Phase 6 is the overdispersion phi of node hit counts beyond the kernel (fitness.fit_phi) and the
held-out gain per hit of eta fitted before the cutoff (holdout.gain). Part of it may be aging: a young model gains children faster
than an old one of the same degree, and a kernel in the degree alone cannot say so. The second reading puts the aging curve of the
joint estimator (agefit: a step function of the age since the parent's pool entry) into the kernel and runs the same two
statistics, to be set against networks that have popularity and aging and no fitness (plan 07-05's stage, rq2_growth/aging_spread.py).
It is labelled secondary: it has no rule, no threshold and no M1 or M2 label, and no column or number of its outputs names one.

The aged context. aged_ctx(ctx, ages, values) copies a plain net context (bootstrap.net_context without age strata) and replaces its
exposure pieces by the age pieces of agekernel.age_pieces (the same pieces cut at the age edges), calendar month as the month index
and the seconds multiplied by the value of the piece's age bin. The hits are those of the plain context, in the same order. A node's
expected hits are then c_m (k + a)^beta x aging value x seconds summed over its pieces, with the month factors c_m recomputed from
the aged weights (fitness.estimate_eta does that), so every cohort keeps its hits as total. With every value equal to 1 the context
gives the plain Phase 6 reading to rounding error (tests/test_aging_fitness.py). The cohorts (family x entry month, D-03 of Phase 6)
already remove the part of an age effect that a family and an entry month share, so a phi that hardly moves between the plain and
the aged reading is not evidence that aging is weak.

The reading. read_chain runs, on the pooled four-family net with all parents (delayed entry included, as Phase 6 did, so the two phi
values can be compared; the curve itself comes from the dated parents): estimate_eta and fit_phi at the point (a, beta, values) of
the whole window, and the hold-out of holdout.py with the kernel point of the months before the cutoff, which is the aging fit of
those months (pre_point; holdout.pre_kernel fits the aging-free kernel and is not used). summarise turns it into a row, for the whole
pool or, with node_mask, for the pool nodes inside a mask only (a matched base model: phi refitted on those nodes, the gain scored
with node_weight = the mask, the interval and the within-cohort shuffles drawn as for the pooled row). second_reading is the two together.

The spread file. results/rq2/aging_fitness.csv has one row per (version, kernel_fit, group): kernel_fit is "joint" (beta free) or
"beta1" (beta = 1, the row Phase 8's M3 reads), group is "pooled" or "base:<label>" of a matched base model. Columns are
SPREAD_COLUMNS: the kernel point, phi with its convergence, gamma_shape = 1 / phi and lognormal_sigma = sqrt(log(1 + phi)) (computed
from phi, as in fitness_params, so fitness_params.eta_spec(row) works on a row), the sizes, the held-out gain with its interval
and the 95th percentile of its within-cohort shuffles, the null columns of the pooled rows (97.5th percentile and maximum of phi and
the maximum of the gain over the networks without fitness, and the rank p of phi), phi_plain and gain_plain (quoted from the committed
fitness_{version}.csv pooled row), the reading ("secondary" on every row), the cutoff, aging_point_id (the point_id of the rows of
the aging parameter file the reading used) and provisional. The typed reader refuses a missing or unknown column, a column that
names a label, a version or group or kernel_fit outside the vocabulary, a reading other than "secondary", a row twice, and moments
that do not follow from phi.

    inp = {"ctx": ctx, "cohort_family": codes}                   # the plain context and the family codes of the pooled net
    row = second_reading(inp, ages, point, pre_point, n_shuffles=200, gain_reps=1000)
    frame = spread_frame(rows); write_spread(frame)
    spec = fitness_params.eta_spec(spread_row(read_spread(), "no_swarm", "beta1"))
"""
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import agefit, fitness, fitness_params, fitness_rule, holdout, params
from rq2lib.numbers import as_bool

RQ = "rq2"
NAME = "aging_fitness"
READING = "secondary"
KERNEL_FITS = ("joint", "beta1")
GROUPS = ("pooled",) + tuple("base:" + label for label in params.BASE_LABELS)
SPREAD_COLUMNS = (
    "version", "group", "kernel_fit", "a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits",
    "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_null_p97_5",
    "phi_null_max", "gain_null_max", "phi_rank_p", "phi_plain", "gain_plain", "reading", "cutoff", "aging_point_id", "provisional")
TYPES = {"version": "text", "group": "text", "kernel_fit": "text", "a": "float", "beta": "float", "phi": "float", "phi_converged": "bool",
         "gamma_shape": "float", "lognormal_sigma": "float", "n_pool": "int", "n_hits": "int", "n_selected": "int",
         "hit_coverage": "float", "sd_log_eta_selected": "float", "gain": "float", "gain_lo": "float", "gain_hi": "float",
         "gain_shuffle_p95": "float", "phi_null_p97_5": "float", "phi_null_max": "float", "gain_null_max": "float",
         "phi_rank_p": "float", "phi_plain": "float", "gain_plain": "float", "reading": "text", "cutoff": "text",
         "aging_point_id": "text", "provisional": "bool"}
COMPUTED = ("gamma_shape", "lognormal_sigma")  # filled from phi by spread_frame
MOMENT_RTOL = 1e-6  # the moment columns are written with 8 significant digits
SHUFFLE_STREAM = "aging_fitness_shuffle"


# ---------------------------------------------------------------- the aged context
def fill_values(values):
    """The aging values as a float array with a NaN bin filled from the next younger bin (as aging_spec does).

    ValueError when the first bin has no value or a value is negative.
    """
    values = np.asarray(values, np.float64).copy()
    if values.ndim != 1 or not len(values):
        raise ValueError("the aging values must be a non-empty 1-D array")
    if not np.isfinite(values[0]):
        raise ValueError("the first age bin has no value, so the aging values cannot be filled")
    for b in range(1, len(values)):
        if not np.isfinite(values[b]):
            values[b] = values[b - 1]
    if (values < 0).any():
        raise ValueError("an aging value is negative")
    return values


def aged_ctx(ctx, ages, values):
    """A copy of a plain net context whose pieces are node, calendar month, k and seconds x values[age bin]; hits as in ctx.

    ages is agekernel.age_pieces of the same net, replay and months as ctx; values has one entry per age bin (a NaN bin is filled
    from the next younger one). ValueError for a wrong length, a NaN first bin, a negative value, and for hits that are not those of
    the age pieces. The input context is not changed.
    """
    n_bins = int(ages["n_bins"])
    values = fill_values(values)
    if len(values) != n_bins:
        raise ValueError(f"values has {len(values)} entries for the {n_bins} age bins")
    if not (np.array_equal(np.asarray(ctx["hit_edge"]), np.asarray(ages["hit_edge"]))
            and np.array_equal(np.asarray(ctx["hit_month"]), np.asarray(ages["hit_calendar_month"]))):
        raise ValueError("the age pieces and the context do not have the same hits in the same order")
    plain = ctx["pieces"]
    pieces = {"node": ages["node"], "month": ages["calendar_month"], "k": ages["k"],
              "seconds": np.asarray(ages["seconds"], np.float64) * values[ages["age_bin"]], "age_bin": ages["age_bin"],
              "hit_edge": plain["hit_edge"], "hit_month": plain["hit_month"], "hit_k": plain["hit_k"], "months": plain["months"],
              "bounds": plain["bounds"]}
    out = dict(ctx)
    out["pieces"] = pieces
    return out


# ---------------------------------------------------------------- the aging point of a network
def fit_point(ctx_age, ages, fit, node_mask=None, calendar_mask=None):
    """agefit.fit of one network's own aging: the dict of agefit.fit (a, beta, values, converged, fit_note, ...).

    ctx_age is agefit.age_context's context, node_mask the parents of the fit (the dated ones; None for all), calendar_mask the
    calendar months kept (the months before the cutoff for pre_point; None for the whole window). fit is "joint" or "beta1".
    """
    if fit not in KERNEL_FITS:
        raise ValueError(f"fit must be one of {KERNEL_FITS}, not {fit!r}")
    rd = agefit.age_row(ctx_age, ages, node_mask=node_mask, calendar_mask=calendar_mask)
    return agefit.fit(agefit.prepare(rd, ages["n_bins"]), beta=None if fit == "joint" else 1.0)


def has_point(point):
    """True when a point has an estimate (finite a and beta)."""
    return bool(np.isfinite(point["a"]) and np.isfinite(point["beta"]))


# ---------------------------------------------------------------- the reading
def read_chain(inputs, ages, point, pre_point):
    """The aged chain of one network: {ctx, est, phi_fit, hold, point_values}, computed once and summarised per pool.

    inputs holds ctx (the plain context) and cohort_family (family_codes per node); point and pre_point are dicts with a, beta and
    values (an agefit.fit result or aging_params rows) for the whole window and for the months before the cutoff. est is
    fitness.estimate_eta on the aged context with the cohort families of the pooled reading (all parents); hold is the pre-cutoff
    eta, held-out table and cohorts, or None when pre_point has no estimate. ValueError when point has none.
    """
    if not has_point(point):
        raise ValueError("the aging point of the whole window has no estimate")
    ctx, codes = inputs["ctx"], inputs["cohort_family"]
    pre, post = holdout.cutoff_masks(ctx)
    est = fitness.estimate_eta(aged_ctx(ctx, ages, point["values"]), point["a"], point["beta"], cohort_family=codes)
    pool = est["in_pool"]
    chain = {"ctx": ctx, "est": est, "phi_fit": fitness.fit_phi(est["n"][pool], est["mu"][pool]), "hold": None}
    if has_point(pre_point):
        pre_ctx = aged_ctx(ctx, ages, pre_point["values"])
        pe = holdout.eta_pre(pre_ctx, pre_point["a"], pre_point["beta"], pre, None, None, codes)
        table = holdout.holdout_table(pre_ctx, pre_point["a"], pre_point["beta"], post, None, None)
        chain["hold"] = {"ctx": pre_ctx, "table": table, "eta": pe["eta"], "cohort": pe["estimate"]["cohort"]}
    return chain


def summarise(chain, node_mask=None, n_shuffles=0, gain_reps=0, labels=None):
    """The row of one pool of a chain: phi, the moments, the sizes, the held-out gain and its controls.

    node_mask (bool per node) keeps the pool nodes inside it only (a matched base unit): phi is refitted on them, coverage and
    sd of log eta are taken over them, and the gain is scored with node_weight = the mask; the interval (gain_reps parent
    replicates, weight = parent weight x mask) and the 95th percentile of n_shuffles within-cohort shuffles use the stream of
    labels, so a base reads the very shuffles of the pooled row. n_shuffles 0 and gain_reps 0 leave their columns NaN. Keys: phi,
    phi_converged, lognormal_sigma, gamma_shape, n_pool, n_hits, n_selected, hit_coverage, sd_log_eta, gain, gain_lo, gain_hi,
    gain_shuffle_p95.
    """
    nan = float("nan")
    est = chain["est"]
    pool = est["in_pool"].copy()
    if node_mask is not None:
        node_mask = np.asarray(node_mask, bool)
        pool &= node_mask
    fit = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    selected = fitness.select_nodes(est["n"]) & pool
    cover = fitness.coverage(est["n"], selected, pool)
    shape, sigma = (float(v) for v in fitness_params._moments(fit["phi"]))
    out = {"phi": fit["phi"], "phi_converged": bool(fit["converged"]), "lognormal_sigma": sigma, "gamma_shape": shape,
           "n_pool": cover["n_pool"], "n_hits": cover["n_hits"], "n_selected": cover["n_selected"], "hit_coverage": cover["hit_share"],
           "sd_log_eta": fitness.sd_log_eta(est["eta"], selected), "gain": nan, "gain_lo": nan, "gain_hi": nan, "gain_shuffle_p95": nan}
    hold = chain["hold"]
    if hold is None:
        return out
    weight = None if node_mask is None else node_mask.astype(np.float64)
    table, eta = hold["table"], hold["eta"]
    out["gain"] = holdout.gain(table, eta, node_weight=weight)
    if gain_reps > 0 and np.isfinite(out["gain"]):
        out["gain_lo"], out["gain_hi"] = holdout.interval(holdout.bootstrap_gain(table, eta, hold["ctx"], gain_reps, node_weight=weight))
    if n_shuffles > 0 and np.isfinite(out["gain"]):
        ctx = chain["ctx"]
        labels = (SHUFFLE_STREAM, ctx["version"], ctx["net_key"]) if labels is None else tuple(labels)
        rng = load.rng_for(*labels)
        gains = np.array([holdout.gain(table, holdout.shuffle_within(eta, hold["cohort"], rng), node_weight=weight)
                          for _ in range(int(n_shuffles))])
        gains = gains[np.isfinite(gains)]
        out["gain_shuffle_p95"] = float(np.percentile(gains, 95)) if len(gains) else nan
    return out


def second_reading(inputs, ages, point, pre_point, node_mask=None, n_shuffles=0, gain_reps=0, labels=None):
    """read_chain followed by summarise: the second reading of one network, for the whole pool or the nodes in node_mask."""
    return summarise(read_chain(inputs, ages, point, pre_point), node_mask, n_shuffles, gain_reps, labels)


def plain_values(version, path=None, reading="pooled"):
    """{phi, gain} of the `reading` row (pooled, or a family) of the committed fitness_{version}.csv (the Phase 6 reading, quoted and never recomputed here)."""
    path = load.results_dir(RQ) / f"fitness_{version}.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/fitness.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in ("reading", "phi", "gain") if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    rows = frame[frame["reading"] == reading]
    if len(rows) != 1:
        raise ValueError(f"{path} has {len(rows)} {reading} rows, expected exactly 1")
    number = lambda text: float(text) if text != "" else float("nan")  # noqa: E731
    return {"phi": number(rows["phi"].iloc[0]), "gain": number(rows["gain"].iloc[0])}


# ---------------------------------------------------------------- the spread file
def _round8(values):
    """Floats rounded to the 8 significant digits that are written, so a reader gets exactly what the CSV shows."""
    return values.astype(float).map(lambda v: float(format(v, ".8g")))


def _check_labels(columns, where):
    named = [c for c in columns if "label" in str(c).lower()]
    if named:
        raise ValueError(f"{where} has a column that names a label {named}: the second reading carries no label (D-05)")


def _check_frame(frame, where):
    """Refuse a typed frame that breaks the contract (see the module docstring); ValueError names `where`."""
    unknown = sorted(set(frame["version"]) - set(load.VERSIONS))
    if unknown:
        raise ValueError(f"{where} has version {unknown} outside {list(load.VERSIONS)}")
    unknown = sorted(set(frame["kernel_fit"]) - set(KERNEL_FITS))
    if unknown:
        raise ValueError(f"{where} has kernel_fit {unknown} outside {list(KERNEL_FITS)}")
    unknown = sorted(set(frame["group"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"{where} has group {unknown} outside {list(GROUPS)}")
    if set(frame["reading"]) - {READING}:
        raise ValueError(f"{where} has reading {sorted(set(frame['reading']) - {READING})}: every row must say {READING!r} (D-05)")
    twice = frame.duplicated(["version", "kernel_fit", "group"], keep=False)
    if twice.any():
        raise ValueError(f"{where} has a (version, kernel_fit, group) twice: {frame.loc[twice, ['version', 'kernel_fit', 'group']].drop_duplicates().values.tolist()}")
    shape, sigma = fitness_params._moments(frame["phi"].to_numpy(float))
    for column, expected in (("gamma_shape", shape), ("lognormal_sigma", sigma)):
        if not np.isclose(frame[column].to_numpy(float), expected, rtol=MOMENT_RTOL, atol=0.0, equal_nan=True).all():
            raise ValueError(f"{where} has a {column} that does not follow from phi (gamma_shape = 1 / phi, lognormal_sigma = sqrt(log(1 + phi)))")


def spread_frame(rows):
    """DataFrame with SPREAD_COLUMNS from one dict per row, typed, floats rounded to 8 digits, rows by version, kernel fit and group.

    Every dict needs every column except gamma_shape and lognormal_sigma, which are computed from phi. ValueError for a row that
    gives them, a missing or unknown key (and any key that names a label), a reading other than "secondary", and a row twice.
    """
    frame = pd.DataFrame(list(rows))
    _check_labels(frame.columns, "the spread rows")
    supplied = [c for c in COMPUTED if c in frame.columns]
    if supplied:
        raise ValueError(f"{supplied} are computed from phi and must not be given")
    wanted = [c for c in SPREAD_COLUMNS if c not in COMPUTED]
    missing = [c for c in wanted if c not in frame.columns]
    extra = [c for c in frame.columns if c not in wanted]
    if missing or extra:
        raise ValueError(f"spread rows need exactly {wanted}: missing {missing}, unknown {extra}")
    phi = pd.to_numeric(frame["phi"])
    if (phi < 0).any():
        raise ValueError("phi must be >= 0 (an overdispersion), a row has a negative value")
    frame["gamma_shape"], frame["lognormal_sigma"] = (pd.Series(v, index=frame.index) for v in fitness_params._moments(phi.to_numpy(float)))
    frame = frame[list(SPREAD_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "text":
            frame[column] = frame[column].astype(str)
        elif kind == "bool":
            frame[column] = frame[column].astype(bool)
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = _round8(pd.to_numeric(frame[column]))
    _check_frame(frame, "the spread rows")
    order = np.lexsort((frame["group"].map(GROUPS.index).to_numpy() if frame["group"].isin(GROUPS).all() else np.zeros(len(frame)),
                        frame["kernel_fit"].map(KERNEL_FITS.index).to_numpy(), frame["version"].map(load.VERSIONS.index).to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def write_spread(frame):
    """Write aging_fitness.csv to results/rq2 through load.save_table; the frame must come from spread_frame and pass the reader's checks."""
    if list(frame.columns) != list(SPREAD_COLUMNS):
        raise ValueError("the frame must come from spread_frame (SPREAD_COLUMNS in order)")
    _check_frame(frame, NAME)
    return load.save_table(frame, NAME, RQ, float_format=params.FLOAT_FORMAT)


def read_spread(path=None):
    """The spread file as a typed DataFrame (text, bool, Int64, float; an empty cell is NaN); ValueError for everything the docstring lists.

    path None means results/rq2/aging_fitness.csv (HFG_RESULTS applies); FileNotFoundError names the stage that writes it.
    """
    path = load.results_dir(RQ) / f"{NAME}.csv" if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run the stage that writes it (rq2_growth/aging_spread.py)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    _check_labels(frame.columns, str(path))
    missing = [c for c in SPREAD_COLUMNS if c not in frame.columns]
    extra = [c for c in frame.columns if c not in SPREAD_COLUMNS]
    if missing or extra:
        raise ValueError(f"{path} does not have the SPREAD_COLUMNS: missing {missing}, unknown {extra}")
    frame = frame[list(SPREAD_COLUMNS)].copy()
    for column, kind in TYPES.items():
        if kind == "bool":
            frame[column] = as_bool(frame[column])
        elif kind == "int":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif kind == "float":
            frame[column] = pd.to_numeric(frame[column].replace("", np.nan)).astype(float)
    _check_frame(frame, str(path))
    return frame


def spread_row(frame, version, fit, group="pooled"):
    """The one row of a read frame for (version, fit, group) as a Series; ValueError when it is missing, and for an unknown name."""
    if fit not in KERNEL_FITS:
        raise ValueError(f"fit must be one of {KERNEL_FITS}, not {fit!r}")
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}")
    rows = frame[(frame["version"] == version) & (frame["kernel_fit"] == fit) & (frame["group"] == group)]
    if len(rows) != 1:
        raise ValueError(f"the spread file has {len(rows)} rows for version {version!r}, kernel_fit {fit!r}, group {group!r}; expected 1")
    return rows.iloc[0]


CUTOFF = fitness_rule.CUTOFF  # the pre-registered cutoff of the hold-out, stamped on every row
