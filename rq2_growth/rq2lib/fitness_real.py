"""The real-data fitness chain shared by the Phase 6 stages, and the pre-registration preflight that guards it (D-08).

Order (D-08). The decision rule, the D-05 cutoff and score and the D-06 statistics are committed before any fitness number of the
real network is viewed. Every stage that computes eta on the real data therefore calls preflight() first. It refuses to go on
(PreflightError, a ValueError; the stages print the reason and exit with EXIT_REFUSED = 4, "refused by the pre-registration order")
unless all three hold:
  - results/rq2/fitness_rule.csv exists, is readable and passes fitness_rule.check_rule (every version, every threshold, every
    separation check passed, no provisional row);
  - the frozen group table rq2_growth/external/groups.parquet exists and its md5 equals parquet_md5 in its provenance sidecar
    (the table is frozen before fitness is viewed, D-11);
  - results/rq2/fitness_null.csv has the md5 that the rule table recorded as null_md5 (the null the thresholds were set from was
    not edited afterwards).
It returns {rule, rule_md5, groups_md5, null_md5} so the stage can print and store them.

The chain. window() is the pooled four-family window of the full version (as kernel_fe.py); real_inputs(version, start, end) loads
the net, replays it with the date supplement (on by default), stores the net context and the family codes, and reads the version's
params file. reading() fits nothing: it takes (a, beta) from a row of params_{version}.csv through rq2lib.params and runs the
D-01 estimator of rq2lib.fitness on those. The pooled reading uses the version's primary row (params.primary_row); a family reading
uses that family's headline row (group = the family, series all, fit headline, window family) and the nodes whose first family it
is (family_codes; a node in two families is read in the first family of params.FAMILIES, inp["n_multi"] counts those nodes). The
month factors c_m are recomputed from (a, beta) on the reading's own pieces, because the params file has no month factors (research
Pitfall 1). No function here takes or reads an official flag: official nodes stay in the pool and get an eta like any other node
(FIT-01); the official flag enters a stage only after eta exists, in the stage itself.

    fitness_real.preflight()                                    # exit 4 in the stage when this raises PreflightError
    start, end = fitness_real.window()
    inp = fitness_real.real_inputs("no_swarm", start, end)
    readings = fitness_real.standard_readings(inp)              # {"pooled": ..., "Llama": ..., "Mistral": ..., ...}
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import load
from rq2lib import bootstrap, events, exposure, fitness, fitness_rule, outside, params
from rq2lib.stagekit import iso

RQ = "rq2"
NET_KEY = "fitness_pooled4"  # stream label of the pooled four-family net of the fitness stages
RULE_NAME = "fitness_rule.csv"
NULL_NAME = "fitness_null.csv"
GROUPS_PARQUET = outside.OUTSIDE_PARQUET.parent / "groups.parquet"  # the frozen group table of D-11, next to the other frozen tables
EXIT_REFUSED = 4  # exit code of a stage that the preflight refused
KERNEL_GROUPS = ("pooled",) + params.FAMILIES


class PreflightError(ValueError):
    """A real fitness stage was asked to run before the pre-registration is complete (D-08); the message says what is missing."""


# ---------------------------------------------------------------- preflight
def _md5(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


def _check_rule(rule_path):
    path = Path(load.results_dir(RQ) / RULE_NAME if rule_path is None else rule_path)
    try:
        frame = fitness_rule.read_rule(path)
    except FileNotFoundError:
        raise PreflightError(f"{RULE_NAME} not found at {path}: the decision rule must be committed before any real fitness "
                             "number is computed (D-08)") from None
    except ValueError as e:
        raise PreflightError(f"{RULE_NAME} at {path} cannot be read: {e}") from None
    try:
        fitness_rule.check_rule(frame)
    except ValueError as e:
        raise PreflightError(f"{RULE_NAME} at {path} is not usable: {e}") from None
    return path, frame


def _check_groups(groups_path):
    path = Path(GROUPS_PARQUET if groups_path is None else groups_path)
    sidecar = outside.sidecar_path(path)
    for item in (path, sidecar):
        if not item.is_file():
            raise PreflightError(f"frozen groups table: {item} not found (the group table is frozen before fitness is viewed, D-11)")
    want = json.loads(sidecar.read_text(encoding="utf-8")).get("parquet_md5")
    if not want:
        raise PreflightError(f"frozen groups table: {sidecar} has no parquet_md5")
    got = _md5(path)
    if got != want:
        raise PreflightError(f"frozen groups table: md5 of {path.name} is {got}, its sidecar says parquet_md5 {want}: "
                             "the frozen table was changed")
    return got


def _check_null(null_path, rule):
    path = Path(load.results_dir(RQ) / NULL_NAME if null_path is None else null_path)
    if not path.is_file():
        raise PreflightError(f"{NULL_NAME} not found at {path}: the null the thresholds were set from must exist (D-08)")
    got = _md5(path)
    recorded = sorted(set(rule["null_md5"]))
    if recorded != [got]:
        raise PreflightError(f"{NULL_NAME} md5 {got} differs from null_md5 {recorded} in the rule table: the null was changed after "
                             "the rule was written")
    return got


def preflight(rule_path=None, groups_path=None, null_path=None):
    """{rule (frame), rule_md5, groups_md5, null_md5} when the D-08 order is met; PreflightError naming the first missing piece.

    The three paths default to results/rq2/fitness_rule.csv (HFG_RESULTS applies), rq2_growth/external/groups.parquet and
    results/rq2/fitness_null.csv. Nothing is written.
    """
    path, rule = _check_rule(rule_path)
    groups_md5 = _check_groups(groups_path)
    null_md5 = _check_null(null_path, rule)
    return {"rule": rule, "rule_md5": _md5(path), "groups_md5": groups_md5, "null_md5": null_md5}


# ---------------------------------------------------------------- the chain
def window():
    """(start, end) epoch seconds of the real window: from the first family event of the full pooled net to events.WINDOW_END."""
    net = load.load_net("full", families=params.FAMILIES)
    start, end = events.family_window(net)
    return int(start), int(end)


def real_inputs(version, start, end):
    """Everything the readings of one version need, as a dict.

    Keys: version, net (the pooled four-family Net), ctx (bootstrap.net_context under NET_KEY), months, bounds, cohort_family
    (family_codes per node), n_multi (nodes in two or more families), params (params_{version}.csv through params.read_params),
    params_md5, entry_month_index (month of each node's pool entry, fitness.entry_month_index) and created_sec (node creation
    seconds with the date supplement, load.NO_TIME for an undated node). Raises ValueError for a dated event before the window start.
    """
    net = load.load_net(version, families=params.FAMILIES)
    dated = net.t[net.t != load.NO_TIME]
    if len(dated) and int(dated.min()) < start:
        raise ValueError(f"{version} has a dated event before the window start {iso(start)}")
    months, bounds = exposure.month_bounds(start, end)
    created = load.supplement_sec(net)
    rep = events.replay(net, start, end, node_sec=created)
    ctx = bootstrap.net_context(net, rep, bounds, months, version, NET_KEY)
    codes, n_multi = fitness.family_codes(net)
    frame = params.read_params(version)
    return {"version": version, "net": net, "ctx": ctx, "months": months, "bounds": bounds, "cohort_family": codes,
            "n_multi": n_multi, "params": frame, "params_md5": _md5(load.results_dir(RQ) / f"params_{version}.csv"),
            "entry_month_index": fitness.entry_month_index(ctx), "created_sec": created}


def kernel_row(inp, kernel_group, fit="headline"):
    """The params row of a reading: the primary row for the pooled headline, else (group, all, fit, family); ValueError if not one row."""
    if kernel_group not in KERNEL_GROUPS:
        raise ValueError(f"kernel_group must be one of {KERNEL_GROUPS}, not {kernel_group!r}")
    if kernel_group == "pooled" and fit == "headline":
        return params.primary_row(inp["version"])
    frame = inp["params"]
    rows = frame[(frame["group"] == kernel_group) & (frame["series"] == "all") & (frame["fit"] == fit) & (frame["window"] == "family")]
    if len(rows) != 1:
        raise ValueError(f"params_{inp['version']} has {len(rows)} rows for group {kernel_group}, series all, fit {fit}, window family; "
                         "expected exactly 1")
    return rows.iloc[0]


def reading(inp, kernel_group, node_mask=None, fit="headline", month_mask=None, hit_mask=None, span_months=None):
    """One reading of the real net: eta at the (a, beta) of a params row, with phi, the shrunk eta, the selection and the summaries.

    kernel_group is "pooled" or a family; fit "headline" or "all_k" (D-04 sensitivity). node_mask, month_mask, hit_mask and
    span_months go to fitness.estimate_eta unchanged (span_months is the D-02 12-month check). Returns a dict: a, beta, k_trunc
    (None without one), estimate (fitness.estimate_eta), phi (NB2 over the pool), phi_fit, eta_shrunk (gamma-prior posterior mean,
    NaN outside the pool), selected (bool, at least 10 hits and in the pool), coverage, sd_log_eta and share_above (per node, the
    share of expected hits from pieces above k_trunc; NaN everywhere without a k_trunc). A row without (a, beta) raises ValueError.
    """
    row = kernel_row(inp, kernel_group, fit)
    a, beta = float(row["a"]), float(row["beta"])
    if not (np.isfinite(a) and np.isfinite(beta)):
        raise ValueError(f"params_{inp['version']} row {kernel_group}/{fit} has no (a, beta): {row['fit_note'] or 'no fit'}")
    k_trunc = None if pd.isna(row["k_trunc"]) else int(row["k_trunc"])
    ctx = inp["ctx"]
    est = fitness.estimate_eta(ctx, a, beta, node_mask=node_mask, month_mask=month_mask, hit_mask=hit_mask,
                               cohort_family=inp["cohort_family"], span_months=span_months)
    pool = est["in_pool"]
    phi_fit = fitness.fit_phi(est["n"][pool], est["mu"][pool])
    selected = fitness.select_nodes(est["n"]) & pool
    shrunk = np.full(len(pool), np.nan)
    if np.isfinite(phi_fit["phi"]):
        shrunk[pool] = fitness.shrink(est["n"][pool], est["mu"][pool], phi_fit["phi"])
    share = fitness.above_trunc_share(ctx, est, k_trunc) if k_trunc is not None else np.full(len(pool), np.nan)
    return {"a": a, "beta": beta, "k_trunc": k_trunc, "estimate": est, "phi": phi_fit["phi"], "phi_fit": phi_fit,
            "eta_shrunk": shrunk, "selected": selected, "coverage": fitness.coverage(est["n"], selected, pool),
            "sd_log_eta": fitness.sd_log_eta(est["eta"], selected), "share_above": share}


def standard_readings(inp, fit="headline", span_months=None):
    """{"pooled": the primary-row reading of every node, family: that family's row on the nodes whose first family it is}.

    The family node mask is cohort_family == the family's index, so a node in two families is read once, in the first of
    params.FAMILIES that holds it (inp["n_multi"] counts those nodes).
    """
    out = {"pooled": reading(inp, "pooled", fit=fit, span_months=span_months)}
    for index, family in enumerate(params.FAMILIES):
        out[family] = reading(inp, family, node_mask=inp["cohort_family"] == index, fit=fit, span_months=span_months)
    return out
