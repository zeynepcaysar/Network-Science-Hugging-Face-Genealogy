"""Score rows of the growth-model ladder: the real network against the replicate arrays of every rung, the votes of D-07 and the fixed sentences
of the notes (MODEL-03, MODEL-04; D-02, D-03, D-05, D-06, D-07, D-08, D-09, D-10, D-15).

This module holds no rule. A rung fails a statistic by rq2lib.validation_rule (D-06, D-09), M3 and the joint fit are compared by its vote and verdict
(D-07), and what a statistic is comes from rq2lib.validation (on a real network) and from the arrays of rq2lib.ladder_runs.measure (on a simulated
one). Here the pieces are put in one table, in one fixed order, for the validation table of plan 08-08 and for the hold-out stages that come after it.

One row per version, rung and statistic, SCORE_COLUMNS in this order:

    version, group, rung, statistic    group is "pooled" for the statistics of the four-family network, "families" for the counted depth (the mean
                                       over the four families, seed by seed) and the family itself for the depth of one family
    role                               "counted" (D-08: degree shape, leaf share, top-10 edge share, top-20 overlap, depth), "shown" (young share and the
                                       depth of each family: direction and size of the miss, no fail) or "diagnostic" (the tail slope, D-15: no fail, no vote)
    status                             "scored", "no estimate" (the networks give no finite value, or a hold-out stage has none for this cell) or "not
                                       scored" (the counted depth when a family is absent, or a base row: no mean of the others is formed)
    step, n_networks                   the simulator step of the rung and the number of networks behind the row
    real, median, lo, hi               the real value, the median of the simulated values and the 2.5 and 97.5 percentiles; for the degree shape the
                                       distance of the real network, the median of the simulated distances and, in hi, their 95th percentile (one-sided)
    fails, direction, miss, miss_rel   validation_rule.score (score_shape for the degree shape); fails only for counted rows, empty otherwise
    closeness                          the distance that D-07 compares (validation_rule.closeness; the distance itself for the degree shape); counted and shown rows
    note, provisional                  what a reader must know about the row; whether the run was smaller than the full one

A cell of rows without networks has to be named in `absent` with its reason; there is no silent gap. The depth of the four families is formed seed by seed
and only when all four are there.

The family hold-out (D-13) reads one family on its own: group_rows forms its rows, where the group is the family and the depth is its own and counted.

    rows = score_table.score_rows(real, networks, steps, rungs=ladder.RUNGS, absent=None)   # real[version], networks[(version, group, rung)]
    votes = score_table.votes_of(rows); validation_rule.verdict(votes)
"""
import numpy as np
import pandas as pd

import load
from rq2lib import groups, heldout, ladder, params, tail_fit, validation, validation_rule

SCORE_COLUMNS = ("version", "group", "rung", "statistic", "role", "status", "step", "n_networks", "real", "median", "lo", "hi", "fails", "direction",
                 "miss", "miss_rel", "closeness", "note", "provisional")
TEXT = ("version", "group", "rung", "statistic", "role", "status", "direction", "note")
STATISTICS = validation_rule.COUNTED + validation_rule.SHOWN + validation_rule.DIAGNOSTIC   # the order of the rows of one rung
POOLED_STATISTICS = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "young_share", "tail_slope")   # read on the pooled four-family network
FAMILIES = params.FAMILIES
POOLED, FAMILY_MEAN = "pooled", "families"
STATUSES = ("scored", "no estimate", "not scored")
BASE_STATISTICS = ("models", "links", "leaf_share", "top10_share", "mean_depth", "kmax_over_n")
BASE_REASON = "a simulated network has no matched-base subtrees: which model a slot attaches to is drawn"
TAIL_NOTE = (f"diagnostic (D-15): x_min {tail_fit.XMIN}, the pooled four-family network, models with at least {tail_fit.XMIN} children, "
             f"at least {tail_fit.MIN_TAIL} of them needed for a fit; no fail and no vote")
TAIL_BOUND = ("The fit looks for an exponent of at most 3 (the range of the powerlaw package), so a tail slope of 3 reads \"3 or steeper\" and is no estimate: every M0 network ends there, "
              "and the distance of the real value to it is a lower limit.")
PHASE8_KNEW = ("What Phase 8 knew before its rule was closed: the real network's top-20 overlap and young share, and those of M0, M1, M2 and gamma, the "
               "controls without aging of Phase 7, were published in hubs.md and first_movers.md. No network with aging was read before the rule of "
               "plan 08-05 was closed (D-07), and no rule, step or seed was changed after the first score of the validation table. Parameters were: on 2026-12-27, after the "
               "scores had been read, the offset a of M1 and M2, the fitness spread of M2 and the fitness of the old models of M2 and M3 in the forecast were corrected, and so was the order of "
               "ties in the real monthly top-20 lists. What was wrong and the scores before and after are in the section \"Corrected after the first score\" of ladder_table.md, "
               "family_holdout.md and forecast.md; what changed in the readings of alpha_diag.md and condensation.md is in the section of that name there.")
DECLARATION_OF = "The declaration of Phase 7, word for word; \"this phase\" in it is Phase 7:"   # the stages of Phase 8 do compute these statistics
CUT_UPPER = ("The run of M1′ at the upper 95% limit of its beta (D-03) was not made: it is second on the cut list of D-02 (plan 08-18 has not run), so "
             "M1′ appears at the measured beta only.")
CUT_LIMITS = ("The check that reruns M3 and the joint fit at the ends of the interval of beta (D-10) was not made: it is first on the cut list of D-02 "
              "and the owner cut it on 2026-12-27 as a known limitation (plan 08-19), so it is not known whether a verdict changes at the ends of that interval.")
DONE_UPPER = "The run of M1′ at the upper 95% limit of its beta (D-03) was made; see ladder_params.csv and the rows of M1′ upper in the tables above (M1p_upper in the csv files)."
DONE_LIMITS = "The check that reruns M3 and the joint fit at the ends of the interval of beta (D-10) was made; see ladder_limits.md."
LEFT_OUT_UPPER = ("M1′ at the upper 95% limit of its beta (D-03) is not part of this table, because the request named other rungs only. Its parameters are there (ladder_params.csv): "
                  "run rq2_growth/ladder_run.py and rq2_growth/ladder_table.py without --rungs to have it in the table.")
PRESENT = ("upper_limit", "upper_limit_left_out", "beta_limits")


# ---------------------------------------------------------------- values of one network
def _finite(values):
    values = np.asarray(values, np.float64).ravel()
    return values[np.isfinite(values)]


def value_of(arrays, statistic):
    """The value of one scalar statistic on one network, from its replicate arrays (NaN when the network has none)."""
    if statistic in ("leaf_share", "top10_share"):
        return float(arrays[statistic])
    if statistic == "top20_overlap":
        found = _finite(arrays["overlap_new"])
        return float(np.median(found)) if len(found) else float("nan")
    if statistic == "young_share":
        hits = int(arrays["young_hits"])
        return float(arrays["young"]) / hits if hits else float("nan")
    if statistic == "tail_slope":
        return float(arrays["alpha5"])
    if statistic == "depth":
        return float(arrays["mean_depth"])
    raise ValueError(f"no scalar statistic {statistic!r}")


def _num(value):
    """A float, or None for a missing or not finite value."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _row(version, group, rung, statistic, role, step, provisional):
    row = {name: None for name in SCORE_COLUMNS}
    row.update(version=version, group=group, rung=rung, statistic=statistic, role=role, status="scored", step=_num(step), n_networks=0, note="",
               direction="", provisional=bool(provisional))
    return row


def _no_value(row, real, reason, status="no estimate", direction="none"):
    row.update(status=status, real=_num(real), direction=direction if status == "no estimate" else "", note=reason)
    return row


# ---------------------------------------------------------------- one row from values
def _scalar(row, real, values):
    """Fill a row from the real value and the simulated values by validation_rule.score (diagnostic for the tail slope)."""
    values = np.asarray(values, np.float64)
    row["n_networks"] = len(values)
    if _num(real) is None:
        return _no_value(row, None, "the real network has no value for this statistic")
    if row["role"] == "diagnostic":
        got = validation_rule.diagnostic(real, values)
        got["fails"] = None
    else:
        got = validation_rule.score(real, values)
        if not got["n_valid"]:
            got["fails"] = None
    if got["direction"] == "none":
        return _no_value(row, real, f"none of the {len(values)} networks has a finite value")
    row.update(real=float(real), median=_num(got["median"]), lo=_num(got["lo"]), hi=_num(got["hi"]), direction=got["direction"], miss=_num(got["miss"]),
               miss_rel=_num(got["miss_rel"]))
    if row["role"] == "counted":
        row["fails"] = bool(got["fails"])
    if row["role"] != "diagnostic":
        row["closeness"] = _num(validation_rule.closeness(real, got["median"]))
    parts = [TAIL_NOTE] if row["role"] == "diagnostic" else []
    if got["n_nan"]:
        parts.append(f"{got['n_nan']} of {len(values)} networks have no value and are left out")
    row["note"] = "; ".join(parts)
    return row


def _curve(arrays):
    try:
        return validation.tail_curve((np.asarray(arrays["hist_k"], np.int64), np.asarray(arrays["hist_n"], np.int64)))
    except ValueError:
        return np.array([])   # a network without a child is counted out by score_shape


def _shape(row, real_hist, nets):
    """Fill the degree-shape row: validation_rule.score_shape of the real curve against the curves of the rung's own networks."""
    row["n_networks"] = len(nets)
    try:
        real_curve = validation.tail_curve((np.asarray(real_hist[0], np.int64), np.asarray(real_hist[1], np.int64)))
    except ValueError:
        return _no_value(row, None, "the real network has no model with a child")
    got = validation_rule.score_shape(real_curve, [_curve(a) for a in nets])
    if got["fails"] is None:
        return _no_value(row, None, f"fewer than two of the {len(nets)} networks have a curve")
    row.update(real=float(got["d_real"]), median=_num(got["median"]), hi=_num(got["limit"]), fails=bool(got["fails"]), direction=got["direction"],
               miss=_num(got["miss"]), miss_rel=_num(got["miss_rel"]), closeness=_num(got["closeness"]),
               note=f"largest gap at x = {got['x']}; hi is the {validation_rule.SHAPE_PCT:g}th percentile of the distances of the rung's own networks to their median curve")
    if got["n_nan"]:
        row["note"] += f"; {got['n_nan']} of {len(nets)} networks have no curve and are left out"
    return row


# ---------------------------------------------------------------- the table
def _check_absent(absent):
    absent = dict(absent or {})
    for key, reason in absent.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{key} is absent and gives no reason: say why")
    return absent


def score_rows(real, networks, steps, rungs=None, versions=None, absent=None, provisional=False):
    """The rows of the validation table: [dict of SCORE_COLUMNS], version by version, rung by rung, statistic by statistic (STATISTICS).

    real[version] is {"hist": (k, n), "leaf_share", "top10_share", "top20_overlap", "young_share", "tail_slope", "depth": {family: value}}; networks[(version,
    group, rung)] the replicate arrays of that cell in seed order (group "pooled" or a family; the depth of the four families is formed index by index, so the
    four lists must be equally long, ValueError otherwise); steps[rung] the simulator step. rungs defaults to ladder.RUNGS and versions to the keys of real, in
    load.VERSIONS order. absent is {(version, group, rung): reason} for a cell without networks (hold-out stages only): its rows read "no estimate" with n_networks 0
    and the reason, and the counted depth reads "not scored" and names the family. A cell that is neither in networks nor in absent is a ValueError.
    """
    absent = _check_absent(absent)
    rungs = tuple(ladder.RUNGS if rungs is None else rungs)
    versions = [v for v in load.VERSIONS if v in (real if versions is None else versions)]
    out = []
    for version in versions:
        truth = real[version]
        for rung in rungs:
            step = steps[rung]

            def cell(group):
                key = (version, group, rung)
                if key in absent:
                    return None, absent[key]
                if not networks.get(key):
                    raise ValueError(f"no networks for {version} {group} {rung}: pass them or name the cell in `absent` with its reason")
                return networks[key], ""

            def fresh(statistic, group):
                role = "counted" if statistic in validation_rule.COUNTED else "diagnostic" if statistic in validation_rule.DIAGNOSTIC else "shown"
                return _row(version, group, rung, statistic, role, step, provisional)

            pooled, why = cell(POOLED)
            family = {f: cell(f) for f in FAMILIES}
            depths = {f: [value_of(a, "depth") for a in nets] for f, (nets, _) in family.items() if nets is not None}
            for statistic in STATISTICS:
                if statistic in POOLED_STATISTICS:
                    row = fresh(statistic, POOLED)
                    if pooled is None:
                        out.append(_no_value(row, None if statistic == "degree_shape" else truth[statistic], why))
                    elif statistic == "degree_shape":
                        out.append(_shape(row, truth["hist"], pooled))
                    else:
                        out.append(_scalar(row, truth[statistic], [value_of(a, statistic) for a in pooled]))
                elif statistic == "depth":
                    row = fresh(statistic, FAMILY_MEAN)
                    real_mean = float(np.mean([truth["depth"][f] for f in FAMILIES]))
                    lost = [f"{f}: {family[f][1]}" for f in FAMILIES if family[f][0] is None]
                    if lost:
                        out.append(_no_value(row, real_mean, "the mean over the four families needs all four; " + "; ".join(lost), status="not scored"))
                        continue
                    sizes = {f: len(depths[f]) for f in FAMILIES}
                    if len(set(sizes.values())) != 1:
                        raise ValueError(f"the four families have different numbers of networks for {version} {rung} ({', '.join(f'{f} {n}' for f, n in sizes.items())}): "
                                         "the depth is the mean over the four families seed by seed")
                    _scalar(row, real_mean, np.mean([depths[f] for f in FAMILIES], axis=0))
                    out.append(row)
                else:
                    name = statistic.split(":")[1]
                    row = fresh(statistic, name)
                    if family[name][0] is None:
                        out.append(_no_value(row, truth["depth"][name], family[name][1]))
                    else:
                        out.append(_scalar(row, truth["depth"][name], depths[name]))
    return out


def group_rows(real, networks, step, version, group, rung, absent="", provisional=False):
    """The rows of one rung on one family alone (the family hold-out, D-13): the five counted statistics, the young share (shown) and the tail slope.

    real is {"hist": (k, n), "leaf_share", "top10_share", "top20_overlap", "young_share", "tail_slope", "depth": value} of the family's own network and
    networks the replicate arrays of that cell. Every statistic is read on that network, so depth is the family's own mean depth and it is counted; no
    mean over families is formed. A cell without networks passes its reason in `absent` (every row reads "no estimate"); with neither, ValueError.
    """
    if not networks and not str(absent).strip():
        raise ValueError(f"no networks for {version} {group} {rung}: pass them or give the reason in `absent`")
    out = []
    for statistic in validation_rule.COUNTED + ("young_share",) + validation_rule.DIAGNOSTIC:
        role = "counted" if statistic in validation_rule.COUNTED else "diagnostic" if statistic in validation_rule.DIAGNOSTIC else "shown"
        row = _row(version, group, rung, statistic, role, step, provisional)
        truth = None if statistic == "degree_shape" else real[statistic]
        if absent:
            out.append(_no_value(row, truth, absent))
        elif statistic == "degree_shape":
            out.append(_shape(row, real["hist"], networks))
        else:
            _scalar(row, truth, [value_of(a, statistic) for a in networks])
            if statistic == "top20_overlap" and _num(truth) is None:
                row["note"] = "the family has no two months in a row with a top-20 list"
            out.append(row)
    return out


def table_frame(rows):
    """ladder_table.csv as a typed frame in the order of the rows: text as str, n_networks as Int64, floats at 8 digits, fails as True, False or empty."""
    frame = pd.DataFrame([{c: r.get(c) for c in SCORE_COLUMNS} for r in rows], columns=list(SCORE_COLUMNS))
    for column in SCORE_COLUMNS:
        if column in TEXT:
            frame[column] = frame[column].fillna("").astype(str)
        elif column == "n_networks":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        elif column == "fails":
            frame[column] = frame[column].astype(object)
        elif column == "provisional":
            frame[column] = frame[column].astype(bool)
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float).map(lambda v: float(format(v, ".8g")))
    return frame


# ---------------------------------------------------------------- the CCDF table
def _thinned(ks, extra, points):
    """The distinct x of the real network, at most `points` of them log-spaced (first and last kept), plus the x of the largest gap."""
    ks = np.unique(np.asarray(ks, np.int64))
    ks = ks[ks >= 1]
    if len(ks) > points:
        ks = ks[np.unique(np.round(np.geomspace(1, len(ks), points)).astype(int)) - 1]
    return np.unique(np.append(ks, extra))


def shape_rows(real, networks, rungs=None, versions=None, points=200):
    """[{version, rung, x, real, median, lo, hi}]: the CCDF P(K >= x | K >= 1) of the real network and the median and 95% band of the pooled networks of a rung.

    x is the distinct child count of the real network (at most `points`, log-spaced) plus the x of the largest gap to the median curve, so the largest gap
    of the table is the degree-shape distance of the row. Curves shorter than the longest end in 0.
    """
    rungs = tuple(ladder.RUNGS if rungs is None else rungs)
    versions = [v for v in load.VERSIONS if v in (real if versions is None else versions)]
    out = []
    for version in versions:
        real_hist = (np.asarray(real[version]["hist"][0], np.int64), np.asarray(real[version]["hist"][1], np.int64))
        real_curve = validation.tail_curve(real_hist)
        for rung in rungs:
            curves = [c for c in (_curve(a) for a in networks.get((version, POOLED, rung), [])) if len(c)]
            if len(curves) < 2:
                continue
            width = max(len(real_curve), max(len(c) for c in curves))
            grid = np.zeros((len(curves), width))
            for i, c in enumerate(curves):
                grid[i, :len(c)] = c
            truth = np.zeros(width)
            truth[:len(real_curve)] = real_curve
            median = np.median(grid, axis=0)
            star = int(np.argmax(np.abs(truth - median))) + 1
            xs = _thinned(real_hist[0][real_hist[1] > 0], star, points)
            lo, hi = np.percentile(grid[:, xs - 1], validation_rule.BAND, axis=0)
            out += [{"version": version, "rung": rung, "x": int(x), "real": float(truth[x - 1]), "median": float(median[x - 1]), "lo": float(a), "hi": float(b)}
                    for x, a, b in zip(xs, lo, hi)]
    return out


# ---------------------------------------------------------------- votes (D-07)
def votes_of(rows):
    """{version: {statistic: "M3", "joint", "tie" or "not scored"}} of the counted rows of M3 and the joint fit (validation_rule.vote on their closeness).

    A statistic without two scored rows reads "not scored"; validation_rule.verdict refuses such a table and second_reading names it.
    """
    by = {(r["version"], r["rung"], r["statistic"]): r for r in rows if r["rung"] in validation_rule.RUNGS and r["role"] == "counted"}
    out = {}
    for version in [v for v in validation_rule.VERSIONS if any(r["version"] == v for r in rows)]:
        out[version] = {}
        for statistic in validation_rule.COUNTED:
            pair = [by.get((version, rung, statistic)) for rung in validation_rule.RUNGS]
            ready = all(r is not None and r["status"] == "scored" and _num(r["closeness"]) is not None for r in pair)
            out[version][statistic] = validation_rule.vote(pair[0]["closeness"], pair[1]["closeness"]) if ready else validation_rule.NOT_SCORED
    return out


def vote_reasons(rows):
    """{version: {statistic: reason}} for every "not scored" vote of votes_of(rows): the notes of the rows that have no score."""
    reasons = {}
    by = {(r["version"], r["rung"], r["statistic"]): r for r in rows if r["rung"] in validation_rule.RUNGS and r["role"] == "counted"}
    for version, per in votes_of(rows).items():
        for statistic, vote in per.items():
            if vote == validation_rule.NOT_SCORED:
                text = [f"{rung}: {by[(version, rung, statistic)]['note'] or by[(version, rung, statistic)]['status']}" for rung in validation_rule.RUNGS
                        if (version, rung, statistic) in by and by[(version, rung, statistic)]["status"] != "scored"]
                reasons.setdefault(version, {})[statistic] = "; ".join(text) or "no rows for M3 and the joint fit"
    return reasons


# ---------------------------------------------------------------- the matched base models (real rows only)
def base_rows(net, window, node_sec, since=None, version=""):
    """Real rows of the four matched base models (groups.base_masks, the subtree of each base and its instruct model): the simulated cells are empty.

    One row per base and statistic of BASE_STATISTICS (models, links, leaf share, top-10 edge share, mean depth, k_max over N), group "base:<label>", rung
    "n/a", status "not scored" and the reason in the note (BASE_REASON); the top-10 share is empty, with the reason, for a subtree of fewer than 10 models. With
    `since` (epoch second) leaf share, top-10 share, depth and links count what entered or was linked at or after it. `window` is accepted so that a caller passes
    what it passes to ladder_runs.measure; the rows hold no young share, which a base subtree is too small to read over twelve months.
    """
    node_sec = np.asarray(node_sec, np.int64)
    out = []
    for label, mask in groups.base_masks(net).items():
        sub = validation.subnet(net, mask)
        sec = node_sec[mask]
        got = {"models": sub.n_nodes, "links": int(validation.child_counts(sub, since).sum()), "leaf_share": validation.leaf_share(sub, since, sec),
               "top10_share": validation.top_share(sub, validation.TOP_N, since) if sub.n_nodes >= validation.TOP_N else None,
               "mean_depth": validation.mean_depth(sub, since, sec), "kmax_over_n": validation.kmax_over_n(sub)}
        for statistic in BASE_STATISTICS:
            row = _row(version, f"base:{label}", "n/a", statistic, "shown", None, False)
            note = BASE_REASON if got[statistic] is not None else f"fewer than {validation.TOP_N} models in the subtree, so there is no top {validation.TOP_N}; {BASE_REASON}"
            row.update(status="not scored", real=_num(got[statistic]), note=note)
            out.append(row)
    return out


# ---------------------------------------------------------------- fixed sentences of the notes
def held_out_section():
    """The lines of the section "Held out": the declaration of Phase 7 word for word, said to be that of Phase 7, and what Phase 8 knew before its rule."""
    return ["## Held out", "", DECLARATION_OF, "", heldout.HELD_OUT_DECLARATION, "", PHASE8_KNEW, ""]


def cut_section(present=()):
    """The lines that say which items of the cut list of D-02 were not run; `present` is a subset of PRESENT: "upper_limit" and
    "beta_limits" for what was run, "upper_limit_left_out" for a rung whose parameters are there and that the request did not name."""
    present = set(present)
    unknown = present - set(PRESENT)
    if unknown:
        raise ValueError(f"unknown cut item {sorted(unknown)}: the items are {list(PRESENT)}")
    return ["## What was cut", "", DONE_UPPER if "upper_limit" in present else LEFT_OUT_UPPER if "upper_limit_left_out" in present else CUT_UPPER, "",
            DONE_LIMITS if "beta_limits" in present else CUT_LIMITS, ""]


def absence_section(rows):
    """The lines that list every row that is not scored with its reason (the base rows are summarised in one sentence); a sentence when there are none."""
    lost = [r for r in rows if r["status"] != "scored" and not str(r["group"]).startswith("base:")]
    bases = [r for r in rows if str(r["group"]).startswith("base:")]
    lines = ["## What has no score", ""]
    if not lost:
        lines += ["Every row of the table has a score; no network, family or rung is missing.", ""]
    else:
        lines += ["| version | group | rung | statistic | status | reason |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['version']} | {r['group']} | {r['rung']} | {r['statistic']} | {r['status']} | {r['note']} |" for r in lost] + [""]
    if bases:
        lines += [f"The four matched base models have real rows only: {BASE_REASON}.", ""]
    return lines


def checked_on_free(path=None):
    """What the step of the rungs without aging was checked on, as a clause (numbers_ladder_step.csv); empty without the file, when the default step is used."""
    path = load.results_dir("rq2") / "numbers_ladder_step.csv" if path is None else path
    if not path.is_file():
        return ""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    checked = frame.loc[(frame["version"] == "") & (frame["name"] == "checked_on_aging_free"), "value"].iloc[0]
    return ("the step is not checked against a finer one, it is the finest step that was run" if checked.startswith("not checked")
            else f"the choice was checked on {checked}")


def median_clause(value, path):
    """The sentence that the step check read the mean of the monthly overlaps and the scores their median, with the rungs of which the median would not pass at the step that is
    used (ladder_step.csv beside the numbers file); empty without that table or without such a rung."""
    table = path.with_name("ladder_step.csv")
    if not table.is_file():
        return ""
    frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    frame = frame[(frame["statistic"] == "top20_overlap_median") & (frame["passes"] == "False")]
    lost = [r for r in frame.to_dict("records") if r["divisor"] == value[f"chosen_divisor_{r['class']}"]]
    if not lost:
        return ""
    return ("The check took the mean of the monthly top-20 overlaps and the scores take their median; with the median "
            + ", ".join(f"{r['rung']} on {r['version']}" for r in lost) + f" would not pass at the step it is grown at (ratio {', '.join(format(float(r['ratio']), '.3g') for r in lost)}, tolerance "
            f"{float(lost[0]['tolerance']):g}). ")


def step_section(path=None):
    """The lines that give the step of the rungs with and without aging and the versions it was checked on, from numbers_ladder_step.csv (plan 08-06)."""
    path = load.results_dir("rq2") / "numbers_ladder_step.csv" if path is None else path
    if not path.is_file():   # only a run without aging gets here: ladder_runs.chosen_step refuses the rungs with aging without the file
        return ["## Simulator step", "", f"{path.name} was not found (rq2_growth/ladder_step.py has not run), so the rungs without aging were grown at the default step "
                f"{load.SIM_STEP:g}.", ""]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    value = dict(zip(frame.loc[frame["version"] == "", "name"], frame.loc[frame["version"] == "", "value"]))
    text = (f"The rungs with aging (M3 and the joint fit) were grown at the step {float(value['chosen_step_aged']):g}, the default step divided by "
            f"{value['chosen_divisor_aged']}; the choice was checked on {value['checked_on_aged']}. The other rungs were grown at the step "
            f"{float(value['chosen_step_aging_free']):g}, the default step divided by {value['chosen_divisor_aging_free']}; {checked_on_free(path)}. "
            f"{median_clause(value, path)}The check grew M1 and M2 with the offset a that they had before the correction of 2026-12-27 and was not run again afterwards. "
            "The check and its figures are in ladder_step.md.")
    return ["## Simulator step", "", text, ""]
