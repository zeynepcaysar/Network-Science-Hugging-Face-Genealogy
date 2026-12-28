"""The main results of RQ2 side by side on the three versions of the network (DELIV-01).

Run:   python rq2_growth/robustness.py
       No arguments: it always covers the three versions, so no partial table can look final.
Input: tables that other stages committed in results/rq2/ (HFG_RESULTS replaces results/). It opens no network and needs no data folder.
Steps: each cell is read from one file by key and column (rq2lib.ledger). The first table has one row per main result and says whether
       the versions read the same; the second has the four families and the four matched base models on each version. A cell that was
       never computed says so with its reason, and nothing is computed to fill it.
Output: results/rq2/robustness.md is the note, robustness.csv holds every value with its file, key and column, numbers_robustness.csv
       holds the same values in the layout of every numbers file (series = row id, name = what the value is). Values are the stored
       text of up to 8 significant digits; the note rounds each one once from it. No date of the run: a rerun gives the same bytes.
Exit codes: 0 done; 1 an input is missing or unreadable, or a cell is empty without a known reason (nothing is written);
       2 an argument was given.

It computes no estimate, fits nothing and grows nothing. The reading of a row is the verdict that a stage wrote where there is
one; otherwise the column "How it was compared" holds the rule by which the versions are compared. All comparisons are strict
and are made on the stored values, never on the rounded ones: a value exactly on a limit counts as not beyond it.
"""
import argparse
import sys
from collections import namedtuple
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import load  # noqa: E402
from rq2lib import ledger, note, numbers, params  # noqa: E402

STAGE = "robustness"
RQ = "rq2"
OUTPUTS = ("robustness.csv", "numbers_robustness.csv", "robustness.md")
VERSIONS = load.VERSIONS
COLUMNS = ("table", "id", "result", "version", "group", "value", "lo", "hi", "status", "reason", "rule", "same_reading", "file",
           "key", "column", "format")

# ---------------------------------------------------------------- what a row reads
# One value of a row: `result` says what it is, `file` and `where` find the row ({v} stands for the version), `column` the cell.
# lo and hi are the limits that go with it: another column of the same row (a name) or another row (a change of `where`).
Q = namedtuple("Q", "result file where column fmt lo hi group op")
Got = namedtuple("Got", "raw text lo hi lo_text hi_text", defaults=("", "", "", ""))


def q(result, file, where, column="value", fmt="g3", lo=None, hi=None, group="pooled", op="value"):
    return Q(result, file, where, column, fmt, lo, hi, group, op)


# A row of the first table: cell(e) is the text of one version, reading(e) what is compared between the versions. e holds the
# values of one version by 'result', or 'result:group' for a group other than pooled. absent names the cells that were never
# computed: their column holds the reason.
Row = namedtuple("Row", "id name takes cell reading compared where absent", defaults=((),))


def same_reading(readings):
    """'yes' when all versions give the same reading."""
    return "yes" if len(set(readings)) == 1 else "no"


def number(got):
    return float(got.raw)


def with_limits(got):
    return f"{got.text} [{got.lo_text}, {got.hi_text}]"


MODELS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")     # the growth models, in the order of the ladder
OPTIONAL_MODEL = "M1p_upper"                                   # in the CSV only: it is no required model
TRANSFER_MODELS = ("M0", "M1", "M2", "M3", "joint")             # the family left out
FORECAST_MODELS = ("M0", "M1", "joint")                         # the models that have a forecast
NO_FORECAST = ("M2", "M3")
NO_AGING_NETWORKS = ("M0", "M1", "M2_measured", "gamma")        # the four networks grown without aging
CODES = {"M1p": "M1'"}
WINS_NEEDED = 3   # the stage's rule: one model is closer when it is closer on at least 3 of the five statistics
LABELS = {"M0": "neither popularity nor fitness (M0)", "M1": "popularity alone (M1)", "fitness_only": "fitness without popularity",
          "M2": "popularity and fitness (M2)", "undetermined": "undetermined"}
WINNERS = {"joint": "joint fit closer", "M3": "M3 closer"}


def span(e):
    return e["claimed_span"].raw


def model_counts(e, models):
    return ", ".join(f"{CODES.get(model, model)} {e[f'fails:{model}'].text}" for model in models)


def passing(e, models):
    """The models that fail no statistic."""
    return tuple(model for model in models if int(e[f"fails:{model}"].raw) == 0)


def fewest_fails(e):
    least = min(int(e[f"fails:{model}"].raw) for model in TRANSFER_MODELS)
    return tuple(model for model in TRANSFER_MODELS if int(e[f"fails:{model}"].raw) == least)


def closer(e):
    """Which of the two models has enough wins on this version."""
    if int(e["wins_joint"].raw) >= WINS_NEEDED:
        return "joint"
    return "M3" if int(e["wins_M3"].raw) >= WINS_NEEDED else "neither"


def weak(e):
    """The joint fit has exactly the wins it needs, and some redraws of the simulated networks lose one."""
    return int(e["wins_above_needed"].raw) == 0 and float(e["redraws_kept"].raw) < 1


def joint_cell(e):
    kept = f"kept in {e['redraws_kept'].text} of redraws"
    wins = f"{e['wins_joint'].text} to {e['wins_M3'].text}"
    return f"{WINNERS.get(e['winner'].raw, e['winner'].raw)}, {wins}; {'weak: ' if weak(e) else ''}{kept}"


def place(e):
    """Where the real tail exponent lies beside the band of popularity alone; on a limit is inside."""
    real, band = number(e["alpha:real"]), e["alpha:M1"]
    if real < float(band.lo):
        return "below"
    return "above" if real > float(band.hi) else "inside"


def turnover(e):
    real = number(e["overlap:real"])
    return real < float(e["overlap:M1"].lo), real > float(e["overlap:gamma"].hi)


def above_all(e):
    return number(e["young_share:real"]) > max(float(e[f"young_share:{name}"].hi) for name in NO_AGING_NETWORKS)


def young_cell(e):
    most = max((e[f"young_share:{name}"] for name in NO_AGING_NETWORKS), key=lambda got: float(got.hi))
    return f"{e['young_share:real'].text} (without aging at most {most.hi_text})"


def _scalar(result, file, where, column="value", fmt="g3", **more):
    """A value of a numbers file: the row is found by version, family, series and name."""
    version, family, series, name = where
    return q(result, file, {"version": version, "family": family, "series": series, "name": name}, column, fmt, **more)


def _limits(name):
    """lo and hi of a numbers file: the rows <name>_lo and <name>_hi."""
    return {"lo": {"name": f"{name}_lo"}, "hi": {"name": f"{name}_hi"}}


def _ladder(result, series, name, version="{v}", fmt="count", group="pooled"):
    return _scalar(result, "numbers_ladder_table.csv", (version, "", series, name), fmt=fmt, group=group)


def _kernel_official(series):
    return q("beta", "kernel_official_{v}.csv", {"group": "pooled", "series": series, "window": "family", "run": "main",
                                                 "fit": "headline"}, "beta", lo="beta_lo", hi="beta_hi", group=series)


def _fails(file, rung, **where):
    """The statistics one growth model fails, and how many were compared, over the counted rows of a score table."""
    key = {"version": "{v}", "rung": rung, "role": "counted", **where}
    return (q("fails", file, key, "fails", "count", group=rung, op="sum"),
            q("comparisons", file, key, "fails", "count", group=rung, op="count"))


def _young(network):
    name = "young_share_recent"
    return _scalar("young_share", "numbers_first_movers.csv", ("{v}", network, "90d", name), fmt="percent", group=network,
                   **({} if network == "real" else _limits(name)))


def _overlap(network):
    name = "median_overlap"
    return _scalar("overlap", "numbers_hubs.csv", ("{v}", network, "new", name), group=network,
                   **({} if network == "real" else _limits(name)))


_PRIMARY = {"is_primary": "True"}
_FITNESS = {"reading": "pooled"}
_DOWNLOADS = {"version": "{v}", "set": "headline", "measure": "downloads_per_day"}
_OFFICIAL_TEST = {"version": "{v}", "test": "official_vs_community_beta"}
_ALPHA = {"version": "{v}", "population": "four families pooled", "x_min": "5"}

RESULTS = (
    Row("R01", "Kernel exponent beta, four families pooled (1 means: in proportion to popularity)",
        (q("beta", "params_{v}.csv", _PRIMARY, "beta", lo="beta_lo", hi="beta_hi"), q("p_adj", "params_{v}.csv", _PRIMARY, "p_adj")),
        lambda e: f"{with_limits(e['beta'])}, p {e['p_adj'].text}",
        lambda e: number(e["p_adj"]) < 0.05,
        "Is p below 0.05? (p tests whether beta differs from 1)", "kernel_families.md"),
    Row("R02", "Kernel exponent beta with the age of the parent held fixed",
        (_scalar("beta_fixed_age", "numbers_kernel_age.csv", ("{v}", "pooled", "all", "conditioned_beta"),
                 **_limits("conditioned_beta")),),
        lambda e: with_limits(e["beta_fixed_age"]),
        lambda e: float(e["beta_fixed_age"].lo) > 1,
        "Is the whole interval above 1?", "kernel_age.md"),
    Row("R03", "Beta of official parents against beta of community parents",
        (q("verdict", "kernel_official_tests.csv", _OFFICIAL_TEST, "verdict", "text"),
         q("p_adj", "kernel_official_tests.csv", _OFFICIAL_TEST, "p_adj"),
         _kernel_official("official"), _kernel_official("community")),
        lambda e: (f"{e['verdict'].text}: official {e['beta:official'].text}, community {e['beta:community'].text} "
                   f"(p {e['p_adj'].text})"),
        lambda e: e["verdict"].raw,
        "The verdict written in the result file", "kernel_official.md"),
    Row("R04", "Label of the fitness rule on the real network",
        (q("label", "fitness_{v}.csv", _FITNESS, "label", "text"),),
        lambda e: f"{LABELS.get(e['label'].raw, e['label'].raw)}, read together with the row on networks that age",
        lambda e: e["label"].raw,
        "The label written in the result file", "fitness.md"),
    Row("R05", "Fitness spread phi (how much more models differ in new children than popularity explains)",
        (q("phi", "fitness_{v}.csv", _FITNESS, "phi"),
         q("phi_limit", "fitness_rule.csv", {"version": "{v}", "threshold": "phi"}, "value"),
         q("phi_null_max", "fitness_{v}.csv", _FITNESS, "phi_null_max")),
        lambda e: f"{e['phi'].text} (limit {e['phi_limit'].text})",
        lambda e: number(e["phi"]) > number(e["phi_limit"]),
        "Is phi above its limit?", "fitness.md"),
    Row("R06", "Gain in predicting later children from a model's earlier fitness",
        (q("gain", "fitness_{v}.csv", _FITNESS, "gain", lo="gain_lo", hi="gain_hi"),
         q("gain_shuffle_p95", "fitness_{v}.csv", _FITNESS, "gain_shuffle_p95")),
        lambda e: f"{with_limits(e['gain'])}; shuffled {e['gain_shuffle_p95'].text}",
        lambda e: number(e["gain"]) > number(e["gain_shuffle_p95"]),
        "Is the gain above what shuffled fitness values give (95th percentile)?", "fitness.md"),
    Row("R07", "Fitness goes with downloads per day (rank correlation)",
        (q("rho", "fitness_outside.csv", _DOWNLOADS, "rho", lo="rho_lo", hi="rho_hi"),),
        lambda e: with_limits(e["rho"]),
        lambda e: float(e["rho"].lo) > 0,
        "Is the whole interval above 0?", "fitness_outside.md"),
    Row("R08", "Aging with beta free: ages at which models gain children more slowly than in nearly all simulated networks without aging",
        (_scalar("claimed_span", "numbers_aging.csv", ("{v}", "joint", "headline", "claimed_span"), fmt="text"),),
        lambda e: e["claimed_span"].text, span,
        "The same ages?", "aging.md"),
    Row("R09", "Aging with beta fixed at 1: the same claim",
        (_scalar("claimed_span", "numbers_aging.csv", ("{v}", "beta1", "headline", "claimed_span"), fmt="text"),),
        lambda e: e["claimed_span"].text, span,
        "The same ages?", "aging.md"),
    Row("R10", "The fitness rule on simulated networks that age and have no fitness",
        (_scalar("called_fitness", "numbers_aging_rule.csv", ("{v}", "pop_aging", "", "n_called_fitness"), fmt="count"),
         _scalar("networks", "numbers_aging_rule.csv", ("{v}", "pop_aging", "", "n_networks"), fmt="count"),
         _scalar("rule_fooled", "numbers_aging_rule.csv", ("", "", "", "verdict_triggered"), fmt="text")),
        lambda e: (f"{e['called_fitness'].text} of {e['networks'].text} read as fitness: "
                   + ("the rule is fooled" if e["rule_fooled"].raw == "1" else "the result file does not count the rule as fooled")),
        lambda e: int(e["called_fitness"].raw) > 0,
        "Is at least one such network read as fitness?", "aging_rule.md"),
    Row("R11", "Hub turnover: share of a month's top 20 that was in the top 20 the month before (median)",
        (_overlap("real"), _overlap("M1"), _overlap("gamma")),
        lambda e: (f"{e['overlap:real'].text}; popularity alone {e['overlap:M1'].lo_text} to {e['overlap:M1'].hi_text}, "
                   f"fitness alone {e['overlap:gamma'].lo_text} to {e['overlap:gamma'].hi_text}"),
        turnover, "Is the real value below popularity alone and above fitness alone?", "hubs.md"),
    Row("R12", "Share of new links that go to models younger than 90 days, last 12 months",
        (_young("real"),
         _scalar("young_share_first_months", "numbers_first_movers.csv", ("{v}", "real", "90d", "young_share_early"), fmt="percent",
                 group="real"),
         *(_young(name) for name in NO_AGING_NETWORKS)),
        young_cell, above_all, "Is the real value above all four networks without aging?", "first_movers.md"),
    Row("R13", "Growth models: statistics that each model fails, of 5",
        tuple(take for model in (*MODELS, OPTIONAL_MODEL) for take in (
            _ladder("fails", model, "n_counted_fail", group=model), _ladder("comparisons", model, "n_counted_scored", group=model))),
        lambda e: model_counts(e, MODELS),
        lambda e: passing(e, MODELS),
        "Does some model pass all five?", "ladder_table.md"),
    Row("R14", "Popularity and aging (joint fit) against popularity, fitness and aging (M3): which is closer",
        (_scalar("winner", "numbers_ladder_table.csv", ("", "", "verdict", "winner"), fmt="text"),
         _ladder("wins_joint", "verdict", "wins_joint"), _ladder("wins_M3", "verdict", "wins_M3"),
         _ladder("wins_above_needed", "resampling", "wins_above_needed"),
         _ladder("redraws_kept", "resampling", "keeps_enough_wins", fmt="percent")),
        joint_cell, closer,
        f"Which model wins at least {WINS_NEEDED} of 5? Weak: it has only {WINS_NEEDED} wins and some redraws lose one",
        "ladder_table.md"),
    Row("R15", "One family left out: comparisons that each model fails, of 20",
        tuple(take for model in TRANSFER_MODELS for take in _fails("family_holdout.csv", model)),
        lambda e: model_counts(e, TRANSFER_MODELS), fewest_fails,
        "Which model fails least?", "family_holdout.md"),
    Row("R16", "Forecast of twelve months: statistics that each model fails, of 5",
        tuple(take for model in FORECAST_MODELS for take in _fails("forecast.csv", model, status="scored")),
        lambda e: f"{model_counts(e, FORECAST_MODELS)}; {', '.join(NO_FORECAST)}: no forecast",
        lambda e: passing(e, FORECAST_MODELS),
        "Does some model with a forecast pass all five?", "forecast.md",
        tuple(q("fails", "forecast.csv", {"version": "{v}", "group": "pooled", "rung": model, "role": "counted",
                                          "statistic": "degree_shape", "status": "no estimate"}, "note", "text", group=model)
              for model in NO_FORECAST)),
    Row("R17", "Tail exponent of the children counts, beside popularity alone",
        (q("alpha", "alpha_diag.csv", {**_ALPHA, "source": "real"}, "alpha", group="real"),
         q("alpha", "alpha_diag.csv", {**_ALPHA, "source": "M1, measured a"}, "alpha", lo="lo", hi="hi", group="M1"),
         q("fit_label", "prior_work.csv", {"quantity": "alpha", "source": "this study", "version": "{v}",
                                           "population": "whole network", "x_min": "5"}, "note", "text")),
        lambda e: f"{e['alpha:real'].text}, {place(e)} {e['alpha:M1'].lo_text} to {e['alpha:M1'].hi_text}",
        place, "Is the real value below, inside or above the band?", "alpha_diag.md"),
)


# ---------------------------------------------------------------- reading the cells
def _fill(value, version):
    return value.replace("{v}", version)


def read(book, take, version):
    """The Got of one value of one version and the ledger entry of the value itself."""
    file = _fill(take.file, version)
    where = {name: _fill(text, version) for name, text in take.where.items()}
    entry = book.take(file, where, take.column, take.fmt, take.op)
    limits = []
    for limit in (take.lo, take.hi):
        if limit is None:
            limits.append(("", ""))
            continue
        other = ({**where, **limit}, take.column) if isinstance(limit, dict) else (where, limit)
        found = book.take(file, *other, take.fmt, take.op)
        limits.append((found.raw, found.text))
    (lo, lo_text), (hi, hi_text) = limits
    return Got(entry.raw, entry.text, lo, hi, lo_text, hi_text), entry


def empty(book, take, version):
    """True when the cell of a take has nothing in it on a version."""
    where = {name: _fill(text, version) for name, text in take.where.items()}
    return book.is_empty(_fill(take.file, version), where, take.column)


def record(table, row, result, version, group, entry, got=None, reason="", rule=""):
    """One line of robustness.csv: a computed value with its source, or what was not computed with the reason."""
    computed = got is not None
    return {"table": table, "id": row, "result": result, "version": version, "group": group,
            "value": got.raw if computed else "", "lo": got.lo if computed else "", "hi": got.hi if computed else "",
            "status": "computed" if computed else "not computed", "reason": reason, "rule": rule, "same_reading": "",
            "file": entry.file if entry else "", "key": entry.key if entry else "",
            "column": entry.column if entry else "", "format": entry.format if entry else ""}


def reason_of(text):
    """The reason inside a stage's note cell, without the list of the single attempts."""
    return text.removeprefix("no estimate: ").split(" (attempt")[0]


def key_of(take):
    return take.result if take.group == "pooled" else f"{take.result}:{take.group}"


def first_table(book, records):
    """{row id: (row, values per version, texts per version, same reading)}; the values go into records."""
    out = {}
    for row in RESULTS:
        values, texts, readings, lines = {}, [], [], []
        for version in VERSIONS:
            found = values[version] = {}
            for take in row.takes:
                got, entry = read(book, take, version)
                found[key_of(take)] = got
                lines.append(record("1", row.id, take.result, version, take.group, entry, got, rule=row.compared))
            for take in row.absent:
                got, entry = read(book, take, version)
                found[key_of(take)] = got
                lines.append(record("1", row.id, take.result, version, take.group, entry, reason=reason_of(got.raw),
                                    rule=row.compared))
            texts.append(row.cell(found))
            readings.append(row.reading(found))
        same = same_reading(readings)
        records += [{**line, "same_reading": same} for line in lines]
        out[row.id] = (row, values, texts, same)
    return out


def own_forecast(book, records, same):
    """How often networks grown by the joint fit miss their own forecast (checked on no_swarm only)."""
    found = {}
    for name in ("fails", "trials"):
        take = _scalar(f"own_forecast_{name}", "numbers_forecast_check.csv", ("no_swarm", "attempt 1", "joint", name),
                       fmt="count", group="joint")
        got, entry = read(book, take, "no_swarm")
        found[name] = got.text
        records.append({**record("1", "R14", take.result, "no_swarm", "joint", entry, got), "same_reading": same,
                        "rule": "Why the forecast cannot support the joint fit"})
    return found


def numbers_of(records):
    """The computed values of the records, once each, in the six columns of a numbers file."""
    rows = []
    for line in records:
        if line["status"] != "computed":
            continue
        for suffix, column in (("", "value"), ("_lo", "lo"), ("_hi", "hi")):
            if line[column] != "":
                rows.append((STAGE, line["version"], line["group"], line["id"], line["result"] + suffix, line[column]))
    return numbers.numbers_frame(rows)


# ---------------------------------------------------------------- the second table: families and matched base models
GROUPS = (*params.FAMILIES, *params.BASE_LABELS)   # families first
GROUP_HEADER = ("Group", "Kernel beta", "Beta at a fixed age", "Fitness spread phi", "Held-out gain", "Beta, joint fit with age",
                "Hubs", "Fails of 5, family left out", "Tail exponent")
NO_AGE_KERNEL = "the kernel by age was run for the pooled network and the four base models only"
SIGNIFICANCE = 0.05

# One cell: the takes and how their values read. A cell without a value has instead the cell that holds the reason (absent) or the
# reason itself. if_empty is the reason cell of a value that a stage may leave empty; any other empty cell stops the script.
Cell = namedtuple("Cell", "id takes text absent reason if_empty", defaults=((), None, None, "", None))


def _one(cell, take):
    """A cell of one value with its limits."""
    return Cell(cell, (take,), lambda e: with_limits(e[take.result]) if take.lo else e[take.result].text)


def group_cells(name):
    """The eight cells of a family or a base model; {v} in a file or a key stands for the version."""
    base = name in params.BASE_LABELS
    group = f"base:{name}" if base else name
    reading = {"version": "{v}", "run": "primary", "reading": group}
    kernel_row = {"group": group, "series": "all", "fit": "headline", "window": "base_25m" if base else "family"}
    beta = q("beta", "params_{v}.csv", kernel_row, "beta", lo="beta_lo", hi="beta_hi", group=name)
    out = [Cell("C1", (beta, q("p_adj", "params_{v}.csv", kernel_row, "p_adj", group=name)), lambda e: with_limits(e["beta"]))]
    if base:
        out.append(_one("C2", _scalar("beta_fixed_age", "numbers_kernel_age.csv", ("{v}", group, "all", "conditioned_beta"),
                                      group=name, **_limits("conditioned_beta"))))
    else:
        out.append(Cell("C2", reason=NO_AGE_KERNEL))
    out.append(_one("C3", q("phi", "fitness_sensitivity.csv", reading, "phi", group=name)))
    # the families' held-out gain stands in the fitness table of the version, the base models' in the sensitivity table
    file, where = ("fitness_sensitivity.csv", reading) if base else ("fitness_{v}.csv", {"reading": group})
    out.append(_one("C4", q("gain", file, where, "gain", lo="gain_lo", hi="gain_hi", group=name)))
    joint = {"version": "{v}", "group": group, "fit": "joint", "bin": "0"}   # every age bin of a group repeats its beta
    out.append(Cell("C5", (q("beta", "aging_groups.csv", joint, "beta", lo="beta_lo", hi="beta_hi", group=name),
                           q("wide_age_bins", "aging_groups.csv", joint, "wide", "text", group=name)),
                    lambda e: with_limits(e["beta"]),
                    if_empty=q("beta", "aging_groups.csv", joint, "fit_note", "text", group=name)))
    if base:
        months = q("months_in_top20", "hub_bases.csv", {"version": "{v}", "base": name}, "months_in_top_new", "count", group=name)
        out.append(Cell("C6", (months,), lambda e: f"{e['months_in_top20'].text} months"))
        out.append(Cell("C7", absent=q("fails", "family_holdout.csv", {"version": "{v}", "group": group, "statistic": "models"},
                                       "note", "text", group=name)))
    else:
        out.append(_one("C6", q("median_overlap", "hub_families.csv",
                                {"version": "{v}", "family": name, "block": "turnover", "measure": "median_overlap_new"}, group=name)))
        takes = []
        for model in TRANSFER_MODELS:
            fails, compared = _fails("family_holdout.csv", model, group=group)
            takes += [fails._replace(result=f"fails_{model}", group=name), compared._replace(result=f"comparisons_{model}", group=name)]
        out.append(Cell("C7", tuple(takes), lambda e: ", ".join(e[f"fails_{model}"].text for model in TRANSFER_MODELS)))
    out.append(_one("C8", q("alpha", "alpha_diag.csv", {"version": "{v}", "population": group, "source": "real", "x_min": "5"},
                            "alpha", group=name)))
    return out


def second_table(book, records):
    """({version: [the nine cells of each group]}, {reason: mark}, {(version, group): values}); the values go into records."""
    cells = {name: group_cells(name) for name in GROUPS}
    tables, marks, values = {}, {}, {}
    for version in VERSIONS:
        tables[version] = []
        for name in GROUPS:
            found = values[version, name] = {}
            row = [name]
            for cell in cells[name]:
                if cell.if_empty and empty(book, cell.takes[0], version):
                    cell = Cell(cell.id, absent=cell.if_empty)
                if cell.takes:
                    for take in cell.takes:
                        got, entry = read(book, take, version)
                        found[cell.id, take.result] = got
                        records.append(record("2", cell.id, take.result, version, name, entry, got))
                    row.append(cell.text({result: got for (cell_id, result), got in found.items() if cell_id == cell.id}))
                    continue
                entry, reason = None, cell.reason
                if cell.absent:
                    got, entry = read(book, cell.absent, version)
                    reason = got.raw
                records.append(record("2", cell.id, cell.absent.result if cell.absent else "value", version, name, entry,
                                      reason=reason))
                mark = marks.setdefault(reason, f"({'abcdefgh'[len(marks)]})")
                row.append(f"not computed {mark}")
            tables[version].append(row)
    return tables, marks, values


def official_base_kernel(book, records):
    """Why no base model has a kernel of official parents: the note of the fit, per version and base."""
    reasons = {}
    for version in VERSIONS:
        for name in params.BASE_LABELS:
            take = q("beta_official", "kernel_official_{v}.csv", {"group": f"base:{name}", "series": "official", "run": "main"},
                     "fit_note", "text", group=name)
            got, entry = read(book, take, version)
            records.append(record("2", "official_kernel", take.result, version, name, entry, reason=got.raw))
            reasons[got.raw] = None
    return list(reasons)


def listed(items):
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def under_groups(values, marks, official_reasons):
    """The text under the second table."""
    out = ["\n".join(f"- {mark} {reason}" for reason, mark in marks.items())]
    differs = {}
    for names in (params.FAMILIES, params.BASE_LABELS):
        differs[names] = [f"{name} on {version} (p {e['C1', 'p_adj'].text})" for (version, name), e in values.items()
                          if name in names and float(e["C1", "p_adj"].raw) < SIGNIFICANCE]
    families, bases = differs[params.FAMILIES], differs[params.BASE_LABELS]
    out.append(f"**Where beta differs from 1** (p below {SIGNIFICANCE}). Among the four families, it differs "
               + (f"only for {families[0]}." if len(families) == 1 else f"for {listed(families)}." if families else "for none.")
               + " Among the base models, it differs " + (f"for {listed(bases)}." if bases else "for none."))
    at_bound = []
    for (version, name), e in values.items():
        parts = [label for cell, result, label in (("C1", "beta", "kernel beta"), ("C2", "beta_fixed_age", "beta at a fixed age"),
                                                   ("C5", "beta", "joint fit"))
                 if (cell, result) in e and "4" in (e[cell, result].raw, e[cell, result].hi)]
        if parts:
            at_bound.append(f"{name} on {version} ({listed(parts)})")
    no_joint = [f"{name} on {version}" for (version, name), e in values.items() if ("C5", "beta") not in e]
    out.append("**The intervals of the base models are wide**, so one base value says little on its own."
               + (f" The fit does not allow a beta above 4. A value or an interval ends at this upper bound for {listed(at_bound)}."
                  if at_bound else "")
               + (f" The joint fit of {listed(no_joint)} has no value because its beta lies on a bound of the fit."
                  if no_joint else ""))
    official = "; ".join(f'"{reason}"' for reason in official_reasons)
    out.append("**Not computed for any row of these tables:** the label of the fitness rule (its limits are set for the pooled "
               "network), a forecast for the two growth models with fitness, simulated networks for the base models, and the kernel "
               f"of official parents for a base model. The reason for the last one is that there are too few official models: {official}.")
    return out


def render_groups(tables, marks, values, official_reasons, fit_label):
    lines = ["## Families and matched base models", "",
             "The first four rows are model families. The last four are the matched base models: each base model, its instruct "
             "version and everything built below them.", "",
             "- **Beta at a fixed age**: the kernel beta with the age of the parent held fixed. **Held-out gain**: how much better "
             "later children are predicted when the earlier fitness of each model is known.",
             "- **Hubs**: for a family, the share of its own monthly top 20 that was in the top 20 the month before (median). For a "
             "base model row, the number of months in which the base model itself, without its instruct version, was in the "
             "monthly top 20 of the four families together. The top 20 counts new children.",
             "- **Fails of 5, family left out**: one number per growth model, in the order M0, M1, M2, M3, joint.",
             "- **Tail exponent**: how fast the number of models falls as the number of children grows. The way of fitting it "
             f"carries the label \"{fit_label}\"."]
    for version, rows in tables.items():
        lines += ["", f"### {version}", "", *markdown(GROUP_HEADER, rows)]
    for paragraph in under_groups(values, marks, official_reasons):
        lines += ["", paragraph]
    return lines


# ---------------------------------------------------------------- the note
def markdown(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(cells) + " |" for cells in rows)]


def per_version(texts):
    """'A on full, B on no_swarm and C on quant_collapsed'."""
    parts = [f"{text} on {version}" for text, version in zip(texts, VERSIONS)]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def no_paragraph(row, values, texts, first):
    """What differs in a row with 'no', and what that means."""
    if row.id == "R09":
        free = {span(e) for e in first["R08"][1].values()}
        free_text = (f'"{next(iter(free))}" on all three versions' if len(free) == 1
                     else per_version([f'"{span(e)}"' for e in first["R08"][1].values()]))
        fixed = per_version([f'"{span(e)}"' for e in values.values()])
        lines = [f"**No: aging with beta fixed at 1.** What differs: the ages at which the claim holds are {fixed}. With beta free "
                 f"they are {free_text}.",
                 "What it means: with beta held at 1 the claim is smaller and not the same everywhere. The claim that older models "
                 "gain children more slowly needs beta to be free. Quote it only with this condition."]
        if any(span(e) == "in no age bin" for e in values.values()):
            lines.append("With beta fixed at 1 there is no age at which it holds on all three versions.")
        return " ".join(lines)
    if row.id == "R17":
        reals = [e["alpha:real"].text for e in values.values()]
        places = [f"{place(e)} it" for e in values.values()]
        labels = sorted({e["fit_label"].text for e in values.values()})
        return (f"**No: tail exponent.** The tail exponent says how fast the number of models falls as the number of children "
                f"grows. What differs: compared with the band of popularity alone, the real value is {per_version(places)}. The real "
                f"values are {per_version(reals)}. What it means: we cannot say for all three versions that popularity alone gives "
                f"this exponent, and we cannot say that it does not. The exponent is a diagnostic: a value inside the band is no "
                f"support for a model, and a value outside it is no case against one. The fit of the exponent carries the label "
                f"\"{'; '.join(labels)}\".")
    return (f"**No: {row.name}.** What differs: {per_version(texts)}. What it means: this result must not be quoted for all three "
            f"versions.")


def under_table(first, forecast_check):
    """The paragraphs under the first table."""
    out = ["\"Same reading\" is not the same number: a \"yes\" says only that the question in \"How it was compared\" has the same "
           "answer on all three versions. The results say what the data are consistent with, not why models gain children."]
    out += [no_paragraph(row, values, texts, first) for row, values, texts, same in first.values() if same == "no"]
    _, label_values, _, _ = first["R10"]
    if any(e["rule_fooled"].raw == "1" for e in label_values.values()):
        out.append("**The label of the fitness rule.** The fitness rule also reads fitness in simulated networks that only age and "
                   "have no fitness. So the label does not show that fitness is there: we cannot separate fitness from aging.")
    _, young, _, _ = first["R12"]
    changes = [f"from {e['young_share_first_months:real'].text} to {e['young_share:real'].text}" for e in young.values()]
    out.append(f"**Young models.** The answer in the table is the same on all three versions, but the change over time is not. From "
               f"2024 to the last 12 months of the data, the share of new links to models younger than 90 days went "
               f"{per_version(changes)}.")
    _, joint, _, _ = first["R14"]
    for version, e in joint.items():
        if weak(e):
            out.append(f"**On {version}, the result that the joint fit is closer than M3 is weak.** One vote decides it: the joint fit is closer on "
                       f"{e['wins_joint'].text} of the five statistics and needs {WINS_NEEDED}. When the simulated networks are drawn "
                       f"again at random, it keeps enough wins in {e['redraws_kept'].text} of the redraws. The forecast cannot support "
                       f"it: in a test on simulated networks, networks grown by the joint fit miss their own forecast in "
                       f"{forecast_check['fails']} of {forecast_check['trials']} comparisons.")
    _, forecast, _, _ = first["R16"]
    reasons = dict.fromkeys(reason_of(e[f"fails:{model}"].raw) for e in forecast.values() for model in NO_FORECAST)
    out.append(f"**No forecast for {' and '.join(NO_FORECAST)}, the two growth models with fitness.** The reason: {'; '.join(reasons)}. "
               f"The cutoff is the date where the forecast starts. A planted network is a simulated network whose values we know.")
    return out


def render_note(first, forecast_check, groups):
    lines = ["# Do the main results hold on all three versions of the network?", "",
             "The network is studied in three versions: all models (full), without the automated adapter uploads (no_swarm), and with "
             "quantised copies merged into the model they copy (quant_collapsed). The first table has one row per result, with its "
             "value on each version. This note computes no new estimate: every value is read from a result file that another script "
             "wrote.", "",
             "\"Same reading?\" asks whether the question in \"How it was compared\" gets the same answer on all three versions.", "",
             "## Words used in the tables", "",
             "- **Beta**: how strongly the chance of a new child grows with the children a model already has (1 = in proportion).",
             "- **Fitness**: something about a model itself that goes with more children than its popularity explains. "
             "**Aging**: older models gain children more "
             "slowly.",
             "- The **limit** of phi comes from simulated networks: above it, the rule reads fitness.",
             "- **Intervals** in square brackets are 95% intervals. **p** is a p-value.",
             "- A **band** is the range that 95% of the simulated networks of one growth model give.",
             "- **Growth models** are rules to grow a simulated network: M0 = random choice, M1 = popularity alone, M1' = popularity "
             "with its measured exponent, M2 = popularity and fitness, M3 = popularity, fitness and aging, joint = popularity and "
             "aging (the joint fit), gamma = fitness alone, without popularity.",
             "- A growth model **fails** a statistic when the real network lies outside what its simulated networks give. The five "
             "statistics are the shape of the children counts, the share of models without children, the share of links to the top "
             "10 models, the month-to-month overlap of the top 20, and the depth of the trees.",
             "- **One family left out**: a growth model gets its values from the other families and is then compared with the family "
             "that was left out. **Forecast**: the values come from the data before a cutoff date, and the model is compared with the "
             "twelve months after it.",
             "- A **redraw** takes the simulated networks again at random, to see whether a result stays.", "",
             "## The main results", ""]
    lines += markdown(("Result", *VERSIONS, "Same reading?", "How it was compared", "Where"),
                      [(row.name, *texts, same, row.compared, f"[{row.where}]({row.where})") for row, _, texts, same in first.values()])
    for paragraph in under_table(first, forecast_check):
        lines += ["", paragraph]
    labels = sorted({values["fit_label"].text for values in first["R17"][1].values()})
    lines += ["", *render_groups(*groups, "; ".join(labels))]
    lines += ["", "## Files and run", "",
              "[robustness.csv](robustness.csv) holds every value of this note, with the file, the key and the column it is read from, "
              "and the values that the note leaves out.", "", "`python rq2_growth/robustness.py`", ""]
    return "\n".join(lines)


def build(results):
    """(table, numbers, note text, ledger) from the committed tables of one results folder."""
    book = ledger.Ledger(results)
    records = []
    first = first_table(book, records)
    forecast_check = own_forecast(book, records, first["R14"][3])
    groups = (*second_table(book, records), official_base_kernel(book, records))
    table = pd.DataFrame(records, columns=list(COLUMNS))
    return table, numbers_of(records), render_note(first, forecast_check, groups), book


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    try:
        table, values, text, _ = build(load.results_dir(RQ))
    except ledger.LedgerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(table, STAGE, RQ)}")
    print(f"wrote {load.save_table(values, f'numbers_{STAGE}', RQ)}")
    print(f"wrote {note.write_note(text, load.results_dir(RQ) / f'{STAGE}.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
