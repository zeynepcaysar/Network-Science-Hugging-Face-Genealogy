"""RQ2 growth-model ladder, hold-out 1: grow each family from the rules of the other three and score it against its own network (MODEL-04; D-13).

Run:   python rq2_growth/family_holdout.py [--versions no_swarm full quant_collapsed] [--seeds 100] [--max-workers 20] [--pilot | --status] [--provisional]
       The default is --versions no_swarm. A run is complete for a version with four families x five rungs x 100 networks, so a run of one version is not
       provisional; the rows of the versions already in the committed networks table are kept when another version is run, byte for byte, and the run stops (exit 1) when
       their step, statistics code, rule or parameters are not the present ones. There is no
       argument that sets a parameter, a step, a seed range or a rule: a rung that fails is a result (D-07).
Input: the frozen network through load.py (HFG_DATA replaces data/), in the window and with the date supplement of the fitness stages; the committed
       parameter files of rq2lib.ladder.settings for the left-out family's own measured values, shown beside the refits and never grown from here;
       results/rq2/numbers_ladder_step.csv for the step of each class of rungs. HFG_RESULTS replaces results/.
Steps: per version and family, every refit is made on the training network of the left-out family (rq2lib.refit.leave_out: the models that do not belong
       to it and the links between them; a model of two training families is in no parent pool). For M0, M1, M2, M3 and the joint fit the family is then
       grown 100 times (seeds 1301 to 1400) on its own real roots and arrivals (ladder.schedule_of), at the committed step of the rung, one replicate file
       per network (data/.cache/ladder, block "family_holdout"), fitness drawn from the refitted spread and never reused from a model. A rung whose refit is
       not usable (rq2lib.refit.usable) has no network and reads "no estimate" with its reason; no other refit takes its place. The statistics of the
       family's own network and of its grown networks are read by rq2lib.ladder_runs.measure and scored by rq2lib.score_table.group_rows through
       rq2lib.validation_rule (D-06, D-08, D-09): degree shape, leaf share, top-10 edge share, top-20 overlap and the family's own depth are counted, the
       young share is shown and the tail slope is a diagnostic. The four matched base models have real rows only.
Output: results/rq2/family_holdout_params.csv (version, left_out, rung, a, beta, sigma, curve_id, n_hits, status, reason, the free beta of the kernel for
       M1 and M2, and the left-out family's own values beside them), family_holdout_networks.csv (the columns of ladder_networks.csv, group = the left-out
       family), family_holdout.csv (score_table.SCORE_COLUMNS, group = the left-out family, and the base rows), numbers_family_holdout.csv,
       family_holdout.md and family_holdout.png. 8 significant digits, no date or time of the run, replicates read by key in seed order, so the bytes do not
       depend on --max-workers. --status prints the complete and missing networks and grows nothing (exit 0 or 3); --pilot times one network per cell,
       prints the projected hours and grows and writes nothing else.
Exit codes: 0 done (a rung that fails exits 0; fewer than 100 seeds without --provisional grows them and writes no table); 1 an input or a gate is missing,
       a task failed (finished files stay) or a network of a usable cell is missing; 2 a bad argument; 3 --status found networks missing.
"""
import argparse
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ladder_run  # noqa: E402
import ladder_table  # noqa: E402
import load  # noqa: E402
from rq2lib import aging_params, correction, ladder, ladder_runs, note, params, refit, score_table, validation, validation_rule  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "family_holdout"
RQ = "rq2"
FAMILIES = params.FAMILIES
RUNGS_HERE = refit.RUNGS  # M0, M1, M2, M3 and the joint fit
MAX_WORKERS = ladder_run.MAX_WORKERS
TABLES = ("family_holdout_params", "family_holdout_networks", "family_holdout", "numbers_family_holdout")
FITTED = ("a", "beta", "sigma", "curve_id", "n_hits")
PARAM_COLUMNS = ("version", "left_out", "rung") + FITTED + ("status", "reason", "kernel_beta", "own_a", "own_beta", "own_sigma", "own_curve_id",
                                                           "own_kernel_beta", "own_reason")
PARAM_TEXT = ("version", "left_out", "rung", "curve_id", "status", "reason", "own_curve_id", "own_reason")
HIT_PART = {"M1": "kernel", "M2": "kernel", "M3": "beta1", "joint": "joint"}  # the refit whose hits a rung's row counts
PARAM_CELLS = (("M1 and M2 a", "M1", "a"), ("free beta of the kernel", "M1", "kernel_beta"), ("M2 sigma", "M2", "sigma"), ("M3 a", "M3", "a"),
               ("M3 sigma", "M3", "sigma"), ("joint a", "joint", "a"), ("joint beta", "joint", "beta"))  # the columns of the note's parameter table
SCORE_NUMBERS = (("real", "real"), ("sim_median", "median"), ("sim_lo", "lo"), ("sim_hi", "hi"), ("miss", "miss"), ("miss_rel", "miss_rel"),
                 ("closeness", "closeness"), ("step", "step"))
COUNTER_NAMES = ("networks", "with_fallback", "fallback_slots", "capped", "short", "no_tail_slope")  # ladder_table.counters_of
HEADLINE = "no_swarm"  # D-02: this version stays; the two others are robustness
MARKERS = {"no_swarm": "o", "full": "s", "quant_collapsed": "^"}
TIES_TEXT = ("**The order of ties.** Two models with the same number of new children can share the last place of a monthly top-20 list. In a grown network the older one is taken; in the real network "
             "it was the first one by name. The real side now follows the grown side, which moves the real overlap of some families and of nothing else.")
NO_ESTIMATE = "no estimate: "  # the prefix of the reasons of refit.usable


# ---------------------------------------------------------------- the refits and the tasks
def plan_of(version, seeds, steps):
    """Everything of one version that is known before a network is grown: inputs, refits, counts of what was cut, tasks and the cells without one."""
    inp = refit.inputs(version)
    got = {family: refit.leave_out(inp, family) for family in FAMILIES}
    cut = {family: refit.training_inputs(inp, family)["cut"] for family in FAMILIES}
    tasks, absent = [], {}
    for family in FAMILIES:
        for rung in RUNGS_HERE:
            ok, reason = refit.usable(got[family], rung)
            if not ok:
                absent[(version, family, rung)] = reason
                continue
            spec = refit.settings_from(got[family], rung, f"{version} training network without {family}")
            tasks.append(ladder_runs.make_task(STAGE, version, family, rung, seeds, spec=spec, step=steps[rung]))
    return {"inp": inp, "got": got, "cut": cut, "tasks": tasks, "absent": absent}


def collect(tasks):
    """(rows of the networks table, {(version, family, rung): [arrays in seed order]}); ladder_run.Missing when a network of a task is not there."""
    rows, cells, lost = [], {}, []
    rule = validation_rule.rule_stamp()
    for task in tasks:
        for seed in task["seeds"]:
            got = ladder_runs.read_of(task, seed)
            if got is None or (task["spec"]["aging"] is not None and str(got.get("rule_stamp")) != rule):
                lost.append((task, seed))
                continue
            rows.append(ladder_run.row_of(task, seed, got))
            cells.setdefault((task["version"], task["group"], task["rung"]), []).append(got)
    if lost:
        task, seed = lost[0]
        raise ladder_run.Missing(f"{len(lost)} replicate files are missing, stale or written under another rule (for example "
                                 f"{ladder_runs.key_text(task, [seed])}): run rq2_growth/family_holdout.py again")
    return rows, cells


# ---------------------------------------------------------------- the real side
def real_side(inp):
    """({family: the statistics of its own network}, the rows of the matched base models, {family: (models, links)})."""
    version, window = inp["version"], (inp["start"], inp["end"])
    real, sizes = {}, {}
    for family in FAMILIES:
        net = load.load_net(version, families=(family,))
        ordered, sec = ladder_runs.in_arrival_order(net, load.supplement_sec(net))   # ties of the monthly lists as in a grown network (WR-03)
        got = ladder_runs.measure(ordered, window, sec)
        real[family] = {"hist": (got["hist_k"], got["hist_n"]), "leaf_share": float(got["leaf_share"]), "top10_share": float(got["top10_share"]),
                        "top20_overlap": score_table.value_of(got, "top20_overlap"), "young_share": score_table.value_of(got, "young_share"),
                        "tail_slope": float(got["alpha5"]), "depth": validation.mean_depth(net)}
        sizes[family] = (net.n_nodes, net.n_edges)
    return real, score_table.base_rows(inp["net"], window, inp["created_sec"], version=version), sizes


# ---------------------------------------------------------------- the parameters
def curve_id(a, beta, aging):
    """aging_params.point_id of the age curve that a spec grows, "" for a spec without one."""
    if aging is None:
        return ""
    values = aging[2]
    return aging_params.point_id(pd.DataFrame({"group": "", "fit": "", "bin": np.arange(len(values)), "a": a, "beta": beta, "value": values}))


def own_settings(version, family, rung):
    """(ladder.settings of the left-out family's own measured values, "") or (None, why it has none)."""
    try:
        return ladder.settings(version, family, rung), ""
    except ValueError as e:
        return None, str(e)


def param_rows(version, got):
    """One row per left-out family and rung: what is grown, from the refit of the other three, and beside it the family's own measured values."""
    out = []
    for family in FAMILIES:
        for rung in RUNGS_HERE:
            row = {name: None for name in PARAM_COLUMNS}
            row.update(version=version, left_out=family, rung=rung, curve_id="", reason="", own_curve_id="", own_reason="")
            ok, reason = refit.usable(got[family], rung)
            row["status"] = "estimate" if ok else "no estimate"
            if ok:
                spec = refit.settings_from(got[family], rung, f"{version} training network without {family}")
                row.update(a=spec["a"], beta=spec["beta"], sigma=spec["sigma"], curve_id=curve_id(spec["a"], spec["beta"], spec["aging"]),
                           n_hits=got[family][HIT_PART[rung]]["n_hits"] if rung in HIT_PART else None)
            else:
                row["reason"] = reason
            own, why = own_settings(version, family, rung)
            if own is None:
                row["own_reason"] = why
            else:
                row.update(own_a=own["a"], own_beta=own["beta"], own_sigma=own["sigma"], own_curve_id=curve_id(own["a"], own["beta"], own["aging"]))
            if rung in ("M1", "M2"):  # M1 and M2 grow with beta 1; the free beta of the kernel is what the two readings differ in
                row["kernel_beta"] = got[family]["kernel"]["beta"] if ok else None
                measured, _ = own_settings(version, family, "M1p")
                row["own_kernel_beta"] = None if measured is None else measured["beta"]
            out.append(row)
    return out


def param_frame(rows):
    frame = pd.DataFrame(rows, columns=list(PARAM_COLUMNS))
    for column in PARAM_COLUMNS:
        if column in PARAM_TEXT:
            frame[column] = frame[column].fillna("").astype(str)
        elif column == "n_hits":
            frame[column] = pd.to_numeric(frame[column]).astype("Int64")
        else:
            frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


# ---------------------------------------------------------------- the numbers
def own_grid(version, family):
    """The age grid that the family's own curve was measured on (aging_groups.csv), "n/a" when there is none."""
    try:
        return refit.grid_of(version, family)
    except ValueError:
        return "n/a"


def number_rows(versions, planned, sizes, frame, cells, provisional, n_seeds):
    """(version, family, series = rung, name, value): the seeds and the rule, what was cut from training, every score cell and the counters."""
    out = [("", "", "", "seed_first", ladder.HOLDOUT_SEEDS[0]), ("", "", "", "seed_last", ladder.HOLDOUT_SEEDS[-1]),
           ("", "", "", "rule_stamp", validation_rule.rule_stamp()), ("", "", "", "band_low", validation_rule.BAND[0]),
           ("", "", "", "band_high", validation_rule.BAND[1])]
    for version in versions:
        net = planned[version]["inp"]["net"]
        out += [(version, "", "", "n_seeds", n_seeds), (version, "", "", "provisional", bool(provisional)),
                (version, "pooled", "", "n_nodes", net.n_nodes), (version, "pooled", "", "n_links", net.n_edges)]
        for family in FAMILIES:
            nodes, links = sizes[version][family]
            values = [("n_nodes", nodes), ("n_links", links), ("link_share", links / net.n_edges), ("own_age_grid", own_grid(version, family))]
            values += [(f"cut_{name}", value) for name, value in planned[version]["cut"][family].items()]
            out += [(version, family, "", name, value) for name, value in values]
    for r in frame[frame["group"].isin(FAMILIES)].to_dict("records"):
        cell = (r["version"], r["group"], r["rung"])
        name = r["statistic"]
        out += [(*cell, f"{name}_{field}", r[column]) for field, column in SCORE_NUMBERS]
        fails = float("nan") if r["fails"] is None or pd.isna(r["fails"]) else int(r["fails"])
        out += [(*cell, f"{name}_n_networks", int(r["n_networks"])), (*cell, f"{name}_fails", fails),
                (*cell, f"{name}_outcome", ladder_table.OUTCOME_CODES[r["direction"]])]
    for cell, counted in ladder_table.counters_of(cells).items():
        out += [(*cell, f"count_{name}", value) for name, value in counted.items()]
    return out


def number(numbers, version, family, name, series=""):
    """One value of the numbers table as its text."""
    found = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["series"] == series) & (numbers["name"] == name)]["value"]
    if len(found) != 1:
        raise ValueError(f"the numbers table has {len(found)} rows for {version} {family} {series} {name}, expected 1")
    return found.iloc[0]


def counters_from(numbers):
    """The counters of the findings section, read back from the numbers table of every version in it."""
    out = {}
    for name in COUNTER_NAMES:
        for r in numbers[numbers["name"] == f"count_{name}"].to_dict("records"):
            out.setdefault((r["version"], r["family"], r["series"]), {})[name] = int(float(r["value"]))
    return out


# ---------------------------------------------------------------- the committed tables of other versions
def as_text(frame):
    """A frame as the text of its csv file, cell by cell."""
    text = frame.to_csv(index=False, lineterminator="\n", float_format=params.FLOAT_FORMAT, na_rep="")
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def committed(name):
    """A table of this stage in the results folder as text, None when it is not there."""
    path = load.results_dir(RQ) / f"{name}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.is_file() else None


def kept_versions(versions):
    """The versions of the committed networks table that this run does not grow."""
    old = committed("family_holdout_networks")
    return [] if old is None else [v for v in load.VERSIONS if v not in versions and (old["version"] == v).any()]


def stale_reasons(kept):
    """Why the committed rows of the kept versions are not those of the present code and parameters, one clause each; [] when they are (WR-04 of the Phase 8 review).

    Compared are the simulator step of every rung, the rule of D-07, the family's own measured parameters, and the stamps of the M0 networks: M0 has no parameter, so its
    stamp needs no refit and covers the statistics code, the labels, the step and the numpy version, which all rungs share.
    """
    networks, numbers, params_ = (committed(name) for name in ("family_holdout_networks", "numbers_family_holdout", "family_holdout_params"))
    if numbers is None or params_ is None:
        return ["a table of the kept versions is missing"]
    out = []
    rule = set(numbers.loc[(numbers["version"] == "") & (numbers["name"] == "rule_stamp"), "value"])
    if rule != {validation_rule.rule_stamp()}:
        out.append("the rule of D-07 is another one than that of the table")
    text = lambda value: "" if value is None else format(float(value), ".8g")  # noqa: E731
    for version in kept:
        mine = networks[networks["version"] == version]
        for rung in RUNGS_HERE:
            steps = {format(float(s), ".8g") for s in mine.loc[mine["rung"] == rung, "step"]}
            if steps - {text(ladder_runs.chosen_step(rung))}:
                out.append(f"{version} {rung}: the simulator step was {', '.join(sorted(steps))} and is {text(ladder_runs.chosen_step(rung))}")
        for family in FAMILIES:
            rows = mine[(mine["group"] == family) & (mine["rung"] == "M0")]
            spec = {"rung": "M0", "rule": ladder.RUNG_ROWS["M0"]["rule"], "a": None, "beta": ladder.RUNG_ROWS["M0"]["beta"], "eta": None, "aging": None, "sigma": None, "source": {}}
            task = ladder_runs.make_task(STAGE, version, family, "M0", tuple(rows["seed"].astype(int)), spec=spec, step=ladder_runs.chosen_step("M0"))
            if list(rows["stamp"]) != [ladder_runs.stamp_for(task, seed) for seed in task["seeds"]]:
                out.append(f"{version} {family}: the stamp of the networks is not the present one (the statistics code, the step or numpy changed)")
            for rung in RUNGS_HERE:
                row = params_[(params_["version"] == version) & (params_["left_out"] == family) & (params_["rung"] == rung)]
                own, _ = own_settings(version, family, rung)
                want = ["", "", ""] if own is None else [text(own[name]) for name in ("a", "beta", "sigma")]
                if len(row) != 1 or [text(v) if v else "" for v in row.iloc[0][["own_a", "own_beta", "own_sigma"]]] != want:
                    out.append(f"{version} {family} {rung}: the family's own measured parameters are not those of the table")
    return out


def merged(name, frame, kept):
    """The text table to write: the new rows and the committed rows of the kept versions, as they stand, in load.VERSIONS order."""
    new = as_text(frame)
    if kept:
        old = committed(name)
        if old is None or list(old.columns) != list(new.columns):
            raise ValueError(f"{name}.csv is missing or has other columns, so the rows of {', '.join(kept)} cannot be kept: run these versions again")
        new = pd.concat([old[old["version"].isin(kept)], new], ignore_index=True)
    order = new["version"].map(lambda v: load.VERSIONS.index(v) if v in load.VERSIONS else -1)
    return new.iloc[np.argsort(order.to_numpy(), kind="stable")].reset_index(drop=True)


def typed(text, numeric):
    """A copy of a text table with the named columns as floats (empty = NaN)."""
    frame = text.copy()
    for column in numeric:
        frame[column] = frame[column].replace("", np.nan).astype(float)
    return frame


def typed_table(text):
    """family_holdout.csv read back with the types that the note and the figure take."""
    frame = typed(text, ("step", "n_networks", "real", "median", "lo", "hi", "miss", "miss_rel", "closeness"))
    frame["fails"] = pd.Series([{"True": True, "False": False}.get(v) for v in text["fails"]], index=frame.index, dtype=object)
    frame["provisional"] = text["provisional"] == "True"
    return frame


# ---------------------------------------------------------------- the note
LOW_A_HERE = ("The a of M3 here comes from that fit on the three training families and is not corrected. Whether the scores of M3 above are better or worse for it is not known, and neither is the "
              "direction in which it moves the votes between M3 and the joint fit in ladder_table.md.")


def statistic_label(statistic, family):
    """The label of a statistic of one family (depth is the family's own, not the mean over the four)."""
    return ladder_table.LABELS[f"depth:{family}" if statistic == "depth" else statistic]


def finding(frame, versions, provisional):
    """The first paragraph: for every version, left-out family and rung the counted statistics that fail or have no estimate, one sentence per line.
    provisional is the reason why the table is provisional (provisional_reason), empty for a final one."""
    counted = frame[(frame["role"] == "counted") & frame["group"].isin(FAMILIES)]
    lines = []
    if provisional:
        lines.append(f"Provisional run: {provisional}. This is not the committed result.")
    failed = int((counted["fails"] == True).sum())  # noqa: E712
    gaps = int((counted["status"] != "scored").sum())
    lines.append(f"Of {len(counted)} comparisons of a rung with the left-out family's own network on a counted statistic (version, family left out, rung and "
                 f"statistic), {failed} {'fails' if failed == 1 else 'fail'}" + (f" and {gaps} {'has' if gaps == 1 else 'have'} no estimate." if gaps else "."))
    words = ladder_table.NUMBER_WORDS
    for version in versions:
        for family in FAMILIES:
            for rung in RUNGS_HERE:
                part = counted[(counted["version"] == version) & (counted["group"] == family) & (counted["rung"] == rung)]
                if not len(part):
                    continue
                head = f"On {version} with {family} left out, {ladder.RUNG_LABELS[rung]} "
                gap = part[part["status"] != "scored"]
                reasons = set(gap["note"])
                if len(gap) == len(part) and len(reasons) == 1 and next(iter(reasons)).startswith(NO_ESTIMATE):
                    lines.append(f"{head}has no estimate: {next(iter(reasons))[len(NO_ESTIMATE):]}.")
                    continue
                failing = part[part["fails"] == True]  # noqa: E712
                if len(failing):
                    clauses = [ladder_table.fail_clause(dict(r, statistic=f"depth:{family}" if r["statistic"] == "depth" else r["statistic"]))
                               for r in failing.to_dict("records")]
                    many = (f"all {words[len(part)]} counted statistics" if len(failing) == len(part)
                            else f"{words[len(failing)]} of {words[len(part)]} counted statistics")
                    text = f"{head}fails {many}: " + "; ".join(clauses)
                else:
                    text = f"{head}fails no counted statistic"
                if len(gap):
                    text += ("; " if len(failing) else ", but ") + "has no estimate for " + ladder_table.names(statistic_label(s, family) for s in gap["statistic"])
                lines.append(text + ".")
    return "\n".join(lines)


def provisional_reason(numbers, versions):
    """Why the table is provisional, as one clause, from the numbers table: the versions with fewer networks than the full run, or the flag alone; "" for a final table."""
    if not any(number(numbers, v, "", "provisional") == "True" for v in versions):
        return ""
    full = len(ladder.HOLDOUT_SEEDS)
    short = [(v, n) for v, n in ((v, int(float(number(numbers, v, "", "n_seeds")))) for v in versions) if n < full]
    return "; ".join(f"{v} has {n} of {full} networks per rung" for v, n in short) or "nothing is missing, the flag --provisional was given"


def cut_lines(numbers, table, versions):
    """What each left-out family takes out of the training data, the family that takes the most, and the family with the most fails, which need not be the same one."""
    lines = ["| version | family left out | models left out | of them in two or more families | links cut from training | of them onto training parents "
             "| models of its own network | links of its own network | share of the links of the four families |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    worst = []
    for version in versions:
        shares = {}
        for family in FAMILIES:
            cells = [f"{int(float(number(numbers, version, family, name))):,}" for name in
                     ("cut_models", "cut_models_multi", "cut_links", "cut_links_onto_training_parents", "n_nodes", "n_links")]
            shares[family] = float(number(numbers, version, family, "link_share"))
            lines.append(f"| {version} | {family} | " + " | ".join(cells) + f" | {shares[family]:.1%} |")
        top = max(shares, key=shares.get)
        text = (f"Leaving out {top} takes the most data away from the fits on `{version}`: its own network holds {shares[top]:.0%} of the `{version}` links of the four families, "
                "the largest share of the four, so the fits have the fewest links to learn from and are asked to carry over to the most.")
        counted = table[(table["version"] == version) & (table["role"] == "counted") & (table["status"] == "scored")]
        fails = {family: int((counted[counted["group"] == family]["fails"] == True).sum()) for family in FAMILIES}  # noqa: E712
        most = [family for family in FAMILIES if fails[family] == max(fails.values())]
        worst += [text, f"On `{version}` the scores below hold the most fails for {ladder_table.names(most)} (fails among the scored comparisons of a rung on a counted statistic: "
                        + ", ".join(f"{family} {fails[family]} of {int((counted['group'] == family).sum())}" for family in FAMILIES) + ")."]
    lines += ["", "The share is the links of the family's own network over the links of the four-family network; a link between two models that both belong to the "
              "same two families counts for each of them. A model of the left-out family is out of training with all its links, whatever its other families are.", ""]
    return lines + [line for text in worst for line in (text, "")]


def parameter_lines(table, numbers, versions):
    """The refits of the other three families beside the left-out family's own measured values."""
    g4 = lambda v: "n/a" if pd.isna(v) else format(float(v), ".4g")  # noqa: E731
    lines = ["| version | family left out | parameters of | " + " | ".join(name for name, _, _ in PARAM_CELLS) + " |",
             "|---|---|---|" + "---:|" * len(PARAM_CELLS)]
    for version in versions:
        for family in FAMILIES:
            mine = table[(table["version"] == version) & (table["left_out"] == family)].set_index("rung")
            refitted = [g4(mine.loc[rung, column]) if mine.loc[rung, "status"] == "estimate" else "no estimate" for _, rung, column in PARAM_CELLS]
            own = [g4(mine.loc[rung, f"own_{column}"]) for _, rung, column in PARAM_CELLS]
            lines += [f"| {version} | {family} | the other three | " + " | ".join(refitted) + " |",
                      f"| {version} | {family} | {family} itself | " + " | ".join(own) + " |"]
    grids = "; ".join(f"{version}: " + ", ".join(f"{family} {number(numbers, version, family, 'own_age_grid')}" for family in FAMILIES) for version in versions)
    lines += ["", "M1 and M2 grow with beta 1 and the a that is fitted with beta held at 1; the free beta of the kernel is shown and used by neither. M3's a belongs to the age curve with beta fixed at 1. The "
              "age curves are not in this table: family_holdout_params.csv names each by its id. The refits of the age curves are on the 12-bin grid. The family's "
              f"own curves were measured on these grids ({grids}), and a family's own M3 sigma takes its month factors from all four families, so it is not a "
              "reading of that family alone.", ""]
    return lines


def version_lines(versions):
    lines = ["## Versions (D-02)", ""]
    for version in load.VERSIONS:
        if version == HEADLINE and version not in versions:   # never on the cut list
            lines.append(f"- `{version}`: not run. It is the headline version and required, so this result is not complete: run rq2_growth/family_holdout.py --versions {version}.")
            continue
        lines.append(f"- `{version}`: run" if version in versions else
                     f"- `{version}`: not run. It is cut from this result: the family test on `full` and `quant_collapsed` is third on the cut list of D-02 (plan 08-17).")
    return lines + [""]


def render_note(table, param_table, numbers, ctx):
    """The text of family_holdout.md (LF line ends, final newline) from the typed score and parameter tables, the numbers table and ctx: versions,
    provisional, corrected (the lines of correction.section) and steps (the lines of score_table.step_section)."""
    versions, provisional = ctx["versions"], ctx["provisional"]
    n = ladder_table.count_text(float(number(numbers, v, "", "n_seeds")) for v in versions)
    lines = [finding(table, versions, provisional), "",
             "# Each family grown from the rules of the other three (MODEL-04, D-13)", "",
             "One family at a time is left out. Every parameter is fitted again on the training network, which holds the models that do not belong to that family and "
             "the links between them, so that no link of the left-out family reaches a fit; a model of two training families keeps its links as a child and is in no "
             f"parent pool. The left-out family is then grown {n} times per rung (M0, M1, M2, M3 and the joint fit) from its own real roots and arrivals, with "
             "fitness drawn from the refitted spread and never taken from a model, and set against its own real network. Generated by "
             "`rq2_growth/family_holdout.py` from the frozen v1 data; nothing in it depends on when it was made.", "",
             "The rule is the one of the ladder: a rung fails a counted statistic when the real value lies outside the central 95% of its simulated networks "
             f"(D-06). Degree shape is a distance between CCDFs: {validation_rule.SHAPE_DECISION} Counted per family are degree shape, leaf share, top-10 edge "
             "share, the month-to-month top-20 overlap and the depth of the family's own network; the young share is shown and the tail slope is a diagnostic. "
             f"{score_table.TAIL_BOUND} "
             "A rung whose refit is not an estimate, or whose spread is too small to plant, reads \"no estimate\" and no other refit takes its place.", "",
             "## What was left out of training", ""]
    lines += cut_lines(numbers, table, versions)
    lines += ctx["corrected"]
    lines += ["## Refitted parameters beside the family's own", ""] + parameter_lines(param_table, numbers, versions)
    lines += ["## Results", "", "Every row, one left-out family at a time. A shown row has no fail: its direction says whether the real value lies outside the band.", ""]
    for version in versions:
        for family in FAMILIES:
            part = table[(table["version"] == version) & (table["group"] == family)]
            part = part.assign(statistic=part["statistic"].replace("depth", f"depth:{family}"))
            lines += [f"### {version}, {family} left out", ""] + ladder_table.result_tables(part, [version], RUNGS_HERE)[2:]
    lines += score_table.absence_section(table.to_dict("records"))
    lines += ["## The matched base models", "",
              f"The four matched base models, {', '.join(params.BASE_LABELS[:-1])} and {params.BASE_LABELS[-1]}, have real rows on every version that was run. Their "
              f"simulated cells read n/a: {score_table.BASE_REASON}. A matched base model is a subtree of the four-family network with nothing left out, so these "
              "are the values of the ladder's table.", ""]
    lines += ladder_table.base_table(table, versions) + [""]
    lines += version_lines(versions)
    lines += ctx["steps"]
    lines += ["The check of plan 08-06 grew networks with the parameters of the ladder (the pooled network and each family's own), none with the parameters of a "
              "family hold-out.", ""]
    lines += ["## Findings of the run", ""] + [f"- {text}" for text in ladder_table.run_findings(counters_from(numbers))] + [""]
    lines += ["## What the bands leave out", "",
              f"The refits are point estimates without intervals (D-13): the 95% band is the spread of {n} networks of one parameter set and holds no uncertainty of "
              "the refits. A real value outside a band says it is outside what these point values give.", ""]
    low = ladder_table.low_a_text(LOW_A_HERE)
    lines += [low, ""] if low else []
    lines += score_table.held_out_section()
    lines += ["## Wording", "", "Results are what the networks are consistent with under these comparisons, not statements about why models gain children.", "",
              "## Run", "", f"`python rq2_growth/family_holdout.py --versions {' '.join(versions)}`", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the figure
def stats_figure(table, versions):
    """Rows: the five counted statistics; columns: the left-out families. Per rung the median and the 95% band of the grown networks, one marker per
    version, and the real value in black: a line across the panel when one version is shown, else a short mark per rung and version. Degree shape is
    a distance to the rung's own median curve, so there the real network always has one short mark per rung."""
    load.use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    counted, rungs = validation_rule.COUNTED, RUNGS_HERE
    fig, axes = plt.subplots(len(counted), len(FAMILIES), sharex=True, sharey="row", figsize=(3.1 * len(FAMILIES) + 1.0, 2.2 * len(counted) + 1.0), squeeze=False)
    offsets = np.linspace(-0.24, 0.24, len(versions)) if len(versions) > 1 else np.array([0.0])
    half = 0.35 if len(versions) == 1 else 0.11
    for i, statistic in enumerate(counted):
        for j, family in enumerate(FAMILIES):
            ax = axes[i][j]
            panel = table[(table["group"] == family) & (table["statistic"] == statistic) & table["rung"].isin(rungs)]
            for version, shift in zip(versions, offsets):
                mine = panel[panel["version"] == version].set_index("rung")
                for x, rung in enumerate(rungs):
                    if rung not in mine.index or mine.loc[rung, "status"] != "scored":
                        continue
                    row = mine.loc[rung]
                    low = row["median"] if statistic == "degree_shape" else row["lo"]
                    color = ladder_table.RUNG_COLORS[rung]
                    ax.vlines(x + shift, low, row["hi"], color=color, linewidth=3.0, zorder=2)
                    ax.plot([x + shift], [row["median"]], marker=MARKERS[version], markersize=5, color=color, zorder=3)
                real = mine["real"].dropna()
                if not len(real):
                    continue
                if len(versions) == 1 and statistic != "degree_shape":
                    ax.axhline(float(real.iloc[0]), color="black", linewidth=1.4, zorder=1, label="real network")
                else:
                    at = np.array([rungs.index(r) for r in real.index], float) + shift
                    ax.hlines(real.to_numpy(float), at - half, at + half, color="black", linewidth=1.4, zorder=4, label="real network")
            ax.set_xticks(range(len(rungs)))
            ax.set_xticklabels([ladder_table.SHORT[r] for r in rungs], rotation=45, ha="right", fontsize=8)
            if i == 0:
                ax.set_title(f"{family} left out")
            if j == 0:
                label = {"degree_shape": "distance of the CCDFs\n(median to 95th percentile)", "depth": "depth of the family"}.get(statistic, ladder_table.LABELS[statistic])
                ax.set_ylabel(label.replace("month-to-month ", "month-to-month\n"), fontsize=8)
    handles = [Line2D([], [], color="black", linewidth=1.4, label="real network")]
    if len(versions) > 1:
        handles += [Line2D([], [], color="#444444", linestyle="none", marker=MARKERS[v], label=v) for v in versions]
    else:
        handles += [Line2D([], [], color="#444444", linewidth=3.0, marker=MARKERS[versions[0]], label=f"median and 95% of the grown networks ({versions[0]})")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ---------------------------------------------------------------- the stage
def build_parser():
    """The argument parser: which versions, how many networks and workers; nothing that could move a parameter, a step or a rule."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="+", choices=load.VERSIONS, default=["no_swarm"], help="network versions (default: no_swarm)")
    ap.add_argument("--seeds", type=int, default=None, help=f"networks per family and rung, the first N of the seeds (default: all {len(ladder.HOLDOUT_SEEDS)})")
    ap.add_argument("--max-workers", type=int, default=1, help=f"work items run at a time, each in its own process (1 to {MAX_WORKERS})")
    ap.add_argument("--pilot", action="store_true", help="time one network per version, family and rung, print the projected hours, grow and write nothing else")
    ap.add_argument("--status", action="store_true", help="print the complete and missing networks and grow nothing (exit 0 or 3)")
    ap.add_argument("--provisional", action="store_true", help="write the tables of a run with fewer seeds, every row marked provisional")
    return ap


def outputs(versions, planned, n_seeds, provisional):
    """({table name: text frame}, note text, figure) from the replicate files and the committed rows of the other versions; nothing is written."""
    rows_networks, cells = collect([task for v in versions for task in planned[v]["tasks"]])
    rows, rows_params, sizes = [], [], {}
    for version in versions:
        mine = planned[version]
        real, bases, sizes[version] = real_side(mine["inp"])
        for family in FAMILIES:
            for rung in RUNGS_HERE:
                cell = (version, family, rung)
                rows += score_table.group_rows(real[family], cells.get(cell, []), ladder_runs.chosen_step(rung), version, family, rung,
                                               absent=mine["absent"].get(cell, ""), provisional=provisional)
        rows += [dict(r, provisional=provisional) for r in bases]
        rows_params += param_rows(version, mine["got"])
    frame = score_table.table_frame(rows)
    numbers = numbers_frame([(STAGE, *row) for row in number_rows(versions, planned, sizes, frame, cells, provisional, n_seeds)])
    new = {"family_holdout_params": param_frame(rows_params), "family_holdout_networks": ladder_run.table_frame(rows_networks, provisional),
           "family_holdout": frame, "numbers_family_holdout": numbers}
    kept = kept_versions(versions)
    text = {name: merged(name, new[name], kept) for name in TABLES}

    table = typed_table(text["family_holdout"])
    present = [v for v in load.VERSIONS if (table["version"] == v).any()]
    param_table = typed(text["family_holdout_params"], [c for c in PARAM_COLUMNS if c not in PARAM_TEXT])
    corrected = correction.section("family_holdout", table, ladder_table.SHORT, statistic_label, extra=(TIES_TEXT,))
    ctx = {"corrected": corrected, "versions": present, "provisional": provisional_reason(text["numbers_family_holdout"], present), "steps": score_table.step_section()}
    return text, render_note(table, param_table, text["numbers_family_holdout"], ctx), stats_figure(table, present)


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    full = len(ladder.HOLDOUT_SEEDS)
    n_seeds = full if args.seeds is None else args.seeds
    if not 1 <= n_seeds <= full:
        ap.error(f"--seeds must be between 1 and {full}")
    if not 1 <= args.max_workers <= MAX_WORKERS:
        ap.error(f"--max-workers must be between 1 and {MAX_WORKERS}")
    if args.pilot and args.status:
        ap.error("--pilot and --status cannot be asked for together")
    versions = [v for v in load.VERSIONS if v in args.versions]
    seeds = ladder.HOLDOUT_SEEDS[:n_seeds]

    try:  # the gate of D-07 and the steps come before the refits, and every refit before the first network
        ladder_run.gate(RUNGS_HERE)
        steps = {rung: ladder_runs.chosen_step(rung) for rung in RUNGS_HERE}
        planned = {v: plan_of(v, seeds, steps) for v in versions}
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    tasks = [task for v in versions for task in planned[v]["tasks"]]
    for v in versions:
        for (version, family, rung), reason in planned[v]["absent"].items():
            print(f"note: {version} without {family}, {rung}: {reason}", flush=True)
    if args.status:
        return ladder_run.status(tasks)
    if args.pilot:
        ladder_runs.pilot(tasks, args.max_workers, chunk=ladder_runs.ladder_chunk)
        return 0
    kept = kept_versions(versions) if n_seeds == full or args.provisional else []   # the committed rows that this run would write again as they stand
    stale = stale_reasons(kept) if kept else []
    if stale:
        print(f"error: the committed rows of {', '.join(kept)} would be kept, and they are not current: {'; '.join(stale[:3])}{'; ...' if len(stale) > 3 else ''}: "
              "run these versions again (name them in --versions)", file=sys.stderr)
        return 1
    try:
        done = ladder_runs.run(tasks, args.max_workers, chunk=ladder_runs.ladder_chunk)
    except ladder_runs.TaskFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"note: done, {done['grown']} networks grown, {done['complete']} were complete", flush=True)
    if n_seeds < full and not args.provisional:
        print(f"note: no table written: {n_seeds} of {full} seeds per family and rung; pass --provisional to write tables marked provisional", flush=True)
        return 0

    try:
        text, note_text, figure = outputs(versions, planned, n_seeds, bool(args.provisional))
    except (ladder_run.Missing, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for name in TABLES:
        print(f"wrote {load.save_table(text[name], name, RQ)}")
    print(f"wrote {note.write_note(note_text, load.results_dir(RQ) / 'family_holdout.md')}")
    print(f"wrote {load.save_fig(figure, 'family_holdout', RQ)}")
    table = typed_table(text["family_holdout"])
    counted = table[(table["role"] == "counted") & table["version"].isin(versions)]
    print(f"result: {int((counted['fails'] == True).sum())} fail and {int((counted['status'] != 'scored').sum())} without an estimate, "  # noqa: E712
          f"of {len(counted)} counted rows{' (provisional)' if args.provisional else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
