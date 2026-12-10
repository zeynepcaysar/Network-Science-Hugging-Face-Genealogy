"""RQ2 checkpoint-2 pack: results/rq2/checkpoint2.md assembled from committed stage outputs only (DELIV-05; D-14, D-15, D-16, D-18; SC5).

Run:   python rq2_growth/checkpoint_pack.py [--allow-provisional] [--results DIR] [--out PATH]
       The real pack is built by plan 06-13, after the first real fitness run (plan 06-09). Plan 06-10 only builds this script and tests
       it on fixture outputs.
Input: committed files of results/rq2 (--results replaces the folder), read with dtype=str and keep_default_na=False and never changed.
       Phase 5 (final): numbers_kernel_families.csv, numbers_kernel_fe.csv, numbers_kernel_official.csv, params_{version}.csv,
       kernel_families_tests.csv, kernel_official_tests.csv and four figures. Phase 6 (preliminary): fitness_rule.csv and
       numbers_fitness_recovery.csv (the pre-registered rule and its 2x2 recovery matrix), fitness_{version}.csv (the real fitness
       readings), fitness_outside.csv (OUT-03) and three figures. A Phase 6 file that is not committed yet makes its section read
       "pending" and enters the pending list; a Phase 5 file or key that is missing stops the run.
Output: results/rq2/checkpoint2.md (--out replaces the path), written once through rq2lib.note.write_note (UTF-8, LF), and nothing else.
       The text holds no date or time of the run, so two runs on the same inputs give the same bytes.
Steps: (1) check that every Phase 5 file and figure is there. (2) Render the sections in order: pre-registration (D-08, D-18),
       kernel (final), fitness (preliminary), 2x2 recovery matrix (preliminary), OUT-03 (preliminary), the four open questions (D-16),
       the pending list (D-15). (3) Append "Number sources", one row per number shown (file, row key, column, format, text), and
       "Inputs", the md5 of every file read.
       Every number goes through one ledger (take_number, take_cell, take_quoted), so the file and the key behind each number are
       listed; nothing is computed, refitted, classified or bootstrapped here (SC5). The only constants with digits are decision, plan
       and requirement ids, dates, and the labelled QUOTED alpha range of RQ1. In the Number sources table a numbers file is keyed by
       version, group (its family column), series and name; a table is keyed by the column values that pick its one row.
       The checkpoint sentence of the pre-registration (the rule was shown to the analysis owner before the first real run) is written
       only when at least one real fitness_{version}.csv exists; without them the pack says that no real fitness number has been
       computed and that the rule is shown for approval first (D-08).
Time:  a second or two (a few small CSV files).
Exit codes: 0 written; 1 a Phase 5 file, key or figure is missing, or an input cannot be read (nothing is written); 2 a Phase 6 input
       is marked provisional and --allow-provisional is not given (nothing is written; with the flag the sections say "provisional run").
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import note, params, stagekit  # noqa: E402
from rq2lib.fitness_rule import CUTOFF, RULE_TEXT, RULE_VERSION  # noqa: E402
from rq2lib.numbers import as_bool  # noqa: E402

STAGE = "checkpoint_pack"
RQ = "rq2"
OUTPUT = "checkpoint2.md"
EXIT_INPUT = 1
EXIT_PROVISIONAL = 2
PHASE5_INPUTS = ("numbers_kernel_families.csv", "numbers_kernel_fe.csv", "numbers_kernel_official.csv", "kernel_families_tests.csv",
                 "kernel_official_tests.csv") + tuple(f"params_{version}.csv" for version in load.VERSIONS)
PHASE5_FIGURES = ("kernel_families_pi_k.png", "kernel_families_bases.png", "kernel_fe_beta.png", "kernel_official_pi_k.png")
PHASE6_INPUTS = {"prereg": ("fitness_rule.csv", "numbers_fitness_recovery.csv"),
                 "fitness": tuple(f"fitness_{version}.csv" for version in load.VERSIONS),
                 "matrix": ("numbers_fitness_recovery.csv",),
                 "outside": ("fitness_outside.csv",)}
PHASE6_OWNERS = {"fitness_rule.csv": "06-07", "numbers_fitness_recovery.csv": "06-07", "fitness_outside.csv": "06-09",
                 **{f"fitness_{version}.csv": "06-09" for version in load.VERSIONS}}
PHASE6_FIGURES = {"fitness": (("fitness_eta_ccdf.png", "CCDF of the fitness eta against the M1 null"),
                              ("fitness_holdout.png", "Held-out gain per hit against its shuffle control")),
                  "outside": (("fitness_outside_forest.png", "Partial rank correlation of eta with outside measures"),)}
PHASE6_FIGURE_OWNER = "06-09"
KERNEL_FIGURES = (("kernel_families_pi_k.png", "Attachment kernel of the four families"),
                  ("kernel_families_bases.png", "Attachment kernel of the four matched base models"))
THRESHOLD_ORDER = ("phi", "gain", "kernel_beta", "fe_beta")
ASSERTED_CELLS = (("M0", "M0"), ("M1", "M1"), ("fitness_only_lognormal", "fitness_only"), ("fitness_only_gamma2", "fitness_only"),
                  ("M2", "M2"))  # the asserted cells of the recovery matrix and the label each one plants
LABEL_COLUMNS = ("M0", "M1", "fitness_only", "M2", "undetermined")
SPURIOUS_ROWS = (("fitness_only_lognormal", "calibration"), ("fitness_only_lognormal", "asserted"), ("fitness_only_gamma2", "asserted"))
OUTSIDE_MEASURES = (("downloads_per_day", "downloads per day since creation"), ("downloads_30d", "downloads in the last month"),
                    ("likes", "likes"), ("log_params", "log of the parameter count"), ("official", "official uploader (control)"))
UNDETERMINED = "undetermined"
NA = "n/a"
QUOTED_FILE = "quoted constant"
NUMERIC_FORMATS = ("g3", "count", "percent")  # formats of a number, which render 'n/a' for a value that is not finite


def yes_no(raw):
    return "yes" if as_bool(raw) else "no"


def calibration_range(raw):
    """'1 to N' for the calibration seeds 1..N."""
    return "%d to %d" % (1, int(raw))


def seed_list(raw):
    """'first to last' for consecutive seeds, else the seeds separated by commas (raw: 'a;b;c')."""
    seeds = [int(item) for item in raw.split(";")]
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]} to {seeds[-1]}"
    return ", ".join(str(seed) for seed in seeds)


FORMATS = {"g3": note.g3, "count": note.count, "percent": note.percent, "text": str, "yesno": yes_no, "calib_range": calibration_range,
           "seed_list": seed_list}

# ---------------------------------------------------------------- the fixed wording (digits only in ids, dates and QUOTED)
DISCLOSURE = (  # D-18, verbatim; one sentence, no number
    "While prototyping, the research agent ran the fitness estimator and the hold-out on real no_swarm data with the headline rows and saw "
    "the per-family sd of log eta, the negative-binomial overdispersion phi and the hold-out gains before any decision rule was committed; "
    "those throwaway scripts lived outside the repository and their numbers are not quoted anywhere; the rule and its thresholds came only "
    "from the simulated cells and the calibration seeds.")
AMENDMENT_DISCLOSURE = (  # U-4, U-5 and the correction of the coordinator: the attachment half of the rule is not blind
    "The rule was amended twice, each time after it failed on simulated networks and before the first real fitness run. The first "
    "amendment loosened the pass mark after a failure; the second was designed after seeing the failed seeds and changes what counts as a "
    "pass, which is why it was tested on new seeds. The changes and the failed runs are listed in fitness_recovery.md. The attachment half "
    "of the rule is not blind: both attachment signals of the real network, the kernel beta interval and the within-node fixed-effect "
    "beta, were already known from the committed kernel results when the rule was written, and both lie above their thresholds on all "
    "three versions, so the real label could only be popularity without fitness, popularity with fitness, or undetermined, and only the "
    "fitness half of the verdict was open.")
READING_GUIDE = (  # the terms of the pack, explained once before their first use
    "**How to read this pack.** Codes such as D-08, U-4, FIT-04 or 06-09 are the ids of the project's decision, requirement and plan "
    "records; they give traceability and can be skipped. Phase 5 is the kernel stage and Phase 6 the fitness stage. Under preferential attachment (PA) the chance of a model to gain a child "
    "grows with the children it already has; the attachment kernel Pi(k) describes that growth. A hit is one new child that attaches to "
    "a model. The fitness of a model, written eta, is its hits relative to what the kernel predicts for its degree, within models of the same "
    "age and family. M0, M1, M2 and fitness_only name four kinds of network: neither attachment nor fitness (M0), attachment without "
    "fitness (M1, the null that the real network is compared with), both (M2) and fitness without attachment (fitness_only). phi is "
    "the NB2 (negative-binomial) overdispersion of the hit counts. A cell that reads n/a means that the committed file has no value for "
    "that cell. Fitness results are preliminary and are worded as what the data are consistent with, not as a proof or a cause.")
CHECKPOINT_TEXT = (  # D-08: only when the real fitness tables exist
    "The rule and its thresholds above were shown to the analysis owner and approved at the 06-09 checkpoint before the first real "
    "fitness run (D-08); the real fitness numbers below were computed afterwards.")
NOT_YET_TEXT = (  # D-08: the real tables do not exist, so the checkpoint sentence would be false
    "No fitness number of the real network has been computed yet. The rule above is shown for approval before the first real run "
    "(D-08), so the fitness and OUT-03 sections below are pending.")
PROVISIONAL_TEXT = "This is a provisional run: {files} are marked provisional, so the numbers of this section are not final."
BASES_PENDING_TEXT = "{base} (matched base): pending by Thu 17 Dec (D-15, plan 06-12)"
BASES_PENDING_INTRO = ("The four matched base models get their rows after this pack: D-15 schedules them for Thu 17 Dec, and the "
                       "final outputs carry them (user decision U-3).")
BASES_MATRIX_TEXT = "{base} (matched base): not applicable (the simulated networks carry no matched-base subtrees)"
BASES_MATRIX_INTRO = "The matched base models do not enter the 2x2 matrix:"
KERNEL_INTRO = (
    "The attachment kernel is Pi(k), proportional to (k + a) to the power beta: a beta of one is linear preferential attachment. The "
    "rows are the four families pooled, each family and the four matched base models (their own window), all parents. Intervals are "
    "two-way (parent and uploader) cluster-bootstrap intervals; a limit equal to minus one or four is the edge of the range in which "
    "beta is fitted, not a measured limit. The within-node beta is a statistic that is read against simulated networks, not an estimate "
    "of beta; the truncated beta is the pooled beta of the same rows, fitted on the degrees up to the truncation degree. These numbers "
    "are final (Phase 5).")
FITNESS_INTRO = (
    "Fitness here is derivability, how readily a model is built upon, estimated given the attachment kernel and blind to the official "
    "flag. Per-node values exist only for nodes with at least 10 hits (FIT-04); coverage is the number of those nodes and their share "
    "of all hits. These numbers are preliminary until the outputs of Thu 17 Dec (D-15).")
PHI_READING = (
    "phi is the overdispersion of the node hit counts beyond the kernel. It is read against the M1 null, the same chain on networks grown "
    "by preferential attachment without fitness. A value above the null is necessary, not sufficient, for fitness: the null has no "
    "uploader clustering, so a value above it is consistent with fitness and is not separable from other node-level heterogeneity. The "
    "rank p is one plus the number of null seeds at or above the observed value, over one plus the number of null seeds, so it is never "
    "zero.")
BETA_FLOOR = -1.0  # kernel.BETA_MIN, the lower bound of the kernel fit; the pack imports no estimator
BOUND_TEXT = (
    "The kernel_beta threshold of {versions} is not comparable with that of the other versions: the interval of every M0 calibration seed "
    "reaches the lower bound of the kernel fit, so that bound is its lower edge. This threshold is read only when fitness is not found.")
GAIN_READING = (
    "The held-out gain per hit scores eta, fitted before the hold-out cutoff, on the months after it. The shuffle p95 is the p95 of the "
    "same gain over within-cohort shuffles of eta (the number of shuffles is in the last column), the control the rule reads: a gain "
    "that does not beat it is the cohort normaliser at work, not fitness. The interval of the gain is a percentile interval over "
    "parent-cluster replicates and is conditional on the eta fitted before the cutoff.")
LABEL_READING = (
    "The rule reads the pooled row only: the family rows carry no label, because the thresholds are calibrated on the pooled reading, "
    "so a family whose gain does not beat its shuffle p95 does not show fitness on its own. The reason line of each version lists the "
    "values that the rule compared with each threshold. The label is a preliminary reading that is consistent with fitness; it is "
    "not a statement about why models gain children.")
LABEL_MEANING = {
    "M0": "Neither preferential attachment nor fitness is found.",
    "M1": "Preferential attachment is found without fitness (popularity without fitness).",
    "fitness_only": "Fitness is found without preferential attachment.",
    "M2": "Both preferential attachment and fitness are found (popularity with fitness)."}
UNDETERMINED_TEXT = {
    "signals_disagree": "The two fitness signals disagree: the phi test and the hold-out test give different answers, so the rule reads "
                        "neither fitness nor preferential attachment for this version and does not choose between them.",
    "not_finite": "A signal the rule needs is not finite, so the rule reads no label for this version."}
MATRIX_INTRO = (
    "A 2x2 matrix of simulated networks: preferential attachment present or not, fitness present or not, labelled M0 (neither), M1 "
    "(attachment only), fitness_only (fitness only) and M2 (both). The rule reads each simulated network the way it reads the real one. "
    "The asserted matrix is scored on networks grown on the observed arrival schedule of no_swarm (D-09). A seed is right when its label "
    "is the planted one, undetermined when the two fitness signals disagree, and wrong otherwise. An undetermined seed of a cell with "
    "planted fitness is fitness that was planted and not found, so the right count of such a cell is the power of the rule and is not "
    "a success rate to read without the undetermined columns. Mark met says that no seed of the cell is wrong.")
MATRIX_NO_ASSERTED_TEXT = ("No asserted matrix on this version: the 2x2 matrix is scored on the no_swarm schedule only (D-09); the "
                           "calibration seeds of the fitness-only cell are shown below.")
SPURIOUS_TEXT = (
    "The fitness-only cells plant no attachment, yet their pooled kernel beta is not zero: gamma fitness without attachment is a birth "
    "process that looks like linear attachment with hyperbolic ageing (Polya-Lundberg), so the kernel beta is reported for these cells and "
    "not asserted (D-07). The within-node fixed-effect beta sits on its lower bound for a share of their seeds, which depends on the "
    "cell and is given in the last column of the tables above.")
OUTSIDE_INTRO = (
    "OUT-03: the partial Spearman correlation between the growth-based fitness eta and outside measures, controlling for entry month and "
    "family, on the nodes with at least 10 hits (the headline set). Downloads, likes and model size are correlates, not a measure of "
    "quality; the finding is an association, and eta is itself computed from growth, so a correlation with popularity is partly built "
    "in. Role says how a measure was declared: primary measures were fixed beforehand, secondary measures are shown beside them. The "
    "interval is a percentile interval of a parent bootstrap. The official uploader is the control: fitness is blind to it, so a "
    "positive value in that row is consistent with official releases attracting more children than the kernel predicts for their degree.")
QUOTED = {"alpha_rq1": ("alpha is about 1.87 to 1.92",
                        "RQ1 degree-distribution fit, owned by Person A; quoted in D-16, not an RQ2 output")}
QUESTIONS = (
    {"title": "Question 1: preferential attachment or gamma fitness?",
     "text": "A gamma fitness without any attachment is a birth process whose rate looks like linear attachment with hyperbolic ageing (the "
             "Polya-Lundberg equivalence), so a kernel beta near one does not by itself show attachment. Does this equivalence make our "
             "combined decision rule an accepted way to separate the two? The within-node beta compares each model with itself and is the "
             "statistic the rule uses once fitness is found. The numbers behind it:",
     "figure": ("kernel_fe_beta.png", "Simulated within-node betas against the real value")},
    {"title": "Question 2: the degree tail against a kernel beta near one",
     "text": "On the degree distribution, {alpha} ({source}); the pooled kernel beta, however, is near one. Linear preferential "
             "attachment gives a tail exponent of at least two, so is reading the tail as condensation from fitness and official releases "
             "acceptable, and which RQ1 alpha fit should be agreed with Person A? The pooled kernel beta with its interval, per version:",
     "figure": ("kernel_families_pi_k.png", "Attachment kernel of the four families")},
    {"title": "Question 3: the official-release effect",
     "text": "Official parents and community parents are compared by an adjusted joint test of their kernel beta, and the official parents "
             "attach more weakly than linear. Fitness is blind to the official flag, yet the official release is the positive control: is "
             "that framing sound? Pooled four families, per version:",
     "figure": ("kernel_official_pi_k.png", "Attachment kernel of official and community parents")},
    {"title": "Question 4: the matched-base reading",
     "text": "The matched-base kernels are wide, and their official series is empty by construction: in a base pool the official nodes are "
             "the base, its instruct release and any other official model in its subtree, and no degree class of that series reaches the "
             "number of parents the fit needs, so it has no fit (kernel_official.md). Should the base kernels be reported as descriptive "
             "only? The beta interval of each matched base model, per version, and the official nodes that the Qwen base pool holds:",
     "figure": ("kernel_families_bases.png", "Attachment kernel of the four matched base models")})
PENDING = (  # D-15: scheduled after the pack, (item, decision, plan)
    ("FIT-05 group shrinkage of fitness", "D-13", "06-11"),
    ("MoE active-parameter reclass row", "D-10", "06-11"),
    ("12-month sensitivity and all-k sensitivity of the fitness estimator", "D-02 and D-04", "06-12"),
    ("matched-base fitness, hold-out and OUT-03 rows", "D-15", "06-12"))


class PackInputError(Exception):
    """A Phase 5 input, key or figure is missing, or an input cannot be read (exit 1)."""


class PackProvisionalError(Exception):
    """A Phase 6 input is marked provisional and --allow-provisional was not given (exit 2)."""


# ---------------------------------------------------------------- state, inputs and the ledger
class State:
    """The results folder, the frames read so far, the ledger of numbers shown and the Phase 6 files that are not there yet."""

    def __init__(self, results, allow_provisional=False):
        self.results = Path(results)
        self.allow_provisional = allow_provisional
        self.frames = {}
        self.ledger = []
        self.pending = {}  # file -> [owner plan, [titles of the sections that wait for it]]
        self.provisional = set()


def is_provisional(frame):
    """True when a table has a provisional column with a True cell, or a numbers file has a provisional row that is True."""
    if "provisional" in frame.columns:
        values = frame["provisional"]
    elif {"name", "value"} <= set(frame.columns):
        values = frame.loc[frame["name"] == "provisional", "value"]
    else:
        return False
    return any(as_bool(value) for value in values if value != "")


def read_input(state, name, phase):
    """The frame of results/<name> (dtype=str, keep_default_na=False). A missing Phase 5 file raises PackInputError; a missing Phase 6
    file gives None; a provisional Phase 6 file raises PackProvisionalError unless --allow-provisional (then it is remembered)."""
    if name in state.frames:
        return state.frames[name]
    path = state.results / name
    if not path.is_file():
        if phase == 5:
            raise PackInputError(f"{name} is not in {state.results}: run the Phase 5 stage that writes it")
        state.frames[name] = None
        return None
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        provisional = phase == 6 and is_provisional(frame)
    except (ValueError, pd.errors.ParserError) as e:
        raise PackInputError(f"{name} cannot be read: {e}") from e
    if provisional:
        if not state.allow_provisional:
            raise PackProvisionalError(f"{name} is marked provisional; rerun the stage in full or pass --allow-provisional")
        state.provisional.add(name)
    state.frames[name] = frame
    return frame


def render(raw, fmt):
    """The text of one raw cell in a format: 'n/a' for an empty or non-finite number."""
    if raw == "":
        return NA
    if fmt in NUMERIC_FORMATS:
        return stagekit.or_dash(raw, FORMATS[fmt])
    return FORMATS[fmt](raw)


def record(state, file, key, column, raw, fmt):
    """Render raw in fmt, append one ledger entry and return the text."""
    text = render(raw, fmt)
    state.ledger.append({"n": len(state.ledger) + 1, "file": file, "key": key, "column": column, "format": fmt, "text": text})
    return text


def take_number(state, file, version, group, name, series, fmt, phase=5):
    """One value of a numbers file (columns version, family = group, series, name) through stagekit.number_of; text recorded in the ledger."""
    numbers = read_input(state, file, phase)
    try:
        raw = stagekit.number_of(numbers, version, group, name, series)
    except KeyError as e:
        raise PackInputError(f"{file}: {e}") from e
    return record(state, file, f"version={version} group={group} series={series} name={name}", "value", raw, fmt)


def take_cell(state, file, where, column, fmt, phase=5):
    """One cell of a table: the row with the given column values (stagekit.pick) and its column; text recorded in the ledger."""
    frame = read_input(state, file, phase)
    try:
        row = stagekit.pick(frame, **where)
        raw = row[column]
    except KeyError as e:
        raise PackInputError(f"{file}: {e} (column {column!r}, row {where})") from e
    return record(state, file, " ".join(f"{k}={v}" for k, v in where.items()), column, raw, fmt)


def take_quoted(state, key):
    """A labelled quoted constant (its text), recorded in the ledger with the constant's name as key."""
    text = QUOTED[key][0]
    state.ledger.append({"n": len(state.ledger) + 1, "file": QUOTED_FILE, "key": key, "column": "text", "format": "text", "text": text})
    return text


def has_number(state, file, version, group, series, name):
    """True when a numbers file of Phase 6 has exactly one row for these keys."""
    numbers = read_input(state, file, 6)
    return numbers is not None and len(stagekit.select(numbers, version=version, family=group, series=series, name=name)) == 1


def check_phase5(state):
    """Every Phase 5 file and figure must exist before anything is rendered; the message names all that are missing."""
    missing = [name for name in PHASE5_INPUTS + PHASE5_FIGURES if not (state.results / name).is_file()]
    if missing:
        raise PackInputError(f"missing Phase 5 outputs in {state.results}: {', '.join(missing)}")


def check_rule_version(frame, name):
    """The pack states the rule of its own code: a table written by another rule version is refused."""
    found = sorted(set(frame["rule_version"])) if "rule_version" in frame.columns else []
    if found != [RULE_VERSION]:
        raise PackInputError(f"{name}: rule_version is {found}, this script is written for {RULE_VERSION}")


def wait_for(state, files, title):
    """The Phase 6 files of files that are not committed yet: remember them in the pending list and return them."""
    missing = [name for name in files if read_input(state, name, 6) is None]
    for name in missing:
        entry = state.pending.setdefault(name, [PHASE6_OWNERS.get(name, PHASE6_FIGURE_OWNER), []])
        if title not in entry[1]:
            entry[1].append(title)
    return missing


def pending_line(missing):
    owners = sorted({PHASE6_OWNERS[name] for name in missing})
    return f"pending: {', '.join(missing)} not committed yet (plan {', '.join(owners)})."


def provisional_lines(state, key):
    """The 'provisional run' sentence of a section when one of its Phase 6 files is provisional, else nothing."""
    for name in PHASE6_INPUTS[key]:
        read_input(state, name, 6)  # a provisional file is only known once it has been read
    files = [name for name in PHASE6_INPUTS[key] if name in state.provisional]
    return [PROVISIONAL_TEXT.format(files=", ".join(files)), ""] if files else []


def figure_line(state, name, alt, title):
    """A figure link, or a pending line (and a pending-list entry) when the figure is not there."""
    if (state.results / name).is_file():
        return f"![{alt}]({name})"
    entry = state.pending.setdefault(name, [PHASE6_FIGURE_OWNER, []])
    if title not in entry[1]:
        entry[1].append(title)
    return f"pending: {name} is not committed yet (plan {PHASE6_FIGURE_OWNER})."


def interval(value, lo, hi):
    """'value [lo, hi]', or 'n/a' when the value is missing."""
    return NA if value == NA else f"{value} [{lo}, {hi}]"


# ---------------------------------------------------------------- sections
def bound_lines(rule):
    """BOUND_TEXT for the versions whose kernel beta threshold rests on the lower bound of the kernel fit, or no lines."""
    rows = rule[rule["threshold"] == "kernel_beta"]
    on_bound = [r["version"] for r in rows.to_dict("records") if float(r["lower_edge"]) <= BETA_FLOOR]
    return [BOUND_TEXT.format(versions=", ".join(on_bound)), ""] if on_bound else []


def section_prereg(state, title):
    """The pre-registration paragraph: the rule, its thresholds, the seeds, the checkpoint sentence and both disclosures (D-08, D-18)."""
    lines = [f"## {title}", ""] + provisional_lines(state, "prereg")
    lines += ["This section states what was fixed before the first real fitness run (D-08), and what the analysis had seen before that run "
              "(D-18).", "",
              f"**Rule {RULE_VERSION}.** {RULE_TEXT} The hold-out cutoff is {CUTOFF[:10]} (D-05).", ""]
    rule = read_input(state, "fitness_rule.csv", 6)
    recovery = read_input(state, "numbers_fitness_recovery.csv", 6)
    wait_for(state, PHASE6_INPUTS["prereg"], title)
    if rule is None:
        lines += [pending_line(["fitness_rule.csv"]), ""]
    else:
        check_rule_version(rule, "fitness_rule.csv")
        lines += ["**Thresholds.** Each threshold comes from simulated networks only. The edges are the extreme calibration values of the "
                  "two classes it has to separate, and separated says whether it lies between them. For the phi and gain thresholds the "
                  "rule asks that most, not all, of the fitness seeds lie above the threshold (see the rule text), so an upper edge can lie "
                  "below a lower edge.", ""]
        for version in load.VERSIONS:
            lines += [f"### {version}", "", "| threshold | value | set by | lower edge | upper edge | separated |", "|---|---:|---|---:|---:|---|"]
            for threshold in THRESHOLD_ORDER:
                where = {"version": version, "threshold": threshold}
                value, lower, upper = (take_cell(state, "fitness_rule.csv", where, column, "g3", 6)
                                       for column in ("value", "lower_edge", "upper_edge"))
                set_by = take_cell(state, "fitness_rule.csv", where, "set_by", "text", 6)
                separated = take_cell(state, "fitness_rule.csv", where, "separated", "yesno", 6)
                lines.append(f"| {threshold} | {value} | {set_by} | {lower} | {upper} | {separated} |")
            lines.append("")
        lines += bound_lines(rule)
    if recovery is None:
        lines += [pending_line(["numbers_fitness_recovery.csv"]), ""]
    else:
        calibration = take_number(state, "numbers_fitness_recovery.csv", "", "", "n_calib", "", "calib_range", 6)
        tests = take_number(state, "numbers_fitness_recovery.csv", "", "", "test_seeds", "", "seed_list", 6)
        lines += [f"**Seeds.** The thresholds come from the calibration seeds {calibration} and the committed M1 null. The recovery "
                  f"matrix is scored on the test seeds {tests}, which are disjoint from them. Both are read from "
                  f"numbers_fitness_recovery.csv.", ""]
    real = [name for name in PHASE6_INPUTS["fitness"] if read_input(state, name, 6) is not None]
    lines += [f"**Checkpoint (D-08).** {CHECKPOINT_TEXT if real else NOT_YET_TEXT}", "",
              f"**Disclosure of the research look (D-18).** {DISCLOSURE}", "",
              f"**Disclosure of the amendments (U-4, U-5).** {AMENDMENT_DISCLOSURE}", ""]
    return lines


def kernel_row(state, version, label, group, window):
    """One params row of the kernel table: a and beta with its interval, from the headline fit of series all."""
    where = {"group": group, "series": "all", "fit": "headline", "window": window}
    file = f"params_{version}.csv"
    a, beta, lo, hi = (take_cell(state, file, where, column, "g3") for column in ("a", "beta", "beta_lo", "beta_hi"))
    return f"| {label} | {a} | {beta} [{lo}, {hi}] |"


def section_kernel(state, title):
    """The kernel section (Phase 5, final): pooled, family and matched-base rows, the pooled FE beta and the two test verdicts."""
    lines = [f"## {title}", "", KERNEL_INTRO, ""]
    lines += [f"![{alt}]({name})" for name, alt in KERNEL_FIGURES] + [""]
    for version in load.VERSIONS:
        a, beta, lo, hi = (take_number(state, "numbers_kernel_families.csv", version, "pooled", name, "all", "g3")
                           for name in ("a", "beta", "beta_lo", "beta_hi"))
        lines += [f"### {version}", "", "| row | a | beta [lower, upper] |", "|---|---:|---|", f"| pooled four families | {a} | {beta} [{lo}, {hi}] |"]
        lines += [kernel_row(state, version, family, family, "family") for family in params.FAMILIES]
        lines += [kernel_row(state, version, f"{base} (matched base)", f"base:{base}", "base_25m") for base in params.BASE_LABELS]
        fe = take_number(state, "numbers_kernel_fe.csv", version, "pooled", "fe_beta", "all", "g3")
        truncated = take_number(state, "numbers_kernel_fe.csv", version, "pooled", "pooled_beta", "all", "g3")
        official, official_lo, official_hi = (take_number(state, "numbers_kernel_official.csv", version, "pooled", name, "official", "g3")
                                              for name in ("main_beta", "main_beta_lo", "main_beta_hi"))
        community, community_lo, community_hi = (take_number(state, "numbers_kernel_official.csv", version, "pooled", name, "community", "g3")
                                                 for name in ("main_beta", "main_beta_lo", "main_beta_hi"))
        official_test = {"version": version, "test": "official_vs_community_beta"}
        bases_test = {"version": version, "test": "bases_beta_equal", "series": "all", "window": "base_25m"}
        lines += ["",
                  f"- Within-node (fixed-effect) beta of the pooled four families: {fe}; the pooled truncated beta of the same rows: "
                  f"{truncated}.",
                  f"- Pooled beta of official parents {official} [{official_lo}, {official_hi}] against community parents {community} "
                  f"[{community_lo}, {community_hi}]; adjusted joint test: "
                  f"{take_cell(state, 'kernel_official_tests.csv', official_test, 'verdict', 'text')} (adjusted p "
                  f"{take_cell(state, 'kernel_official_tests.csv', official_test, 'p_adj', 'g3')}).",
                  f"- Equality of the four matched base betas: {take_cell(state, 'kernel_families_tests.csv', bases_test, 'verdict', 'text')} "
                  f"(adjusted p {take_cell(state, 'kernel_families_tests.csv', bases_test, 'p_adj', 'g3')}).", ""]
    return lines


def bases_lines(intro, template):
    """The four matched bases, one line each, after an introductory sentence."""
    return [intro, ""] + [f"- {template.format(base=base)}" for base in params.BASE_LABELS] + [""]


def pooled_reading_lines(state, version, name):
    """The rule's label of the pooled reading as the table has it, with its cause, plain meaning and reason."""
    where = {"reading": "pooled"}
    label = take_cell(state, name, where, "label", "text", 6)
    if label == UNDETERMINED:
        cause = take_cell(state, name, where, "rule_cause", "text", 6)
        if cause not in UNDETERMINED_TEXT:
            raise PackInputError(f"{name}: the pooled label is undetermined with the unknown cause {cause!r}")
        head = f"- Pooled reading: label `{label}`, cause `{cause}`. {UNDETERMINED_TEXT[cause]}"
    elif label in LABEL_MEANING:
        head = f"- Pooled reading: label `{label}`. {LABEL_MEANING[label]}"
    else:
        raise PackInputError(f"{name}: the pooled label {label!r} is not one of the rule's labels")
    return [head, f"- Rule reason: {take_cell(state, name, where, 'rule_reason', 'text', 6)}"]


def section_fitness(state, title):
    """The fitness section (preliminary, D-15): per version and reading the coverage, phi against the null and the held-out gain."""
    lines = [f"## {title}", ""] + provisional_lines(state, "fitness") + [FITNESS_INTRO, "", PHI_READING, "", GAIN_READING, "", LABEL_READING, ""]
    missing = wait_for(state, PHASE6_INPUTS["fitness"], title)
    if missing:
        lines += [pending_line(missing), ""]
    else:
        for version in load.VERSIONS:
            name = f"fitness_{version}.csv"
            check_rule_version(read_input(state, name, 6), name)
            lines += [f"### {version}", "", "| reading | nodes (at least 10 hits) | share of hits | sd log eta | phi | null p97.5 | null maximum | rank p | "
                      "gain per hit [interval] | shuffle p95 | shuffles |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
            for reading in ("pooled",) + params.FAMILIES:
                where = {"reading": reading}
                n_selected = take_cell(state, name, where, "n_selected", "count", 6)
                share = take_cell(state, name, where, "hit_share", "percent", 6)
                sd, phi, p975, pmax, rank = (take_cell(state, name, where, column, "g3", 6)
                                             for column in ("sd_log_eta", "phi", "phi_null_p97_5", "phi_null_max", "phi_rank_p"))
                gain, gain_lo, gain_hi = (take_cell(state, name, where, column, "g3", 6) for column in ("gain", "gain_lo", "gain_hi"))
                shuffle = take_cell(state, name, where, "gain_shuffle_p95", "g3", 6)
                shuffles = take_cell(state, name, where, "n_shuffles", "count", 6)
                lines.append(f"| {reading} | {n_selected} | {share} | {sd} | {phi} | {p975} | {pmax} | {rank} | "
                             f"{interval(gain, gain_lo, gain_hi)} | {shuffle} | {shuffles} |")
            lines += [""] + pooled_reading_lines(state, version, name) + [""]
        lines += [figure_line(state, fname, alt, title) for fname, alt in PHASE6_FIGURES["fitness"]] + [""]
    lines += bases_lines(BASES_PENDING_INTRO, BASES_PENDING_TEXT)
    return lines


def section_matrix(state, title):
    """The 2x2 recovery matrix (preliminary): asserted cells by label, the spurious kernel beta and the FE bound share."""
    lines = [f"## {title}", ""] + provisional_lines(state, "matrix") + [MATRIX_INTRO, ""]
    missing = wait_for(state, PHASE6_INPUTS["matrix"], title)
    file = "numbers_fitness_recovery.csv"
    if missing:
        lines += [pending_line(missing), ""]
    else:
        for version in load.VERSIONS:
            lines += [f"### {version}", ""]
            if has_number(state, file, version, "M0", "asserted", "n_passed"):
                lines += ["| cell | planted | M0 | M1 | fitness_only | M2 | undetermined | right | undetermined by disagreement | wrong | seeds | "
                          "mark met |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
                for cell, planted in ASSERTED_CELLS:
                    counts = [take_number(state, file, version, cell, f"n_label_{label}", "asserted", "count", 6) for label in LABEL_COLUMNS]
                    right, disagree, wrong, seeds = (take_number(state, file, version, cell, name, "asserted", "count", 6)
                                                     for name in ("n_passed", "n_undetermined", "n_wrong", "n_seeds"))
                    met = take_number(state, file, version, cell, "pass_mark_met", "asserted", "yesno", 6)
                    lines.append(f"| {cell} | {planted} | {' | '.join(counts)} | {right} | {disagree} | {wrong} | {seeds} | {met} |")
            else:
                lines.append(MATRIX_NO_ASSERTED_TEXT)
            lines += ["", "| cell | role | seeds | pooled kernel beta (mean) | share of seeds on the FE bound |", "|---|---|---:|---:|---:|"]
            for cell, role in SPURIOUS_ROWS:
                if has_number(state, file, version, cell, role, "kernel_beta_mean"):
                    seeds = take_number(state, file, version, cell, "n_seeds", role, "count", 6)
                    beta = take_number(state, file, version, cell, "kernel_beta_mean", role, "g3", 6)
                    bound = take_number(state, file, version, cell, "fe_at_bound_share", role, "percent", 6)
                    lines.append(f"| {cell} | {role} | {seeds} | {beta} | {bound} |")
            lines.append("")
        lines += [SPURIOUS_TEXT, ""]
    lines += bases_lines(BASES_MATRIX_INTRO, BASES_MATRIX_TEXT)
    return lines


def section_outside(state, title):
    """OUT-03 (preliminary): the headline set's partial rho with its interval per version and measure."""
    lines = [f"## {title}", ""] + provisional_lines(state, "outside") + [OUTSIDE_INTRO, ""]
    missing = wait_for(state, PHASE6_INPUTS["outside"], title)
    file = "fitness_outside.csv"
    if missing:
        lines += [pending_line(missing), ""]
    else:
        for version in load.VERSIONS:
            lines += [f"### {version}", "", "| measure | role | nodes | partial rho [interval] |", "|---|---|---:|---|"]
            for measure, label in OUTSIDE_MEASURES:
                where = {"version": version, "set": "headline", "measure": measure}
                role = take_cell(state, file, where, "role", "text", 6)
                n = take_cell(state, file, where, "n", "count", 6)
                rho, lo, hi = (take_cell(state, file, where, column, "g3", 6) for column in ("rho", "rho_lo", "rho_hi"))
                lines.append(f"| {label} | {role} | {n} | {interval(rho, lo, hi)} |")
            lines.append("")
        lines += [figure_line(state, fname, alt, title) for fname, alt in PHASE6_FIGURES["outside"]] + [""]
    lines += bases_lines(BASES_PENDING_INTRO, BASES_PENDING_TEXT)
    return lines


def question_one(state):
    """Q1: pooled against within-node beta on the real data, the simulated M2 cell and the fitness-only spurious beta."""
    lines = []
    for version in load.VERSIONS:
        pooled, fe = (take_number(state, "numbers_kernel_fe.csv", version, "pooled", name, "all", "g3") for name in ("pooled_beta", "fe_beta"))
        m2_pooled, m2_fe = (take_number(state, "numbers_kernel_fe.csv", version, "M2", name, "all", "g3")
                            for name in ("pooled_beta_mean", "fe_beta_mean"))
        line = (f"- {version}: on the real network the pooled truncated beta is {pooled} and the within-node beta {fe}; on networks "
                f"simulated with lognormal fitness they average {m2_pooled} and {m2_fe}.")
        if has_number(state, "numbers_fitness_recovery.csv", version, "fitness_only_lognormal", "calibration", "kernel_beta_mean"):
            spurious = take_number(state, "numbers_fitness_recovery.csv", version, "fitness_only_lognormal", "kernel_beta_mean", "calibration",
                                   "g3", 6)
            line += f" In the fitness-only cell of the recovery matrix, which plants no attachment, the pooled kernel beta averages {spurious}."
        else:
            wait_for(state, ("numbers_fitness_recovery.csv",), "Open questions for the instructor")
            line += " The fitness-only cell of the recovery matrix is pending: numbers_fitness_recovery.csv is not committed yet."
        lines.append(line)
    return lines


def question_two(state):
    """Q2: the pooled kernel beta with its interval per version."""
    lines = []
    for version in load.VERSIONS:
        beta, lo, hi = (take_number(state, "numbers_kernel_families.csv", version, "pooled", name, "all", "g3")
                        for name in ("beta", "beta_lo", "beta_hi"))
        lines.append(f"- {version}: pooled beta {beta} [{lo}, {hi}].")
    return lines


def question_three(state):
    """Q3: the pooled official and community main beta per version with the adjusted verdict and p."""
    lines = []
    for version in load.VERSIONS:
        parts = {series: [take_number(state, "numbers_kernel_official.csv", version, "pooled", name, series, "g3")
                          for name in ("main_beta", "main_beta_lo", "main_beta_hi")] for series in ("official", "community")}
        where = {"version": version, "test": "official_vs_community_beta"}
        verdict = take_cell(state, "kernel_official_tests.csv", where, "verdict", "text")
        p = take_cell(state, "kernel_official_tests.csv", where, "p_adj", "g3")
        lines.append(f"- {version}: official beta {interval(*parts['official'])} against community beta {interval(*parts['community'])}; "
                     f"adjusted joint test: {verdict} (adjusted p {p}).")
    return lines


def question_four(state):
    """Q4: the four matched-base beta intervals per version and the official nodes of the Qwen2.5-7B base pool."""
    lines = ["| base | " + " | ".join(load.VERSIONS) + " |", "|---|" + "---|" * len(load.VERSIONS)]
    for base in params.BASE_LABELS:
        cells = []
        for version in load.VERSIONS:
            where = {"group": f"base:{base}", "series": "all", "fit": "headline", "window": "base_25m"}
            beta, lo, hi = (take_cell(state, f"params_{version}.csv", where, column, "g3") for column in ("beta", "beta_lo", "beta_hi"))
            cells.append(interval(beta, lo, hi))
        lines.append(f"| {base} | {' | '.join(cells)} |")
    lines.append("")
    qwen = params.BASE_LABELS[2]
    for version in load.VERSIONS:
        n = take_number(state, "numbers_kernel_official.csv", version, f"base:{qwen}", "n_official_nodes", "", "count")
        lines.append(f"- {version}: official nodes in the {qwen} base pool: {n}")
    return lines


def section_questions(state, title):
    """The four open questions of D-16, in order, each with its numbers and its figure."""
    lines = [f"## {title}", ""]
    builders = (question_one, question_two, question_three, question_four)
    for question, build_lines in zip(QUESTIONS, builders):
        text = question["text"]
        if "{alpha}" in text:
            text = text.format(alpha=take_quoted(state, "alpha_rq1"), source=QUOTED["alpha_rq1"][1])
        figure, alt = question["figure"]
        lines += [f"### {question['title']}", "", text, ""] + build_lines(state) + ["", f"![{alt}]({figure})", ""]
    return lines


def section_pending(state, title):
    """The D-15 list of what comes after this pack, and the Phase 6 outputs that were not committed yet when it was built."""
    lines = [f"## {title}", "", "These are scheduled after the pack (D-15):", ""]
    lines += [f"- {item} ({decision}, plan {plan})" for item, decision, plan in PENDING]
    if state.pending:
        lines += ["", "Phase 6 outputs that were not committed yet when this pack was built:", ""]
        for name, (owner, titles) in state.pending.items():
            lines.append(f"- {name} (plan {owner}); needed by: {'; '.join(titles)}")
    return lines + [""]


def section_sources(state):
    """The ledger as a table: one row per number shown."""
    lines = ["## Number sources", "",
             "Every number above is read from one cell of a committed file. File, row key, column and format of each are listed here "
             "in the order of the text.", "", "| n | file | key | column | format | text |", "|---|---|---|---|---|---|"]
    lines += [f"| {e['n']} | `{e['file']}` | `{e['key']}` | `{e['column']}` | {e['format']} | {e['text']} |" for e in state.ledger]
    return lines + [""]


def section_inputs(state):
    """Each file read, with the md5 of its bytes."""
    lines = ["## Inputs", "", "| file | md5 |", "|---|---|"]
    for name in sorted(n for n, frame in state.frames.items() if frame is not None):
        lines.append(f"| `{name}` | {hashlib.md5((state.results / name).read_bytes()).hexdigest()} |")
    return lines + [""]


def build(state):
    """The whole pack as text (LF line ends, final newline)."""
    check_phase5(state)
    body = []
    for render_section, title in ((section_prereg, "Pre-registration"), (section_kernel, "Kernel (final, Phase 5)"),
                                  (section_fitness, "Fitness (preliminary)"), (section_matrix, "2x2 recovery matrix (preliminary)"),
                                  (section_outside, "Fitness and outside measures, OUT-03 (preliminary)"),
                                  (section_questions, "Open questions for the instructor"), (section_pending, "Pending by Thu 17 Dec")):
        body += render_section(state, title)
    head = ["# Checkpoint 2 pack: the attachment kernel and fitness of the Hugging Face genealogy", "",
            "Generated by `rq2_growth/checkpoint_pack.py` from the committed stage outputs in `results/rq2`. It computes nothing: every "
            "number is read from a file and listed under Number sources. Kernel numbers are final (Phase 5); fitness numbers are "
            "preliminary (D-15).", "", READING_GUIDE, ""]
    if state.provisional:
        head += [PROVISIONAL_TEXT.format(files=", ".join(sorted(state.provisional))), ""]
    return "\n".join(head + body + section_sources(state) + section_inputs(state))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=None, help="results folder (default: results/rq2 of the results root)")
    ap.add_argument("--out", type=Path, default=None, help=f"output file (default: <results folder>/{OUTPUT})")
    ap.add_argument("--allow-provisional", action="store_true", help="accept provisional Phase 6 inputs and mark their sections")
    args = ap.parse_args()
    results = args.results if args.results is not None else load.results_dir(RQ)
    state = State(results, args.allow_provisional)
    try:
        text = build(state)
    except PackInputError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    except PackProvisionalError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_PROVISIONAL
    out = args.out if args.out is not None else Path(results) / OUTPUT
    print(f"wrote {note.write_note(text, out)} ({len(state.ledger):,} numbers from {sum(f is not None for f in state.frames.values())} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
