"""Where every number of the findings document comes from: data only, read by rq2_growth/findings.py.

The prose stands in rq2_growth/findings_template.md and holds no result number. It names a slot in double braces, and this module
says for every slot which file of results/rq2, which row and which column it is (D-10). findings.py stops when a slot of the
template has no entry here or an entry here is in no sentence.

    Slot    name, file, where (column -> text), column, fmt, op, version, group. fmt and op are those of rq2lib.ledger; op
            'steps' reads the recorded run times of rq2lib/steps.py (column total_minutes or total_minutes_without_kept, fmt
            hours). version and group are written into numbers_findings.csv beside the value.
    QUOTES  history that stands only in a committed note: name, note file, the exact phrase that is printed. At most five.
    FIXED_TERMS  the digits that may be typed into the template: model names and settings of a method, never a result.
    CLAIMS  what the text claims, in a sentence without numbers: id, sentence, step, figure or table, files, versions.
            {v} in a file stands for each of the versions of the claim.
"""
from collections import namedtuple

import load

Slot = namedtuple("Slot", "name file where column fmt op version group")
Quote = namedtuple("Quote", "name file phrase")
Claim = namedtuple("Claim", "id sentence step figure files versions")

VERSIONS = load.VERSIONS
FULL, NO_SWARM, COLLAPSED = VERSIONS


def slot(name, file, where, column, fmt="g3", op="value", version="", group=""):
    return Slot(name, file, where, column, fmt, op, version, group)


def per_version(name, file, where, column, fmt="g3", op="value", group=""):
    """One slot for each version, named <name>_<version>; {v} in the file name and in the values of where stands for the version."""
    return tuple(slot(f"{name}_{v}", file.format(v=v), {key: value.format(v=v) for key, value in where.items()}, column, fmt, op,
                      v, group) for v in VERSIONS)


def one(slots, version):
    """The slot of one version out of a per_version tuple, for a slot that only one version of the text needs."""
    return next(entry for entry in slots if entry.version == version)


# ---------------------------------------------------------------- rows that several slots read
def _kernel(group, fit="headline", window="family"):
    return {"group": group, "series": "all", "fit": fit, "window": window}


def _number(name, version="", family="", series=""):
    """The row of a numbers file."""
    return {"version": version, "family": family, "series": series, "name": name}


_PARAMS = "params_{v}.csv"
_POOLED = _kernel("pooled")
_QWEN = _kernel("Qwen")
_QWEN_ALL = _kernel("Qwen", fit="all_k")
_OFFICIAL = {"group": "pooled", "window": "family", "run": "main", "fit": "headline"}
_PILOT_THIN = {"version": FULL, "series": "all", "thin": "True"}
_TWO_CHILDREN = {"version": "{v}", "group": "pooled", "series": "all", "window": "family", "k_lo": "2", "k_hi": "2"}


def _base(name):
    return _kernel(f"base:{name}", window="base_25m")


def _on(version, name, file, where, column, fmt="g3", group="pooled"):
    """The one slot of a per_version tuple that stands in the text."""
    return one(per_version(name, file, where, column, fmt, group=group), version)


SLOTS = (
    # ------------------------------------------------ the answer in short
    _on(NO_SWARM, "beta", _PARAMS, _POOLED, "beta"),
    slot("aging_called", "numbers_aging_rule.csv", _number("n_nofitness_called"), "value", "count"),
    slot("aging_networks", "numbers_aging_rule.csv", _number("n_nofitness_networks"), "value", "count"),
    slot("fails_least", "numbers_ladder_table.csv", {"name": "n_counted_fail"}, "value", "count", "min"),

    # ------------------------------------------------ step two: how it was done
    _on(NO_SWARM, "start_beta", "kernel_sensitivity.csv",
        {"version": "{v}", "group": "pooled", "series": "all", "run": "start_of_month_degree"}, "beta"),
    _on(NO_SWARM, "min_parents", _PARAMS, _POOLED, "min_parents", "count"),
    _on(NO_SWARM, "cut", _PARAMS, _POOLED, "k_trunc", "count"),
    _on(NO_SWARM, "use_share", _PARAMS, _POOLED, "edge_use_share", "percent"),
    _on(NO_SWARM, "boots", _PARAMS, _POOLED, "n_boot", "count"),
    _on(NO_SWARM, "p_naive", _PARAMS, _POOLED, "p_naive"),
    _on(NO_SWARM, "p", _PARAMS, _POOLED, "p_adj"),
    slot("planted_passed", "numbers_kernel_recovery.csv", _number("n_passed"), "value", "count"),
    slot("planted_runs", "numbers_kernel_recovery.csv", _number("n_assert"), "value", "count"),

    # ------------------------------------------------ step two: what came out
    _on(NO_SWARM, "beta_lo", _PARAMS, _POOLED, "beta_lo"),
    _on(NO_SWARM, "beta_hi", _PARAMS, _POOLED, "beta_hi"),
    _on(FULL, "beta", _PARAMS, _POOLED, "beta"),
    _on(COLLAPSED, "beta", _PARAMS, _POOLED, "beta"),
    _on(COLLAPSED, "gemma_beta", _PARAMS, _kernel("Gemma"), "beta", group="Gemma"),
    _on(NO_SWARM, "official_beta", "kernel_official_{v}.csv", {**_OFFICIAL, "series": "official"}, "beta"),
    _on(NO_SWARM, "community_beta", "kernel_official_{v}.csv", {**_OFFICIAL, "series": "community"}, "beta"),
    _on(NO_SWARM, "official_p", "kernel_official_tests.csv", {"version": "{v}", "test": "official_vs_community_beta"}, "p_adj"),
    _on(NO_SWARM, "llama_base_beta", _PARAMS, _base("Llama-3.1-8B"), "beta", group="Llama-3.1-8B"),
    _on(NO_SWARM, "mistral_base_beta", _PARAMS, _base("Mistral-7B"), "beta", group="Mistral-7B"),
    _on(NO_SWARM, "qwen_base_beta", _PARAMS, _base("Qwen2.5-7B"), "beta", group="Qwen2.5-7B"),
    _on(NO_SWARM, "gemma_base_beta", _PARAMS, _base("Gemma-2-9B"), "beta", group="Gemma-2-9B"),
    _on(NO_SWARM, "gemma_base_lo", _PARAMS, _base("Gemma-2-9B"), "beta_lo", group="Gemma-2-9B"),
    _on(NO_SWARM, "gemma_base_hi", _PARAMS, _base("Gemma-2-9B"), "beta_hi", group="Gemma-2-9B"),

    # ------------------------------------------------ step two: the pilot
    slot("pilot_beta", "numbers_pilot_qwen.csv", _number("beta", FULL, "Qwen", "all"), "value", version=FULL, group="Qwen"),
    _on(FULL, "qwen_cut", _PARAMS, _QWEN, "k_trunc", "count", group="Qwen"),
    slot("thin_parents_min", "pilot_qwen_bins.csv", _PILOT_THIN, "n_parents", "count", "min", FULL, "Qwen"),
    slot("thin_parents_max", "pilot_qwen_bins.csv", _PILOT_THIN, "n_parents", "count", "max", FULL, "Qwen"),
    _on(FULL, "thin_share", _PARAMS, _QWEN, "thin_event_share", "percent", group="Qwen"),
    _on(FULL, "qwen_beta", _PARAMS, _QWEN, "beta", group="Qwen"),
    _on(FULL, "qwen_lo", _PARAMS, _QWEN, "beta_lo", group="Qwen"),
    _on(FULL, "qwen_hi", _PARAMS, _QWEN, "beta_hi", group="Qwen"),
    _on(FULL, "qwen_all_beta", _PARAMS, _QWEN_ALL, "beta", group="Qwen"),
    _on(FULL, "qwen_all_lo", _PARAMS, _QWEN_ALL, "beta_lo", group="Qwen"),
    _on(FULL, "qwen_all_hi", _PARAMS, _QWEN_ALL, "beta_hi", group="Qwen"),

    # ------------------------------------------------ step two: the limits
    _on(COLLAPSED, "use_share", _PARAMS, _POOLED, "edge_use_share", "percent"),
    _on(NO_SWARM, "merges_beta", "kernel_sensitivity.csv",
        {"version": "{v}", "group": "pooled", "series": "all", "run": "merges_excluded"}, "beta"),
    *per_version("all_beta", _PARAMS, _kernel("pooled", fit="all_k"), "beta", group="pooled"),
    _on(NO_SWARM, "pi_two", "kernel_families_bins_{v}.csv", _TWO_CHILDREN, "pi"),
    _on(COLLAPSED, "pi_two", "kernel_families_bins_{v}.csv", _TWO_CHILDREN, "pi"),
)

QUOTES = ()   # no sentence needs a phrase of a note yet

FIXED_TERMS = (
    ("Llama-3.1-8B", "model name"),
    ("Mistral-7B", "model name"),
    ("Qwen2.5-7B", "model name"),
    ("Gemma-2-9B", "model name"),
    ("95%", "the level of the intervals, a setting of the method"),
    ("0.05", "the level of the tests, a setting of the method"),
)

_SHORT, _TWO = "The answer in short", "Step two"

CLAIMS = (
    Claim("S1", "Popularity is needed to explain the growth among the growth models we tested, and it is not enough: no model "
                "reproduces the network.", _SHORT, "ladder_table.md", ("numbers_ladder_table.csv",), VERSIONS),
    Claim("S2", "The fitness rule reads fitness in the real network and also in simulated networks that age and have no fitness, "
                "so fitness and aging cannot be separated.", _SHORT, "aging_rule.md",
          ("fitness_{v}.csv", "numbers_aging_rule.csv"), VERSIONS),
    Claim("S3", "The chance of a new child grows about in proportion to the children a model already has.", _SHORT,
          "kernel_families_pi_k.png", ("params_{v}.csv",), VERSIONS),
    Claim("K1", "Below the cut, the pooled kernel is consistent with growth in proportion, and so is every family but one on one "
                "version.", _TWO, "kernel_families_pi_k.png", ("params_{v}.csv",), VERSIONS),
    Claim("K2", "A fit with the degrees of the start of each month would have read as more than proportional.", _TWO,
          "kernel_sensitivity_start_of_month.png", ("kernel_sensitivity.csv",), (NO_SWARM,)),
    Claim("K3", "The estimator finds planted values again on simulated networks in which every child chooses on its own.", _TWO,
          "kernel_recovery.md", ("numbers_kernel_recovery.csv",), VERSIONS),
    Claim("K4", "Official parents have a weaker kernel than community parents.", _TWO, "kernel_official_pi_k.png",
          ("kernel_official_{v}.csv", "kernel_official_tests.csv"), VERSIONS),
    Claim("K5", "The intervals of the matched base models are wide, and a difference between them is found only where quantised "
                "copies are merged.", _TWO, "kernel_families_bases.png", ("params_{v}.csv", "kernel_families_tests.csv"), VERSIONS),
    Claim("K6", "The low exponent of the pilot came from thin classes.", _TWO, "pilot_qwen_pi_k.png",
          ("numbers_pilot_qwen.csv", "pilot_qwen_bins.csv", "params_{v}.csv"), (FULL,)),
    Claim("K7", "With every degree in the fit, the pooled kernel is weaker than proportional on two versions.", _TWO,
          "kernel_families.md", ("params_{v}.csv",), VERSIONS),
    Claim("K8", "The fitted curve does not match the step from one child to two, and that step depends on how copies are counted.",
          _TWO, "kernel_families_pi_k.png", ("kernel_families_bins_{v}.csv",), VERSIONS),
    Claim("K9", "Without merge models among the new children the pooled exponent is somewhat higher.", _TWO,
          "kernel_sensitivity.md", ("kernel_sensitivity.csv",), (NO_SWARM,)),
)
