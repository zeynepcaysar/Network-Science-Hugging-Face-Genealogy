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


# the four matched base models together: only their rows have this window (all parents, headline fit)
_BASES = {"series": "all", "fit": "headline", "window": "base_25m"}


def _per(name, file, where, column, fmt="g3", op="value", group="pooled"):
    """One slot per version, all three of them in the text."""
    return per_version(name, file, where, column, fmt, op, group=group)


# the pooled four families, all parents: the kernel within age classes, the within-model fit and the fitness reading
_AGE = {"group": "pooled", "series": "all", "fit": "conditioned"}
_FE = {"version": "{v}", "group": "pooled", "series": "all"}
_FITNESS = {"reading": "pooled"}


def _fe_sim(name, rule):
    where = {"version": NO_SWARM, "series": "all", "rule": rule}
    return slot(name, "kernel_fe_sim.csv", where, "fe_beta", op="mean", version=NO_SWARM, group="pooled")


def _rule_count(name, outcome):
    where = {"version": NO_SWARM, "series": "asserted", "name": outcome}
    return slot(name, "numbers_fitness_recovery.csv", where, "value", "count", "sum", NO_SWARM)


def _rho(name, measure):
    where = {"version": NO_SWARM, "set": "headline", "measure": measure}
    return slot(name, "fitness_outside.csv", where, "rho", version=NO_SWARM, group="pooled")


# the aging rows: the headline claim per fit, and the joint fit (the age curve does not vary beta by age bin)
_AGED_FIT = {"version": NO_SWARM, "group": "pooled", "kernel_fit": "joint"}


def _span(name, fit, version):
    where = {"version": version, "family": fit, "series": "headline", "name": "claimed_span"}
    return slot(name, "numbers_aging.csv", where, "value", "text", version=version, group="pooled")


def _curve(version, name, column, fmt="g3", at="0"):
    where = {"group": "pooled", "fit": "joint", "bin": at}
    return _on(version, name, "aging_params_{v}.csv", where, column, fmt)


def _hubs(name, network):
    where = {"version": NO_SWARM, "family": network, "series": "new", "name": "median_overlap"}
    return slot(name, "numbers_hubs.csv", where, "value", version=NO_SWARM, group="pooled")


def _movers(name, network, series, statistic, fmt="g3"):
    where = {"version": NO_SWARM, "family": network, "series": series, "name": statistic}
    return slot(name, "numbers_first_movers.csv", where, "value", fmt, version=NO_SWARM, group="pooled")


def _on(version, name, file, where, column, fmt="g3", group="pooled", op="value"):
    """The one slot of a per_version tuple that stands in the text."""
    return one(per_version(name, file, where, column, fmt, op, group=group), version)


# the growth models, in the order of the two tables of steps eight and nine: (name in a slot, name in the tables of the stages)
_RANDOM, _POP = ("random", "M0"), ("pop", "M1")
_FIT, _AGED_MODEL, _JOINT = ("fit", "M2"), ("aged", "M3"), ("joint", "joint")
_LADDER = (_RANDOM, _POP, ("steep", "M1p"), _FIT, _AGED_MODEL, _JOINT, ("gamma", "gamma"), ("upper", "M1p_upper"))


def _ladder_fails(label, model):
    """The counted statistics that one growth model fails, on each version."""
    return tuple(slot(f"lad_{label}_{v}", "numbers_ladder_table.csv", _number("n_counted_fail", v, "", model), "value", "count",
                      version=v, group="pooled") for v in VERSIONS)


def _test_fails(prefix, label, file, model, **more):
    """The fails of one growth model in a test on unseen data, summed over the rows of its counted statistics, on each version."""
    return tuple(slot(f"{prefix}_{label}_{v}", file, {"version": v, "rung": model, "role": "counted", **more}, "fails", "count",
                      "sum", v) for v in VERSIONS)


def _top10(name, model, column="median"):
    where = {"version": NO_SWARM, "group": "pooled", "rung": model, "statistic": "top10_share"}
    return slot(name, "ladder_table.csv", where, column, version=NO_SWARM, group="pooled")


def _leaf(name, model, column="median"):
    where = {"version": NO_SWARM, "group": "pooled", "rung": model, "statistic": "leaf_share"}
    return slot(name, "ladder_table.csv", where, column, "percent", version=NO_SWARM, group="pooled")


def _check(name, attempt, model, field, fmt="count"):
    """The planted check of the forecast, made on no_swarm."""
    return slot(name, "numbers_forecast_check.csv", _number(field, NO_SWARM, attempt, model), "value", fmt,
                version=NO_SWARM, group=model)


def _alpha(name, source, column):
    return per_version(name, "alpha_diag.csv", {"version": "{v}", "population": "four families pooled", "source": source,
                                                "x_min": "5"}, column, group="pooled")


def _whole_alpha(name, source, **more):
    where = {"quantity": "alpha", "source": source, **more, "population": "whole network", "x_min": "5"}
    return slot(name, "prior_work.csv", where, "value")


def _month_top(name, series, months):
    where = _number(f"month_top10_{months}", NO_SWARM, "pooled", series)
    return slot(name, "numbers_condensation.csv", where, "value", "percent", version=NO_SWARM, group="pooled")


SLOTS = (
    # ------------------------------------------------ the answer in short
    _on(NO_SWARM, "beta", _PARAMS, _POOLED, "beta"),
    slot("aging_called", "numbers_aging_rule.csv", _number("n_nofitness_called"), "value", "count"),
    slot("aging_networks", "numbers_aging_rule.csv", _number("n_nofitness_networks"), "value", "count"),
    slot("fails_least", "numbers_ladder_table.csv", {"name": "n_counted_fail"}, "value", "count", "min"),

    # ------------------------------------------------ step one
    *(slot(f"{name}_{version}", "numbers_condensation.csv", _number(name, version, "pooled", "real"), "value", "count",
           version=version, group="pooled") for version in (NO_SWARM, FULL) for name in ("models", "links")),
    slot("official_no_swarm", "numbers_fitness_outside.csv", _number("n_official_family_nodes", NO_SWARM), "value", "count",
         version=NO_SWARM),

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
    _on(NO_SWARM, "base_beta_min", _PARAMS, _BASES, "beta", op="min", group="bases"),
    _on(NO_SWARM, "base_beta_max", _PARAMS, _BASES, "beta", op="max", group="bases"),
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

    # ------------------------------------------------ step three
    *_per("age_beta", "kernel_age_fits_{v}.csv", _AGE, "beta"),
    _on(NO_SWARM, "age_lo", "kernel_age_fits_{v}.csv", _AGE, "beta_lo"),
    _on(NO_SWARM, "age_hi", "kernel_age_fits_{v}.csv", _AGE, "beta_hi"),
    _on(NO_SWARM, "shuffle_lo", "kernel_age_fits_{v}.csv", _AGE, "null_beta_lo"),
    _on(NO_SWARM, "shuffle_hi", "kernel_age_fits_{v}.csv", _AGE, "null_beta_hi"),
    one(_per("fe", "kernel_fe.csv", _FE, "fe_beta"), NO_SWARM),
    one(_per("fe", "kernel_fe.csv", _FE, "fe_beta"), FULL),
    one(_per("fe", "kernel_fe.csv", _FE, "fe_beta"), COLLAPSED),
    _fe_sim("fe_sim_none", "M1"),
    _fe_sim("fe_sim_fit", "M2"),

    # ------------------------------------------------ step four
    _on(NO_SWARM, "phi", "fitness_{v}.csv", _FITNESS, "phi"),
    slot("phi_limit", "fitness_rule.csv", {"version": NO_SWARM, "threshold": "phi"}, "value", version=NO_SWARM, group="pooled"),
    _on(NO_SWARM, "gain", "fitness_{v}.csv", _FITNESS, "gain"),
    _on(NO_SWARM, "shuffle", "fitness_{v}.csv", _FITNESS, "gain_shuffle_p95"),
    _on(NO_SWARM, "hit_share", "fitness_{v}.csv", _FITNESS, "hit_share", "percent"),
    _rho("rho_downloads", "downloads_per_day"),
    _rho("rho_size", "log_params"),
    _rho("rho_official", "official"),
    _rule_count("rule_right", "n_passed"),
    _rule_count("rule_undetermined", "n_undetermined"),

    # ------------------------------------------------ step five
    _span("span_joint_no_swarm", "joint", NO_SWARM),
    _span("span_fixed_full", "beta1", FULL),
    _span("span_fixed_no_swarm", "beta1", NO_SWARM),
    _curve(NO_SWARM, "aging_beta", "beta"),
    slot("value_sixty", "aging_params_no_swarm.csv", {"group": "pooled", "fit": "joint", "bin": "6"}, "value",
         version=NO_SWARM, group="pooled"),
    slot("value_two_years", "aging_params_no_swarm.csv", {"group": "pooled", "fit": "joint", "bin": "11"}, "value",
         version=NO_SWARM, group="pooled"),
    slot("month_shift", "numbers_aging_month_bias.csv",
         {"stage": "aging_month_bias", "series": "headline", "name": "max_abs_shift"}, "value", "percent", "max"),
    slot("tol_checks", "numbers_aging_recovery.csv", _number("n_tol_checks"), "value", "count"),
    slot("tol_misses", "numbers_aging_recovery.csv", _number("n_tol_misses"), "value", "count"),
    _curve(NO_SWARM, "hit_share_aging", "hit_share", "percent"),
    _curve(FULL, "hit_share_aging", "hit_share", "percent"),

    # ------------------------------------------------ step six
    slot("nofit_undetermined", "numbers_aging_rule.csv", _number("n_nofitness_undetermined"), "value", "count"),
    slot("nets_per_version", "numbers_aging_rule.csv", _number("n_networks", NO_SWARM, "pop_aging"), "value", "count",
         version=NO_SWARM),
    *(slot(f"called_{version}", "numbers_aging_rule.csv", _number("n_called_fitness", version, "pop_aging"), "value", "count",
           version=version, group="pooled") for version in VERSIONS),
    slot("aged_phi", "aging_fitness.csv", _AGED_FIT, "phi", version=NO_SWARM, group="pooled"),
    slot("aged_phi_null", "aging_fitness.csv", _AGED_FIT, "phi_null_max", version=NO_SWARM, group="pooled"),
    slot("sim_phi", "aging_rule.csv", {"version": NO_SWARM, "cell": "pop_aging"}, "phi", op="mean", version=NO_SWARM,
         group="pooled"),
    slot("beta_miss", "numbers_aging_beta.csv", _number("n_miss"), "value", "count"),
    slot("beta_compare", "numbers_aging_beta.csv", _number("n_comparisons"), "value", "count"),

    # ------------------------------------------------ step seven
    _hubs("overlap_real", "real"),
    _hubs("overlap_pop", "M1"),
    _hubs("overlap_fit", "gamma"),
    _movers("young_real", "real", "90d", "young_share_recent", "percent"),
    _movers("young_pop", "M1", "90d", "young_share_recent", "percent"),
    _movers("month_rho", "real", "", "spearman_final_children"),
    _movers("month_rho_pop", "M1", "", "spearman_final_children"),
    slot("unsloth_share", "numbers_unsloth.csv", _number("unsloth_share", FULL), "value", "percent", version=FULL),
    slot("top_both", "numbers_unsloth.csv", _number("top20_in_both"), "value", "count"),
    slot("top_only_full", "numbers_unsloth.csv", _number("top20_only_full"), "value", "count"),
    slot("top_only_quant", "numbers_unsloth.csv", _number("top20_only_quant_collapsed"), "value", "count"),

    # ------------------------------------------------ step eight
    *(entry for model in _LADDER for entry in _ladder_fails(*model)),
    _top10("top_real", "M1", "real"),
    _top10("top_random", "M0"),
    _top10("top_gamma", "gamma"),
    _top10("top_pop", "M1"),
    _leaf("leaf_real", "M1", "real"),
    _leaf("leaf_pop", "M1"),
    _leaf("leaf_random", "M0"),
    _leaf("leaf_gamma", "gamma"),
    *(slot(f"wins_{v}", "numbers_ladder_table.csv", _number("wins_joint", v, "", "verdict"), "value", "count", version=v,
           group="pooled") for v in VERSIONS),
    _check("planted_a", "attempt 1", "M3", "planted_a", "g3"),
    slot("redraw", "numbers_ladder_table.csv", _number("keeps_enough_wins", NO_SWARM, "", "resampling"), "value", "percent",
         version=NO_SWARM, group="pooled"),
    *(slot(f"before_{v}", "before_correction.csv", {"table": "ladder_table", "version": v, "rung": "M1"}, "fails", "count", "sum",
           v, "pooled") for v in VERSIONS),

    # ------------------------------------------------ step nine
    *(entry for label, model in (_RANDOM, _POP, _FIT, _AGED_MODEL, _JOINT)
      for entry in _test_fails("out", label, "family_holdout.csv", model)),
    *(entry for label, model in (_RANDOM, _POP, _JOINT)
      for entry in _test_fails("ahead", label, "forecast.csv", model, status="scored")),
    _check("check_limit", "attempt 1", "M2", "limit"),
    _check("check_trials", "attempt 1", "M2", "trials"),
    _check("check_fit_first", "attempt 1", "M2", "fails"),
    _check("check_aged_first", "attempt 1", "M3", "fails"),
    _check("check_fit_second", "attempt 2", "M2", "fails"),
    _check("check_aged_second", "attempt 2", "M3", "fails"),
    _check("check_joint", "attempt 1", "joint", "fails"),
    _check("check_pop", "attempt 1", "M1", "fails"),

    # ------------------------------------------------ step ten
    slot("fit_label", "numbers_prior_work.csv", _number("fit_label"), "value", "text"),
    *_alpha("alpha", "real", "alpha"),
    *_alpha("alpha_lo", "M1, measured a", "lo"),
    *_alpha("alpha_hi", "M1, measured a", "hi"),
    _whole_alpha("alpha_whole", "this study", version=FULL),
    _whole_alpha("alpha_wei", "Wei et al. 2026"),
    _month_top("month_top_first", "real", "first12"),
    _month_top("month_top_last", "real", "last12"),

    # ------------------------------------------------ limits and how it was run
    _curve(COLLAPSED, "hit_share_aging", "hit_share", "percent"),
    slot("hours_all", "rq2lib/steps.py", {}, "total_minutes", "hours", "steps"),
    slot("hours_kept", "rq2lib/steps.py", {}, "total_minutes_without_kept", "hours", "steps"),
)

QUOTES = (   # history and counts that stand only in a committed note
    Quote("rule_one", "fitness_recovery.md", "labelled 46 of 50"),
    Quote("rule_two", "fitness_recovery.md", "labelled 47 of 50"),
    # the claimed bins whose claim rests on the point value: their count stands only in the note of the aging stage
    Quote("upper_not_below", "aging.md", "In 4 claimed bins"),
    # what the fit of a gave on planted networks stands only in the note of the ladder
    Quote("offset_back", "ladder_table.md", "gave 0.0187 on average"),
)

FIXED_TERMS = (
    ("Llama-3.1-8B", "model name"),
    ("Mistral-7B", "model name"),
    ("Qwen2.5-7B", "model name"),
    ("Gemma-2-9B", "model name"),
    ("95%", "the level of the intervals, a setting of the method"),
    ("0.05", "the level of the tests, a setting of the method"),
    ("July 2023", "the start of the counting window, a setting of the method"),
    ("October 2026", "the end of the counting window, a setting of the method"),
    ("25 months", "the length of the window of a base model, a setting of the method"),
    ("llama_3_1_8B", "a model name that the first size rule misread"),
    ("Llama 3.1", "model name"),
    ("1.8 billion", "the size that the first rule read from that name"),
    ("30 days", "an edge of the age bins"),
    ("365 days", "an edge of the age bins"),
    ("May 2026", "the month of the hold-out cut, a setting of the method"),
    ("200 shuffles", "a setting of the hold-out test"),
    ("10 children", "the count from which eta is given per model, a setting of the method"),
    ("12 age bins", "the number of steps of the age curve, a setting of the method"),
    ("30 to 60 days", "the reference age bin, a setting of the method"),
    ("20 of each kind", "the number of simulated networks per kind, a setting of the method"),
    ("60 to 90 days", "an age bin of the curve"),
    ("730 days", "the start of the oldest age bin"),
    ("13 December", "the day the pass rule of the aging check was changed"),
    ("M0", "the name of a simulated network in a figure"),
    ("M1", "the name of a simulated network in a figure"),
    ("M2_measured", "the name of a simulated network in a figure"),
    ("top 20", "the length of the monthly list, a setting of the method"),
    ("12 months", "the length of the compared period, a setting of the method"),
    ("90 days", "the age limit of a young model, a setting of the method"),
    ("Llama 3", "model name"),
    ("Qwen 2", "model name"),
    ("Qwen 2.5", "model name"),
    ("M2", "the name of a growth model"),
    ("M3", "the name of a growth model"),
    ("100 networks", "the number of simulated networks per growth model, a setting of the method"),
    ("20 comparisons", "four families times five statistics, a setting of the test"),
    ("1 November 2025", "the cutoff of the forecast, fixed before any forecast was run"),
    ("5 children", "the number of children from which the tail is fitted, a setting of the method"),
    ("in 2024", "the first year of the monthly shares"),
    ("10 December", "the day two real shares were printed by accident, a date of the history of the project"),
    ("rq2_growth", "the name of the folder of this analysis"),
    ("md5", "the name of the checksum of the frozen files"),
)

_SHORT, _TWO = "The answer in short", "Step two"
_ONE, _THREE, _FOUR = "Step one", "Step three", "Step four"
_FIVE, _SIX, _SEVEN = "Step five", "Step six", "Step seven"
_EIGHT, _NINE, _TEN = "Step eight", "Step nine", "Step ten"

CLAIMS = (
    Claim("S1", "Popularity is needed to explain the growth among the growth models we tested, and it is not enough: no model "
                "reproduces the network.", _SHORT, "ladder_table.md", ("numbers_ladder_table.csv",), VERSIONS),
    Claim("S2", "The fitness rule reads fitness in the real network and also in simulated networks that age and have no fitness, "
                "so fitness and aging cannot be separated.", _SHORT, "aging_rule.md",
          ("fitness_{v}.csv", "numbers_aging_rule.csv"), VERSIONS),
    Claim("S3", "The chance of a new child grows about in proportion to the children a model already has.", _SHORT,
          "kernel_families_pi_k.png", ("params_{v}.csv",), VERSIONS),
    Claim("D1", "The three versions of the frozen network are counted by the same rules.", _ONE, "condensation.md",
          ("numbers_condensation.csv",), VERSIONS),
    Claim("D2", "The official parents come from a fixed list that rests on the uploader alone.", _ONE, "pilot_qwen.md",
          ("numbers_fitness_outside.csv",), (NO_SWARM,)),
    Claim("K1", "Below the cut, the pooled kernel is consistent with growth in proportion, and so is every family but one on one "
                "version.", _TWO, "kernel_families_pi_k.png", ("params_{v}.csv",), VERSIONS),
    Claim("K2", "A fit with the degrees of the start of each month would have read as more than proportional.", _TWO,
          "kernel_sensitivity_start_of_month.png", ("kernel_sensitivity.csv",), (NO_SWARM,)),
    Claim("K3", "The estimator finds planted values again on simulated networks in which every child chooses on its own.", _TWO,
          "kernel_recovery.md", ("numbers_kernel_recovery.csv",), VERSIONS),
    Claim("K4", "Official parents have a weaker kernel than community parents.", _TWO, "kernel_official_pi_k.png",
          ("kernel_official_{v}.csv", "kernel_official_tests.csv"), VERSIONS),
    Claim("K5", "The intervals of the matched base models are wide, and a difference between their exponents is found only where "
                "quantised copies are merged.", _TWO, "kernel_families_bases.png", ("params_{v}.csv", "kernel_families_tests.csv"), VERSIONS),
    Claim("K6", "The low exponent of the pilot came from thin classes.", _TWO, "pilot_qwen_pi_k.png",
          ("numbers_pilot_qwen.csv", "pilot_qwen_bins.csv", "params_{v}.csv"), (FULL,)),
    Claim("K7", "With every degree in the fit, the pooled kernel is weaker than proportional on two versions.", _TWO,
          "kernel_families.md", ("params_{v}.csv",), VERSIONS),
    Claim("K8", "The fitted curve does not match the step from one child to two, and that step depends on how copies are counted.",
          _TWO, "kernel_families_pi_k.png", ("kernel_families_bins_{v}.csv",), VERSIONS),
    Claim("K9", "Without merge models among the new children the pooled exponent is somewhat higher.", _TWO,
          "kernel_sensitivity.md", ("kernel_sensitivity.csv",), (NO_SWARM,)),
    Claim("A1", "The kernel still rises when only models of the same age are compared.", _THREE, "kernel_age_pi_k.png",
          ("kernel_age_fits_{v}.csv",), VERSIONS),
    Claim("A2", "The within-model value of the real network is above that of simulated networks without fitness.", _THREE,
          "kernel_fe_beta.png", ("kernel_fe.csv", "kernel_fe_sim.csv"), VERSIONS),
    Claim("F1", "The fitness rule reads popularity and fitness in the real network on every version.", _FOUR,
          "fitness_holdout.png", ("fitness_{v}.csv",), VERSIONS),
    Claim("F2", "The fitness rule failed twice on simulated networks before the version that passed.", _FOUR,
          "fitness_recovery.md", ("numbers_fitness_recovery.csv",), (NO_SWARM,)),
    Claim("F3", "Models with a higher fitness value have more downloads and are smaller.", _FOUR,
          "fitness_outside_forest.png", ("fitness_outside.csv",), (NO_SWARM,)),
    Claim("G1", "With a free exponent, the rate at which an older model gains children falls with age faster than in networks "
                "without aging.", _FIVE, "aging_curve.png", ("numbers_aging.csv", "aging_params_{v}.csv"), VERSIONS),
    Claim("G2", "The check of the aging method passed only after a change of its pass rule and with finer time steps.", _FIVE,
          "aging_recovery.md", ("numbers_aging_recovery.csv",), VERSIONS),
    Claim("H1", "The fitness rule reads fitness in simulated networks that age and have no fitness.", _SIX, "aging_rule.md",
          ("numbers_aging_rule.csv", "aging_rule.csv"), VERSIONS),
    Claim("H2", "With age in the kernel, the real network still scatters more than simulated networks without fitness.", _SIX,
          "aging.md", ("aging_fitness.csv",), VERSIONS),
    Claim("U1", "The monthly list of hubs changes faster than popularity alone gives and more slowly than fitness alone gives.",
          _SEVEN, "hub_turnover.png", ("numbers_hubs.csv",), VERSIONS),
    Claim("U2", "Recently uploaded models get more of the new children than popularity alone gives.", _SEVEN, "hub_young.png",
          ("numbers_first_movers.csv",), VERSIONS),
    Claim("U3", "Merging quantised copies changes the list of the largest hubs only in part.", _SEVEN, "unsloth_top20.png",
          ("numbers_unsloth.csv",), VERSIONS),
    Claim("U4", "No shift around the two releases is claimed on the headline version.", _SEVEN, "releases.png",
          ("numbers_releases.csv",), (NO_SWARM,)),
    Claim("B1", "Growth models without popularity fail every statistic and grow almost no hubs, popularity alone fails every "
                "statistic too, and no growth model passes them all.", _EIGHT, "ladder_stats.png",
          ("ladder_table.csv", "numbers_ladder_table.csv"), VERSIONS),
    Claim("B2", "The joint fit comes closer to the real network than popularity, fitness and aging, a weak result on the headline "
                "version.", _EIGHT, "ladder_table.md", ("numbers_ladder_table.csv",), VERSIONS),
    Claim("B3", "Two errors found after the first score were corrected, the order of ties was changed, and the old values are kept.", _EIGHT,
          "ladder_table.md", ("before_correction.csv",), VERSIONS),
    Claim("T1", "With one family left out, popularity and fitness fails fewest, and no growth model passes everything.", _NINE,
          "family_holdout.png", ("family_holdout.csv",), VERSIONS),
    Claim("T2", "No growth model with a forecast passes every statistic on the links after the cutoff.", _NINE, "forecast.png",
          ("forecast.csv",), VERSIONS),
    Claim("T3", "The two growth models with fitness did not pass the check that a forecast needs.", _NINE, "forecast_check.md",
          ("numbers_forecast_check.csv",), (NO_SWARM,)),
    Claim("E1", "Popularity alone already gives tail exponents near the real ones, so the exponent says little.", _TEN,
          "alpha_diag.png", ("alpha_diag.csv", "prior_work.csv"), VERSIONS),
    Claim("E2", "In the real network the share of a month's links that goes to its largest hubs falls.", _TEN, "condensation.png",
          ("numbers_condensation.csv",), VERSIONS),
)
