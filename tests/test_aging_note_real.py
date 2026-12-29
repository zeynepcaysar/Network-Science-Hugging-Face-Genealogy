"""Checks of the committed aging note and of the stamps that tie it to the aging parameter files (marked `data`; AGE-01; D-15), plan 07-13.

The note itself is tested on hand-made files in tests/test_aging_note.py. This module reads what was committed (results/rq2/ at HEAD, as git
blobs, so a local rerun stays invisible until it is committed): the aging_point_id of every consumer of the aging parameter files equals the
point_id of the rows of the fit it used (the mapping is written out here, so a consumer that read another fit, or an older file, fails),
the committed note holds the held-out declaration word for word, and no committed numbers file of an aging stage holds a held-out name.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_note_real.py -m data -q -rs
"""
import csv
import re
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
# which fit of aging_params_{version}.csv each consumer was grown or fitted from (written out, not read from the stages)
FIT_OF_RECOVERY_SETTING = {"step_beta1": "beta1", "step_joint": "joint"}
FIT_OF_BETA_CANDIDATE = {"M3": "beta1", "joint": "joint", "joint_spread": "joint"}
FIT_OF_RULE_CELL = {"pop_aging": "joint", "pop_fitness_aging": "beta1"}  # aging_rule.csv: the kernel row each cell is grown from
FIT_OF_RELEASES = "joint"   # release_shares.csv: the release shares are read under the joint fit


@lru_cache(maxsize=None)
def blob(name, ref="HEAD"):
    """Bytes of results/rq2/<name> at a commit (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame(name):
    return pd.read_csv(BytesIO(blob(name)), dtype=str, keep_default_na=False, encoding="utf-8")


def expected_ids(tmp_path):
    """{(version, fit): point_id} of the committed aging parameter files."""
    from rq2lib import aging_params
    ids = {}
    for version in VERSIONS:
        path = tmp_path / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"aging_params_{version}.csv"))
        rows = aging_params.read_aging_params(version, path)
        for fit in ("joint", "beta1"):
            ids[(version, fit)] = aging_params.point_id(aging_params.fit_rows(rows, fit))
    return ids


def test_point_ids_match_consumers(tmp_path):
    """The aging_point_id of the step rows of aging_recovery.csv, of aging_fitness.csv, aging_rule.csv, aging_beta.csv and release_shares.csv is the point_id of the committed rows of the fit that consumer used."""
    ids = expected_ids(tmp_path)
    assert len(set(ids.values())) == 6  # the six (version, fit) points differ, so a mix-up cannot pass
    recovery = frame("aging_recovery.csv")
    step = recovery[recovery["setting"].isin(FIT_OF_RECOVERY_SETTING)]
    assert len(step)
    for (version, setting), part in step.groupby(["version", "setting"]):
        assert set(part["aging_point_id"]) == {ids[(version, FIT_OF_RECOVERY_SETTING[setting])]}, (version, setting)
    fitness = frame("aging_fitness.csv")
    for (version, fit), part in fitness.groupby(["version", "kernel_fit"]):
        assert set(part["aging_point_id"]) == {ids[(version, fit)]}, (version, fit)
    rule = frame("aging_rule.csv")
    for (version, cell), part in rule.groupby(["version", "cell"]):
        assert set(part["aging_point_id"]) == {ids[(version, FIT_OF_RULE_CELL[cell])]}, (version, cell)
    beta = frame("aging_beta.csv")
    for (version, candidate), part in beta.groupby(["version", "candidate"]):
        assert set(part["aging_point_id"]) == {ids[(version, FIT_OF_BETA_CANDIDATE[candidate])]}, (version, candidate)
    releases = frame("release_shares.csv")
    for version, part in releases.groupby("version"):
        assert set(part["aging_point_id"]) == {ids[(version, FIT_OF_RELEASES)]}, version


def test_note_declares_held_out():
    """The committed note holds the held-out declaration word for word, in the section of that name."""
    from rq2lib import heldout
    text = blob("aging.md").decode("utf-8")
    assert heldout.HELD_OUT_DECLARATION in text
    section = text.split("## Held-out data\n", 1)[1].split("\n## ", 1)[0]
    assert heldout.HELD_OUT_DECLARATION in section


def test_no_held_out_name_in_numbers():
    """No committed numbers_aging*.csv holds a name that heldout.FORBIDDEN_NAMES covers (a substring match on the lower-cased name)."""
    from rq2lib import heldout
    listing = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "results/rq2/"], capture_output=True, text=True, cwd=ROOT).stdout.split()
    names = sorted(Path(p).name for p in listing if Path(p).name.startswith("numbers_aging") and p.endswith(".csv"))
    assert len(names) >= 6, names  # aging, aging_recovery, aging_spread, aging_rule, aging_beta, aging_groups (and aging_checks when it was run)
    for name in names:
        for row in csv.DictReader(blob(name).decode("utf-8").splitlines()):
            low = row["name"].lower()
            assert not any(part in low for part in heldout.FORBIDDEN_NAMES), f"{name}: {row['name']}"


def test_note_renders_the_committed_bytes(tmp_path):
    """The note code on the committed input tables gives the committed aging.md byte for byte, so a wording fix that is conditional on
    a result cannot change a sentence of the committed outcome (review fixes WR-01, WR-02 and WR-08)."""
    from rq2lib import aging_note, heldout
    names = list(aging_note.INPUTS)
    listing = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "results/rq2/"], capture_output=True, text=True, cwd=ROOT).stdout.split()
    if "results/rq2/" + aging_note.CHECK_INPUTS[0] in listing:
        names += list(aging_note.CHECK_INPUTS)
    for name in names:
        (tmp_path / name).write_bytes(blob(name))
    text, _ = aging_note.render(tmp_path, heldout.HELD_OUT_DECLARATION)
    assert text.encode("utf-8") == blob("aging.md")


# ================================================================ plan 07-25: the note follows the committed recovery run and its month-factor numbers
STEP_SETTINGS = ("step_beta1", "step_joint")  # the settings of the recovery check that grow networks from the step curve
FITS = (("joint", "joint fit"), ("beta1", "beta = 1 fit"))
OPTION_LABELS = re.compile(r"\b(?:A2|B2|C2|W1|W4)\b|decision B")
RECOVERY_HEADING = "Recovery of planted curves, judged against the estimator's value without noise"  # the section on the synthetic networks


def one_value(numbers, version, family, name, series=""):
    """The one value of a numbers row as a float; the assert names the row when it is missing or doubled."""
    part = numbers[(numbers["version"] == version) & (numbers["family"] == family) & (numbers["name"] == name) & (numbers["series"] == series)]
    assert len(part) == 1, (version, family, series, name, len(part))
    return float(part["value"].iloc[0])


def section_of(text, heading):
    """The body of the section with this heading, up to the next section."""
    assert f"\n## {heading}\n" in text, heading
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def paragraph_with(part, phrase):
    found = [p for p in part.split("\n\n") if phrase in p]
    assert len(found) == 1, (phrase, len(found))
    return found[0]


def committed_note_and_numbers():
    recovery, month_bias = frame("numbers_aging_recovery.csv"), frame("numbers_aging_month_bias.csv")
    assert len(recovery) > 0 and len(month_bias) > 0  # the rows the note is checked against exist before anything is compared
    return blob("aging.md").decode("utf-8"), recovery, month_bias


def test_first_section_follows_recovery_real():
    """The first sentences of the note say what passed, from the committed recovery numbers: all 36 setting-and-seed groups, on networks grown
    at 1/32 of the default step, judged against the value the estimator returns without noise and not against the planted bin average, and
    that this does not show that the real curve is right; the section is headed by what was judged; no sentence of the failed first run."""
    note, recovery, _ = committed_note_and_numbers()
    assert one_value(recovery, "", "", "stage_passes") == 1
    n_checks, n_passed = one_value(recovery, "", "", "n_checks"), one_value(recovery, "", "", "n_checks_passed")
    assert n_checks == n_passed == 36
    divisor = round(one_value(recovery, "", "", "default_step") / one_value(recovery, "", "", "recovery_step"))
    assert divisor == 32
    first = note.split("## What was found\n\n", 1)[1].split("\n\n", 1)[0]
    assert first.startswith(f"The test on synthetic data passed in all {int(n_checks)} setting-and-seed groups, on networks grown at 1/{divisor} of "
                            "the simulator's default step and judged against the value the estimator returns on the planted curve without noise, "
                            "not against the planted bin average. It does not show that the real curve is right or that the planted bin averages "
                            "came back.")
    assert "its checks" not in first
    proof = section_of(note, RECOVERY_HEADING)
    assert f"In all, {int(n_passed)} of {int(n_checks)} groups passed. The shape parameters and the step curve passed with no more misses than chance allows." in proof
    assert "did not come back" not in note and "The test on synthetic data failed" not in note and "Halving" not in note
    assert "## Proof on synthetic data" not in note


def test_step_choice_sentence_real():
    """The note says once, in the section on the synthetic networks, who chose 1/32 and when and that the pass rule was fixed before the probe;
    it gives no number of the probe and does not say that the probe showed that the step would pass."""
    note, recovery, _ = committed_note_and_numbers()
    divisor = round(one_value(recovery, "", "", "default_step") / one_value(recovery, "", "", "recovery_step"))
    sentence = (f"The owner chose 1/{divisor} of the default step on 19 Dec 2026, after a probe of coarser steps suggested that they would probably "
                "leave too much of the in-batch lag for the check to pass; the pass rule had been fixed on 13 Dec 2026, before the probe.")
    assert note.count(sentence) == 1 and note.count("probe") == 2 and sentence in section_of(note, RECOVERY_HEADING).split("\n\n")
    assert not re.search(r"probe[^.;]*(showed|found|measured|\d+(?:\.\d+)?%)", note)


def test_note_states_b_real():
    """The month-factor paragraph holds, per version, the range of target over bin average minus one in the three youngest bins over both step
    settings (numbers_aging_recovery.csv) and, per version and fit, the shifts of a per-day refit in percent (numbers_aging_month_bias.csv)."""
    note, recovery, month_bias = committed_note_and_numbers()
    assert one_value(month_bias, "", "", "n_young_bins") == 3
    para = paragraph_with(section_of(note, RECOVERY_HEADING), "month-factor bias")
    ranges = []
    for version in VERSIONS:
        values = [one_value(recovery, version, "pooled", f"bin{b}_target_vs_average", s) for s in STEP_SETTINGS for b in range(3)]
        assert len(values) == 6
        ranges.append(f"{version} {min(values):.1%} to {max(values):.1%}")
    assert "(target over bin average minus one, over both step settings; in wide bins the shape of the curve, which a step model does not reproduce, contributes too): " + "; ".join(ranges) + "." in para
    parts = []
    for version in VERSIONS:
        for fit, words in FITS:
            young, anywhere, share = (one_value(month_bias, version, fit, name, "headline")
                                      for name in ("max_abs_shift_young", "max_abs_shift", "max_shift_over_half_width"))
            parts.append(f"{version}, {words}: the three youngest bins by at most {young:.1%}, any bin by at most {anywhere:.1%}, at most "
                         f"{share:.1%} of the half-width of the 95% interval")
    assert "a refit with one factor per UTC day moves the headline curve by: " + "; ".join(parts) + ". The committed curve is the month-factor fit and is not refitted." in para
    assert "A step bin is judged against that value, not against the bin average." in para
    assert "numbers_aging_month_bias.csv" in note.rsplit("Generated by", 1)[1]


def word_for(default, recovery):
    """smaller, larger or about the same for the absolute errors, equal when they agree to three significant digits; written here."""
    d, r = abs(float(default)), abs(float(recovery))
    if format(d, ".3g") == format(r, ".3g"):
        return "about the same"
    return "smaller" if r < d else "larger"


def test_step_paragraph_real():
    """The paragraph on what Phase 8 reads is built here from the committed recovery files: the size of the youngest-bin shift at the default
    step (bins 0 and 1, a range over the versions and the two step settings), both steps in the format of the caveat sentences (1.95313e-05),
    the three pairs of no_swarm errors with the words they give, and nu with no direction: smaller on no_swarm, larger on average over the
    versions (0.00599 and 0.00766), the difference within the spread of the error of nu between the calibration seeds."""
    note, recovery, _ = committed_note_and_numbers()
    default, step = one_value(recovery, "", "", "default_step"), one_value(recovery, "", "", "recovery_step")
    assert step < default and round(default / step) == 32
    ends = lambda b: [one_value(recovery, v, "pooled", f"bin{b}_default_rel_error", s) for v in VERSIONS for s in STEP_SETTINGS]
    span = lambda values: f"{100 * min(values):.1f}% to {100 * max(values):.1f}%"
    assert all(len(ends(b)) == 6 for b in (0, 1))
    pairs = []
    for setting, names in (("step_beta1", ("bin_default_abs_error", "bin_recovery_abs_error")), ("power_nu1", ("bin_default_abs_error", "bin_recovery_abs_error"))):
        pairs.append([one_value(recovery, "no_swarm", "pooled", name, setting) for name in names])
    (a, b), (c, d) = [[format(abs(x), ".3g") for x in pair] for pair in pairs]
    words = [word_for(*pair) for pair in pairs]
    nu = {v: tuple(abs(one_value(recovery, v, "pooled", name, "power_nu1")) for name in ("nu_default_error", "nu_recovery_error")) for v in VERSIONS}
    nu_default, nu_recovery = (sum(nu[v][i] for v in VERSIONS) / len(VERSIONS) for i in (0, 1))
    table = frame("aging_recovery.csv")
    calibration = table[(table["quantity"] == "nu") & (table["role"] == "calibration")]
    spread = [float(((calibration[calibration["version"] == v]["estimate"].astype(float) - calibration[calibration["version"] == v]["planted"].astype(float))
                     .std(ddof=1))) for v in VERSIONS]
    assert (f"{nu_default:.3g}", f"{nu_recovery:.3g}") == ("0.00599", "0.00766") and abs(nu_recovery - nu_default) < min(spread)
    assert nu["no_swarm"][1] < nu["no_swarm"][0] and nu_recovery > nu_default  # smaller on no_swarm, larger on average
    nu_sentence = (f"For nu (absolute value) the error is about the same at the two steps, with no direction that three seeds can show: on no_swarm it was "
                   f"{nu['no_swarm'][0]:.3g} at the default step and {nu['no_swarm'][1]:.3g} at the recovery step, which is {word_for(*nu['no_swarm'])}; "
                   f"averaged over {', '.join(VERSIONS[:-1])} and {VERSIONS[-1]} it was {nu_default:.3g} and {nu_recovery:.3g}, which is "
                   f"{word_for(nu_default, nu_recovery)}, and the difference of {abs(nu_recovery - nu_default):.3g} is within the spread between seeds "
                   f"(the standard deviation of the error of nu over the calibration seeds is {min(spread):.3g} to {max(spread):.3g}).")
    expected = ("A network grown from the step curve at the default step ages differently from the curve, mostly in the youngest bins: against the "
                "value the estimator returns on the planted curve without noise, the mean relative error of the step value is "
                f"{span(ends(0))} in age bin 0 and {span(ends(1))} in age bin 1, over {', '.join(VERSIONS[:-1])} and {VERSIONS[-1]} and the settings "
                f"step_beta1 and step_joint. The simulator reads a model's age at the first second of a batch. The recovery check grows its networks "
                f"at a step of {step:g} (the default step {default:g} divided by {round(default / step)}) and grows comparison networks at the "
                f"default step. On no_swarm, with three seeds, the mean absolute error of the step values was {a} at the default step and {b} at "
                f"the recovery step, which is {words[0]}. For the power-law bins it was {c} and {d}, which is {words[1]}. {nu_sentence}")
    para = paragraph_with(section_of(note, "What Phase 8 reads"), "The recovery check grows its networks")
    assert expected in para
    assert (span(ends(0)), span(ends(1))) == ("-16.0% to -10.2%", "5.1% to 13.6%") and f"{step:g}" == "1.95313e-05"
    assert "slightly" not in note and "and a comparison at the default step" not in note
    for old in ("Halving the step", "reduces the error and does not remove it", "half the step"):
        assert old not in note


def test_note_states_pass_rule_real():
    """The pass-rule paragraph holds the committed bounds, check and miss counts, the probabilities and the correlation of the recovery numbers,
    its pass and fail words follow stage_passes and old_target_passes, and it has no 0.95 and no option label."""
    note, recovery, _ = committed_note_and_numbers()
    value = lambda name: one_value(recovery, "", "", name)
    para = paragraph_with(section_of(note, RECOVERY_HEADING), "The pass rule of this check was changed")
    passed = "passed" if value("stage_passes") == 1 else "failed"
    old_word = "passes" if value("old_target_passes") == 1 else "fails"
    assert (passed, old_word) == ("passed", "fails")  # the committed run: the stage passed, the old target does not
    assert ("The pass rule of this check was changed after the first recovery run failed (the owner's decision of 13 Dec 2026). That run asked every "
            "tau, nu and beta to lie inside its interval and its tolerance, every bin inside its tolerance, and at most one bin per setting and seed "
            f"outside its interval. For this run's {int(value('n_tol_checks'))} tolerance checks an unbiased estimate would pass the tolerance part of "
            f"that rule alone with probability about {value('p_old_rule_tol_part'):.1%}; the first run had its own number of checks, and "
            "aging_recovery.md gives the figure for them. The check now asks for") in para
    assert "which is why the rule was changed" not in para and "324" not in para
    assert (f"at most {int(value('tol_miss_bound'))} of the {int(value('n_tol_checks'))} tolerance checks missed and at most "
            f"{int(value('interval_miss_bound'))} of the {int(value('n_interval_checks'))} interval checks missed") in para
    assert f"passes this rule with probability about {value('p_pass_unbiased'):.1%}, a figure the owner accepted before this run" in para
    assert "we treat the checks as independent" in para and f"had a mean correlation of {format(value('mean_error_corr'), '.3g')}" in para
    assert (f"In this run {int(value('n_bias_flags'))} of {int(value('n_asserted'))} asserted quantities were flagged by the guard, "
            f"{int(value('n_tol_misses'))} tolerance misses and {int(value('n_interval_misses'))} interval misses were counted, so the stage "
            f"{passed}. With the planted bin average as the target, the same rule gives {int(value('n_bias_flags_bin_average'))} flags and {old_word}.") in para
    assert "0.95" not in para and not OPTION_LABELS.search(note)
