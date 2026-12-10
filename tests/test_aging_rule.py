"""Tests of the decision rule on networks that age (AGE-01; D-06), plan 07-07: the verdict module first, the stage after it.

The first block pins the verdict before any network is labelled: the agreed sentence, the trigger (a no-fitness network labelled M2 or
fitness_only, on any version; undetermined does not trigger) and the counts-only text of the case that is not triggered. They are
written independently of rq2lib/aging_verdict.py and were committed before the first label existed.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_rule.py
"""
import re
import string

import pytest

# written independently of the module under test (D-06, user, 2026-12-10)
AGREED_SENTENCE = "popularity, plus fitness or aging that we cannot separate"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
NO_FITNESS = "pop_aging"
WITH_FITNESS = "pop_fitness_aging"


def rows_for(labels_no_fitness, labels_fitness=None):
    """Hand rows (version, cell, seed, label): the labels of the no-fitness networks of each version, then those with fitness."""
    rows = []
    for version in VERSIONS:
        for i, label in enumerate(labels_no_fitness[version]):
            rows.append({"version": version, "cell": NO_FITNESS, "seed": 401 + i, "label": label})
        for i, label in enumerate((labels_fitness or {}).get(version, ())):
            rows.append({"version": version, "cell": WITH_FITNESS, "seed": 401 + i, "label": label})
    return rows


def ten(label, **replace):
    """Ten labels of one cell, all `label`, with some positions replaced ({position: label})."""
    out = [label] * 10
    for position, other in replace.items():
        out[int(position.lstrip("p"))] = other
    return out


# ---------------------------------------------------------------- the verdict (before any label)
def test_sentence_is_the_agreed_one():
    """SENTENCE equals the sentence the user fixed, character for character, in the module's own spelling (aging)."""
    from rq2lib import aging_verdict
    assert aging_verdict.SENTENCE == AGREED_SENTENCE


def test_trigger_labels():
    """CALLED_FITNESS is exactly M2 and fitness_only, both are labels of the rule, and undetermined is not one of them."""
    from rq2lib import aging_verdict, fitness_rule
    assert aging_verdict.CALLED_FITNESS == ("M2", "fitness_only")
    assert set(aging_verdict.CALLED_FITNESS) <= set(fitness_rule.LABELS.values())
    assert fitness_rule.UNDETERMINED not in aging_verdict.CALLED_FITNESS
    assert aging_verdict.NO_FITNESS_CELL == NO_FITNESS
    assert aging_verdict.CELLS == (NO_FITNESS, WITH_FITNESS)


def test_one_network_triggers():
    """Thirty no-fitness rows of which one, on quant_collapsed, is M2: triggered for the whole finding."""
    from rq2lib import aging_verdict
    rows = rows_for({"full": ten("M1"), "no_swarm": ten("M1"), "quant_collapsed": ten("M1", p3="M2")})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is True
    assert (result["n_called"], result["n_networks"], result["n_undetermined"]) == (1, 30, 0)
    assert aging_verdict.finding(result) == AGREED_SENTENCE
    only = rows_for({"full": ten("M1", p0="fitness_only"), "no_swarm": ten("M0"), "quant_collapsed": ten("M0")})
    assert aging_verdict.verdict(only)["triggered"] is True  # fitness_only triggers as well, on any version


def test_undetermined_does_not_trigger():
    """Undetermined rows are counted and the verdict is not triggered; M0 and M1 do not trigger either."""
    from rq2lib import aging_verdict
    rows = rows_for({"full": ten("undetermined", p1="M0"), "no_swarm": ten("M1", p0="undetermined", p1="undetermined"),
                     "quant_collapsed": ten("M1")})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is False and result["n_called"] == 0
    assert (result["n_undetermined"], result["n_networks"]) == (9 + 2, 30)


def test_fitness_networks_do_not_trigger():
    """M2 labels of the networks that have fitness alone do not trigger, and they are not counted among the no-fitness networks."""
    from rq2lib import aging_verdict
    rows = rows_for({v: ten("M1") for v in VERSIONS}, {v: ten("M2") for v in VERSIONS})
    result = aging_verdict.verdict(rows)
    assert result["triggered"] is False and result["n_networks"] == 30 and result["n_called"] == 0


def test_not_triggered_states_counts_only():
    """The text of a not-triggered result is the template filled with the counts, and the template says nothing else."""
    from rq2lib import aging_verdict
    template = aging_verdict.NOT_TRIGGERED
    fields = [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]
    assert sorted(fields) == ["n_networks", "n_undetermined"] and len(fields) == 2
    rows = rows_for({"full": ten("M1", p0="undetermined"), "no_swarm": ten("M1"), "quant_collapsed": ten("M0")})
    result = aging_verdict.verdict(rows)
    expected = ("The rule read fitness in none of the 30 simulated networks with popularity and aging but without fitness; "
                "1 of them were undetermined.")
    assert aging_verdict.finding(result) == expected == template.format(n_networks=30, n_undetermined=1)
    assert AGREED_SENTENCE not in expected
    for word in ("cannot", "never", "ruled out", "proves", "shows that aging", "does not produce"):
        assert word not in template, word  # counts only: no statement about what aging can or cannot produce


def test_unknown_label_raises():
    """A label or a cell the rule does not have is an error, never a count."""
    from rq2lib import aging_verdict
    good = rows_for({v: ten("M1") for v in VERSIONS})
    aging_verdict.verdict(good)
    for bad in ({"version": "full", "cell": NO_FITNESS, "seed": 499, "label": "M3"},
                {"version": "full", "cell": NO_FITNESS, "seed": 499, "label": ""},
                {"version": "full", "cell": "pop_only", "seed": 499, "label": "M1"}):
        with pytest.raises(ValueError):
            aging_verdict.verdict(good + [bad])
    with pytest.raises(ValueError):
        aging_verdict.verdict([])  # nothing to decide from: not a verdict


def test_verdict_module_imports_the_standard_library_only():
    """aging_verdict reads no rule, no table and no network: it imports the standard library and nothing else."""
    import ast
    import sys
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "rq2_growth" / "rq2lib" / "aging_verdict.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]]
        else:
            continue
        for name in names:
            assert name in sys.stdlib_module_names or name == "__future__", name
    assert re.search(r"popularity, plus fitness or aging that we cannot separate", source.read_text(encoding="utf-8"))
