"""Tests of the held-out guard of Phase 7, rq2lib/heldout.py (D-15, T-07-03), plan 07-02.

The top-20 overlap and the top-10 share are Phase 8 validation targets (MODEL-03), and some of them were printed for aging
networks while the phase was discussed. The guard has three layers, all tested here: refuse_aging raises on a network grown with
aging; no module that holds or reads aging networks imports a turnover or statistics module (an AST walk of every module of
heldout.GUARDED that exists yet); and no numbers file of an aging stage has a name of heldout.FORBIDDEN_NAMES.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_guard.py
"""
import ast
import csv
from pathlib import Path

import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rq2"
# written independently of rq2lib.heldout
FORBIDDEN_IMPORTS = ("turnover", "sim_stats", "hubs", "first_movers")
GUARDED_NAMES = ("aging_sim.py", "aging_fitness.py", "aging_verdict.py", "aging.py", "aging_spread.py", "aging_rule.py",
                 "aging_beta.py", "aging_recovery.py", "aging_checks.py", "agebias.py")


def hand_net(aging=None):
    """A tiny hand-built Net whose meta says whether it was grown with aging."""
    net = sim_helpers.make_net([("a", 100, "Llama", "u", False), ("b", 200, "Llama", "u", False)], [("a", "b", "finetune")])
    net.meta["aging"] = aging
    return net


def imported_names(path):
    """Every module-name part and imported name of the import statements of a file, as one set of strings."""
    names = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
    return names


# ---------------------------------------------------------------- layer 1: the runtime guard
def test_refuse_aging():
    """A network grown with aging is refused, naming D-15; one without aging (meta aging None) passes."""
    from rq2lib import heldout
    heldout.refuse_aging(hand_net(None))
    for spec in (("exp", 30.0), ("piecewise", (0.0, 30.0), (1.0, 0.5))):
        with pytest.raises(ValueError, match="D-15"):
            heldout.refuse_aging(hand_net(spec))


def test_refuse_aging_reads_the_meta_key_only():
    """A net whose meta has no aging key at all (a loaded network) passes: only an aging spec is refused."""
    from rq2lib import heldout
    net = hand_net(None)
    del net.meta["aging"]
    heldout.refuse_aging(net)


# ---------------------------------------------------------------- the declaration and the lists
def test_declaration_names_what_was_seen():
    """The declaration says what was printed, that it was not used, and that Phase 8 declares the same."""
    from rq2lib import heldout
    text = heldout.HELD_OUT_DECLARATION
    for phrase in ("top-1", "top-10", "real network", "aging networks", "0.5", "0.75", "1.15", "1.26", "without fitness",
                   "not used for a decision", "Phase 8"):
        assert phrase in text, phrase
    assert "\n" not in text  # one line, so a note can quote it word for word


def test_lists_hold_what_the_plan_says():
    """HELD_OUT names the two Phase 8 targets; the forbidden names and imports are the plan's."""
    from rq2lib import heldout
    assert "top-20 overlap" in heldout.HELD_OUT and "top-10 share" in heldout.HELD_OUT
    assert set(heldout.FORBIDDEN_NAMES) == {"top1", "top10", "top20", "turnover", "young_share", "kmax"}
    assert set(heldout.FORBIDDEN_IMPORTS) == set(FORBIDDEN_IMPORTS)
    assert sorted(Path(p).name for p in heldout.GUARDED) == sorted(GUARDED_NAMES)
    for path in heldout.GUARDED:
        assert not Path(path).is_absolute() and str(path).startswith("rq2_growth/"), path  # repo-relative, forward slashes


# ---------------------------------------------------------------- layer 2: the import guard
def _guarded():
    from rq2lib import heldout
    return list(heldout.GUARDED)


@pytest.mark.parametrize("name", GUARDED_NAMES)
def test_guarded_modules_import_nothing_held_out(name):
    """A module that holds or reads aging networks imports none of FORBIDDEN_IMPORTS; one that is not written yet is skipped."""
    from rq2lib import heldout
    matches = [p for p in heldout.GUARDED if Path(p).name == name]
    assert len(matches) == 1, name
    path = ROOT / matches[0]
    if not path.is_file():
        pytest.skip("not written yet")
    used = imported_names(path) & set(heldout.FORBIDDEN_IMPORTS)
    assert not used, f"{matches[0]} imports {sorted(used)}: a module that reads aging networks must not (D-15)"


def test_guard_modules_exist():
    """Every module of heldout.GUARDED exists except aging_checks.py, which is on the cut list (D-13): a missing module is a guard that guards nothing."""
    from rq2lib import heldout
    missing = [p for p in heldout.GUARDED if Path(p).name != "aging_checks.py" and not (ROOT / p).is_file()]
    assert not missing, f"guarded modules that do not exist: {missing}"


def test_import_walk_catches_each_form(tmp_path):
    """The walk itself sees every form of import (so the guard cannot pass because it looks in the wrong place)."""
    for i, line in enumerate(("import turnover", "from rq2lib import turnover", "from rq2lib.turnover import ranking",
                              "from rq2lib import sim_stats as s", "import rq2lib.sim_stats")):
        path = tmp_path / f"m{i}.py"
        path.write_text(line + "\n", encoding="utf-8")
        assert imported_names(path) & set(FORBIDDEN_IMPORTS), line


# ---------------------------------------------------------------- layer 3: the output guard
def test_forbidden_names_in_committed_numbers():
    """No numbers file of an aging stage (numbers_aging*.csv in the committed results) has a name of FORBIDDEN_NAMES."""
    from rq2lib import heldout
    for path in sorted(RESULTS.glob("numbers_aging*.csv")):
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                low = row["name"].lower()
                assert not any(part in low for part in heldout.FORBIDDEN_NAMES), f"{path.name}: {row['name']}"


def test_forbidden_names_are_matched_by_substring():
    """The check the stages run (a substring match on the lower-cased name) catches the held-out names and spares the others."""
    from rq2lib import heldout
    hit = lambda name: any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)
    for name in ("top10_share", "Top20_overlap", "hub_turnover", "young_share_90", "kmax_over_n"):
        assert hit(name), name
    for name in ("beta_joint", "n_hits", "k_max", "hit_share", "separability_share"):
        assert not hit(name), name
