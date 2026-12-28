"""Tests of the tail slope of the validation table, RQ1's fixed-x_min fit of the children counts (MODEL-03; D-14, D-15, D-17), plan 08-02.

rq2lib/tail_fit.py fits a discrete power law to the counts of children of at least 1 with x_min fixed (powerlaw.Fit, discrete, no automatic
search) and reports the exponent, its standard error and the number of models in the tail. It is the method of rq1_structure/xmin_sensitivity.py
and sim_alpha.py, and it is checked here against the numbers that RQ1 committed (tests/fixtures/rq1_alpha.csv, copied with `git show` from the
branch rq1-structure, so the tests do not need that branch): the four families on the three versions at x_min 5 and 20 to six digits, and five
simulated Llama families of RQ1 (rule M1, a = 1) to nine digits with their largest count. The slope is a diagnostic row (D-15): it has no part
in the rule that scores a rung, which a test here checks on the source of the two modules that hold the rule.

Run from the repo root after activating the venv:  python -m pytest tests/test_tail_fit.py -q -rs
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rq1_alpha.csv"
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
VERSIONS = ("full", "no_swarm", "quant_collapsed")


def fixture():
    return pd.read_csv(FIXTURE, comment="#", dtype=str, keep_default_na=False)


def family_counts(net, family):
    """RQ1's reading: the children counts of the models of a family in a Net, of at least 1 (families column ';'-joined)."""
    fams = net.nodes["families"].astype(str).to_numpy(object)
    mask = pd.Series(";" + fams + ";").str.contains(f";{family};", regex=False).to_numpy()
    k = np.bincount(net.parent, minlength=net.n_nodes)[mask]
    return k[k > 0]


# ---------------------------------------------------------------- the fit
def test_tail_alpha_known_tail():
    """On 50,000 draws from a discrete power law with exponent 2.5 the estimate is within 4 standard errors; n_tail counts k >= x_min."""
    from rq2lib import tail_fit
    k = np.random.default_rng(7).zipf(2.5, 50000)
    for xmin in (1, 5):
        alpha, se, n_tail = tail_fit.tail_alpha(k, xmin)
        assert n_tail == int((k >= xmin).sum()) >= 800
        assert 0 < se < 0.05 and abs(alpha - 2.5) < 4 * se
    assert tail_fit.tail_alpha(np.array([5] * 60 + [6] * 10 + [4] * 100 + [0] * 5), 5)[2] == 70      # a count equal to x_min is in the tail
    assert tail_fit.tail_alpha(np.array([0, 0, 1, 1, 2]), 1)[2] == 3                                  # childless models are not in any tail


def test_tail_alpha_needs_a_tail():
    """Fewer than MIN_TAIL = 50 models at or above x_min give NaN and the tail size, never a number; 50 give a number."""
    from rq2lib import tail_fit
    assert tail_fit.MIN_TAIL == 50
    tail = np.random.default_rng(3).zipf(1.8, 4000)
    tail = tail[tail >= 5]
    low = np.ones(500, np.int64)
    for size, finite in ((49, False), (50, True), (0, False)):
        k = np.concatenate([low, tail[:size]])
        alpha, se, n_tail = tail_fit.tail_alpha(k, 5)
        assert n_tail == size
        assert np.isfinite(alpha) == finite and np.isfinite(se) == finite
    alpha, se, n_tail = tail_fit.alpha_of_hist(tail_fit_hist(low), 5)
    assert np.isnan(alpha) and np.isnan(se) and n_tail == 0
    with pytest.raises(ValueError):
        tail_fit.tail_alpha(tail, 0)


def tail_fit_hist(counts):
    from rq2lib import validation
    return validation.degree_hist(counts)


def test_reads_histogram_or_counts():
    """The histogram form (child counts that occur and models per count) gives the same estimate as the counts."""
    from rq2lib import tail_fit
    k = np.concatenate([np.random.default_rng(11).zipf(2.0, 20000), np.zeros(5000, np.int64)])
    for xmin in (1, 5, 20):
        got = tail_fit.alpha_of_hist(tail_fit_hist(k), xmin)
        want = tail_fit.tail_alpha(k, xmin)
        assert got[2] == want[2]
        assert got[0] == pytest.approx(want[0], abs=1e-9) and got[1] == pytest.approx(want[1], abs=1e-9)


def test_label_and_default():
    """The shared fit is labelled "agreed within the team" (D-17) and the default x_min is 5 (D-14)."""
    from rq2lib import tail_fit
    assert tail_fit.AGREEMENT == "agreed within the team"
    assert tail_fit.XMIN == 5
    k = np.random.default_rng(1).zipf(2.2, 5000)
    assert tail_fit.tail_alpha(k) == tail_fit.tail_alpha(k, 5)


def test_alpha_has_no_part_in_the_rule():
    """D-15: the tail slope is stored beside the table and never scored: no alpha among the statistics, and the rule modules do not use the fit."""
    from rq2lib import validation, validation_rule
    assert not any("alpha" in name for name in validation.STATISTICS)
    for module in (validation, validation_rule):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(part for a in node.names for part in a.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                imported.update((node.module or "").split("."))
                imported.update(a.name for a in node.names)
        assert "tail_fit" not in imported and "powerlaw" not in imported
        assert not any("alpha" in (getattr(n, "id", "") or getattr(n, "name", "") or getattr(n, "attr", "")).lower() for n in ast.walk(tree))


# ---------------------------------------------------------------- RQ1's numbers
def test_fixture_names_its_source():
    """The fixture says which RQ1 commit it was read at and holds the real rows (3 versions x 4 families x 2 x_min) and the M1 rows of no_swarm."""
    table = fixture()
    assert table["rq1_commit"].str.fullmatch(r"[0-9a-f]{7,40}").all() and table["rq1_commit"].nunique() == 1
    real, sim = table[table.source == "real"], table[table.source == "M1"]
    assert len(real) == 24 and set(real.version) == set(VERSIONS) and set(real.family) == set(FAMILIES) and set(real.xmin) == {"5", "20"}
    assert len(sim) == 40 and set(sim.version) == {"no_swarm"} and set(sim.run) == {"0", "1", "2", "3", "4"}
    assert "git show" in FIXTURE.read_text(encoding="utf-8").split("rq1_commit,")[0]


@pytest.mark.data
def test_rq1_values():
    """The four families on the three versions at x_min 5 and 20 reproduce RQ1's committed exponents, errors and tail sizes to 6 digits."""
    import load
    from rq2lib import tail_fit
    real = fixture()
    real = real[real.source == "real"]
    checked = 0
    for version in VERSIONS:
        net = load.load_net(version)
        for family in FAMILIES:
            k = family_counts(net, family)
            for xmin in (5, 20):
                row = real[(real.version == version) & (real.family == family) & (real.xmin == str(xmin))].iloc[0]
                alpha, se, n_tail = tail_fit.tail_alpha(k, xmin)
                assert n_tail == int(row.n_tail), (version, family, xmin)
                assert alpha == pytest.approx(float(row.alpha), abs=5e-7), (version, family, xmin)
                assert se == pytest.approx(float(row.alpha_se), abs=5e-7), (version, family, xmin)
                checked += 1
    assert checked == 24


@pytest.mark.data
def test_rq1_simulated_rows():
    """load.simulate with RQ1's seeds at a = 1 for Llama on no_swarm, runs 0 to 4, gives RQ1's alpha at x_min 5 and 20 and the largest count to 9 digits."""
    import load
    from rq2lib import tail_fit
    sim = fixture()
    sim = sim[(sim.source == "M1") & (sim.family == "Llama")]
    net = load.load_net("no_swarm", families=["Llama"])
    schedule = load.arrivals_like(net)
    for run in range(5):
        grown = load.simulate(schedule, rule="M1", seed=("rq1", "sim_alpha", "no_swarm", "Llama", "M1", run))
        k = family_counts(grown, "Llama")
        for xmin in (5, 20):
            row = sim[(sim.run == str(run)) & (sim.xmin == str(xmin))].iloc[0]
            alpha, se, n_tail = tail_fit.tail_alpha(k, xmin)
            assert n_tail == int(row.n_tail), (run, xmin)
            assert alpha == pytest.approx(float(row.alpha), abs=5e-10), (run, xmin)
            assert se == pytest.approx(float(row.alpha_se), abs=5e-10), (run, xmin)
            assert int(k.max()) == int(row.max_children), (run, xmin)
