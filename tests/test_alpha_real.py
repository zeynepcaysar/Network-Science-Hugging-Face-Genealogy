"""Checks of the committed exponent diagnostic (marked `data`; MODEL-05; D-14 to D-17), plan 08-13.

rq2_growth/alpha_diag.py is tested on a simulated network in tests/test_alpha_diag.py; this module reads what the real run committed
(results/rq2/alpha_diag.csv, numbers_alpha_diag.csv and alpha_diag.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree). The real
family rows are set against RQ1's committed exponents (tests/fixtures/rq1_alpha.csv), the whole network, the pooled four families and the matched base
models are fitted again from the frozen data, and RQ1's five simulated runs at a = 1 must have their median inside the bands. The bands at the measured a and
x_min 5 are recomputed from the committed table of the ladder's networks; the others from the replicate files in data/.cache/ladder, which are not in git, so
that part needs the machine of the run (or a rerun of the two stages). Nothing is judged about where the bands lie: that is the result.

Run from the repo root after activating the venv:  python -m pytest tests/test_alpha_real.py -m data -q -rs
"""
import re
import subprocess
import sys
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
WHOLE, POOLED = "whole network", "four families pooled"
GROUPS = {POOLED: "pooled", **{f: f for f in FAMILIES}}
REAL, MEASURED, A_ONE = "real", "M1, measured a", "M1, a = 1"
SEEDS = range(1601, 1701)  # ladder.ALPHA_SEEDS, written out
XMINS = (5, 20)


@lru_cache(maxsize=None)
def blob(name):
    """Text of results/rq2/<name> at HEAD (list-form arguments, no shell); the test is skipped when the file is not committed."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    if out.returncode != 0:
        pytest.skip(f"results/rq2/{name} is not committed: the run of rq2_growth/alpha_diag.py has not been made")
    return out.stdout.decode("utf-8")


def frame(name):
    return pd.read_csv(StringIO(blob(name)), dtype=str, keep_default_na=False)


def rq1():
    return pd.read_csv(ROOT / "tests" / "fixtures" / "rq1_alpha.csv", comment="#", dtype=str, keep_default_na=False)


def row_of(table, version, population, source, x):
    found = table[(table["version"] == version) & (table["population"] == population) & (table["source"] == source) & (table["x_min"] == str(x))]
    assert len(found) == 1, (version, population, source, x, len(found))
    return found.iloc[0]


def same(text, value, what, rel=1e-7):
    if np.isnan(value):
        assert text == "", what
    else:
        assert float(text) == pytest.approx(value, rel=rel), what


def test_rq1_family_values():
    """The real family rows on the three versions at x_min 5 and 20 are RQ1's committed exponents, errors and tail sizes to 6 digits."""
    table, known = frame("alpha_diag.csv"), rq1()
    known = known[known["source"] == "real"]
    assert len(known) == 24
    for want in known.to_dict("records"):
        got = row_of(table, want["version"], want["family"], REAL, want["xmin"])
        key = (want["version"], want["family"], want["xmin"])
        assert int(got["n_tail"]) == int(want["n_tail"]), key
        assert float(got["alpha"]) == pytest.approx(float(want["alpha"]), abs=5e-7), key
        assert float(got["se"]) == pytest.approx(float(want["alpha_se"]), abs=5e-7), key


def test_rq1_simulated_median():
    """The median of RQ1's five runs at a = 1 lies inside the 95% band of the 100 networks of each family on no_swarm (other seeds, a coarser step)."""
    table, known = frame("alpha_diag.csv"), rq1()
    known = known[known["source"] == "M1"]
    for family in FAMILIES:
        for x in XMINS:
            runs = known[(known["family"] == family) & (known["xmin"] == str(x))]["alpha"].astype(float)
            assert len(runs) == 5
            band = row_of(table, "no_swarm", family, A_ONE, x)
            assert float(band["lo"]) <= runs.median() <= float(band["hi"]), (family, x, runs.median(), band["lo"], band["hi"])


def test_real_rows_recomputed():
    """The whole network, the pooled four families and the matched base models, fitted again, and the share of the whole tail that lies outside the families."""
    import load
    if str(ROOT / "rq2_growth") not in sys.path:
        sys.path.insert(0, str(ROOT / "rq2_growth"))
    from rq2lib import groups, tail_fit
    table, numbers = frame("alpha_diag.csv"), frame("numbers_alpha_diag.csv")
    for version in VERSIONS:
        whole, pooled = load.load_net(version), load.load_net(version, families=FAMILIES)
        counts = {WHOLE: np.bincount(whole.parent, minlength=whole.n_nodes), POOLED: np.bincount(pooled.parent, minlength=pooled.n_nodes)}
        for label, mask in groups.base_masks(pooled).items():
            inside = mask[pooled.parent] & mask[pooled.child]
            counts[f"base:{label}"] = np.bincount(pooled.parent[inside], minlength=pooled.n_nodes)
        assert len(counts) == 6
        for population, k in counts.items():
            for x in XMINS:
                got = row_of(table, version, population, REAL, x)
                alpha, se, n_tail = tail_fit.tail_alpha(k, x)
                assert int(got["n_tail"]) == n_tail == int((k >= x).sum()), (version, population, x)
                assert (n_tail < 50) == (got["alpha"] == ""), (version, population, x)
                same(got["alpha"], alpha, (version, population, x))
                same(got["se"], se, (version, population, x))
        ours = set(pooled.ids)
        for x in XMINS:
            tail = whole.ids[counts[WHOLE] >= x]
            share = numbers[(numbers["version"] == version) & (numbers["name"] == f"tail_share_outside_families_xmin{x}")]["value"]
            assert len(share) == 1 and float(share.iloc[0]) == pytest.approx(np.mean([i not in ours for i in tail]), rel=1e-7)


def test_bands_recomputed():
    """Median, band, tail size and share at or below the real value of every simulated row, from the values of the single networks."""
    import load
    if str(ROOT / "rq2_growth") not in sys.path:
        sys.path.insert(0, str(ROOT / "rq2_growth"))
    from rq2lib import tail_fit
    table, networks, numbers = frame("alpha_diag.csv"), frame("ladder_networks.csv"), frame("numbers_alpha_diag.csv")
    assert set(table["provisional"]) == {"False"} and len(table[table["source"] != REAL]) == 3 * 5 * 2 * 2

    def check(version, population, source, x, alphas, tails):
        got, key = row_of(table, version, population, source, x), (version, population, source, x)
        alphas = np.asarray(alphas, float)
        found = alphas[np.isfinite(alphas)]
        assert got["n_networks"] == "100" and len(alphas) == 100, key
        lost = numbers[(numbers["version"] == version) & (numbers["family"] == population) & (numbers["series"] == source) & (numbers["name"] == f"without_fit_xmin{x}")]
        assert int(lost["value"].iloc[0]) == 100 - len(found), key
        same(got["n_tail"], float(np.median(np.asarray(tails, float))), key)
        if not len(found):
            assert got["alpha"] == got["lo"] == got["hi"] == "", key
            return
        for column, value in zip(("alpha", "lo", "hi"), (np.median(found), *np.percentile(found, (2.5, 97.5)))):
            same(got[column], value, (*key, column), rel=1e-6)
        real = row_of(table, version, population, REAL, x)["alpha"]
        same(got["share_at_or_below_real"], float(np.mean(found <= float(real))) if real else float("nan"), key)

    for version in VERSIONS:
        for population, group in GROUPS.items():
            mine = networks[(networks["version"] == version) & (networks["group"] == group) & (networks["rung"] == "M1")]
            check(version, population, MEASURED, 5, [float(v) if v else float("nan") for v in mine["alpha5"]], mine["alpha5_tail"].astype(float))

    folder = load.DATA / ".cache" / "ladder"
    for version in VERSIONS:
        for population, group in GROUPS.items():
            measured = range(1001, 1101) if group == "pooled" else range(1101, 1201)
            for source, block, rung, seeds in ((MEASURED, "ladder", "M1", measured), (A_ONE, "alpha", "M1_a1", SEEDS)):
                files = [folder / f"rep_{block}_{version}_{group}_{rung}_{seed}.npz" for seed in seeds]
                if not all(path.is_file() for path in files):
                    pytest.skip(f"the replicate files of {block} {version} {group} are not in {folder}: run ladder_run.py and alpha_diag.py")
                hists = []
                for path in files:
                    with np.load(path, allow_pickle=False) as got:
                        hists.append((got["hist_k"], got["hist_n"]))
                for x in XMINS:
                    fits = [tail_fit.alpha_of_hist(hist, x) for hist in hists]
                    check(version, population, source, x, [f[0] for f in fits], [f[2] for f in fits])


def test_answer_matches_numbers():
    """The first sentence of the note says for every version what the committed table says, and the note names no fail, no vote and the state of the shared fit."""
    if str(ROOT / "rq2_growth") not in sys.path:
        sys.path.insert(0, str(ROOT / "rq2_growth"))
    from rq2lib import tail_fit
    table, note = frame("alpha_diag.csv"), blob("alpha_diag.md")
    paragraph = note.split("\n\n")[0].split("\n")
    first, link = paragraph[0], [s for s in paragraph if s.startswith("With a = 1")]
    assert "popularity alone" in first and "the measured a" in first and "x_min 5" in first and POOLED in first and len(link) == 1
    holds = []
    for source, sentence in ((MEASURED, first), (A_ONE, link[0])):
        for version in VERSIONS:
            clause = re.search(rf"on {version} the 95% band ([\d.]+) to ([\d.]+) \(median ([\d.]+), median tail of ([\d,.]+) models\) (holds|lies above|lies below) 1\.9, "
                               r"and the real value ([\d.]+) \(tail of ([\d,]+) models\) lies (inside|above|below) the band", sentence)
            assert clause, (version, source)
            sim, real = row_of(table, version, POOLED, source, 5), row_of(table, version, POOLED, REAL, 5)
            lo, hi, value = float(sim["lo"]), float(sim["hi"]), float(real["alpha"])
            assert clause.group(1, 2, 3, 6) == tuple(f"{v:.3f}" for v in (lo, hi, float(sim["alpha"]), value)), (version, source)
            assert clause.group(5) == ("lies above" if lo > 1.9 else "lies below" if hi < 1.9 else "holds")
            assert clause.group(8) == ("above" if value > hi else "below" if value < lo else "inside")
            assert float(clause.group(4).replace(",", "")) == float(sim["n_tail"]) and int(clause.group(7).replace(",", "")) == int(real["n_tail"])
            if source == MEASURED and clause.group(5) == "holds":
                holds.append(version)
    assert ("does not give an apparent exponent near 1.9" in first) == (not holds)
    assert "never a target" in paragraph[4] and any(tail_fit.AGREEMENT in s for s in paragraph)
    assert not any(word in column for column in table.columns for word in ("fail", "vote", "score"))
