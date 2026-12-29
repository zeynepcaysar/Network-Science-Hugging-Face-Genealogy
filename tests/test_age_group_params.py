"""Tests of rq2lib/age_group_params.py, the typed readers of the family age curves and the family fitness spreads (MODEL-01; D-04), plan 08-04.

results/rq2/aging_groups.csv (plan 07-13) holds one curve per family, fit and version on the grid that was measured for that family (12 bins for
Llama and Qwen, 5 bins for Mistral and Gemma) next to the curves of the matched base models; results/rq2/aging_spread_families.csv holds the
fitness spread of each family. The ladder reads both only through these readers. The tests write small files of their own (a, beta, values and
sigma differ from family to family, so a mix-up of two rows shows) and damage them one cell at a time; the data test reads the committed bytes
(`git show HEAD:results/rq2/<file>`) and checks that all 12 family points of each fit can be used.

Run from the repo root after activating the venv:  python -m pytest tests/test_age_group_params.py -q -rs
"""
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sim_helpers

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
FITS = ("joint", "beta1")
GRID_OF = {"Llama": "12 bins", "Qwen": "12 bins", "Mistral": "5 bins", "Gemma": "5 bins"}
EDGES = {"12 bins": (0.0, 1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.0, 730.0), "5 bins": (0.0, 30.0, 90.0, 180.0, 365.0)}
LABELS = {"12 bins": ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d", "90-180d", "180-270d", "270-365d", "365-730d", "730d+"],
          "5 bins": ["0-30d", "30-90d", "90-180d", "180-365d", "365d+"]}
REF = {"12 bins": 5, "5 bins": 1}
GROUP_COLUMNS = ["version", "group", "window", "grid", "ref_bin", "fit", "bin", "age_bin", "value", "lo", "hi", "hits", "n_parents", "a", "beta",
                 "beta_lo", "beta_hi", "n_hits", "hit_share", "min_hits_fine", "min_parents_fine", "k_trunc", "n_boot", "n_boot_failed",
                 "converged", "wide", "left_out", "fit_note", "provisional"]
SPREAD_COLUMNS = ["version", "group", "kernel_fit", "a", "beta", "phi", "phi_converged", "gamma_shape", "lognormal_sigma", "n_pool", "n_hits",
                  "n_selected", "hit_coverage", "sd_log_eta_selected", "gain", "gain_lo", "gain_hi", "gain_shuffle_p95", "phi_null_p97_5",
                  "phi_null_max", "gain_null_max", "phi_rank_p", "phi_plain", "gain_plain", "reading", "cutoff", "aging_point_id", "provisional",
                  "grid", "n_post_hits", "fit_note"]


def kernel_of(version, family, fit):
    """(a, beta) of the fixture: different for every version, family and fit, so a row taken from the wrong place shows."""
    i = 10 * VERSIONS.index(version) + 2 * FAMILIES.index(family) + FITS.index(fit)
    return 0.03 + 0.01 * i, (1.0 if fit == "beta1" else 1.1 + 0.01 * i)


def values_of(version, family, fit):
    """A falling curve with exactly 1 in the reference bin and a family-specific slope."""
    grid = GRID_OF[family]
    n, ref = len(EDGES[grid]), REF[grid]
    steep = 0.3 + 0.05 * FAMILIES.index(family) + 0.01 * VERSIONS.index(version) + (0.02 if fit == "joint" else 0.0)
    return [float(math.exp(-steep * (b - ref))) if b != ref else 1.0 for b in range(n)]


def group_rows(version, family, fit):
    grid = GRID_OF[family]
    a, beta = kernel_of(version, family, fit)
    rows = []
    for b, value in enumerate(values_of(version, family, fit)):
        rows.append({"version": version, "group": family, "window": "family", "grid": grid, "ref_bin": REF[grid], "fit": fit, "bin": b,
                     "age_bin": LABELS[grid][b], "value": value, "lo": value * 0.9, "hi": value * 1.1, "hits": 500 + b, "n_parents": 100 + b,
                     "a": a, "beta": beta, "beta_lo": "" if fit == "beta1" else beta - 0.1, "beta_hi": "" if fit == "beta1" else beta + 0.1,
                     "n_hits": 5000, "hit_share": 0.5, "min_hits_fine": 90, "min_parents_fine": 30, "k_trunc": 8, "n_boot": 200,
                     "n_boot_failed": 0, "converged": True, "wide": grid == "5 bins", "left_out": "", "fit_note": "", "provisional": False})
    return rows


def base_rows(version, fit, converged=True):
    """Rows of a matched base model: valid layout, and cells (NaN value, converged False) that a family row may not have."""
    rows = []
    for b in range(5):
        rows.append({"version": version, "group": "base:Mistral-7B", "window": "base_25m", "grid": "5 bins", "ref_bin": 1, "fit": fit, "bin": b,
                     "age_bin": LABELS["5 bins"][b], "value": "" if b == 3 else 0.5 + b, "lo": "", "hi": "", "hits": 10, "n_parents": 5,
                     "a": 0.5, "beta": 1.0, "beta_lo": "", "beta_hi": "", "n_hits": 50, "hit_share": 0.1, "min_hits_fine": 3,
                     "min_parents_fine": 3, "k_trunc": 8, "n_boot": 20, "n_boot_failed": 0, "converged": converged, "wide": True,
                     "left_out": "", "fit_note": "", "provisional": False})
    return rows


def groups_frame(versions=VERSIONS):
    rows = []
    for version in versions:
        for family in FAMILIES:
            for fit in FITS:
                rows += group_rows(version, family, fit)
        for fit in FITS:
            rows += base_rows(version, fit, converged=not (version == "quant_collapsed" and fit == "joint"))
    return pd.DataFrame(rows, columns=GROUP_COLUMNS)


def spread_rows(version, family, fit, phi=0.09, converged=True):
    a, beta = kernel_of(version, family, fit)
    return {"version": version, "group": family, "kernel_fit": fit, "a": a, "beta": beta, "phi": phi, "phi_converged": converged,
            "gamma_shape": 1.0 / phi, "lognormal_sigma": math.sqrt(math.log1p(phi)), "n_pool": 70000, "n_hits": 74000, "n_selected": 400,
            "hit_coverage": 0.8, "sd_log_eta_selected": 0.6, "gain": 0.06, "gain_lo": -0.01, "gain_hi": 0.16, "gain_shuffle_p95": 0.007,
            "phi_null_p97_5": "", "phi_null_max": "", "gain_null_max": "", "phi_rank_p": "", "phi_plain": 0.05, "gain_plain": 0.07,
            "reading": "secondary", "cutoff": "2026-05-01T00:00:00Z", "aging_point_id": "", "provisional": False, "grid": GRID_OF[family],
            "n_post_hits": 10000, "fit_note": ""}


def spread_frame(versions=VERSIONS):
    return pd.DataFrame([spread_rows(v, f, k) for v in versions for f in FAMILIES for k in FITS], columns=SPREAD_COLUMNS)


def save(frame, tmp_path, name):
    path = tmp_path / name
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.fixture
def groups_path(tmp_path):
    return save(groups_frame(), tmp_path, "aging_groups.csv")


@pytest.fixture
def spread_path(tmp_path):
    return save(spread_frame(), tmp_path, "aging_spread_families.csv")


# ---------------------------------------------------------------- the readers on good files
@pytest.mark.parametrize("family", FAMILIES)
def test_reads_both_grids(groups_path, family):
    """A 12-bin and a 5-bin family give a piecewise spec with the edges from 0 and the values in bin order; load.simulate accepts it."""
    import load
    from rq2lib import age_group_params
    frame = age_group_params.read_family_aging(groups_path)
    for fit in FITS:
        point = age_group_params.family_point(frame, "no_swarm", family, fit)
        grid = GRID_OF[family]
        a, beta = kernel_of("no_swarm", family, fit)
        assert point["spec"] == ("piecewise", EDGES[grid], tuple(values_of("no_swarm", family, fit)))
        assert (point["a"], point["beta"], point["grid"], point["fit"], point["group"], point["version"]) == (a, beta, grid, fit, family, "no_swarm")
        assert point["wide"] is (grid == "5 bins") and len(point["point_id"]) == 32
        net = load.simulate(sim_helpers.bursty_schedule(300), None, a=point["a"], beta=point["beta"], aging=point["spec"], seed=("test", family, fit))
        assert net.meta["aging"] == point["spec"] and net.n_nodes == 300  # arrays only: nothing is measured on this network


def test_family_point_ids_differ_between_rows(groups_path):
    """The point id is a stamp of the values: two families, two fits and two versions never share one."""
    from rq2lib import age_group_params
    frame = age_group_params.read_family_aging(groups_path)
    ids = {age_group_params.family_point(frame, v, f, k)["point_id"] for v in VERSIONS for f in FAMILIES for k in FITS}
    assert len(ids) == 24


def test_base_rows_are_not_returned(groups_path):
    """The matched base models pass the column check and are not returned (a NaN value and converged False in them are not this reader's business)."""
    from rq2lib import age_group_params
    frame = age_group_params.read_family_aging(groups_path)
    assert set(frame["group"]) == set(FAMILIES) and set(frame["window"]) == {"family"}
    assert len(frame) == 3 * 2 * (12 + 5 + 12 + 5)
    with pytest.raises(ValueError, match="base:Mistral-7B"):
        age_group_params.family_point(frame, "no_swarm", "base:Mistral-7B", "beta1")


def test_spread_reader_returns_the_family_rows_only(spread_path):
    from rq2lib import age_group_params
    frame = age_group_params.read_family_spread(spread_path)
    assert len(frame) == 24 and set(frame["group"]) == set(FAMILIES) and set(frame["kernel_fit"]) == set(FITS)
    for fit in FITS:
        want = math.sqrt(math.log1p(0.09))
        assert age_group_params.family_sigma(frame, "full", "Gemma", fit) == pytest.approx(want, rel=1e-9)


# ---------------------------------------------------------------- the readers on damaged files
def damaged(case):
    """The groups frame with one thing wrong; the case name says what."""
    frame = groups_frame()
    mask = (frame["version"] == "no_swarm") & (frame["group"] == "Llama") & (frame["fit"] == "joint")
    mask5 = (frame["version"] == "no_swarm") & (frame["group"] == "Mistral") & (frame["fit"] == "beta1")
    if case == "missing column":
        return frame.drop(columns=["grid"])
    if case == "unknown column":
        return frame.assign(extra="x")
    if case == "missing bin":
        return frame.drop(frame[mask & (frame["bin"] == 4)].index)
    if case == "doubled row":
        return pd.concat([frame, frame[mask & (frame["bin"] == 4)]], ignore_index=True)
    if case == "wrong bin text":
        frame.loc[mask & (frame["bin"] == 3), "age_bin"] = "8-14d"
        return frame
    if case == "unknown grid":
        frame.loc[mask, "grid"] = "7 bins"
        return frame
    if case == "grid does not match the bins":
        frame.loc[mask5, "grid"] = "12 bins"
        return frame
    if case == "one fit missing":
        return frame.drop(frame[mask].index)
    if case == "did not converge":
        frame.loc[mask, "converged"] = False
        return frame
    if case == "nan value":
        frame.loc[mask & (frame["bin"] == 2), "value"] = ""
        return frame
    if case == "negative value":
        frame.loc[mask & (frame["bin"] == 2), "value"] = -0.5
        return frame
    if case == "reference not 1":
        frame.loc[mask & (frame["bin"] == 5), "value"] = 1.2
        return frame
    if case == "beta1 with another beta":
        frame.loc[mask5, "beta"] = 1.05
        return frame
    if case == "a changes within a fit":
        frame.loc[mask & (frame["bin"] == 7), "a"] = 0.5
        return frame
    if case == "provisional":
        frame.loc[mask, "provisional"] = True
        return frame
    if case == "unknown group":
        frame.loc[mask, "group"] = "Falcon"
        return frame
    raise AssertionError(case)


CASES = ("missing column", "unknown column", "missing bin", "doubled row", "wrong bin text", "unknown grid", "grid does not match the bins",
         "one fit missing", "did not converge", "nan value", "negative value", "reference not 1", "beta1 with another beta",
         "a changes within a fit", "provisional", "unknown group")


@pytest.mark.parametrize("case", CASES)
def test_refuses_bad_files(tmp_path, case):
    """Every damaged file raises ValueError that names the file; nothing is repaired or skipped."""
    from rq2lib import age_group_params
    path = save(damaged(case), tmp_path, "aging_groups.csv")
    with pytest.raises(ValueError, match="aging_groups.csv"):
        age_group_params.read_family_aging(path)


def test_refuses_a_missing_file_and_names_the_stage(tmp_path):
    from rq2lib import age_group_params
    with pytest.raises(FileNotFoundError, match="aging_groups.py"):
        age_group_params.read_family_aging(tmp_path / "aging_groups.csv")
    with pytest.raises(FileNotFoundError, match="aging_spread.py --families"):
        age_group_params.read_family_spread(tmp_path / "aging_spread_families.csv")


@pytest.mark.parametrize("bad,word", [(("everything", "Llama", "joint"), "everything"), (("no_swarm", "Falcon", "joint"), "Falcon"),
                                       (("no_swarm", "Llama", "free"), "free")])
def test_family_point_names_the_row_it_cannot_find(groups_path, bad, word):
    from rq2lib import age_group_params
    frame = age_group_params.read_family_aging(groups_path)
    with pytest.raises(ValueError, match=word):
        age_group_params.family_point(frame, *bad)


@pytest.mark.parametrize("case", ("missing column", "unknown column", "doubled", "one fit missing", "family missing", "unknown grid", "provisional",
                                  "moments"))
def test_spread_reader_refuses_bad_files(tmp_path, case):
    from rq2lib import age_group_params
    frame = spread_frame()
    mask = (frame["version"] == "no_swarm") & (frame["group"] == "Qwen") & (frame["kernel_fit"] == "beta1")
    if case == "missing column":
        frame = frame.drop(columns=["grid"])
    elif case == "unknown column":
        frame = frame.assign(extra=1)
    elif case == "doubled":
        frame = pd.concat([frame, frame[mask]], ignore_index=True)
    elif case == "one fit missing":
        frame = frame.drop(frame[mask].index)
    elif case == "family missing":
        frame = frame.drop(frame[(frame["version"] == "no_swarm") & (frame["group"] == "Qwen")].index)
    elif case == "unknown grid":
        frame.loc[mask, "grid"] = "6 bins"
    elif case == "provisional":
        frame.loc[mask, "provisional"] = True
    elif case == "moments":
        frame.loc[mask, "lognormal_sigma"] = 0.9
    path = save(frame, tmp_path, "aging_spread_families.csv")
    with pytest.raises(ValueError, match="aging_spread_families.csv"):
        age_group_params.read_family_spread(path)


# ---------------------------------------------------------------- the sigma rule and the pairing of the two files
@pytest.mark.parametrize("phi,converged", [(0.0, True), (math.expm1(0.05 ** 2) * 0.99, True), (0.09, False), (float("nan"), True)])
def test_sigma_rule(tmp_path, phi, converged):
    """A spread that did not converge or lies under 0.05 raises, and the message names version, family and fit; others are returned."""
    from rq2lib import age_group_params
    rows = [spread_rows(v, f, k) for v in VERSIONS for f in FAMILIES for k in FITS if (v, f, k) != ("no_swarm", "Qwen", "beta1")]
    if phi == 0.0 or math.isnan(phi):
        odd = spread_rows("no_swarm", "Qwen", "beta1")
        odd.update(phi=phi, gamma_shape=math.inf if phi == 0.0 else math.nan, lognormal_sigma=0.0 if phi == 0.0 else math.nan)
    else:
        odd = spread_rows("no_swarm", "Qwen", "beta1", phi=phi, converged=converged)
    got = age_group_params.read_family_spread(save(pd.DataFrame(rows + [odd], columns=SPREAD_COLUMNS), tmp_path, "aging_spread_families.csv"))
    with pytest.raises(ValueError, match=r"no_swarm.*Qwen.*beta1"):
        age_group_params.family_sigma(got, "no_swarm", "Qwen", "beta1")
    assert age_group_params.family_sigma(got, "no_swarm", "Qwen", "joint") == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-9)


def test_sigma_at_the_limit_is_plantable(tmp_path):
    from rq2lib import age_group_params, aging_sim
    phi = math.expm1(0.05 ** 2) * 1.0001
    rows = [spread_rows(v, f, k, phi=phi) for v in VERSIONS for f in FAMILIES for k in FITS]
    got = age_group_params.read_family_spread(save(pd.DataFrame(rows, columns=SPREAD_COLUMNS), tmp_path, "aging_spread_families.csv"))
    sigma = age_group_params.family_sigma(got, "full", "Llama", "joint")
    assert sigma == pytest.approx(math.sqrt(math.log1p(phi)), rel=1e-9) and sigma >= aging_sim.SIGMA_PLANT_MIN


def test_curve_and_spread_belong_together(groups_path, spread_path, tmp_path):
    """The point of a curve passed to family_sigma must have the a, beta and grid of the spread row; any difference raises."""
    from rq2lib import age_group_params
    curve = age_group_params.read_family_aging(groups_path)
    spread = age_group_params.read_family_spread(spread_path)
    point = age_group_params.family_point(curve, "no_swarm", "Mistral", "joint")
    assert age_group_params.family_sigma(spread, "no_swarm", "Mistral", "joint", point=point) == pytest.approx(math.sqrt(math.log1p(0.09)), rel=1e-9)
    for key, value in (("a", point["a"] * 1.01), ("beta", point["beta"] + 0.01), ("grid", "12 bins")):
        with pytest.raises(ValueError, match=rf"no_swarm.*Mistral.*joint.*\b{key}\b"):
            age_group_params.family_sigma(spread, "no_swarm", "Mistral", "joint", point={**point, key: value})
    other = age_group_params.family_point(curve, "no_swarm", "Mistral", "beta1")  # the other fit's kernel is another (a, beta)
    with pytest.raises(ValueError, match=r"\bbeta\b"):
        age_group_params.family_sigma(spread, "no_swarm", "Mistral", "joint", point=other)


# ---------------------------------------------------------------- the committed files
def blob(name):
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


@pytest.mark.data
def test_committed_files(tmp_path):
    """12 family points per fit over the three versions, Llama and Qwen on 12 bins, Mistral and Gemma on 5, all with a plantable spread of their own."""
    from rq2lib import age_group_params
    groups = tmp_path / "aging_groups.csv"
    spread = tmp_path / "aging_spread_families.csv"
    groups.write_bytes(blob("aging_groups.csv"))
    spread.write_bytes(blob("aging_spread_families.csv"))
    curves = age_group_params.read_family_aging(groups)
    spreads = age_group_params.read_family_spread(spread)
    for fit in FITS:
        points = [age_group_params.family_point(curves, v, f, fit) for v in VERSIONS for f in FAMILIES]
        assert len(points) == 12
        for point in points:
            grid = "12 bins" if point["group"] in ("Llama", "Qwen") else "5 bins"
            assert point["grid"] == grid and len(point["spec"][1]) == len(point["spec"][2]) == (12 if grid == "12 bins" else 5)
            assert point["spec"][1][0] == 0.0 and min(point["spec"][2]) >= 0.0
            assert point["wide"] is (grid == "5 bins")
            sigma = age_group_params.family_sigma(spreads, point["version"], point["group"], fit, point=point)
            assert sigma >= 0.05
        assert (np.array([p["beta"] for p in points]) == 1.0).all() == (fit == "beta1")
