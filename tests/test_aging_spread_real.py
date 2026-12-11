"""Checks of the committed real-data second fitness reading (marked `data`; AGE-01; D-05, T-07-08, T-07-09), plan 07-05.

rq2_growth/aging_spread.py is tested on a fixture in tests/test_aging_spread.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the spread file has every version x kernel row x (pooled + four matched bases) and 20 null networks per version and row,
that the plain values are those of the committed Phase 6 pooled rows (quoted, not recomputed), that the aging point id of each row is
the one of the committed aging parameter file, that the beta = 1 pooled row feeds the M3 spread reader when its phi is positive, and
that no label and no provisional row is anywhere (the second reading is secondary, D-05; the committed run is the full run). No
number of the reading is asserted here (D-16): the values are whatever the committed run measured.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_spread_real.py -m data -q -rs
"""
import functools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import aging_fitness, aging_params, aging_sim, fitness_params, params

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
FITS = ("joint", "beta1")
N_NULL = 20


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    """The spread frame (through the refusing reader), the null table (text) and the aging parameter frames, all as committed at HEAD."""
    base = tmp_path_factory.mktemp("aging_spread_committed")
    spread_path = base / "aging_fitness.csv"
    spread_path.write_bytes(blob("results/rq2/aging_fitness.csv"))
    null_path = base / "aging_spread_null.csv"
    null_path.write_bytes(blob("results/rq2/aging_spread_null.csv"))
    frames = {}
    for version in load.VERSIONS:
        path = base / f"aging_params_{version}.csv"
        path.write_bytes(blob(f"results/rq2/aging_params_{version}.csv"))
        frames[version] = aging_params.read_aging_params(version, path=path)
    return {"spread": aging_fitness.read_spread(spread_path), "null": pd.read_csv(null_path, dtype=str, keep_default_na=False),
            "aging": frames, "base": base}


def test_rows_complete(committed):
    """3 versions x 2 kernel rows x (pooled + 4 bases), and 20 null networks per version and row."""
    spread, null = committed["spread"], committed["null"]
    assert len(spread) == len(load.VERSIONS) * len(FITS) * len(aging_fitness.GROUPS)
    for version in load.VERSIONS:
        for fit in FITS:
            part = spread[(spread["version"] == version) & (spread["kernel_fit"] == fit)]
            assert list(part["group"]) == list(aging_fitness.GROUPS), (version, fit)
            seeds = null[(null["version"] == version) & (null["kernel_fit"] == fit)]["seed"].astype(int).tolist()
            assert seeds == list(aging_sim.NULL_SEEDS), (version, fit)
    pooled = spread[spread["group"] == "pooled"]
    assert pooled["phi_null_max"].notna().all() and pooled["phi_rank_p"].notna().all()
    bases = spread[spread["group"] != "pooled"]
    assert bases[["phi_null_max", "gain_null_max", "phi_rank_p"]].isna().all().all()


def test_plain_values_match_phase6(committed):
    """phi_plain and gain_plain of each pooled row are the pooled row of the committed fitness_{version}.csv."""
    spread = committed["spread"]
    for version in load.VERSIONS:
        path = committed["base"] / f"fitness_{version}.csv"
        path.write_bytes(blob(f"results/rq2/fitness_{version}.csv"))
        plain = aging_fitness.plain_values(version, path=path)
        rows = spread[(spread["version"] == version) & (spread["group"] == "pooled")]
        assert len(rows) == 2
        np.testing.assert_allclose(rows["phi_plain"].to_numpy(float), plain["phi"], rtol=1e-6)
        np.testing.assert_allclose(rows["gain_plain"].to_numpy(float), plain["gain"], rtol=1e-6)
        others = spread[(spread["version"] == version) & (spread["group"] != "pooled")]
        assert others[["phi_plain", "gain_plain"]].isna().all().all()


def test_point_id_matches_params(committed):
    """Each row's aging_point_id, a and beta are those of the committed aging parameter file for its fit."""
    spread = committed["spread"]
    for version in load.VERSIONS:
        for fit in FITS:
            rows = aging_params.fit_rows(committed["aging"][version], fit)
            point = aging_params.kernel_point(rows)
            part = spread[(spread["version"] == version) & (spread["kernel_fit"] == fit)]
            assert set(part["aging_point_id"]) == {aging_params.point_id(rows)}, (version, fit)
            np.testing.assert_allclose(part["a"].to_numpy(float), point["a"], rtol=1e-6)
            np.testing.assert_allclose(part["beta"].to_numpy(float), point["beta"], rtol=1e-6)


def test_spread_feeds_m3(committed):
    """The beta = 1 pooled row of every version gives a fitness spec the simulator takes when its phi is positive."""
    frame = committed["spread"]
    for version in load.VERSIONS:
        row = aging_fitness.spread_row(frame, version, "beta1")
        assert row["phi_converged"] in (True, False)
        if not (float(row["phi"]) > 0):
            continue
        spec = fitness_params.eta_spec(row)
        assert spec[0] in ("gamma", "lognormal")
        sigma = aging_sim.plantable_sigma(row)
        assert sigma is None or sigma >= aging_sim.SIGMA_PLANT_MIN


def test_no_label_and_no_provisional(committed):
    """No column names a label, every row says secondary, and the committed run is the full one (no provisional row, 20 seeds)."""
    spread, null = committed["spread"], committed["null"]
    for frame in (spread, null):
        assert not [c for c in frame.columns if "label" in c.lower()]
    assert set(spread["reading"]) == {"secondary"}
    assert not spread["provisional"].astype(bool).any()
    assert set(null["provisional"]) == {"False"}
    numbers_path = committed["base"] / "numbers_aging_spread.csv"
    numbers_path.write_bytes(blob("results/rq2/numbers_aging_spread.csv"))
    names = pd.read_csv(numbers_path, dtype=str, keep_default_na=False)["name"]
    assert not [n for n in names if "label" in n.lower()]
    text = blob("results/rq2/aging_spread.md").decode("utf-8")
    assert "carries no label" in text and "This run is provisional" not in text


# ================================================================ plan 07-14: the second reading per family
FAMILIES = tuple(params.FAMILIES)
FAMILY_MIN_SELECTED, FAMILY_MIN_POST_HITS = 100, 1000  # written independently of the stage
GRID_NAMES = ("12 bins", "5 bins", "none")


@pytest.fixture(scope="module")
def family(committed):
    """The committed family file, the committed aging_groups.csv family rows and the family rows of fitness_{version}.csv, all as text at HEAD."""
    import io
    table = pd.read_csv(io.BytesIO(blob("results/rq2/aging_spread_families.csv")), dtype=str, keep_default_na=False)
    groups = pd.read_csv(io.BytesIO(blob("results/rq2/aging_groups.csv")), dtype=str, keep_default_na=False)
    plain = {}
    for version in load.VERSIONS:
        path = committed["base"] / f"fitness_{version}.csv"
        path.write_bytes(blob(f"results/rq2/fitness_{version}.csv"))
        plain[version] = {f: aging_fitness.plain_values(version, path=path, reading=f) for f in FAMILIES}
    return {"table": table, "groups": groups, "plain": plain}


def test_family_spread_complete(family):
    """3 versions x 4 families x 2 kernel rows, secondary, no null, no provisional row; the grid is that of aging_groups.csv; the plain values are
    those of the family's Phase 6 row; a value is empty exactly where its count is below the cut-off, and the fit of a row is that of aging_groups.csv."""
    table, groups = family["table"], family["groups"]
    assert len(table) == len(load.VERSIONS) * len(FITS) * len(FAMILIES)
    assert not [c for c in table.columns if "label" in c.lower()]
    assert set(table["reading"]) == {"secondary"} and set(table["provisional"]) == {"False"}
    for column in ("phi_null_p97_5", "phi_null_max", "gain_null_max", "phi_rank_p", "aging_point_id"):
        assert set(table[column]) == {""}, column
    for version in load.VERSIONS:
        for fit in FITS:
            part = table[(table["version"] == version) & (table["kernel_fit"] == fit)]
            assert list(part["group"]) == list(FAMILIES), (version, fit)
        for name in FAMILIES:
            rows = table[(table["version"] == version) & (table["group"] == name)]
            ref = groups[(groups["version"] == version) & (groups["group"] == name)]
            assert set(rows["grid"]) == set(ref["grid"]) and set(rows["grid"]) <= set(GRID_NAMES), (version, name)
            np.testing.assert_allclose(rows["phi_plain"].astype(float), family["plain"][version][name]["phi"], rtol=1e-6)
            np.testing.assert_allclose(rows["gain_plain"].astype(float), family["plain"][version][name]["gain"], rtol=1e-6)
            for _, row in rows.iterrows():
                if row["a"] == "":
                    assert row["phi"] == "" and row["gain"] == "" and row["fit_note"] != "", (version, name, row["kernel_fit"])
                    continue
                joint = ref[ref["fit"] == row["kernel_fit"]].iloc[0]  # the aging rows of the families fitted the same parents on the same grid
                np.testing.assert_allclose([float(row["a"]), float(row["beta"])], [float(joint["a"]), float(joint["beta"])], rtol=1e-5)
    thin_phi = table["n_selected"].astype(int) < FAMILY_MIN_SELECTED
    thin_gain = table["n_post_hits"].astype(int) < FAMILY_MIN_POST_HITS
    has_fit = table["a"] != ""
    assert ((table["phi"] == "") == (thin_phi | ~has_fit)).all() and ((table["gain"] == "") == (thin_gain | ~has_fit | table["fit_note"].str.startswith("pre-cutoff: "))).all()
    assert (table["n_pool"].astype(int) > 0).all() and (table["n_hits"].astype(int) > 0).all()


def test_families_stay_out_of_the_m3_file(committed, family):
    """The family rows are in their own file: the pooled spread file the M3 reader takes still has exactly pooled and the four bases."""
    spread = committed["spread"]
    assert set(spread["group"]) == set(aging_fitness.GROUPS) and not (set(spread["group"]) & set(FAMILIES))
    assert not (set(family["table"]["group"]) & set(aging_fitness.GROUPS))
    text = blob("results/rq2/aging_spread_families.md").decode("utf-8")
    assert "described and not tested" in text and "not part of the decision rule" in text
