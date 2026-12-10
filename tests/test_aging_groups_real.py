"""Checks of the committed real-data results of the aging_groups stage (marked `data`; AGE-01; D-01, D-02, D-03), plan 07-13.

rq2_growth/aging_groups.py is tested on a fixture in tests/test_aging_groups.py; this module reads what the real run committed under
results/rq2 as git blobs (`git show HEAD:<path>`, not the working tree, so a local rerun stays invisible until it is committed). It
checks that the four matched base models have their rows on all three versions (two fits, five bins, or an n/a with a stated reason),
that one base on no_swarm refits to the committed point values, and that the run used 200 replicates and is not provisional. No
number of a curve is quoted or asserted (D-16).

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_aging_groups_real.py -m data -q -rs
"""
import functools
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import agefit, events, exposure, params

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
FITS = ("joint", "beta1")
BASES = ("base:Llama-3.1-8B", "base:Mistral-7B", "base:Qwen2.5-7B", "base:Gemma-2-9B")
AGE_BINS = ["0-30d", "30-90d", "90-180d", "180-365d", "365d+"]
REPS = 200


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


@functools.lru_cache(maxsize=None)
def blob(path, ref="HEAD"):
    """Bytes of a repo path as committed at ref (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed_table(name):
    """A committed results/rq2 table as strings (no NA conversion), read from the HEAD blob."""
    return pd.read_csv(io.BytesIO(blob(f"results/rq2/{name}")), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def groups():
    return committed_table("aging_groups.csv")


def base_rows(groups):
    return groups[groups["group"].isin(BASES)]


def test_bases_complete(groups):
    """Four bases on three versions, two fits and five bins each; a fit without values states why; the reference bin is 1."""
    rows = base_rows(groups)
    assert set(rows["version"]) == set(load.VERSIONS) and set(rows["group"]) == set(BASES)
    assert set(rows["grid"]) == {"5 bins"} and set(rows["ref_bin"]) == {"1"} and set(rows["window"]) == {"base_25m"}
    assert set(rows["wide"]) == {"True"}
    for version in load.VERSIONS:
        for group in BASES:
            for fit in FITS:
                part = rows[(rows["version"] == version) & (rows["group"] == group) & (rows["fit"] == fit)]
                assert list(part["bin"]) == ["0", "1", "2", "3", "4"], (version, group, fit)
                assert list(part["age_bin"]) == AGE_BINS
                if part["value"].eq("").all():
                    assert part["fit_note"].ne("").all(), f"{version} {group} {fit} has no values and no reason"
                else:
                    assert part["fit_note"].eq("").all() and float(part[part["bin"] == "1"]["value"].iloc[0]) == 1.0
                    assert (part["lo"].astype(float) <= part["value"].astype(float) + 1e-9).all()
                    assert (part["value"].astype(float) <= part["hi"].astype(float) + 1e-9).all()
            beta1 = rows[(rows["version"] == version) & (rows["group"] == group) & (rows["fit"] == "beta1")]
            assert set(beta1["beta"]) == {"1"}, (version, group)  # the beta = 1 row is never n/a on these data


def test_no_claim_and_no_parameter_file_row(groups):
    """The table has no claim column, and no aging parameter file holds a group row (a group is described and not tested)."""
    assert not [c for c in groups.columns if "claim" in c.lower()]
    for version in load.VERSIONS:
        frame = pd.read_csv(io.BytesIO(blob(f"results/rq2/aging_params_{version}.csv")), dtype=str, keep_default_na=False)
        assert set(frame["group"]) == {"pooled"}, version


def test_base_point_recomputed(groups):
    """One base (Qwen2.5-7B) on no_swarm, refitted here on the same context, gives the committed point values of both fits."""
    import aging_groups
    version, label = "no_swarm", "Qwen2.5-7B"
    net = load.load_net(version, families=params.FAMILIES)
    start, end = events.family_window(load.load_net("full", families=params.FAMILIES))
    months, bounds = exposure.month_bounds(start, end)
    rep = events.replay(net, start, end, node_sec=load.supplement_sec(net))
    ctx, ages = agefit.age_context(net, rep, bounds, months, version, aging_groups.NET_KEY, edges_days=aging_groups.COARSE_EDGES)
    unit = [u for u in aging_groups.base_units(net, rep, bounds, months) if u[0] == "base:" + label]
    assert len(unit) == 1
    _, mask, window, calendar = unit[0]
    assert window == "base_25m"
    done = aging_groups.group_row(ctx, ages, mask, aging_groups.COARSE_REF_BIN, 0, calendar_mask=calendar)
    for fit in FITS:
        point = done["fits"][fit]["point"]
        committed = groups[(groups["version"] == version) & (groups["group"] == "base:" + label) & (groups["fit"] == fit)].sort_values("bin")
        assert point is not None
        values = committed["value"].astype(float).to_numpy()
        assert np.allclose(np.asarray(point["values"], float), values, rtol=1e-6, atol=0), fit
        assert float(committed["a"].iloc[0]) == pytest.approx(point["a"], rel=1e-6)
        assert float(committed["beta"].iloc[0]) == pytest.approx(point["beta"], rel=1e-6)
        assert list(committed["hits"].astype(int)) == [int(h) for h in done["hits_bin"]]
        assert int(committed["n_hits"].iloc[0]) == done["rd"]["n_hits"]


def test_groups_not_provisional(groups):
    """No row is provisional; every fit that has values used 200 replicates; the numbers file says 200 and not provisional."""
    assert set(groups["provisional"]) == {"False"}
    with_values = groups[groups["value"] != ""]
    assert set(with_values["n_boot"]) == {str(REPS)}
    assert (with_values["n_boot_failed"].astype(int) <= REPS // 10).all()
    numbers = committed_table("numbers_aging_groups.csv")
    run = numbers[numbers["version"] == ""].set_index("name")["value"]
    assert run["n_reps"] == str(REPS) and run["provisional"] == "False"
