"""Real-data guards of the committed headline kernel outputs (marked `data`; KERN-02, KERN-03, KERN-04, D-01 to D-10, SC4).

The committed files are read as git blobs (`git show HEAD:results/rq2/<file>`), not from the working tree, because git on Windows may
rewrite line endings in checkouts. The tests pin the layout of the three parameter files (the Phase 6 to 8 contract, D-04), the stamps
(replicate counts, md5s of the official list and the date supplement, provisional False), the pooled point estimates against the
research values, the joint base test table, the edge-use shares (SC4, D-15) and the wording of the note. test_pooled_rows_reproduce
(also marked `slow`) reruns the pooled group at the full replicate counts into a temporary folder and compares every numeric column
of the pooled rows with the committed ones: the replicate streams depend only on (version, net key, replicate), so they must agree.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_kernel_families_real.py -m data -q

The reproduction takes a few minutes (it recomputes the pooled rows of three versions).
"""
import json
import os
import re
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import load
from rq2lib import params

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "rq2_growth" / "kernel_families.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
OFFICIAL_SIDECAR = ROOT / "rq2_growth" / "external" / "official_list.provenance.json"
SUPPLEMENT_SIDECAR = ROOT / "data_supplement" / "date_supplement.provenance.json"

# written independently of the stage (not imported from it)
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
BASES = ("base:Llama-3.1-8B", "base:Mistral-7B", "base:Qwen2.5-7B", "base:Gemma-2-9B")
POOLED_BETA = {"full": 1.0120, "no_swarm": 1.0088, "quant_collapsed": 1.0015}  # research values (Pattern 3)
POOLED_K_TRUNC = {"full": 3077, "no_swarm": 2051, "quant_collapsed": 3077}
N_BOOT, N_BOOT_SENS = "1000", "200"
FORBIDDEN = re.compile(r"\b(confirm|confirms|confirmed|confirmation|prove|proves|proved|proven|proof)\b", re.IGNORECASE)
TEXT_ONLY = ("version", "group", "series", "fit", "window", "fit_note", "ci_type", "window_start", "window_end", "dates",
             "official_md5", "supplement_md5", "provisional", "is_primary", "a_at_bound", "converged", "point_outside_iqr")


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row or when the frozen official list does not pass --check."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)
    check = subprocess.run([sys.executable, str(FREEZE), "--check"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if check.returncode != 0:
        pytest.fail("freeze_official.py --check failed:\n" + check.stdout + check.stderr, pytrace=False)


def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def frame_of(name):
    """A committed CSV as text cells (no type guessing)."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


def share_ok(frame):
    """edge_use_share = n_hits / n_edges_pool on every row with a pool, to the 8 digits that are written."""
    pool = frame.n_edges_pool.astype(float)
    use = pool > 0
    want = frame.n_hits.astype(float)[use] / pool[use]
    return np.allclose(frame.edge_use_share[use].astype(float), want, rtol=1e-7)


def test_committed_params_contract():
    """D-04: the layout, one primary row, final (not provisional), replicate counts, the grid, the md5 stamps, SC4 edge use."""
    official = json.loads(OFFICIAL_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    supplement = json.loads(SUPPLEMENT_SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    for version in VERSIONS:
        frame = frame_of(f"params_{version}.csv")
        assert list(frame.columns) == list(params.PARAM_COLUMNS), version
        assert (frame.version == version).all()
        assert int((frame.is_primary == "True").sum()) == 1
        primary = frame[frame.is_primary == "True"].iloc[0]
        assert (primary.group, primary.series, primary.fit, primary.window) == params.PRIMARY
        assert set(frame.provisional) == {"False"}
        assert set(frame.n_boot[frame.fit == "headline"]) == {N_BOOT} and set(frame.n_boot[frame.fit == "all_k"]) == {N_BOOT_SENS}
        assert set(frame.official_md5) == {official} and set(frame.supplement_md5) == {supplement}
        assert set(frame.ci_type) == {"percentile_two_way"} and set(frame.dates) == {"supplement"}
        assert set(frame.group) == set(params.GROUP_ORDER)
        for group in FAMILIES + ("pooled", "whole"):
            sub = frame[frame.group == group]
            assert set(sub.series) == {"all", "community"} and set(sub.window) == {"family"}, (version, group)
        for group in BASES:
            sub = frame[frame.group == group]
            assert set(sub.series) == {"all", "community"} and set(sub.window) == {"base_25m", "lifetime"}, (version, group)
        assert len(frame) == 2 * 2 * (6 + 2 * 4)  # (4 families, pooled, whole at 1 window; 4 bases at 2) x 2 series x 2 fits
        whole = frame[frame.group == "whole"]
        assert set(whole.k_min) == {"1"} and set(whole.pi0) == {""}
        assert share_ok(frame), version
        bins, diag = frame_of(f"kernel_families_bins_{version}.csv"), frame_of(f"kernel_families_diag_{version}.csv")
        for fit, other in (("all_k", bins), ("headline", diag)):
            ref = frame[frame.fit == fit].set_index(["group", "series", "window"]).edge_use_share
            for key, rows in other.groupby(["group", "series", "window"], sort=False):
                assert set(rows.edge_use_share) == {ref[key]}, (version, fit, key)
        head = frame[frame.fit == "headline"]
        assert (head.n_boot_failed.astype(int) <= 0.01 * int(N_BOOT)).all(), version
        # replicates that failed the gradient test stay in the limits; more than 5% of them would make a row's interval rough (IN-05)
        assert (head.n_boot_unconverged.astype(int) <= 0.05 * int(N_BOOT)).all(), version


def test_committed_pooled_values():
    """The primary row reproduces the research values: beta within 0.002, k_trunc exactly."""
    for version in VERSIONS:
        frame = frame_of(f"params_{version}.csv")
        row = frame[frame.is_primary == "True"].iloc[0]
        assert row.fit_note == ""
        assert abs(float(row.beta) - POOLED_BETA[version]) <= 0.002, (version, row.beta)
        assert int(row.k_trunc) == POOLED_K_TRUNC[version], (version, row.k_trunc)


def test_committed_tests_table():
    """D-10: 18 rows, the verdict read from the adjusted p only, the summed edge use of each joint fit."""
    tests = frame_of("kernel_families_tests.csv")
    assert len(tests) == 18 and set(tests.version) == set(VERSIONS) and set(tests.df) == {"3"}
    assert set(zip(tests.series, tests.window)) == {("all", "base_25m"), ("all", "lifetime"), ("community", "base_25m")}
    assert set(tests.test) == {"bases_beta_equal", "bases_a_equal"}
    for _, row in tests.iterrows():
        if row.p_adj == "":
            assert row.verdict == "not tested" and row.note != ""
        else:
            assert row.verdict == ("differ" if float(row.p_adj) < 0.05 else "no detected difference")
        if row.note == "a on bound":
            assert row.lr_adj == ""
    assert share_ok(tests)
    for version in VERSIONS:
        params_v = frame_of(f"params_{version}.csv")
        head = params_v[(params_v.fit == "headline") & params_v.group.isin(BASES)]
        for _, row in tests[tests.version == version].iterrows():
            rows = head[(head.series == row.series) & (head.window == row.window)]
            assert (int(row.n_hits), int(row.n_edges_pool)) == (int(rows.n_hits.astype(int).sum()), int(rows.n_edges_pool.astype(int).sum()))


def test_committed_note():
    """The D-02 sentence for no_swarm is there, the wording claims no proof, and the figures the note embeds are committed."""
    text = committed("kernel_families.md").decode("utf-8")
    headline = [line for line in text.splitlines() if line.startswith("**Headline (no_swarm")]
    assert len(headline) == 1
    assert "degree-dependent attachment with exponent beta" in headline[0] and "kernel_age.md" in headline[0]
    assert "naive: events treated as independent" in headline[0]
    assert FORBIDDEN.findall(text) == []
    assert "MIN_PARENTS 30" in text and "two roots" in text and "only the joint test supports a difference statement" in text
    assert "point fits of the group tests (free, shared beta, shared a and beta) are scanned" in text  # WR-03
    assert "of the params files has bootstrap replicates that failed" in text or "the row of the params files with the most bootstrap" in text  # IN-04
    assert committed("kernel_families_pi_k.png")[:8] == b"\x89PNG\r\n\x1a\n"
    assert committed("kernel_families_bases.png")[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.slow
def test_pooled_rows_reproduce(tmp_path):
    """Rerun the pooled group at the full replicate counts into a temporary folder: the pooled rows equal the committed ones."""
    env = {k: v for k, v in os.environ.items() if k not in ("HFG_DATA", "HFG_RESULTS", "PYTHONPATH")}
    env["HFG_RESULTS"] = str(tmp_path)
    done = subprocess.run([sys.executable, str(STAGE), "--groups", "pooled", "--provisional", "--max-workers", "3"],
                          capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    for version in VERSIONS:
        new = pd.read_csv(tmp_path / "rq2" / f"params_{version}.csv", dtype=str, keep_default_na=False)
        old = frame_of(f"params_{version}.csv")
        new, old = (f[f.group == "pooled"].reset_index(drop=True) for f in (new, old))
        assert len(new) == len(old) == 4 and list(new.columns) == list(old.columns)
        for column in old.columns:
            if column == "provisional":
                assert set(new[column]) == {"True"}  # the rerun is a subset run; the committed rows are final
            elif column in TEXT_ONLY:
                assert (new[column] == old[column]).all(), (version, column)
            else:
                a, b = pd.to_numeric(new[column]), pd.to_numeric(old[column])
                np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, equal_nan=True, err_msg=f"{version} {column}")
