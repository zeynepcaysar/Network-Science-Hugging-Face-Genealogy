"""Checks of the committed aging note and of the stamps that tie it to the aging parameter files (marked `data`; AGE-01; D-15), plan 07-13.

The note itself is tested on hand-made files in tests/test_aging_note.py. This module reads what was committed (results/rq2/ at HEAD, as git
blobs, so a local rerun stays invisible until it is committed): the aging_point_id of every consumer of the aging parameter files equals the
point_id of the rows of the fit it used (the mapping is written out here, so a consumer that read another fit, or an older file, fails),
the committed note holds the held-out declaration word for word, and no committed numbers file of an aging stage holds a held-out name.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_note_real.py -m data -q -rs
"""
import csv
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
