"""Cross-stage checks of the committed Phase 5 outputs (marked `data`; KERN-02 to KERN-08, SC4; D-04, D-15).

The six stages (kernel_families, kernel_recovery, kernel_official, kernel_age, kernel_fe, kernel_sensitivity) are tested one by one
in their own modules; this module reads what they committed under results/rq2 as git blobs (`git show HEAD:results/rq2/<file>`, not
the working tree, because git on Windows may rewrite line endings in checkouts) and checks that the files agree with each other. Because the files are read at HEAD, a local rerun of a
stage stays invisible to this module until it is committed, and the module fails without git history (a source export); both are by
design (IN-11). It checks:

  - every table with a version column holds all three versions of load.VERSIONS (a table split by version has one file per version);
  - the four matched base models appear in every stage that fits groups (the project's coverage rule);
  - every table with an official_md5 column carries the md5 of the frozen official list;
  - the primary row of each params file equals the pooled headline reference row of the robustness table;
  - there is one numbers_kernel_*.csv per stage, and every Phase 5 file under results/rq2 is named in some stage's OUTPUTS constant
    and the other way round (the OUTPUTS constants are read with ast from the stage files; the stages are not imported);
  - SC4 / D-15: every table on the real data reports its edge-use share.

Run from the repo root after activating the venv and copying the data (see data/README.md):

    python -m pytest tests/test_kernel_phase_real.py -m data -q
"""
import ast
import functools
import json
import subprocess
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import load
from rq2lib import params

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "rq2_growth"
SIDECAR = STAGE_DIR / "external" / "official_list.provenance.json"
STAGES = ("kernel_families", "kernel_recovery", "kernel_official", "kernel_age", "kernel_fe", "kernel_sensitivity")
PHASE5_PREFIXES = ("params_", "kernel_", "numbers_kernel_")  # the file names the Phase 5 stages own under results/rq2
BASE_GROUPS = tuple("base:" + label for label in params.BASE_LABELS)
# SC4 / D-15 exemption: the rows of these tables are estimates on simulated networks (SC2); they use no edge of the frozen data,
# so an edge-use share is not defined for them.
EDGE_USE_EXEMPT = ("kernel_recovery.csv", "kernel_recovery_tolerances.csv", "numbers_kernel_recovery.csv")


@pytest.fixture(scope="module", autouse=True)
def frozen_inputs_ok():
    """Fail the whole module on any verify_data FAIL row (the committed outputs are only meaningful for the frozen data)."""
    bad = [f"{name}: {detail}" for status, name, detail in load.verify_data() if status == "FAIL"]
    if bad:
        pytest.fail("frozen files in data/ do not match MANIFEST.txt:\n  " + "\n  ".join(bad), pytrace=False)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def committed(name):
    """Bytes of results/rq2/<name> as committed at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout


def committed_names():
    """Names of the committed files under results/rq2 that the Phase 5 stages own."""
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD", "--", "results/rq2"], capture_output=True, text=True,
                         encoding="utf-8", cwd=ROOT)
    assert out.returncode == 0, out.stderr
    names = (Path(line).name for line in out.stdout.splitlines() if line.strip())
    return sorted(n for n in names if n.startswith(PHASE5_PREFIXES))


def frame(name):
    """A committed csv as text cells (dtype=str, keep_default_na=False), so no cell is guessed."""
    return pd.read_csv(StringIO(committed(name).decode("utf-8")), dtype=str, keep_default_na=False)


def stage_outputs(stage):
    """The OUTPUTS constant of rq2_growth/<stage>.py, evaluated from its source with only load in scope (the stage is not imported)."""
    tree = ast.parse((STAGE_DIR / f"{stage}.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "OUTPUTS" for t in node.targets):
            names = eval(compile(ast.Expression(node.value), f"{stage}.py", "eval"), {"__builtins__": {"tuple": tuple}, "load": load})
            return tuple(names)
    pytest.fail(f"{stage}.py has no top-level OUTPUTS constant")


def all_outputs():
    return {stage: stage_outputs(stage) for stage in STAGES}


def csv_outputs():
    """[(stage, file name)] of every .csv named in a Phase 5 OUTPUTS constant."""
    return [(stage, name) for stage, names in all_outputs().items() for name in names if name.endswith(".csv")]


def per_version_split(name):
    """(table, version) when the file name ends with _<version> (one file per version), else None."""
    stem = name[:-len(".csv")]
    for version in load.VERSIONS:
        if stem.endswith("_" + version):
            return stem[:-len(version) - 1], version
    return None


def tables_with_column(column):
    return [name for _, name in csv_outputs() if column in frame(name).columns]


# ---------------------------------------------------------------- the tests
def test_versions_everywhere():
    """Every table with a version column holds all three versions; a table split by version has one file per version, each its own."""
    split = {}
    for _, name in csv_outputs():
        table = frame(name)
        if "version" not in table.columns:
            continue
        parts = per_version_split(name)
        if parts is None:
            seen = set(table["version"]) - {""}  # a numbers file has version-free rows for its settings
            assert seen == set(load.VERSIONS), f"{name}: versions {sorted(seen)}"
        else:
            assert set(table["version"]) == {parts[1]}, f"{name}: versions {sorted(set(table['version']))}"
            split.setdefault(parts[0], set()).add(parts[1])
    assert split, "no table split by version found"
    for table, versions in split.items():
        assert versions == set(load.VERSIONS), f"{table}: files for {sorted(versions)}"


def group_set(pattern_names):
    """{version: set of group labels} over the committed files of the given names."""
    seen = {}
    for name in pattern_names:
        table = frame(name)
        for version, rows in table.groupby("version"):
            seen.setdefault(version, set()).update(rows["group"])
    return seen


COVERAGE = {  # the stage's group-carrying tables
    "kernel_families (params)": [f"params_{v}.csv" for v in load.VERSIONS],
    "kernel_official": [f"kernel_official_{v}.csv" for v in load.VERSIONS],
    "kernel_age_fits": [f"kernel_age_fits_{v}.csv" for v in load.VERSIONS],
    "kernel_fe": ["kernel_fe.csv"],
    "kernel_sensitivity": ["kernel_sensitivity.csv"],
}


def test_coverage_every_block():
    """The four matched base models and the pooled group appear on every version of every stage that fits groups."""
    for block, names in sorted(COVERAGE.items()):
        seen = group_set(names)
        assert set(seen) == set(load.VERSIONS), block
        for version, groups in seen.items():
            missing = [g for g in BASE_GROUPS + ("pooled",) if g not in groups]
            assert not missing, f"{block} {version}: groups missing {missing}"


def test_md5_stamps():
    """Every committed table with an official_md5 column carries the md5 of the frozen official list, on every row."""
    want = json.loads(SIDECAR.read_text(encoding="utf-8"))["csv_md5"]
    stamped = tables_with_column("official_md5")
    assert len(stamped) >= 10, stamped
    for name in stamped:
        table = frame(name)
        assert len(table) > 0, name
        assert set(table["official_md5"]) == {want}, f"{name}: {sorted(set(table['official_md5']))}"


def test_primary_row_matches_robustness_reference(tmp_path):
    """The params primary row (read through params.primary_row) equals the pooled headline row of the robustness table."""
    sens = frame("kernel_sensitivity.csv")
    for version in load.VERSIONS:
        path = tmp_path / f"params_{version}.csv"
        path.write_bytes(committed(f"params_{version}.csv"))
        primary = params.primary_row(version, path)
        assert (primary["group"], primary["series"], primary["fit"], primary["window"]) == params.PRIMARY
        rows = sens[(sens["version"] == version) & (sens["run"] == "headline") & (sens["group"] == "pooled")
                    & (sens["series"] == "all") & (sens["fit"] == "headline") & (sens["window"] == "family")]
        assert len(rows) == 1, f"{version}: {len(rows)} reference rows"
        ref = rows.iloc[0]
        for column in ("a", "beta", "a_lo", "a_hi", "beta_lo", "beta_hi", "edge_use_share"):
            assert float(ref[column]) == pytest.approx(float(primary[column]), rel=1e-7), f"{version} {column}"
        for column in ("k_trunc", "n_hits", "n_edges_pool", "n_boot"):
            assert int(ref[column]) == int(primary[column]), f"{version} {column}"


def test_numbers_file_per_stage():
    """One numbers_kernel_<stage>.csv per Phase 5 stage, committed, listed in its stage's OUTPUTS and carrying that stage's name."""
    committed_numbers = {n for n in committed_names() if n.startswith("numbers_kernel_")}
    want = {f"numbers_{stage}.csv" for stage in STAGES}
    assert committed_numbers == want
    for stage, names in all_outputs().items():
        assert f"numbers_{stage}.csv" in names, stage
        table = frame(f"numbers_{stage}.csv")
        assert list(table.columns) == ["stage", "version", "family", "series", "name", "value"], stage
        assert set(table["stage"]) == {stage}, stage


def test_outputs_listed():
    """Every committed params_, kernel_ and numbers_kernel_ file is named in some stage's OUTPUTS, and every OUTPUTS name is committed."""
    listed = set()
    for stage, names in all_outputs().items():
        listed.update(names)
    on_disk = set(committed_names())
    assert on_disk - listed == set(), f"committed but in no OUTPUTS: {sorted(on_disk - listed)}"
    assert listed - on_disk == set(), f"in OUTPUTS but not committed: {sorted(listed - on_disk)}"


def share_values(table, label):
    """The edge_use_share cells of a wide table as floats (empty cells skipped); every one must lie in [0, 1]."""
    cells = table["edge_use_share"]
    values = pd.to_numeric(cells[cells != ""])
    bad = values[(values < 0) | (values > 1)]
    assert bad.empty, f"{label}: edge_use_share outside [0, 1]: {bad.tolist()[:5]}"
    return cells != ""


def test_edge_use_share_everywhere():
    """SC4, D-15: every committed Phase 5 csv on the real data reports its edge-use share, except the simulated kernel_recovery tables."""
    recovery = {n for n in committed_names() if n.startswith(("kernel_recovery", "numbers_kernel_recovery")) and n.endswith(".csv")}
    assert set(EDGE_USE_EXEMPT) == recovery, "the exemption is exactly the kernel_recovery tables"
    for name in EDGE_USE_EXEMPT:
        table = frame(name)
        if name.startswith("numbers_"):
            assert not table["name"].str.contains("edge_use_share").any(), name
        else:
            assert "edge_use_share" not in table.columns, name
    checked = 0
    for _, name in csv_outputs():
        if name in EDGE_USE_EXEMPT:
            continue
        table = frame(name)
        if name.startswith("numbers_kernel_"):
            rows = table[table["name"].str.contains("edge_use_share")]
            values = pd.to_numeric(rows["value"])
            assert values.between(0, 1).all(), f"{name}: edge_use_share outside [0, 1]"
            assert set(rows["version"]) >= set(load.VERSIONS), f"{name}: no edge_use_share row for {set(load.VERSIONS) - set(rows['version'])}"
        else:
            assert "edge_use_share" in table.columns, f"{name}: no edge_use_share column"
            filled = share_values(table, name)
            if "n_edges_pool" in table.columns:
                positive = pd.to_numeric(table["n_edges_pool"]) > 0
                assert filled[positive].all(), f"{name}: {int((positive & ~filled).sum())} rows with n_edges_pool > 0 and no edge_use_share"
            if "version" in table.columns:
                for version, rows in table.groupby("version"):
                    assert filled[rows.index].any(), f"{name}: no edge_use_share for {version}"
            else:
                assert filled.any(), name
        checked += 1
    assert checked >= 20, checked


def test_every_committed_table_reads_through_its_documented_route(tmp_path):
    """README hand-off (WR-02): params_* through read_params, kernel_official_* through read_official, kernel_sensitivity through read_sensitivity."""
    for version in load.VERSIONS:
        for name, reader in ((f"params_{version}.csv", lambda p: params.read_params(version, p)),
                             (f"kernel_official_{version}.csv", lambda p: params.read_official(version, p))):
            path = tmp_path / name
            path.write_bytes(committed(name))
            table = reader(path)
            assert len(table) > 0 and set(table["version"]) == {version}, name
            assert str(table["n_hits"].dtype) == "Int64" and table["beta"].dtype == "float64", name
    path = tmp_path / "kernel_sensitivity.csv"
    path.write_bytes(committed("kernel_sensitivity.csv"))
    sens = params.read_sensitivity(path)
    assert set(sens["version"]) == set(load.VERSIONS) and str(sens["hits_removed"].dtype) == "Int64"
    assert sens["delta_beta"].dtype == "float64" and sens["delta_beta_lo"].dtype == "float64" and sens["delta_beta_hi"].dtype == "float64"
