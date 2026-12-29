"""Tests of rq2_growth/rq2lib/aging_caveats.py: the shared caveat sentences of the Phase 7 notes that apply the aging curve.

read_cut reads the degree cut of the curve (k_trunc and hit_share of the joint headline rows) from numbers_aging.csv; cut_sentence and
step_lag_sentence build the two sentences of the stage notes from committed numbers files. The reads are tested on hand-made numbers files; the
data test compares the cut with the committed aging parameter files.

Run from the repo root after activating the venv:  python -m pytest tests/test_aging_caveats.py -q
"""
import pytest

from rq2lib import aging_caveats, aging_params

VERSIONS = ("full", "no_swarm", "quant_collapsed")
CUT = {"full": (2051, 0.67444613), "no_swarm": (2051, 0.86650844), "quant_collapsed": (3077, 0.66330228)}
LINES = ("stage,version,family,series,name,value",)


def write_aging(folder, drop=None):
    """A numbers_aging.csv with the joint headline cut of every version and the rows around them that must not be read (other fit, other series)."""
    rows = list(LINES)
    for version, (k, share) in CUT.items():
        rows += [f"aging,{version},beta1,headline,k_trunc,999", f"aging,{version},joint,first_bin_reference,k_trunc,998",
                 f"aging,{version},joint,headline,k_trunc,{k}", f"aging,{version},joint,headline,hit_share,{share}"]
    rows = [r for r in rows if drop is None or drop not in r]
    (folder / "numbers_aging.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_read_cut_fixture(tmp_path):
    """read_cut gives k_trunc as an int and hit_share as a float of the joint headline rows, by version; a missing file, version or row raises
    a ValueError that names numbers_aging.csv."""
    write_aging(tmp_path)
    got = aging_caveats.read_cut(VERSIONS, tmp_path)
    assert got == {v: {"aging_k_trunc": k, "aging_hit_share": share} for v, (k, share) in CUT.items()}
    assert isinstance(got["full"]["aging_k_trunc"], int) and isinstance(got["full"]["aging_hit_share"], float)
    assert list(aging_caveats.read_cut(("no_swarm",), tmp_path)) == ["no_swarm"]
    with pytest.raises(ValueError, match="numbers_aging.csv"):
        aging_caveats.read_cut(VERSIONS, tmp_path / "nowhere")
    with pytest.raises(ValueError, match="numbers_aging.csv"):
        aging_caveats.read_cut(("full", "other"), tmp_path)
    write_aging(tmp_path, drop="no_swarm,joint,headline,hit_share")
    with pytest.raises(ValueError, match="numbers_aging.csv"):
        aging_caveats.read_cut(VERSIONS, tmp_path)
    (tmp_path / "numbers_aging.csv").write_text("\n".join(LINES) + "\naging,full,joint,headline,k_trunc,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="numbers_aging.csv"):
        aging_caveats.read_cut(("full",), tmp_path)


@pytest.mark.data
def test_read_cut_matches_fit_rows():
    """On the committed files read_cut equals the k_trunc and hit_share of the joint rows of aging_params_{version}.csv: 2,051 on full and
    no_swarm, 3,077 on quant_collapsed."""
    got = aging_caveats.read_cut(VERSIONS)
    for version in VERSIONS:
        row = aging_params.fit_rows(aging_params.read_aging_params(version), "joint").iloc[0]
        assert got[version]["aging_k_trunc"] == int(row["k_trunc"])
        assert got[version]["aging_hit_share"] == pytest.approx(float(row["hit_share"]), rel=1e-7)
    assert [got[v]["aging_k_trunc"] for v in VERSIONS] == [2051, 2051, 3077]



def test_cut_sentence_builder():
    """One sentence that names k_trunc per version with its hit share, says the curve is applied above the cut where it was not fitted so that it
    is extrapolated for the largest hubs, and that this changes no value of the note; the subject names what the curve is behind."""
    cut = {v: {"aging_k_trunc": k, "aging_hit_share": share} for v, (k, share) in CUT.items()}
    text = aging_caveats.cut_sentence("the predicted shares", cut, VERSIONS)
    assert text.startswith("The aging curve behind the predicted shares is fitted only on parent-moments with at most k_trunc children")
    for part in ("2,051 children on `full`, holding 67.4% of the edges", "2,051 children on `no_swarm`, holding 86.7% of the edges",
                 "3,077 children on `quant_collapsed`, holding 66.3% of the edges"):
        assert part in text, part
    for phrase in ("applied above the cut, where it was not fitted", "extrapolated for the largest hubs", "changes no value of this note"):
        assert phrase in text, phrase
    assert "\n" not in text and text.endswith(".") and text.count(". ") == 0
    other = aging_caveats.cut_sentence("the networks of this note", {"full": cut["full"]}, ("full",))
    assert "behind the networks of this note" in other and "no_swarm" not in other


def write_recovery(folder, drop=None, bins=None, provisional="False", passes="1"):
    """A numbers_aging_recovery.csv with the stage-wide steps and the default-step errors of bins 0 and 1 of both settings on three versions,
    and the two rows that say what the stage was: provisional (False or True) and stage_passes (1 or 0); None leaves a row out."""
    rows = list(LINES) + ["aging_recovery,,,,default_step,0.01", "aging_recovery,,,,recovery_step,0.00125"]
    rows += [f"aging_recovery,,,,{name},{value}" for name, value in (("provisional", provisional), ("stage_passes", passes)) if value is not None]
    errors = bins or {"full": (0.031, 0.012), "no_swarm": (0.045, 0.008), "quant_collapsed": (0.052, 0.014)}
    for version, (b0, b1) in errors.items():
        for setting, scale in (("step_beta1", 1.0), ("step_joint", 1.2)):
            rows += [f"aging_recovery,{version},pooled,{setting},bin0_default_rel_error,{b0 * scale:.6g}",
                     f"aging_recovery,{version},pooled,{setting},bin1_default_rel_error,{b1 * scale:.6g}"]
    rows = [r for r in rows if drop is None or drop not in r]
    (folder / "numbers_aging_recovery.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_step_lag_sentence_builder(tmp_path):
    """The range over versions and settings of the mean relative error of bins 0 and 1 at the default step, in percent, the stated default
    step, and the pointer to the exact in-batch draws; a missing file, name or row raises a ValueError that names it."""
    write_recovery(tmp_path)
    text = aging_caveats.step_lag_sentence("the second fitness reading", VERSIONS, tmp_path)
    assert text.startswith("Networks grown for the second fitness reading with the 12-step curve at the simulator's default step")
    assert "0.01" in text and "0.00125" in text
    assert "3.1% to 6.2% in age bin 0" in text and "0.8% to 1.7% in age bin 1" in text   # 0.031 .. 0.052 x 1.2 and 0.008 .. 0.014 x 1.2
    for phrase in ("step_beta1", "step_joint", "aging_recovery.md", "exact in-batch draws"):
        assert phrase in text, phrase
    assert "\n" not in text
    only = aging_caveats.step_lag_sentence("a note", ("no_swarm",), tmp_path)
    assert "4.5% to 5.4% in age bin 0" in only and "0.8% to 1.0% in age bin 1" in only
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv"):
        aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path / "nowhere")
    for drop in ("default_step", "recovery_step", "no_swarm,pooled,step_joint,bin1_default_rel_error"):
        write_recovery(tmp_path, drop=drop)
        with pytest.raises(ValueError, match=f"numbers_aging_recovery.csv.*{drop.split(',')[-1]}|{drop.split(',')[-1]}.*numbers_aging_recovery.csv"):
            aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path)


def test_provisional_recovery_numbers_are_refused(tmp_path):
    """A numbers_aging_recovery.csv of a provisional run (a subset, fewer replicates, another step) is not the outcome of the check: the shared
    reader refuses it with a ValueError that names the file and says provisional, and so does a file without the provisional row; a file
    without stage_passes is refused too (a missing verdict is an error, not a pass)."""
    write_recovery(tmp_path, provisional="True")
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*provisional|provisional.*numbers_aging_recovery.csv"):
        aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path)
    write_recovery(tmp_path, provisional=None)
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*provisional|provisional.*numbers_aging_recovery.csv"):
        aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path)
    write_recovery(tmp_path, passes=None)
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*stage_passes|stage_passes.*numbers_aging_recovery.csv"):
        aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path)
    write_recovery(tmp_path)
    assert aging_caveats.step_lag_sentence("a note", VERSIONS, tmp_path).startswith("Networks grown for a note")


def write_recovery_table(folder, failed=(), provisional="False", shape_failed=False):
    """A hand aging_recovery.csv (the columns the readers use): twelve asserted step bins, those in failed with passed False, a shape
    parameter (failed when shape_failed), and a calibration row that must not be counted."""
    rows = [("asserted", "bin", str(b), "False" if b in failed else "True", provisional) for b in range(12)]
    rows += [("asserted", "tau", "", "False" if shape_failed else "True", provisional), ("calibration", "bin", "0", "False", provisional)]
    lines = ["role,quantity,bin,passed,provisional"] + [",".join(r) for r in rows]
    (folder / "aging_recovery.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_recovery_is_one_reader_for_the_notes(tmp_path):
    """read_recovery gives None when aging_recovery.csv is not there, and otherwise the counts of the step bins (n_bins, n_failed, n_young) with
    stage_passes taken from numbers_aging_recovery.csv, so a stage that failed on a shape parameter and not on a bin is not a pass. It refuses a
    provisional table, a provisional numbers file, a missing numbers file or stage_passes, and a pass that leaves failed bins."""
    assert aging_caveats.read_recovery(tmp_path) is None
    write_recovery(tmp_path)
    assert aging_caveats.read_recovery(tmp_path) is None
    write_recovery_table(tmp_path)
    got = aging_caveats.read_recovery(tmp_path)
    assert got == {"n_bins": 12, "n_failed": 0, "n_young": 0, "stage_passes": True}
    write_recovery_table(tmp_path, shape_failed=True)
    write_recovery(tmp_path, passes="0")
    got = aging_caveats.read_recovery(tmp_path)
    assert got == {"n_bins": 12, "n_failed": 0, "n_young": 0, "stage_passes": False}   # no bin failed, the stage did
    write_recovery_table(tmp_path, failed=(0, 7))
    assert aging_caveats.read_recovery(tmp_path) == {"n_bins": 12, "n_failed": 2, "n_young": 1, "stage_passes": False}
    write_recovery(tmp_path, passes="1")   # the numbers say passed, the table has failed bins
    with pytest.raises(ValueError, match="aging_recovery.csv.*stage_passes|stage_passes.*aging_recovery.csv"):
        aging_caveats.read_recovery(tmp_path)
    write_recovery_table(tmp_path, provisional="True")
    with pytest.raises(ValueError, match="aging_recovery.csv.*provisional|provisional.*aging_recovery.csv"):
        aging_caveats.read_recovery(tmp_path)
    write_recovery_table(tmp_path)
    write_recovery(tmp_path, provisional="True")
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv.*provisional|provisional.*numbers_aging_recovery.csv"):
        aging_caveats.read_recovery(tmp_path)
    write_recovery(tmp_path, passes=None)
    with pytest.raises(ValueError, match="stage_passes"):
        aging_caveats.read_recovery(tmp_path)
    (tmp_path / "numbers_aging_recovery.csv").unlink()
    with pytest.raises(ValueError, match="numbers_aging_recovery.csv"):
        aging_caveats.read_recovery(tmp_path)
