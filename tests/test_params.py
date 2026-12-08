"""Tests of the parameter-file contract in rq2lib.params (D-04; T-05-06): the writer, the typed reader and the primary-row rule.

Phases 6 to 8 read results/rq2/params_{version}.csv through read_params and primary_row only. The tests write small files into a
temporary HFG_RESULTS folder and check what the reader gives back: the 45 columns in order, text, booleans (the text "False"
is never True), integers, floats equal to the 8 written significant digits and NaN for an empty cell; a file with a missing or
extra column is refused; exactly one primary row is required to write and to read one.

Run from the repo root after activating the venv:  python -m pytest tests/test_params.py
"""
import numpy as np
import pandas as pd
import pytest

TEXT = {"version": "full", "group": "pooled", "series": "all", "fit": "headline", "window": "family", "fit_note": "",
        "ci_type": "percentile_two_way", "window_start": "2022-03-01T00:00:00Z", "window_end": "2026-11-01T00:00:00Z",
        "dates": "supplement", "official_md5": "a" * 32, "supplement_md5": "b" * 32}
BOOLS = {"a_at_bound": False, "converged": True, "point_outside_iqr": False, "provisional": True, "is_primary": False}
INTS = {"k_min": 0, "k_trunc": 3077, "min_parents": 30, "n_classes_fit": 25, "n_thin_below_k_trunc": 0, "n_hits": 430492,
        "n_edges_pool": 433551, "n_boot": 200, "n_boot_failed": 0, "n_boot_unconverged": 0}


def make_row(**over):
    """One params row dict with every column; floats are arbitrary but have more than 8 significant digits."""
    from rq2lib import params
    row = {**TEXT, **BOOLS, **INTS}
    for i, column in enumerate(params.FLOAT_COLUMNS):
        row[column] = 1.0 + 0.123456789012345 * (i + 1)
    row.update(over)
    return row


def frame_of(*rows):
    from rq2lib import params
    return params.params_frame(rows)


@pytest.fixture
def results(tmp_path, monkeypatch):
    """HFG_RESULTS at a temporary folder: write_params and read_params resolve results/rq2 inside it."""
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    return tmp_path / "rq2"


def test_round_trip_typed(results):
    from rq2lib import params
    rows = [make_row(is_primary=True), make_row(group="Qwen", a=np.nan, beta=np.nan, a_lo=np.nan, k_trunc=np.nan),
            make_row(group="Qwen", fit="all_k", series="community", converged=False)]
    frame = frame_of(*rows)
    path = params.write_params(frame, "full")
    assert path == results / "params_full.csv"
    back = params.read_params("full")
    assert list(back.columns) == list(params.PARAM_COLUMNS) and len(params.PARAM_COLUMNS) == 45
    for column in params.BOOL_COLUMNS:
        assert back[column].dtype == bool
    for column in params.INT_COLUMNS:
        assert str(back[column].dtype) == "Int64"
    for column in params.FLOAT_COLUMNS:
        assert back[column].dtype == np.float64
    for column in params.FLOAT_COLUMNS:  # exactly the 8 significant digits that were written
        want = frame[column].to_numpy()
        np.testing.assert_array_equal(back[column].to_numpy(), want)
        assert all(float(format(v, ".8g")) == v for v in want[~np.isnan(want)])
    qwen_nan = back[(back["group"] == "Qwen") & (back["fit"] == "headline")].iloc[0]
    assert np.isnan(qwen_nan["a"]) and np.isnan(qwen_nan["beta"]) and pd.isna(qwen_nan["k_trunc"])
    assert back.loc[back["converged"] == False, "series"].tolist() == ["community"]  # noqa: E712 - the text "False" stayed False
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert raw["converged"].tolist().count("False") == 1 and set(raw["is_primary"]) == {"True", "False"}


def test_primary_row(results):
    from rq2lib import params
    params.write_params(frame_of(make_row(is_primary=True, beta=1.01), make_row(group="Qwen", beta=2.5)), "full")
    row = params.primary_row("full")
    assert (row["group"], row["series"], row["fit"], row["window"]) == params.PRIMARY
    assert row["beta"] == pytest.approx(1.01) and bool(row["is_primary"])
    for primaries, count in ((0, "0"), (2, "2")):  # written around write_params, which refuses both
        frame = frame_of(make_row(is_primary=primaries > 0), make_row(group="Qwen", is_primary=primaries > 1))
        path = results / f"manual_{primaries}.csv"
        frame.to_csv(path, index=False, float_format=params.FLOAT_FORMAT)
        with pytest.raises(ValueError, match=count):
            params.primary_row("full", path)


def test_read_refuses_bad_columns(results):
    from rq2lib import params
    frame = frame_of(make_row(is_primary=True))
    missing = results / "missing.csv"
    results.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["deff_beta"]).to_csv(missing, index=False)
    with pytest.raises(ValueError, match="deff_beta"):
        params.read_params("full", missing)
    extra = results / "extra.csv"
    frame.assign(surprise=1).to_csv(extra, index=False)
    with pytest.raises(ValueError, match="surprise"):
        params.read_params("full", extra)
    with pytest.raises(FileNotFoundError):
        params.read_params("no_swarm")
    with pytest.raises(ValueError):
        params.read_params("../full")


def test_write_refuses_two_primaries(results):
    from rq2lib import params
    two = frame_of(make_row(is_primary=True), make_row(group="Qwen", is_primary=True))
    with pytest.raises(ValueError, match="2"):
        params.write_params(two, "full")
    none = frame_of(make_row(), make_row(group="Qwen"))
    with pytest.raises(ValueError, match="0"):
        params.write_params(none, "full")
    with pytest.raises(ValueError):
        params.write_params(frame_of(make_row(is_primary=True)), "no_swarm")  # rows say version full
    assert not any(results.rglob("*.csv"))


def test_rows_in_vocabulary_order():
    """Rows come out in the fixed order of GROUP_ORDER, SERIES, WINDOWS and FITS whatever the order they went in."""
    from rq2lib import params
    shuffled = [make_row(group="whole", series="all", fit="k_ge_1"), make_row(group="Gemma", series="official"),
                make_row(group="pooled", series="community", is_primary=False), make_row(group="Llama", fit="all_k"),
                make_row(group="Llama", fit="headline"), make_row(group="Llama", series="all", window="lifetime"),
                make_row(group="pooled", is_primary=True), make_row(group="Qwen", series="community"),
                make_row(group="base:Gemma-2-9B", window="base_25m")]
    frame = params.params_frame(shuffled)
    keys = list(zip(frame["group"], frame["series"], frame["window"], frame["fit"]))
    order = [(params.GROUP_ORDER.index(g), params.SERIES.index(s), params.WINDOWS.index(w), params.FITS.index(f)) for g, s, w, f in keys]
    assert order == sorted(order)
    assert params.GROUP_ORDER == ("Llama", "Mistral", "Qwen", "Gemma", "pooled", "base:Llama-3.1-8B", "base:Mistral-7B",
                                  "base:Qwen2.5-7B", "base:Gemma-2-9B", "whole")
    with pytest.raises(ValueError, match="group"):
        params.params_frame([make_row(group="pooled4")])
    with pytest.raises(ValueError, match="deff_beta"):
        params.params_frame([{k: v for k, v in make_row().items() if k != "deff_beta"}])


# ---------------------------------------------------------------- tables with declared extra columns (WR-02)
def extras_of(frame, names):
    """The frame with typed extra columns appended, as the stages write them (run text, counts and shares)."""
    out = frame.copy()
    values = {"run": "headline", "skip_days": 7, "hits_removed": 12, "reference_n_boot": 1000, "hits_removed_share": 0.25,
              "delta_beta": -0.0123456789, "delta_beta_lo": -0.05, "delta_beta_hi": 0.04}
    for name in names:
        out[name] = values[name]
    return out


def test_read_params_default_refuses_extra_columns_and_declared_extras_are_typed(results, tmp_path):
    """read_params(version, path) is unchanged and still refuses extras; naming them in extra= types them and an undeclared one still fails."""
    from rq2lib import params
    frame = frame_of(make_row(is_primary=True), make_row(group="Qwen"))
    path = tmp_path / "with_extra.csv"
    extras_of(frame, params.SENSITIVITY_EXTRA).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unknown"):
        params.read_params("full", path)
    back = params.read_params("full", path, extra=params.SENSITIVITY_EXTRA)
    assert list(back.columns) == list(params.PARAM_COLUMNS) + list(params.SENSITIVITY_EXTRA)
    assert str(back["hits_removed"].dtype) == "Int64" and str(back["reference_n_boot"].dtype) == "Int64"
    assert back["delta_beta"].dtype == np.float64 and back["run"].iloc[0] == "headline"
    assert back["hits_removed_share"].iloc[0] == 0.25
    assert back["delta_beta_lo"].dtype == np.float64 and back["delta_beta_hi"].iloc[0] == 0.04
    with pytest.raises(ValueError, match="missing"):
        params.read_params("full", path, extra=params.SENSITIVITY_EXTRA + ("skip_days",))  # declared but absent
    with pytest.raises(ValueError, match="EXTRA_TYPES"):
        params.read_params("full", path, extra=("surprise",))  # a name that is not declared in the module
    extras_of(frame, params.SENSITIVITY_EXTRA).assign(surprise=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="surprise"):
        params.read_params("full", path, extra=params.SENSITIVITY_EXTRA)
    plain = results / "params_full.csv"
    params.write_params(frame, "full")  # the plain route is the same as before
    assert list(params.read_params("full").columns) == list(params.PARAM_COLUMNS) and plain.is_file()
    assert list(params.read_params("full", plain, extra=()).columns) == list(params.PARAM_COLUMNS)


def test_read_official_and_read_sensitivity(results):
    """read_official reads kernel_official_{version}.csv and read_sensitivity the multi-version kernel_sensitivity.csv."""
    from rq2lib import params
    results.mkdir(parents=True, exist_ok=True)
    official = extras_of(frame_of(make_row(group="Qwen", series="official"), make_row(group="Qwen")), params.OFFICIAL_EXTRA)
    official.to_csv(results / "kernel_official_full.csv", index=False)
    back = params.read_official("full")
    assert list(back.columns) == list(params.PARAM_COLUMNS) + list(params.OFFICIAL_EXTRA)
    assert str(back["skip_days"].dtype) == "Int64" and int(back["skip_days"].iloc[0]) == 7
    with pytest.raises(FileNotFoundError):
        params.read_official("no_swarm")
    with pytest.raises(ValueError):
        params.read_official("../full")
    rows = [make_row(group="Qwen"), make_row(group="Qwen", version="no_swarm"), make_row(group="Qwen", version="quant_collapsed")]
    sens = extras_of(pd.concat([frame_of(r) for r in rows], ignore_index=True), params.SENSITIVITY_EXTRA)
    sens.to_csv(results / "kernel_sensitivity.csv", index=False)
    both = params.read_sensitivity()
    assert set(both["version"]) == {"full", "no_swarm", "quant_collapsed"} and len(both) == 3
    with pytest.raises(ValueError, match="unknown"):
        params.read_params("full", results / "kernel_sensitivity.csv")  # the plain reader refuses the extras
    sens.assign(version="elsewhere").to_csv(results / "kernel_sensitivity.csv", index=False)
    with pytest.raises(ValueError, match="elsewhere"):
        params.read_sensitivity()
