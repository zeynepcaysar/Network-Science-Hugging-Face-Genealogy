"""The acceptance test of the forecast of M2 and M3 (rq2_growth/forecast_check.py, rq2lib/acceptance.py; CR-01 and WR-01 of the Phase 8 review).

The rule was fixed before any code; its numbers are written out here a second time. The stage runs on the small network of tests/test_forecast.py with two planted networks a
rung and five forecasts each: what is grown, what is scored, that a killed run goes on, and that a changed method grows everything again.

Run from the repo root after activating the venv:  python -m pytest tests/test_forecast_check.py -m "not data and not slow"
"""
import io
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import git_history
import load
import test_forecast
from test_forecast import world  # noqa: F401  (the fixture)

ROOT = Path(__file__).resolve().parents[1]
RUNGS = ("M2", "M3", "M1", "joint")
COUNTED = ("degree_shape", "leaf_share", "top10_share", "top20_overlap", "depth")


def lazy():
    for folder in (ROOT, ROOT / "rq2_growth"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import forecast_check
    from rq2lib import acceptance
    return forecast_check, acceptance


# ---------------------------------------------------------------- the rule
def test_the_rule_is_the_one_of_the_brief():
    """12 networks, 40 forecasts, 60 comparisons, the 97.5% point of a binomial with the pooled rate of the two controls, at least 5%, and 10% for the top-10 share."""
    stage, acceptance = lazy()
    assert (acceptance.N_NETWORKS, acceptance.N_FORECASTS, acceptance.MIN_RATE, acceptance.QUANTILE, acceptance.MAX_ERROR) == (12, 40, 0.05, 0.975, 0.10)
    assert acceptance.JUDGED == ("M2", "M3") and acceptance.CONTROLS == ("M1", "joint") and stage.COUNTED == COUNTED
    assert acceptance.limit_of(0, 120, 60) == (0.05, 7) and acceptance.limit_of(6, 120, 60) == (0.05, 7)   # P(X <= 7 | 60, 0.05) is the first at 0.975 or more
    rate, limit = acceptance.limit_of(24, 120, 60)
    assert rate == 0.2 and limit == 18
    draws = np.random.default_rng(1).binomial(60, 0.2, 200_000)
    assert (draws <= limit).mean() >= 0.975 > (draws <= limit - 1).mean()
    assert acceptance.accept(7, 7, 0.10) == (True, "") and acceptance.accept(7, 7, -0.10) == (True, "")
    assert not acceptance.accept(8, 7, 0.0)[0] and not acceptance.accept(0, 7, 0.1001)[0] and not acceptance.accept(0, 7, float("nan"))[0]


def test_no_option_moves_the_rule():
    stage, _ = lazy()
    options = {a for action in stage.build_parser()._actions for a in action.option_strings}
    assert options == {"-h", "--help", "--max-workers", "--networks", "--forecasts", "--pilot", "--status", "--provisional"}
    seeds = [s for entry in stage.ATTEMPTS.values() for s in entry["seeds"]]
    assert len(stage.ATTEMPTS) <= 2 and len(set(seeds)) == len(seeds) and min(seeds) >= 1701 and max(seeds) <= 1800   # one method, one revision, new networks for it
    assert all(len(entry["seeds"]) == 12 for entry in stage.ATTEMPTS.values()) and all(entry.get("reason") for attempt, entry in stage.ATTEMPTS.items() if attempt > 1)


# ---------------------------------------------------------------- what the other notes say of the check
def numbers_of(**m3):
    """The rows of a numbers file with both attempts of M3 and the controls; m3 replaces cells of attempt 2."""
    cell = lambda rung, attempt, **values: [("forecast_check", "no_swarm", f"attempt {attempt}", rung, name, value) for name, value in values.items()]  # noqa: E731
    two = {"fails": 16, "trials": 60, "limit": 26, "top10_error": "", "accepted": False, "why": "no mean error", "refit_note_1731": "no estimate: did not converge", **m3}
    rows = [("forecast_check", "", "", "", "provisional", False)]
    rows += cell("M3", 1, fails=45, trials=60, limit=26, accepted=False, planted_a=0.029, refit_a_1701=0.018, refit_a_1702=0.020) + cell("M3", 2, **{k: v for k, v in two.items() if v is not None})
    rows += cell("M1", 1, fails=8, trials=60) + cell("joint", 1, fails=29, trials=60)
    return pd.DataFrame(rows, columns=["stage", "version", "family", "series", "name", "value"])


def test_both_reasons_why_m3_has_no_forecast():
    """The acceptance of attempt 2 was not formed, and attempt 2 was not open to the forecast in any case; the second reason stands whatever became of the first."""
    _, acceptance = lazy()
    text = acceptance.closed_text(numbers_of())
    assert "attempt 1 for M3, which was not accepted (45 of 60" in text and "16 of 60 comparisons fail, at most 26 may, but the refit of 1 of its 12 planted networks did not converge" in text
    barred = "could not have been used in any case: it reads the a and the age curve of M3 again, which changes the parameters of M3"
    assert "And it " + barred in text and "did not allow that" in text
    assert "converge" not in acceptance.closed_text(numbers_of(fails=30, refit_note_1731=None)) and barred in acceptance.closed_text(numbers_of(fails=30, refit_note_1731=None))
    opened = acceptance.closed_text(numbers_of(accepted=True, refit_note_1731=None))
    assert "Attempt 2 was accepted" in opened and "But it " + barred in opened
    one = numbers_of()
    assert acceptance.closed_text(one[one["family"] != "attempt 2"]) == ""


def test_numbers_for_the_other_notes(tmp_path, monkeypatch):
    """The fails of the controls and the planted and refitted a of M3 come from the committed file; a missing or a test file gives nothing to quote."""
    _, acceptance = lazy()
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    assert acceptance.planted_a() is None and acceptance.closed_text() == ""
    with pytest.raises(FileNotFoundError, match="forecast_check.py"):
        acceptance.control_fails()
    (tmp_path / "rq2").mkdir(exist_ok=True)
    path = tmp_path / "rq2" / "numbers_forecast_check.csv"
    numbers_of().to_csv(path, index=False)
    assert acceptance.control_fails() == {"M1": (8, 60), "joint": (29, 60)}
    assert acceptance.planted_a() == {"planted": 0.029, "mean": pytest.approx(0.019), "lo": 0.018, "hi": 0.020, "networks": 2} and acceptance.closed_text() == acceptance.closed_text(numbers_of())
    frame = numbers_of()
    frame[~frame["series"].isin(("M1", "joint"))].to_csv(path, index=False)
    with pytest.raises(ValueError, match="controls"):
        acceptance.control_fails()
    frame.assign(value=[True if name == "provisional" else value for name, value in zip(frame["name"], frame["value"])]).to_csv(path, index=False)
    assert acceptance.planted_a() is None


@pytest.mark.data
def test_the_committed_outcome_recomputed():
    """The outcome again from the scores of forecast_check.csv, with a binomial of its own: 37 of 120 of the controls fail, so 26 of 60 may; no attempt of M2 or M3 passes."""
    read = lambda name: pd.read_csv(io.StringIO(git_history.text_of("show", f"HEAD:results/rq2/{name}.csv")), dtype=str, keep_default_na=False)  # noqa: E731
    table, numbers = read("forecast_check"), read("numbers_forecast_check")
    fails = {key: (sum(part["fails"] == "True"), len(part)) for key, part in table.groupby(["attempt", "rung"])}
    assert set(table["fails"]) == {"True", "False"} and all(n == 60 for _, n in fails.values()) and set(table["statistic"]) == set(COUNTED)
    assert (fails[("1", "M1")][0], fails[("1", "joint")][0]) == (8, 29)
    rate = max(0.05, 37 / 120)
    limit, below = -1, 0.0
    while below < 0.975:
        limit += 1
        below += math.comb(60, limit) * rate ** limit * (1 - rate) ** (60 - limit)
    assert limit == 26
    want = {("1", "M2"): 34, ("2", "M2"): 27, ("1", "M3"): 45, ("2", "M3"): 16}
    for (attempt, rung), count in want.items():
        assert fails[(attempt, rung)][0] == count, (attempt, rung)
        top = table[(table["attempt"] == attempt) & (table["rung"] == rung) & (table["statistic"] == "top10_share")]
        lost = (top["median"] == "").any()
        error = None if lost else sum((float(p) - float(m)) / float(p) for p, m in zip(top["planted"], top["median"])) / len(top)
        assert lost == ((attempt, rung) == ("2", "M3")) and len(top) == 12
        accepted = count <= limit and error is not None and abs(error) <= 0.10
        cells = numbers[(numbers["family"] == f"attempt {attempt}") & (numbers["series"] == rung)].set_index("name")["value"]
        assert cells["accepted"] == str(accepted) == "False" and (cells["fails"], cells["trials"], cells["limit"]) == (str(count), "60", "26"), (attempt, rung)
        assert (cells["top10_error"] == "") == lost and (lost or float(cells["top10_error"]) == pytest.approx(error, abs=1e-6)), (attempt, rung)


# ---------------------------------------------------------------- the stage
def test_stage(world, tmp_path, monkeypatch, capsys):  # noqa: F811
    stage, acceptance = lazy()
    from rq2lib import history, ladder, ladder_runs
    import forecast
    data, results = test_forecast.copy_of(world, tmp_path)
    folder = results / "rq2"
    (folder / "numbers_forecast_check.csv").unlink()
    monkeypatch.setattr(stage, "ATTEMPTS", {1: dict(stage.ATTEMPTS[1])})
    small = ["--networks", "2", "--forecasts", "5"]
    monkeypatch.setattr(acceptance, "IN_USE", {"M2": 1, "M3": 1})
    with test_forecast.pointed(data, results):
        with pytest.raises(SystemExit):
            stage.main(small)   # a smaller run has to say that it is one
        assert stage.main([*small, "--status"]) == 3 and "attempt 1 M2: 2 planted networks and 10 forecasts missing" in capsys.readouterr().out
        assert stage.main([*small, "--provisional"]) == 0
        table = pd.read_csv(folder / "forecast_check.csv")
        assert list(table.columns) == ["attempt", "rung", "seed", "statistic", "planted", "median", "lo", "hi", "direction", "fails", "networks", "step"]
        assert len(table) == 4 * 2 * 5 and set(table["networks"]) == {5} and tuple(table["rung"].unique()) == RUNGS and tuple(table["statistic"].unique()) == COUNTED
        assert stage.main([*small, "--status"]) == 0
        capsys.readouterr()

        # the planted side is the network itself after the cutoff, grown by the settings of the rung, and the forecasts are those of forecast.py
        key = (1, "M2", 1701)
        net = ladder.grow(ladder.schedule_of("no_swarm", "pooled"), ladder.settings("no_swarm", "pooled", "M2"), stage.labels_of(key), ladder_runs.chosen_step("M2"))
        inside = (net.t >= test_forecast.CUT) & (net.t < test_forecast.END)
        row = table[(table["rung"] == "M2") & (table["seed"] == 1701)].set_index("statistic")
        late = np.sort(np.bincount(net.parent[inside], minlength=net.n_nodes))[::-1]
        assert row.loc["top10_share", "planted"] == pytest.approx(late[:10].sum() / late.sum(), rel=0.01)   # a history model with a later own parent is left out of both sides
        stored = [np.load(p) for p in sorted((data / ".cache" / "forecast_check").glob("check_1_M2_1701_0*.npz"))]
        assert len(stored) == 5 and row.loc["top10_share", "median"] == pytest.approx(np.median([float(a["top10_share"]) for a in stored]), rel=1e-7)

        # nothing of a test run is accepted by the forecast
        with pytest.raises(ValueError, match="test run"):
            acceptance.outcome("M2")
        numbers = pd.read_csv(folder / "numbers_forecast_check.csv", dtype=str, keep_default_na=False)
        numbers.loc[numbers["name"] == "provisional", "value"] = "False"
        numbers.to_csv(folder / "numbers_forecast_check.csv", index=False)
        got = acceptance.outcome("M2")
        mine = table[table["rung"] == "M2"]
        controls = table[table["rung"].isin(["M1", "joint"])]
        assert got["fails"] == mine["fails"].sum() and got["trials"] == 10 and got["limit"] == acceptance.limit_of(int(controls["fails"].sum()), 20, 10)[1]
        top = mine[mine["statistic"] == "top10_share"]
        assert got["error"] == pytest.approx(((top["planted"] - top["median"]) / top["planted"]).mean(), rel=1e-5)
        # the reason of a refused rung gives every attempt, also one with few fails that was refused for another reason
        rows = [("forecast_check", "no_swarm", f"attempt {a}", "M3", name, value) for a, fails, error, why in ((1, 45, "-0.012", "45 fails are more than 26"), (2, 16, "", "no mean error"))
                for name, value in (("fails", fails), ("trials", 60), ("limit", 26), ("top10_error", error), ("accepted", False), ("why", why))]
        kept = numbers[numbers["series"] != "M3"]
        pd.concat([kept, pd.DataFrame(rows, columns=numbers.columns)]).to_csv(folder / "numbers_forecast_check.csv", index=False)
        why = acceptance.refusal("M3")
        assert why.startswith("no estimate: ") and "attempt 1: 45 of 60" in why and "attempt 2: 16 of 60" in why and "at most 26" in why and why.count("no mean error") == 1
        numbers.to_csv(folder / "numbers_forecast_check.csv", index=False)
        assert (acceptance.refusal("M2") == "") == got["accepted"] == (got["fails"] <= got["limit"] and abs(got["error"]) <= 0.10)
        note = (folder / "forecast_check.md").read_text(encoding="utf-8")
        assert "no forecast of the real network with M2 or M3 was grown" not in note   # there were some, under the faulty scale
        assert "had been grown and scored before that, under the faulty scale" in note and "M3 under the corrected reading was grown or read before the outcome was committed" in note
        assert note.startswith("Provisional run") and "written down before any code" in note and all(f"| 1 | {name} |" in note for name in ("M1", "M2", "M3", "joint"))
        assert not re.search(r"\bnan\b", note)

        # a killed run goes on where it stopped, with the same bytes; a changed method makes the rungs with fitness stale and no other
        first = (folder / "forecast_check.csv").read_bytes()
        gone = data / ".cache" / "forecast_check" / "check_1_M3_1702_03.npz"
        gone.unlink()
        grown = []
        real = forecast.grow_on
        monkeypatch.setattr(forecast, "grow_on", lambda *args: grown.append(args[3]) or real(*args))
        assert stage.main([*small, "--provisional"]) == 0
        assert len(grown) == 1 and grown[0][4:] == ("M3", 1702, "forward", 1, 3) and gone.is_file() and (folder / "forecast_check.csv").read_bytes() == first
        # a planted network whose refit is no estimate is finished, counts as five fails, and no mean error is formed for its rung
        path, stamp = data / ".cache" / "forecast_check" / "check_1_M3_1701_planted.npz", stage.stamp_of((1, "M3", 1701))
        planted = ladder_runs.read(path, stamp)
        ladder_runs.write(path, {**planted, "refit_note": "no estimate: did not converge"}, stamp)
        assert stage.missing((1, "M3", 1701), 5) == (False, []) and stage.main([*small, "--provisional"]) == 0
        table = pd.read_csv(folder / "forecast_check.csv")
        assert table[(table["rung"] == "M3") & (table["seed"] == 1701)]["fails"].all()
        note = (folder / "forecast_check.md").read_text(encoding="utf-8")
        assert "cannot be formed" in note and "Attempt 1, M3, seed 1701: no estimate: did not converge" in note and not re.search(r"\bnan\b", note)
        monkeypatch.setattr(stage, "method_stamp", lambda attempt=1: "another method")
        capsys.readouterr()
        assert stage.main([*small, "--status"]) == 3
        said = capsys.readouterr().out
        assert "M2: 2 planted networks and 10" in said and "M3: 2 planted networks and 10" in said and "M1: 0 planted networks and 0" in said
    assert history.RUNGS == acceptance.JUDGED and load.NO_TIME
