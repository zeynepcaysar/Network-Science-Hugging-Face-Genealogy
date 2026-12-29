"""Tests for the runner rq2_growth/run_all.py and its step list rq2_growth/rq2lib/steps.py (D-03, DELIV-02).

Two real stages run through the runner on the generated dataset of tests/kernel_fixture.py, with HFG_DATA and HFG_RESULTS in a
temporary folder; the other runs use small fake scripts that only write a line into a log. The last part holds the step list
against the README, the scripts of rq2_growth/ and the committed parameter files (git, no data). No real stage is started on the
real data and nothing is written to the repo.

Run from the repo root after activating the venv:  python -m pytest tests/test_run_all.py
"""
import csv
import importlib
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import git_history
import kernel_fixture
import load

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL = ROOT / "rq2_growth" / "run_all.py"
FREEZE = ROOT / "rq2_growth" / "freeze_official.py"
README = ROOT / "rq2_growth" / "README.md"
REPO_RESULTS = ROOT / "results" / "rq2"
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FROZEN = ("freeze_official.py", "freeze_groups.py", "build_outside_measures.py")   # their tables are frozen: check or report only
LEFT_OUT = ("freeze_before_correction.py", "checkpoint_pack.py")
REPS = 3   # bootstrap replicates of the two real stages: the test is about the runner, not about the estimates


def runner():
    """The runner and the step module; a test fails, and is not a collection error, while they do not exist."""
    assert RUN_ALL.is_file(), "rq2_growth/run_all.py does not exist"
    return importlib.import_module("run_all"), importlib.import_module("rq2lib.steps")


def listing(folder):
    """Sorted (relative path, size, mtime) of every file under folder, or None when it does not exist."""
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


# ---------------------------------------------------------------- fake chains
class Fake:
    """A folder of small scripts and a results folder; each script appends its name to a log, writes its files and exits with its code."""

    def __init__(self, base, monkeypatch):
        self.scripts, self.results, self.log = base / "scripts", base / "results", base / "log.txt"
        self.scripts.mkdir()
        monkeypatch.setenv("HFG_RESULTS", str(self.results))

    def step(self, name, minutes=1, needs=(), writes=(), code=0, args=()):
        _, steps = runner()
        body = ("import os, sys\nfrom pathlib import Path\n"
                f"with Path({str(self.log)!r}).open('a', encoding='utf-8') as handle:\n"
                f"    handle.write(' '.join([{name!r}, *sys.argv[1:]]) + '\\n')\n"
                "out = Path(os.environ['HFG_RESULTS']) / 'rq2'\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                f"for file in {list(writes)!r}:\n"
                "    (out / file).write_text('x\\n', encoding='utf-8')\n"
                f"sys.exit({code})\n")
        (self.scripts / f"{name}.py").write_text(body, encoding="utf-8")
        return steps.Step(name, f"{name}.py", tuple(args), minutes, False, tuple(needs), tuple(writes))

    def ran(self):
        """The lines the scripts wrote, in the order in which they ran."""
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.is_file() else []

    def main(self, chain, *argv):
        run_all, _ = runner()
        return run_all.main(list(argv), steps=chain, folder=self.scripts)


class Keyboard(io.StringIO):
    """A terminal at which one line is typed."""

    def isatty(self):
        return True


@pytest.fixture
def fake(tmp_path, monkeypatch):
    return Fake(tmp_path, monkeypatch)


# ---------------------------------------------------------------- two real stages
def test_two_real_stages_on_small_data(tmp_path, monkeypatch):
    run_all, steps = runner()
    before = listing(REPO_RESULTS)
    data, _ = kernel_fixture.build(tmp_path)
    external, results = tmp_path / "external", tmp_path / "results"
    monkeypatch.setenv("HFG_DATA", str(data))
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path / "freeze_results"))
    frozen = subprocess.run([sys.executable, str(FREEZE), "--out", str(external)], capture_output=True, text=True, encoding="utf-8")
    assert frozen.returncode == 0, frozen.stderr
    monkeypatch.setenv("HFG_RESULTS", str(results))
    small = ("--official", str(external / "official_list.csv"), "--reps-sens", str(REPS), "--provisional", "--max-workers", "3")
    real = {s.name: s for s in steps.STEPS}
    chain = (real["kernel_families"]._replace(args=(*small, "--reps", str(REPS)), needs=()),
             real["kernel_sensitivity"]._replace(args=(*small, "--runs", "k_ge_1"), needs=("kernel_families",)))
    assert run_all.main(["--yes"], steps=chain) == 0   # the recorded 31 minutes; on this data a few seconds
    written = results / "rq2"
    for version in ("full", "no_swarm", "quant_collapsed"):
        assert (written / f"params_{version}.csv").is_file()
    assert (written / "kernel_sensitivity.csv").is_file() and (written / "numbers_kernel_sensitivity.csv").is_file()
    assert listing(REPO_RESULTS) == before


# ---------------------------------------------------------------- failure
def test_stops_at_the_first_failure(fake, capfd):
    chain = (fake.step("one"), fake.step("two", code=3), fake.step("three"))
    assert fake.main(chain) == 1
    assert fake.ran() == ["one", "two"]
    err = capfd.readouterr().err
    assert "step two ended with code 3" in err
    assert "python rq2_growth/run_all.py --from two" in err


def test_passes_the_arguments_as_they_are(fake):
    chain = (fake.step("one", args=("--max-workers", "3", "a name with spaces")),)
    assert fake.main(chain) == 0
    assert fake.ran() == ["one --max-workers 3 a name with spaces"]


# ---------------------------------------------------------------- the guard against an accidental start
def test_no_start_without_yes(fake, monkeypatch, capsys):
    long = (fake.step("one", minutes=20), fake.step("two", minutes=11))
    monkeypatch.setattr(sys, "stdin", io.StringIO("run\n"))     # not a terminal: the word in a pipe does not count
    assert fake.main(long) == 2
    assert fake.ran() == []
    assert "--yes" in capsys.readouterr().err
    assert fake.main(long, "--yes") == 0
    assert fake.ran() == ["one", "two"]


def test_thirty_minutes_start_without_the_question(fake, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert fake.main((fake.step("one", minutes=30),)) == 0
    assert fake.ran() == ["one"]


@pytest.mark.parametrize("typed, code, ran", [("run\n", 0, ["one"]), ("yes\n", 2, []), ("\n", 2, []), ("", 2, [])])
def test_the_word_run_at_a_terminal(fake, monkeypatch, typed, code, ran):
    monkeypatch.setattr(sys, "stdin", Keyboard(typed))
    assert fake.main((fake.step("one", minutes=31),)) == code
    assert fake.ran() == ran


def test_nothing_starts_with_the_null_device_as_input(fake, tmp_path):
    """Windows calls the null device a terminal, so this goes through a real process and a real stdin."""
    fake.step("one")
    driver = tmp_path / "driver.py"
    driver.write_text("import sys\nfrom pathlib import Path\n"
                      f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'rq2_growth')!r}]\n"
                      "import run_all\nfrom rq2lib.steps import Step\n"
                      "chain = (Step('one', 'one.py', (), 31, False, (), ()),)\n"
                      f"sys.exit(run_all.main([], steps=chain, folder=Path({str(fake.scripts)!r})))\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(driver)], stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                          env=dict(os.environ), timeout=300)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "Nothing was started" in done.stderr
    assert fake.ran() == []


# ---------------------------------------------------------------- selections
def test_from_and_only(fake, capsys):
    chain = (fake.step("one"), fake.step("two"), fake.step("three"))
    assert fake.main(chain, "--from", "two") == 0
    assert fake.ran() == ["two", "three"]
    fake.log.unlink()
    assert fake.main(chain, "--only", "two") == 0
    assert fake.ran() == ["two"]
    fake.log.unlink()
    capsys.readouterr()
    for option in ("--only", "--from"):
        assert fake.main(chain, option, "four") == 2
        err = capsys.readouterr().err
        assert "four" in err and "one, two, three" in err
    with pytest.raises(SystemExit) as refused:
        fake.main(chain, "--only", "one", "--from", "two")
    assert refused.value.code == 2
    assert fake.ran() == []


def test_a_selection_without_a_step_or_a_bad_list_is_refused(fake, capsys):
    assert fake.main(()) == 2
    assert fake.main((fake.step("one"), fake.step("one"))) == 2
    assert "one" in capsys.readouterr().err
    assert fake.main((fake.step("one", needs=("two",)), fake.step("two"))) == 2
    assert fake.ran() == []


def test_list_starts_nothing(fake, capsys):
    chain = (fake.step("one", minutes=None), fake.step("two", minutes=40, needs=("one",)))
    assert fake.main(chain, "--list") == 0
    out = capsys.readouterr().out
    assert out.count("not recorded") == 1 and "one.py" in out and "two.py" in out and "needs: one" in out
    assert fake.ran() == []
    assert not fake.results.exists()


# ---------------------------------------------------------------- needed files
def test_needs(fake, capfd):
    chain = (fake.step("one", writes=("one.csv",)), fake.step("two", needs=("one",)))
    assert fake.main(chain, "--only", "two") == 1
    assert fake.ran() == []
    err = capfd.readouterr().err
    assert "one.csv" in err and "python rq2_growth/run_all.py --only one" in err
    assert fake.main(chain, "--only", "one") == 0
    assert fake.main(chain, "--only", "two") == 0
    assert fake.ran() == ["one", "two"]


def test_the_reading_steps_need_every_step_they_read_from():
    """findings.py and robustness.py read committed results only. Their needs are derived here from the files they read, so the
    list cannot drift: a file written by several steps needs the last of them."""
    _, steps = runner()
    slots = importlib.import_module("rq2lib.findings_slots")
    writer = {}   # file -> the last step that writes it
    for step in steps.STEPS:
        writer.update(dict.fromkeys(steps.written_by(step), step.name))
    findings = {entry.file.format(v=v) for entry in (*slots.SLOTS, *slots.QUOTES) for v in VERSIONS} - {"rq2lib/steps.py"}
    findings |= {name.format(v=v) for claim in slots.CLAIMS for name in (claim.figure, *claim.files) for v in claim.versions}
    with open(REPO_RESULTS / "robustness.csv", encoding="utf-8", newline="") as handle:
        robustness = {row["file"] for row in csv.DictReader(handle) if row["file"]}
    needs = {step.name: set(step.needs) for step in steps.STEPS}
    by_hand = set(steps.outputs_of("freeze_before_correction.py"))   # in no step: the README says to run it once
    for name, files in (("findings", findings), ("robustness", robustness)):
        assert files - set(writer) <= by_hand, (name, sorted(files - set(writer)))
        read_from = {writer[file] for file in files if file in writer}
        assert needs[name] == read_from, (name, sorted(read_from - needs[name]), sorted(needs[name] - read_from))


def test_docstring_says_it_was_never_run_on_the_real_data():
    run_all, _ = runner()
    text = " ".join(run_all.__doc__.split())
    assert "never run in one go on the real data" in text and "tested on small data only" in text


# ---------------------------------------------------------------- the list itself
def test_order_respects_needs():
    run_all, steps = runner()
    assert run_all.fault(steps.STEPS) is None   # unique names, every needed step stands before the step that needs it
    for step in steps.STEPS:
        assert (ROOT / "rq2_growth" / step.script).is_file(), step.script
    listed = {step.script for step in steps.STEPS} | set(steps.NOT_RUN)
    scripts = {path.name for path in (ROOT / "rq2_growth").glob("*.py")} - {"run_all.py"}
    assert listed == scripts, f"in no step and not in NOT_RUN: {sorted(scripts - listed)}; listed without a file: {sorted(listed - scripts)}"


def test_the_step_check_finds_its_parameter_files(tmp_path, monkeypatch):
    """From an empty results folder: every parameter file that ladder_step.py opens has been written by an earlier step."""
    _, steps = runner()
    from rq2lib import ladder
    names = [step.name for step in steps.STEPS]
    earlier = {name for step in steps.STEPS[:names.index("ladder_step")] for name in steps.written_by(step)}
    (tmp_path / "rq2").mkdir()
    for template in ladder.PARAM_FILES:
        for name in sorted({template.format(version=version) for version in VERSIONS}):
            if name in earlier:
                (tmp_path / "rq2" / name).write_bytes(git_history.blob_at("HEAD", f"results/rq2/{name}"))
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    for version in load.VERSIONS:
        for group in ladder.GROUPS:
            for rung in ladder.RUNGS:
                ladder.earlier_settings(version, group, rung)   # FileNotFoundError names the missing file


def test_frozen_inputs_are_only_checked():
    _, steps = runner()
    seen = {step.script: [] for step in steps.STEPS}
    for step in steps.STEPS:
        seen[step.script].append(step.args)
    for script in FROZEN:
        assert seen[script] and all(args in (("--check",), ("--report",)) for args in seen[script]), (script, seen[script])
    for script in LEFT_OUT:
        assert script not in seen
        assert steps.NOT_RUN[script].strip()


def test_list_is_stable():
    _, steps = runner()
    first, second = (subprocess.run([sys.executable, str(RUN_ALL), "--list"], stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
                     for _ in range(2))
    assert first.returncode == 0, first.stderr.decode("utf-8", "replace")
    assert first.stdout == second.stdout
    text = first.stdout.decode("utf-8")
    for step in steps.STEPS:
        assert re.search(rf"^ *\d+  {step.name} ", text, re.M), step.name
    assert text.count("not recorded") == sum(step.minutes is None for step in steps.STEPS)


# ---------------------------------------------------------------- the README
def readme_commands():
    """The commands of the README's bash blocks that start a script of rq2_growth/, without comments and without the runner."""
    blocks = re.findall(r"^```bash\n(.*?)^```", README.read_text(encoding="utf-8"), re.S | re.M)
    lines = (line.split("#", 1)[0].strip() for block in blocks for line in block.splitlines())
    return [line for line in lines if line.startswith("python rq2_growth/") and not line.startswith("python rq2_growth/run_all.py")]


def test_readme_equals_the_steps():
    _, steps = runner()
    assert readme_commands() == [" ".join(("python", f"rq2_growth/{step.script}", *step.args)) for step in steps.STEPS]


def test_every_step_has_a_readme_row():
    _, steps = runner()
    text = README.read_text(encoding="utf-8")
    for script in sorted({step.script for step in steps.STEPS} | set(steps.NOT_RUN)):
        assert re.search(rf"^\| `{re.escape(script)}[` ]", text, re.M), script


def test_readme_says_it_was_never_run_on_the_real_data():
    text = README.read_text(encoding="utf-8")
    assert "## Run order in one command" in text
    section = " ".join(text.split("## Run order in one command", 1)[1].split("\n## ", 1)[0].split())
    assert "never run in one go on the real data" in section and "tested on small data only" in section
    for option in ("--list", "--only", "--from", "--yes"):
        assert option in section
