"""Tests of tests/git_history.py, the helper of the tests that read a commit of this repository.

A test that compares a note commit with its own parent needs the commit in the history. A shallow clone, a squash merge or a rebase
takes it away, and the test then has to skip with a reason, not fail on a fact that nothing in the code broke. These tests run the
helper on a small repository made here (a commit that is in the history, one that is not, a shallow clone that has lost it) and,
on this clone, on a commit that the history tests of the release and aging notes depend on.

Run from the repo root after activating the venv:  python -m pytest tests/test_git_history.py
"""
import subprocess
from pathlib import Path

import pytest

import git_history

ROOT = Path(__file__).resolve().parents[1]
GIT = ("git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")


def git(cwd, *args):
    done = subprocess.run([*GIT, *args], capture_output=True, text=True, encoding="utf-8", cwd=cwd)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def small_repo(tmp_path):
    """A repository of three commits: a note and a table, the table changed with the note, the note alone."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "table.csv").write_text("a\n1\n", encoding="utf-8")
    (repo / "note.md").write_text("first\n", encoding="utf-8")
    git(repo, "add", "table.csv", "note.md")
    git(repo, "commit", "-q", "-m", "feat: table and note")
    (repo / "note.md").write_text("second\n", encoding="utf-8")
    git(repo, "add", "note.md")
    git(repo, "commit", "-q", "-m", "docs: the note says something else")
    (repo / "note.md").write_text("third\n", encoding="utf-8")
    git(repo, "add", "note.md")
    git(repo, "commit", "-q", "-m", "docs: the note says a third thing")
    return repo


def test_commit_is_found_by_its_exact_subject(small_repo):
    sha = git_history.commit_with_subject("docs: the note says something else", cwd=small_repo)
    assert sha == git(small_repo, "rev-parse", "HEAD~1")
    assert git_history.parent_of(sha, cwd=small_repo) == git(small_repo, "rev-parse", "HEAD~2")
    assert git_history.files_changed(sha, cwd=small_repo) == ["note.md"]
    assert git_history.blob_at(f"{sha}^", "table.csv", cwd=small_repo) == git_history.blob_at(sha, "table.csv", cwd=small_repo) == b"a\n1\n"
    assert git_history.blob_at(f"{sha}^", "note.md", cwd=small_repo) == b"first\n"
    # the subject has to be the whole subject: a part of it, or a pattern, finds nothing
    assert git_history.commit_with_subject("docs: the note says", cwd=small_repo) is None
    assert git_history.commit_with_subject("docs: the note says .*", cwd=small_repo) is None


def test_a_missing_commit_skips_with_a_reason(small_repo):
    """require_commit raises the skip of pytest, naming the subject and the usual causes, when the history has no such commit."""
    assert git_history.commit_with_subject("docs: a subject that nothing in this history has", cwd=small_repo) is None
    with pytest.raises(pytest.skip.Exception) as stopped:
        git_history.require_commit("docs: a subject that nothing in this history has", cwd=small_repo)
    reason = str(stopped.value)
    assert "docs: a subject that nothing in this history has" in reason
    assert "shallow clone" in reason and "squash merge" in reason and "rebase" in reason
    assert git_history.require_commit("feat: table and note", cwd=small_repo) == git(small_repo, "rev-parse", "HEAD~2")


def test_a_shallow_clone_skips_and_says_so(small_repo, tmp_path):
    """A depth-1 clone has the newest commit and none of the older ones: the helper skips for the older subject, and the reason says that
    the clone is shallow."""
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--depth", "1", small_repo.as_uri(), str(clone))
    assert git_history.is_shallow(cwd=clone) and not git_history.is_shallow(cwd=small_repo)
    assert git_history.commit_with_subject("docs: the note says a third thing", cwd=clone) is not None
    assert git_history.commit_with_subject("docs: the note says something else", cwd=clone) is None
    with pytest.raises(pytest.skip.Exception) as stopped:
        git_history.require_commit("docs: the note says something else", cwd=clone)
    assert "this clone is shallow" in str(stopped.value)
    sha = git_history.commit_with_subject("docs: the note says a third thing", cwd=clone)
    with pytest.raises(pytest.skip.Exception) as no_parent:  # the parent of the one commit of the clone is not there either
        git_history.parent_of(sha, cwd=clone)
    assert "no parent" in str(no_parent.value)


def test_the_commits_of_this_clone_are_found_and_not_skipped():
    """The history tests of the release and aging notes run on this clone: the commits they compare with their parents are in its history,
    each changed only the note it names, and the helper returns them instead of skipping."""
    for subject, note in (("docs(07-23): releases.md quotes the rerun of the recovery check", "results/rq2/releases.md"),
                          ("docs(07-23): release_small.md quotes the rerun of the recovery check", "results/rq2/release_small.md"),
                          ("docs(07-24): aging_beta.md states the degree cut and the simulator step", "results/rq2/aging_beta.md")):
        sha = git_history.require_commit(subject, cwd=ROOT)
        assert git_history.files_changed(sha, cwd=ROOT) == [note], subject
        assert len(git_history.parent_of(sha, cwd=ROOT)) == 40
