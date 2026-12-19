"""History helpers for the tests that read a commit of this repository (list-form git calls, no shell).

Some facts of the notes are facts of history: a note commit changed only the note, and the tables of its parent are the tables it
left alone. A test of such a fact compares the commit with its own parent, never with HEAD, so a later rerun of a stage cannot break
it. The commit is looked up by its exact subject and `require_commit` skips the test, with a reason, when the history does not have
it (a shallow clone, a squash merge of the branch, a rebase or a reworded commit).

    sha = git_history.require_commit("docs(07-23): releases.md quotes the rerun of the recovery check")
    before = git_history.blob_at(f"{sha}^", "results/rq2/releases.md")
"""
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT):
    return subprocess.run(["git", *args], capture_output=True, cwd=str(cwd))


def text_of(*args, cwd=ROOT):
    done = run(*args, cwd=cwd)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8")


def is_shallow(cwd=ROOT):
    """True when the clone is shallow (its history was cut)."""
    return text_of("rev-parse", "--is-shallow-repository", cwd=cwd).strip() == "true"


@lru_cache(maxsize=None)
def _subjects(cwd):
    out = text_of("log", "--format=%H%x09%s", "HEAD", cwd=cwd)
    return tuple(tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line)


def commit_with_subject(subject, cwd=ROOT):
    """The newest commit of the history of HEAD whose subject is exactly `subject` (not a part of it, not a pattern); None when there is none."""
    for sha, found in _subjects(str(cwd)):
        if found == subject:
            return sha
    return None


def require_commit(subject, cwd=ROOT):
    """commit_with_subject, or a skip of the test that names the subject and the usual causes of its absence."""
    sha = commit_with_subject(subject, cwd=cwd)
    if sha is None:
        cause = "this clone is shallow" if is_shallow(cwd=cwd) else "the history has been rewritten or squashed"
        pytest.skip(f"the commit {subject!r} is not in the history of HEAD ({cause}; a shallow clone, a squash merge or a rebase takes such a "
                    "commit away): the fact of that commit cannot be checked here")
    return sha


def parent_of(sha, cwd=ROOT):
    """The first parent of a commit; the test is skipped when it has none in this history (the root of a shallow clone)."""
    done = run("rev-parse", "--verify", "--quiet", f"{sha}^", cwd=cwd)
    if done.returncode != 0:
        pytest.skip(f"the commit {sha[:7]} has no parent in this history (a shallow clone cuts it): its change cannot be checked here")
    return done.stdout.decode("utf-8").strip()


def files_changed(sha, cwd=ROOT):
    """The paths a commit changed, in git's order."""
    return text_of("show", "--name-only", "--format=", sha, cwd=cwd).split()


def blob_at(ref, path, cwd=ROOT):
    """The bytes of a repository path at a commit; an assertion error naming git's message when it is not there."""
    done = run("show", f"{ref}:{path}", cwd=cwd)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout
