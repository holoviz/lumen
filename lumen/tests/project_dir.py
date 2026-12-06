"""
Keeps the tests from writing panel-flowdash's ``.flowdash/`` into the checkout.

An app Lumen builds without a project keeps its project directory in the
working directory, and panel-flowdash writes its usage ledger and audit log
to ``.flowdash/`` there whenever the app reads data. Each test therefore runs
in a working directory of its own, and the session fails if one wrote to
``.flowdash/`` in the directory pytest was started from anyway.
"""
import os

from pathlib import Path

import pytest

FLOWDASH_DIR = ".flowdash"


def _snapshot(directory: Path) -> dict[str, float]:
    return {str(path): path.stat().st_mtime for path in directory.rglob("*") if path.is_file()}


_started_in = Path.cwd()
_before = _snapshot(_started_in / FLOWDASH_DIR)
_reported: list[bool] = []


# The checkout's root, where the ``lumen`` under test is imported from.
_ROOT = Path(__file__).resolve().parents[2]


def _subprocess_path() -> str:
    """PYTHONPATH for the tests' subprocesses: the checkout first, then the entries pytest started with.

    Relative entries (``PYTHONPATH=.``) and ``python -c``'s working directory
    pointed at the checkout before the test moved out of it.
    """
    entries = [str(_ROOT)]
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry and (path := str((_started_in / entry).resolve())) not in entries:
            entries.append(path)
    return os.pathsep.join(entries)


@pytest.fixture(autouse=True)
def cwd_outside_the_checkout(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", _subprocess_path())
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


def written_flowdash_files() -> list[str]:
    """The files under ``.flowdash/`` the session added or changed."""
    after = _snapshot(_started_in / FLOWDASH_DIR)
    return sorted(path for path, mtime in after.items() if _before.get(path) != mtime)


def pytest_sessionfinish(session, exitstatus):
    # Under xdist the controller checks once every worker is done; a run of
    # lumen/tests and tests/evals imports this hook from both conftests.
    if os.environ.get("PYTEST_XDIST_WORKER") or _reported or not (written := written_flowdash_files()):
        return
    _reported.append(True)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"The tests wrote to {_started_in / FLOWDASH_DIR}, which belongs to the checkout: "
            + ", ".join(written), red=True,
        )
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
