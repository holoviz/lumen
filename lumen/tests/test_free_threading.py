import json
import subprocess

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lumen.tests import free_threading


@pytest.mark.skipif(not free_threading.FREE_THREADED, reason="Needs a free-threaded Python build.")
def test_extension_modules_with_free_threading_support_keep_the_gil_off():
    assert free_threading.modules_enabling_the_gil({"_json", "numpy._core._multiarray_umath"}) == {}


def test_the_probe_resumes_after_each_module_that_turns_the_gil_on(monkeypatch):
    # Each probe stops at the first module that turned the GIL on, so the
    # check starts a fresh one after it, and skips the known GIL packages.
    hits = {
        ("a", "b", "c", "d"): {"index": 1, "module": "_b", "import": "b"},
        ("c", "d"): {"index": 0, "module": "_b", "import": "c"},
        ("d",): None,
    }
    probed = []

    def run(args, **kwargs):
        names = tuple(args[3:])
        probed.append(names)
        hit = hits[names]
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(hit) if hit else "", stderr="")

    monkeypatch.setattr(free_threading.subprocess, "run", run)
    monkeypatch.setattr(free_threading, "NEEDS_THE_GIL", {"lxml": "reason"})

    found = free_threading.modules_enabling_the_gil({"d", "c", "b", "a", "lxml.etree"})

    assert found == {"b": "_b", "c": "_b"}
    assert probed == [("a", "b", "c", "d"), ("c", "d"), ("d",)]


def test_an_import_that_loads_a_known_gil_package_is_reported_as_not_checked(monkeypatch):
    # lxml turns the GIL on before x's own extension loads, so the probe
    # can't tell whether x needs it: say so rather than pass x silently.
    monkeypatch.setattr(free_threading, "NEEDS_THE_GIL", {"lxml": "reason"})
    monkeypatch.setattr(free_threading, "modules_enabling_the_gil", lambda names: {"x._ext": "lxml.etree"})
    config = MagicMock(spec=["pluginmanager"])
    reporter = config.pluginmanager.get_plugin.return_value
    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    check = free_threading.FreeThreadingCheck(config)
    monkeypatch.setattr(free_threading, "loaded_extension_modules", lambda: {"x._ext"})
    monkeypatch.setattr(free_threading.sys, "_is_gil_enabled", lambda: False, raising=False)

    check.pytest_sessionfinish(session)

    lines = [call.args[0] for call in reporter.line.call_args_list]
    assert any(line.startswith("Not checked 'x._ext'") for line in lines)
    assert session.exitstatus == pytest.ExitCode.OK
