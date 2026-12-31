"""
Fails a test session on free-threaded Python when it loaded an extension module that needs the GIL.

An extension module that doesn't declare free-threading support turns the GIL
back on when it is imported, unless ``PYTHON_GIL=0`` forces it off, in which
case the module runs without the GIL it relies on and nothing says so. The
test-314t environment sets ``PYTHON_GIL=0``, so ``sys._is_gil_enabled()``
stays False either way. At the end of the session this plugin therefore
imports every extension module the session loaded again, in a subprocess
with the GIL left at its default, and reports the modules that turned it on.
Under xdist each worker reports the modules it loaded and the controller
checks them once.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import sysconfig

from importlib.machinery import ExtensionFileLoader

import pytest

from packaging.version import Version

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))

_WORKER_KEY = "lumen_extension_modules"


def _lxml_needs_the_gil() -> str | None:
    try:
        installed = importlib.metadata.version("lxml")
    except importlib.metadata.PackageNotFoundError:
        return None
    if Version(installed).major < 7:
        return f"lxml {installed} does not declare free-threading support (upgrade to lxml >= 7.0.0b1)"
    return None


def _needs_the_gil() -> dict[str, str]:
    known: dict[str, str] = {}
    if reason := _lxml_needs_the_gil():
        known["lxml"] = reason
    return known


# Packages known to need the GIL, with why; the check reports them without
# failing. Remove an entry once a release declares free-threading support.
NEEDS_THE_GIL: dict[str, str] = _needs_the_gil()

# Imports the modules named in argv one by one and prints, as JSON, the
# module the first GIL warning named and the index of the import that
# triggered it, or nothing when the GIL stayed off. The GIL stays on once
# enabled, so the caller resumes after that index in a fresh process.
_PROBE = r"""
import importlib, json, re, sys, warnings

warnings.simplefilter("always")
names = sys.argv[1:]
for index, name in enumerate(names):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            importlib.import_module(name)
        except Exception:
            continue
    if sys._is_gil_enabled():
        culprit = name
        for warning in caught:
            if match := re.search(r"enabled to load module '([^']+)'", str(warning.message)):
                culprit = match.group(1)
        print(json.dumps({"index": index, "module": culprit, "import": name}))
        break
"""


def loaded_extension_modules() -> set[str]:
    """The names of the extension modules (shared libraries) in ``sys.modules``."""
    names = set()
    for name, module in list(sys.modules.items()):
        spec = getattr(module, "__spec__", None)
        if spec is not None and isinstance(spec.loader, ExtensionFileLoader):
            names.add(name)
    return names


def _package(name: str) -> str:
    return name.partition(".")[0]


def modules_enabling_the_gil(names, max_probes: int = 25) -> dict[str, str]:
    """Maps each import among ``names`` that turns the GIL on in a fresh interpreter to the module that did.

    The modules of the packages in ``NEEDS_THE_GIL`` are not imported
    directly, but still show up when another module imports them.
    """
    env = {key: value for key, value in os.environ.items() if key != "PYTHON_GIL"}
    pending = sorted(name for name in names if _package(name) not in NEEDS_THE_GIL)
    found: dict[str, str] = {}
    for _ in range(max_probes):
        if not pending:
            break
        result = subprocess.run(
            [sys.executable, "-c", _PROBE, *pending], capture_output=True, text=True, env=env, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"The GIL probe failed:\n{result.stderr[-2000:]}")
        output = result.stdout.strip().splitlines()
        if not output:
            break
        hit = json.loads(output[-1])
        found[hit["import"]] = hit["module"]
        pending = pending[hit["index"] + 1:]
    return found


class FreeThreadingCheck:
    """Collects the loaded extension modules and fails the session if one needs the GIL."""

    def __init__(self, config):
        self.config = config
        self.modules: set[str] = set()
        self.gil_enabled = False

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        output = getattr(node, "workeroutput", {}).get(_WORKER_KEY)
        if output:
            self.modules.update(output["modules"])
            self.gil_enabled |= output["gil_enabled"]

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session):
        self.modules |= loaded_extension_modules()
        self.gil_enabled |= sys._is_gil_enabled()
        if hasattr(self.config, "workeroutput"):
            self.config.workeroutput[_WORKER_KEY] = {
                "modules": sorted(self.modules), "gil_enabled": self.gil_enabled,
            }
            return
        culprits = modules_enabling_the_gil(self.modules)
        known = sorted({_package(name) for name in self.modules if _package(name) in NEEDS_THE_GIL})
        unknown = {imported: module for imported, module in culprits.items() if _package(module) not in NEEDS_THE_GIL}
        # The GIL was already on when such a module's own extension loaded,
        # so the probe can't tell whether it needs the GIL too.
        unchecked = {
            imported: module for imported, module in culprits.items()
            if _package(module) in NEEDS_THE_GIL and _package(imported) != _package(module)
        }
        failed = bool(unknown) or self.gil_enabled
        lines = []
        if self.gil_enabled:
            lines.append("The session ran with the GIL enabled; run it with PYTHON_GIL=0.")
        lines += [
            f"Importing {imported!r} turns the GIL on: {module!r} doesn't declare free-threading support."
            for imported, module in unknown.items()
        ]
        lines += [
            f"Not checked {imported!r}: importing it loads {_package(module)!r}, which turns the GIL on first."
            for imported, module in unchecked.items()
        ]
        lines += [f"Loaded {package!r}, which needs the GIL: {NEEDS_THE_GIL[package]}." for package in known]
        reporter = self.config.pluginmanager.get_plugin("terminalreporter")
        if lines and reporter is not None:
            reporter.section("free-threading", sep="=", red=failed, yellow=not failed, bold=True)
            for line in lines:
                reporter.line(line)
        if failed and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def register(config) -> None:
    if FREE_THREADED:
        config.pluginmanager.register(FreeThreadingCheck(config), "lumen-free-threading")
