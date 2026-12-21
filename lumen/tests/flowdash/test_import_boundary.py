"""
``lumen.flowdash`` and ``lumen.agent`` stand on FlowDash's views and Lumen's
SQL layer only: neither directly imports the classic dashboard stack (views, widget
filters, pandas transforms, variables, global state, dashboard and target),
which Lumen 2.0 removes. The modules are read, not imported, so a lazy
import inside a function counts too. Importing ``lumen`` itself still loads
those modules, so this checks the two packages' own imports, not what they load.
"""
from lumen.tests.flowdash._imports import (
    ROOT, _forbidden, _imported, _module,
)

PACKAGES = ("flowdash", "agent")


def _legacy_imports() -> set[tuple[str, str]]:
    found = set()
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            found.update((_module(path), name) for name in _imported(path) if _forbidden(name))
    return found


def test_imports_resolve_relative_to_their_package():
    assert "lumen.transforms.sql" in _imported(ROOT / "flowdash" / "nodes.py")
    assert "lumen.flowdash.views" in _imported(ROOT / "flowdash" / "__init__.py")
    assert _forbidden("lumen.views.base") and _forbidden("lumen.transforms")
    assert not _forbidden("lumen.transforms.sql") and not _forbidden("lumen.viewsx")


def test_flowdash_and_agent_import_nothing_of_the_classic_stack():
    found = _legacy_imports()
    assert not found, "\n".join(f"{module} imports {name}" for module, name in sorted(found))
