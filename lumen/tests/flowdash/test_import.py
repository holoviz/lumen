import importlib.metadata
import subprocess
import sys
import tomllib

from pathlib import Path

import pytest

from packaging.requirements import Requirement

import lumen


def _requirements() -> list[str]:
    """Lumen's declared requirements: the checkout's pyproject.toml, else the installed metadata."""
    pyproject = Path(lumen.__file__).resolve().parents[1] / "pyproject.toml"
    if pyproject.exists():
        return tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    return importlib.metadata.requires("lumen") or []


def test_panel_flowdash_with_its_agent_extra_is_a_core_dependency():
    requirements = [Requirement(r) for r in _requirements()]
    flowdash = [r for r in requirements if r.name == "panel-flowdash"]

    assert len(flowdash) == 1
    assert flowdash[0].marker is None
    assert flowdash[0].extras == {"agent"}


def test_lumen_does_not_import_flowdash_or_agent():
    pytest.importorskip("lumen.ai")
    pytest.importorskip("pydantic_evals")
    code = (
        "import sys, lumen, lumen.ai, lumen.ai.evals.harness; "
        "print(sorted(m for m in sys.modules if m.split('.')[:2] in (['lumen', 'flowdash'], ['lumen', 'agent']) "
        "or m.startswith('panel_flowdash')))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
