import importlib.metadata
import os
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
    flowdash = [r for r in requirements if r.name == "panel-flowdash" and r.marker is None]

    assert len(flowdash) == 1
    assert flowdash[0].extras == {"agent"}


def _extra_requirements(extra: str) -> list[Requirement]:
    """The requirements of one of Lumen's extras: the checkout's pyproject.toml, else the installed metadata."""
    pyproject = Path(lumen.__file__).resolve().parents[1] / "pyproject.toml"
    if pyproject.exists():
        optional = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]
        return [Requirement(r) for r in optional.get(extra, [])]
    requirements = [Requirement(r) for r in importlib.metadata.requires("lumen") or []]
    return [r for r in requirements if r.marker is not None and r.marker.evaluate({"extra": extra})]


def test_the_mcp_extra_brings_flowdash_mcp_servers_and_fastmcp():
    mcp = {r.name: r for r in _extra_requirements("mcp")}

    assert "fastmcp" in mcp
    assert mcp["panel-flowdash"].extras == {"mcp"}


def test_the_pixi_flowdash_feature_installs_the_mcp_clients():
    pixi = Path(__file__).parents[3] / "pixi.toml"
    if not pixi.exists():
        pytest.skip("Lumen is not run from a checkout.")
    feature = tomllib.loads(pixi.read_text())["feature"]["flowdash"]

    assert "mcp" in feature["pypi-dependencies"]["panel-flowdash"]["extras"]
    assert "fastmcp" in feature["dependencies"]


@pytest.mark.skipif("PIXI_ENVIRONMENT_NAME" not in os.environ, reason="Only pixi environments promise the MCP clients.")
def test_the_mcp_clients_import_in_a_pixi_environment():
    import fastmcp  # noqa: F401
    import panel_flowdash.agent.mcp  # noqa: F401

    from pydantic_ai.mcp import MCPToolset  # noqa: F401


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
