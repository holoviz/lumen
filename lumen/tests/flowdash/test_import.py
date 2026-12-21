import ast
import importlib.metadata
import os
import subprocess
import sys
import textwrap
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
        "import sys, lumen, lumen.ai.decisions, lumen.ai.tool_trace, lumen.ai.usage, lumen.evals.runner, lumen.evals.bird; "
        "from lumen.ai import Choice, Jev, Noul, OpenRouterDecisionModel; "
        "print(sorted(m for m in sys.modules if m.split('.')[:2] in (['lumen', 'flowdash'], ['lumen', 'agent']) "
        "or m.startswith('panel_flowdash')))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_flowdash_type_checking_imports_match_lazy_exports():
    """Type checkers should resolve each lazy export from the same module as Python."""
    import lumen.flowdash as fd

    tree = ast.parse(Path(fd.__file__).read_text(encoding="utf-8"))
    imports = {
        alias.asname or alias.name: node.module
        for block in tree.body
        if isinstance(block, ast.If) and isinstance(block.test, ast.Name) and block.test.id == "TYPE_CHECKING"
        for node in block.body if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert imports == fd._MODULES


def test_lightweight_imports_start_no_threads_or_data_stack():
    code = textwrap.dedent("""
        import sys
        import threading
        from unittest.mock import patch

        with patch.object(threading.Thread, 'start') as start:
            import lumen.documents
            import lumen.flowdash as fd
            start.assert_not_called()
        assert not {'lumen.pipeline', 'lumen.data', 'panel_flowdash', 'duckdb'} & sys.modules.keys()
        assert set(fd.__all__) <= set(dir(fd))
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_project_loaders_register_sections_on_first_access():
    pytest.importorskip("duckdb")
    code = textwrap.dedent("""
        from lumen.flowdash import home, project
        assert home._executor.cache_info().currsize == 0
        assert {'decisions', 'metrics', 'catalog', 'uploads', 'analyses'} <= project.sections().keys()
        for name in ('sections', 'load_project', 'parse_project'):
            assert getattr(project, name) is vars(project)[name]
        from lumen.config import config
        from lumen.state import state
        import lumen
        assert lumen.config is config and lumen.state is state
        from lumen.pipeline import Pipeline
        assert lumen.Pipeline is Pipeline
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_component_discovery_registers_sections_and_former_views():
    pytest.importorskip("duckdb")
    code = textwrap.dedent("""
        from panel_flowdash.component_library import library_components
        from panel_flowdash.project import sections

        entries = library_components('lumen.flowdash')
        assert {'decisions', 'metrics', 'catalog', 'uploads', 'analyses'} <= sections().keys()
        import lumen.flowdash as fd
        assert vars(fd)['__flowdash_components__'] is fd.COMPONENTS
        assert set(entries) == set(fd.COMPONENTS)
        assert {fd.ANALYSIS_ID, fd.DERIVE_ID, fd.SOURCE_ID} <= entries.keys()
        for former, current in fd.FORMER_VIEW_IDS.items():
            assert former in fd.VIEW_KINDS[current].cls.__panel_app_metadata__.aliases
        for name in fd.__all__:
            getattr(fd, name)
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_lumen_flowdash_imports_nothing_from_lumen_ai():
    from lumen.tests.data.test_boundary import legacy_ai_imports

    assert legacy_ai_imports("lumen.flowdash") == {}


FLOWDASH_SCRIPT = textwrap.dedent("""
    import importlib
    import importlib.abc
    import os
    import pkgutil
    import sys
    import types

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "lumen.ai" or name.startswith("lumen.ai."):
                raise AssertionError(f"{name} was imported")
            return None

    sys.meta_path.insert(0, Blocker())

    import lumen.flowdash

    for info in pkgutil.walk_packages(lumen.flowdash.__path__, "lumen.flowdash."):
        importlib.import_module(info.name)

    from lumen.flowdash.analysis import _analysis_base
    from lumen.flowdash.checks import check_chart
    from lumen.flowdash.dbt_metrics import DbtConfig, _make_client

    assert _analysis_base().__module__ == "lumen.analysis"
    spec = {"mark": "bar", "transform": [{"calculate": "datum.a", "as": "b"}],
            "encoding": {"x": {"field": "a", "type": "nominal"}, "y": {"field": "b", "type": "quantitative"}}}
    check_chart(spec, ["a"])

    dbtsl = types.ModuleType("dbtsl.asyncio")
    dbtsl.AsyncSemanticLayerClient = lambda **kwargs: kwargs
    sys.modules["dbtsl"] = types.ModuleType("dbtsl")
    sys.modules["dbtsl.asyncio"] = dbtsl
    os.environ["DBT_AUTH_TOKEN"] = "token"
    client = _make_client(DbtConfig(source="s", environment_id=1))
    assert client == {"environment_id": 1, "auth_token": "token", "host": "semantic-layer.cloud.getdbt.com"}
    print("ok")
""")


def test_lumen_flowdash_loads_no_lumen_ai_module():
    pytest.importorskip("duckdb")
    result = subprocess.run([sys.executable, "-c", FLOWDASH_SCRIPT], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
