import json
import os
import subprocess
import sys
import textwrap

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lumen.tests import free_threading


def test_no_known_gil_packages():
    assert free_threading.NEEDS_THE_GIL == {}


@pytest.mark.skipif(not free_threading.FREE_THREADED, reason="Needs a free-threaded Python build.")
def test_extension_modules_with_free_threading_support_keep_the_gil_off():
    assert free_threading.modules_enabling_the_gil({"_json", "numpy._core._multiarray_umath"}) == {}


@pytest.mark.skipif(not free_threading.FREE_THREADED, reason="Needs a free-threaded Python build.")
def test_lumen_features_keep_the_gil_off_without_python_gil_env():
    # Without PYTHON_GIL=0, importing any C extension that lacks free-threading
    # support flips sys._is_gil_enabled() back to True.
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = textwrap.dedent("""
        import io
        import sys

        import pandas as pd

        assert not sys._is_gil_enabled(), "Interpreter started with GIL enabled"

        import lumen
        import lumen.documents
        import lumen.documents.sync
        import lumen.flowdash
        from panel_flowdash.project import parse_project_data
        from ruamel.yaml import YAML
        from ruamel.yaml.scalarstring import LiteralScalarString

        from lumen.documents.extractors.text import extract
        from lumen.sources.ingest import read_file_to_dataframes, read_html_tables

        html = (
            b"<!doctype html><html><head><title>x</title></head><body>"
            b"<h1>Report</h1><p>Alpha &amp; Beta</p>"
            b"<table><caption>T</caption><tr><th>A</th><th>B</th></tr>"
            b"<tr><td>1</td><td>2</td></tr></table></body></html>"
        )
        res = extract(html, "html")
        assert len(res["sections"]) == 4

        md = extract(b"# Title\\n\\nBody text\\n", "markdown")
        assert len(md["sections"]) == 2

        tables = read_html_tables(html, "data")
        assert list(tables["data"]["A"]) == [1]

        # Exercise the exact ruamel.yaml paths metrics_admin and metrics_edit use.
        rt = YAML()
        buf_yaml = io.StringIO()
        rt.dump({"sql": LiteralScalarString("SELECT 1\\nFROM sales\\n")}, buf_yaml)
        yaml_text = buf_yaml.getvalue()
        assert "SELECT 1" in yaml_text
        assert YAML(typ="safe", pure=True).compose(yaml_text) is not None
        parsed_yaml, _ = parse_project_data(yaml_text, None)
        assert "SELECT 1" in parsed_yaml["sql"]

        try:
            import openpyxl  # noqa: F401
        except ImportError:
            pass
        else:
            buf = io.BytesIO()
            pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(buf, index=False)
            assert pd.ExcelFile(io.BytesIO(buf.getvalue())).sheet_names == ["Sheet1"]
            buf.seek(0)
            parsed = read_file_to_dataframes(buf, "xlsx", alias="sheet")
            assert list(parsed.tables["sheet"]["a"]) == [1, 2]

        forbidden = {"lxml", "lxml.etree", "_ruamel_yaml", "ruamel.yaml.clib"}
        loaded = forbidden & sys.modules.keys()
        assert not loaded, f"Loaded GIL-requiring modules: {sorted(loaded)}"
        assert not sys._is_gil_enabled(), "GIL was re-enabled during Lumen feature execution"
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False, timeout=90)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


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
