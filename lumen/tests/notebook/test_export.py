import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

try:
    import lumen.notebook  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.notebook could not be imported, skipping tests.", allow_module_level=True)

from lumen.notebook.export import dump_spec, format_output, make_preamble
from lumen.pipeline import Pipeline
from lumen.sources.data import read


@pytest.mark.parametrize("linesep", ["\n", "\r\n"])
def test_exported_code_rebuilds_data_on_any_platform(monkeypatch, linesep):
    """Windows ends lines with \\r\\n, and text with tabs makes YAML write escapes."""
    monkeypatch.setattr(os, "linesep", linesep)
    frame = pd.DataFrame({"category": ["A", "tab\there"], "value": [1.5, 2.0]})
    cell, _ = format_output(Pipeline(source=read({"tiny": frame}), table="tiny"))
    (preamble,) = make_preamble("")
    namespace = {}
    exec(f"{preamble.source}\n{cell.source}", namespace)
    assert namespace["pipeline"].data.to_dict("records") == frame.to_dict("records")


def test_exported_code_keeps_data_that_looks_like_code_as_data(capsys):
    frame = pd.DataFrame({"note": ['"+str(print(\'INJECTED\'))+r"', 'say """hi"""', "a|-1 b|2"]})
    cell, _ = format_output(Pipeline(source=read({"tiny": frame}), table="tiny"))
    (preamble,) = make_preamble("")
    namespace = {}
    exec(f"{preamble.source}\n{cell.source}", namespace)
    assert "INJECTED" not in capsys.readouterr().out
    assert namespace["pipeline"].data["note"].tolist() == frame["note"].tolist()


_ROUND_TRIP = """
import sys

import numpy as np
import pandas as pd
import yaml

if sys.argv[1] == "legacy":
    import lumen.ai.llm  # noqa: F401, registers representers on yaml.Dumper

from lumen.notebook.answer import Answer
from lumen.pipeline import Pipeline
from lumen.sources.data import read
from lumen.views.base import VegaLiteView, hvPlotView

if sys.argv[1] != "legacy":
    assert yaml.dump((0, 5)).startswith("!!python/tuple")

pipeline = Pipeline(source=read({"tiny": pd.DataFrame({"x": [1, 2], "y": [3.0, 4.0]})}), table="tiny")
views = [
    hvPlotView(pipeline=pipeline, kind="line", x="x", y="y", xlim=(0, 5)),
    VegaLiteView(pipeline=pipeline, spec={"mark": "bar", "encoding": {"x": {"field": "x"}}}, width=np.int64(200)),
]
for view in views:
    namespace = {}
    exec(Answer(question="?", status="success", pipeline=pipeline, view=view).code, namespace)
    rebuilt = namespace["view"]
    print(type(rebuilt).__name__, rebuilt.kwargs.get("xlim", rebuilt.kwargs.get("width")), len(rebuilt.pipeline.data))
"""


@pytest.mark.parametrize("imports", ["notebook", "legacy"])
def test_exported_code_rebuilds_tuple_and_numpy_settings(imports):
    """Spec values YAML cannot load safely as is, before and after a legacy import registers global representers."""
    run = subprocess.run([sys.executable, "-c", _ROUND_TRIP, imports], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split("\n")[:2] == ["hvPlotView [0, 5] 2", "VegaLiteView 200 2"]


def test_spec_dump_refuses_python_objects():
    with pytest.raises(yaml.YAMLError):
        dump_spec({"value": object()})


def test_spec_dump_keeps_multiline_text_exact():
    sql = "SELECT *\nFROM tiny  \n"
    assert yaml.safe_load(dump_spec({"sql": sql})) == {"sql": sql}
