import datetime as dt
import os
import subprocess
import sys
import warnings

import numpy as np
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

if sys.argv[1] == "representers":
    # Global representers another library may register, as Lumen 1.x's lumen.ai did
    yaml.add_representer(tuple, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data))
    yaml.add_multi_representer(np.generic, lambda dumper, data: dumper.represent_data(data.item()))
    yaml.add_multi_representer(np.ndarray, lambda dumper, data: dumper.represent_list(data.tolist()))

from lumen.notebook.answer import Answer
from lumen.pipeline import Pipeline
from lumen.sources.data import read
from lumen.views.base import VegaLiteView, hvPlotView

if sys.argv[1] != "representers":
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


@pytest.mark.parametrize("imports", ["notebook", "representers"])
def test_exported_code_rebuilds_tuple_and_numpy_settings(imports):
    """Spec values YAML cannot load safely as is, with and without global representers registered on yaml.Dumper."""
    run = subprocess.run([sys.executable, "-c", _ROUND_TRIP, imports], capture_output=True, text=True, check=False, timeout=90)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split("\n")[:2] == ["hvPlotView [0, 5] 2", "VegaLiteView 200 2"]


_DATE_LIMITS = """
import sys

import holoviews as hv
import numpy as np
import pandas as pd
import yaml

if sys.argv[1] == "representers":
    # Global representers another library may register, as Lumen 1.x's lumen.ai did
    yaml.add_representer(tuple, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data))
    yaml.add_multi_representer(np.generic, lambda dumper, data: dumper.represent_data(data.item()))
    yaml.add_multi_representer(np.ndarray, lambda dumper, data: dumper.represent_list(data.tolist()))

from lumen.notebook.answer import Answer
from lumen.pipeline import Pipeline
from lumen.sources.data import read
from lumen.views.base import hvPlotView

start, end = (np.datetime64(value) for value in sys.argv[2:4])
frame = pd.DataFrame({"x": pd.to_datetime([str(start), str(end)]), "y": [3.0, 4.0]})
pipeline = Pipeline(source=read({"tiny": frame}), table="tiny")
view = hvPlotView(pipeline=pipeline, kind="line", x="x", y="y", xlim=(start, end))
namespace = {}
exec(Answer(question="?", status="success", pipeline=pipeline, view=view).code, namespace)
x_range = hv.render(namespace["view"].get_panel().object).x_range
print(pd.Timestamp(x_range.start, unit="ms"), pd.Timestamp(x_range.end, unit="ms"))
"""


@pytest.mark.parametrize("imports", ["notebook", "representers"])
@pytest.mark.parametrize("limits", [
    ("2026-01-01", "2026-01-05"),
    ("2026-01-01T06:30:00", "2026-01-01T18:45:00"),
    ("2026-01-01T06:30:00.000000000", "2026-01-01T18:45:00.000000000"),
], ids=["day", "second", "nanosecond"])
def test_exported_code_keeps_date_limits(limits, imports):
    run = subprocess.run([sys.executable, "-c", _DATE_LIMITS, imports, *limits], capture_output=True, text=True, check=False, timeout=90)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == " ".join(str(pd.Timestamp(limit)) for limit in limits)


with warnings.catch_warnings():
    warnings.simplefilter("ignore", PendingDeprecationWarning)
    _MATRIX = np.matrix([[1, 2], [3, 4]])


@pytest.mark.parametrize(("value", "expected"), [
    (np.ma.array([1., 2., 3.], mask=[False, True, False]), [1.0, None, 3.0]),
    (_MATRIX, [[1, 2], [3, 4]]),
    (np.arange(8.0).reshape(2, 2, 2), [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]),
    (np.array([True, False]), [True, False]),
    (np.array(["a", "b\nc"]), ["a", "b\nc"]),
    (np.array(["a", 1], dtype=object), ["a", 1]),
    (np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"), [dt.date(2026, 1, 1), dt.date(2026, 1, 2)]),
    (np.array(["2026-01-01T06:30:00.000000001", "NaT"], dtype="datetime64[ns]"), [dt.datetime(2026, 1, 1, 6, 30), None]),
    (np.ma.array(np.array(["2026-01-01T06:30", "2026-01-02"], dtype="datetime64[s]"), mask=[False, True]), [dt.datetime(2026, 1, 1, 6, 30), None]),
    (np.datetime64("2026-01-01T06:30:00", "ns"), dt.datetime(2026, 1, 1, 6, 30)),
    (np.array(7), 7),
    (np.float32(0.5), 0.5),
], ids=["masked", "matrix", "3d", "bool", "str", "object", "dates", "datetime-ns", "masked-datetime", "datetime-scalar", "0d", "float32"])
def test_spec_dump_round_trips_numpy_values(value, expected):
    assert yaml.safe_load(dump_spec({"value": value}))["value"] == expected


@pytest.mark.parametrize("value", [
    np.timedelta64(1, "D"), np.timedelta64(1, "ns"), np.array([1, 2], dtype="timedelta64[ns]"),
    np.complex128(1j), np.array([1j]), np.bytes_(b"a"), np.array([b"a"]),
    np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")]), np.array([object()], dtype=object),
    pd.Timestamp("2026-01-01"),
], ids=["timedelta-day", "timedelta-ns", "timedelta-array", "complex", "complex-array", "bytes", "bytes-array", "structured", "object-array", "timestamp"])
def test_spec_dump_refuses_values_safe_load_cannot_rebuild(value):
    with pytest.raises(yaml.YAMLError):
        dump_spec({"value": value})


@pytest.mark.skipif(not hasattr(np.dtypes, "StringDType"), reason="needs NumPy 2 StringDType")
def test_spec_dump_keeps_variable_width_strings():
    value = np.array(["Alpha", "Beta"], dtype=np.dtypes.StringDType())
    assert yaml.safe_load(dump_spec({"value": value})) == {"value": ["Alpha", "Beta"]}


@pytest.mark.parametrize("value", [
    np.longdouble("0.5"), np.array(np.longdouble("0.5")), np.array([np.longdouble("0.5")]),
], ids=["scalar", "0d", "vector"])
def test_spec_dump_refuses_extended_precision_floats(value):
    with pytest.raises(yaml.YAMLError):
        dump_spec({"value": value})


def test_spec_dump_refuses_python_objects():
    with pytest.raises(yaml.YAMLError):
        dump_spec({"value": object()})


def test_spec_dump_keeps_multiline_text_exact():
    sql = "SELECT *\nFROM tiny  \n"
    assert yaml.safe_load(dump_spec({"sql": sql})) == {"sql": sql}
