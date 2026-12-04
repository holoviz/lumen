import json

from types import SimpleNamespace

import pandas as pd
import param
import pytest

from tornado.httputil import HTTPHeaders, HTTPServerRequest, RequestStartLine
from tornado.web import Application

from lumen.rest import (
    _TABLES, DataFrameEndpoint, ParameterEndpoint, SchemaHandler, TableHandler,
    publish, unpublish,
)


class _SampleParams(param.Parameterized):
    x = param.Integer(default=0)
    label = param.String(default="")


@pytest.fixture(autouse=True)
def _clean_tables():
    saved = dict(_TABLES)
    _TABLES.clear()
    try:
        yield
    finally:
        _TABLES.clear()
        _TABLES.update(saved)


def _invoke_get(handler_cls, uri):
    req = HTTPServerRequest(
        start_line=RequestStartLine("GET", uri, "HTTP/1.1"),
        headers=HTTPHeaders({"Host": "localhost"}),
        connection=SimpleNamespace(set_close_callback=lambda cb: None),
    )
    handler = handler_cls(Application(), req)
    handler.get()
    return b"".join(handler._write_buffer)


def test_dataframe_endpoint_init_columns():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    ep = DataFrameEndpoint(data=df, columns=None)
    assert ep.columns == ["a", "b"]

    with pytest.raises(ValueError, match="missing"):
        DataFrameEndpoint(data=df, columns=["a", "missing"])


def test_dataframe_endpoint_query_filters_and_columns():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["p", "q", "r", "s"]})
    ep = DataFrameEndpoint(data=df, columns=["a", "b"])

    # Tuple range filter (regression test for & vs >=/<= precedence)
    assert json.loads(ep.query(a=(2, 3))) == [
        {"a": 2, "b": "q"},
        {"a": 3, "b": "r"},
    ]

    # List filter and scalar filter
    assert json.loads(ep.query(a=[1, 4])) == [
        {"a": 1, "b": "p"},
        {"a": 4, "b": "s"},
    ]
    assert json.loads(ep.query(b="q")) == [{"a": 2, "b": "q"}]

    # Column selection with and without row filtering
    assert json.loads(ep.query(columns=["b"])) == [
        {"b": "p"}, {"b": "q"}, {"b": "r"}, {"b": "s"},
    ]
    assert json.loads(ep.query(a=(2, 3), columns=["b"])) == [
        {"b": "q"}, {"b": "r"},
    ]

    # Unknown query column is ignored rather than raising KeyError
    assert json.loads(ep.query(nonexistent=123, a=2)) == [{"a": 2, "b": "q"}]


def test_dataframe_endpoint_query_only_returns_published_columns():
    df = pd.DataFrame({"a": [1, 2], "secret": ["x", "y"]})
    ep = DataFrameEndpoint(data=df, columns=["a"])

    assert json.loads(ep.query()) == [{"a": 1}, {"a": 2}]
    assert json.loads(ep.query(columns=["a", "secret"])) == [{"a": 1}, {"a": 2}]
    assert json.loads(ep.query(columns=["missing"])) == []


def test_parameter_endpoint_init_query_and_schema():
    items = [
        _SampleParams(x=1, label="one"),
        _SampleParams(x=2, label="two"),
        _SampleParams(x=3, label="three"),
    ]
    ep_default = ParameterEndpoint(data=items, columns=None)
    assert "x" in ep_default.columns and "label" in ep_default.columns

    ep = ParameterEndpoint(data=items, columns=["x", "label"])
    assert ep.columns == ["x", "label"]

    with pytest.raises(ValueError, match="missing"):
        ParameterEndpoint(data=items, columns=["x", "missing"])

    assert json.loads(ep.query(x=2)) == [{"x": 2, "label": "two"}]
    assert json.loads(ep.query(x=[1, 3])) == [{"x": 1, "label": "one"}, {"x": 3, "label": "three"}]
    assert json.loads(ep.query(x=(2, 3))) == [{"x": 2, "label": "two"}, {"x": 3, "label": "three"}]
    assert json.loads(ep.query(unknown="ignored", x=1)) == [{"x": 1, "label": "one"}]

    assert json.loads(ep.query(columns=["x"])) == [{"x": 1}, {"x": 2}, {"x": 3}]

    schema = ep.schema()
    assert set(schema["items"]["properties"]) == {"x", "label"}


def test_table_and_schema_handlers():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    publish("df_tbl", df, ["a", "b"])
    publish("param_tbl", [_SampleParams(x=10, label="ten")], ["x", "label"])

    try:
        # Data query with columns selection
        body = _invoke_get(TableHandler, "/data?table=df_tbl&columns=b")
        assert json.loads(body) == [{"b": "x"}, {"b": "y"}]

        # Parameter endpoint over HTTP
        body = _invoke_get(TableHandler, "/data?table=param_tbl")
        assert json.loads(body) == [{"x": 10, "label": "ten"}]

        # Schema for single table
        body = _invoke_get(SchemaHandler, "/schema?table=df_tbl")
        single = json.loads(body)
        assert set(single["items"]["properties"]) == {"a", "b"}

        # Schema for all tables when table query arg is omitted
        body = _invoke_get(SchemaHandler, "/schema")
        all_schemas = json.loads(body)
        assert set(all_schemas) == {"df_tbl", "param_tbl"}

        # Unknown table does not raise KeyError
        assert _invoke_get(SchemaHandler, "/schema?table=missing") == b""
    finally:
        unpublish("df_tbl")
        unpublish("param_tbl")
