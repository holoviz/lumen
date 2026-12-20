"""Access rules on the Data pages' less obvious read paths."""

from __future__ import annotations

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash.auth import Identity

from lumen.flowdash import CATALOG_KEY, SOURCES_KEY, ProjectCatalog
from lumen.flowdash.access import restricted_tables, sql_access_denied
from lumen.flowdash.metrics_admin import MetricsSettings
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

from .test_access import PROJECT_YAML, FakeApp, _make_context


def _shown(editor) -> str:
    return " ".join(map(str, [
        editor._source.options, editor._source.value, editor._table.options, editor._table.value,
        editor._yaml.value,
    ]))


def test_read_only_metric_editor_lists_no_source_table_or_column(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    sales_app = FakeApp(user="sam", groups=("sales",))
    editor = MetricsSettings(project, editable=False, app=sales_app)._editor
    assert "hr" not in _shown(editor) and "employees" not in _shown(editor)

    # What the browser can send, whatever the disabled widgets allow
    editor._source.value = "hr"
    editor._table.value = "salaries"
    shown = _shown(editor)
    assert "employees" not in shown and "salary" not in shown


def test_metric_editor_lists_only_what_its_admin_may_read(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    # An admin the catalog denies the salaries table
    admin = FakeApp(user="blocked_admin", admin=True)
    editor = MetricsSettings(project, editable=True, app=admin)._editor
    assert editor._source.options == ["hr", "sales"]
    editor._source.value = "hr"
    assert "employees" in editor._table.options and "salaries" not in editor._table.options
    editor._table.value = "salaries"
    assert "salary" not in editor._yaml.value


def test_demoted_admin_metric_editor_lists_nothing(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    app = FakeApp(user="root", admin=True)
    editor = MetricsSettings(project, editable=True, app=app)._editor
    app.admin = False
    editor._source.value = "sales"
    assert "orders" not in editor._table.options


def test_a_restricted_table_cannot_be_read_through_its_definition():
    tables = {
        "employees": "SELECT * FROM (VALUES (1, 'Ada', 'eng')) AS t(id, name, dept)",
        "salaries": "SELECT * FROM raw_salaries",
    }
    hr = DuckDBSource(uri=":memory:", tables=tables, initializers=["CREATE TABLE raw_salaries AS SELECT 1 AS salary"])
    _, context, _, _ = _make_context(hr_tables=tables)
    context[SOURCES_KEY]["hr"] = hr
    project = parse_project(PROJECT_YAML, PROJECT_FILE, context)
    context[CATALOG_KEY] = ProjectCatalog(project)
    finance = Identity("bob", groups=frozenset({"finance"}))
    hr_user = Identity("alice", groups=frozenset({"hr"}))
    assert sql_access_denied("SELECT * FROM raw_salaries", hr, context, identity=finance)
    assert sql_access_denied("SELECT * FROM employees", hr, context, identity=finance) is None
    assert sql_access_denied("SELECT * FROM raw_salaries", hr, context, identity=hr_user) is None


def test_sql_on_a_source_the_session_may_not_access_is_refused():
    _, context, hr, _ = _make_context()
    sales_user = Identity("sam", groups=frozenset({"sales"}))
    assert "permission to access source" in sql_access_denied("SELECT 1 AS one", hr, context, identity=sales_user)


def test_restricted_tables_of_a_denied_source_that_cannot_list_them_raise(monkeypatch):
    _, context, hr, _ = _make_context()
    sales_user = Identity("sam", groups=frozenset({"sales"}))

    def broken():
        raise RuntimeError("connection lost")

    monkeypatch.setattr(hr, "get_tables", broken)
    with pytest.raises(RuntimeError):
        restricted_tables(hr, context, identity=sales_user)
