from types import SimpleNamespace

from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.auth import Identity

from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, METRICS_KEY, SOURCES_KEY, ProjectCatalog,
)
from lumen.flowdash.access import bind_identity
from lumen.flowdash.metrics import ProjectMetrics
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

HR_TABLES = {
    "employees": "SELECT * FROM (VALUES (1, 'Ada', 'eng'), (2, 'Bo', 'sales')) AS t(id, name, dept)",
    "salaries": "SELECT * FROM (VALUES (1, 120000), (2, 95000)) AS t(id, salary)",
    "notes": "SELECT * FROM (VALUES (1, 'ok')) AS t(id, note)",
}

SALES_TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 50), (102, 75)) AS t(order_id, amount)",
}

PROJECT_YAML = """\
catalog:
  hr:
    access:
      allow_groups: [hr, finance]
    tables:
      salaries:
        access:
          allow_groups: [hr]
      notes:
        assistant: false
metrics:
  headcount:
    description: Employee count.
    source: hr
    table: employees
    measures: {total: COUNT(*)}
  payroll:
    description: Total payroll.
    source: hr
    table: salaries
    measures: {total_pay: SUM(salary)}
  sales_rev:
    description: Sales revenue.
    source: sales
    table: orders
    access:
      allow_groups: [sales]
    measures: {revenue: SUM(amount)}
"""


def _session(identity: Identity | None, *, admin: bool = False, hr_tables=None):
    hr = DuckDBSource(uri=":memory:", tables=hr_tables or HR_TABLES)
    sales = DuckDBSource(uri=":memory:", tables=SALES_TABLES)
    context = {SOURCES_KEY: {"hr": hr, "sales": sales}}
    project = parse_project(PROJECT_YAML, PROJECT_FILE, context)
    context[CATALOG_KEY] = ProjectCatalog(project)
    context[METRICS_KEY] = ProjectMetrics(project)
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False, context=context)
    bind_identity(editor, identity, admin=admin)
    ops = DashboardOps(editor)
    deps = FlowDashDeps(ops)

    def close():
        editor.dispose()
        hr.close()
        sales.close()

    session = SimpleNamespace(editor=editor, ops=ops, deps=deps, close=close)
    return session, SimpleNamespace(deps=deps)
