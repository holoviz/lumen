from panel_flowdash.auth import Identity

from lumen.flowdash import (
    CATALOG_KEY, METRICS_KEY, SOURCE_ALIASES_KEY, SOURCES_KEY, ProjectCatalog,
)
from lumen.flowdash.metrics import ProjectMetrics
from lumen.flowdash.project import PROJECT_FILE, load_project, parse_project
from lumen.sources.duckdb import DuckDBSource

HR_TABLES = {
    "employees": "SELECT * FROM (VALUES (1, 'Ada', 'eng'), (2, 'Bo', 'sales')) AS t(id, name, dept)",
    "salaries": "SELECT * FROM (VALUES (1, 120000), (2, 95000)) AS t(id, salary)",
}

SALES_TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 50), (102, 75)) AS t(order_id, amount)",
}

PROJECT_YAML = """\
catalog:
  hr:
    access:
      allow_groups: [hr, finance]
      deny_users: [contractor]
    tables:
      salaries:
        assistant: false
        access:
          allow_groups: [hr]
          deny_users: [blocked_admin]
metrics:
  headcount:
    description: Number of employees.
    source: hr
    table: employees
    measures:
      total: COUNT(*)
  payroll:
    description: Total payroll.
    source: hr
    table: salaries
    measures:
      total_pay: SUM(salary)
    parameters:
      min_salary:
        type: integer
        default: 0
        column: salary
        op: ">="
  orders_total:
    description: Total order value.
    source: sales
    table: orders
    access:
      allow_groups: [sales]
    measures:
      revenue: SUM(amount)
  public_orders:
    description: Public order count.
    source: sales
    table: orders
    measures:
      n: COUNT(*)
"""


class FakeApp:
    def __init__(self, user: str = "ana", groups: tuple[str, ...] = (), *, admin: bool = False):
        self.identity = Identity(user=user, groups=frozenset(groups))
        self.admin = admin
        self.store = None
        self.editor = None

    @property
    def is_admin(self) -> bool:
        return self.admin

    def still_admin(self) -> bool:
        return self.admin

    def _authorize_admin(self, *, fresh: bool = False) -> bool:
        return self.admin


def _make_context(project_yaml: str = PROJECT_YAML, tmp_path=None, hr_tables=None):
    hr = DuckDBSource(uri=":memory:", tables=hr_tables or HR_TABLES)
    sales = DuckDBSource(uri=":memory:", tables=SALES_TABLES)
    sources = {"hr": hr, "sales": sales}
    context = {SOURCES_KEY: sources, SOURCE_ALIASES_KEY: {"people": "hr"}}
    if tmp_path is not None:
        path = tmp_path / PROJECT_FILE
        path.write_text(project_yaml, encoding="utf-8")
        project = load_project(path, context)
    else:
        project = parse_project(project_yaml, PROJECT_FILE, context)
    context[CATALOG_KEY] = ProjectCatalog(project)
    context[METRICS_KEY] = ProjectMetrics(project)
    project.context.setdefault(CATALOG_KEY, context[CATALOG_KEY])
    project.context.setdefault(METRICS_KEY, context[METRICS_KEY])
    return project, context, hr, sales
