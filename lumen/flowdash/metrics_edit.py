"""
Reading, checking, previewing and writing the project file's ``metrics:``
section (see ``lumen.flowdash.metrics``), for any view that edits it: the
Data section, the admin view, the setup wizard and Save as metric.

``raw_section`` reads the section as the file has it now; ``check_metric``
says why a definition would be refused, by the field each problem
concerns, with the same loader the app reads the file with;
``preview_metric`` runs a definition read-only on its source, capped at
``PREVIEW_ROWS`` rows and ``PREVIEW_TIMEOUT`` seconds. ``save_metric`` and
``delete_metric`` check again that the caller is an admin and write the
section with ``Project.set``, refusing an invalid definition and a metric
another admin changed since it was read.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import typing as t

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ruamel.yaml.scalarstring import LiteralScalarString

from ..sources.base import BaseSQLSource
from .access import (
    access_to_dict, is_admin, lockout_reason, normalize_access,
    session_identity,
)
from .metrics import (
    _NAME, DBT_KEY, SECTION, Metric, MetricCheckError, MetricSet, Query,
    _Reader, aggregate, bind_sql, check_metrics, coerce_dimension_values,
    prepare, table_columns, table_sql,
)
from .project import (
    Problem, Project, ProjectError, Section,
)

logger = logging.getLogger(__name__)

# The rows a preview query returns at most, and how long it may run.
PREVIEW_ROWS = 10
PREVIEW_TIMEOUT = 5

# The pseudo key of a metric's name, for problems with the name itself.
NAME_KEY = "name"

NOT_ADMIN = "Only admins can change metrics, so this was not saved."
NOT_ADMIN_ACCESS = "Only admins can change access rules, so this was not saved."
NOT_ADMIN_PREVIEW = "Only admins can preview metrics."

# The definition a writer read before changing it, when it did not say.
UNSET: t.Any = object()


# ---------------------------------------------------------------------------
# Reading and checking the section


def raw_section(project: Project) -> dict[str, t.Any]:
    """The ``metrics:`` section as plain YAML data, as the project file has it now."""
    from panel_flowdash.project import current_raw_section

    value = current_raw_section(project, SECTION)
    return value if isinstance(value, dict) else {}


def replace_metric(current: Mapping[str, t.Any], original: str | None, name: str, spec: t.Any) -> dict[str, t.Any]:
    """``current`` with ``original`` replaced by ``name``, in its place, or ``name`` added at the end."""
    result: dict[str, t.Any] = {}
    placed = False
    for key, value in current.items():
        if key == original:
            result[name] = spec
            placed = True
        elif key != name:
            result[key] = value
    if not placed:
        result[name] = spec
    return result


def _problem(name: str, keys: Sequence[str], message: str) -> Problem:
    return Problem(message, section=SECTION, keys=(name, *keys))


def masked(problems: Sequence[Problem]) -> list[Problem]:
    """``problems`` with any credentials an engine's error quotes masked, to show."""
    from panel_flowdash.value_text import redact_secrets

    return [dataclasses.replace(p, message=redact_secrets(p.message)) for p in problems]


def load_metrics(project: Project, section: Mapping[str, t.Any]) -> tuple[MetricSet, list[Problem]]:
    """
    ``section`` read as the app reads the ``metrics:`` section of
    ``project``, and checked against the project's sources when its context
    has them; a metric over a source the app does not serve is a problem
    here, not a warning, since saving it would leave it out.
    """
    from .nodes import SOURCES_KEY

    candidate = Project(project.path, {**project.data, SECTION: dict(section)}, {}, project.context)
    try:
        metrics = _Reader(Section(SECTION, dict(section), candidate)).read()
    except ProjectError as exc:
        return MetricSet(), list(exc.problems)
    if SOURCES_KEY not in project.context:
        return metrics, []
    return check_metrics(metrics, project.context)


def _readonly_origin(project: Project, name: str) -> str | None:
    """The external origin (e.g. ``'dbt'``) of ``name`` if it is a read-only inherited metric."""
    from .metrics import METRICS_KEY

    current = (project.context or {}).get(METRICS_KEY)
    if current is None:
        return None
    snapshot = current.snapshot() if hasattr(current, "snapshot") else current
    if name in snapshot and getattr(snapshot[name], "read_only", False):
        return snapshot[name].origin
    failure = getattr(snapshot, "failures", {}).get(name)
    if failure is not None and getattr(failure.metric, "read_only", False):
        return failure.metric.origin
    return None


def name_problem(name: t.Any) -> Problem | None:
    """Why ``name`` cannot name a metric, if it cannot."""
    if isinstance(name, str) and _NAME.fullmatch(name):
        return None
    return _problem(str(name), (NAME_KEY,), "A metric's name is letters, digits and underscores, "
                    "starting with a letter, e.g. capacity_mw.")


def _name_problems(
    project: Project, name: str, spec: t.Any, original: str | None, current: Mapping[str, t.Any] | None,
) -> list[Problem]:
    """Why metric ``name`` may not be written in place of ``original``, before reading its definition."""
    if (problem := name_problem(name)) is not None:
        return [problem]
    if name == DBT_KEY:
        return [_problem(name, (NAME_KEY,), "'dbt' is reserved for the dbt Semantic Layer connection.")]
    if original is not None and (origin := _readonly_origin(project, original)):
        return [_problem(original, (), f"Metric {original!r} comes from {origin} and is read-only.")]
    if name != original and (origin := _readonly_origin(project, name)):
        return [_problem(name, (NAME_KEY,), f"Metric {name!r} comes from {origin} and is read-only.")]
    if not isinstance(spec, dict):
        return [_problem(name, (), "A metric is a mapping of its settings.")]
    current = raw_section(project) if current is None else current
    if name != original and name in current:
        return [_problem(name, (NAME_KEY,), f"A metric named {name!r} exists already.")]
    return []


def _definition_problems(project: Project, name: str, spec: dict[str, t.Any]) -> list[Problem]:
    """
    Why ``spec`` would not load as metric ``name``: read on its own, as
    the app reads the section, and checked on its source when the
    project's context has the sources. No other metric is read or probed.
    """
    from .nodes import SOURCES_KEY

    section = {name: spec}
    candidate = Project(project.path, {**project.data, SECTION: section}, {}, project.context)
    try:
        metrics = _Reader(Section(SECTION, section, candidate)).read()
    except ProjectError as exc:
        return masked(exc.problems)
    if SOURCES_KEY not in (project.context or {}):
        return []
    return masked(check_metrics(metrics, project.context)[1])


def check_metric(
    project: Project, name: str, spec: t.Any, original: str | None = None,
    current: Mapping[str, t.Any] | None = None,
) -> list[Problem]:
    """
    Why the ``metrics:`` section with ``spec`` written as metric ``name``
    (in place of ``original``) would be refused, by the field each problem
    concerns; none when it would be saved. ``current`` is the section as
    the file has it now, read when not given. Only this metric is probed
    on its source; a check it passed recently is not run again.
    """
    return _name_problems(project, name, spec, original, current) or _definition_problems(project, name, spec)


def literal_blocks(value: t.Any) -> t.Any:
    """``value`` with its strings of several lines written as YAML literal blocks, e.g. a metric's SQL."""
    if isinstance(value, dict):
        return {key: literal_blocks(item) for key, item in value.items()}
    if isinstance(value, list):
        return [literal_blocks(item) for item in value]
    if isinstance(value, str) and "\n" in value.strip():
        return LiteralScalarString(value if value.endswith("\n") else value + "\n")
    return value


# ---------------------------------------------------------------------------
# Writing the section


def _who(app: t.Any) -> str:
    return getattr(getattr(app, "identity", None), "user", None) or "someone"


class _Refused(Exception):
    def __init__(self, problems: list[Problem]):
        self.problems = problems


def _update(
    project: Project, change: t.Callable[[dict[str, t.Any]], dict[str, t.Any] | list[Problem]],
) -> list[Problem]:
    """
    Write the ``metrics:`` section ``change`` makes of the section as the
    file has it now, or return the problems ``change`` refused it with. The
    read, ``change`` and the write hold the project's write lock, which other
    processes serving the same file take too, so no concurrent edit is lost.
    """
    from panel_flowdash.value_text import error_text

    def apply(raw: t.Any) -> dict[str, t.Any]:
        result = change(raw if isinstance(raw, dict) else {})
        if isinstance(result, list):
            raise _Refused(result)
        return result

    try:
        project.update(SECTION, apply)
    except _Refused as exc:
        return exc.problems
    except ProjectError as exc:
        return masked(exc.problems)
    except OSError as exc:
        return [Problem(f"Could not write the project file: {error_text(exc)}")]
    return []


def save_metric(
    project: Project, name: str, spec: dict[str, t.Any], *, app: t.Any, original: str | None = None,
    base: t.Any = UNSET,
) -> list[Problem]:
    """
    Write ``spec`` as metric ``name`` of the project file, in place of
    ``original`` when it renames or edits one, keeping every other metric as
    the file has it now. ``base`` is the definition the editor opened, so
    a metric another admin changed or deleted since is not overwritten.
    Only an admin (``app.still_admin()``) may save. Returns the problems
    that stopped it; none when it was written.
    """
    if not is_admin(app):
        return [Problem(NOT_ADMIN)]
    from .metrics import reusing_failures

    def change(current: dict[str, t.Any]) -> dict[str, t.Any] | list[Problem]:
        if not is_admin(app):
            return [Problem(NOT_ADMIN)]
        if original is not None and base is not UNSET:
            if original not in current:
                return [_problem(name, (), f"Metric {original!r} was deleted since you opened it; "
                                 "save it as a new metric to keep it.")]
            if current[original] != base:
                return [_problem(name, (), f"Metric {original!r} was changed since you opened it. "
                                 "Close the editor and open it again to see the change.")]
        problems = _name_problems(project, name, spec, original, current)
        if problems:
            return problems
        if "access" in spec:
            perm, access_problems = normalize_access(spec.get("access"), section=SECTION, keys=(name, "access"))
            if access_problems:
                return access_problems
            if reason := lockout_reason(perm, session_identity(project.context or {}, app=app)):
                return [_problem(name, ("access",), reason)]
        return replace_metric(current, original, name, spec)

    with reusing_failures():
        # The probes run before the write lock is taken, which every reader and writer of the file waits on.
        try:
            current = raw_section(project)
        except ProjectError as exc:
            return masked(exc.problems)
        if problems := check_metric(project, name, spec, original, current):
            return problems
        # Loading the section again under the lock then finds every metric's outcome kept.
        load_metrics(project, replace_metric(current, original, name, spec))
        problems = _update(project, change)
    if not problems:
        logger.info("Admin: %s saved metric %r.", _who(app), name)
        from .nodes import metrics_changed

        metrics_changed()
    return problems


def delete_metric(project: Project, name: str, *, app: t.Any, base: t.Any = UNSET) -> list[Problem]:
    """Delete metric ``name`` from the project file; only an admin may. Returns the problems that stopped it."""
    def change(current: dict[str, t.Any]) -> dict[str, t.Any] | list[Problem]:
        if not is_admin(app):
            return [Problem(NOT_ADMIN.replace("saved", "deleted"))]
        if name == DBT_KEY:
            return [_problem(name, (), "'dbt' is the dbt Semantic Layer connection, not a metric.")]
        if (origin := _readonly_origin(project, name)):
            return [_problem(name, (), f"Metric {name!r} comes from {origin} and is read-only.")]
        if name not in current:
            return [_problem(name, (), f"Metric {name!r} is not in the project file any more.")]
        if base is not UNSET and current[name] != base:
            return [_problem(name, (), f"Metric {name!r} was changed since you opened it; look again before "
                             "deleting it.")]
        return {key: value for key, value in current.items() if key != name}

    problems = _update(project, change)
    if not problems:
        logger.info("Admin: %s deleted metric %r.", _who(app), name)
        from .nodes import metrics_changed

        metrics_changed()
    return problems


def set_metric_access(
    project: Project,
    name: str,
    access: t.Any,
    *,
    app: t.Any,
    base: t.Any = UNSET,
) -> list[Problem]:
    """
    Set or clear the ``access:`` rule on metric ``name`` in the project file's
    ``metrics:`` section. Re-checks live admin rights and refuses any rule that
    would lock out the saving admin. ``base`` is the metric's ``access:`` value
    when the editor opened, so another admin's concurrent edit is not overwritten.
    """
    def change(current: dict[str, t.Any]) -> dict[str, t.Any] | list[Problem]:
        if not is_admin(app):
            return [Problem(NOT_ADMIN_ACCESS)]
        perm, problems = normalize_access(access, section=SECTION, keys=(name, "access"))
        if problems:
            return problems
        identity = session_identity(project.context or {}, app=app)
        if reason := lockout_reason(perm, identity):
            return [_problem(name, ("access",), reason)]
        if name not in current or not isinstance(current[name], dict):
            return [_problem(name, (), f"Metric {name!r} is not in the project file any more.")]
        if base is not UNSET and current[name].get("access") != base:
            return [_problem(name, ("access",), f"Access rules for metric {name!r} were changed since you opened "
                             "them. Reopen the editor to see the change.")]
        updated = copy.deepcopy(current[name])
        access_dict = access_to_dict(perm)
        if access_dict:
            updated["access"] = access_dict
        else:
            updated.pop("access", None)
        return replace_metric(current, name, name, updated)

    problems = _update(project, change)
    if not problems:
        logger.info("Admin: %s updated access rules for metric %r.", _who(app), name)
        from .nodes import metrics_changed

        metrics_changed()
    return problems


# ---------------------------------------------------------------------------
# The preview


@dataclass
class PreviewResult:
    """One query of a preview: what it asks, its SQL and its rows, or why it failed."""

    label: str
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[t.Any]] = field(default_factory=list)
    error: str | None = None
    seconds: float | None = None
    statement: str = ""
    """The metric's SQL for the query, before the preview's row cap."""
    frame: t.Any = field(default=None, repr=False, compare=False)
    """The rows as the engine returned them, a DataFrame."""


def _safe(exc: BaseException) -> str:
    from panel_flowdash.value_text import error_text

    text = error_text(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _run(
    source: BaseSQLSource, result: PreviewResult, sql: str, limit: int, timeout: float, ref: str | None = None,
) -> None:
    """
    Run ``sql`` read-only on ``source``, the source ``ref``, with ``limit``
    rows at most, keeping the statement run in ``result``.
    """
    from .audit import record_query
    from .checks import check_query
    from .nodes import execute, result_sql

    check_query(sql, source)
    result.statement = sql
    result.sql = result_sql(source, sql, limit)
    frame = result.frame = execute(source, result.sql, timeout).head(limit)
    record_query(source, result.sql, ref=ref)
    result.columns = [str(c) for c in frame.columns]
    result.rows = frame.astype(object).where(frame.notna(), None).values.tolist()


def preview_queries(metric: Metric, dimension: str | None = None) -> list[tuple[str, Query]]:
    """
    What the preview of a structured metric runs: every measure with no
    dimension, and every measure by ``dimension`` (its first one by
    default) at its coarsest grain, largest first.
    """
    measures = list(metric.measures)
    queries = [("All rows", Query(measures))]
    dimension = dimension if dimension in metric.dimensions else next(iter(metric.dimensions), None)
    if dimension is not None:
        spec = metric.dimensions[dimension]
        grain = spec.grains[0] if spec.time and spec.grains else None
        order = [dimension] if spec.time else [f"-{measures[0]}"]
        queries.append((f"By {dimension}", Query(measures, [dimension], grain=grain, order_by=order)))
    return queries


def preview_metric(
    project: Project, name: str, spec: t.Any, dimension: str | None = None, *,
    limit: int = PREVIEW_ROWS, timeout: float = PREVIEW_TIMEOUT, app: t.Any = None, query: Query | None = None,
) -> tuple[list[Problem], list[PreviewResult]]:
    """
    Run metric ``name`` defined as ``spec`` on its source as the app would,
    read-only, with at most ``limit`` rows in ``timeout`` seconds: a
    structured metric's measures alone and by one dimension, or only
    ``query`` when given (without the fields the metric lacks), a SQL
    metric's query with its defaults. Returns the problems with the
    definition, checked as a save checks it but without asking the engine
    to plan it, or the results; an error a query hits is kept in its
    result, with any credentials masked. With ``app``, its session must be
    allowed to read the metric's source and table: an explicit deny holds
    for admins too.
    """
    from .access import can_access_source, can_access_table, sql_access_denied
    from .metrics import check_metric as check_on_source
    from .nodes import lookup_source

    if not isinstance(name, str) or not _NAME.fullmatch(name):
        name = "preview"
    if not isinstance(spec, dict):
        return [_problem(name, (), "A metric is a mapping of its settings.")], []
    candidate = Project(project.path, {SECTION: {name: spec}}, {}, project.context)
    try:
        metric = _Reader(Section(SECTION, {name: spec}, candidate)).read()[name]
    except ProjectError as exc:
        return masked(exc.problems), []
    source = lookup_source(metric.source, project.context)
    if source is None:
        from .nodes import host_sources

        refs = ", ".join(sorted(host_sources(project.context))) or "none"
        return [_problem(name, ("source",), f"The app serves no source {metric.source!r}; its sources are: {refs}.")], []
    if not isinstance(source, BaseSQLSource):
        return [_problem(name, ("source",), f"{type(source).__name__} does not run SQL.")], []
    if app is not None and not can_access_source(source, project.context, app=app):
        return [_problem(name, ("source",), f"You may not read the source {metric.source!r}.")], []
    # Before the check, which reads the table's schema and names its columns in what it reports.
    if (app is not None and metric.form != "sql"
            and not can_access_table(source, metric.table, project.context, app=app)):
        return [_problem(name, ("table",), f"You may not read the table {metric.table!r}.")], []
    try:
        check_on_source(metric, source, probe=False)
    except MetricCheckError as exc:
        return masked([_problem(name, exc.path, str(exc))]), []
    except Exception as exc:
        return [_problem(name, ("source",), f"Could not read the source's tables: {_safe(exc)}")], []
    if metric.form == "sql":
        result = PreviewResult("The query, with its defaults")
        try:
            sql = bind_sql(metric, metric.values({}), source.dialect)
            if app is not None and (denied := sql_access_denied(sql, source, project.context, app=app)):
                return [_problem(name, ("sql",), denied)], []
            _run(source, result, sql, limit, timeout, metric.source)
        except Exception as exc:
            result.error = _safe(exc)
        return [], [result]
    if query is None:
        queries = preview_queries(metric, dimension)
    else:
        measures = [m for m in query.measures if m in metric.measures] or list(metric.measures)
        dimensions = [d for d in query.dimensions if d in metric.dimensions]
        queries = [("Preview", dataclasses.replace(query, measures=measures, dimensions=dimensions))]
    columns = table_columns(source, metric.table)
    return [], [_run_query(metric, source, q, label, limit, timeout, columns) for label, q in queries]


def _run_query(
    metric: Metric, source: BaseSQLSource, query: Query, label: str, limit: int, timeout: float,
    columns: Mapping[str, t.Any] | None = None,
) -> PreviewResult:
    """``query`` of ``metric`` run read-only on ``source``, as a metric node would run it, at most ``limit`` rows."""
    dialect = None if source.dialect == "any" else source.dialect
    result = PreviewResult(label)
    try:
        query, values = prepare(metric, query)
        if metric.form == "sql":
            sql = bind_sql(metric, values, source.dialect)
        else:
            if columns is None:
                columns = table_columns(source, metric.table)
            values = coerce_dimension_values(metric, values, columns)
            transform = aggregate(metric, query, values, source.dialect)
            transform.columns = list(columns)
            sql = transform.apply(table_sql(metric.table, dialect))
        _run(source, result, sql, min(query.limit or limit, limit), timeout, metric.source)
    except Exception as exc:
        result.error = _safe(exc)
    return result


def try_metric(
    metric: Metric, context: Mapping[str, t.Any], query: Query, *, limit: int = PREVIEW_ROWS,
    timeout: float = PREVIEW_TIMEOUT,
) -> PreviewResult:
    """
    Run ``query`` of ``metric``, a metric the app uses, on its source in
    ``context``, read-only, with at most ``limit`` rows in ``timeout``
    seconds, as the metric page's Try it does for anyone who can open the
    app: the values are checked and bound as a metric node binds them.
    The result keeps the statement run, or the error, credentials masked.
    """
    import time

    from .nodes import lookup_source

    source = lookup_source(metric.source, context)
    if not isinstance(source, BaseSQLSource):
        return PreviewResult("Try it", error=f"The app serves no SQL source {metric.source!r}.")
    start = time.monotonic()
    result = _run_query(metric, source, query, "Try it", limit, timeout)
    result.seconds = time.monotonic() - start
    if result.error:
        from panel_flowdash.value_text import redact_secrets

        result.error = redact_secrets(result.error)
    return result
