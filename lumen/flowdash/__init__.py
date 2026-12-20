"""
Lumen components as FlowDash nodes. Experimental: names and node configs may change.

The package is a FlowDash component library: ``FlowDashApp(component_libraries=["lumen.flowdash"])``
or ``flowdash serve --component-library lumen.flowdash`` offers its nodes under
the ids in ``COMPONENTS``. A metric node can only use the metrics the host gives under ``METRICS_KEY``
(``"lumen.metrics"``), read from the project file's ``metrics:`` section, see
``lumen.flowdash.metrics``. A source node can only use the sources the host
gives the editor in its context under ``SOURCES_KEY`` (``"lumen.sources"``),
by ref: ``lumen serve`` passes the served data, and a ``flowdash
serve`` project sets ``editor_options = {"context": {"lumen.sources": {...}}}``
in its ``__init__.py``. Without sources, source nodes say how to provide them.
The tables of those sources an admin turned off for the assistant, in the
project file's ``catalog:`` section, are read from ``CATALOG_KEY``
(``"lumen.catalog"``), see ``lumen.flowdash.catalog``. Data files people
upload are read by the handlers of ``lumen.flowdash.uploads``.

Importing ``lumen`` does not import this package or panel-flowdash.
"""
from importlib import import_module
from typing import TYPE_CHECKING

# These static exports mirror the lazy ones in _EXPORTS for type checkers.
if TYPE_CHECKING:
    from ._library import COMPONENTS  # noqa: F401
    from .access import (  # noqa: F401
        attach_access, authorized_analyses, authorized_metrics,
        authorized_sources, authorized_tables, can_access_analysis,
        can_access_metric, can_access_source, can_access_table,
    )
    from .analysis import (  # noqa: F401
        ANALYSES_ACCESS_KEY, ANALYSES_KEY, ANALYSIS_ID, AnalysisNode,
        AnalysisResult, bind_analysis, bound_analyses, check_analysis_config,
        host_analyses, missing_analysis, run_analysis, unbind_analysis,
    )
    from .catalog import (  # noqa: F401
        CATALOG_KEY, Catalog, ProjectCatalog, assistant_tables, hidden_tables,
    )
    from .checks import (  # noqa: F401
        PROBE_TIMEOUT, CheckDiagnostic, check_chart, check_columns,
        check_filter_config, check_query, check_source_config,
        check_sql_config, check_table_config, check_view_config,
        check_view_spec, extract_sql_error_location, forget_probes,
        pipeline_columns, probe_query, selection_warnings,
    )
    from .metadata import DESCRIPTIONS_KEY, DescriptionStore  # noqa: F401
    from .nodes import (  # noqa: F401
        DATA_ID, FILTER_ID, FILTER_OPTIONS, METRIC_ID, METRICS_KEY,
        NODE_TIMEOUT, PARAMETER_ID, PIPELINE_TYPE, PREVIEW_ROWS, QUERY_TIMEOUT,
        RESULT_LIMIT, SOURCE_ALIASES_KEY, SOURCE_ID, SOURCE_TYPE, SOURCES_KEY,
        SQL_ID, TABLE_ID, DataNode, FilterMismatch, FilterNode,
        GlobalFilterTarget, MetricNode, ParameterNode, SourceNode, SQLNode,
        TableNode, bind_source, bound_sources, column_values, compile_sql,
        effective_limit, fetch, filter_condition, filterable_columns,
        filtered_pipeline, forget, global_condition, global_conditions,
        globally_filtered, host_metrics, host_sources, listed_tables,
        lookup_source, metric_pipeline, missing_source, pipeline_sql,
        primed_result, python_value, result_sql, row_ceiling,
        selection_conditions, set_row_ceiling, table_pipeline, unbind_source,
    )
    from .save_metric import register_action  # noqa: F401
    from .transforms import (  # noqa: F401
        AGGREGATE_ID, DERIVE_ID, SELECT_ID, SORT_ID, TRANSFORM_COMPONENTS,
        AggregateNode, DeriveNode, SelectNode, SortNode, transformed_pipeline,
    )
    from .uploads import (  # noqa: F401
        ENTRY_POINT_GROUP, UPLOADS_KEY, UploadFormat, Uploads,
        register_upload_handler, upload_formats,
    )
    from .views import (  # noqa: F401
        DECKGL_ID, FORMER_VIEW_IDS, GRID_ID, TABLE_VIEW_ID, VIEW_ID,
        VIEW_KINDS, ViewKind, alias_former_views, current_view_id,
        register_chart_hooks, view_kind,
    )

_EXPORTS = {
    "_library": ("COMPONENTS",),
    "access": (
        "attach_access", "authorized_analyses", "authorized_metrics", "authorized_sources",
        "authorized_tables", "can_access_analysis", "can_access_metric", "can_access_source",
        "can_access_table",
    ),
    "analysis": (
        "ANALYSES_ACCESS_KEY", "ANALYSES_KEY", "ANALYSIS_ID", "AnalysisNode", "AnalysisResult",
        "bind_analysis", "bound_analyses", "check_analysis_config", "host_analyses", "missing_analysis",
        "run_analysis", "unbind_analysis",
    ),
    "catalog": (
        "CATALOG_KEY", "Catalog", "ProjectCatalog", "assistant_tables", "hidden_tables",
    ),
    "checks": (
        "PROBE_TIMEOUT", "CheckDiagnostic", "check_chart", "check_columns", "check_filter_config",
        "check_query", "check_source_config", "check_sql_config", "check_table_config", "check_view_config",
        "check_view_spec", "extract_sql_error_location", "forget_probes", "pipeline_columns", "probe_query",
        "selection_warnings",
    ),
    "metadata": (
        "DESCRIPTIONS_KEY", "DescriptionStore",
    ),
    "nodes": (
        "DATA_ID", "FILTER_ID", "FILTER_OPTIONS", "METRIC_ID", "METRICS_KEY", "NODE_TIMEOUT", "PARAMETER_ID",
        "PIPELINE_TYPE", "PREVIEW_ROWS", "QUERY_TIMEOUT", "RESULT_LIMIT", "SOURCE_ALIASES_KEY", "SOURCE_ID",
        "SOURCE_TYPE", "SOURCES_KEY", "SQL_ID", "TABLE_ID", "DataNode", "FilterMismatch", "FilterNode",
        "GlobalFilterTarget", "MetricNode", "ParameterNode", "SourceNode", "SQLNode", "TableNode",
        "bind_source", "bound_sources", "column_values", "compile_sql", "effective_limit", "fetch",
        "filter_condition", "filterable_columns", "filtered_pipeline", "forget", "global_condition",
        "global_conditions", "globally_filtered", "host_metrics", "host_sources", "listed_tables",
        "lookup_source", "metric_pipeline", "missing_source", "pipeline_sql", "primed_result", "python_value",
        "result_sql", "row_ceiling", "selection_conditions", "set_row_ceiling", "table_pipeline",
        "unbind_source",
    ),
    "transforms": (
        "AGGREGATE_ID", "DERIVE_ID", "SELECT_ID", "SORT_ID", "AggregateNode", "DeriveNode", "SelectNode",
        "SortNode", "transformed_pipeline",
    ),
    "uploads": (
        "ENTRY_POINT_GROUP", "UPLOADS_KEY", "UploadFormat", "Uploads", "register_upload_handler",
        "upload_formats",
    ),
    "views": (
        "DECKGL_ID", "FORMER_VIEW_IDS", "GRID_ID", "TABLE_VIEW_ID", "VIEW_ID", "VIEW_KINDS", "ViewKind",
        "alias_former_views", "current_view_id", "view_kind",
    ),
}
_MODULES = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_MODULES)
_MODULES.update(TRANSFORM_COMPONENTS="transforms", register_action="save_metric", register_chart_hooks="views")


def __getattr__(name: str):
    target = "COMPONENTS" if name == "__flowdash_components__" else name
    if target not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_MODULES[target]}", __name__), target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_MODULES) | {"__flowdash_components__"})
