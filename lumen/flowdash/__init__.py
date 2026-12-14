"""
Lumen components as FlowDash nodes. Experimental: names and node configs may change.

The package is a FlowDash component library: ``FlowDashApp(component_libraries=["lumen.flowdash"])``
or ``flowdash serve --component-library lumen.flowdash`` offers its nodes under
the ids in ``COMPONENTS``. A metric node can only use the metrics the host gives under ``METRICS_KEY``
(``"lumen.metrics"``), read from the project file's ``metrics:`` section, see
``lumen.flowdash.metrics``. A source node can only use the sources the host
gives the editor in its context under ``SOURCES_KEY`` (``"lumen.sources"``),
by ref: ``lumen serve --flowdash`` passes the served data, and a ``flowdash
serve`` project sets ``editor_options = {"context": {"lumen.sources": {...}}}``
in its ``__init__.py``. Without sources, source nodes say how to provide them.
The tables of those sources an admin turned off for the assistant, in the
project file's ``catalog:`` section, are read from ``CATALOG_KEY``
(``"lumen.catalog"``), see ``lumen.flowdash.catalog``. Data files people
upload are read by the handlers of ``lumen.flowdash.uploads``.

Importing ``lumen`` does not import this package or panel-flowdash.
"""
from . import (  # noqa: F401  (registers the decisions: section)
    decisions as _decisions,
)
from .access import (
    attach_access, authorized_analyses, authorized_metrics, authorized_sources,
    authorized_tables, can_access_analysis, can_access_metric,
    can_access_source, can_access_table,
)
from .analysis import (
    ANALYSES_ACCESS_KEY, ANALYSES_KEY, ANALYSIS_ID, AnalysisNode,
    AnalysisResult, bind_analysis, bound_analyses, check_analysis_config,
    host_analyses, missing_analysis, run_analysis, unbind_analysis,
)
from .catalog import (
    CATALOG_KEY, Catalog, ProjectCatalog, assistant_tables, hidden_tables,
)
from .checks import (
    PROBE_TIMEOUT, CheckDiagnostic, check_chart, check_columns,
    check_filter_config, check_query, check_source_config, check_sql_config,
    check_table_config, check_view_config, check_view_spec,
    extract_sql_error_location, forget_probes, pipeline_columns, probe_query,
    selection_warnings,
)
from .metadata import DESCRIPTIONS_KEY, DescriptionStore
from .nodes import (
    COMPONENTS, DATA_ID, FILTER_ID, FILTER_OPTIONS, METRIC_ID, METRICS_KEY,
    NODE_TIMEOUT, PARAMETER_ID, PIPELINE_TYPE, PREVIEW_ROWS, QUERY_TIMEOUT,
    RESULT_LIMIT, SOURCE_ALIASES_KEY, SOURCE_ID, SOURCE_TYPE, SOURCES_KEY,
    SQL_ID, TABLE_ID, DataNode, FilterMismatch, FilterNode, GlobalFilterTarget,
    MetricNode, ParameterNode, SourceNode, SQLNode, TableNode, bind_source,
    bound_sources, column_values, compile_sql, effective_limit, fetch,
    filter_condition, filterable_columns, filtered_pipeline, forget,
    global_condition, global_conditions, globally_filtered, host_metrics,
    host_sources, listed_tables, lookup_source, metric_pipeline,
    missing_source, pipeline_sql, primed_result, python_value, result_sql,
    row_ceiling, selection_conditions, set_row_ceiling, table_pipeline,
    unbind_source,
)
from .save_metric import register_action
from .transforms import (
    AGGREGATE_ID, DERIVE_ID, SELECT_ID, SORT_ID, TRANSFORM_COMPONENTS,
    AggregateNode, DeriveNode, SelectNode, SortNode, transformed_pipeline,
)
from .uploads import (
    ENTRY_POINT_GROUP, UPLOADS_KEY, UploadFormat, Uploads,
    register_upload_handler, upload_formats,
)
from .views import (
    DECKGL_ID, FORMER_VIEW_IDS, GRID_ID, TABLE_VIEW_ID, VIEW_ID, VIEW_KINDS,
    ViewKind, alias_former_views, current_view_id, register_chart_hooks,
    view_kind, views_read_pipelines,
)

COMPONENTS.update(TRANSFORM_COMPONENTS)
COMPONENTS[ANALYSIS_ID] = AnalysisNode

# Dashboards saved with Lumen's former view nodes load with FlowDash's built-in views.
alias_former_views()
register_chart_hooks()

# "Save as metric…" in FlowDash's node menus, for admins.
register_action()

# What the package offers as a FlowDash component library, under stable ids
# that saved dashboards refer to.
__flowdash_components__ = COMPONENTS

__all__ = [
    "AGGREGATE_ID",
    "ANALYSES_ACCESS_KEY",
    "ANALYSES_KEY",
    "ANALYSIS_ID",
    "CATALOG_KEY",
    "COMPONENTS",
    "DATA_ID",
    "DECKGL_ID",
    "DERIVE_ID",
    "DESCRIPTIONS_KEY",
    "ENTRY_POINT_GROUP",
    "FILTER_ID",
    "FILTER_OPTIONS",
    "FORMER_VIEW_IDS",
    "GRID_ID",
    "METRICS_KEY",
    "METRIC_ID",
    "NODE_TIMEOUT",
    "PARAMETER_ID",
    "PIPELINE_TYPE",
    "PREVIEW_ROWS",
    "PROBE_TIMEOUT",
    "QUERY_TIMEOUT",
    "RESULT_LIMIT",
    "SELECT_ID",
    "SORT_ID",
    "SOURCES_KEY",
    "SOURCE_ALIASES_KEY",
    "SOURCE_ID",
    "SOURCE_TYPE",
    "SQL_ID",
    "TABLE_ID",
    "TABLE_VIEW_ID",
    "UPLOADS_KEY",
    "VIEW_ID",
    "VIEW_KINDS",
    "AggregateNode",
    "AnalysisNode",
    "AnalysisResult",
    "Catalog",
    "CheckDiagnostic",
    "DataNode",
    "DeriveNode",
    "DescriptionStore",
    "FilterMismatch",
    "FilterNode",
    "GlobalFilterTarget",
    "MetricNode",
    "ParameterNode",
    "ProjectCatalog",
    "SQLNode",
    "SelectNode",
    "SortNode",
    "SourceNode",
    "TableNode",
    "UploadFormat",
    "Uploads",
    "ViewKind",
    "alias_former_views",
    "assistant_tables",
    "attach_access",
    "authorized_analyses",
    "authorized_metrics",
    "authorized_sources",
    "authorized_tables",
    "bind_analysis",
    "bind_source",
    "bound_analyses",
    "bound_sources",
    "can_access_analysis",
    "can_access_metric",
    "can_access_source",
    "can_access_table",
    "check_analysis_config",
    "check_chart",
    "check_columns",
    "check_filter_config",
    "check_query",
    "check_source_config",
    "check_sql_config",
    "check_table_config",
    "check_view_config",
    "check_view_spec",
    "column_values",
    "compile_sql",
    "current_view_id",
    "effective_limit",
    "extract_sql_error_location",
    "fetch",
    "filter_condition",
    "filterable_columns",
    "filtered_pipeline",
    "forget",
    "forget_probes",
    "global_condition",
    "global_conditions",
    "globally_filtered",
    "hidden_tables",
    "host_analyses",
    "host_metrics",
    "host_sources",
    "listed_tables",
    "lookup_source",
    "metric_pipeline",
    "missing_analysis",
    "missing_source",
    "pipeline_columns",
    "pipeline_sql",
    "primed_result",
    "probe_query",
    "python_value",
    "register_upload_handler",
    "result_sql",
    "row_ceiling",
    "run_analysis",
    "selection_conditions",
    "selection_warnings",
    "set_row_ceiling",
    "table_pipeline",
    "transformed_pipeline",
    "unbind_analysis",
    "unbind_source",
    "upload_formats",
    "view_kind",
    "views_read_pipelines",
]
