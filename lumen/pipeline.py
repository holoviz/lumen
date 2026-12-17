from __future__ import annotations

import copy
import datetime as dt
import math
import re
import sys
import weakref

from collections.abc import Mapping, Sequence
from functools import partial
from itertools import product
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import narwhals as nw
import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore
import sqlglot
import tqdm  # type: ignore

from panel.io.document import unlocked
from panel.io.state import state as pn_state
from panel.layout import Column
from panel.viewable import Viewer
from panel.widgets import Widget
from sqlglot import exp

from .base import Component
from .data import predicates as P, queryable as Q
from .filters.base import Filter, ParamFilter, WidgetFilter
from .sources.base import BaseSQLSource, Source
from .state import state
from .transforms.base import Columns, Filter as FilterTransform, Transform
from .transforms.sql import (
    MetricAggregate, SQLColumns, SQLGroupBy, SQLLimit, SQLPreFilter,
    SQLTransform,
)
from .util import (
    DATAFRAME_BACKENDS, VARIABLE_RE, as_narwhals, as_pandas, catch_and_notify,
    collect_lazy, get_dataframe_schema, is_narwhals, is_ref, to_backend,
)
from .validation import ValidationError, match_suggestion_message

if TYPE_CHECKING:
    from panel_flowdash.queryable import ColumnMeta, Predicate, UnappliedFilter

    from .ai.answer import Answer, Answers
    from .ai.llm import Llm
    from .data.predicates import ColumnType, SQLPredicate




class _PipelineSchema(dict):
    """Dict subclass storing the Lumen JSON schema while also implementing
    ``pipeline.schema() -> dict[str, ColumnMeta]`` for FlowDash's ``Queryable``.
    """

    def __init__(self, data: Mapping[str, Any] = (), owner: Pipeline | None = None) -> None:
        super().__init__(data)
        self._owner: weakref.ref[Pipeline] | None = weakref.ref(owner) if owner is not None else None

    def _invalidate(self) -> None:
        owner = self._owner() if self._owner is not None else None
        if owner is not None:
            owner._column_meta_cache = None
            owner._base_column_meta_cache = None

    def __call__(self) -> dict[str, ColumnMeta]:
        owner = self._owner() if self._owner is not None else None
        if owner is None:
            return Q.json_schema_to_column_meta(self, source=None, table=None)
        return owner._queryable_schema()

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self._invalidate()

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self._invalidate()

    def update(self, *args: Any, **kwargs: Any) -> None:
        super().update(*args, **kwargs)
        self._invalidate()

    def pop(self, *args: Any) -> Any:
        result = super().pop(*args)
        self._invalidate()
        return result

    def clear(self) -> None:
        super().clear()
        self._invalidate()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        existed = key in self
        result = super().setdefault(key, default)
        if not existed:
            self._invalidate()
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(dict(self), memo)

    def __reduce__(self) -> tuple[type[dict], tuple[dict[str, Any]]]:
        return (dict, (dict(self),))


class _SchemaParam(param.Dict):
    """``param.Dict`` descriptor wrapping assigned dicts in :class:`_PipelineSchema`."""

    def __set__(self, obj: Any, val: Any) -> None:
        if obj is not None and isinstance(val, dict):
            val = _PipelineSchema(val, owner=obj)
        super().__set__(obj, val)
        if obj is not None:
            obj._column_meta_cache = None
            obj._base_column_meta_cache = None



def auto_filters(schema: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """
    Automatically generates filter specifications from a schema.

    Arguments
    ---------
    schema:
      A schema describing the types of various fields.

    Returns
    -------
    filter_specs: A list of filter specifications.
    """
    filters = {}
    for field, fschema in schema.items():
        if field == '__len__':
            continue
        ftype = fschema['type']
        if ftype in ('number', 'integer'):
            fmin = fschema['inclusiveMinimum']
            fmax = fschema['inclusiveMaximum']
            if (fmin == fmax or not np.isfinite(fmin) or not np.isfinite(fmax)):
                continue
        elif ftype == 'enum' and len(fschema['enum']):
            continue
        filters[field] = {'type': 'widget', 'field': field}
    return filters


class DataFrame(param.DataFrame):
    """
    DataFrame parameter that resolves data on access.

    param.DataFrame is a ClassSelector on pandas.DataFrame, which would reject
    a frame from any other dataframe library before a Source could hand one
    over, so the check is widened to anything narwhals can read.
    """

    def _validate(self, val):
        if val is None or isinstance(val, pd.DataFrame):
            super()._validate(val)
        elif not is_narwhals(as_narwhals(val)):
            raise ValueError(
                f'{self.name!r} expects a pandas DataFrame or a frame from a '
                f'dataframe library narwhals supports, not {type(val).__name__}.'
            )

    def __get__(self, obj, objtype):
        if obj is not None:
            # Param 1.x compat
            if hasattr(self, '_internal_name'):
                internal_is_None = obj.__dict__.get(self._internal_name) is None
            else:
                internal_is_None = obj._param__private.values.get(self.name) is None
            if internal_is_None or not obj._held_is_valid():
                obj._update_data(force=True)
        return super().__get__(obj, objtype)

    def __set__(self, obj, val):
        if obj is not None and getattr(obj, '_initialized', False):
            if val is None:
                obj._data_valid = False
                obj._last_sql = None
            elif not obj._loading:
                obj._mark_data_valid()
        super().__set__(obj, val)


def expand_queries(values, groups=('filters', 'variables')):
    spec_groups = []
    for group in groups:
        if group in values:
            var_names, var_values = zip(*values[group].items(), strict=False)
            variable_space = (dict(zip(var_names, vs, strict=False)) for vs in product(*var_values))
        else:
            variable_space = [{}]
        spec_groups.append(list(variable_space))
    return [dict(zip(groups, group, strict=False)) for group in product(*spec_groups)]


class Pipeline(Viewer, Component):
    """
    `Pipeline` encapsulates filters and transformations applied to a
    :class:`lumen.sources.base.Source` table.

    A `Pipeline` ingests data from a
    :class:`lumen.sources.base.Source` table or another `Pipeline`
    applying the declared :class:`lumen.filters.base.Filter`,
    :class:`lumen.transforms.base.Transform` and
    :class:`lumen.transforms.sql.SQLTransform` definitions. It can be
    used to drive one or more visual outputs or leveraged as a
    standalone component to encapsulate multiple data processing
    steps.
    """

    data = DataFrame(doc="The current data on this source.")

    schema = _SchemaParam(doc="The schema of the input data (dict; also callable for Queryable.schema()).")

    predicates = param.ClassSelector(class_=tuple, default=(), doc="""
        Immutable tuple of typed :data:`lumen.data.predicates.SQLPredicate`
        filters attached to this pipeline via :meth:`apply_filters`. They are
        not part of ``to_spec()``, so a filtered pipeline does not round-trip
        through a spec."""
    )

    dataframe_backend = param.Selector(default=None, objects=[None, *DATAFRAME_BACKENDS], doc="""
        The dataframe library `Pipeline.data` is returned as. Leave unset to
        get whatever the Source produced, which avoids a conversion."""
    )

    auto_update = param.Boolean(default=True, constant=True, doc="""
        Whether changes in filters, transforms and references automatically
        trigger updates in the data or whether an update has to be triggered
        manually using the update event or the update button in the UI."""
    )

    source = param.ClassSelector(class_=Source, doc="""
        The Source this pipeline is fed by."""
    )

    pipeline = param.ClassSelector(class_=None, doc="""
        Optionally a pipeline may be chained to another pipeline."""
    )

    filters = param.List(item_type=Filter, doc="""
        A list of Filters to apply to the source data."""
    )

    sql_transforms = param.List(item_type=SQLTransform, doc="""
        A list of SQLTransforms to apply to the source data."""
    )

    sql_pushdown = param.Boolean(default=True, doc="""
        Whether to narrow the query to the columns the transforms actually
        need when the Source supports SQL, instead of fetching every column
        and projecting in pandas. Only applied where the result is provably
        identical; set to False to always fetch the full table."""
    )

    transforms = param.List(item_type=Transform, doc="""
        A list of Transforms to apply to the source data."""
    )

    table = param.String(doc="""
        The name of the table driving this pipeline."""
    )

    update = param.Event(label='Apply update', doc="""
        Update event trigger (if manual update is set)."""
    )

    _stale = param.Boolean(default=False, precedence=-1, doc="""
        Whether the pipeline is stale."""
    )

    _internal_params: ClassVar[list[str]] = ['data', 'name', 'schema', '_stale', 'predicates']
    _required_fields: ClassVar[list[str | tuple[str, str]]] = [('source', 'pipeline')]
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    def __init__(self, *, source, table, schema=None, filters=None, _lean: bool = False, **params):
        if schema is None:
            schema = source.get_schema(table)
        if filters == 'auto':
            filters = [
                Filter.from_spec(filt, source_schema={table: schema})
                for filt in auto_filters(schema).values()
            ]
        elif filters is None:
            filters = []
        if any(isinstance(t, SQLTransform) for t in params.get('transforms') or []):
            raise TypeError('Pipeline.transforms must be regular Transform components, not SQLTransform.')
        if 'predicates' in params and params['predicates'] is not None:
            params['predicates'] = tuple(params['predicates'])
        self._update_widget_instance = None
        self._loading = False
        self._initialized = False
        self._lean = _lean
        self._data_valid = False
        self._last_sql: tuple[bool, str | None] | None = None
        self._last_error_stage: str | None = None
        self._revision = 0
        self._origin: weakref.ref[Pipeline] | None = None
        self._origin_revision: int | None = None
        self._data_lean_state: tuple[Any, ...] | None = None
        self._error_watchers: list[Any] = []
        self._component_watchers: list[tuple[param.Parameterized, param.parameterized.Watcher]] = []
        self._column_meta_cache: dict[str, ColumnMeta] | None = None
        self._base_column_meta_cache: dict[str, ColumnMeta] | None = None
        super().__init__(source=source, table=table, filters=filters, schema=schema, **params)
        self._initialized = True
        if self._param__private.values.get('data') is not None:
            self._mark_data_valid()
        if not _lean:
            self._init_callbacks()

    @property
    def _update_widget(self):
        if self._update_widget_instance is None:
            from panel.ui import Button

            # Setting the event directly: a Param button triggers it, which
            # reads every parameter and so computes ``data`` before the watchers run.
            button = Button(label=self.param['update'].label, color='warning' if self._stale else 'success')
            button.on_click(self._apply_update)
            self._update_widget_instance = button
        return self._update_widget_instance

    def _apply_update(self, event=None):
        self.update = True

    def _update_stale(self, event):
        if event.new:
            self._stale = event.new

    @param.depends('_stale', watch=True)
    def _handle_stale(self):
        if self._update_widget_instance is not None:
            self._update_widget_instance.color = 'warning' if self._stale else 'success'

    def _init_callbacks(self):
        self.param.watch(self._watch_components, ['filters', 'sql_transforms', 'transforms'])
        self.param.watch(self._update_data, ['filters', 'sql_transforms', 'transforms', 'table', 'update'])
        self.param.watch(self._sync_source, 'source')
        self._source_watcher = self.source.param.watch(self._update_data, self.source._reload_params)
        self._watch_components()
        if self.pipeline is not None:
            self.pipeline.param.watch(self._update_stale, '_stale')
            self.pipeline.param.watch(self._update_data, 'data')

    def _watch_components(self, *events: param.parameterized.Event):
        # Rebound whenever a list is replaced, so edits to the new filters
        # and transforms update the data too.
        for obj, watcher in self._component_watchers:
            obj.param.unwatch(watcher)
        self._component_watchers = []
        for filt in self.filters:
            self._component_watchers.append((filt, filt.param.watch(self._update_data, ['value'])))
        for transform in self.transforms+self.sql_transforms:
            self._component_watchers.append(
                (transform, transform.param.watch(self._update_data, list(transform.param)))
            )
            for fp in transform._field_params:
                if isinstance(transform.param[fp], param.Selector):
                    transform.param[fp].objects = list(self.schema)

    def _sync_source(self, event):
        self._column_meta_cache = None
        self._base_column_meta_cache = None
        event.old.param.unwatch(self._source_watcher)
        self._source_watcher = self.source.param.watch(self._update_data, self.source._reload_params)
        self._update_data()

    def _update_refs(self, *events: param.parameterized.Event):
        self._update_data()

    def ask(
        self, question: str, *, llm: Llm | None = None, agents: list | None = None, confirm: bool = False,
        returns: Any = None,
    ) -> Answer:
        """
        Ask this pipeline's table a question with Lumen AI and return the Answer.

        ``llm`` defaults to the first provider with an API key set, and
        ``agents`` to the ones :func:`lumen.ai.answer.ask` picks for the data.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import ask
        return ask(self, question, llm=llm, agents=agents, confirm=confirm, returns=returns)

    async def aask(
        self, question: str, *, llm: Llm | None = None, agents: list | None = None, confirm: bool = False,
        returns: Any = None,
    ) -> Answer:
        """
        Ask this pipeline's table a question with Lumen AI and await the Answer.

        ``llm`` defaults to the first provider with an API key set, and
        ``agents`` to the ones :func:`lumen.ai.answer.aask` picks for the data.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import aask
        return await aask(self, question, llm=llm, agents=agents, confirm=confirm, returns=returns)

    def ask_many(
        self, questions: list[str], *, llm: Llm | None = None, agents: list | None = None,
        returns: Any = None, concurrency: int = 4,
    ) -> Answers:
        """
        Ask this pipeline's table several independent questions at once and return their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import ask_many
        return ask_many(self, questions, llm=llm, agents=agents, returns=returns, concurrency=concurrency)

    async def aask_many(
        self, questions: list[str], *, llm: Llm | None = None, agents: list | None = None,
        returns: Any = None, concurrency: int = 4,
    ) -> Answers:
        """
        Ask this pipeline's table several independent questions at once and await their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import aask_many
        return await aask_many(self, questions, llm=llm, agents=agents, returns=returns, concurrency=concurrency)

    def __panel__(self) -> Viewer:
        """
        The pipeline's inspector (provenance, schema, SQL, predicates, size
        and a preview), beside the widgets of any filters and transforms
        with controls.
        """
        from .pipeline_viewer import PipelineViewer

        return PipelineViewer(pipeline=self, controls=True)

    def _lean_state(self) -> tuple[Any, ...]:
        return (
            self.table,
            id(self.source),
            getattr(self.source, '_cache_generation', 0),
            tuple(id(f) for f in self.filters),
            tuple(id(t) for t in self.transforms),
            tuple(id(t) for t in self.sql_transforms),
            self.predicates,
            self.dataframe_backend,
            self.sql_pushdown,
        )

    def _held_is_valid(self) -> bool:
        if self._param__private.values.get('data') is None:
            return False
        if self._lean:
            if not self._data_valid:
                return False
            origin = self._origin() if self._origin is not None else None
            origin_changed = origin is not None and origin._revision != self._origin_revision
            state_changed = self._lean_state() != self._data_lean_state
            if (origin_changed or state_changed) and self.auto_update:
                return False
        elif self._stale and self.auto_update:
            return False
        return True

    def _mark_data_valid(self) -> None:
        self._data_valid = True
        if self._lean:
            origin = self._origin() if self._origin is not None else None
            self._origin_revision = origin._revision if origin is not None else None
            self._data_lean_state = self._lean_state()

    def _held_sql(self) -> tuple[bool, str | None] | None:
        if not self._held_is_valid():
            return None
        return self._last_sql

    def _held_data(self):
        """The data this pipeline holds, or None, without computing it as reading ``data`` does."""
        if not self._held_is_valid():
            return None
        return self._param__private.values.get('data')

    def _materialize(self):
        """
        The data this pipeline holds, else its result computed with those of
        the pipelines it is chained on. Unlike reading ``data`` it raises a
        failure instead of notifying it, and stores and publishes nothing.
        """
        held = self._held_data()
        return self._compute_data(quiet=True) if held is None else held

    def _repr_mimebundle_(self, include=None, exclude=None):
        from .pipeline_viewer import mimebundle

        return mimebundle(self, include, exclude)

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Exports the full specification to reconstruct this component.

        Parameters
        ----------
        context: Dict[str, Any]
            Context contains the specification of all previously
            serialized components, e.g. to allow resolving of
            references.

        Returns
        -------
        Declarative specification of this component.
        """
        spec = super().to_spec(context=context)
        if 'pipeline' in spec and 'source' in spec:
            del spec['source']
        if context is None:
            return spec
        if 'pipelines' not in context:
            context['pipelines'] = {}
        for type_name in ('pipeline', 'source'):
            if type_name not in spec:
                continue
            obj = spec.pop(type_name)
            plural = f'{type_name}s'
            obj_name = getattr(self, type_name).name
            if plural not in context:
                context[plural] = {}
            context[plural][obj_name] = obj
            spec[type_name] = obj_name
            break
        context['pipelines'][self.name] = spec
        return spec

    @property
    def refs(self) -> list[str]:
        refs = self.source.refs.copy()
        for filt in self.filters:
            for ref in filt.refs:
                if ref not in refs:
                    refs.append(ref)
        for transform in self.sql_transforms+self.transforms:
            for ref in transform.refs:
                if ref not in refs:
                    refs.append(ref)
        return refs

    def _filter_query(self) -> dict:
        """Build the query dict of active filter conditions for this table."""
        query = {}
        for filt in self.filters:
            filt_query = filt.query
            if (filt_query is not None and not getattr(filt, 'disabled', None) and
                (filt.table is None or filt.table == self.table)):
                query[filt.field] = filt_query
        return query

    def _truncated_temporal_columns(self) -> set[str]:
        """Output names produced by a ``MetricAggregate`` temporal expression (e.g. ``DATE_TRUNC``)."""
        names: set[str] = set()
        for transform in self.sql_transforms:
            if isinstance(transform, MetricAggregate):
                temporal_set = set(transform.temporal)
                for name, expr_text in transform.dimensions:
                    if name in temporal_set and expr_text.strip().strip('"') != name:
                        names.add(name)
        return names

    def _queryable_schema(self) -> dict[str, ColumnMeta]:
        if self._column_meta_cache is None:
            raw = dict(self.schema or {})
            if not raw and self.source is not None and self.table and not self.sql_transforms:
                try:
                    raw = self.source.get_schema(self.table) or {}
                except Exception:
                    raw = {}
            raw = self._narrow_schema_for_sql_transforms(raw)
            self._column_meta_cache = Q.json_schema_to_column_meta(
                raw,
                source=self.source,
                table=self.table,
                skip_sql_types=self._truncated_temporal_columns(),
            )
        return dict(self._column_meta_cache)

    def _narrow_schema_for_sql_transforms(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Align *raw* schema with column-shaping SQL transforms when ``self.schema`` was left at the base table."""
        if not self.sql_transforms:
            return raw
        current = dict(raw)
        for transform in self.sql_transforms:
            if isinstance(transform, SQLGroupBy) and transform.by:
                agg_cols: list[str] = []
                for cols in transform.aggregates.values():
                    if isinstance(cols, str):
                        agg_cols.append(cols)
                    else:
                        agg_cols.extend(cols)
                out_cols = list(dict.fromkeys([*transform.by, *agg_cols]))
                current = {
                    c: current.get(c, {"type": "number" if c in agg_cols else "string"})
                    for c in out_cols
                }
            elif isinstance(transform, MetricAggregate):
                narrowed: dict[str, Any] = {}
                temporal_set = set(transform.temporal)
                for name, expr_text in transform.dimensions:
                    if name in current:
                        narrowed[name] = current[name]
                    elif name in temporal_set:
                        narrowed[name] = {"type": "string", "format": "datetime"}
                    elif expr_text in current:
                        narrowed[name] = current[expr_text]
                    else:
                        narrowed[name] = {"type": "string"}
                for name, _ in transform.measures:
                    narrowed[name] = current.get(name, {"type": "number"})
                current = narrowed
            elif isinstance(transform, SQLColumns) and transform.columns:
                if all(c in current for c in transform.columns):
                    current = {c: current[c] for c in transform.columns}
        return current

    def _is_lean_sql(self) -> bool:
        """Whether the whole pipeline compiles to one SQL statement on its source."""
        return (
            self.pipeline is None
            and not self.transforms
            and isinstance(self.source, BaseSQLSource)
            and type(self.source).execute is not BaseSQLSource.execute
            and self.table not in getattr(self.source, "table_params", {})
            and not any(isinstance(f, ParamFilter) for f in self.filters)
            # A source with filter_in_sql off filters in pandas after the query.
            and (getattr(self.source, "filter_in_sql", True) or not self._filter_query())
        )

    def _source_base_schema(self) -> dict[str, Any]:
        if self.source is None or not self.table:
            return {}
        try:
            return dict(self.source.get_schema(self.table) or {})
        except Exception:
            return {}

    def _base_column_meta(self) -> dict[str, ColumnMeta]:
        if self._base_column_meta_cache is None:
            output_names = set(self._queryable_schema())
            base_raw = self._source_base_schema()
            missing = {
                k: v for k, v in base_raw.items()
                if k != "__len__" and str(k) not in output_names
            }
            self._base_column_meta_cache = (
                Q.json_schema_to_column_meta(missing, source=self.source, table=self.table)
                if missing
                else {}
            )
        return self._base_column_meta_cache

    def _column_types(self, dialect: str | None) -> dict[str, ColumnType]:
        """Column types of the pipeline's output, then of the base table's other columns."""
        col_types: dict[str, ColumnType] = {}
        for col, spec in self._queryable_schema().items():
            if (ctype := P.normalize_column_type(spec, dialect=dialect)) is not None:
                col_types[str(col)] = ctype
        for col, spec in self._base_column_meta().items():
            if str(col) not in col_types and (ctype := P.normalize_column_type(spec, dialect=dialect)) is not None:
                col_types[str(col)] = ctype
        return col_types

    def _base_sql(
        self,
        dialect: str | None,
        col_types: Mapping[str, ColumnType] | None = None,
    ) -> str | None:
        """The table's SQL with the pipeline's own filters compiled as typed predicates.

        Returns ``None`` when any filter condition cannot be converted to a
        typed predicate, so callers fall back to ``Pipeline.data``.
        """
        sql = self.source.get_sql_expr(self.table)
        conditions = list(self._filter_query().items())
        if not conditions:
            return sql
        if col_types is None:
            col_types = self._column_types(dialect)
        preds: list[SQLPredicate] = []
        for col, val in conditions:
            col_type = col_types.get(col)
            try:
                pred = P.from_lumen_condition(col, val, column_type=col_type)
                if pred is not None:
                    pred = P.coerce_predicate(pred, col_type)
            except P.PredicateError:
                return None
            if pred is not None:
                preds.append(pred)
        if not preds:
            return sql
        try:
            where_expr = P.compile_predicates(preds, dialect=dialect, column_types=col_types)
        except P.PredicateError:
            return None
        if where_expr is None:
            return sql
        ast = sqlglot.parse_one(sql, read=dialect)
        subquery, with_clause = P.wrap_query_as_subquery(ast, "_lumen_filter")
        outer = exp.select("*").from_(subquery).where(where_expr)
        if with_clause is not None:
            outer.set(P.WITH_KEY, with_clause)
        return outer.sql(dialect=dialect)

    def _base_pushable_columns(
        self,
        output_names: set[str],
        dialect: str | None,
    ) -> tuple[dict[str, ColumnType | None], set[str]]:
        """Return ``(pushable_col_types, blocked_cols)`` for columns absent from output."""
        pushable: dict[str, ColumnType | None] = {}
        blocked: set[str] = set()
        if not self._is_lean_sql() or self._base_sql(dialect) is None:
            return pushable, blocked

        base_meta = self._base_column_meta()
        for transform in self.sql_transforms:
            if isinstance(transform, MetricAggregate):
                for col in transform.columns:
                    if col not in output_names:
                        pushable[col] = P.normalize_column_type(base_meta.get(col), dialect=dialect)
                return pushable, blocked
            if isinstance(transform, SQLGroupBy):
                for col, spec in base_meta.items():
                    pushable[col] = P.normalize_column_type(spec, dialect=dialect)
                return pushable, blocked
            if isinstance(transform, SQLPreFilter) and transform.prefilter_tables:
                for cols in transform.prefilter_tables.values():
                    for col in cols:
                        if col not in output_names:
                            pushable[col] = None
                return pushable, blocked

        # A table defined by a query (e.g. a GROUP BY) hides the columns of the tables it reads.
        try:
            raw_sql = self.source.get_sql_expr(self.table)
            ast = sqlglot.parse_one(raw_sql, read=dialect)
            can_push, has_agg, has_star, _plain, _trunc, sql_outputs = P.analyze_select_pushdown(ast)
        except Exception:
            return pushable, blocked

        if (has_agg or not can_push) and sql_outputs and not has_star:
            # Tell "exists on a base table but blocked by the aggregation" from "no such column".
            for tbl in ast.find_all(exp.Table):
                tname = tbl.name
                if not tname or tname == self.table:
                    continue
                if tname in self.source.get_tables():
                    try:
                        tschema = self.source.get_schema(tname) or {}
                    except Exception:
                        continue
                    for col in tschema:
                        if col != "__len__" and col not in output_names:
                            blocked.add(str(col))
        return pushable, blocked

    def _compile_sql(
        self, *, limit: int | None = None, include_limit: bool = True, until: int | None = None,
    ) -> tuple[str | None, list[tuple[SQLPredicate, str]]]:
        """
        Compile the pipeline to SQL, returning it with the predicates it could not apply.

        With ``until``, stop at ``sql_transforms[until]``: the SQL is that of the
        rows the step reads, with the predicates that filter them before it.
        """
        if not self._is_lean_sql():
            return None, []

        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        output_names = set(self._queryable_schema())
        col_types = self._column_types(dialect)
        sql = self._base_sql(dialect, col_types)
        if sql is None:
            return None, []
        pending: list[SQLPredicate] = list(self.predicates)
        unapplied: list[tuple[SQLPredicate, str]] = []

        # Only a trailing limit is a preview limit that predicates filter
        # before; a limit earlier in the chain changes what later steps see.
        n_trailing = 0
        for transform in reversed(self.sql_transforms):
            if not isinstance(transform, SQLLimit):
                break
            n_trailing += 1
        chain = self.sql_transforms[:len(self.sql_transforms) - n_trailing]
        trailing = self.sql_transforms[len(chain):]

        for index, transform in enumerate(chain):
            if isinstance(transform, MetricAggregate) and pending:
                groups, pending = Q.split_metric_predicates(transform, pending, dialect)
                for before, col_map in groups:
                    push_types = {
                        **col_types,
                        **{
                            k: col_types[v.name]
                            for k, v in col_map.items()
                            if isinstance(v, exp.Column) and v.name in col_types
                        },
                    }
                    sql, dropped = P.push_predicates_into_sql(
                        sql, before, dialect=dialect, column_types=push_types,
                        pre_aggregation_columns=col_map or None,
                    )
                    unapplied += dropped
            elif isinstance(transform, SQLGroupBy) and pending:
                before, pending = Q.split_groupby_predicates(transform, pending)
                if before:
                    sql, dropped = P.push_predicates_into_sql(
                        sql, before, dialect=dialect, column_types=col_types,
                    )
                    unapplied += dropped
            if index == until:
                return sql, unapplied
            sql = transform.apply(sql)
            if isinstance(transform, SQLPreFilter) and transform.prefilter_tables and pending:
                sql, pending, dropped = Q.apply_prefilter_predicates(
                    sql, transform.prefilter_tables, pending, dialect, col_types, output_names
                )
                unapplied += dropped
        if until is not None:
            return None, unapplied

        if pending:
            sql, dropped = P.push_predicates_into_sql(
                sql, pending, dialect=dialect, column_types=col_types,
            )
            unapplied += dropped

        if include_limit:
            for transform in trailing:
                sql = transform.apply(sql)
            if limit is not None:
                sql = SQLLimit(limit=limit, read=dialect, write=dialect).apply(sql)
        return sql, unapplied

    def compiled_sql(self, *, limit: int | None = None, include_limit: bool = True) -> str | None:
        """
        Return the SQL statement this pipeline runs, or None when it cannot
        run as one statement on its source (non-SQL source, chained pipeline,
        Python transforms).

        ``include_limit=False`` leaves out trailing ``SQLLimit`` transforms,
        which ``distinct_values`` and ``column_span`` use to see every row.
        """
        return self._compile_sql(limit=limit, include_limit=include_limit)[0]

    def compiled_input_sql(self, index: int) -> str | None:
        """
        Return the SQL of the rows ``sql_transforms[index]`` reads, with the
        predicates that filter them before that step, e.g. the rows a metric
        aggregates; None when the pipeline does not compile to SQL or
        ``index`` is a trailing limit.
        """
        return self._compile_sql(until=index)[0]

    def _with_predicates(self, predicates: tuple[SQLPredicate, ...]) -> Pipeline:
        """
        Return a copy of this pipeline with *predicates* and no watchers. Its
        ``data`` is computed on first access and it does not update when the
        filters or transforms it shares with this pipeline change.
        """
        child = type(self)(
            source=self.source,
            table=self.table,
            schema=dict(self.schema or {}),
            filters=list(self.filters),
            transforms=list(self.transforms),
            sql_transforms=list(self.sql_transforms),
            pipeline=self.pipeline,
            dataframe_backend=self.dataframe_backend,
            auto_update=self.auto_update,
            sql_pushdown=self.sql_pushdown,
            predicates=predicates,
            _lean=True,
        )
        if self._column_meta_cache is not None:
            child._column_meta_cache = dict(self._column_meta_cache)
        if self._base_column_meta_cache is not None:
            child._base_column_meta_cache = dict(self._base_column_meta_cache)
        child._origin = self._origin if self._lean else weakref.ref(self)
        return child

    def _coerce_compound(
        self, pred: SQLPredicate, col_types: Mapping[str, ColumnType | None],
    ) -> SQLPredicate:
        """Coerce each leaf of an And/Or/Not against its own column's type."""
        if isinstance(pred, (P.And, P.Or)):
            return type(pred)(tuple(self._coerce_compound(p, col_types) for p in pred.predicates))
        if isinstance(pred, P.Not):
            return P.Not(self._coerce_compound(pred.predicate, col_types))
        return P.coerce_predicate(pred, col_types.get(pred.column))

    def apply_filters(
        self,
        predicates: Sequence[Predicate | SQLPredicate],
    ) -> tuple[Pipeline, list[UnappliedFilter]]:
        """Return ``(filtered_pipeline, unapplied)`` without mutating ``self``.

        Accepts FlowDash :class:`~panel_flowdash.queryable.Predicate` objects or
        Lumen :data:`~lumen.data.predicates.SQLPredicate` instances. Predicates
        that cannot be applied (missing column, type mismatch, unsupported
        ``nearest``, or blocked by an aggregation/query boundary) are returned
        in ``unapplied`` with an explanatory reason.
        """
        from panel_flowdash.queryable import UnappliedFilter

        if not predicates:
            return self, []

        sql_pred_types = (P.Eq, P.In, P.Between, P.Compare, P.IsNull, P.Contains, P.And, P.Or, P.Not)
        meta_map = self._queryable_schema()
        output_names = set(meta_map)
        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        ds = getattr(self.source, "dataset", None) if hasattr(self.source, "to_dataset") else None
        pushable_base, blocked_base = self._base_pushable_columns(output_names, dialect)

        def col_type(col: str) -> ColumnType | None:
            if col in meta_map:
                return P.normalize_column_type(meta_map[col], dialect=dialect)
            return pushable_base.get(col)

        def missing_reason(col: str) -> str:
            if col in blocked_base:
                return f"cannot push filter on {col!r} past aggregation"
            return f"no column {col!r}"

        applied: list[SQLPredicate] = []
        unapplied: list[UnappliedFilter] = []

        for raw_pred in predicates:
            is_sql_pred = isinstance(raw_pred, sql_pred_types)
            if isinstance(raw_pred, (P.And, P.Or, P.Not)):
                missing = [
                    c for c in sorted(raw_pred.columns)
                    if c not in output_names and c not in pushable_base
                ]
                if missing:
                    unapplied.append(UnappliedFilter(missing[0], missing_reason(missing[0])))
                    continue
                try:
                    applied.append(self._coerce_compound(raw_pred, {c: col_type(c) for c in raw_pred.columns}))
                except P.PredicateError as exc:
                    unapplied.append(UnappliedFilter(sorted(raw_pred.columns)[0], str(exc)))
                continue

            col = raw_pred.column if is_sql_pred else raw_pred.field
            nearest = bool(getattr(raw_pred, "nearest", False))

            is_gridded_coord = (
                ds is not None
                and col in getattr(ds, "coords", ())
                and getattr(ds.coords[col], "ndim", 0) == 1
            )
            if nearest and not is_gridded_coord:
                unapplied.append(
                    UnappliedFilter(col, "nearest matching is only supported on gridded coordinates")
                )
                continue

            if col not in meta_map and col not in pushable_base:
                unapplied.append(UnappliedFilter(col, missing_reason(col)))
                continue
            ctype = col_type(col)
            if is_sql_pred and ctype == "string" and getattr(raw_pred, "column_type", None) == "text_date":
                ctype = "text_date"

            try:
                converted = P.from_flowdash_predicate(raw_pred, column_type=ctype, allow_nearest=is_gridded_coord)
            except P.PredicateError as exc:
                unapplied.append(UnappliedFilter(col, str(exc)))
                continue

            if nearest and is_gridded_coord:
                try:
                    if isinstance(converted, P.Eq):
                        snapped = Q.snap_nearest_coord(ds, col, (converted.value,))
                        if not snapped:
                            unapplied.append(UnappliedFilter(col, f"no coordinate value near {converted.value!r}"))
                            continue
                        converted = P.Eq(col, snapped[0], column_type=ctype, nearest=False)
                    elif isinstance(converted, P.In):
                        snapped = Q.snap_nearest_coord(ds, col, converted.values)
                        converted = P.In(col, snapped, negated=converted.negated, column_type=ctype, nearest=False)
                except (TypeError, ValueError):
                    unapplied.append(
                        UnappliedFilter(col, "holds values the filter's cannot be compared with")
                    )
                    continue

            applied.append(converted)

        if not applied:
            return self, unapplied

        filtered = self._with_predicates((*self.predicates, *applied))
        _, dropped = filtered._compile_sql()
        if dropped:
            dropped_ids = {id(pred) for pred, _ in dropped}
            for pred, reason in dropped:
                unapplied.append(UnappliedFilter(sorted(pred.columns)[0], reason))
            applied = [p for p in applied if id(p) not in dropped_ids]
            if not applied:
                return self, unapplied
            filtered = self._with_predicates((*self.predicates, *applied))
        return filtered, unapplied

    def _cached_query(self, kind: str, sql: str, run: Any) -> Any:
        """Run ``run()`` once per source, query kind and SQL until the source's cache is cleared."""
        if not getattr(self.source, "cache_data", True):
            return run()
        cache = Q.source_query_cache(self.source)
        generation = getattr(self.source, "_cache_generation", 0)
        key = (kind, Q.sql_digest(sql))
        hit, value = cache.get(key, generation)
        if hit:
            return value
        value = run()
        cache.set(key, value, generation)
        return value

    def _wrap_select(self, sql: str, alias: str, *columns: exp.Expression) -> exp.Select:
        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        sub, with_clause = P.wrap_query_as_subquery(sqlglot.parse_one(sql, read=dialect), alias)
        select = exp.select(*columns).from_(sub)
        if with_clause is not None:
            select.set(P.WITH_KEY, with_clause)
        return select

    def _parse_temporal(self, col: str, values: list[Any]) -> list[Any]:
        """Parse SQLite TEXT dates into the ``date``/``datetime`` the column's kind promises."""
        meta = self._queryable_schema().get(col)
        if meta is None or meta.kind not in ("date", "datetime"):
            return values
        parsed = []
        for value in values:
            if isinstance(value, str):
                try:
                    value = (
                        dt.date.fromisoformat(value[:10]) if meta.kind == "date"
                        else dt.datetime.fromisoformat(value)
                    )
                except ValueError:
                    pass
            elif meta.kind == "date" and isinstance(value, dt.datetime):
                value = value.date()
            parsed.append(value)
        return parsed

    def distinct_values(self, col: str, limit: int = 200) -> list[Any]:
        """Return up to *limit* sorted distinct non-null values of *col*."""
        if col not in self._queryable_schema():
            raise KeyError(f"Unknown column {col!r}.")
        if limit <= 0:
            return []

        sql = self.compiled_sql(include_limit=False)
        if sql is None:
            from panel_flowdash.queryable import NarwhalsQueryable
            vals = NarwhalsQueryable(self.to_frame()).distinct_values(col, limit=limit)
            return self._parse_temporal(col, vals)

        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        col_expr = exp.Column(this=exp.Identifier(this=col, quoted=True))
        query = (
            self._wrap_select(sql, "_lumen_distinct", col_expr)
            .distinct()
            .where(col_expr.is_(exp.Null()).not_())
            .order_by(col_expr)
            .limit(limit)
            .sql(dialect=dialect)
        )

        def run() -> tuple[Any, ...]:
            df = self.source.execute(query)
            values = []
            for raw in (df.iloc[:, 0].tolist() if len(df.columns) else []):
                val = P.unwrap_scalar(raw)
                if val is None or (isinstance(val, float) and math.isnan(val)) or val in values:
                    continue
                values.append(val)
            values = self._parse_temporal(col, values[:limit])
            try:
                return tuple(sorted(values))
            except TypeError:
                return tuple(sorted(values, key=str))

        return list(self._cached_query("distinct", query, run))

    def row_count(self, *, _sql: str | None = None) -> int:
        """
        Return the number of rows the pipeline yields with its predicates and
        limits applied, counted in SQL when the pipeline runs as one statement.
        """
        sql = self.compiled_sql() if _sql is None else _sql
        if sql is None:
            return len(self.to_frame())
        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        query = self._wrap_select(sql, "_lumen_count", exp.Count(this=exp.Star())).sql(dialect=dialect)

        def run() -> int:
            df = self.source.execute(query)
            return int(P.unwrap_scalar(df.iloc[0, 0])) if len(df) else 0

        return self._cached_query("count", query, run)

    def _metric_span_sql(
        self, col: str, dialect: str | None, metric_sql: str,
    ) -> tuple[str, str, exp.Expression | None] | None:
        """Return ``(input_rows_sql, raw_col, where_expr)`` when *col* is a
        grain-truncated column time dimension of a trailing ``MetricAggregate``.

        When post-aggregation predicates are present, *where_expr* restricts
        the input rows to buckets that survive the aggregated query so
        ``column_span`` stays in raw-column units and matches range predicates.
        """
        n_trailing = 0
        for transform in reversed(self.sql_transforms):
            if not isinstance(transform, SQLLimit):
                break
            n_trailing += 1
        chain = self.sql_transforms[:len(self.sql_transforms) - n_trailing]
        if not chain or not isinstance(chain[-1], MetricAggregate):
            return None
        metric_agg = chain[-1]
        truncated = Q.truncated_metric_column(metric_agg, col, dialect)
        if truncated is None:
            return None
        raw_col, trunc_expr = truncated

        col_types = self._column_types(dialect)
        sql = self._base_sql(dialect, col_types)
        if sql is None:
            return None
        pending: list[SQLPredicate] = list(self.predicates)
        output_names = set(self._queryable_schema())
        for transform in chain[:-1]:
            if isinstance(transform, SQLGroupBy) and pending:
                before, pending = Q.split_groupby_predicates(transform, pending)
                if before:
                    sql, _ = P.push_predicates_into_sql(
                        sql, before, dialect=dialect, column_types=col_types,
                    )
            sql = transform.apply(sql)
            if isinstance(transform, SQLPreFilter) and transform.prefilter_tables and pending:
                sql, pending, _ = Q.apply_prefilter_predicates(
                    sql, transform.prefilter_tables, pending, dialect, col_types, output_names
                )
        remaining: list[SQLPredicate] = []
        if pending:
            groups, remaining = Q.split_metric_predicates(metric_agg, pending, dialect)
            for before, col_map in groups:
                push_types = {
                    **col_types,
                    **{
                        k: col_types[v.name]
                        for k, v in col_map.items()
                        if isinstance(v, exp.Column) and v.name in col_types
                    },
                }
                sql, _ = P.push_predicates_into_sql(
                    sql, before, dialect=dialect, column_types=push_types,
                    pre_aggregation_columns=col_map or None,
                )
        rows_sql = metric_agg.input_rows(raw_col, sql)
        if rows_sql is None:
            return None
        where_expr: exp.Expression | None = None
        if remaining:
            bucket_col = exp.Column(this=exp.Identifier(this=col, quoted=True))
            buckets = self._wrap_select(metric_sql, "_lumen_buckets", bucket_col)
            where_expr = trunc_expr.copy().isin(query=buckets)
        return rows_sql, raw_col, where_expr

    def column_span(self, col: str) -> tuple[Any, Any] | None:
        """Return ``(min, max)`` for a numeric or temporal column, or ``None``."""
        meta = self._queryable_schema().get(col)
        if meta is None or meta.kind not in ("integer", "number", "datetime", "date"):
            return None

        sql = self.compiled_sql(include_limit=False)
        if sql is None:
            from panel_flowdash.queryable import NarwhalsQueryable
            frame = self.to_frame()
            span = NarwhalsQueryable(frame).column_span(col)
            if span is not None:
                lo, hi = self._parse_temporal(col, [span[0], span[1]])
                return lo, hi
            if meta.kind in ("date", "datetime") and col in frame.columns:
                raw_vals = [
                    P.unwrap_scalar(v) for v in frame[col].drop_nulls().to_list()
                ]
                parsed = [v for v in self._parse_temporal(col, raw_vals) if v is not None]
                if parsed:
                    try:
                        return min(parsed), max(parsed)
                    except TypeError:
                        return None
            return None

        dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
        where_expr: exp.Expression | None = None
        if (metric_span := self._metric_span_sql(col, dialect, sql)) is not None:
            span_sql, span_col, where_expr = metric_span
        else:
            span_sql, span_col = sql, col
        col_expr = exp.Column(this=exp.Identifier(this=span_col, quoted=True))
        select = self._wrap_select(
            span_sql, "_lumen_span",
            exp.Min(this=col_expr.copy()).as_(exp.Identifier(this="__lo", quoted=True)),
            exp.Max(this=col_expr.copy()).as_(exp.Identifier(this="__hi", quoted=True)),
        )
        if where_expr is not None:
            select = select.where(where_expr)
        query = select.sql(dialect=dialect)

        def run() -> tuple[Any, Any] | None:
            df = self.source.execute(query)
            if len(df) == 0:
                return None
            row = {str(c).lower(): df[c].iloc[0] for c in df.columns}
            lo, hi = (P.unwrap_scalar(row.get(k)) for k in ("__lo", "__hi"))
            if lo is None or hi is None:
                return None
            lo, hi = self._parse_temporal(col, [lo, hi])
            return lo, hi

        return self._cached_query("span", query, run)

    def _fetch_frame(self, sql: str) -> nw.DataFrame[Any]:
        def run() -> nw.DataFrame[Any]:
            raw = Q.parse_temporal_frame(self.sql_transforms, self.source.fetch(sql))
            frame = nw.from_native(raw)
            return frame.collect() if isinstance(frame, nw.LazyFrame) else frame

        return self._cached_query("frame", sql, run)

    def to_frame(self, *, limit: int | None = None, _sql: str | None = None) -> nw.DataFrame[Any]:
        """Materialize rows as an eager Narwhals :class:`~narwhals.DataFrame`.

        SQL runs once per source and compiled statement, so views sharing an
        upstream pipeline and the same filters share one query. Each call
        returns its own copy of the cached frame.
        """
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit!r}.")

        unbounded = self.compiled_sql() if _sql is None else _sql
        if unbounded is None:
            frame = nw.from_native(self._compute_data(include_predicates=False))
            frame = Q.filter_frame(frame, self.predicates)
            if limit is not None:
                frame = frame.head(limit)
            return frame.collect() if isinstance(frame, nw.LazyFrame) else frame

        if limit is not None:
            if getattr(self.source, "cache_data", True):
                hit, full = Q.source_query_cache(self.source).get(
                    ("frame", Q.sql_digest(unbounded)), getattr(self.source, "_cache_generation", 0)
                )
                if hit:
                    return full.head(limit)
            dialect = P.normalize_dialect(getattr(self.source, "dialect", None))
            sql = SQLLimit(limit=limit, read=dialect, write=dialect).apply(unbounded)
        else:
            sql = unbounded

        return self._fetch_frame(sql)

    def to_dataset(self):
        """Return the pipeline data as a gridded ``xarray.Dataset`` when backed by
        a gridded source (e.g. :class:`~lumen.sources.xarray_sql.XArraySQLSource`)
        with no chained pipeline, ``ParamFilter``, or Python transforms; else ``None``.
        """
        if (
            self.pipeline is not None
            or self.transforms
            or not hasattr(self.source, "to_dataset")
            or any(isinstance(f, ParamFilter) for f in self.filters)
        ):
            return None
        if self.predicates:
            if not hasattr(self.source, "to_dataset_sql"):
                return None
            sql = self.compiled_sql(include_limit=False)
            if sql is None:
                return None
            return self.source.to_dataset_sql(sql)
        query = self._filter_query()
        if self.sql_transforms:
            query["sql_transforms"] = self.sql_transforms
        return self.source.to_dataset(self.table, **query)

    def get_dataset(self):
        """Alias for :meth:`to_dataset` kept for backwards compatibility."""
        return self.to_dataset()

    def _pushdown_transform(self) -> SQLColumns | None:
        """
        Return a projection to push into the query, or None when narrowing
        the query cannot be proven to leave the result unchanged.

        The transforms still run in pandas afterwards. This only spares the
        source from sending columns that nothing downstream reads: on a
        2M x 9 DuckDB table, projecting to one column takes the frame the
        source hands back from 454MB to 16MB.
        """
        if not self.sql_pushdown or self.pipeline is not None or not self.source._supports_sql:
            return None
        if any(isinstance(filt, ParamFilter) for filt in self.filters):
            # _compute_data runs these against the source output before the
            # transforms, so they may read a column no transform names.
            return None

        # The last Columns decides how wide the result is. Without one the
        # pipeline returns every column, so there is nothing to narrow to.
        projections = [i for i, t in enumerate(self.transforms) if isinstance(t, Columns) and t.columns]
        if not projections:
            return None
        last = projections[-1]

        required = set(self.transforms[last].columns)
        for transform in self.transforms[:last]:
            columns = transform.requires_columns()
            if columns is None:
                # The transform may read a column it does not name, so the
                # union below would be incomplete.
                return None
            required |= columns
        # A source with filter_in_sql off filters in pandas after the query,
        # so every filtered column has to survive the projection. Keeping them
        # unconditionally costs a column or two and spares this from having to
        # know which sources declare that parameter.
        required |= {filt.field for filt in self.filters if filt.field}

        if any(re.search(r'\W', col) for col in required):
            # SQLColumns renders the names unquoted, and quoting them here
            # would change identifier case-sensitivity for existing users.
            return None
        # The schema carries the row count alongside the columns.
        schema_columns = [col for col in self.schema if col != '__len__']
        columns = [col for col in schema_columns if col in required]
        if len(columns) != len(required) or len(columns) == len(schema_columns):
            # A column the schema does not know, or nothing to save.
            return None
        return SQLColumns(columns=columns)

    def _compute_data(self, *, include_predicates: bool = True, quiet: bool = False):
        self._last_sql = None
        self._last_error_stage = 'compute the data'
        if include_predicates and (self.predicates or self._filter_query()) and self._is_lean_sql():
            try:
                sql = self.compiled_sql()
            except Exception:
                self._last_sql = (False, None)
                self._last_error_stage = 'compile the SQL'
                raise
            if sql is not None:
                self._last_sql = (True, sql)
                return to_backend(self._fetch_frame(sql).to_native(), self.dataframe_backend)

        query = self._filter_query()

        if self.pipeline is None:
            # Compute SQL transform expression
            if self.sql_transforms:
                if not self.source._supports_sql:
                    raise ValidationError(
                        'Can only use sql transforms source that support them. '
                        f'Found source typed {self.source.source_type!r} instead.'
                    )
                query['sql_transforms'] = self.sql_transforms
            if pushdown := self._pushdown_transform():
                # Last, so the filter and the declared transforms above still
                # see every column.
                query['sql_transforms'] = [*query.get('sql_transforms', []), pushdown]
            data = self.source.get(self.table, **query)
        elif quiet:
            data = FilterTransform.apply_to(self.pipeline._materialize(), conditions=list(query.items()))
        else:
            pipelines = []
            current = self
            while current.pipeline is not None:
                pipelines.append(current.pipeline)
                current = current.pipeline
            if self.pipeline.data is None or any(p._stale for p in pipelines):
                self.pipeline._update_data(force=True)
            data = FilterTransform.apply_to(
                self.pipeline.data, conditions=list(query.items())
            )

        # Apply ParamFilter
        for filt in self.filters:
            if not isinstance(filt, ParamFilter):
                continue
            if filt.value is not None:
                from holoviews import Dataset  # type: ignore

                # HoloViews only learned to read narwhals frames in 1.22 and the
                # floor is lower than that, so hand it pandas.
                ds = Dataset(as_pandas(data))
                data = ds.select(filt.value).data

        # Apply transforms
        for transform in self.transforms:
            data = transform._coerce(data)
            data = transform.apply(data)
        if include_predicates and self.predicates:
            nw_frame = Q.filter_frame(nw.from_native(data), self.predicates)
            if isinstance(nw_frame, nw.LazyFrame):
                nw_frame = nw_frame.collect()
            data = nw_frame.to_native()
        # A lazy Source stays lazy through the transforms above and is
        # collected exactly once here, because everything downstream of
        # Pipeline.data calls len(), .iloc or .index on it.
        return to_backend(collect_lazy(data), self.dataframe_backend)

    def get_schema(self):
        """
        Generates a JSON schema for the current data held by the Pipeline.

        Returns
        -------
        schema: dict[str, any]
            JSON schema for each column in the current data.
        """
        if self._stale:
            self._update_data(force=True)
        return get_dataframe_schema(self.data)['items']['properties']

    @catch_and_notify
    def _update_data(self, *events: param.parameterized.Event, force: bool = False):
        if not self._initialized or self._loading:
            return
        if any(e.name in ('sql_transforms', 'table') or isinstance(e.obj, SQLTransform) for e in events):
            # They change the columns the result has, not only its rows.
            self._column_meta_cache = None
            self._base_column_meta_cache = None
        if events and not any(e.name == 'update' for e in events):
            self._revision += 1
        if not force and not self.auto_update and not self.update:
            self._stale = True
            return

        self._loading = True
        if self._update_widget_instance is not None:
            self._update_widget_instance.loading = True
        self._last_sql = None
        self._last_error_stage = 'compute the data'
        try:
            # Ensure all refs are up-to-date before we run the pipeline
            for f in self.filters+self.transforms+self.sql_transforms:
                f._sync_refs()

            new_data = self._compute_data()
            self._stale = False
            self._mark_data_valid()
            if pn_state._unblocked(pn_state.curdoc):
                with unlocked():
                    self.data = new_data
            else:
                self.data = new_data
            if state.config and state.config.on_update:
                pn.state.execute(partial(state.config.on_update, self))
        except Exception as e:
            self._param__private.values['data'] = None
            self._data_valid = False
            self._stale = False
            if self._error_watchers and not force:
                stage = self._last_error_stage or 'compute the data'
                compiled_sql = self._last_sql if self._last_sql is not None else (False, None)
                for cb in list(self._error_watchers):
                    cb(stage, e, compiled_sql)
                return
            raise
        finally:
            self._loading = False
            if self._update_widget_instance is not None:
                self._update_widget_instance.loading = False

    @classmethod
    def _validate_source(
        cls, source_spec: dict[str, Any] | str, spec: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | str:
        if isinstance(source_spec, str):
            if source_spec not in context['sources']:
                msg = f'Pipeline specified non-existent source {source_spec!r}.'
                msg = match_suggestion_message(source_spec, list(context['sources']), msg)
                raise ValidationError(msg, spec, source_spec)
            return source_spec
        return Source.validate(source_spec, context)

    @classmethod
    def _validate_pipeline(
        cls, pipeline_spec: dict[str, Any] | str, spec: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | str:
        if isinstance(pipeline_spec, str):
            if pipeline_spec not in context['pipelines']:
                msg = f'Pipeline specified non-existent pipeline {pipeline_spec!r}.'
                msg = match_suggestion_message(pipeline_spec, list(context['pipelines']), msg)
                raise ValidationError(msg, spec, pipeline_spec)
            return pipeline_spec
        return Pipeline.validate(pipeline_spec, context)

    @classmethod
    def _validate_filters(
        cls,
        filter_specs: dict[str, dict[str, Any] | str] | list[dict[str, Any] | str] | Literal['auto'],
        spec: dict[str, Any],
        context: dict[str, Any]
    ) -> dict[str, dict[str, Any] | str] | list[dict[str, Any] | str]:
        if filter_specs == 'auto':
            return filter_specs
        for filter_spec in (filter_specs if isinstance(filter_specs, list) else filter_specs.values()):
            if not isinstance(filter_spec, str):
                continue
            elif not isinstance(spec['source'], str):
                raise ValidationError(
                    'Pipeline may only reference filters by name if the Source has been '
                    'defined by reference. Please simply move the filter definition from '
                    'the Source to the Pipeline.', spec, filter_spec
                )
            source = context['sources'][spec['source']]
            if 'filters' not in source:
                raise ValidationError(
                    f'Pipeline could not resolve {filter_spec!r} filter on {spec["source"]} source, '
                    'the source does not define any filters. ', spec, filter_spec
                )
            elif filter_spec not in source['filters']:
                msg = f'Pipeline could not resolve {filter_spec!r} filter on {spec["source"]} source.'
                msg = match_suggestion_message(filter_spec, list(source['filters']), msg)
                raise ValidationError(msg, spec, filter_spec)
        return cls._validate_dict_or_list_subtypes('filters', Filter, filter_specs, spec, context)

    @classmethod
    def validate(
        cls, spec: dict[str, Any] | str, context: dict[str, Any] | None = None
    ) -> dict[str, Any] | str:
        if isinstance(spec, str):
            if context is not None and spec not in context['pipelines']:
                msg = f'Referenced non-existent pipeline {spec!r}.'
                msg = match_suggestion_message(spec, list(context['pipelines']), msg)
                raise ValidationError(msg, spec, spec)
            return spec
        return super().validate(spec, context)

    @classmethod
    def from_spec(
        cls, spec: dict[str, Any] | str, source: Source | None = None,
        source_filters: dict[str, Filter] | None = None
    ):
        """
        Creates a Pipeline from a specification.

        Parameters
        ----------
        spec : dict or str
            Specification declared as a dictionary of parameter values
            or a string referencing a source in the sources dictionary.

        Returns
        -------
        Resolved and instantiated Pipeline object
        """
        if isinstance(spec, str):
            return state.pipelines[spec]
        elif isinstance(spec, Pipeline):
            return spec

        spec = spec.copy()
        if source is not None:
            spec['source'] = source
        params = dict(spec)

        # Resolve source
        if 'source' in spec:
            source = spec['source']
            if isinstance(source, dict):
                resolved_source = Source.from_spec(source)
            elif isinstance(source, str):
                if source in state.sources:
                    resolved_source = state.sources[source]
                else:
                    resolved_source = state.load_source(source, state.spec['sources'][source])
            else:
                resolved_source = source  # type: ignore
            params['source'] = resolved_source
        elif 'pipeline' in spec:
            pipeline = spec['pipeline']
            if isinstance(pipeline, dict):
                pipeline = Pipeline.from_spec(pipeline)
            elif isinstance(pipeline, str) and pipeline in state.pipelines:
                pipeline = state.pipelines[pipeline]
            else:
                raise ValidationError(f'Pipeline {pipeline!r} could not be resolved.', spec)
            params['pipeline'] = pipeline
            params['source'] = resolved_source = pipeline.source
            params['table'] = pipeline.table

        # Validate table
        table = params.get('table')
        tables = resolved_source.get_tables()
        if table is None:
            if len(tables) > 1:
                raise ValidationError(
                    "The Pipeline specification does not contain a table and the "
                    "supplied Source has multiple tables. Please specify one of the "
                    f"following tables: {tables} in the pipeline specification.",
                    spec
                )
            params['table'] = table = tables[0]
        elif table not in tables:
            if hasattr(resolved_source, '_get_source'):
                # Certain sources perform fuzzy matching so we use the
                # internal API to see if the table has a match
                resolved_table = state.resolve_reference(table) if is_ref(table) else table
                resolved_source._get_source(resolved_table)
            else:
                raise ValidationError(
                    f"The Pipeline specification references a table {table} that is not "
                    "available on the specified source.", spec
                )

        # Resolve filters
        params['filters'] = filters = []
        filter_specs = spec.pop('filters', {})
        if filter_specs:
            params['schema'] = schema = resolved_source.get_schema(table)
        if filter_specs == 'auto':
            filter_specs = auto_filters(schema)
        for filt_spec in (filter_specs.items() if isinstance(filter_specs, dict) else filter_specs):
            if isinstance(filt_spec, tuple):
                filt_spec = dict(filt_spec[1], table=table, name=filt_spec[0])
            else:
                filt_spec = dict(filt_spec, table=table)
            filt = Filter.from_spec(filt_spec, {table: schema}, source_filters)
            filters.append(filt)

        # Resolve transforms
        transform_specs = spec.pop('transforms', [])
        params['transforms'] = [Transform.from_spec(tspec) for tspec in transform_specs]
        sql_transform_specs = spec.pop('sql_transforms', [])
        params['sql_transforms'] = [Transform.from_spec(tspec) for tspec in sql_transform_specs]

        # Instantiate and populate pre-cache
        precache = params.pop('precache', None)
        obj = cls(**params)
        if precache:
            obj.precache(precache)
        return obj

    def add_filter(
        self, filt: Filter | type[Filter] | Widget, field: str | None = None, **kwargs
    ):
        """
        Add a filter to the pipeline.

        Arguments
        ---------
        filt: Filter | Type[Filter]
           The filter instance or filter type to add.
        field: str | None
           The field to filter on (required to instantiate Filter type).
        """
        if isinstance(filt, str):
            filt = Filter._get_type(filt)
        elif isinstance(filt, Widget):
            filt = WidgetFilter(
                widget=filt, field=field, table=self.table,
                schema={self.table: self.schema}
            )
        if not isinstance(filt, Filter):
            tspec = f'{filt.__module__}.{filt.__name__}'
            filt = Filter.from_spec(
                dict({'type': tspec, 'field': field, 'table': self.table}, **kwargs),
                {self.table: self.schema}
            )
        self.filters.append(filt)
        self._component_watchers.append((filt, filt.param.watch(self._update_data, ['value'])))
        self._stale = True

    def add_transform(self, transform: Transform, **kwargs):
        """
        Add a (SQL)Transform to the pipeline.

        Arguments
        ---------
        filt: Transform
           The Transform instance to add.
        """
        fields = list(self.schema)
        if isinstance(transform, str):
            transform = Transform._get_type(transform)(**kwargs)
            for fparam in transform._field_params:
                transform.param[fparam].objects = fields
                transform.param.update(**{fparam: kwargs.get(fparam, fields)})
        else:
            for fparam in transform._field_params:
                transform.param[fparam].objects = fields
        if isinstance(transform, SQLTransform):
            self.sql_transforms.append(transform)
            self._column_meta_cache = None
            self._base_column_meta_cache = None
        else:
            self.transforms.append(transform)
        self._component_watchers.append(
            (transform, transform.param.watch(self._update_data, list(transform.param)))
        )
        self._stale = True

    def chain(
        self,
        filters: list[Filter] | None = None,
        transforms: list[Transform] | None = None,
        sql_transforms: list[Transform] | None = None,
        **kwargs
    ):
        """
        Chains additional filtering, transform and sql_transform operations
        on an existing pipeline. Note that if one or more sql_transforms
        are provided the existing table will be mirrored into a DuckDB
        database.

        Arguments
        ---------
        filters: List[Filter] | None
          Additional filters to apply on top of existing pipeline.
        transforms: List[Transform] | None
          Additional transforms to apply on top of existing pipeline.
        sql_transforms: List[SQLTransform] | None
          Additional filters to apply on top of existing pipeline.

        Returns
        -------
        Pipeline
        """
        chain_update = kwargs.pop('_chain_update', False)
        if sql_transforms:
            try:
                # Deferred: .sources.duckdb needs duckdb, which the core
                # install does not pull in.
                from .sources.duckdb import DuckDBSource
            except Exception as e:
                raise RuntimeError(
                    'Cannot chain SQL transforms on a Pipeline without '
                    'DuckDB. Ensure DuckDB is installed.'
                ) from e
            sql_src = DuckDBSource(uri=':memory:', mirrors={self.name: self})
            new = Pipeline(
                source=sql_src,
                filters=filters or [],
                table=self.name,
                sql_transforms=sql_transforms,
                transforms=transforms or []
            )
            self.param.watch(lambda e: setattr(new, '_stale', True), 'data')
        else:
            params = {
                'filters': filters or [],
                'transforms': transforms or [],
                'sql_transforms': [],
                'pipeline': self,
                'schema': get_dataframe_schema(self.data)['items']['properties'],
                'data': None
            }
            params.update(kwargs)
            new = self.clone(**params)
            if chain_update and not new.auto_update:
                self.param.watch(lambda e: new.param.trigger('update'), 'update')
        return new

    def clone(self, **params) -> Pipeline:
        """
        Create a new instance of the pipeline with optionally overridden parameter values.
        """
        return type(self)(**dict({p: v for p, v in self.param.values().items()
                                  if p != 'name'}, **params))

    def precache(
        self, queries: dict[str, dict[str, list[Any]]] | list[dict[str, dict[str, Any]]]
    ) -> None:
        """
        Populates the cache of the :class:`lumen.sources.base.Source` with the provided queries.

        Queries can be provided in two formats:

          - A dictionary containing 'filters' and 'variables'
            dictionaries each containing lists of values to compute
            a cross-product for, e.g.

              {
                'filters': {
                  <filter>': ['a', 'b', 'c', ...],
                  ...
                },
                'variables': {
                  <variable>: [0, 2, 4, ...],
                  ...
                }
              }
          - A list containing dictionaries of explicit values
            for each filter and variables.

              [{
                 'filters': {<filter>: 'a'},
                 'variables': {<variable>: 0}
               },
               {
                 'filters': {<filter>: 'a'},
                 'variables': {<variable>: 1}
               },
               ...
              ]
        """
        if not self.source.cache_dir or not self.precache:
            return

        if not isinstance(queries, list):
            queries = expand_queries(queries)

        old_auto = self.auto_update
        self.auto_update = False
        restore = None
        for qspec in tqdm.tqdm(queries, leave=True, file=sys.stdout):
            try:
                previous = self._set_spec(qspec)
                if restore is None:
                    restore = previous
                self._update_data(force=True)
            except Exception as e:
                raise e
        if restore:
            self._set_spec(restore)
            self._update_data(force=True)
        self.auto_update = old_auto

    def _set_spec(self, spec: dict[str, Any]):
        previous: dict[str, dict[str, Any]] = {'variables': {}, 'filters': {}}
        filters = self.traverse('filters')
        for var_name, var_val in spec.get('variables', {}).items():
            variable = state.variables._vars[var_name]
            previous['variables'][var_name] = variable.value
            variable.value = var_val
        filt_spec = spec.get('filters', {})
        for filt in filters:
            if filt.field in filt_spec:
                previous['filters'][filt.field] = filt.value
                filt.value = filt_spec[filt.field]
        return previous

    def traverse(self, type) -> list[Transform] | list[Filter]:
        """
        Returns all Filter or Transform objects in a potentially chained
        pipeline.
        """
        if type not in ('filters', 'transforms', 'sql_transforms'):
            raise TypeError(f'May only traverse Pipeline filters, transforms or sql_transforms, not {type}')
        objects = []
        pipeline = self
        while pipeline is not None:
            objects.extend(getattr(pipeline, type))
            pipeline = pipeline.pipeline
        return objects

    @property
    def control_panel(self) -> Column:
        col = Column()
        filters = [filt.panel for filt in self.traverse('filters')]
        if any(filters):
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Filters</div>')
        col.extend([filt for filt in filters if filt is not None])
        transforms = self.traverse('transforms')+self.traverse('sql_transforms')
        controls = [t.control_panel for t in transforms if t.controls]
        if controls:
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Transforms</div>')
        col.extend(controls)
        variables, variable_controls = [], []
        for transform in transforms:
            for ref in transform.refs:
                var_refs = VARIABLE_RE.findall(ref)
                for var_ref in var_refs:
                    if var_ref not in variables:
                        variables.append(var_ref)
        for var_ref in variables:
            vpanel = state.variables._vars[var_ref].panel
            if vpanel is not None:
                variable_controls.append(vpanel)
        if variable_controls:
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Variables</div>')
        col.extend(variable_controls)
        if not self.auto_update:
            col.append(self._update_widget)
        return col


Pipeline.param.pipeline.class_ = Pipeline
