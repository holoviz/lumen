from __future__ import annotations

import re
import sys

from functools import partial
from itertools import product
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore
import tqdm  # type: ignore

from holoviews import Dataset  # type: ignore
from panel.io.document import unlocked
from panel.io.state import state as pn_state
from panel.layout import Column, Row
from panel.param import Param
from panel.viewable import Viewer
from panel.widgets import Tabulator, Widget

from .base import Component
from .filters.base import Filter, ParamFilter, WidgetFilter
from .sources.base import Source
from .state import state
from .transforms.base import Columns, Filter as FilterTransform, Transform
from .transforms.sql import (
    SQLColumns, SQLCount, SQLLimit, SQLTransform,
)
from .util import (
    DATAFRAME_BACKENDS, VARIABLE_RE, as_narwhals, as_pandas, catch_and_notify,
    collect_lazy, get_dataframe_schema, is_narwhals, is_ref, to_backend,
)
from .validation import ValidationError, match_suggestion_message

if TYPE_CHECKING:
    from .ai.answer import Answer, Answers
    from .ai.llm import Llm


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
            if internal_is_None or (obj._stale and obj.auto_update):
                obj._update_data(force=True)
        return super().__get__(obj, objtype)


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

    schema = param.Dict(doc="The schema of the input data.")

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

    paginated = param.Boolean(default=False, doc="""
        Whether to paginate data fetching from SQL source using LIMIT and OFFSET."""
    )

    _stale = param.Boolean(default=False, precedence=-1, doc="""
        Whether the pipeline is stale."""
    )

    _internal_params: ClassVar[list[str]] = ['data', 'name', 'schema', '_stale']
    _required_fields: ClassVar[list[str | tuple[str, str]]] = [('source', 'pipeline')]
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    def __init__(self, *, source, table, schema=None, filters=None, **params):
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
        self._update_widget = None
        super().__init__(source=source, table=table, filters=filters, schema=schema, **params)
        self._update_widget = Param(self.param['update'], widgets={'update': {'color': 'success'}})[0]
        self._init_callbacks()

    def _update_stale(self, event):
        if event.new:
            self._stale = event.new

    @param.depends('_stale', watch=True)
    def _handle_stale(self):
        self._update_widget.color = 'warning' if self._stale else 'success'

    def _init_callbacks(self):
        self.param.watch(self._update_data, ['filters', 'sql_transforms', 'transforms', 'table', 'update'])
        self.param.watch(self._sync_source, 'source')
        self._source_watcher = self.source.param.watch(self._update_data, self.source._reload_params)
        for filt in self.filters:
            filt.param.watch(self._update_data, ['value'])
        for transform in self.transforms+self.sql_transforms:
            transform.param.watch(self._update_data, list(transform.param))
            for fp in transform._field_params:
                if isinstance(transform.param[fp], param.Selector):
                    transform.param[fp].objects = list(self.schema)
        if self.pipeline is not None:
            self.pipeline.param.watch(self._update_stale, '_stale')
            self.pipeline.param.watch(self._update_data, 'data')

    def _sync_source(self, event):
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

    def __panel__(self) -> Row:
        controls = self.control_panel
        # Tabulator reads .index and .iloc, so it needs real pandas. This is
        # the notebook and pn.panel(pipeline) path, which does not go through
        # View.get_data where the other materialization lives.
        table = Tabulator(
            param.rx(as_pandas)(self.param.data), pagination='remote',
            sizing_mode="stretch_both", min_height=200
        )
        if controls:
            return Row(self.control_panel, table)
        return table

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

    def get_dataset(self):
        """Return the pipeline data as a gridded ``xarray.Dataset`` when the
        source can produce one (xarray-backed, via ``to_dataset``) and this is a
        plain source query -- no chained pipeline, ParamFilter, or Python
        transforms. Returns None otherwise so callers fall back to the
        long-form frame.

        Lets gridded views render from a compact xarray grid instead of
        pivoting the long-form data back to xarray.
        """
        if (self.pipeline is not None or self.transforms or
                not hasattr(self.source, 'to_dataset') or
                any(isinstance(f, ParamFilter) for f in self.filters)):
            return None
        query = self._filter_query()
        if self.sql_transforms:
            query['sql_transforms'] = self.sql_transforms
        return self.source.to_dataset(self.table, **query)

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

    def _build_sql_transforms(self) -> list[SQLTransform]:
        transforms: list[SQLTransform] = []
        if self.sql_transforms:
            if not self.source._supports_sql:
                raise ValidationError(
                    'Can only use sql transforms source that support them. '
                    f'Found source typed {self.source.source_type!r} instead.'
                )
            transforms.extend(self.sql_transforms)
        if pushdown := self._pushdown_transform():
            transforms.append(pushdown)
        return transforms

    def _fetch_paginated_data(
        self,
        limit: int | None = 50,
        offset: int = 0,
        query: dict | None = None,
    ):
        """
        Fetch a single page of rows using transient SQL transforms without
        mutating the underlying source's SQL definition or ``pipeline.data``.
        """
        query = dict(self._filter_query() if query is None else query)
        sql_transforms = self._build_sql_transforms()
        if limit is not None or offset:
            sql_transforms.append(SQLLimit(limit=limit, offset=offset or None))
        if sql_transforms:
            query['sql_transforms'] = sql_transforms
        return self.source.get(self.table, **query)

    def _fetch_paginated_count(self, query: dict | None = None) -> int:
        """
        Return the total number of rows matching the current SQL query and
        filters without mutating the underlying source.
        """
        query = dict(self._filter_query() if query is None else query)
        sql_transforms = self._build_sql_transforms()
        sql_transforms.append(SQLCount())
        query['sql_transforms'] = sql_transforms
        count_df = as_pandas(self.source.get(self.table, **query))
        return int(count_df.iloc[0, 0])

    def _compute_data(self):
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
                # HoloViews only learned to read narwhals frames in 1.22 and the
                # floor is lower than that, so hand it pandas.
                ds = Dataset(as_pandas(data))
                data = ds.select(filt.value).data

        # Apply transforms
        for transform in self.transforms:
            data = transform._coerce(data)
            data = transform.apply(data)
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
        if self._update_widget is None or self._update_widget.loading:
            return
        if not force and not self.auto_update and not self.update:
            self._stale = True
            return

        self._update_widget.loading = True
        try:
            # Ensure all refs are up-to-date before we run the pipeline
            for f in self.filters+self.transforms+self.sql_transforms:
                f._sync_refs()

            new_data = self._compute_data()
            if pn_state._unblocked(pn_state.curdoc):
                with unlocked():
                    self.data = new_data
            else:
                self.data = new_data
            if state.config and state.config.on_update:
                pn.state.execute(partial(state.config.on_update, self))
            self._stale = False
        finally:
            self._update_widget.loading = False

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
        filt.param.watch(self._update_data, ['value'])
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
        else:
            self.transforms.append(transform)
        transform.param.watch(self._update_data, list(transform.param))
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
