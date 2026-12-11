"""
The View classes render the data returned by a Pipeline as a Panel
object.
"""
from __future__ import annotations

import asyncio
import contextvars
import copy
import html
import importlib.util
import math
import re
import sys
import warnings

from contextlib import contextmanager
from datetime import date, datetime
from io import BytesIO, StringIO
from typing import (
    IO, TYPE_CHECKING, Any, ClassVar, Literal,
)
from weakref import WeakKeyDictionary, WeakSet

import hvplot.pandas  # type: ignore  # noqa: F401
import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore

from bokeh.models import NumeralTickFormatter  # type: ignore
from holoviews import Overlay, dim  # type: ignore
from holoviews.core import (  # type: ignore
    Dataset, Dimension, DynamicMap, Element, NdMapping, ViewableTree,
)
from holoviews.core.operation import Operation  # type: ignore
from holoviews.element import Annotation  # type: ignore
from holoviews.operation import method as hv_method  # type: ignore
from holoviews.plotting.util import process_cmap  # type: ignore
from holoviews.selection import link_selections  # type: ignore
from holoviews.streams import Pipe  # type: ignore
from hvplot import hvPlotTabular  # type: ignore
from hvplot.converter import HoloViewsConverter  # type: ignore
from hvplot.ui import (  # type: ignore
    Controls, hvDataFrameExplorer, hvGridExplorer, hvPlotExplorer,
)
from panel.io.document import immediate_dispatch
from panel.pane.base import PaneBase
from panel.pane.holoviews import HoloViews as HoloViewsPane
from panel.pane.perspective import (
    THEMES as _PERSPECTIVE_THEMES, Plugin as _PerspectivePlugin,
)
from panel.param import Param
from panel.theme import DarkTheme
from panel.util import classproperty
from panel.viewable import Child, Viewable, Viewer
from panel_material_ui import FileDownload
from param.parameterized import bothmethod

from ..base import MultiTypeComponent
from ..config import _INDICATORS
from ..downloads import Download
from ..filters.base import Filter, ParamFilter
from ..panel import HtmlPdfDownloadButton
from ..pipeline import Pipeline
from ..state import state
from ..transforms.base import Transform
from ..transforms.sql import SQLLimit, SQLTransform
from ..util import (
    VARIABLE_RE, as_pandas, catch_and_notify, geometry_to_geojson,
    geometry_to_wkt, is_geodataframe, is_ref, log, refuse_file_path,
    resolve_class_reference, try_import_xarray, widen_nullable,
)
from ..validation import ValidationError

if TYPE_CHECKING:
    from bokeh.document import Document  # type: ignore

DOWNLOAD_FORMATS = ['csv', 'xlsx', 'json', 'parquet']

_JSON_TYPES = (str, int, float, list, dict, type(None))

# Safety cap on a pivoted hvPlot grid. 10M cells is ~80MB for float64;
# anything larger is rejected rather than risking OOM.
GRIDDED_MAX_CELLS = 10_000_000

# hvPlot kinds we pivot long-form data into a 2D xarray grid for: the 2D
# scalar-field kinds that map cleanly from x/y/z columns.
GRIDDED_KINDS = ("contour", "contourf", "image", "quadmesh")

# deck.gl serialises every row into the browser as JSON; beyond a few hundred
# thousand it reliably OOMs the tab, so DeckGLView rejects larger frames.
DECKGL_MAX_ROWS = 250_000

# hvPlot draws one glyph per row for non-reducing kinds; past this many rows a
# browser tab can exhaust its memory (a gridded xarray source expands to millions
# of long-form rows), so hvPlotView/hvPlotUIView refuse to render such a frame.
MAX_RENDER_ROWS = 250_000

# Kinds whose rendered output size is bounded regardless of row count -- they
# pivot to a grid or aggregate -- so they are exempt from MAX_RENDER_ROWS.
REDUCING_KINDS = GRIDDED_KINDS + (
    "heatmap", "hexbin", "hist", "kde", "box", "violin", "bivariate",
)

# Keep the Selector in sync with tabular kinds that produce plots in hvPlot.
# The explorer is handled by hvPlotUIView, while dataset returns a bare
# hv.Dataset with no plotting class for hvPlotView to render.
HVPLOT_KINDS = [
    kind for kind in hvPlotTabular.__all__ if kind not in {"explorer", "dataset"}
] + list(GRIDDED_KINDS)

# The datashader reductions hvPlot's own explorer offers by name. count_cat is
# left out deliberately: hvPlot builds it from `by`, and naming it here only
# gets as far as a bare string that never becomes a categorical reduction.
AGGREGATORS = [None, "any", "count", "max", "mean", "min", "sum"]

# These reduce a value column rather than counting rows, so hvPlot needs to be
# told which column via `color`; without it datashader cannot pick a dimension.
VALUE_AGGREGATORS = ("max", "mean", "min", "sum")

# Kinds that draw one bar per x value, so the axis has to be categorical.
BAR_KINDS = ("bar", "barh")

# HoloViews defaults a bokeh plot to the WebGL backend, which draws the glyphs
# on an offscreen GL canvas and blits the result onto the 2D one carrying the
# axes. Inside the chat UI that blit does not land, so a plot arrives with its
# axes, its gridlines and none of its data. Drawing straight to 2D costs
# nothing here: a frame past MAX_RENDER_ROWS is refused, and one past 20k is
# datashaded into an image server-side long before WebGL would earn its keep.
CANVAS_BACKEND = {"plot.output_backend": "canvas"}

# Every keyword hvPlot itself documents, by group (axes, colour, geo, ...)
_HVPLOT_OPTIONS = {
    option for name, group in vars(HoloViewsConverter).items()
    if name.endswith('_options') and isinstance(group, list) for option in group
}


_FORCE_LIGHT_THEME = contextvars.ContextVar(
    'lumen_force_light_theme', default=False
)

_VEGA_THEME_VIEWS: WeakSet = WeakSet()


@contextmanager
def _force_light_theme():
    """Render Vega-Lite charts light, whatever the dashboard theme, since an
    exported chart has no surrounding page to contrast with."""
    token = _FORCE_LIGHT_THEME.set(True)
    try:
        yield
    finally:
        _FORCE_LIGHT_THEME.reset(token)


def _theme_views_changed(*events: param.parameterized.Event) -> None:
    # A single watcher on the global config avoids pinning every VegaLiteView
    # (and its pipeline and data) in memory for the life of the process.
    for view in list(_VEGA_THEME_VIEWS):
        view._on_theme_change(*events)


pn.config.param.watch(_theme_views_changed, '_theme')


class View(MultiTypeComponent, Viewer):
    """
    `View` components provide a visual representation for the data returned
    by a :class:`lumen.source.base.Source` or :class:`lumen.pipeline.Pipeline`.

    The `View` must return a Panel object or an object that can be
    rendered by Panel. The base class provides methods which query the
    the provided :class:`lumen.pipeline.Pipeline`.

    Subclasses should use these methods to query the data and return
    a Viewable Panel object in the `get_panel` method.
    """

    controls = param.List(default=[], doc="""
        Parameters that should be exposed as widgets in the UI.""")

    download = param.ClassSelector(class_=Download, default=Download(), doc="""
        The download objects determines whether and how the source tables
        can be downloaded.""")

    loading_indicator = param.Boolean(default=True, constant=True, doc="""
        Whether to display a loading indicator on the View when the
        Pipeline is refreshing the data.""")

    limit = param.Integer(default=None, bounds=(0, None), doc="""
        Limits the number of rows that are rendered.""")

    pipeline = param.ClassSelector(class_=Pipeline, doc="""
        The data pipeline that drives the View.""")

    rerender = param.Event(default=False, doc="""
        An event that is triggered whenever the View requests a re-render.""")

    selection_group = param.String(default=None, doc="""
        Declares a selection group the plot is part of. This feature
        requires the separate HoloViews library.""")

    title = param.String(default=None, doc="""
        The title of the view.""")

    field = param.Selector(doc="The field being visualized.")

    view_type: ClassVar[str | None] = None

    # Panel extension to load to render this View
    _extension: ClassVar[str | None] = None

    # Parameters which reference fields in the table
    _field_params: ClassVar[list[str]] = ['field']

    # Optionally declares the Panel types used to render this View
    _panel_type: ClassVar[type[Viewable] | None] = None

    # Whether this View can be rendered without a data source
    _requires_source: ClassVar[bool] = True

    # Internal cache of link_selections objects
    _selections: ClassVar[WeakKeyDictionary[Document, link_selections]] = WeakKeyDictionary()

    # Whether this source supports linked selections
    _supports_selections: ClassVar[bool] = False

    # Validation attributes
    _internal_params: ClassVar[list[str]] = ['name', 'rerender']
    _legacy_params: ClassVar[list[str]] = ['sql_transforms', 'source', 'table', 'transforms']
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    __abstract = True

    def __init__(self, **params):
        self._cache = None
        self._ls = None
        self._panel = None
        self._updates = None
        self._object_data_id = None
        refs = params.pop('refs', {})
        self.kwargs = {k: v for k, v in params.items() if k not in self.param}

        # Populate field selector parameters
        params = {k: v for k, v in params.items() if k in self.param}
        pipeline = params.pop('pipeline', None)
        if pipeline is None and self._requires_source:
            raise ValueError("Views must declare a Pipeline.")
        if isinstance(params.get("download"), str):
            *filenames, ext = params.get("download").split(".")
            filename = ".".join(filenames) or None
            params["download"] = type(self.download)(filename=filename, format=ext)
        if pipeline is not None:
            fields = list(pipeline.schema)
            for fp in self._field_params:
                if isinstance(self.param[fp], param.Selector):
                    self.param[fp].objects = fields
            pipeline.param.watch(self.update, 'data')
            if self.loading_indicator:
                pipeline._update_widget.param.watch(self._update_loading, 'loading')
        super().__init__(pipeline=pipeline, refs=refs, **params)
        self.param.watch(self.update, [p for p in self.param if p not in ('rerender', 'selection_expr', 'selection', 'name')])
        self.download.view = self
        if self.selection_group:
            self._init_link_selections()
        self._initialized = False

    @classproperty
    def _valid_keys_(cls) -> list[str] | None:
        try:
            panel_type = cls._panel_type
        except Exception:
            panel_type = None
        if panel_type is None or isinstance(panel_type, property):
            return None
        valid = super()._valid_keys_
        return valid + list(panel_type.param)

    def __panel__(self) -> Viewable:
        if not self._initialized:
            self.update()
        bound = pn.param.ParamFunction(pn.bind(lambda e: self.panel, self.param.rerender))
        bound._internal = False
        return bound

    def _update_loading(self, event):
        if hasattr(self._panel, 'loading'):
            with immediate_dispatch():
                self._panel.loading = event.new

    def _normalize_params(self, params):
        if self._panel_type is None:
            return params
        # Spec values are JSON and may need deserializing; objects a view computed,
        # such as its data, are already deserialized and some deserializers reject
        # them. A string for a data parameter would be read as a server-side file,
        # so it is refused rather than deserialized.
        normalized = {}
        for p, v in params.items():
            pobj = self._panel_type.param[p]
            refuse_file_path(type(self).__name__, p, pobj, v)
            normalized[p] = pobj.deserialize(v) if isinstance(v, _JSON_TYPES) else v
        return normalized

    def _update_ref(self, pname: str, ref: str, *events: param.parameterized.Event) -> None:
        # Note: Do not trigger update in View if Pipeline references
        # the same variable and is not set up to auto-update
        for event in events:
            if self.pipeline.auto_update:
                continue
            refs = []
            current = self.pipeline
            while current is not None:
                for cref in current.refs:
                    for subref in VARIABLE_RE.findall(cref):
                        if subref not in refs:
                            refs.append(subref)
                current = current.pipeline
            if any(ref == event.name for event in events for ref in refs):
                return
        super()._update_ref(pname, ref, *events)

    def _init_link_selections(self):
        doc = pn.state.curdoc or self.pipeline
        if self._ls is not None:
            return
        if doc not in View._selections and self.selection_group:
            View._selections[doc] = {}
        self._ls = View._selections.get(doc, {}).get(self.selection_group)
        if self._ls is None:
            self._ls = link_selections.instance()
            if self.selection_group:
                View._selections[doc][self.selection_group] = self._ls
        if 'selection_expr' in self.param:
            self._ls.param.watch(self._update_selection_expr, 'selection_expr')

    def _update_selection_expr(self, event: param.parameterized.Event):
        self.selection_expr = event.new

    def __bool__(self) -> bool:
        return self._requires_source or self._cache is None or len(self._cache) > 0

    @catch_and_notify
    def _update_panel(self, *events: param.parameterized.Event):
        """
        Updates the cached Panel object and returns a boolean value
        indicating whether a rerender is required.
        """
        self._sync_refs(trigger=False)
        if self._panel is not None:
            self._cleanup()
            try:
                self._stream()
                return False
            except NotImplementedError:
                updates = self._normalize_params(self._get_params())
                if updates is not None:
                    self._panel.param.update(**updates)
                    return False
        else:
            self._panel = self.get_panel()
        return True

    @classmethod
    def _validate_filters(cls, *args, **kwargs):
        return cls._validate_list_subtypes('filters', Filter, *args, **kwargs)

    @classmethod
    def _validate_transforms(cls, *args, **kwargs):
        return cls._validate_list_subtypes('transforms', Transform, *args, **kwargs)

    @classmethod
    def _validate_sql_transforms(cls, *args, **kwargs):
        return cls._validate_list_subtypes('sql_transforms', SQLTransform, *args, **kwargs)

    @classmethod
    def _validate_pipeline(cls, *args, **kwargs):
        return cls._validate_str_or_spec('pipeline', Pipeline, *args, **kwargs)

    @classmethod
    def _serialize_dimension(self, dim):
        components = {}
        for name, p in dim.param.objects('existing').items():
            value = dim.param.get_value_generator(name)
            skip = value is p.default
            if not skip:
                try:
                    skip = value == p.default
                except Exception:
                    pass
            if skip:
                continue
            components[name] = p.serialize(value)
        if components['name'] == components['label']:
            del components['label']
        return components

    def _serialize_operation(self, obj, objects, refs, depth=0):
        op_spec = self._serialize_parameterized(obj, objects, refs, depth=depth, include_name=False)
        # TODO: Find way to clean this up in hvPlot. No references to hvPlot Converter should be held
        #       by a HoloViews object.
        if isinstance(obj, hv_method) and obj.args and "_set_backends_opts" in str(obj.args[0]):
            op_spec["args"] = [{"type": "lumen.util._set_backend_opts", "instance": False}]
        return op_spec

    def _serialize_dataset(self, obj, objects, refs, depth=0):
        el_type = type(obj)
        pipeline = objects.get('pipeline')
        if pipeline is not None and (id(obj.dataset.data) in (id(pipeline.data), self._object_data_id)):
            data = '$data'
        else:
            data = {k: list(v) for k, v in obj.dataset.columns().items()}
        hv_pipeline = obj.pipeline
        if len(hv_pipeline.operations) == 1:
            operation = None
        else:
            operations = hv_pipeline.operations[1:]
            operation = {
                'type': 'holoviews.operation.element.chain',
                'operations': [
                    self._serialize_operation(op, objects, refs, depth+1)
                    for op in operations
                ]
            }
        spec = {
            'type': f'{el_type.__module__}.{el_type.__name__}',
            'kdims': [self._serialize_dimension(dim) for dim in obj.kdims],
            'vdims': [self._serialize_dimension(dim) for dim in obj.vdims],
            'data': data
        }
        if operation is not None:
            spec['operation'] = operation
        return spec

    @bothmethod
    def _serialize_holoviews(self, obj, objects=None, refs=None, depth=0, include_name=True):
        if obj is None:
            return None
        pipeline = self.pipeline
        if objects is None:
            objects = {'pipeline': pipeline, obj.name: obj, 'streaming': getattr(self, "streaming", False)}
        else:
            objects[obj.name] = obj

        if refs is None:
            refs = []

        if isinstance(obj, Dimension):
            spec = self._serialize_dimension(obj)
        elif isinstance(obj, DynamicMap):
            return self._serialize_parameterized(
                obj[obj._initial_key()], objects, refs, depth=depth, include_name=include_name
            )
        elif isinstance(obj, Dataset):
            spec = self._serialize_dataset(obj, objects, refs, depth=depth)
        else:
            spec = self._serialize_parameterized(
                obj, objects=objects, refs=refs, depth=depth, include_name=include_name
            )
            if isinstance(obj, Element):
                del spec['name']
                spec['data'] = self._serialize_container(obj.data, objects, refs, depth)
            elif isinstance(obj, (NdMapping, ViewableTree)):
                del spec['name']
                spec['data'] = [(k, self._serialize_parameterized(v, objects, refs, depth)) for k, v in obj.data.items()]
            return spec
        for ref in refs:
            self._finalize_param_ref(ref, objects)
        return spec

    @bothmethod
    def _serialize_parameterized(self, obj, objects=None, refs=None, depth=0, include_name=True):
        if (getattr(obj.__class__, '__module__', '').startswith(('holoviews', 'geoviews'))) and obj.name not in (objects or {}):
            return self._serialize_holoviews(
                obj, objects, refs, depth=depth, include_name=include_name
            )
        return super()._serialize_parameterized(obj, objects, refs, depth, include_name)

    @classmethod
    def _materialize_dimension(cls, spec):
        spec = dict(spec)
        name = (spec.pop('name'), spec.pop('label')) if 'label' in spec else spec.pop('name')
        return Dimension(name, **spec)

    @classmethod
    def _materialize_holoviews(cls, spec, objects=None, unresolved=None, depth=0, obj_type=None):
        spec = dict(spec)
        spec_type = spec.pop('type')
        if not spec.get("instance", True):
            return super()._materialize_object(dict(spec, type=spec_type), objects, unresolved, depth, obj_type)
        obj_type = resolve_class_reference(spec_type, param.Parameterized)
        if issubclass(obj_type, Dataset):
            data_spec = spec.pop('data')
            data = objects['pipeline'].data if data_spec == '$data' else data_spec
            operation = spec.pop('operation', None)
            kdims = [cls._materialize_dimension(kd) for kd in spec.pop('kdims', [])]
            vdims = [cls._materialize_dimension(vd) for vd in spec.pop('vdims', [])]
            if "streaming" in cls.param and cls.streaming:
                obj = DynamicMap(lambda data: obj_type(data, kdims, vdims), streams=[cls._data_stream])
            else:
                obj = obj_type(data, kdims=kdims, vdims=vdims, **spec)
            if operation is not None:
                op = cls._materialize_object(operation, objects, unresolved, depth, obj_type=Operation)
                obj = op(obj)
        elif issubclass(obj_type, (NdMapping, ViewableTree)):
            items = [
                (tuple(k), cls._resolve_object(v, objects, unresolved, depth))
                for k, v in spec.pop('data')
            ]
            obj = obj_type(items=items)
        elif issubclass(obj_type, Annotation):
            data = spec.pop('data')
            obj = obj_type(*data, **spec) if isinstance(data, (list, tuple)) else obj_type(data, **spec)
        else:
            obj = cls._materialize_object(dict(spec, type=spec_type), objects, unresolved, depth, obj_type=obj_type)
        if obj_type and issubclass(obj_type, Viewable):
            obj = HoloViewsPane(obj)
        return obj

    @classmethod
    def _materialize_object(cls, spec, objects=None, unresolved=None, depth=0, obj_type=None):
        if spec and spec.get("type", "").startswith(("holoviews", "geoviews")) and obj_type is None:
            return cls._materialize_holoviews(spec, objects, unresolved, depth=depth, obj_type=obj_type)
        return super()._materialize_object(spec, objects, unresolved, depth, obj_type)

    ##################################################################
    # Public API
    ##################################################################

    @classmethod
    def from_spec(
        cls, spec: dict[str, Any] | str, source=None, filters=None, pipeline=None
    ) -> View:
        """
        Resolves a View specification given the schema of the Source
        it will be filtering on.

        Parameters
        ----------
        spec: dict
            Specification declared as a dictionary of parameter values.
        source: lumen.sources.Source
            The Source object containing the tables the View renders.
        filters: list(lumen.filters.Filter)
            A list of Filter objects which provide query values for
            the Source.
        pipeline: lumen.pipeline.Pipeline
            The Lumen pipeline driving this View. Must not be supplied
            if the spec contains a pipeline definition or reference.

        Returns
        -------
        The resolved View object.
        """
        if isinstance(spec, str):
            raise ValueError(
                "View cannot be materialized by reference. Please pass "
                "full specification for the View."
            )
        spec = spec.copy()
        type_spec = spec.pop('type', None)
        view_type = View._get_type(type_spec)
        if view_type is not cls:
            return view_type.from_spec(dict(spec, type=type_spec), source=source, filters=filters, pipeline=pipeline)
        resolved_spec, refs = {}, {}

        # Resolve pipeline
        if 'pipeline' in spec:
            if pipeline is not None:
                raise ValueError(
                    "Either specify the pipeline as part of the specification "
                    "or pass it in explicitly, not both."
                )
            pipeline = spec['pipeline']
            if isinstance(pipeline, str):
                resolved_spec['pipeline'] = state.pipelines[pipeline]
            else:
                resolved_spec['pipeline'] = Pipeline.from_spec(pipeline)
        else:
            overrides = {
                p: spec.pop(p) for p in Pipeline.param if p != 'name' and p in spec
            }
            for ts in ('transforms', 'sql_transforms'):
                if ts in overrides:
                    overrides[ts] = [Transform.from_spec(t) for t in overrides[ts]]
            if pipeline is None:
                if source:
                    if isinstance(source, str):
                        source = state.sources[source]
                    pipeline = Pipeline(source=source, **overrides)
                elif view_type._requires_source:
                    raise ValueError(
                        'View specification must provide either a pipeline '
                        'or a Source and table.'
                    )
            elif 'table' in overrides and len(overrides) == 1:
                if pipeline.table != overrides['table']:
                    raise ValidationError(
                        'Table declared on view does not match table declared '
                        'on pipeline.', spec, 'table'
                    )
            elif overrides:
                pipeline = pipeline.chain(
                    filters=overrides.get('filters', []),
                    transforms=overrides.get('transforms', []),
                    sql_transforms=overrides.get('sql_transforms', []),
                    _chain_update=True
                )
            resolved_spec['pipeline'] = pipeline
        pipeline = resolved_spec['pipeline']

        # Resolve View parameters
        for p, value in spec.items():
            if p in resolved_spec:
                continue
            elif p not in view_type.param:
                resolved_spec[p] = value
                continue
            parameter = view_type.param[p]
            resolver = f'_resolve_{p}'
            if hasattr(view_type, resolver):
                value = getattr(view_type, resolver)(value, {'pipeline': pipeline})
            elif is_ref(value):
                refs[p] = value
                value = state.resolve_reference(value)
            if view_type._is_param_function(p):
                if isinstance(value, dict) and 'type' in value:
                    func_spec = dict(value)
                    module_ref = func_spec.pop('type')
                    func = resolve_class_reference(module_ref, param.ParameterizedFunction)
                    value = func.instance(**func_spec)
            if view_type._is_list_param_function(p):
                new_value = value.copy()
                for i, v in enumerate(value):
                    if isinstance(v, dict) and 'type' in v:
                        func_spec = dict(v)
                        module_ref = func_spec.pop('type')
                        func = resolve_class_reference(module_ref, param.ParameterizedFunction)
                        new_value[i] = func.instance(**func_spec)
                value = new_value
            if view_type._is_list_component_key(p):
                value = [View.from_spec(v) for v in value]
            if isinstance(parameter, (param.Selector, param.ObjectSelector)) and parameter.names: # ObjectSelector is deprecated
                try:
                    value = parameter.names.get(value, value)
                except Exception:
                    pass
            resolved_spec[p] = value

        # Resolve download options
        download_spec = spec.pop('download', {})
        if isinstance(download_spec, str):
            *filenames, ext = download_spec.split('.')
            filename = '.'.join(filenames) or None
            download_spec = {'filename': filename, 'format': ext}
        resolved_spec['download'] = Download.from_spec(download_spec)

        view = view_type(refs=refs, **resolved_spec)

        if filters is None and view.pipeline is not None:
            filters = view.pipeline.traverse('filters')
            for pipeline in state.pipelines.values():
                for filt in pipeline.traverse('filters'):
                    if filt not in filters:
                        filters.append(filt)

        # Resolve ParamFilter parameters
        for filt in (filters or []):
            if isinstance(filt, ParamFilter):
                if not isinstance(filt.parameter, str):
                    continue
                name, parameter = filt.parameter.split('.')
                if name == view.name and parameter in view.param:
                    filt.parameter = view.param[parameter]
        return view

    def get_data(self):
        """
        Queries the Source for the specified table applying any
        filters and transformations specified on the View. Unlike
        `get_value` this should be used when multiple return values
        are expected.

        Returns
        -------
        DataFrame
            The queried table after filtering and transformations are
            applied.
        """
        if self._cache is not None:
            return self._cache
        if self.pipeline.data is None:
            self.pipeline._update_data()
        # Views hand the frame straight to hvplot, Tabulator, Perspective, Vega
        # and friends, none of which read anything but pandas, so this is where
        # any other dataframe library is materialized.
        self._cache = data = as_pandas(self.pipeline.data)
        if self.limit is not None:
            data = data.iloc[:self.limit]
        return data.copy()

    def get_value(self, field: str | None = None):
        """
        Queries the Source for the data associated with a particular
        field applying any filters and transformations specified on
        the View. Unlike `get_data` this method returns a single
        scalar value associated with the field and should therefore
        only be used if only a single.

        Parameters
        ----------
        field: str (optional)
            The field from the table to return; if None uses
            field defined on the View.

        Returns
        -------
        object
            A single scalar value representing the current value of
            the queried field.
        """
        data = self.get_data()
        if not len(data) or (field is not None and field not in data.columns):
            return None
        row = data.iloc[-1]
        return row[self.field if field is None else field]

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Exports the full specification to reconstruct this component.

        Parameters
        ----------
        context: Dict[str, Any]
            Context contains the specification of all previously serialized components,
            e.g. to allow resolving of references.

        Returns
        -------
        Declarative specification of this component.
        """
        spec = super().to_spec(context)
        spec.update(self.kwargs)
        if context is None:
            return spec
        for name, pipeline in context.get('pipelines', {}).items():
            if spec.get('pipeline') == pipeline:
                spec['pipeline'] = name
                return spec
        if 'pipeline' in spec:
            if 'pipelines' not in context:
                context['pipelines'] = {}
            context['pipelines'][self.pipeline.name] = spec['pipeline']
            spec['pipeline'] = self.pipeline.name
        return spec

    def update(self, *events: param.parameterized.Event, invalidate_cache: bool=True):
        """
        Triggers an update in the View.

        Parameters
        ----------
        events: tuple
            param events that may trigger an update.
        invalidate_cache : bool
            Whether to clear the View's cache.
        """
        if invalidate_cache:
            self._cache = None
        stale = self._update_panel()
        self._initialized = True
        if stale:
            self.param.trigger('rerender')

    @property
    def control_panel(self) -> Param:
        return Param(
            self.param, parameters=self.controls, sizing_mode='stretch_width'
        )

    @property
    def panel(self) -> Viewable:
        if not self._initialized:
            self.update()
        panel = self._panel
        if isinstance(panel, PaneBase):
            if len(panel.layout) == 1 and panel._unpack:
                panel = panel.layout[0]
            else:
                panel = panel.layout
        if self.title:
            title_pane = pn.pane.HTML(
                f'<h3 align="center", style="margin-top: 0; margin-bottom: 0;">{self.title}</h3>',
                sizing_mode="stretch_width"
            )
        if self.download and self.title:
            download_pane = pn.panel(self.download)
            download_pane.sizing_mode = "fixed"
            return pn.Column(
                pn.Row(title_pane, download_pane), panel, sizing_mode=panel.sizing_mode
            )
        elif self.download:
            return pn.Column(self.download, panel, sizing_mode="stretch_both")
        elif self.title:
            return pn.Column(title_pane, panel, sizing_mode=panel.sizing_mode)
        return panel

    ##################################################################
    # Component subclassable API
    ##################################################################

    def get_panel(self) -> Viewable:
        """
        Constructs and returns a Panel object which will represent a
        view of the queried table.

        Returns
        -------
        panel.Viewable
            A Panel Viewable object representing a current
            representation of the queried table.
        """
        return pn.panel(self.get_data())

    def _get_params(self) -> dict[str, Any] | None:
        """
        Returns a dictionary of parameter values that will update the
        parameters on the existing _panel object inplace.  If not
        implemented each update will re-render the entire object by
        calling get_panel and replacing the existing object.
        """
        return None

    def _stream(self):
        """
        Streams new data to the existing _panel object. Will only
        be called if streaming is enabled.
        """
        raise NotImplementedError('View does not implement streaming.')

    def _cleanup(self):
        """
        Implements any cleanup that has to be performed when the View
        is updated.
        """


class Panel(View):
    """
    `Panel` views provide a way to declaratively wrap a Panel component.

    The `Panel` View is a very general purpose view that allows
    expressing arbitrary Panel objects as a specification. The Panel
    specification may be arbitrarily nested making it possible to
    specify entire layouts.  Additionally the Panel specification also
    supports references, including standard source and variable
    references and a custom `$data` reference that inserts the current
    data of the `View`.

    ```
    type: panel
      spec:
       type: panel.layout.Column
       objects:
         - type: pn.pane.Markdown
           object: '# My custom title'
         - type: pn.pane.DataFrame
           object: $data
    ```
    """

    object = Child()

    view_type: ClassVar[str] = 'panel'

    _allows_refs: ClassVar[bool] = False
    _requires_source: ClassVar[bool] = False

    @classmethod
    def _resolve_object(cls, spec, objects=None, unresolved=None, depth=0):
        obj_type = Viewable if depth == 0 else None
        return cls._materialize_object(spec, objects, unresolved, depth, obj_type)

    @classmethod
    def from_spec(
        cls, spec: dict[str, Any] | str, source=None, filters=None, pipeline=None
    ) -> View:
        if isinstance(spec, dict) and 'spec' in spec:
            spec['object'] = spec.pop('spec')
        return super().from_spec(spec, source=source, filters=filters, pipeline=pipeline)

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context)
        spec['object'] = self._serialize_parameterized(self.object)
        return spec

    def get_panel(self):
        if self.pipeline is not None:
            self._object_data_id = id(self.pipeline.data)
        return self.object


class HoloViews(View):
    """
    `HoloViews` renders the data as a HoloViews plot.
    """

    object = param.Parameter()

    streaming = param.Boolean(default=False, doc="""
        Whether to stream new data to the plot or rerender the plot.""")

    view_type = 'holoviews'

    _allows_refs: ClassVar[bool] = False
    _requires_source: ClassVar[bool] = False
    _panel_type = pn.pane.HoloViews

    def __init__(self, **params):
        super().__init__(**params)
        self._data_stream = Pipe()

    @classmethod
    def _resolve_object(cls, spec, objects=None, unresolved=None, depth=0):
        return cls._materialize_object(spec, objects, unresolved, depth)

    def _rematerialize(self):
        spec = self._serialize_parameterized(self.object)
        return self._resolve_object(spec, {'pipeline': self.pipeline})

    def _get_params(self) -> dict[str, Any]:
        return dict(object=self._rematerialize())

    def _stream(self):
        if self.streaming:
            self._data_stream.send(self.pipeline.data)
        else:
            raise NotImplementedError('Streaming is disabled.')

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context)
        obj_spec = self._serialize_parameterized(self.object)
        if obj_spec['type'] == 'panel.pane.holoviews.HoloViews':
            obj_spec = obj_spec['object']
        spec['object'] = obj_spec
        spec['streaming'] = self.streaming
        return spec

    @classmethod
    def from_spec(
        cls, spec: dict[str, Any] | str, source=None, filters=None, pipeline=None
    ) -> View:
        if isinstance(spec, dict) and 'spec' in spec:
            spec['object'] = spec.pop('spec')
        return super().from_spec(spec, source=source, filters=filters, pipeline=pipeline)

    def get_panel(self):
        # If there is a pipeline we keep track of the data id on initialization
        # ensuring that we can track which hv.Datasets should be updated with
        # the new data even though the pipeline.data has changed.
        if self.streaming:
            self._data_stream.send(self.pipeline.data)
            return self._panel_type(self._rematerialize())
        elif self.pipeline is not None:
            self._object_data_id = id(self.pipeline.data)
        return self._panel_type(self.object)


class StringView(View):
    """
    `StringView` renders the latest value of the field as a HTML string.
    """

    font_size = param.String(default='24pt', doc="""
        The font size of the rendered field value.""")

    view_type: ClassVar[str] = 'string'

    _panel_type = pn.pane.HTML

    def get_panel(self) -> pn.pane.HTML:
        return self._panel_type(**self._normalize_params(self._get_params()))

    def _get_params(self) -> dict[str, Any]:
        value = self.get_value()
        params = dict(self.kwargs)
        if value is None:
            params['object'] = 'No info'
        else:
            params['object'] = f'<p style="font-size: {self.font_size}">{value}</p>'
        return params


class IndicatorView(View):
    """
    `IndicatorView` renders the latest field value as a Panel `Indicator`.
    """

    indicator = param.Selector(objects=_INDICATORS, doc="""
        The name of the panel Indicator type.""")

    label = param.String(doc="""
        A custom label to use for the Indicator.""")

    view_type = 'indicator'

    def __init__(self, **params):
        if 'indicator' in params and isinstance(params['indicator'], str):
            params['indicator'] = _INDICATORS[params['indicator']]
        super().__init__(**params)
        name = params.get('label', params.get('field', ''))
        self.kwargs['label'] = name

    @property
    def _panel_type(self):
        return self.indicator

    def get_panel(self):
        return self.indicator(**self._normalize_params(self._get_params()))

    def _get_params(self) -> dict[str, Any]:
        params = dict(self.kwargs)
        if 'data' in self.indicator.param:
            params['data'] = self.get_data()
        else:
            value = self.get_value()
            if (not isinstance(value, type(None) | str) and np.isnan(value)):
                value = None
            params['value'] = value
        return params


class hvPlotBaseView(View):

    kind = param.Selector(
        default=None, doc="The kind of plot, e.g. 'scatter' or 'line'.",
        objects=HVPLOT_KINDS
    )

    x = param.Selector(doc="The column to render on the x-axis.")

    y = param.Selector(doc="The column to render on the y-axis.")

    aggregator = param.Selector(default=None, objects=AGGREGATORS, doc="""
        How datashader reduces the rows landing in one pixel, e.g. 'mean' to
        shade by an average rather than a row count. Only meaningful with
        datashade or rasterize; all but 'count' and 'any' reduce a value
        column, which is named with `color`.""")

    by = param.ListSelector(doc="The column(s) to facet the plot by.")

    cmap = param.ClassSelector(default=None, class_=(str, list, dict), doc="""
        Colorcet colormap for a continuous colour: 'kbc_r' for a magnitude
        such as a count or a rainfall total, 'fire' for heat or intensity,
        'coolwarm' for a signed value centred on zero such as an anomaly or a
        change, 'colorwheel' for a cyclic one such as a wind direction or an
        hour of day. Leave unset for hvPlot's default. A list of colours
        or a {category: colour} mapping is passed to hvPlot as it is.""")

    color_key = param.Dict(default=None, doc="""
        Mapping of the values in `by` to explicit colors, e.g.
        {'Irish': '#e41a1c', 'Italian': '#377eb8'}. Only meaningful with
        datashade; without it datashader picks a categorical palette.""")

    datashade = param.Boolean(default=False, doc="""
        Aggregate the data server-side with datashader and send an image
        instead of one glyph per row. Combined with `by` this blends the
        categories present in each pixel, rather than overplotting them.""")

    dynspread = param.Boolean(default=False, doc="""
        Grow isolated points so sparse regions stay visible after
        datashading. Has no effect unless datashade is enabled.""")

    groupby = param.ListSelector(doc="The column(s) to group by.")

    z = param.Selector(doc="""
        Column of z-values for gridded plot kinds (image, quadmesh, heatmap, contourf),
        or the column points and map shapes are coloured by. Internally mapped to
        hvPlot's C= for kind='heatmap', c= for points and geometry and z= for other
        kinds.""")

    geo = param.Boolean(
        default=False, doc="Toggle True if the plot is on a geographic map."
    )

    tiles = param.Parameter(default=None, doc="""
        Basemap tiles under a geographic plot (geo=True), e.g. True or
        'OSM'. Needs geoviews; without it the plot has no basemap.""")

    _field_params = ['x', 'y', 'by', 'groupby', 'z']

    __abstract = True

    def __init__(self, **params):
        if 'dask' in sys.modules:
            try:
                # Deferred: registers hvPlot's dask accessor, and dask is optional.
                import hvplot.dask  # type: ignore  # noqa: F401
            except Exception:
                pass
        for key in ('by', 'groupby'):
            if key in params:
                params[key] = self._as_column_list(params[key])
        if params.get("geo") and params.get("kind") in (None, "scatter"):
            params["kind"] = "points"
        super().__init__(**params)

    @staticmethod
    def _as_column_list(value):
        """Accept a bare column name wherever a list of them is expected."""
        return [value] if isinstance(value, str) else value

    @classmethod
    def _validate_by(cls, value, spec, context):
        # Spec validation runs before __init__, so without this a spec saying
        # `by: family` is rejected by the ListSelector before the coercion
        # above ever gets to see it.
        return cls._as_column_list(value)

    @classmethod
    def _validate_groupby(cls, value, spec, context):
        return cls._as_column_list(value)

    @classproperty
    def _valid_keys_(cls):
        return None

    def _complete_color_key(self, df):
        """Fill in a partial ``color_key`` from the categorical palette.

        Not named ``_resolve_color_key``: from_spec treats ``_resolve_<param>``
        as a spec resolver and would call this with the raw spec value.

        Datashader needs a color for every category present, but naming the few
        that matter and leaving the rest is the natural way to ask for one, so
        the remainder are filled in rather than raising.
        """
        if self.color_key is None or not self.by or not isinstance(df, pd.DataFrame):
            return self.color_key
        column = df[self.by[0]]
        categories = list(
            column.cat.categories if isinstance(column.dtype, pd.CategoricalDtype)
            else pd.unique(column)
        )
        missing = [c for c in categories if c not in self.color_key]
        if not missing:
            return self.color_key
        # glasbey_hv carries 256 distinct hues; a Category palette repeats
        # after 10 or 20 and would hand two categories the same color.
        chosen = set(self.color_key.values())
        spare = [c for c in process_cmap('glasbey_hv', categorical=True) if c not in chosen]
        return dict(self.color_key, **dict(zip(missing, spare, strict=False)))

    def _check_aggregator(self, plot_kwargs) -> None:
        """Refuse an aggregator that has nothing to reduce.

        Left to hvPlot this surfaces from inside the datashader operation as
        "Could not determine dimension to apply 'aggregate' operation to",
        which says nothing about the spec that caused it.
        """
        if self.aggregator not in VALUE_AGGREGATORS:
            return
        if not (self.datashade or plot_kwargs.get('rasterize')):
            raise ValueError(
                f"aggregator={self.aggregator!r} only applies when the data is "
                "aggregated server-side; set datashade or rasterize."
            )
        if not (plot_kwargs.get('c') or plot_kwargs.get('color')):
            raise ValueError(
                f"aggregator={self.aggregator!r} reduces a value column, so one "
                "must be named with color; use 'count' or 'any' to reduce rows."
            )

    def get_data(self):
        # Every hvPlot kind can reach datashader, through rasterize/datashade
        # or an operation, and datashader rejects the pandas nullable dtypes
        # the pipeline now preserves. Plots take the numpy widening instead;
        # tables and downloads keep the nullable columns.
        return widen_nullable(super().get_data())

    @staticmethod
    def _as_categorical(df, column):
        """Label a bar chart's x values so hvPlot gives the axis factors.

        hvPlot sizes a bar from the smallest gap between neighbouring x values.
        A continuous column aggregated per distinct value leaves gaps far
        smaller than the axis span, and every bar comes out a fraction of a
        pixel wide, so the plot looks empty. Bars are categorical anyway.
        """
        if isinstance(df[column].dtype, pd.CategoricalDtype) or df[column].dtype == object:
            return df
        return df.assign(**{column: df[column].astype(str)})

    def _check_render_size(self, df) -> None:
        """Refuse to render more per-row glyphs than a browser tab can hold.

        Kinds that pivot to a grid or aggregate (``REDUCING_KINDS``) bound their
        output regardless of row count, as does server-side ``rasterize``/
        ``datashade``; every other kind draws one glyph per row and can exhaust
        browser memory on a large frame (e.g. a gridded xarray source expanded
        to millions of long-form rows).
        """
        if not isinstance(df, pd.DataFrame):
            return
        n = len(df)
        if n <= MAX_RENDER_ROWS or self.kind in REDUCING_KINDS:
            return
        if self.datashade or self.kwargs.get('rasterize'):
            return
        raise ValueError(
            f"Cannot render {n:,} rows as kind={self.kind!r}: each row becomes a "
            f"glyph in the browser and would exhaust its memory. Reduce the "
            f"pipeline to at most {MAX_RENDER_ROWS:,} rows (e.g. a SQL LIMIT or "
            f"aggregation), use a gridded/aggregating kind, or set rasterize=True."
        )

    def _source_dataset(self):
        """The compact gridded ``xarray.Dataset`` from the pipeline's source
        (xarray-sql ``to_dataset``), or None when the source can't produce one."""
        return self.pipeline.get_dataset() if self.pipeline is not None else None


class hvPlotUIView(hvPlotBaseView):
    """
    `hvPlotUIView` displays provides a component for exploring datasets interactively.
    """

    view_type = 'hvplot_ui'

    def _get_args(self, explorer_cls=None, data=None):
        if explorer_cls is None:
            explorer_cls = hvPlotExplorer
        if data is None:
            data = self.get_data()
        # The explorer keeps most options on nested controls (axes, colormapping,
        # geographic, ...), so a param is only forwarded if one of them claims
        # it; anything else is rejected by hvPlotExplorer.__init__.
        controls = (explorer_cls.param, *(
            p.class_.param for p in explorer_cls.param.objects().values()
            if isinstance(p, param.ClassSelector) and issubclass(p.class_, Controls)
        ))
        params = {
            k: v for k, v in self.param.values().items()
            if any(k in control for control in controls)
            and v is not None and k != 'name'
        }
        # hvPlot options such as grid or frame_height have no explorer control
        # either; dropped, so a plot spec opens in the explorer as it is. A
        # keyword hvPlot does not know is kept, so a typo still raises.
        kwargs = {
            k: v for k, v in self.kwargs.items()
            if any(k in control for control in controls) or k not in _HVPLOT_OPTIONS
        }
        # Only completed once a control has claimed it above: hvPlot gained the
        # color_key control after this was written, and forcing the keyword in
        # regardless makes hvPlotExplorer.__init__ reject it outright on an
        # older hvPlot rather than simply coloring from the default palette.
        if 'color_key' in params:
            params['color_key'] = self._complete_color_key(data)
        self._check_aggregator(kwargs)
        return (data,), dict(params, **kwargs)

    def _explored_dataset(self):
        """The gridded Dataset to explore, narrowed to `z` when it names one of
        its variables; otherwise the explorer opens on whichever comes first."""
        gridded = self._source_dataset()
        if gridded is not None and self.z in gridded.data_vars:
            return gridded[[self.z]]
        return gridded

    def __panel__(self):
        panel = self.get_panel()
        def ui(*events):
            gridded = self._explored_dataset()
            panel._data = gridded if gridded is not None else self.get_data()
            panel._plot()
            return panel
        return pn.bind(ui, self.param.rerender)

    def get_panel(self):
        # An xarray-backed pipeline explores the compact gridded Dataset (via
        # to_dataset) with hvPlot's grid explorer, so gridded kinds like image
        # and quadmesh work; tabular data uses the dataframe explorer.
        gridded = self._explored_dataset()
        if gridded is not None:
            # Deferred: registers hvPlot's xarray accessor, and xarray is optional.
            import hvplot.xarray  # type: ignore  # noqa: F401
            args, kwargs = self._get_args(hvGridExplorer, gridded)
            return hvGridExplorer(*args, **kwargs)
        args, kwargs = self._get_args()
        self._check_render_size(args[0])
        return hvDataFrameExplorer(*args, **kwargs)


class hvPlotView(hvPlotBaseView):
    """
    `hvPlotView` renders the queried data as a bokeh plot generated with hvPlot.

    hvPlot allows for a concise but powerful declaration of a plot via
    its simple API.
    """

    operations = param.List(item_type=param.ParameterizedFunction, doc="""
        Operations to apply to HoloViews plot.""")

    opts = param.Dict(default={}, doc="HoloViews options to apply on the plot.")

    streaming = param.Boolean(default=False, doc="""
        Whether to stream new data to the plot or rerender the plot.""")

    selection_expr = param.Parameter(doc="""
        A selection expression caputirng the current selection applied
        on the plot.""")

    size = param.Selector(doc="""
        Column that sizes points, e.g. the population of each place.
        Scaled to 4 to 24 pixels.""")

    view_type = 'hvplot'

    _field_params = hvPlotBaseView._field_params + ['size']

    _ignore_kwargs = ['tables']

    _panel_type = pn.pane.HoloViews

    _supports_selections = True

    def __init__(self, **params):
        self._data_stream = None
        self._linked_objs = []
        super().__init__(**params)

    def _gridded_index(self) -> list[str]:
        """Columns that index the pivoted grid: any groupby axes (e.g. time)
        that hvPlot pages through a widget, then the y/x grid axes."""
        return [*(self.groupby or []), self.y, self.x]

    def _gridded_pivot_blocker(self, df) -> str | None:
        """Return None if df can be pivoted to a grid, else a human-readable reason."""
        if try_import_xarray() is None:
            return "xarray is not installed"
        if not (self.x and self.y and self.z):
            return "x, y, and z must all be set for gridded plot kinds"
        index = self._gridded_index()
        missing = {*index, self.z} - set(df.columns)
        if missing:
            return f"missing required column(s): {sorted(missing)}"
        if df.duplicated(subset=index).any():
            return f"duplicate {tuple(index)} rows prevent pivot to a grid"
        n_cells = 1
        for col in index:
            n_cells *= df[col].nunique()
        if n_cells > GRIDDED_MAX_CELLS:
            return (
                f"pivoted grid would have {n_cells:,} cells, exceeding the "
                f"{GRIDDED_MAX_CELLS:,} safety cap"
            )
        return None

    def _to_gridded(self, df):
        """Pivot a long-form DataFrame to an xarray DataArray for hvPlot's
        quadmesh/image/contourf kinds.

        The y/x columns form the 2D grid; any ``groupby`` columns become extra
        axes hvPlot pages through with a widget. Returns the input unchanged if
        it is already an xarray object or if the pivot is blocked (see
        ``_gridded_pivot_blocker``); callers that require gridded data should
        check the blocker themselves and raise.
        """
        if isinstance(df, pd.DataFrame) and self._gridded_pivot_blocker(df) is not None:
            return df
        # Reached only when xarray is available (an xarray object passed
        # through, or a pivotable DataFrame). Register hvPlot's xarray accessor
        # so .hvplot works on the returned xarray object.
        import hvplot.xarray  # type: ignore  # noqa: F401
        if not isinstance(df, pd.DataFrame):
            return df
        return df.set_index(self._gridded_index())[self.z].to_xarray()

    def _gridded_plot_source(self, df):
        """Object to hand hvPlot for a gridded kind: a compact xarray Dataset
        straight from the source (xarray-sql ``to_dataset``) when available,
        else the long-form frame pivoted to xarray."""
        gridded = self._source_dataset()
        if gridded is not None:
            # Deferred: registers hvPlot's xarray accessor, and xarray is optional.
            import hvplot.xarray  # type: ignore  # noqa: F401
            return gridded
        if isinstance(df, pd.DataFrame):
            blocker = self._gridded_pivot_blocker(df)
            if blocker is not None:
                raise ValueError(
                    f"Cannot render kind={self.kind!r} from this pipeline: "
                    f"{blocker}. Either provide xarray-backed data, switch "
                    f"to a tabular kind (e.g. 'heatmap' for ordinal axes), "
                    f"or fix the spec."
                )
        return self._to_gridded(df)

    def get_plot(self, df):
        self._check_render_size(df)
        # A spec can name a column the frame does not carry, e.g. when the query
        # meant to create it failed. hvPlot only finds out while drawing, where
        # it raises a bare KeyError and nothing renders at all, so an axis with
        # nothing behind it is dropped and hvPlot infers one instead. A gridded
        # source arrives as an xarray Dataset whose axes are dims rather than
        # columns, and _gridded_plot_source already checks those.
        known = set(df.columns) if isinstance(df, pd.DataFrame) else None

        def keep(name):
            return known is None or name in known

        x = self.x if keep(self.x) else None
        y = self.y if keep(self.y) else None
        z = self.z if keep(self.z) else None
        size = self.size if keep(self.size) else None
        by = [column for column in self.by or [] if keep(column)]
        groupby = [column for column in self.groupby or [] if keep(column)]
        processed = {}
        for k, v in self.kwargs.items():
            if k in self._ignore_kwargs:
                continue
            if k.endswith('formatter') and isinstance(v, str) and '%' not in v:
                v = NumeralTickFormatter(format=v)
            processed[k] = v
        if self.streaming:
            processed['stream'] = self._data_stream
        if size is not None:
            # Raw values, e.g. a population, would be sizes in pixels. A
            # constant column has no range to scale over, so it gets one size.
            constant = isinstance(df, pd.DataFrame) and df[size].nunique() <= 1
            processed['s'] = 12 if constant else dim(size).norm() * 20 + 4
        if z is not None:
            # heatmap takes it as C, points are coloured by c
            processed[{'heatmap': 'C', 'points': 'c', 'scatter': 'c'}.get(self.kind, 'z')] = z
        # Params are stripped out of kwargs by View.__init__, so anything hvPlot
        # needs has to be put back explicitly.
        if self.datashade:
            processed['datashade'] = True
        if self.dynspread:
            processed['dynspread'] = True
        if self.color_key is not None:
            processed['color_key'] = self._complete_color_key(df)
        if self.cmap is not None:
            processed['cmap'] = self.cmap
        if self.aggregator is not None:
            self._check_aggregator(processed)
            processed['aggregator'] = self.aggregator

        kind = self.kind
        plot_source = df
        if self.geo:
            # geo=True and tiles need geoviews; without it hvPlot raises, so
            # draw the plot on plain axes rather than not at all
            if importlib.util.find_spec('geoviews') is not None:
                processed['geo'] = True
                tiles = self.tiles
                # A spec written as JSON can carry the flag as a string
                if isinstance(tiles, str) and tiles.lower() in ('true', 'false'):
                    tiles = tiles.lower() == 'true'
                if tiles:
                    processed['tiles'] = tiles
            else:
                log.warning("geo=True needs geoviews; drawing %s without a map projection or tiles.", self.name)
                processed.pop('coastline', None)
        if is_geodataframe(df):
            # hvplot infers the geometry kind (polygons/paths/points); just
            # clear a non-geometry default so it isn't forced to scatter/points
            if kind in (None, 'scatter', 'points'):
                kind = None
            if 'z' in processed:
                processed['c'] = processed.pop('z')
        elif kind in GRIDDED_KINDS:
            plot_source = self._gridded_plot_source(df)
        elif kind in BAR_KINDS and x is not None:
            plot_source = self._as_categorical(plot_source, x)

        plot = plot_source.hvplot(
            kind=kind, x=x, y=y, by=by or None, groupby=groupby or None, **processed
        )
        plot = plot.opts(backend_opts=CANVAS_BACKEND)
        if self.operations:
            for operation in self.operations:
                plot = operation(plot)
        plot = plot.opts(**self.opts) if self.opts else plot
        if self.selection_group or 'selection_expr' in self.param.watchers:
            plot = self._link_plot(plot)
        return plot

    def _link_plot(self, plot):
        self._init_link_selections()
        if self._ls is None:
            return plot
        linked_objs = list(self._ls._plot_reset_streams)
        plot = self._ls(plot)
        self._linked_objs += [
            o for o in self._ls._plot_reset_streams if o not in linked_objs
        ]
        return plot

    def _cleanup(self):
        if self._ls is None:
            return
        for obj in self._linked_objs:
            reset = self._ls._plot_reset_streams.pop(obj)
            sel_expr = self._ls._selection_expr_streams.pop(obj)
            self._ls._cross_filter_stream.input_streams.remove(sel_expr)
            sel_expr.clear()
            sel_expr.source = None
            reset.clear()
            reset.source = None
        self._linked_objs = []

    def get_panel(self):
        params = self._get_params()
        for s in ('width', 'height'):
            if f'frame_{s}' in self.kwargs:
                params[s] = self.kwargs[f'frame_{s}']
        return self._panel_type(**params)

    def _get_params(self):
        df = self.get_data()
        if self.streaming:
            self._data_stream = Pipe(data=df)
        return dict(object=self.get_plot(df))

    def update(self, *events, invalidate_cache=True):
        """
        Triggers an update in the View.

        Parameters
        ----------
        events: tuple
            param events that may trigger an update.
        invalidate_cache : bool
            Whether to clear the View's cache.
        """
        # Skip events triggered by a parameter change on this View
        own_parameters = [self.param[p] for p in self.param]
        own_events = events and all(
            isinstance(e.obj, ParamFilter) and
            (e.obj.parameter in own_parameters or
            e.new is self._ls.selection_expr)
            for e in events
        )
        if own_events:
            return
        if invalidate_cache:
            self._cache = None
        if not self.streaming or self._data_stream is None:
            stale = self._update_panel()
            if stale:
                self.param.trigger('rerender')
        else:
            self._data_stream.send(self.get_data())


class hvOverlayView(View):
    """
    `hvOverlayView` allows overlaying a list of layers consisting of
    `hvPlotView` components.
    """

    layers = param.List(item_type=hvPlotView)

    view_type = 'hv_overlay'

    _panel_type = pn.pane.HoloViews

    _requires_source: ClassVar[bool] = False

    _supports_selections = True

    def _get_params(self):
        overlay = Overlay([layer.get_plot(layer.get_data()) for layer in self.layers])
        return dict(object=overlay)

    def get_panel(self):
        params = self._get_params()
        return self._panel_type(**params)


class Table(View):
    """
    `Table` renders data using the powerful Panel `Tabulator` component.

    See https://panel.holoviz.org/reference/widgets/Tabulator.html
    """

    page_size = param.Integer(default=None, doc="""
        Number of rows to render per page, if pagination is enabled.""")

    view_type = 'table'

    _extension = 'tabulator'

    _panel_type = pn.widgets.tables.Tabulator

    def get_panel(self):
        params = self._normalize_params(self._get_params())
        config = {'columnDefaults': {'maxInitialWidth': 300}}
        if 'configuration' in self.kwargs:
            config.update(self.kwargs['configuration'])
        params['configuration'] = config
        return self._panel_type(**params)

    def _get_params(self):
        kwargs = {k: v for k, v in self.kwargs.items() if k != 'configuration'}
        params = dict(
            # geometry columns hold shapely objects Bokeh cannot serialize, so
            # render them as WKT text in the table (see holoviz/panel#8663)
            value=geometry_to_wkt(self.get_data()),
            disabled=True,
            page_size=self.page_size,
            sizing_mode='stretch_width',
            layout='fit_data_stretch',
        )
        params.update(kwargs)
        return params


class DownloadView(View):
    """
    `DownloadView` renders a button that allows downloading data as CSV, Excel, and parquet files.
    """

    filename = param.String(default='data', doc="""
      Filename of the downloaded file.""")

    icon = param.String(default='file-spreadsheet', doc="""
      Icon to show on the button.""")

    format = param.Selector(default=None, objects=DOWNLOAD_FORMATS, doc="""
      The format to download the data in.""")

    kwargs = param.Dict(default={}, doc="""
      Keyword arguments passed to the serialization function, e.g.
      data.to_csv(file_obj, **kwargs).""")

    view_type = 'download'

    _panel_type = FileDownload

    _required_keys = ["format"]

    def __bool__(self) -> bool:
        return True

    @catch_and_notify("Download failed")
    def _table_data(self) -> IO[Any]:
        io: IO[Any]
        if self.format in ('json', 'csv'):
            io = StringIO()
        else:
            io = BytesIO()
        data = self.get_data()
        if self.format == 'csv':
            data.to_csv(io, **self.kwargs)
        elif self.format == 'json':
            data.to_json(io, **self.kwargs)
        elif self.format == 'xlsx':
            data.to_excel(io, **self.kwargs)
        elif self.format == 'parquet':
            data.to_parquet(io, **self.kwargs)
        io.seek(0)
        return io

    def get_panel(self) -> FileDownload:
        return self._panel_type(**self._normalize_params(self._get_params()))

    def _get_params(self) -> dict[str, Any]:
        filename = f'{self.filename}.{self.format}'
        return dict(filename=filename, callback=self._table_data, icon=self.icon, **self.kwargs)


class PerspectiveView(View):
    """
    `PerspectiveView` renders data into a Perspective widget.

    See https://panel.holoviz.org/reference/panes/Perspective.html for more details.
    """

    aggregates = param.Dict(None, allow_None=True, doc="""
        How to aggregate. For example {x: "distinct count"}""")

    columns = param.ListSelector(default=None, allow_None=True, doc="""
        A list of source columns to show as columns. For example ["x", "y"]""")

    computed_columns = param.ListSelector(default=None, allow_None=True, doc="""
        A list of computed columns. For example [""x"+"index""]""")

    column_pivots = param.ListSelector(None, allow_None=True, doc="""
        A list of source columns to pivot by. For example ["x", "y"]""")

    filters = param.List(default=None, allow_None=True, doc="""
        How to filter. For example [["x", "<", 3],["y", "contains", "abc"]]""")

    row_pivots = param.ListSelector(default=None, allow_None=True, doc="""
        A list of source columns to group by. For example ["x", "y"]""")

    selectable = param.Boolean(default=True, allow_None=True, doc="""
        Whether items are selectable.""")

    sort = param.List(default=None, doc="""
        How to sort. For example[["x","desc"]]""")

    plugin = param.Selector(default=_PerspectivePlugin.GRID.value, objects=_PerspectivePlugin.options(), doc="""
        The name of a plugin to display the data. For example hypergrid or d3_xy_scatter.""")

    theme = param.Selector(default='material', objects=_PERSPECTIVE_THEMES, doc="""
        The style of the PerspectiveViewer. For example material-dark""")

    view_type = 'perspective'

    _extension = 'perspective'

    _field_params = ['columns', 'computed_columns', 'column_pivots', 'row_pivots']

    _panel_type = pn.pane.Perspective

    def _get_params(self) -> dict[str, Any]:
        df = self.get_data()
        param_values = dict(self.param.get_param_values())
        params = set(View.param) ^ set(PerspectiveView.param)
        kwargs = dict({p: param_values[p] for p in params}, **self.kwargs)
        return dict(object=df, toggle_config=False, **kwargs)

    def get_panel(self) -> pn.pane.Perspective:
        return self._panel_type(**self._normalize_params(self._get_params()))


class VegaLiteView(View):
    """
    `VegaLite` provides a declarative way to render vega-lite charts.
    """

    spec = param.Dict()

    theme = param.Selector(
        default='auto',
        objects=['auto', 'light', 'dark'] + [
            name for name in pn.pane.Vega.param.theme.objects
            if name not in ('light', 'dark')
        ], doc="""
        The theme to render the chart with. Defaults to 'auto', which follows
        the active Panel theme so the chart adapts to light and dark dashboards
        without baking colors into the exported specification. 'light' uses the
        Vega default theme, 'dark' the Vega dark theme, and any other value is
        passed through to the Vega pane as a named Vega theme.""")

    view_type = 'vegalite'

    _extension = 'vega'

    def __init__(self, **params):
        super().__init__(**params)
        self._doc = pn.state.curdoc
        self._theme_update_scheduled = False
        _VEGA_THEME_VIEWS.add(self)

    def __panel__(self):
        # A View built outside the session learns its document on render.
        if self._doc is None:
            self._doc = pn.state.curdoc
        return super().__panel__()

    def _on_theme_change(self, *events: param.parameterized.Event) -> None:
        if self.theme != 'auto' or not self._initialized:
            return
        curdoc = pn.state.curdoc
        if curdoc is not self._doc:
            # pn.config watchers fire for every session.
            return
        if self._theme_update_scheduled:
            return
        self._theme_update_scheduled = True
        if curdoc is not None:
            # Panel validates config.theme by setting and restoring _theme, so
            # watchers fire before the new value lands. Defer to read it.
            pn.state.execute(self._apply_theme_change, schedule=True)
            return
        try:
            # A notebook has no session but runs an event loop.
            asyncio.get_running_loop().call_soon(self._apply_theme_change)
        except RuntimeError:
            self._apply_theme_change()

    def _apply_theme_change(self) -> None:
        self._theme_update_scheduled = False
        if self.theme == 'auto' and self._initialized:
            self.update(invalidate_cache=False)

    @classmethod
    def _declares_own_data(cls, node: Any) -> bool:
        """Whether the spec supplies its own data (a url or inline values) anywhere.

        A layered choropleth carries the boundary url on each layer rather than at
        the top level, so looking only at ``spec['data']`` would miss it, inject
        the table as primary data, and leave the lookup's named dataset
        unregistered -- which renders the boundaries with every value null.
        """
        if isinstance(node, list):
            return any(cls._declares_own_data(item) for item in node)
        if not isinstance(node, dict):
            return False
        data = node.get("data")
        if isinstance(data, dict) and ("url" in data or "inline" in data):
            return True
        return any(cls._declares_own_data(value) for value in node.values())

    @classmethod
    def _retarget_lookup_datasets(cls, node: Any, known: set[str], table: str) -> None:
        """
        Point every ``lookup`` transform at a dataset that actually exists, in place.

        A choropleth joins the table onto map outlines, so the table travels as a
        named dataset and the lookup has to name it exactly. Nothing validates
        that name: Vega-Lite's schema only checks structure, so a spec naming a
        dataset that was never registered passes every server-side check and then
        renders an empty canvas with no error at all. Only one table is ever
        registered per view, so an unresolvable name has exactly one correct value.

        Lookups carrying their own ``values`` or ``url`` are self-contained and
        left alone; only a dangling ``name`` is repointed.
        """
        if isinstance(node, list):
            for item in node:
                cls._retarget_lookup_datasets(item, known, table)
            return
        if not isinstance(node, dict):
            return

        source = node.get("from") if "lookup" in node else None
        data = source.get("data") if isinstance(source, dict) else None
        if (
            isinstance(data, dict) and not {"values", "url"} & data.keys()
            and data.get("name") not in known
        ):
            data["name"] = table

        for value in node.values():
            cls._retarget_lookup_datasets(value, known, table)

    @classmethod
    def _drop_dangling_view_data(cls, node: Any, known: set[str]) -> None:
        """
        Drop, in place, data on a layer or concatenated view that only names a
        dataset nobody registered, so the view inherits the table's data.

        A model sometimes gives the table a name of its own on a layer, e.g.
        ``{"name": "avg_mass_by_species"}``. Vega-Lite accepts it and then
        draws an empty chart with no error.
        """
        if not isinstance(node, dict):
            return
        for key in ("layer", "concat", "hconcat", "vconcat"):
            for view in node.get(key) or []:
                if not isinstance(view, dict):
                    continue
                data = view.get("data")
                if isinstance(data, dict) and data.keys() <= {"name", "format"} and data.get("name") not in known:
                    del view["data"]
                cls._drop_dangling_view_data(view, known)

    def _coerce_temporal(self, spec: Any, df: pd.DataFrame) -> Any:
        """
        Recursively walk the spec. If an encoding channel references a field that
        contains datetimes (or strings that cleanly parse as datetimes), force
        its type to 'temporal' to preserve chronological ordering.
        Returns a new spec if changes were made, otherwise returns the original.
        """
        if isinstance(spec, dict):
            new_spec = None
            if isinstance(spec.get("encoding"), dict):
                for _channel, config in spec["encoding"].items():
                    if not isinstance(config, dict) or "field" not in config:
                        continue

                    field = config["field"]
                    if field not in df.columns:
                        continue

                    series = df[field]
                    is_dt = pd.api.types.is_datetime64_any_dtype(series)

                    if not is_dt and (pd.api.types.is_string_dtype(series) or series.dtype.name == 'category'):
                        first_valid = series.dropna()
                        if not first_valid.empty:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                try:
                                    pd.to_datetime(first_valid, errors='raise')
                                    is_dt = True
                                except (ValueError, TypeError):
                                    pass

                    if is_dt and config.get("type") != "temporal":
                        if new_spec is None:
                            new_spec = dict(spec)
                            new_spec["encoding"] = dict(spec["encoding"])
                        new_config = dict(config)
                        new_config["type"] = "temporal"
                        new_spec["encoding"][_channel] = new_config

            for key, value in spec.items():
                if key == "encoding" and new_spec is not None and "encoding" in new_spec:
                    continue
                coerced_value = self._coerce_temporal(value, df)
                if coerced_value is not value:
                    if new_spec is None:
                        new_spec = dict(spec)
                    new_spec[key] = coerced_value
            return new_spec if new_spec is not None else spec

        elif isinstance(spec, list):
            new_list = None
            for i, item in enumerate(spec):
                coerced_item = self._coerce_temporal(item, df)
                if coerced_item is not item:
                    if new_list is None:
                        new_list = list(spec)
                    new_list[i] = coerced_item
            return new_list if new_list is not None else spec

        return spec

    @classmethod
    def _escape_field_names(cls, spec: Any, columns: set[str]) -> Any:
        """
        Escape dots and brackets in fields that name a column, since Vega-Lite
        otherwise reads "nino3.4_anom" as the nested path nino3 -> 4_anom.
        """
        if isinstance(spec, list):
            return [cls._escape_field_names(item, columns) for item in spec]
        if not isinstance(spec, dict):
            return spec
        spec = {key: cls._escape_field_names(value, columns) for key, value in spec.items()}
        for key, value in spec.items():
            if key == "field" and isinstance(value, str):
                spec[key] = cls._escape_field(value, columns)
            elif key in ("fold", "groupby", "fields") and isinstance(value, list):
                spec[key] = [cls._escape_field(item, columns) for item in value]
        return spec

    @staticmethod
    def _escape_field(field: Any, columns: set[str]) -> Any:
        if isinstance(field, str) and field in columns:
            return re.sub(r"([.\[\]])", r"\\\1", field)
        return field

    @staticmethod
    def _detect_theme() -> str:
        # A served dashboard sets its theme on the template, not on pn.config.
        if pn.config.theme == 'dark':
            return 'dark'
        curdoc = pn.state.curdoc
        template = pn.state._templates.get(curdoc) if curdoc else pn.state._template
        return 'dark' if template and issubclass(template.theme, DarkTheme) else 'light'

    def _pane_theme(self) -> str | None:
        theme = self._detect_theme() if self.theme == 'auto' else self.theme
        return None if theme == 'light' else theme

    @staticmethod
    def _apply_text_default(spec: dict, theme: str | None) -> dict:
        """Vega's dark theme leaves text marks black, so default them to white
        at render time, keeping the color out of the spec and its exports."""
        config = spec.get('config') or {}
        text = config.get('text') or {}
        if theme != 'dark' or 'color' in text or 'fill' in text:
            return spec
        return dict(spec, config=dict(config, text=dict(text, color='#ffffff')))

    def _get_params(self) -> dict[str, Any]:
        df = self.get_data()
        spec_data = self.spec.get('data', {})
        spec = dict(self.spec)

        if "$schema" not in spec:
            spec["$schema"] = "https://vega.github.io/schema/vega-lite/v5.json"

        spec = self._coerce_temporal(spec, df)
        spec = self._escape_field_names(spec, set(df.columns))

        if self._declares_own_data(spec):
            # The spec brings its own data (e.g. map boundaries), so the pipeline
            # travels as a named dataset for lookups to join against rather than
            # replacing it.
            # Copied rather than mutated in place: self.spec is reused across
            # renders, and growing its datasets dict would leak frames.
            datasets = dict(self.spec.get('datasets', {}))
            datasets[self.pipeline.table] = geometry_to_wkt(df)
            spec = copy.deepcopy({k: v for k, v in spec.items() if k != 'datasets'})
            # A lat/lon map's basemap layer brings its own url, but the point layers
            # beside it carry no data and would draw nothing without the table.
            if 'data' not in spec and any('data' not in layer for layer in spec.get('layer', [])):
                spec['data'] = {'name': self.pipeline.table}
            self._retarget_lookup_datasets(spec, set(datasets), self.pipeline.table)
            self._drop_dangling_view_data(spec, set(datasets))
            encoded = dict(spec, datasets=datasets)
        elif is_geodataframe(df):
            # geoshape consumes GeoJSON features, so fields then live under
            # properties, e.g. {"field": "properties.value"}. Panel's Vega pane
            # passes a list of features through untouched, but would turn a
            # FeatureCollection in data.values into columns.
            name = spec_data.get('name', self.pipeline.table)
            features = geometry_to_geojson(df, clockwise=True)['features']
            datasets = dict(self.spec.get('datasets', {}), **{name: features})
            encoded = dict(spec, datasets=datasets, data={**spec_data, 'name': name})
        else:
            self._drop_dangling_view_data(spec, set(spec.get('datasets', {})))
            encoded = dict(spec, data={'values': df, **spec_data})
        # Always set the theme so switching back to light clears a dark theme
        # left on a reused pane. Exports force the light theme regardless of
        # the dashboard the chart is displayed in.
        theme = None if _FORCE_LIGHT_THEME.get() else self._pane_theme()
        encoded = self._apply_text_default(encoded, theme)
        params = dict(object=encoded, **self.kwargs)
        params['theme'] = theme
        return params

    def get_panel(self) -> pn.pane.Vega:
        if self._doc is None:
            self._doc = pn.state.curdoc
        spec = self._normalize_params(self._get_params())
        return pn.pane.Vega(**spec)


class EChartsView(View):
    """
    `EChartsView` renders an Apache ECharts option through Panel's ECharts pane.

    Pipeline rows are injected as an ECharts ``dataset`` whose first row is the
    column names, so the spec refers to fields with ``encode`` and never carries
    the data itself. A spec that already supplies a ``dataset.source`` is left
    as written.

    Dates and timestamps are serialized as ISO strings, and NaN/NaT become
    ``null`` so the option is JSON-safe and ECharts can treat missing values as
    gaps. Clicks report a ``dataIndex`` that maps straight back to a pipeline
    row and is stored on ``selection``.
    """

    spec = param.Dict(default={}, doc="""
        An ECharts option dictionary. Name columns with encode; the pipeline
        fills dataset.source at render time.""")

    renderer = param.Selector(default="canvas", objects=["canvas", "svg"], doc="""
        Whether Panel's ECharts pane draws to canvas or SVG.""")

    theme = param.Selector(default="default", objects=["default", "light", "dark"], doc="""
        Theme passed through to the ECharts pane.""")

    selection = param.Parameter(default=None, doc="""
        The pipeline row corresponding to the last chart click, as a dict, or
        None if nothing has been clicked.""")

    view_type = 'echarts'

    _extension = 'echarts'

    _internal_params: ClassVar[list[str]] = ['name', 'rerender', 'selection']

    _panel_type = pn.pane.ECharts

    @staticmethod
    def _declares_own_dataset(spec: dict[str, Any]) -> bool:
        """Whether the option already carries row data in dataset.source."""
        dataset = spec.get('dataset')
        if isinstance(dataset, list):
            return any(
                isinstance(item, dict) and item.get('source')
                for item in dataset
            )
        return isinstance(dataset, dict) and bool(dataset.get('source'))

    @staticmethod
    def _serialize_cell(value: Any) -> Any:
        """JSON-safe cell: ISO timestamps, null for missing values, Python scalars."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, np.datetime64):
            if np.isnat(value):
                return None
            return pd.Timestamp(value).isoformat()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            if math.isnan(value) or math.isinf(value):
                return None
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    @classmethod
    def _dataset_source(cls, df: pd.DataFrame) -> list[list[Any]]:
        """ECharts dataset.source: header row of column names, then value rows."""
        rows = [
            [cls._serialize_cell(value) for value in row]
            for row in df.itertuples(index=False, name=None)
        ]
        return [list(df.columns), *rows]

    @staticmethod
    def _event_data_index(event: Any) -> int | None:
        payload = getattr(event, 'data', event)
        if not isinstance(payload, dict):
            return None
        index = payload.get('dataIndex')
        if isinstance(index, list):
            index = index[0] if index else None
        if index is None:
            return None
        try:
            return int(index)
        except (TypeError, ValueError):
            return None

    def _on_click(self, event: Any) -> None:
        index = self._event_data_index(event)
        if index is None:
            return
        df = self.get_data()
        if index < 0 or index >= len(df):
            return
        self.selection = df.iloc[index].to_dict()

    def _get_params(self) -> dict[str, Any]:
        df = self.get_data()
        spec = copy.deepcopy(self.spec or {})
        if not self._declares_own_dataset(spec):
            dataset = dict(spec.get('dataset') or {})
            dataset['source'] = self._dataset_source(df)
            spec['dataset'] = dataset
        return dict(
            object=spec, renderer=self.renderer, theme=self.theme, **self.kwargs
        )

    def get_panel(self) -> pn.pane.ECharts:
        pane = self._panel_type(**self._normalize_params(self._get_params()))
        pane.on_event('click', self._on_click)
        return pane


class DeckGLView(View):
    """
    `DeckGLView` renders geographic data as 3D visualizations using deck.gl.

    Supports various layer types including ScatterplotLayer, HexagonLayer,
    ArcLayer, and more for visualizing geospatial data with latitude/longitude
    coordinates.
    """

    spec = param.Dict(doc="""
        The deck.gl JSON specification containing layers, viewState, and mapStyle.""")

    tooltips = param.ClassSelector(class_=(bool, dict), default=True, doc="""
        Whether to enable tooltips on hover. Can be True for auto-generated
        tooltips, False to disable, or a dict specifying tooltip configuration.""")

    view_type = 'deckgl'

    _extension = 'deckgl'

    _panel_type = pn.pane.DeckGL

    @staticmethod
    def _layer_data(df):
        """Serialize data for a deck.gl layer.

        A GeoDataFrame is emitted as a GeoJSON FeatureCollection (which a
        GeoJsonLayer consumes and Bokeh can serialize), since raw shapely
        geometry objects cannot be sent to the browser. Plain frames use the
        usual list-of-records form.
        """
        if is_geodataframe(df):
            return geometry_to_geojson(df)
        return df.to_dict(orient='records')

    def _get_params(self) -> dict[str, Any]:
        df = self.get_data()
        if len(df) > DECKGL_MAX_ROWS:
            raise ValueError(
                f"DeckGLView cannot render {len(df):,} rows; deck.gl serialises "
                f"every row into the browser and would exhaust its memory. "
                f"Reduce the pipeline to at most {DECKGL_MAX_ROWS:,} rows (e.g. via "
                f"a SQL LIMIT, aggregation, or coarser grid) before rendering."
            )
        # Deep copy to avoid modifying self.spec when injecting data
        spec = copy.deepcopy(self.spec)

        # Inject data into layers that do not carry their own
        pending = [layer for layer in spec.get('layers', []) if 'data' not in layer]
        if pending:
            # A GeoJsonLayer draws the geometry in its data. Handed plain records
            # it renders an empty basemap and reports nothing, so the only symptom
            # is a blank map; deck.gl cannot join boundaries by name, which is what
            # a table of place names would need. Checked before serializing, so a
            # rejected spec does not pay to convert the frame first.
            if not is_geodataframe(df) and any(
                layer.get('@@type') == 'GeoJsonLayer' for layer in pending
            ):
                raise ValueError(
                    "A GeoJsonLayer needs geometry to draw, but this table has none. "
                    "Either supply a table with a geometry column, or render place "
                    "names as a Vega-Lite choropleth, which joins boundaries by name."
                )
            data = self._layer_data(df)
            for layer in pending:
                layer['data'] = data

        return dict(object=spec, tooltips=self.tooltips, **self.kwargs)

    def get_panel(self) -> pn.pane.DeckGL:
        return self._panel_type(**self._normalize_params(self._get_params()))


class AltairView(View):
    """
    `AltairView` provides a declarative way to render Altair charts.
    """

    chart = param.Dict(default={}, doc="Keyword argument for Chart.")

    x = param.Selector(doc="The column to render on the x-axis.")

    y = param.Selector(doc="The column to render on the y-axis.")

    marker = param.Selector(default='line', objects=[
        'area', 'bar', 'boxplot', 'circle', 'errorband', 'errorbar',
        'geoshape', 'image', 'line', 'point', 'rect', 'rule', 'square',
        'text', 'tick', 'trail'])

    encode = param.Dict(default={}, doc="Keyword arguments for encode.")

    mark = param.Dict(default={}, doc="Keyword arguments for mark.")

    transform = param.Dict(doc="""
        Keyword arguments for transforms, nested by the type of
        transform, e.g. {'bin': {'as_': 'binned', 'field': 'x'}}.""")

    project = param.Dict(doc="Keyword arguments for project.")

    properties = param.Dict(doc="Keyword arguments for properties.")

    view_type = 'altair'

    _extension = 'vega'

    _panel_type = pn.pane.Vega

    def _transform_encoding(self, encoding: str, value: Any) -> Any:
        import altair as alt  # type: ignore
        if isinstance(value, dict):
            value = dict(value)
            for kw, val in value.items():
                if kw == 'scale':
                    if isinstance(val, list):
                        val = alt.Scale(range=val)
                    else:
                        val = alt.Scale(**val)
                if kw == 'tooltip':
                    val = [alt.Tooltip(**v) for v in val]
                value[kw] = val
            value = getattr(alt, encoding.capitalize())(**value)
        return value

    def _get_params(self) -> dict[str, Any]:
        import altair as alt
        df = self.get_data()
        chart = alt.Chart(df, **self.chart)
        mark = getattr(chart, f'mark_{self.marker}')(**self.mark)
        x = self._transform_encoding('x', self.x)
        y = self._transform_encoding('y', self.y)
        encode = {k: self._transform_encoding(k, v) for k, v in self.encode.items()}
        encoded = mark.encode(x=x, y=y, **encode)
        if self.transform:
            for key, kwargs in self.transform.items():
                encoded = getattr(encoded, f'transform_{key}')(**kwargs)
        if self.project:
            encoded = encoded.project(**self.project)
        if self.properties:
            encoded = encoded.properties(**self.properties)
        return dict(object=encoded, **self.kwargs)

    def get_panel(self) -> pn.pane.Vega:
        return pn.pane.Vega(**self._normalize_params(self._get_params()))


class YdataProfilingView(View):
    """
    A View that renders a ydata_profiling ProfileReport.
    """

    view_type = 'ydata_profiling'

    _panel_type = pn.pane.HTML

    def _get_params(self) -> dict[str, Any]:
        df = self.get_data()
        return dict(df=df, **self.kwargs)

    def get_panel(self) -> pn.pane.HTML:
        from ydata_profiling import ProfileReport
        report_html = ProfileReport(**self._get_params()).html

        escaped_html = html.escape(report_html)
        iframe = f"""
        <iframe srcdoc="{escaped_html}" width="100%" height="100%" frameborder="0" marginheight="0" marginwidth="0">
        </iframe>
        """
        ydata_pane = self._panel_type(iframe, min_height=700, sizing_mode="stretch_both")
        download_button = HtmlPdfDownloadButton(value=report_html, align="end")
        return pn.Column(download_button, ydata_pane)


class GraphicWalker(View):
    """
    Renders the data using the GraphicWalker panel extension.
    """

    ignore_limit = param.Boolean(default=False, doc="""
        Ignore any SQLLimit transform defined on the input pipeline.""")

    kernel_computation = param.Boolean(
        default=False,
        doc="""If True the computations will take place on the server or in the Jupyter kernel
        instead of the client to scale to larger datasets. Default is False. In Pyodide this will
        always be set to False. The 'chart' renderer will only work with client side rendering.""",
    )

    renderer = param.Selector(
        default="profiler",
        objects=["explorer", "profiler", "viewer", "chart"],
        doc="""How to display the data. One of 'explorer' (default), 'profiler,
        'viewer' or 'chart'.""",
    )

    tab = param.Selector(
        default="data",
        objects=["data", "vis"],
        doc="""Set the active tab to 'data' or 'vis' (default). Only applicable for the 'explorer' renderer. Not bi-directionally synced with client.""",
    )

    view_type = 'graphic_walker'

    @classproperty
    def _panel_type(cls):
        try:
            # Deferred so the view class still resolves without panel_gwalker,
            # which the core install does not pull in.
            from panel_gwalker import GraphicWalker
        except Exception:
            GraphicWalker = None
        return GraphicWalker

    def _get_params(self) -> dict[str, Any]:
        pipeline = self.pipeline
        if (
            pipeline.source.source_type == 'duckdb' and
            pipeline.pipeline is None and
            not pipeline.transforms and
            not any(t for t in pipeline.sql_transforms if not isinstance(t, SQLLimit) or not self.ignore_limit) and
            not pipeline.filters
        ):
            sql = pipeline.source.get_sql_expr(pipeline.table)
            data = pipeline.source._connection.query(sql)
        else:
            data = self.get_data()
        return dict(
            object=data, tab=self.tab, renderer=self.renderer,
            kernel_computation=self.kernel_computation,
            **self.kwargs
        )

    def get_panel(self):
        return self._panel_type(**self._normalize_params(self._get_params()))

__all__ = [name for name, obj in locals().items() if isinstance(obj, type) and issubclass(obj, View)] + ["Download"]
