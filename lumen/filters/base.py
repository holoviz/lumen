"""
The Filter components supply query parameters used to filter the
tables returned by a Source.
"""
from __future__ import annotations

from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import panel as pn
import param  # type: ignore

from panel.ui import (
    AutocompleteInput, Column, Select, StaticText,
)
from panel.util import classproperty
from panel.widgets.base import WidgetBase

from ..base import MultiTypeComponent
from ..schema import JSONSchema
from ..state import state
from ..util import resolve_module_reference
from ..validation import ValidationError

if TYPE_CHECKING:
    from panel.viewable import Viewable
    from panel.widgets import Widget


class Filter(MultiTypeComponent):
    """
    `Filter` components supply the filter values used by `Source` components to query data. .
    """

    field = param.String(doc="The field being filtered.")

    label = param.String(doc="A label for the Filter.")

    schema = param.Dict(doc="""
        The JSON schema provided by the Source declaring information
        about the data to be filtered.""")

    shared = param.Boolean(default=False, doc="""
        Whether the filter is shared across all layouts.""")

    sync_with_url = param.Boolean(default=True, doc="""
        Whether to sync the filter state with the URL parameters.""")

    table = param.String(default=None, doc="""
        The table being filtered. If None applies to all tables.""")

    value = param.Parameter(doc="The current filter value.")

    filter_type: ClassVar[str | None] = None

    __abstract = True

    # Specification configuration
    _internal_params: ClassVar[list[str]] = ['name', 'schema']
    _requires_field: ClassVar[bool] = True
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    def __init__(self, **params):
        super().__init__(**params)
        self._setup_sync()

    def _setup_sync(self):
        if self._sync_with_url:
            pn.state.location.sync(self, {'value': self.field}, on_error=self._url_sync_error)

    @property
    def _sync_with_url(self) -> bool:
        return bool(state.config and state.config.sync_with_url and self.sync_with_url and pn.state.location)

    @classproperty
    def _required_keys(cls) -> list[str | tuple[str, ...]]:  # type: ignore
        return ['field'] if cls._requires_field else []

    def _url_sync_error(self, values: dict[str, Any]):
        """
        Called when URL syncing errors.
        """

    ##################################################################
    # Public API
    ##################################################################

    @classmethod
    def from_spec( # type: ignore
        cls, spec: dict[str, Any] | str, source_schema: dict[str, dict[str, Any]],
        source_filters: dict[str, Filter] | None = None
    ) -> Filter:
        """
        Resolves a Filter specification given the schema of the Source
        (and optionally the table) it will be filtering on.

        Parameters
        ----------
        spec: dict or str
            Specification declared as a dictionary of parameter values.
        source_schema: dict
            A dictionary containing the JSON schema of the Source to
            be filtered on.
        source_filters: dict
            A dictionary of filters associated with the Source

        Returns
        -------
        The resolved Filter object.
        """
        if isinstance(spec, str):
            if source_filters is None:
                raise ValueError(f"Filter spec {spec!r} could not be resolved "
                                 "because source has not declared filters.")
            elif spec not in source_filters:
                raise ValueError(f"Filter spec {spec!r} could not be resolved, "
                                 f"available filters on the source include {list(source_filters)}.")
            return source_filters[spec]
        spec = dict(spec)
        filter_type = Filter._get_type(spec.pop('type', None))
        if not filter_type._requires_field:
            return filter_type(**spec)
        elif 'field' not in spec:
            raise ValueError('Filter specification must declare field to filter on.')
        field = spec['field']
        if 'label' not in spec:
            spec['label'] = field.title()
        table = spec.get('table')
        schema = None
        fields = []
        for key, table_schema in source_schema.items():
            if table is not None and key != table:
                continue
            schema = table_schema.get(field)
            fields.extend(list(table_schema))
            if schema is not None:
                break
        if not schema:
            raise ValueError(
                f"Source did not declare a schema for {field!r} filter. "
                f"Available fields include: {fields!r}."
            )
        return filter_type(schema={field: schema}, **spec)

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context=context)
        if spec.get('label', '').lower() == spec.get('field'):
            del spec['label']
        return spec

    @property
    def panel(self) -> Viewable | None:
        """
        Returns
        -------
        panel.Viewable or None
            A Panel Viewable object representing the filter.
        """
        return None

    @property
    def query(self) -> Any:
        """
        Returns
        -------
        object
            The current filter query which will be used by the
            Source to filter the data.
        """

    @classmethod
    def validate(
        cls, spec: dict[str, Any] | str, context: dict[str, Any] | None = None
    ) -> dict[str, Any] | str:
        if isinstance(spec, str):
            return spec
        return super().validate(spec, context)


class ConstantFilter(Filter):
    """
    The ConstantFilter allows requesting a constant value from the
    Source.
    """

    filter_type: ClassVar[str] = 'constant'

    @property
    def query(self) -> Any:
        query = self.value
        field_type = (self.schema or {}).get(self.field, {}).get('type', None)
        if field_type == 'number' and isinstance(query, list) and len(query) == 2:
            return tuple(query)
        return query

    @property
    def panel(self) -> None:
        return None


class BaseWidgetFilter(Filter):

    default = param.Parameter(doc="""
        The default value to use on the widget.""")

    disabled = param.Boolean(default=False, doc="""
        Whether the filter should be disabled.""")

    throttled = param.Boolean(default=True, doc="""
       If the widget has a value_throttled parameter use that instead,
       ensuring that no intermediate events are generated, e.g. when
       dragging a slider.""")

    visible = param.Boolean(default=True, doc="""
        Whether the filter should be visible.""")

    __abstract = True

    def __init__(self, **params):
        super().__init__(**params)
        self.widget = None

    def _setup_sync(self):
        if self._sync_with_url and self.widget is not None:
            pn.state.location.sync(self.widget, {'value': self.field}, on_error=self._url_sync_error)

    def _url_sync_error(self, values):
        value = values['value']
        if value is self.widget.value:
            return
        elif isinstance(self.widget.param.value, param.Tuple):
            self.widget.value = tuple(value)
        else:
            raise ValueError(f'URL syncing failed, value {value!r} could not be applied.')

    @property
    def panel(self) -> Widget:
        widget = self.widget.clone()
        if self.throttled and 'value_throttled' in self.widget.param:
            widget.link(self.widget, value_throttled='value')
            self.widget.link(widget, value='value')
            self.widget.link(widget, visible='visible', disabled='disabled', bidirectional=True)
        else:
            self.widget.link(widget, value='value', visible='visible', disabled='disabled', bidirectional=True)
        return widget


class WidgetFilter(BaseWidgetFilter):
    """
    `WidgetFilter` generates a Widget from the table schema provided by a Source.

    By default the widget type will be inferred from the data and
    depending on whether `multi` value selection is enabled.
    """

    empty_select = param.Boolean(default=True, doc="""
        Add an option to Select widgets to indicate no filtering.""")

    fuzzy_match = param.Boolean(default=True, doc="""
        When True, match non-exact text inputs against categorical options
        using aliases, abbreviations and typo tolerance.""")

    max_options = param.Integer(default=500, doc="""
        Maximum number of options to render.""")

    multi = param.Boolean(default=True, doc="""
        Whether to use a single-value or multi-value selection widget,
        e.g. for a numeric value this could be a regular slider or a
        range slider.""")

    widget = param.ClassSelector(class_=WidgetBase, allow_refs=False, doc="""
        The widget instance. When declared in a specification a full
        module path to a Panel widget class can be provided to override
        the default inferred widget.""")

    filter_type: ClassVar[str] = 'widget'

    _internal_params: ClassVar[list[str]] = ['name', 'schema']

    def __init__(self, **params):
        wtype = params.pop('widget', None)
        self._inferred_widget = wtype is None
        super().__init__(**params)
        self.widget = JSONSchema(
            schema=self.schema, sizing_mode='stretch_width', multi=self.multi,
            widgets={self.field: wtype} if wtype else {}
        )._widgets[self.field]
        if isinstance(self.widget, (Select, pn.widgets.Select)) and self.empty_select:
            if self.widget.options[0] != ' ':
                self.widget.options.insert(0, ' ')
            self.widget.value = ' '
        if 'options' in self.widget.param and len(self.widget.options) > self.max_options:
            options = self.widget.options
            if isinstance(options, dict):
                options = dict(list(options.items())[:self.max_options])
            else:
                options = options[:self.max_options]
            self.param.warning(
                f'Filter {self.label!r} of type {type(self).__name__} was given {len(self.widget.options)} '
                f'options but were limited by max_options={self.max_options}. Check whether a different widget '
                'type would be more sensible or raise the max_options. '
            )
            self.widget.options = options
        self.widget.param.update(
            disabled=self.disabled,
            label=self.label or self.field,
            visible=self.visible
        )
        val = self.value
        if val is not None:
            self.widget.value = val
        elif self.default is not None:
            self.widget.value = self.value = self.default
        self.widget.link(
            self, bidirectional=True, disabled='disabled', label='label', value='value', visible='visible'
        )
        self._setup_sync()

    @classmethod
    def _validate_widget(cls, widget: str, spec: dict[str, Any], context: dict[str, Any]) -> str:
        try:
            resolve_module_reference(widget, WidgetBase)
        except Exception as exc:
            raise ValidationError(
                f'{cls.__name__} could not resolve widget module reference {widget!r}.', spec
            ) from exc
        else:
            return widget

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context=context)
        if self._inferred_widget:
            del spec['widget']
        else:
            wtype = type(spec['widget'])
            spec['widget'] = f'{wtype.__module__}.{wtype.__name__}'
        return spec

    @property
    def query(self) -> Any:
        value = self.widget.value
        if value == ' ' and self.empty_select:
            return None
        if self.field in self.schema and self.multi:
            schema = self.schema[self.field]
            if isinstance(value, tuple) and len(value) == 2:
                low, high = value
                if (low == schema.get('inclusiveMinimum') and
                    high == schema.get('inclusiveMaximum')):
                    return
            elif isinstance(value, list) and schema['type'] == 'enum' and not (set(schema['enum']) - set(value)):
                return
        if not hasattr(self.widget.param.value, 'serialize') or value is None:
            resolved = value
        else:
            resolved = self.widget.param.value.serialize(value)
            if isinstance(resolved, list) and isinstance(self.widget.value, tuple):
                resolved = self.widget.value
        if self.fuzzy_match and self.field in self.schema:
            enum = self.schema[self.field].get('enum')
            if isinstance(enum, list) and enum and all(isinstance(v, str) for v in enum):
                resolved = self._resolve_fuzzy(resolved, enum)
        return resolved

    @staticmethod
    def _resolve_fuzzy(value: Any, enum: list[str]) -> Any:
        from ..documents.value_index import match_value_candidates

        exact = set(enum)
        if isinstance(value, str) and value and value not in exact:
            res = match_value_candidates(value, enum, limit=4)
            return res.best.value if res.best is not None else value
        if isinstance(value, list):
            out = []
            for item in value:
                if isinstance(item, str) and item and item not in exact:
                    res = match_value_candidates(item, enum, limit=4)
                    out.append(res.best.value if res.best is not None else item)
                else:
                    out.append(item)
            return out
        return value


class SemanticFilter(BaseWidgetFilter):
    """
    `SemanticFilter` matches free-text input (abbreviations, aliases, typos)
    against a categorical column's indexed or schema distinct values and shows
    the resolved value to the user.
    """

    matched_note = param.String(default='', doc="""
        Human-readable note describing any fuzzy value resolution.""")

    filter_type: ClassVar[str] = 'semantic'

    _internal_params: ClassVar[list[str]] = ['name', 'schema', 'matched_note']

    def __init__(self, **params):
        self._value_index = params.pop('value_index', None)
        self._source_ref = params.pop('source_ref', None)
        super().__init__(**params)
        options = self._known_values()
        self.widget = AutocompleteInput(
            label=self.label or self.field,
            options=options,
            restrict=False,
            search_strategy='includes',
            case_sensitive=False,
            sizing_mode='stretch_width',
            disabled=self.disabled,
            visible=self.visible,
        )
        self._status = StaticText(value='', visible=False)
        val = self.value
        if val is not None:
            self.widget.value = val
        elif self.default is not None:
            self.widget.value = self.value = self.default
        self.widget.link(
            self, bidirectional=True, disabled='disabled', label='label', value='value', visible='visible'
        )
        self.param.watch(self._update_match_note, 'value')
        self._update_match_note()
        self._setup_sync()

    def _known_values(self) -> list[str]:
        if self._value_index is not None and self._source_ref and self.table:
            entry = self._value_index.get_values(self._source_ref, self.table, self.field)
            if entry is not None:
                return [v for v, _ in entry[0]]
        schema = (self.schema or {}).get(self.field, {})
        enum = schema.get('enum') if isinstance(schema, dict) else None
        return [str(v) for v in enum if v is not None] if isinstance(enum, list) else []

    def _resolve(self, raw: Any) -> tuple[Any, str]:
        if not isinstance(raw, str) or not raw.strip():
            return None, ''
        from ..documents.value_index import match_value_candidates

        if self._value_index is not None and self._source_ref and self.table:
            res = self._value_index.match(self._source_ref, self.table, self.field, raw, limit=4)
        else:
            options = self._known_values()
            res = match_value_candidates(raw, options, limit=4) if options else None
        if res is None:
            return raw, ''
        if res.best is not None:
            if res.best.value != raw:
                return res.best.value, f'Matched {raw!r} to {res.best.value!r} ({res.best.reason})'
            return res.best.value, ''
        if res.matches:
            choices = ', '.join(repr(m.value) for m in res.matches[:3])
            return raw, f'Closest values: {choices}'
        return raw, ''

    def _update_match_note(self, *events) -> None:
        _, note = self._resolve(self.value)
        self.matched_note = note
        self._status.value = note
        self._status.visible = bool(note)

    @property
    def panel(self) -> Viewable:
        widget = super().panel
        return Column(widget, self._status, sizing_mode='stretch_width')

    @property
    def query(self) -> Any:
        resolved, note = self._resolve(self.widget.value)
        self.matched_note = note
        self._status.value = note
        self._status.visible = bool(note)
        return resolved


class ParamFilter(Filter):
    """
    `ParamFilter` reflects the value of a parameter declared on a `View`.

    The `ParamFilter` can be used to implement cross-filtering between
    different views.
    """

    parameter = param.ClassSelector(default=None, class_=(param.Parameter, str), doc="""
        Reference to a Parameter on an existing View.""")

    filter_type: ClassVar[str] = 'param'

    _requires_field: ClassVar[bool] = False

    def __init__(self, **params):
        super().__init__(**params)
        self.param.watch(self._attach_watcher, 'parameter')
        self._attach_watcher()

    def _update_value(self, event: param.parameterized.Event):
        self.value = event.new

    def _attach_watcher(self, *args):
        if isinstance(self.parameter, param.Parameter):
            self.parameter.owner.param.watch(self._update_value, self.parameter.name)


__all__ = [name for name, obj in locals().items() if isinstance(obj, type) and issubclass(obj, Filter)]
