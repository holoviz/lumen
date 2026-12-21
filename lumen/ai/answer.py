"""
Ask a Lumen Source or Pipeline a question from Python and get an Answer.
"""
from __future__ import annotations

import asyncio
import base64
import collections.abc
import dataclasses
import enum
import hashlib
import html
import importlib.util
import inspect
import itertools
import json
import math
import os
import re
import sys
import threading
import time
import types
import typing
import warnings
import weakref

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import wait as wait_for_futures
from contextlib import suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import (
    TYPE_CHECKING, Annotated, Any, Literal, TypeAliasType, get_args,
    get_origin,
)

import hvplot.pandas  # noqa: F401  registers .hvplot, used by answer.map
import nbformat
import pandas as pd
import panel as pn
import param
import sqlglot
import yaml

from panel.config import panel_extension
from panel.io.cache import _generate_hash
from panel.pane.vega import ds_to_records  # Not exported by panel.ui.
from panel.ui import (
    Alert, Button, Card, ChatInterface, CodeEditor, Column, Markdown, Row,
    Vega,
)
from pydantic import TypeAdapter
from sqlglot import exp

from .. import __version__
from ..config import SOURCE_TABLE_SEPARATOR, config
from ..data.utils import format_error
from ..model_identity import model_identity
from ..pipeline import Pipeline
from ..serializers import Serializer
from ..sources import Source
from ..sources.data import input_kinds, joins_grids, read
from ..sources.duckdb import DuckDBSource
from ..sources.xarray_sql import XArraySQLSource
from ..transforms.sql import SQLLimit
from ..util import (
    as_pandas, geometry_to_geojson, in_kernel as _in_kernel, is_geodataframe,
    log,
)
from ..views import VegaLiteView, View, hvPlotView
from ..views.base import GRIDDED_KINDS, hvPlotBaseView, hvPlotUIView
from ._agent_backend import (
    AgentBackend, AgentState, Same, held_policy, identity_level,
    policy_changes, sharing_level,
)
from ._text import (
    code_block, escape_markdown, markdown_pane, text_alert,
)
from .export import (
    _MARKDOWN, format_output, inert_html, inert_markdown, make_md_cell,
    make_preamble,
)
from .models import _check_options, as_model
from .selection import (
    about, ask_box, require_row_sharing, watch_clicks,
)
from .sharing import sharing
from .usage import UsageCollector

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from ..agent.citations import Citation
    from ..agent.headless import TurnStep
    from ..documents import DocumentLibrary
    from ..sources.data import DataT
    from .llm import Llm
    from .report import Report


# HTML off: the answer is LLM output and goes into the notebook's text/html
def _text_markdown(text: str = "", **params):
    """
    A Markdown pane for LLM or data text: formatting is kept, raw HTML shows
    as typed and MathJax is off in the browser too.
    """
    return markdown_pane(text, renderer_options={"html": False}, **params)


def _image_width(width: Any) -> str:
    """The ``width`` attribute for a chart image: only a positive finite number, else none."""
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) or width <= 0:
        return ""
    return f' width="{width:g}"'


def _load_extensions() -> None:
    """
    Load what answer cards need, on first display rather than on import, so
    lumen.ai stays quiet in scripts and in front-ends that never show one.
    Checked per extension: a plain pn.extension() leaves Vega out, and the
    Spec section's editor needs codeeditor.
    """
    missing = [ext for ext in ("vega", "codeeditor") if ext not in panel_extension._loaded_extensions]
    if missing:
        pn.extension(*missing)


step_title_callback: ContextVar[Callable[[str], None] | None] = ContextVar("step_title_callback", default=None)


# Set through configure, and used by every question that does not pass its own
_settings: dict[str, Any] = {
    "llm": None, "max_rows": 1_000_000,
    "cache": os.environ.get("LUMEN_AI_CACHE", "").lower() in ("1", "true", "yes"),
}

# Finished answers by question, data, model and settings, kept for
# configure(cache=True). An entry holds no backend, model, session, source
# or the caller's data: its pipeline and chart are a detached description,
# with its own copy of the rows, which a hit rebuilds on the caller's source.
_answer_cache: OrderedDict[str, Answer] = OrderedDict()
_ANSWER_CACHE_SIZE = 128
# Each cached answer holds its result, so the rows across them are bounded too
_ANSWER_CACHE_ROWS = 2_000_000

_UNSET: Any = object()


def configure(
    *, llm: Llm | Model | str | None = _UNSET, max_rows: int | None = _UNSET,
    share: Literal["sample", "schema", "none"] | None = None, mask_pii: bool | None = None,
    cache: bool | None = None, **options,
) -> dict[str, Any]:
    """
    Set the defaults for ask, aask and chat in this session.

    llm accepts a pydantic-ai model, a "provider:model" string, or a Lumen
    Llm that can be converted to pydantic-ai. A question's own llm= wins.
    None goes back to LUMEN_AI_PROVIDER and LUMEN_AI_MODEL, or the first
    provider with an API key set.

    max_rows caps the rows an answer's data holds (1,000,000 by
    default), as a LIMIT on its query; None lifts the cap.

    share sets what of the data prompts contain: "sample" (values, as
    before), "schema" (structure, no values) or "none" (names and row counts only).
    mask_pii withholds the values of columns that look like personal
    data. Both apply to the chat UI too; see lumen.ai.sharing.

    cache keeps answers in memory, so asking the same question of the same
    data with the same model again returns the answer without LLM calls.
    The question must match character for character, and refreshing the
    source (source.clear_cache()), describe() or a write through a Lumen
    source in this process asks again. A change made to the data any other
    way goes unnoticed until then. Answers from sources whose changes Lumen
    cannot track, e.g. one with cache_data=False, a remote JSON or a database
    other than DuckDB, from a model class other than pydantic-ai's own, or
    whose result cannot be copied, are not reused. LUMEN_AI_CACHE=1 turns it
    on too; clear_cache() empties it.

    Returns the settings now in effect.
    """
    _check_options(options)
    if max_rows is not _UNSET:
        if max_rows is not None and (not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1):
            raise ValueError("max_rows must be a positive integer or None.")
        _settings["max_rows"] = max_rows
    if llm is not _UNSET:
        _settings["llm"] = llm
    if cache is not None:
        _settings["cache"] = cache
    sharing.param.update({k: v for k, v in dict(share=share, mask_pii=mask_pii).items() if v is not None})
    return {**_settings, "mask_pii": sharing.mask_pii, "share": sharing.share}


def _cached_rows() -> int:
    return sum(answer._detached[0].rows for answer in _answer_cache.values() if answer._detached is not None)


def clear_cache() -> None:
    """Forget the answers configure(cache=True) kept."""
    _answer_cache.clear()


_identities: dict[int, int] = {}
_next_identity = itertools.count()


def _identity(obj: Any) -> int | None:
    """
    A number for obj that no other object gets in this process, not even one
    made at the same address once obj is gone; None for an object no weak
    reference can follow, whose address could be reused unnoticed.
    """
    key = id(obj)
    if key not in _identities:
        try:
            weakref.finalize(obj, _identities.pop, key, None)
        except TypeError:
            return None
        _identities[key] = next(_next_identity)
    return _identities[key]


# Generics whose meaning is their arguments, so list[int] written twice is one type
_STRUCTURAL_GENERICS = frozenset({
    list, dict, tuple, set, frozenset, collections.abc.Sequence, collections.abc.Mapping, collections.abc.Set,
})
# int | None and Optional[int] are one type, whose origin differs before Python 3.14
_UNIONS = frozenset({typing.Union, types.UnionType})
_PLAIN = (str, int, float, bool, bytes, type(None))


def _object_key(obj: Any) -> str | None:
    """
    A value of a built-in type by its repr, an enum member by its class's
    identity and its name, anything else by its identity; None when that
    cannot be told. A subclass of a built-in type, e.g. an IntEnum, shares
    its repr with one redefined in a notebook, so it is not keyed by value.
    """
    if type(obj) in _PLAIN:
        return f"{type(obj).__name__}:{obj!r}"
    if isinstance(obj, enum.Enum):
        cls = _object_key(type(obj))
        return None if cls is None else f"{cls}.{obj.name}"
    return None if (token := _identity(obj)) is None else f"{type(obj).__qualname__}#{token}"


def _type_identity(returns: Any, aliases: frozenset[int] = frozenset()) -> str | None:
    """
    The type returns= asks for, with everything that decides how it
    validates. Known structural generics, e.g. list[int] or int | None, and
    type aliases are compared by what they contain, so one written twice is
    the same type. Classes and Annotated metadata such as validators are
    compared by identity: one redefined in a notebook keeps its repr and
    schema but is another type. None when an identity cannot be told, e.g.
    for a validator no weak reference can follow, so the answer is not reused.
    """
    origin, args = get_origin(returns), get_args(returns)
    if isinstance(alias := returns if origin is None else origin, TypeAliasType):
        if id(alias) in aliases:
            # A recursive alias
            return None
        value = _type_identity(alias.__value__, aliases | {id(alias)})
        if origin is None:
            return value
        tag, parts = _object_key(alias), [value, *(_type_identity(arg, aliases) for arg in args)]
    elif origin is None:
        return _object_key(returns)
    elif origin is Annotated:
        tag, parts = "Annotated", [_type_identity(args[0], aliases), *(_object_key(item) for item in args[1:])]
    elif origin is Literal:
        tag, parts = "Literal", [_object_key(arg) for arg in args]
    elif origin in _UNIONS:
        tag, parts = "Union", [_type_identity(arg, aliases) for arg in args]
    elif origin in _STRUCTURAL_GENERICS or isinstance(origin, type):
        tag, parts = _object_key(origin), [_type_identity(arg, aliases) for arg in args]
    else:
        return None
    return None if None in (tag, *parts) else f"{tag}[{', '.join(parts)}]"


class _Unknown(Exception):
    pass


# Containers other than plain lists, tuples and dicts, whose contents can
# change in place under one identity, so neither identity nor repr keys them
_MUTABLE_CONTAINERS = (
    collections.abc.Mapping, collections.abc.MutableSequence, collections.abc.Set, bytearray,
)


def _value_key(value: Any, settings: bool = False) -> str:
    """
    A value a model is made with: built-in values, and lists, tuples and
    dicts with string keys made of them, by their contents, anything else,
    e.g. a client, by identity. Raises _Unknown for a dict with other keys,
    whose order no sort can settle, any other container, e.g. an
    OrderedDict or a set, which can change in place unseen, and an object
    whose identity cannot be told. With ``settings``, what the model sends
    with each request, only built-in values and enum members are accepted,
    since a setting is read on every request, not when the model is made.
    """
    kind = type(value)
    if kind is dict:
        if not all(type(key) is str for key in value):
            raise _Unknown
        return "{" + ", ".join(f"{key!r}: {_value_key(value[key], settings)}" for key in sorted(value)) + "}"
    if kind in (list, tuple):
        return f"{kind.__name__}[" + ", ".join(_value_key(item, settings) for item in value) + "]"
    if isinstance(value, _MUTABLE_CONTAINERS) or (settings and not (kind in _PLAIN or isinstance(value, enum.Enum))):
        raise _Unknown
    if (key := _object_key(value)) is None:
        raise _Unknown
    return key


def _model_identity(model: Model) -> str | None:
    """
    The model clients that answer, down any wrapper or fallback chain: each
    one's identity, name, endpoint and settings, and what it was made with,
    e.g. its provider, a FunctionModel's function or a wrapper's model, but
    not what it records while it runs, e.g. TestModel's last request. Only
    pydantic-ai's own model classes are told apart: what decides which
    client a subclass calls, e.g. a routing table and its selector, can
    live in any attribute. None for any other model, and when one cannot be
    told apart reliably, so the answer is neither looked up nor kept.
    """
    from pydantic_ai.models import Model

    if not (type(model).__module__.startswith("pydantic_ai.models.") and dataclasses.is_dataclass(model)):
        return None
    try:
        parts = [
            _object_key(model), model.system, model.model_name, str(model.base_url),
            _value_key(model.settings, settings=True),
        ]
        for field in dataclasses.fields(model):
            if not field.init:
                continue
            value = getattr(model, field.name, None)
            if isinstance(value, Model):
                part = _model_identity(value)
            elif isinstance(value, list | tuple) and value and all(isinstance(item, Model) for item in value):
                items = [_model_identity(item) for item in value]
                part = None if None in items else "\0".join(items)
            else:
                part = _value_key(value, settings=field.name == "settings")
            parts.append(part and f"{field.name}={part}")
    except (_Unknown, RecursionError):
        return None
    return None if None in parts else "\0".join(parts)


def _cache_key(
    source: Source, question: str, backend: AgentBackend, visible_slugs: set[str] | None, returns: Any = None,
) -> str | None:
    """
    What decides an answer: the question as written, this model client, its
    settings and account, this source at its revision with the state of the
    data asked, the tables, the sharing level
    and the type. None when one of them cannot be told apart reliably, e.g.
    the model client's credentials or a part of the data's state, so the
    answer is neither looked up nor kept.
    """
    try:
        model, data, revision = _model_identity(backend.model), _identity(source), source._revision()
        type_key = "" if returns is None else _type_identity(returns)
        # Who the client acts as and where it sends, and the state of the data asked: its
        # settings, filters and transforms, and the rows its mirrored Pipelines hold
        client, state = model_identity(backend.model), _state_key(backend.data_state)
        if None in (model, data, revision, type_key, client, state):
            return None
        parts = (
            question, model, client, str(data), repr(revision), state,
            source._get_source_hash(), backend._instructions(),
            str(backend.max_rows), sharing.share, str(sharing.mask_pii), str(sorted(visible_slugs or [])),
            __version__, type_key, "" if returns is None else json.dumps(TypeAdapter(returns).json_schema(), sort_keys=True),
        )
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()
    except Exception as e:
        # Whatever cannot be keyed is asked again rather than failing the question
        log.debug(f"Not caching the answer: it could not be keyed: {e}")
        return None


@dataclass(frozen=True)
class _DetachedComponent:
    """
    A Lumen component by its type and settings, nested ones such as a
    view's Download described the same way. The pipeline, source or view
    a setting refers to is left out: the component made again gets its
    own from whatever builds it, so it keeps none of the caller's alive.
    """

    kind: type
    settings: dict[str, Any]

    @classmethod
    def detach(cls, component: param.Parameterized) -> _DetachedComponent:
        from ..agent.headless import plain_copy

        settings = {}
        for name, value in component.param.values().items():
            if name == "name" or isinstance(value, Pipeline | Source | View):
                continue
            if value is None and not component.param[name].allow_None:
                continue
            settings[name] = cls.detach(value) if isinstance(value, param.Parameterized) else plain_copy(value, strict=True)
        return cls(type(component), settings)

    def attach(self, **overrides) -> param.Parameterized:
        from ..agent.headless import plain_copy

        settings = {
            name: value.attach() if isinstance(value, _DetachedComponent) else plain_copy(value)
            for name, value in self.settings.items()
        }
        return self.kind(**settings, **overrides)


@dataclass(frozen=True)
class _DetachedPipeline:
    """
    A cached answer's pipeline without the source it queries, which keeps
    the caller's data, connection and mirrored pipelines alive: its own copy
    of the rows and steps, and how a hit makes the source again from the
    caller's, which the cache key matched.
    """

    params: dict[str, Any]
    # None for the caller's source itself, else the tables and their query
    # parameters of a source the answer made from it on its connection
    tables: tuple[dict, dict] | None
    upstream: _DetachedPipeline | None

    @property
    def rows(self) -> int:
        """The rows this holds, with those of the pipelines it is chained to."""
        data = self.params.get("data")
        return (0 if data is None else len(data)) + (0 if self.upstream is None else self.upstream.rows)

    @classmethod
    def detach(cls, pipeline: Pipeline, source: Source) -> _DetachedPipeline | None:
        """pipeline without its source, or None for one not made from source, which the cache cannot rebuild."""
        from ..agent.headless import deep_copy, own_pipeline_params

        if pipeline.source is source:
            tables = None
        elif (
            type(pipeline.source) is type(source) is DuckDBSource and pipeline.source._connection is source._connection
            and isinstance(pipeline.source.tables, dict)
        ):
            tables = deep_copy((pipeline.source.tables, pipeline.source.table_params), strict=True)
        else:
            return None
        upstream = None
        if pipeline.pipeline is not None and (upstream := cls.detach(pipeline.pipeline, source)) is None:
            return None
        return cls(own_pipeline_params(pipeline.param.values(), strict=True), tables, upstream)

    def attach(self, source: Source) -> Pipeline:
        """A new pipeline with its own copy of these rows, steps and schema, querying source or one made from it."""
        from ..agent.headless import deep_copy, own_pipeline_params

        if self.tables is not None:
            tables, params = deep_copy(self.tables)
            source = source.create_sql_expr_source(tables, materialize=False, params=params or None)
        upstream = None if self.upstream is None else self.upstream.attach(source)
        return Pipeline(source=source, pipeline=upstream, **own_pipeline_params(self.params))


_FRAME_LIBRARIES = frozenset({"pandas", "geopandas", "polars", "pyarrow", "narwhals"})


def _plain_result(result: Any) -> bool:
    """Whether result is a value deepcopy copies, e.g. a dict or a Pydantic model, not rows of a dataframe library."""
    return type(result).__module__.split(".")[0] not in _FRAME_LIBRARIES


def _without_values(spec: Any) -> Any:
    """A Vega-Lite spec without its inline data, at any depth (layers, concats)."""
    if isinstance(spec, list):
        return [_without_values(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    return {
        key: {k: v for k, v in value.items() if k != "values"} if key == "data" and isinstance(value, dict)
        else _without_values(value)
        for key, value in spec.items() if key != "datasets"
    }


def _row_cap_hit(pipeline: Pipeline | None) -> int | None:
    """The row cap the pipeline's data stopped at, if the cap cut it short."""
    limits = [] if pipeline is None else [
        t.limit for t in pipeline.sql_transforms if isinstance(t, SQLLimit) and t.limit is not None
    ]
    # The run has already loaded the data, so its length costs no query
    if not limits or len(pipeline.data) < limits[0]:
        return None
    # Exactly at the cap: one row more tells a cut-off result from one that
    # fits. Only this case queries again; SQLLimit writes the source's dialect.
    over = SQLLimit(limit=limits[0] + 1, write=pipeline.source.dialect)
    try:
        rows = pipeline.source.get(pipeline.table, sql_transforms=[over])
    except Exception as e:
        log.debug(f"Could not check whether the answer was cut at {limits[0]} rows: {e}")
        return None
    return limits[0] if len(rows) > limits[0] else None


def _answer_model(llm: Llm | Model | str | None = None) -> Model:
    if llm is None:
        llm = _settings["llm"]
    # Keys, endpoints and SDK defaults read from the environment when a client is made
    env = _client_env()
    if llm is None:
        return _env_model(os.environ.get("LUMEN_AI_PROVIDER"), os.environ.get("LUMEN_AI_MODEL"), env)
    if isinstance(llm, str):
        return _model_from_spec(llm, env)
    if isinstance(llm, param.Parameterized):
        from .services import refresh_environment

        # A key and endpoint left to the environment are read now, together
        refresh_environment(llm)
        # Settings changed in place (endpoint, key, model) need a new client
        settings = (_llm_settings(llm), env)
        cached = _converted.get(llm)
        if cached is None or cached[0] != settings:
            _converted[llm] = cached = (settings, as_model(llm))
        return cached[1]
    return as_model(llm)


#: Parts of the names of environment variables that configure a model client: keys,
#: endpoints, organizations, regions and proxies, e.g. OPENAI_BASE_URL or AWS_PROFILE
_CLIENT_ENV_PARTS = frozenset({
    "KEY", "TOKEN", "SECRET", "URL", "ENDPOINT", "HOST", "ORG", "ORGANIZATION", "PROJECT",
    "REGION", "PROFILE", "CREDENTIALS", "PROXY", "PROVIDER", "MODEL", "VERSION", "DEPLOYMENT",
})


def _client_env() -> str:
    """
    A token for the environment variables a client may read when it is made,
    private to the client caches: it is a hash, so it never shows a credential.
    """
    settings = sorted(
        (name, value) for name, value in os.environ.items()
        if _CLIENT_ENV_PARTS.intersection(name.upper().split("_"))
    )
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


def _llm_settings(llm: Llm) -> str:
    """Every setting of llm, credentials included; private to the client cache, never in the answer cache's key."""
    values = {key: value for key, value in llm.param.values().items() if key != "name"}
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=repr).encode()).hexdigest()


_converted: weakref.WeakKeyDictionary[Llm, tuple[tuple[str, str], Model]] = weakref.WeakKeyDictionary()


@cache
def _model_from_spec(spec: str, env: str) -> Model:
    return as_model(spec)


@cache
def _env_model(provider: str | None, model: str | None, env: str) -> Model:
    from .llm import get_available_llm
    from .models import _llm_from_string

    if provider is not None:
        return as_model(_llm_from_string(provider, model))
    cls = get_available_llm()
    if cls is None:
        raise RuntimeError(
            "No LLM provider found. Pass llm=lumen.ai.llm.Kilo() for free models without an "
            "account, or set an API key such as OPENAI_API_KEY or GROQ_API_KEY and restart the kernel."
        )
    llm = cls(model_kwargs={"default": {"model": model}}) if model else cls()
    return as_model(llm)


_LOOP_LOCK = threading.Lock()
_LOOP_THREAD = "lumen-ask"


@cache
def _new_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name=_LOOP_THREAD, daemon=True).start()
    return loop


def _loop() -> asyncio.AbstractEventLoop:
    """
    The event loop every question runs on, ask's and aask's alike. The
    cached model clients hold connections and asyncio objects
    bound to the loop they first ran on, so one loop has to serve them all.
    """
    # Locked so two threads asking at once do not each start a loop
    with _LOOP_LOCK:
        return _new_loop()


def _after_fork() -> None:
    # The loop's thread does not survive a fork, and everything cached
    # holds objects bound to that loop, so the child starts over
    _new_loop.cache_clear()
    _env_model.cache_clear()
    clear_cache()
    _model_from_spec.cache_clear()
    _converted.clear()
    _LOOP_LOCK.release()


if os.name == "posix":  # Windows cannot fork
    # Held across the fork, so the child never inherits it locked
    os.register_at_fork(
        before=_LOOP_LOCK.acquire, after_in_parent=_LOOP_LOCK.release, after_in_child=_after_fork,
    )


def _reads_whole_table(pipeline: Pipeline) -> bool:
    """
    Whether a Pipeline selects every row of its table as it is: a plain
    Pipeline with no filters, transforms, predicates or parent pipeline.
    Anything else is asked through a copy of the rows it selects.
    """
    return type(pipeline) is Pipeline and not (
        pipeline.filters or pipeline.transforms or pipeline.sql_transforms or pipeline.predicates
        or pipeline.pipeline is not None
    )


class _UnknownPart:
    """A part of a data state that could not be read: equal to nothing, so the state counts as changed."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return False

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        return "_UnknownPart()"


def _digest(value: Any) -> bytes | _UnknownPart:
    """A digest of value's contents, else _UnknownPart."""
    try:
        return _generate_hash(value)
    except Exception:
        return _UnknownPart()


def _component_state(component: param.Parameterized) -> tuple:
    """A filter or transform as it is now: which object it is, its type and every setting it has."""
    values = {k: v for k, v in component.param.values().items() if k != "name"}
    return (Same(component), type(component), _digest(values))


def _pipeline_state(pipeline: Pipeline) -> tuple:
    """
    What decides the rows a Pipeline selects from what its source gives:
    its table, every setting of each filter (field, table, value, disabled
    and the rest), the conditions they make for its table, its transforms,
    SQL transforms and predicates.
    """
    return (
        type(pipeline), pipeline.table,
        tuple(_component_state(f) for f in pipeline.filters), _digest(pipeline._filter_query()),
        tuple(_component_state(t) for t in pipeline.transforms),
        tuple(_component_state(t) for t in pipeline.sql_transforms),
        pipeline.predicates, pipeline.dataframe_backend, pipeline.sql_pushdown,
    )


def _data_state(data: Source | Pipeline) -> tuple:
    """
    What decides the rows a question of data reads, as it is now: the
    settings and cache generation of each source involved and, for a
    Pipeline, its own state (see _pipeline_state) and that of the pipelines
    it chains from. It holds an _UnknownPart, and equals no other state, when a
    part could not be read.
    """
    if not isinstance(data, Pipeline):
        try:
            settings = data._get_source_hash()
        except Exception:
            settings = _UnknownPart()
        return (Same(data), settings, getattr(data, "_cache_generation", 0))
    states, pipeline = [], data
    while pipeline is not None:
        states.append((_pipeline_state(pipeline), _data_state(pipeline.source)))
        pipeline = pipeline.pipeline
    return tuple(states)


def _state_key(state: tuple) -> str | None:
    """state as a cache key part; None when a part of it is unknown, so nothing is cached under it."""
    def unknown(part: Any) -> bool:
        return isinstance(part, _UnknownPart) or (isinstance(part, tuple) and any(unknown(p) for p in part))

    return None if unknown(state) else hashlib.sha256(repr(state).encode()).hexdigest()


def _resolve(data: DataT | Pipeline) -> tuple[Source, set[str] | None]:
    """Return the Source to ask and the table slugs it is limited to."""
    if not isinstance(data, Pipeline):
        return (data if isinstance(data, Source) else read(data)), None
    if _reads_whole_table(data):
        return data.source, {f"{data.source.name}{SOURCE_TABLE_SEPARATOR}{data.table}"}
    # The rows the pipeline selects have to be what gets queried. The copy
    # follows the pipeline's updates, so one per pipeline and table is
    # enough, and it is freed with the pipeline.
    table, source, recorded = data.__dict__.get("_ask_source", (None, None, None))
    # The rows are recomputed, from the root pipeline down, only when the pipeline's state (see
    # _data_state) differs from the one the copy was made under: a frame held from before may
    # predate a change no event reported (a filter pointed at another table, a redefined source
    # table), and all of those move the state. Unchanged, the copy is kept, so the session, the
    # answer cache and the catalog stay valid. A pipeline with auto_update=False shows the rows
    # its user applied, which asking must not replace.
    state = _data_state(data)
    if source is None or table != data.table or state != recorded:
        chain = []
        pipeline = data
        while pipeline is not None:
            chain.append(pipeline)
            pipeline = pipeline.pipeline
        for pipeline in reversed(chain):
            if pipeline.auto_update:
                pipeline._update_data(force=True)
        if source is None or table != data.table:
            if source is not None:
                # The old table's copy keeps what it holds for earlier answers but stops following
                source.stop_mirroring()
            source = read({data.table: data})
    data._ask_source = (data.table, source, state)
    return source, None


def _read_kinds(source: Source | None, sql: str | None) -> set[str]:
    """The libraries of the tables a query read, as lumen.read recorded them."""
    kinds = input_kinds(source) if source is not None else {}
    if None in kinds or not kinds:
        return {kinds.get(None, "pandas")}
    read = set(kinds)
    if sql:
        with suppress(sqlglot.errors.ParseError):
            read &= {table.name for table in sqlglot.parse_one(sql, read="duckdb").find_all(sqlglot.exp.Table)}
    return {kinds[table] for table in (read or kinds)}


def _as_input_type(df: pd.DataFrame, kinds: set[str]) -> Any:
    """A result in the library its input came in: polars, pyarrow or pandas."""
    # Input of that type means its library is already imported
    if kinds == {"polars"}:
        return sys.modules["polars"].from_pandas(df)
    if kinds == {"pyarrow"}:
        return sys.modules["pyarrow"].Table.from_pandas(df, preserve_index=False)
    return df


def _literal(node: exp.Expression | None) -> exp.Expression | None:
    """The literal a value is, inside a cast such as DATE '2024-01-01' too, or None."""
    inner = node.this if isinstance(node, exp.Cast) else node
    if isinstance(inner, exp.Literal) or (isinstance(inner, exp.Neg) and isinstance(inner.this, exp.Literal)):
        return inner
    return None


def _literals(node: exp.Expression) -> tuple[str, Any] | None:
    """
    What a comparison compares its column with, as (kind, values): one
    value, a BETWEEN pair or an IN list. None when that is not literals.
    """
    if isinstance(node, exp.In):
        literals = [_literal(e) for e in node.expressions]
        return None if not literals or None in literals else ("in", tuple(e.to_py() for e in literals))
    if isinstance(node, exp.Between):
        low, high = _literal(node.args["low"]), _literal(node.args["high"])
        return None if low is None or high is None else ("between", (low.to_py(), high.to_py()))
    literal = _literal(node.expression)
    return None if literal is None else ("value", literal.to_py())


def _parameterize(node: exp.Expression, kind: str, name: str) -> None:
    """Put the named parameter where the comparison had its literals."""
    if kind == "in":
        # One list parameter, whatever the number of values asked for later
        node.replace(exp.func("list_contains", exp.Placeholder(this=name), node.this.copy(), dialect="duckdb"))
    elif kind == "between":
        _literal(node.args["low"]).replace(exp.Placeholder(this=f"{name}_low"))
        _literal(node.args["high"]).replace(exp.Placeholder(this=f"{name}_high"))
    else:
        _literal(node.expression).replace(exp.Placeholder(this=name))


def _binder(kind: str, name: str) -> Callable[[Any], dict[str, Any]]:
    """How an argument's value becomes the query's parameters."""
    if kind == "between":
        return lambda value: {f"{name}_low": value[0], f"{name}_high": value[1]}
    if kind == "in":
        return lambda value: {name: list(value)}
    return lambda value: {name: value}


#: Rows a Vega-Lite scatter or line chart draws before the answer draws a
#: density image instead; Vega-Lite inlines every row and slows above this
LARGE_POINTS = 5_000

_POINT_KINDS = {"point": "scatter", "circle": "scatter", "square": "scatter", "tick": "scatter", "line": "line"}

_EXPLORER_KINDS = {**_POINT_KINDS, "bar": "bar", "area": "area", "rect": "heatmap", "boxplot": "box"}


def _point_chart(view: View) -> tuple[str, dict] | None:
    """For a single Vega-Lite scatter or line chart of raw rows, its hvPlot kind and encoding."""
    if not isinstance(view, VegaLiteView):
        return None
    spec = view.spec
    # A transform filters or computes fields, which the raw rows do not have
    if any(key in spec for key in ("layer", "facet", "repeat", "concat", "hconcat", "vconcat", "transform")):
        return None
    mark = spec.get("mark")
    kind = _POINT_KINDS.get(mark.get("type") if isinstance(mark, dict) else mark)
    encoding = spec.get("encoding", {})
    axes = [encoding.get(axis) for axis in ("x", "y")]
    if kind is None or not all(isinstance(a, dict) and a.get("field") for a in axes):
        return None
    if any(key in a for a in axes for key in ("aggregate", "bin")):
        return None
    return kind, encoding


def _density_view(view: View, pipeline: Pipeline | None) -> View:
    """
    A Vega-Lite scatter or line chart of more than LARGE_POINTS rows, drawn
    instead with hvPlot and datashader as a density image, which stays fast
    however many rows there are. Coloured by a category, the categories are
    blended; otherwise each pixel counts its points. Anything else, or
    without datashader, is returned as it is.
    """
    chart = _point_chart(view)
    if chart is None or pipeline is None or len(pipeline.data) <= LARGE_POINTS:
        return view
    if importlib.util.find_spec("datashader") is None:
        return view
    kind, encoding = chart
    params: dict[str, Any] = dict(
        pipeline=view.pipeline, kind=kind, x=encoding["x"]["field"], y=encoding["y"]["field"],
        responsive=True, height=400, title=view.spec.get("title", ""),
    )
    color = encoding.get("color", {})
    if color.get("field") and color.get("type") == "nominal":
        # rasterize keeps one number per pixel and loses the category
        params.update(by=color["field"], datashade=True)
    else:
        params.update(rasterize=True, cnorm="log")
    return hvPlotView(**params)


def _vega_explorer_settings(spec: dict) -> dict[str, Any]:
    """hvPlot equivalents of a Vega-Lite chart's mark and encoding."""
    spec = spec["layer"][0] if spec.get("layer") else spec
    mark = spec.get("mark")
    kind = _EXPLORER_KINDS.get(mark.get("type") if isinstance(mark, dict) else mark)
    if kind is None:
        raise ValueError("hvPlot has no kind for this chart's Vega-Lite mark, so it cannot be tweaked.")
    encoding = spec.get("encoding", {})
    x, y, color = (encoding.get(channel, {}) for channel in ("x", "y", "color"))
    if "transform" in spec or any(key in c for c in (x, y, color) for key in ("aggregate", "bin", "timeUnit")):
        # The explorer plots the rows as they are; it would draw a different chart
        raise ValueError(
            "This chart aggregates or transforms its rows in Vega-Lite, which the explorer "
            "cannot redo; ask for the aggregation in the query, then tweak that answer."
        )
    if kind == "bar" and y.get("type") in ("nominal", "ordinal") and x.get("type") == "quantitative":
        # Vega-Lite draws horizontal bars by swapping the axes; hvPlot keeps the category on x
        kind, x, y = "barh", y, x
    settings = {"kind": kind, "x": x.get("field"), "y": y.get("field")}
    if color.get("field"):
        settings["by" if color.get("type") in ("nominal", "ordinal") else "color"] = color["field"]
    return {k: v for k, v in settings.items() if v is not None}


def _explorer_settings(view: View) -> dict[str, Any]:
    """The hvPlotUIView params that redraw an answer's chart."""
    if isinstance(view, VegaLiteView):
        return _vega_explorer_settings(view.spec)
    names = set(hvPlotBaseView.param) - set(View.param)
    settings = {k: v for k, v in view.param.values().items() if k in names and v not in (None, [], False)}
    if "z" in settings and view.kind not in GRIDDED_KINDS:
        # The explorer colours points and shapes by `color`; a grid takes its variable from the data
        settings["color"] = settings.pop("z")
    if settings.get("geo"):
        # The explorer zooms a map out to the whole globe in Web Mercator unless
        # told otherwise; the chart is framed on its data, and only tiles need Mercator
        settings["global_extent"] = False
        if not settings.get("tiles"):
            settings["projection"] = "PlateCarree"
    return dict(settings, **view.kwargs)


def _records(data: Any) -> Any:
    """
    A frame as JSON records, with missing values as null. JSON has no
    NaN, and in a stacked chart one NaN blanks every series at that x.
    Data that is not a frame, e.g. GeoJSON features, is returned as is.
    """
    records = ds_to_records(data)
    if records is None:
        return data
    return [
        {key: None if pd.api.types.is_scalar(value) and pd.isna(value) else value for key, value in row.items()}
        for row in records
    ]


class _StatusLine:
    """One output line, updated in place with the step a question is on."""

    def __init__(self, first: str):
        self._first = first
        self._handle = None
        self._shown = None
        self._start = time.monotonic()

    def __enter__(self) -> _StatusLine:
        if _in_kernel():
            # IPython is present, since this runs in a kernel
            from IPython.display import display
            self._handle = display({"text/plain": self._first}, raw=True, display_id=True)
        return self

    def show(self, title: str) -> None:
        text = f"{title.rstrip('.')} ({time.monotonic() - self._start:.0f}s)"
        if self._handle is not None and text != self._shown:
            self._handle.update({"text/plain": text}, raw=True)
            self._shown = text

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.update({"text/plain": ""}, raw=True)


def _run(coro, first_step: str = "Asking"):
    """
    Run a coroutine to completion from sync code, inside Jupyter or not. It
    runs on Lumen's own background loop, an interrupt cancels it, and in
    Jupyter a status line shows first_step until a step reports itself.
    """
    if threading.current_thread().name == _LOOP_THREAD:
        coro.close()
        raise RuntimeError(
            "ask would wait on the loop it runs on and never return; use await aask instead."
        )
    titles: list[str] = []

    async def tracked():
        # Set inside the task, so the steps it runs inherit it
        step_title_callback.set(titles.append)
        return await coro

    future = asyncio.run_coroutine_threadsafe(tracked(), _loop())
    with _StatusLine(first_step) as status:
        try:
            # Waits for the question to end, never reading its result: a question
            # that raised TimeoutError would read like one still running
            while not wait_for_futures([future], timeout=0.25).done:
                status.show(titles[-1] if titles else first_step)
        except KeyboardInterrupt:
            # Cancels the task on the loop, as the report stop button does
            future.cancel()
            raise
    return future.result()


async def _on_loop(coro):
    """
    Await a coroutine on Lumen's loop, which the cached model clients
    are bound to. Cancelling this await cancels it there too.
    """
    loop = _loop()
    if asyncio.get_running_loop() is loop:
        return await coro
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))


def _write_tables(spec: Any, data_dir: Path, taken: set[str] | None = None) -> None:
    """
    Swap each DataFrame serialized into a DuckDB source spec for a Parquet
    file in ``data_dir``, named by its table with anything but letters,
    digits, ``_`` and ``-`` replaced, and numbered when another table,
    in ``taken``, already has that name.
    """
    taken = set() if taken is None else taken
    if isinstance(spec, list):
        for item in spec:
            _write_tables(item, data_dir, taken)
        return
    if not isinstance(spec, dict):
        return
    if spec.get("type") == "duckdb":
        tables = spec.setdefault("tables", {})
        mirrors = spec.get("mirrors", {})
        frames = {**{t: v for t, v in mirrors.items() if isinstance(v, dict) and "serializer" in v},
                  **{t: v for t, v in tables.items() if isinstance(v, dict)}}
        for table, serialized in frames.items():
            base = re.sub(r"[^A-Za-z0-9_-]+", "_", str(table)).strip("_") or "table"
            stem, n = base, 1
            while stem.lower() in taken:
                n += 1
                stem = f"{base}_{n}"
            taken.add(stem.lower())
            Serializer.deserialize(serialized).to_parquet(data_dir / f"{stem}.parquet")
            # The script resolves $LUMEN_DATA to the data folder next to it
            tables[table] = f"SELECT * FROM read_parquet('$LUMEN_DATA/{stem}.parquet')"
            mirrors.pop(table, None)
    for value in spec.values():
        _write_tables(value, data_dir, taken)


async def aask(
    data: DataT | Pipeline | None = None, question: str | None = None, *,
    llm: Llm | Model | str | None = None, returns: Any = None,
    documents: DocumentLibrary | None = None, allow_document_text: bool = False, **options,
) -> Answer:
    """
    Ask a question of some data and wait for the Answer.

    Parameters
    ----------
    data: DataT | Pipeline
        A Source, a Pipeline (limits the question to its table and filters)
        or anything lumen.read accepts. Optional with documents.
    question: str
        The question, in plain language.
    llm: Llm | Model | str | None
        The LLM to use. Defaults to the first provider with an API key set.
    returns: type | None
        The type to give the answer in as answer.result, e.g. int,
        list[str] or a pydantic model. A result already in that shape is
        used as it is; otherwise one more LLM call reads it from the answer.
    documents: DocumentLibrary | None
        A caller-owned private library. Document questions use the read-only
        agent, even when data is supplied. They do not query tables or use
        the answer cache. Keep the library open to follow up or view a source.
    allow_document_text: bool
        Allow this model to see PDF titles and passages. Requires sample
        sharing with PII masking off. Defaults to False.

    Returns
    -------
    Answer
        A question Lumen cannot answer gives an Answer with status "error"
        and the reason in ``error``, rather than raising, so it can be
        retried with ``answer.retry()``.
    """
    _check_options(options)
    return await _on_loop(_aask_messages(
        data, question, None, llm, returns=returns, documents=documents, allow_document_text=allow_document_text,
    ))


def _data_backend(
    data: DataT | Pipeline, source: Source, visible_slugs: set[str] | None, llm: Llm | Model | str | None,
) -> AgentBackend:
    """
    The backend for a data question now: the model given resolved now, the
    source and tables data resolved to, at the current row ceiling. Its
    answers keep llm as given, so their follow-ups resolve it again.
    """
    state = _data_state(data if isinstance(data, Source | Pipeline) else source)
    if isinstance(data, Pipeline) and source is not data.source:
        # The copy holds the rows last shown, which move without the settings moving (Apply on an
        # auto_update=False pipeline, a refresh), so its revision is part of what the session is bound to
        state = (state, source._revision())
    _refresh_catalog(source)
    return AgentBackend(
        _answer_model(llm), source, visible_slugs, max_rows=_settings["max_rows"], requested=llm, data_state=state,
    )


# The state of each source's data (settings hash and cache generation, which a mirror update moves)
# when its catalog and statistics were last read for a question
_catalog_states: weakref.WeakKeyDictionary[Source, tuple] = weakref.WeakKeyDictionary()


def _refresh_catalog(source: Source) -> None:
    """
    Drop the catalog, statistics and descriptions the agent's tools read
    for source once its data moved on since the last question (new table
    definitions, a cleared cache, a mirrored Pipeline's new rows): they are
    kept until its metadata changes, so a new session would otherwise
    describe rows the data no longer holds.
    """
    from ..flowdash.metadata import invalidate_source

    # Without the Same(source) _data_state starts with: the value must not hold its weak key alive
    state = _data_state(source)[1:]
    previous = _catalog_states.get(source)
    if previous is not None and previous != state:
        invalidate_source(source, tables=source.get_tables())
    _catalog_states[source] = state


def _document_backend(backend: AgentBackend, llm: Llm | Model | str | None) -> AgentBackend:
    """
    The backend a document follow-up runs on: backend while llm still
    resolves to its model, else one on the model llm resolves to now.
    Permission to read document text was given for the earlier model, as
    its client was then, only: a follow-up that had it refuses rather than
    pass it on to another model, account or endpoint.
    """
    model = _answer_model(llm)
    if backend.document_access is not None and backend.document_access.granted and not backend.document_access.approves(model):
        raise ValueError(
            "The model, the account it acts as or its endpoint changed since document text was allowed for this "
            "question. Ask again, with allow_document_text=True, to let it read the documents."
        )
    if model is backend.model:
        return backend
    from .testing import uses_cassette

    if uses_cassette(model):
        raise ValueError("Document questions cannot use cassettes: prompts and responses can contain private text.")
    return AgentBackend(
        model, backend.source, backend.visible_slugs, documents=backend.document_access.library, requested=llm,
    )


def _notebook_inputs(
    data: DataT | Pipeline | None, llm: Llm | Model | str | None,
    documents: DocumentLibrary | None, allow_document_text: bool,
) -> tuple[Source | None, set[str] | None, AgentBackend | None]:
    if documents is None:
        if allow_document_text:
            raise ValueError("allow_document_text requires documents.")
        if data is None:
            raise ValueError("Supply data or a document library.")
        return (*_resolve(data), None)

    from ..documents import DocumentLibrary
    from .testing import uses_cassette

    if not isinstance(documents, DocumentLibrary):
        raise TypeError("Pass an open DocumentLibrary as documents, e.g. DocumentLibrary.from_folder(root).")
    model = _answer_model(llm)
    if uses_cassette(model):
        raise ValueError("Document questions cannot use cassettes: prompts and responses can contain private text.")
    source, slugs = (None, None) if data is None else _resolve(data)
    backend = AgentBackend(
        model, source, slugs, documents=documents, allow_document_text=allow_document_text, requested=llm,
    )
    return source, slugs, backend


async def _aask_messages(
    data: DataT | Pipeline | None, question: str | None, messages: list[dict[str, str]] | None,
    llm: Llm | Model | str | None, *, use_cache: bool = True, returns: Any = None,
    documents: DocumentLibrary | None = None, allow_document_text: bool = False,
    backend: AgentBackend | None = None, identity: tuple | None = None,
) -> Answer:
    """
    Answer messages. A follow-up passes the backend it resolved and the
    identity it took, so the turn runs on what decided what the messages hold.
    """
    if question is None and documents is not None and isinstance(data, str):
        data, question = None, data
    if question is None:
        raise TypeError("Supply a question.")
    if messages is None:
        messages = [{"role": "user", "content": question}]
    if backend is not None:
        answer, _ = await backend.respond(question, messages, data=data, identity=identity)
        if returns is not None:
            await backend.typed(answer, returns)
        return answer
    source, visible_slugs, backend = _notebook_inputs(data, llm, documents, allow_document_text)
    if backend is not None:
        if returns is not None:
            raise NotImplementedError("Document answers do not support returns=.")
        # Never look up or store document answers in the process-wide data cache.
        answer, _ = await backend.respond(question, messages, data=data)
        return answer
    backend = _data_backend(data, source, visible_slugs, llm)
    # Each question reads its own copy of a frame or dict, so no later
    # question could hit it. A cassette must see every request, even repeats.
    key = None
    from .testing import uses_cassette

    reusable = isinstance(data, Source | Pipeline) and not uses_cassette(backend.model)
    if _settings["cache"] and use_cache and reusable and len(messages) == 1:
        key = _cache_key(source, question, backend, visible_slugs, returns)
        if key is not None and (hit := _answer_cache.get(key)) is not None:
            _answer_cache.move_to_end(key)
            try:
                # The hit's answer, bound to this caller's backend and data, so retry, refine and Explore use them
                return hit._cached_copy(backend, data)
            except Exception as e:
                log.debug(f"Asking again: the cached answer could not be copied: {e}")
                _answer_cache.pop(key, None)
    with policy_changes() as changes:
        answer, _ = await backend.respond(question, messages, data=data)
        if returns is not None:
            await backend.typed(answer, returns)
    # Kept only if nothing it depends on, e.g. a write to the data or the sharing level, changed while it ran
    if key is not None and answer.status == "success" and not changes and key == _cache_key(
        source, question, backend, visible_slugs, returns
    ):
        try:
            # A detached copy, so changes to the answer handed back reach no later hit
            entry = answer._cache_entry()
        except Exception as e:
            # A result or rows that cannot be copied, e.g. a model holding a lock, are not kept
            log.debug(f"Not caching the answer: it could not be copied: {e}")
            entry = None
        if entry is not None:
            _answer_cache[key] = entry
            while len(_answer_cache) > _ANSWER_CACHE_SIZE or _cached_rows() > _ANSWER_CACHE_ROWS:
                _answer_cache.popitem(last=False)
    return answer


def ask(
    data: DataT | Pipeline | None = None, question: str | None = None, *,
    llm: Llm | Model | str | None = None, returns: Any = None,
    documents: DocumentLibrary | None = None, allow_document_text: bool = False, **options,
) -> Answer:
    """
    Ask a question of some data and return the Answer.

    Takes the same arguments as aask and, like it, returns an Answer with
    status "error" instead of raising when the question fails. Works
    whether or not an event loop is already running, e.g. in a Jupyter notebook: the question runs
    on Lumen's own background loop. An interrupt cancels it.
    """
    _check_options(options)
    return _run(_aask_messages(
        data, question, None, llm, returns=returns, documents=documents, allow_document_text=allow_document_text,
    ))


def chat(
    data: DataT | Pipeline | None = None, *, llm: Llm | Model | str | None = None,
    documents: DocumentLibrary | None = None, allow_document_text: bool = False, **options,
) -> Chat:
    """
    Start a conversation with some data, where each question can follow up
    on the answers before it. Takes the same arguments as aask.
    """
    _check_options(options)
    return Chat(data, llm=llm, documents=documents, allow_document_text=allow_document_text)


async def _gather(
    data: Source | Pipeline, questions: list[str], llm: Llm | Model | str | None, returns: Any, concurrency: int,
) -> Answers:
    """
    Ask each question, at most concurrency at a time,
    and return the Answers in job order. Each job is its own task, so it
    keeps its own usage and the step it reports.
    """
    from .testing import MissingRecording

    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, not {concurrency}.")
    limit = asyncio.Semaphore(concurrency)
    outer = step_title_callback.get()
    seconds = [0.0] * len(questions)
    answered = 0

    async def one(i: int, question: str) -> Answer:
        nonlocal answered
        async with limit:
            if outer is not None:
                step_title_callback.set(lambda title: outer(f"{answered} of {len(questions)} answered · {title}"))
            start = time.monotonic()
            messages = [{"role": "user", "content": question}]
            try:
                answer = await _aask_messages(data, question, messages, llm, returns=returns)
            except MissingRecording:
                raise
            except Exception as e:
                # A failure outside the agent turn must not cancel the other questions.
                answer = Answer(
                    data=data, error=format_error(e), llm=llm, question=question,
                    source=_resolve(data)[0], status="error", value=f"Lumen could not answer {question!r}.",
                )
            seconds[i] = time.monotonic() - start
            answered += 1
            if outer is not None:
                # The count moves on as each answer arrives, not with the next step
                outer(f"{answered} of {len(questions)} answered")
            return answer

    answers = await asyncio.gather(*(one(i, question) for i, question in enumerate(questions)))
    return Answers(answers, seconds=seconds)


async def aask_many(
    data: DataT | Pipeline, questions: list[str], *, llm: Llm | Model | str | None = None,
    returns: Any = None, concurrency: int = 4, **options,
) -> Answers:
    """
    Ask several independent questions of the same data at once.

    Takes the same arguments as aask, plus concurrency, the most questions
    in flight at a time. Returns Answers in the order of questions; a
    question asked twice is asked once. Like aask, a question that fails
    gives an Answer with status "error" rather than raising, so one failure
    leaves the others as they are.
    """
    _check_options(options)
    return await _on_loop(_ask_many(data, questions, llm, returns, concurrency))


async def _ask_many(
    data: DataT | Pipeline, questions: list[str], llm: Llm | Model | str | None,
    returns: Any, concurrency: int,
) -> Answers:
    if isinstance(questions, str):
        # A string is iterable, so it would be asked one character at a time
        raise TypeError("ask_many takes a list of questions; use ask for one question.")
    if not questions:
        return Answers()
    # Read once, so every question shares one Source
    data = data if isinstance(data, Source | Pipeline) else read(data)
    # Resolved before any question starts, so a missing provider raises once. The answers keep
    # llm as given, so their follow-ups resolve it again.
    _answer_model(llm)
    distinct = list(dict.fromkeys(questions))
    asked = await _gather(data, distinct, llm, returns, concurrency)
    by_question = dict(zip(distinct, zip(asked, asked.seconds, strict=True), strict=True))
    return Answers([by_question[q][0] for q in questions], seconds=[by_question[q][1] for q in questions])


def ask_many(
    data: DataT | Pipeline, questions: list[str], *, llm: Llm | Model | str | None = None,
    returns: Any = None, concurrency: int = 4, **options,
) -> Answers:
    """
    Ask several independent questions of the same data at once and return
    their Answers in order. Takes the same arguments as aask_many. A status
    line counts the questions answered; an interrupt cancels them all.
    """
    _check_options(options)
    return _run(_ask_many(data, questions, llm, returns, concurrency), f"Asking {len(questions)} questions")


@dataclass(frozen=True)
class Step:
    """One step of an answer's plan, as it ran."""

    tool: str
    arguments: dict[str, Any]
    result: str
    status: str
    seconds: float | None
    requires: tuple[str, ...]
    provides: tuple[str, ...]
    sql: str | None

    @property
    def title(self) -> str:
        return self.tool

    @property
    def instruction(self) -> str:
        return json.dumps(self.arguments, default=str)

    actor = "Agent"
    llm_calls = None


@dataclass(frozen=True)
class Plan:
    """The tools called in one turn, with the tables and nodes they shared."""

    title: str
    steps: tuple[Step, ...]

    @classmethod
    def from_calls(cls, title: str, calls: list[TurnStep]) -> Plan:
        steps, made = [], set()
        for call in calls:
            # A copy, so changing the session's record of the call cannot change the plan
            args = deepcopy(call.arguments)
            sql = args.get("sql")
            inputs = []
            for key in ("source", "data", "node", "table"):
                value = args.get(key)
                if isinstance(value, str):
                    inputs.append(value)
                elif isinstance(value, list):
                    inputs.extend(item for item in value if isinstance(item, str))
            if isinstance(sql, str) and sql:
                with suppress(sqlglot.errors.SqlglotError):
                    query = sqlglot.parse_one(sql, read="duckdb")
                    inputs.extend(table.name for table in query.find_all(exp.Table))
            name = args.get("name")
            if isinstance(name, str) and name in made:
                # A call naming a node an earlier one made, e.g. update_chart, changes that node
                inputs.append(name)
            provides = (name,) if call.status == "success" and isinstance(name, str) and name else ()
            made.update(provides)
            steps.append(Step(
                call.tool, args, call.result, call.status, call.seconds, tuple(dict.fromkeys(inputs)), provides, sql,
            ))
        return cls(title, tuple(steps))

    def __iter__(self):
        return iter(self.steps)

    def _edges(self):
        providers = {}
        for i, step in enumerate(self):
            for key in step.requires:
                if key in providers:
                    yield providers[key], i, key
            providers.update(dict.fromkeys(step.provides, i))

    def graph(self) -> list[tuple[str, str, str]]:
        """Return (provider tool, consumer tool, table or node) edges."""
        return [(self.steps[i].tool, self.steps[j].tool, key) for i, j, key in self._edges()]

    def to_mermaid(self) -> str:
        """Draw dependencies between tool calls, including repeated calls to the same tool."""
        lines = ["graph TD"]
        for i, step in enumerate(self):
            label = " ".join(step.tool.split()).replace('"', '#quot;')
            lines.append(f'    s{i}["{label}"]')
        for i, j, key in self._edges():
            label = " ".join(key.split()).replace('"', '#quot;').replace('|', '#124;')
            lines.append(f'    s{i} -->|"{label}"| s{j}')
        return "\n".join(lines)


class Chat(param.Parameterized):
    """
    A conversation with a Source, Pipeline or document library. Data questions
    follow up on the last answer's data. Document questions can use the prior
    turn's verified passages, but do not replay assistant text.
    """

    answers = param.List(doc="""
        The answers so far, oldest first.""")

    def __init__(
        self, data: DataT | Pipeline | None = None, *, llm: Llm | Model | str | None = None,
        documents: DocumentLibrary | None = None, allow_document_text: bool = False, **params,
    ):
        if "backend" in params:
            _check_options({"backend": params.pop("backend")})
        super().__init__(**params)
        self._data = data
        self._source, self._visible_slugs, self._document_backend = _notebook_inputs(
            data, llm, documents, allow_document_text,
        )
        self._llm = llm
        self._messages: list[dict[str, str]] = []
        self._context: AgentState | None = None
        self._interface: ChatInterface | None = None

    def __repr__(self) -> str:
        return f"Chat(answers={len(self.answers)})"

    def __panel__(self) -> ChatInterface:
        """
        The conversation as a chat widget. A question typed into it is asked
        with chat.aask, so the widget and chat.ask share one history.
        """
        # A previous display may contain a PDF opened under an earlier grant.
        if self._interface is None or self._document_backend is not None:
            self._interface = ChatInterface(
                callback=self._reply, callback_user="Lumen", show_rerun=False, show_undo=False,
                sizing_mode="stretch_width", height=600,
            )
            for answer in self.answers:
                self._interface.send(answer.question, user="User", respond=False)
                self._interface.send(answer.__panel__(), user="Lumen", respond=False)
        return self._interface

    async def _reply(self, contents: str, user: str, instance: ChatInterface):
        try:
            # The widget shows its own question and this reply, so _record does not
            answer = await _on_loop(self._aask(contents, in_widget=True))
        except Exception as e:
            # A failed call, e.g. a rate limit, must not leave the widget dead
            return text_alert(format_error(e), title="Lumen could not answer", severity="error")
        return answer.__panel__()

    def _repr_mimebundle_(self, include=None, exclude=None):
        if not _in_kernel():
            return {"text/plain": repr(self), "text/html": self._html()}
        _load_extensions()
        try:
            bundle = self.__panel__()._repr_mimebundle_(include, exclude)
        except ImportError:
            # VS Code renders Panel through jupyter_bokeh, which may be missing
            bundle = None
        return bundle or {"text/plain": repr(self), "text/html": self._html()}

    def to_html(self, path: str | Path | None = None) -> str:
        """
        The conversation as one HTML page: each question over its answer,
        chart as an image, SQL and spec. Returns the page, and writes it to
        path when given.
        """
        page = (
            '<!doctype html>\n<html><head><meta charset="utf-8"><title>Lumen chat</title></head>'
            f"<body>\n{self._html()}\n</body></html>\n"
        )
        if path is not None:
            Path(path).write_text(page, encoding="utf-8")
        return page

    def to_notebook(self, path: str | Path | None = None) -> str:
        """
        The conversation as a notebook: each question and answer, then Lumen
        code that rebuilds its chart, or else its data, with no LLM. In-memory
        data is embedded, as in answer.code. Returns the notebook as JSON
        text, and writes it to path when given.
        """
        cells, extensions = [], []
        for answer in self.answers:
            text = answer.value if not answer.error else f"{answer.value}\n\n{answer.error}"
            cells.append(make_md_cell(f"## {escape_markdown(answer.question)}\n\n{inert_markdown(answer._prose(text))}"))
            component = answer.view if answer.view is not None else answer.pipeline
            if answer.status != "success" or component is None:
                continue
            cell, extension = format_output(component)
            if cell is not None:
                cells.append(cell)
            if extension and extension not in extensions:
                extensions.append(extension)
        notebook = nbformat.v4.new_notebook(cells=[*make_preamble("", extensions=extensions), *cells])
        text = nbformat.writes(notebook)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_report(self, title: str | None = None) -> Report:
        """
        The conversation as a Lumen Report, with its own to_html, to_notebook
        and to_docx: each question and answer, and the chart where there is
        one. An answer with a table but no chart is in it as text only.
        """
        from .editors import LumenEditor
        from .report import Report

        views: list = []
        for answer in self.answers:
            # The question is shown literally, the answer keeps its formatting
            heading = markdown_pane(f"## {escape_markdown(answer.question)}", sizing_mode="stretch_width")
            # Word takes the heading as plain text, not as the escaped Markdown source
            heading._docx_heading = (2, answer.question)
            views.append(heading)
            if prose := answer._prose(answer.value):
                views.append(_text_markdown(prose, sizing_mode="stretch_width"))
            if answer.view is not None:
                views.append(LumenEditor(component=answer.view))
        return Report.from_views(views, title=title)

    def _html(self) -> str:
        """Each question as a heading over its answer's static card."""
        return inert_html("\n".join(
            f"<h3>{html.escape(answer.question)}</h3>\n{answer._static_bundle(answer._chart_bundle())['text/html']}"
            for answer in self.answers
        ))

    async def aask(self, question: str, *, returns: Any = None, **options) -> Answer:
        """Ask the next question and wait for the Answer."""
        _check_options(options)
        return await _on_loop(self._aask(question, returns))

    async def _aask(
        self, question: str, returns: Any = None, in_widget: bool = False,
        content: str | None = None, backend: AgentBackend | None = None, identity: tuple | None = None,
    ) -> Answer:
        """Ask question, sending content as the message if given, e.g. the question with the rows it is about."""
        message = {"role": "user", "content": question if content is None else content}
        messages = [*self._messages, message]
        return await self._turn(question, messages, self._messages, self._context, returns, in_widget, backend, identity)

    async def _turn(
        self, question: str, messages: list[dict[str, str]],
        history: list[dict[str, str]], prior: AgentState | None,
        returns: Any = None, in_widget: bool = False,
        backend: AgentBackend | None = None, identity: tuple | None = None,
    ) -> Answer:
        """
        Answer messages from the conversation as it stood (history and its
        context), and record the turn. backend and identity are the ones a
        follow-up already took for it, else the chat's as they are now.
        """
        if returns is not None and self._document_backend is not None:
            raise NotImplementedError("Document answers do not support returns=.")
        backend = self._backend() if backend is None else backend
        identity = backend.identity() if identity is None else identity
        if prior is not None and not prior.carries_to(identity):
            # The conversation so far went to another model, was about other data or was shared under
            # another sharing level, and the user's own messages can hold the data too: only this
            # turn's request goes, in this turn and the history it records alike
            messages, history, prior = messages[len(history):], [], None
        answer, out_context = await backend.respond(question, messages, prior, data=self._data, identity=identity)
        # So answer.retry() asks again within this conversation
        answer._conversation, answer._history = self, (history, prior)
        if returns is not None:
            await backend.typed(answer, returns)
        self._record(answer, messages, out_context, in_widget)
        return answer

    def _record(
        self, answer: Answer, messages: list[dict[str, str]], out_context: AgentState, in_widget: bool = False,
    ) -> None:
        self.answers = [*self.answers, answer]
        if self._interface is not None and not in_widget:
            # Asked from code: the widget shows it too, as one conversation
            self._interface.send(answer.question, user="User", respond=False)
            self._interface.send(answer.__panel__(), user="Lumen", respond=False)
        if answer.status == "error":
            # The next question starts from the last answer that worked
            return
        if self._document_backend is None:
            reply = answer.value or (answer.plan.title if answer.plan is not None else "")
            self._messages = [*messages, {"role": "assistant", "content": reply}]
        self._context = out_context

    def _backend(self) -> AgentBackend:
        """
        The backend for the next turn: the chat's model, its data's table,
        filters and visible tables as they are now, and the current row ceiling.
        """
        if self._document_backend is not None:
            self._document_backend = _document_backend(self._document_backend, self._llm)
            return self._document_backend
        if isinstance(self._data, Pipeline):
            # A frame or dict was read once, into the copy every turn asks
            self._source, self._visible_slugs = _resolve(self._data)
        return _data_backend(self._data, self._source, self._visible_slugs, self._llm)

    def ask(self, question: str, *, returns: Any = None, **options) -> Answer:
        """Ask the next question and return the Answer."""
        _check_options(options)
        return _run(self._aask(question, returns))


class Answers(list):
    """
    The Answers to several questions, in order: a list that shows as each
    question over its answer's card, and turns into a table with to_frame.
    """

    def __init__(self, answers=(), *, seconds: list[float] | None = None):
        super().__init__(answers)
        #: How long each answer took, in the same order
        self.seconds = list(seconds) if seconds is not None else [0.0] * len(self)

    def __repr__(self) -> str:
        counts = pd.Series([answer.status for answer in self]).value_counts()
        return f"Answers({', '.join(f'{status}={n}' for status, n in counts.items())})"

    def _heading(self, i: int) -> str:
        return self[i].question

    def to_frame(self) -> pd.DataFrame:
        """One row per answer: the question, how it ended, the answer, its SQL, time and LLM usage."""
        rows = [
            {
                "question": answer.question, "status": answer.status, "value": answer.value,
                "sql": answer.sql, "seconds": round(seconds, 2),
                # A question that failed before its answer was made has no usage to report,
                # and a call without a price has no cost, while a cache hit cost nothing
                **({"input_tokens": None, "output_tokens": None, "cost_usd": None} if answer.usage is None else {
                    "input_tokens": answer.usage.input_tokens, "output_tokens": answer.usage.output_tokens,
                    "cost_usd": 0.0 if answer.cached else answer.usage.cost_usd,
                }),
                **({"result": answer.result} if answer._returns is not None else {}),
            }
            for answer, seconds in zip(self, self.seconds, strict=True)
        ]
        frame = pd.DataFrame(rows)
        if rows:
            frame = frame.astype({"input_tokens": "Int64", "output_tokens": "Int64", "cost_usd": "Float64"})
        return frame

    def __panel__(self) -> Column:
        return Column(*(
            part for i, answer in enumerate(self)
            for part in (markdown_pane(f"### {escape_markdown(self._heading(i))}"), answer.__panel__())
        ), sizing_mode="stretch_width")

    def _html(self) -> str:
        return inert_html("\n".join(
            f"<h3>{html.escape(self._heading(i))}</h3>\n{answer._static_bundle(answer._chart_bundle())['text/html']}"
            for i, answer in enumerate(self)
        ))

    def _repr_mimebundle_(self, include=None, exclude=None):
        if not _in_kernel():
            return {"text/plain": repr(self), "text/html": self._html()}
        _load_extensions()
        try:
            bundle = self.__panel__()._repr_mimebundle_(include, exclude)
        except ImportError:
            # VS Code renders Panel through jupyter_bokeh, which may be missing
            bundle = None
        return bundle or {"text/plain": repr(self), "text/html": self._html()}


def _supplied(rows: Any) -> pd.DataFrame | None:
    """
    rows as a DataFrame when they are data the caller passed in (a
    DataFrame, a dict or a list of dicts); None when they are the selection
    or positions in an answer's rows.
    """
    if isinstance(rows, pd.DataFrame):
        return rows
    if isinstance(rows, dict):
        return pd.DataFrame([rows])
    if isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
        return pd.DataFrame(rows)
    return None


class Answer(param.Parameterized):
    """
    The result of asking a Source, Pipeline or document library a question.
    """

    pipeline = param.ClassSelector(class_=Pipeline, allow_None=True, doc="""
        A Pipeline over the data that answers the question, if any.""")

    plan = param.ClassSelector(class_=Plan, allow_None=True, doc="""
        The tools the agent called, in execution order.""")

    error = param.String(default="", doc="""
        Why the question could not be answered, when status is "error".""")

    question = param.String(doc="""
        The question that was asked.""")

    source = param.ClassSelector(class_=Source, allow_None=True, doc="""
        The Source the question was asked of.""")

    spec = param.Dict(default=None, allow_None=True, doc="""
        The Vega-Lite specification of the chart, if a Vega-Lite chart was made.""")

    sql = param.String(default=None, allow_None=True, doc="""
        The SQL query that produced the data, if one was run.""")

    status = param.String(doc="""
        "success" or "error". On failure, error says why. Only LegacyAnswer
        can also be "planned" or "unanswerable".""")

    truncated_at = param.Integer(default=None, allow_None=True, doc="""
        The row cap the data stopped at, when the result had more rows.
        lumen.ai.configure(max_rows=...) sets the cap.""")

    cached = param.Boolean(default=False, doc="""
        Whether the answer came from configure(cache=True), with no LLM calls.""")

    usage = param.ClassSelector(class_=UsageCollector, default=None, allow_None=True, doc="""
        The tokens and, when the provider prices them, the cost of the LLM
        calls this answer made, e.g. answer.usage.input_tokens.""")

    value = param.String(default="", doc="""
        The written answer.""")

    selection = param.DataFrame(default=None, allow_None=True, doc="""
        The rows clicked or box-selected on the chart or map, which
        ask_about asks about; None when nothing is selected.""")

    result = param.Parameter(default=None, doc="""
        The answer as the type asked for with returns=, e.g. an int or a
        pydantic model; None when no type was asked for.""")

    view = param.ClassSelector(class_=View, allow_None=True, doc="""
        The chart as a Lumen View, if one was made.""")

    def __init__(
        self, llm: Llm | Model | str | None = None, data: DataT | Pipeline | None = None,
        context: AgentState | None = None, sql_failed: bool = False,
        _backend: AgentBackend | None = None, citations: tuple[Citation, ...] = (), **params,
    ):
        if "backend" in params:
            _check_options({"backend": params.pop("backend")})
        super().__init__(**params)
        self._card = None
        self._llm = llm
        self._backend = _backend
        self._citations = citations
        self._document_access = _backend.document_access if _backend is not None else None
        # Retry starts from the same chat history or verified document evidence.
        self._conversation: Chat | None = None
        self._history: tuple[list[dict[str, str]], AgentState | None] = ([], None)
        self._data = data
        self._context = context
        # Whether sql is the query that failed, rather than one that worked
        self._sql_failed = sql_failed
        self._crs_warned = False
        # The type asked for, so retry gives the answer in it too
        self._returns = None
        # What reports clicks on the chart, kept alive with the answer
        self._streams: list = []
        # What data sharing lets a model read of the agent backend's answer rows, traced in its session
        self._shown = None
        # A cache entry's pipeline and chart, without the source they query
        self._detached: tuple[_DetachedPipeline, _DetachedComponent | None] | None = None

    @property
    def citations(self) -> tuple[Citation, ...]:
        """Verified passages in reference order. Reference [1] is citations[0]."""
        return self._citations

    def open_citation(self, index: int):
        """Recheck access and open a zero-based citation as a PDF viewer or exact text."""
        if type(index) is not int or not 0 <= index < len(self.citations):
            raise IndexError("Citation index out of range.")
        from ._citation_viewer import citation_view

        return _run(citation_view(self, index), "Opening citation")

    async def arefine(self, instruction: str) -> Answer:
        """
        Ask a follow-up about a document or change a chart's colors, title
        or encodings. The agent may read the sources again. Returns a new Answer.
        """
        return await _on_loop(self._arefine(instruction))

    async def _arefine(self, instruction: str) -> Answer:
        if self._backend is None:
            raise ValueError("refine needs an answer from ask or chat.")
        return await self._followup_backend().refine(self, instruction)

    def _followup_backend(self) -> AgentBackend:
        """
        The backend a follow-up runs on: the chat's as it is now, else this
        answer's model as the caller gave it, resolved now (configure(llm=...)
        reaches it; an explicit pydantic-ai model stays itself), on its data's
        current table and filters at the current row ceiling. A document
        answer goes on with the model it resolves to now too (see
        _document_backend). Resolve it once per follow-up.
        """
        if self._conversation is not None:
            return self._conversation._backend()
        if self._document_access is not None:
            return _document_backend(self._backend, self._llm)
        data = self._followup_data()
        return _data_backend(data, *_resolve(data), self._llm)

    def _followup_data(self) -> Source | Pipeline:
        """What a follow-up outside a chat asks: the Source or Pipeline as it is now, else the copy this answer read."""
        return self._data if isinstance(self._data, Source | Pipeline) else self.source

    def _carries_over(self, identity: tuple) -> bool:
        """
        Whether this answer's reply, SQL, rows and selection may go on to a
        follow-up under identity (see AgentState.carries_to); an answer made
        by hand records no model or data to tell.
        """
        context = self._context
        return not isinstance(context, AgentState) or context.carries_to(identity)

    def refine(self, instruction: str) -> Answer:
        """Follow up and return the new Answer. See arefine."""
        first = "Reading documents" if self._document_access is not None else "Revising the chart"
        return _run(self._arefine(instruction), first)

    def _copy(self, backend: AgentBackend | None, data: DataT | Pipeline | None, **values) -> Answer:
        """This answer with its own spec, result, plan and messages, bound to backend and data, no calls counted."""
        from ..agent.headless import copy_frame

        result = self.result
        values = {
            **{key: value for key, value in self.param.values().items() if key != "name"},
            "plan": deepcopy(self.plan), "spec": deepcopy(self.spec),
            "result": deepcopy(result) if _plain_result(result) else copy_frame(result, strict=True),
            "selection": copy_frame(self.selection, strict=True),
            "source": None if backend is None else backend.source, **values,
        }
        # The cache must not keep a session open or share one; the hit's messages
        # were written for the caller's model and data, which the cache key matched
        # The cache key holds every part of the identity but the client object, so the hit is the
        # caller's: made for their model client, data, tables, ceiling and sharing level
        context = self._context
        if context is not None:
            scope = None if backend is None else backend.identity()
            context = AgentState(None, deepcopy(context.seen), scope)
        copy = Answer(
            **values, _backend=backend, context=context, data=data,
            llm=None if backend is None else backend.requested, sql_failed=self._sql_failed,
        )
        copy.param.update(cached=True, usage=UsageCollector())
        copy._returns, copy._shown = self._returns, self._shown
        return copy

    def _cache_entry(self) -> Answer | None:
        """
        This answer for the cache: no backend, model, session, caller's data
        or source, and its pipeline and chart only as a description a hit
        rebuilds on the caller's source. None for one whose pipeline the
        cache could not rebuild, which is not kept.
        """
        from ..agent.headless import plain_copy

        detached = None
        if self.pipeline is not None:
            if self._backend is None or (pipeline := _DetachedPipeline.detach(self.pipeline, self._backend.source)) is None:
                return None
            chart = None
            if self.view is not None:
                chart = _DetachedComponent.detach(self.view)
                if "kwargs" not in self.view.param:
                    # Keywords that are not params, e.g. hvPlot's responsive or grid
                    chart.settings.update(plain_copy(self.view.kwargs, strict=True))
            detached = (pipeline, chart)
        elif self.view is not None:
            return None
        entry = self._copy(None, None, pipeline=None, view=None)
        entry._detached = detached
        return entry

    def _cached_copy(self, backend: AgentBackend, data: DataT | Pipeline) -> Answer:
        """
        This cache entry as a hit for the caller: bound to its backend and data,
        which its follow-ups use, with its own pipeline on the caller's source
        and chart, so a change to one hit shows up in no other.
        """
        pipeline = view = None
        if self._detached is not None:
            detached, chart = self._detached
            pipeline = detached.attach(backend.source)
            if chart is not None:
                view = chart.attach(pipeline=pipeline)
        return self._copy(backend, data, pipeline=pipeline, view=view)

    def with_spec(self, spec: dict | str) -> Answer:
        """
        Redraw the chart from an edited spec, without the LLM or a new
        query. Takes the spec as the card's Spec section shows it, as a
        dict or as JSON or YAML text. Returns a new Answer.
        """
        if self.view is None:
            raise ValueError("This answer has no chart to redraw.")
        if isinstance(spec, str):
            # JSON is YAML too, so one parser reads either form
            spec = yaml.safe_load(spec)
        if not isinstance(spec, dict):
            raise ValueError("The spec must be a mapping of the chart's options, as JSON or YAML.")
        pipeline = self.view.pipeline
        if self.spec is not None:
            view = VegaLiteView(pipeline=pipeline, spec=spec)
        else:
            view = type(self.view)(pipeline=pipeline, **{key: value for key, value in spec.items() if key != "type"})
        # An edit can turn a chart into a scatter of every row, as an answer can
        dense = _density_view(view, pipeline)
        vega = dense is view and self.spec is not None
        view = dense
        # Drawn now, so a spec the view cannot draw fails here and not later in the card
        view.get_panel()
        return Answer(
            _backend=self._backend, context=self._context, data=self._data,
            llm=self._llm, pipeline=self.pipeline, plan=self.plan, question=self.question,
            source=self.source, spec=view.spec if vega else None, sql=self.sql,
            status=self.status, truncated_at=self.truncated_at, usage=UsageCollector(),
            value=self.value, view=view,
        )

    def to_cell(self) -> None:
        """Put answer.code into a new cell below this one, in Jupyter."""
        code = self.code
        if not code:
            raise ValueError("This answer has no chart or data to turn into code.")
        if not _in_kernel():
            raise RuntimeError("to_cell needs a Jupyter kernel. answer.code holds the code as a string.")
        # IPython is present, since this runs in a kernel
        from IPython import get_ipython
        get_ipython().set_next_input(code, replace=False)

    async def aretry(self, hint: str | None = None) -> Answer:
        """
        Ask the question again, optionally with a hint on what to change,
        e.g. after an error or a wrong result. Returns a new Answer.

        In a chat, the retry follows the conversation as it stood when this
        answer was asked, so retrying an older answer drops the turns after
        it from what later questions see.
        """
        return await _on_loop(self._aretry(hint))

    async def _aretry(self, hint: str | None = None) -> Answer:
        history, prior = self._history
        messages = [{"role": "user", "content": self.question}]
        backend = self._followup_backend()
        identity = backend.identity()
        if self._document_access is not None:
            if hint:
                messages[0]["content"] += f"\n\n{hint}"
            if self._conversation is None:
                retried, _ = await backend.respond(self.question, messages, state=prior, data=self._data)
                retried._history = self._history
                return retried
        elif hint and not self._carries_over(identity):
            # The earlier reply and its SQL went to another model, were about other data or were shared
            # under another sharing level
            messages.append({"role": "user", "content": hint})
        elif hint:
            outcome = {
                "error": f"That failed: {self.error}", "unanswerable": f"{self.value} {self.error}",
            }.get(self.status, self.value)
            if self.sql:
                outcome += f"\n\nThe SQL was:\n{self.sql}"
            messages += [{"role": "assistant", "content": outcome}, {"role": "user", "content": hint}]
        if self._conversation is not None:
            return await self._conversation._turn(
                self.question, [*history, *messages], history, prior, self._returns, backend=backend, identity=identity,
            )
        data = self._followup_data()
        return await _aask_messages(
            data, self.question, messages, self._llm, use_cache=False, returns=self._returns,
            backend=backend, identity=identity,
        )

    def retry(self, hint: str | None = None) -> Answer:
        """Ask the question again and return the new Answer. See aretry."""
        return _run(self._aretry(hint))

    @property
    def gdf(self) -> Any:
        """
        The answer's data as a GeoDataFrame with its CRS, or None when it has
        no geometry. Warns once when the geometry has no CRS but its
        coordinates look like longitude and latitude.
        """
        data = None if self.pipeline is None else self.pipeline.data
        if not is_geodataframe(data):
            return None
        if data.crs is None and not self._crs_warned and len(data):
            west, south, east, north = data.total_bounds
            if -180 <= west <= east <= 360 and -90 <= south <= north <= 90:
                warnings.warn(
                    "This geometry has no CRS but looks like longitude and latitude. "
                    "Set it with answer.gdf.set_crs('EPSG:4326') if so.", stacklevel=2,
                )
                self._crs_warned = True
        return data

    @property
    def ds(self) -> Any:
        """
        The answer's data as an xarray Dataset, for an answer about a grid,
        or None otherwise. xarray-sql builds it from the answer's query,
        so it keeps the grid's dimensions instead of a long table.
        """
        if self.pipeline is None or not isinstance(self.pipeline.source, XArraySQLSource):
            return None
        return self.pipeline.get_dataset()

    @property
    def data(self) -> Any:
        """
        The answer's data in the type it was asked with: polars or pyarrow
        for polars or pyarrow input, the GeoDataFrame of gdf for GeoPandas
        input and the Dataset of ds for xarray input, pandas otherwise.
        When the query read tables of different types, pandas.
        """
        if self.pipeline is None:
            return None
        kinds = self._input_kinds()
        if kinds == {"xarray"} and (ds := self.ds) is not None:
            return ds
        if kinds == {"geopandas"} and (gdf := self.gdf) is not None:
            return gdf
        if kinds in ({"polars"}, {"pyarrow"}):
            return self._fetch_as(*kinds)
        return as_pandas(self.pipeline.data)


    def _fetch_as(self, backend: str) -> Any:
        """
        The pipeline's data read in polars or pyarrow by DuckDB itself, with
        no pandas stop on the way. The query runs on its own, so the shared
        source is never changed and nothing watches it afterwards.
        """
        pipeline = self.pipeline
        source = pipeline.source
        if not isinstance(source, DuckDBSource) or pipeline.filters or pipeline.transforms:
            # Filters and Python transforms only run through the Pipeline, so convert its pandas data
            df = as_pandas(pipeline.data)
            if backend == "polars":
                return sys.modules["polars"].from_pandas(df)
            return sys.modules["pyarrow"].Table.from_pandas(df, preserve_index=False)
        sql = source.get_sql_expr(pipeline.table)
        for transform in pipeline.sql_transforms:
            sql = transform.apply(sql)
        return source.fetch(sql, source.table_params.get(pipeline.table), backend=backend)

    @property
    def why(self) -> str:
        """Summarize what the tools produced, without requesting model reasoning."""
        lines = []
        for step in self.trace:
            output = ", ".join(step.provides) if step.provides else step.status
            lines.append(f"{step.tool}: {step.sql or step.instruction} → {output}")
        if self.error:
            lines.append(self.error)
        return "\n".join(lines)

    @property
    def trace(self) -> list[Step]:
        """Tool calls in order, including arguments, results, timing and SQL."""
        return list(self.plan) if self.plan is not None else []

    async def aask_about(self, question: str, rows: Any = None) -> Answer:
        """
        Ask a follow-up about some rows of this answer's data: the
        selection, clicked or box-selected on the chart, unless rows says
        which (a DataFrame, a dict or list of dicts, or row positions). The
        LLM answers from the rows when they hold what is asked, and
        otherwise queries the data filtered on their values. In a chat, the
        question joins the conversation. Returns the new Answer.
        """
        return await _on_loop(self._aask_about(question, rows))

    async def _aask_about(self, question: str, rows: Any) -> Answer:
        if self._document_access is not None:
            raise ValueError("Use refine() to follow up on a document answer, not ask_about(rows=...).")
        supplied = _supplied(rows)
        if supplied is None and rows is None and (self.selection is None or self.selection.empty):
            raise ValueError("Nothing is selected. Click a point on the chart, or pass rows=.")
        # One sharing level from before the backend is resolved and any row is read until the request is
        # sent: a change in between, even while the rows are formatted, stops the turn before it sends
        with held_policy(sharing_level()) as policy:
            # Refused before the model or data is resolved, which an answer made by hand has none of
            require_row_sharing()
            backend = self._followup_backend()
            identity = backend.identity()
            if identity_level(identity) != policy.level:
                policy.changed = True
            carries = self._carries_over(identity)
            if supplied is None and not carries:
                # The selection and the rows by position belong to the model and data this answer was
                # made for, so they are not even read under another identity. The caller's own rows
                # go under any.
                raise ValueError(
                    "The model, data or sharing settings changed since this answer was made, so its selection "
                    "and rows are not sent. Select on a new answer, or pass the rows as a DataFrame or dicts."
                )
            content = about(question, self._selected(rows) if supplied is None else supplied)
            if self._conversation is not None:
                return await self._conversation._aask(question, content=content, backend=backend, identity=identity)
            messages = []
            if carries:
                outcome = self.value + (f"\n\nThe SQL was:\n{self.sql}" if self.sql else "")
                messages += [{"role": "user", "content": self.question}, {"role": "assistant", "content": outcome}]
            messages.append({"role": "user", "content": content})
            data = self._followup_data()
            return await _aask_messages(data, question, messages, self._llm, backend=backend, identity=identity)

    def ask_about(self, question: str, rows: Any = None) -> Answer:
        """Ask a follow-up about the selected rows and return the Answer. See aask_about."""
        return _run(self._aask_about(question, rows))

    def _selected(self, rows: Any) -> pd.DataFrame:
        """The rows of this answer a question is about, as a DataFrame: the selection, or rows by position."""
        if rows is None:
            return self.selection
        if self.pipeline is None:
            raise ValueError("This answer has no data to pick rows from.")
        return as_pandas(self.pipeline.data).iloc[list(rows)]

    async def _ask_from_box(self, question: str) -> Any:
        """Ask from the card's box; in the chat widget the answer joins the conversation."""
        answer = await self.aask_about(question)
        chat = self._conversation
        if chat is not None and chat._interface is not None:
            chat._interface.send(answer.question, user="User", respond=False)
            chat._interface.send(answer.__panel__(), user="Lumen", respond=False)
            return None
        return answer.__panel__()

    def compile(self, params: list[str] | None = None) -> Callable[..., Any]:
        """
        The answer's query as a function that runs without an LLM.

        Each name in params is a column the query compares with values,
        e.g. ``year = 2008``, ``year BETWEEN 2008 AND 2009`` or
        ``island IN ('Biscoe', 'Dream')``; it becomes a keyword argument
        that defaults to those values, a pair for BETWEEN and a list for
        IN. ``f()`` gives this answer's data and ``f(year=2009)`` the same
        query for 2009, in the type the question was asked with. Values
        are bound as query parameters, never written into the SQL.
        """
        if not self.sql or self._sql_failed or self.source is None:
            raise ValueError("This answer has no query that worked to compile.")
        # The query can read tables an earlier step made, which only the
        # pipeline's source holds
        source = self.source if self.pipeline is None else self.pipeline.source
        if not isinstance(source, DuckDBSource):
            # DuckDB named parameters only; other engines bind differently
            raise ValueError("compile needs a DuckDB source, such as one from lumen.read.")
        try:
            tree = sqlglot.parse_one(self.sql, read="duckdb")
        except sqlglot.errors.ParseError as e:
            raise ValueError(f"The answer's query could not be parsed for compile: {e}") from e
        defaults: dict[str, Any] = {}
        binders: dict[str, Callable[[Any], dict[str, Any]]] = {}
        for i, name in enumerate(params or []):
            nodes = [
                node for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In, exp.Between)
                if isinstance(node.this, exp.Column) and node.this.name == name
            ]
            values = {_literals(node) for node in nodes} - {None}
            if not values:
                compared = sorted({
                    node.this.name for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In, exp.Between)
                    if isinstance(node.this, exp.Column) and _literals(node) is not None
                })
                raise ValueError(f"The query compares no column {name!r} with a value. It compares: {', '.join(compared) or 'none'}.")
            if len(values) > 1:
                raise ValueError(f"The query compares {name!r} with different values in different places, so one argument cannot stand for them.")
            (kind, default), = values
            defaults[name] = {"in": list, "between": tuple}.get(kind, lambda value: value)(default)
            # Columns can have names a parameter cannot, e.g. with spaces
            for node in nodes:
                _parameterize(node, kind, f"p{i}")
            binders[name] = _binder(kind, f"p{i}")
        # Without parameters the query runs as written, untouched by sqlglot
        sql = tree.sql("duckdb") if params else self.sql
        if _settings["max_rows"] is not None:
            # The same row cap as the answer's own data
            sql = SQLLimit(limit=_settings["max_rows"], write="duckdb").apply(sql)
        kinds = self._input_kinds()

        def run(**kwargs: Any) -> Any:
            unknown = set(kwargs) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown arguments {sorted(unknown)}; this query takes {sorted(defaults)}.")
            bound: dict[str, Any] = {}
            for name, value in {**defaults, **kwargs}.items():
                bound.update(binders[name](value))
            return _as_input_type(source.execute(sql, bound), kinds)

        if all(name.isidentifier() for name in defaults):
            # A column such as "body mass" can still be passed with **{...}
            run.__signature__ = inspect.Signature([
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value) for name, value in defaults.items()
            ])
        run.__doc__ = f"{self.question}\n\n{sql}"
        run.sql = sql
        return run

    def _input_kinds(self) -> set[str]:
        """The libraries of the tables this answer's query read."""
        return _read_kinds(self.source, self.sql)

    def to_file(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """
        Write the answer's data to a file, in the format its extension names:
        ``.parquet`` (GeoParquet when the data has geometry), ``.geojson``,
        ``.gpkg`` and ``.csv`` for tables, ``.zarr`` and ``.nc`` for grids.
        Raises FileExistsError for a path that exists unless ``overwrite``
        is set, and warns when the data was cut at ``max_rows``. Returns
        the path.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists. Pass overwrite=True to replace it.")
        if self.truncated_at is not None:
            warnings.warn(
                f"The answer's data stops at the first {self.truncated_at:,} rows, so the file holds only those. "
                "Raise it with lumen.ai.configure(max_rows=...).",
                stacklevel=2,
            )
        if suffix in (".zarr", ".nc"):
            ds = self.ds
            if ds is None:
                raise ValueError(f"{suffix} files hold grids, and this answer is a table. Use .parquet or .csv.")
            if suffix == ".zarr":
                # Consolidated metadata is not part of the Zarr 3 format
                ds.to_zarr(path, mode="w", consolidated=False)
            else:
                ds.to_netcdf(path)
            return path
        if self.pipeline is None:
            raise ValueError("This answer has no data to write.")
        gdf = self.gdf
        data = gdf if gdf is not None else as_pandas(self.pipeline.data)
        if suffix == ".parquet":
            data.to_parquet(path)
        elif suffix in (".geojson", ".gpkg"):
            if gdf is None:
                raise ValueError(f"{suffix} files hold geometry, and this answer has none. Use .parquet or .csv.")
            gdf.to_file(path, driver="GeoJSON" if suffix == ".geojson" else "GPKG")
        elif suffix == ".csv":
            data.to_csv(path, index=False)
        else:
            raise ValueError(f"Cannot write {suffix!r} files. Use .parquet, .geojson, .gpkg, .csv, .zarr or .nc.")
        return path

    def map(self) -> Any:
        """
        An interactive map of the answer's geometry: lonboard's when it is
        installed, otherwise hvPlot's, on a basemap when geoviews is installed.
        """
        gdf = self.gdf
        if gdf is None:
            raise ValueError("This answer has no geometry to map.")
        if importlib.util.find_spec("lonboard") is not None:
            # Deferred: lonboard is optional, and heavy to import
            from lonboard import viz
            m = viz(gdf)
            for layer in m.layers:
                layer.observe(lambda change: setattr(
                    self, "selection", None if change.new is None else gdf.iloc[[change.new]]
                ), names="selected_index")
            return m
        if importlib.util.find_spec("geoviews") is not None:
            return gdf.hvplot(geo=True, tiles="OSM")
        return gdf.hvplot()

    @property
    def chart(self) -> Any:
        """
        The chart as an object to keep working with: an Altair Chart for a
        Vega-Lite answer, the HoloViews object for an hvPlot one, so it can
        be composed with ``+`` and ``*`` or restyled with ``.opts``. None
        when the answer has no chart.
        """
        if self.view is None:
            return None
        if self.spec is None:
            return self.view.get_plot(self.view.get_data())
        try:
            # Deferred: altair is optional
            import altair as alt
        except ImportError as e:
            raise ImportError(
                "answer.chart needs altair for a Vega-Lite chart: pip install altair. "
                "answer.to_vega() gives the spec without it."
            ) from e
        spec = self.to_vega()
        # Chart.from_dict only takes single-view specs
        kinds = {"layer": "LayerChart", "facet": "FacetChart", "repeat": "RepeatChart",
                 "hconcat": "HConcatChart", "vconcat": "VConcatChart", "concat": "ConcatChart"}
        kind = next((name for key, name in kinds.items() if key in spec), "Chart")
        return getattr(alt, kind).from_dict(spec)

    def to_vega(self) -> dict:
        """
        The chart as a self-contained Vega-Lite spec, data inlined. An
        hvPlot map is given as a Vega-Lite map of its geometry.
        """
        if (spec := self._vega_lite_spec() or self._geoshape_spec()) is None:
            raise ValueError("This answer has no Vega-Lite chart; answer.chart gives an hvPlot one.")
        return spec

    def tweak(self) -> Any:
        """
        Open the chart in hvPlot's explorer, preloaded with its kind, axes,
        colours and map settings, to adjust by hand. A Vega-Lite chart opens
        as the matching hvPlot kind. ``.settings()`` on the
        result gives the hvPlot keywords, ``.hvplot()`` the plot.
        """
        if not isinstance(self.view, hvPlotView | VegaLiteView):
            raise ValueError("This answer has no chart to tweak.")
        settings = _explorer_settings(self.view)
        if self.view.pipeline.data.empty:
            raise ValueError("This answer's query returned no rows, so there is nothing to tweak.")
        return hvPlotUIView(pipeline=self.view.pipeline, **settings).get_panel()

    def explore(self, **params) -> Any:
        """Open the conversation's dashboard in FlowDash's Explore view."""
        if self._backend is None:
            raise ValueError("explore needs an answer from ask or chat.")
        return self._followup_backend().explore(self, **params)

    def export(self, directory: str | Path) -> Path:
        """
        Write this answer as a script that reruns it without an LLM.

        Writes ``answer.py`` and, for data held in memory, one Parquet file
        per table under ``data/``, so the script stays small however large
        the data is. Returns the path of the script.
        """
        component = self._rebuilt()
        if component is None:
            raise ValueError("This answer has no chart or data to export.")
        directory = Path(directory)
        data_dir = directory / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with config.param.update(serializer="csv"):
            spec = component.to_spec()
        _write_tables(spec, data_dir)
        cell, extension = format_output(
            component, spec=spec,
            load_spec='yaml.safe_load(yaml_spec.replace("$LUMEN_DATA", str(Path(__file__).parent / "data")))',
        )
        (preamble,) = make_preamble("from pathlib import Path\n", extensions=[extension] if extension else [])
        script = directory / "answer.py"
        script.write_text(f"{preamble.source}\n\n{cell.source}\n")
        return script

    def _rebuilt(self) -> View | Pipeline | None:
        """The chart, or else the data, that code and export rebuild."""
        if joins_grids(self.source) or joins_grids(self.pipeline and self.pipeline.source):
            raise ValueError(
                "This answer's data joins xarray data into DuckDB, and those tables live only "
                "in memory, so they cannot be rebuilt from a spec. Read the xarray data on its "
                "own for answer.code and answer.export."
            )
        return self.view if self.view is not None else self.pipeline

    @property
    def code(self) -> str:
        """
        Python that rebuilds the chart, or else the data, with Lumen alone.

        No LLM is called. In-memory data is embedded in the spec, so the
        code runs anywhere Lumen is installed; for a large table use
        ``export``, which keeps the data in Parquet files beside a small
        script. File-based sources keep their absolute paths. Source specs
        go in as they are, so a database URI or initializer holding a
        password ends up in the code.
        """
        component = self._rebuilt()
        if component is None:
            return ""
        cell, extension = format_output(component)
        if cell is None:
            return ""
        (preamble,) = make_preamble("", extensions=[extension] if extension else [])
        return f"{preamble.source}\n\n{cell.source}"

    def __repr__(self) -> str:
        first_line = self.value.strip().splitlines()[0] if self.value.strip() else ""
        return f"Answer(status={self.status!r}, value={first_line!r})"

    def __panel__(self):
        if self._document_access is not None:
            # A prior display may contain an opened PDF. Never reuse that viewer.
            return Column(*self._card_parts(), sizing_mode="stretch_width")
        if self._card is None:
            self._card = Column(*self._card_parts())
        return self._card

    def _card_parts(self) -> list:
        if self.status in ("error", "unanswerable"):
            # The data lacking what was asked is not a failure, so it is not red
            severity = "info" if self.status == "unanswerable" else "error"
            parts = [text_alert(self.error, severity=severity, title=self.value, sizing_mode="stretch_width")]
            if self.sql:
                parts.append(Card(
                    markdown_pane(code_block(self.sql, "sql")), title="Failed SQL" if self._sql_failed else "SQL",
                    collapsed=not self._sql_failed, sizing_mode="stretch_width",
                ))
        else:
            if self._document_access is not None:
                from ._citation_viewer import document_parts

                parts = document_parts(self)
            else:
                parts = [_text_markdown(self.value, sizing_mode="stretch_width")] if self.value else []
            if self.view is not None:
                parts.append(self._chart_part(self.view))
                parts.append(ask_box(self, self._ask_from_box))
            if self._cap_note:
                parts.append(text_alert(self._cap_note, severity="info", sizing_mode="stretch_width"))
            if self.sql:
                parts.append(Card(
                    markdown_pane(code_block(self.sql, "sql")), title="SQL", collapsed=True,
                    sizing_mode="stretch_width",
                ))
            if (chart_spec := self._chart_spec()) is not None:
                parts.append(self._spec_card(*chart_spec, chart_index=1 if self.value else 0))
        if self._steps_text:
            parts.append(Card(
                _text_markdown(self._steps_text, sizing_mode="stretch_width"), title="Steps", collapsed=True,
                sizing_mode="stretch_width",
            ))
        if self._usage_note:
            parts.append(self._usage_pane())
        return parts

    @property
    def _steps_text(self) -> str:
        lines = []
        for i, step in enumerate(self.trace, 1):
            timing = f" · {step.seconds:.2f} s" if step.seconds is not None else ""
            provided = f" → {', '.join(step.provides)}" if step.provides else ""
            lines.append(f"{i}. **{step.tool}**{provided} · {step.status}{timing}")
        return "\n".join(lines)

    @property
    def _usage_note(self) -> str:
        """One line on what the answer cost, or nothing when no call was counted."""
        if self.cached:
            return "From the answer cache, no LLM calls"
        if self.usage is None or not self.usage.records:
            return ""
        note = f"{self.usage.input_tokens:,} in / {self.usage.output_tokens:,} out tokens"
        if self.usage.cost_usd is not None:
            note += f" · ${self.usage.cost_usd:.4f}"
        return note

    def _usage_pane(self) -> Markdown:
        return Markdown(
            self._usage_note, sizing_mode="stretch_width", margin=(0, 10),
            styles={"font-size": "0.8em", "opacity": "0.7"},
        )

    def _chart_part(self, view: View):
        try:
            # Drawn here, because inside the card a failure only becomes a
            # notification once the chat UI has turned those on, and a
            # notebook shows none, so the chart would just be missing
            view.get_panel()
        except Exception as e:
            return text_alert(
                f"{type(e).__name__}: {e}", title="The chart could not be drawn",
                severity="error", sizing_mode="stretch_width",
            )
        self._streams += watch_clicks(view, lambda rows: setattr(self, "selection", rows))
        if isinstance(view, hvPlotView) and view.kwargs.get("responsive"):
            # A responsive plot stretches to its container, and a notebook
            # output has no height to give it, so it would collapse
            return Column(view, min_height=400, sizing_mode="stretch_both")
        return view

    def _spec_card(self, language: str, text: str, chart_index: int) -> Card:
        """
        The chart's spec as a code block, which has a copy button, and an
        Edit button that swaps in an editor to change the spec and redraw.
        Unlike with_spec, which returns a new Answer, a redraw here changes
        this answer, since the card shows it.
        """
        code = markdown_pane(code_block(text, language), sizing_mode="stretch_width")
        edit = Button(label="Edit", icon="edit", variant="outlined")
        editor = CodeEditor(
            value=text, language=language, sizing_mode="stretch_width", visible=False,
            theme="github_dark" if pn.config.theme == "dark" else "github_light_default",
            height=min(400, 16 * (text.count("\n") + 1) + 24),
        )
        error = Alert(severity="error", visible=False, sizing_mode="stretch_width")
        redraw = Button(label="Redraw", icon="refresh", variant="contained")
        cancel = Button(label="Cancel", variant="text")
        actions = Row(redraw, cancel, visible=False)

        def editing(on: bool):
            code.visible = edit.visible = not on
            editor.visible = actions.visible = on
            if not on:
                error.visible = False

        def start(event):
            editor.value = self._chart_spec()[1]
            editing(True)

        def apply(event):
            try:
                redrawn = self.with_spec(editor.value)
            except Exception as e:
                error.param.update(object=escape_markdown(f"{type(e).__name__}: {e}"), visible=True)
                return
            # The card shows this answer, so it takes the redrawn chart
            self.param.update(spec=redrawn.spec, view=redrawn.view)
            self._card[chart_index] = self._chart_part(redrawn.view)
            spec_language, spec_text = self._chart_spec()
            code.object = code_block(spec_text, spec_language)
            editing(False)

        edit.on_click(start)
        redraw.on_click(apply)
        cancel.on_click(lambda event: editing(False))
        return Card(code, edit, editor, error, actions, title="Spec", collapsed=True, sizing_mode="stretch_width")

    def _chart_spec(self) -> tuple[str, str] | None:
        """
        The spec the chart was drawn from, as (language, text): JSON for
        Vega-Lite, the view's YAML for hvPlot. Data values are left out,
        so a large result does not flood it.
        """
        if self.view is None:
            return None
        if self.spec is not None:
            return "json", json.dumps(_without_values(self.spec), indent=2, default=str)
        spec = {key: value for key, value in self.view.to_spec().items() if key != "pipeline"}
        return "yaml", yaml.safe_dump(spec, sort_keys=False).strip()

    def _vega_lite_spec(self) -> dict | None:
        """The chart as a self-contained Vega-Lite spec, data inlined."""
        if self.spec is None:
            return None
        spec = dict(self.view.get_panel().object)
        data = spec.get("data")
        # A spec can bring its own data, e.g. a topojson url for a map
        if isinstance(data, dict) and "values" in data:
            spec["data"] = dict(data, values=_records(data["values"]))
        if isinstance(spec.get("datasets"), dict):
            spec["datasets"] = {name: _records(values) for name, values in spec["datasets"].items()}
        if any(key in spec for key in ("facet", "repeat", "concat", "hconcat", "vconcat")):
            # Vega-Lite allows no top-level size on these; their views size themselves
            spec.pop("width", None)
            spec.pop("height", None)
            return spec
        for dim, size in (("width", 600), ("height", 400)):
            if spec.get(dim, "container") == "container":
                spec[dim] = size
        return spec

    def _geoshape_spec(self) -> dict | None:
        """
        The answer's geometry as a Vega-Lite map, for answers drawn with
        hvPlot, which have no static form of their own.
        """
        gdf = self.gdf
        if gdf is None or not len(gdf):
            return None
        if gdf.crs is not None and not gdf.crs.is_geographic:
            # Vega's projections expect longitude and latitude
            gdf = gdf.to_crs("EPSG:4326")
        fields = [c for c in gdf.columns if c != gdf.geometry.name]
        numeric = [c for c in fields if pd.api.types.is_numeric_dtype(gdf[c])]
        encoding: dict[str, Any] = {"tooltip": [{"field": f"properties.{c}", "title": c} for c in fields]}
        if numeric:
            encoding["color"] = {"field": f"properties.{numeric[0]}", "type": "quantitative", "title": numeric[0]}
        return {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "data": {"values": geometry_to_geojson(gdf, clockwise=True)["features"]},
            "mark": {"type": "geoshape", "stroke": "white", "strokeWidth": 0.5},
            "projection": {"type": "mercator"},
            "encoding": encoding,
            "title": self.question,
            "width": 600,
            "height": 400,
        }

    def _chart_bundle(self) -> dict | None:
        """The chart as interactive Vega-Lite, with a PNG for viewers that cannot run it."""
        if (spec := self._vega_lite_spec() or self._geoshape_spec()) is None:
            return None
        title = spec.get("title", "")
        if isinstance(title, dict):
            title = title.get("text", "")
        return {
            "application/vnd.vegalite.v5+json": spec,
            "image/png": base64.b64encode(Vega(spec).export("png", scale=2)).decode(),
            "text/plain": f"<Vega-Lite chart: {title}>",
        }

    @property
    def _text(self) -> str:
        """The written answer, followed by the error or the row cap note."""
        return "\n\n".join(part for part in (self.value, self.error, self._cap_note) if part)

    @property
    def _cap_note(self) -> str:
        """Notes on how much of the data the answer holds and draws."""
        notes = []
        if self.truncated_at is not None:
            notes.append(
                f"The data stops at the first {self.truncated_at:,} rows. "
                "Use lumen.ai.configure(max_rows=...) for more, or None for every row."
            )
        rows = 0 if self.pipeline is None or self.view is None else len(self.pipeline.data)
        dense = isinstance(self.view, hvPlotView) and (self.view.datashade or self.view.kwargs.get("rasterize"))
        if dense and self.view.kind in ("scatter", "points", "line"):
            # A rasterized grid is cells drawn at screen resolution, not points
            shown = "blending the categories where they overlap" if self.view.by else "so each pixel shows how many fall there"
            notes.append(f"The chart draws {rows:,} points as a density image, {shown}.")
        if isinstance(self.view, hvPlotView) and self.view.groupby and self.pipeline is not None:
            # A static output shows no slider, so say there is one
            steps = ", ".join(f"{self.pipeline.data[col].nunique()} {col} steps" for col in self.view.groupby if col in self.pipeline.data)
            if steps:
                notes.append(f"The chart has a slider over {steps}.")
        if rows > LARGE_POINTS and _point_chart(self.view) is not None:
            notes.append(
                f"The chart draws all {rows:,} points, which can be slow. "
                "Install datashader to draw them as a density image instead."
            )
        return " ".join(notes)

    def _sql_html(self) -> str:
        # A failed query is what the reader needs to see, so it starts open
        if self._sql_failed:
            return f"<details open><summary>Failed SQL</summary><pre><code>{html.escape(self.sql)}</code></pre></details>"
        return f"<details><summary>SQL</summary><pre><code>{html.escape(self.sql)}</code></pre></details>"

    def _prose(self, text: str) -> str:
        # Document text is untrusted. Keep even model-quoted markup inert in Markdown exports.
        if self._document_access is not None and text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            return "    " + text.replace("\n", "\n    ")
        return text

    def _static_bundle(self, chart: dict | None) -> dict:
        # A viewer shows one mime type per output, so the HTML carries the
        # whole card (answer, chart, SQL) and is what notebook viewers prefer
        sql = f"\n\n{code_block(self.sql, 'sql')}" if self.sql else ""
        chart_spec = self._chart_spec()
        if chart_spec is not None:
            sql += f"\n\n{code_block(chart_spec[1], chart_spec[0])}"
        bundle = {"text/plain": repr(self), "text/markdown": f"{inert_markdown(self._prose(self._text))}{sql}"}
        prose = self._prose(self.value)
        card = [_MARKDOWN.render(prose)] if prose else []
        if self.error:
            card.append(f"<pre>{html.escape(self.error)}</pre>")
        if chart is not None:
            bundle.update({k: v for k, v in chart.items() if k != "text/plain"})
            # Rendered at twice the size for sharpness, shown at the spec
            # width; a faceted or concatenated chart has none of its own
            size = _image_width(chart["application/vnd.vegalite.v5+json"].get("width"))
            card.append(f'<img src="data:image/png;base64,{chart["image/png"]}"{size} style="max-width: 100%">')
        if self._cap_note:
            card.append(f"<p><em>{html.escape(self._cap_note)}</em></p>")
        if self.sql:
            card.append(self._sql_html())
        if chart_spec is not None:
            card.append(f"<details><summary>Spec</summary><pre><code>{html.escape(chart_spec[1])}</code></pre></details>")
        if self._steps_text:
            card.append(f"<details><summary>Steps</summary>{_MARKDOWN.render(self._steps_text)}</details>")
        if self._usage_note:
            card.append(f"<p><small>{html.escape(self._usage_note)}</small></p>")
            bundle["text/markdown"] += f"\n\n*{self._usage_note}*"
        bundle["text/html"] = inert_html("\n".join(card))
        return bundle

    def _repr_mimebundle_(self, include=None, exclude=None):
        if not _in_kernel():
            return self._static_bundle(self._chart_bundle())
        _load_extensions()
        try:
            bundle = self.__panel__()._repr_mimebundle_(include, exclude)
        except ImportError:
            # VS Code renders Panel through jupyter_bokeh, which may be missing
            bundle = None
        if bundle is not None:
            return bundle
        if self._document_access is not None:
            return self._static_bundle(None)
        # Panel cannot render here, but notebook front-ends draw Vega-Lite
        # themselves, so the chart goes out as its own output and keeps its
        # tooltips. IPython is present, since this runs in a kernel.
        from IPython.display import display
        if self._text:
            # Front-ends render raw HTML and math in either rich type, so both are inert
            text_html = inert_markdown(self._text)
            display({"text/html": text_html, "text/markdown": text_html, "text/plain": self._text}, raw=True)
        if (chart := self._chart_bundle()) is not None:
            display(chart, raw=True)
        if not self.sql:
            return {"text/plain": ""}
        return {
            "text/markdown": code_block(self.sql, "sql"),
            "text/html": self._sql_html(),
            "text/plain": self.sql,
        }
