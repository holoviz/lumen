from __future__ import annotations

import asyncio
import contextlib
import datetime
import decimal
import fnmatch
import hashlib
import json
import os
import re
import shutil
import threading
import uuid
import warnings
import weakref

from collections import OrderedDict, defaultdict
from collections.abc import Callable
from concurrent import futures
from contextvars import ContextVar
from functools import lru_cache, wraps
from itertools import product
from os.path import basename
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)
from urllib.parse import quote, urlparse

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore
import requests

try:
    import aiohttp
except ImportError:
    aiohttp = None

from panel.io.cache import _generate_hash

from ..base import MultiTypeComponent
from ..config import config
from ..filters.base import Filter
from ..state import state
from ..transforms.base import Filter as FilterTransform, Transform
from ..transforms.sql import (
    ARRAY_AGG_DISTINCT_DIALECTS, NO_BOOLEAN_LITERALS, SQLCount, SQLDistinct,
    SQLFilter, SQLLimit, SQLMinMax, SQLSample, SQLSchemaStats, SQLSelectFrom,
    SQLTransform,
)
from ..util import (
    DATAFRAME_BACKENDS, as_narwhals, collect_lazy, get_dataframe_schema,
    is_lazyframe, is_narwhals, is_ref, merge_schemas, to_backend,
)
from ..validation import ValidationError, match_suggestion_message

if TYPE_CHECKING:
    from dask.dataframe import DataFrame as dDataFrame, Series as dSeries
    from panel.viewable import Viewable
    from pydantic_ai.models import Model

    from ..ai.llm import Llm
    from ..notebook.answer import Answer, Answers, Chat
    from ..notebook.checks import CheckResult
    from ..notebook.overview import Overview

    DataFrame = pd.DataFrame | dDataFrame
    Series = pd.Series | dSeries

    DataFrameTypes: tuple[type, ...]
    try:
        import dask.dataframe as dd
        DataFrameTypes = (pd.DataFrame, dd.DataFrame)
    except ImportError:
        dd = None  # type: ignore
        DataFrameTypes = (pd.DataFrame,)


_SOURCE_ROOT: ContextVar[Path | None] = ContextVar('lumen_source_root', default=None)

# Keep locks off Source instances so they can still be copied and pickled.
_SCHEMA_LOCKS = weakref.WeakKeyDictionary()


@contextlib.contextmanager
def source_root(root: Path | None):
    """Default cache root for sources a factory builds, including outside a Panel session."""
    token = _SOURCE_ROOT.set(root)
    try:
        yield
    finally:
        _SOURCE_ROOT.reset(token)


def cached(method, locks=None):
    """
    Adds caching to a Source.get query.

    Returns
    -------
    Returns method wrapped in caching functionality.
    """
    if locks is None:
        locks = weakref.WeakKeyDictionary()
    @wraps(method)
    def wrapped(self, table, **query):
        if self._supports_sql and not self.cache_per_query and 'sql_transforms' in query:
            raise RuntimeError(
                'SQLTransforms cannot be used on a Source with cache_per_query '
                'being disabled. Ensure you set `cache_per_query=True`.'
            )
        # setdefault, so concurrent first calls share one lock per table.
        lock = locks.setdefault(self, {}).setdefault(table, threading.RLock())
        cache_query = query if self.cache_per_query else {}
        with lock:
            df, no_query = self._get_cache(table, **cache_query)
            generation = self._cache_generation
        if df is None:
            if not self.cache_per_query and (hasattr(self, 'dask') or hasattr(self, 'use_dask')):
                cache_query['__dask'] = True
            df = method(self, table, **cache_query)
            with lock:
                # A refresh while the query ran makes its result stale.
                if self._cache_generation == generation:
                    self._set_cache(df, table, **cache_query)
        filtered = df
        if (not self.cache_per_query or no_query) and query:
            filtered = FilterTransform.apply_to(
                df, conditions=list(query.items())
            )
        collected = collect_lazy(filtered)
        if collected is not filtered:
            # A lazy frame answers to collect, not compute, so it would
            # otherwise sail past the dask branch below and fail much later.
            return collected
        if getattr(self, 'dask', False) or not hasattr(filtered, 'compute'):
            return filtered
        return filtered.compute()
    return wrapped


def _scratch_path(path: Path) -> Path:
    """A unique path next to ``path`` to write to before moving it into place."""
    return path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _replace_path(tmp: Path, path: Path) -> None:
    """Move ``tmp`` to ``path`` in one step; a directory (dask's parquet) replaces what was there."""
    if tmp.is_dir() or path.is_dir():
        _remove_path(path)
    os.replace(tmp, path)


def _write_atomically(path: Path, write: Callable[[Path], Any]) -> None:
    """
    Call ``write`` with a scratch path next to ``path`` and move the result into
    place, so other sessions sharing the directory never read a partial file.
    """
    tmp = _scratch_path(path)
    try:
        write(tmp)
        _replace_path(tmp, path)
    finally:
        _remove_path(tmp)


def _read_cache_file(path: Path) -> DataFrame:
    # A sidecar records which dataframe library wrote the file, so a warm
    # cache hands back the same kind of frame the cold path produced rather
    # than silently switching everything to pandas.
    sidecar = path.with_suffix('.backend')
    backend = sidecar.read_text() if sidecar.is_file() else None
    if backend is not None:
        try:
            nw.Implementation.from_backend(backend).to_native_namespace()
        except Exception:
            # The library that wrote this cache is no longer installed.
            # Parquet is portable, so read it as pandas.
            backend = None
    if backend is None:
        return pd.read_parquet(path)
    return nw.read_parquet(str(path), backend=backend).to_native()


def _schema_locks(source):
    locks = _SCHEMA_LOCKS.get(source)
    if locks is None:
        locks = _SCHEMA_LOCKS.setdefault(source, (threading.RLock(), defaultdict(threading.RLock)))
    return locks


def _schema_json_value(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return str(value)


def cached_schema(method):
    @wraps(method)
    def wrapped(self, table: str | None = None, limit: int | None = None, shuffle: bool = False):
        if table is None:
            return {name: wrapped(self, name, limit, shuffle) for name in self.get_tables()}
        if limit is not None or shuffle or not self.cache_schema:
            return method(self, table, limit, shuffle)

        lock, table_locks = _schema_locks(self)
        with lock:
            schema = self._get_schema_cache()
            if table in schema:
                return schema[table]
            table_lock = table_locks[table]

        # Serialize loads of the same table, but let different tables query in parallel.
        with table_lock:
            with lock:
                if table in self._schema_cache:
                    return self._schema_cache[table]
                generation = self._schema_generation
            entry = method(self, table, limit, shuffle)
            with lock:
                if generation == self._schema_generation:
                    self._set_schema_cache({table: entry})
            return entry
    return wrapped


def _is_empty_metadata(value) -> bool:
    return value is None or (isinstance(value, str) and not value)


def _as_column_metadata(value) -> dict:
    """
    Normalizes a column entry, treating a plain string as its description.
    """
    if isinstance(value, str):
        return {'description': value} if value else {}
    return dict(value) if isinstance(value, dict) else {}


def _merge_column_metadata(generated, user: dict) -> dict:
    """
    Fills missing or empty keys of the generated column entries from the
    user column entries. User columns that are not among the generated
    columns are skipped, unless no columns were generated at all.
    """
    columns = dict(generated) if isinstance(generated, dict) else {}
    known = set(columns)
    for column, value in user.items():
        if known and column not in known:
            continue
        merged = _as_column_metadata(columns.get(column))
        for key, user_value in _as_column_metadata(value).items():
            if _is_empty_metadata(merged.get(key)):
                merged[key] = user_value
        columns[column] = merged
    return columns


def _apply_descriptions(generated: dict, described: dict) -> None:
    """
    Writes what describe() set over the generated metadata, so a user's
    words replace a description the database already had.
    """
    if "description" in described:
        generated["description"] = described["description"]
    columns = generated.setdefault("columns", {})
    for column, entry in described.get("columns", {}).items():
        columns[column] = {**_as_column_metadata(columns.get(column)), **entry}


def _merge_user_metadata(generated: dict, user: dict) -> None:
    """
    Merges user supplied table metadata into the generated metadata,
    filling keys that are missing or empty, including per-column entries.
    """
    for key, value in user.items():
        if key == 'columns' and isinstance(value, dict):
            generated[key] = _merge_column_metadata(generated.get(key), value)
        elif _is_empty_metadata(generated.get(key)):
            generated[key] = value


def cached_metadata(method):
    @wraps(method)
    def wrapped(self, table: str | list[str] | None = None):
        if table is None:
            tables = self.get_tables()
        elif isinstance(table, str):
            tables = [table]
        else:
            tables = table
        lock, _ = _schema_locks(self)
        with lock:
            metadata = self._get_metadata_cache()
            if isinstance(table, str) and table in metadata:
                return metadata[table]
            generation = self._schema_generation
            missing = [t for t in tables if t not in metadata]
            result = {t: metadata[t] for t in tables if t in metadata}
        if not missing:
            return result
        entries = method(self, missing)
        with lock:
            if generation == self._schema_generation:
                self._set_metadata_cache(entries)
        if isinstance(table, str):
            return entries[table]
        result.update(entries)
        return {t: result[t] for t in tables}
    return wrapped


class Source(MultiTypeComponent):
    """
    `Source` components provide allow querying all kinds of data.

    A `Source` can return one or more tables queried using the
    `.get_tables` method, a description of the data returned by each
    table in the form of a JSON schema accessible via the `.get_schema`
    method and lastly a `.get` method that allows filtering the data.

    Sources cache results in memory. Sources with a stable data identity
    can also reuse results across sessions through `cache_dir`.
    """

    cache_with_dask = param.Boolean(default=True, doc="""
        Whether to read and write cache files with dask if available.""")

    cache_per_query = param.Boolean(default=True, doc="""
        Whether to query the whole dataset or individual queries.""")

    cache_dir = param.String(default=None, doc="""
        Directory for cached Parquet data and JSON schemas and metadata.
        Sources tied to a single connection or instance only cache in memory.""")

    cache_data = param.Boolean(default=True, doc="""
        Whether to cache actual data.""")

    cache_schema = param.Boolean(default=True, doc="""
        Whether to cache table schemas.""")

    cache_metadata = param.Boolean(default=True, doc="""
        Whether to cache metadata.""")

    metadata_func = param.Callable(default=None, doc="""
        Function to implement custom metadata lookup for tables.
        Given a list of tables it should return a dictionary of the form:

        {
            <table>: {"description": ..., "columns": {"column_name": "..."}}
        }

        May be used to override the default _get_table_metadata
        implementation of the Source.""")

    root = param.ClassSelector(class_=Path, precedence=-1, serializable=False, doc="""
        Root folder of the cache_dir, default is config.root""")

    shared = param.Boolean(default=False, doc="""
        Whether the Source can be shared across all instances of the
        dashboard. If set to `True` the Source will be loaded on
        initial server load.""")

    descriptions = param.Dict(default={}, doc="""
        Table and column descriptions set with describe(), in the same
        format as metadata. Unlike metadata, they replace a description
        the database already has rather than filling in a missing one.""")

    metadata = param.Dict(default={}, doc="""
        Optional metadata about the source tables. Should follow the format:
        {"table_name": {"description": ..., "columns": {"column_name": "..."}}}

        A column entry may be a description string or a dict of column
        metadata. These values only fill metadata that is missing or empty
        in the generated metadata (from metadata_func or the Source itself);
        non-empty generated values take precedence.""")

    source_type: ClassVar[str | None] = None

    __abstract = True

    # Only reuse a cache across instances when the parameters identify the data.
    _cache_by_params: bool = False
    _annotation_params: ClassVar[tuple[str, ...]] = ('descriptions', 'metadata', 'metadata_func')
    _cache_neutral_params: ClassVar[tuple[str, ...]] = (
        'name', 'cache_dir', 'cache_data', 'cache_schema', 'cache_metadata', 'shared',
    )

    # Declare whether source supports SQL transforms
    _supports_sql: ClassVar[bool] = False

    # Specification configuration
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    # Query results kept in memory; the least recently used is dropped first.
    max_cached_queries: ClassVar[int] = 128

    # Bumped on each instance when its data may have changed, so caches of query results refresh
    _cache_generation: int = 0

    # Whether every change made through Lumen to this source's data shows in
    # _revision(); answers from other sources are never reused
    _tracks_changes: ClassVar[bool] = False

    @property
    def _reload_params(self) -> list[str]:
        "List of parameters that trigger a data reload."
        return list(self.param)

    @classmethod
    def _recursive_resolve(
        cls, spec: dict[str, Any], source_type: type[Source]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        resolved_spec, refs = {}, {}
        if 'sources' in source_type.param and 'sources' in spec:
            resolved_spec['sources'] = {
                source: cls.from_spec(source)
                for source in spec.pop('sources')
            }
        if 'source' in source_type.param and 'source' in spec:
            resolved_spec['source'] = cls.from_spec(spec.pop('source'))
        for k, v in spec.items():
            if is_ref(v):
                refs[k] = v
                v = state.resolve_reference(v)
            elif isinstance(v, dict):
                v, subrefs = cls._recursive_resolve(v, source_type)
                for sk, sv in subrefs.items():
                    refs[f'{k}.{sk}'] = sv
            if k == 'filters' and 'source' in resolved_spec:
                assert isinstance(resolved_spec['source'], Source)
                source_schema = resolved_spec['source'].get_schema()
                v = [Filter.from_spec(fspec, source_schema) for fspec in v]
            if k == 'transforms':
                v = [Transform.from_spec(tspec) for tspec in v]
            resolved_spec[k] = v
        return resolved_spec, refs

    @classmethod
    def _validate_filters(
        cls, filter_specs: dict[str, dict[str, Any] | str], spec: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        warnings.warn(
            'Providing filters in a Source definition is deprecated, '
            'please declare filters as part of a Pipeline.', DeprecationWarning, stacklevel=2
        )
        return cls._validate_dict_subtypes('filters', Filter, filter_specs, spec, context)

    @classmethod
    def validate(cls, spec: dict[str, Any] | str, context: dict[str, Any] | None = None) -> dict[str, Any] | str:
        if isinstance(spec, str):
            if context is None or spec not in context.get('sources', {}):
                msg = f'Referenced non-existent source {spec!r}.'
                sources = list(context.get('sources', {})) if context else []
                msg = match_suggestion_message(spec, sources, msg)
                raise ValidationError(msg, spec, spec)
            return spec
        return super().validate(spec, context)

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str) -> Source:
        """
        Creates a Source object from a specification. If a Source
        specification references other sources these may be supplied
        in the sources dictionary and be referenced by name.

        Parameters
        ----------
        spec : dict or str
            Specification declared as a dictionary of parameter values
            or a string referencing a source in the sources dictionary.

        Returns
        -------
        Resolved and instantiated Source object
        """
        if isinstance(spec, str):
            if spec in state.sources:
                source = state.sources[spec]
            elif spec in state.spec.get('sources', {}):
                source = state.load_source(spec, state.spec['sources'][spec])
            return source

        spec = spec.copy()
        src_type_name = spec.pop('type', None)
        source_type = Source._get_type(src_type_name)
        source_type._refuse_unserializable_(spec)
        if cls is Source:
            spec['type'] = src_type_name
            return source_type.from_spec(spec)
        resolved_spec, refs = source_type._recursive_resolve(spec, source_type)
        return source_type(refs=refs, **resolved_spec)

    def __init__(self, **params):
        root = params.get('root')
        params['root'] = Path(root if root is not None else _SOURCE_ROOT.get() or config.root)
        super().__init__(**params)
        self._cache_scope = None
        self.param.watch(self.clear_cache, self._reload_params)
        self._cache: OrderedDict[str, DataFrame] = OrderedDict()
        self._schema_cache = {}
        self._metadata_cache = {}
        # A load started before invalidation must not repopulate either cache.
        self._schema_generation = 0
        self._failed_evictions: set[str] = set()
        # Bumped when describe() changes the metadata, so caches of it refresh
        self._metadata_revision = 0

    @property
    def _disk_cache_enabled(self) -> bool:
        return bool(self.cache_dir) and (self._cache_by_params or self._cache_scope is not None)

    def _get_data_hash(self) -> str:
        params = {
            k: v for k, v in self.param.values().items()
            if k not in self._annotation_params and k not in self._cache_neutral_params
        }
        params['root'] = self.root.absolute()
        cls = type(self)
        identity = (cls.__module__, cls.__qualname__, self._cache_scope, params)
        return hashlib.sha256(_generate_hash(identity)).hexdigest()

    def _get_key(self, table: str, **query) -> str:
        if 'sql_transforms' in query:
            query['sql_transforms'] = [hash(t) for t in query['sql_transforms']]
        digest = hashlib.sha256(_generate_hash((table, query))).hexdigest()
        return f'{self._get_data_hash()}_{digest}'

    def _get_source_hash(self, **overrides) -> str:
        annotations = tuple(overrides.get(k, getattr(self, k)) for k in self._annotation_params)
        return hashlib.sha256(_generate_hash((self._get_data_hash(), annotations))).hexdigest()

    def _revision(self) -> tuple | None:
        """
        What changes whenever this source's data or metadata may have changed
        through Lumen: a refresh, a parameter change, a mirror update, a write
        or describe(). None when that cannot be told, e.g. for a source that
        does not cache its data or whose writes Lumen does not track.
        """
        if not (self._tracks_changes and self.cache_data):
            return None
        return (self._cache_generation, self._metadata_revision)

    def _schema_cache_path(self, kind: Literal['schema', 'metadata'], **annotations) -> Path:
        key = self._get_source_hash(**annotations) if kind == 'metadata' else self._get_data_hash()
        return self.root / self.cache_dir / f'{key}_{kind}.json'

    def _get_metadata_cache(self) -> dict[str, dict[str, Any]]:
        if (
            self._metadata_cache or not self.cache_metadata or
            not self._disk_cache_enabled or 'metadata' in self._failed_evictions
        ):
            return self._metadata_cache
        path = self._schema_cache_path('metadata')
        if path.is_file():
            with path.open() as f:
                self._metadata_cache.update(json.load(f))
        return self._metadata_cache

    def _get_schema_cache(self) -> dict[str, dict[str, Any]]:
        if (
            self._schema_cache or not self.cache_schema or
            not self._disk_cache_enabled or 'schema' in self._failed_evictions
        ):
            return self._schema_cache
        path = self._schema_cache_path('schema')
        if path.is_file():
            with path.open() as f:
                schema = json.load(f)
            for tschema in schema.values():
                for column in tschema.values():
                    if isinstance(column, dict) and column.get('format') == 'datetime':
                        for key in ('inclusiveMinimum', 'inclusiveMaximum'):
                            if key in column:
                                column[key] = pd.to_datetime(column[key])
            self._schema_cache.update(schema)
        return self._schema_cache

    def _write_schema_cache(self, kind: Literal['schema', 'metadata'], entries: dict):
        if not self._disk_cache_enabled:
            return
        try:
            path = self._schema_cache_path(kind)
            path.parent.mkdir(parents=True, exist_ok=True)

            def write(tmp):
                with tmp.open('w') as f:
                    json.dump(entries, f, default=_schema_json_value)

            _write_atomically(path, write)
            self._failed_evictions.discard(kind)
        except (OSError, TypeError, ValueError) as e:
            self.param.warning(f"Could not cache {kind} to disk: {e}")

    def _set_metadata_cache(self, metadata):
        if self.cache_metadata:
            self._metadata_cache.update(metadata)
            self._write_schema_cache('metadata', self._metadata_cache)

    def _set_schema_cache(self, schema):
        if self.cache_schema:
            self._schema_cache.update(schema)
            self._write_schema_cache('schema', self._schema_cache)

    def _unlink_schema_cache(self, kind: Literal['schema', 'metadata'], **annotations):
        if not self._disk_cache_enabled:
            return
        try:
            self._schema_cache_path(kind, **annotations).unlink(missing_ok=True)
        except (OSError, TypeError, ValueError) as e:
            # Don't read the stale file back on the next miss.
            self._failed_evictions.add(kind)
            self.param.warning(f"Could not remove {kind} cache from disk: {e}")

    def _clear_schema_cache(self, table: str | None = None, *, metadata_only: bool = False):
        """Evict schema and metadata without discarding cached query results."""
        lock, _ = _schema_locks(self)
        with lock:
            self._schema_generation += 1
            caches = {'metadata': self._metadata_cache}
            if not metadata_only:
                caches['schema'] = self._schema_cache
            for cache in caches.values():
                if table is None:
                    cache.clear()
                else:
                    cache.pop(table, None)
            for kind in caches:
                self._unlink_schema_cache(kind)

    def _get_cache(self, table: str, **query) -> tuple[DataFrame | None, bool]:
        query.pop('__dask', None)
        if not self.cache_data:
            return None, not bool(query)
        key = self._get_key(table, **query)
        if (data := self._cache.get(key)) is not None:
            with contextlib.suppress(KeyError):
                self._cache.move_to_end(key)
            return data, not bool(query)
        elif self._disk_cache_enabled:
            path = self.root / self.cache_dir / f'{key}.parq'
            if path.is_file():
                try:
                    return _read_cache_file(path), not bool(query)
                except Exception as e:
                    # On Windows another session replacing the file makes it
                    # briefly unreadable; recompute rather than fail.
                    self.param.warning(f"Could not read cached '{table}' from parquet file: {e}")
                    return None, not bool(query)
            if self.cache_with_dask and path.is_dir():
                try:
                    import dask.dataframe as dd
                except ImportError:
                    return None, not bool(query)
                return dd.read_parquet(path), not bool(query)
        return None, not bool(query)

    def _set_cache(
        self, data: DataFrame, table: str, write_to_file: bool = True, **query
    ):
        if not self.cache_data:
            return
        query.pop('__dask', None)
        key = self._get_key(table, **query)
        self._cache[key] = data
        with contextlib.suppress(KeyError):
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cached_queries:
                self._evicted(self._cache.popitem(last=False)[0])
        self._cached(key, table)
        if self._disk_cache_enabled and write_to_file:
            filepath = self.root / self.cache_dir / f'{key}.parq'
            filepath.parent.mkdir(parents=True, exist_ok=True)
            sidecar = filepath.with_suffix('.backend')
            # The sidecar goes into place before the parquet file, so a session
            # that finds the file also finds the library that wrote it.
            try:
                narwhals_data = as_narwhals(data)
                if is_narwhals(narwhals_data) and not isinstance(data, pd.DataFrame):
                    # polars and pyarrow spell this write_parquet, and only an
                    # eager frame has it. The sidecar is what lets the read
                    # hand back this same kind of frame.
                    if is_lazyframe(narwhals_data):
                        narwhals_data = narwhals_data.collect()
                    implementation = str(narwhals_data.implementation)
                    _write_atomically(sidecar, lambda tmp: tmp.write_text(implementation))
                    _write_atomically(filepath, lambda tmp: narwhals_data.write_parquet(str(tmp)))
                else:
                    # A sidecar from an earlier non-pandas write would make the
                    # next read hand back the wrong kind of frame.
                    sidecar.unlink(missing_ok=True)
                    _write_atomically(filepath, data.to_parquet)
            except Exception as e:
                self.param.warning(
                    f"Could not cache '{table}' to parquet file. "
                    f"Error during saving process: {e}"
                )

    def _cached(self, key: str, table: str) -> None:
        """Called with the key of each result _set_cache keeps for table."""

    def _evicted(self, key: str) -> None:
        """Called with the key of each result _set_cache drops to stay within max_cached_queries."""

    def _get_table_metadata(self, tables: list[str]) -> dict:
        return {}

    def __contains__(self, table):
        return table in self.get_tables()

    def clear_cache(self, *events: param.parameterized.Event):
        """
        Clears any cached data.
        """
        lock, _ = _schema_locks(self)
        with lock:
            if events and all(event.name in self._annotation_params for event in events):
                # Param has already installed the new annotations. Evict both keys.
                self._unlink_schema_cache('metadata', **{e.name: e.old for e in events})
                self._clear_schema_cache(metadata_only=True)
                self._metadata_revision += 1
                return
            self._cache = OrderedDict()
            self._schema_cache.clear()
            self._metadata_cache.clear()
            self._schema_generation += 1
            self._cache_generation = getattr(self, "_cache_generation", 0) + 1
            self._failed_evictions.clear()
            # A parameter change can select an existing cache. Only an
            # explicit refresh should discard it.
            if not self._disk_cache_enabled or (events and not any(e.type == 'triggered' for e in events)):
                return
            self._unlink_schema_cache('schema')
            self._unlink_schema_cache('metadata')
            directory = self.root / self.cache_dir
            namespace = self._get_data_hash()
            for path in directory.glob(f'{namespace}_*'):
                if not re.fullmatch(r'[0-9a-f]{64}_[0-9a-f]{64}\.(parq|backend)', path.name):
                    continue
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            # Scratch files left behind by a write that was killed midway.
            for path in directory.glob(f'.{namespace}_*.tmp'):
                if re.fullmatch(r'\.[0-9a-f]{64}_[0-9a-f]{64}\.(parq|backend)\.[0-9a-f]{32}\.tmp', path.name):
                    _remove_path(path)

    @property
    def panel(self) -> Viewable | None:
        """
        A Source can return a Panel object which displays information
        about the Source or controls how the Source queries data.
        """
        return None

    def ask(
        self, question: str, *, llm: Llm | Model | str | None = None,
        returns: Any = None, **options,
    ) -> Answer:
        """
        Ask this source a question with Lumen AI and return the Answer.

        ``llm`` defaults to the first provider with an API key set.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.answer import ask
        return ask(self, question, llm=llm, returns=returns, **options)

    async def aask(
        self, question: str, *, llm: Llm | Model | str | None = None,
        returns: Any = None, **options,
    ) -> Answer:
        """
        Ask this source a question with Lumen AI and await the Answer.

        ``llm`` defaults to the first provider with an API key set.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.answer import aask
        return await aask(self, question, llm=llm, returns=returns, **options)

    def ask_many(
        self, questions: list[str], *, llm: Llm | Model | str | None = None,
        returns: Any = None, concurrency: int = 4, **options,
    ) -> Answers:
        """
        Ask this source several independent questions at once and return their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.answer import ask_many
        return ask_many(self, questions, llm=llm, returns=returns, concurrency=concurrency, **options)

    async def aask_many(
        self, questions: list[str], *, llm: Llm | Model | str | None = None,
        returns: Any = None, concurrency: int = 4, **options,
    ) -> Answers:
        """
        Ask this source several independent questions at once and await their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.answer import aask_many
        return await aask_many(self, questions, llm=llm, returns=returns, concurrency=concurrency, **options)

    def describe(self, table: str, description: str | None = None, columns: dict | None = None) -> Source:
        """
        Describe a table and its columns in your own words, for the LLM to
        read when it plans and writes SQL. Your text replaces any description
        the database has for the same table or column.

        Parameters
        ----------
        table: str
            The table to describe.
        description: str | None
            What the table holds, e.g. "One row per order since 2020".
        columns: dict | None
            Column descriptions by name, e.g. {"amount": "Order value in EUR"}.

        Returns
        -------
        The source, so calls can be chained.
        """
        if table not in self.get_tables():
            raise ValueError(f"No table {table!r}; the tables are {self.get_tables()}.")
        known = set(self.get_metadata(table).get("columns", {}))
        if unknown := set(columns or {}) - known:
            raise ValueError(f"No column {sorted(unknown)} in {table!r}; it has {sorted(known)}.")
        described = dict(self.descriptions.get(table, {}))
        if description is not None:
            described["description"] = description
        if columns:
            described["columns"] = {
                **described.get("columns", {}),
                **{column: _as_column_metadata(value) for column, value in columns.items()},
            }
        self._set_descriptions(table, described)
        return self

    def _set_descriptions(self, table: str, described: dict | None) -> None:
        """
        Replace the descriptions of ``table`` with ``described`` (or remove
        them when it is empty) without querying the source or validating
        against its schema, and bump ``_metadata_revision``.
        """
        lock, _ = _schema_locks(self)
        with lock:
            descriptions = dict(self.descriptions)
            if described:
                descriptions[table] = described
            else:
                descriptions.pop(table, None)
            # Descriptions enter the disk key. Evict both the old file and
            # any file left from a previous use of the new descriptions.
            self._clear_schema_cache(metadata_only=True)
            with param.parameterized.discard_events(self):  # Keep cached queries.
                self.descriptions = descriptions
            self._unlink_schema_cache('metadata')
            self._metadata_revision += 1

    def chat(self, *, llm: Llm | Model | str | None = None, **options) -> Chat:
        """
        Start a conversation with this source, where each question can follow
        up on the answers before it. See :func:`lumen.notebook.chat`.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.answer import chat
        return chat(self, llm=llm, **options)

    def overview(self, *, questions: bool = True, llm: Llm | Model | str | None = None, **options) -> Overview:
        """
        A first look at this source: each table's columns with their
        types, nulls and ranges, what looks wrong in the data, and five
        questions to ask it, as buttons in a notebook. questions=False
        skips the one LLM call that writes them.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.overview import overview
        return overview(self, questions=questions, llm=llm, **options)

    def check(self, rule: str, table: str | None = None, *, llm: Llm | Model | str | None = None, **options) -> CheckResult:
        """
        Check a rule the data should keep and return the rows that break
        it. rule is a SELECT returning those rows, or a rule in plain
        language that one LLM call turns into one. The result is falsy when
        rows break the rule, so ``assert source.check(...)`` works in pytest
        and its message shows them.
        """
        # Deferred: lumen.notebook pulls in the Panel UI stack, which import lumen avoids
        from ..notebook.checks import check
        return check(self, rule, table, llm=llm, **options)

    def get_tables(self) -> list[str]:
        """
        Returns the list of tables available on this source.

        Returns
        -------
        list
            The list of available tables on this source.
        """

    @cached_schema
    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        """
        Returns JSON schema describing the tables returned by the
        Source.

        Parameters
        ----------
        table : str | None
            The name of the table to return the schema for. If None
            returns schema for all available tables.
        limit : int | None
            Limits the number of rows considered for the schema calculation.
        shuffle : bool
            Whether to shuffle rows when sampling. Limited or shuffled
            reads neither use nor populate the full schema cache.

        Returns
        -------
        dict
            JSON schema(s) for one or all the tables.
        """
        return self._load_schema(table, limit, shuffle)

    def _load_schema(self, table: str, limit: int | None, shuffle: bool) -> dict[str, Any]:
        """Load one table's schema without consulting the schema cache."""
        names = self.get_tables()
        if table not in names:
            msg = f"{type(self).name} does not contain '{table}'"
            raise ValidationError(match_suggestion_message(table, names, msg))
        df = self.get(table, __dask=True)
        return get_dataframe_schema(df)['items']['properties']

    @cached_metadata
    def get_metadata(self, table: str | list[str] | None) -> dict:
        """
        Returns metadata for one, multiple or all tables provided by the source.

        The metadata for a table is structured as:

        {
            "description": ...,
            "columns": {
                <COLUMN>: {
                   "description": ...,
                   "data_type": ...,
                }
            },
            **other_metadata
        }

        If a list of tables or no table is provided the metadata is nested one additional level:

        {
            "table_name": {
                {
                    "description": ...,
                    "columns": {
                        <COLUMN>: {
                        "description": ...,
                        "data_type": ...,
                        }
                    },
                    **other_metadata
                }
            }
        }

        Parameters
        ----------
        table : str | list[str] | None
            The name of the table to return the schema for. If None
            returns schema for all available tables.

        Returns
        -------
        metadata : dict
            Dictionary of metadata indexed by table (if no table was
            was provided or individual table metdata.
        """
        if table is None:
            tables = self.get_tables()
        elif isinstance(table, str):
            tables = [table]
        else:
            tables = table
        if self.metadata_func:
            metadata = self.metadata_func(tables)
        else:
            metadata = self._get_table_metadata(tables)

        # Merge source.metadata with metadata_func output
        for table_name in tables:
            _merge_user_metadata(metadata[table_name], self.metadata.get(table_name, {}))
            _apply_descriptions(metadata[table_name], self.descriptions.get(table_name, {}))

        return metadata

    def get(self, table: str, **query) -> DataFrame:
        """
        Return a table; optionally filtered by the given query.

        Parameters
        ----------
        table : str
             The name of the table to query
        query : dict
             A dictionary containing all the query parameters

        Returns
        -------
        DataFrame
            A DataFrame containing the queried table.
        """

    async def get_async(self, table: str, **query) -> DataFrame:
        """
        Return a table asynchronously; optionally filtered by the given query.

        Parameters
        ----------
        table : str
             The name of the table to query
        query : dict
             A dictionary containing all the query parameters

        Returns
        -------
        DataFrame
            A DataFrame containing the queried table.
        """
        return await asyncio.to_thread(self.get, table, **query)

    def __str__(self) -> str:
        return self.name


class RESTSource(Source):
    """
    `RESTSource` allows querying REST endpoints conforming to the Lumen REST specification.

    The `url` must offer two endpoints, the `/data` endpoint must
    return data in a records format while the `/schema` endpoint must
    return a valid Lumen JSON schema.
    """

    url = param.String(doc="URL of the REST endpoint to monitor.")

    source_type: ClassVar[str] = 'rest'

    _cache_by_params = True

    @cached_schema
    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        query = {} if table is None else {'table': table}
        response = requests.get(self.url+'/schema', params=query)
        return {table: schema['items']['properties'] for table, schema in
                response.json().items()}

    @cached
    def get(self, table: str, **query) -> pd.DataFrame:
        query = dict(table=table, **query)
        r = requests.get(self.url+'/data', params=query)
        df = pd.DataFrame(r.json())
        return df

    async def get_async(self, table: str, **query) -> pd.DataFrame:
        """
        Return a table asynchronously; optionally filtered by the given query.

        Parameters
        ----------
        table : str
             The name of the table to query
        query : dict
             A dictionary containing all the query parameters

        Returns
        -------
        DataFrame
            A pandas DataFrame containing the queried table.
        """
        if aiohttp is None:
            return super().get_async(table, **query)

        query = dict(table=table, **query)
        async with aiohttp.ClientSession() as session:
            async with session.get(self.url+'/data', params=query) as response:
                data = await response.json()
                df = pd.DataFrame(data)
                return df


class InMemorySource(Source):
    """
    `InMemorySource` can be used to work with in-memory data.
    """

    tables = param.Dict(default={})

    _tracks_changes = True

    def get_tables(self) -> list[str]:
        return list(self.tables)

    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        if table:
            df = self.get(table)
            return get_dataframe_schema(df)['items']['properties']
        else:
            return {t: get_dataframe_schema(self.get(t))['items']['properties'] for t in self.get_tables()}

    def get(self, table: str, **query) -> pd.DataFrame:
        dask = query.pop('__dask', False)
        table = self.tables.get(table)
        df = FilterTransform.apply_to(table, conditions=list(query.items()))
        df = collect_lazy(df)
        return df if dask or not hasattr(df, 'compute') else df.compute()

    def add_table(self, name, table):
        self.tables[name] = table
        self._cache_generation += 1


class FileSource(Source):
    """
    `FileSource` loads CSV, Excel and Parquet files using pandas and dask `read_*` functions.

    The `FileSource` can declare a list or dictionary of local or
    remote files which are then loaded using either `pandas.read_*` or
    `dask.dataframe.read_*` functions depending on whether `use_dask`
    is enabled.
    """

    dask = param.Boolean(default=False, doc="""
        Whether to return a Dask dataframe.""")

    kwargs = param.Dict(doc="""
        Keyword arguments to the pandas/dask loading function.""")

    tables = param.ClassSelector(class_=(list, dict), doc="""
        List or dictionary of tables to load. If a list is supplied the
        names are computed from the filenames, otherwise the keys are
        the names. The values must filepaths or URLs to the data:

        ```
        {
            'local' : '/home/user/local_file.csv',
            'remote': 'https://test.com/test.csv'
        }
        ```

        if the filepath does not have a declared extension an extension
        may be provided in a list or tuple, e.g.:

        ```
        {'table': ['http://test.com/api', 'json']}
        ```
        """)

    use_dask = param.Boolean(default=True, doc="""
        Whether to use dask to load files.""")

    _pd_load_fns = {
        'csv': pd.read_csv,
        'xlsx': pd.read_excel,
        'xls': pd.read_excel,
        'parq': pd.read_parquet,
        'parquet': pd.read_parquet,
        'json': pd.read_json
    }

    _load_kwargs: ClassVar[dict[str, dict[str, Any]]] = {
        'csv': {'parse_dates': True}
    }

    _template_re = re.compile(r'(\$\{[\w.]+\})')

    source_type: ClassVar[str] = 'file'

    _tracks_changes: ClassVar[bool] = True
    _cache_by_params = True

    def __init__(self, **params):
        if 'files' in params:
            params['tables'] = params.pop('files')
        super().__init__(**params)

    def _load_fn(self, ext, dask=True):
        kwargs = dict(self._load_kwargs.get(ext, {}))
        if self.kwargs:
            kwargs.update(self.kwargs)
        if self.use_dask and dask:
            try:
                import dask.dataframe as dd
            except Exception:
                return self._load_fn(ext, dask=False)
            if ext == 'csv':
                return dd.read_csv, kwargs
            elif ext in ('parq', 'parquet'):
                return dd.read_parquet, kwargs
            elif ext == 'json':
                if 'orient' not in kwargs:
                    kwargs['orient'] = None
                return dd.read_json, kwargs
        if ext not in self._pd_load_fns:
            raise ValueError(f"File type '{ext}' not recognized and cannot be loaded.")
        return self._pd_load_fns[ext], kwargs

    def _set_cache(self, data: DataFrame, table: str, write_to_file: bool = True, **query):
        file, ext = self._named_files[table]
        if ext in ('parq', 'parquet') and Path(file).exists():
            write_to_file = False
        super()._set_cache(data, table, write_to_file, **query)

    @property
    def _named_files(self) -> dict[str, tuple[str, str]]:
        if isinstance(self.tables, list):
            tables = {}
            for f in self.tables:
                if isinstance(f, str) and f.startswith('http'):
                    name = f
                else:
                    name = '.'.join(basename(f).split('.')[:-1])
                tables[name] = f
        else:
            tables = self.tables or {}
        files = {}
        for name, table in tables.items():
            if isinstance(table, (list | tuple)):
                table, ext = table
            else:
                if isinstance(table, str) and table.startswith('http'):
                    file = basename(urlparse(table).path)
                else:
                    file = basename(table)
                ext = re.search(r"\.(\w+)$", file)
                if ext:
                    ext = ext.group(1)
            files[name] = (table, ext)
        return files

    def _resolve_template_vars(self, table: str) -> list[str]:
        for m in self._template_re.findall(str(table)):
            values = state.resolve_reference(f'${m[2:-1]}')
            values = ','.join([v for v in values])
            table = table.replace(m, quote(values))
        return [table]

    def get_tables(self) -> list[str]:
        return list(self._named_files)

    def _load_table(self, table: str, dask: bool = True) -> DataFrame:
        df = None
        for name, (filepath, ext) in self._named_files.items():
            if isinstance(filepath, Path) or '://' not in filepath:
                filepath = self.root / filepath
            if name != table:
                continue
            load_fn, kwargs = self._load_fn(ext, dask=dask)
            paths = self._resolve_template_vars(filepath)
            if self.use_dask and ext in ('csv', 'json', 'parquet', 'parq') and dask:
                try:
                    df = load_fn(paths, **kwargs)
                except Exception as e:
                    if dask:
                        return self._load_table(table, dask=False)
                    raise e
            else:
                try:
                    dfs = [load_fn(path, **kwargs) for path in paths]
                except Exception as e:
                    if dask:
                        return self._load_table(table, dask=False)
                    raise e
                if len(dfs) <= 1:
                    df = dfs[0] if dfs else None
                elif self.use_dask and hasattr(dfs[0], 'compute'):
                    import dask.dataframe as dd
                    df = dd.concat(dfs)
                else:
                    df = pd.concat(dfs)
            if hasattr(df, 'persist'):
                df = df.persist()
        if df is None:
            tables = list(self._named_files)
            raise ValueError(f"Table '{table}' not found. Available tables include: {tables}.")
        return df

    @cached
    def get(self, table: str, **query) -> DataFrame:
        dask = query.pop('__dask', self.dask)
        df = self._load_table(table)
        df = FilterTransform.apply_to(df, conditions=list(query.items()))
        return df if dask or not hasattr(df, 'compute') else df.compute()


class QueryTimeoutError(TimeoutError):
    """Raised when a query does not finish within the allotted time."""


@lru_cache(maxsize=1024)
def _select_from_sql(table: str, sql_expr: str, dialect: str | None) -> str:
    return SQLSelectFrom(sql_expr=sql_expr, read=dialect).apply(table)


class BaseSQLSource(Source):
    """
    The BaseSQLSource implements the additional API required by
    a SQL based data source.
    """

    dialect = None

    # Whether `execute_with_timeout` stops the statement in the engine when
    # it times out, rather than leaving it running in a worker thread.
    cancels_queries: ClassVar[bool] = False

    # A column with more distinct values than this gets no `enum` in the
    # full schema: the values are neither fetched nor listed.
    max_enum_values: ClassVar[int] = 1000

    dataframe_backend = param.Selector(default=None, objects=[None, *DATAFRAME_BACKENDS], doc="""
        The dataframe library table data is returned as. Leave unset to get
        pandas, which is what every source has always produced. Only the data
        `fetch` reads is affected; the schema and metadata queries stay on
        pandas whatever this is set to.""")

    excluded_tables = param.List(default=[], doc="""
        List of table names that should be excluded from the results. Supports:
        - Fully qualified name: 'DATABASE.SCHEMA.TABLE'
        - Schema qualified name: 'SCHEMA.TABLE'
        - Table name only: 'TABLE'
        - Wildcards: 'SCHEMA.*'""")

    table_params = param.Dict(
        default={},
        doc="""
        Dictionary mapping table names to SQL parameters.
        Parameters can be:
        - list: Positional parameters for placeholder (?) syntax
        - dict: Named parameters for :name, %(name)s, etc. syntax
        Each table maps to either a list or dict of parameters.
        Example: {'my_table': [2024, 'active'], 'other_table': {'year': 2024}}""",
    )

    load_schema = param.Boolean(default=True, doc="Whether to load the schema")

    # Declare this source supports SQL transforms
    _supports_sql = True

    def __init__(self, **params):
        super().__init__(**params)
        self._exclude_tables_regex = None

    def _is_table_excluded(self, table_slug):
        """
        Check if a table should be excluded based on patterns in self.excluded_tables.
        Case-insensitive matching.
        """
        if not self.excluded_tables:
            return False

        table_slug_lower = table_slug.lower()

        for pattern in self.excluded_tables:
            if not pattern:  # Skip empty patterns
                continue

            pattern_lower = pattern.lower()

            # Check for exact match with full name
            if fnmatch.fnmatch(table_slug_lower, pattern_lower):
                return True

            # Handle cases where we're matching just the table name or schema.table
            parts = table_slug.split('.')
            for i in range(1, len(parts) + 1):
                suffix = '.'.join(parts[-i:])
                if fnmatch.fnmatch(suffix.lower(), pattern_lower):
                    return True

        return False

    def _apply_transforms(self, source: Source, sql_transforms: list[SQLTransform]) -> Source:
        if not sql_transforms:
            return source
        sql_expr = source._sql_expr
        for sql_transform in sql_transforms:
            sql_expr = sql_transform.apply(sql_expr)
        return type(source)(**dict(source._init_args, sql_expr=sql_expr))

    def _in_dialect(self, transform: SQLTransform) -> SQLTransform:
        """
        ``transform`` reading and writing the source's dialect, unless it
        names one itself. It reads the SQL of the filter before it, which
        quotes columns as the source does.
        """
        if transform.read or not self.dialect:
            return transform
        params = {p: v for p, v in transform.param.values().items() if p != 'name'}
        return type(transform)(**dict(params, read=self.dialect, write=self.dialect))

    def _cast_to_supported_dtypes(self, df: pd.DataFrame, sample: int = 100) -> pd.DataFrame:
        """
        Convert decimal.Decimal values to float, as Bokeh's ColumnDataSource
        cannot serialize them, and date/datetime object columns to datetime64.

        Each object column is checked on its first ``sample`` non-null values,
        so a mostly-NULL column is still detected and the result does not
        depend on a random draw. Values of any other type are kept as is.
        """
        df = df.copy()
        # Positional access, as SQL results may repeat a column name
        for i in np.flatnonzero(df.dtypes == "object"):
            column = df.iloc[:, i]
            values = column.dropna().head(sample)
            if values.map(lambda v: isinstance(v, decimal.Decimal)).any():
                df.isetitem(i, column.map(
                    lambda v: float(v) if isinstance(v, decimal.Decimal) else v
                ).infer_objects())
            elif len(values) and values.map(
                lambda v: isinstance(v, (datetime.datetime, datetime.date))
            ).all():
                # Mixed time zones or non-date values past the sample cannot be
                # converted; leave the column unchanged rather than lose data
                with contextlib.suppress(ValueError, TypeError):
                    df.isetitem(i, pd.to_datetime(column))
        return df

    def normalize_table(self, table: str) -> str:
        """
        Allows implementing table name normalization to allow fuzze matching
        of the table name for minor variations such as quoting differences.
        """
        return table

    def get_sql_expr(self, table: str | dict):
        """
        Returns the SQL expression corresponding to a particular table.
        """
        if isinstance(self.tables, dict):
            try:
                table = self.tables[self.normalize_table(table)]
            except KeyError as e:
                raise KeyError(f"Table {table!r} not found in {self.tables.keys()}") from e
        else:
            table = self.normalize_table(table)

        if isinstance(table, str):
            return _select_from_sql(table, self.sql_expr, self.dialect)
        return SQLSelectFrom(sql_expr=self.sql_expr, read=self.dialect).apply(table)

    def create_sql_expr_source(self, tables: dict[str, str], params: dict[str, list | dict] | None = None, **kwargs):
        """
        Creates a new SQL Source given a set of table names and
        corresponding SQL expressions.

        Arguments
        ---------
        tables: dict[str, str]
            Mapping from table name to SQL expression.
        params: dict[str, list | dict] | None
            Optional mapping from table name to parameters:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
        kwargs: any
            Additional keyword arguments.

        Returns
        -------
        source: BaseSQLSource subclass
        """
        raise NotImplementedError

    def execute(self, sql_query: str, params: list | dict | None = None, *args, **kwargs) -> pd.DataFrame:
        """
        Executes a SQL query and returns the result as a DataFrame.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        params : list | dict | None
            Parameters to use in the SQL query:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
            - None: No parameters
        *args : list
            Additional positional arguments to pass to the SQL query
        **kwargs : dict
            Keyword arguments to pass to the SQL query

        Returns
        -------
        pd.DataFrame
            The result as a pandas DataFrame
        """
        raise NotImplementedError

    async def execute_async(self, sql_query: str, params: list | dict | None = None, *args, **kwargs) -> pd.DataFrame:
        """
        Executes a SQL query asynchronously and returns the result as a DataFrame.

        This default implementation runs the synchronous execute() method in a thread
        to avoid blocking the event loop. Subclasses can override this method
        to provide truly asynchronous implementations.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        params : list | dict | None
            Parameters to use in the SQL query:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
            - None: No parameters
        *args : list
            Additional positional arguments to pass to the SQL query
        **kwargs : dict
            Keyword arguments to pass to the SQL query

        Returns
        -------
        pd.DataFrame
            The result as a pandas DataFrame
        """
        return await asyncio.to_thread(self.execute, sql_query, params, *args, **kwargs)

    async def execute_with_timeout(
        self, sql_query: str, timeout: float | None, fetch: bool = False
    ) -> DataFrame:
        """
        Executes a SQL query, giving up after `timeout` seconds.

        The default stops waiting but leaves the statement running in its
        worker thread; sources whose engine can cancel a statement override
        this or cancel in `execute_async`.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        timeout : float | None
            Seconds to wait for the result, or None to wait indefinitely.
        fetch : bool
            Whether to return the result in `dataframe_backend` like `fetch`
            rather than as pandas like `execute`.

        Returns
        -------
        DataFrame
            The result of the query.

        Raises
        ------
        QueryTimeoutError
            If the query does not finish within `timeout` seconds.
        """
        query = asyncio.to_thread(self.fetch, sql_query) if fetch else self.execute_async(sql_query)
        try:
            return await asyncio.wait_for(query, timeout)
        except TimeoutError as e:
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e

    def execute_with_deadline(self, sql_query: str, timeout: float | None, fetch: bool = False) -> DataFrame:
        """
        Executes a SQL query from synchronous code, giving up after
        `timeout` seconds, counted from this call, so time spent waiting
        for a worker counts too.

        The default runs `execute_with_timeout` on a persistent event loop
        whose workers are bounded, so statements a non-cancelling driver
        leaves running cannot take more threads than that.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        timeout : float | None
            Seconds to wait for the result, or None to wait indefinitely.
        fetch : bool
            Whether to return the result in `dataframe_backend` like `fetch`.

        Raises
        ------
        QueryTimeoutError
            If the query does not finish within `timeout` seconds.
        """
        from ..util import run_sync

        # A little longer than the timeout, which the coroutine enforces, so a
        # worker that never frees up still cannot hold the caller
        wait = None if timeout is None else timeout + 1
        try:
            return run_sync(self.execute_with_timeout(sql_query, timeout, fetch), wait, loop="sql")
        except TimeoutError as e:
            if isinstance(e, QueryTimeoutError):
                raise
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e

    def missing_table(self, error: Exception) -> str | None:
        """
        Returns the table a query error reports as missing.

        Sources override this to parse their engine's error message and
        to normalize the name the way the engine resolves identifiers.

        Arguments
        ---------
        error : Exception
            The error raised while executing a query.

        Returns
        -------
        str | None
            The missing table, or None if the error is not a missing table.
        """
        return None

    def fetch(self, sql_query: str, params: list | dict | None = None) -> DataFrame:
        """
        Executes a SQL query and returns the result in `dataframe_backend`.

        The data path, as against `execute`, which is the pandas path the
        schema and metadata queries read with `.iloc` and pandas dtypes. This
        is where a whole table or an ad hoc result comes back, so it is where
        a large frame is worth building in the engine's own library rather
        than converting one.

        Sources whose engine can build the requested frame directly override
        this. The default converts, which costs a copy but is correct for
        every source, and is free at the default because `to_backend` returns
        the frame untouched when no backend is asked for.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        params : list | dict | None
            Parameters to use in the SQL query

        Returns
        -------
        DataFrame
            The result, in whichever library `dataframe_backend` names.
        """
        return to_backend(self.execute(sql_query, params), self.dataframe_backend)

    async def get_async(self, table: str, **query) -> DataFrame:
        """
        Return a table asynchronously; optionally filtered by the given query.

        Parameters
        ----------
        table : str
             The name of the table to query
        query : dict
             A dictionary containing all the query parameters

        Returns
        -------
        DataFrame
            A DataFrame containing the queried table.
        """
        sql_expr = self.get_sql_expr(table)

        conditions = list(query.items())
        if conditions:
            sql_filter = SQLFilter(conditions=conditions, read=self.dialect, boolean_literals=self.dialect not in NO_BOOLEAN_LITERALS)
            sql_expr = sql_filter.apply(sql_expr)

        # Through execute_async rather than fetch, because a source with a
        # genuinely async driver overrides that one and threading fetch
        # instead would step around it.
        return to_backend(await self.execute_async(sql_expr), self.dataframe_backend)

    def _load_schema(self, table: str, limit: int | None, shuffle: bool) -> dict[str, Any]:
        if not self.load_schema:
            return {}
        sql_expr = self.get_sql_expr(table)
        params = self.table_params.get(table, [])
        if shuffle:
            transform = SQLSample(size=limit or 1, read=self.dialect)
        else:
            transform = SQLLimit(limit=limit or 1, read=self.dialect)
        data = self.execute(transform.apply(sql_expr), params)
        schema = get_dataframe_schema(data)['items']['properties']
        if limit:
            schema['__len__'] = self._get_count(sql_expr, params)
            return schema

        # patch the min/max and enums from the full dataset
        enums, min_maxes = [], []
        for name, col_schema in schema.items():
            if 'enum' in col_schema:
                enums.append(name)
            elif 'inclusiveMinimum' in col_schema:
                min_maxes.append(name)

        count, enum_values, minmax_values = self._get_schema_stats(
            sql_expr, params, enums, min_maxes
        )
        for col, values in enum_values.items():
            if values is None:
                schema[col].pop('enum', None)
            else:
                schema[col]['enum'] = values

        schema['__len__'] = count
        for col in min_maxes:
            kind = data[col].dtype.kind
            if kind in 'iu':
                cast = int
            elif kind == 'f':
                cast = float
            elif kind == 'M':
                cast = str
            else:
                cast = lambda v: v

            min_data, max_data = minmax_values[col]
            schema[col]['inclusiveMinimum'] = min_data if pd.isna(min_data) else cast(min_data)
            schema[col]['inclusiveMaximum'] = max_data if pd.isna(max_data) else cast(max_data)
        return schema

    def _get_count(self, sql_expr: str, params: list | dict | None = None) -> int:
        """
        Returns the number of rows the given SQL expression yields.
        """
        count_expr = SQLCount(read=self.dialect).apply(sql_expr)
        count_expr = ' '.join(count_expr.splitlines())
        count_data = self.execute(count_expr, params)
        # some dialects, like snowflake, output column names in UPPERCASE
        count_col = 'count' if 'count' in count_data else 'COUNT'
        return int(count_data[count_col].iloc[0])

    def _get_schema_stats(
        self, sql_expr: str, params: list | dict | None, enums: list[str],
        min_maxes: list[str], batch: bool | None = None
    ) -> tuple[int, dict[str, list | None], dict[str, tuple[Any, Any]]]:
        """
        Computes the row count, distinct values and min/max of a table.

        The count and min/max come from a single aggregate query where the
        dialect supports it, otherwise one query each; the distinct values
        of each column come from a query that stops one row past
        `max_enum_values`.

        Arguments
        ---------
        batch: bool | None
            Force the batched or per-statistic path; by default the dialect
            decides. Mostly useful for testing that the two agree.

        Returns
        -------
        count: int
            The total number of rows.
        enum_values: dict[str, list | None]
            The distinct values of each column in `enums`, None for a
            column with more than `max_enum_values` of them.
        minmax_values: dict[str, tuple]
            The (min, max) of each column in `min_maxes`.
        """
        if batch is None:
            batch = self.dialect in ARRAY_AGG_DISTINCT_DIALECTS
        stats = None
        if batch:
            # Only the count and ranges are batched: an array aggregate would
            # collect every distinct value of a column before any cap applied
            try:
                stats_expr = SQLSchemaStats(minmax_columns=min_maxes, read=self.dialect).apply(sql_expr)
                stats_expr = ' '.join(stats_expr.splitlines())
                stats_data = self.execute(stats_expr, params)

                # Indexed per column rather than via a row-wise .iloc[0] so that
                # each value keeps its own dtype; some dialects, like snowflake,
                # also output column names in UPPERCASE.
                row = {
                    str(col).lower(): stats_data[col].iloc[0]
                    for col in stats_data.columns
                }
                stats = (
                    int(row[SQLSchemaStats.count_alias]),
                    {
                        col: (
                            row[SQLSchemaStats.min_alias(i)],
                            row[SQLSchemaStats.max_alias(i)]
                        )
                        for i, col in enumerate(min_maxes)
                    },
                )
            except Exception as e:
                self.param.warning(
                    f"Batched schema query failed for dialect {self.dialect!r}, "
                    f"falling back to one query per column: {e}"
                )

        if stats is not None:
            count, minmax_values = stats
        else:
            count = self._get_count(sql_expr, params)
            minmax_values = {}
            if min_maxes:
                minmax_expr = SQLMinMax(columns=min_maxes, read=self.dialect).apply(sql_expr)
                minmax_expr = ' '.join(minmax_expr.splitlines())
                minmax_data = self.execute(minmax_expr, params)
                for col in min_maxes:
                    # some dialects, like snowflake output column names to UPPERCASE regardless of input case
                    min_col = f'{col}_min' if f'{col}_min' in minmax_data else f'{col}_MIN'
                    max_col = f'{col}_max' if f'{col}_max' in minmax_data else f'{col}_MAX'
                    minmax_values[col] = (
                        minmax_data[min_col].iloc[0], minmax_data[max_col].iloc[0]
                    )

        # NULL counts as one of the values, and one value past the cap
        # is enough to know a column has too many
        enum_values = self._get_enum_values(sql_expr, params, enums)
        return count, enum_values, minmax_values

    def _get_enum_values(
        self, sql_expr: str, params: list | dict | None, enums: list[str]
    ) -> dict[str, list | None]:
        enum_values: dict[str, list | None] = {}
        if not enums:
            return enum_values
        from sqlglot.expressions import Identifier, select

        helper = SQLDistinct(read=self.dialect)
        subquery = helper._to_subquery(helper.parse_sql(sql_expr))
        limit = self.max_enum_values + 1
        for col in enums:
            expr = (
                select(Identifier(this=col, quoted=True), copy=False)
                .from_(subquery.copy(), copy=False)
                .distinct(copy=False)
                .limit(limit, copy=False)
            )
            distinct_expr = ' '.join(helper.to_sql(expr).splitlines())
            values = self.execute(distinct_expr, params)[col].tolist()
            enum_values[col] = None if len(values) > self.max_enum_values else values
        return enum_values


class JSONSource(FileSource):
    """
    The JSONSource is very similar to the FileSource but loads json files.

    Both local and remote JSON files can be fetched by declaring them
    as a list or dictionaries of `tables`.
    """

    cache_per_query = param.Boolean(default=False, doc="""
        Whether to query the whole dataset or individual queries.""")

    chunk_size = param.Integer(default=0, doc="""
        Number of items to load per chunk if a template variable
        is provided.""")

    tables = param.ClassSelector(class_=(list, dict), doc="""
        List or dictionary of tables to load. If a list is supplied the
        names are computed from the filenames, otherwise the keys are
        the names. The values must filepaths or URLs to the data:

        ```
        {
            'local' : '/home/user/local_file.csv',
            'remote': 'https://test.com/test.csv'
        }
        ```
    """)

    source_type: ClassVar[str] = 'json'

    # Often a remote API, whose data changes without Lumen knowing
    _tracks_changes: ClassVar[bool] = False

    def _resolve_template_vars(self, template: str) -> list[str]:
        template_vars = self._template_re.findall(template)
        template_values = []
        for m in template_vars:
            values = state.resolve_reference(f'${m[2:-1]}')
            if not isinstance(values, list):
                values = [values]
            template_values.append(values)
        tables = []
        cross_product = list(product(*template_values))
        if self.chunk_size and len(cross_product) > self.chunk_size:
            for i in range(len(cross_product)//self.chunk_size):
                start = i*self.chunk_size
                chunk = cross_product[start: start+self.chunk_size]
                tvalues = zip(*chunk, strict=False)
                table = template
                for m, tvals in zip(template_vars, tvalues, strict=False):
                    tvals = ','.join([v for v in set(tvals)])
                    table = table.replace(m, quote(tvals))
                tables.append(table)
        else:
            table = template
            for m, tvals in zip(template_vars, zip(*cross_product, strict=False), strict=False):
                values = ','.join([v for v in set(tvals)])
                table = table.replace(m, quote(values))
            tables.append(table)
        return tables

    def _load_fn(self, ext: str, dask: bool = True) -> DataFrame:
        return super()._load_fn('json', dask=dask)


class WebsiteSource(Source):
    """
    `WebsiteSource` queries whether a website responds with a 400 status code.
    """

    cache_per_query = param.Boolean(default=False, doc="""
        Whether to query the whole dataset or individual queries.""")

    urls = param.List(doc="URLs of the websites to monitor.")

    source_type: ClassVar[str] = 'live'

    _cache_by_params = True

    @cached_schema
    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        schema = {
            "status": {
                "url": {"type": "string", 'enum': self.urls},
                "live": {"type": "boolean"}
            }
        }
        return schema if table is None else schema[table]

    def get_tables(self) -> list[str]:
        return ['status']

    @cached
    def get(self, table: str, **query) -> pd.DataFrame:
        data = []
        for url in self.urls:
            try:
                r = requests.get(url)
                live = r.status_code == 200
            except Exception:
                live = False
            data.append({"live": live, "url": url})
        df = pd.DataFrame(data)
        return df


class PanelSessionSource(Source):
    """"
    `PanelSessionSource` queries the session_info endpoint of a Panel application.

    Panel applications with --rest-session-info enabled can be queried
    about session statistics. This source makes this data available to
    Lumen for monitoring.
    """

    cache_per_query = param.Boolean(default=False, doc="""
        Whether to query the whole dataset or individual queries.""")

    endpoint = param.String(default="rest/session_info")

    urls = param.List(doc="URL of the websites to monitor.")

    timeout = param.Parameter(default=5)

    source_type: ClassVar[str] = 'session_info'

    _cache_by_params = True

    @cached_schema
    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        schema = {
            "summary": {
                "url": {"type": "string", "enum": self.urls},
                "total": {"type": "int"},
                "live": {"type": "int"},
                "render_duration": {"type": "float"},
                "session_duration": {"type": "float"}
            },
            "sessions": {
                "url": {"type": "string", "enum": self.urls},
                "id": {"type": "string"},
                "started": {"type": "float"},
                "ended": {"type": "float"},
                "rendered": {"type": "float"},
                "render_duration": {"type": "float"},
                "session_duration": {"type": "float"},
                "user_agent": {"type": "string"}
            }
        }
        return schema if table is None else schema[table]

    def get_tables(self) -> list[str]:
        return ['summary', 'sessions']

    def _get_session_info(self, table: str, url: str) -> list[dict[str, Any]]:
        res = requests.get(
            url + self.endpoint, verify=False, timeout=self.timeout
        )
        data: list[dict[str, Any]] = []
        if res.status_code != 200:
            return data
        r = res.json()
        session_info = r['session_info']
        sessions = session_info['sessions']

        if table == "summary":
            rendered = [s for s in sessions.values()
                        if s['rendered'] is not None]
            ended = [s for s in sessions.values()
                     if s['ended'] is not None]
            row = {
                'url': url,
                'total': session_info['total'],
                'live': session_info['live'],
                'render_duration': np.mean([s['rendered']-s['started']
                                            for s in rendered]),
                'session_duration': np.mean([s['ended']-s['started']
                                             for s in ended])
            }
            data.append(row)
        elif table == "sessions":
            for sid, session in sessions.items():
                row = dict(url=url, id=sid, **session)
                if session["rendered"]:
                    row["render_duration"] = session["rendered"]-session["started"]
                else:
                    row["render_duration"] = float('NaN')
                if session["ended"]:
                    row["session_duration"] = session["ended"]-session["started"]
                else:
                    row["session_duration"] = float('NaN')
                data.append(row)
        return data

    @cached
    def get(self, table: str, **query) -> pd.DataFrame:
        data = []
        with futures.ThreadPoolExecutor(len(self.urls)) as executor:
            tasks = {executor.submit(self._get_session_info, table, url): url
                     for url in self.urls}
            for future in futures.as_completed(tasks):
                url = tasks[future] + self.endpoint
                try:
                    data.extend(future.result())
                except Exception as e:
                    exception = f"{type(e).__name__}({e})"
                    self.param.warning("Failed to fetch session_info from "
                                       f"{url}, errored with {exception}.")
        return pd.DataFrame(data, columns=list(self.get_schema(table)))


def _combined_revision(own: tuple | None, sources) -> tuple | None:
    """The revision of a source built from sources, None unless it and every one of them is tracked."""
    if own is None:
        return None
    revisions = [source._revision() for source in sources]
    return None if None in revisions else (*own, *revisions)


class JoinedSource(Source):
    """
    `JoinedSource` performs a join on tables from one or more sources.

    A JoinedSource applies a join on two or more sources returning
    new table(s) with data from all sources. It iterates over the
    `tables` specification and merges the specified tables from the
    declared sources on the supplied index.

    In this way multiple tables from multiple sources can be merged.
    Individual tables from sources that should not be joined may also
    be surfaced by declaring a single source and table in the
    specification.

    As a simple example we may have sources A and B, which contain
    tables 'foo' and 'bar' respectively. We now want to merge these
    tables on column 'a' in Table A with column 'b' in Table B::

        {'new_table': [
          {'source': 'A', 'table': 'foo', 'index': 'a'},
          {'source': 'B', 'table': 'bar', 'index': 'b'}
        ]}

    The joined source will now publish the "new_table" with all
    columns from tables "foo" and "bar" except for the index column
    from table "bar", which was merged with the index column "a" from
    table "foo".
    """

    sources = param.ClassSelector(class_=(list, dict), doc="""
        A dictionary of sources indexed by their assigned name.""")

    tables = param.Dict(default={}, doc="""
        A dictionary with the names of the joined sources as keys
        and a specification of the source, table and index to merge
        on.

        ```
        {"new_table": [
            {'source': <source_name>,
             'table': <table_name>,
             'index': <index_name>
            },
            {'source': <source_name>,
             'table': <table_name>,
             'index': <index_name>
            },
            ...
        ]}
        ```
        """)

    source_type: ClassVar[str] = 'join'

    _tracks_changes: ClassVar[bool] = True

    def get_tables(self) -> list[str]:
        return list(self.tables)

    @cached_schema
    def get_schema(
        self, table: str | None = None, limit: int | None = None, shuffle: bool = False
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        schemas: dict[str, dict[str, Any]] = {}
        for name, specs in self.tables.items():
            if table is not None and name != table:
                continue
            schema: dict[str, Any] = {}
            schemas[name] = schema
            for spec in specs:
                source, subtable = spec['source'], spec['table']
                table_schema = self.sources[source].get_schema(subtable, limit=limit, shuffle=shuffle)
                if not schema:
                    schema.update(table_schema)
                else:
                    schema.pop('__len__', None)
                    for column, col_schema in table_schema.items():
                        if column != '__len__':
                            schema[column] = merge_schemas(col_schema, schema.get(column))
        return schemas if table is None else schemas[table]

    @cached
    def get(self, table: str, **query) -> DataFrame:
        specs = self.tables[table]
        if len(specs) == 1:
            spec = specs[0]
            return self.sources[spec['source']].get(spec['table'], **query)

        # Filtering a child before the outer merge can bring excluded rows
        # back with nulls. Only restrict the lookup keys until the join is done.
        df, left_key = None, None
        for spec in specs:
            source, subtable = spec['source'], spec['table']
            source_query = {}
            right_key = spec.get('index')
            if df is not None and left_key:
                source_query[right_key] = list(df[left_key].unique())
            df_merge = self.sources[source].get(subtable, **source_query)
            if df is None:
                df = df_merge
                left_key = spec.get('index')
            else:
                df = pd.merge(df, df_merge, left_on=left_key,
                              right_on=right_key, how='outer')
        if query and df is not None:
            return FilterTransform.apply_to(df, conditions=list(query.items()))
        return df  # type: ignore

    @property
    def panel(self) -> pn.Column:
        column = pn.Column(sizing_mode='stretch_width')
        for name, source in self.sources.items():
            panel = source.panel
            if not panel:
                continue
            header = pn.pane.Markdown(f'#### {name.title()}', margin=(0, 5))
            column.extend([header, *source.panel])
        return column

    def clear_cache(self):
        super().clear_cache()
        for source in self.sources.values():
            source.clear_cache()

    def _revision(self) -> tuple | None:
        return _combined_revision(super()._revision(), self.sources.values())



class DerivedSource(Source):
    """
    `DerivedSource` applies filtering and transforms to tables from other sources.

    A DerivedSource references tables on other sources and optionally
    allows applying filters and transforms to the returned data which
    is then made available as a new (derived) table.

    The DerivedSource has two modes:

    **Table Mode**

    When an explicit `tables` specification is provided full control
    over the exact tables to filter and transform is available. This
    is referred to as the 'table' mode.

    In 'table' mode the tables can reference any table on any source
    using the reference syntax and declare filters and transforms to
    apply to that specific table, e.g. a table specification might
    look like this::

        {
          'derived_table': {
            'source': 'original_source',
            'table': 'original_table'
            'filters': [
              ...
            ],
            'transforms': [
              ...
            ]
          }
        }

    **Mirror mode**

    When a `source` is declared all tables on that Source are mirrored
    and filtered and transformed according to the supplied `filters`
    and `transforms`. This is referred to as 'mirror' mode.

    In mirror mode the DerivedSource may reference an existing source
    directly, e.g.::

        {
            'type': 'derived',
            'source': 'original_source',
            'filters': [...],
            'transforms': [...],
        }
    """

    cache_per_query = param.Boolean(default=False, doc="""
        Whether to query the whole dataset or individual queries.""")

    filters = param.List(doc="""
        A list of filters to apply to all tables of this source.""")

    source = param.ClassSelector(class_=Source, doc="""
        A source to mirror the tables on.""")

    tables = param.Dict(default={}, doc="""
        The dictionary of tables and associated filters and transforms.""")

    transforms = param.List(doc="""
        A list of transforms to apply to all tables of this source.""")

    source_type: ClassVar[str] = 'derived'

    _tracks_changes: ClassVar[bool] = True

    @classmethod
    def _validate_filters(cls, *args, **kwargs) -> list[dict[str, Any] | str]:  # type: ignore
        return cls._validate_list_subtypes('filters', Filter, *args, **kwargs)

    def _get_source_table(self, table: str) -> DataFrame:
        if self.tables:
            spec = self.tables.get(table)
            if spec is None:
                raise ValidationError(
                    f"Table '{table}' was not declared on the DerivedSource. "
                    f"Available tables include {list(self.tables)}."
                )
            source, table = spec['source'], spec['table']
            filters = spec.get('filters', []) + self.filters
        else:
            source = self.source
            filters = self.filters
        query = dict({filt.field: filt.value for filt in filters})
        return source.get(table, **query)

    @cached
    def get(self, table: str, **query) -> DataFrame:
        df = self._get_source_table(table)
        if self.tables:
            transforms = self.tables[table].get('transforms', []) + self.transforms
        else:
            transforms = list(self.transforms)
        transforms.append(FilterTransform(conditions=list(query.items())))
        for transform in transforms:
            df = transform.apply(transform._coerce(df))
        return collect_lazy(df)

    get.__doc__ = Source.get.__doc__

    def get_tables(self) -> list[str]:
        return list(self.tables) if self.tables else self.source.get_tables()

    def clear_cache(self):
        super().clear_cache()
        if self.tables:
            for spec in self.tables.values():
                spec['source'].clear_cache()
        else:
            self.source.clear_cache()

    def _revision(self) -> tuple | None:
        sources = [spec['source'] for spec in self.tables.values()] if self.tables else [self.source]
        return _combined_revision(super()._revision(), sources)

__all__ = [name for name, obj in locals().items() if isinstance(obj, type) and issubclass(obj, Source)]
