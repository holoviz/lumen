from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

import panel as pn
import param

from .util import is_ref, reject_variable_ref

if TYPE_CHECKING:
    from bokeh.document import Document  # type: ignore

    from .pipeline import Pipeline
    from .sources.base import Source


class Config(param.Parameterized):
    """
    Session-level hooks and options of Lumen components.
    """

    on_error = param.Callable(doc="""
        Callback that is run when a component raises an error.""")

    on_update = param.Callable(doc="""
        Callback that is run when a Pipeline updates its data.""")

    raise_with_notifications = param.Boolean(default=True, doc="""
        Whether to raise errors after showing them as notifications.""")

    sync_with_url = param.Boolean(default=False, doc="""
        Whether widget filters sync their values with the URL.""")


class _session_state:
    """
    The session_state object holds the session specific Sources,
    Pipelines and Config shared across components.
    """

    _configs: WeakKeyDictionary[Document, Config] = WeakKeyDictionary()
    _config: Config | None = None

    _specs: WeakKeyDictionary[Document, dict[str, Any]] = WeakKeyDictionary()
    _spec: dict[str, Any] = {}

    _sources: WeakKeyDictionary[Document, dict[str, Source]] = WeakKeyDictionary()
    _source: dict[str, Source] = {}

    _pipelines: WeakKeyDictionary[Document, dict[str, Pipeline]] = WeakKeyDictionary()
    _pipeline: dict[str, Pipeline] = {}

    @property
    def config(self) -> Config | None:
        if pn.state.curdoc is None:
            return self._config
        return self._configs.get(pn.state.curdoc, self._config)

    @config.setter
    def config(self, config: Config):
        if pn.state.curdoc is None:
            self._config = config
        else:
            self._configs[pn.state.curdoc] = config

    @property
    def pipelines(self) -> dict[str, Pipeline]:
        if pn.state.curdoc is None:
            return self._pipeline
        if (pipelines := self._pipelines.get(pn.state.curdoc)) is None:
            # setdefault, so threads of one session share the same dict.
            pipelines = self._pipelines.setdefault(pn.state.curdoc, dict(self._pipeline))
        return pipelines

    @property
    def sources(self) -> dict[str, Source]:
        if pn.state.curdoc is None:
            return self._source
        if (sources := self._sources.get(pn.state.curdoc)) is None:
            sources = self._sources.setdefault(pn.state.curdoc, dict(self._source))
        return sources

    @property
    def spec(self) -> dict[str, Any]:
        if pn.state.curdoc is None:
            return self._spec
        return self._specs.get(pn.state.curdoc, self._spec)

    @spec.setter
    def spec(self, spec: dict[str, Any]):
        if pn.state.curdoc is None:
            self._spec = spec
        else:
            self._specs[pn.state.curdoc] = spec

    def load_source(self, name: str, source_spec: dict[str, Any]):
        # Deferred: .sources.base imports state at module scope.
        from .sources.base import Source
        sources = self.sources
        if name in sources:
            return sources[name]
        source = Source.from_spec(dict(source_spec, name=name))
        kept = sources.setdefault(name, source)
        # Another session created it first: don't leave this one's connection to GC.
        if kept is not source and callable(close := getattr(source, 'close', None)):
            close()
        return kept

    def _resolve_source_ref(self, refs: tuple[str] | tuple[str, str] | tuple[str, str, str]):
        if len(refs) == 3:
            refs = cast(tuple[str, str, str], refs)
            sourceref, table, field = refs
        elif len(refs) == 2:
            refs = cast(tuple[str, str], refs)
            sourceref, table = refs
        elif len(refs) == 1:
            refs = cast(tuple[str], refs)
            (sourceref,) = refs

        # Deferred: .sources.base imports state at module scope.
        from .sources.base import Source
        source = Source.from_spec(sourceref)
        if len(refs) == 1:
            return source
        if len(refs) == 2:
            return source.get(table)
        table_schema = source.get_schema(table)
        if field not in table_schema:
            raise ValueError(
                f"Field '{field}' was not found in '{sourceref}' table '{table}'."
            )
        field_schema = table_schema[field]
        if 'enum' not in field_schema:
            raise ValueError(f"Field '{field}' schema does not "
                             "declare an enum.")
        return field_schema['enum']

    def resolve_reference(self, reference: str):
        if not is_ref(reference):
            raise ValueError('References should be prefixed by $ symbol.')
        reject_variable_ref(reference)
        refs = tuple(reference[1:].split('.'))
        if len(refs) > 3:
            raise ValueError(
                f'Cannot resolve reference {reference!r}. Only source '
                'references are supported and may have at most three levels.'
            )
        return self._resolve_source_ref(refs)  # type: ignore

    def reset(self):
        self._sources.clear()
        self._pipelines.clear()
        self._specs.clear()
        self._spec.clear()


state = _session_state()
