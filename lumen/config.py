from __future__ import annotations

import os
import weakref

from typing import TYPE_CHECKING, Any, ClassVar
from weakref import WeakKeyDictionary

import panel as pn
import param  # type: ignore
import yaml

from panel import state
from panel.widgets.indicators import Indicator

from .util import NumpyDumper, expand_spec
from .validation import ValidationError, match_suggestion_message

if TYPE_CHECKING:
    from bokeh.document import Document  # type: ignore


class ConfigDict(dict):
    def __init__(self, name, **kwargs):
        self.name = name
        super().__init__(**kwargs)

    def __getitem__(self, key):
        try:
            return super().__getitem__(key)
        except KeyError as e:
            msg = f"{self.name} with name '{key}' was not found."
            msg = match_suggestion_message(key, list(self), msg)
            raise ValidationError(msg) from e


class SessionCache:

    def __init__(self):
        self._session_contexts = WeakKeyDictionary()
        self._global_context = {}

    @property
    def _curcontext(self):
        if state.curdoc:
            if state.curdoc in self._session_contexts:
                context = self._session_contexts[state.curdoc]
            else:
                self._session_contexts[state.curdoc] = context = {}
            return context
        else:
            return self._global_context

    def __iter__(self):
        return iter(self.keys())

    def __contains__(self, key):
        return key in self._curcontext or key in self._global_context

    def __getitem__(self, key):
        if key in self._curcontext:
            return self._curcontext[key]
        return self._global_context[key]

    def __setitem__(self, key, value):
        self._curcontext[key] = value

    def __delitem__(self, key):
        if key in self._curcontext:
            del self._curcontext[key]
        else:
            del self._global_context[key]

    def get(self, key, default=None):
        obj = dict(self._global_context, **self._curcontext).get(key, default)
        if hasattr(obj, "copy"):
            obj = obj.copy()
        return obj

    def keys(self):
        return dict(self._global_context, **self._curcontext).keys()

    def pop(self, key, default=None):
        return self._curcontext.pop(key, default)

    def update(self, updates):
        self._curcontext.update(updates)

    def clone(self):
        new = type(self)()
        new._global_context = self._global_context.copy()
        new._session_contexts = self._session_contexts.copy()
        if state.curdoc and state.curdoc in self._session_contexts:
            new._session_contexts[state.curdoc] = self._curcontext.copy()
        return new


_INDICATORS = {k.lower(): v for k, v in param.concrete_descendents(Indicator).items()}
_INDICATORS = ConfigDict("Indicator", **_INDICATORS)

class _config(param.Parameterized):
    """
    Stores shared configuration for the entire Lumen application.
    """

    _root = param.String(default=None, doc="""
        Root directory relative to which data and modules are loaded.""")

    serializer = param.String(default='session', doc="""
        The default serializer to use when ephemeral data has to be persisted.""")

    _session_config: ClassVar[weakref.WeakKeyDictionary[Document, dict[str, Any]]] = weakref.WeakKeyDictionary()

    @property
    def root(self):
        if pn.state.curdoc and pn.state.curdoc in self._session_config:
            session_config = self._session_config[pn.state.curdoc]
            if 'root' in session_config:
                return session_config['root']
        if self._root:
            return self._root
        return os.getcwd()

    @root.setter
    def root(self, root):
        if pn.state.curdoc:
            if pn.state.curdoc in self._session_config:
                session_config = self._session_config[pn.state.curdoc]
            else:
                self._session_config[pn.state.curdoc] = session_config = {}
            session_config['root'] = root
        else:
            self._root = root


config = _config()


def load_yaml(yaml_spec: str, **kwargs) -> dict[str, Any]:
    expanded = expand_spec(yaml_spec, {}, **kwargs)
    return yaml.load(expanded, Loader=yaml.Loader)


def dump_yaml(obj: Any, **kwargs) -> str:
    return yaml.dump(obj, Dumper=NumpyDumper, **kwargs)


SOURCE_TABLE_SEPARATOR = " ⦙ "
