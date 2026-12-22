"""A minimal tool for driving the Llm tool loop in tests."""

import inspect

from types import SimpleNamespace
from typing import Any, get_type_hints

from pydantic import create_model


def function_tool(function, *, read_only=False):
    """The shape ``Llm`` calls: a name, a purpose, an argument model and the function."""
    hints = get_type_hints(function)
    fields = {
        name: (hints.get(name, Any), ... if p.default is inspect.Parameter.empty else p.default)
        for name, p in inspect.signature(function).parameters.items()
    }
    model = create_model(function.__name__, __doc__=function.__doc__ or "", **fields)
    return SimpleNamespace(
        name=function.__name__, purpose=function.__doc__ or function.__name__, _model=model,
        function=function, read_only=read_only, requires=[],
    )
