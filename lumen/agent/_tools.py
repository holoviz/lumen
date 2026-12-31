"""Fresh copies of tools whose schemas are built once per process."""
from __future__ import annotations

import copy

from collections.abc import Iterable
from typing import Any

from pydantic_ai import Tool


def clone_tool(tool: Tool[Any]) -> Tool[Any]:
    """
    A copy of ``tool`` that shares its compiled validators and serializers
    but owns every mutable value its tool definition exposes, so editing one
    toolset's schema, metadata or settings never reaches another toolset.
    """
    clone = copy.copy(tool)
    schema = copy.copy(tool.function_schema)
    schema.json_schema = copy.deepcopy(schema.json_schema)
    schema.return_schema = copy.deepcopy(schema.return_schema)
    clone.function_schema = schema
    # ``annotations`` only exists on newer Pydantic AI releases.
    for attr in ("metadata", "annotations"):
        if hasattr(tool, attr):
            setattr(clone, attr, copy.deepcopy(getattr(tool, attr)))
    return clone


def clone_tools(tools: Iterable[Tool[Any]]) -> list[Tool[Any]]:
    return [clone_tool(tool) for tool in tools]
