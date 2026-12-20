"""Tool calls and token counts shared by the agent and notebook API."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    cost_usd: float | None = None
    cache_write_tokens: int = 0


class UsageCollector:
    def __init__(self):
        self._records: list[Usage] = []
        self._lock = Lock()

    def __deepcopy__(self, memo):
        # Param copies the default LLM when initializing an ExplorerUI.
        copied = type(self)()
        memo[id(self)] = copied
        copied._records = deepcopy(self.records, memo)
        return copied

    @property
    def records(self) -> list[Usage]:
        with self._lock:
            return list(self._records)

    @property
    def cost_usd(self) -> float | None:
        records = self.records
        if not records or any(record.cost_usd is None for record in records):
            return None
        return sum(record.cost_usd for record in records if record.cost_usd is not None)

    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.records)

    @property
    def cached_tokens(self) -> int:
        return sum(record.cached_tokens for record in self.records)

    def add(self, usage: Usage):
        with self._lock:
            self._records.append(usage)
