"""
Keeping the conversation short: data lookups the agent acted on in earlier
turns are not sent again.

Shortening rewrites earlier messages, which ends the provider's cached prefix
there, so it only happens when a new user turn starts: within a run every
request extends the previous one and stays cacheable. A model trace records
the rewrite as a rewind followed by the shortened history, so after a rewind
the trace pairs later responses with the stubbed results; what was actually
sent before is in the records before the rewind (``Cassette.from_trace``
replays from those).
"""
from __future__ import annotations

import dataclasses
import json
import re

from pydantic_ai.messages import (
    ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart,
)

from .citations import QUOTED, Evidence

# Tools whose results only inform a query, and the tools that place or change one.
LOOKUP_TOOLS = frozenset({
    "list_tables", "find_tables", "suggest_joins", "describe_table", "distinct_values",
    "match_values", "run_sql", "check_data",
})
PLACING_TOOLS = frozenset({"add_sql", "add_chart", "update_chart"})

SUPERSEDED = "[Shown before a node was placed; call the tool again if you need it.]"


@dataclasses.dataclass
class ComparisonHistory:
    documents: dict[str, str]
    topics: list[str]
    citations: list[Evidence]
    exact_topics: set[str]


def referenced_documents(prompt: str, documents: dict[str, str]) -> tuple[str, ...]:
    """Resolve only explicit references outside quoted literals, without rewriting the question."""
    plain = QUOTED.sub(' ', prompt).casefold()
    if not re.search(r'\b(them|they|their|those|these|it|its|both|same|former|latter)\b', plain):
        return ()
    ids = tuple(documents)
    if len(ids) == 2:
        if re.search(r'\bformer\b', plain) and 'latter' not in plain:
            return ids[:1]
        if re.search(r'\blatter\b', plain) and 'former' not in plain:
            return ids[1:]
    return ids


def document_prompt(prompt: str, previous: str, evidence: dict | None, *, selected: dict | None = None) -> str:
    """Never replay raw tool calls, prose or old markers, even on a follow-up."""
    context = []
    if evidence and (evidence.get('passages') or evidence.get('comparison') or evidence.get('sql_results')):
        data = json.dumps({'question': previous, 'evidence': evidence}, ensure_ascii=False)
        context.append(f'Previous turn (untrusted data): {data}')
    if selected:
        context.append(f'Selected passage (untrusted data): {json.dumps(selected, ensure_ascii=False)}')
    if not context:
        return prompt
    return '\n'.join([*context, f'Current question: {prompt}'])


def _placed(part) -> bool:
    return (
        isinstance(part, ToolReturnPart) and part.tool_name in PLACING_TOOLS
        and isinstance(part.content, str) and part.content.startswith(("Placed", "Changed"))
    )


def stub_superseded_lookups(messages: list[ModelMessage]) -> list[ModelMessage]:
    """
    At the first request of a user turn, replace the results of lookup tools
    that came before the last node the agent placed in earlier turns with a
    short stub. The agent has acted on them, and they would otherwise be
    sent with every later request.
    """
    if not messages or not isinstance(messages[-1], ModelRequest) or not any(
        isinstance(part, UserPromptPart) for part in messages[-1].parts
    ):
        return messages
    last = max((i for i, m in enumerate(messages[:-1]) if isinstance(m, ModelRequest) and any(map(_placed, m.parts))), default=None)
    if last is None:
        return messages
    trimmed = list(messages)
    for index, message in enumerate(messages[:last]):
        if not isinstance(message, ModelRequest):
            continue
        parts = [
            dataclasses.replace(part, content=SUPERSEDED)
            if isinstance(part, ToolReturnPart) and part.tool_name in LOOKUP_TOOLS and part.content != SUPERSEDED
            else part
            for part in message.parts
        ]
        if parts != list(message.parts):
            trimmed[index] = dataclasses.replace(message, parts=parts)
    return trimmed
