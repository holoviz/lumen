"""
The legacy backend: Lumen's own Planner, agents and Llm answer the question.
"""
from __future__ import annotations

import json
import logging
import weakref

from contextlib import (
    AbstractContextManager, ExitStack, contextmanager, nullcontext, suppress,
)
from typing import TYPE_CHECKING, Any

from panel.io.state import state as pn_state
from panel.ui.chat import ChatMessage
from pydantic import TypeAdapter, ValidationError, create_model

from ..config import SOURCE_TABLE_SEPARATOR
from ..data.sharing import masked
from ..data.sql import disclosure, prepare_disclosure
from ..sources import Source
from ..util import as_pandas, log
from ..views import View
from .agents import VegaLiteAgent
from .config import QueryError, RetriesExceededError
from .coordinator import Plan, Planner
from .editors import LumenEditor
from .llm import Llm, quiet_retries
from .models import _fingerprint
from .report import ActorTask, TaskGroup
from .testing import MissingRecording
from .ui import ExplorerUI
from .usage import UsageCollector
from .utils import errors_in_result, format_error

if TYPE_CHECKING:
    import pandas as pd

    from ..pipeline import Pipeline
    from ..sources.data import DataT
    from .answer import Answer
    from .backends import AnswerBackend

# Planners answering a question right now. respond keeps per-question state
# on the Planner, so a concurrent question gets one of its own.
_busy: weakref.WeakSet[Planner] = weakref.WeakSet()


class LegacyBackend:
    """
    Answers with a Planner. Its state is the context a plan left, which a
    follow-up question in a chat goes on from.
    """

    def __init__(self, planner: Planner, source: Source, visible_slugs: set[str] | None = None):
        self.planner = planner
        self.source = source
        self.visible_slugs = visible_slugs

    async def respond(
        self, question: str, messages: list[dict[str, str]], state: dict[str, Any] | None = None, *,
        data: DataT | Pipeline | None = None, agents: list | None = None, confirm: bool = False,
    ) -> tuple[Answer, dict[str, Any]]:
        """
        Run one question through the Planner, returning the Answer and the
        context it left. A planning or execution failure gives an Answer with status "error".
        With confirm, stop after planning and return a "planned" Answer.
        """
        from .answer import Answer

        planner = self.planner
        context = _fresh_context(planner, self.source, self.visible_slugs) if state is None else dict(state)
        with _asking(planner), _counting(planner) as usage:
            await planner.sync(context)
            try:
                plan = await planner.respond(messages, context)
            except MissingRecording:
                raise
            except Exception as e:
                return Answer(
                    agents=agents, backend=self, data=data, error=format_error(e), llm=planner.llm,
                    question=question, source=context["source"], status="error", usage=usage,
                    value=f"Lumen could not plan an answer to {question!r}.",
                    visible_slugs=context.get("visible_slugs"),
                ), context
        if plan is None:
            raise RuntimeError(f"Lumen could not plan an answer to {question!r}.")
        if confirm and not plan.unanswerable:
            return Answer(
                agents=agents, backend=self, data=data, llm=planner.llm, plan=plan, question=question,
                source=context["source"], status="planned", usage=usage,
                visible_slugs=context.get("visible_slugs"),
            ), context
        return await _execute(planner, plan, question, context, data, agents, usage, backend=self)

    async def run(self, answer: Answer, state: dict[str, Any]) -> tuple[Answer, dict[str, Any]]:
        """Execute the plan of a planned answer from the context its planning left."""
        return await _execute(
            self.planner, answer.plan, answer.question, state, answer._data, answer._agents, answer.usage,
            backend=self,
        )

    async def refine(self, answer: Answer, instruction: str) -> Answer:
        return await _refine(answer, instruction)

    async def typed(self, answer: Answer, returns: Any) -> None:
        await _typed(answer, returns, self.planner.llm)

    def explore(self, answer: Answer, **params) -> ExplorerUI:
        return _explore(answer, **params)

    def fingerprint(self) -> str:
        """The Planner's LLM, its model settings and each agent's settings."""
        llm = self.planner.llm
        return "\0".join((
            _fingerprint(llm), json.dumps(llm.model_kwargs, sort_keys=True, default=str),
            *(_fingerprint(agent) for agent in self.planner.agents),
        ))

    def usage(self) -> AbstractContextManager[UsageCollector]:
        return _counting(self.planner)


if TYPE_CHECKING:
    _satisfies: type[AnswerBackend] = LegacyBackend


def _fresh_context(planner: Planner, source: Source, visible_slugs: set[str] | None) -> dict[str, Any]:
    # Starts from the Planner's own context, which holds only its shared
    # vector stores, so nothing one question adds is seen by an unrelated one
    context: dict[str, Any] = {**planner.context, "source": source, "sources": [source]}
    if visible_slugs is not None:
        context["visible_slugs"] = visible_slugs
    return context


@contextmanager
def _asking(planner: Planner):
    """
    Mark the planner busy, so a concurrent question gets one of its own, hand
    errors back in the Answer rather than printing their tracebacks, and quiet
    instructor's per-attempt retry log, for the length of the block.
    """
    _busy.add(planner)
    token = errors_in_result.set(True)
    try:
        with quiet_retries() if log.getEffectiveLevel() > logging.DEBUG else nullcontext():
            yield
    finally:
        errors_in_result.reset(token)
        _busy.discard(planner)


@contextmanager
def _counting(planner: Planner):
    """Collect the usage of every LLM the planner and its agents use, each LLM once."""
    llms = {id(llm): llm for llm in (planner.llm, *(agent.llm for agent in planner.agents)) if llm is not None}
    usage = UsageCollector()
    with ExitStack() as stack:
        scopes = [stack.enter_context(llm.capture_usage()) for llm in llms.values()]
        try:
            yield usage
        finally:
            for scope in scopes:
                for record in scope.records:
                    usage.add(record)


async def _execute(
    planner: Planner, plan: Plan, question: str, context: dict[str, Any], data: DataT | Pipeline,
    agents: list | None, usage: UsageCollector, backend: LegacyBackend | None = None,
) -> tuple[Answer, dict[str, Any]]:
    """Run a plan and build its Answer, adding the run's usage to the planning's."""
    with _asking(planner), _counting(planner) as run_usage:
        outputs, out_context = ([], context) if plan.unanswerable else await plan.execute()
    answer = _build_answer(
        question, plan, outputs, out_context, context["source"], planner.llm, data, agents,
        context.get("visible_slugs"), backend=backend,
    )
    answer.usage = UsageCollector()
    for record in (*usage.records, *run_usage.records):
        answer.usage.add(record)
    return answer, out_context


def _drop_exceptions(group: TaskGroup) -> None:
    """Drop the exceptions failed tasks keep, in nested groups too."""
    for task in group:
        task.out_context.pop("__exception__", None)
        if isinstance(task, TaskGroup):
            _drop_exceptions(task)


def _build_answer(
    question: str, plan: Plan, outputs: list, context: dict[str, Any], source: Source, llm: Llm,
    data: DataT | Pipeline, agents: list | None, visible_slugs: set[str] | None = None,
    backend: LegacyBackend | None = None,
) -> Answer:
    from .answer import Answer, _density_view, _row_cap_hit

    if plan.unanswerable:
        return Answer(
            agents=agents, backend=backend, data=data, error=plan.unanswerable, llm=llm, plan=plan, question=question,
            source=source, status="unanswerable", value=f"Lumen cannot answer {question!r} from this data.",
        )
    if plan.status == "error":
        failed = next((task.title for task in plan if task.status == "error"), plan.title)
        # Read once and dropped: its traceback keeps every frame's data alive
        exc = context.pop("__exception__", None)
        _drop_exceptions(plan)
        error = context.get("__error__", "")
        if isinstance(exc, RetriesExceededError) and exc.__cause__ is not None:
            # The last attempt's error says what went wrong; the wrapper does not
            error = format_error(exc.__cause__)
        sql_failed = isinstance(exc, QueryError)
        return Answer(
            agents=agents,
            backend=backend,
            data=data,
            error=error,
            llm=llm,
            # A later step failed, so the queried data is still worth having
            pipeline=None if sql_failed else context.get("pipeline"),
            plan=plan,
            question=question,
            source=source,
            sql=exc.sql if sql_failed else context.get("sql"),
            sql_failed=sql_failed,
            status="error",
            value=f"Lumen could not answer {question!r}: {failed!r} failed.",
        )
    messages = [out for out in outputs if isinstance(out, ChatMessage)]
    editors = [out for out in outputs if isinstance(out, LumenEditor) and isinstance(out.component, View)]
    editor = editors[-1] if editors else None
    view = None if editor is None else editor.component
    if view is not None and (dense := _density_view(view, context.get("pipeline"))) is not view:
        # The Vega-Lite editor cannot edit the hvPlot chart that replaced it
        view, editor = dense, None
    value = str(messages[-1].object) if messages else ""
    if not value.strip() and view is None and context.get("sql") is None:
        # A plan can finish without a step that queries or answers, e.g. one
        # that only looks up the tables; that is no answer, so say so
        return Answer(
            agents=agents, backend=backend, data=data, llm=llm, plan=plan, question=question, source=source,
            error="The plan finished without querying the data or writing an answer.",
            status="error", value=f"Lumen could not answer {question!r}.",
        )
    return Answer(
        agents=agents,
        backend=backend,
        context=context,
        data=data,
        editor=editor,
        llm=llm,
        visible_slugs=visible_slugs,
        pipeline=context.get("pipeline"),
        plan=plan,
        question=question,
        spec=view.spec if view is not None and view.view_type == "vegalite" else None,
        source=source,
        sql=context.get("sql"),
        status=plan.status,
        truncated_at=_row_cap_hit(context.get("pipeline")),
        value=value,
        view=view,
    )


async def _refine(answer: Answer, instruction: str) -> Answer:
    """A new Answer with the chart revised by the Vega-Lite agent, and no query run."""
    from .answer import Answer

    actor = next((
        task.actor for task in answer.plan or []
        if isinstance(task, ActorTask) and isinstance(task.actor, VegaLiteAgent)
    ), None)
    if answer.status == "error":
        raise ValueError("This answer failed, so it has no chart to refine. Use answer.retry() to ask again.")
    if answer.spec is None or answer._editor is None or actor is None:
        raise ValueError("refine changes a Vega-Lite chart, and this answer has none.")
    # A copy, so this answer and its card keep the chart they show
    editor = type(answer._editor)(component=answer.view)
    messages = [{"role": "user", "content": answer.question}]
    # The Planner only sets the agent's LLM while a plan runs
    llm = actor.llm or answer._llm
    with actor.param.update(llm=llm), llm.capture_usage() as usage:
        editor.spec = await actor.revise(instruction, messages, answer._context, view=editor)
    refined = Answer(
        agents=answer._agents, backend=answer._backend, context=answer._context, data=answer._data, editor=editor,
        llm=answer._llm, pipeline=answer.pipeline, plan=answer.plan, question=answer.question,
        source=answer.source, spec=editor.component.spec, sql=answer.sql, status=answer.status,
        usage=usage, value=answer.value, view=editor.component, visible_slugs=answer._visible_slugs,
    )
    refined._conversation, refined._history = answer._conversation, answer._history
    views = answer.plan.views if answer._views is None else answer._views
    refined._views = [editor if view is answer._editor else view for view in views]
    if answer._editor not in views:
        refined._views.append(editor)
    return refined


def _explore(answer: Answer, **params) -> ExplorerUI:
    """An ExplorerUI on the answer's Source and LLM, with the answer as its first exploration."""
    if answer._visible_slugs is not None:
        # Keep a pipeline's answer scoped to its table. ExplorerUI shows
        # every table it has not seen yet, so mark them all as seen.
        source = answer.source
        known = {f"{source.name}{SOURCE_TABLE_SEPARATOR}{t}" for t in source.get_tables()}
        params["context"] = {"visible_slugs": set(answer._visible_slugs), "_known_slugs": known, **params.get("context", {})}
    ui = ExplorerUI(data=answer.source, llm=answer._llm, **params)

    async def seed():
        ui.interface.send(answer.question, respond=False)
        await ui.add_plan_exploration(answer.plan, views=answer._views)

    # onload runs it inside the served session once the page is up, so
    # the browser receives the changes; state.execute ran it outside the
    # session and the page stopped updating. In a notebook it runs now.
    pn_state.onload(seed)
    return ui


async def shared_rows(answer: Any, rows: pd.DataFrame) -> pd.DataFrame | None:
    """
    ``rows`` of the answer's data as data sharing lets the model read them,
    so personal data it renamed or computed from stays masked; None when
    no values may be shown. An agent answer carries what its session
    traced of its node, else the answer's query decides.
    """
    shown = getattr(answer, "_shown", None)
    if shown is None:
        allowed = None
        if visible := getattr(answer, "_visible_slugs", None):
            allowed = {slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1].lower() for slug in visible}
        samples = await prepare_disclosure(answer.sql, answer.source, allowed=allowed)
        shown = disclosure(rows, answer.sql, answer.source, samples)
    if not (shown.labels and shown.values):
        return None
    return masked(rows, also=shown.masked)[0]


def _shapes(df: pd.DataFrame | None) -> list:
    """
    The result in each shape a type could take it in: the cell of a
    one-cell result, the values of a one-column one, the row of a one-row
    one, and the rows as records. Only the shapes the result has.
    """
    if df is None or df.empty:
        return []
    # object dtype hands back Python numbers rather than numpy ones
    records = df.astype(object).where(df.notna(), None).to_dict("records")
    shapes: list = []
    if len(df.columns) == 1:
        column = [row[df.columns[0]] for row in records]
        shapes += [column[0]] if len(column) == 1 else []
        shapes.append(column)
    if len(records) == 1:
        shapes.append(records[0])
    shapes.append(records)
    return shapes


async def _typed(answer: Answer, returns: Any, llm: Llm) -> None:
    """
    Fill answer.result with the answer as the type asked for. A result
    already in a shape the type takes is validated as it is, with no LLM
    call; otherwise one structured call reads the type from the written
    answer. An answer that cannot be read as the type becomes an error.
    """
    answer._returns = returns
    if answer.status != "success":
        return
    adapter = TypeAdapter(returns)
    df = None if answer.pipeline is None else as_pandas(answer.pipeline.data)
    for shape in _shapes(df):
        with suppress(ValidationError):
            answer.result = adapter.validate_python(shape)
            return
    name = returns.__name__ if isinstance(returns, type) else str(returns)
    content = f"Question: {answer.question}\n\nAnswer: {answer.value}"
    if df is not None and (rows := await shared_rows(answer, df.head(20))) is not None:
        # Same text on every platform, so a recorded prompt replays everywhere
        csv = rows.to_csv(index=False, lineterminator="\n")
        content += f"\n\nThe data the answer was written from:\n{csv}"
    try:
        with llm.capture_usage() as usage:
            out = await llm.invoke(
                [{"role": "user", "content": content}],
                system=f"Give the answer as {name}, using only the answer and data given.",
                response_model=create_model("Result", result=(returns, ...)),
            )
    except Exception as e:
        answer.param.update(status="error", error=f"The answer could not be read as {name}: {format_error(e)}")
        return
    for record in usage.records:
        answer.usage.add(record)
    answer.result = out.result
