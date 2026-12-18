import traceback

from typing import Any, ClassVar, NotRequired

import param

from ...config import dump_yaml, load_yaml
from ...pipeline import Pipeline
from ...views import View
from ..config import PROMPTS_DIR, SOURCE_TABLE_SEPARATOR, MissingContextError
from ..context import ContextModel, TContext
from ..llm import Message
from ..schemas import Metaset
from ..utils import (
    get_gridded_metadata, get_root_exception, get_schema, log_debug,
    report_error, retry_llm_output,
)
from .base_lumen import BaseLumenAgent


class ViewInputs(ContextModel):

    data: Any

    pipeline: Pipeline

    metaset: NotRequired[Metaset]

    table: str


class ViewOutputs(ContextModel):

    view: Any


class BaseViewAgent(BaseLumenAgent):

    view_type: ClassVar[type[View]]
    _last_output: dict[str, Any] | None

    prompts = param.Dict(
        default={
            "main": {"template": PROMPTS_DIR / "BaseViewAgent" / "main.jinja2"},
        }
    )

    input_schema = ViewInputs
    output_schema = ViewOutputs

    def __init__(self, **params):
        self._last_output = None
        super().__init__(**params)

    def _build_errors_context(self, pipeline: Pipeline, context: TContext, errors: list[str] | None) -> dict:
        errors_context = {}
        if errors:
            errors_text = "\n".join(f"{i + 1}. {error}" for i, error in enumerate(errors)).strip()
            if self._last_output is None:
                last_output = ""
            else:
                try:
                    last_output = load_yaml(self._last_output["yaml_spec"])
                except Exception:
                    last_output = ""

            catalog = None
            if "metaset" in context:
                catalog = context["metaset"].catalog
            elif "dbtsl_metaset" in context:
                catalog = context["dbtsl_metaset"].catalog

            columns_context = ""
            if catalog is not None:
                for table_slug, catalog_entry in catalog.items():
                    table_name = table_slug.split(SOURCE_TABLE_SEPARATOR)[-1]
                    if table_name in pipeline.table:
                        columns = [col.name for col in catalog_entry.columns]
                        columns_context += f"\nSQL: {catalog_entry.sql_expr}\nColumns: {', '.join(columns)}\n\n"
            errors_context = {
                "errors": errors_text,
                "last_output": last_output,
                "columns_context": columns_context,
            }
        return errors_context

    @retry_llm_output()
    async def _generate_yaml_spec(
        self,
        messages: list[Message],
        context: TContext,
        pipeline: Pipeline,
        schema: dict[str, Any],
        step_title: str | None = None,
        errors: list[str] | None = None,
    ) -> dict[str, Any]:
        errors_context = self._build_errors_context(pipeline, context, errors)
        doc = self.view_type.__doc__.split("\n\n")[0] if self.view_type.__doc__ else self.view_type.__name__
        gridded = get_gridded_metadata(pipeline)
        response = self._stream_prompt(
            "main",
            messages,
            context,
            table=pipeline.table,
            doc=doc,
            gridded=gridded,
            model_kwargs=dict(schema=schema),
            **errors_context,
        )

        e = None
        error = ""
        spec = ""
        with self._add_step(
            title=step_title or "Generating view...", steps_layout=self._steps_layout
        ) as step:
            async for output in response:
                chain_of_thought = output.chain_of_thought or ""
                step.stream(chain_of_thought, replace=True)

            self._last_output = spec = dict(output)

            for i in range(3):
                try:
                    spec = await self._extract_spec(context, spec)
                    # Clear the earlier failure: the `if error` check after the
                    # loop would otherwise turn a successful retry into a raise
                    # (the exhausted case already re-raises above).
                    error = ""
                    break
                except Exception as e:
                    e = get_root_exception(e, exceptions=(MissingContextError,))
                    if isinstance(e, MissingContextError):
                        raise e

                    error = str(e)
                    traceback.print_exception(e)
                    # Report the spec we actually have: agents differ in output
                    # shape (VegaLite emits a yaml_spec field, hvPlot a flat param
                    # dict), so assuming a yaml_spec key raises KeyError here.
                    # Keep `context` intact, the next attempt and revise need it.
                    error_context = f"```\n{dump_yaml(spec)}\n```"
                    report_error(e, step, language="json", context=error_context, status="failed")
                    with self._add_step(
                        title="Re-attempted view generation",
                        steps_layout=self._steps_layout,
                    ) as retry_step:
                        revised = await self.revise(error, messages, context, spec=dump_yaml(spec), language="yaml")
                        if "yaml_spec: " in revised:
                            revised = revised.split("yaml_spec: ")[-1].rstrip('"').rstrip("'")
                        retry_step.stream(f"\n\n```yaml\n{revised}\n```")
                        # Feed the revision into the next attempt, otherwise the
                        # loop re-runs _extract_spec on the identical spec and can
                        # never recover.
                        revised_spec = load_yaml(revised)
                        if isinstance(revised_spec, dict):
                            spec = revised_spec
                    if i == 2:
                        raise

        self._last_output = spec

        if error:
            raise ValueError(error)

        log_debug(f"{self.name} settled on spec: {spec!r}.")
        return spec

    async def _extract_spec(self, context: TContext, spec: dict[str, Any]):
        return dict(spec)

    async def respond(
        self,
        messages: list[Message],
        context: TContext,
        step_title: str | None = None,
    ) -> tuple[list[Any], ContextModel | TContext]:
        """
        Generates a visualization based on user messages and the current data pipeline.
        """
        pipeline = context.get("pipeline")
        if not pipeline:
            raise ValueError("Context did not contain a pipeline.")

        schema = await get_schema(pipeline)
        if not schema:
            raise ValueError("Failed to retrieve schema for the current pipeline.")

        spec = await self._generate_yaml_spec(messages, context, pipeline, schema, step_title)
        view = self.view_type(pipeline=pipeline, **spec)
        out = self._editor_type(component=view, title=step_title)
        out_context = await out.render_context()
        return [out], out_context
