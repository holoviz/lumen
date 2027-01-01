"""How an Answer shows: its card in a notebook and its static HTML and text."""
from __future__ import annotations

import base64
import html
import importlib.util
import json
import math

from io import BytesIO
from typing import Any

import holoviews as hv
import pandas as pd
import panel as pn

from panel.config import panel_extension
from panel.ui import (
    Alert, Button, Card, CodeEditor, Column, Markdown, Row, Vega,
)

from ..util import geometry_to_geojson, in_kernel as _in_kernel
from ..views import View, hvPlotView
from ..views.base import GRIDDED_KINDS
from ._charts import LARGE_POINTS, _point_chart
from ._grid import large_grid
from ._text import (
    code_block, escape_markdown, markdown_pane, text_alert,
)
from .export import (
    _MARKDOWN, _records, dump_spec, inert_html, inert_markdown,
)
from .selection import ask_box, watch_clicks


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
    lumen.notebook stays quiet in scripts and in front-ends that never show one.
    Checked per extension: a plain pn.extension() leaves Vega out, and the
    Spec section's editor needs codeeditor.
    """
    missing = [ext for ext in ("vega", "codeeditor") if ext not in panel_extension._loaded_extensions]
    if missing:
        pn.extension(*missing)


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


class CardMixin:
    """The card an Answer shows as, live in a kernel and static elsewhere."""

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
                from ._citations import document_parts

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
        if isinstance(view, hvPlotView) and view.kind in GRIDDED_KINDS and view.groupby:
            # Panel otherwise gives non-Gregorian date labels a drop-down.
            data = view.pipeline.data
            widgets = {
                dim: pn.ui.DiscreteSlider for dim in view.groupby if dim in data and pd.api.types.is_string_dtype(data[dim])
            }
            if widgets:
                view._panel.widgets = widgets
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
        return "yaml", dump_spec(spec).strip()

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
        """A PNG of the first grid frame, or interactive Vega-Lite with a PNG fallback."""
        if isinstance(self.view, hvPlotView) and self.view.kind in GRIDDED_KINDS:
            chart = self.chart
            caption = ""
            if isinstance(chart, hv.DynamicMap):
                caption = ", ".join(f"{dim.name}: {dim.pprint_value(dim.values[0])}" for dim in chart.kdims)
                chart = chart[tuple(dim.values[0] for dim in chart.kdims)]
            try:
                renderer = hv.renderer("matplotlib")
            except ImportError:
                # Matplotlib is optional. The static card still shows the answer and SQL.
                return None
            if isinstance(chart, hv.Overlay):
                # Web tiles need a browser or a network request. Keep local features such as coastlines.
                tiles = (hv.Tiles,)
                if self.view.geo and self.view.tiles:
                    from geoviews import WMTS
                    tiles += (WMTS,)
                chart = hv.Overlay([layer for layer in chart if not isinstance(layer, tiles)])
            options = {"colorbar": self.view.kwargs.get("colorbar", True)}
            if self.view.cmap:
                options["cmap"] = self.view.cmap
            chart = chart.map(
                lambda layer: layer.opts(backend="matplotlib", **options),
                [hv.QuadMesh, hv.Image, hv.Contours, hv.Polygons],
            )
            figure = renderer.get_plot_state(chart)
            png = BytesIO()
            figure.savefig(png, format="png", bbox_inches="tight", dpi=150)
            return {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": caption}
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
                "Use lumen.notebook.configure(max_rows=...) for more, or None for every row."
            )
        rows = 0 if self.pipeline is None or self.view is None else len(self.pipeline.data)
        dense = isinstance(self.view, hvPlotView) and (self.view.datashade or self.view.kwargs.get("rasterize"))
        if dense and self.view.kind in ("scatter", "points", "line"):
            shown = "blending the categories where they overlap" if self.view.by else "so each pixel shows how many fall there"
            notes.append(f"The chart draws {rows:,} points as a density image, {shown}.")
        if isinstance(self.view, hvPlotView) and self.pipeline is not None:
            data = self.pipeline.data
            steps = {col: data[col].nunique() for col in self.view.groupby or [] if col in data}
            if self.view.kind in GRIDDED_KINDS:
                if dense:
                    notes.append(f"Datashader draws {rows:,} grid cells at screen resolution. The data keeps every cell.")
                elif large_grid(rows, math.prod(steps.values())) and importlib.util.find_spec("datashader") is None:
                    notes.append(
                        f"The chart draws all {rows:,} grid cells, which can be slow. "
                        "Install datashader to draw them at screen resolution instead."
                    )
            if steps:
                labels = ", ".join(f"{count} {col} steps" for col, count in steps.items())
                notes.append(f"The chart has a slider over {labels}.")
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
            size = _image_width(chart.get("application/vnd.vegalite.v5+json", {}).get("width"))
            if "application/vnd.vegalite.v5+json" not in chart and chart.get("text/plain"):
                card.append(f'<p>{html.escape(chart["text/plain"])}</p>')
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
