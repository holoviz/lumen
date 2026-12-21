"""An Answer's chart: density images for large point charts, maps, Vega-Lite and the explorer."""
from __future__ import annotations

import importlib.util

from typing import Any

import hvplot.pandas  # noqa: F401  registers .hvplot, used by Answer.map

from ..pipeline import Pipeline
from ..views import VegaLiteView, View, hvPlotView
from ..views.base import GRIDDED_KINDS, hvPlotBaseView, hvPlotUIView

#: Rows a Vega-Lite scatter or line chart draws before the answer draws a
#: density image instead; Vega-Lite inlines every row and slows above this
LARGE_POINTS = 5_000

_POINT_KINDS = {"point": "scatter", "circle": "scatter", "square": "scatter", "tick": "scatter", "line": "line"}

_EXPLORER_KINDS = {**_POINT_KINDS, "bar": "bar", "area": "area", "rect": "heatmap", "boxplot": "box"}


def _point_chart(view: View) -> tuple[str, dict] | None:
    """For a single Vega-Lite scatter or line chart of raw rows, its hvPlot kind and encoding."""
    if not isinstance(view, VegaLiteView):
        return None
    spec = view.spec
    # A transform filters or computes fields, which the raw rows do not have
    if any(key in spec for key in ("layer", "facet", "repeat", "concat", "hconcat", "vconcat", "transform")):
        return None
    mark = spec.get("mark")
    kind = _POINT_KINDS.get(mark.get("type") if isinstance(mark, dict) else mark)
    encoding = spec.get("encoding", {})
    axes = [encoding.get(axis) for axis in ("x", "y")]
    if kind is None or not all(isinstance(a, dict) and a.get("field") for a in axes):
        return None
    if any(key in a for a in axes for key in ("aggregate", "bin")):
        return None
    return kind, encoding


def _density_view(view: View, pipeline: Pipeline | None) -> View:
    """
    A Vega-Lite scatter or line chart of more than LARGE_POINTS rows, drawn
    instead with hvPlot and datashader as a density image, which stays fast
    however many rows there are. Coloured by a category, the categories are
    blended; otherwise each pixel counts its points. Anything else, or
    without datashader, is returned as it is.
    """
    chart = _point_chart(view)
    if chart is None or pipeline is None or len(pipeline.data) <= LARGE_POINTS:
        return view
    if importlib.util.find_spec("datashader") is None:
        return view
    kind, encoding = chart
    params: dict[str, Any] = dict(
        pipeline=view.pipeline, kind=kind, x=encoding["x"]["field"], y=encoding["y"]["field"],
        responsive=True, height=400, title=view.spec.get("title", ""),
    )
    color = encoding.get("color", {})
    if color.get("field") and color.get("type") == "nominal":
        # rasterize keeps one number per pixel and loses the category
        params.update(by=color["field"], datashade=True)
    else:
        params.update(rasterize=True, cnorm="log")
    return hvPlotView(**params)


def _vega_explorer_settings(spec: dict) -> dict[str, Any]:
    """hvPlot equivalents of a Vega-Lite chart's mark and encoding."""
    spec = spec["layer"][0] if spec.get("layer") else spec
    mark = spec.get("mark")
    kind = _EXPLORER_KINDS.get(mark.get("type") if isinstance(mark, dict) else mark)
    if kind is None:
        raise ValueError("hvPlot has no kind for this chart's Vega-Lite mark, so it cannot be tweaked.")
    encoding = spec.get("encoding", {})
    x, y, color = (encoding.get(channel, {}) for channel in ("x", "y", "color"))
    if "transform" in spec or any(key in c for c in (x, y, color) for key in ("aggregate", "bin", "timeUnit")):
        # The explorer plots the rows as they are; it would draw a different chart
        raise ValueError(
            "This chart aggregates or transforms its rows in Vega-Lite, which the explorer "
            "cannot redo; ask for the aggregation in the query, then tweak that answer."
        )
    if kind == "bar" and y.get("type") in ("nominal", "ordinal") and x.get("type") == "quantitative":
        # Vega-Lite draws horizontal bars by swapping the axes; hvPlot keeps the category on x
        kind, x, y = "barh", y, x
    settings = {"kind": kind, "x": x.get("field"), "y": y.get("field")}
    if color.get("field"):
        settings["by" if color.get("type") in ("nominal", "ordinal") else "color"] = color["field"]
    return {k: v for k, v in settings.items() if v is not None}


def _explorer_settings(view: View) -> dict[str, Any]:
    """The hvPlotUIView params that redraw an answer's chart."""
    if isinstance(view, VegaLiteView):
        return _vega_explorer_settings(view.spec)
    names = set(hvPlotBaseView.param) - set(View.param)
    settings = {k: v for k, v in view.param.values().items() if k in names and v not in (None, [], False)}
    if "z" in settings and view.kind not in GRIDDED_KINDS:
        # The explorer colours points and shapes by `color`; a grid takes its variable from the data
        settings["color"] = settings.pop("z")
    if settings.get("geo"):
        # The explorer zooms a map out to the whole globe in Web Mercator unless
        # told otherwise; the chart is framed on its data, and only tiles need Mercator
        settings["global_extent"] = False
        if not settings.get("tiles"):
            settings["projection"] = "PlateCarree"
    return dict(settings, **view.kwargs)


class ChartMixin:
    """The chart, map and explorer of an Answer."""

    def map(self) -> Any:
        """
        An interactive map of the answer's geometry: lonboard's when it is
        installed, otherwise hvPlot's, on a basemap when geoviews is installed.
        """
        gdf = self.gdf
        if gdf is None:
            raise ValueError("This answer has no geometry to map.")
        if importlib.util.find_spec("lonboard") is not None:
            # Deferred: lonboard is optional, and heavy to import
            from lonboard import viz
            m = viz(gdf)
            for layer in m.layers:
                layer.observe(lambda change: setattr(
                    self, "selection", None if change.new is None else gdf.iloc[[change.new]]
                ), names="selected_index")
            return m
        if importlib.util.find_spec("geoviews") is not None:
            return gdf.hvplot(geo=True, tiles="OSM")
        return gdf.hvplot()

    @property
    def chart(self) -> Any:
        """
        The chart as an object to keep working with: an Altair Chart for a
        Vega-Lite answer, the HoloViews object for an hvPlot one, so it can
        be composed with ``+`` and ``*`` or restyled with ``.opts``. None
        when the answer has no chart.
        """
        if self.view is None:
            return None
        if self.spec is None:
            return self.view.get_plot(self.view.get_data())
        try:
            # Deferred: altair is optional
            import altair as alt
        except ImportError as e:
            raise ImportError(
                "answer.chart needs altair for a Vega-Lite chart: pip install altair. "
                "answer.to_vega() gives the spec without it."
            ) from e
        spec = self.to_vega()
        # Chart.from_dict only takes single-view specs
        kinds = {"layer": "LayerChart", "facet": "FacetChart", "repeat": "RepeatChart",
                 "hconcat": "HConcatChart", "vconcat": "VConcatChart", "concat": "ConcatChart"}
        kind = next((name for key, name in kinds.items() if key in spec), "Chart")
        return getattr(alt, kind).from_dict(spec)

    def to_vega(self) -> dict:
        """
        The chart as a self-contained Vega-Lite spec, data inlined. An
        hvPlot map is given as a Vega-Lite map of its geometry.
        """
        if (spec := self._vega_lite_spec() or self._geoshape_spec()) is None:
            raise ValueError("This answer has no Vega-Lite chart; answer.chart gives an hvPlot one.")
        return spec

    def tweak(self) -> Any:
        """
        Open the chart in hvPlot's explorer, preloaded with its kind, axes,
        colours and map settings, to adjust by hand. A Vega-Lite chart opens
        as the matching hvPlot kind. ``.settings()`` on the
        result gives the hvPlot keywords, ``.hvplot()`` the plot.
        """
        if not isinstance(self.view, hvPlotView | VegaLiteView):
            raise ValueError("This answer has no chart to tweak.")
        settings = _explorer_settings(self.view)
        if self.view.pipeline.data.empty:
            raise ValueError("This answer's query returned no rows, so there is nothing to tweak.")
        return hvPlotUIView(pipeline=self.view.pipeline, **settings).get_panel()

    def explore(self, **params) -> Any:
        """Open the conversation's dashboard in FlowDash's Explore view."""
        if self._backend is None:
            raise ValueError("explore needs an answer from ask or chat.")
        return self._followup_backend().explore(self, **params)
