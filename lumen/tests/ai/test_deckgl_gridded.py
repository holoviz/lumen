
import pandas as pd
import pytest

from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.views.base import DECKGL_MAX_ROWS, DeckGLView

_GRIDDED = {
    "source_type": "xarray",
    "dims": ["lat", "lon"],
    "coords": {"lat": [3], "lon": [4]},
    "data_vars": ["air"],
    "regular": True,
}

_GRIDDED_3D = {
    "source_type": "xarray",
    "dims": ["time", "lat", "lon"],
    "coords": {"time": [2], "lat": [3], "lon": [4]},
    "data_vars": ["air"],
    "regular": True,
}


def _deckgl_view(df):
    source = InMemorySource(tables={"t": df})
    pipeline = Pipeline(source=source, table="t")
    return DeckGLView(
        pipeline=pipeline,
        spec={
            "initialViewState": {"latitude": 0, "longitude": 0, "zoom": 2},
            "layers": [{"@@type": "ScatterplotLayer", "getPosition": "@@=[lon, lat]"}],
            "views": [{"@@type": "MapView", "controller": True}],
        },
    )


def test_deckglview_row_limit_raises():
    n = DECKGL_MAX_ROWS + 1
    df = pd.DataFrame({"lon": range(n), "lat": range(n), "value": range(n)})
    view = _deckgl_view(df)
    with pytest.raises(ValueError, match="250,000"):
        view._get_params()


def test_deckglview_row_limit_passes_under_threshold():
    df = pd.DataFrame({"lon": [0.0, 1.0], "lat": [0.0, 1.0], "value": [1.0, 2.0]})
    view = _deckgl_view(df)
    params = view._get_params()
    assert "object" in params
    assert params["object"]["layers"][0]["data"] == [
        {"lon": 0.0, "lat": 0.0, "value": 1.0},
        {"lon": 1.0, "lat": 1.0, "value": 2.0},
    ]
