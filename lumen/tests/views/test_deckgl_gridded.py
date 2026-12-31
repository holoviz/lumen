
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


def test_deckgl_numeric_labels_do_not_collide_with_string_fields():
    df = pd.DataFrame([[1, 2, 3, 4, 5]], columns=["lon", "lat", 1, "1", 1.5])
    view = _deckgl_view(df)
    view.spec["layers"][0]["getRadius"] = "@@=col_1"

    model = view.get_panel().get_root()
    data = model.data_sources[0].data
    assert {key: values[0] for key, values in data.items()} == {
        "lon": 1, "lat": 2, "col_1": 3, "1": 4, "col_1_5": 5,
    }
    assert list(df.columns) == ["lon", "lat", 1, "1", 1.5]


def test_deckgl_rejects_ambiguous_numeric_field():
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["lon", "lat", 1, "col_1"])
    with pytest.raises(ValueError, match="col_1"):
        _deckgl_view(df)._get_params()


def test_deckgl_layer_data_keeps_duplicate_string_columns():
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["lon", "lat", "a", "a"])
    with pytest.warns(UserWarning, match="not unique"):
        records = DeckGLView._layer_data(df)
    assert records[0]["lon"] == 1 and records[0]["lat"] == 2 and "a" in records[0]
