import subprocess
import sys


def test_lumen_util_does_not_eagerly_import_holoviews_or_hvplot():
    code = """
import sys
import lumen.util

assert "holoviews" not in sys.modules
assert "hvplot" not in sys.modules
assert "colorcet" not in sys.modules

from lumen.util import Dimensioned, hvplot_extension
assert Dimensioned.__name__ == "Dimensioned"
assert hvplot_extension is not None
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_geometry_columns_with_repeated_column_names():
    import pandas as pd
    import pytest

    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    from lumen.util import geometry_columns

    geometry = gpd.GeoSeries([Point(0, 0)])
    df = pd.concat([pd.Series([1], name="a"), pd.Series([2], name="a"),
                    geometry.rename("g"), geometry.rename("g")], axis=1)
    assert geometry_columns(df) == ["g"]
    assert geometry_columns(pd.DataFrame([[10, 50]], columns=["a", "a"])) == []


def test_geometry_helpers_accept_native_polars_results():
    import pytest

    pytest.importorskip("geopandas")
    pl = pytest.importorskip("polars")

    from lumen.util import geometry_columns, geometry_to_wkt

    df = pl.DataFrame({"amount": [10]})
    assert geometry_columns(df) == []
    assert geometry_to_wkt(df) is df
