import io
import json

import pytest

from lumen.sources.ingest import (
    read_file_to_dataframes, read_geo_file, read_html_tables,
    read_json_to_dataframe,
)
from lumen.tests.utils import Polygon, gpd, requires_geopandas


def test_read_csv_non_utf8_encoding():
    """A latin-1 CSV (byte 0xf1 is invalid UTF-8) is parsed via encoding detection."""
    content = "name,county\nJose,Dona Ana\n".replace("Dona", "Do\xf1a").encode("latin-1")
    result = read_file_to_dataframes(io.BytesIO(content), "csv", alias="counties")
    df = result.tables["counties"]
    assert list(df.columns) == ["name", "county"]
    assert df["county"].iloc[0] == "Do\xf1a Ana"


def test_read_json_non_utf8_encoding():
    """A latin-1 JSON payload is decoded via encoding detection."""
    content = '[{"county": "Do\xf1a Ana"}]'.encode("latin-1")
    df = read_json_to_dataframe(content)
    assert df["county"].iloc[0] == "Do\xf1a Ana"



def test_detect_file_encoding_ignores_a_weak_guess(monkeypatch):
    """A low-confidence chardet guess falls back to Windows-1252."""
    import sys
    import types

    from lumen.util import detect_file_encoding

    fake = types.SimpleNamespace(detect=lambda data: {"encoding": "ISO-8859-4", "confidence": 0.02})
    monkeypatch.setitem(sys.modules, "chardet", fake)
    assert detect_file_encoding("Do\xf1a Ana \u20ac".encode("cp1252")) == "cp1252"
    assert detect_file_encoding(b"Do\xf1a \x81") == "latin-1"


def test_detect_file_encoding_keeps_a_confident_guess(monkeypatch):
    import sys
    import types

    from lumen.util import detect_file_encoding

    fake = types.SimpleNamespace(detect=lambda data: {"encoding": "KOI8-R", "confidence": 0.9})
    monkeypatch.setitem(sys.modules, "chardet", fake)
    assert detect_file_encoding("Привет".encode("koi8-r")) == "koi8-r"

class TestJSONParsing:
    """Tests for read_json_to_dataframe utility."""

    @pytest.mark.parametrize(
        "json_data,expected_len,expected_col,expected_values",
        [
            ([{"a": 1}, {"a": 2}], 2, "a", [1, 2]),
            ({"data": [{"b": 10}, {"b": 20}]}, 2, "b", [10, 20]),
            ({"results": [{"c": 100}]}, 1, "c", [100]),
            ({"items": [{"d": 1}, {"d": 2}]}, 2, "d", [1, 2]),
            ({"key": "value", "num": 42}, 1, "key", ["value"]),
        ],
        ids=["list", "dict_with_data", "dict_with_results", "dict_with_items", "single_dict"],
    )
    def test_json_structures(self, json_data, expected_len, expected_col, expected_values):
        """Various JSON structures parsed to DataFrame correctly."""
        content = json.dumps(json_data).encode()
        df = read_json_to_dataframe(content)

        assert len(df) == expected_len
        assert list(df[expected_col]) == expected_values


class TestHTMLParsing:
    """Tests for read_html_tables utility."""

    @pytest.mark.parametrize(
        "html_content,expected_len,expected_col,expected_values",
        [
            (
                "<table><tr><th>name</th></tr><tr><td>alice</td></tr><tr><td>bob</td></tr></table>",
                2,
                "name",
                ["alice", "bob"],
            ),
            (
                "<html><body><table><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table></body></html>",
                1,
                "x",
                [1],
            ),
        ],
        ids=["simple_table", "full_html_doc"],
    )
    def test_html_table_structures(self, html_content, expected_len, expected_col, expected_values):
        """Various HTML table structures parsed to DataFrame correctly."""
        result = read_html_tables(html_content, "data")

        assert len(result) == 1
        df = result["data"]
        assert len(df) == expected_len
        assert list(df[expected_col]) == expected_values

    def test_html_multiple_tables_returns_all(self):
        """When multiple tables exist, returns all as separate tables."""
        html = """
        <html>
        <table><tr><th>small</th></tr><tr><td>1</td></tr></table>
        <table><tr><th>large</th></tr><tr><td>a</td></tr><tr><td>b</td></tr><tr><td>c</td></tr></table>
        </html>
        """
        result = read_html_tables(html, "page")

        assert len(result) == 2
        assert "page_table0" in result
        assert "page_table1" in result
        assert len(result["page_table0"]) == 1
        assert len(result["page_table1"]) == 3

    def test_html_no_tables_raises(self):
        """HTML with no tables raises an error."""
        html = "<html><body><p>No tables here</p></body></html>"

        with pytest.raises((ValueError, ImportError)):
            read_html_tables(html, "data")


@requires_geopandas
def test_read_geo_file_captures_crs():
    """read_geo_file surfaces the source CRS in source_params so DuckDBSource
    can reapply it after the WKB roundtrip."""
    gdf = gpd.GeoDataFrame(
        {"name": ["a"]}, geometry=[Polygon([(0, 0), (1, 0), (1, 1)])], crs="EPSG:4326"
    )
    buf = io.BytesIO(gdf.to_json().encode())
    result = read_geo_file(buf, "geojson", "geo")
    assert result.source_params["geometry_crs"] == "EPSG:4326"
