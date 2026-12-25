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

    def test_html_spans_sections_hidden_and_ragged(self):
        html = """
        <table style="display: none"><tr><th>skip</th></tr><tr><td>0</td></tr></table>
        <table>
          <thead>
            <tr><th rowspan="2">Region</th><th colspan="2">2025</th></tr>
            <tr><th>Q1</th><th>Q2</th></tr>
          </thead>
          <tbody>
            <tr><td rowspan="2">North</td><td>10</td><td>20</td></tr>
            <tr><td>30</td><td>40</td></tr>
          </tbody>
          <tfoot>
            <tr><td>Total</td><td>40</td><td>60</td></tr>
          </tfoot>
        </table>
        <table>
          <tr><th>a</th><th>a</th><th>b</th></tr>
          <tr><td>1</td><td></td><td>"hi, there"</td></tr>
          <tr><td><style>.x{}</style>2</td><td>3</td><td>hello<br>world</td></tr>
        </table>
        <table><tr><td>x</td><td>1</td></tr><tr><td>y</td><td>2</td></tr></table>
        <table><tr><th>only_a</th><th>only_b</th></tr></table>
        """
        result = read_html_tables(html, "page")
        assert list(result) == ["page_table0", "page_table1", "page_table2", "page_table3"]

        t0 = result["page_table0"]
        assert list(t0.columns) == [("Region", "Region"), ("2025", "Q1"), ("2025", "Q2")]
        assert t0[("Region", "Region")].tolist() == ["North", "North", "Total"]
        assert t0[("2025", "Q1")].tolist() == [10, 30, 40]

        t1 = result["page_table1"]
        assert list(t1.columns) == ["a", "a.1", "b"]
        assert t1["a"].tolist() == [1, 2]
        assert t1["b"].tolist() == ['"hi, there"', "hello world"]

        t2 = result["page_table2"]
        assert list(t2.columns) == [0, 1]
        assert t2[1].tolist() == [1, 2]

        t3 = result["page_table3"]
        assert list(t3.columns) == ["only_a", "only_b"]
        assert len(t3) == 0

    def test_html_unclosed_tags_recovered(self):
        html = "<table><tr><th>k<th>v<tr><td>a<td>1<tr><td>b<td>2"
        df = read_html_tables(html, "data")["data"]
        assert list(df.columns) == ["k", "v"]
        assert df["v"].tolist() == [1, 2]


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
