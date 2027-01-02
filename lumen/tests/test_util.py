import datetime as dt
import io
import subprocess
import sys

import pytest

from lumen.util import detect_file_encoding, parse_timedelta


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


@pytest.mark.parametrize('time_str, expected', [
    ('1w', dt.timedelta(weeks=1)),
    ('3h', dt.timedelta(hours=3)),
    ('1d2h3m4s', dt.timedelta(days=1, hours=2, minutes=3, seconds=4)),
])
def test_parse_timedelta(time_str, expected):
    assert parse_timedelta(time_str) == expected


@pytest.mark.parametrize('time_str', ['', '5', '1.5h', 'abc', '3h ago', '1h30'])
def test_parse_timedelta_invalid(time_str):
    assert parse_timedelta(time_str) is None


WESTERN_SAMPLES = [
    '[{"county": "Do\xf1a Ana"}]',
    '[{"city": "Montr\xe9al"}]',
    '[{"city": "M\xfcnchen"}]',
    "name,county\nJose,Do\xf1a Ana\n",
]

NON_WESTERN_SAMPLES = [
    ("cp1251", "Город,Население\n" + "\n".join(f"Москва{i},{i * 1000}" for i in range(10))),
    ("koi8-r", "Город,Население\n" + "\n".join(f"Санкт-Петербург{i},{i * 1000}" for i in range(10))),
    ("shift_jis", "都市,人口\n" + "\n".join(f"東京都{i},{i * 1000}" for i in range(10))),
    ("gbk", "城市,人口\n" + "\n".join(f"北京市{i},{i * 1000}" for i in range(10))),
    ("euc-kr", "도시,인구\n" + "\n".join(f"서울특별시{i},{i * 1000}" for i in range(10))),
    ("cp1253", "Πόλη,Πληθυσμός\n" + "\n".join(f"Αθήνα{i},{i * 1000}" for i in range(10))),
]


@pytest.mark.parametrize("text", WESTERN_SAMPLES)
def test_detect_file_encoding_prefers_western_in_a_near_tie(text):
    pytest.importorskip("chardet")
    data = text.encode("latin-1")
    encoding = detect_file_encoding(data)
    assert encoding == "cp1252"
    assert data.decode(encoding) == text


@pytest.mark.parametrize("codec, text", NON_WESTERN_SAMPLES, ids=[c for c, _ in NON_WESTERN_SAMPLES])
def test_detect_file_encoding_keeps_a_clear_non_western_guess(codec, text):
    pytest.importorskip("chardet")
    data = text.encode(codec)
    assert data.decode(detect_file_encoding(data)) == text


def test_detect_file_encoding_western_fallback_uses_latin1_for_undefined_cp1252_bytes():
    pytest.importorskip("chardet")
    data = b'[{"county": "Do\xf1a Ana\x81"}]'
    assert detect_file_encoding(data) == "latin-1"


@pytest.mark.parametrize('char', ['é', '茶', '🌍'])
def test_detect_file_encoding_split_utf8_character(tmp_path, monkeypatch, char):
    monkeypatch.setitem(sys.modules, 'chardet', None)
    text = f'id,name\n1,{char}'
    data = text.encode('utf-8')
    path = tmp_path / 'names.csv'
    path.write_bytes(data)
    stream = io.BytesIO(data)
    for source in (path, stream, io.StringIO(text)):
        assert detect_file_encoding(source, sample_size=len(text)) == 'utf-8'
    assert stream.tell() == 0
    # An incomplete sequence at the actual end of the file is still invalid.
    assert detect_file_encoding(io.BytesIO(data[:-1]), sample_size=len(text)) != 'utf-8'


def test_detect_file_encoding_without_chardet(monkeypatch):
    monkeypatch.setitem(sys.modules, "chardet", None)
    assert detect_file_encoding("Do\xf1a Ana \u20ac".encode("cp1252")) == "cp1252"
    assert detect_file_encoding(b"Do\xf1a \x81") == "latin-1"
    assert detect_file_encoding("Привет".encode("koi8-r")) in ("cp1252", "latin-1")
