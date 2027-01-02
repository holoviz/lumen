import sqlite3
import subprocess
import sys
import tempfile

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

try:
    import xarray as xr

    from lumen.sources.xarray_sql import XArraySQLSource
    HAS_XARRAY = True
except ImportError:
    HAS_XARRAY = False

from lumen.pipeline import Pipeline
from lumen.sources.data import PROVIDED_SOURCE_NAME, read, resolve_data
from lumen.sources.duckdb import DuckDBSource
from lumen.sources.sqlalchemy import SQLAlchemySource


@pytest.fixture
def test_source():
    """Create a test DuckDB source with sample data."""
    return DuckDBSource(
        uri=':memory:',
        tables={
            'test_table': """
                SELECT * FROM (
                  VALUES (1, 'A', 10.5),
                         (2, 'B', 20.0),
                         (3, 'A', 7.5),
                         (4, 'C', 15.0)
                ) AS t(id, category, value)
            """
        }
    )


@pytest.fixture
def sqlite_db_path():
    """Create a temporary SQLite database file."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        db_path = Path(tmp.name)

    conn = sqlite3.connect(str(db_path))
    conn.execute('CREATE TABLE test (id INTEGER)')
    conn.commit()
    conn.close()

    yield db_path

    # Cleanup
    if db_path.exists():
        db_path.unlink()



class TestResolveData:

    def test_resolve_data_none(self):
        """Test that None returns an empty list."""
        result = resolve_data(None)
        assert result == []

    def test_resolve_data_single_source(self, test_source):
        """Test resolving a single Source instance."""
        result = resolve_data(test_source)
        assert len(result) == 1
        assert result[0] is test_source

    def test_resolve_data_list_of_sources(self, test_source):
        """Test resolving a list of Source instances."""
        source2 = DuckDBSource(
            uri=':memory:',
            tables={'other_table': 'SELECT 1 as id'}
        )
        result = resolve_data([test_source, source2])
        assert len(result) == 2
        assert result[0] is test_source
        assert result[1] is source2

    def test_resolve_data_dataframe(self):
        """A DataFrame becomes a queryable table instead of being dropped."""
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data(df)
        assert len(result) == 1
        assert result[0].get_tables() == ['data']
        pd.testing.assert_frame_equal(result[0].get('data'), df)

    def test_resolve_data_named_dataframes(self):
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data({'penguins': df, 'birds': df})
        assert len(result) == 1
        assert result[0].get_tables() == ['penguins', 'birds']
        pd.testing.assert_frame_equal(result[0].get('birds'), df)

    def test_resolve_data_unnamed_dataframes(self):
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data([df, df])
        assert result[0].get_tables() == ['data_0', 'data_1']

    def test_resolve_data_named_source(self, test_source):
        assert resolve_data({'sales': test_source}) == [test_source]

    def test_resolve_data_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Cannot load data of type object"):
            resolve_data(object())

    @pytest.mark.parametrize("suffix", [".CSV", ".CsV"])
    def test_read_csv_with_mixed_case_extension(self, tmp_path, suffix):
        path = tmp_path / f"PrReviews{suffix}"
        path.write_text("repository,review_hours\nlumen,6\npanel,12\n", encoding="utf-8")

        source = read(path)
        try:
            table, = source.get_tables()
            assert source.get(table).to_dict("records") == [
                {"repository": "lumen", "review_hours": 6},
                {"repository": "panel", "review_hours": 12},
            ]
        finally:
            source.close()

    def test_resolve_data_csv_file_string(self):
        """Test resolving a CSV file path string."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert source.name == PROVIDED_SOURCE_NAME
        # Table key is sanitized (dots replaced with underscores)
        assert 'data_csv' in source.tables
        # Table value is a SQL query
        assert 'READ_CSV' in source.tables['data_csv']

    def test_resolve_data_parquet_file_string(self):
        """Test resolving a Parquet file path string."""
        result = resolve_data('test_data.parquet')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Table key is sanitized
        assert 'test_data_parquet' in source.tables
        assert 'READ_PARQUET' in source.tables['test_data_parquet']

    def test_resolve_data_json_file_string(self):
        """Test resolving a JSON file path string."""
        result = resolve_data('data.json')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_json' in source.tables
        assert 'READ_JSON' in source.tables['data_json']

    def test_resolve_data_jsonl_file_string(self):
        """Test resolving a JSONL (newline-delimited JSON) file path string."""
        result = resolve_data('data.jsonl')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_jsonl' in source.tables
        assert 'READ_JSON' in source.tables['data_jsonl']

    def test_resolve_data_ndjson_file_string(self):
        """Test resolving a NDJSON file path string."""
        result = resolve_data('data.ndjson')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_ndjson' in source.tables
        assert 'READ_JSON' in source.tables['data_ndjson']

    def test_resolve_data_tsv_file_string(self):
        """Test resolving a TSV file path string."""
        result = resolve_data('data.tsv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_tsv' in source.tables
        assert 'READ_CSV' in source.tables['data_tsv']

    def test_resolve_data_parq_file_string(self):
        """Test resolving a .parq file path string."""
        result = resolve_data('data.parq')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_parq' in source.tables

    def test_resolve_data_tuple_with_alias(self):
        """Test resolving a tuple of (alias, path)."""
        result = resolve_data([('my_data', 'path/to/data.csv')])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # The alias becomes the table key
        assert 'my_data' in source.tables
        # The value is a SQL query referencing the file
        assert 'path/to/data.csv' in source.tables['my_data']

    def test_resolve_data_remote_http_url(self):
        """Test resolving a remote HTTP URL (enables httpfs)."""
        result = resolve_data('http://example.com/data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # HTTP URLs should enable httpfs
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers

    def test_resolve_data_remote_https_url(self):
        """Test resolving a remote HTTPS URL (enables httpfs)."""
        result = resolve_data('https://example.com/data.parquet')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers

    def test_resolve_data_no_data_special_case(self):
        """Test that 'no_data' special case is handled correctly."""
        result = resolve_data('no_data')
        assert result == []

    def test_resolve_data_no_data_in_list(self):
        """Test that 'no_data' in a list is skipped but other items are processed."""
        result = resolve_data(['no_data', 'data.csv'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_csv' in source.tables

    def test_resolve_data_multiple_file_types(self):
        """Test resolving multiple file types creates single DuckDBSource."""
        result = resolve_data(['data1.csv', 'data2.parquet', 'data3.json'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Table keys are sanitized
        assert 'data1_csv' in source.tables
        assert 'data2_parquet' in source.tables
        assert 'data3_json' in source.tables

    def test_resolve_data_mixed_sources_and_files(self, test_source):
        """Test resolving a mix of Source instances and file paths."""
        result = resolve_data([test_source, 'data.csv'])
        assert len(result) == 2
        assert result[0] is test_source
        assert isinstance(result[1], DuckDBSource)
        assert 'data_csv' in result[1].tables

    def test_resolve_data_pipeline(self):
        """Test resolving a Pipeline instance creates mirror."""
        # Create a simple pipeline
        source = DuckDBSource(
            uri=':memory:',
            tables={'pipe_table': 'SELECT 1 as id'}
        )
        pipeline = Pipeline(source=source, table='pipe_table')

        result = resolve_data(pipeline)
        assert len(result) == 1
        resolved_source = result[0]
        assert isinstance(resolved_source, DuckDBSource)
        assert pipeline.name in resolved_source.mirrors
        assert resolved_source.mirrors[pipeline.name] is pipeline

    def test_resolve_data_path_object(self):
        """Test resolving a Path object."""
        path = Path('data/test.csv')
        result = resolve_data(path)
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Path is converted to string and sanitized for table key
        assert 'data_test_csv' in source.tables

    def test_resolve_data_duckdb_connection_string(self):
        """Test resolving a DuckDB connection string."""
        # Create a proper DuckDB file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / 'test.duckdb'
            conn = duckdb.connect(str(db_path))
            conn.execute('CREATE TABLE test (id INTEGER)')
            conn.close()

            result = resolve_data(f'duckdb:///{db_path}')
            assert len(result) == 1
            source = result[0]
            assert isinstance(source, DuckDBSource)

            # Close the DuckDB connection to release file locks (required on Windows)
            source.close()

    def test_resolve_data_db_file_duckdb(self):
        """Test resolving a .db file that is actually DuckDB."""
        # Create a proper DuckDB file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / 'test.db'
            conn = duckdb.connect(str(db_path))
            conn.execute('CREATE TABLE test (id INTEGER)')
            conn.close()

            result = resolve_data(str(db_path))
            assert len(result) == 1
            source = result[0]
            assert isinstance(source, DuckDBSource)

            # Close the DuckDB connection to release file locks (required on Windows)
            source.close()

    def test_resolve_data_db_file_not_found(self):
        """Test that resolving a non-existent .db file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Database file not found"):
            resolve_data('/nonexistent/path/to/database.db')

    def test_resolve_data_unsupported_file_type(self):
        """Test that resolving an unsupported file type raises ValueError."""
        with pytest.raises(ValueError, match="Could not determine how to load"):
            resolve_data('data.xyz')

    def test_resolve_data_dict_with_file_paths(self):
        """Test that dict with file paths uses keys as aliases."""
        result = resolve_data({'alias1': 'data1.csv', 'alias2': 'data2.parquet'})
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # The dict keys should become the table aliases
        assert 'alias1' in source.tables
        assert 'alias2' in source.tables
        # Values are SQL queries referencing the files
        assert 'data1.csv' in source.tables['alias1']
        assert 'data2.parquet' in source.tables['alias2']

    def test_resolve_data_local_files_no_httpfs(self):
        """Test that local files don't enable httpfs."""
        result = resolve_data(['data.csv', 'data.parquet'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Local files should not have httpfs initializers
        assert source.initializers == []

    def test_resolve_data_mixed_local_and_remote(self):
        """Test resolving a mix of local and remote files."""
        result = resolve_data(['local.csv', 'https://example.com/remote.csv'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Should have httpfs because of remote file
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers
        # Table keys are sanitized
        assert 'local_csv' in source.tables
        assert 'https_example_com_remote_csv' in source.tables

    def test_resolve_data_db_file_sqlite(self, sqlite_db_path):
        """Test resolving a .db file that is actually SQLite."""
        result = resolve_data(str(sqlite_db_path))
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, SQLAlchemySource)

    def test_resolve_data_sqlite_connection_string(self, sqlite_db_path):
        """Test resolving a SQLite connection string."""
        result = resolve_data(f'sqlite:///{sqlite_db_path}')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, SQLAlchemySource)

    def test_resolve_data_empty_list(self):
        """Test that an empty list returns an empty list."""
        result = resolve_data([])
        assert result == []

    def test_resolve_data_empty_dict(self):
        """Test that an empty dict returns an empty list."""
        result = resolve_data({})
        assert result == []

    def test_resolve_data_source_memory_uri(self):
        """Test that the created DuckDBSource uses memory URI."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert source.uri == ':memory:'

    def test_resolve_data_provided_source_name(self):
        """Test that created DuckDBSource has the PROVIDED_SOURCE_NAME."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert source.name == PROVIDED_SOURCE_NAME

    def test_resolve_data_multiple_pipelines(self):
        """Test resolving multiple Pipeline instances."""
        source1 = DuckDBSource(
            uri=':memory:',
            tables={'table1': 'SELECT 1 as id'}
        )
        source2 = DuckDBSource(
            uri=':memory:',
            tables={'table2': 'SELECT 2 as id'}
        )
        pipeline1 = Pipeline(source=source1, table='table1')
        pipeline2 = Pipeline(source=source2, table='table2')

        result = resolve_data([pipeline1, pipeline2])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert pipeline1.name in source.mirrors
        assert pipeline2.name in source.mirrors

    def test_resolve_data_pipeline_and_files(self):
        """Test resolving a mix of Pipeline and file paths."""
        source = DuckDBSource(
            uri=':memory:',
            tables={'pipe_table': 'SELECT 1 as id'}
        )
        pipeline = Pipeline(source=source, table='pipe_table')

        result = resolve_data([pipeline, 'data.csv'])
        assert len(result) == 1
        duckdb_source = result[0]
        assert isinstance(duckdb_source, DuckDBSource)
        assert pipeline.name in duckdb_source.mirrors
        # Table key is sanitized
        assert 'data_csv' in duckdb_source.tables

    @pytest.mark.skipif(not HAS_XARRAY, reason="xarray not installed")
    def test_resolve_data_netcdf_file(self):
        """Test resolving a NetCDF file creates XArraySQLSource."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            nc_path = Path(tmpdir) / 'test.nc'
            ds = xr.Dataset({'temperature': (('lat', 'lon'), np.random.rand(3, 4))})
            try:
                ds.to_netcdf(nc_path)
            except Exception:
                pytest.skip("NetCDF write backend unavailable")
            result = resolve_data(str(nc_path))
            assert len(result) == 1
            assert isinstance(result[0], XArraySQLSource)
            assert 'temperature' in result[0].get_tables()

    def test_resolve_data_xarray_import_error(self):
        """Test graceful error when xarray-sql not installed."""
        with patch('lumen.sources.xarray_sql.try_import_xarray', return_value=None):
            with pytest.raises(ImportError, match="xarray"):
                resolve_data('data.nc')

    @pytest.mark.skipif(not HAS_XARRAY, reason="xarray not installed")
    def test_resolve_data_mixed_xarray_and_csv(self):
        """Test that .nc creates separate source while .csv goes to DuckDB."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            nc_path = Path(tmpdir) / 'test.nc'
            ds = xr.Dataset({'temp': (('x',), np.array([1.0, 2.0]))})
            try:
                ds.to_netcdf(nc_path)
            except Exception:
                pytest.skip("NetCDF write backend unavailable")
            result = resolve_data([str(nc_path), 'data.csv'])
            assert len(result) == 2
            xarray_sources = [s for s in result if isinstance(s, XArraySQLSource)]
            duckdb_sources = [s for s in result if isinstance(s, DuckDBSource)]
            assert len(xarray_sources) == 1
            assert len(duckdb_sources) == 1


def _frames():
    data = {'a': [1, 2, 3]}
    yield 'pandas', lambda: pd.DataFrame(data)
    yield 'polars', lambda: pytest.importorskip('polars').DataFrame(data)
    yield 'pyarrow', lambda: pytest.importorskip('pyarrow').table(data)
    yield 'relation', lambda: duckdb.sql('SELECT * FROM range(1, 4) t(a)')


@pytest.mark.parametrize('make', [m for _, m in _frames()], ids=[n for n, _ in _frames()])
def test_read_frame(make):
    source = read(make())
    assert source.get_tables() == ['data']
    assert list(source.get('data')['a']) == [1, 2, 3]


def test_read_loads_extensions():
    source = read(pd.DataFrame({'a': [1]}), extensions=['json'])
    assert isinstance(source, DuckDBSource)
    assert source.initializers[-2:] == ['INSTALL "json";', 'LOAD "json";']
    assert source.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == '1'


def test_read_extensions_round_trip_through_spec(tmp_path):
    csv = tmp_path / 'orders.csv'
    pd.DataFrame({'amount': [10, 20]}).to_csv(csv, index=False)
    source = read(str(csv), extensions=['json'])
    restored = DuckDBSource.from_spec(source.to_spec())
    assert restored.initializers == source.initializers
    assert restored.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == '1'
    (table,) = restored.get_tables()
    assert list(restored.get(table)['amount']) == [10, 20]


def test_read_extensions_into_a_non_duckdb_source_raises():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    grid = xr.Dataset({'t': (('x',), [1.0, 2.0])})
    with pytest.raises(ValueError, match='extensions load into DuckDB'):
        read(grid, extensions=['json'])


@pytest.mark.parametrize('extensions', ['json', '', b'json'])
def test_read_extensions_as_a_string_raises(extensions):
    with pytest.raises(TypeError, match=r"extensions=\["):
        read(pd.DataFrame({'a': [1]}), extensions=extensions)


def test_read_extensions_from_a_generator():
    source = read(pd.DataFrame({'a': [1]}), extensions=(e for e in ['json']))
    assert source.initializers[-2:] == ['INSTALL "json";', 'LOAD "json";']


def test_lumen_read_loads_extensions():
    import lumen
    source = lumen.read(pd.DataFrame({'a': [1]}), extensions=['json'])
    assert source.initializers[-2:] == ['INSTALL "json";', 'LOAD "json";']


@pytest.mark.parametrize('name', ['json; DROP TABLE data', 'h3 FROM community', '', 3, 'json\n', 'a\u00e9'])
def test_read_invalid_extension_name_raises_before_reading(name):
    with patch('lumen.sources.data.resolve_data') as resolve:
        with pytest.raises(ValueError, match='is not a DuckDB extension name'):
            read(pd.DataFrame({'a': [1]}), extensions=['json', name])
    resolve.assert_not_called()


def test_read_extensions_into_a_locked_down_source_raises(tmp_path):
    source = DuckDBSource.from_df({'data': pd.DataFrame({'a': [1]})})
    source.lock_down([tmp_path])
    with pytest.raises(RuntimeError, match='locked down'):
        read(source, extensions=['json'])


def test_read_mixed_dict_is_one_source(tmp_path):
    pl = pytest.importorskip('polars')
    csv = tmp_path / 'orders.csv'
    pd.DataFrame({'amount': [10, 20]}).to_csv(csv, index=False)
    source = read({'people': pd.DataFrame({'name': ['a', 'b']}), 'scores': pl.DataFrame({'s': [1.5]}), 'orders': str(csv)})
    assert sorted(source.get_tables()) == ['orders', 'people', 'scores']
    totals = source.execute('SELECT (SELECT COUNT(*) FROM people) AS p, (SELECT SUM(amount) FROM orders) AS o')
    assert totals.to_dict('records') == [{'p': 2, 'o': 30.0}]


def test_read_mixed_dict_joins_a_frame_a_grid_and_a_connection(tmp_path):
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    conn = duckdb.connect(str(tmp_path / 'user.duckdb'))
    conn.execute("CREATE TABLE orders AS SELECT * FROM (VALUES ('A', 10), ('B', 20)) t(species, amount)")
    grid = xr.Dataset({'temp': (('species', 'day'), [[9.0, 11.0], [19.0, 21.0]])}, coords={'species': ['A', 'B'], 'day': [1, 2]})
    source = read({'people': pd.DataFrame({'species': ['A', 'B'], 'mass': [3700, 5000]}), 'climate': grid, 'shop': conn})

    assert sorted(source.get_tables()) == ['climate', 'orders', 'people']
    joined = source.execute(
        'SELECT p.species, o.amount, AVG(c.temp) AS temp FROM people p '
        'JOIN orders o USING (species) JOIN climate c USING (species) GROUP BY ALL ORDER BY 1'
    )
    assert joined.values.tolist() == [['A', 10, 10.0], ['B', 20, 20.0]]
    # The user's database only ever had its own table
    assert conn.execute('SELECT table_name FROM information_schema.tables').fetchall() == [('orders',)]


def test_read_mixed_connection_table_clashing_with_a_frame_raises():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE people AS SELECT 1 AS a')
    with pytest.raises(ValueError, match="'people' has the same name"):
        read({'people': pd.DataFrame({'a': [2]}), 'shop': conn})


def test_read_mixed_connection_table_clashing_with_an_unnamed_frame_raises():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE data AS SELECT 1 AS a')
    with pytest.raises(ValueError, match="'data' has the same name"):
        read([pd.DataFrame({'a': [2]}), conn])


def test_read_two_grids_share_one_source():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    a = xr.Dataset({'t': ('x', [1.0, 2.0])}, coords={'x': [0, 1]})
    b = xr.Dataset({'u': ('x', [3.0, 4.0])}, coords={'x': [0, 1]})
    source = read({'a': a, 'b': b})
    assert source.execute('SELECT SUM(t + u) AS s FROM a JOIN b USING (x)').iloc[0, 0] == 10.0


def _view_sql(source, name):
    """The SQL of a DuckDB view; a table copied into DuckDB has none."""
    rows = source._connection.execute('SELECT sql FROM duckdb_views() WHERE view_name = ?', [name]).fetchall()
    return rows[0][0] if rows else ''


def test_read_glob_stays_a_scan_over_the_files(tmp_path):
    for i in range(2):
        pd.DataFrame({'a': range(i * 5, i * 5 + 5)}).to_parquet(tmp_path / f'part{i}.parquet')
    source = read({'parts': str(tmp_path / '*.parquet')})
    # A view reading the files on each query, not a table copied into DuckDB
    assert 'parquet' in _view_sql(source, 'parts').lower()
    assert source.execute('SELECT COUNT(*) AS n, MAX(a) AS m FROM parts').values.tolist() == [[10, 9]]


def test_read_url_is_queried_over_http(tmp_path):
    import functools
    import http.server
    import threading
    try:
        duckdb.connect().execute('LOAD httpfs')
    except duckdb.Error:
        pytest.skip('DuckDB httpfs extension is not available')
    pd.DataFrame({'a': [1, 2, 3]}).to_parquet(tmp_path / 'remote.parquet')
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f'http://127.0.0.1:{server.server_port}/remote.parquet'
        source = read({'remote': url})
        assert url in _view_sql(source, 'remote')
        assert source.execute('SELECT SUM(a) AS s FROM remote').iloc[0, 0] == 6
    finally:
        server.shutdown()


def test_read_keeps_a_chunked_dataset_lazy():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    pytest.importorskip('dask')
    ds = xr.Dataset({'t': (('x', 'y'), np.arange(400.0).reshape(20, 20))}).chunk({'x': 5})
    source = read(ds)
    assert source.execute('SELECT COUNT(*) AS n FROM t WHERE x < 5').iloc[0, 0] == 100
    # Still dask-backed after the query, so nothing was loaded whole
    assert source._dataset.t.chunks is not None


def test_read_geojson_names_its_crs_on_the_column_type(tmp_path):
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import Point
    gpd.GeoDataFrame({'n': ['a']}, geometry=[Point(13.4, 52.5)], crs='EPSG:4326').to_file(tmp_path / 'p.geojson')
    source = read(str(tmp_path / 'p.geojson'))
    table = source.get_tables()[0]
    types = dict((row[0], row[1]) for row in source._connection.execute(f'DESCRIBE "{table}"').fetchall())
    assert types['geometry'] == "GEOMETRY('EPSG:4326')"


def test_read_duckdb_connection():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE t AS SELECT * FROM range(3) r(a)')
    source = read(conn)
    assert source.get_tables() == ['t']
    assert len(source.get('t')) == 3


@pytest.mark.parametrize('as_array', [False, True], ids=['dataset', 'dataarray'])
def test_read_xarray(as_array):
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    da = xr.DataArray(np.arange(3.0), dims='x', coords={'x': [0, 1, 2]}, name='temp')
    source = read(da if as_array else da.to_dataset())
    assert isinstance(source, XArraySQLSource)
    assert source.get_tables() == ['temp']
    assert list(source.get('temp').sort_values('x')['temp']) == [0.0, 1.0, 2.0]


def test_read_names_a_dataarray_from_its_key():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    da = xr.DataArray(np.arange(3.0), dims='x', coords={'x': [0, 1, 2]})
    assert read({'temp': da}).get_tables() == ['temp']


def test_read_several_sources_raises():
    # Ready-made Sources stay as they are, so two of them cannot be one source
    first, second = DuckDBSource(uri=':memory:', tables={}), DuckDBSource(uri=':memory:', tables={})
    with pytest.raises(ValueError, match='resolved to 2 sources'):
        read([first, second])


def test_read_duckdb_connection_leaves_it_open():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE t AS SELECT 1 AS a')
    read(conn).close()
    assert conn.execute('SELECT a FROM t').fetchone() == (1,)


def test_read_pipeline_lists_its_table():
    pipeline = Pipeline(source=DuckDBSource.from_df({'t': pd.DataFrame({'a': [1, 2]})}), table='t')
    source = read({'t': pipeline})
    assert source.get_tables() == ['t']
    assert list(source.get('t')['a']) == [1, 2]
    assert len(read(pipeline).get(pipeline.name)) == 2


def test_lumen_read_does_not_import_lumen_ai():
    code = (
        "import sys, lumen, pandas as pd; lumen.read(pd.DataFrame({'a': [1]})); "
        "assert 'lumen.ai' not in sys.modules"
    )
    subprocess.run([sys.executable, '-c', code], check=True)


def test_lumen_read_is_exposed():
    import lumen
    assert lumen.read(pd.DataFrame({'a': [1]})).get_tables() == ['data']


def test_resolve_data_geojson_startup(tmp_path):
    """A .geojson path at startup loads via read_geo_file instead of raising (gh-1900)."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"county": ["A", "B"], "population": [10, 20]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1)]),
            Polygon([(1, 1), (2, 1), (2, 2)]),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "counties.geojson"
    gdf.to_file(path, driver="GeoJSON")

    sources = resolve_data([str(path)])

    assert len(sources) == 1
    source = sources[0]
    assert "counties" in source.get_tables()
    # geometry is registered as a real GEOMETRY column; ST_AsText returns text so
    # this verifies loading without needing the GEOMETRY fetch fix from #1903
    wkt = source.execute("SELECT ST_AsText(geometry) AS wkt FROM counties LIMIT 1")
    assert wkt["wkt"].iloc[0].startswith("POLYGON")


def test_resolve_data_geojson_startup_keeps_crs(tmp_path):
    """The CRS read_geo_file captures must reach the source, so the fetched
    geometry comes back geographic instead of CRS-less."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"county": ["A"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1)])],
        crs="EPSG:4326",
    )
    path = tmp_path / "counties.geojson"
    gdf.to_file(path, driver="GeoJSON")

    (source,) = resolve_data([str(path)])

    assert source.geometry_crs == "EPSG:4326"
    result = source.get("counties")
    assert result.crs is not None
    assert result.crs.to_epsg() == 4326
