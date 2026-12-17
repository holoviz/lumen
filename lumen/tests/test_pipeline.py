import pathlib

import pandas as pd
import panel as pn
import param
import pytest

try:
    import duckdb

    from lumen.sources.duckdb import DuckDBSource
except Exception:
    duckdb = None


from lumen.filters.base import ConstantFilter, ParamFilter
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.tests.utils import Polygon, gpd, requires_geopandas
from lumen.transforms.base import Columns, Iloc, Transform
from lumen.transforms.sql import SQLSort
from lumen.validation import ValidationError


def assert_df_equal(df1, df2):
    pd.testing.assert_frame_equal(df1, df2, check_dtype=False)

def test_pipeline_source_only(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))
    pipeline = Pipeline(source=source, table='test')

    assert_df_equal(pipeline.data, mixed_df)

    source.tables = {'test': 'test2.csv'}
    assert_df_equal(pipeline.data, mixed_df[::-1].reset_index(drop=True))

def test_compute_data_without_sql():
    """FlowDash calls _compute_data without arguments for non-SQL sources."""
    frame = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
    source = InMemorySource(tables={'t': frame})
    pipeline = Pipeline(source=source, table='t', transforms=[Columns(columns=['a'])])

    pd.testing.assert_frame_equal(pipeline._compute_data(), frame[['a']])

@pytest.mark.parametrize('value', ['$variables.region', "$variables.region + 'x'"])
def test_pipeline_from_spec_rejects_variable_filter_value(value):
    source = InMemorySource(tables={'t': pd.DataFrame({'region': ['west', 'east']})})
    with pytest.raises(ValueError, match='no dashboard variables'):
        Pipeline.from_spec({
            'source': source,
            'table': 't',
            'filters': [{'type': 'constant', 'field': 'region', 'value': value}],
        })

def test_pipeline_change_table(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))
    source.tables = {'test': 'test.csv', 'test2': 'test2.csv'}
    pipeline = Pipeline(source=source, table='test')

    assert_df_equal(pipeline.data, mixed_df)

    pipeline.table = 'test2'
    assert_df_equal(pipeline.data, mixed_df[::-1].reset_index(drop=True))

def test_pipeline_with_filter(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))
    cfilter = ConstantFilter(field='A', value=(1, 2))
    pipeline = Pipeline(source=source, filters=[cfilter], table='test')

    expected = mixed_df.iloc[1:3]
    assert_df_equal(pipeline.data, expected)

    # Update
    cfilter.value = (0, 2)
    expected = mixed_df.iloc[0:3]
    assert_df_equal(pipeline.data, expected)

def test_pipeline_manual_with_filter(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))
    cfilter = ConstantFilter(field='A', value=(1, 2))
    pipeline = Pipeline(source=source, filters=[cfilter], table='test', auto_update=False)

    expected = mixed_df.iloc[1:3]
    assert_df_equal(pipeline.data, expected)

    # Update filter
    cfilter.value = (0, 2)
    assert_df_equal(pipeline.data, expected)

    # Trigger pipeline update
    pipeline.param.trigger('update')
    expected = mixed_df.iloc[0:3]
    assert_df_equal(pipeline.data, expected)

def test_pipeline_with_transform(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    transform = Columns(columns=['A', 'B'])
    pipeline = Pipeline(source=source, transforms=[transform], table='test')

    expected = mixed_df[['A', 'B']]
    assert_df_equal(pipeline.data, expected)

    # Update
    transform.columns = ['B', 'C']
    expected = mixed_df[['B', 'C']]
    assert_df_equal(pipeline.data, expected)

def test_pipeline_manual_with_transform(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    transform = Columns(columns=['A', 'B'])
    pipeline = Pipeline(source=source, transforms=[transform], table='test', auto_update=False)

    expected = mixed_df[['A', 'B']]
    assert_df_equal(pipeline.data, expected)

    # Update transform
    transform.columns = ['B', 'C']
    assert_df_equal(pipeline.data, expected)

    # Trigger update
    pipeline.param.trigger('update')
    expected = mixed_df[['B', 'C']]
    assert_df_equal(pipeline.data, expected)

def test_pipeline_chained_with_filter(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    cfilter1 = ConstantFilter(field='A', value=(1, 3))
    cfilter2 = ConstantFilter(field='B', value=1.0)
    pipeline1 = Pipeline(source=source, filters=[cfilter1], table='test')
    pipeline2 = pipeline1.chain(filters=[cfilter2])

    expected = mixed_df.iloc[[1, 3]]
    assert_df_equal(pipeline2.data, expected)

    # Update
    cfilter1.value = (2, 3)
    expected = mixed_df.iloc[[3]]
    assert_df_equal(pipeline2.data, expected)

    cfilter2.value = 0.0
    expected = mixed_df.iloc[[2]]
    assert_df_equal(pipeline2.data, expected)

def test_pipeline_manual_chained_with_filter(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    cfilter1 = ConstantFilter(field='A', value=(1, 3))
    cfilter2 = ConstantFilter(field='B', value=1.0)
    pipeline1 = Pipeline(source=source, filters=[cfilter1], table='test', auto_update=False)
    pipeline2 = pipeline1.chain(filters=[cfilter2], _chain_update=True)

    expected = mixed_df.iloc[[1, 3]]
    assert_df_equal(pipeline2.data, expected)

    # Update filter
    cfilter1.value = (2, 3)
    assert_df_equal(pipeline2.data, expected)

    # Trigger update
    pipeline1.param.trigger('update')
    expected = mixed_df.iloc[[3]]
    assert_df_equal(pipeline2.data, expected)

    # Update chained filter
    cfilter2.value = 0.0
    assert_df_equal(pipeline2.data, expected)

    # Trigger update
    pipeline2.param.trigger('update')
    expected = mixed_df.iloc[[2]]
    assert_df_equal(pipeline2.data, expected)

def test_pipeline_chained_with_transform(make_filesource, mixed_df):
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    cfilter = ConstantFilter(field='A', value=(1, 2))
    pipeline1 = Pipeline(source=source, filters=[cfilter], table='test')
    transform = Columns(columns=['A', 'B'])
    pipeline2 = pipeline1.chain(transforms=[transform])

    expected = mixed_df.iloc[1:3][['A', 'B']]
    assert_df_equal(pipeline2.data, expected)

    # Update
    cfilter.value = (2, 3)
    expected = mixed_df.iloc[2:4][['A', 'B']]
    assert_df_equal(pipeline2.data, expected)

    transform.columns = ['B', 'C']
    expected = mixed_df.iloc[2:4][['B', 'C']]
    assert_df_equal(pipeline2.data, expected)

def test_not_removing_type(penguins_file):
    spec = {
        "source": {"type": "file", "tables": {"penguins": penguins_file}},
    }
    spec_org = spec.copy()
    Pipeline.from_spec(spec)
    Pipeline.from_spec(spec)
    assert spec == spec_org

def test_pipeline_auto_filters(penguins_file):
    spec = {
        "source": {
            "type": "file",
            "tables": {"penguins": penguins_file}
        },
        'filters': 'auto'
    }
    pipeline = Pipeline.from_spec(spec)
    assert len(pipeline.filters) == 9

def test_pipeline_auto_filters_sql_source():
    if duckdb is None:
        pytest.skip("duckdb is not installed")
    source = DuckDBSource.from_df({'penguins': pd.DataFrame({
        'species': ['Adelie', 'Gentoo', 'Adelie'],
        'body_mass_g': [3300.0, 5200.0, 3550.0],
        'year': [2007, 2008, 2009],
    })})
    assert '__len__' in source.get_schema('penguins')
    pipeline = Pipeline(source=source, table='penguins', filters='auto')
    assert [filt.field for filt in pipeline.filters] == ['species', 'body_mass_g', 'year']

def test_pipeline_from_spec_unresolved_pipeline_error():
    """Regression test: ValidationError must interpolate the pipeline name."""
    spec = {
        'pipeline': 'nonexistent_pipeline',
    }
    with pytest.raises(ValidationError, match='nonexistent_pipeline'):
        Pipeline.from_spec(spec)


class _Toggle(Transform):

    fail = param.Boolean(default=False)

    transform_type = 'test_toggle'

    def apply(self, table):
        if self.fail:
            raise KeyError('missing_column')
        return table


def test_failed_auto_update_keeps_last_frame(make_filesource):
    """Reading data after a notified failure must not rerun the failing transform."""
    source = make_filesource(str(pathlib.Path(__file__).parent / 'sources'))
    toggle = _Toggle()
    pipeline = Pipeline(source=source, table='test', transforms=[toggle])
    previous = pipeline.data
    changes = []
    pipeline.param.watch(changes.append, 'data')
    with pn.config.set(notifications=True):
        notifications = pn.state.notifications.notifications
        before = len(notifications)
        toggle.fail = True
        assert pipeline.data is previous
        assert len(pn.state.notifications.notifications) == before + 1
    assert not changes


def test_manual_update_publishes_data_before_clearing_stale(make_filesource):
    source = make_filesource(str(pathlib.Path(__file__).parent / 'sources'))
    pipeline = Pipeline(source=source, table='test', auto_update=False)
    pipeline.transforms = [_Toggle()]
    events = []
    pipeline.param.watch(lambda e: events.append(e.name), ['data', '_stale'])
    pipeline.update = True
    assert events == ['data', '_stale']


def test_pipeline_update_data_resets_loading_on_error(make_filesource):
    """Regression test: loading flag must reset even when _compute_data raises."""
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))

    class FailTransform(Transform):
        transform_type = 'fail'
        def apply(self, table):
            raise RuntimeError("deliberate failure")

    pipeline = Pipeline(source=source, table='test', transforms=[FailTransform()])

    # Force an update — _compute_data will raise due to FailTransform.
    # @catch_and_notify may or may not re-raise depending on whether
    # panel notifications are enabled, so we don't assert on the exception.
    try:
        pipeline._update_data(force=True)
    except RuntimeError:
        pass

    # The loading flag must be False so future updates aren't blocked
    assert not pipeline._update_widget.loading


@requires_geopandas
def test_pipeline_preserves_geodataframe():
    """A GeoDataFrame survives source -> filter -> Pipeline.data without downcast."""
    if duckdb is None:
        pytest.skip("duckdb is not installed")
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    gdf = gpd.GeoDataFrame(
        {
            'pop': [1, 2, 3],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1)]),
                Polygon([(4, 0), (5, 0), (5, 1)]),
            ],
        },
        crs='EPSG:4326',
    )
    tmp = pd.DataFrame({'pop': gdf['pop'], 'geometry': gdf['geometry'].to_wkb()})
    source._connection.register('geo_temp', tmp)
    source._connection.execute(
        'CREATE TABLE geo_tbl AS '
        'SELECT pop, ST_GeomFromWKB(geometry) AS geometry FROM geo_temp'
    )

    cfilter = ConstantFilter(field='pop', value=(2, 3))
    pipeline = Pipeline(source=source, filters=[cfilter], table='geo')
    data = pipeline.data
    assert isinstance(data, gpd.GeoDataFrame)
    assert 'geometry' in data.columns
    assert len(data) == 2
    assert data.geometry.notna().all()


@pytest.fixture
def duckdb_pushdown_source():
    """A three-column DuckDB table plus a record of every query it runs."""
    if duckdb is None:
        pytest.skip("duckdb is not installed")
    queries = []

    def make():
        source = DuckDBSource(tables={'t': 'SELECT * FROM t'}, uri=':memory:')
        source._connection.execute(
            "CREATE TABLE t AS SELECT * FROM "
            "(VALUES (3, 'b', 1.5), (1, 'a', 2.5), (2, 'b', 3.5)) v(n, grp, f)"
        )
        return source

    original = DuckDBSource._fetch_df

    def record(self, cursor, sql_expr, *args, **kwargs):
        queries.append(sql_expr)
        return original(self, cursor, sql_expr, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DuckDBSource, '_fetch_df', record)
        yield make, queries


def _query_and_data(make, queries, **params):
    """Return the SQL that materialised the data, and the data itself.

    The Pipeline queries the schema on construction, so the query that
    matters is the one issued once ``data`` is read.
    """
    pipeline = Pipeline(source=make(), table='t', **params)
    queries.clear()
    data = pipeline.data
    return queries[-1], data


def test_pipeline_pushes_projection_into_sql(duckdb_pushdown_source):
    """The columns a pipeline projects to are selected by the query, not by pandas."""
    make, queries = duckdb_pushdown_source
    transforms = [Columns(columns=['n'])]
    sql, data = _query_and_data(make, queries, transforms=transforms)
    assert 'SELECT n FROM' in sql
    assert 'grp' not in sql

    plain_sql, plain_data = _query_and_data(
        make, queries, transforms=transforms, sql_pushdown=False
    )
    assert plain_sql == 'SELECT * FROM t'
    assert_df_equal(data, plain_data)


def test_pipeline_pushdown_skipped_without_a_columns_transform(duckdb_pushdown_source):
    """With no projection the pipeline still owes the caller every column."""
    make, queries = duckdb_pushdown_source
    sql, data = _query_and_data(make, queries, transforms=[Iloc(end=10)])
    assert sql == 'SELECT * FROM t'
    assert list(data.columns) == ['n', 'grp', 'f']


def test_pipeline_pushdown_skipped_for_unknown_transform(duckdb_pushdown_source):
    """A transform that does not name its columns may read any of them."""
    make, queries = duckdb_pushdown_source
    sql, data = _query_and_data(
        make, queries, transforms=[Iloc(start=0), Columns(columns=['n'])]
    )
    assert sql == 'SELECT * FROM t'
    assert list(data.columns) == ['n']


def test_pipeline_pushdown_keeps_filtered_columns(duckdb_pushdown_source):
    """A column that is only filtered on still has to reach the filter."""
    make, queries = duckdb_pushdown_source
    sql, data = _query_and_data(
        make, queries, transforms=[Columns(columns=['n'])],
        filters=[ConstantFilter(field='grp', value='b')],
    )
    assert sql.startswith('SELECT n, grp FROM')
    assert list(data.columns) == ['n']
    assert sorted(data['n']) == [2, 3]


def test_pipeline_pushdown_skipped_with_param_filter(duckdb_pushdown_source):
    """A ParamFilter reads the source output before the transforms narrow it."""
    make, queries = duckdb_pushdown_source
    sql, _ = _query_and_data(
        make, queries, transforms=[Columns(columns=['n'])], filters=[ParamFilter()]
    )
    assert sql == 'SELECT * FROM t'


def test_pipeline_pushdown_skipped_when_nothing_is_dropped(duckdb_pushdown_source):
    """Projecting to every column is not worth a subquery."""
    make, queries = duckdb_pushdown_source
    sql, _ = _query_and_data(
        make, queries, transforms=[Columns(columns=['n', 'grp', 'f'])]
    )
    assert sql == 'SELECT * FROM t'


def test_pipeline_pushdown_runs_after_declared_sql_transforms(duckdb_pushdown_source):
    """A user's own SQL transform still sees the columns it was written against."""
    make, queries = duckdb_pushdown_source
    sql, data = _query_and_data(
        make, queries, transforms=[Columns(columns=['n'])],
        sql_transforms=[SQLSort(by=['grp'])],
    )
    assert 'ORDER BY grp' in sql
    assert sql.startswith('SELECT n FROM')
    assert list(data.columns) == ['n']


def test_pipeline_pushdown_ignores_non_sql_source(make_filesource, mixed_df):
    """A source with no SQL to push into is left alone."""
    root = pathlib.Path(__file__).parent / 'sources'
    source = make_filesource(str(root))
    pipeline = Pipeline(source=source, table='test', transforms=[Columns(columns=['A', 'B'])])
    assert pipeline._pushdown_transform() is None
    assert_df_equal(pipeline.data, mixed_df[['A', 'B']])
