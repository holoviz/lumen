"""DuckDB connections shared by threads, as sessions of one server share a source."""
import ast

from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip('duckdb')

import lumen  # noqa: E402

from lumen.sources import _duckdb_threads as duckdb_threads  # noqa: E402
from lumen.sources.duckdb import DuckDBSource, _close  # noqa: E402
from lumen.tests.threads import hammer  # noqa: E402

LUMEN = Path(lumen.__file__).parent

# duckdb 1 shares a connection between threads as before, see lumen.sources._duckdb_threads
needs_duckdb_2 = pytest.mark.skipif(
    not duckdb_threads._SERIALIZE, reason="duckdb 1 shares a connection without Lumen's locks"
)


def _is_function(name: str) -> bool:
    # duckdb's own functions are nanobind functions, which inspect.isroutine doesn't recognise
    obj = getattr(duckdb, name, None)
    return callable(obj) and not isinstance(obj, type)


def default_connection_uses(source: str, path: Path) -> list[str]:
    """
    The module-level duckdb functions ``source`` calls, other than
    ``connect``: they all run on one default connection the whole process
    shares.
    """
    aliases, found = set(), []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {alias.asname or alias.name for alias in node.names if alias.name == 'duckdb'}
        elif isinstance(node, ast.ImportFrom) and node.module == 'duckdb':
            for alias in node.names:
                if alias.name != 'connect' and _is_function(alias.name):
                    found.append(f'{path}:{node.lineno} from duckdb import {alias.name}')
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases
        ):
            continue
        name = node.func.attr
        if name != 'connect' and _is_function(name):
            found.append(f'{path}:{node.lineno} duckdb.{name}()')
    return found


def test_the_check_finds_module_level_calls_under_any_name():
    source = "import duckdb as d\nfrom duckdb import sql\nd.execute('SELECT 1')\nd.connect()\nd.Error('x')\n"

    found = default_connection_uses(source, Path('x.py'))

    assert found == ['x.py:2 from duckdb import sql', 'x.py:3 duckdb.execute()']


def test_lumen_never_uses_the_default_duckdb_connection():
    found = [
        use for path in sorted(LUMEN.rglob('*.py')) if 'tests' not in path.relative_to(LUMEN).parts
        for use in default_connection_uses(path.read_text(encoding='utf-8'), path)
    ]

    assert found == []


def test_an_exposed_frame_is_read_as_it_was_when_exposed():
    connection = duckdb.connect()
    df = pd.DataFrame({'a': [1, 2]})
    duckdb_threads.expose(connection, 't', df)

    df['a'] = [10, 20]
    df['b'] = 1

    with duckdb_threads.cursor(connection) as cursor:
        assert cursor.execute('SELECT * FROM t').fetchall() == [(1,), (2,)]
    connection.close()


@needs_duckdb_2
def test_threads_exposing_frames_on_one_connection_while_others_query_it():
    source = DuckDBSource(uri=':memory:')

    def run(index, round_):
        source._ingest_table(f't{index}', pd.DataFrame({'a': range(round_ + 1)}))
        result = source.execute(f'SELECT sum(a) AS s, count(*) AS n FROM t{index}')
        assert result.to_dict('records') == [{'s': round_ * (round_ + 1) // 2, 'n': round_ + 1}]

    try:
        hammer(run, rounds=100)
    finally:
        source.close()


@needs_duckdb_2
def test_closing_a_connection_while_threads_open_cursors_on_it():
    connections = []

    def open_connection():
        connections.append(duckdb.connect())

    def run(index, round_):
        connection = connections[round_]
        if index == 0:
            # Retries while a cursor still runs a statement, which DuckDB 2 refuses to close under
            _close(connection)
            return
        try:
            with duckdb_threads.cursor(connection) as cursor:
                assert cursor.execute('SELECT sum(range) FROM range(1000)').fetchall() == [(499500,)]
        except (duckdb.ConnectionException, duckdb.InvalidInputException):
            # Closing the connection closed this cursor before or while it ran
            pass

    hammer(run, rounds=100, before_round=open_connection)
