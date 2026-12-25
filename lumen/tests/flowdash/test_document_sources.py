"""Exercise reviewed sources across real index, policy, SQL and dashboard boundaries."""

import os

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

duckdb = pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.document import set_curdoc
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Permission
from panel_flowdash.util import is_failure

from lumen.analysis import Analysis
from lumen.documents import DocumentError, publications
from lumen.documents.coords import quad
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import JobQueue, PDFTables
from lumen.documents.models import Page, PageGeometry
from lumen.documents.policy import Policy
from lumen.documents.sync import SyncJob
from lumen.documents.tables import annotate
from lumen.flowdash import (
    ANALYSES_KEY, CATALOG_KEY, COMPONENTS, SOURCE_ALIASES_KEY, SOURCES_KEY,
    Catalog, bound_sources, lookup_source,
)
from lumen.flowdash.access import attach_access
from lumen.flowdash.analysis import ANALYSES_ACCESS_KEY
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.documents_tables import confined, document_read
from lumen.flowdash.nodes import compile_sql, fetch, table_pipeline
from lumen.flowdash.project import DOCUMENT_SESSION, load_project
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.documents.test_sync import Folder
from lumen.tests.flowdash.test_documents import app

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX')
COLUMNS = (('Order', 'text'), ('Net amount ($)', 'decimal'), ('Day', 'date'), ('Units', 'integer'))
SQL = 'SELECT SUM(net_amount) AS total FROM sales_2026'


def _pages(stream, version):
    geometry = PageGeometry((0, 0, 400, 200), (0, 0, 400, 200), 0, 1)
    for number, amount in enumerate(('28.40', stream.read().decode()), 1):
        rows = (('Order', 'Amount', 'Date', 'Units'), (f'A{number}', amount, '2026-03-04', '2'))
        text, glyphs, grid = '', [], []
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                x, y = 100 * j, 40 * i
                grid.append([x, y, x + 100, y + 40])
                text += value + ' '
                glyphs.extend(quad((x+k, 170-y, x+k+1, 180-y)) for k in range(len(value)))
                glyphs.append(None)
        page = Page(version.document_id, version.version, version.extraction_id, number, 2,
                    geometry, 'ok', text, tuple(glyphs))
        yield annotate(page, {'method': 'ruled', 'grids': [grid]})


def _index(session, collection, amount='14.10', external_id='orders'):
    index = PassageIndex(session._store)
    if not index.available:
        pytest.skip('SQLite lacks FTS5')
    profile = PDFTables(launcher=session._rights.settings.launcher).profile
    return index.publish(session._store.prepare(collection, external_id), BytesIO(amount.encode()),
                         title='Sales', parser_profile=profile, extract=_pages)


@pytest.fixture
def reports_db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'reports'
    root.mkdir()
    path = tmp_path / 'flowdash.yaml'
    path.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'reports', 'storage': str(tmp_path / 'private'), 'image': 'b' * 64,
            'access': {'allow_users': ['alice', 'bob']}, 'roots': {'reports': str(root)},
        },
    }))
    service = ProjectDocuments(load_project(path))
    sessions, shared = [], {}

    def connect(user='alice', *, restart=False, **context):
        host = app(user, admin=user == 'alice')
        host.editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
        host.editor.context.update({SOURCES_KEY: shared, ANALYSES_KEY: {'double': Double}, **context})
        attach_access(host)
        current = ProjectDocuments(load_project(path)) if restart else service
        current.attach(host, None)
        host.context = host.editor.context
        host.session = host.context[DOCUMENT_SESSION]
        host.tables = host.session.tables
        host.ops = DashboardOps(host.editor)
        sessions.append(host)
        return host

    owner = connect()
    collection = owner.session.create_collection()
    owner.session.set_policy(collection, Policy(frozenset({'bob'})))
    version = _index(owner.session, collection)
    review, = owner.tables.candidates(version.document_id)
    yield SimpleNamespace(owner=owner, connect=connect, review=review, collection=collection, version=version,
                          path=path, service=service, shared=shared)
    for host in sessions:
        host.session.close()
        host.editor.dispose()


def _publish(db):
    return db.owner.tables.publish(db.review, 'Sales 2026', COLUMNS)


def test_approval_is_explicit_atomic_and_session_local(reports_db):
    db = reports_db
    bob = db.connect('bob')
    assert not bound_sources(bob.editor) and not bound_sources(db.owner.editor)
    assert db.review.candidate.pages == (1, 2)
    with pytest.raises(DocumentError):
        bob.tables.candidates(db.version.document_id)
    with pytest.raises(DocumentError):
        bob.tables.publish(db.review, 'Sales', COLUMNS)
    forged = replace(db.review, candidate=replace(db.review.candidate, rows=db.review.candidate.rows[:2]))
    with pytest.raises(DocumentError):
        db.owner.tables.publish(forged, 'Sales', COLUMNS)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_publish, db) for _ in range(2)]
    success = [f.result() for f in futures if not f.exception()]
    publication, = success
    assert [f.exception().code for f in futures if f.exception()] == ['published']
    assert publication.table == 'sales_2026'
    assert publication.columns[0] == ('t_order', 'text')
    ref = publication.ref
    source = bound_sources(bob.editor)[ref]
    assert isinstance(source, DuckDBSource) and confined(source)
    assert source.connection is not bound_sources(db.owner.editor)[ref].connection
    assert not db.shared
    assert bob.tables.published() == (publication,)
    assert source.fetch(SQL, backend='pyarrow').column('total').to_pylist() == [Decimal('42.50')]
    pipeline = compile_sql(source, SQL, 'total_sales', context=bob.context)
    assert fetch(pipeline).total.tolist() == [42.5]
    evidence = bob.tables.lineage(document_read(pipeline).ref)
    assert evidence == db.review.candidate
    assert [(row[1].page, row[1].raw) for row in evidence.data_rows] == [(1, '28.40'), (2, '14.10')]
    assert evidence.data_rows[1][1].quad and evidence.data_rows[1][1].ranges
    with pytest.raises(DocumentError):
        bob.tables.unpublish(ref)
    with pytest.raises(PermissionError):
        source.to_spec()
    with pytest.raises(duckdb.Error):
        source.execute(f"SELECT * FROM read_text('{db.path}')")
    with pytest.raises(duckdb.Error):
        source.execute('SET enable_external_access=true')
    with db.owner.session._store.transaction() as conn:
        payload, = conn.execute('SELECT parquet FROM document_tables').fetchone()
        assert payload.startswith(b'PAR1') and payload.endswith(b'PAR1')


def _dashboard(host, ref):
    ops = host.ops
    ops.add_node('Lumen/source', {'ref': ref}, name='src')
    ops.add_node('Lumen/sql', {'sql': SQL}, name='totals')
    ops.connect('src.source', 'totals.source')
    ops.add_node('Lumen/analysis', {'analysis': 'double'}, name='doubled')
    ops.connect('totals.result', 'doubled.pipeline')
    assert ops.node_output('doubled.data').total.tolist() == [85]
    return host.editor.export_dashboard()


def test_restart_and_reopen_in_hosted_document_route(reports_db, monkeypatch):
    db = reports_db
    ref = _publish(db).ref
    saved = _dashboard(db.owner, ref)
    assert ref in str(saved) and str(db.path.parent) not in str(saved) and 'parquet' not in str(saved)
    db.owner.session.close()
    monkeypatch.setattr('panel_flowdash.app.resolve_identity', lambda *args, **kw: db.owner.identity)
    monkeypatch.setattr('panel.config.authorize_callback', None)
    routes, _ = build_project_routes(project=load_project(db.path), project_dir=db.path.parent)
    with set_curdoc(Document()):
        host = routes['/']()
        try:
            host.editor.context[ANALYSES_KEY] = {'double': Double}
            assert list(bound_sources(host.editor)) == [ref]
            host.editor.import_dashboard(saved)
            assert DashboardOps(host.editor).node_output('doubled.data').total.tolist() == [85]
        finally:
            host.editor.context[DOCUMENT_SESSION].close()
            host.editor.dispose()
            host.store.close()


@pytest.mark.parametrize('scope', ['collection', 'document'])
def test_revocation_removes_nodes_analyses_and_cached_reads_across_sessions(reports_db, scope):
    db = reports_db
    bob, again = db.connect('bob'), db.connect('bob', restart=True)
    ref = _publish(db).ref
    again.tables.refresh()
    saved = _dashboard(bob, ref)
    output = bob.ops.node_output('doubled.result')
    stale = table_pipeline(bound_sources(again.editor)[ref], 'sales_2026', context=again.context)
    assert fetch(stale).units.tolist() == [2, 2]
    document_id = db.version.document_id if scope == 'document' else None
    db.owner.session.set_policy(db.collection, Policy(), document_id=document_id)
    assert ref not in bob.context[SOURCES_KEY]
    assert is_failure(bob.editor.node_component(bob.ops.instance_id('doubled')).result())
    for pipeline in (output, stale):
        with pytest.raises(PermissionError):
            fetch(pipeline)
    assert ref not in again.context[SOURCES_KEY]
    db.owner.session.set_policy(db.collection, Policy(frozenset({'bob'})), document_id=document_id)
    with pytest.raises(DocumentError):
        _publish(db)
    review, = db.owner.tables.candidates(db.version.document_id)
    new = db.owner.tables.publish(review, 'Sales 2026', COLUMNS)
    assert new.ref != ref and lookup_source(ref, bob.context) is None
    reopened = db.connect('bob', restart=True)
    reopened.editor.import_dashboard(saved)
    assert reopened.ops.preview()['nodes']['doubled']['status'] != 'ok'
    with pytest.raises(PermissionError):
        fetch(stale)


def test_changes_to_sibling_documents_keep_the_approval(reports_db):
    db = reports_db
    ref = _publish(db).ref
    owner = db.owner
    source = bound_sources(owner.editor)[ref]
    pipeline = compile_sql(source, SQL, 'totals', context=owner.context)
    sibling = _index(owner.session, db.collection, '1.00', external_id='returns').document_id
    owner.session.set_policy(db.collection, Policy(), document_id=sibling)
    owner.session.delete(sibling)
    owner.session.restore(sibling)
    owner.tables.refresh()
    assert bound_sources(owner.editor)[ref] is source
    assert fetch(pipeline).total.tolist() == [42.5]


@pytest.mark.parametrize('action', ['withdraw', 'replace', 'delete'])
def test_withdrawal_or_version_change_ends_the_approval(reports_db, action):
    db = reports_db
    ref = _publish(db).ref
    owner = db.owner
    source = bound_sources(owner.editor)[ref]
    pipeline = compile_sql(source, SQL, 'totals', context=owner.context)
    assert fetch(pipeline).total.tolist() == [42.5]
    if action == 'withdraw':
        owner.tables.unpublish(ref)
    elif action == 'replace':
        _index(owner.session, db.collection, '0.60')
    else:
        owner.session.delete(db.version.document_id)
        owner.session.restore(db.version.document_id)
    with pytest.raises(PermissionError):
        fetch(pipeline)
    assert ref not in owner.context[SOURCES_KEY]
    with pytest.raises(DocumentError):
        owner.tables.lineage(ref)
    assert not bound_sources(db.connect(restart=True).editor)
    if action != 'withdraw':
        with pytest.raises(DocumentError):
            _publish(db)


async def test_provider_suspension_withdraws_approval_even_after_restore(reports_db, monkeypatch):
    db = reports_db
    session = db.owner.session
    launcher = session._rights.settings.launcher
    monkeypatch.setattr(type(launcher), 'check', AsyncMock())
    folder = Folder()
    folder.put('orders', b'14.10')
    job = SyncJob(JobQueue(session._store), db.collection, folder, launcher=launcher)
    assert (await job.run()).unchanged == 1
    ref = _publish(db).ref
    source = bound_sources(db.owner.editor)[ref]
    folder.denied.add('orders')
    assert (await job.run()).failed == 1
    folder.denied.clear()
    assert (await job.run()).ready == 1
    assert session.tables.candidates(db.version.document_id) == (db.review,)
    with pytest.raises(PermissionError):
        source.execute(SQL)
    assert not bound_sources(db.connect(restart=True).editor)
    assert _publish(db).ref != ref


def test_catalog_and_analysis_denials_apply_to_published_tables(reports_db):
    db = reports_db
    ref = _publish(db).ref
    owner = db.owner
    _dashboard(owner, ref)
    output = owner.ops.node_output('doubled.result')
    owner.context[ANALYSES_ACCESS_KEY] = {'double': {'deny_users': ['alice']}}
    with pytest.raises(PermissionError):
        fetch(output)
    source = bound_sources(owner.editor)[ref]
    deny = Permission.from_spec(deny_users=['alice'])
    context = {SOURCE_ALIASES_KEY: {'alias': ref}, CATALOG_KEY: Catalog(table_access={'alias': {'SALES_2026': deny}})}
    owner.context.update(context)
    with pytest.raises(PermissionError):
        source.execute(SQL)
    assert ref not in owner.context[SOURCES_KEY]
    denied = db.connect(**context)
    assert not denied.context[SOURCES_KEY]
    with pytest.raises(DocumentError):
        denied.tables.lineage(ref)


def test_policy_change_while_query_runs_discards_results(reports_db, monkeypatch):
    db = reports_db
    ref = _publish(db).ref
    reader = db.connect('bob', restart=True)
    source = bound_sources(reader.editor)[ref]
    execute = DuckDBSource.execute_with_timeout

    async def revoke(*args, **kwargs):
        rows = await execute(*args, **kwargs)
        db.owner.session.set_policy(db.collection, Policy())
        return rows

    monkeypatch.setattr(DuckDBSource, 'execute_with_timeout', revoke)
    with pytest.raises(PermissionError):
        compile_sql(source, SQL, 'totals', context=reader.context)
    assert not bound_sources(reader.editor)


@pytest.mark.parametrize(('name', 'columns'), [
    ('\x00sales', COLUMNS), ('---', COLUMNS), ('a' * 61, COLUMNS), ('sales', COLUMNS[:-1]),
    ('sales', (('Net-amount', 'text'), *COLUMNS[1:])), ('sales', (('a\nb', 'text'), *COLUMNS[1:])),
    ('sales', (('a', 'unknown'), *COLUMNS[1:])), ('sales', (('a', 'integer'), *COLUMNS[1:])),
])
def test_bad_schema_never_publishes(reports_db, name, columns):
    owner = reports_db.owner
    with pytest.raises(ValueError):
        owner.tables.publish(reports_db.review, name, columns)
    assert not bound_sources(owner.editor)


@pytest.mark.parametrize('value', ['1,234', 'NaN', '1e100', '5%', '1' * 39, '0.' + '0' * 39 + '1'])
def test_decimal_conversion_never_guesses_or_rounds(reports_db, value):
    owner = reports_db.owner
    version = _index(owner.session, reports_db.collection, value)
    review, = owner.tables.candidates(version.document_id)
    with pytest.raises(ValueError):
        owner.tables.publish(review, 'sales', COLUMNS)
    assert not bound_sources(owner.editor)


def test_candidates_do_not_return_cells_deleted_during_stitching(reports_db, monkeypatch):
    db = reports_db
    stitch = publications.stitch

    def delete_after_read(tables):
        yield from stitch(tables)
        db.owner.session.delete(db.version.document_id)

    monkeypatch.setattr(publications, 'stitch', delete_after_read)
    with pytest.raises(DocumentError):
        db.owner.tables.candidates(db.version.document_id)


def test_approval_is_rechecked_after_conversion(reports_db, monkeypatch):
    db = reports_db
    convert = publications.reviewed_table

    def change_policy(*args):
        data = convert(*args)
        db.owner.session.set_policy(db.collection, Policy())
        return data

    monkeypatch.setattr(publications, 'reviewed_table', change_policy)
    with pytest.raises(DocumentError):
        _publish(db)
    assert not db.owner.tables.published()


_KEYWORDS = [k for k, in duckdb.sql('SELECT keyword_name FROM duckdb_keywords() ORDER BY keyword_name').fetchall()]


@pytest.mark.parametrize('keyword', _KEYWORDS)
def test_every_keyword_name_works_unquoted_in_sql_nodes(keyword):
    table, ((column, _),) = publications.reviewed_schema(keyword, [(keyword.title(), 'text')])
    source = DuckDBSource(uri=':memory:')
    source.connection.execute(f'CREATE TABLE "{table}" ("{column}" VARCHAR)')
    source.connection.execute(f"INSERT INTO \"{table}\" VALUES ('A1'), ('A2')")
    sql = f'SELECT {column} FROM {table} WHERE {column} IS NOT NULL GROUP BY {column} ORDER BY {column}'
    assert fetch(compile_sql(source, sql, 'result', context={})).iloc[:, 0].tolist() == ['A1', 'A2']


@pytest.mark.parametrize('keyword', ['Force', 'Insert', 'Rollup', 'Left'])
def test_published_keywords_work_unquoted_as_table_and_column(reports_db, keyword):
    owner = reports_db.owner
    columns = ((keyword, 'text'), *COLUMNS[1:])
    publication = owner.tables.publish(reports_db.review, keyword, columns)
    source = bound_sources(owner.editor)[publication.ref]
    column, _ = publication.columns[0]
    assert publication.table == column == f't_{keyword.lower()}'
    pipeline = compile_sql(source, f'SELECT {column} FROM {publication.table} ORDER BY 1', 'rows', context=owner.context)
    assert fetch(pipeline).iloc[:, 0].tolist() == ['A1', 'A2']


def test_safe_names_and_occupied_ref_never_replace_a_host_binding(reports_db):
    db = reports_db
    columns = (('2. "Reference"', 'text'), *COLUMNS[1:])
    publication = db.owner.tables.publish(db.review, 'Quarterly; Sales --', columns)
    assert publication.table == 'quarterly_sales'
    source = bound_sources(db.owner.editor)[publication.ref]
    assert source.execute('SELECT t_2_reference FROM quarterly_sales ORDER BY 1').iloc[:, 0].tolist() == ['A1', 'A2']
    aliases = {publication.ref: 'another'}
    other = db.connect(**{SOURCE_ALIASES_KEY: aliases})
    assert not bound_sources(other.editor) and not other.tables.published()


class Double(Analysis):
    def __call__(self, pipeline, context):
        return pipeline.data * 2


def test_doc_tables_ui_validation_highlights_and_provenance(reports_db):
    from lumen.documents.models import TableCandidate, TableCell
    from lumen.flowdash.doc_tables_ui import (
        candidate_highlights, effective_readership_text, format_normalized,
        provenance_highlights, suggest_column_types, table_provenance,
        validate_review,
    )

    candidate = reports_db.review.candidate
    assert suggest_column_types(candidate) == ('text', 'decimal', 'date', 'integer')
    sql_table, sql_schema, errors, cell_errors = validate_review(candidate, 'Sales 2026', list(COLUMNS))
    assert sql_table == 'sales_2026' and not errors and not cell_errors
    assert sql_schema[1] == ('net_amount', 'decimal')

    # Invalid integer conversion for decimal values reports per-cell errors.
    bad_cols = [('Order', 'text'), ('Amount', 'integer'), ('Date', 'date'), ('Units', 'integer')]
    _, _, bad_errors, bad_cells = validate_review(candidate, 'Sales 2026', bad_cols)
    assert len(bad_errors) == 2 and (0, 1) in bad_cells and (1, 1) in bad_cells
    assert format_normalized('28.40', 'integer') == ('Invalid (integer): 28.40', False)
    assert format_normalized('=SUM(A1:A2)', 'text') == ('=SUM(A1:A2)', True)
    assert format_normalized('<b>raw</b>', 'text') == ('<b>raw</b>', True)
    assert format_normalized('', 'integer') == ('NULL', True)

    # Linked region, row and cell highlights resolve page 2 cell cleanly.
    specs, active = candidate_highlights(candidate, selected=(1, 1))
    assert active == 'table-cell-2-2'
    assert [s.id for s in specs] == ['table-region', 'table-row-2', 'table-cell-2-2']
    assert all(s.page == 2 for s in specs)

    prov = table_provenance(candidate)
    assert prov.page == 1 and prov.locator is None and prov.quads
    prov_specs, prov_active = provenance_highlights(prov)
    assert prov_active == 'table-region' and len(prov_specs) == 1

    # Structural locator provenance (no PDF pages or quads).
    s_cell = TableCell(1, 0, 'val', ((0, 3),), locator='html:3')
    s_cand = TableCandidate('s1', 'd', 'v', 'e', 'html', 'Metrics', ('Col',), ((TableCell(0, 0, 'Col', ((0, 3),), locator='html:3'),), (s_cell,)), 0.9, (), 1, (), (), 'html:3')
    s_prov = table_provenance(s_cand)
    assert s_prov.locator == 'html:3' and not s_prov.quads
    assert provenance_highlights(s_prov) == ((), None)

    # Effective readership summary reflects owner, invited readers and assistant off.
    sharing = reports_db.owner.session.access(reports_db.collection, reports_db.version.document_id)
    text = effective_readership_text(sharing)
    assert 'Owner (alice) and bob' in text and 'Assistant access: Off' in text


def test_catalog_drawer_provenance_resolves_and_blocks_after_revoke(reports_db):
    from lumen.flowdash.catalog_admin import CatalogSettings

    db = reports_db
    pub = _publish(db)
    opened = []
    catalog = CatalogSettings(
        db.service._project, editable=True, app=db.owner, show_add=False, on_open=opened.append,
    )
    rows = catalog.rows()
    assert [(r['ref'], r['table']) for r in rows] == [(pub.ref, pub.table)]
    assert catalog.table_actions(rows[0]) == []

    catalog.selected = (pub.ref, pub.table)
    assert catalog.open_provenance() is True
    assert opened == [f'/data/documents/{db.version.document_id}/{db.version.version}']
    target = db.owner.session.take_source_target(db.version.document_id, db.version.version)
    assert target is not None and target[0].candidate_id == pub.candidate_id

    # Revoking the parent document closes the drawer and blocks the back-link.
    db.owner.session.delete(db.version.document_id)
    catalog.selected = (pub.ref, pub.table)
    assert catalog.open_provenance() is False
    assert catalog.selected is None
    assert len(opened) == 1
