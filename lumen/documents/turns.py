"""Private document history. Only the opaque key goes into a FlowDash chat."""

from __future__ import annotations

import json
import time

from dataclasses import dataclass, field
from hashlib import sha256

from .chunking import Section
from .models import Page
from .policy import unavailable
from .retrieval import cuts_number
from .text import TextEvidence

NAMESPACE = 'lumen.documents'


def initialize(db):
    db.execute('''CREATE TABLE IF NOT EXISTS document_turns (
        key TEXT PRIMARY KEY, project TEXT NOT NULL, principal TEXT NOT NULL,
        chat TEXT NOT NULL, run TEXT NOT NULL, model TEXT NOT NULL, target TEXT NOT NULL,
        scope TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, spans TEXT NOT NULL,
        created REAL NOT NULL, sql_provenance TEXT DEFAULT '[]', UNIQUE (project, chat, run))''')
    if not any(r[1] == 'sql_provenance' for r in db.execute('PRAGMA table_info(document_turns)')):
        db.execute("ALTER TABLE document_turns ADD COLUMN sql_provenance TEXT DEFAULT '[]'")
    db.execute('''CREATE TABLE IF NOT EXISTS turn_inputs (
        key TEXT REFERENCES document_turns ON DELETE CASCADE,
        document_id TEXT NOT NULL REFERENCES documents, collection_id TEXT NOT NULL, version TEXT NOT NULL,
        extraction_id TEXT NOT NULL, revision INTEGER NOT NULL, generation INTEGER NOT NULL,
        PRIMARY KEY (document_id, key))''')
    db.execute('CREATE INDEX IF NOT EXISTS inputs_by_turn ON turn_inputs(key)')
    db.execute('''CREATE TABLE IF NOT EXISTS turn_sql_deps (
        key TEXT REFERENCES document_turns ON DELETE CASCADE,
        ref TEXT NOT NULL, table_name TEXT NOT NULL, document_id TEXT, version TEXT, revision TEXT,
        PRIMARY KEY (key, ref, table_name))''')
    db.execute('CREATE INDEX IF NOT EXISTS sql_deps_by_turn ON turn_sql_deps(key)')
    # Invalidate the whole answer in the same commit, including for background sync or unpublish.
    db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_document_turns
        AFTER UPDATE OF collection_id, current_version, deleted_at, title, restriction, generation ON documents BEGIN
            DELETE FROM document_turns WHERE key IN
                (SELECT key FROM turn_inputs WHERE document_id = OLD.document_id);
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS purge_document_turns
        BEFORE DELETE ON documents BEGIN
            DELETE FROM document_turns WHERE key IN
                (SELECT key FROM turn_inputs WHERE document_id = OLD.document_id);
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_collection_turns
        AFTER UPDATE OF policy_revision ON collections BEGIN
            DELETE FROM document_turns WHERE key IN
                (SELECT key FROM turn_inputs WHERE collection_id = OLD.collection_id);
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_document_sql_turns
        AFTER UPDATE OF collection_id, current_version, deleted_at, title, restriction, generation ON documents BEGIN
            DELETE FROM document_turns WHERE key IN
                (SELECT key FROM turn_sql_deps WHERE document_id = OLD.document_id);
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS purge_document_sql_turns
        BEFORE DELETE ON documents BEGIN
            DELETE FROM document_turns WHERE key IN
                (SELECT key FROM turn_sql_deps WHERE document_id = OLD.document_id);
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_collection_sql_turns
        AFTER UPDATE OF policy_revision ON collections BEGIN
            DELETE FROM document_turns WHERE key IN (
                SELECT s.key FROM turn_sql_deps s
                JOIN documents d ON d.document_id = s.document_id
                WHERE d.collection_id = OLD.collection_id
            );
        END''')
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_tables'").fetchone():
        db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_published_table_turns
            AFTER DELETE ON document_tables BEGIN
                DELETE FROM document_turns WHERE key IN
                    (SELECT key FROM turn_sql_deps WHERE ref = OLD.ref);
            END''')
        db.execute('''CREATE TRIGGER IF NOT EXISTS invalidate_published_table_update_turns
            AFTER UPDATE ON document_tables BEGIN
                DELETE FROM document_turns WHERE key IN
                    (SELECT key FROM turn_sql_deps WHERE ref = OLD.ref);
            END''')


def target(model):
    # A model id can be repointed. Never persist its endpoint or provider options.
    return sha256(json.dumps([model.system, model.model_name, str(model.base_url)]).encode()).hexdigest()


def inputs(files):
    return frozenset((d.document_id, d.collection, d.version, d.extraction_id, d.revision, d.generation) for d in files)


@dataclass(frozen=True, repr=False)
class SavedTurn:
    model: str
    target: str
    scope: frozenset[str]
    dependencies: frozenset[tuple]
    question: str
    answer: str
    spans: list
    sql_dependencies: frozenset[tuple] = field(default_factory=frozenset)
    sql_provenance: tuple[dict, ...] = ()

    async def anchors(self, library, files):
        documents = {d.document_id: d for d in files}
        anchors = []
        for entry in self.spans:
            doc_id, number, start, end, digest = entry[:5]
            if doc_id not in documents:
                raise unavailable()
            doc = documents[doc_id]
            if isinstance(number, str):
                section = library.index.read(doc_id, number) if hasattr(library, 'index') else None
                if not isinstance(section, Section) or not 0 <= start < end <= len(section.text):
                    raise unavailable()
                quote = section.text[start:end]
                if sha256(quote.encode()).hexdigest() != digest:
                    raise unavailable()
                anchor = section.anchor(doc_id, doc.version, doc.extraction_id, start, end)
                anchors.append((TextEvidence.from_anchor(anchor, doc.title), doc.title))
                continue
            page = await library.read(doc_id, number)
            if (not isinstance(page, Page) or (page.document_id, page.version, page.extraction_id, page.page) !=
                    (doc_id, doc.version, doc.extraction_id, number) or not 0 <= start < end <= len(page.text)):
                raise unavailable()
            quote = page.text[start:end]
            if sha256(quote.encode()).hexdigest() != digest:
                raise unavailable()
            anchor = page.resolve(quote, start=start)
            if cuts_number(page, anchor):
                raise unavailable()
            anchors.append((anchor, doc.title))
        return anchors


def _serialize_provenance(sql_results) -> list[dict]:
    items = []
    for prov in (sql_results or {}).values():
        items.append({
            'node': prov.node,
            'sql': prov.sql,
            'row_count': prov.row_count,
            'columns': list(prov.columns),
            'sources': [
                {
                    'ref': s.ref, 'table': s.table, 'document_id': s.document_id,
                    'title': s.title, 'version': s.version, 'candidate_id': s.candidate_id,
                }
                for s in prov.sources
            ],
        })
    return items


def save(store, ref, principal, model_id, model, scope, files, question, turn, *, sql_deps=()):
    # Citation number is the index into this list. Never save a model marker or excerpt.
    spans = [
        (c.document_id, c.locator if isinstance(c, TextEvidence) else c.page,
         c.start, c.end, sha256(c.quote.encode()).hexdigest())
        for c in turn.citations
    ]
    provenance = _serialize_provenance(getattr(turn, 'sql_results', None))
    with store.transaction(write=True) as db:
        db.execute('INSERT INTO document_turns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', (
            ref.key, store.project, principal, ref.chat_id, ref.run_id, model_id, target(model),
            json.dumps(sorted(scope)), question, turn.verified, json.dumps(spans), time.time(),
            json.dumps(provenance),
        ))
        for doc_id, collection, version, extraction, revision, generation in inputs(files):
            row = store._current(db, doc_id, version=version, extraction_id=extraction, assistant=True)
            if (row['collection_id'], row['policy_revision'], row['generation']) != (collection, revision, generation):
                raise unavailable()
            db.execute('INSERT INTO turn_inputs VALUES (?, ?, ?, ?, ?, ?, ?)',
                       (ref.key, doc_id, collection, version, extraction, revision, generation))
        for dep in sql_deps:
            s_ref, s_table, s_doc, s_ver, s_rev = dep
            db.execute('INSERT OR REPLACE INTO turn_sql_deps VALUES (?, ?, ?, ?, ?, ?)',
                       (ref.key, s_ref, s_table, s_doc, s_ver, s_rev))


def load(store, ref, principal):
    with store.transaction() as db:
        row = db.execute('''SELECT * FROM document_turns WHERE project=? AND principal=? AND chat=? AND run=? AND key=?''',
                         (store.project, principal, ref.chat_id, ref.run_id, ref.key)).fetchone()
        if not row:
            return None
        dependencies = frozenset(tuple(r) for r in db.execute('''
            SELECT document_id, collection_id, version, extraction_id, revision, generation FROM turn_inputs WHERE key=?
        ''', (ref.key,)))
        sql_deps = frozenset(tuple(r) for r in db.execute('''
            SELECT ref, table_name, document_id, version, revision FROM turn_sql_deps WHERE key=?
        ''', (ref.key,)))
        raw_prov = row['sql_provenance'] if 'sql_provenance' in row.keys() and row['sql_provenance'] else '[]'
        return SavedTurn(row['model'], row['target'], frozenset(json.loads(row['scope'])), dependencies,
                         row['question'], row['answer'], json.loads(row['spans']),
                         sql_deps, tuple(json.loads(raw_prov)))


def delete(store, ref, principal):
    with store.transaction(write=True) as db:
        db.execute('DELETE FROM document_turns WHERE project=? AND principal=? AND chat=? AND run=? AND key=?',
                   (store.project, principal, ref.chat_id, ref.run_id, ref.key))


def expire_orphans(store, assets):
    """Remove deleted chats' turns and allow five minutes for pending writes to existing chats."""
    cutoff = time.time() - 300
    chats = {}
    with store.transaction() as db:
        rows = db.execute('SELECT chat, run, key, created FROM document_turns WHERE project=?', (store.project,))
        for chat, run, key, created in rows:
            chats.setdefault(chat, {})[run, key] = created
    missing = []
    for chat, records in chats.items():
        # Cleanup spans all owners. A reader's access denial doesn't mean the chat was deleted.
        asset = assets._load_any(chat)
        if asset is not None:
            for turn in asset.protected_turns():
                if turn.valid_reference(NAMESPACE):
                    records.pop((turn.id, turn.protected), None)
        missing.extend((store.project, key) for (_, key), created in records.items()
                       if asset is None or created < cutoff)
    if missing:
        with store.transaction(write=True) as db:
            db.executemany('DELETE FROM document_turns WHERE project=? AND key=?', missing)
