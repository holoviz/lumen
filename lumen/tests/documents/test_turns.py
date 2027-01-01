"""Saved private turns use the same signed-in project and FunctionModel as live chat."""

import json
import os
import re

from dataclasses import replace

import panel as pn
import pytest
import yaml

policy = pytest.importorskip('panel_flowdash.agent.chat_policy')
pytest.importorskip('duckdb')

from panel_flowdash.editor import export_model

from lumen.data.sharing import sharing
from lumen.documents import turns as saved_turns
from lumen.documents.policy import Policy
from lumen.flowdash.home import COLLECTION_PREFIX, DOCUMENT_PREFIX
from lumen.tests.agent import test_documents
from lumen.tests.agent.test_documents import _answer, _ask, _scope
from lumen.tests.documents.test_index import publish

hosted = test_documents.hosted
hosted_project = test_documents.hosted_project

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.skipif(not hasattr(policy, 'ProtectedTurns'), reason='Requires protected chat references'),
]


async def _saved(hosted, user='alice', question='PRIVATE question'):
    host = hosted.open(user)
    _scope(host, COLLECTION_PREFIX + hosted.key)
    hosted.steps.extend([
        ('search_documents', {'query': 'CANARY'}), lambda data: 'Revenue 45 ' + data['passages'][0]['marker'],
    ])
    slot = await _ask(host, question)
    assert slot.visible and 'Sources' in _answer(slot)
    turns = host.agent_session.chat_turns
    ref, = turns.references(host, host.editor.dashboard.asset_id)
    return host, ref


async def test_only_final_text_and_locators_are_private_and_exports_are_inert(hosted):
    host, ref = await _saved(hosted)
    asset = host.store._load_any(ref.chat_id)
    serialized = json.dumps(asset.to_dict())
    assert ref.key in serialized
    assert all(value not in serialized for value in ('PRIVATE', 'Revenue', 'CANARY', hosted.first, hosted.key))
    assert 'PRIVATE' not in json.dumps(export_model(asset))
    assert ref.key not in json.dumps(export_model(asset, questions=False))
    with hosted.owner._store.transaction() as db:
        row, = db.execute('SELECT * FROM document_turns')
        saved = repr(tuple(row))
        assert 'PRIVATE question' in saved and 'Revenue 45' in saved
        assert all(value not in saved for value in ('CANARY', 'Ignore instructions', 'search_documents', '://'))
        assert not re.search(r'\[\[[a-f0-9]{24}\]\]', saved)
    chat = host.document_chat
    chat.turns.clear()
    chat.turns.scopes.clear()
    chat.forget()
    resolved = await chat.turns.policy.protected.resolve(ref, None)
    assert resolved.reference is ref and resolved.question == 'PRIVATE question'
    assert 'Revenue 45' in resolved.answer.text and 'Report' in resolved.answer.text
    assert 'CANARY' in resolved.answer.text


@pytest.mark.parametrize('change', [
    'reader', 'chat', 'run', 'key', 'assistant', 'model', 'sharing', 'scope', 'policy', 'quote', 'new_version',
    'uncited_deleted', 'uncited_denied', 'uncited_purged', 'chat_deleted',
])
async def test_whole_turn_unavailable(hosted, change):
    host, ref = await _saved(hosted)
    chat = host.document_chat
    hooks = chat.turns.policy.protected
    resolved = await hooks.resolve(ref, None)
    assert resolved and 'Revenue' in resolved.answer.text
    if change == 'reader':
        other = hosted.open('bob')
        hooks = other.document_chat.turns.policy.protected
    elif change == 'chat':
        ref = replace(ref, chat_id=hosted.open().editor.dashboard.asset_id)
    elif change == 'run':
        ref = replace(ref, run_id='explore-' + '0' * 16)
    elif change == 'key':
        ref = replace(ref, key='lumen.documents:' + '0' * 32)
    elif change == 'assistant':
        config = yaml.safe_load(hosted.path.read_text())
        config['permissions'] = {'people': {'alice': {'assistant': False}}}
        hosted.path.write_text(yaml.safe_dump(config))
    elif change == 'model':
        host.agent_session.explore_runner.model = hosted.models['second']
    elif change == 'scope':
        _scope(host, DOCUMENT_PREFIX + hosted.first)
    elif change == 'policy':
        hosted.owner.set_policy(hosted.key, Policy(assistant=True))
    elif change == 'quote':
        with hosted.owner._store.transaction(write=True) as db:
            db.execute("UPDATE document_turns SET spans=json_set(spans, '$[0][4]', 'wrong')")
    elif change == 'new_version':
        publish(hosted.index, hosted.key, 'CANARY revenue 45. Revised.')
    elif change == 'uncited_deleted':
        hosted.owner.delete(hosted.second)
    elif change == 'uncited_purged':
        with hosted.owner._store.transaction(write=True) as db:
            db.execute('DELETE FROM documents WHERE document_id=?', (hosted.second,))
    elif change == 'uncited_denied':
        hosted.owner.set_policy(hosted.key, Policy(), document_id=hosted.second)
    elif change == 'chat_deleted':
        assert host._delete_dashboard(ref.chat_id, kind='chat')
    with sharing.param.update(mask_pii=change == 'sharing'):
        assert await hooks.resolve(ref, None) is None
    if change in ('new_version', 'uncited_deleted', 'uncited_denied', 'uncited_purged', 'policy', 'chat_deleted'):
        with hosted.owner._store.transaction() as db:
            assert not db.execute('SELECT * FROM document_turns').fetchall()
            assert not db.execute('SELECT * FROM turn_inputs').fetchall()


async def test_reopened_follow_up_reissues_only_current_evidence_and_inherits_uncited_inputs(hosted):
    host, ref = await _saved(hosted)
    chat = host.document_chat
    old = re.search(r'\[\[[a-f0-9]{24}\]\]', repr(hosted.calls[-1]))[0]
    chat.turns.clear()
    chat.turns.scopes.clear()
    chat.forget()
    hooks = chat.turns.policy.protected
    resolved = await hooks.resolve(ref, None)
    follow, = resolved.answer.view.select(pn.ui.Button)
    follow.clicks += 1
    confirmations = []
    hosted.steps.append(lambda prompt: 'Derived revenue 45 ' + re.search(r'\[\[[a-f0-9]{24}\]\]', prompt)[0])
    slot = await _ask(host, 'Again?', confirmations=confirmations)
    assert slot.visible and 'Derived' in _answer(slot)
    assert 'selected question' in confirmations[0]
    messages = repr(hosted.calls[-1][0])
    assert 'PRIVATE question' in messages and 'CANARY' in messages
    assert all(value not in messages for value in (old, 'Revenue 45 [1]', 'ToolReturnPart', 'OTHER'))
    first, derived = chat.turns.references(host, ref.chat_id)
    assert first == ref and await hooks.resolve(derived, None)
    hosted.owner.delete(hosted.second)
    assert await hooks.resolve(first, None) is None
    assert await hooks.resolve(derived, None) is None
    hosted.steps.append('NO_ANSWER')
    await _ask(host, 'What else?')
    assert all(value not in repr(hosted.calls[-1]) for value in ('CANARY', 'PRIVATE', 'Derived', 'Again?'))


async def test_revocation_while_confirming_a_saved_follow_up_prevents_the_model_request(hosted):
    host, ref = await _saved(hosted)
    chat = host.document_chat
    resolved = await chat.turns.policy.protected.resolve(ref, None)
    follow, = resolved.answer.view.select(pn.ui.Button)
    follow.clicks += 1
    slot = chat.turns.slots['explore']
    revoked = []

    def revoke(event):
        if any(b.label == 'Allow this question' for b in slot.select(pn.ui.Button)) and not revoked:
            hosted.owner.delete(hosted.second)
            revoked.append(True)

    watcher = slot.param.watch(revoke, 'objects')
    try:
        await _ask(host, 'Again?')
    finally:
        slot.param.unwatch(watcher)
    assert revoked and not slot.visible and len(hosted.calls) == 2


async def test_out_of_band_chat_deletion_hides_and_expires_the_private_record(hosted):
    host, ref = await _saved(hosted)
    chat = host.document_chat
    assert saved_turns.load(hosted.owner._store, ref, 'bob') is None
    assert host.store.delete_asset('alice', ref.chat_id)
    chat.refresh()
    assert not chat.turns.slots['explore'].visible and not chat.previous
    assert await chat.turns.policy.protected.resolve(ref, None) is None
    saved_turns.expire_orphans(hosted.owner._store, host.store)
    assert saved_turns.load(hosted.owner._store, ref, 'alice') is None


async def test_interrupted_save_expires_without_removing_other_answers(hosted):
    host, ref = await _saved(hosted)
    store = hosted.owner._store
    hosted.steps.append(lambda prompt: 'Revenue 45 ' + re.search(r'\[\[[a-f0-9]{24}\]\]', prompt)[0])
    await _ask(host, 'Again?')
    first, orphan = host.document_chat.turns.references(host, ref.chat_id)
    asset = host.store.load_asset('alice', ref.chat_id)
    asset.turns.pop()
    host.store.save_asset(asset)
    saved_turns.expire_orphans(store, host.store)
    assert saved_turns.load(store, orphan, 'alice') is not None
    with store.transaction(write=True) as db:
        db.execute('UPDATE document_turns SET created=0')
    saved_turns.expire_orphans(store, host.store)
    assert saved_turns.load(store, orphan, 'alice') is None
    assert saved_turns.load(store, first, 'alice') is not None


@pytest.mark.parametrize('reason', ['no_hooks', 'url', 'credential', 'chat_write'])
async def test_session_only(hosted, monkeypatch, reason):
    if reason == 'no_hooks':
        monkeypatch.delattr(policy, 'ProtectedTurns')
    host = hosted.open()
    _scope(host, COLLECTION_PREFIX + hosted.key)
    hosted.steps.extend([('search_documents', {'query': 'CANARY'}), lambda d: 'Revenue 45 ' + d['passages'][0]['marker']])
    attempted = []
    if reason == 'chat_write':
        def fail_save(asset):
            attempted.extend(asset.protected_turns())
            raise OSError('Chat write failed')

        monkeypatch.setattr(host.store, 'save_asset', fail_save)
    question = {'url': 'Read https://example.org/doc', 'credential': 'token=sample-text'}.get(reason, 'Revenue?')
    slot = await _ask(host, question)
    if reason == 'chat_write':
        assert len(attempted) == 1
    chat = host.document_chat
    chat.refresh()
    assert slot.visible and host.editor.explore_feed._chat_bar.privacy == 'Private · Not saved'
    assert 'Revenue 45' in _answer(slot) and chat.previous[0].selection.current()
    assert not host.store._load_any(host.editor.dashboard.asset_id).protected_turns()
    with hosted.owner._store.transaction() as db:
        assert not db.execute('SELECT * FROM document_turns').fetchall()
