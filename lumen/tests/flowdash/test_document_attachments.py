"""Private chat attachments and server-side checks on PDF selection hints."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import panel as pn
import pytest

pytest.importorskip('panel_flowdash')
pytest.importorskip('duckdb')

from panel.util import edit_readonly
from panel_flowdash.home import DataChip

from lumen.documents import DocumentError
from lumen.documents.connectors.upload import Destination
from lumen.documents.models import Version
from lumen.flowdash.add_documents import ChatAttachments
from lumen.flowdash.answers import CitationAnswer
from lumen.flowdash.doc_viewer_pane import _chip_text, selected_anchor
from lumen.flowdash.documents import _DocumentChat
from lumen.flowdash.home import COLLECTION_PREFIX, DOCUMENT_PREFIX
from lumen.tests.documents.test_index import page


@pytest.fixture
def report():
    return page(Version('doc', 'version', 'extraction', 'profile'), '28.4 then 28.4')


def test_match_the_second_identical_quote_by_its_position(report):
    detail = dict(page=1, text='28.4', quads=[[10, 1, 14, 1, 14, 2, 10, 2]])
    assert selected_anchor(report, detail) == report.resolve('28.4', start=10)


@pytest.mark.parametrize('change', [
    {'page': True}, {'page': 2}, {'text': 'not in this file'}, {'text': '28.4\u202e'},
    {'text': '8.4'}, {'text': ' '}, {'text': None}, {'quads': []}, {'quads': [None]},
    {'quads': [[0, 1, 14, 1, 14, 2, 0, 2]]},  # Both copies.
    {'quads': [[0, 5, 4, 5, 4, 6, 0, 6]]},  # Neither copy.
    {'quads': [[0, 1, 4, 1, 4, 2, 0, float('nan')]]},
    {'quads': [[10, 1, 14, 1, 14, 2, 10, 2], [40, 1, 44, 1, 44, 2, 40, 2]]},
])
def test_refuse_tampered_ambiguous_or_partial_number_selections(report, change):
    detail = dict(page=1, text='28.4', quads=[[10, 1, 14, 1, 14, 2, 10, 2]])
    assert selected_anchor(report, detail | change) is None


@pytest.fixture
def attachments():
    chat = Mock()
    chat.session.chat = chat
    chat.session.uploads_enabled = True
    chat.app._access_ended = chat.app.editor.read_only = False
    chat.app.identity = chat.turns.identity
    chat.turns.scopes = {}
    chat.app.editor.explore_feed.shown = True
    items = ChatAttachments(chat)
    items._asset = chat.app.editor.dashboard
    return items


def test_non_admin_cannot_attach_without_assistant_access(attachments):
    attachments.chat.session._rights.admin = False
    attachments._destinations = {'team': Destination('team', 1, True, False)}
    attachments.open()
    attachments.destination.value = 'team'
    assert 'Choose a collection with assistant access' in attachments.hint.object
    assert not attachments.body.objects and attachments._input is None


def test_cannot_pin_a_collection_changed_since_the_last_poll(attachments):
    chat = attachments.chat
    chat.turns.scope.return_value = [DataChip(COLLECTION_PREFIX + 'team', 'Team')]
    chat._catalog = [SimpleNamespace(collection='team', document_id='report', version='v1', revision=1)]
    chat.select.return_value = [SimpleNamespace(document_id='report', version='v2', revision=1)]
    with pytest.raises(DocumentError):
        attachments._pin_collection('team')
    chat.set_scope.assert_not_called()


def test_model_change_rejects_the_mention_without_consuming_history(attachments):
    chat = attachments.chat
    chat.attachments = attachments
    previous = chat.previous
    run = SimpleNamespace(surface='explore', model_id='new', chat_id='chat')
    citation = SimpleNamespace(document_id='report', version='v1')
    chat.selection.return_value = [SimpleNamespace(document_id='report', version='v1', revision=1)]
    attachments._asset.asset_id = 'chat'
    selection = Mock()
    selection.run.chat_id = 'chat'
    chat._views = {'explore': selection}
    mention = SimpleNamespace(chat_id='chat', model_id='old', citation=citation, revision=1, chip=pn.ui.Chip())
    assert attachments.confirm(selection, mention)
    with pytest.raises(DocumentError):
        _DocumentChat.begin(chat, run)
    assert chat.previous is previous
    assert attachments.mention is None


@pytest.fixture
async def uploading(attachments):
    chat = attachments.chat
    chat.attachments = attachments
    feed = attachments.feed
    feed.state.running = True
    feed.chat.feed = pn.ui.ChatInterface(on_submit=lambda event, instance: feed.submit(event.new))
    attachments._composer = feed.chat.feed.active_widget
    attachments._composer.on_action('stop', feed.stop)
    attachments._asset.asset_id = 'chat'
    source = attachments._input = SimpleNamespace(request='request')
    attachments.dialog.open = True
    attachments.body[:] = [pn.ui.Checkbox(value=True)]
    receipt = SimpleNamespace(title='Report.pdf', job='job', error=None)
    chat.session.upload = AsyncMock(return_value=[receipt])
    await attachments._submit(source, [('Report.pdf', b'%PDF')])
    return attachments


def test_answer_finishing_during_upload_keeps_the_follow_up(uploading):
    chat = uploading.chat
    previous = chat.previous
    mention = uploading.mention = Mock()
    uploading.feed.state.running = False
    uploading._composer.param.update(disabled_enter=False, loading=False)
    run = SimpleNamespace(surface='explore', chat_id='chat', question='Compare them.')
    assert _DocumentChat.begin(chat, run) is None
    chat.app._notify.assert_called_once_with('info', 'Wait for the upload or remove it from this chat.')
    assert uploading._composer.value_input == run.question
    assert chat.previous is previous
    assert uploading.mention is mention


@pytest.mark.parametrize('next_input', ['', 'New text'])
def test_refusal_only_restores_an_empty_composer(uploading, next_input):
    composer = uploading._composer
    composer._handle_msg({'type': 'input', 'value': 'Compare them.'})
    uploading.feed.submit.assert_not_called()
    with edit_readonly(composer):
        composer.value_input = next_input
        assert composer.value_input == (next_input or 'Compare them.')
        composer.value_input = ''
        assert composer.value_input == ''


def test_stopping_an_answer_keeps_the_upload(uploading):
    uploading._composer._handle_msg({'type': 'action', 'action': 'stop'})
    uploading.feed.stop.assert_called_once()
    assert uploading._pending == 'job'
    assert uploading.items[-1].label == 'Report.pdf · Queued'


def test_upload_finishing_during_an_answer_leaves_enter_enabled(uploading):
    assert not uploading._composer.disabled_enter
    uploading.chat.session.library.return_value = SimpleNamespace(upload_progress={'job': 'corrupt'}, uploaded={})
    uploading.refresh()
    assert not uploading._composer.disabled_enter
    uploading._composer._handle_msg({'type': 'input', 'value': 'Continue.'})
    uploading.feed.submit.assert_called_once_with('Continue.')


def test_transient_chips_are_hidden_in_another_chat_with_the_same_scope(uploading):
    uploading.mention = SimpleNamespace(chip=pn.ui.Chip(label='Selected passage'))
    uploading._render()
    assert len(uploading.items) == 3
    uploading.chat.app.editor.dashboard = SimpleNamespace(asset_id='another')
    uploading._render()
    assert list(uploading.items) == [uploading.attach]


def test_selection_on_a_different_page_is_rejected_before_reading(monkeypatch):
    read = Mock()
    monkeypatch.setattr('lumen.flowdash.answers.PassageIndex.read', read)
    answer = Mock(choice=pn.ui.Column())
    answer._authorize.return_value = (Mock(), Mock())
    CitationAnswer._selected(answer, 1, SimpleNamespace(page=1), {'page': 2})
    assert 'current page' in answer.choice[0].object
    read.assert_not_called()


def test_only_the_current_chats_attachments_reappear(attachments):
    chat = attachments.chat
    asset = chat.app.editor.dashboard
    chat.turns.scopes[asset.asset_id] = (
        DataChip(DOCUMENT_PREFIX + 'first', 'First.pdf', kind='document'),
        DataChip(DOCUMENT_PREFIX + 'second', 'Second.pdf', kind='attachment'),
    )
    chat.app.editor.dashboard = SimpleNamespace(asset_id='another')
    attachments.clear()
    assert list(attachments.items) == [attachments.attach]
    chat.app.editor.dashboard = asset
    attachments.clear()
    assert [item.label for item in attachments.items] == ['Attach PDF', 'Second.pdf · Ready']


def test_paused_upload_stays_pending(attachments):
    attachments._pending = 'job'
    attachments._status('Report.pdf', 'queued')
    attachments.chat.session.library.return_value = SimpleNamespace(upload_progress={'job': 'paused'}, uploaded={})
    attachments.refresh()
    assert attachments._pending == 'job'
    assert attachments.attach.disabled
    assert 'Failed' not in attachments.items[-1].label


@pytest.mark.parametrize('name', ['notes.md', 'page.html', 'plain.txt', 'report.pdf.txt'])
async def test_attaching_a_non_pdf_is_refused_before_upload(uploading, name):
    chat = uploading.chat
    chat.session.upload.reset_mock()
    uploading._pending = None
    uploading._input = source = SimpleNamespace(request='request')
    uploading.dialog.open = True
    uploading.body[:] = [pn.ui.Checkbox(value=True)]
    await uploading._submit(source, [(name, b'text')])
    assert uploading._input is not source and uploading.body[1] is uploading._input
    assert uploading._input.accept == '.pdf' and uploading._input.count == 1
    chat.session.upload.assert_not_called()
    assert uploading.notice.object == 'Choose a PDF file.'
    assert not uploading._pending


@pytest.mark.parametrize(('text', 'limit', 'expected'), [
    ('x:material/delete:.pdf', 24, 'x\uff1amaterial/delete\uff1a.pdf'),
    ('a:bcdef', 5, 'a\uff1abc…'),
    ('28.4', 4, '28.4'),
])
def test_chip_text_is_short_and_literal(text, limit, expected):
    assert _chip_text(text, limit) == expected


@dataclass(frozen=True)
class Run:
    question: str
    scope: object
    surface: str = 'explore'
    model_id: str = 'model'
    chat_id: str = 'chat'
    identity: str = 'me'


async def test_attaching_after_a_saved_answer_keeps_the_follow_up_context():
    from lumen.documents import turns as saved_turns
    from lumen.flowdash.documents import _PrivateRequest, _Selection

    def file(name):
        return SimpleNamespace(document_id=name, collection=None, version='v1', extraction_id='e', revision=1, generation=1)

    old, new = file('old'), file('new')
    scope = object()
    chat = Mock(generation=1)
    chat.session.chat = chat
    chat.app.identity = 'me'
    chat.turns.scopes = {'chat': scope}
    chat.saved.return_value = (Mock(), (old,))
    model = SimpleNamespace(system='s', model_name='m', base_url='u', context_window=None)
    chat.models = {'model': model}
    run = Run(question='your last question', scope=scope)
    selection = _Selection(chat, run, (old,), 1, reference='saved-turn')
    access = Mock()
    access.selection = selection
    access.permits = lambda m: access.selection.current()
    assert access.permits(model)
    chat.previous = (access, ['passage'])

    wider = object()
    chat.turns.scope.return_value = wider
    chat.turns.scopes['chat'] = wider
    chat.selection.return_value = (old, new)
    chat.app.editor.dashboard.asset_id = 'chat'
    _DocumentChat.set_scope(chat, [], extending=True)
    previous = chat.previous
    assert previous and previous[0].selection.reference is None

    chat.followup = None
    follow_up = _Selection(chat, replace(run, question='Compare them.', scope=wider), (old, new), 1)
    request = _PrivateRequest(follow_up, previous, None)
    assert saved_turns.inputs(follow_up.documents) == saved_turns.inputs(previous[0].selection.documents)
    assert await request._prior(Mock()) == ('your last question', ['passage'], None)
