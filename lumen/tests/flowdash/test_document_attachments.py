"""Private chat attachments and server-side checks on PDF selection hints."""

import asyncio
import os

from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import panel as pn
import pytest

pytest.importorskip('panel_flowdash')
pytest.importorskip('duckdb')

from panel.util import edit_readonly
from panel_flowdash.home import DataChip

from lumen.agent.citations import Citation
from lumen.documents import DocumentError, PageGeometry
from lumen.documents.connectors.upload import Destination
from lumen.documents.extractors import ocr
from lumen.documents.models import OCRWord, Page, Version
from lumen.flowdash.add_documents import UPLOAD_WAIT_ID, ChatAttachments
from lumen.flowdash.answers import CitationAnswer
from lumen.flowdash.doc_viewer_pane import (
    SourcePreview, _chip_text, ocr_layer_words, selected_anchor,
    supports_ocr_layers,
)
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
    (nid, notice), kwargs = uploading.feed.notices.show.call_args
    assert (nid, notice.severity, notice.text, kwargs) == (
        UPLOAD_WAIT_ID, 'info', 'Wait for the upload or remove it from this chat.', {'dismissible': False},
    )
    chat.app._notify.assert_not_called()
    assert uploading._composer.value_input == run.question
    assert chat.previous is previous
    assert uploading.mention is mention
    uploading.feed.notices.clear.reset_mock()
    uploading.mention = None
    uploading._remove_pending(SimpleNamespace(obj=uploading._progress_chip))
    uploading.feed.notices.clear.assert_called_with(UPLOAD_WAIT_ID)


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
    chat.previous = (access, ['passage'], ())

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
    assert await request._prior(Mock()) == ('your last question', ['passage'], None, ())


def _rotated_ocr_page(rotation=90):
    geometry = PageGeometry((0, 0, 480, 584), (24, 36, 456, 548), rotation, 1)
    w, h = (1296, 1536) if rotation % 180 == 0 else (1536, 1296)
    base = Page('doc', 'v1', 'ext1', 2, 4, geometry, 'needs_ocr', '', (), ocr_reason='image')
    tsv = (
        'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n'
        f'1\t1\t0\t0\t0\t0\t0\t0\t{w}\t{h}\t-1\t\n'
        '5\t1\t1\t1\t1\t1\t96\t200\t220\t60\t95\tEstimate\n'
        '5\t1\t1\t1\t1\t2\t340\t200\t120\t60\t92\t28.4\n'
        '5\t1\t1\t1\t2\t1\t96\t340\t210\t60\t94\tGlacier\n'
        '5\t1\t1\t1\t2\t2\t340\t340\t120\t60\t63\t28.4\n'
    ).encode()
    return ocr._decode(base, tsv, ocr.MAX_PIXELS)


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_ocr_layer_words_and_rotated_selection(rotation):
    scanned = _rotated_ocr_page(rotation)
    words = ocr_layer_words(scanned)
    assert [w['text'] for w in words] == ['Estimate', '28.4', 'Glacier', '28.4']
    assert [w['confidence'] for w in words] == [0.95, 0.92, 0.94, 0.63]
    # Simulate a floating-point rotated quad from PDF.js convertToPdfPoint.
    q1 = [v + (1e-12 if i == 2 else 0.0) for i, v in enumerate(words[2]['quad'])]
    q2 = list(words[3]['quad'])
    anchor = selected_anchor(scanned, dict(page=2, text='Glacier 28.4', quads=[q1, q2]))
    assert anchor == scanned.resolve('Glacier 28.4', start=len('Estimate 28.4\r\n'))
    assert anchor.ocr_confidence == 63
    # Repeated number disambiguation works on rotated OCR pages.
    second_only = selected_anchor(scanned, dict(page=2, text='28.4', quads=[q2]))
    assert second_only == scanned.resolve('28.4', start=len('Estimate 28.4\r\nGlacier '))
    # Cross-line OCR selection maps browser spaces back to the verbatim \r\n span.
    cross = selected_anchor(scanned, dict(page=2, text='28.4 Glacier', quads=[list(words[1]['quad']), q1]))
    assert cross == scanned.resolve('28.4\r\nGlacier', start=len('Estimate '))
    # Bowtie / non-convex quad is refused.
    assert selected_anchor(scanned, dict(page=2, text='28.4', quads=[[0, 0, 1, 1, 1, 0, 0, 1]])) is None


def test_ocr_layer_words_bounds_and_skips_invalid_words():
    geometry = PageGeometry((0, 0, 300, 200), (0, 0, 300, 200), 0, 1)
    good_quad = ((10.0, 50.0), (40.0, 50.0), (40.0, 30.0), (10.0, 30.0))
    ccw_quad = ((10.0, 30.0), (40.0, 30.0), (40.0, 50.0), (10.0, 50.0))
    text = 'ok bad\x01 ccw over ' + 'x' * 300
    quads = [good_quad] * len(text)
    words = (
        OCRWord(0, 2, 85),
        OCRWord(3, 7, 90),  # control char
        OCRWord(8, 11, 90),  # ccw quad
        OCRWord(12, 16, 120),  # invalid confidence
        OCRWord(17, 317, 90),  # > 256 chars
    )
    for i in range(8, 11):
        quads[i] = ccw_quad
    sample = Page('doc', 'v1', 'ext1', 1, 1, geometry, 'ok', text, tuple(quads), ocr_words=words)
    assert ocr_layer_words(sample) == [dict(text='ok', quad=(10.0, 50.0, 40.0, 50.0, 40.0, 30.0, 10.0, 30.0), confidence=0.85)]
    # Cap at 4096 words.
    many_text = 'a' * 5000
    many = Page('doc', 'v1', 'ext1', 1, 1, geometry, 'ok', many_text, (good_quad,) * 5000,
                ocr_words=tuple(OCRWord(i, i + 1, 80) for i in range(5000)))
    assert len(ocr_layer_words(many)) == 4096


def test_citation_source_method_and_resolve_on():
    scanned = _rotated_ocr_page(90)
    anchor = scanned.resolve('Glacier 28.4', start=len('Estimate 28.4\r\n'))
    citation = Citation.from_anchor(anchor, 'Survey.pdf')
    assert citation.source_method == 'OCR · lowest word confidence 63/100. Check the original.'
    assert citation.resolve_on(scanned) == citation
    # Mismatched confidence or extraction fails closed.
    assert replace(citation, ocr_confidence=95).resolve_on(scanned) is None
    assert replace(citation, extraction_id='other').resolve_on(scanned) is None
    native = page(Version('doc', 'v1', 'ext1', 'profile'), '28.4 then 28.4')
    native_cit = Citation.from_anchor(native.resolve('28.4', start=10), 'Report.pdf')
    assert native_cit.source_method == 'PDF text'
    assert native_cit.resolve_on(native) == native_cit
    # Cutting a number is refused.
    assert replace(native_cit, quote='8.4', start=11, end=14).resolve_on(native) is None


async def test_source_preview_cancels_stale_ocr_and_handles_older_viewer():
    import param

    class FakeViewer(param.Parameterized):
        object = param.Parameter(default=None)
        page = param.Integer(default=1)
        highlights = param.List(default=[])
        active_highlight = param.String(default=None, allow_None=True)
        document_generation = param.Integer(default=0)
        ocr_text_layers = param.Dict(default={})
        height = param.Integer(default=480)
        stylesheets = param.List(default=[])

        def __init__(self, **params):
            super().__init__(**params)
            self.events = {}

        def on_event(self, name, cb):
            self.events[name] = cb

        def on_load_error(self, cb):
            pass

    class OlderViewer(param.Parameterized):
        object = param.Parameter(default=None)
        page = param.Integer(default=1)
        highlights = param.List(default=[])
        active_highlight = param.String(default=None, allow_None=True)
        height = param.Integer(default=480)
        stylesheets = param.List(default=[])

        def on_load_error(self, cb):
            pass

    gate = asyncio.Event()
    started = asyncio.Event()
    calls = []

    async def fetch(number, reader, page_num, generation):
        calls.append((number, page_num, generation))
        started.set()
        await gate.wait()
        return [dict(text='Glacier', quad=(10.0, 50.0, 40.0, 50.0, 40.0, 30.0, 10.0, 30.0), confidence=0.9)]

    preview = SourcePreview(lambda *_: None, ocr_requested=fetch)
    # Older viewer without ocr_text_layers does not fail and shows the excerpt.
    preview.show('Authorized OCR excerpt', ('/doc.pdf', OlderViewer, Mock()), 2, number=1, extraction_id='e1')
    assert not supports_ocr_layers(preview._reader)
    assert preview.text.object == 'Authorized OCR excerpt'

    # Current viewer loads visible page on demand and cancels stale responses on page turn or clear.
    preview.show('Authorized OCR excerpt', ('/doc.pdf', FakeViewer, Mock()), 2, number=1, extraction_id='e2')
    reader = preview._reader
    assert supports_ocr_layers(reader)
    task = asyncio.create_task(reader.events['ocr_request'](SimpleNamespace(data={'detail': {'page': 2, 'generation': 0}})))
    await started.wait()
    # Turn page during fetch -> cancels stale task and leaves ocr_text_layers empty.
    reader.page = 3
    gate.set()
    await task
    assert reader.ocr_text_layers == {}
    # Request page 3 now -> delivers only page 3.
    await reader.events['ocr_request'](SimpleNamespace(data={'detail': {'page': 3, 'generation': 0}}))
    assert list(reader.ocr_text_layers) == [3]
    # Clearing preview clears ocr_text_layers.
    preview.clear()
    assert reader.ocr_text_layers == {}


@pytest.mark.parametrize('invalidate', ['page', 'clear', 'generation', 'newer_request'])
async def test_source_preview_defers_ocr_delivery_and_drops_stale_queued_words(monkeypatch, invalidate):
    import param

    class FakeViewer(param.Parameterized):
        object = param.Parameter(default=None)
        page = param.Integer(default=1)
        highlights = param.List(default=[])
        active_highlight = param.String(default=None, allow_None=True)
        document_generation = param.Integer(default=0)
        ocr_text_layers = param.Dict(default={})
        height = param.Integer(default=480)
        stylesheets = param.List(default=[])

        def __init__(self, **params):
            super().__init__(**params)
            self.events = {}

        def on_event(self, name, cb):
            self.events[name] = cb

        def on_load_error(self, cb):
            pass

    queued = []
    monkeypatch.setattr(pn.state, 'execute', lambda fn, schedule=False: queued.append((fn, schedule)))

    async def fetch(number, reader, page_num, generation):
        return [dict(text='Glacier', quad=(10.0, 50.0, 40.0, 50.0, 40.0, 30.0, 10.0, 30.0), confidence=0.9)]

    preview = SourcePreview(lambda *_: None, ocr_requested=fetch)
    preview.show('Authorized OCR excerpt', ('/doc.pdf', FakeViewer, Mock()), 2, number=1, extraction_id='e1')
    reader = preview._reader
    request = SimpleNamespace(data={'detail': {'page': 2, 'generation': 0}})

    await reader.events['ocr_request'](request)
    assert [schedule for _, schedule in queued] == [True]
    assert reader.ocr_text_layers == {}
    queued.pop()[0]()
    assert list(reader.ocr_text_layers) == [2]

    reader.ocr_text_layers = {}
    await reader.events['ocr_request'](request)
    stale, _ = queued.pop()
    if invalidate == 'page':
        reader.page = 3
    elif invalidate == 'clear':
        preview.clear()
    elif invalidate == 'generation':
        reader.document_generation += 1
    else:
        await reader.events['ocr_request'](request)
    stale()
    assert reader.ocr_text_layers == {}
    if invalidate == 'newer_request':
        queued.pop()[0]()
        assert list(reader.ocr_text_layers) == [2]


def test_confirm_ask_about_selection_reresolves_server_span(monkeypatch):
    scanned = _rotated_ocr_page(90)
    words = ocr_layer_words(scanned)
    detail = dict(page=2, text='Glacier 28.4', quads=[list(words[2]['quad']), list(words[3]['quad'])])
    reads = [scanned, replace(scanned, extraction_id='ext2')]
    monkeypatch.setattr('lumen.flowdash.answers.PassageIndex', lambda store: SimpleNamespace(read=lambda doc_id, num: reads.pop(0)))

    doc = SimpleNamespace(document_id='doc', title='Survey.pdf', version='v1', revision=1)
    citation = SimpleNamespace(document_id='doc', version='v1', extraction_id='ext1')
    reader = SimpleNamespace(page=2, zoom=1.25, rotation=0, document_generation=0)
    choice = pn.ui.Column()
    writes = []
    choice.param.watch(lambda event: writes.append(len(event.new)), 'objects')
    answer = Mock(choice=choice, preview=SimpleNamespace(_reader=reader))
    answer._authorize.return_value = (citation, doc)
    answer.selection.chat.session._store = Mock()

    CitationAnswer._selected(answer, 1, reader, detail)
    assert len(writes) == 1
    assert any('OCR · lowest word confidence 63/100' in getattr(obj, 'object', '') for obj in answer.choice)
    ask = next(obj for obj in answer.choice if isinstance(obj, pn.ui.Button))
    ask.clicks += 1
    # Extraction changed on server before confirm -> rejected without calling attachments.confirm.
    answer.selection.chat.attachments.confirm.assert_not_called()
    assert 'Select a short, distinct line again' in answer.choice[0].object

    # DocumentError during confirm while still authorized clears the stale Ask button.
    def read_or_fail(doc_id, num):
        if reads:
            return reads.pop(0)
        raise DocumentError('changed', 'Page changed')

    reads.append(scanned)
    monkeypatch.setattr('lumen.flowdash.answers.PassageIndex', lambda store: SimpleNamespace(read=read_or_fail))
    CitationAnswer._selected(answer, 1, reader, detail)
    ask = next(obj for obj in answer.choice if isinstance(obj, pn.ui.Button))
    ask.clicks += 1
    answer.selection.chat.attachments.confirm.assert_not_called()
    assert not any(isinstance(obj, pn.ui.Button) for obj in answer.choice)
    assert 'Select a short, distinct line again' in answer.choice[0].object


@pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX')
async def test_documents_view_ocr_request_real_store_refresh_and_fail_closed(tmp_path, monkeypatch):
    from lumen.documents.index import PassageIndex, _read as index_read
    from lumen.documents.policy import Access, Policy
    from lumen.documents.store import SQLiteStore
    from lumen.flowdash.documents import LibraryFile
    from lumen.flowdash.documents_ui import DocumentsView

    store = SQLiteStore(tmp_path, 'reports', lambda *args: Access('alice', write=True))
    collection = store.create_collection(Policy(assistant=True))
    passages = PassageIndex(store)
    if not passages.available:
        pytest.skip('SQLite lacks FTS5')

    def extract_rotated(stream, version):
        first = page(version, 'Native page 1')
        yield replace(first, page=1, page_count=2)
        scanned = _rotated_ocr_page(90)
        yield replace(
            scanned, document_id=version.document_id, version=version.version,
            extraction_id=version.extraction_id, page=2, page_count=2,
        )

    published = passages.publish(
        store.prepare(collection, 'survey.pdf'), BytesIO(b'%PDF-1.4\n'),
        title='Survey.pdf', parser_profile='profile', extract=extract_rotated,
    )
    with store.transaction() as db:
        revision = store._current(db, published.document_id)['policy_revision']

    def make_item(version=published.version, rev=revision):
        return LibraryFile(
            key=published.document_id, title='Survey.pdf', collection=collection,
            size=10, status='Ready', version=version, revision=rev,
        )

    reader = SimpleNamespace(page=2, document_generation=0)
    view = Mock(_active=True)
    view.session._store = store
    view._unavailable_later = partial(DocumentsView._unavailable_later, view)
    view.detail = SimpleNamespace(
        item=make_item(),
        _extraction_id=published.extraction_id,
        preview=SimpleNamespace(_reader=reader),
    )

    # Simulate a concurrent library refresh replacing detail.item with a new equal-valued LibraryFile
    # while _read executes on the worker thread.
    def refreshing_read(db, build, page_num):
        view.detail.item = make_item()
        return index_read(db, build, page_num)

    monkeypatch.setattr('lumen.flowdash.documents_ui._read', refreshing_read)
    words = await DocumentsView._ocr_requested(view, None, reader, 2, 0)
    assert [w['text'] for w in words] == ['Estimate', '28.4', 'Glacier', '28.4']
    assert [w['confidence'] for w in words] == [0.95, 0.92, 0.94, 0.63]
    view._unavailable.assert_not_called()

    # Invalid page returns empty words without marking the view unavailable.
    reader.page = 99
    assert await DocumentsView._ocr_requested(view, None, reader, 99, 0) == []
    view._unavailable.assert_not_called()

    # Policy change fails closed.
    reader.page = 2
    store.set_policy(collection, Policy(assistant=False))
    assert await DocumentsView._ocr_requested(view, None, reader, 2, 0) is None
    assert view._unavailable.call_count == 1

    # Version change fails closed even when policy revision matches the new snapshot.
    with store.transaction() as db:
        new_revision = store._current(db, published.document_id)['policy_revision']
    view.detail.item = make_item(version=published.version, rev=new_revision)
    passages.publish(
        store.prepare(collection, 'survey.pdf'), BytesIO(b'%PDF-1.4\nupdated'),
        title='Survey.pdf', parser_profile='profile', extract=extract_rotated,
    )
    assert await DocumentsView._ocr_requested(view, None, reader, 2, 0) is None
    assert view._unavailable.call_count == 2
