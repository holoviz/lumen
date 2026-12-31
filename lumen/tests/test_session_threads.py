"""Per-session and process-wide state Lumen creates lazily, hammered from several threads."""
from collections import defaultdict
from unittest.mock import MagicMock

from bokeh.document import Document
from panel.io.state import set_curdoc

from lumen.config import SessionCache
from lumen.data.stats import get_stats_store, set_stats_store
from lumen.state import state
from lumen.tests.threads import hammer


def _shared_per_round(get, *, per_session: bool):
    # Keep what each thread got, so a lost object's id is not reused
    seen = defaultdict(list)
    docs = []

    def new_session():
        docs.append(Document())

    def read(index, round_):
        if per_session:
            with set_curdoc(docs[round_]):
                seen[round_].append(get())
        else:
            seen[round_].append(get())

    hammer(read, before_round=new_session if per_session else lambda: set_stats_store(None))
    return [round_ for round_, got in seen.items() if any(obj is not got[0] for obj in got)]


def test_threads_of_a_new_session_share_its_sources():
    assert _shared_per_round(lambda: state.sources, per_session=True) == []


def test_threads_of_a_new_session_share_its_pipelines():
    assert _shared_per_round(lambda: state.pipelines, per_session=True) == []


def test_threads_of_a_new_session_share_its_session_cache():
    cache = SessionCache()
    assert _shared_per_round(lambda: cache._curcontext, per_session=True) == []


def test_concurrent_first_callers_share_the_default_stats_store():
    try:
        assert _shared_per_round(get_stats_store, per_session=False) == []
    finally:
        set_stats_store(None)


def test_a_source_created_after_another_session_loaded_it_is_closed(monkeypatch):
    from lumen.sources.base import Source

    winner, loser = MagicMock(), MagicMock()
    with set_curdoc(Document()):
        sources = state.sources

        def from_spec(spec):
            # Another session finished loading it while this one built its own.
            sources['shared'] = winner
            return loser

        monkeypatch.setattr(Source, 'from_spec', from_spec)

        assert state.load_source('shared', {'type': 'file'}) is winner

    loser.close.assert_called_once()
    winner.close.assert_not_called()
