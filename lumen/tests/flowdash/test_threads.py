"""FlowDash state shared by concurrent sessions, hammered from several threads."""
import threading

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from lumen.flowdash import nodes
from lumen.flowdash.catalog import Catalog, ProjectCatalog
from lumen.tests.threads import hammer


def test_a_reader_never_gets_the_old_catalog_once_the_project_changed():
    # While one session loads a changed project's catalog, the access rules
    # it had before must not be served to another as the new project's.
    old, new = Catalog(), Catalog()
    loading, release = threading.Event(), threading.Event()

    class Project:
        data = 'old'

        def get(self, section):
            if self.data == 'old':
                return old
            loading.set()
            release.wait(10)
            return new

    project = Project()
    catalog = ProjectCatalog(project)
    assert catalog.catalog() is old

    project.data = 'new'
    loader = threading.Thread(target=catalog.catalog)
    loader.start()
    assert loading.wait(10)
    got = []
    reader = threading.Thread(target=lambda: got.append(catalog.catalog()))
    reader.start()
    # Gives the reader time to reach the catalog while the load is held. A slow
    # reader that gets there only after the release can miss the bug, never fail.
    reader.join(0.2)
    release.set()
    reader.join(10)
    loader.join(10)

    assert len(got) == 1 and got[0] is new


def test_parallel_nodes_of_one_result_share_its_derived_source(monkeypatch):
    entry = []
    monkeypatch.setattr(nodes, 'require_access', lambda pipeline: None)
    monkeypatch.setattr(nodes, 'document_read', lambda pipeline: None)
    monkeypatch.setattr(nodes, '_result_entry', lambda pipeline: entry)

    def derive(*args, read=None):
        # Deriving takes a while: it registers the result as a table
        sum(range(20_000))
        return SimpleNamespace()

    monkeypatch.setattr(nodes, 'derive', derive)
    got = {}

    def reset():
        entry[:] = [('source', 'sql'), None]
        got.clear()

    def resolve(index, round_):
        got[index] = nodes.result_source(object())

    rounds = []

    def check_and_reset():
        if got:
            rounds.append(len({id(source) for source in got.values()}))
        reset()

    hammer(resolve, before_round=check_and_reset)
    check_and_reset()
    assert set(rounds) == {1}
