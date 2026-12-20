from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from lumen.documents.evals import (
    Ranking, Reference, Target, rank, references, retrieval_metrics,
)
from lumen.documents.models import Anchor, Document
from lumen.documents.retrieval import Search
from lumen.documents.text import TextLibrary


@pytest.mark.parametrize('title,page,start,quote', [
    ('report', 1, 0, 'Cost 50'),
    ('other', 2, 0, 'Cost 50'),
    ('report', 2, 1, 'Cost 50'),
    ('report', 2, 0, 'Cost 51'),
])
def test_a_rank_requires_the_labelled_document_page_and_exact_span(title, page, start, quote):
    target = Target('report', 2, 5, '50')
    hit = Anchor('id', 'v', 'e', page, start, start + len(quote), quote, ())
    assert not target.matches(hit, title)
    assert target.matches(replace(hit, page=2, start=0, end=7, quote='Cost 50'), 'report')
    assert not target.covers(Reference(0, 1, 0, 7), 'report')


def test_recall_and_mrr_have_distinct_cutoffs_and_count_misses():
    scores = retrieval_metrics([Ranking(n, n is not None, n or 0) for n in (1, 5, 6, 10, 11, None)])
    assert scores['recall@5'] == 2 / 6
    assert scores['MRR@10'] == pytest.approx((1 + 1 / 5 + 1 / 6 + 1 / 10) / 6)
    assert scores['coverage'] == 5 / 6


async def test_even_an_unranked_forbidden_hit_fails(monkeypatch):
    library = AsyncMock()
    library.list.return_value = [Document('allowed', 'report', 1)]
    hit = Anchor('allowed', 'v', 'e', 1, 0, 1, 'x', ())
    library.read.return_value.resolve = lambda *a, **kw: hit
    monkeypatch.setattr(Search, 'scan', AsyncMock(return_value=[hit] * 11 + [replace(hit, document_id='denied')]))
    with pytest.raises(ValueError, match='Forbidden'):
        await rank(library, 'x', Target('report', 1, 0, 'x'), {'report'})


async def test_text_search_respects_scope_and_reports_truncation():
    library = TextLibrary([('other', 'return')] + [('report', 'Return')] * 25)
    _, report = await library.list()
    search = Search('return', (report.document_id,))
    hits = await search.scan(library)
    assert len(hits) == 24 and {hit.title for hit in hits} == {'report'}
    assert search.errors == {'truncated'} and search.matched and not search.more
    assert not await search.scan(library)


async def test_text_references_do_not_cross_case_boundaries_or_invent_pages():
    chunks = [('report', 'old'), ('report', 'new')]
    library = TextLibrary(chunks)
    doc, = docs = await library.list()
    hits = await Search('new', (doc.document_id,)).scan(library)
    assert await references(library, docs, hits) == [Reference(0, None, 0, 3, '1')]
    for citation in (replace(hits[0], quote='old'), replace(hits[0], document_id='made-up')):
        with pytest.raises(ValueError, match='Unverified'):
            await references(library, docs, [citation])
    with pytest.raises(ValueError, match='Unverified'):
        await references(TextLibrary(chunks), docs, hits)
    library.close()
    assert not await hits[0].verify(library)
