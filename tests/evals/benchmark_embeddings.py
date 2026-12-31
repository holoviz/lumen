"""Offline comparison on the labelled PDFs, optionally padded with station logs."""

import json
import sys

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from lumen.documents.chunking import Section
from lumen.documents.embeddings import LocalEncoder, SemanticIndex
from lumen.documents.evals import Ranking, _publish, retrieval_metrics
from lumen.documents.index import PassageIndex
from lumen.documents.models import Anchor
from lumen.documents.policy import Access, Policy

from .document_cases import QUESTIONS, corpus


def _logs(store, count):
    owner = store.with_access(lambda *_: Access('owner', write=True))
    collection = owner.create_collection(Policy(readers=frozenset({'reader'}), assistant=True))
    index = PassageIndex(owner)
    for first in range(0, count, 1000):
        data = ''.join(f'Gauge reading for station{i % 1000} on visit{i}: {i % 97} meters.\n'
                       for i in range(first, min(first + 1000, count)))
        index.publish(
            owner.prepare(collection, str(first)), BytesIO(data.encode()), title=f'Log {first}', parser_profile='text',
            extract=lambda stream, version: (Section(str(i), row.decode()) for i, row in enumerate(stream)),
        )


def _measure(index):
    titles = {doc.document_id: doc.title for doc in index.store.list(assistant=True)}
    rankings = defaultdict(list)
    latencies = []
    negatives = 0
    for question in QUESTIONS:
        start = perf_counter()
        result = index.search(question.query)
        latencies.append(1000 * (perf_counter() - start))
        assert result.strategy == ('hybrid' if index.semantic else 'lexical'), result.strategy
        assert all(hit.document_id in titles and titles[hit.document_id] != 'Private.pdf' for hit in result.hits)
        if question.target is None:
            negatives += bool(result.hits)
            continue
        rank = next((i for i, hit in enumerate(result.hits, 1) if isinstance(hit, Anchor)
                     and question.target.matches(hit, titles[hit.document_id])), None)
        rankings[question.kind].append(Ranking(rank, result.status != 'partial', len(result.hits)))
    return {
        'p95_ms': quantiles(latencies, n=20, method='inclusive')[18], 'negatives_with_hits': negatives,
        **{kind: retrieval_metrics(rows) for kind, rows in rankings.items()},
    }


def benchmark(root, static, bge, count):
    store = _publish(root, corpus(), True)
    with store.transaction() as db:
        notes = db.execute('SELECT count(*) FROM passage_chunks').fetchone()[0]
    start = perf_counter()
    _logs(store, count - notes)
    elapsed = perf_counter() - start
    print(json.dumps({'count': count, 'tier': 'fts', 'logs_per_s': (count - notes) / elapsed,
                      **_measure(PassageIndex(store))}), flush=True)
    for tier, directory in [('static', static), ('bge', bge)]:
        semantic = SemanticIndex(LocalEncoder(Path(directory), tier))
        try:
            start = perf_counter()
            status = semantic.backfill(store)
            assert status == 'ready', status
            elapsed = perf_counter() - start
            print(json.dumps({'count': count, 'tier': tier, 'vectors_per_s': count / elapsed,
                              **_measure(PassageIndex(store, semantic=semantic))}), flush=True)
        finally:
            semantic.close()


if __name__ == '__main__':
    for size in (12, 10_000, 100_000):
        with TemporaryDirectory() as root:
            benchmark(Path(root), sys.argv[1], sys.argv[2], size)
