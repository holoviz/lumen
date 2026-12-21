"""Opt-in FTS5 measurements on deterministic, single-window text sections (POSIX)."""

import json
import resource
import sqlite3
import sys

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter

from lumen.documents.chunking import Section
from lumen.documents.index import PassageIndex
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore


def benchmark(root: Path, count: int):
    store = SQLiteStore(root, 'bench', lambda *_: Access('owner', write=True))
    collection = store.create_collection(Policy(assistant=True))
    index = PassageIndex(store)
    batch = 1000

    def publish(start):
        data = ''.join(f'Gauge reading for station{i % batch} on visit{i}: {i % 97} meters.\n'
                       for i in range(start, start + batch))
        index.publish(
            store.prepare(collection, str(start)), BytesIO(data.encode()), title=f'Log {start}', parser_profile='text',
            extract=lambda stream, version: (Section(str(i), row.decode()) for i, row in enumerate(stream)),
        )

    def measure(n):
        latencies = []
        for i in range(n):
            query = f'station{i * 37 % batch}'
            start = perf_counter()
            result = index.search(query)
            latencies.append(1000 * (perf_counter() - start))
            if not result.hits or query not in result.hits[0].quote:
                raise ValueError('Missing benchmark hit.')
        return {'median_ms': median(latencies), 'p95_ms': quantiles(latencies, n=20, method='inclusive')[18]}

    start = perf_counter()
    for i in range(0, count, batch):
        publish(i)
    build = perf_counter() - start
    with store.transaction() as db:
        assert db.execute('SELECT count(*) FROM passage_chunks').fetchone()[0] == count
    baseline = measure(100)
    ready = Barrier(2)

    def write():
        ready.wait()
        start = perf_counter()
        for i in range(5):
            publish(count + i * batch)
        return perf_counter() - start

    with ThreadPoolExecutor(1) as pool:
        writer = pool.submit(write)
        ready.wait()
        concurrent = measure(100)
        elapsed = writer.result()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        'chunks': count, 'build_s': build, 'search': baseline, 'search_with_writer': concurrent,
        'append_5000_s': elapsed, 'peak_rss_MiB': rss / (2**20 if sys.platform == 'darwin' else 1024),
        'python': sys.version.split()[0], 'sqlite': sqlite3.sqlite_version, 'platform': sys.platform,
    }


if __name__ == '__main__':
    with TemporaryDirectory() as root:
        print(json.dumps(benchmark(Path(root), int(sys.argv[1])), indent=2))
