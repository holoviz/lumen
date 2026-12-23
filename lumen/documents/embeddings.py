"""Optional offline document encoders and a project-local exact cosine index.

The project worker derives vectors from published chunks, never from a chat's
selection. SQLite owns both the immutable arrays and the chunk IDs. Its WAL
pins old generations for readers; deleting a build cascades to its vectors.
Only a session's temporary scope can select arrays for scoring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import time

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

if os.name == 'posix':
    import resource

if TYPE_CHECKING:
    from .store import SQLiteStore

logger = logging.getLogger(__name__)

_MIB = 1024**2
_WORKER_MEMORY = 1024 * _MIB
_LIMIT = 64
_BLOCK = 1024
_ACTIVE = '''
    SELECT b.build, b.chunks FROM passage_builds b JOIN versions v USING (extraction_id)
    JOIN documents d ON d.current_version = v.version
    WHERE d.deleted_at IS NULL AND b.chunks > 0
'''


@dataclass(frozen=True)
class Profile:
    tier: str
    revision: str
    dimensions: int
    query_prefix: str = ''
    passage_prefix: str = ''
    normalization: str = 'l2-f32'

    def fingerprint(self, weights: bytes, tokenizer: bytes) -> str:
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode())
        for data in (weights, tokenizer):
            digest.update(hashlib.sha256(data).digest())
        return digest.hexdigest()


_PROFILES = {
    'static': Profile('static', 'potion-base-8M/v1', 256),
    'bge': Profile('bge', 'bge-small-en-v1.5/cls', 384, 'Represent this sentence for searching relevant passages: '),
}


def _load(root, profile):
    from tokenizers import Tokenizer

    def read(name, limit):
        with (root / name).open('rb') as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise MemoryError
        return data

    static = profile.tier == 'static'
    data = read('tokenizer.json', 8 * _MIB)
    weights = read('model.safetensors' if static else 'model.onnx', 160 * _MIB)
    # Hash exactly the bytes used for inference, not a path or a model alias.
    fingerprint = profile.fingerprint(weights, data)
    tokenizer = Tokenizer.from_str(data.decode())
    if static:
        from model2vec import StaticModel
        from safetensors.numpy import load

        vectors = load(weights)['embeddings']
        if vectors.shape[1] != profile.dimensions:
            raise ValueError('Expected Potion 8M weights.')
        model = StaticModel(vectors, tokenizer, normalize=False)
        return fingerprint, model.encode

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(weights, options, providers=['CPUExecutionProvider'])
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=512)

    def encode(texts):
        items = tokenizer.encode_batch(texts)
        inputs = {key: np.asarray([getattr(item, attr) for item in items], dtype=np.int64) for key, attr in (
            ('input_ids', 'ids'), ('attention_mask', 'attention_mask'), ('token_type_ids', 'type_ids'),
        )}
        return session.run(['last_hidden_state'], inputs)[0][:, 0]

    return fingerprint, encode


def _resident_bytes():
    # Linux keeps the peak RSS the parent had at fork across exec, so ru_maxrss would charge
    # the worker for its parent's memory. Current RSS is the worker's own.
    if sys.platform == 'linux':
        with open('/proc/self/statm', 'rb') as stream:
            return int(stream.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _worker(fd, root, tier):
    # macOS does not enforce RLIMIT_DATA, so it relies on the peak RSS check below.
    if sys.platform == 'linux':
        inherited = resource.getrlimit(resource.RLIMIT_DATA)
        limit = min([_WORKER_MEMORY, *(n for n in inherited if n != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    profile = _PROFILES[tier]
    fingerprint, encode = _load(Path(root), profile)
    with socket.socket(fileno=int(fd)) as channel, channel.makefile('rb') as requests:
        channel.sendall(fingerprint.encode())
        for line in requests:
            texts = json.loads(line)
            vectors = np.asarray(encode(texts), dtype='<f4')
            if _resident_bytes() > _WORKER_MEMORY:
                raise MemoryError
            if vectors.shape != (len(texts), profile.dimensions):
                raise ValueError('Wrong encoder dimensions.')
            channel.sendall(vectors.tobytes())


def _unit(vectors, rows, dimensions):
    values = np.asarray(vectors, dtype='<f4')
    if values.shape != (rows, dimensions) or not np.isfinite(values).all():
        raise ValueError('Invalid embedding batch.')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    # A passage consisting only of unknown tokens has no semantic matches.
    return values / np.where(norms > 0, norms, 1)


def _head(db):
    row = db.execute('SELECT generation, profile FROM passage_dense').fetchone()
    return tuple(row) if row else (None, None)


def _fuse(lexical, dense):
    scores, rows = {}, {}
    for ranking in (lexical, dense):
        for rank, row in enumerate(ranking, 1):
            key = row['id']
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            rows.setdefault(key, row)  # Keep the lexical row for heading-only matches.
    # Stable ties prefer lexical rank, including exact identifiers.
    return [rows[key] for key in sorted(scores, key=scores.get, reverse=True)[:_LIMIT]]


def _drain_stderr(stream, tail):
    # Drain continuously so a verbose native library cannot block the worker.
    with stream:
        while data := stream.read(1024):
            tail.append(data)


# The least time a caller that waited for the encoder needs left to send a request.
_MIN_REQUEST_SECONDS = 0.1


class LocalEncoder:
    """One killable, serialized model worker per project. Never resolve a model ID online."""

    def __init__(self, directory: Path, tier: str = 'static'):
        self.directory = directory
        self.profile = _PROFILES[tier]
        self._lock = Lock()
        self._process = None
        self._reader = None
        self._closed = False
        self.fingerprint = None

    def _stop(self):
        self.fingerprint = None
        if self._process is not None:
            self._channel.close()
            self._process.kill()
            self._process.wait()
            if self._reader is not None:
                self._reader.join()
                self._reader = None
            else:
                self._process.stderr.close()
            self._process = None

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()

    def _receive(self, length, deadline):
        result = bytearray()
        while len(result) < length:
            self._channel.settimeout(max(0, deadline - time.monotonic()))
            data = self._channel.recv(length - len(result))
            if not data:
                raise OSError('Model worker exited.')
            result.extend(data)
        return result

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('Encoder closed.')
            if self._process is not None:
                return
            if not self.directory.is_dir():
                raise FileNotFoundError('Document model directory unavailable.')
            tail = deque(maxlen=2)
            self._channel, child = socket.socketpair()
            try:
                with child:
                    fd = child.fileno()
                    self._process = subprocess.Popen(
                        [sys.executable, '-I', __file__, str(fd), self.directory, self.profile.tier],
                        pass_fds=(fd,), env={'TOKENIZERS_PARALLELISM': 'false', 'OPENBLAS_NUM_THREADS': '1'},
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    )
                reader = Thread(target=_drain_stderr, args=(self._process.stderr, tail), daemon=True)
                reader.start()
                self._reader = reader
                self.fingerprint = self._receive(64, time.monotonic() + 15).decode()
            except BaseException as exc:
                self._channel.close()
                self._stop()
                if tail:
                    exc.add_note(b''.join(tail).decode(errors='replace').strip())
                raise

    def encode(self, texts, fingerprint, timeout):
        deadline = time.monotonic() + timeout
        waited = not self._lock.acquire(blocking=False)
        if waited and not self._lock.acquire(timeout=timeout):
            raise TimeoutError
        try:
            if fingerprint != self.fingerprint or not fingerprint:
                raise RuntimeError('Encoder changed.')
            # A timeout after sending means the worker is hung and stops it,
            # for every session. A caller that spent its deadline waiting for
            # another session's request gives up before sending instead.
            remaining = deadline - time.monotonic()
            if waited and remaining < _MIN_REQUEST_SECONDS:
                raise TimeoutError
            try:
                self._channel.settimeout(max(0, remaining))
                self._channel.sendall(json.dumps(texts).encode() + b'\n')
                data = self._receive(len(texts) * self.profile.dimensions * 4, deadline)
            except OSError:
                self._stop()
                raise
            return np.frombuffer(data, dtype='<f4').reshape(len(texts), -1)
        finally:
            self._lock.release()


class SemanticIndex:
    """Shared project model, with no cached queries, session permissions or results."""

    def __init__(self, encoder: LocalEncoder, *, max_bytes=256 * _MIB, batch_size=32, timeout=2.0):
        if (type(batch_size) is not int or not 1 <= batch_size <= 64 or
                type(max_bytes) is not int or max_bytes < 1 or not 0 < timeout <= 30):
            raise ValueError('Invalid semantic search limits.')
        self.encoder = encoder
        self.max_bytes = max_bytes
        self.batch_size = batch_size
        self.timeout = timeout
        self._building = Lock()
        self._retry_at = 0
        self._closed = False
        self.status = 'pending'

    @classmethod
    def configured(cls):
        path = os.environ.get('LUMEN_DOCUMENT_MODEL')
        if not path:
            return None
        if os.name != 'posix':
            logger.warning('Local document encoders require POSIX. Using lexical search.')
            return None
        tier = os.environ.get('LUMEN_DOCUMENT_ENCODER', 'static')
        if tier not in _PROFILES or not Path(path).is_absolute():
            logger.warning('Invalid document encoder configuration. Using lexical search.')
            return None
        return cls(LocalEncoder(Path(path), tier))

    def close(self):
        self._closed = True
        self.encoder.close()

    def _check_size(self, count):
        if count * (8 + 4 * self.encoder.profile.dimensions) > self.max_bytes:
            raise MemoryError

    def _blocks(self, store, build, count, fingerprint, deadline):
        profile = self.encoder.profile
        last = 0
        while count:
            # Release the WAL snapshot before inference so a slow model cannot
            # pin deleted text or prevent checkpoints for the entire backfill.
            with store.transaction() as db:
                rows = db.execute('''
                    SELECT id, literal FROM passage_chunks WHERE build=? AND id>? ORDER BY id LIMIT ?
                ''', (build, last, _BLOCK)).fetchall()
            if not rows or len(rows) > count:
                raise RuntimeError('Build changed during backfill.')
            last = rows[-1]['id']
            count -= len(rows)
            vectors = np.empty((len(rows), profile.dimensions), dtype='<f4')
            for i in range(0, len(rows), self.batch_size):
                if self._closed or time.monotonic() >= deadline:
                    raise TimeoutError
                texts = [profile.passage_prefix + r['literal'] for r in rows[i:i + self.batch_size]]
                batch = self.encoder.encode(texts, fingerprint, 10)
                vectors[i:i + len(texts)] = _unit(batch, len(texts), profile.dimensions)
            ids = np.asarray([r['id'] for r in rows], dtype='<i8')
            yield build, int(ids[0]), ids.tobytes(), vectors.tobytes()

    def _backfill(self, store):
        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='passage_builds'").fetchone():
                return 'pending'
            active = dict(db.execute(_ACTIVE))
            if not active:
                return 'pending'
            self._check_size(sum(active.values()))
            head = (None, None)
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='passage_dense'").fetchone():
                head = _head(db)
        try:
            self.encoder.start()
        except (OSError, ValueError, RuntimeError, AssertionError, MemoryError, subprocess.SubprocessError) as exc:
            self._retry_at = time.monotonic() + 600
            logger.warning('Document encoder failed to start. Retrying in 10 minutes.', exc_info=True)
            return type(exc).__name__
        fingerprint = self.encoder.fingerprint
        missing = set(active)
        if head[1] == fingerprint:
            with store.transaction() as db:
                if _head(db) != head:
                    return 'superseded'
                missing.difference_update(r[0] for r in db.execute('SELECT DISTINCT build FROM passage_vectors'))
            if not missing:
                return 'ready'
        deadline = time.monotonic() + 1800
        blocks = []
        for build in sorted(missing):
            blocks.extend(self._blocks(store, build, active[build], fingerprint, deadline))
        # Never hold the writer lock during inference. Competing publishers
        # must still agree on both the previous generation and the chunk set.
        with store.transaction(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS passage_dense (generation TEXT PRIMARY KEY, profile TEXT)')
            db.execute('''CREATE TABLE IF NOT EXISTS passage_vectors (
                build TEXT REFERENCES passage_builds ON DELETE CASCADE,
                first_id INTEGER, ids BLOB, vectors BLOB, PRIMARY KEY (build, first_id)
            )''')
            if self._closed or _head(db) != head or dict(db.execute(_ACTIVE)) != active:
                return 'superseded'
            if head[1] != fingerprint:
                db.execute('DELETE FROM passage_vectors')
            db.executemany('INSERT INTO passage_vectors VALUES (?, ?, ?, ?)', blocks)
            db.execute('DELETE FROM passage_dense')
            db.execute('INSERT INTO passage_dense VALUES (?, ?)', (uuid4().hex, fingerprint))
        return 'ready'

    def backfill(self, store: SQLiteStore) -> str:
        """Run on a trusted worker, not a session or the event loop."""
        with self._building:
            if time.monotonic() < self._retry_at:
                return self.status
            try:
                self.status = self._backfill(store)
            except (OSError, ValueError, RuntimeError, MemoryError, sqlite3.Error) as exc:
                self.status = type(exc).__name__
                logger.warning('Document vector backfill failed (%s). Using lexical search.', self.status)
            except Exception as exc:  # cleanup: ignore[blind-except] The scheduler must observe every worker failure.
                self.status = type(exc).__name__
                logger.exception('Unexpected document vector backfill failure. Using lexical search.')
            return self.status

    def _score(self, db, query, fingerprint):
        deadline = time.monotonic() + self.timeout
        profile = self.encoder.profile
        count = db.execute('SELECT sum(chunks) FROM scope JOIN passage_builds USING (extraction_id)').fetchone()[0]
        self._check_size(count or 0)
        vector = self.encoder.encode([profile.query_prefix + query], fingerprint, self.timeout)
        vector = _unit(vector, 1, profile.dimensions)[0]
        best, seen = [], 0
        for ids, data in db.execute('''
            SELECT v.ids, v.vectors FROM scope JOIN passage_builds USING (extraction_id)
            JOIN passage_vectors v USING (build)
        '''):
            if time.monotonic() > deadline:
                raise TimeoutError
            keys = np.frombuffer(ids, dtype='<i8')
            matrix = np.frombuffer(data, dtype='<f4').reshape(len(keys), profile.dimensions)
            scores = matrix @ vector
            seen += len(keys)
            for i in np.argsort(-scores, kind='stable')[:_LIMIT]:
                if scores[i] > 0:
                    best.append((float(scores[i]), int(keys[i])))
            best.sort(key=lambda hit: (-hit[0], hit[1]))
            del best[_LIMIT:]
        if time.monotonic() > deadline:
            raise TimeoutError
        if seen != count:
            raise RuntimeError('Incomplete vector generation.')
        return db.execute('''
            SELECT s.*, c.id, c.build, c.locator, c.start, c.end, 1 AS semantic_only FROM json_each(?) j
            JOIN passage_chunks c ON c.id=j.value JOIN passage_builds USING (build)
            JOIN scope s USING (extraction_id) ORDER BY j.key
        ''', (json.dumps([key for _, key in best]),)).fetchall()

    def rank(self, db, query, lexical):
        fingerprint = self.encoder.fingerprint
        if self.status != 'ready':
            return lexical, f'lexical: {self.status}'
        if not fingerprint:
            return lexical, 'lexical: model unavailable'
        try:
            if _head(db)[1] != fingerprint:
                return lexical, 'lexical: profile changed'
            dense = self._score(db, query, fingerprint)
        except (OSError, RuntimeError, ValueError, MemoryError, sqlite3.Error) as exc:
            return lexical, f'lexical: {type(exc).__name__}'
        return _fuse(lexical, dense), 'hybrid'


if __name__ == '__main__':
    _worker(*sys.argv[1:])
