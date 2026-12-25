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
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any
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
# The least time a caller that waited for the encoder needs left to send a request.
_MIN_REQUEST_SECONDS = 0.1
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


@dataclass(frozen=True)
class RerankProfile:
    revision: str = 'cross-encoder/v1'
    max_length: int = 512

    def fingerprint(self, weights: bytes, tokenizer: bytes) -> str:
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode())
        for data in (weights, tokenizer):
            digest.update(hashlib.sha256(data).digest())
        return digest.hexdigest()


_PROFILES = {
    'static': Profile('static', 'potion-base-8M/v1', 256),
    'bge': Profile('bge', 'bge-small-en-v1.5/cls', 384, 'Represent this sentence for searching relevant passages: '),
}


def _load_reranker(root: Path, profile: RerankProfile):
    from tokenizers import Tokenizer

    def read(name, limit):
        with (root / name).open('rb') as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise MemoryError
        return data

    data = read('tokenizer.json', 8 * _MIB)
    weights = read('model.onnx', 256 * _MIB)
    fingerprint = profile.fingerprint(weights, data)
    tokenizer = Tokenizer.from_str(data.decode())
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=profile.max_length)

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(weights, options, providers=['CPUExecutionProvider'])
    input_names = {inp.name for inp in session.get_inputs()}
    output_name = session.get_outputs()[0].name

    def score(query: str, texts: Sequence[str]):
        items = tokenizer.encode_batch([(query, text) for text in texts])
        all_inputs = {
            'input_ids': np.asarray([item.ids for item in items], dtype=np.int64),
            'attention_mask': np.asarray([item.attention_mask for item in items], dtype=np.int64),
            'token_type_ids': np.asarray([item.type_ids for item in items], dtype=np.int64),
        }
        inputs = {k: v for k, v in all_inputs.items() if k in input_names}
        logits = np.asarray(session.run([output_name], inputs)[0], dtype='<f4')
        if logits.ndim == 2 and logits.shape[1] == 2:
            return logits[:, 1] - logits[:, 0]
        return logits.reshape(-1)

    return fingerprint, score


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


def _rerank_worker(fd, root, max_length):
    if sys.platform == 'linux':
        inherited = resource.getrlimit(resource.RLIMIT_DATA)
        limit = min([_WORKER_MEMORY, *(n for n in inherited if n != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    profile = RerankProfile(max_length=int(max_length))
    fingerprint, score = _load_reranker(Path(root), profile)
    with socket.socket(fileno=int(fd)) as channel, channel.makefile('rb') as requests:
        channel.sendall(fingerprint.encode())
        for line in requests:
            payload = json.loads(line)
            query, texts = payload['query'], payload['texts']
            scores = np.asarray(score(query, texts), dtype='<f4')
            if _resident_bytes() > _WORKER_MEMORY:
                raise MemoryError
            if scores.shape != (len(texts),):
                raise ValueError('Wrong reranker output shape.')
            channel.sendall(scores.tobytes())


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


def _fuse_scored(lexical, dense):
    scores, rows = {}, {}
    for ranking in (lexical, dense):
        for rank, row in enumerate(ranking, 1):
            key = row['id']
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            rows.setdefault(key, row)  # Keep the lexical row for heading-only matches.
    # Stable ties prefer lexical rank, including exact identifiers.
    ordered = sorted(scores, key=scores.get, reverse=True)[:_LIMIT]
    return [(rows[key], scores[key]) for key in ordered]


def _fuse(lexical, dense):
    return [row for row, _ in _fuse_scored(lexical, dense)]


def _drain_stderr(stream, tail):
    # Drain continuously so a verbose native library cannot block the worker.
    with stream:
        while data := stream.read(1024):
            tail.append(data)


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


class LocalReranker:
    """One killable, serialized local cross-encoder reranker worker per project."""

    def __init__(self, directory: Path, *, max_length: int = 512):
        if type(max_length) is not int or not 16 <= max_length <= 2048:
            raise ValueError('Invalid reranker max_length.')
        self.directory = directory
        self.profile = RerankProfile(max_length=max_length)
        self._lock = Lock()
        self._process = None
        self._reader = None
        self._closed = False
        self.fingerprint = None

    @classmethod
    def configured(cls):
        path = os.environ.get('LUMEN_DOCUMENT_RERANKER')
        if not path:
            return None
        if os.name != 'posix':
            logger.warning('Local document rerankers require POSIX. Skipping reranking.')
            return None
        if not Path(path).is_absolute():
            logger.warning('Invalid document reranker configuration. Skipping reranking.')
            return None
        return cls(Path(path))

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
                raise OSError('Reranker worker exited.')
            result.extend(data)
        return result

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('Reranker closed.')
            if self._process is not None:
                return
            if not self.directory.is_dir():
                raise FileNotFoundError('Document reranker directory unavailable.')
            tail = deque(maxlen=2)
            self._channel, child = socket.socketpair()
            try:
                with child:
                    fd = child.fileno()
                    self._process = subprocess.Popen(
                        [sys.executable, '-I', __file__, 'rerank', str(fd), self.directory, str(self.profile.max_length)],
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

    def score(self, query: str, texts: Sequence[str], fingerprint: str | None = None, timeout: float = 2.0) -> np.ndarray:
        if not texts:
            return np.empty((0,), dtype='<f4')
        deadline = time.monotonic() + timeout
        waited = not self._lock.acquire(blocking=False)
        if waited and not self._lock.acquire(timeout=timeout):
            raise TimeoutError
        try:
            expected = self.fingerprint if fingerprint is None else fingerprint
            if expected != self.fingerprint or not expected:
                raise RuntimeError('Reranker changed.')
            remaining = deadline - time.monotonic()
            if waited and remaining < _MIN_REQUEST_SECONDS:
                raise TimeoutError
            try:
                self._channel.settimeout(max(0, remaining))
                payload = json.dumps({'query': query, 'texts': list(texts)}).encode() + b'\n'
                self._channel.sendall(payload)
                data = self._receive(len(texts) * 4, deadline)
            except OSError:
                self._stop()
                raise
            scores = np.frombuffer(data, dtype='<f4').copy()
            if not np.isfinite(scores).all():
                raise ValueError('Invalid reranker scores.')
            return scores
        finally:
            self._lock.release()


class SemanticIndex:
    """Shared project model, with no cached queries, session permissions or results."""

    def __init__(
        self, encoder: LocalEncoder, *, max_bytes=256 * _MIB, batch_size=32, timeout=2.0,
        reranker: Any | None = None, rerank_limit: int = 24,
    ):
        if (type(batch_size) is not int or not 1 <= batch_size <= 64 or
                type(max_bytes) is not int or max_bytes < 1 or not 0 < timeout <= 30 or
                type(rerank_limit) is not int or not 1 <= rerank_limit <= _LIMIT):
            raise ValueError('Invalid semantic search limits.')
        self.encoder = encoder
        self.reranker = reranker
        self.rerank_limit = rerank_limit
        self.max_bytes = max_bytes
        self.batch_size = batch_size
        self.timeout = timeout
        self._building = Lock()
        self._retry_at = 0
        self._rerank_retry_at = 0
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
        return cls(LocalEncoder(Path(path), tier), reranker=LocalReranker.configured())

    def close(self):
        self._closed = True
        self.encoder.close()
        if self.reranker is not None and hasattr(self.reranker, 'close'):
            self.reranker.close()

    def rerank(self, query: str, texts: Sequence[str], *, timeout: float | None = None) -> list[float] | None:
        """Score ``(query, text)`` pairs with the configured reranker, returning None on failure."""
        if self._closed or self.reranker is None or not texts:
            return None
        if time.monotonic() < self._rerank_retry_at:
            return None
        limit = self.timeout if timeout is None else timeout
        try:
            if hasattr(self.reranker, 'start'):
                self.reranker.start()
            if hasattr(self.reranker, 'score'):
                raw = self.reranker.score(query, texts, None, limit)
            else:
                raw = self.reranker(query, texts)
            scores = np.asarray(raw, dtype='<f4').reshape(-1)
            if len(scores) != len(texts) or not np.isfinite(scores).all():
                return None
            return [float(s) for s in scores]
        except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError, subprocess.SubprocessError):
            self._rerank_retry_at = time.monotonic() + 60
            logger.warning('Document reranker failed; falling back to fused ranking.', exc_info=True)
            return None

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

    def _backfill_table_cards(self, store, fingerprint: str, deadline: float) -> bool:
        """Backfill dense vectors for any table_cards rows missing embeddings under ``fingerprint``."""
        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='table_cards'").fetchone():
                return False
            total = db.execute('SELECT count(*) FROM table_cards').fetchone()[0]
            if not total:
                return False
            self._check_size(total)
            card_head = (None, None)
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='table_card_dense'").fetchone():
                row = db.execute('SELECT generation, profile FROM table_card_dense').fetchone()
                card_head = tuple(row) if row else (None, None)
            if card_head[1] == fingerprint:
                rows = db.execute('''
                    SELECT c.id, c.fingerprint, c.literal FROM table_cards c
                    LEFT JOIN table_card_vectors v ON v.card_row_id = c.id
                    WHERE v.card_row_id IS NULL ORDER BY c.id
                ''').fetchall()
                if not rows:
                    return True
            else:
                rows = db.execute('SELECT id, fingerprint, literal FROM table_cards ORDER BY id').fetchall()
        profile = self.encoder.profile
        encoded: list[tuple[int, str, bytes]] = []
        for i in range(0, len(rows), self.batch_size):
            if self._closed or time.monotonic() >= deadline:
                raise TimeoutError
            chunk = rows[i:i + self.batch_size]
            texts = [profile.passage_prefix + r['literal'] for r in chunk]
            batch = self.encoder.encode(texts, fingerprint, 10)
            unit = _unit(batch, len(chunk), profile.dimensions)
            for row, vec in zip(chunk, unit, strict=True):
                encoded.append((int(row['id']), str(row['fingerprint']), vec.tobytes()))
        with store.transaction(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS table_card_dense (generation TEXT PRIMARY KEY, profile TEXT)')
            db.execute('''CREATE TABLE IF NOT EXISTS table_card_vectors (
                card_row_id INTEGER PRIMARY KEY REFERENCES table_cards(id) ON DELETE CASCADE,
                vector BLOB NOT NULL
            )''')
            if self._closed:
                return False
            cur_row = db.execute('SELECT generation, profile FROM table_card_dense').fetchone()
            cur_head = tuple(cur_row) if cur_row else (None, None)
            if cur_head != card_head:
                return False
            if card_head[1] != fingerprint:
                db.execute('DELETE FROM table_card_vectors')
            # Only write vectors whose card row still has the exact encoded fingerprint.
            existing = dict(db.execute('SELECT id, fingerprint FROM table_cards'))
            fresh = [(cid, blob) for cid, card_fp, blob in encoded if existing.get(cid) == card_fp]
            stale_or_missing = len(fresh) != len(encoded)
            if fresh:
                db.executemany(
                    'INSERT OR REPLACE INTO table_card_vectors(card_row_id, vector) VALUES (?, ?)',
                    fresh,
                )
            if fresh or card_head[1] != fingerprint:
                db.execute('DELETE FROM table_card_dense')
                db.execute('INSERT INTO table_card_dense VALUES (?, ?)', (uuid4().hex, fingerprint))
            if stale_or_missing:
                return False
            missing_after = db.execute('''
                SELECT 1 FROM table_cards c
                LEFT JOIN table_card_vectors v ON v.card_row_id = c.id
                WHERE v.card_row_id IS NULL LIMIT 1
            ''').fetchone()
            if missing_after is not None:
                return False
        return True

    def _backfill_column_cards(self, store, fingerprint: str, deadline: float) -> bool:
        """Backfill dense vectors for any column_cards rows missing embeddings under ``fingerprint``."""
        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='column_cards'").fetchone():
                return False
            total = db.execute('SELECT count(*) FROM column_cards').fetchone()[0]
            if not total:
                return False
            self._check_size(total)
            col_head = (None, None)
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='column_card_dense'").fetchone():
                row = db.execute('SELECT generation, profile FROM column_card_dense').fetchone()
                col_head = tuple(row) if row else (None, None)
            if col_head[1] == fingerprint:
                rows = db.execute('''
                    SELECT c.id, c.fingerprint, c.literal FROM column_cards c
                    LEFT JOIN column_card_vectors v ON v.col_row_id = c.id
                    WHERE v.col_row_id IS NULL ORDER BY c.id
                ''').fetchall()
                if not rows:
                    return True
            else:
                rows = db.execute('SELECT id, fingerprint, literal FROM column_cards ORDER BY id').fetchall()
        profile = self.encoder.profile
        encoded: list[tuple[int, str, bytes]] = []
        for i in range(0, len(rows), self.batch_size):
            if self._closed or time.monotonic() >= deadline:
                raise TimeoutError
            chunk = rows[i:i + self.batch_size]
            texts = [profile.passage_prefix + r['literal'] for r in chunk]
            batch = self.encoder.encode(texts, fingerprint, 10)
            unit = _unit(batch, len(chunk), profile.dimensions)
            for row, vec in zip(chunk, unit, strict=True):
                encoded.append((int(row['id']), str(row['fingerprint']), vec.tobytes()))
        with store.transaction(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS column_card_dense (generation TEXT PRIMARY KEY, profile TEXT)')
            db.execute('''CREATE TABLE IF NOT EXISTS column_card_vectors (
                col_row_id INTEGER PRIMARY KEY REFERENCES column_cards(id) ON DELETE CASCADE,
                vector BLOB NOT NULL
            )''')
            if self._closed:
                return False
            cur_row = db.execute('SELECT generation, profile FROM column_card_dense').fetchone()
            cur_head = tuple(cur_row) if cur_row else (None, None)
            if cur_head != col_head:
                return False
            if col_head[1] != fingerprint:
                db.execute('DELETE FROM column_card_vectors')
            existing = dict(db.execute('SELECT id, fingerprint FROM column_cards'))
            fresh = [(cid, blob) for cid, col_fp, blob in encoded if existing.get(cid) == col_fp]
            stale_or_missing = len(fresh) != len(encoded)
            if fresh:
                db.executemany(
                    'INSERT OR REPLACE INTO column_card_vectors(col_row_id, vector) VALUES (?, ?)',
                    fresh,
                )
            if fresh or col_head[1] != fingerprint:
                db.execute('DELETE FROM column_card_dense')
                db.execute('INSERT INTO column_card_dense VALUES (?, ?)', (uuid4().hex, fingerprint))
            if stale_or_missing:
                return False
            missing_after = db.execute('''
                SELECT 1 FROM column_cards c
                LEFT JOIN column_card_vectors v ON v.col_row_id = c.id
                WHERE v.col_row_id IS NULL LIMIT 1
            ''').fetchone()
            if missing_after is not None:
                return False
        return True

    def _backfill(self, store, *, timeout: float = 1800):
        with store.transaction() as db:
            has_builds = db.execute("SELECT 1 FROM sqlite_master WHERE name='passage_builds'").fetchone() is not None
            active = dict(db.execute(_ACTIVE)) if has_builds else {}
            has_cards = (
                db.execute("SELECT 1 FROM sqlite_master WHERE name='table_cards'").fetchone() is not None
                and db.execute('SELECT 1 FROM table_cards LIMIT 1').fetchone() is not None
            )
            has_col_cards = (
                db.execute("SELECT 1 FROM sqlite_master WHERE name='column_cards'").fetchone() is not None
                and db.execute('SELECT 1 FROM column_cards LIMIT 1').fetchone() is not None
            )
            if not active and not has_cards and not has_col_cards:
                return 'pending'
            if active:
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
        deadline = time.monotonic() + timeout
        if active:
            missing = set(active)
            if head[1] == fingerprint:
                with store.transaction() as db:
                    if _head(db) != head:
                        return 'superseded'
                    missing.difference_update(r[0] for r in db.execute('SELECT DISTINCT build FROM passage_vectors'))
            if missing or head[1] != fingerprint:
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
        if has_cards and not self._backfill_table_cards(store, fingerprint, deadline):
            return 'superseded'
        if has_col_cards and not self._backfill_column_cards(store, fingerprint, deadline):
            return 'superseded'
        return 'ready'

    def backfill(self, store: SQLiteStore, *, timeout: float = 1800) -> str:
        """Run on a trusted worker, not a session or the event loop."""
        with self._building:
            if time.monotonic() < self._retry_at:
                return self.status
            try:
                self.status = self._backfill(store, timeout=timeout)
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

    def _score_table_cards(self, db, query, fingerprint):
        deadline = time.monotonic() + self.timeout
        profile = self.encoder.profile
        count = db.execute('SELECT count(*) FROM table_scope').fetchone()[0]
        self._check_size(count or 0)
        if not count:
            return []
        vector = self.encoder.encode([profile.query_prefix + query], fingerprint, self.timeout)
        vector = _unit(vector, 1, profile.dimensions)[0]
        best, seen = [], 0
        cursor = db.execute('''
            SELECT v.card_row_id, v.vector FROM table_scope s
            JOIN table_card_vectors v ON v.card_row_id = s.id
        ''')
        while batch := cursor.fetchmany(_BLOCK):
            if time.monotonic() > deadline:
                raise TimeoutError
            keys = np.asarray([row[0] for row in batch], dtype='<i8')
            matrix = np.frombuffer(b''.join(row[1] for row in batch), dtype='<f4').reshape(len(keys), profile.dimensions)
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
        if not best:
            return []
        return db.execute('''
            SELECT c.* FROM json_each(?) j
            JOIN table_cards c ON c.id = j.value
            JOIN table_scope s ON s.id = c.id
            ORDER BY j.key
        ''', (json.dumps([key for _, key in best]),)).fetchall()

    def rank_table_cards(self, db, query, lexical):
        """Fuse scoped lexical table-card hits with exact cosine similarity and optional reranking."""
        lexical_scored = [(row, float(row['rank_score'])) for row in lexical]
        fingerprint = self.encoder.fingerprint
        if self.status != 'ready':
            return lexical_scored, f'lexical: {self.status}'
        if not fingerprint:
            return lexical_scored, 'lexical: model unavailable'
        try:
            row = (
                db.execute('SELECT generation, profile FROM table_card_dense').fetchone()
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='table_card_dense'").fetchone()
                else None
            )
            if not row or row[1] != fingerprint:
                return lexical_scored, 'lexical: profile changed'
            dense = self._score_table_cards(db, query, fingerprint)
        except (OSError, RuntimeError, ValueError, MemoryError, sqlite3.Error) as exc:
            return lexical_scored, f'lexical: {type(exc).__name__}'
        fused = _fuse_scored(lexical, dense)
        if self.reranker is not None and fused:
            top = fused[:self.rerank_limit]
            scores = self.rerank(query, [row['literal'] for row, _ in top])
            if scores is not None:
                ranked = sorted(
                    ((score, -i, row) for i, (score, (row, _)) in enumerate(zip(scores, top, strict=True))),
                    reverse=True,
                )
                ordered = [(row, score) for score, _, row in ranked]
                tail = fused[self.rerank_limit:]
                if tail and ordered:
                    floor = ordered[-1][1] - 1.0
                    tail = [(row, floor - idx * 1e-4) for idx, (row, _) in enumerate(tail, 1)]
                return [*ordered, *tail], 'hybrid+rerank'
        return fused, 'hybrid'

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
        fused = _fuse(lexical, dense)
        if self.reranker is not None and fused:
            top = fused[:self.rerank_limit]
            texts = dict(db.execute(
                'SELECT id, literal FROM passage_chunks WHERE id IN (SELECT value FROM json_each(?))',
                (json.dumps([row['id'] for row in top]),),
            ).fetchall())
            scores = self.rerank(query, [texts.get(row['id'], '') for row in top])
            if scores is not None:
                ordered = [row for _, _, row in sorted(
                    ((score, -i, row) for i, (score, row) in enumerate(zip(scores, top, strict=True))),
                    reverse=True,
                )]
                return [*ordered, *fused[self.rerank_limit:]], 'hybrid+rerank'
        return fused, 'hybrid'


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'rerank':
        _rerank_worker(*sys.argv[2:])
    else:
        _worker(*sys.argv[1:])
