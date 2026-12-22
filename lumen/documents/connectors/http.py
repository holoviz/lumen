"""One approved PDF. Never derive a title or a second URL from provider data."""

import asyncio
import hashlib
import json
import re

from contextlib import asynccontextmanager
from datetime import UTC
from email.utils import format_datetime, parsedate_to_datetime

from ..models import DocumentError
from .base import (
    ConnectionDenied, Listing, RemoteConnection, RemoteItem,
)


def _validators(response):
    # Validators are scoped to a resource. A redirect can select a different
    # resource on every request, even on the same origin.
    if response.redirected:
        return '', ''
    tag = response.headers.get('etag', '')
    if not re.fullmatch(r'(?:W/)?"[!#-~]{0,512}"', tag):
        tag = ''
    modified = response.headers.get('last-modified', '')
    if modified:
        try:
            date = parsedate_to_datetime(modified)
            if date.tzinfo != UTC or format_datetime(date, usegmt=True) != modified:
                modified = ''
        except (ValueError, OverflowError):
            modified = ''
    return tag, modified


def _check_pdf(response):
    mime = response.headers.get('content-type', '').partition(';')[0].strip().lower()
    if mime != 'application/pdf':
        raise DocumentError('format', 'Choose a PDF served as application/pdf.')


def _size(response, limit):
    _check_pdf(response)
    length = response.headers.get('content-length')
    if length is None:
        return None
    if not length.isascii() or not length.isdecimal() or len(length) > 16 or not 0 < int(length) <= limit:
        raise DocumentError('limit', 'Check the document size limit.')
    return int(length)


class HTTPConnector:
    """Use a single bounded GET as the snapshot for discovery and indexing.

    The encrypted checkpoint stores validators, never the body. After a
    restart a resumed job must check the resource again before using it.
    """

    def __init__(self, connection: RemoteConnection):
        self.source_id = connection.source_id
        self._connection = connection
        self._url = connection.location['endpoint']
        self._secure = self._url.lower().startswith('https://')
        # Builds the transport synchronously: construct the connector off the event loop.
        self._limit = min(connection.transport().max_bytes, int(connection.location.get('max_bytes', 64 << 20)))
        self.previous = None
        self._snapshot = self._data = None

    @asynccontextmanager
    async def _open(self, method, headers, limit, *, hide_missing=True):
        transport = await asyncio.to_thread(self._connection.transport)
        credentials = await asyncio.to_thread(self._connection.credentials)
        if credentials:
            if not self._secure or set(credentials) != {'token'} or not re.fullmatch(r'[!-~]+', credentials['token']):
                raise ConnectionDenied()
            headers['Authorization'] = 'Bearer ' + credentials['token']
        try:
            async with transport.open(method, self._url, headers=headers, max_bytes=limit) as response:
                yield response
        except DocumentError as exc:
            if exc.code != 'missing' or not hide_missing:
                raise
            raise ConnectionDenied() from None

    async def estimate(self) -> tuple[int, int | None]:
        # A URL signed for GET need not authorize HEAD. Plain HTTP forbids request headers.
        method, headers = ('GET', {'Range': 'bytes=0-0'}) if self._secure else ('HEAD', {})
        # Only sync hides a missing file like a denied one; the preview names the cause.
        async with self._open(method, headers, self._limit, hide_missing=False) as response:
            if response.status == 206 and self._secure:
                _size(response, 1)
                match = re.fullmatch(r'bytes 0-0/([0-9]{1,16})', response.headers.get('content-range', ''))
                if not match or not 0 < int(match[1]) <= self._limit:
                    raise DocumentError('limit', 'Cannot verify the document size.')
                return 1, int(match[1])
            if response.status != 200 or 'content-range' in response.headers:
                raise DocumentError('unavailable', 'Check the document URL.')
            return 1, _size(response, self._limit)

    async def _fetch(self, previous, limit):
        headers = {}
        if previous and self._secure:
            tag, modified = json.loads(previous.validator)
            if tag:
                headers['If-None-Match'] = tag
            if modified:
                headers['If-Modified-Since'] = modified
        conditional = bool(headers)
        async with self._open('GET', headers, limit) as response:
            if response.status == 304 and conditional and not response.redirected and previous.size <= limit:
                if 'content-type' in response.headers:
                    _check_pdf(response)
                self._snapshot, self._data = previous, None
                return previous
            if response.status != 200 or 'content-range' in response.headers:
                raise DocumentError('changed', 'Expected a complete PDF.')
            size = _size(response, limit)
            data = bytearray()
            async for chunk in response.chunks():
                data.extend(chunk)
            if size is not None and size != len(data):
                raise DocumentError('changed', 'Incomplete PDF.')
            if not data.startswith(b'%PDF-'):
                raise DocumentError('format', 'Expected a PDF.')
            item = RemoteItem('pdf', 'Remote document.pdf', len(data), 'application/pdf',
                              json.dumps(_validators(response)), content_hash=hashlib.sha256(data).hexdigest())
            self._snapshot, self._data = item, data
            return item

    async def list_page(self, cursor, limit):
        if cursor is not None or limit < 1:
            raise DocumentError('incomplete', 'Expected one document.')
        self._snapshot = self._data = None
        self.previous = await self._fetch(self.previous, self._limit)
        return Listing((self.previous,), complete=True)

    async def stat(self, item):
        if self._snapshot == item:
            return item
        return await self._fetch(item, self._limit)

    async def stream(self, item, max_bytes):
        if item.size > max_bytes:
            raise DocumentError('limit', 'Check the document size limit.')
        if self._snapshot != item or self._data is None:
            # A 304 can still need bytes, e.g. after a parser upgrade.
            if await self._fetch(None, min(max_bytes, self._limit)) != item:
                raise DocumentError('changed', 'Document changed during download.')
        for offset in range(0, item.size, 65536):
            yield bytes(self._data[offset:offset+65536])

    async def read_range(self, item, start, stop):
        tag, _ = json.loads(item.validator)
        if (not self._secure or not tag.startswith('"') or type(start) is not int or type(stop) is not int or
                not 0 <= start < stop <= min(item.size, self._limit)):
            raise DocumentError('range', 'Choose a bounded range with a strong ETag.')
        headers = {'If-Match': tag, 'Range': f'bytes={start}-{stop-1}'}
        async with self._open('GET', headers, stop-start) as response:
            expected = f'bytes {start}-{stop-1}/{item.size}'
            if (response.status != 206 or response.headers.get('content-range') != expected or
                    _validators(response)[0] != tag or _size(response, stop-start) not in (None, stop-start)):
                raise DocumentError('changed', 'Cannot verify the requested PDF range.')
            received = 0
            async for chunk in response.chunks():
                received += len(chunk)
                yield chunk
            if received != stop-start:
                raise DocumentError('changed', 'Incomplete PDF range.')
