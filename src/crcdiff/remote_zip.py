"""Read single members out of a remote zip with HTTP range requests (no full download).

``list_members`` parses only the central directory (a few requests);
``fetch_member`` issues one range request per file and verifies size and CRC32;
``matches_listing`` checks bytes already on disk against the listing (size and CRC32).
Readers are tiny objects with ``size`` and ``get(start, end_inclusive)`` so tests
can use a local file instead of the network.
"""
from __future__ import annotations

import http.client
import io
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from email.utils import parsedate_to_datetime
from pathlib import Path

USER_AGENT = "crcdiff-research/0.0.1"


def retry_after_seconds(headers) -> float | None:
    """Parse a Retry-After header (seconds or HTTP date). None if absent or unparseable."""
    v = headers.get("Retry-After") if headers is not None else None
    if not v:
        return None
    try:
        return max(0.0, float(v))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class HttpRangeReader:
    """Range reads with retries. Thread-safe.

    - 429 and 5xx are retried with exponential backoff; a ``Retry-After`` header is honoured.
    - Other 4xx fail at once.
    - ``token`` (optional) is sent only to the original host as an unredirected header, so it is
      never forwarded to a CDN, and it is never logged or put in an error message.
    - After the first redirect the final (CDN) URL is reused directly, so the hub's resolver is
      not hit once per tile; if that URL expires, the reader resolves again.
    """

    def __init__(self, url: str, timeout: float = 60, retries: int = 6, token: str | None = None,
                 backoff_s: float = 2.0, max_backoff_s: float = 300.0, urlopen=None, sleep=time.sleep):
        self.url, self.timeout, self.retries = url, timeout, retries
        self.backoff_s, self.max_backoff_s = backoff_s, max_backoff_s
        self._token, self._urlopen, self._sleep = token, urlopen or urllib.request.urlopen, sleep
        self._direct = None
        self._lock = threading.Lock()
        self.n_requests = 0
        self.bytes_fetched = 0
        self.n_retries = 0
        self.size = self._probe_size()

    def __repr__(self):
        return f"HttpRangeReader({self.url!r})"

    def _open(self, url: str, start: int, end: int, auth: bool):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
        if auth and self._token:
            req.add_unredirected_header("Authorization", "Bearer " + self._token)
        return self._urlopen(req, timeout=self.timeout)

    def _request(self, start: int, end: int):
        last = "no attempt made"
        for attempt in range(self.retries + 1):
            direct = self._direct
            try:
                with self._open(direct or self.url, start, end, auth=direct is None) as r:
                    if r.status != 206:
                        raise IOError(f"server ignored Range request (HTTP {r.status}); refusing to read the full file")
                    data = r.read()
                    final = r.geturl()
                    if direct is None and final and final != self.url:
                        self._direct = final
                    with self._lock:
                        self.n_requests += 1
                        self.bytes_fetched += len(data)
                    return data, r.headers
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if direct is not None and e.code in (400, 401, 403, 404, 410):
                    self._direct = None  # signed URL expired: resolve again, no wait
                    continue
                if e.code != 429 and e.code < 500:
                    raise IOError(f"range request failed with HTTP {e.code} (not retried)") from None
                wait = retry_after_seconds(e.headers)
                if wait is None:
                    wait = self.backoff_s * 2 ** attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                last = type(e).__name__
                wait = self.backoff_s * 2 ** attempt
            with self._lock:
                self.n_retries += 1
            self._sleep(min(wait, self.max_backoff_s))
        raise IOError(f"range request failed after {self.retries + 1} tries: {last}")

    def _probe_size(self) -> int:
        _, headers = self._request(0, 0)
        return int(headers["Content-Range"].rsplit("/", 1)[1])

    def get(self, start: int, end: int) -> bytes:
        return self._request(start, min(end, self.size - 1))[0]


class LocalRangeReader:
    """Same interface on a local file (tests, or a zip that is already on disk)."""

    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.n_requests = 0
        self.bytes_fetched = 0
        self.n_retries = 0
        self._lock = threading.Lock()

    def get(self, start: int, end: int) -> bytes:
        with self.path.open("rb") as f:
            f.seek(start)
            data = f.read(min(end, self.size - 1) - start + 1)
        with self._lock:
            self.n_requests += 1
            self.bytes_fetched += len(data)
        return data


class _ReaderFile(io.RawIOBase):
    """Seekable file view over a range reader; the tail is cached because zipfile probes it repeatedly."""

    def __init__(self, reader, tail_bytes: int = 1 << 17):
        self.r, self.pos = reader, 0
        self.tail_start = max(0, reader.size - tail_bytes)
        self.tail = reader.get(self.tail_start, reader.size - 1)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.r.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.r.size - self.pos
        n = min(n, self.r.size - self.pos)
        if n <= 0:
            return b""
        if self.pos >= self.tail_start:
            data = self.tail[self.pos - self.tail_start:self.pos - self.tail_start + n]
        else:
            data = self.r.get(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def list_members(reader) -> list[dict]:
    """File entries of the zip's central directory, in archive order."""
    zf = zipfile.ZipFile(_ReaderFile(reader))
    return [
        {"name": i.filename, "header_offset": i.header_offset, "compress_size": i.compress_size,
         "file_size": i.file_size, "crc": i.CRC, "method": i.compress_type}
        for i in zf.infolist() if not i.is_dir()
    ]


_LOCAL = struct.Struct("<4s5H3L2H")  # 30-byte local file header


def matches_listing(data: bytes, m: dict) -> bool:
    """True if ``data`` is exactly the member described by listing entry ``m`` (size and CRC32)."""
    return len(data) == m["file_size"] and (zlib.crc32(data) & 0xFFFFFFFF) == m["crc"]


def _min_end(m: dict) -> int:
    """First byte after the member, assuming no extra field in its local header (a lower bound)."""
    return m["header_offset"] + _LOCAL.size + len(m["name"].encode("utf-8")) + m["compress_size"]


def coalesce(members: list[dict], max_gap: int, max_span: int) -> list[list[dict]]:
    """Group members of ONE zip into spans that one range request can serve.

    Neighbours are merged only when the unwanted bytes between them are at most ``max_gap`` and the
    span stays within ``max_span``, so nothing beyond the planned members (plus small gaps) is read.
    """
    spans = []
    for m in sorted(members, key=lambda m: m["header_offset"]):
        if spans and m["header_offset"] - _min_end(spans[-1][-1]) <= max_gap and (
                _min_end(m) - spans[-1][0]["header_offset"] <= max_span):
            spans[-1].append(m)
        else:
            spans.append([m])
    return spans


def fetch_span(reader, members: list[dict], slack: int = 512) -> list[bytes]:
    """Download consecutive members with one range request; verify size and CRC32 of each."""
    members = sorted(members, key=lambda m: m["header_offset"])
    start = members[0]["header_offset"]
    buf = reader.get(start, _min_end(members[-1]) + slack - 1)
    out = []
    for m in members:
        rel = m["header_offset"] - start
        sig, _, _, _, _, _, _, _, _, n_name, n_extra = _LOCAL.unpack(buf[rel:rel + _LOCAL.size])
        if sig != b"PK\x03\x04":
            raise IOError(f"bad local header for {m['name']}")
        d0 = rel + _LOCAL.size + n_name + n_extra
        need = d0 + m["compress_size"]
        if len(buf) < need:  # unusually long extra field
            buf += reader.get(start + len(buf), start + need - 1)
        raw = buf[d0:need]
        if m["method"] == zipfile.ZIP_STORED:
            data = raw
        elif m["method"] == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(raw, -15)
        else:
            raise IOError(f"unsupported compression method {m['method']} for {m['name']}")
        if not matches_listing(data, m):
            raise IOError(f"size/CRC mismatch for {m['name']}")
        out.append(data)
    return out


def fetch_member(reader, m: dict, slack: int = 512) -> bytes:
    """Download one member with a single range request; verify size and CRC32."""
    return fetch_span(reader, [m], slack)[0]
