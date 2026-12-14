"""M4: retries with Retry-After, token handling, listing verification. No network: urlopen is scripted."""
import io
import urllib.error

import pytest

from crcdiff.remote_zip import (HttpRangeReader, LocalRangeReader, coalesce, fetch_span, list_members, matches_listing,
                                retry_after_seconds)
from test_remote_zip import make_zip

HUB = "https://hub.invalid/f.zip"


class _Resp:
    status = 206

    def __init__(self, url, body=b"x", total=1000):
        self._url, self._body = url, body
        self.headers = {"Content-Range": f"bytes 0-0/{total}"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body

    def geturl(self):
        return self._url


def _http_error(code, headers=None):
    return urllib.error.HTTPError(HUB, code, "err", headers or {}, io.BytesIO(b""))


class _Server:
    """Scripted stand-in for urlopen: pops one outcome per call and records every request."""

    def __init__(self, script, final_url=HUB):
        self.script, self.final_url, self.requests = list(script), final_url, []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        step = self.script.pop(0) if self.script else "ok"
        if isinstance(step, Exception):
            raise step
        return _Resp(self.final_url if req.full_url == HUB else req.full_url)


def _reader(server, **kw):
    sleeps = []
    return HttpRangeReader(HUB, urlopen=server, sleep=sleeps.append, **kw), sleeps


def test_429_and_5xx_back_off_and_honour_retry_after():
    server = _Server(["ok", _http_error(429, {"Retry-After": "7"}), _http_error(503), _http_error(500), "ok"])
    r, sleeps = _reader(server, backoff_s=2.0)
    assert r.get(0, 9) == b"x"
    assert sleeps == [7.0, 4.0, 8.0]  # Retry-After first, then exponential backoff (2 * 2**attempt)
    assert r.n_retries == 3


def test_retry_after_is_capped_and_http_dates_parse():
    server = _Server(["ok", _http_error(429, {"Retry-After": "99999"}), "ok"])
    r, sleeps = _reader(server, max_backoff_s=30.0)
    r.get(0, 9)
    assert sleeps == [30.0]
    assert retry_after_seconds({"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}) > 0
    assert retry_after_seconds({"Retry-After": "soon"}) is None and retry_after_seconds({}) is None


def test_other_4xx_fail_at_once_and_retries_are_bounded():
    r, sleeps = _reader(_Server(["ok", _http_error(404)]))
    with pytest.raises(IOError, match="HTTP 404"):
        r.get(0, 9)
    assert sleeps == []
    r, sleeps = _reader(_Server(["ok"] + [_http_error(503)] * 10), retries=3, backoff_s=1.0)
    with pytest.raises(IOError, match="after 4 tries"):
        r.get(0, 9)
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_network_errors_are_retried():
    r, sleeps = _reader(_Server(["ok", urllib.error.URLError("reset"), TimeoutError(), "ok"]), backoff_s=1.0)
    assert r.get(0, 9) == b"x" and sleeps == [1.0, 2.0]


def test_token_goes_only_to_the_hub_and_is_never_exposed():
    secret = "hf_SECRETSECRET"
    server = _Server(["ok", "ok", _http_error(403), "ok"], final_url="https://cdn.invalid/signed?x=1")
    r, _ = _reader(server, token=secret)
    r.get(0, 9)  # goes straight to the CDN url learnt from the probe
    r.get(0, 9)  # CDN url expired (403) -> resolved again through the hub
    hub = [q for q in server.requests if q.full_url.startswith("https://hub.invalid")]
    cdn = [q for q in server.requests if q.full_url.startswith("https://cdn.invalid")]
    assert len(hub) == 2 and len(cdn) == 2
    for q in hub:
        assert q.unredirected_hdrs.get("Authorization") == "Bearer " + secret and "Authorization" not in q.headers
    for q in cdn:
        assert not q.has_header("Authorization")
    assert secret not in repr(r)
    with pytest.raises(IOError) as e:
        _reader(_Server([_http_error(401)]), token=secret)
    assert secret not in str(e.value)


def test_no_token_means_no_authorization_header():
    server = _Server([])
    r, _ = _reader(server)
    r.get(0, 9)
    assert server.requests and not any(q.has_header("Authorization") for q in server.requests)


def test_neighbouring_members_share_one_request_and_bytes_are_exact(tmp_path):
    payload = make_zip(tmp_path / "a.zip")
    r = LocalRangeReader(tmp_path / "a.zip")
    members = list_members(r)
    spans = coalesce(members, max_gap=4096, max_span=1 << 30)
    assert len(spans) == 1 and len(spans[0]) == len(members)
    before = r.n_requests
    assert fetch_span(r, list(reversed(members))) == [payload[m["name"]] for m in members]
    assert r.n_requests - before == 1


def test_coalesce_never_bridges_large_gaps_or_exceeds_the_span_limit(tmp_path):
    make_zip(tmp_path / "a.zip")
    members = list_members(LocalRangeReader(tmp_path / "a.zip"))
    sparse = members[::4]  # the three members between each pair are not planned
    assert [len(s) for s in coalesce(sparse, max_gap=64, max_span=1 << 30)] == [1] * len(sparse)
    small = coalesce(members, max_gap=4096, max_span=3000)
    assert len(small) > 1 and [m for s in small for m in s] == members
    for s in small[:-1]:
        assert len(s) == 1 or s[-1]["header_offset"] + s[-1]["compress_size"] - s[0]["header_offset"] <= 3000


def test_matches_listing_checks_size_and_crc(tmp_path):
    payload = make_zip(tmp_path / "a.zip")
    m = list_members(LocalRangeReader(tmp_path / "a.zip"))[1]
    data = payload[m["name"]]
    assert matches_listing(data, m)
    assert not matches_listing(data[:-1], m) and not matches_listing(data[:-1] + b"?", m)
