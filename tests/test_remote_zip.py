import zipfile

import pytest

from crcdiff.remote_zip import LocalRangeReader, fetch_member, list_members


def make_zip(path, n=40):
    payload = {}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("top/", b"")
        for i in range(n):
            data = f"tile-{i}-".encode() * (50 + i)
            name = f"top/C{i % 3}/t_{i:03d}.png"
            method = zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED
            if i % 5 == 0:  # zip64 extra field in the local header
                with z.open(zipfile.ZipInfo(name), "w", force_zip64=True) as f:
                    f.write(data)
            else:
                z.writestr(zipfile.ZipInfo(name), data, compress_type=method)
            payload[name] = data
    return payload


def test_listing_matches_archive_and_skips_directories(tmp_path):
    payload = make_zip(tmp_path / "a.zip")
    members = list_members(LocalRangeReader(tmp_path / "a.zip"))
    assert [m["name"] for m in members] == list(payload)
    assert all(m["file_size"] == len(payload[m["name"]]) for m in members)


def test_listing_reads_only_the_tail(tmp_path):
    make_zip(tmp_path / "a.zip", n=200)
    r = LocalRangeReader(tmp_path / "a.zip")
    list_members(r)
    assert r.n_requests <= 3


def test_fetch_member_one_request_each_and_exact_bytes(tmp_path):
    payload = make_zip(tmp_path / "a.zip")
    r = LocalRangeReader(tmp_path / "a.zip")
    members = list_members(r)
    before = r.n_requests
    for m in members:
        assert fetch_member(r, m) == payload[m["name"]]
    assert r.n_requests - before == len(members)


def test_fetch_member_refetches_when_slack_is_too_small(tmp_path):
    payload = make_zip(tmp_path / "a.zip")
    r = LocalRangeReader(tmp_path / "a.zip")
    m = list_members(r)[0]  # zip64 member: local header carries an extra field
    assert fetch_member(r, m, slack=0) == payload[m["name"]]


def test_crc_mismatch_is_detected(tmp_path):
    make_zip(tmp_path / "a.zip")
    r = LocalRangeReader(tmp_path / "a.zip")
    m = dict(list_members(r)[1], crc=123)
    with pytest.raises(IOError, match="CRC"):
        fetch_member(r, m)
