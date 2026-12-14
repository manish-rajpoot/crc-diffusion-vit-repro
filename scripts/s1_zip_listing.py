"""S1: list a remote zip's members by HTTP range requests (central directory only, no member data).

  python scripts/s1_zip_listing.py <url>

Network access goes through crcdiff.remote_zip (one of the modules the AST guard allows to use the network).
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crcdiff.remote_zip import HttpRangeReader, list_members  # noqa: E402

names = list_members(HttpRangeReader(sys.argv[1]))
print("files", len(names), "first", [m["name"] for m in names[:5]], "ext",
      collections.Counter(m["name"].rsplit(".", 1)[-1] for m in names))
print("mean bytes", sum(m["file_size"] for m in names) / len(names))
