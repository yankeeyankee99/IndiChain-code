"""Offline regression for the response cache and the source manifest.

Run: python chain/test_cache.py

The cache must be invisible: a hit returns byte-identical data, negative
results are cached too, and a storage failure never breaks the caller.
"""
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import cache
import libraries
import manifest

URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=mesh&term=x"
EMPTY = b'{"esearchresult": {"count": "0", "idlist": []}}'
FULL = b'{"esearchresult": {"count": "1", "idlist": ["68002097"]}}'


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self.body


class BadConnection:
    def execute(self, *args, **kwargs):
        raise OSError("disk full")

    def commit(self):
        raise OSError("disk full")


class CacheTest(unittest.TestCase):
    def setUp(self):
        cache.close()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(cache.close)
        self.addCleanup(lambda: cache.configure(mode="off"))
        self.original_urlopen = libraries.urlopen
        libraries.urlopen = lambda req, timeout=60: FakeResponse(FULL)

    def tearDown(self):
        libraries.urlopen = self.original_urlopen

    def test_key_ignores_headers_and_separates_bodies(self):
        self.assertEqual(cache.key_for(URL, None), cache.key_for(URL, b""))
        self.assertNotEqual(cache.key_for(URL, None), cache.key_for(URL, b"page=2"))
        self.assertNotEqual(cache.key_for(URL, None), cache.key_for(URL + "&x=1", None))

    def test_off_mode_never_reads_or_writes(self):
        cache.configure(mode="off")
        self.assertIsNone(cache.cached_body(URL, None))
        cache.store_body(URL, None, FULL)
        self.assertIsNone(cache.cached_body(URL, None))
        self.assertEqual(cache.settings()["mode"], "off")

    def test_hit_is_byte_identical_and_network_is_called_once(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(req.full_url), FakeResponse(FULL))[1]
        cache.configure(mode="on", path=Path(self.tmp.name) / "http.sqlite")
        first = libraries._http_json(URL)
        second = libraries._http_json(URL)
        self.assertEqual(first, second)
        self.assertEqual(len(calls), 1)
        self.assertEqual(cache.settings()["hits"], 1)
        self.assertEqual(cache.settings()["misses"], 1)
        self.assertEqual(cache.settings()["writes"], 1)

    def test_negative_result_is_cached(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(1), FakeResponse(EMPTY))[1]
        cache.configure(mode="on", path=Path(self.tmp.name) / "neg.sqlite")
        self.assertEqual(libraries._http_json(URL)["esearchresult"]["count"], "0")
        self.assertEqual(libraries._http_json(URL)["esearchresult"]["count"], "0")
        self.assertEqual(len(calls), 1)

    def test_post_bodies_have_separate_keys(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(req.data), FakeResponse(FULL))[1]
        cache.configure(mode="on", path=Path(self.tmp.name) / "post.sqlite")
        libraries._http_json(URL, data=b'{"page":1}')
        libraries._http_json(URL, data=b'{"page":2}')
        libraries._http_json(URL, data=b'{"page":1}')
        self.assertEqual(len(calls), 2)

    def test_headers_never_enter_the_key_or_the_database(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(1), FakeResponse(FULL))[1]
        db = Path(self.tmp.name) / "hdr.sqlite"
        cache.configure(mode="on", path=db)
        libraries._http_json(URL, headers={"Authorization": "Bearer SECRET_A"})
        libraries._http_json(URL, headers={"Authorization": "Bearer SECRET_B"})
        self.assertEqual(len(calls), 1)
        raw = db.read_bytes()
        self.assertNotIn(b"SECRET_A", raw)
        self.assertNotIn(b"SECRET_B", raw)

    def test_storage_failure_is_not_fatal(self):
        cache.configure(mode="on", path=Path(self.tmp.name) / "bad.sqlite")
        cache.close()  # release the real sqlite handle before swapping in a broken one
        cache._STATE["conn"] = BadConnection()
        self.assertIsNone(cache.cached_body(URL, None))
        cache.store_body(URL, None, FULL)
        self.assertGreaterEqual(cache.settings()["errors"], 1)

    def test_empty_body_is_not_written(self):
        cache.configure(mode="on", path=Path(self.tmp.name) / "empty.sqlite")
        cache.store_body(URL, None, b"")
        self.assertEqual(cache.settings()["writes"], 0)


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_manifest_declares_sources_honestly(self):
        clock = manifest.StageClock()
        clock.mark("init")
        data = manifest.build_manifest(
            target="C5", mesh="D009157", as_of=date(2008, 10, 1),
            opening_mode="auto", model_snapshot="deepseek-v4-pro",
            cache_settings={"mode": "on", "hits": 0, "misses": 0, "writes": 0, "errors": 0},
            clock=clock,
        )
        by_name = {item["name"]: item for item in data["sources"]}
        self.assertEqual(data["schema"], manifest.SCHEMA)
        self.assertEqual(data["pair"]["as_of"], "2008-10-01")
        self.assertFalse(by_name["MeSH RDF SPARQL"]["historical"])
        self.assertFalse(by_name["UniProt REST"]["historical"])
        self.assertFalse(by_name["LLM gateway"]["historical"])
        self.assertIn("maxdate=2008-10-01", by_name["PubMed E-utilities"]["date_control"])
        self.assertIn("FIRST_PDATE", by_name["Europe PMC"]["date_control"])
        self.assertIn("post-hoc", by_name["Bohrium paper search"]["date_control"])
        self.assertEqual(data["pending_ablations"][0].split(" - ")[0],
                         "MeSH historical vocabulary by as_of.year (descYYYY.xml)")
        self.assertIn("init", data["stages"])

    def test_manifest_writes_readable_json(self):
        clock = manifest.StageClock()
        data = manifest.build_manifest(
            target="C5", mesh="D009157", as_of=date(2008, 10, 1),
            opening_mode="auto", model_snapshot="deepseek-v4-pro",
            cache_settings={}, clock=clock,
        )
        path = manifest.write_manifest(Path(self.tmp.name), data)
        self.assertEqual(path.name, "run_meta.json")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["pair"]["mesh"], "D009157")


if __name__ == "__main__":
    unittest.main(verbosity=2)
