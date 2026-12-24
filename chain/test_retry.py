"""Offline regression for the retry/backoff on the one shared HTTP exit.

Run: python chain/test_retry.py

A whole batch runs for hours and a gateway 5xx must not end it. `_http_body`
retries server-side failures with exponential backoff that outlasts a short
5xx window. Client errors still fail fast, because retrying a 4xx cannot help.
"""
import sys
import unittest
from pathlib import Path
from urllib.error import HTTPError
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import libraries  # noqa: E402
import cache  # noqa: E402

URL = "https://gateway.example/chat"


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self.body


def http_error(code: int):
    return HTTPError(URL, code, "reason", {}, BytesIO(b""))


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.original_urlopen = libraries.urlopen
        self.original_sleep = libraries.time.sleep
        libraries.time.sleep = lambda seconds: self.slept.append(seconds)
        self.slept = []

    def tearDown(self):
        libraries.urlopen = self.original_urlopen
        libraries.time.sleep = self.original_sleep
        cache.configure(mode="off")

    def call_script(self, responses):
        """responses is a list of either Exception (raised) or FakeResponse (returned)."""
        count = []

        def fake(req, timeout=60):
            count.append(req.full_url)
            item = responses[min(len(count) - 1, len(responses) - 1)]
            if isinstance(item, Exception):
                raise item
            return item

        libraries.urlopen = fake
        return count

    def test_504_recovers_within_budget(self):
        count = self.call_script([http_error(504), http_error(504), http_error(504), FakeResponse(b"ok")])
        got = libraries._http_body(URL)
        self.assertEqual(got, b"ok")
        self.assertEqual(len(count), 4)
        self.assertEqual(self.slept, [5.0, 10.0, 20.0])

    def test_429_recovers(self):
        count = self.call_script([http_error(429), FakeResponse(b"ok")])
        self.assertEqual(libraries._http_body(URL), b"ok")
        self.assertEqual(len(count), 2)

    def test_backoff_is_capped(self):
        count = self.call_script([http_error(503)] * 6)
        with self.assertRaises(HTTPError):
            libraries._http_body(URL)
        self.assertEqual(len(count), 6)
        self.assertEqual(self.slept, [5.0, 10.0, 20.0, 40.0, 60.0, 60.0])

    def test_client_error_fails_fast(self):
        count = self.call_script([http_error(400)])
        with self.assertRaises(HTTPError):
            libraries._http_body(URL)
        self.assertEqual(len(count), 1)
        self.assertEqual(self.slept, [])

    def test_timeout_is_retried(self):
        count = self.call_script([TimeoutError("slow"), TimeoutError("slow"), FakeResponse(b"ok")])
        self.assertEqual(libraries._http_body(URL), b"ok")
        self.assertEqual(len(count), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)