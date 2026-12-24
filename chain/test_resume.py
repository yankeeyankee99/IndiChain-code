"""A resumed run must reproduce the end table it resumed from, byte for byte.

Two defects made that false, and both were observed on a real same-input replay of
the C5-MG pair:

    1. The final ends.json dropped the `judged` flag that the pre-verification save
       had written. A resume therefore judged identity a second time; judging
       returns fresh rows without their `verify` record, canonical_ends treats a
       settled name as an unexamined candidate, and rewrote it. The replay turned
       "ACh Receptor" into "acetylcholine receptors (AChR)" and walked from a
       different start set.

    2. The identity card's MeSH and UniProt lookups opened their own connection
       instead of the shared HTTP layer, so a replay repeated them against the live
       services while every cached stage returned in seconds.

The tests below pin the two properties the repair relies on: a saved table keeps
its flag, a verified row is never asked about again, and a lookup is answered from
the cache the second time.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live
import cache
import intake
import libraries

MESH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=mesh&term=x"
NO_MESH = b'{"esearchresult": {"count": "0", "idlist": []}}'
NO_PROTEIN = b'{"results": []}'


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self.body


def verified(name: str) -> dict:
    return {
        "name": name,
        "forms": [name],
        "pre": "",
        "source": "pubmed",
        "verify": {"decision": "keep", "tried": []},
        "sentence": {"sentence": f"{name} is involved.", "pmid": "1"},
    }


class SavedEndsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_saved_table_keeps_the_judged_flag_and_every_verify_record(self):
        rows = [verified("ACh Receptor"), verified("neuromuscular junction transmission")]
        path = Path(self.tmp.name) / "ends.json"
        axis_live.save_ends(path, rows, [verified("T Cells")])

        saved = json.loads(path.read_text(encoding="utf-8"))
        # This is the exact condition run() uses to skip judging on a resume.
        self.assertTrue(saved.get("judged"))
        self.assertEqual([row["name"] for row in saved["target"]],
                         ["ACh Receptor", "neuromuscular junction transmission"])
        self.assertEqual(saved["disease"][0]["name"], "T Cells")
        # The verify record is what canonical_ends reads to leave a name alone.
        self.assertTrue(all(row.get("verify") for row in saved["target"]))

    def test_the_flag_survives_the_final_save_as_well_as_the_early_one(self):
        path = Path(self.tmp.name) / "ends.json"
        axis_live.save_ends(path, [verified("C5a des Arg")], [verified("ACh Receptor")])
        first = json.loads(path.read_text(encoding="utf-8"))
        axis_live.save_ends(path, [verified("C5a des Arg")], [verified("ACh Receptor")])
        second = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(first.get("judged") and second.get("judged"))
        self.assertEqual(first["disease"][0]["name"], second["disease"][0]["name"])


class VerifiedRowIsFinalTest(unittest.TestCase):
    def test_canonical_ends_never_asks_about_a_row_that_carries_verify(self):
        def refuse(*args, **kwargs):
            raise AssertionError("a verified row must not be offered for rewrite")

        rows = [verified("ACh Receptor")]
        audit: list[dict] = []
        kept = axis_live.canonical_ends(
            refuse, None, rows, side="disease", anchor_forms=["Myasthenia Gravis"],
            anchor_label="Myasthenia Gravis", context="Myasthenia Gravis",
            as_of=None, audit=audit,
        )
        self.assertEqual([row["name"] for row in kept], ["ACh Receptor"])
        self.assertEqual(audit, [], "no decision is recorded for a row left as is")


class LookupUsesTheCacheTest(unittest.TestCase):
    def setUp(self):
        # Cleanups run last-in-first-out, so register the directory first: the
        # sqlite handle has to be released before Windows will delete the file.
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cache.close()
        self.addCleanup(cache.close)
        self.addCleanup(lambda: cache.configure(mode="off"))
        cache.configure(mode="on", path=Path(self.tmp.name) / "http.sqlite")
        self.original_urlopen = libraries.urlopen

    def tearDown(self):
        libraries.urlopen = self.original_urlopen

    def test_mesh_lookup_is_answered_from_the_cache_the_second_time(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(req.full_url), FakeResponse(NO_MESH))[1]
        first = intake.live_mesh("x")
        second = intake.live_mesh("x")
        self.assertEqual(len(calls), 1, f"expected one network call, saw {len(calls)}")
        self.assertEqual(first, second)
        self.assertEqual(first["count"], "0")

    def test_uniprot_lookup_is_answered_from_the_cache_the_second_time(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(req.full_url), FakeResponse(NO_PROTEIN))[1]
        first = intake.live_uniprot("C5")
        second = intake.live_uniprot("C5")
        self.assertEqual(len(calls), 1, f"expected one network call, saw {len(calls)}")
        self.assertEqual(first, second)
        self.assertEqual(first["returned"], 0)

    def test_a_negative_lookup_is_cached_like_any_other_answer(self):
        calls = []
        libraries.urlopen = lambda req, timeout=60: (calls.append(1), FakeResponse(NO_PROTEIN))[1]
        intake.live_uniprot("no such protein")
        intake.live_uniprot("no such protein")
        self.assertEqual(len(calls), 1, "a miss is a normal response and is cached")


if __name__ == "__main__":
    unittest.main(verbosity=2)
