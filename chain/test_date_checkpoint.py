import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
"""Offline regression tests for date completion and checkpoint evidence retention."""
from datetime import date
from pathlib import Path
import json
import tempfile
import unittest

from libraries import Paper, take_qualified, _parse_day, paper_payload, paper_from_payload
from date_resolver import DateResolver, fill_date, accepted_doi, title_key
from axis_live import (
    direct_ends, assemble_axis, disease_joins, relation_counts, choose_starts,
    drop_untraceable, traceable,
    outer_sentences, edge_kind, sentence_rows, overview_html,
)


class DateGate(unittest.TestCase):
    def record(self, **changes):
        row = {"title": "Test title", "doi": "10.1000/real", "pmid": "12345",
               "firstPublicationDate": "2019-04-03", "abstractText": "Original sentence"}
        row.update(changes)
        return {"resultList": {"result": [row]}}

    def paper(self, published=None, **changes):
        values = {"paper_id": "doi", "title": "Test title", "text": "some abstract",
                  "published": published, "source": "bohrium", "doi": "10.1000/real",
                  "source_date": {"retriever_date": "2019", "usable_day": ""}}
        values.update(changes)
        return Paper(**values)

    def test_year_is_not_a_day(self):
        self.assertIsNone(_parse_day("2019"))
        self.assertEqual(_parse_day("2019/04/03"), date(2019, 4, 3))
        self.assertIsNone(_parse_day("2025-09"))
        self.assertEqual(_parse_day("2025-09-08"), date(2025, 9, 8))

    def test_complete_then_apply_freeze(self):
        p = self.paper()
        resolver = DateResolver()
        resolver.search = lambda q: self.record()
        self.assertTrue(resolver.qualify(p, date(2020, 1, 1)))
        self.assertEqual(p.published, date(2019, 4, 3))
        p2 = self.paper()
        self.assertFalse(resolver.qualify(p2, date(2019, 1, 1)))

    def test_unidentified_and_ambiguous_are_rejected(self):
        resolver = DateResolver()
        resolver.search = lambda q: self.record(title="Another paper")
        self.assertFalse(resolver.qualify(self.paper(), date(2020, 1, 1)))
        resolver.search = lambda q: {"resultList": {"result": [
            {"title": "Test title", "doi": "10.1000/real", "firstPublicationDate": "2019-04-03"},
            {"title": "Test title", "doi": "10.1000/real", "firstPublicationDate": "2019-04-03"},
        ]}}
        self.assertFalse(resolver.qualify(self.paper(), date(2020, 1, 1)))
        resolver.search = lambda q: self.record(firstPublicationDate="2019")
        self.assertFalse(resolver.qualify(self.paper(), date(2020, 1, 1)))

    def test_doi_and_pmid_must_not_crossassign(self):
        resolver = DateResolver()
        resolver.search = lambda q: self.record(doi="10.1000/wrong")
        self.assertFalse(resolver.qualify(self.paper(), date(2020, 1, 1)))
        resolver.search = lambda q: self.record(pmid="999")
        self.assertFalse(resolver.qualify(self.paper(pmid="111"), date(2020, 1, 1)))
        with self.assertRaises(TypeError):
            fill_date(self.paper(), title="not the same")

    def test_take_qualified_logs_but_drops_bare_identifier(self):
        p = self.paper(paper_id="internal-only", doi="", pmid="")
        log = []
        p.reject_log = log
        unavailable = DateResolver(search=lambda q: (_ for _ in ()).throw(TimeoutError("offline")))
        self.assertEqual(take_qualified([p], as_of=date(2020, 1, 1), resolver=unavailable), [])
        self.assertEqual(log[0]["stage"], "date-qualification")

    def test_existing_day_does_not_search(self):
        resolver = DateResolver()
        resolver.search = lambda q: (_ for _ in ()).throw(AssertionError("network not needed"))
        self.assertTrue(resolver.qualify(self.paper(date(2019, 4, 3)), date(2020, 1, 1)))
        self.assertFalse(resolver.qualify(self.paper(date(2020, 4, 3)), date(2020, 1, 1)))

    def test_unique_title_retrieves_date_and_public_identifiers(self):
        publisher = None
        paper = self.paper(doi="", pmid="")
        resolver = DateResolver()
        resolver.search = lambda query: self.record() if query.startswith("TITLE:") else {}
        self.assertTrue(resolver.qualify(paper, date(2020, 1, 1)))
        self.assertEqual(paper.published, date(2019, 4, 3))
        self.assertEqual(paper.doi, "10.1000/real")
        self.assertEqual(paper.pmid, "12345")
        self.assertTrue(paper.date_provenance)
        self.assertEqual(paper.date_provenance["date_source"], "epmc:firstPublicationDate")
        self.assertIn('TITLE:"Test title"', paper.date_provenance["queries"])

    def test_late_completed_date_is_rejected_without_mutating_paper(self):
        paper = self.paper(published=None)
        original = (paper.doi, paper.pmid, dict(paper.source_date))
        resolver = DateResolver()
        resolver.search = lambda q: self.record(firstPublicationDate="2019-04-03")
        self.assertFalse(resolver.qualify(paper, date(2019, 1, 1)))
        self.assertIsNone(paper.published)
        self.assertIsNone(paper.date_provenance)
        self.assertEqual((paper.doi, paper.pmid, paper.source_date), original)
        self.assertEqual(resolver.events[-1]["reason"], "completed-date-after-freeze")

    def test_single_valid_public_identifier_allows_completion(self):
        for original, changes in (
            ({"doi": "", "pmid": "12345"}, {"doi": ""}),
            ({"doi": "", "pmid": "12345"}, {"doi": "10.1000/other"}),
            ({"pmid": "999"}, {"pmid": "999"}),
        ):
            resolver = DateResolver()
            resolver.search = lambda q, row=self.record(**changes): row
            paper = self.paper(**original)
            self.assertTrue(resolver.qualify(paper, date(2020, 1, 1)), original)

    def test_existing_identifiers_are_never_silently_rewritten(self):
        for field, record in (
            ("pmid", {"doi": "10.1000/wrong"}),
            ("doi", {"pmid": "999"}),
        ):
            resolver = DateResolver()
            resolver.search = lambda q, row=self.record(**record): row
            original = self.paper(**{field: "999" if field == "pmid" else "10.1000/other"})
            before = (original.doi, original.pmid)
            self.assertFalse(resolver.qualify(original, date(2020, 1, 1)))
            self.assertEqual((original.doi, original.pmid), before)

    def test_recovery_writes_original_date_and_trace(self):
        paper = self.paper(published=None)
        original = dict(paper.source_date)
        resolver = DateResolver()
        resolver.search = lambda q: self.record(firstPublicationDate="2020-04-03")
        self.assertFalse(resolver.qualify(paper, date(2020, 1, 1)))
        self.assertIsNone(paper.published)
        self.assertEqual(paper.source_date, original)
        self.assertIsNone(paper.date_provenance)

    def test_recovery_keeps_original_source_date_and_public_identifiers(self):
        paper = self.paper(doi="", pmid="")
        resolver = DateResolver(search=lambda query: self.record())
        self.assertTrue(resolver.qualify(paper, date(2020, 1, 1)))
        self.assertEqual(paper.date_provenance["original_date"], {"retriever_date": "2019", "usable_day": ""})
        self.assertEqual(paper.source_date, {"retriever_date": "2019", "usable_day": ""})
        restored = paper_from_payload(paper_payload(paper))
        self.assertEqual((restored.doi, restored.pmid), (paper.doi, paper.pmid))
        self.assertEqual(restored.source_date, paper.source_date)
        self.assertEqual(restored.date_provenance, paper.date_provenance)
        row = sentence_rows([restored], [], "target")
        self.assertEqual(row, [])
        for key in ("published", "doi", "pmid", "bohrium_id", "source_date", "date_provenance"):
            self.assertIn(key, paper_payload(paper))

    def test_legacy_replay_does_not_invent_date_completion(self):
        legacy = {"paper_id": "legacy", "title": "Test title", "text": "Sentence",
                  "published": None, "source": "bohrium", "doi": "10.1000/real"}
        restored = paper_from_payload(legacy)
        self.assertEqual(restored.source_date, {})
        self.assertIsNone(restored.date_provenance)
        resolver = DateResolver(search=lambda query: (_ for _ in ()).throw(TimeoutError("offline")))
        original = (restored.doi, restored.pmid, restored.published)
        self.assertFalse(resolver.qualify(restored, date(2020, 1, 1)))
        self.assertIn("date-lookup-unavailable", resolver.events[-1]["reason"])
        self.assertEqual((restored.doi, restored.pmid, restored.published), original)

    def test_title_query_escapes_embedded_quotes(self):
        paper = self.paper(title='Test "quoted" title', doi="", pmid="")
        queries = []

        def no_remote_record(query):
            queries.append(query)
            return {}

        resolver = DateResolver(search=no_remote_record)
        self.assertIsNone(resolver.candidate(paper).get("record"))
        self.assertEqual(queries, ['TITLE:"Test quoted title"'])

    def test_take_qualified_records_one_side_and_per_paper_rejection(self):
        batch = [self.paper(published=None), self.paper(doi="", pmid="")]
        resolver = DateResolver()
        resolver.search = lambda q: self.record() if q.startswith("TITLE:") else {}
        kept, excluded = take_qualified(batch, as_of=date(2020, 1, 1), side="target", resolver=resolver, audit={"total_retrieved": 2})
        self.assertEqual(len(kept), 1)
        self.assertEqual(excluded["side"], "target")
        self.assertEqual(excluded["total_retrieved"], 2)
        self.assertEqual(len(excluded["rejected_papers"]), 1)
        self.assertEqual([row["date_provenance"] for row in excluded["completed_papers"]], [batch[1].date_provenance])


class EvidenceRetention(unittest.TestCase):
    original = {"sentence": "Original sentence", "title": "Test title", "doi": "10.1000/real",
                "pmid": "12345", "date": "2019-04-03"}
    payload = {"target": [{"name": "activation", "evidence": original}],
               "disease": [{"name": "lesion", "evidence": original}]}

    def test_checkpoint_roundtrip_preserves_every_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "direct.json"
            path.write_text(json.dumps(self.payload), encoding="utf-8")
            target, disease = direct_ends(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(target[0]["sentence"], self.original)
        class NoPapers:
            def search_papers(self, *args, **kwargs):
                return []
        for row, anchor in zip([target[0], disease[0]], ["receptor", "disease name"]):
            row["evidence"] = outer_sentences(NoPapers(), anchor, row["name"], row["sentence"], date(2020, 1, 1))
        path_to_pathology = [{
            **target[0],
            "sentences": [self.original],
        }, {**disease[0], "sentences": [self.original]}]
        axis = assemble_axis("receptor", "disease name", path_to_pathology, disease)
        join = disease_joins([axis], "disease name", disease)[0]
        self.assertEqual(axis["hops"][0]["sentences"][0]["title"], "Test title")
        self.assertEqual(axis["hops"][1]["sentences"][0]["pmid"], "12345")
        self.assertEqual(join["sentences"][0]["title"], "Test title")
        self.assertEqual(join["sentences"][0]["doi"], "10.1000/real")
        self.assertEqual(join["sentences"][0]["pmid"], "12345")

    def test_model_cannot_invent_an_identifier_via_short_prompt(self):
        names = ["receptor", *["other" + str(n) for n in range(6)]]
        picked = [{"name": name, "sentence": {"sentence": "Text"}} for name in names]
        chosen = choose_starts(lambda q: "1", picked, target="receptor", disease="disease")
        self.assertEqual(chosen[0]["sentence"], {"sentence": "Text"})
        self.assertNotIn("evidence", chosen[0])

    def test_legacy_direct_row_is_dropped_not_fatal(self):
        audit = []
        target, disease = direct_ends(
            {"target": [
                {"name": "activation", "sentence": "only text"},
                {"name": "signalling", "evidence": self.original},
            ], "disease": self.payload["disease"]},
            audit,
        )
        self.assertEqual([row["name"] for row in target], ["signalling"])
        self.assertEqual(target[0]["sentence"], self.original)
        self.assertEqual(len(disease), 1)
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["side"], "target")
        self.assertEqual(audit[0]["name"], "activation")
        self.assertEqual(audit[0]["reason"], "legacy direct record stored text without its source")

    def test_one_untraceable_end_never_stops_the_other_ends(self):
        incomplete = {"sentence": "Original sentence", "title": "Test title"}
        audit = []
        rows = [
            {"name": "without identifier", "sentence": incomplete},
            {"name": "kept", "sentence": self.original},
        ]
        kept = drop_untraceable(rows, side="disease", audit=audit)
        self.assertEqual([row["name"] for row in kept], ["kept"])
        self.assertEqual(len(audit), 1)
        self.assertIn("DOI or PMID", audit[0]["reason"])

    def test_traceable_requires_sentence_title_and_one_public_identifier(self):
        self.assertTrue(traceable(self.original))
        self.assertTrue(traceable({"sentence": "s", "title": "t", "pmid": "1"}))
        self.assertFalse(traceable({"sentence": "s", "title": "t"}))
        self.assertFalse(traceable({"sentence": "s", "doi": "10.1/x"}))
        self.assertFalse(traceable({"title": "t", "doi": "10.1/x"}))
        self.assertFalse(traceable({"sentence": "s", "title": "t", "doi": "  "}))
        self.assertFalse(traceable(None))

    def test_mixed_evidence_is_explicit_on_each_edge(self):
        mixed = [{"relation": "related"}, {"relation": "co-occurrence"}]
        self.assertEqual(edge_kind(mixed), "related")
        self.assertEqual(edge_kind([{"relation": "related"}] * 2), "related")
        self.assertEqual(edge_kind([{"relation": "co-occurrence"}] * 5), "co-occurrence")
        self.assertEqual(edge_kind([{"relation": "related"}, {"relation": "denied"}]), "related")
        self.assertEqual(edge_kind([{"relation": "denied"}, {"relation": "other"}]), "")
        self.assertEqual(edge_kind([]), "")

    def test_one_node_keeps_three_independent_upstream_edges(self):
        # Same node reached by three different upstreams in three axes.
        upstream = {
            ("T cell differentiation", "B cell activation"): [{"relation": "co-occurrence"}] * 5,
            ("T cell activation", "B cell activation"): [{"relation": "related"}, {"relation": "related"}] + [{"relation": "co-occurrence"}] * 3,
            ("Cytokine production", "B cell activation"): [{"relation": "related"}] * 2 + [{"relation": "co-occurrence"}] * 3,
        }
        self.assertEqual([edge_kind(rows) for rows in upstream.values()],
                         ["co-occurrence", "related", "related"])
        self.assertEqual(sum(1 for rows in upstream.values() if "related" in [r["relation"] for r in rows]), 2)

    def test_three_disconnected_evidence_meanings(self):
        self.assertEqual(relation_counts([{"relation": "related"}, {"relation": "related"},
                                          {"relation": "co-occurrence"}])["related"], 2)
        self.assertEqual(relation_counts([{"relation": "co-occurrence"}] * 5)["related"], 0)


class LiveDate(unittest.TestCase):
    """A single exact bibliographic call. Network failure is rejected, not faked."""
    def test_live_same_title_completion(self):
        from libraries import _http_json
        from urllib.parse import urlencode
        paper = Paper("test", "IL-4 Preferentially Activates a Novel STAT6 Isoform in Mast Cells.",
                      "", None, "bohrium", "10.4049/jimmunol.162.5.2703")
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode(
            {"query": 'DOI:"10.4049/jimmunol.162.5.2703"', "format": "json", "resultType": "core", "pageSize": 1})
        data = _http_json(url)["resultList"]["result"][0]
        changed, _ = fill_date(paper, data, provider="epmc-live")
        self.assertTrue(changed)
        self.assertIsNotNone(paper.published)
        self.assertEqual(title_key(paper.title), title_key(data["title"]))
        self.assertNotEqual(paper.title, data["title"])  # The retriever's original title is preserved.
        self.assertEqual(paper.date_provenance["record"]["title"], data["title"])
        print(f"LIVE DOI: {paper.published.isoformat()} | {paper.doi} | PMID {paper.pmid}")

    def test_live_title_only_completion(self):
        paper = Paper("test", "IL-4 Preferentially Activates a Novel STAT6 Isoform in Mast Cells.",
                      "", None, "bohrium")
        resolver = DateResolver()
        self.assertTrue(resolver.qualify(paper, date(2020, 1, 1)))
        self.assertEqual(paper.doi, "10.4049/jimmunol.162.5.2703")
        self.assertTrue(paper.pmid)
        self.assertIsNotNone(paper.published)
        print(f"LIVE TITLE: {paper.published.isoformat()} | {paper.doi} | PMID {paper.pmid}")

if __name__ == "__main__":
    import sys
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DateGate)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceRetention))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if "--live" in sys.argv:
        live = unittest.defaultTestLoader.loadTestsFromTestCase(LiveDate)
        sys.exit(0 if unittest.TextTestRunner(verbosity=2).run(live).wasSuccessful() else 1)
