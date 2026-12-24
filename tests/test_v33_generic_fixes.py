#!/usr/bin/env python3
"""Deterministic offline unit tests for M3 v3.3 generic engine fixes.

Covers:
1. chain/engine/retriever.py: LiteratureRetriever.verify_papers_against_public_sources
   (PubMed XML + EPMC DOI fallback, pre-cutoff enforcement, unverified drop, _search_bohrium hook).
2. chain/engine/ontology.py: cardiac_myocardium organ barrier (C14) in check_anatomical_organ_mismatch.
3. chain/engine/gates.py: overactivation/overactivity/hyperactivation/hyperactivity echo modifiers.
4. chain/engine/dag.py: annotate_axes_and_build_risk_card exploratory_non_causal_chains & CAUTION_CONTESTED calibration.
"""
from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
CHAIN_DIR = ROOT / "chain"
if str(CHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(CHAIN_DIR))

from libraries import Paper  # noqa: E402
from engine import retriever as ret_mod  # noqa: E402
from engine.ontology import check_anatomical_organ_mismatch  # noqa: E402
from engine.gates import is_endpoint_echo_node  # noqa: E402
from engine.dag import annotate_axes_and_build_risk_card  # noqa: E402


def _make_retriever(clients) -> ret_mod.LiteratureRetriever:
    with (
        mock.patch.object(ret_mod, "_ensure_bohrium_key"),
        mock.patch.object(ret_mod, "resolve_ncbi_api_key", return_value=""),
        mock.patch.dict(os.environ, {"BOHRIUM_API_KEY": "test-bh-key"}, clear=False),
    ):
        return ret_mod.LiteratureRetriever(clients=clients)


def _make_axis(*, strict_causal: bool = True, contested: bool = False, human: bool = True) -> dict:
    lvl = "Human/Clinical" if human else "Animal/In Vivo"
    sents = [
        {
            "sentence": "X promotes Y.",
            "pmid": "10000001",
            "date": "2019-01-01",
            "relation": "related" if (strict_causal or contested) else "co_occurs",
            "sub_relation": "causal_promotes" if (strict_causal or contested) else "associative",
            "study_level": lvl,
        }
    ]
    if contested:
        sents.append(
            {
                "sentence": "X does not promote Y.",
                "pmid": "10000002",
                "date": "2019-02-01",
                "relation": "denied",
                "sub_relation": "",
                "study_level": lvl,
            }
        )
    return {
        "axis": "T -> M -> D",
        "hops": [
            {"left": "T", "right": "M", "sentences": sents, "contested": contested},
            {"left": "M", "right": "D", "sentences": [dict(sents[0])]},
        ],
    }


class TestRetrieverPublicSourceVerification(unittest.TestCase):
    def test_verify_papers_against_public_sources_pubmed_epmc_and_drop(self):
        class FakeClients:
            def __init__(self):
                self.pubmed_chunks: list[list[str]] = []
                self.epmc_queries: list[tuple[str, object, int]] = []

            def _pubmed_fetch_records(self, pmids: list[str]):
                self.pubmed_chunks.append(list(pmids))
                abs_map = {}
                meta_map = {}
                if "1001" in pmids:
                    abs_map["1001"] = "Authoritative PubMed XML abstract for 1001."
                    meta_map["1001"] = {"journal": "Nature Med"}
                if "3003" in pmids:
                    abs_map["3003"] = "Authoritative PubMed XML abstract for 3003 via EPMC PMID."
                    meta_map["3003"] = {"journal": "Science"}
                return abs_map, meta_map

            def _epmc(self, query: str, as_of=None, *, keep: int = 50):
                self.epmc_queries.append((query, as_of, keep))
                if "10.1000/EPMC-OK" in query:
                    return [
                        Paper(
                            paper_id="2002",
                            title="EPMC Authoritative Title",
                            text="Authoritative EPMC abstract for 10.1000/EPMC-OK.",
                            published=date(2019, 6, 15),
                            source="epmc",
                            doi="10.1000/EPMC-OK",
                            pmid="2002",
                            journal="J Clin Invest",
                        )
                    ]
                if "10.1000/EPMC-NOABS-WITH-PMID" in query:
                    return [
                        Paper(
                            paper_id="3003",
                            title="EPMC Stub",
                            text="",
                            published=date(2019, 4, 1),
                            source="epmc",
                            doi="10.1000/EPMC-NOABS-WITH-PMID",
                            pmid="3003",
                        )
                    ]
                if "10.1000/POST-CUTOFF" in query:
                    return [
                        Paper(
                            paper_id="4004",
                            title="Future Paper",
                            text="Post-cutoff EPMC abstract.",
                            published=date(2021, 3, 1),
                            source="epmc",
                            doi="10.1000/POST-CUTOFF",
                            pmid="4004",
                        )
                    ]
                return []

        clients = FakeClients()
        ret = _make_retriever(clients)
        cutoff = date(2020, 1, 1)

        inputs = [
            # Non-Bohrium paper passes through untouched
            Paper("9001", "Non-BH", "Original non-BH text.", date(2018, 1, 1), "pubmed", pmid="9001"),
            # Bohrium paper verified via PubMed XML
            Paper("bh1", "BH PubMed", "Crawled noisy snippet 1.", date(2019, 1, 1), "bohrium", pmid="1001", bohrium_id="bh-1"),
            # Bohrium DOI-only paper verified via EPMC DOI lookup + PMID backfill
            Paper("bh2", "BH EPMC", "Crawled noisy snippet 2.", date(2019, 6, 15), "bohrium", doi="10.1000/EPMC-OK", bohrium_id="bh-2"),
            # Bohrium DOI paper where EPMC has empty text but resolves PMID -> secondary PubMed XML hit
            Paper("bh3", "BH EPMC->PM", "Crawled noisy snippet 3.", date(2019, 4, 1), "bohrium", doi="10.1000/EPMC-NOABS-WITH-PMID", bohrium_id="bh-3"),
            # Bohrium paper whose EPMC published date exceeds as_of -> dropped
            Paper("bh4", "BH Future", "Crawled snippet 4.", date(2019, 12, 1), "bohrium", doi="10.1000/POST-CUTOFF", bohrium_id="bh-4"),
            # Bohrium paper with no public abstract anywhere -> dropped
            Paper("bh5", "BH Unindexed", "Crawled snippet 5.", date(2019, 5, 1), "bohrium", doi="10.1000/MISSING", bohrium_id="bh-5"),
        ]

        out = ret.verify_papers_against_public_sources(inputs, as_of=cutoff)
        self.assertEqual(len(out), 4)

        by_bh = {p.bohrium_id: p for p in out}
        self.assertEqual(out[0].text, "Original non-BH text.")
        self.assertEqual(out[0].source, "pubmed")

        self.assertEqual(by_bh["bh-1"].source, "pubmed")
        self.assertEqual(by_bh["bh-1"].text, "Authoritative PubMed XML abstract for 1001.")
        self.assertEqual(by_bh["bh-1"].journal, "Nature Med")

        self.assertEqual(by_bh["bh-2"].source, "epmc")
        self.assertEqual(by_bh["bh-2"].pmid, "2002")
        self.assertEqual(by_bh["bh-2"].text, "Authoritative EPMC abstract for 10.1000/EPMC-OK.")

        self.assertEqual(by_bh["bh-3"].source, "pubmed")
        self.assertEqual(by_bh["bh-3"].pmid, "3003")
        self.assertEqual(by_bh["bh-3"].text, "Authoritative PubMed XML abstract for 3003 via EPMC PMID.")

        self.assertEqual(ret.stats["bohrium_verified_public"], 3)
        self.assertEqual(ret.stats["bohrium_dropped_unverified"], 2)
        for q, epmc_as_of, keep in clients.epmc_queries:
            self.assertTrue(q.startswith('DOI:"'))
            self.assertIsNone(epmc_as_of)
            self.assertEqual(keep, 1)

    def test_fetch_pubmed_records_batch_falls_back_to_pubmed_abstracts(self):
        class AbsOnlyClients:
            def _pubmed_abstracts(self, pmids: list[str]) -> dict[str, str]:
                return {pid: f"Abs {pid}" for pid in pmids}

        ret = _make_retriever(AbsOnlyClients())
        abs_map, meta_map = ret._fetch_pubmed_records_batch(["1234", "1234", "bad", "5678"])
        self.assertEqual(abs_map, {"1234": "Abs 1234", "5678": "Abs 5678"})
        self.assertEqual(meta_map, {})

    def test_search_bohrium_invokes_public_verification(self):
        class SearchClients:
            def _bohrium(self, question: str, *, as_of=None, keep: int = 50, words=()):
                return [
                    Paper("bh-ok", "OK", "Snippet", date(2019, 1, 1), "bohrium", pmid="111", bohrium_id="bh-ok"),
                    Paper("bh-bad", "Bad", "Snippet", date(2019, 1, 1), "bohrium", pmid="222", bohrium_id="bh-bad"),
                ]

            def _pubmed_fetch_records(self, pmids: list[str]):
                return {"111": "Verified PubMed abstract."}, {"111": {"journal": "Cell"}}

        ret = _make_retriever(SearchClients())
        with mock.patch.dict(os.environ, {"BOHRIUM_API_KEY": "test-bh-key"}, clear=False):
            got = ret._search_bohrium("TP53 asthma", ["TP53", "asthma"], date(2020, 1, 1), 10)
        self.assertEqual(ret.stats["bohrium_queries"], 1)
        self.assertEqual([p.pmid for p in got], ["111"])
        self.assertEqual(got[0].text, "Verified PubMed abstract.")
        self.assertEqual(ret.stats["bohrium_verified_public"], 1)
        self.assertEqual(ret.stats["bohrium_dropped_unverified"], 1)


class TestCardiacMyocardiumOrganBarrier(unittest.TestCase):
    def test_cardiac_myocardium_barrier_rules(self):
        cases = [
            # (label, node_name, dest_mesh, dest_trees, disease_forms, expect_blocked)
            ("cardiomyocyte_blocked_on_pain", "Ventricular cardiomyocyte apoptosis", "D010149", ["C23.888.592.612"], ["Postoperative Pain"], True),
            ("myocardial_blocked_on_asthma", "Myocardial fibrosis", "D001249", ["C08.127.108"], ["Asthma"], True),
            ("atrial_myocyte_blocked_on_c23", "Atrial myocyte hypertrophy", "D010149", ["C23.888.592.612"], ["Pain"], True),
            ("purkinje_blocked_on_c08", "Purkinje fiber conduction delay", "D001249", ["C08.127.108"], ["Asthma"], True),
            ("cardiomyocyte_allowed_on_c14", "Ventricular cardiomyocyte apoptosis", "D006333", ["C14.280.434"], ["Heart Failure"], False),
            ("systemic_vascular_allowed_on_c23", "Vascular endothelial nitric oxide", "D010149", ["C23.888.592.612"], ["Postoperative Pain"], False),
            ("renal_allowed_on_c23", "Renal tubular reabsorption", "D010149", ["C23.888.592.612"], ["Postoperative Pain"], False),
            ("endpoint_exempt_when_in_disease_name", "Myocardial remodeling", "D010149", ["C23.888.592.612"], ["Myocardial injury"], False),
        ]
        for label, node_name, mesh, trees, d_forms, expect_blocked in cases:
            with self.subTest(case=label):
                res = check_anatomical_organ_mismatch(
                    node_name,
                    mesh,
                    trees,
                    target_forms=["SCN10A"],
                    disease_forms=d_forms,
                )
                if expect_blocked:
                    self.assertTrue(res.startswith("organ_mismatch:cardiac_myocardium"), f"Expected block, got {res!r}")
                else:
                    self.assertEqual(res, "")


class TestGatesFeedbackEchoModifiers(unittest.TestCase):
    def test_echo_modifiers_block_target_feedback_echoes(self):
        t_forms = ["BTK", "Bruton tyrosine kinase", "SYK"]
        d_forms = ["Systemic Lupus Erythematosus", "lupus"]

        blocked_nodes = [
            "B cell BTK overactivity",
            "BTK overactivation",
            "Macrophage SYK hyperactivation",
            "Neutrophil BTK hyperactivity",
        ]
        for node in blocked_nodes:
            with self.subTest(blocked=node):
                self.assertTrue(is_endpoint_echo_node(node, t_forms, d_forms, depth=2))

        allowed_nodes = [
            "NF-kappaB pathway activation",
            "TLR7 signaling cascade",
            "B cell receptor calcium flux",
        ]
        for node in allowed_nodes:
            with self.subTest(allowed=node):
                self.assertFalse(is_endpoint_echo_node(node, t_forms, d_forms, depth=2))


class TestDagRiskCardEpistemicCalibration(unittest.TestCase):
    def test_exploratory_non_causal_chains_and_caution_contested_thresholds(self):
        # 1. 1 clean human-backed strict causal + 2 exploratory (<3, and 1 >= max(1, 3//2)) -> HIGH_CONSENSUS
        axes_1 = [_make_axis(strict_causal=True, human=True)] + [_make_axis(strict_causal=False, human=True) for _ in range(2)]
        card_1 = annotate_axes_and_build_risk_card(axes_1, target="FCGRT", disease="CIDP")
        self.assertEqual(card_1["exploratory_non_causal_chains"], 2)
        self.assertEqual(card_1["confidence_tier"], "HIGH_CONSENSUS")

        # 2. >=3 exploratory non-causal chains (even with 3 clean strict, 0 contested) -> CAUTION_CONTESTED
        axes_2 = [_make_axis(strict_causal=True, human=True) for _ in range(3)] + [
            _make_axis(strict_causal=False, human=True) for _ in range(3)
        ]
        card_2 = annotate_axes_and_build_risk_card(axes_2, target="BTK", disease="SLE")
        self.assertEqual(card_2["exploratory_non_causal_chains"], 3)
        self.assertEqual(card_2["confidence_tier"], "CAUTION_CONTESTED")

        # 3. Minority clean strict chains (2 clean < 8 // 2 = 4) -> CAUTION_CONTESTED
        axes_3 = [_make_axis(strict_causal=True, human=True) for _ in range(2)] + [
            _make_axis(strict_causal=False, human=True) for _ in range(6)
        ]
        card_3 = annotate_axes_and_build_risk_card(axes_3, target="BTK", disease="SLE")
        self.assertEqual(card_3["exploratory_non_causal_chains"], 6)
        self.assertEqual(card_3["confidence_tier"], "CAUTION_CONTESTED")

        # 4. contested_hops_total >= 2 -> CAUTION_CONTESTED
        axes_4 = [_make_axis(strict_causal=True, human=True) for _ in range(4)] + [
            _make_axis(strict_causal=False, contested=True, human=True) for _ in range(2)
        ]
        card_4 = annotate_axes_and_build_risk_card(axes_4, target="IL17A", disease="Crohn Disease")
        self.assertEqual(card_4["contested_hops_total"], 2)
        self.assertEqual(card_4["confidence_tier"], "CAUTION_CONTESTED")

        # 5. Zero clean strict causal chains -> INSUFFICIENT
        axes_5 = [_make_axis(strict_causal=False, human=True) for _ in range(2)]
        card_5 = annotate_axes_and_build_risk_card(axes_5, target="NULL", disease="Asthma")
        self.assertEqual(card_5["clean_strict_causal_chains"], 0)
        self.assertEqual(card_5["exploratory_non_causal_chains"], 2)
        self.assertEqual(card_5["confidence_tier"], "INSUFFICIENT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
