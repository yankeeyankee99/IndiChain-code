#!/usr/bin/env python3
"""Deterministic offline unit tests for IndiChain v3.4 Milestone M2 (chain/engine/retriever.py)."""
from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
from urllib.error import URLError

ROOT = Path(__file__).resolve().parent.parent
CHAIN_DIR = ROOT / "chain"
if str(CHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(CHAIN_DIR))

from libraries import Paper  # noqa: E402
from engine import retriever as ret_mod  # noqa: E402
from engine.retriever import (  # noqa: E402
    _COMPETING_CLASS_WORDS,
    paper_matches_disambiguated_target,
)


def _make_retriever(clients) -> ret_mod.LiteratureRetriever:
    with (
        mock.patch.object(ret_mod, "_ensure_bohrium_key"),
        mock.patch.object(ret_mod, "resolve_ncbi_api_key", return_value=""),
        mock.patch.dict(os.environ, {"BOHRIUM_API_KEY": ""}, clear=False),
    ):
        return ret_mod.LiteratureRetriever(clients=clients)


class TestHarvestOpeningPoolsOncologyAndStructuralSlice(unittest.TestCase):
    def test_non_oncology_exclusion_when_ge_20_and_retention_when_lt_20(self):
        class PoolClients:
            def __init__(self, n_clean: int):
                self.n_clean = n_clean
                self.pubmed_calls: list[tuple[str, int]] = []

            def search_papers(self, query, as_of=None, source="pubmed", keep=50):
                if source == "pubmed":
                    self.pubmed_calls.append((query, keep))
                if source != "pubmed":
                    return []
                if "NOT Review[pt]" in query and "PRTX" in query:
                    clean = [
                        Paper(
                            str(1000 + i),
                            f"Physiological PRTX study {i}",
                            f"PRTX cleaves substrate S{i} in normal mammalian epithelial tissue.",
                            date(2019, 1, 1),
                            "pubmed",
                            pmid=str(1000 + i),
                        )
                        for i in range(self.n_clean)
                    ]
                    onco = [
                        Paper(
                            "9001",
                            "Colorectal adenocarcinoma PRTX study",
                            "PRTX promotes HT-29 colorectal adenocarcinoma cell invasion.",
                            date(2019, 2, 1),
                            "pubmed",
                            pmid="9001",
                        ),
                        Paper(
                            "9002",
                            "Prostate Cancer-Associated PRTX",
                            "PRTX cleaves uPA in primary cultured cells.",
                            date(2019, 2, 2),
                            "pubmed",
                            pmid="9002",
                            journal="Oncogene",
                        ),
                        Paper(
                            "9003",
                            "PRTX in Glioblastoma and Seizures",
                            "PRTX promotes seizures in epilepsy associated with glioblastoma.",
                            date(2019, 2, 3),
                            "pubmed",
                            pmid="9003",
                        ),
                    ]
                    return [*onco, *clean]
                if "fibrosis[tiab]" in query:
                    return [
                        Paper(
                            "8001",
                            "Chronic remodeling in Epilepsy",
                            "Myofibroblast collagen remodeling drives chronic structural changes in epilepsy.",
                            date(2019, 3, 1),
                            "pubmed",
                            pmid="8001",
                        )
                    ]
                return []

        # Case 1: >= 20 non-oncology target sentences -> pure oncology papers excluded, structural slice included
        c_ge20 = PoolClients(n_clean=22)
        ret_ge20 = _make_retriever(c_ge20)
        pools_ge20 = ret_ge20.harvest_opening_pools(
            target="PRTX",
            target_forms=["PRTX"],
            disease="Epilepsy",
            disease_forms=["Epilepsy"],
            as_of=date(2020, 1, 1),
            disease_trees=["C10.228.140.490"],
        )
        pmids_ge20 = {r["pmid"] for r in pools_ge20["target_sentences"]}
        self.assertNotIn("9001", pmids_ge20)
        self.assertNotIn("9002", pmids_ge20)
        # Paper 9003 mentions the disease ("Epilepsy") so it is exempted at paper level
        self.assertIn("9003", pmids_ge20)
        self.assertGreaterEqual(len(pmids_ge20), 20)

        # Structural/chronic-pathology slice was queried with keep=35 and interleaved into disease_sentences
        struct_calls = [c for c in c_ge20.pubmed_calls if "fibrosis[tiab]" in c[0] and "mucociliary[tiab]" in c[0]]
        self.assertEqual(len(struct_calls), 1)
        self.assertEqual(struct_calls[0][1], 35)
        self.assertIn("8001", {r["pmid"] for r in pools_ge20["disease_sentences"]})

        # Case 2: < 20 non-oncology target sentences -> non-oncology first, pure oncology retained for downstream gate
        c_lt20 = PoolClients(n_clean=3)
        ret_lt20 = _make_retriever(c_lt20)
        pools_lt20 = ret_lt20.harvest_opening_pools(
            target="PRTX",
            target_forms=["PRTX"],
            disease="Epilepsy",
            disease_forms=["Epilepsy"],
            as_of=date(2020, 1, 1),
            disease_trees=["C10.228.140.490"],
        )
        ordered_pmids = [r["pmid"] for r in pools_lt20["target_sentences"]]
        self.assertIn("9001", ordered_pmids)
        self.assertIn("9002", ordered_pmids)
        # Non-oncology sentences must appear strictly ahead of pure oncology sentences
        max_non_onco_idx = max(ordered_pmids.index(p) for p in ("1000", "1001", "1002", "9003"))
        min_onco_idx = min(ordered_pmids.index(p) for p in ("9001", "9002"))
        self.assertLess(max_non_onco_idx, min_onco_idx)

        # Case 3: C04 oncology disease (or allow_oncology=True) preserves oncology papers even when >= 20 clean exist
        pools_c04 = ret_ge20.harvest_opening_pools(
            target="PRTX",
            target_forms=["PRTX"],
            disease="Prostatic Neoplasms",
            disease_forms=["Prostatic Neoplasms"],
            as_of=date(2020, 1, 1),
            disease_trees=["C04.588.945.440.770"],
        )
        pmids_c04 = {r["pmid"] for r in pools_c04["target_sentences"]}
        self.assertIn("9001", pmids_c04)
        self.assertIn("9002", pmids_c04)

        # Case 4: Empty disease_trees with allow_oncology=None defaults to True (backward compat)
        pools_compat = ret_ge20.harvest_opening_pools(
            target="PRTX",
            target_forms=["PRTX"],
            disease="Prostatic Neoplasms",
            disease_forms=["Prostatic Neoplasms"],
            as_of=date(2020, 1, 1),
            disease_trees=None,
        )
        self.assertIn("9001", {r["pmid"] for r in pools_compat["target_sentences"]})


class TestSearchEdgeSentencesOncologyAndCacheIsolation(unittest.TestCase):
    def test_allow_oncology_cache_isolation_and_pubmed_non_onco_supplement(self):
        class EdgeClients:
            def __init__(self):
                self.queries: list[tuple[str, str, int]] = []

            def search_papers(self, query, as_of=None, source="pubmed", keep=50):
                self.queries.append((source, query, keep))
                if source != "pubmed":
                    return []
                if "NOT (cancer[tiab] OR tumor[tiab]" in query:
                    return [
                        Paper(
                            "5003",
                            "Normal physiology of ENZY",
                            "ENZY activates MEDX in primary cortical neurons.",
                            date(2018, 5, 1),
                            "pubmed",
                            pmid="5003",
                        ),
                        Paper(
                            "5004",
                            "Benign adenoma versus invasive carcinoma",
                            "ENZY modulates MEDX signaling in benign pituitary adenoma tissue.",
                            date(2018, 6, 1),
                            "pubmed",
                            pmid="5004",
                        ),
                    ]
                return [
                    Paper(
                        "5001",
                        "Prostate Cancer-Associated ENZY",
                        "ENZY activates MEDX in HT-29 colorectal adenocarcinoma cells.",
                        date(2018, 1, 1),
                        "pubmed",
                        pmid="5001",
                    ),
                    Paper(
                        "5002",
                        "Metastatic carcinoma signaling",
                        "ENZY activates MEDX during xenograft tumor growth.",
                        date(2018, 2, 1),
                        "pubmed",
                        pmid="5002",
                        journal="Cancer Res",
                    ),
                    Paper(
                        "5005",
                        "Inflammatory cascade",
                        "ENZY activates MEDX via tumor necrosis factor signaling.",
                        date(2018, 3, 1),
                        "pubmed",
                        pmid="5005",
                    ),
                ]

        clients = EdgeClients()
        ret = _make_retriever(clients)

        # First call with allow_oncology=True -> populates cache under allow_oncology=True
        res_onco = ret.search_edge_sentences(
            ["ENZY"],
            ["MEDX"],
            date(2020, 1, 1),
            allow_oncology=True,
        )
        self.assertEqual([r["pmid"] for r in res_onco], ["5001", "5002", "5005"])
        self.assertFalse(any("NOT (cancer[tiab]" in q for _, q, _ in clients.queries))
        self.assertEqual(ret.stats["pair_cache_hits"], 0)

        # Second call with allow_oncology=False -> MUST NOT collide with allow_oncology=True cache entry!
        # Has 1 non-oncology hit ("5005" TNF is exempt) and 2 oncology hits ("5001", "5002") -> triggers NOT (...) supplement!
        res_non_onco = ret.search_edge_sentences(
            ["ENZY"],
            ["MEDX"],
            date(2020, 1, 1),
            allow_oncology=False,
        )
        self.assertEqual(ret.stats["pair_cache_hits"], 0)
        supp_calls = [q for src, q, k in clients.queries if src == "pubmed" and "NOT (cancer[tiab]" in q and k == 25]
        self.assertEqual(len(supp_calls), 1)
        self.assertIn("OR tumour[tiab] OR carcinoma[tiab] OR adenocarcinoma[tiab])", supp_calls[0])

        # Non-oncology sentences (5005, 5003, 5004 benign/diff) must precede oncology sentences (5001, 5002)
        non_onco_pmids = [r["pmid"] for r in res_non_onco]
        self.assertEqual(set(non_onco_pmids[:3]), {"5003", "5004", "5005"})
        self.assertEqual(set(non_onco_pmids[3:]), {"5001", "5002"})

        # Repeating allow_oncology=False hits the cache without firing extra queries
        n_q_before = len(clients.queries)
        res_cached = ret.search_edge_sentences(
            ["ENZY"],
            ["MEDX"],
            date(2020, 1, 1),
            allow_oncology=False,
        )
        self.assertEqual(ret.stats["pair_cache_hits"], 1)
        self.assertEqual(len(clients.queries), n_q_before)
        self.assertEqual([r["pmid"] for r in res_cached], non_onco_pmids)

    def test_no_non_onco_supplement_when_at_least_3_non_onco_hits(self):
        class CleanClients:
            def __init__(self):
                self.queries: list[str] = []

            def search_papers(self, query, as_of=None, source="pubmed", keep=50):
                self.queries.append(query)
                if source != "pubmed":
                    return []
                return [
                    Paper("6001", "Cancer", "ENZY activates MEDX in adenocarcinoma.", date(2018, 1, 1), "pubmed", pmid="6001"),
                    Paper("6002", "Brain 1", "ENZY activates MEDX in cortical neurons.", date(2018, 1, 2), "pubmed", pmid="6002"),
                    Paper("6003", "Brain 2", "ENZY activates MEDX in hippocampal synapses.", date(2018, 1, 3), "pubmed", pmid="6003"),
                    Paper("6004", "Brain 3", "ENZY activates MEDX in astrocytes.", date(2018, 1, 4), "pubmed", pmid="6004"),
                ]

        clients = CleanClients()
        ret = _make_retriever(clients)
        res = ret.search_edge_sentences(["ENZY"], ["MEDX"], date(2020, 1, 1), allow_oncology=False)
        self.assertFalse(any("NOT (cancer[tiab]" in q for q in clients.queries))
        self.assertEqual([r["pmid"] for r in res], ["6002", "6003", "6004", "6001"])


class TestShortSymbolCaseGuardAndCompetingClassWords(unittest.TestCase):
    def test_universal_short_symbol_case_guard_when_disambiguated(self):
        class DisambigClients:
            def mesh_preferred_name(self, mesh_id):
                return "Joint Inflammation"

            def mesh_entry_terms(self, mesh_id):
                return ["Joint Inflammation"]

            def mesh_trees(self, mesh_id):
                return ["C05.550"]

            def uniprot(self, target):
                if target == "XYZ":
                    return {"name": "Xyloglucan zeta", "aliases": [], "uniprot_id": "Q9XYZ1"}
                return {"name": "Alpha beta channel", "aliases": [], "uniprot_id": "Q9ABC1"}

            def pubmed_hit_count(self, clause, as_of):
                if '"XYZ"[tiab]' in clause and "Xyloglucan zeta" not in clause:
                    return 30_000
                if '"Xyloglucan zeta"[tiab]' in clause:
                    return 800
                if '"ABC"[tiab]' in clause:
                    return 600
                return 300

            def search_papers(self, query, as_of=None, source="pubmed", keep=50):
                if "XYZ" in query or "Xyloglucan zeta" in query:
                    return [
                        # Sentence 1 attests Xyloglucan zeta so paper passes paper_matches_disambiguated_target,
                        # while Sentence 2 uses mixed-case homonym "Xyz-mediated" -> MUST be rejected!
                        Paper(
                            "7001",
                            "Mixed-case homonym study",
                            "Xyloglucan zeta is localized in cilia. Xyz-mediated actin contraction drives joint inflammation.",
                            date(2019, 1, 1),
                            "pubmed",
                            pmid="7001",
                        ),
                        # ALL-CAPS XYZ in linking sentence -> MUST be accepted
                        Paper(
                            "7002",
                            "True XYZ study",
                            "Xyloglucan zeta regulates transport. XYZ-mediated signaling drives joint inflammation.",
                            date(2019, 1, 2),
                            "pubmed",
                            pmid="7002",
                        ),
                        # Long official name in linking sentence -> MUST be accepted
                        Paper(
                            "7003",
                            "Full name XYZ study",
                            "Xyloglucan zeta-mediated signaling drives joint inflammation.",
                            date(2019, 1, 3),
                            "pubmed",
                            pmid="7003",
                        ),
                    ]
                return [
                    Paper(
                        "7004",
                        "Non-disambiguated ABC study",
                        "Mouse Abc-mediated transport drives joint inflammation.",
                        date(2019, 1, 4),
                        "pubmed",
                        pmid="7004",
                    )
                ]

        class EmptyLLM:
            def ask_json(self, prompt, thinking=False):
                return {"target_aliases": [], "disease_aliases": []}

        ret = _make_retriever(DisambigClients())
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
        ):
            lex_xyz = ret.resolve_pair_lexicon(EmptyLLM(), "XYZ", "D000001")
            lex_abc = ret.resolve_pair_lexicon(EmptyLLM(), "ABC", "D000001")

        self.assertTrue(lex_xyz["target_disambig_terms"])
        self.assertEqual(lex_abc["target_disambig_terms"], [])

        xyz_sents = ret.search_edge_sentences(lex_xyz["target_forms"], lex_xyz["disease_forms"], date(2020, 1, 1))
        self.assertEqual({r["pmid"] for r in xyz_sents}, {"7002", "7003"})

        # Non-disambiguated target remains case-insensitive
        abc_sents = ret.search_edge_sentences(lex_abc["target_forms"], lex_abc["disease_forms"], date(2020, 1, 1))
        self.assertEqual({r["pmid"] for r in abc_sents}, {"7004"})

        # Mixed-case short target (e.g. "Rho") still emits uppercase strict symbol when disambiguated
        self.assertEqual(
            ret_mod.LiteratureRetriever._strict_symbols_for(
                ["Rho", "Rhodopsin"],
                {"target": "Rho", "disambig_terms": ["Rhodopsin"]},
            ),
            ("RHO",),
        )
        self.assertEqual(
            ret_mod.LiteratureRetriever._strict_symbols_for(
                ["Rho", "Rhodopsin"],
                {"target": "Rho", "disambig_terms": []},
            ),
            (),
        )

    def test_competing_class_words_universal_homolog_ortholog_only(self):
        for required in ("homolog", "homologue", "ortholog"):
            self.assertIn(required, _COMPETING_CLASS_WORDS)
        for forbidden in ("rho", "rac1", "cdc42", "actomyosin", "kinase", "associated"):
            self.assertNotIn(forbidden, _COMPETING_CLASS_WORDS)

        disambig = ["Xyloglucan zeta"]
        facets = ["ciliary"]
        for bad_title, bad_txt in [
            ("XYZ homolog", "An XYZ homolog regulates cell shape."),
            ("Homolog of XYZ", "The yeast homolog of XYZ rescues growth."),
            ("XYZ homologue", "Characterization of an XYZ homologue in flies."),
            ("Ortholog of XYZ", "The zebrafish ortholog of XYZ is expressed early."),
        ]:
            with self.subTest(rejected=bad_title):
                p = Paper("801", bad_title, bad_txt, date(2018, 1, 1), "pubmed", pmid="801")
                self.assertFalse(paper_matches_disambiguated_target(p, "XYZ", disambig, facets))

        p_ok = Paper("802", "XYZ mutation", "Loss of XYZ impairs ciliary function.", date(2018, 1, 1), "pubmed", pmid="802")
        self.assertTrue(paper_matches_disambiguated_target(p_ok, "XYZ", disambig, facets))


class TestResolvePairLexiconTransientMeshErrors(unittest.TestCase):
    def test_resolve_pair_lexicon_survives_mesh_urlerror_retry_and_fallback(self):
        class FlakyMeshClients:
            def __init__(self, *, fail_always: bool):
                self.fail_always = fail_always
                self.pref_calls = 0

            def mesh_preferred_name(self, mesh_id):
                self.pref_calls += 1
                if self.fail_always or self.pref_calls == 1:
                    raise URLError("RemoteDisconnected('Remote end closed connection without response')")
                return "Friedreich Ataxia"

            def mesh_entry_terms(self, mesh_id):
                if self.fail_always:
                    raise URLError("transient")
                return ["Friedreich Ataxia", "FA"]

            def mesh_trees(self, mesh_id):
                if self.fail_always:
                    raise URLError("transient")
                return ["C10.228.140"]

            def uniprot(self, target):
                return {"name": "Nuclear factor erythroid 2-related factor 2", "aliases": ["NRF2"], "uniprot_id": "Q16236"}

            def pubmed_hit_count(self, clause, as_of):
                return 500

        class EmptyLLM:
            def ask_json(self, prompt, thinking=False):
                return {"target_aliases": [], "disease_aliases": []}

        # 1. Transient failure on first mesh_preferred_name call recovers on retry
        c_retry = FlakyMeshClients(fail_always=False)
        ret_retry = _make_retriever(c_retry)
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
            mock.patch.object(ret_mod.time, "sleep") as m_sleep,
        ):
            lex_retry = ret_retry.resolve_pair_lexicon(EmptyLLM(), "NFE2L2", "D005621")
        self.assertEqual(c_retry.pref_calls, 2)
        m_sleep.assert_any_call(0.5)
        self.assertEqual(lex_retry["disease"], "Friedreich Ataxia")
        self.assertEqual(lex_retry["disease_trees"], ["C10.228.140"])

        # 2. Persistent URLError across all MeSH calls falls back cleanly to mesh_id without crashing
        c_down = FlakyMeshClients(fail_always=True)
        ret_down = _make_retriever(c_down)
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
            mock.patch.object(ret_mod.time, "sleep"),
        ):
            lex_down = ret_down.resolve_pair_lexicon(EmptyLLM(), "NFE2L2", "D005621")
        self.assertEqual(c_down.pref_calls, 2)
        self.assertEqual(lex_down["disease"], "D005621")
        self.assertEqual(lex_down["disease_trees"], [])
        self.assertIn("NFE2L2", lex_down["target_forms"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
