#!/usr/bin/env python3
"""Deterministic offline unit tests for Wave 2 generic engine fixes (v3.3 fix1).

Covers:
1. chain/engine/retriever.py:
   - resolve_pair_lexicon guard against non-dict JSON (e.g. list) from LLM.
   - Empirical short-symbol homonym disambiguation (RHO/Rhodopsin vs Rho GTPase) in
     resolve_pair_lexicon, build_pubmed_concept_clause, build_epmc_concept_clause,
     harvest_opening_pools, search_edge_sentences, get_pair_co_count, and
     paper_matches_disambiguated_target.
2. chain/engine/gates.py:
   - is_valid_synonym_form & compile_all_stem_groups blocking bare cellular-glue collapses
     while preserving specific metabolite trimming (mitochondrial 5-aminolevulinic acid synthesis).
   - passes_paper_gate rejecting botanical/plant abstracts lacking mammalian/clinical anchors.
3. chain/engine/ontology.py:
   - Expanded cardiac_myocardium (C14) & cochlear_dental_matrix (C07/C09) organ barriers.
4. chain/engine/dag.py:
   - Expanded _CANONICAL_GLUE_PHRASES, classify_node_quadrant 100k+ zero-co Q4 rule,
     glue_bridge_only tagging & non-strict-causal handling in extract_ranked_axes /
     annotate_axes_and_build_risk_card, and 6-start anchor allowance in _extract_opening_anchors.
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
from engine.retriever import (  # noqa: E402
    build_epmc_concept_clause,
    build_pubmed_concept_clause,
    paper_matches_disambiguated_target,
)
from engine.gates import (  # noqa: E402
    compile_all_stem_groups,
    entity_in_sentence,
    expand_forms,
    is_valid_synonym_form,
    passes_paper_gate,
)
from engine.ontology import check_anatomical_organ_mismatch  # noqa: E402
from engine.dag import (  # noqa: E402
    EvidenceDAG,
    _extract_opening_anchors,
    _propose_next_branches,
    _verify_candidate_edges_batch,
    annotate_axes_and_build_risk_card,
    classify_node_quadrant,
    extract_ranked_axes,
)


def _make_retriever(clients) -> ret_mod.LiteratureRetriever:
    with (
        mock.patch.object(ret_mod, "_ensure_bohrium_key"),
        mock.patch.object(ret_mod, "resolve_ncbi_api_key", return_value=""),
        mock.patch.dict(os.environ, {"BOHRIUM_API_KEY": "test-bh-key"}, clear=False),
    ):
        return ret_mod.LiteratureRetriever(clients=clients)


class TestRetrieverLexiconAndHomonymDisambiguation(unittest.TestCase):
    def test_resolve_pair_lexicon_handles_json_list_without_crashing(self):
        class StubClients:
            def mesh_preferred_name(self, mesh_id):
                return "Retinitis Pigmentosa"

            def mesh_entry_terms(self, mesh_id):
                return ["Retinitis Pigmentosa", "RP"]

            def mesh_trees(self, mesh_id):
                return ["C11.768.585"]

            def uniprot(self, target):
                return {"name": "Rhodopsin", "aliases": ["Opsin-2"], "uniprot_id": "P08100"}

            def pubmed_hit_count(self, clause, as_of):
                return 1000

        class ListReturningLLM:
            def ask_json(self, prompt, thinking=False):
                return ["Rhodopsin", "RP"]

        ret = _make_retriever(StubClients())
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
        ):
            lex = ret.resolve_pair_lexicon(ListReturningLLM(), "RHO", "D012174")
        self.assertEqual(lex["target"], "RHO")
        self.assertEqual(lex["disease"], "Retinitis Pigmentosa")
        self.assertIn("Rhodopsin", lex["target_forms"])

    def test_short_symbol_homonym_disambiguation_end_to_end(self):
        class HomonymClients:
            def __init__(self):
                self.hit_queries: list[str] = []
                self.search_queries: list[tuple[str, str]] = []
                self.bohrium_calls: list[tuple[str, list[str]]] = []

            def mesh_preferred_name(self, mesh_id):
                return "Retinitis Pigmentosa"

            def mesh_entry_terms(self, mesh_id):
                return ["Retinitis Pigmentosa"]

            def mesh_trees(self, mesh_id):
                return ["C11.768.585"]

            def pubmed_hit_count(self, clause, as_of):
                self.hit_queries.append(clause)
                if '"RHO"[tiab]' in clause and "Rhodopsin" not in clause:
                    return 48_000
                if '"Rhodopsin"[tiab]' in clause and '"RHO"[tiab]' not in clause:
                    return 11_000
                return 250

            def search_papers(self, query, as_of=None, source="pubmed", keep=50):
                self.search_queries.append((source, query))
                p_gtpase_mixed = Paper(
                    "1001",
                    "Rho GTPase regulates actin remodeling.",
                    "Activation of Rho signaling promotes retinitis pigmentosa stress fiber formation.",
                    date(2015, 1, 1),
                    source,
                    "10.1000/rho1",
                    "1001",
                )
                p_gtpase_caps = Paper(
                    "1002",
                    "RHO GTPase activation in fibrosis.",
                    "RHO GTPase signaling promotes retinitis pigmentosa progression.",
                    date(2015, 2, 1),
                    source,
                    "10.1000/rho2",
                    "1002",
                )
                p_rhodopsin_ok = Paper(
                    "1003",
                    "RHO misfolding in retinal degeneration.",
                    "Mutant RHO (rhodopsin) misfolding drives retinitis pigmentosa photoreceptor apoptosis.",
                    date(2015, 3, 1),
                    source,
                    "10.1000/rho3",
                    "1003",
                )
                return [p_gtpase_mixed, p_gtpase_caps, p_rhodopsin_ok]

            def _bohrium(self, question, as_of=None, keep=50, words=()):
                self.bohrium_calls.append((question, list(words)))
                return []

        off_rho = {
            "gene": "RHO",
            "hgnc_id": "HGNC:10012",
            "uniprot_id": "P08100",
            "official_forms": ["RHO", "Rhodopsin", "Opsin-2"],
            "opening_facets": {
                "molecular_terms": ["photoreceptor", "protein"],
                "process_terms": ["phototransduction", "retinal", "visual"],
            },
        }
        off_rp = {
            "preferred_label": "Retinitis Pigmentosa",
            "natural_name": "Retinitis Pigmentosa",
            "official_forms": ["Retinitis Pigmentosa"],
            "tree_numbers": ["C11.768.585"],
        }

        class EmptyLLM:
            def ask_json(self, prompt, thinking=False):
                return {"target_aliases": [], "disease_aliases": []}

        clients = HomonymClients()
        ret = _make_retriever(clients)
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=off_rho),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=off_rp),
        ):
            lex = ret.resolve_pair_lexicon(EmptyLLM(), "RHO", "D012174")

        disambig_terms = lex.get("target_disambig_terms") or []
        self.assertIn("Rhodopsin", disambig_terms)
        self.assertIn("phototransduction", disambig_terms)
        self.assertNotIn("protein", disambig_terms)

        # Bare "RHO"[tiab] must be rewritten into disambiguated conjunction
        pm_clause = build_pubmed_concept_clause(lex["target_forms"], disambig_terms=disambig_terms)
        self.assertIn('("RHO"[tiab] AND (', pm_clause)
        self.assertIn('"Rhodopsin"[tiab]', pm_clause)
        self.assertNotRegex(pm_clause, r'(?<!\()\b"RHO"\[tiab\](?!\s+AND)')

        ep_clause = build_epmc_concept_clause(lex["target_forms"], disambig_terms=disambig_terms)
        self.assertIn('("RHO" AND (', ep_clause)
        self.assertIn('"Rhodopsin"', ep_clause)

        # Opening pools: Bohrium prompt receives "RHO (Rhodopsin)" & sentences exclude Rho GTPase papers
        with mock.patch.dict(os.environ, {"BOHRIUM_API_KEY": "test-bh-key"}, clear=False):
            pools = ret.harvest_opening_pools(
                target="RHO",
                target_forms=lex["target_forms"],
                disease="Retinitis Pigmentosa",
                disease_forms=lex["disease_forms"],
                as_of=date(2020, 1, 1),
                opening_facets=lex["opening_facets"],
                disease_trees=lex["disease_trees"],
            )
        self.assertTrue(clients.bohrium_calls)
        self.assertIn("RHO (Rhodopsin)", clients.bohrium_calls[0][0])
        pool_pmids = {r["pmid"] for r in pools["target_sentences"]}
        self.assertEqual(pool_pmids, {"1003"})

        # Edge search & pair co-count also filter out Rho GTPase homonyms and emit disambiguated query
        edge_sents = ret.search_edge_sentences(lex["target_forms"], lex["disease_forms"], date(2020, 1, 1))
        self.assertEqual({r["pmid"] for r in edge_sents}, {"1003"})
        ret.get_pair_co_count(lex["target_forms"], ["photoreceptor apoptosis"], date(2020, 1, 1))
        self.assertTrue(any('("RHO"[tiab] AND (' in q for q in clients.hit_queries))

    def test_paper_matches_disambiguated_target_cases(self):
        disambig = ["Rhodopsin", "Opsin-2"]
        facets = ["phototransduction", "retinal"]

        # 1. Mixed-case Rho / Met / Cat without official alias -> rejected
        p_mixed = Paper("1", "Rho signaling", "Rho activates ROCK in endothelial cells.", date(2018, 1, 1), "pubmed", pmid="1")
        self.assertFalse(paper_matches_disambiguated_target(p_mixed, "RHO", disambig, facets))

        p_met = Paper("2", "Met metabolism", "Dietary Met restriction reduces oxidative stress.", date(2018, 1, 1), "pubmed", pmid="2")
        self.assertFalse(paper_matches_disambiguated_target(p_met, "MET", ["Hepatocyte growth factor receptor"], ["kinase"]))

        # 2. ALL-CAPS symbol immediately paired with competing class word or <SYM>-[0-9]+ -> rejected
        for title, txt in [
            ("RHO GTPase", "RHO GTPase regulates cytokinesis."),
            ("Small GTPase RHO", "The small GTPase RHO controls focal adhesions."),
            ("RHO/ROCK", "Inhibition of RHO/ROCK signaling attenuates fibrosis."),
            ("RHO family", "Members of the RHO family regulate actin."),
            ("RHO proteins", "RHO proteins cycle between GDP and GTP states."),
            ("RHO superfamily", "The RHO superfamily includes Rac1 and Cdc42."),
            ("RHO-1 mutant", "C. elegans RHO-1 regulates synaptic release."),
        ]:
            with self.subTest(case=title):
                p_bad = Paper("3", title, txt, date(2018, 1, 1), "pubmed", pmid="3")
                self.assertFalse(paper_matches_disambiguated_target(p_bad, "RHO", disambig, facets))

        # 3. Official >=5-char alias present -> passes
        p_alias = Paper("4", "Rhodopsin mutants", "P23H rhodopsin accumulates in the ER.", date(2018, 1, 1), "pubmed", pmid="4")
        self.assertTrue(paper_matches_disambiguated_target(p_alias, "RHO", disambig, facets))

        # 4. Clean ALL-CAPS RHO without competing class words -> passes
        p_clean_caps = Paper("5", "RHO mutations", "Autosomal dominant RHO mutations impair phototransduction.", date(2018, 1, 1), "pubmed", pmid="5")
        self.assertTrue(paper_matches_disambiguated_target(p_clean_caps, "RHO", disambig, facets))

    def test_resolve_pair_lexicon_drops_noisy_short_alias(self):
        class AliasNoiseClients:
            def mesh_preferred_name(self, mesh_id):
                return "Lupus Erythematosus, Systemic"

            def mesh_entry_terms(self, mesh_id):
                return ["Systemic Lupus Erythematosus", "SLE"]

            def mesh_trees(self, mesh_id):
                return ["C17.300.480", "C20.111.590"]

            def uniprot(self, target):
                return {"name": "Prestin", "aliases": ["PRES", "DFNB61"], "uniprot_id": "P58743"}

            def pubmed_hit_count(self, clause, as_of):
                if '"Prestin"[tiab]' in clause:
                    return 950
                if '"PRES"[tiab]' in clause:
                    return 24_000
                if '"DFNB61"[tiab]' in clause:
                    return 120
                return 450

        class AliasLLM:
            def ask_json(self, prompt, thinking=False):
                return {"target_aliases": ["PRES"], "disease_aliases": ["SLE"]}

        ret = _make_retriever(AliasNoiseClients())
        with (
            mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
            mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
        ):
            lex = ret.resolve_pair_lexicon(AliasLLM(), "SLC26A5", "D008180")
        self.assertIn("SLC26A5", lex["target_forms"])
        self.assertIn("Prestin", lex["target_forms"])
        self.assertNotIn("PRES", lex["target_forms"])


class TestGatesGlueCollapseAndBotanicalFilter(unittest.TestCase):
    def test_synonym_and_stem_group_reject_glue_while_preserving_ala_synthesis(self):
        self.assertFalse(
            is_valid_synonym_form("Liver peroxisomal hydrogen peroxide generation", "peroxisomal oxidative stress")
        )
        self.assertFalse(is_valid_synonym_form("Esophageal epithelial eotaxin-3 induction", "inflammation"))
        self.assertFalse(is_valid_synonym_form("B cell NF-kappaB activation", "NF-kB"))
        self.assertFalse(is_valid_synonym_form("Hepatic cytokine secretion cascade", "cytokine secretion"))
        self.assertFalse(is_valid_synonym_form("Peroxisomal hydrogen peroxide generation", "oxidative stress"))
        self.assertTrue(
            is_valid_synonym_form("Mitochondrial 5-aminolevulinic acid synthesis", "5-aminolevulinic acid synthesis")
        )
        self.assertFalse(is_valid_synonym_form("Rhodopsin kinase phosphorylation", "activated receptor phosphorylation"))
        self.assertFalse(is_valid_synonym_form("Gi protein adenylyl cyclase inhibition", "cAMP inhibition"))
        self.assertFalse(is_valid_synonym_form("Gi protein adenylyl cyclase inhibition", "Gi protein coupling"))

        # Causal prefix & leading pathology/organ qualifier stripping guards
        self.assertFalse(
            is_valid_synonym_form("MSU crystal-induced NLRP3 inflammasome activation", "NLRP3 inflammasome activation")
        )
        self.assertFalse(
            is_valid_synonym_form("MSU crystal-induced neutrophil recruitment", "neutrophil recruitment")
        )
        self.assertFalse(
            is_valid_synonym_form("Neuroinflammatory cytokine and oxidative stress signaling", "oxidative stress signaling")
        )
        self.assertFalse(
            is_valid_synonym_form("Rhodopsin kinase-mediated receptor phosphorylation", "receptor phosphorylation")
        )
        self.assertTrue(
            is_valid_synonym_form("MSU crystal-induced NLRP3 inflammasome activation", "MSU-induced inflammasome activation")
        )
        self.assertTrue(
            is_valid_synonym_form(
                "MSU crystal-induced NLRP3 inflammasome activation",
                "monosodium urate crystal-induced NLRP3 activation",
            )
        )

        # Specific anatomical/cell-type noun preservation guard
        self.assertFalse(
            is_valid_synonym_form(
                "Acetylcholine-mediated efferent modulation of outer hair cell electromotility",
                "nicotinic acetylcholine receptor",
            )
        )
        self.assertFalse(
            is_valid_synonym_form(
                "Acetylcholine-mediated efferent modulation of outer hair cell electromotility",
                "AChR",
            )
        )
        self.assertTrue(
            is_valid_synonym_form(
                "Acetylcholine-mediated efferent modulation of outer hair cell electromotility",
                "outer hair cell electromotility",
            )
        )

        # Disease names with "-Associated" must preserve historical NLM MeSH entry terms
        masld_forms = expand_forms(
            "Metabolic Dysfunction-Associated Steatotic Liver Disease",
            ["Nonalcoholic Fatty Liver Disease", "Non-alcoholic Fatty Liver Disease"],
        )
        self.assertIn("Nonalcoholic Fatty Liver Disease", masld_forms)
        self.assertIn("Non-alcoholic Fatty Liver Disease", masld_forms)

        # 1-token stem collapse guard: must NEVER emit [('coupling',)] or [('camp',)]
        gi_forms = ["Gi protein adenylyl cyclase inhibition", "Gi protein coupling", "cAMP inhibition"]
        gi_stems = compile_all_stem_groups(gi_forms)
        for grp in gi_stems:
            self.assertGreaterEqual(len(grp), 2, f"1-token stem group leaked: {grp}")
            flat_toks = {t for g in grp for t in g}
            self.assertNotEqual(flat_toks, {"camp"})
            self.assertNotEqual(flat_toks, {"coupling", "couplings"})
        self.assertFalse(entity_in_sentence("Activation of the TGR5-cAMP-PKA axis regulates bile acids.", gi_forms))
        self.assertFalse(entity_in_sentence("Gt-protein coupling transduces visual signals.", gi_forms))

        # Organ & peroxisomal ROS/H2O2 trimming guard
        for raw_phrase, banned_head in [
            ("liver peroxisomal H2O2 formation", ["h2o2", "formation"]),
            ("kidney superoxide production", ["superoxide", "production"]),
            ("Peroxisomal H2O2 formation", ["h2o2", "formation"]),
        ]:
            stems = compile_all_stem_groups([raw_phrase])
            for grp in stems:
                heads = [g[0] for g in grp]
                self.assertNotEqual(heads, banned_head, f"organ/organelle stripped to glue in {raw_phrase}: {stems}")

        stems_perox = compile_all_stem_groups(["Peroxisomal oxidative stress"])
        for grp in stems_perox:
            heads = [g[0] for g in grp]
            self.assertNotEqual(heads, ["oxidative", "stress"])

        stems_er = compile_all_stem_groups(["Endothelial ER stress activation"])
        for grp in stems_er:
            heads = [g[0] for g in grp]
            self.assertNotEqual(heads, ["er", "stress"])

        f_ala = expand_forms("mitochondrial 5-aminolevulinic acid synthesis")
        self.assertTrue(
            entity_in_sentence(
                "Hepatic ALAS1 catalyzes the rate-limiting synthesis of 5-aminolevulinate in heme biosynthesis.",
                f_ala,
            )
        )

    def test_passes_paper_gate_rejects_botanical_but_keeps_mammalian(self):
        p_plant = Paper(
            "2001",
            "Glycolate oxidase in Pisum sativum leaves",
            "Photorespiration in chloroplast and plant peroxisome compartments of Pisum sativum generates hydrogen peroxide.",
            date(2014, 5, 1),
            "pubmed",
            "10.1000/plant",
            "2001",
        )
        self.assertFalse(passes_paper_gate(p_plant, date(2020, 1, 1)))

        p_arab = Paper(
            "2002",
            "Arabidopsis thylakoid photosystem stress",
            "Leaf extract analysis in Arabidopsis thaliana revealed chloroplast ROS accumulation.",
            date(2014, 5, 1),
            "pubmed",
            "10.1000/arab",
            "2002",
        )
        self.assertFalse(passes_paper_gate(p_arab, date(2020, 1, 1)))

        p_mammal = Paper(
            "2003",
            "Hepatic glycolate oxidase in primary hyperoxaluria",
            "In mouse hepatocytes and human patients, HAO1 converts glycolate to glyoxylate.",
            date(2014, 5, 1),
            "pubmed",
            "10.1000/mammal",
            "2003",
        )
        self.assertTrue(passes_paper_gate(p_mammal, date(2020, 1, 1)))


class TestOntologyExpandedOrganBarriers(unittest.TestCase):
    def test_cardiac_and_cochlear_expanded_barriers(self):
        self.assertTrue(
            check_anatomical_organ_mismatch(
                "Cardiac late sodium current generation",
                "D010149",
                ["C23.888.592.612"],
                target_forms=["SCN10A"],
                disease_forms=["Postoperative Pain"],
            ).startswith("organ_mismatch:cardiac_myocardium")
        )
        self.assertTrue(
            check_anatomical_organ_mismatch(
                "Intracardiac neuron cardiac electric regulation",
                "D010149",
                ["C23.888.592.612"],
                target_forms=["SCN10A"],
                disease_forms=["Postoperative Pain"],
            ).startswith("organ_mismatch:cardiac_myocardium")
        )
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Cardiac late sodium current generation",
                "D006333",
                ["C14.280.434"],
                target_forms=["SCN5A"],
                disease_forms=["Heart Failure"],
            ),
            "",
        )
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Intracardiac neuron cardiac electric regulation",
                "D006333",
                ["C14.280.434"],
                target_forms=["SCN5A"],
                disease_forms=["Heart Failure"],
            ),
            "",
        )
        self.assertTrue(
            check_anatomical_organ_mismatch(
                "Inner ear outer hair cell mechanotransduction",
                "D010149",
                ["C23.888.592.612"],
                target_forms=["SLC26A5"],
                disease_forms=["Pain"],
            ).startswith("organ_mismatch:cochlear_dental_matrix")
        )
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Inner ear outer hair cell mechanotransduction",
                "D006319",
                ["C09.218.458"],
                target_forms=["SLC26A5"],
                disease_forms=["Hearing Loss, Sensorineural"],
            ),
            "",
        )
        # Cochlear/dental organ-locked barrier must still block multisystem diseases like SLE (D008180)
        self.assertTrue(
            check_anatomical_organ_mismatch(
                "Cochlear outer hair cell electromotility",
                "D008180",
                ["C17.300.480", "C20.111.590"],
                target_forms=["SLC26A5"],
                disease_forms=["Systemic Lupus Erythematosus"],
            ).startswith("organ_mismatch:cochlear_dental_matrix")
        )


class TestDagGlueBridgeAndSixStartAllowance(unittest.TestCase):
    def test_100k_zero_co_hub_classified_as_q4_and_glue_bridge_only_non_strict(self):
        # 1. 100k+ doc_count with target_co == 0 must classify as Q4_universal_glue even with high max_affinity
        hub_node = {
            "name": "Interleukin-6 signaling",
            "doc_count": 150_000,
            "target_co": 0,
            "disease_co": 5000,
            "max_affinity": 0.05,
        }
        self.assertEqual(classify_node_quadrant(hub_node, "KCNQ2", "Epilepsy"), "Q4_universal_glue")

        # 1b. 180k+ universal textbook hubs without disease-organ/cell carrier classify as Q4 even if both co > 0
        gi_hub = {
            "name": "Gi protein adenylyl cyclase inhibition",
            "doc_count": 272_777,
            "target_co": 450,
            "disease_co": 120,
            "max_affinity": 0.025,
        }
        self.assertEqual(classify_node_quadrant(gi_hub, "RHO", "Retinitis Pigmentosa"), "Q4_universal_glue")
        cyto_hub = {
            "name": "Cytokine-mediated inflammation",
            "doc_count": 200_750,
            "target_co": 300,
            "disease_co": 900,
            "max_affinity": 0.015,
        }
        self.assertEqual(classify_node_quadrant(cyto_hub, "BTK", "SLE"), "Q4_universal_glue")
        # With specific carrier qualifier AND both co > 0 & high affinity, 180k+ node can remain Q1
        carrier_hub = {
            "name": "Myocardial fibrosis",
            "doc_count": 190_000,
            "target_co": 100,
            "disease_co": 800,
            "max_affinity": 0.02,
        }
        self.assertEqual(classify_node_quadrant(carrier_hub, "SCN5A", "Heart Failure"), "Q1_specific_hub")

        # 2. Expanded canonical glue phrase without cell qualifier classifies as Q4
        self.assertEqual(classify_node_quadrant({"name": "Neurogenic inflammation"}, "TRPV1", "Cough"), "Q4_universal_glue")
        self.assertEqual(classify_node_quadrant({"name": "NF-kappaB pathway"}, "T", "D"), "Q4_universal_glue")

        # 3. DAG path with Q4 intermediate and zero non-Q4 (target_co>0 & disease_co>0) -> glue_bridge_only & 0 strict causal chains
        dag = EvidenceDAG("NULLT", ["NULLT"], "Unrelated Disease", ["Unrelated Disease"], "D000001", date(2020, 1, 1))
        glue = dag.upsert_node("Hydrogen peroxide production", kind="start")
        dag.nodes[glue].update({"doc_count": 210_000, "target_co": 5, "disease_co": 0, "max_affinity": 0.001})
        s_rel = [
            {
                "sentence": "Valid causal sentence of sufficient length for testing.",
                "relation": "related",
                "sub_relation": "causal_promotes",
                "polarity": "+",
                "pmid": "99901",
                "doi": "",
                "date": "2019-01-01",
                "title": "T",
                "study_level": "Human/Clinical",
            }
        ]
        dag.add_edge(dag.target_cid, glue, s_rel)
        dag.add_edge(glue, dag.disease_cid, s_rel)

        axes = extract_ranked_axes(dag, max_axes=4, direct_pair_count=0)
        self.assertEqual(len(axes), 1)
        self.assertTrue(axes[0].get("glue_bridge_only"))
        self.assertFalse(axes[0]["strict_directional_causal"])
        self.assertIn("glue_bridge_only", axes[0]["risk_flags"])

        card = annotate_axes_and_build_risk_card(axes, target="NULLT", disease="Unrelated Disease", direct_pair_count=0)
        self.assertEqual(card["clean_strict_causal_chains"], 0)
        self.assertEqual(card["confidence_tier"], "INSUFFICIENT")

    def test_unanchored_bridge_chain_blocked_while_anchored_q2_chain_preserved(self):
        s_rel = [
            {
                "sentence": "Valid causal sentence of sufficient length for testing.",
                "relation": "related",
                "sub_relation": "causal_promotes",
                "polarity": "+",
                "pmid": "88801",
                "doi": "",
                "date": "2019-01-01",
                "title": "T",
                "study_level": "Human/Clinical",
            }
        ]

        # 1. Null-pair DAG with has_aff_stats=True, direct_pair_count=0, min(target_co, disease_co) < 3 and Q3-only
        dag_unanchored = EvidenceDAG("RHO", ["RHO"], "Gout", ["Gout"], "D006073", date(2020, 1, 1))
        n_q2_weak = dag_unanchored.upsert_node("Retinal stress pathway", kind="start")
        n_q3 = dag_unanchored.upsert_node("Crystal-independent inflammasome priming", kind="landmark")
        dag_unanchored.nodes[n_q2_weak].update({"doc_count": 3000, "target_co": 40, "disease_co": 2, "max_affinity": 0.01})
        dag_unanchored.nodes[n_q3].update({"doc_count": 400, "target_co": 1, "disease_co": 5, "max_affinity": 0.001})
        dag_unanchored.add_edge(dag_unanchored.target_cid, n_q2_weak, s_rel)
        dag_unanchored.add_edge(n_q2_weak, n_q3, s_rel)
        dag_unanchored.add_edge(n_q3, dag_unanchored.disease_cid, s_rel)

        axes_un = extract_ranked_axes(dag_unanchored, max_axes=4, direct_pair_count=0)
        self.assertEqual(len(axes_un), 1)
        self.assertTrue(axes_un[0].get("unanchored_bridge_chain"))
        self.assertFalse(axes_un[0]["strict_directional_causal"])
        self.assertIn("unanchored_bridge_chain", axes_un[0]["risk_flags"])
        card_un = annotate_axes_and_build_risk_card(axes_un, target="RHO", disease="Gout", direct_pair_count=0)
        self.assertEqual(card_un["clean_strict_causal_chains"], 0)
        self.assertEqual(card_un["confidence_tier"], "INSUFFICIENT")

        # 2. Anchored positive DAG (IL4R -> EoE style) with Q2_canonical_core target_co=35, disease_co=464 -> preserved!
        dag_anchored = EvidenceDAG("IL4R", ["IL4R"], "Eosinophilic Esophagitis", ["EoE"], "D057765", date(2015, 5, 12))
        n_stat6 = dag_anchored.upsert_node("STAT6 phosphorylation", kind="start")
        n_eot3 = dag_anchored.upsert_node("Esophageal epithelial eotaxin-3 induction", kind="landmark")
        dag_anchored.nodes[n_stat6].update({"doc_count": 5200, "target_co": 410, "disease_co": 35, "max_affinity": 0.085})
        dag_anchored.nodes[n_eot3].update({"doc_count": 920, "target_co": 35, "disease_co": 464, "max_affinity": 0.140})
        dag_anchored.add_edge(dag_anchored.target_cid, n_stat6, s_rel)
        dag_anchored.add_edge(n_stat6, n_eot3, s_rel)
        dag_anchored.add_edge(n_eot3, dag_anchored.disease_cid, s_rel)

        axes_ok = extract_ranked_axes(dag_anchored, max_axes=4, direct_pair_count=0)
        self.assertEqual(len(axes_ok), 1)
        self.assertEqual(axes_ok[0]["tier"], "consensus_core")
        self.assertFalse(axes_ok[0].get("unanchored_bridge_chain", False))
        self.assertTrue(axes_ok[0]["strict_directional_causal"])
        card_ok = annotate_axes_and_build_risk_card(axes_ok, target="IL4R", disease="Eosinophilic Esophagitis", direct_pair_count=0)
        self.assertEqual(card_ok["clean_strict_causal_chains"], 1)
        self.assertEqual(card_ok["confidence_tier"], "HIGH_CONSENSUS")

    def test_extract_opening_anchors_allows_six_candidate_starts(self):
        t_sents = [
            {"sentence": f"SCN10A regulates alpha{i}beta{i} channel activity in dorsal root ganglion neurons."}
            for i in range(1, 7)
        ]
        d_sents = [{"sentence": "Postoperative pain involves peripheral nociceptor sensitization."}]

        class SixStartLLM:
            def ask_json(self, prompt, thinking=False):
                if "Extract up to" in prompt and "starts" in prompt:
                    return {
                        "starts": [
                            {"name": f"alpha{i}beta{i} channel activation", "forms": [f"alpha{i}beta{i} channel"], "source_ids": [i - 1]}
                            for i in range(1, 7)
                        ]
                    }
                return {
                    "landmarks": [
                        {"name": "Peripheral nociceptor sensitization", "forms": ["nociceptor sensitization"], "source_ids": [0]}
                    ]
                }

        starts, landmarks = _extract_opening_anchors(
            SixStartLLM(),
            target="SCN10A",
            target_forms=["SCN10A"],
            disease="Postoperative Pain",
            disease_forms=["Postoperative Pain"],
            target_sentences=t_sents,
            disease_sentences=d_sents,
            mode="benchmark",
        )
        self.assertEqual(len(starts), 6)
        self.assertEqual(len(landmarks), 1)

    def test_verify_edges_rejects_oncology_only_evidence_for_non_c04_disease(self):
        class OncoLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return {
                    "edges": [
                        {
                            "edge_index": 0,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [{"i": 0, "label": "forward_promotes"}],
                        }
                    ]
                }

        bundle = [
            {
                "u": "TARGET::klk4",
                "v": "upa",
                "left_name": "KLK4",
                "right_name": "uPA activation",
                "left_forms": ["KLK4"],
                "right_forms": ["uPA"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "KLK4 activates uPA to promote prostate carcinoma tumor invasion and metastasis.",
                        "pmid": "77701",
                        "doi": "",
                        "date": "2018-01-01",
                    }
                ],
            }
        ]
        res_non_cancer = _verify_candidate_edges_batch(
            OncoLLM(),
            target="KLK4",
            disease="Epilepsy",
            edge_bundles=bundle,
            target_forms=["KLK4"],
            disease_forms=["Epilepsy"],
            allow_oncology=False,
        )
        self.assertEqual(res_non_cancer[0]["status"], "organ_mismatch:oncology_evidence_only")
        self.assertEqual(res_non_cancer[0]["kept_sentences"], [])

        res_cancer = _verify_candidate_edges_batch(
            OncoLLM(),
            target="KLK4",
            disease="Prostatic Neoplasms",
            edge_bundles=bundle,
            target_forms=["KLK4"],
            disease_forms=["Prostatic Neoplasms"],
            allow_oncology=True,
        )
        self.assertEqual(res_cancer[0]["status"], "ok")
        self.assertEqual(len(res_cancer[0]["kept_sentences"]), 1)

    def test_ask_json_list_return_never_crashes_dag_callers(self):
        class ListLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return []

        starts, landmarks = _extract_opening_anchors(
            ListLLM(),
            target="KLK4",
            target_forms=["KLK4"],
            disease="Epilepsy",
            disease_forms=["Epilepsy"],
            target_sentences=[{"sentence": "KLK4 cleaves ECM substrates."}],
            disease_sentences=[{"sentence": "Epilepsy involves neuronal hyperexcitability."}],
            mode="benchmark",
        )
        self.assertEqual(starts, [])
        self.assertEqual(landmarks, [])

        kept, blocked = _propose_next_branches(
            ListLLM(),
            target="KLK4",
            target_forms=["KLK4"],
            disease="Epilepsy",
            current_name="uPA activation",
            current_forms=["uPA activation"],
            path_names=["KLK4", "uPA activation"],
            incoming_sentences=["KLK4 activates uPA."],
            outgoing_sentences=["uPA cleaves plasminogen."],
            landmark_names=[],
            already_tried=[],
            occupied_hubs=[],
            depth=1,
            mode="benchmark",
        )
        self.assertEqual(kept, [])
        self.assertEqual(blocked, [])

        edge_res = _verify_candidate_edges_batch(
            ListLLM(),
            target="KLK4",
            disease="Epilepsy",
            edge_bundles=[
                {
                    "u": "TARGET::klk4",
                    "v": "upa",
                    "left_name": "KLK4",
                    "right_name": "uPA activation",
                    "left_forms": ["KLK4"],
                    "right_forms": ["uPA"],
                    "mesh_note": "",
                    "raw_sentences": [{"sentence": "KLK4 activates uPA in vitro.", "pmid": "1", "doi": "", "date": "2018-01-01"}],
                }
            ],
            target_forms=["KLK4"],
        )
        self.assertEqual(edge_res[0]["status"], "no_valid_evidence")


if __name__ == "__main__":
    unittest.main(verbosity=2)
