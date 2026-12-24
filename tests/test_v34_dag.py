#!/usr/bin/env python3
"""Deterministic offline unit tests for IndiChain v3.4 Milestone M3 (chain/engine/dag.py)."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
CHAIN_DIR = ROOT / "chain"
if str(CHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(CHAIN_DIR))

from engine import dag as dag_mod  # noqa: E402
from engine.dag import (  # noqa: E402
    EvidenceDAG,
    _close_depth3_frontiers,
    _enumerate_raw_paths,
    _extract_opening_anchors,
    _propose_next_branches,
    _verify_candidate_edges_batch,
    annotate_axes_and_build_risk_card,
    classify_node_quadrant,
    extract_ranked_axes,
    run_dag_chain,
)
from engine.gates import is_generic_process_glue_node  # noqa: E402


def _rel_sent(
    sentence: str,
    pmid: str,
    *,
    title: str = "Physiological study",
    journal: str = "J Biol Chem",
    sub_relation: str = "causal_promotes",
    polarity: str = "+",
    study_level: str = "Human Sample",
) -> dict:
    return {
        "sentence": sentence,
        "pmid": pmid,
        "doi": "",
        "date": "2019-01-15",
        "title": title,
        "journal": journal,
        "relation": "related",
        "sub_relation": sub_relation,
        "polarity": polarity,
        "study_level": study_level,
    }


class TestVerifyEdgesOncologyAndMixedSents(unittest.TestCase):
    def test_oncology_title_journal_and_adenocarcinoma_rejected_while_tnf_and_benign_preserved(self):
        class LabelAllPromoteLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return {
                    "edges": [
                        {
                            "edge_index": idx,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [{"i": 0, "label": "forward_promotes"}],
                        }
                        for idx in range(4)
                    ]
                }

        bundles = [
            # 0: Compound adenocarcinoma + HT-29 cell line in sentence -> REJECT
            {
                "u": "TARGET::enzy",
                "v": "par1",
                "left_name": "ENZY",
                "right_name": "PAR1 activation",
                "left_forms": ["ENZY"],
                "right_forms": ["PAR1"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "ENZY cleaves PAR1 in HT-29 colorectal adenocarcinoma cells.",
                        "pmid": "10001",
                        "doi": "",
                        "date": "2018-01-01",
                        "title": "Protease cleavage study",
                        "journal": "Biochem J",
                    }
                ],
            },
            # 1: Clean sentence text, but title/journal is prostate cancer and disease absent -> REJECT
            {
                "u": "TARGET::enzy",
                "v": "upa",
                "left_name": "ENZY",
                "right_name": "uPA cleavage",
                "left_forms": ["ENZY"],
                "right_forms": ["uPA"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "ENZY cleaved the established substrate uPA in cultured cells.",
                        "pmid": "10002",
                        "doi": "",
                        "date": "2018-02-01",
                        "title": "Prostate Cancer-Associated Protease Profiling",
                        "journal": "J Proteome Res",
                    }
                ],
            },
            # 2: Tumor necrosis factor (TNF) -> MUST be preserved
            {
                "u": "TARGET::enzy",
                "v": "tnf",
                "left_name": "ENZY",
                "right_name": "TNF receptor signaling",
                "left_forms": ["ENZY"],
                "right_forms": ["TNF"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "ENZY activates tumor necrosis factor signaling in cortical microglia.",
                        "pmid": "10003",
                        "doi": "",
                        "date": "2018-03-01",
                        "title": "Tumor necrosis factor receptor signaling in brain",
                        "journal": "J Immunol",
                    }
                ],
            },
            # 3: Benign adenoma / differential framing in title + benign tumor in sentence -> MUST be preserved
            {
                "u": "TARGET::enzy",
                "v": "acth",
                "left_name": "ENZY",
                "right_name": "ACTH secretion",
                "left_forms": ["ENZY"],
                "right_forms": ["ACTH"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "ENZY enhances ACTH secretion in benign pituitary adenoma tissue.",
                        "pmid": "10004",
                        "doi": "",
                        "date": "2018-04-01",
                        "title": "Benign pituitary adenoma versus invasive carcinoma",
                        "journal": "Endocr Relat Cancer",
                    }
                ],
            },
        ]

        res = _verify_candidate_edges_batch(
            LabelAllPromoteLLM(),
            target="ENZY",
            disease="Epilepsy",
            edge_bundles=bundles,
            target_forms=["ENZY"],
            disease_forms=["Epilepsy"],
            allow_oncology=False,
        )
        self.assertEqual(res[0]["status"], "organ_mismatch:oncology_evidence_only")
        self.assertEqual(res[0]["kept_sentences"], [])
        self.assertEqual(res[1]["status"], "organ_mismatch:oncology_evidence_only")
        self.assertEqual(res[1]["kept_sentences"], [])
        self.assertEqual(res[2]["status"], "ok")
        self.assertEqual([r["pmid"] for r in res[2]["kept_sentences"]], ["10003"])
        self.assertEqual(res[3]["status"], "ok")
        self.assertEqual([r["pmid"] for r in res[3]["kept_sentences"]], ["10004"])

    def test_mixed_edge_drops_only_oncology_sentences_and_updates_counts(self):
        class MixedLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return {
                    "edges": [
                        {
                            "edge_index": 0,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [
                                {"i": 0, "label": "forward_inhibits"},
                                {"i": 1, "label": "forward_promotes"},
                                {"i": 2, "label": "forward_promotes"},
                            ],
                        }
                    ]
                }

        bundle = [
            {
                "u": "TARGET::enzy",
                "v": "medx",
                "left_name": "ENZY",
                "right_name": "MEDX activation",
                "left_forms": ["ENZY"],
                "right_forms": ["MEDX"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "ENZY inhibits MEDX in glioblastoma xenografts.",
                        "pmid": "20001",
                        "doi": "",
                        "date": "2018-01-01",
                        "title": "Glioblastoma model",
                        "journal": "Cancer Res",
                    },
                    {
                        "sentence": "ENZY activates MEDX in primary cortical neurons.",
                        "pmid": "20002",
                        "doi": "",
                        "date": "2018-02-01",
                        "title": "Cortical neuron excitability",
                        "journal": "J Neurosci",
                    },
                    {
                        "sentence": "ENZY cleaves substrate to activate MEDX in prostate cancer cells.",
                        "pmid": "20003",
                        "doi": "",
                        "date": "2018-03-01",
                        "title": "Prostate Cancer Study",
                        "journal": "Oncogene",
                    },
                ],
            }
        ]
        res = _verify_candidate_edges_batch(
            MixedLLM(),
            target="ENZY",
            disease="Epilepsy",
            edge_bundles=bundle,
            target_forms=["ENZY"],
            disease_forms=["Epilepsy"],
            allow_oncology=False,
        )
        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([r["pmid"] for r in res[0]["kept_sentences"]], ["20002"])
        # Because the conflicting inhibitory oncology sentence (20001) was dropped, surviving polarity is purely '+'
        card = annotate_axes_and_build_risk_card(
            [{"tier": "consensus_core", "hops": [{"left": "ENZY", "right": "MEDX activation", "sentences": res[0]["kept_sentences"]}]}],
            target="ENZY",
            disease="Epilepsy",
        )
        self.assertEqual(card["net_promotes_chains"], 1)
        self.assertEqual(card["clean_strict_causal_chains"], 1)

    def test_oncology_dropped_before_sentence_cap_and_non_oncology_denied_preserved(self):
        class DeniedLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return {
                    "edges": [
                        {
                            "edge_index": 0,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [
                                {"i": 0, "label": "forward_promotes"},
                                {"i": 1, "label": "forward_promotes"},
                                {"i": 2, "label": "forward_promotes"},
                                {"i": 3, "label": "forward_promotes"},
                                {"i": 4, "label": "forward_promotes"},
                                {"i": 5, "label": "denied"},
                            ],
                        },
                        {
                            "edge_index": 1,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [
                                {"i": 0, "label": "forward_promotes"},
                                {"i": 1, "label": "denied"},
                            ],
                        },
                    ]
                }

        bundles = [
            # 0: 1 clean related + 4 oncology related + 1 non-oncology denied -> drops 4 onco BEFORE SENTENCE_CAP=5
            {
                "u": "TARGET::enzy",
                "v": "medx",
                "left_name": "ENZY",
                "right_name": "MEDX",
                "left_forms": ["ENZY"],
                "right_forms": ["MEDX"],
                "mesh_note": "",
                "raw_sentences": [
                    {"sentence": "ENZY activates MEDX in cortical neurons.", "pmid": "21001", "doi": "", "date": "2018-01-01", "title": "Brain"},
                    {"sentence": "ENZY activates MEDX in HT-29 cells.", "pmid": "21002", "doi": "", "date": "2018-01-02", "title": "Colon"},
                    {"sentence": "ENZY activates MEDX in adenocarcinoma.", "pmid": "21003", "doi": "", "date": "2018-01-03", "title": "Tumor"},
                    {"sentence": "ENZY activates MEDX in glioblastoma.", "pmid": "21004", "doi": "", "date": "2018-01-04", "title": "GBM"},
                    {"sentence": "ENZY activates MEDX in xenografts.", "pmid": "21005", "doi": "", "date": "2018-01-05", "title": "Xenograft"},
                    {"sentence": "ENZY did not alter MEDX in hippocampal neurons.", "pmid": "21006", "doi": "", "date": "2018-01-06", "title": "Brain"},
                ],
            },
            # 1: all related rows are oncology-only, plus 1 clean non-oncology denied -> contradicted (keeps denied)
            {
                "u": "TARGET::enzy",
                "v": "medy",
                "left_name": "ENZY",
                "right_name": "MEDY",
                "left_forms": ["ENZY"],
                "right_forms": ["MEDY"],
                "mesh_note": "",
                "raw_sentences": [
                    {"sentence": "ENZY activates MEDY in prostate adenocarcinoma.", "pmid": "21011", "doi": "", "date": "2018-01-01", "title": "Cancer"},
                    {"sentence": "ENZY did not alter MEDY in cortical astrocytes.", "pmid": "21012", "doi": "", "date": "2018-01-02", "title": "Astrocyte"},
                ],
            },
        ]
        res = _verify_candidate_edges_batch(
            DeniedLLM(),
            target="ENZY",
            disease="Epilepsy",
            edge_bundles=bundles,
            target_forms=["ENZY"],
            disease_forms=["Epilepsy"],
            allow_oncology=False,
        )
        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([r["pmid"] for r in res[0]["kept_sentences"]], ["21001", "21006"])
        self.assertEqual(res[1]["status"], "contradicted")
        self.assertEqual([r["pmid"] for r in res[1]["kept_sentences"]], ["21012"])


class TestLiteralRightPolarityRules(unittest.TestCase):
    def test_verify_prompt_encodes_literal_right_lof_protective_and_inverse_rules(self):
        captured_prompts: list[str] = []

        class CaptureLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                captured_prompts.append(prompt)
                return {
                    "edges": [
                        {
                            "edge_index": 0,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [
                                {"i": 0, "label": "forward_inhibits"},
                                {"i": 1, "label": "forward_inhibits"},
                            ],
                        }
                    ]
                }

        bundle = [
            {
                "u": "up_transport",
                "v": "toxic_accum",
                "left_name": "Basolateral transporter upregulation",
                "right_name": "Toxic metabolite accumulation",
                "left_forms": ["transporter upregulation"],
                "right_forms": ["metabolite accumulation"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": "Loss-of-function mutations in transporter cause toxic metabolite accumulation.",
                        "pmid": "30001",
                        "doi": "",
                        "date": "2017-01-01",
                    },
                    {
                        "sentence": "Transporter upregulation plays a protective role and attenuates toxic metabolite accumulation.",
                        "pmid": "30002",
                        "doi": "",
                        "date": "2017-02-01",
                    },
                ],
            }
        ]
        res = _verify_candidate_edges_batch(
            CaptureLLM(),
            target="NR1X",
            disease="Cholestatic Injury",
            edge_bundles=bundle,
            target_forms=["NR1X"],
            disease_forms=["Cholestatic Injury"],
            allow_oncology=True,
        )
        self.assertTrue(captured_prompts)
        p = captured_prompts[0]
        self.assertIn("LITERAL PHRASING OF `Right`'s NODE LABEL", p)
        self.assertIn("LITERAL `Right` NORMAL-PROCESS RULE", p)
        self.assertIn("LITERAL `Right` DEFECT/PATHOLOGY", p)
        self.assertIn("INVERSE / COMPENSATORY LOSS POLARITY", p)
        self.assertIn("AUTOCRINE/PARACRINE FEEDBACK RULE", p)
        self.assertIn("PARALLEL CO-REGULATED BRANCH RULE", p)

        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([s["polarity"] for s in res[0]["kept_sentences"]], ["-", "-"])
        axes = [
            {
                "tier": "consensus_core",
                "hops": [
                    {"left": "NR1X", "right": "Basolateral transporter upregulation", "sentences": [_rel_sent("NR1X induces transporter.", "30000")]},
                    {"left": "Basolateral transporter upregulation", "right": "Toxic metabolite accumulation", "sentences": res[0]["kept_sentences"]},
                    {"left": "Toxic metabolite accumulation", "right": "Cholestatic Injury", "sentences": [_rel_sent("Toxic metabolite accumulation drives cholestatic injury.", "30003")]},
                ],
            }
        ]
        card = annotate_axes_and_build_risk_card(axes, target="NR1X", disease="Cholestatic Injury")
        self.assertEqual(axes[0]["hops"][1]["hop_polarity"], "-")
        self.assertEqual(axes[0]["net_polarity"], "net_inhibits (-)")
        self.assertEqual(card["net_inhibits_chains"], 1)
        self.assertEqual(card["clean_strict_causal_chains"], 1)

    def test_parallel_coregulated_branch_rule_and_start_forms_specificity_prompt(self):
        captured_prompts: list[str] = []

        class ParallelLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                captured_prompts.append(prompt)
                if "Extract up to" in prompt and '"starts"' in prompt:
                    return {"starts": []}
                if "Extract up to" in prompt and '"landmarks"' in prompt:
                    return {"landmarks": []}
                return {
                    "edges": [
                        {
                            "edge_index": 0,
                            "is_tautology": False,
                            "is_downstream_complication_detour": False,
                            "sentences": [
                                {"i": 0, "label": "associative"},
                                {"i": 1, "label": "associative"},
                            ],
                        }
                    ]
                }

        _extract_opening_anchors(
            ParallelLLM(),
            target="GPCR1",
            target_forms=["GPCR1"],
            disease="Joint Inflammation",
            disease_forms=["Joint Inflammation"],
            target_sentences=[{"sentence": "GPCR1 couples to Gi protein signaling in photoreceptor cells."}],
            disease_sentences=[{"sentence": "Joint inflammation involves neutrophil infiltration."}],
            mode="benchmark",
        )
        t_prompt = next(p for p in captured_prompts if '"starts"' in p)
        self.assertIn("retain biological/cellular/pathway specificity in `forms`", t_prompt)
        self.assertIn("adenylyl cyclase inhibition", t_prompt)
        self.assertIn("kinase activation", t_prompt)

        bundle = [
            {
                "u": "gi_ac",
                "v": "mapk_k",
                "left_name": "Gi protein adenylyl cyclase inhibition",
                "right_name": "MAPK-PLA2 / K+ channel modulation",
                "left_forms": ["Gi protein adenylyl cyclase inhibition"],
                "right_forms": ["MAPK-PLA2", "K+ channels"],
                "mesh_note": "",
                "raw_sentences": [
                    {
                        "sentence": (
                            "Effect results not only from Galpha(i)-mediated inhibition of adenylyl cyclase, "
                            "but also from Gbetagamma(i)-mediated activation of MAPK-PLA2."
                        ),
                        "pmid": "17266940",
                        "doi": "",
                        "date": "2007-03-01",
                    },
                    {
                        "sentence": "Receptors inhibit adenylyl cyclase and activate K+ channels in parallel.",
                        "pmid": "9457173",
                        "doi": "",
                        "date": "1998-01-01",
                    },
                ],
            }
        ]
        res = _verify_candidate_edges_batch(
            ParallelLLM(),
            target="GPCR1",
            disease="Joint Inflammation",
            edge_bundles=bundle,
            target_forms=["GPCR1"],
            disease_forms=["Joint Inflammation"],
            allow_oncology=False,
        )
        verify_prompt = captured_prompts[-1]
        self.assertIn("PARALLEL CO-REGULATED BRANCH RULE", verify_prompt)
        self.assertIn("not only from Left, but also from Right", verify_prompt)
        self.assertIn("Galpha vs Gbetagamma", verify_prompt)

        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([s["sub_relation"] for s in res[0]["kept_sentences"]], ["associative", "associative"])
        self.assertEqual([s["polarity"] for s in res[0]["kept_sentences"]], ["~", "~"])
        axes = [
            {
                "tier": "anchored_exploratory",
                "hops": [
                    {"left": "GPCR1", "right": "Gi protein adenylyl cyclase inhibition", "sentences": [_rel_sent("GPCR1 inhibits AC via Gi.", "31001")]},
                    {"left": "Gi protein adenylyl cyclase inhibition", "right": "MAPK-PLA2 / K+ channel modulation", "sentences": res[0]["kept_sentences"]},
                    {"left": "MAPK-PLA2 / K+ channel modulation", "right": "Joint Inflammation", "sentences": [_rel_sent("MAPK-PLA2 modulates joint inflammation.", "31002")]},
                ],
            }
        ]
        card = annotate_axes_and_build_risk_card(axes, target="GPCR1", disease="Joint Inflammation")
        self.assertEqual(axes[0]["hops"][1]["hop_polarity"], "~")
        self.assertEqual(axes[0]["net_polarity"], "undetermined (~)")
        self.assertFalse(axes[0]["strict_directional_causal"])
        self.assertEqual(card["clean_strict_causal_chains"], 0)
        self.assertEqual(card["assoc_only_hops_total"], 1)


class TestBipolarCollapseFilteringAndPrompts(unittest.TestCase):
    def test_opening_and_branching_prompts_and_bipolar_rejection_and_resumed_dag_pruning(self):
        prompts_seen: list[str] = []

        class BipolarLLM:
            stats = {"key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                prompts_seen.append(prompt)
                if "Extract up to" in prompt and '"starts"' in prompt:
                    return {
                        "starts": [
                            {"name": "Macrophage M1/M2 polarization", "forms": ["M1/M2 polarization"], "source_ids": [0]},
                            {"name": "STAT3 phosphorylation", "forms": ["STAT3 phosphorylation"], "source_ids": [1]},
                        ]
                    }
                if "Extract up to" in prompt and '"landmarks"' in prompt:
                    return {
                        "landmarks": [
                            {"name": "Th17-Treg imbalance", "forms": ["Th17-Treg imbalance"], "source_ids": [0]},
                            {"name": "Dermal myofibroblast collagen deposition", "forms": ["collagen deposition"], "source_ids": [1]},
                        ]
                    }
                return {
                    "proposals": [
                        {"name": "T cell STAT3/STAT5 phosphorylation balance", "forms": ["STAT3/STAT5 balance"], "source_ids": [0]},
                        {"name": "Renal 1alpha-hydroxylase inhibition and 24-hydroxylase stimulation", "forms": ["hydroxylase"], "source_ids": [0]},
                        {"name": "T cell IL-21 and IL-17 secretion", "forms": ["IL-21 and IL-17 secretion"], "source_ids": [1]},
                    ]
                }

        t_sents = [
            {"sentence": "KINX alters macrophage M1/M2 polarization and STAT3/STAT5 phosphorylation balance."},
            {"sentence": "KINX drives STAT3 phosphorylation in pathogenic T cells."},
        ]
        d_sents = [
            {"sentence": "Chronic graft fibrosis features Th17-Treg imbalance."},
            {"sentence": "Dermal myofibroblast collagen deposition drives tissue fibrosis."},
        ]
        audit = {"grounded_kept": 0, "ungrounded_blocked": 0, "blocked_proposals": []}
        starts, landmarks = _extract_opening_anchors(
            BipolarLLM(),
            target="KINX",
            target_forms=["KINX"],
            disease="Chronic Fibrosis",
            disease_forms=["Chronic Fibrosis"],
            target_sentences=t_sents,
            disease_sentences=d_sents,
            mode="benchmark",
            grounding_audit=audit,
        )
        self.assertEqual([s["name"] for s in starts], ["STAT3 phosphorylation"])
        self.assertEqual([l["name"] for l in landmarks], ["Dermal myofibroblast collagen deposition"])
        self.assertEqual(audit.get("bipolar_blocked"), 2)
        self.assertTrue(all(b.get("reason") == "bipolar_state_collapse" for b in audit["blocked_proposals"]))

        # Verify new prompt rules are present
        t_prompt = next(p for p in prompts_seen if "starts" in p)
        d_prompt = next(p for p in prompts_seen if "landmarks" in p)
        self.assertIn("UNIPOLAR STATE RULE", t_prompt)
        self.assertIn("INTRINSIC TARGET POLARITY RULE", t_prompt)
        self.assertIn("UNIPOLAR STATE RULE", d_prompt)
        self.assertIn("MULTI-AXIS TERMINAL PHENOTYPE RULE", d_prompt)

        kept_b, blocked_b = _propose_next_branches(
            BipolarLLM(),
            target="KINX",
            target_forms=["KINX"],
            disease="Chronic Fibrosis",
            current_name="STAT3 phosphorylation",
            current_forms=["STAT3 phosphorylation"],
            path_names=["KINX", "STAT3 phosphorylation"],
            incoming_sentences=["KINX induces STAT3 phosphorylation."],
            outgoing_sentences=[
                "STAT3/STAT5 phosphorylation balance and hydroxylase inhibition and stimulation occur in cells.",
                "STAT3 induces T cell IL-21 and IL-17 secretion.",
            ],
            landmark_names=["Dermal myofibroblast collagen deposition"],
            already_tried=[],
            occupied_hubs=[],
            depth=1,
            mode="benchmark",
        )
        self.assertEqual([k["name"] for k in kept_b], ["T cell IL-21 and IL-17 secretion"])
        self.assertEqual(len(blocked_b), 2)
        self.assertTrue(all(b["reason"] == "bipolar_state_collapse" for b in blocked_b))

        b_prompt = prompts_seen[-1]
        self.assertIn("UNIPOLAR STATE RULE", b_prompt)

        # Resumed DAG path enumeration MUST prune bipolar intermediate nodes while preserving unipolar co-expressed nodes
        dag = EvidenceDAG("KINX", ["KINX"], "Chronic Fibrosis", ["Chronic Fibrosis"], "D000001", date(2020, 1, 1))
        n_bip = dag.upsert_node("Macrophage M1/M2 polarization", kind="start")
        n_uni = dag.upsert_node("T cell IL-21 and IL-17 secretion", kind="start")
        n_lm = dag.upsert_node("Dermal myofibroblast collagen deposition", kind="landmark")
        s = [_rel_sent("Valid causal transition sentence in tissue.", "40001")]
        dag.add_edge(dag.target_cid, n_bip, s)
        dag.add_edge(n_bip, n_lm, s)
        dag.add_edge(dag.target_cid, n_uni, s)
        dag.add_edge(n_uni, n_lm, s)
        dag.add_edge(n_lm, dag.disease_cid, s)

        paths = _enumerate_raw_paths(dag)
        self.assertEqual(len(paths), 1)
        node_seq = [paths[0][0]["left"], *[h["right"] for h in paths[0]]]
        self.assertNotIn("Macrophage M1/M2 polarization", node_seq)
        self.assertIn("T cell IL-21 and IL-17 secretion", node_seq)


class TestThreeNodeFeedbackSuppressionAndDepth2Echo(unittest.TestCase):
    def test_short_cycle_feedback_suppression_at_equal_depth_and_fallback(self):
        # Case 1: T -> a, T -> b, a -> m -> b, and feedback b -> a (all depth=1 for a & b).
        # Must suppress b -> a while keeping a -> m -> b -> D!
        dag = EvidenceDAG("KINX", ["KINX"], "Target Disease", ["Target Disease"], "D000001", date(2020, 1, 1))
        a = dag.upsert_node("STAT3 phosphorylation", kind="start")
        m = dag.upsert_node("RORgt transcriptional activation", kind="intermediate")
        b = dag.upsert_node("IL-21 and IL-17 secretion", kind="start")
        lm = dag.upsert_node("Chronic tissue remodeling", kind="landmark")
        s = [_rel_sent("Valid mechanistic sentence linking entities.", "50001")]

        dag.add_edge(dag.target_cid, a, s)
        dag.add_edge(dag.target_cid, b, s)
        dag.add_edge(a, m, s)
        dag.add_edge(m, b, s)
        dag.add_edge(b, a, s)  # feedback return edge!
        dag.add_edge(a, lm, s)
        dag.add_edge(b, lm, s)
        dag.add_edge(lm, dag.disease_cid, s)

        paths = _enumerate_raw_paths(dag)
        self.assertTrue(paths)
        for p in paths:
            hop_pairs = [(h["left"], h["right"]) for h in p]
            self.assertNotIn(("IL-21 and IL-17 secretion", "STAT3 phosphorylation"), hop_pairs)
        self.assertTrue(
            any(
                ("STAT3 phosphorylation", "RORgt transcriptional activation") in [(h["left"], h["right"]) for h in p]
                for p in paths
            )
        )

        # Case 2: Reachability fallback when suppressing (b2, a2) would leave 0 paths to disease_cid
        # (T -> a2 is blocked by is_tautological_hop while b2 -> a2 -> lm2 -> D is the only valid path to D)
        dag_fb = EvidenceDAG("Alpha-1 immune signaling", ["Alpha-1 immune signaling"], "Target Disease", ["Target Disease"], "D000001", date(2020, 1, 1))
        a2 = dag_fb.upsert_node("Alpha-1 pathway activity", kind="start")
        m2 = dag_fb.upsert_node("Adapter protein recruitment", kind="intermediate")
        b2 = dag_fb.upsert_node("NF-kB transcriptional effector", kind="start")
        lm2 = dag_fb.upsert_node("Chronic tissue remodeling", kind="landmark")
        dag_fb.add_edge(dag_fb.target_cid, a2, s)
        dag_fb.add_edge(dag_fb.target_cid, b2, s)
        dag_fb.add_edge(a2, m2, s)
        dag_fb.add_edge(m2, b2, s)
        dag_fb.add_edge(b2, a2, s)
        dag_fb.add_edge(a2, lm2, s)
        dag_fb.add_edge(lm2, dag_fb.disease_cid, s)

        fb_paths = _enumerate_raw_paths(dag_fb)
        self.assertEqual(len(fb_paths), 1)
        fb_hops = [(h["left"], h["right"]) for h in fb_paths[0]]
        self.assertIn(("NF-kB transcriptional effector", "Alpha-1 pathway activity"), fb_hops)

    def test_depth2_target_prefix_echo_pruned_in_raw_paths_while_depth1_start_preserved(self):
        dag = EvidenceDAG("CHAN1", ["CHAN1"], "Chronic Pain", ["Chronic Pain"], "D000001", date(2020, 1, 1))
        d1_start = dag.upsert_node("CHAN1-mediated ion current", kind="start")
        d1_other = dag.upsert_node("Nociceptor depolarization", kind="start")
        d2_echo = dag.upsert_node("CHAN1-mediated action potential", kind="intermediate")
        lm = dag.upsert_node("Dorsal horn sensitization", kind="landmark")
        s = [_rel_sent("Valid causal sentence.", "50010")]

        dag.add_edge(dag.target_cid, d1_start, s)
        dag.add_edge(d1_start, lm, s)
        dag.add_edge(dag.target_cid, d1_other, s)
        dag.add_edge(d1_other, d2_echo, s)
        dag.add_edge(d2_echo, lm, s)
        dag.add_edge(lm, dag.disease_cid, s)

        paths = _enumerate_raw_paths(dag)
        self.assertEqual(len(paths), 1)
        path_nodes = [paths[0][0]["left"], *[h["right"] for h in paths[0]]]
        self.assertIn("CHAN1-mediated ion current", path_nodes)  # depth == 1 Start preserved
        self.assertNotIn("CHAN1-mediated action potential", path_nodes)  # depth == 2 echo pruned


class TestCloseDepth3FrontiersAndAllowOncologyPropagation(unittest.TestCase):
    def test_close_depth3_frontiers_caps_at_5_nodes_15_pairs_zero_proposals_and_skips_elapsed_650(self):
        class StubRet:
            def __init__(self):
                self.searched_pairs: list[tuple[list[str], list[str], bool]] = []

            def search_edge_sentences(self, left_forms, right_forms, as_of, *, allow_oncology=True, **_kw):
                self.searched_pairs.append((list(left_forms), list(right_forms), allow_oncology))
                return [
                    {
                        "sentence": f"{left_forms[0]} promotes {right_forms[0]} in tissue.",
                        "pmid": "60001",
                        "doi": "",
                        "date": "2019-01-01",
                    }
                ]

        class StubClients:
            pass

        class ZeroPropVerifyLLM:
            stats = {"key_pool_size": 1}

            def __init__(self):
                self.calls = 0

            def ask_json(self, prompt, thinking=False):
                self.calls += 1
                edges = []
                # Return forward_promotes for all candidate edges in the batch
                for line in prompt.splitlines():
                    if line.startswith("Edge "):
                        e_idx = int(line.split(":")[0].split()[1])
                        edges.append(
                            {
                                "edge_index": e_idx,
                                "is_tautology": False,
                                "is_downstream_complication_detour": False,
                                "sentences": [{"i": 0, "label": "forward_promotes"}],
                            }
                        )
                return {"edges": edges}

        dag = EvidenceDAG("KINX", ["KINX"], "Tissue Fibrosis", ["Tissue Fibrosis"], "D000001", date(2020, 1, 1))
        dag.disease_trees = ["C06.552"]  # non-C04
        n1 = dag.upsert_node("STAT3 activation", kind="start")
        n2 = dag.upsert_node("TGF-beta1 induction", kind="intermediate")
        s = [_rel_sent("Causal relation in tissue.", "60000")]
        dag.add_edge(dag.target_cid, n1, s)
        dag.add_edge(n1, n2, s)
        dag.expanded.update({dag.target_cid, n1, n2})

        # Create 6 unexpanded depth-3 non-glue nodes + 1 depth-3 glue node + 1 already-expanded depth-3 node
        d3_cids = []
        for i in range(6):
            cid = dag.upsert_node(f"Fibroblast effector E{i}", kind="intermediate")
            dag.add_edge(n2, cid, s)
            d3_cids.append(cid)
        d3_glue = dag.upsert_node("Apoptosis", kind="intermediate")
        dag.add_edge(n2, d3_glue, s)
        d3_exp = dag.upsert_node("Already expanded effector", kind="intermediate")
        dag.add_edge(n2, d3_exp, s)
        dag.expanded.add(d3_exp)

        # Create 3 uncovered active landmarks
        lm_cids = []
        for j in range(3):
            lm = dag.upsert_node(f"Pathogenic landmark L{j}", kind="landmark")
            dag.add_edge(lm, dag.disease_cid, s)
            lm_cids.append(lm)

        ret = StubRet()
        ret.clients = StubClients()
        llm = ZeroPropVerifyLLM()
        eval_pairs = set(dag.edges.keys())

        # Case A: Elapsed >= 650s -> MUST skip completely with 0 searches and 0 LLM calls
        added_skip = _close_depth3_frontiers(
            dag,
            llm,
            ret,
            target="KINX",
            disease="Tissue Fibrosis",
            target_forms=["KINX"],
            disease_forms=["Tissue Fibrosis"],
            mesh="D000001",
            as_of=date(2020, 1, 1),
            active_landmark_cids=lm_cids,
            evaluated_pairs=eval_pairs,
            t_start=time.monotonic() - 655.0,
            allow_oncology=False,
        )
        self.assertEqual(added_skip, 0)
        self.assertEqual(len(ret.searched_pairs), 0)
        self.assertEqual(llm.calls, 0)

        # Case B: Normal elapsed -> caps at <= 5 depth-3 non-glue nodes * (disease + 2 uncovered landmarks) = 15 pairs!
        added = _close_depth3_frontiers(
            dag,
            llm,
            ret,
            target="KINX",
            disease="Tissue Fibrosis",
            target_forms=["KINX"],
            disease_forms=["Tissue Fibrosis"],
            mesh="D000001",
            as_of=date(2020, 1, 1),
            active_landmark_cids=lm_cids,
            evaluated_pairs=eval_pairs,
            t_start=time.monotonic(),
            allow_oncology=False,
        )
        self.assertEqual(len(ret.searched_pairs), 15)
        self.assertEqual(added, 15)
        self.assertTrue(all(ao is False for _, _, ao in ret.searched_pairs))
        # Ensure glue and already-expanded nodes were never queried
        queried_lefts = {lf[0] for lf, _, _ in ret.searched_pairs}
        self.assertNotIn("Apoptosis", queried_lefts)
        self.assertNotIn("Already expanded effector", queried_lefts)

        # Closed depth-3 chains now enumerate cleanly to Tissue Fibrosis!
        axes = extract_ranked_axes(dag, max_axes=8, direct_pair_count=5)
        self.assertGreaterEqual(len(axes), 1)
        self.assertTrue(any(len(ax["hops"]) in (4, 5) for ax in axes))

    def test_run_dag_chain_computes_and_propagates_allow_oncology_in_init_and_resume(self):
        class TrackRet:
            def __init__(self, trees):
                self.trees = trees
                self.stats = {}
                self.resolve_calls = 0
                self.harvest_allow_onco: list[bool | None] = []
                self.search_allow_onco: list[bool] = []
                self.clients = mock.MagicMock()
                self.clients.mesh_trees.return_value = trees

            def resolve_pair_lexicon(self, llm, target, mesh):
                self.resolve_calls += 1
                return {
                    "target": target,
                    "target_forms": [target],
                    "disease": "Epilepsy",
                    "disease_forms": ["Epilepsy"],
                    "disease_trees": list(self.trees),
                }

            def harvest_opening_pools(self, **kwargs):
                self.harvest_allow_onco.append(kwargs.get("allow_oncology"))
                return {
                    "intersection_papers": 0,
                    "target_papers": 1,
                    "disease_papers": 1,
                    "macro_context_terms": ["neuronal"],
                    "target_sentences": [{"sentence": "ENZY activates PAR1 in cortical neurons."}],
                    "disease_sentences": [{"sentence": "PAR1 drives cortical hyperexcitability in Epilepsy."}],
                    "date_audits": [],
                }

            def peek_outgoing_sentences(self, *args, **kwargs):
                return []

            def search_edge_sentences(self, left_forms, right_forms, as_of, **kwargs):
                self.search_allow_onco.append(kwargs.get("allow_oncology"))
                return []

            def get_concept_doc_count(self, forms, as_of):
                return 100

            def get_pair_co_count(self, fa, fb, as_of):
                return 1

        class MinLLM:
            stats = {"calls": 0, "thinking_calls": 0, "fast_calls": 0, "key_pool_size": 1}

            def ask_json(self, prompt, thinking=False):
                return {}

            def ask_text(self, prompt, thinking=False):
                return "Summary."

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "init_run"
            ret_non_c04 = TrackRet(["C10.228.140.490"])
            with mock.patch.object(dag_mod, "lookup_official_disease", return_value={"tree_numbers": ["C10.228.140.490"]}):
                run_dag_chain(
                    out_dir,
                    target="ENZY",
                    mesh="D004827",
                    as_of=date(2020, 1, 1),
                    mode="benchmark",
                    llm=MinLLM(),
                    retriever=ret_non_c04,
                )
            self.assertEqual(ret_non_c04.harvest_allow_onco, [False])
            self.assertTrue(ret_non_c04.search_allow_onco)
            self.assertTrue(all(v is False for v in ret_non_c04.search_allow_onco))

            # Resume run from saved dag_state.json + ends.json
            ret_resume = TrackRet(["C10.228.140.490"])
            with mock.patch.object(dag_mod, "lookup_official_disease", return_value={"tree_numbers": ["C10.228.140.490"]}):
                run_dag_chain(
                    out_dir,
                    target="ENZY",
                    mesh="D004827",
                    as_of=date(2020, 1, 1),
                    mode="benchmark",
                    llm=MinLLM(),
                    retriever=ret_resume,
                )
            self.assertEqual(ret_resume.search_allow_onco, [False])
            self.assertEqual(ret_resume.resolve_calls, 1)

            # C04 disease -> allow_oncology=True
            c04_dir = Path(tmp) / "c04_run"
            ret_c04 = TrackRet(["C04.588"])
            with mock.patch.object(dag_mod, "lookup_official_disease", return_value={"tree_numbers": ["C04.588"]}):
                run_dag_chain(
                    c04_dir,
                    target="ENZY",
                    mesh="D011471",
                    as_of=date(2020, 1, 1),
                    mode="benchmark",
                    llm=MinLLM(),
                    retriever=ret_c04,
                )
            self.assertEqual(ret_c04.harvest_allow_onco, [True])
            self.assertTrue(all(v is True for v in ret_c04.search_allow_onco))


class TestQuadrantGlueBudgetAndLandmarkDiversity(unittest.TestCase):
    def test_180k_carrier_h2o2_classified_q4_while_myocardial_fibrosis_stays_q1(self):
        h2o2_node = {
            "name": "Liver peroxisomal hydrogen peroxide generation",
            "doc_count": 210_000,
            "target_co": 45,
            "disease_co": 12,
            "max_affinity": 0.015,
        }
        self.assertTrue(is_generic_process_glue_node(h2o2_node["name"], "HAO1", "Migraine"))
        self.assertEqual(classify_node_quadrant(h2o2_node, "HAO1", "Migraine"), "Q4_universal_glue")

        # Even if previously cached as Q1 in a resumed state, >=180k generic glue reclassifies to Q4
        h2o2_cached = dict(h2o2_node, quadrant="Q1_specific_hub")
        self.assertEqual(classify_node_quadrant(h2o2_cached, "HAO1", "Migraine"), "Q4_universal_glue")

        fibrosis_node = {
            "name": "Myocardial fibrosis",
            "doc_count": 190_000,
            "target_co": 100,
            "disease_co": 800,
            "max_affinity": 0.02,
        }
        self.assertFalse(is_generic_process_glue_node(fibrosis_node["name"], "GUCY1A1", "Heart Failure"))
        self.assertEqual(classify_node_quadrant(fibrosis_node, "GUCY1A1", "Heart Failure"), "Q1_specific_hub")

    def test_4_pass_10pct_glue_budget_landmark_diversity_and_pass4_fallback(self):
        dag = EvidenceDAG("KINX", ["KINX"], "Autoimmune Disease", ["Autoimmune Disease"], "D008180", date(2020, 1, 1))
        s_hi = [_rel_sent("Strong direct causal link between mediators.", str(70000 + i)) for i in range(4)]
        s_lo = [_rel_sent("Supporting causal link between mediators.", "70099")]

        # Build 6 non-glue paths across 3 distinct landmarks + 2 glue-containing paths (even with high counts!)
        lms = []
        for idx, lm_name in enumerate(["Autoantibody production", "Type I interferon signature", "Glomerular ECM fibrosis"]):
            lm = dag.upsert_node(lm_name, kind="landmark")
            dag.nodes[lm].update({"doc_count": 2000, "target_co": 30, "disease_co": 120, "max_affinity": 0.05})
            dag.add_edge(lm, dag.disease_cid, s_hi)
            lms.append(lm)

        # Clean paths: 3 landmarks + 5 starts = 8 unique non-glue intermediate nodes total
        for idx in range(3):
            st_a = dag.upsert_node(f"Specific kinase signal A{idx}", kind="start")
            dag.nodes[st_a].update({"doc_count": 1500, "target_co": 40, "disease_co": 25, "max_affinity": 0.04})
            dag.add_edge(dag.target_cid, st_a, s_hi)
            dag.add_edge(st_a, lms[idx], s_hi)

            if idx < 2:
                st_b = dag.upsert_node(f"Specific receptor pathway B{idx}", kind="start")
                dag.nodes[st_b].update({"doc_count": 1800, "target_co": 35, "disease_co": 20, "max_affinity": 0.035})
                dag.add_edge(dag.target_cid, st_b, s_lo)
                dag.add_edge(st_b, lms[idx], s_lo)

        # Carrier-qualified glue paths that would push glue_pct to 1/9 = 11.1% > 10.0% if admitted!
        g1 = dag.upsert_node("B cell proliferation", kind="start")
        g2 = dag.upsert_node("Monocyte/macrophage apoptosis dysregulation", kind="start")
        dag.nodes[g1].update({"doc_count": 30_000, "target_co": 80, "disease_co": 90, "max_affinity": 0.08})
        dag.nodes[g2].update({"doc_count": 15_000, "target_co": 60, "disease_co": 70, "max_affinity": 0.07})
        dag.add_edge(dag.target_cid, g1, s_hi)
        dag.add_edge(g1, lms[0], s_hi)
        dag.add_edge(dag.target_cid, g2, s_hi)
        dag.add_edge(g2, lms[1], s_hi)

        axes = extract_ranked_axes(dag, max_axes=8, direct_pair_count=10)
        self.assertEqual(len(axes), 5)
        unique_mids = {h["right"] for ax in axes for h in ax["hops"][:-1]}
        glue_mids = [m for m in unique_mids if is_generic_process_glue_node(m, "KINX", "Autoimmune Disease")]
        glue_pct = 100.0 * len(glue_mids) / max(1, len(unique_mids))
        self.assertLessEqual(glue_pct, 10.0, f"Expected glue_pct <= 10.0%, got {glue_pct}: {glue_mids}")
        self.assertEqual(glue_mids, [])

        # Landmark diversity: first 3 selected axes MUST cover all 3 distinct landmarks!
        top3_landmarks = {ax["hops"][-1]["left"] for ax in axes[:3]}
        self.assertEqual(
            top3_landmarks,
            {"Autoantibody production", "Type I interferon signature", "Glomerular ECM fibrosis"},
        )

        # Adding a 9th non-glue node allows at most 1 glue node (1/10 = 10.0%) while still blocking the 2nd (2/11 = 18.2%)
        st_b2 = dag.upsert_node("Specific receptor pathway B2", kind="start")
        dag.nodes[st_b2].update({"doc_count": 1800, "target_co": 35, "disease_co": 20, "max_affinity": 0.035})
        dag.add_edge(dag.target_cid, st_b2, s_lo)
        dag.add_edge(st_b2, lms[2], s_lo)
        axes_10 = extract_ranked_axes(dag, max_axes=8, direct_pair_count=10)
        self.assertEqual(len(axes_10), 7)
        unique_mids_10 = {h["right"] for ax in axes_10 for h in ax["hops"][:-1]}
        glue_mids_10 = [m for m in unique_mids_10 if is_generic_process_glue_node(m, "KINX", "Autoimmune Disease")]
        self.assertLessEqual(100.0 * len(glue_mids_10) / len(unique_mids_10), 10.0)
        self.assertEqual(len(glue_mids_10), 1)

        # Pass-4 fallback: when ONLY glue paths exist in DAG, extract_ranked_axes must NOT collapse to 0 chains
        dag_only_glue = EvidenceDAG("KINX", ["KINX"], "Autoimmune Disease", ["Autoimmune Disease"], "D008180", date(2020, 1, 1))
        g_only = dag_only_glue.upsert_node("B cell proliferation", kind="start")
        dag_only_glue.nodes[g_only].update({"doc_count": 30_000, "target_co": 50, "disease_co": 50, "max_affinity": 0.05})
        dag_only_glue.add_edge(dag_only_glue.target_cid, g_only, s_hi)
        dag_only_glue.add_edge(g_only, dag_only_glue.disease_cid, s_hi)
        axes_fb = extract_ranked_axes(dag_only_glue, max_axes=4, direct_pair_count=5)
        self.assertEqual(len(axes_fb), 1)
        self.assertEqual(axes_fb[0]["hops"][0]["right"], "B cell proliferation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
