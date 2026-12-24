#!/usr/bin/env python3
"""Black-box cross-module acceptance tests for IndiChain v3.4 (`ontology + gates + retriever + dag`).

Exercises `run_dag_chain(...)` end-to-end with stubbed `LiveClients` and `LLM` on synthetic
target-agnostic scenarios verifying Bottlenecks A, B, and C together.
Runnable via both `python tests/test_v34_acceptance.py` and `pytest`.
"""
from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
CHAIN_DIR = ROOT / "chain"
if str(CHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(CHAIN_DIR))

from engine import dag as dag_mod  # noqa: E402
from engine import ontology as ont_mod  # noqa: E402
from engine import retriever as ret_mod  # noqa: E402
from engine.dag import run_dag_chain  # noqa: E402
from engine.gates import is_generic_process_glue_node  # noqa: E402
from libraries import Paper  # noqa: E402

_GENERIC_GLUE_KEYWORDS = (
    "reactive oxygen species",
    "endoplasmic reticulum stress",
    "glucose consumption",
    "lactate production",
    "glutamine metabolism",
    "cell proliferation",
    "apoptosis",
    "autophagy",
)


class _ScenarioClients:
    """Deterministic `LiveClients` stub serving scenario-specific papers and counts."""

    def __init__(
        self,
        *,
        disease_name: str,
        disease_trees: list[str],
        target_name: str,
        target_full_name: str,
        papers: list[Paper],
        doc_counts: dict[str, int] | None = None,
    ) -> None:
        self.disease_name = disease_name
        self.disease_trees = list(disease_trees)
        self.target_name = target_name
        self.target_full_name = target_full_name
        self.papers = list(papers)
        self.doc_counts = dict(doc_counts or {})
        self.date_audits: list[dict] = []
        self.queries: list[tuple[str, str]] = []

    def mesh_preferred_name(self, mesh_id: str) -> str:
        return self.disease_name

    def mesh_entry_terms(self, mesh_id: str) -> list[str]:
        return [self.disease_name]

    def mesh_trees(self, mesh_id: str) -> list[str]:
        return list(self.disease_trees)

    def uniprot(self, target: str) -> dict:
        return {"name": self.target_full_name, "aliases": [], "uniprot_id": "Q9SYN1"}

    def pubmed_hit_count(self, clause: str, as_of: date | None) -> int:
        low = clause.casefold()
        for key, val in self.doc_counts.items():
            if key.casefold() in low:
                return val
        return 1200

    def last_pubmed_count(self, query: str, as_of: date | None) -> int:
        return 5

    def search_papers(self, query: str, as_of: date | None = None, source: str = "pubmed", keep: int = 50) -> list[Paper]:
        self.queries.append((source, query))
        if source != "pubmed":
            return []
        if "NOT (cancer[tiab]" in query:
            return [
                p for p in self.papers
                if not re.search(r"\b(?:cancer|tumou?r|carcinoma|adenocarcinoma)\b", f"{p.title} {p.text}", re.IGNORECASE)
            ][:keep]
        return list(self.papers[:keep])

    def _bohrium(self, question: str, as_of: date | None = None, keep: int = 60, words=None) -> list[Paper]:
        return []


def _parse_edge_blocks(prompt: str) -> list[tuple[int, str, str, list[str]]]:
    """Parse candidate edge headers and candidate sentences from `_verify_candidate_edges_batch` prompt."""
    blocks: list[tuple[int, str, str, list[str]]] = []
    cur: tuple[int, str, str, list[str]] | None = None
    for line in prompt.splitlines():
        m = re.match(r"^Edge\s+(\d+):\s+(.+?)\s+===\(must drive/affect\)===>\s+(.+)$", line)
        if m:
            if cur is not None:
                blocks.append(cur)
            cur = (int(m.group(1)), m.group(2).strip(), m.group(3).strip(), [])
            continue
        ms = re.match(r"^\s+\[(\d+)\]\s+(.+)$", line)
        if ms and cur is not None:
            cur[3].append(ms.group(2).strip())
    if cur is not None:
        blocks.append(cur)
    return blocks


class _ScriptedLLM:
    """Deterministic `CodingPlanLLM`-compatible stub for `run_dag_chain`."""

    def __init__(
        self,
        *,
        starts: list[dict],
        landmarks: list[dict],
        branches: dict[str, list[dict]] | None = None,
        edge_rules: dict[tuple[str, str], str] | None = None,
        sentence_rules: list[tuple[str, str]] | None = None,
        default_edge_label: str = "forward_promotes",
    ) -> None:
        self.starts = list(starts)
        self.landmarks = list(landmarks)
        self.branches = dict(branches or {})
        self.edge_rules = dict(edge_rules or {})
        self.sentence_rules = list(sentence_rules or [])
        self.default_edge_label = default_edge_label
        self.stats = {"calls": 0, "thinking_calls": 0, "fast_calls": 0, "key_pool_size": 1, "model": "stub-llm"}

    def ask_json(self, prompt: str, thinking: bool = False) -> dict:
        self.stats["calls"] += 1
        self.stats["thinking_calls" if thinking else "fast_calls"] += 1

        if '"target_aliases"' in prompt:
            return {"target_aliases": [], "disease_aliases": []}
        if '"starts"' in prompt:
            return {"starts": self.starts}
        if '"landmarks"' in prompt:
            return {"landmarks": self.landmarks}
        if '"proposals"' in prompt:
            m = re.search(r"Current frontier node:\s+([^\n(]+)", prompt)
            node_name = m.group(1).strip() if m else ""
            return {"proposals": self.branches.get(node_name, [])}
        if "Evaluate each directed candidate edge" in prompt:
            edges_out = []
            for idx, left_nm, right_nm, sents in _parse_edge_blocks(prompt):
                pair_lbl = self.edge_rules.get((left_nm, right_nm))
                sent_labels = []
                for s_i, s_txt in enumerate(sents):
                    lbl = pair_lbl
                    for substr, forced_lbl in self.sentence_rules:
                        if substr.casefold() in s_txt.casefold():
                            lbl = forced_lbl
                            break
                    if lbl is None:
                        lbl = self.default_edge_label if pair_lbl is None else pair_lbl
                    if lbl == "skip":
                        lbl = "co-occurrence"
                    sent_labels.append({"i": s_i, "label": lbl})
                edges_out.append({
                    "edge_index": idx,
                    "is_tautology": False,
                    "is_downstream_complication_detour": False,
                    "sentences": sent_labels,
                })
            return {"edges": edges_out}
        return {}

    def ask_text(self, prompt: str, thinking: bool = False) -> str:
        self.stats["calls"] += 1
        self.stats["fast_calls"] += 1
        return "Deterministic acceptance synthesis."


def _run_acceptance_scenario(
    *,
    target: str,
    target_full_name: str,
    mesh: str,
    disease_name: str,
    disease_trees: list[str],
    papers: list[Paper],
    llm: _ScriptedLLM,
    doc_counts: dict[str, int] | None = None,
) -> tuple[dict, dict, dict]:
    clients = _ScenarioClients(
        disease_name=disease_name,
        disease_trees=disease_trees,
        target_name=target,
        target_full_name=target_full_name,
        papers=papers,
        doc_counts=doc_counts,
    )
    with (
        mock.patch.dict(os.environ, {"INDICHAIN_CACHE": "off", "BOHRIUM_API_KEY": ""}, clear=False),
        mock.patch.object(ret_mod, "_ensure_bohrium_key"),
        mock.patch.object(ret_mod, "resolve_ncbi_api_key", return_value=""),
        mock.patch.object(ont_mod, "_auto_build_official_target", return_value=None),
        mock.patch.object(ret_mod, "lookup_official_target", return_value=None),
        mock.patch.object(ret_mod, "lookup_official_disease", return_value=None),
        mock.patch.object(dag_mod, "lookup_official_disease", return_value=None),
        tempfile.TemporaryDirectory() as tmp,
    ):
        out_dir = Path(tmp) / "run"
        retriever = ret_mod.LiteratureRetriever(clients=clients, pubmed_workers=2)
        run_dag_chain(
            out_dir,
            target=target,
            mesh=mesh,
            as_of=date(2020, 1, 1),
            mode="benchmark",
            llm=llm,
            retriever=retriever,
        )
        axes_payload = json.loads((out_dir / "axes.json").read_text(encoding="utf-8"))
        dag_state = json.loads((out_dir / "dag_state.json").read_text(encoding="utf-8"))
        run_meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        return axes_payload, dag_state, run_meta


class TestV34BlackBoxAcceptance(unittest.TestCase):
    def test_scenario_1_non_oncology_rejects_oncology_only_evidence(self):
        papers = [
            Paper(
                "91001",
                "Protease SUBX1 cleavage study",
                "PRTXA cleaves SUBX1 in HT-29 colorectal adenocarcinoma cells.",
                date(2018, 3, 1),
                "pubmed",
                pmid="91001",
                journal="Biochem J",
            ),
            Paper(
                "91002",
                "Prostate Cancer-Associated PRTXA Profiling",
                "PRTXA cleaves SUBX2 in primary cultured cells.",
                date(2018, 4, 1),
                "pubmed",
                pmid="91002",
                journal="J Proteome Res",
            ),
            Paper(
                "91003",
                "Cortical hyperexcitability in Focal Seizures",
                "Cortical hyperexcitability triggers recurrent Focal Seizures in mammalian cortex.",
                date(2018, 5, 1),
                "pubmed",
                pmid="91003",
                journal="Epilepsia",
            ),
        ]
        llm = _ScriptedLLM(
            starts=[
                {"name": "SUBX1 cleavage", "forms": ["SUBX1 cleavage", "SUBX1"], "source_ids": [0]},
                {"name": "SUBX2 cleavage", "forms": ["SUBX2 cleavage", "SUBX2"], "source_ids": [1]},
            ],
            landmarks=[
                {"name": "Cortical hyperexcitability", "forms": ["Cortical hyperexcitability"], "source_ids": [0]},
            ],
        )
        axes_payload, _state, _meta = _run_acceptance_scenario(
            target="PRTXA",
            target_full_name="Synthetic protease A",
            mesh="D990001",
            disease_name="Focal Seizures",
            disease_trees=["C10.228.140.490"],
            papers=papers,
            llm=llm,
        )
        self.assertEqual(axes_payload["risk_scorecard"]["clean_strict_causal_chains"], 0)
        self.assertEqual(axes_payload["axes"], [])
        reasons = {r["reason"] for r in axes_payload["rejected_edges"]}
        self.assertIn("organ_mismatch:oncology_evidence_only", reasons)

    def test_scenario_2_non_oncology_mixed_tnf_and_benign_adenoma_preserved(self):
        papers = [
            Paper(
                "92001",
                "Glioblastoma ENZYB inhibition",
                "ENZYB inhibits TNF receptor signaling in glioblastoma xenografts.",
                date(2018, 1, 10),
                "pubmed",
                pmid="92001",
                journal="Cancer Res",
            ),
            Paper(
                "92002",
                "Kupffer cell tumor necrosis factor signaling",
                "ENZYB activates tumor necrosis factor receptor signaling in Kupffer cells.",
                date(2018, 2, 10),
                "pubmed",
                pmid="92002",
                journal="J Immunol",
                study_level="Human Sample",
            ),
            Paper(
                "92003",
                "Benign hepatic adenoma versus hepatocellular carcinoma",
                "Tumor necrosis factor receptor signaling drives ductular reaction in benign hepatic adenoma tissue.",
                date(2018, 3, 10),
                "pubmed",
                pmid="92003",
                journal="Endocr Relat Cancer",
                study_level="Human Sample",
            ),
            Paper(
                "92004",
                "Ductular reaction in Chronic Cholestasis",
                "Ductular reaction promotes periportal injury in Chronic Cholestasis.",
                date(2018, 4, 10),
                "pubmed",
                pmid="92004",
                journal="Hepatology",
                study_level="Human/Clinical",
            ),
        ]
        llm = _ScriptedLLM(
            starts=[
                {"name": "TNF receptor signaling", "forms": ["tumor necrosis factor receptor signaling", "TNF receptor"], "source_ids": [0]},
            ],
            landmarks=[
                {"name": "Ductular reaction", "forms": ["ductular reaction"], "source_ids": [0]},
            ],
            sentence_rules=[
                ("glioblastoma xenografts", "forward_inhibits"),
            ],
        )
        axes_payload, _state, _meta = _run_acceptance_scenario(
            target="ENZYB",
            target_full_name="Synthetic enzyme B",
            mesh="D990002",
            disease_name="Chronic Cholestasis",
            disease_trees=["C06.552.150"],
            papers=papers,
            llm=llm,
        )
        self.assertGreaterEqual(axes_payload["risk_scorecard"]["clean_strict_causal_chains"], 1)
        self.assertEqual(axes_payload["risk_scorecard"]["net_promotes_chains"], 1)
        kept_pmids = {
            s["pmid"]
            for ax in axes_payload["axes"]
            for h in ax["hops"]
            for s in h["sentences"]
        }
        self.assertNotIn("92001", kept_pmids)
        self.assertIn("92002", kept_pmids)
        self.assertIn("92003", kept_pmids)

    def test_scenario_3_dense_network_glue_budget_and_180k_q4_classification(self):
        starts_spec = [
            ("B cell proliferation", "B cell proliferation"),
            ("Hepatic peroxisomal hydrogen peroxide generation", "Hepatic peroxisomal hydrogen peroxide generation"),
            ("Kinase signal K1", "Kinase signal K1"),
            ("Receptor pathway R1", "Receptor pathway R1"),
        ]
        landmarks_spec = [
            ("Autoantibody deposition", "Autoantibody deposition"),
            ("Interferon signature", "Interferon signature"),
            ("Vascular ECM fibrosis", "Vascular ECM fibrosis"),
        ]
        papers: list[Paper] = []
        pid = 93000
        for s_nm, s_f in starts_spec:
            pid += 1
            papers.append(
                Paper(str(pid), f"KINZ {s_nm}", f"KINZ activates {s_f} in human immune tissue.", date(2018, 1, 1), "pubmed", pmid=str(pid), study_level="Human Sample")
            )
            for lm_nm, lm_f in landmarks_spec:
                pid += 1
                papers.append(
                    Paper(str(pid), f"{s_nm} to {lm_nm}", f"{s_f} drives {lm_f} during vascular injury.", date(2018, 2, 1), "pubmed", pmid=str(pid), study_level="Human Sample")
                )
        for lm_nm, lm_f in landmarks_spec:
            pid += 1
            papers.append(
                Paper(str(pid), f"{lm_nm} in vasculitis", f"{lm_f} causes Autoimmune Vasculitis.", date(2018, 3, 1), "pubmed", pmid=str(pid), study_level="Human/Clinical")
            )
        # Depth-2 specific intermediates yielding >= 8 unique non-glue intermediate nodes
        d2_nodes = [
            ("Cytokine axis C1", "Cytokine axis C1"),
            ("Chemokine axis C2", "Chemokine axis C2"),
            ("Complement axis C3", "Complement axis C3"),
        ]
        for idx, (d2_nm, d2_f) in enumerate(d2_nodes):
            src_nm, src_f = starts_spec[2 + (idx % 2)]
            lm_nm, lm_f = landmarks_spec[idx]
            pid += 1
            papers.append(
                Paper(str(pid), f"{src_nm} {d2_nm}", f"{src_f} induces {d2_f} in endothelial cells.", date(2018, 4, 1), "pubmed", pmid=str(pid), study_level="Human Sample")
            )
            pid += 1
            papers.append(
                Paper(str(pid), f"{d2_nm} {lm_nm}", f"{d2_f} promotes {lm_f} in human vessels.", date(2018, 5, 1), "pubmed", pmid=str(pid), study_level="Human Sample")
            )

        llm = _ScriptedLLM(
            starts=[{"name": nm, "forms": [f], "source_ids": [0]} for nm, f in starts_spec],
            landmarks=[{"name": nm, "forms": [f], "source_ids": [0]} for nm, f in landmarks_spec],
            branches={
                "Kinase signal K1": [
                    {"name": "Cytokine axis C1", "forms": ["Cytokine axis C1"], "source_ids": [0]},
                    {"name": "Complement axis C3", "forms": ["Complement axis C3"], "source_ids": [0]},
                ],
                "Receptor pathway R1": [
                    {"name": "Chemokine axis C2", "forms": ["Chemokine axis C2"], "source_ids": [0]},
                ],
            },
        )
        doc_counts = {
            "Hepatic peroxisomal hydrogen peroxide generation": 220_000,
            "B cell proliferation": 35_000,
            "Kinase signal K1": 1500,
            "Receptor pathway R1": 1600,
            "Cytokine axis C1": 1400,
            "Chemokine axis C2": 1400,
            "Complement axis C3": 1400,
            "Autoantibody deposition": 1800,
            "Interferon signature": 1800,
            "Vascular ECM fibrosis": 1800,
        }
        axes_payload, dag_state, _meta = _run_acceptance_scenario(
            target="KINZ",
            target_full_name="Synthetic kinase Z",
            mesh="D990003",
            disease_name="Autoimmune Vasculitis",
            disease_trees=["C20.111"],
            papers=papers,
            llm=llm,
            doc_counts=doc_counts,
        )
        axes = axes_payload["axes"]
        self.assertGreaterEqual(len(axes), 3)

        h2o2_nodes = [
            nd for nd in dag_state["nodes"].values()
            if nd["name"] == "Hepatic peroxisomal hydrogen peroxide generation"
        ]
        self.assertTrue(h2o2_nodes)
        self.assertEqual(h2o2_nodes[0].get("quadrant"), "Q4_universal_glue")

        unique_mids = {h["right"] for ax in axes for h in ax["hops"][:-1]}
        glue_mids = [
            m for m in unique_mids
            if is_generic_process_glue_node(m, "KINZ", "Autoimmune Vasculitis")
            or any(kw in m.casefold() for kw in _GENERIC_GLUE_KEYWORDS)
        ]
        glue_pct = 100.0 * len(glue_mids) / max(1, len(unique_mids))
        self.assertLessEqual(glue_pct, 10.0, f"Expected glue_pct <= 10.0%, got {glue_pct}: {glue_mids}")

    def test_scenario_4_bipolar_rejection_depth3_closure_and_feedback_suppression(self):
        # 4 verified starts (expanded in Wave 1), 8 depth-2 nodes (expanded in Waves 2-3 -> MAX_EXPANSIONS=12),
        # leaving `Myofibroblast collagen crosslinking` unexpanded at depth=3 for `_close_depth3_frontiers`,
        # alongside 3-node cycle A(STATX) -> M(RORX) -> B(Cytokine Y17) with feedback B -> A.
        papers = [
            Paper("94001", "Bipolar trap", "REGX modulates macrophage M1/M2 polarization in tissue.", date(2018, 1, 1), "pubmed", pmid="94001"),
            Paper("94002", "Start A", "REGX drives STATX phosphorylation in helper T cells.", date(2018, 1, 2), "pubmed", pmid="94002", study_level="Human Sample"),
            Paper("94003", "Start B", "REGX promotes Cytokine Y17 secretion in helper T cells.", date(2018, 1, 3), "pubmed", pmid="94003", study_level="Human Sample"),
            Paper("94004", "Start S3", "REGX activates Kinase S3 cascade in fibroblasts.", date(2018, 1, 4), "pubmed", pmid="94004", study_level="Human Sample"),
            Paper("94005", "Start S4", "REGX induces Receptor S4 expression in fibroblasts.", date(2018, 1, 5), "pubmed", pmid="94005", study_level="Human Sample"),
            Paper("94006", "Forward A->M", "STATX phosphorylation activates RORX transcriptional activation in lymphocytes.", date(2018, 2, 1), "pubmed", pmid="94006", study_level="Human Sample"),
            Paper("94007", "Forward M->B", "RORX transcriptional activation drives Cytokine Y17 secretion in lymphocytes.", date(2018, 2, 2), "pubmed", pmid="94007", study_level="Human Sample"),
            Paper("94008", "Feedback B->A", "Cytokine Y17 secretion feeds back onto STATX phosphorylation in vitro.", date(2018, 2, 3), "pubmed", pmid="94008", study_level="In Vitro Cell"),
            Paper("94009", "B->Landmark", "Cytokine Y17 secretion promotes Dermal ECM remodeling in tissue.", date(2018, 2, 4), "pubmed", pmid="94009", study_level="Human Sample"),
            Paper("94010", "M->D3", "RORX transcriptional activation induces Myofibroblast collagen crosslinking in dermis.", date(2018, 2, 5), "pubmed", pmid="94010", study_level="Human Sample"),
            Paper("94011", "D3->Landmark2", "Myofibroblast collagen crosslinking accelerates Tissue stiffness progression in fibrotic skin.", date(2018, 2, 6), "pubmed", pmid="94011", study_level="Human Sample"),
            Paper("94012", "Landmark1->Disease", "Dermal ECM remodeling drives Organ Fibrosis progression.", date(2018, 2, 7), "pubmed", pmid="94012", study_level="Human/Clinical"),
            Paper("94013", "Landmark2->Disease", "Tissue stiffness progression drives Organ Fibrosis severity.", date(2018, 2, 8), "pubmed", pmid="94013", study_level="Human/Clinical"),
        ]
        # 7 filler depth-2 nodes under S2, S3, S4 so Waves 2-3 hit MAX_EXPANSIONS=12 before D3 (`depth=3`) is popped
        filler_branches: dict[str, list[dict]] = {
            "STATX phosphorylation": [
                {"name": "RORX transcriptional activation", "forms": ["RORX transcriptional activation"], "source_ids": [0]},
            ],
            "RORX transcriptional activation": [
                {"name": "Myofibroblast collagen crosslinking", "forms": ["Myofibroblast collagen crosslinking"], "source_ids": [0]},
                {"name": "Cytokine Y17 secretion", "forms": ["Cytokine Y17 secretion"], "source_ids": [0]},
            ],
            "Cytokine Y17 secretion": [],
            "Kinase S3 cascade": [],
            "Receptor S4 expression": [],
        }
        pid = 94100
        for idx, parent in enumerate(["Cytokine Y17 secretion", "Kinase S3 cascade", "Receptor S4 expression"]):
            count = 2 if idx == 0 else 3
            for k in range(count):
                if idx == 0 and k == 1:
                    break
                pid += 1
                nm = f"Pathway node P{idx}_{k}"
                filler_branches[parent].append({"name": nm, "forms": [nm], "source_ids": [0]})
                papers.append(
                    Paper(str(pid), f"{parent} {nm}", f"{parent} activates {nm} in stromal cells.", date(2018, 3, 1), "pubmed", pmid=str(pid))
                )
        # Ensure 8 depth-2 nodes total (RORX + 1 under Cytokine Y17 + 3 under S3 + 3 under S4 = 8)
        # Add 1 more under Cytokine Y17 so depth-2 count == 8
        pid += 1
        filler_branches["Cytokine Y17 secretion"].append({"name": "Pathway node P0_1", "forms": ["Pathway node P0_1"], "source_ids": [0]})
        papers.append(
            Paper(str(pid), "Cytokine Y17 P0_1", "Cytokine Y17 secretion activates Pathway node P0_1 in stromal cells.", date(2018, 3, 2), "pubmed", pmid=str(pid))
        )

        llm = _ScriptedLLM(
            starts=[
                {"name": "Macrophage M1/M2 polarization", "forms": ["M1/M2 polarization"], "source_ids": [0]},
                {"name": "STATX phosphorylation", "forms": ["STATX phosphorylation"], "source_ids": [0]},
                {"name": "Cytokine Y17 secretion", "forms": ["Cytokine Y17 secretion"], "source_ids": [0]},
                {"name": "Kinase S3 cascade", "forms": ["Kinase S3 cascade"], "source_ids": [0]},
                {"name": "Receptor S4 expression", "forms": ["Receptor S4 expression"], "source_ids": [0]},
            ],
            landmarks=[
                {"name": "Dermal ECM remodeling", "forms": ["Dermal ECM remodeling"], "source_ids": [0]},
                {"name": "Tissue stiffness progression", "forms": ["Tissue stiffness progression"], "source_ids": [0]},
            ],
            branches=filler_branches,
            edge_rules={
                ("STATX phosphorylation", "Cytokine Y17 secretion"): "reverse_causal",
            },
        )
        axes_payload, _state, run_meta = _run_acceptance_scenario(
            target="REGX",
            target_full_name="Synthetic regulator X",
            mesh="D990004",
            disease_name="Organ Fibrosis",
            disease_trees=["C06.552"],
            papers=papers,
            llm=llm,
        )

        # 1. Bipolar collapsed proposal blocked
        self.assertGreaterEqual(run_meta["proposal_grounding_audit"].get("bipolar_blocked", 0), 1)
        all_nodes_in_axes = {
            nm
            for ax in axes_payload["axes"]
            for h in ax["hops"]
            for nm in (h["left"], h["right"])
        }
        self.assertNotIn("Macrophage M1/M2 polarization", all_nodes_in_axes)

        # 2. 3-node feedback edge B -> A suppressed while forward A -> M -> B preserved
        all_hops = [(h["left"], h["right"]) for ax in axes_payload["axes"] for h in ax["hops"]]
        self.assertNotIn(("Cytokine Y17 secretion", "STATX phosphorylation"), all_hops)
        self.assertIn(("STATX phosphorylation", "RORX transcriptional activation"), all_hops)
        self.assertIn(("RORX transcriptional activation", "Cytokine Y17 secretion"), all_hops)

        # 3. Depth-3 non-glue node closed via `_close_depth3_frontiers` into exported axes
        self.assertIn(("Myofibroblast collagen crosslinking", "Tissue stiffness progression"), all_hops)


if __name__ == "__main__":
    unittest.main(verbosity=2)
