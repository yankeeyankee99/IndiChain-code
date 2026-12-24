from __future__ import annotations

from datetime import date
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "chain"))

from engine.dag import (  # noqa: E402
    EvidenceDAG,
    _close_depth3_frontiers,
    _enumerate_raw_paths,
    _verify_candidate_edges_batch,
    annotate_axes_and_build_risk_card,
    extract_ranked_axes,
)
from engine.gates import (  # noqa: E402
    entity_in_sentence,
    is_bipolar_collapsed_node,
    is_generic_process_glue_node,
    is_oncology_text,
)
from engine.retriever import LiteratureRetriever  # noqa: E402


def _rel_sent(txt: str = "A drives B.", pmid: str = "1") -> list[dict]:
    return [{
        "sentence": txt,
        "pmid": pmid,
        "doi": "",
        "date": "2020-01-01",
        "relation": "related",
        "sub_relation": "causal_promotes",
        "polarity": "+",
    }]


class _StubLLM:
    def __init__(self, reply: dict | None = None) -> None:
        self._reply = reply
        self.stats = {"key_pool_size": 1, "calls": 0, "thinking_calls": 0, "fast_calls": 0, "retries": 0}

    def ask_json(self, prompt: str, thinking: bool = False) -> dict:
        self.stats["calls"] += 1
        if self._reply is not None:
            return self._reply
        n = prompt.count("Edge ")
        return {
            "edges": [
                {
                    "edge_index": i,
                    "is_tautology": False,
                    "is_downstream_complication_detour": False,
                    "sentences": [{"i": 0, "label": "forward_promotes"}],
                }
                for i in range(n)
            ]
        }


class _StubClients:
    def mesh_trees(self, mesh: str) -> list[str]:
        return []


class _StubRetriever:
    def __init__(self, sents_by_pair: dict[tuple[str, str], list[dict]]) -> None:
        self.clients = _StubClients()
        self.sents_by_pair = sents_by_pair
        self.calls: list[tuple[str, str, bool | None]] = []

    def search_edge_sentences(self, lf: list[str], rf: list[str], as_of: date | None, **kw) -> list[dict]:
        self.calls.append((lf[0], rf[0], kw.get("allow_oncology")))
        return list(self.sents_by_pair.get((lf[0], rf[0]), []))


class TestV34ChallengerProbes(unittest.TestCase):
    def test_bottleneck_a_oncology_text_boundaries(self) -> None:
        self.assertFalse(is_oncology_text("TNF"))
        self.assertFalse(is_oncology_text("Tumor necrosis factor-alpha"))
        self.assertFalse(is_oncology_text("benign pituitary adenoma"))
        self.assertFalse(is_oncology_text("HepG2"))
        self.assertFalse(is_oncology_text("Caco-2"))
        self.assertTrue(is_oncology_text("adenocarcinoma"))
        self.assertTrue(is_oncology_text("glioblastoma"))
        self.assertTrue(is_oncology_text("WPMY1"))
        self.assertTrue(is_oncology_text("HT-29"))
        self.assertTrue(is_oncology_text("HepG2 xenograft"))
        self.assertTrue(is_oncology_text("HepG2 hepatocellular carcinoma"))
        self.assertTrue(is_oncology_text("Caco-2 colorectal carcinoma"))

    def test_bottleneck_a_mixed_oncology_keeps_clean_polarity(self) -> None:
        bundle = [{
            "u": "A",
            "v": "B",
            "left_name": "KLK4",
            "right_name": "PAR1",
            "left_forms": ["KLK4"],
            "right_forms": ["PAR1"],
            "raw_sentences": [
                {"sentence": "KLK4 inhibits PAR1 in normal kidney epithelial cells.", "pmid": "1", "date": "2020-01-01", "title": "Kidney physiology"},
                {"sentence": "KLK4 activates PAR1 in prostate cancer cells.", "pmid": "2", "date": "2020-01-01", "title": "Prostate cancer"},
                {"sentence": "KLK4 cleaves PAR1 in HT-29 cells.", "pmid": "3", "date": "2020-01-01", "title": "Colon study"},
                {"sentence": "KLK4 promotes PAR1 signaling in adenocarcinoma.", "pmid": "4", "date": "2020-01-01", "title": "Adenocarcinoma"},
            ],
        }]
        llm = _StubLLM({"edges": [{
            "edge_index": 0,
            "is_tautology": False,
            "is_downstream_complication_detour": False,
            "sentences": [
                {"i": 0, "label": "forward_inhibits"},
                {"i": 1, "label": "forward_promotes"},
                {"i": 2, "label": "forward_promotes"},
                {"i": 3, "label": "forward_promotes"},
            ],
        }]})
        res = _verify_candidate_edges_batch(
            llm, target="KLK4", disease="Epilepsy", edge_bundles=bundle, disease_forms=["Epilepsy"], allow_oncology=False
        )
        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([s["pmid"] for s in res[0]["kept_sentences"]], ["1"])
        axes = [{"tier": "consensus_core", "hops": [
            {"left": "KLK4", "right": "PAR1", "sentences": res[0]["kept_sentences"]},
            {"left": "PAR1", "right": "Epilepsy", "sentences": _rel_sent(pmid="9")},
        ]}]
        annotate_axes_and_build_risk_card(axes, target="KLK4", disease="Epilepsy")
        self.assertEqual(axes[0]["hops"][0]["hop_polarity"], "-")

    def test_bottleneck_a_mixed_oncology_preserves_non_oncology_denied_before_cap(self) -> None:
        """Repro: SENTENCE_CAP=5 slices before dropping oncology `related` rows, silently evicting a non-oncology `denied` row at index 5."""
        bundle = [{
            "u": "A",
            "v": "B",
            "left_name": "KLK4",
            "right_name": "PAR1",
            "left_forms": ["KLK4"],
            "right_forms": ["PAR1"],
            "raw_sentences": [
                {"sentence": "KLK4 activates PAR1 in normal kidney epithelial cells.", "pmid": "1", "date": "2020-01-01", "title": "Kidney physiology"},
                {"sentence": "KLK4 activates PAR1 in prostate cancer cells.", "pmid": "2", "date": "2020-01-01", "title": "Prostate cancer"},
                {"sentence": "KLK4 cleaves PAR1 in HT-29 cells.", "pmid": "3", "date": "2020-01-01", "title": "Colon study"},
                {"sentence": "KLK4 promotes PAR1 signaling in adenocarcinoma.", "pmid": "4", "date": "2020-01-01", "title": "Adenocarcinoma"},
                {"sentence": "KLK4 drives PAR1 in glioblastoma cells.", "pmid": "5", "date": "2020-01-01", "title": "Brain tumor"},
                {"sentence": "KLK4 did not alter PAR1 in primary neurons.", "pmid": "6", "date": "2020-01-01", "title": "Primary neurons"},
            ],
        }]
        llm = _StubLLM({"edges": [{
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
        }]})
        res = _verify_candidate_edges_batch(
            llm, target="KLK4", disease="Epilepsy", edge_bundles=bundle, disease_forms=["Epilepsy"], allow_oncology=False
        )
        self.assertEqual(res[0]["status"], "ok")
        self.assertEqual([s["pmid"] for s in res[0]["kept_sentences"]], ["1", "6"])

    def test_bottleneck_a_strict_case_symbols(self) -> None:
        self.assertFalse(entity_in_sentence("RhoA activates ROCK2.", ["RHO", "Rhodopsin"], strict_case_symbols=("RHO",)))
        self.assertFalse(entity_in_sentence("Rho-mediated contractility.", ["RHO", "Rhodopsin"], strict_case_symbols=("RHO",)))
        self.assertTrue(entity_in_sentence("RHO mutations cause retinitis.", ["RHO", "Rhodopsin"], strict_case_symbols=("RHO",)))

    def test_bottleneck_a_strict_symbols_mixed_case_target(self) -> None:
        """Repro: _strict_symbols_for drops mixed-case short targets like 'Rho'."""
        dis = {"target": "Rho", "disambig_terms": ["Rhodopsin"]}
        self.assertEqual(LiteratureRetriever._strict_symbols_for(["Rho", "Rhodopsin"], dis), ("RHO",))

    def test_bottleneck_b_bipolar_expected_boundaries(self) -> None:
        self.assertTrue(is_bipolar_collapsed_node("Pro-inflammatory and anti-inflammatory cytokine imbalance"))
        self.assertTrue(is_bipolar_collapsed_node("Th1/Th2/Th17 differentiation"))
        self.assertFalse(is_bipolar_collapsed_node("Na+/K+-ATPase inhibition"))
        self.assertFalse(is_bipolar_collapsed_node("IL-17 and IL-21 secretion"))
        self.assertFalse(is_bipolar_collapsed_node("TGF-beta1/Smad3 signaling activation"))
        self.assertFalse(is_bipolar_collapsed_node("Oxidative stress and antioxidant depletion"))
        self.assertFalse(is_bipolar_collapsed_node("Receptor activation and internalization"))

    def test_bottleneck_b_bipolar_false_positives_on_scoped_inhibition(self) -> None:
        """Repro: '<NegAction> of <A> and <B> <PosAction>' is falsely flagged as bipolar."""
        self.assertFalse(is_bipolar_collapsed_node("Suppression of NLRP3 inflammasome and caspase-1 activation"))
        self.assertFalse(is_bipolar_collapsed_node("Inhibition of JAK1 and STAT3 activation"))
        self.assertFalse(is_bipolar_collapsed_node("Blockade of IL-17 and IL-21 induction"))

    def test_bottleneck_b_bipolar_false_positives_on_single_entity_qualifiers(self) -> None:
        """Repro: single-enzyme hyphenation and lineage slash with qualifier trigger false positives."""
        self.assertFalse(is_bipolar_collapsed_node("Monocyte/macrophage polarization"))
        self.assertFalse(is_bipolar_collapsed_node("Angiotensin-converting enzyme imbalance"))

    def test_bottleneck_b_bipolar_false_negatives_on_participles(self) -> None:
        """Repro: participle forms ('Increased X and decreased Y') bypass Pattern 2."""
        self.assertTrue(is_bipolar_collapsed_node("Increased IL-17 and decreased IL-10"))
        self.assertTrue(is_bipolar_collapsed_node("Upregulated STAT3 and downregulated STAT5"))
        self.assertTrue(is_bipolar_collapsed_node("Elevated FGF23 and reduced calcitriol"))

    def test_bottleneck_b_3node_feedback_and_depth3_closure(self) -> None:
        dag = EvidenceDAG("T", ["T"], "D", ["D"], "D000001", date(2024, 1, 1))
        a = dag.upsert_node("STAT3 activation", ["STAT3 activation"])
        m = dag.upsert_node("RORgt induction", ["RORgt induction"])
        b = dag.upsert_node("IL-17 secretion", ["IL-17 secretion"])
        dag.add_edge(dag.target_cid, a, _rel_sent(pmid="1"))
        dag.add_edge(dag.target_cid, b, _rel_sent(pmid="2"))
        dag.add_edge(a, m, _rel_sent(pmid="3"))
        dag.add_edge(m, b, _rel_sent(pmid="4"))
        dag.add_edge(b, a, _rel_sent(pmid="5"))
        dag.add_edge(b, dag.disease_cid, _rel_sent(pmid="6"))
        paths = _enumerate_raw_paths(dag)
        chains = [[e["left"] for e in p] + [p[-1]["right"]] for p in paths]
        self.assertIn(["T", "STAT3 activation", "RORgt induction", "IL-17 secretion", "D"], chains)
        self.assertIn(["T", "IL-17 secretion", "D"], chains)
        for ch in chains:
            self.assertNotEqual(ch[:3], ["T", "IL-17 secretion", "STAT3 activation"])

        # Depth-3 closure pair cap <= 15, elapsed guard, and 5-hop landmark path
        dag_d3 = EvidenceDAG("T", ["T"], "D", ["D"], "D000001", date(2024, 1, 1))
        x1 = dag_d3.upsert_node("X1", ["X1"])
        x2 = dag_d3.upsert_node("X2", ["X2"])
        x3 = dag_d3.upsert_node("X3", ["X3"])
        lm = dag_d3.upsert_node("Dermal fibrosis", ["Dermal fibrosis"], kind="landmark")
        dag_d3.add_edge(dag_d3.target_cid, x1, _rel_sent(pmid="1"))
        dag_d3.add_edge(x1, x2, _rel_sent(pmid="2"))
        dag_d3.add_edge(x2, x3, _rel_sent(pmid="3"))
        dag_d3.add_edge(lm, dag_d3.disease_cid, _rel_sent(pmid="4"))
        ret_skip = _StubRetriever({("X3", "Dermal fibrosis"): [{"sentence": "X3 drives Dermal fibrosis.", "pmid": "5", "date": "2020-01-01", "title": "Study"}]})
        self.assertEqual(
            _close_depth3_frontiers(
                dag_d3, _StubLLM(), ret_skip,
                target="T", disease="D", target_forms=["T"], disease_forms=["D"],
                mesh="D000001", as_of=date(2024, 1, 1),
                active_landmark_cids=[lm], evaluated_pairs=set(dag_d3.edges.keys()),
                t_start=time.monotonic() - 700.0,
            ),
            0,
        )
        added = _close_depth3_frontiers(
            dag_d3, _StubLLM(), ret_skip,
            target="T", disease="D", target_forms=["T"], disease_forms=["D"],
            mesh="D000001", as_of=date(2024, 1, 1),
            active_landmark_cids=[lm], evaluated_pairs=set(dag_d3.edges.keys()),
            t_start=time.monotonic(),
        )
        self.assertEqual(added, 1)
        axes_d3 = extract_ranked_axes(dag_d3)
        self.assertEqual(len(axes_d3), 1)
        self.assertEqual(len(axes_d3[0]["hops"]), 5)

    def test_bottleneck_c_glue_budget_and_fallback(self) -> None:
        dag = EvidenceDAG("T", ["T"], "D", ["D"], "D000001", date(2024, 1, 1))
        for p_i in range(2):
            m1 = dag.upsert_node(f"P{p_i}A", [f"P{p_i}A"])
            m2 = dag.upsert_node(f"P{p_i}B", [f"P{p_i}B"])
            m3 = dag.upsert_node(f"P{p_i}C", [f"P{p_i}C"])
            for c in (m1, m2, m3):
                dag.nodes[c].update({"doc_count": 5000, "target_co": 10, "disease_co": 10, "max_affinity": 0.01, "quadrant": "Q2_canonical_core"})
            dag.add_edge(dag.target_cid, m1, _rel_sent(pmid="1"))
            dag.add_edge(m1, m2, _rel_sent(pmid="2"))
            dag.add_edge(m2, m3, _rel_sent(pmid="3"))
            dag.add_edge(m3, dag.disease_cid, _rel_sent(pmid="4"))
        g1 = dag.upsert_node("B cell proliferation", ["B cell proliferation"])
        dag.nodes[g1].update({"doc_count": 50000, "target_co": 5, "disease_co": 5, "max_affinity": 0.005, "quadrant": "Q2_canonical_core"})
        dag.add_edge(dag.target_cid, g1, _rel_sent(pmid="5"))
        dag.add_edge(g1, dag.disease_cid, _rel_sent(pmid="6"))
        axes = extract_ranked_axes(dag)
        mids = {h["left"] for ax in axes for h in ax["hops"][1:]}
        self.assertNotIn("B cell proliferation", mids)

        # Pass-4 fallback when only glue paths exist
        dag_only = EvidenceDAG("T", ["T"], "D", ["D"], "D000001", date(2024, 1, 1))
        g_only = dag_only.upsert_node("B cell proliferation", ["B cell proliferation"])
        dag_only.add_edge(dag_only.target_cid, g_only, _rel_sent(pmid="5"))
        dag_only.add_edge(g_only, dag_only.disease_cid, _rel_sent(pmid="6"))
        self.assertEqual(len(extract_ranked_axes(dag_only)), 1)
        self.assertTrue(is_generic_process_glue_node("B cell proliferation"))


if __name__ == "__main__":
    unittest.main()
