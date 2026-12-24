#!/usr/bin/env python3
"""Offline deterministic unit tests for IndiChain v3.0 (pure-function gates + Shared Evidence DAG + v3.0 safeguards)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "chain"))

import cache
from libraries import Paper, _is_valid_wire_body
from engine.gates import (
    compile_stem_groups,
    concept_id,
    dedup_papers,
    entity_in_sentence,
    expand_forms,
    extract_linking_sentences,
    is_endpoint_echo_node,
    is_germline_mutation_node,
    is_proposal_grounded_in_sentences,
    is_study_aim_only_sentence,
    is_tautological_hop,
    is_verbatim_in_abstract,
    passes_paper_gate,
    shadow_fold,
    split_abstract_sentences,
)
from engine.dag import EvidenceDAG, annotate_axes_and_build_risk_card, classify_node_quadrant, extract_ranked_axes
from engine.ontology import check_anatomical_organ_mismatch
from engine.llm_client import CodingPlanLLM, extract_json_value, resolve_llm_endpoint_pool
from engine.render import render_html_report, render_markdown_report
from engine.retriever import build_disease_macro_terms, build_pubmed_concept_clause


def test_pubmed_epmc_overlap_dedup() -> None:
    """PubMed and Europe PMC returning the same paper must merge into ONE record with zero duplicate sentences."""
    abstract = (
        "Background: PCSK9 regulates hepatic cholesterol homeostasis. "
        "Gain-of-function mutations in PCSK9 cause autosomal dominant hypercholesterolaemia by reducing LDL receptor levels. "
        "Conclusion: Targeting PCSK9 lowers plasma LDL-C."
    )
    p_pubmed = Paper(
        paper_id="18663786",
        title="PCSK9 function and physiology.",
        text=abstract,
        published=date(2008, 7, 1),
        source="pubmed",
        doi="",
        pmid="18663786",
        journal="J Lipid Res",
        pub_type="Original Research",
        study_level="Human/Clinical",
    )
    p_epmc = Paper(
        paper_id="18663786",
        title="PCSK9 function and physiology",
        text=abstract,
        published=date(2008, 7, 1),
        source="epmc",
        doi="10.1194/jlr.cx00001-jlr200",
        pmid="18663786",
    )
    merged = dedup_papers([p_pubmed, p_epmc])
    assert len(merged) == 1, f"expected 1 deduplicated paper, got {len(merged)}"
    assert merged[0].pmid == "18663786"
    assert merged[0].doi == "10.1194/jlr.cx00001-jlr200"
    assert merged[0].journal == "J Lipid Res" and merged[0].study_level == "Human/Clinical"

    d_forms = expand_forms("Hypercholesterolemia")
    assert any("hypercholesterolaemia" == f.casefold() for f in d_forms), d_forms
    sents = extract_linking_sentences([p_pubmed, p_epmc], ["PCSK9"], d_forms, date(2009, 11, 1))
    assert len(sents) == 1, f"expected 1 unique sentence, got {len(sents)}"
    assert sents[0]["pmid"] == "18663786"
    assert sents[0]["doi"] == "10.1194/jlr.cx00001-jlr200"
    assert sents[0]["journal"] == "J Lipid Res"
    assert sents[0]["pub_type"] == "Original Research"
    assert sents[0]["study_level"] == "Human/Clinical"


def test_strict_day_cutoff_and_verbatim_gates() -> None:
    abstract = "PCSK9 promotes degradation of the hepatic LDL receptor in lysosomes."
    p_no_day = Paper("111", "Title A", abstract, None, "pubmed", "10.1000/xyz1", "111")
    assert not passes_paper_gate(p_no_day, date(2009, 11, 1))

    p_late = Paper("112", "Title B", abstract, date(2009, 11, 2), "pubmed", "10.1000/xyz2", "112")
    assert not passes_paper_gate(p_late, date(2009, 11, 1))

    p_ok = Paper("113", "Title C", abstract, date(2009, 11, 1), "pubmed", "10.1000/xyz3", "113")
    assert passes_paper_gate(p_ok, date(2009, 11, 1))

    assert is_verbatim_in_abstract(abstract, abstract)
    assert not is_verbatim_in_abstract("PCSK9 causes lysosomal degradation of hepatic LDL receptors.", abstract)


def test_short_acronym_boundary_safety() -> None:
    assert not entity_in_sentence("This search examined hepatic cells.", ["HC"])
    assert entity_in_sentence("Patients with familial HC exhibited elevated LDL.", ["HC"])


def test_three_layer_word_order_and_preposition_decoupling() -> None:
    """Display labels must match prepositional, passive, and inverted abstract sentences without relaxing verbatim checks."""
    f_clear = expand_forms("Hepatic LDL clearance")
    assert compile_stem_groups(f_clear), "expected core stem groups for multi-word concept"
    assert entity_in_sentence("Loss of LDLR impairs the clearance of plasma LDL by the liver.", f_clear)
    assert not entity_in_sentence("Hepatic triglycerides were measured in liver biopsies.", f_clear)

    f_rec = expand_forms("LDL receptor recycling")
    assert entity_in_sentence("Binding of PCSK9 prevents endosomal recycling of the LDL receptor to the cell surface.", f_rec)
    assert not entity_in_sentence("LDL receptor mRNA expression increased after statin treatment.", f_rec)

    f_c3 = expand_forms("Glomerular C3 deposition")
    assert entity_in_sentence("Immunofluorescence revealed mesangial and capillary deposits of C3 in the glomeruli.", f_c3)
    assert not entity_in_sentence("Glomerular filtration rate was stable without C3b cleavage.", f_c3)

    q = build_pubmed_concept_clause(f_clear)
    assert '"Hepatic LDL clearance"[tiab]' in q and " AND " in q, q

    f_imp = expand_forms("Hepatic LDL clearance impairment")
    assert entity_in_sentence("Gain-of-function PCSK9 reduces clearance of LDL by the liver.", f_imp)
    f_mem = expand_forms("Impaired LDLR recycling to plasma membrane", ["LDL receptor recycling"])
    assert entity_in_sentence("PCSK9 prevents endosomal recycling of the LDL receptor to the cell surface.", f_mem)
    f_apob = expand_forms("Increased circulating apolipoprotein B")
    assert entity_in_sentence("PCSK9 overexpression increases hepatic apolipoprotein B secretion in mice.", f_apob)

    assert is_germline_mutation_node("LDL receptor gene mutations")
    assert is_germline_mutation_node("Apolipoprotein B ligand mutations")
    assert not is_germline_mutation_node("LDL receptor degradation")
    assert not is_germline_mutation_node("Alternative complement pathway activation")

    f_mes = expand_forms("Mesangial cell proliferation and matrix expansion", ["mesangial cell proliferation"])
    assert entity_in_sentence("Complement activation induces proliferation of mesangial cells in glomerulonephritis.", f_mes)
    f_mac = expand_forms("Membrane attack complex", ["C5b-9", "MAC"])
    assert entity_in_sentence("Sublytic membrane attack complex assembly on glomerular cells triggers injury.", f_mac)
    assert not entity_in_sentence("Complex carbohydrates were analyzed.", f_mac)

    cfb_forms = expand_forms("CFB", ["BF", "Complement factor B", "Factor B"], cap=10)
    assert "BF" not in cfb_forms, f"2-letter homonym BF leaked into CFB forms: {cfb_forms}"
    assert "Factor B" in cfb_forms and "Complement factor B" in cfb_forms
    igan_forms = expand_forms("Glomerulonephritis, IGA", ["IgA nephropathy", "IgAN", "Nephropathy, IGA"], cap=10)
    assert "IGA Glomerulonephritis" in igan_forms
    assert "IgA nephropathy" in igan_forms and "IgAN" in igan_forms


def test_shared_dag_deduplication_and_diversity_ranking() -> None:
    dag = EvidenceDAG("PCSK9", ["PCSK9"], "Hypercholesterolemia", ["Hypercholesterolemia"], "D006937", date(2009, 11, 1))
    n1 = dag.upsert_node("LDL receptor levels", ["LDLR levels"])
    n1_dup = dag.upsert_node("LDL receptor level", ["hepatic LDLR"])
    assert n1 == n1_dup

    n2 = dag.upsert_node("LDL clearance", ["hepatic LDL clearance"])
    n2_sub = dag.upsert_node("Plasma LDL-C", ["LDL cholesterol"])
    orth = dag.upsert_node("ApoB secretion", ["hepatic apoB secretion"])

    denied_edge = dag.add_edge(n1, n2, [{"sentence": "X did not affect Y.", "relation": "denied", "pmid": "1", "doi": "", "date": "2008-01-01", "title": "T"}])
    assert denied_edge is None

    s_hi = [{"sentence": f"High count sentence {i} valid length.", "relation": "related", "pmid": str(100 + i), "doi": "", "date": "2008-05-01", "title": "T"} for i in range(4)]
    s_lo = [{"sentence": "Orthogonal branch valid sentence length.", "relation": "related", "pmid": "201", "doi": "", "date": "2008-05-01", "title": "T"}]

    dag.add_edge(dag.target_cid, n1, s_hi)
    dag.add_edge(n1, n2, s_hi)
    dag.add_edge(n2, dag.disease_cid, s_hi)
    dag.add_edge(n1, n2_sub, s_hi)
    dag.add_edge(n2_sub, dag.disease_cid, s_hi)

    dag.add_edge(dag.target_cid, orth, s_lo)
    dag.add_edge(orth, n2_sub, s_lo)

    axes = extract_ranked_axes(dag, max_axes=3)
    assert len(axes) == 3
    top2_nodes = {h["right"] for ax in axes[:2] for h in ax["hops"]}
    assert "ApoB secretion" in top2_nodes or len({ax["hops"][0]["right"] for ax in axes}) == 2


def test_json_extractor() -> None:
    raw = "Here is the result:\n```json\n{\"edges\": [{\"edge_index\": 0}]}\n```\nDone."
    assert extract_json_value(raw) == {"edges": [{"edge_index": 0}]}


def test_event_synonym_purity_guard() -> None:
    forms = expand_forms(
        "LDL receptor mutations",
        [
            "LDLR",
            "mutations in LDLR",
            "LDLR gene mutations",
            "Mutations within LDLR result in hypercholesterolemia",
        ],
    )
    low = {f.casefold() for f in forms}
    assert "ldlr" not in low, f"bare gene symbol leaked into mutation forms: {forms}"
    assert not any("result in" in f.casefold() for f in forms), f"clause leaked into forms: {forms}"
    assert "mutations in ldlr" in low

    # Multi-word search phrases on 5-6 word carrier-preserving nodes must NEVER be wiped out by _EVENT_WORDS
    mg_forms = expand_forms(
        "Postsynaptic AChR autoantibody-mediated loss",
        ["AChR depletion", "anti-AChR autoantibodies", "postsynaptic membrane destruction", "AChR"],
    )
    mg_low = {f.casefold() for f in mg_forms}
    assert "achr" not in mg_low, f"bare 1-word receptor symbol leaked: {mg_forms}"
    assert "achr depletion" in mg_low and "anti-achr autoantibodies" in mg_low, f"valid multi-word search synonyms dropped: {mg_forms}"
    # Consonant+y <-> -ies morphology ("autoantibody" <-> "autoantibodies") for PubMed [tiab] & sentence matching
    f_autoab = expand_forms("Pathogenic IgG autoantibody accumulation")
    assert entity_in_sentence("FcRn blockade accelerates catabolism of pathogenic IgG autoantibodies in mice.", f_autoab)
    assert '"autoantibodies"[tiab]' in build_pubmed_concept_clause(f_autoab)


def test_identical_generic_titles_with_different_pmids_never_collide() -> None:
    p1 = Paper(
        "14979394", "Familial hypercholesterolemia.",
        "Abnormalities in the lipid profile pose an increased risk for heart disease in Familial Hypercholesterolemia.",
        date(2004, 2, 1), "pubmed", "", "14979394",
    )
    p2 = Paper(
        "12837857", "Familial hypercholesterolemia.",
        "Familial hypercholesterolemia is characterized by a high plasma LDL-cholesterol level.",
        date(2003, 7, 1), "pubmed", "10.1056/nejm2003", "12837857",
    )
    merged = dedup_papers([p1, p2])
    assert len(merged) == 2, f"distinct PMIDs collided on short generic title: {merged}"


def test_official_ontology_and_specifier_bigram_safety() -> None:
    from engine.ontology import load_official_snapshot, lookup_official_disease, lookup_official_target
    snap = load_official_snapshot()
    assert len(snap.get("targets") or {}) == 22, f"expected 22 official targets, got {len(snap.get('targets') or {})}"
    assert "Kv1.3" not in (snap.get("targets") or {}) and "KCNA3" not in (snap.get("targets") or {}), "prospective Kv1.3 must not be in retrospective test-set snapshot"

    alas1 = lookup_official_target("ALAS1")
    assert alas1 and alas1["uniprot_id"] and alas1["opening_facets"]["molecular_terms"]
    aip = lookup_official_disease("D017118")
    assert aip and any("acute intermittent porphyria" == f.casefold() for f in aip["official_forms"])

    f_apob = expand_forms("Increased circulating apolipoprotein B")
    assert not entity_in_sentence("PCSK9 did not alter hepatic apolipoprotein E secretion in mice.", f_apob)
    assert entity_in_sentence("PCSK9 overexpression increases hepatic apolipoprotein B secretion in mice.", f_apob)

    # Numeric specifier safety: "Interleukin-4 receptor" / "IL-4 receptor subunit alpha" must NEVER match IL-2 or IL-23 receptors!
    f_il4r = expand_forms("IL4R", ["interleukin 4 receptor", "IL-4 receptor subunit alpha"])
    assert not entity_in_sentence("Interleukin-2 receptor alpha and gamma subunit expression increased in T cells.", f_il4r)
    assert not entity_in_sentence("Interleukin-23 receptor signaling drives Th17 differentiation.", f_il4r)
    assert entity_in_sentence("Binding of IL-4 to the interleukin-4 receptor alpha subunit activates STAT6.", f_il4r)

    dag = EvidenceDAG("ALAS1", ["ALAS1"], "Acute Intermittent Porphyria", ["AIP"], "D017118", date(2015, 5, 6))
    c1 = dag.upsert_node("5-aminolevulinic acid", ["ALA"], obo_id="CHEBI:17549")
    c2 = dag.upsert_node("delta-aminolevulinate", ["dALA"], obo_id="CHEBI:17549")
    assert c1 == c2, "identical official ChEBI ID must merge onto a single DAG node"

    f_ala = expand_forms("mitochondrial 5-aminolevulinic acid synthesis")
    assert entity_in_sentence("Hepatic ALAS1 catalyzes the rate-limiting synthesis of 5-aminolevulinate in heme biosynthesis.", f_ala)
    assert entity_in_sentence("Overexpression of ALAS1 increases ALA production in hepatocytes.", f_ala)


def test_fourth_hop_landmark_closure_and_ncbi_wire_key() -> None:
    import os
    from libraries import _inject_ncbi_wire_key

    dag = EvidenceDAG("NR1H4", ["NR1H4", "FXR"], "Liver Cirrhosis, Biliary", ["PBC"], "D008105", date(2007, 10, 1))
    n1 = dag.upsert_node("FGF15 expression", kind="start")
    n2 = dag.upsert_node("Cyp7a1 repression", kind="intermediate")
    n3 = dag.upsert_node("Bile acid pool expansion", kind="intermediate")
    lm = dag.upsert_node("Intrahepatic cytotoxic bile acid accumulation", kind="landmark")
    non_lm = dag.upsert_node("Non-landmark step 4", kind="intermediate")

    s_rel = [{"sentence": "Valid verbatim forward causal evidence sentence.", "relation": "related", "pmid": "123456", "doi": "", "date": "2006-05-01", "title": "T"}]
    dag.add_edge(dag.target_cid, n1, s_rel)
    dag.add_edge(n1, n2, s_rel)
    dag.add_edge(n2, n3, s_rel)
    dag.add_edge(n3, lm, s_rel)
    dag.add_edge(lm, dag.disease_cid, s_rel)

    dag.add_edge(n3, non_lm, s_rel)
    dag.add_edge(non_lm, dag.disease_cid, s_rel)

    axes = extract_ranked_axes(dag)
    assert len(axes) == 1, f"expected exactly 1 closed 5-hop landmark chain, got {len(axes)}"
    assert len(axes[0]["hops"]) == 5
    assert axes[0]["hops"][-1]["left"] == "Intrahepatic cytotoxic bile acid accumulation"

    base_u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=FXR"
    prev = os.environ.get("NCBI_API_KEY")
    try:
        os.environ["NCBI_API_KEY"] = "dummy_test_key_123"
        wired = _inject_ncbi_wire_key(base_u)
        assert wired.endswith("&api_key=dummy_test_key_123")
        assert "api_key=" not in base_u
        assert _inject_ncbi_wire_key("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=FXR") == "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=FXR"
    finally:
        if prev is None:
            os.environ.pop("NCBI_API_KEY", None)
        else:
            os.environ["NCBI_API_KEY"] = prev


def test_v30_dual_track_shadow_matching_and_abbr_period_masking() -> None:
    """v3.0 Dual-track matching aligns Greek/Roman/hyphen variants while returning 100% untouched raw verbatim text."""
    raw_abstract = (
        "Background: Beeton et al. (2006) studied Kv1.3 channels (Fig. 2A vs. Control). "
        "Blockade of Kv1.3 suppressed IFN-γ and TGF-β1 secretion during activation of effector memory T cells in S. aureus-challenged mice. "
        "Similarly, IL-4R signaling via STAT-6 drives Type II inflammation and eotaxin-3 production."
    )
    sents = split_abstract_sentences(raw_abstract)
    assert len(sents) == 3, f"expected 3 intact sentences without splitting on 'et al.' / 'Fig.' / 'vs.', got {len(sents)}: {sents}"
    for s in sents:
        assert is_verbatim_in_abstract(s, raw_abstract), f"sliced sentence lost verbatim fidelity: {s}"

    # Greek symbol <-> ASCII Greek name + T-cell carrier stem matching
    assert shadow_fold("IFN-γ") == shadow_fold("IFN-gamma")
    assert shadow_fold("TGF-β1") == shadow_fold("TGF-beta1")
    assert shadow_fold("STAT-6") == shadow_fold("STAT6")
    assert shadow_fold("Type II inflammation") == shadow_fold("type 2 inflammation")

    f_tem = expand_forms("Effector memory T cell activation")
    assert entity_in_sentence(sents[1], f_tem)
    assert entity_in_sentence(sents[1], ["IFN-gamma"])
    assert entity_in_sentence(sents[1], ["TGF-beta1"])
    assert entity_in_sentence(sents[2], ["STAT6"])
    assert entity_in_sentence(sents[2], ["type 2 inflammation"])

    p = Paper(
        "17012345", "Kv1.3 in TEM.", raw_abstract, date(2006, 10, 15), "pubmed",
        "10.1073/pnas.06", "17012345", journal="Proc Natl Acad Sci U S A",
        pub_type="Original Research", study_level="Animal In Vivo",
    )
    extracted = extract_linking_sentences([p], ["Kv1.3"], ["IFN-gamma"], date(2010, 1, 1))
    assert len(extracted) == 1
    assert "IFN-γ" in extracted[0]["sentence"], "raw track must preserve original Greek glyph untouched"
    assert is_verbatim_in_abstract(extracted[0]["sentence"], raw_abstract)
    assert extracted[0]["pub_type"] == "Original Research" and extracted[0]["study_level"] == "Animal In Vivo"

    # Provenance badge rendering check
    sample_axes = [{"tier": "consensus_core", "hops": [{"left": "Kv1.3", "right": "IFN-gamma", "left_forms": ["Kv1.3"], "right_forms": ["IFN-gamma"], "sentences": [{**extracted[0], "relation": "related"}]}]}]
    md = render_markdown_report("Kv1.3", "IgA Nephropathy", sample_axes, "Summary text.")
    ht = render_html_report("Kv1.3", "IgA Nephropathy", sample_axes, "Summary text.", {"distinct": 1}, {"model": "deepseek-v4-pro", "calls": 1})
    assert "[Original Research · Animal In Vivo · Proc Natl Acad Sci U S A 2006]" in md
    assert "Consensus Core" in md and "Consensus Core" in ht


def test_v30_quadrant4_glue_suppression_cycle_pruning_and_dual_seats() -> None:
    """v3.0 blocks consecutive Q4 glue chains, prunes weaker bidirectional reverse edges, and separates Consensus vs Exploratory seats."""
    # Destination MeSH Tree macro-context check (C12 Renal + C20 Immune for D005922 IgA nephropathy)
    macro = build_disease_macro_terms(["C12.777.419", "C20.111"])
    assert "T cell" in macro and "mesangial" in macro

    dag = EvidenceDAG("IL4R", ["IL4R"], "Eosinophilic Esophagitis", ["EoE"], "D057765", date(2015, 5, 12))
    stat6 = dag.upsert_node("STAT6 phosphorylation", kind="start")
    ccl26 = dag.upsert_node("Esophageal epithelial eotaxin-3 induction", kind="landmark")
    ilc2_bridge = dag.upsert_node("Mucosal ILC2 cytokine amplification", kind="intermediate")
    glue_gluc = dag.upsert_node("Glucose consumption", kind="start")
    glue_ros = dag.upsert_node("Reactive oxygen species", kind="landmark")
    spec_mes = dag.upsert_node("Mesangial cell proliferation", kind="intermediate")

    # Inject realistic PubMed counts & affinities
    dag.nodes[stat6].update({"doc_count": 5200, "target_co": 410, "disease_co": 35, "max_affinity": 0.085})
    dag.nodes[ccl26].update({"doc_count": 920, "target_co": 48, "disease_co": 210, "max_affinity": 0.140})
    dag.nodes[ilc2_bridge].update({"doc_count": 480, "target_co": 2, "disease_co": 4, "max_affinity": 0.0011})
    dag.nodes[glue_gluc].update({"doc_count": 165000, "target_co": 4, "disease_co": 1, "max_affinity": 0.0001})
    dag.nodes[glue_ros].update({"doc_count": 380000, "target_co": 11, "disease_co": 3, "max_affinity": 0.0003})
    dag.nodes[spec_mes].update({"doc_count": 2900, "target_co": 0, "disease_co": 620, "max_affinity": 0.125})

    assert classify_node_quadrant(dag.nodes[stat6], "IL4R", "Eosinophilic Esophagitis") == "Q2_canonical_core"
    assert classify_node_quadrant(dag.nodes[ilc2_bridge], "IL4R", "Eosinophilic Esophagitis") == "Q3_novel_bridge"
    assert classify_node_quadrant(dag.nodes[glue_gluc], "IL4R", "Eosinophilic Esophagitis") == "Q4_universal_glue"
    assert classify_node_quadrant(dag.nodes[glue_ros], "IL4R", "Eosinophilic Esophagitis") == "Q4_universal_glue"
    assert classify_node_quadrant(dag.nodes[spec_mes], "Kv1.3", "IgA Nephropathy") == "Q2_canonical_core"

    s_strong = [{"sentence": f"Strong causal sentence {i} with valid length.", "relation": "related", "pmid": str(300 + i), "doi": "", "date": "2013-04-01", "title": "T"} for i in range(3)]
    s_weak = [{"sentence": "Weak reverse sentence valid length here.", "relation": "related", "pmid": "401", "doi": "", "date": "2013-04-01", "title": "T"}]

    # Consensus path: IL4R -> STAT6 -> Eotaxin-3 -> EoE
    dag.add_edge(dag.target_cid, stat6, s_strong)
    dag.add_edge(stat6, ccl26, s_strong)
    dag.add_edge(ccl26, dag.disease_cid, s_strong)
    # Bidirectional weaker reverse edge (ccl26 -> stat6, related=1 vs stat6 -> ccl26, related=3): MUST be pruned!
    dag.add_edge(dag.target_cid, ccl26, s_weak)
    dag.add_edge(ccl26, stat6, s_weak)
    dag.add_edge(stat6, dag.disease_cid, s_weak)

    # Exploratory Q3 path: IL4R -> STAT6 -> Mucosal ILC2 -> Eotaxin-3 -> EoE
    dag.add_edge(stat6, ilc2_bridge, s_weak)
    dag.add_edge(ilc2_bridge, ccl26, s_weak)

    # Consecutive Q4 glue detour: IL4R -> Glucose consumption -> Reactive oxygen species -> EoE (MUST be blocked!)
    dag.add_edge(dag.target_cid, glue_gluc, s_weak)
    dag.add_edge(glue_gluc, glue_ros, s_weak)
    dag.add_edge(glue_ros, dag.disease_cid, s_weak)

    axes = extract_ranked_axes(dag, max_axes=6)
    tiers = [ax["tier"] for ax in axes]
    assert "consensus_core" in tiers and "anchored_exploratory" in tiers, f"expected both consensus and exploratory tiers: {axes}"
    for ax in axes:
        hop_pairs = [(h["left"], h["right"]) for h in ax["hops"]]
        assert ("Esophageal epithelial eotaxin-3 induction", "STAT6 phosphorylation") not in hop_pairs, "weaker reverse edge leaked!"
        assert ("Glucose consumption", "Reactive oxygen species") not in hop_pairs, "consecutive Q4 glue hop leaked!"


def test_v30_schema_validated_cache_and_zero_hit_ttl() -> None:
    """v3.0 rejects malformed XML/JSON & NCBI ERROR payloads before SQLite write, and expires >24h 0-hit search results."""
    assert not _is_valid_wire_body("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?retmode=xml", b"<PubmedArticle><PMID>123")
    assert not _is_valid_wire_body("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?retmode=json", b'{"esearchresult":{"ERROR":"API rate limit exceeded"}}')
    assert _is_valid_wire_body("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?retmode=json", b'{"esearchresult":{"count":"5","idlist":["1"]}}')

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "ttl.sqlite"
        cache.configure(mode="on", path=db)
        try:
            u_neg = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=none"
            u_pos = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=hit"
            b_neg = b'{"esearchresult":{"count":"0","idlist":[]}}'
            b_pos = b'{"esearchresult":{"count":"2","idlist":["10","20"]}}'
            cache.store_body(u_neg, None, b_neg)
            cache.store_body(u_pos, None, b_pos)
            assert cache.cached_body(u_neg, None) == b_neg

            # Backdate both entries by 25 hours: 0-hit payload MUST expire while positive payload stays cached!
            old_ts = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
            cache._STATE["conn"].execute("UPDATE responses SET created_at = ?", (old_ts,))
            cache._STATE["conn"].commit()
            assert cache.cached_body(u_neg, None) is None, "expired 0-hit payload should be evicted after 24h"
            assert cache.cached_body(u_pos, None) == b_pos, "positive bibliographic payload must remain permanently cached"
        finally:
            cache.close()
            cache.configure(mode="off")


def test_v31_dual_mode_anti_leakage_sentence_grounding() -> None:
    """v3.1 `benchmark` mode deterministically blocks ungrounded brainstormed proposals (including parent-symbol smuggling)."""
    pool_sents = [
        "IL-4 receptor engagement activates JAK1 and induces STAT6 phosphorylation in human Th2 lymphocytes.",
        "Activated STAT6 binds the CCL26 promoter to drive eotaxin-3 mRNA expression in esophageal epithelial cells.",
        "Transthyretin tetramer dissociation into misfolded monomers initiates amyloid fibril formation.",
    ]

    # 1. Grounded proposals (exact & verb-paraphrased from presented pre-cutoff sentences) MUST pass
    ok1, ids1 = is_proposal_grounded_in_sentences(
        "STAT6 phosphorylation and Th2 polarization",
        ["STAT6 phosphorylation", "Th2 lymphocyte STAT6"],
        pool_sents,
        source_ids=[0],
        excluded_anchor_forms=["IL4R", "IL-4 receptor"],
    )
    assert ok1 and 0 in ids1, f"expected grounded STAT6 proposal to pass: {ok1}, {ids1}"

    ok2, ids2 = is_proposal_grounded_in_sentences(
        "Esophageal epithelial eotaxin-3 release",
        ["eotaxin-3 release", "CCL26 production"],
        pool_sents,
        source_ids=[1],
        excluded_anchor_forms=["STAT6", "STAT6 phosphorylation"],
    )
    assert ok2 and 1 in ids2, f"expected verb-paraphrased eotaxin-3 proposal to pass on sentence [1]: {ok2}, {ids2}"

    ok3, ids3 = is_proposal_grounded_in_sentences(
        "Transthyretin tetramer dissociation",
        ["tetramer dissociation"],
        pool_sents,
        source_ids=[2],
        excluded_anchor_forms=["TTR", "Transthyretin"],
    )
    assert ok3 and 2 in ids3, f"expected physical substrate dissociation to pass: {ok3}, {ids3}"

    # 2. Out-of-sample hindsight brainstorming (absent from `pool_sents`) MUST be blocked — even if smuggling parent token "IL4R" or "STAT6"!
    ok_leak1, _ = is_proposal_grounded_in_sentences(
        "Periostin-mediated subepithelial fibrosis",
        ["periostin upregulation", "POSTN fibrosis"],
        pool_sents,
        source_ids=[0, 1],
        excluded_anchor_forms=["IL4R", "IL-4 receptor"],
    )
    assert not ok_leak1, "out-of-sample brainstormed 'periostin' leaked past benchmark grounding gate!"

    ok_leak2, _ = is_proposal_grounded_in_sentences(
        "STAT6-driven TSLP receptor upregulation",
        ["TSLPR upregulation", "STAT6 TSLP signaling"],
        pool_sents,
        source_ids=[0, 1],
        excluded_anchor_forms=["STAT6", "STAT6 phosphorylation"],
    )
    assert not ok_leak2, "parent-token smuggling ('STAT6-driven ...') leaked ungrounded 'TSLP' past benchmark gate!"

    # 3. Multi-key pool striping test (verifies 3 keys distribute concurrent slots evenly without leaking values)
    import os
    saved_env = {k: os.environ.get(k) for k in ("ARK_API_KEY", "ARK_API_KEY_2", "ARK_API_KEY_3", "BOHRIUM_LLM_KEY_1", "BOHRIUM_LLM_KEY_2")}
    try:
        os.environ["ARK_API_KEY"] = "dummy_ark_k1"
        os.environ.pop("ARK_API_KEY_2", None)
        os.environ.pop("ARK_API_KEY_3", None)
        os.environ["BOHRIUM_LLM_KEY_1"] = "dummy_bohr_k1"
        os.environ["BOHRIUM_LLM_KEY_2"] = "dummy_bohr_k2"
        pool = resolve_llm_endpoint_pool()
        assert len(pool) == 3
        assert pool[0]["url"].endswith("/api/coding/v3/chat/completions") and pool[0]["model"] == "deepseek-v4-pro"
        assert pool[1]["url"] == "https://open.bohrium.com/openapi/model-gateway/v1/chat/completions"
        assert pool[1]["model"] == "deepseek-v4-pro-0813"
        assert pool[2]["model"] == "deepseek-v4-pro-0813"
        client = CodingPlanLLM()
        assert client.stats["key_pool_size"] == 3
        s0 = client._acquire_best_slot()
        s1 = client._acquire_best_slot()
        s2 = client._acquire_best_slot()
        assert {s0, s1, s2} == {0, 1, 2}, f"expected 3 concurrent calls to stripe across Ark + 2 Bohrium keys, got {(s0, s1, s2)}"
        client._release_slot(s0)
        client._release_slot(s1)
        client._release_slot(s2)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 4. Deterministic study-aim/question sentence guard + polarity/contested rendering check
    assert is_study_aim_only_sentence("To study the Kv1.3 channel expression changes after CD4+ T cell activation.")
    assert is_study_aim_only_sentence("Objective: We aimed to investigate whether IL-4R blockade alters eotaxin-3 in EoE.")
    assert is_study_aim_only_sentence("Does FcRn regulate anti-AChR IgG persistence?")
    assert not is_study_aim_only_sentence("Here we show that CD40-CD40L interactions support autoantibody responses.")
    assert not is_study_aim_only_sentence("To test this, we deleted STAT6 and found that eotaxin-3 expression was abolished.")

    pol_axes = [{
        "tier": "consensus_core",
        "hops": [{
            "left": "PCSK9",
            "right": "Hepatic LDLR abundance",
            "left_forms": ["PCSK9"],
            "right_forms": ["LDLR abundance"],
            "contested": True,
            "sentences": [
                {"sentence": "PCSK9 promotes degradation and reduces hepatic LDLR abundance.", "relation": "related", "sub_relation": "causal_inhibits", "polarity": "-", "pmid": "1", "doi": "", "date": "2008-01-01", "pub_type": "Original Research", "study_level": "Animal In Vivo", "journal": "J Clin Invest"},
                {"sentence": "PCSK9 did not alter LDLR abundance in extrahepatic fibroblasts.", "relation": "denied", "pmid": "2", "doi": "", "date": "2008-02-01"},
            ],
        }],
    }]
    pol_md = render_markdown_report("PCSK9", "Hypercholesterolemia", pol_axes, "Summary.")
    assert "[related · 负向抑制 (-)]" in pol_md and "存在条件依赖/争议 Contested" in pol_md

    # 5. Cross-source zero-whitespace paragraph-boundary split & authoritative abstract dedup
    bohr_glued = (
        "Eosinophil and mast cell’s activation cause damage in esophageal wall."
        "Therapies proposed for eosinophilic esophagitis include topical steroids."
    )
    pm_spaced = (
        "Eosinophil and mast cell's activation cause damage in esophageal wall. "
        "Therapies proposed for eosinophilic esophagitis include topical steroids."
    )
    glued_sents = split_abstract_sentences(bohr_glued)
    assert len(glued_sents) == 2, f"expected 2 cleanly split sentences at wall.Therapies, got {glued_sents}"
    for gs in glued_sents:
        assert is_verbatim_in_abstract(gs, bohr_glued) and is_verbatim_in_abstract(gs, pm_spaced)
    # Must never split mutation/domain tokens like p.Arg194Trp or ClinicalTrials.gov
    mut_sents = split_abstract_sentences("Carrier screening identified p.Arg194Trp in ClinicalTrials.gov registry patients.")
    assert len(mut_sents) == 1, f"unexpected split inside mutation or domain token: {mut_sents}"

    p_bh = Paper("17462199", "EoE.", bohr_glued + " Extra trailing note.", date(2007, 4, 1), "bohrium", "10.1157/13101616", "17462199")
    p_pm = Paper("17462199", "EoE.", pm_spaced, date(2007, 4, 1), "pubmed", "10.1157/13101616", "17462199")
    m_pref = dedup_papers([p_bh, p_pm])
    assert len(m_pref) == 1 and m_pref[0].text == pm_spaced and m_pref[0].source == "pubmed"


def test_v33_graph_purity_organ_coherence_and_risk_scorecard() -> None:
    """v3.3 blocks target/disease echo loops, adjacent tautological hops, and cross-organ mismatches, and computes net chain polarity."""
    # 1. Endpoint echo loop guard (`BTK -> NF-kB -> B cell BTK overexpression`)
    assert is_endpoint_echo_node("B cell BTK overexpression", ["BTK", "Bruton tyrosine kinase"], ["Systemic Lupus Erythematosus"], depth=2)
    assert is_endpoint_echo_node("Crohn disease progression", ["IL17A"], ["Crohn Disease"], depth=2)
    assert not is_endpoint_echo_node("Transthyretin tetramer dissociation", ["TTR", "Transthyretin"], ["Familial Amyloidosis"], depth=1)
    assert not is_endpoint_echo_node("DRG voltage-gated sodium channel upregulation", ["SCN10A", "PN3", "Sodium channel protein type 10 subunit alpha"], ["Postoperative Pain"], depth=2)

    # 2. Adjacent-hop tautology guard (`Th17 cell effector function activation -> Th17/IL-23 immune activation` under target `IL23A`)
    assert is_tautological_hop("Th17 cell effector function activation", "Th17/IL-23 immune activation", ["IL23A", "IL-23"])
    assert not is_tautological_hop("Th17 cell effector function activation", "IL-17 production by Th17 cells", ["IL23A", "IL-23"])
    assert not is_tautological_hop("LDL receptor levels", "LDL receptor degradation", ["PCSK9"])

    # 3. Official NLM MeSH organ-system coherence gate
    # Crohn Disease (`C06` digestive) must block respiratory-locked `Airway epithelial cell ERK MAPK growth` (`C08`)
    assert check_anatomical_organ_mismatch(
        "Airway epithelial cell ERK MAPK growth",
        "D003424",
        ["C06.405.205.731.500"],
        target_forms=["IL17A"],
        disease_forms=["Crohn Disease"],
    ).startswith("organ_mismatch:respiratory_parenchyma")
    # Oncology cell lines blocked in any non-C04 disease
    assert check_anatomical_organ_mismatch(
        "HeLa cervical carcinoma proliferation",
        "D006333",
        ["C14.280.434"],
        target_forms=["SLC5A2"],
        disease_forms=["Heart Failure"],
    ).startswith("organ_mismatch:oncology_cell_line")
    # Physiological renal-cardiovascular & gut-mucosal coupling MUST remain allowed!
    assert check_anatomical_organ_mismatch(
        "Renal proximal tubule sodium reabsorption",
        "D006333",
        ["C14.280.434"],
        target_forms=["SLC5A2"],
        disease_forms=["Heart Failure"],
    ) == ""
    assert check_anatomical_organ_mismatch(
        "Intestinal mucosal IgA1 B-cell class switching",
        "D005922",
        ["C12.777.419", "C20.111.525"],
        target_forms=["KCNA3", "Kv1.3"],
        disease_forms=["IgA Nephropathy"],
    ) == ""

    # 4. Path enumeration prunes echo/organ/tautology paths & computes net polarity (`+` vs `-`) + Risk Scorecard
    dag = EvidenceDAG("BTK", ["BTK"], "Lupus Erythematosus, Systemic", ["SLE", "Systemic Lupus Erythematosus"], "D008180", date(2015, 11, 30))
    dag.disease_trees = ["C17.300.480", "C20.111.590"]
    nfkb = dag.upsert_node("B cell NF-kappaB activation", kind="start")
    echo_btk = dag.upsert_node("B cell BTK overexpression", kind="landmark")
    tlr7 = dag.upsert_node("Plasmacytoid DC IFN-I secretion", kind="landmark")
    s_pos = [{"sentence": "Valid positive forward causal sentence length.", "relation": "related", "sub_relation": "causal_promotes", "polarity": "+", "pmid": "101", "doi": "", "date": "2012-01-01", "title": "T", "study_level": "Human Sample"}]
    s_neg = [{"sentence": "Valid inhibitory forward causal sentence length.", "relation": "related", "sub_relation": "causal_inhibits", "polarity": "-", "pmid": "102", "doi": "", "date": "2012-01-01", "title": "T", "study_level": "Animal In Vivo"}]
    dag.add_edge(dag.target_cid, nfkb, s_pos)
    dag.add_edge(nfkb, echo_btk, s_pos)
    dag.add_edge(echo_btk, dag.disease_cid, s_pos)
    dag.add_edge(nfkb, tlr7, s_neg)
    dag.add_edge(tlr7, dag.disease_cid, s_pos)

    axes = extract_ranked_axes(dag)
    assert len(axes) == 1, f"expected echo loop chain to be pruned, leaving 1 valid chain, got {axes}"
    assert axes[0]["net_polarity"] == "net_inhibits (-)", f"expected (+) * (-) * (+) = net_inhibits (-), got {axes[0]}"
    card = annotate_axes_and_build_risk_card(axes, target="BTK", disease="Lupus Erythematosus, Systemic")
    assert card["clean_strict_causal_chains"] == 1 and card["net_inhibits_chains"] == 1
    md = render_markdown_report("BTK", "Lupus Erythematosus, Systemic", axes, "Note.", risk_scorecard=card)
    assert "随车证据可信度与风险体检卡" in md and "净负向保护/抑制 (-)" in md


if __name__ == "__main__":
    test_pubmed_epmc_overlap_dedup()
    test_strict_day_cutoff_and_verbatim_gates()
    test_short_acronym_boundary_safety()
    test_three_layer_word_order_and_preposition_decoupling()
    test_shared_dag_deduplication_and_diversity_ranking()
    test_json_extractor()
    test_event_synonym_purity_guard()
    test_identical_generic_titles_with_different_pmids_never_collide()
    test_official_ontology_and_specifier_bigram_safety()
    test_fourth_hop_landmark_closure_and_ncbi_wire_key()
    test_v30_dual_track_shadow_matching_and_abbr_period_masking()
    test_v30_quadrant4_glue_suppression_cycle_pruning_and_dual_seats()
    test_v30_schema_validated_cache_and_zero_hit_ttl()
    test_v31_dual_mode_anti_leakage_sentence_grounding()
    test_v33_graph_purity_organ_coherence_and_risk_scorecard()
    print("test_dag_engine v3.3 ok: all 15 deterministic gate, graph-purity & scorecard suites passed")
