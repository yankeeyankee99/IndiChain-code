"""Shared Evidence DAG engine for literature-grounded stepwise branching reasoning (v3.0).

Key upgrades in v3.0:
1. Un-handcuffed Biomedical Prompts + Wave-1 Cross-Disciplinary Deep Reasoning:
   - Feeds all 130 round-robin interleaved sentences per side into `_extract_opening_anchors`, preserving cell-subset /
     receptor-domain / tissue carriers (2-6 words) with decomposed atomic search phrases in `forms`, plus 1-2 literature-verified
     canonical domain hypotheses aligned with the destination disease's official MeSH physiological macro-system.
   - Enables `thinking=True` on Wave-1 (`depth == 1`) cross-disciplinary bridge proposals toward upstream disease landmarks,
     while keeping `depth >= 2`, edge verification, and synthesis on fast `thinking=False`.
   - Encodes the Experimental Perturbation Equivalence Rule (`blockade/knockout/deficiency of Left alters Right => forward_causal`).
2. Dumbbell Credibility + 2x2 Quadrant Universal-Glue Filtering + Asymmetric Bidirectional Cycle Pruning:
   - Classifies intermediate nodes across `(Background PubMed Volume x Endpoint Affinity)` into Quadrants Q1..Q4.
   - Blocks consecutive Quadrant-4 universal cellular-stress glue hops (`ROS -> ER stress`, `glucose -> lactate`) and
     suppresses weaker reverse edges when bidirectional `(u->v)` and `(v->u)` coexist.
3. Dual-Seat Output (`consensus_core` + `anchored_exploratory`):
   - Combines strong-affinity all-`related` consensus backbone chains with orthogonal exploratory branches introducing
     novel Quadrant-3 cross-disciplinary intermediate nodes.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import heapq
import json
import math
from pathlib import Path
import re
import time

from engine.gates import (
    concept_id,
    entity_in_sentence,
    expand_forms,
    is_bipolar_collapsed_node,
    is_endpoint_echo_node,
    is_generic_process_glue_node,
    is_germline_mutation_node,
    is_oncology_text,
    is_proposal_grounded_in_sentences,
    is_study_aim_only_sentence,
    is_tautological_hop,
    is_valid_synonym_form,
)
from engine.llm_client import CodingPlanLLM
from engine.ontology import (
    check_anatomical_organ_mismatch,
    check_mesh_disease_detour,
    lookup_official_disease,
    resolve_ols_concept,
)
from engine.retriever import LiteratureRetriever

VALID_RELATIONS = ("related", "co-occurrence", "denied")
VALID_MODES = ("benchmark", "discovery")
MAX_HOPS = 4
MAX_EXPANSIONS = 12
BRANCH_PROPOSALS = 3
SENTENCE_CAP = 5
CANDIDATE_SENTENCES_PER_EDGE = 7
VERIFY_BATCH_EDGES = 4

HIGH_BG_DOC_THRESHOLD = 100_000
HIGH_BG_GLUE_THRESHOLD = 45_000
HIGH_BG_AFFINITY_MIN = 0.0040
NORMAL_AFFINITY_MIN = 0.0025
NORMAL_CO_COUNT_MIN = 15

_CANONICAL_GLUE_PHRASES = (
    "reactive oxygen species",
    "oxidative stress",
    "endoplasmic reticulum stress",
    "er stress",
    "unfolded protein response",
    "glucose consumption",
    "glucose uptake",
    "lactate production",
    "glycolysis",
    "glutamine metabolism",
    "cell proliferation",
    "cellular proliferation",
    "cell survival",
    "cell viability",
    "cell death",
    "apoptosis",
    "apoptotic cell death",
    "autophagy",
    "mitochondrial dysfunction",
    "mitochondrial membrane potential",
    "hydrogen peroxide",
    "h2o2",
    "superoxide",
    "nitric oxide",
    "inflammation",
    "neurogenic inflammation",
    "proinflammatory cytokine",
    "cytokine secretion",
    "cytokine release",
    "cytokine signaling",
    "calcium influx",
    "intracellular calcium",
    "nf-kappab",
    "nf-kb",
    "mapk pathway",
    "erk1/2",
    "p38 mapk",
    "jnk activation",
)

# Specific cell/tissue qualifiers rescue phrases like "Mesangial cell proliferation" or "Effector memory T cell proliferation"
_SPECIFIC_CARRIER_QUALIFIERS = (
    "mesangial", "glomerular", "podocyte", "tubular", "epithelial", "esophageal", "mucosal",
    "endothelial", "hepatocyte", "hepatic", "adrenocortical", "erythrocyte", "platelet",
    "keratinocyte", "mast cell", "eosinophil", "innate lymphoid", "ilc2", "effector memory",
    "tem ", "t cell", "t-cell", "b cell", "b-cell", "lymphocyte", "postsynaptic", "neuromuscular",
    "schwann", "axonal", "cholangiocyte", "biliary", "cardiomyocyte", "myocardial",
)


def _is_canonical_unqualified_glue(name: str, target: str = "", disease: str = "") -> bool:
    low = " ".join(str(name or "").casefold().replace("-", " ").replace("/", " ").split())
    if not low:
        return False
    td_blob = " ".join(f"{target} {disease}".casefold().replace("-", " ").replace("/", " ").split())
    if any(qual in low for qual in _SPECIFIC_CARRIER_QUALIFIERS):
        return False
    for gp in _CANONICAL_GLUE_PHRASES:
        gp_norm = gp.replace("-", " ").replace("/", " ")
        if gp_norm == "nitric oxide" and "synthase" in low:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(gp_norm)}(?![a-z0-9])", low) and gp_norm not in td_blob:
            return True
    if low in {"ros", "ros production", "ros generation", "ros accumulation"} and "ros" not in td_blob:
        return True
    return False


def classify_node_quadrant(node: dict, target: str = "", disease: str = "") -> str:
    """Classify an intermediate node into the 2x2 `(Background Generality x Endpoint Affinity)` matrix."""
    name = str(node.get("name") or "")
    doc_count = int(node.get("doc_count") or 0)
    if doc_count >= 180_000 and is_generic_process_glue_node(name, target, disease):
        return "Q4_universal_glue"
    existing = str(node.get("quadrant") or "")
    if existing in ("Q1_specific_hub", "Q2_canonical_core", "Q3_novel_bridge", "Q4_universal_glue"):
        return existing
    max_aff = float(node.get("max_affinity") or 0.0)
    target_co = int(node.get("target_co") or 0)
    disease_co = int(node.get("disease_co") or 0)
    max_co = max(target_co, disease_co)
    is_lex_glue = _is_canonical_unqualified_glue(name, target, disease)

    if "doc_count" not in node:
        return "Q4_universal_glue" if is_lex_glue else "Q2_canonical_core"

    name_norm = " ".join(name.casefold().replace("-", " ").split())
    has_carrier_qual = any(qual in name_norm for qual in _SPECIFIC_CARRIER_QUALIFIERS)
    if doc_count >= 180_000 and not (has_carrier_qual and min(target_co, disease_co) > 0):
        return "Q4_universal_glue"

    if doc_count >= HIGH_BG_DOC_THRESHOLD and min(target_co, disease_co) == 0:
        return "Q4_universal_glue"

    high_bg = (doc_count >= HIGH_BG_DOC_THRESHOLD) or (is_lex_glue and doc_count >= HIGH_BG_GLUE_THRESHOLD) or (is_lex_glue and doc_count == 0)
    if high_bg:
        high_aff = max_aff >= HIGH_BG_AFFINITY_MIN
    else:
        high_aff = (max_aff >= NORMAL_AFFINITY_MIN) or (max_co >= NORMAL_CO_COUNT_MIN)

    if high_bg and high_aff:
        return "Q1_specific_hub"
    if (not high_bg) and high_aff:
        return "Q2_canonical_core"
    if (not high_bg) and (not high_aff):
        return "Q3_novel_bridge"
    return "Q4_universal_glue"


def _atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _edge_counts(sentences: list[dict]) -> dict[str, int]:
    counts = {"related": 0, "co-occurrence": 0, "denied": 0}
    for s in sentences:
        rel = str(s.get("relation") or "")
        if rel in counts:
            counts[rel] += 1
    return counts


class EvidenceDAG:
    """Directed graph of verified biomedical concepts and literature-backed transitions."""

    def __init__(
        self,
        target: str,
        target_forms: list[str],
        disease: str,
        disease_forms: list[str],
        mesh: str,
        as_of: date | None,
    ) -> None:
        self.target = target
        self.disease = disease
        self.mesh = mesh
        off_d = lookup_official_disease(mesh)
        self.disease_trees: list[str] = list((off_d or {}).get("tree_numbers") or [])
        self.as_of = as_of
        self._ont_index: dict[str, str] = {}
        self.target_cid = "TARGET::" + concept_id(target)
        self.disease_cid = "DISEASE::" + concept_id(disease)

        self.nodes: dict[str, dict] = {
            self.target_cid: {"cid": self.target_cid, "name": target, "forms": target_forms, "kind": "target"},
            self.disease_cid: {"cid": self.disease_cid, "name": disease, "forms": disease_forms, "kind": "disease"},
        }
        self._form_index: dict[str, str] = {}
        for f in target_forms:
            self._form_index[f.casefold()] = self.target_cid
        for f in disease_forms:
            self._form_index[f.casefold()] = self.disease_cid

        self.edges: dict[tuple[str, str], dict] = {}
        self.expanded: set[str] = set()
        self.rejected: list[dict] = []
        self.incomplete: list[dict] = []

    def upsert_node(self, name: str, raw_forms: list[str] | None = None, kind: str = "intermediate", *, obo_id: str = "") -> str:
        clean_name = " ".join(str(name or "").split()).strip()
        if not clean_name:
            raise ValueError("empty node name")
        forms = expand_forms(clean_name, raw_forms or [], cap=10)
        if obo_id and obo_id in self._ont_index:
            hit = self._ont_index[obo_id]
            if hit in self.nodes and hit not in (self.target_cid, self.disease_cid):
                node = self.nodes[hit]
                if is_valid_synonym_form(node["name"], clean_name) and is_valid_synonym_form(clean_name, node["name"]):
                    node["forms"] = expand_forms(node["name"], [*node["forms"], *forms], cap=10)
                    for nf in node["forms"]:
                        self._form_index.setdefault(nf.casefold(), hit)
                    return hit
        for f in [clean_name, *forms]:
            hit = self._form_index.get(f.casefold())
            if hit and hit in self.nodes:
                if hit in (self.target_cid, self.disease_cid):
                    if is_valid_synonym_form(self.nodes[hit]["name"], clean_name):
                        return hit
                    continue
                node = self.nodes[hit]
                if is_valid_synonym_form(node["name"], clean_name) and is_valid_synonym_form(clean_name, node["name"]):
                    node["forms"] = expand_forms(node["name"], [*node["forms"], *forms], cap=10)
                    if node["kind"] == "intermediate" and kind != "intermediate":
                        node["kind"] = kind
                    for nf in node["forms"]:
                        self._form_index.setdefault(nf.casefold(), hit)
                    return hit

        cid = concept_id(clean_name)
        if cid in self.nodes:
            node = self.nodes[cid]
            node["forms"] = expand_forms(node["name"], [*node["forms"], *forms], cap=10)
            if node["kind"] == "intermediate" and kind != "intermediate":
                node["kind"] = kind
            for nf in node["forms"]:
                self._form_index.setdefault(nf.casefold(), cid)
            return cid

        self.nodes[cid] = {"cid": cid, "name": clean_name, "forms": forms, "kind": kind, "obo_id": obo_id}
        if obo_id:
            self._ont_index.setdefault(obo_id, cid)
        for nf in forms:
            self._form_index.setdefault(nf.casefold(), cid)
        return cid

    def add_edge(self, u: str, v: str, sentences: list[dict]) -> dict | None:
        if u == v or not sentences:
            return None
        counts = _edge_counts(sentences)
        if counts["related"] == 0 and counts["co-occurrence"] == 0:
            return None
        u_node = self.nodes[u]
        v_node = self.nodes[v]
        edge = {
            "u": u,
            "v": v,
            "left": u_node["name"],
            "right": v_node["name"],
            "left_forms": list(u_node["forms"]),
            "right_forms": list(v_node["forms"]),
            "sentences": sentences[:SENTENCE_CAP],
            "counts": counts,
            "contested": bool(counts["related"] > 0 and counts["denied"] > 0),
            "best_relation": "related" if counts["related"] > 0 else "co-occurrence",
        }
        existing = self.edges.get((u, v))
        if existing is None or counts["related"] > existing["counts"]["related"]:
            self.edges[(u, v)] = edge
        return self.edges[(u, v)]

    def outgoing(self, u: str) -> list[dict]:
        return [e for (src, _), e in self.edges.items() if src == u]

    def incoming_sentences(self, u: str, limit: int = 4) -> list[str]:
        sents: list[str] = []
        for (_, dst), e in self.edges.items():
            if dst == u:
                for row in e["sentences"]:
                    if row.get("relation") == "related" and row["sentence"] not in sents:
                        sents.append(row["sentence"])
        for (_, dst), e in self.edges.items():
            if dst == u and len(sents) < limit:
                for row in e["sentences"]:
                    if row["sentence"] not in sents:
                        sents.append(row["sentence"])
        return sents[:limit]

    @classmethod
    def from_state_dict(cls, data: dict) -> "EvidenceDAG":
        as_of_raw = data.get("as_of")
        cutoff = date.fromisoformat(as_of_raw) if as_of_raw else None
        t_cid = data["target_cid"]
        d_cid = data["disease_cid"]
        nodes = data["nodes"]
        obj = cls(
            data["target"],
            nodes[t_cid]["forms"],
            data["disease"],
            nodes[d_cid]["forms"],
            data.get("mesh") or "",
            cutoff,
        )
        if data.get("disease_trees"):
            obj.disease_trees = list(data["disease_trees"])
        obj.nodes = nodes
        obj._form_index = {}
        for cid, nd in nodes.items():
            for f in nd.get("forms") or []:
                obj._form_index[f.casefold()] = cid
        obj.edges = {(e["u"], e["v"]): e for e in (data.get("edges") or [])}
        obj.expanded = set(data.get("expanded") or [])
        obj.rejected = list(data.get("rejected") or [])
        obj.incomplete = list(data.get("incomplete") or [])
        return obj

    def to_state_dict(self) -> dict:
        return {
            "target": self.target,
            "disease": self.disease,
            "mesh": self.mesh,
            "disease_trees": self.disease_trees,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "target_cid": self.target_cid,
            "disease_cid": self.disease_cid,
            "nodes": self.nodes,
            "edges": [e for e in self.edges.values()],
            "expanded": sorted(self.expanded),
            "rejected": self.rejected,
            "incomplete": self.incomplete,
        }


def _enrich_items_with_official_ontology(items: list[dict]) -> list[dict]:
    """Parallel local lookup in official OBO snapshot (GO/CHEBI/CL/UBERON/HP) to attach OBO IDs & exact synonyms."""
    if not items:
        return []

    def _one(item: dict) -> dict:
        nm = " ".join(str(item.get("name") or "").split()).strip()
        raw_f = list(item.get("forms") or [])
        ols = resolve_ols_concept(nm)
        if not ols and raw_f:
            ols = resolve_ols_concept(raw_f[0])
        obo_id = ols.get("obo_id") or ""
        merged_forms = [*raw_f, *(ols.get("synonyms") or [])]
        out_item = {"name": nm, "forms": merged_forms, "obo_id": obo_id}
        if "grounded_sentence_ids" in item:
            out_item["grounded_sentence_ids"] = item["grounded_sentence_ids"]
        return out_item

    with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
        return list(pool.map(_one, items))


def _extract_opening_anchors(
    llm: CodingPlanLLM,
    *,
    target: str,
    target_forms: list[str],
    disease: str,
    disease_forms: list[str],
    target_sentences: list[dict],
    disease_sentences: list[dict],
    macro_context_terms: list[str] | None = None,
    mode: str = "benchmark",
    grounding_audit: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Extract orthogonal target-proximal mechanisms and upstream disease landmarks across 130 interleaved sentences/side."""
    t_rows = target_sentences[:130]
    d_rows = disease_sentences[:130]
    t_texts = [str(r.get("sentence") or "") for r in t_rows]
    d_texts = [str(r.get("sentence") or "") for r in d_rows]
    t_sample = "\n".join(f"[{i}] {s}" for i, s in enumerate(t_texts)) or "(no sentences)"
    d_sample = "\n".join(f"[{i}] {s}" for i, s in enumerate(d_texts)) or "(no sentences)"
    macro_hint = ", ".join(macro_context_terms or ()) or "molecular, cellular, tissue, organ"

    is_bench = (mode == "benchmark")
    t_mode_rule = (
        f"- STRICT ANTI-LEAKAGE GROUNDING RULE (BENCHMARK MODE): Extract ONLY mechanisms explicitly mentioned in the numbered pre-cutoff sentences [0]..[{max(0, len(t_texts) - 1)}] above! Do NOT brainstorm or supplement any outside prior-knowledge hypotheses absent from the sentences above. For every item, return `\"source_ids\": [i, ...]` citing 1-3 sentence indices from above where this mechanism appears.\n"
        if is_bench
        else f"- DISCOVERY HYPOTHESIS ALLOWANCE: Prioritize mechanisms attested in the numbered sentences above (citing `\"source_ids\": [i, ...]` when present), and you may supplement 1-2 well-established canonical downstream biological mechanisms of this target relevant to `{macro_hint}` (with `\"source_ids\": []`); every anchor will undergo strict verbatim literature verification.\n"
    )
    d_mode_rule = (
        f"- STRICT ANTI-LEAKAGE GROUNDING RULE (BENCHMARK MODE): Extract ONLY pathogenic mechanisms explicitly mentioned in the numbered pre-cutoff sentences [0]..[{max(0, len(d_texts) - 1)}] above! Do NOT brainstorm or supplement outside textbook landmarks absent from the sentences above. For every item, return `\"source_ids\": [i, ...]` citing 1-3 sentence indices from above.\n"
        if is_bench
        else "- DISCOVERY HYPOTHESIS ALLOWANCE: Prioritize landmarks attested in the numbered sentences above (citing `\"source_ids\": [i, ...]`), and you may include 1-2 canonical upstream pathogenic landmarks of this disease if under-sampled above (with `\"source_ids\": []`); every landmark will undergo strict verbatim verification.\n"
    )
    ask_starts = 6

    t_prompt = (
        f"Target: {target}\n"
        f"Destination Disease: {disease} (Official MeSH physiological system context: {macro_hint})\n"
        f"Below are {len(t_texts)} numbered multi-source interleaved verbatim pre-cutoff abstract sentences mentioning the target:\n"
        f"{t_sample}\n\n"
        f"Extract up to {ask_starts} ORTHOGONAL DOWNSTREAM proximal biological mechanisms, reactions, signaling cascades, receptor/substrate modifications, or specific cell-subset functions CAUSED, EXECUTED, or REGULATED by the target (`Target ===> Start`).\n"
        "CRITICAL DIRECTION RULE: NEVER return upstream transcription factors, nuclear receptors, hormones, or inducers that regulate the target's own gene expression!\n"
        "Specificity, Carrier Preservation & Grounding Rules:\n"
        "- Cover DISTINCT mechanistic axes (e.g., distinct binding domains/partners, intracellular signaling effectors, trafficking/recycling/cleavage steps, or immune/tissue cell-subset functions) rather than rephrasings of one event.\n"
        "- UNIPOLAR STATE RULE: Each node MUST represent a single biological pole or direction. NEVER collapse opposing poles or opposing actions into one node (forbid `X/Y balance`, `M1/M2 polarization`, `Th17-Treg imbalance`, or `A inhibition and B stimulation` — split opposing poles into separate unipolar nodes).\n"
        "- INTRINSIC TARGET POLARITY RULE: Name `Start` after the endogenous target's native physiological or pathological action (e.g., channel ion current generation, enzymatic substrate conversion, or kinase pathway activation). NEVER bake an exogenous inhibitor/antagonist/drug effect (such as `current reduction`, `injury reduction`, or `allodynia attenuation`) into `Start` when the endogenous target itself drives the current or pathway!\n"
        "- PRESERVE ESSENTIAL PHYSIOLOGICAL CELL-SUBSET OR TISSUE CARRIERS in `name` (2-6 words) whenever biologically distinguishing (e.g., `Effector memory T cell activation`, `Th2 lymphocyte STAT6 phosphorylation`, `IgG endosomal salvage recycling`, `LDLR EGF-A domain binding`, `Alternative pathway C3bBb formation`) instead of vague generic labels; HOWEVER, NEVER bake unrelated tumor/cancer cell lines or unrelated-organ test cell types (e.g. `mammary cancer cell`, `glioma`, `chondrocyte`, `HeLa`, `HEK293`) into `Start` when Destination Disease is not that cancer/organ — prioritize physiological/immune signaling mechanisms attested in the sentences!\n"
        f"- MARKOV NODE INDEPENDENCE (CRITICAL): Name the downstream effector, signaling cascade, product, or cell-subset process directly — do NOT prefix `{target}-mediated / {target}-associated / {target}-induced / {target}-dependent` onto `name` or `forms` (unless `{target}` itself is physically cleaved or misfolded into that species), so that Hop 2 (`Start ===> Next`) can retrieve downstream mechanism papers without requiring `{target}` to be re-mentioned!\n"
        + t_mode_rule
        + "- In `forms`, provide 4-6 concise PubMed abstract search phrases / standard abbreviations (MUST include at least two 2-word core entity+event search phrases like `\"IgG recycling\"`, `\"IgG half-life\"`, `\"STAT6 phosphorylation\"`, `\"TEM activation\"`; retain biological/cellular/pathway specificity in `forms` and NEVER collapse a `Start` node's `forms` to a bare generic 2-3 word second-messenger or class phrase such as `\"adenylyl cyclase inhibition\"` or `\"kinase activation\"` that matches unrelated receptors, and never put a bare 1-word gene symbol as synonym of an event).\n"
        "- Do NOT return the target itself, the destination disease itself, germline mutations, or drug names.\n"
        'Return JSON: {"starts": [{"name": "...", "forms": ["...", "..."], "source_ids": [0]}]}'
    )

    d_prompt = (
        f"Disease: {disease} (Target under investigation: {target}; MeSH physiological system: {macro_hint})\n"
        f"Below are {len(d_texts)} numbered multi-source interleaved verbatim pre-cutoff abstract sentences mentioning the disease:\n"
        f"{d_sample}\n\n"
        "Extract up to 6 ORTHOGONAL UPSTREAM PATHOGENIC MECHANISMS across molecular, cellular, and tissue-pathology levels that directly CAUSE, DRIVE, or CONSTITUTE "
        f"`{disease}` (`Landmark ===> {disease}`).\n"
        "CRITICAL CAUSAL BOUNDARY:\n"
        f"- INCLUDE only upstream or core pathogenic mechanisms leading INTO `{disease}` (e.g., specific immune/cytokine/complement/chemokine activation, pathogenic autoantibody or metabolite accumulation, impaired clearance, tissue deposition, or specific target-organ cellular injury).\n"
        "- MULTI-AXIS TERMINAL PHENOTYPE RULE: Ensure orthogonal upstream landmarks span ALL attested pathogenic layers in the sentences above: (1) molecular, metabolic, or ion/solute transport initiation, (2) immune or cellular amplification, AND (3) chronic structural, tissue-remodeling, or terminal organ-pathology phenotypes (such as tissue fibrosis, myofibroblast/ECM collagen deposition, impaired mucociliary or secretory clearance, defective mineralization/osteomalacia, or ventricular/vascular remodeling) whenever attested in the numbered sentences.\n"
        "- UNIPOLAR STATE RULE: Each node MUST represent a single biological pole or direction. NEVER collapse opposing poles or opposing actions into one node (forbid `X/Y balance`, `M1/M2 polarization`, `Th17-Treg imbalance`, or `A inhibition and B stimulation` — split opposing poles into separate unipolar nodes).\n"
        "- NEVER include germline gene mutations, alleles, or polymorphisms (e.g., 'LDLR gene mutations') — landmarks must be modifiable molecular, cellular, or physiological processes.\n"
        f"- STRICTLY EXCLUDE late downstream clinical complications or sequelae CAUSED BY `{disease}` (e.g., atherosclerosis/coronary disease downstream of hypercholesterolemia; dialysis/transplantation downstream of nephropathy).\n"
        "- PRESERVE SPECIFIC CELL/TISSUE/MOLECULAR IDENTITY in `name` (2-6 words, e.g., `Esophageal epithelial eotaxin-3 induction`, `Mesangial Gd-IgA1 immune complex deposition`, `Postsynaptic AChR loss`), and provide 4-6 concise PubMed surface phrasings / abbreviations in `forms` (MUST include at least two 2-word core search phrases like `\"AChR loss\"`, `\"AChR autoantibodies\"`, `\"eotaxin-3 release\"`, `\"IgA1 deposition\"`).\n"
        + d_mode_rule
        + "- Do NOT return the target itself, the disease name itself, or drug names.\n"
        'Return JSON: {"landmarks": [{"name": "...", "forms": ["...", "..."], "source_ids": [0]}]}'
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        ft = pool.submit(llm.ask_json, t_prompt, thinking=True)
        fd = pool.submit(llm.ask_json, d_prompt, thinking=True)
        try:
            t_res = ft.result() if ft else {}
        except Exception:
            t_res = {}
        try:
            d_res = fd.result() if fd else {}
        except Exception:
            d_res = {}
    if isinstance(t_res, list):
        t_res = {"starts": t_res}
    elif not isinstance(t_res, dict):
        t_res = {}
    if isinstance(d_res, list):
        d_res = {"landmarks": d_res}
    elif not isinstance(d_res, dict):
        d_res = {}

    t_prefix_re = re.compile(
        rf"^(?:{re.escape(target)})[-\s]+(?:associated|mediated|induced|dependent|driven|enhanced|regulated|stimulated)\s+",
        re.IGNORECASE,
    )
    starts: list[dict] = []
    raw_starts_list = t_res.get("starts")
    for x in (raw_starts_list if isinstance(raw_starts_list, list) else []):
        if not (isinstance(x, dict) and x.get("name") and not is_germline_mutation_node(x.get("name"))):
            continue
        raw_nm = " ".join(str(x["name"]).split()).strip()
        if is_bipolar_collapsed_node(raw_nm):
            if grounding_audit is not None:
                grounding_audit["bipolar_blocked"] = grounding_audit.get("bipolar_blocked", 0) + 1
                grounding_audit["blocked_proposals"].append({"stage": "opening_start", "name": raw_nm, "reason": "bipolar_state_collapse"})
            continue
        nm = raw_nm
        stripped = t_prefix_re.sub("", nm).strip()
        if len(stripped.split()) >= 2:
            nm = stripped[0].upper() + stripped[1:]
        if is_bipolar_collapsed_node(nm):
            if grounding_audit is not None:
                grounding_audit["bipolar_blocked"] = grounding_audit.get("bipolar_blocked", 0) + 1
                grounding_audit["blocked_proposals"].append({"stage": "opening_start", "name": nm, "reason": "bipolar_state_collapse"})
            continue
        cleaned_forms = []
        x_forms = x.get("forms")
        for f in (x_forms if isinstance(x_forms, list) else []):
            fs = t_prefix_re.sub("", " ".join(str(f).split()).strip()).strip()
            if fs:
                cleaned_forms.append(fs)
        x_sids = x.get("source_ids")
        src_ids = [i for i in (x_sids if isinstance(x_sids, list) else []) if isinstance(i, int)]
        if is_bench:
            ok, matched_ids = is_proposal_grounded_in_sentences(
                nm, cleaned_forms, t_texts, src_ids, excluded_anchor_forms=target_forms
            )
            if not ok:
                if grounding_audit is not None:
                    grounding_audit["ungrounded_blocked"] += 1
                    grounding_audit["blocked_proposals"].append({"stage": "opening_start", "name": nm})
                continue
            if grounding_audit is not None:
                grounding_audit["grounded_kept"] += 1
            starts.append({"name": nm, "forms": cleaned_forms, "grounded_sentence_ids": matched_ids})
        else:
            starts.append({"name": nm, "forms": cleaned_forms})
        if len(starts) >= 6:
            break

    landmarks: list[dict] = []
    raw_lm_list = d_res.get("landmarks")
    for x in (raw_lm_list if isinstance(raw_lm_list, list) else []):
        if not (isinstance(x, dict) and x.get("name") and not is_germline_mutation_node(x.get("name"))):
            continue
        nm = " ".join(str(x["name"]).split()).strip()
        if is_bipolar_collapsed_node(nm):
            if grounding_audit is not None:
                grounding_audit["bipolar_blocked"] = grounding_audit.get("bipolar_blocked", 0) + 1
                grounding_audit["blocked_proposals"].append({"stage": "opening_landmark", "name": nm, "reason": "bipolar_state_collapse"})
            continue
        x_forms = x.get("forms")
        raw_f = [" ".join(str(f).split()).strip() for f in (x_forms if isinstance(x_forms, list) else []) if str(f).strip()]
        x_sids = x.get("source_ids")
        src_ids = [i for i in (x_sids if isinstance(x_sids, list) else []) if isinstance(i, int)]
        if is_bench:
            ok, matched_ids = is_proposal_grounded_in_sentences(
                nm, raw_f, d_texts, src_ids, excluded_anchor_forms=disease_forms
            )
            if not ok:
                if grounding_audit is not None:
                    grounding_audit["ungrounded_blocked"] += 1
                    grounding_audit["blocked_proposals"].append({"stage": "opening_landmark", "name": nm})
                continue
            if grounding_audit is not None:
                grounding_audit["grounded_kept"] += 1
            landmarks.append({"name": nm, "forms": raw_f, "grounded_sentence_ids": matched_ids})
        else:
            landmarks.append({"name": nm, "forms": raw_f})
        if len(landmarks) >= 6:
            break
    return starts, landmarks


_BENIGN_DIFF_TITLE_RE = re.compile(r"\b(?:benign|hyperplasia|versus|vs\.?)\b", re.IGNORECASE)


def _verify_candidate_edges_batch(
    llm: CodingPlanLLM,
    *,
    target: str,
    disease: str,
    edge_bundles: list[dict],
    target_forms: list[str] | None = None,
    disease_forms: list[str] | None = None,
    allow_oncology: bool = True,
) -> list[dict]:
    """Fast (`thinking=False`) parallel micro-batched check of syntactic binding + strict Left->Right causal direction."""
    if not edge_bundles:
        return []
    t_forms_eff = list(target_forms or [target])
    pre_rejected: dict[int, dict] = {}
    llm_bundles: list[tuple[int, dict]] = []
    for idx, b in enumerate(edge_bundles):
        if is_tautological_hop(b["left_name"], b["right_name"], t_forms_eff):
            pre_rejected[idx] = {**b, "status": "tautology", "kept_sentences": []}
        else:
            llm_bundles.append((idx, b))
    if not llm_bundles:
        return [pre_rejected[i] for i in range(len(edge_bundles))]
    if len(llm_bundles) > VERIFY_BATCH_EDGES:
        sub_only = [b for _, b in llm_bundles]
        chunks = [sub_only[i:i + VERIFY_BATCH_EDGES] for i in range(0, len(sub_only), VERIFY_BATCH_EDGES)]
        sub_out: list[dict] = []
        pool_cap = max(4, int(llm.stats.get("key_pool_size", 1)) * 3)
        with ThreadPoolExecutor(max_workers=min(pool_cap, len(chunks))) as pool:
            futs = [
                pool.submit(
                    _verify_candidate_edges_batch,
                    llm,
                    target=target,
                    disease=disease,
                    edge_bundles=ch,
                    target_forms=t_forms_eff,
                    disease_forms=disease_forms,
                    allow_oncology=allow_oncology,
                )
                for ch in chunks
            ]
            for f in futs:
                sub_out.extend(f.result())
        merged_all: list[dict] = []
        sub_iter = iter(sub_out)
        for i in range(len(edge_bundles)):
            merged_all.append(pre_rejected[i] if i in pre_rejected else next(sub_iter))
        return merged_all

    active_bundles = [b for _, b in llm_bundles]
    blocks = []
    for e_idx, b in enumerate(active_bundles):
        sent_lines = "\n".join(
            f"    [{s_idx}] {row['sentence']}"
            for s_idx, row in enumerate(b["raw_sentences"][:CANDIDATE_SENTENCES_PER_EDGE])
        )
        blocks.append(
            f"Edge {e_idx}: {b['left_name']}  ===(must drive/affect)===>  {b['right_name']}\n"
            f"  Left forms: {b['left_forms'][:5]}\n"
            f"  Right forms: {b['right_forms'][:5]}\n"
            + (f"  {b['mesh_note']}\n" if b.get("mesh_note") else "")
            + f"  Candidate abstract sentences:\n{sent_lines}"
        )

    prompt = (
        f"Overall mechanistic investigation: Target `{target}` ---> Disease `{disease}`.\n\n"
        "Evaluate each directed candidate edge `Left ===> Right` and its verbatim PubMed sentences:\n\n"
        + "\n\n".join(blocks)
        + "\n\nRules for each Edge:\n"
        "1. `is_tautology`: true ONLY if Left and Right are literally the exact same biological molecule/event/disorder merely worded differently "
        "(e.g., 'LDL clearance' vs 'Hepatic clearance of LDL'). Distinct steps (binding -> signaling/degradation -> effector expression -> cell recruitment -> tissue injury -> clinical disease) have `is_tautology`: false.\n"
        f"2. `is_downstream_complication_detour`: true ONLY if a node (other than `{disease}`) is a late downstream complication CAUSED BY `{disease}` rather than an upstream mechanism leading into `{disease}`.\n"
        "3. For each sentence index `i`, assign `label` strictly from these 7 choices, anchoring polarity to the LITERAL PHRASING OF `Right`'s NODE LABEL:\n"
        "   - `forward_promotes`: BOTH Left and Right concepts are syntactically bound in the sentence, AND intact/increased Left ACTIVATES, INDUCES, INCREASES, UPREGULATES, CATALYZES, PRODUCES, RECRUITS, DEPOSITS, or MAINTAINS the literal state named by `Right` (`Left ===(+)===> Right`). "
        "LITERAL `Right` NORMAL-PROCESS RULE: When `Right` names a normal/increased physiological process (e.g., 'chloride secretion', 'phosphate reabsorption'), `'blockade/knockout/mutation/loss of Left suppresses/reduces/impairs Right'` proves intact Left normally PROMOTES/MAINTAINS Right -> label `forward_promotes`!\n"
        "   - `forward_inhibits`: BOTH Left and Right concepts are syntactically bound, AND intact/increased Left INHIBITS, SUPPRESSES, DEGRADES, DOWNREGULATES, DEPLETES, CLEARS, BLOCKS, PROTECTS AGAINST, AMELIORATES, ATTENUATES, or PREVENTS the literal state named by `Right` (`Left ===(-)===> Right`). "
        "LITERAL `Right` DEFECT/PATHOLOGY & COMPENSATORY LOSS RULES: "
        "(a) When `Right` names a defect, impairment, toxic accumulation, or tissue injury, `'mutations/loss/deficiency of Left cause/drive Right'` OR `'Left protects against/ameliorates/attenuates/clears Right'` => MUST label `forward_inhibits`, NEVER `forward_promotes`! "
        "(b) INVERSE / COMPENSATORY LOSS POLARITY: If a sentence states `'downregulation/loss/impairment of Left forces/induces compensatory upregulation of Right'` (while `Left` represents intact/upregulated activity) => MUST label `forward_inhibits`, NEVER `forward_promotes`!\n"
        "   - `associative`: Both Left and Right concepts are syntactically linked by an explicit statistical, clinical, or observational association (`correlates with`, `is associated with`, `predicts`, `parallels`) without proving directional `Left ===> Right` causation. "
        "AUTOCRINE/PARACRINE FEEDBACK RULE: If `Left` is a downstream secreted cytokine/effector and `Right` is an intracellular kinase or transcription factor already upstream of `Left` from the root target, label autocrine/paracrine feedback `associative` rather than `forward_promotes`. "
        "PARALLEL CO-REGULATED BRANCH RULE: If a sentence describes `Left` and `Right` purely as parallel or co-regulated downstream branches of a common upstream receptor/stimulus (e.g., `'not only from Left, but also from Right'`, `'receptor X inhibits Left and activates Right'`, `'couple to both Left and Right'`, or distinct Galpha vs Gbetagamma effector arms) without demonstrating that `Left` itself causes or alters `Right`, label it `associative` or `co-occurrence`, NEVER `forward_promotes` or `forward_inhibits`! "
        "CRITICAL DIRECTION & BRACKET CHECKS: (a) `'X occurs BY / VIA / THROUGH / BECAUSE OF / DUE TO / RESULTING FROM Y'` means `Y ===> X`! If X is Left and Y is Right, label it `reverse_causal`, NEVER `forward_promotes`/`forward_inhibits`! (b) Clinical trial enrollment brackets / lab cutoff definitions like `patients with X (lab > 140 mg/dl)` or pure study-objective statements (`To investigate whether...`) are `co-occurrence`.\n"
        "   - `reverse_causal`: Sentence states causality in the OPPOSITE direction `Right ===> Left` (including `'Left occurs by/via/due to/because of Right'`, or perturbation of Right alters Left).\n"
        "   - `co-occurrence`: Both Left and Right concepts are genuinely present in the sentence (including study-objective sentences or enrollment definitions) without stating a causal action or explicit association.\n"
        "   - `denied`: Sentence explicitly states Left does NOT affect, cause, alter, or correlate with Right.\n"
        "   - `unbound`: False homonym/acronym match, OR matched words modify unrelated clauses rather than genuinely representing both Left and Right concepts.\n\n"
        "Return strictly JSON:\n"
        '{"edges": [{"edge_index": 0, "is_tautology": false, "is_downstream_complication_detour": false, '
        '"sentences": [{"i": 0, "label": "forward_promotes"}]}]}'
    )

    try:
        reply = llm.ask_json(prompt, thinking=False)
    except Exception:
        reply = {}
    if isinstance(reply, list):
        reply = {"edges": reply}
    elif not isinstance(reply, dict):
        reply = {}
    raw_edges_reply = reply.get("edges")
    by_idx = {
        int(item["edge_index"]): item
        for item in (raw_edges_reply if isinstance(raw_edges_reply, list) else [])
        if isinstance(item, dict) and isinstance(item.get("edge_index"), int)
    }

    verified_sub: list[dict] = []
    for e_idx, b in enumerate(active_bundles):
        verdict = by_idx.get(e_idx) or {}
        if verdict.get("is_tautology"):
            verified_sub.append({**b, "status": "tautology", "kept_sentences": []})
            continue
        if verdict.get("is_downstream_complication_detour"):
            verified_sub.append({**b, "status": "downstream_detour", "kept_sentences": []})
            continue

        raw_v_sents = verdict.get("sentences")
        s_labels = {
            int(s["i"]): str(s.get("label") or "").strip().casefold()
            for s in (raw_v_sents if isinstance(raw_v_sents, list) else [])
            if isinstance(s, dict) and isinstance(s.get("i"), int)
        }
        raw_slice = b["raw_sentences"][:CANDIDATE_SENTENCES_PER_EDGE]
        labeled_rows: list[dict] = []
        reverse_count = 0
        _REL_MAP = {
            "forward_promotes": ("related", "causal_promotes", "+"),
            "forward_causal": ("related", "causal_promotes", "+"),
            "related": ("related", "causal_promotes", "+"),
            "forward_inhibits": ("related", "causal_inhibits", "-"),
            "associative": ("related", "associative", "~"),
        }
        for s_idx, orig_row in enumerate(raw_slice):
            lbl = s_labels.get(s_idx, "")
            if lbl in _REL_MAP:
                row_copy = dict(orig_row)
                # Pure-code deterministic study-aim/question post-gate: never allow a pure "To investigate..." sentence to claim `related`
                if is_study_aim_only_sentence(str(row_copy.get("sentence") or "")):
                    row_copy["relation"] = "co-occurrence"
                    row_copy["sub_relation"] = "study_objective"
                else:
                    top_rel, sub_rel, pol = _REL_MAP[lbl]
                    row_copy["relation"] = top_rel
                    row_copy["sub_relation"] = sub_rel
                    row_copy["polarity"] = pol
                labeled_rows.append(row_copy)
            elif lbl == "reverse_causal":
                reverse_count += 1
            elif lbl in ("co-occurrence", "denied"):
                row_copy = dict(orig_row)
                row_copy["relation"] = lbl
                labeled_rows.append(row_copy)

        d_check = [f for f in (disease_forms or ([disease] if disease else [])) if f]

        def _is_oncology_rel_row(row: dict) -> bool:
            sent_txt = str(row.get("sentence") or "")
            if is_oncology_text(sent_txt):
                return True
            title_txt = str(row.get("title") or "")
            journal_txt = str(row.get("journal") or "")
            tj_blob = f"{title_txt} {journal_txt}".strip()
            if tj_blob and is_oncology_text(tj_blob) and not _BENIGN_DIFF_TITLE_RE.search(title_txt):
                if not entity_in_sentence(sent_txt, d_check):
                    return True
            return False

        rel_order = {"related": 0, "denied": 1, "co-occurrence": 2}
        if not allow_oncology:
            rel_rows = [r for r in labeled_rows if r.get("relation") == "related"]
            if rel_rows:
                onco_flags = [_is_oncology_rel_row(r) for r in rel_rows]
                all_onco = all(onco_flags)
                any_disease = bool(d_check) and any(
                    entity_in_sentence(str(r.get("sentence") or ""), d_check) for r in rel_rows
                )
                if all_onco and not any_disease:
                    non_onco_other = [
                        r for r in labeled_rows
                        if r.get("relation") != "related" and not _is_oncology_rel_row(r)
                    ]
                    if not non_onco_other:
                        verified_sub.append({**b, "status": "organ_mismatch:oncology_evidence_only", "kept_sentences": []})
                        continue
                    labeled_rows = non_onco_other
                elif not all_onco and any(onco_flags):
                    labeled_rows = [
                        r for r in labeled_rows
                        if not (r.get("relation") == "related" and _is_oncology_rel_row(r))
                    ]

        labeled_rows.sort(key=lambda r: rel_order.get(r["relation"], 9))
        kept = labeled_rows[:SENTENCE_CAP]
        counts = _edge_counts(kept)

        if counts["related"] == 0 and counts["denied"] > 0:
            verified_sub.append({**b, "status": "contradicted", "kept_sentences": kept})
        elif counts["related"] == 0 and reverse_count > 0:
            verified_sub.append({**b, "status": "reverse_direction", "kept_sentences": []})
        elif counts["related"] == 0 and counts["co-occurrence"] == 0:
            verified_sub.append({**b, "status": "no_valid_evidence", "kept_sentences": []})
        else:
            verified_sub.append({**b, "status": "ok", "kept_sentences": kept})

    verified_out: list[dict] = []
    sub_iter = iter(verified_sub)
    for i in range(len(edge_bundles)):
        verified_out.append(pre_rejected[i] if i in pre_rejected else next(sub_iter))
    return verified_out


def _propose_next_branches(
    llm: CodingPlanLLM,
    *,
    target: str,
    target_forms: list[str],
    disease: str,
    current_name: str,
    current_forms: list[str],
    path_names: list[str],
    incoming_sentences: list[str],
    outgoing_sentences: list[str],
    landmark_names: list[str],
    already_tried: list[str],
    occupied_hubs: list[str],
    depth: int = 1,
    mode: str = "benchmark",
    enable_wave1_thinking: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Cross-disciplinary branch proposer with Dual-Mode grounding (`benchmark` strict text-grounded vs `discovery`)."""
    in_slice = list(incoming_sentences[:4])
    out_slice = list(outgoing_sentences[:28])
    evidence_pool = [*in_slice, *out_slice]

    in_lines = [f"[{i}] (incoming) {s}" for i, s in enumerate(in_slice)]
    out_lines = [f"[{len(in_slice) + j}] (outgoing) {s}" for j, s in enumerate(out_slice)]
    numbered_block = "\n".join([*in_lines, *out_lines]) or "(none)"

    lm_block = ", ".join(landmark_names) if landmark_names else disease
    tried_block = ", ".join(already_tried) if already_tried else "(none)"
    occ_block = ", ".join(occupied_hubs[:12]) if occupied_hubs else "(none)"
    is_bench = (mode == "benchmark")

    if is_bench and not evidence_pool:
        return [], []

    ask_n = (BRANCH_PROPOSALS + 1) if is_bench else BRANCH_PROPOSALS
    mode_rule = (
        f"- STRICT ANTI-LEAKAGE GROUNDING RULE (BENCHMARK MODE): Every proposed next-step mechanism MUST be explicitly mentioned in the numbered pre-cutoff sentences [0]..[{max(0, len(evidence_pool) - 1)}] above! NEVER invent or brainstorm a molecule/pathway from training memory that is absent from the numbered sentences above. Return `\"source_ids\": [i, ...]` for every proposal.\n"
        if is_bench
        else "- DISCOVERY EXPLORATION RULE: Prioritize downstream effectors attested in the numbered sentences above (citing `\"source_ids\": [i, ...]`), and you may propose up to 1 cross-disciplinary mechanistic bridge hypothesis (with `\"source_ids\": []`) toward the upstream landmarks to be verified against verbatim literature.\n"
    )

    prompt = (
        f"Target: {target}\n"
        f"Destination Disease: {disease}\n"
        f"Pre-verified upstream pathogenic landmarks of `{disease}`: {lm_block}\n"
        f"Current causal path: {' -> '.join(path_names)}\n"
        f"Current frontier node: {current_name} (synonyms: {current_forms[:5]})\n"
        f"Already evaluated from `{current_name}`: {tried_block}\n"
        f"Hubs already present in DAG: {occ_block}\n\n"
        f"Numbered pre-cutoff sentences around `{current_name}`:\n{numbered_block}\n\n"
        f"Propose up to {ask_n} specific next-step biological mechanisms/entities (`{current_name} ===> proposal`) "
        f"that bridge causally toward the upstream landmarks of `{disease}`.\n"
        "Directionality, Specificity & Grounding Rules:\n"
        "- Strictly FORWARD causal direction (`current_name ===> proposal`): NEVER propose an upstream mutation or upstream regulator of `current_name`.\n"
        + mode_rule
        + "- Balance exploration & convergence: at least 2 proposals should explore novel specific mechanisms not in `Hubs already present in DAG`; 1 proposal may converge onto an existing high-value hub or directly bridge toward an upstream landmark.\n"
        "- AVOID generic ubiquitous housekeeping / cellular-stress glue words (`reactive oxygen species`, `oxidative stress`, `ER stress`, `generic apoptosis`, `glucose/lactate metabolism`) unless uniquely specific to this disease's core pathology. Prefer specific transcription factors, cytokines/chemokines, immune cell subsets, receptors, or organ-specific effectors!\n"
        "- UNIPOLAR STATE RULE: Each proposed node MUST represent a single biological pole or direction. NEVER collapse opposing poles or opposing actions into one node (forbid `X/Y balance`, `M1/M2 polarization`, `Th17-Treg imbalance`, or `A inhibition and B stimulation` — split opposing poles into separate unipolar nodes).\n"
        f"- NEVER propose late clinical complications caused BY `{disease}`, drug names, `{target}`, or nodes already on the current path.\n"
        "- Use specific canonical biomedical noun phrases (2-6 words, preserving essential cell/tissue identity when relevant) + 4-6 concise PubMed search phrases / abbreviations in `forms` (MUST include at least two 2-word core entity+event search phrases like `\"IgG autoantibodies\"`, `\"AChR loss\"`, `\"CD40L upregulation\"`).\n"
        'Return JSON: {"proposals": [{"name": "...", "forms": ["...", "..."], "source_ids": [0]}]}'
    )
    try:
        res = llm.ask_json(prompt, thinking=(depth == 1 and enable_wave1_thinking))
    except Exception:
        return [], []
    if isinstance(res, list):
        res = {"proposals": res}
    elif not isinstance(res, dict):
        return [], []
    kept_out: list[dict] = []
    blocked_out: list[dict] = []
    excl_forms = [*current_forms, *target_forms]
    raw_props = res.get("proposals")
    for item in (raw_props if isinstance(raw_props, list) else []):
        if not (isinstance(item, dict) and str(item.get("name") or "").strip() and not is_germline_mutation_node(item.get("name"))):
            continue
        nm = " ".join(str(item["name"]).split())
        if is_bipolar_collapsed_node(nm):
            blocked_out.append({"stage": f"branch_depth_{depth}", "from": current_name, "name": nm, "reason": "bipolar_state_collapse"})
            continue
        item_forms = item.get("forms")
        f_list = [str(x).strip() for x in (item_forms if isinstance(item_forms, list) else []) if str(x).strip()]
        item_sids = item.get("source_ids")
        src_ids = [i for i in (item_sids if isinstance(item_sids, list) else []) if isinstance(i, int)]
        if is_bench:
            ok, matched_ids = is_proposal_grounded_in_sentences(
                nm, f_list, evidence_pool, src_ids, excluded_anchor_forms=excl_forms
            )
            if not ok:
                blocked_out.append({"stage": f"branch_depth_{depth}", "from": current_name, "name": nm})
                continue
            kept_out.append({"name": nm, "forms": f_list, "grounded_sentence_ids": matched_ids})
        else:
            kept_out.append({"name": nm, "forms": f_list})
        if len(kept_out) >= BRANCH_PROPOSALS:
            break
    return kept_out, blocked_out


def _enumerate_raw_paths(dag: EvidenceDAG, *, block_consecutive_q4: bool = True) -> list[list[dict]]:
    """Enumerate simple paths `Target -> ... -> Disease` with asymmetric bidirectional cycle pruning, 3-node feedback suppression & consecutive-Q4 guard."""
    # BFS shortest distance from Target on `related > 0` edges first (then co-occurrence fallback)
    dist_from_target: dict[str, int] = {dag.target_cid: 0}
    q = deque([dag.target_cid])
    while q:
        cur = q.popleft()
        d_cur = dist_from_target[cur]
        for e in dag.outgoing(cur):
            if e["counts"]["related"] <= 0:
                continue
            nxt = e["v"]
            if nxt not in dist_from_target:
                dist_from_target[nxt] = d_cur + 1
                q.append(nxt)
    q_all = deque(list(dist_from_target.keys()))
    while q_all:
        cur = q_all.popleft()
        d_cur = dist_from_target[cur]
        for e in dag.outgoing(cur):
            nxt = e["v"]
            if nxt not in dist_from_target:
                dist_from_target[nxt] = d_cur + 1
                q_all.append(nxt)

    suppressed_edges: set[tuple[str, str]] = set()
    for (u, v), e_uv in dag.edges.items():
        if u in (dag.target_cid, dag.disease_cid) or v in (dag.target_cid, dag.disease_cid):
            continue
        if (v, u) not in dag.edges or (v, u) in suppressed_edges or (u, v) in suppressed_edges:
            continue
        e_vu = dag.edges[(v, u)]
        sc_uv = (e_uv["counts"]["related"], e_uv["counts"]["co-occurrence"], -dist_from_target.get(u, 99))
        sc_vu = (e_vu["counts"]["related"], e_vu["counts"]["co-occurrence"], -dist_from_target.get(v, 99))
        if sc_uv >= sc_vu:
            suppressed_edges.add((v, u))
        else:
            suppressed_edges.add((u, v))

    t_forms_dag = list((dag.nodes.get(dag.target_cid) or {}).get("forms") or [dag.target])
    d_forms_dag = list((dag.nodes.get(dag.disease_cid) or {}).get("forms") or [dag.disease])

    def is_q4(cid: str) -> bool:
        if cid in (dag.target_cid, dag.disease_cid):
            return False
        return classify_node_quadrant(dag.nodes.get(cid) or {}, dag.target, dag.disease) == "Q4_universal_glue"

    def _invalid_intermediate(cid: str, hop_depth: int) -> bool:
        if cid in (dag.target_cid, dag.disease_cid):
            return False
        nm = str((dag.nodes.get(cid) or {}).get("name") or "")
        if is_bipolar_collapsed_node(nm):
            return True
        if is_endpoint_echo_node(nm, t_forms_dag, d_forms_dag, depth=hop_depth):
            return True
        if check_anatomical_organ_mismatch(
            nm,
            dag.mesh,
            dag.disease_trees,
            target_forms=t_forms_dag,
            disease_forms=d_forms_dag,
        ):
            return True
        return False

    # 3-node short-cycle feedback suppression: suppress return edge `(b, a)` when `a -> m -> b` forward cascade exists
    rel_out: dict[str, set[str]] = {}
    for (u, v), e in dag.edges.items():
        if (u, v) not in suppressed_edges and e["counts"]["related"] > 0:
            rel_out.setdefault(u, set()).add(v)

    feedback_edges: set[tuple[str, str]] = set()
    for (b, a), _e_ba in dag.edges.items():
        if (b, a) in suppressed_edges:
            continue
        if a in (dag.target_cid, dag.disease_cid) or b in (dag.target_cid, dag.disease_cid):
            continue
        if (dag.target_cid, a) not in dag.edges or dag.edges[(dag.target_cid, a)]["counts"]["related"] <= 0:
            continue
        if (dag.target_cid, b) not in dag.edges or dag.edges[(dag.target_cid, b)]["counts"]["related"] <= 0:
            continue
        if dist_from_target.get(a, 99) > dist_from_target.get(b, 99):
            continue
        fwd_m = [
            m for m in rel_out.get(a, ())
            if m not in (dag.target_cid, dag.disease_cid, a, b)
            and b in rel_out.get(m, ())
            and not _invalid_intermediate(m, 2)
        ]
        if not fwd_m:
            continue
        rev_m = [
            m2 for m2 in rel_out.get(b, ())
            if m2 not in (dag.target_cid, dag.disease_cid, a, b)
            and a in rel_out.get(m2, ())
            and not _invalid_intermediate(m2, 2)
        ]
        if not rev_m:
            feedback_edges.add((b, a))

    def _run_dfs(blocked_edges: set[tuple[str, str]]) -> list[list[dict]]:
        found_paths: list[list[dict]] = []

        def dfs(curr: str, visited: set[str], edge_stack: list[dict]) -> None:
            if len(edge_stack) > MAX_HOPS:
                return
            if curr == dag.disease_cid:
                if len(edge_stack) >= 2:
                    found_paths.append(list(edge_stack))
                return
            if len(edge_stack) == MAX_HOPS:
                if dag.nodes.get(curr, {}).get("kind") == "landmark" and not _invalid_intermediate(curr, MAX_HOPS):
                    term_edge = dag.edges.get((curr, dag.disease_cid))
                    if (
                        term_edge is not None
                        and (curr, dag.disease_cid) not in blocked_edges
                        and not is_tautological_hop(term_edge["left"], term_edge["right"], t_forms_dag)
                    ):
                        found_paths.append([*edge_stack, term_edge])
                return
            curr_q4 = is_q4(curr)
            next_depth = len(edge_stack) + 1
            for edge in dag.outgoing(curr):
                nxt = edge["v"]
                if (curr, nxt) in blocked_edges or nxt in visited:
                    continue
                if _invalid_intermediate(nxt, next_depth):
                    continue
                if is_tautological_hop(edge["left"], edge["right"], t_forms_dag):
                    continue
                if block_consecutive_q4 and curr_q4 and is_q4(nxt):
                    continue
                visited.add(nxt)
                edge_stack.append(edge)
                dfs(nxt, visited, edge_stack)
                edge_stack.pop()
                visited.remove(nxt)

        dfs(dag.target_cid, {dag.target_cid}, [])
        return found_paths

    if feedback_edges:
        paths = _run_dfs(suppressed_edges | feedback_edges)
        if paths:
            return paths
    return _run_dfs(suppressed_edges)


def annotate_dag_quadrants(dag: EvidenceDAG, retriever: LiteratureRetriever, as_of: date | None) -> None:
    """Compute PubMed background volume (`doc_count`) and endpoint affinities (`max_affinity`) for path intermediate nodes."""
    raw_paths = _enumerate_raw_paths(dag, block_consecutive_q4=False)
    cand_cids = sorted({
        e["u"]
        for p in raw_paths
        for e in p[1:]
        if e["u"] not in (dag.target_cid, dag.disease_cid)
    })
    if not cand_cids:
        return
    t_forms = dag.nodes[dag.target_cid]["forms"]
    d_forms = dag.nodes[dag.disease_cid]["forms"]
    n_target = max(1, retriever.get_concept_doc_count(t_forms, as_of))
    n_disease = max(1, retriever.get_concept_doc_count(d_forms, as_of))

    def _measure_node(cid: str) -> tuple[str, int, int, int, float]:
        nd = dag.nodes[cid]
        forms = nd.get("forms") or [nd["name"]]
        n_doc = retriever.get_concept_doc_count(forms, as_of)
        co_t = retriever.get_pair_co_count(t_forms, forms, as_of)
        co_d = retriever.get_pair_co_count(forms, d_forms, as_of)
        aff_t = co_t / math.sqrt(max(1, n_target) * max(1, n_doc)) if n_doc > 0 else 0.0
        aff_d = co_d / math.sqrt(max(1, n_disease) * max(1, n_doc)) if n_doc > 0 else 0.0
        return cid, n_doc, co_t, co_d, round(max(aff_t, aff_d), 6)

    with ThreadPoolExecutor(max_workers=10) as pool:
        for cid, n_doc, co_t, co_d, max_aff in pool.map(_measure_node, cand_cids):
            nd = dag.nodes[cid]
            nd["doc_count"] = n_doc
            nd["target_co"] = co_t
            nd["disease_co"] = co_d
            nd["max_affinity"] = max_aff
            nd["quadrant"] = classify_node_quadrant(nd, dag.target, dag.disease)


def extract_ranked_axes(dag: EvidenceDAG, max_axes: int = 8, *, direct_pair_count: int = 0) -> list[dict]:
    """Extract directed paths `Target -> ... -> Disease` with Dual-Seat allocation (Consensus Core + Anchored Exploratory)."""
    paths = _enumerate_raw_paths(dag, block_consecutive_q4=True)
    if not paths:
        paths = _enumerate_raw_paths(dag, block_consecutive_q4=False)
    if not paths:
        return []

    has_aff_stats = any(
        "doc_count" in (dag.nodes.get(cid) or {})
        for cid in dag.nodes
        if cid not in (dag.target_cid, dag.disease_cid)
    )
    has_quad_or_co_stats = any(
        any(k in (dag.nodes.get(cid) or {}) for k in ("doc_count", "quadrant", "target_co", "disease_co"))
        for cid in dag.nodes
        if cid not in (dag.target_cid, dag.disease_cid)
    )

    def _path_profile(p: list[dict]) -> dict:
        mids = [e["u"] for e in p[1:]]
        mid_set = frozenset(mids)
        quads = [classify_node_quadrant(dag.nodes.get(c) or {}, dag.target, dag.disease) for c in mids]
        q4_count = sum(1 for q in quads if q == "Q4_universal_glue")
        q3_count = sum(1 for q in quads if q == "Q3_novel_bridge")
        has_non_q4_both_co = any(
            q != "Q4_universal_glue"
            and int((dag.nodes.get(c) or {}).get("target_co") or 0) > 0
            and int((dag.nodes.get(c) or {}).get("disease_co") or 0) > 0
            for c, q in zip(mids, quads)
        )
        glue_bridge_only = bool(
            direct_pair_count == 0
            and has_quad_or_co_stats
            and q4_count >= 1
            and not has_non_q4_both_co
        )
        anchored_bridge = any(
            q in ("Q1_specific_hub", "Q2_canonical_core")
            and min(
                int((dag.nodes.get(c) or {}).get("target_co") or 0),
                int((dag.nodes.get(c) or {}).get("disease_co") or 0),
            ) >= 3
            for c, q in zip(mids, quads)
        )
        unanchored_bridge_chain = bool(
            direct_pair_count == 0
            and has_aff_stats
            and not anchored_bridge
        )
        n = len(p)
        rel_hops = sum(1 for e in p if e["counts"]["related"] > 0)
        all_rel = 1 if rel_hops == n else 0
        end_rel = (1 if p[0]["counts"]["related"] > 0 else 0) + (1 if p[-1]["counts"]["related"] > 0 else 0)
        mean_rel = sum(e["counts"]["related"] for e in p) / n
        if has_aff_stats:
            is_core = (
                all_rel == 1
                and q4_count == 0
                and q3_count == 0
                and not glue_bridge_only
                and not unanchored_bridge_chain
            )
        else:
            is_core = (all_rel == 1 and q4_count == 0 and not glue_bridge_only)
        tier = "consensus_core" if is_core else "anchored_exploratory"
        glue_mids = frozenset(
            c for c in mids
            if is_generic_process_glue_node(str((dag.nodes.get(c) or {}).get("name") or ""), dag.target, dag.disease)
        )
        terminal_landmark = str(p[-1].get("left") or "")
        return {
            "path": p,
            "mids": mid_set,
            "non_q4_mids": frozenset(c for c, q in zip(mids, quads) if q != "Q4_universal_glue"),
            "glue_mids": glue_mids,
            "terminal_landmark": terminal_landmark,
            "edges": {(e["u"], e["v"]) for e in p},
            "n": n,
            "all_rel": all_rel,
            "end_rel": end_rel,
            "rho": rel_hops / n,
            "q4_count": q4_count,
            "q3_count": q3_count,
            "glue_bridge_only": glue_bridge_only,
            "unanchored_bridge_chain": unanchored_bridge_chain,
            "mean_rel": mean_rel,
            "tier": tier,
        }

    profiles = [_path_profile(p) for p in paths]
    selected: list[dict] = []
    seen_node_sets: list[frozenset[str]] = []
    covered_mids: set[str] = set()
    covered_glue_mids: set[str] = set()
    covered_landmarks: set[str] = set()
    covered_edges: set[tuple[str, str]] = set()
    remaining = list(profiles)

    def _pick_next(seat_mode: str, *, enforce_glue_budget: bool = True) -> dict | None:
        best_idx = -1
        best_key: tuple | None = None
        for idx, prof in enumerate(remaining):
            mids = prof["mids"]
            if mids in seen_node_sets:
                continue
            if not prof["all_rel"] and any(prev_set and prev_set.issubset(mids) for prev_set in seen_node_sets):
                continue
            if seat_mode == "core" and prof["tier"] != "consensus_core":
                continue
            novel_mids = len(mids - covered_mids)
            novel_non_q4 = len(prof["non_q4_mids"] - covered_mids)
            if seat_mode == "exploratory" and (prof["tier"] != "anchored_exploratory" or novel_non_q4 == 0 or prof["q4_count"] > 0):
                continue
            if enforce_glue_budget:
                cand_mids = covered_mids | mids
                cand_glue_mids = covered_glue_mids | prof["glue_mids"]
                if cand_mids and (len(cand_glue_mids) / max(1, len(cand_mids))) > 0.10:
                    continue
            novel_glue = len(prof["glue_mids"] - covered_glue_mids)
            total_glue = len(prof["glue_mids"])
            novel_landmark = 1 if prof["terminal_landmark"] not in covered_landmarks else 0
            novel_edges = len(prof["edges"] - covered_edges)
            length_pref = -abs(prof["n"] - 3)
            key = (
                0 if prof["unanchored_bridge_chain"] else 1,
                prof["all_rel"],
                prof["end_rel"],
                -novel_glue,
                -total_glue,
                -prof["q4_count"],
                novel_landmark,
                novel_non_q4,
                round(prof["rho"], 4),
                novel_mids,
                novel_edges,
                length_pref,
                round(prof["mean_rel"], 3),
                -prof["n"],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            return None
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        seen_node_sets.append(chosen["mids"])
        covered_mids.update(chosen["mids"])
        covered_glue_mids.update(chosen["glue_mids"])
        covered_landmarks.add(chosen["terminal_landmark"])
        covered_edges.update(chosen["edges"])
        return chosen

    # Pass 1: Consensus Core seats under <= 10.0% generic-glue budget
    core_quota = min(4, (max_axes + 1) // 2)
    while len(selected) < core_quota:
        if _pick_next("core", enforce_glue_budget=True) is None:
            break

    # Pass 2: Anchored Exploratory seats under <= 10.0% generic-glue budget
    while len(selected) < max_axes:
        if _pick_next("exploratory", enforce_glue_budget=True) is None:
            break

    # Pass 3: Remaining diverse valid paths under <= 10.0% generic-glue budget
    while len(selected) < max_axes:
        if _pick_next("any", enforce_glue_budget=True) is None:
            break

    # Pass 4: Fallback ONLY if Passes 1-3 produced 0 chains (preserves biology when only glue paths exist)
    if len(selected) == 0:
        while len(selected) < max_axes:
            if _pick_next("any", enforce_glue_budget=False) is None:
                break

    axes_out: list[dict] = []
    for prof in selected:
        hops = [
            {
                "left": e["left"],
                "right": e["right"],
                "left_forms": e["left_forms"],
                "right_forms": e["right_forms"],
                "contested": bool(e.get("contested") or (e["counts"]["related"] > 0 and e["counts"]["denied"] > 0)),
                "sentences": e["sentences"],
            }
            for e in prof["path"]
        ]
        ax_item = {"tier": prof["tier"], "hops": hops}
        if prof["glue_bridge_only"]:
            ax_item["glue_bridge_only"] = True
        if prof["unanchored_bridge_chain"]:
            ax_item["unanchored_bridge_chain"] = True
        axes_out.append(ax_item)
    annotate_axes_and_build_risk_card(axes_out, target=dag.target, disease=dag.disease, direct_pair_count=direct_pair_count)
    return axes_out


_HUMAN_STUDY_LEVELS = frozenset({"Human/Clinical", "Human + Animal", "Human Sample"})
_STUDY_LEVEL_ORDER = (
    "Human/Clinical",
    "Human + Animal",
    "Human Sample",
    "Animal In Vivo",
    "In Vitro Cell",
    "Mechanistic",
)


def annotate_axes_and_build_risk_card(
    axes: list[dict],
    *,
    target: str = "",
    disease: str = "",
    direct_pair_count: int = 0,
) -> dict:
    """Pure deterministic chain-level causal sign algebra & evidence-tier risk scorecard (0 LLM overhead)."""
    rank_map = {lvl: len(_STUDY_LEVEL_ORDER) - idx for idx, lvl in enumerate(_STUDY_LEVEL_ORDER)}
    clean_strict_chains = 0
    net_promotes = 0
    net_inhibits = 0
    contested_hops_total = 0
    co_only_hops_total = 0
    assoc_only_hops_total = 0
    human_backed_chains = 0
    any_study_level_seen = False

    for ax in axes:
        hops = ax.get("hops") or []
        hop_signs: list[int] = []
        hop_human: list[bool] = []
        chain_top_lvl = ""
        chain_top_rank = -1
        risk_flags: list[str] = []
        has_contested = False
        has_co_only = False
        has_assoc_only = False
        has_mixed_pol = False

        for h in hops:
            sents = h.get("sentences") or []
            rels = [str(s.get("relation") or "") for s in sents]
            contested = bool(h.get("contested") or (rels.count("related") > 0 and rels.count("denied") > 0))
            if contested:
                has_contested = True
                contested_hops_total += 1
            n_prom = 0
            n_inh = 0
            n_assoc = 0
            hop_top_lvl = ""
            hop_top_rank = -1
            h_has_human = False

            for s in sents:
                sl = str(s.get("study_level") or "").strip()
                if sl:
                    any_study_level_seen = True
                    r_val = rank_map.get(sl, 0)
                    if r_val > hop_top_rank:
                        hop_top_rank = r_val
                        hop_top_lvl = sl
                    if r_val > chain_top_rank:
                        chain_top_rank = r_val
                        chain_top_lvl = sl
                if s.get("relation") == "related":
                    if sl in _HUMAN_STUDY_LEVELS:
                        h_has_human = True
                    sr = str(s.get("sub_relation") or "")
                    if sr == "causal_inhibits" or s.get("polarity") == "-":
                        n_inh += 1
                    elif sr == "associative" or s.get("polarity") == "~":
                        n_assoc += 1
                    else:
                        n_prom += 1

            if rels.count("related") == 0:
                has_co_only = True
                co_only_hops_total += 1
                hop_signs.append(0)
                h["hop_polarity"] = "?"
            elif (n_prom + n_inh) == 0:
                has_assoc_only = True
                assoc_only_hops_total += 1
                hop_signs.append(0)
                h["hop_polarity"] = "~"
            elif n_prom > 0 and n_inh > 0 and n_prom == n_inh:
                has_mixed_pol = True
                hop_signs.append(0)
                h["hop_polarity"] = "±"
            elif n_prom >= n_inh:
                hop_signs.append(1)
                h["hop_polarity"] = "+"
            else:
                hop_signs.append(-1)
                h["hop_polarity"] = "-"

            if hop_top_lvl:
                h["highest_study_level"] = hop_top_lvl
            hop_human.append(h_has_human)

        is_glue_bridge = bool(ax.get("glue_bridge_only"))
        is_unanchored_bridge = bool(ax.get("unanchored_bridge_chain"))
        strict_dir = (
            bool(hops)
            and all(sg in (1, -1) for sg in hop_signs)
            and not has_contested
            and not is_glue_bridge
            and not is_unanchored_bridge
        )
        if strict_dir:
            prod = 1
            for sg in hop_signs:
                prod *= sg
            if prod > 0:
                net_pol = "net_promotes (+)"
                net_promotes += 1
            else:
                net_pol = "net_inhibits (-)"
                net_inhibits += 1
            clean_strict_chains += 1
        else:
            net_pol = "undetermined (~)"

        if is_glue_bridge:
            risk_flags.append("glue_bridge_only")
        if is_unanchored_bridge:
            risk_flags.append("unanchored_bridge_chain")
        if has_contested:
            risk_flags.append("contested_hop")
        if has_co_only:
            risk_flags.append("co_occurrence_gap")
        if has_assoc_only:
            risk_flags.append("associative_only_hop")
        if has_mixed_pol:
            risk_flags.append("mixed_hop_polarity")
        if net_pol == "net_inhibits (-)":
            risk_flags.append("protective_or_inhibitory_net_sign")

        h_count = sum(1 for f in hop_human if f)
        if any_study_level_seen and hops and h_count == 0:
            risk_flags.append("preclinical_only_no_human_hop")
        if hops and h_count >= max(1, len(hops) - 1):
            human_backed_chains += 1

        ax["net_polarity"] = net_pol
        ax["strict_directional_causal"] = strict_dir
        ax["human_hop_ratio"] = f"{h_count}/{len(hops)}"
        if chain_top_lvl:
            ax["highest_study_level"] = chain_top_lvl
        ax["risk_flags"] = risk_flags

    exploratory_non_causal_chains = max(0, len(axes) - clean_strict_chains)
    if not axes or clean_strict_chains == 0:
        conf = "INSUFFICIENT"
    elif contested_hops_total >= 2 or clean_strict_chains < max(1, len(axes) // 2) or exploratory_non_causal_chains >= 3:
        conf = "CAUTION_CONTESTED"
    elif any_study_level_seen and human_backed_chains == 0:
        conf = "MODERATE_PRECLINICAL"
    else:
        conf = "HIGH_CONSENSUS"

    return {
        "target": target,
        "disease": disease,
        "direct_co_sentences": direct_pair_count,
        "total_chains": len(axes),
        "clean_strict_causal_chains": clean_strict_chains,
        "exploratory_non_causal_chains": exploratory_non_causal_chains,
        "net_promotes_chains": net_promotes,
        "net_inhibits_chains": net_inhibits,
        "contested_hops_total": contested_hops_total,
        "co_only_hops_total": co_only_hops_total,
        "assoc_only_hops_total": assoc_only_hops_total,
        "human_backed_chains": human_backed_chains,
        "confidence_tier": conf,
    }


def compute_sentence_count(axes: list[dict]) -> dict:
    instances = 0
    distinct: set[tuple[str, str]] = set()
    for ax in axes:
        for hop in ax.get("hops") or []:
            for row in hop.get("sentences") or []:
                txt = " ".join(str(row.get("sentence") or "").split())
                if not txt:
                    continue
                instances += 1
                distinct.add((txt, str(row.get("doi") or row.get("pmid") or "")))
    return {"instances": instances, "distinct": len(distinct), "axes": len(axes), "joins": 0}


def _synthesize_status_note(llm: CodingPlanLLM, target: str, disease: str, axes: list[dict], direct_pair_sents: list[dict]) -> str:
    if not axes:
        return f"No complete pre-cutoff source-verified mechanistic chain was established between {target} and {disease}."
    lines = []
    for idx, ax in enumerate(axes, 1):
        tier_lbl = ax.get("tier") or "chain"
        chain_str = " -> ".join([ax["hops"][0]["left"], *[h["right"] for h in ax["hops"]]])
        hop_notes = []
        for h in ax["hops"]:
            c = _edge_counts(h["sentences"])
            hop_notes.append(f"{h['left']}->{h['right']} (related={c['related']}, co={c['co-occurrence']}, denied={c['denied']})")
        lines.append(f"Chain {idx} [{tier_lbl}]: {chain_str}\n  Hops: {'; '.join(hop_notes)}")
    direct_info = f"Direct target-disease co-mentioning sentences verified: {len(direct_pair_sents)}."
    prompt = (
        f"Target: {target}\nDisease: {disease}\n{direct_info}\n\n"
        "Verified mechanistic evidence chains:\n"
        + "\n".join(lines)
        + "\n\nWrite a concise, objective scientific synthesis (150-250 words) summarizing:\n"
        "1. Consensus backbone pathways vs. novel cross-disciplinary exploratory branches linking the target to the disease;\n"
        "2. Any transitions supported only by `co-occurrence` or containing `denied` sentences (evidence gaps);\n"
        "3. Key specific cell subsets, molecular effectors, or tissue readouts highlighted across these orthogonal branches."
    )
    try:
        return llm.ask_text(prompt, thinking=False).strip()
    except Exception:
        return f"Constructed {len(axes)} source-verified evidence chains linking {target} to {disease}."


def _allow_oncology_for_trees(disease_trees: list[str] | None) -> bool:
    top_trees = {str(t or "").strip().split(".")[0].upper() for t in (disease_trees or []) if str(t or "").strip()}
    return True if not top_trees else ("C04" in top_trees)


def _close_depth3_frontiers(
    dag: EvidenceDAG,
    llm: CodingPlanLLM,
    retriever: LiteratureRetriever,
    *,
    target: str,
    disease: str,
    target_forms: list[str],
    disease_forms: list[str],
    mesh: str,
    as_of: date | None,
    active_landmark_cids: list[str],
    evaluated_pairs: set[tuple[str, str]],
    t_start: float,
    allow_oncology: bool = True,
    max_elapsed_s: float = 650.0,
    max_nodes: int = 5,
    max_pairs: int = 15,
) -> int:
    """Bounded zero-proposal closure of unexpanded depth-3 non-glue frontiers to disease/landmarks before quadrant annotation."""
    if (time.monotonic() - t_start) >= max_elapsed_s:
        return 0

    rel_depth: dict[str, int] = {dag.target_cid: 0}
    q = deque([dag.target_cid])
    while q:
        cur = q.popleft()
        d_cur = rel_depth[cur]
        for e in dag.outgoing(cur):
            if e["counts"]["related"] <= 0:
                continue
            nxt = e["v"]
            if nxt == dag.disease_cid or nxt in rel_depth:
                continue
            rel_depth[nxt] = d_cur + 1
            q.append(nxt)

    def _reaches_disease(cid: str) -> bool:
        e_dir = dag.edges.get((cid, dag.disease_cid))
        if e_dir is not None and e_dir["counts"]["related"] > 0:
            return True
        for lcid in active_landmark_cids:
            e1 = dag.edges.get((cid, lcid))
            e2 = dag.edges.get((lcid, dag.disease_cid))
            if e1 is not None and e1["counts"]["related"] > 0 and e2 is not None and e2["counts"]["related"] > 0:
                return True
        return False

    cand_nodes: list[tuple[int, str]] = []
    for cid, d_lvl in rel_depth.items():
        if d_lvl != 3 or cid in dag.expanded or cid in (dag.target_cid, dag.disease_cid):
            continue
        nd = dag.nodes.get(cid) or {}
        nm = str(nd.get("name") or "")
        if not nm:
            continue
        if is_generic_process_glue_node(nm, target, disease) or _is_canonical_unqualified_glue(nm, target, disease):
            continue
        if is_bipolar_collapsed_node(nm):
            continue
        if is_endpoint_echo_node(nm, target_forms, disease_forms, depth=3):
            continue
        if check_anatomical_organ_mismatch(
            nm, mesh, dag.disease_trees, target_forms=target_forms, disease_forms=disease_forms
        ):
            continue
        if _reaches_disease(cid):
            continue
        in_rel = sum(
            e["counts"]["related"]
            for (src, dst), e in dag.edges.items()
            if dst == cid and rel_depth.get(src) == 2
        )
        cand_nodes.append((-in_rel, cid))

    if not cand_nodes:
        return 0
    cand_nodes.sort()
    selected_cids = [cid for _, cid in cand_nodes[:max_nodes]]

    uncovered_landmarks = [
        lcid for lcid in active_landmark_cids
        if lcid in dag.nodes and lcid not in rel_depth
    ]

    candidate_pairs: list[tuple[str, str]] = []
    for u_cid in selected_cids:
        if len(candidate_pairs) >= max_pairs:
            break
        u_name = dag.nodes[u_cid]["name"]
        targets_for_u: list[str] = []
        if (u_cid, dag.disease_cid) not in evaluated_pairs and not is_tautological_hop(u_name, dag.nodes[dag.disease_cid]["name"], target_forms):
            targets_for_u.append(dag.disease_cid)
        added_lm = 0
        for lcid in uncovered_landmarks:
            if added_lm >= 2:
                break
            if lcid == u_cid or (u_cid, lcid) in evaluated_pairs:
                continue
            if is_tautological_hop(u_name, dag.nodes[lcid]["name"], target_forms):
                continue
            targets_for_u.append(lcid)
            added_lm += 1
        for v_cid in targets_for_u:
            if len(candidate_pairs) >= max_pairs:
                break
            evaluated_pairs.add((u_cid, v_cid))
            candidate_pairs.append((u_cid, v_cid))

    if not candidate_pairs:
        return 0

    raw_bundles: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(12, len(candidate_pairs))) as pool:
        futs = [
            (
                idx,
                u_cid,
                v_cid,
                pool.submit(
                    retriever.search_edge_sentences,
                    dag.nodes[u_cid]["forms"],
                    dag.nodes[v_cid]["forms"],
                    as_of,
                    allow_oncology=allow_oncology,
                ),
            )
            for idx, (u_cid, v_cid) in enumerate(candidate_pairs)
        ]
        for idx, u_cid, v_cid, fut in futs:
            sents = fut.result()
            if sents:
                raw_bundles.append({
                    "_job_idx": idx,
                    "u": u_cid,
                    "v": v_cid,
                    "left_name": dag.nodes[u_cid]["name"],
                    "right_name": dag.nodes[v_cid]["name"],
                    "left_forms": dag.nodes[u_cid]["forms"],
                    "right_forms": dag.nodes[v_cid]["forms"],
                    "mesh_note": check_mesh_disease_detour(retriever.clients, dag.nodes[v_cid]["name"], mesh, dag.disease_trees) if v_cid != dag.disease_cid else "",
                    "raw_sentences": sents,
                })

    if not raw_bundles:
        return 0

    verified = _verify_candidate_edges_batch(
        llm,
        target=target,
        disease=disease,
        edge_bundles=raw_bundles,
        target_forms=target_forms,
        disease_forms=disease_forms,
        allow_oncology=allow_oncology,
    )
    added = 0
    for res in verified:
        if res["status"] != "ok":
            continue
        edge = dag.add_edge(res["u"], res["v"], res["kept_sentences"])
        if edge is not None:
            added += 1
            print(
                f"  + [depth3_closure] {edge['left']} -> {edge['right']} "
                f"(related={edge['counts']['related']}, co={edge['counts']['co-occurrence']}, denied={edge['counts']['denied']})",
                flush=True,
            )
    return added


def run_dag_chain(
    out_dir: Path,
    *,
    target: str,
    mesh: str,
    as_of: date | None,
    mode: str = "benchmark",
    llm: CodingPlanLLM | None = None,
    retriever: LiteratureRetriever | None = None,
) -> dict:
    """End-to-end execution of the Shared Evidence DAG mechanism-chain builder (v3.1 Dual-Mode)."""
    from cache import configure as configure_cache, settings as cache_settings
    from engine.render import render_html_report, render_markdown_report

    chosen_mode = mode if mode in VALID_MODES else "benchmark"
    grounding_audit: dict = {
        "mode": chosen_mode,
        "grounded_kept": 0,
        "ungrounded_blocked": 0,
        "blocked_proposals": [],
    }

    t_start = time.monotonic()
    stage_times: dict[str, dict] = {}

    def mark_stage(name: str, t_prev: float) -> float:
        now = time.monotonic()
        stage_times[name] = {"seconds": round(now - t_prev, 3), "elapsed": round(now - t_start, 3)}
        return now

    configure_cache()
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or CodingPlanLLM()
    retriever = retriever or LiteratureRetriever()

    t_mark = t_start
    state_path = out_dir / "dag_state.json"
    ends_path = out_dir / "ends.json"
    frontier: list[tuple[int, int, int, str, list[str]]] = []
    seq = 0

    if state_path.is_file() and ends_path.is_file():
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        dag = EvidenceDAG.from_state_dict(saved_state)
        if not dag.disease_trees and mesh and callable(getattr(retriever.clients, "mesh_trees", None)):
            try:
                dag.disease_trees = list(retriever.clients.mesh_trees(mesh) or [])
            except Exception:
                pass
        try:
            lex_resumed = retriever.resolve_pair_lexicon(llm, target, mesh)
            if not dag.disease_trees and isinstance(lex_resumed, dict) and lex_resumed.get("disease_trees"):
                dag.disease_trees = list(lex_resumed["disease_trees"])
        except Exception:
            pass
        allow_oncology = _allow_oncology_for_trees(dag.disease_trees)
        disease_pref = dag.disease
        target_forms = dag.nodes[dag.target_cid]["forms"]
        disease_forms = dag.nodes[dag.disease_cid]["forms"]
        direct_pair_raw = retriever.search_edge_sentences(target_forms, disease_forms, as_of, allow_oncology=allow_oncology)
        active_start_cids = [cid for cid, nd in dag.nodes.items() if nd.get("kind") == "start" and (dag.target_cid, cid) in dag.edges]
        active_landmark_cids = [cid for cid, nd in dag.nodes.items() if nd.get("kind") == "landmark" and (cid, dag.disease_cid) in dag.edges]
        active_landmark_names = [dag.nodes[cid]["name"] for cid in active_landmark_cids]
        evaluated_pairs: set[tuple[str, str]] = set(dag.edges.keys())
        use_wave1_thinking = (chosen_mode == "discovery") or (len(direct_pair_raw) <= 5)

        q = deque([(dag.target_cid, [dag.target_cid], 0)])
        seen_q = {dag.target_cid}
        while q:
            curr, p_cids, d_lvl = q.popleft()
            for e in dag.outgoing(curr):
                nxt = e["v"]
                if nxt == dag.disease_cid or nxt in seen_q:
                    continue
                seen_q.add(nxt)
                nxt_path = [*p_cids, nxt]
                if nxt not in dag.expanded and d_lvl + 1 < MAX_HOPS:
                    prio = 0 if e["counts"]["related"] > 0 else 1
                    seq += 1
                    heapq.heappush(frontier, (prio, d_lvl + 1, seq, nxt, nxt_path))
                q.append((nxt, nxt_path, d_lvl + 1))
        print(f"[resume] restored {len(dag.nodes)} nodes, {len(dag.edges)} verified edges, {len(dag.expanded)} expanded, {len(frontier)} in frontier", flush=True)
        t_mark = mark_stage("resume", t_mark)
    else:
        lex = retriever.resolve_pair_lexicon(llm, target, mesh)
        target_forms = lex["target_forms"]
        disease_pref = lex["disease"]
        disease_forms = lex["disease_forms"]
        disease_trees = lex.get("disease_trees") or []
        allow_oncology = _allow_oncology_for_trees(disease_trees)
        print(f"[init] mode={chosen_mode} | {target} ({len(target_forms)} forms) -> {disease_pref} [{mesh}] ({len(disease_forms)} forms), cutoff={as_of}", flush=True)

        pools = retriever.harvest_opening_pools(
            target=target,
            target_forms=target_forms,
            disease=disease_pref,
            disease_forms=disease_forms,
            as_of=as_of,
            opening_facets=lex.get("opening_facets"),
            disease_trees=disease_trees,
            allow_oncology=allow_oncology,
            disease_mesh=mesh,
        )
        _atomic_write_json(out_dir / "literature-date-audit.json", {"audits": pools["date_audits"]})
        print(
            f"[opening] intersection={pools['intersection_papers']} papers, "
            f"target_pool={pools['target_papers']}p/{len(pools['target_sentences'])}s, "
            f"disease_pool={pools['disease_papers']}p/{len(pools['disease_sentences'])}s",
            flush=True,
        )
        t_mark = mark_stage("opening", t_mark)

        dag = EvidenceDAG(target, target_forms, disease_pref, disease_forms, mesh, as_of)
        if disease_trees:
            dag.disease_trees = list(disease_trees)
        raw_starts, raw_landmarks = _extract_opening_anchors(
            llm,
            target=target,
            target_forms=target_forms,
            disease=disease_pref,
            disease_forms=disease_forms,
            target_sentences=pools["target_sentences"],
            disease_sentences=pools["disease_sentences"],
            macro_context_terms=pools.get("macro_context_terms"),
            mode=chosen_mode,
            grounding_audit=grounding_audit,
        )
        for blk in grounding_audit["blocked_proposals"]:
            dag.rejected.append({"left": target if blk["stage"] == "opening_start" else blk["name"], "right": blk["name"] if blk["stage"] == "opening_start" else disease_pref, "reason": blk.get("reason") or "ungrounded_in_pre_cutoff_pool"})

        raw_starts = _enrich_items_with_official_ontology(raw_starts)
        raw_landmarks = _enrich_items_with_official_ontology(raw_landmarks)
        start_cids: list[str] = []
        for item in raw_starts:
            if is_bipolar_collapsed_node(item["name"]):
                dag.rejected.append({"left": target, "right": item["name"], "reason": "bipolar_state_collapse"})
                continue
            if is_endpoint_echo_node(item["name"], target_forms, disease_forms, depth=1):
                dag.rejected.append({"left": target, "right": item["name"], "reason": "endpoint_echo_loop"})
                continue
            org_err = check_anatomical_organ_mismatch(
                item["name"], mesh, dag.disease_trees, target_forms=target_forms, disease_forms=disease_forms
            )
            if org_err:
                dag.rejected.append({"left": target, "right": item["name"], "reason": org_err})
                continue
            cid = dag.upsert_node(item["name"], item.get("forms"), kind="start", obo_id=item.get("obo_id", ""))
            if cid not in (dag.target_cid, dag.disease_cid) and cid not in start_cids:
                start_cids.append(cid)

        landmark_cids: list[str] = []
        for item in raw_landmarks:
            if is_bipolar_collapsed_node(item["name"]):
                dag.rejected.append({"left": item["name"], "right": disease_pref, "reason": "bipolar_state_collapse"})
                continue
            if is_endpoint_echo_node(item["name"], target_forms, disease_forms, depth=2):
                dag.rejected.append({"left": item["name"], "right": disease_pref, "reason": "endpoint_echo_loop"})
                continue
            org_err = check_anatomical_organ_mismatch(
                item["name"], mesh, dag.disease_trees, target_forms=target_forms, disease_forms=disease_forms
            )
            if org_err:
                dag.rejected.append({"left": item["name"], "right": disease_pref, "reason": org_err})
                continue
            cid = dag.upsert_node(item["name"], item.get("forms"), kind="landmark", obo_id=item.get("obo_id", ""))
            if cid not in (dag.target_cid, dag.disease_cid) and cid not in landmark_cids:
                landmark_cids.append(cid)

        anchor_specs = [(dag.target_cid, scid, "start") for scid in start_cids] + [
            (lcid, dag.disease_cid, "landmark") for lcid in landmark_cids
        ]
        raw_anchor_bundles: list[dict] = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            f_direct = pool.submit(
                retriever.search_edge_sentences,
                target_forms,
                disease_forms,
                as_of,
                include_opening_pool=True,
                allow_oncology=allow_oncology,
            )
            futs = [
                (
                    u,
                    v,
                    role,
                    pool.submit(
                        retriever.search_edge_sentences,
                        dag.nodes[u]["forms"],
                        dag.nodes[v]["forms"],
                        as_of,
                        include_opening_pool=True,
                        allow_oncology=allow_oncology,
                    ),
                )
                for (u, v, role) in anchor_specs
            ]
            direct_pair_raw = f_direct.result()
            for u, v, role, fut in futs:
                sents = fut.result()
                if sents:
                    raw_anchor_bundles.append({
                        "u": u,
                        "v": v,
                        "role": role,
                        "left_name": dag.nodes[u]["name"],
                        "right_name": dag.nodes[v]["name"],
                        "left_forms": dag.nodes[u]["forms"],
                        "right_forms": dag.nodes[v]["forms"],
                        "mesh_note": check_mesh_disease_detour(retriever.clients, dag.nodes[v]["name"], mesh, dag.disease_trees) if v != dag.disease_cid else "",
                        "raw_sentences": sents,
                    })
                else:
                    dag.rejected.append({"left": dag.nodes[u]["name"], "right": dag.nodes[v]["name"], "reason": "no_literature"})

        allow_oncology = _allow_oncology_for_trees(dag.disease_trees)
        verified_anchors = _verify_candidate_edges_batch(
            llm,
            target=target,
            disease=disease_pref,
            edge_bundles=raw_anchor_bundles,
            target_forms=target_forms,
            disease_forms=disease_forms,
            allow_oncology=allow_oncology,
        )

        verified_starts: list[dict] = []
        verified_landmarks: list[dict] = []
        for res in verified_anchors:
            if res["status"] != "ok":
                dag.rejected.append({"left": res["left_name"], "right": res["right_name"], "reason": res["status"]})
                continue
            if res["role"] == "start" and len(verified_starts) >= 4:
                continue
            edge = dag.add_edge(res["u"], res["v"], res["kept_sentences"])
            if edge is None:
                continue
            if res["role"] == "start":
                scid = res["v"]
                verified_starts.append({"name": dag.nodes[scid]["name"], "forms": dag.nodes[scid]["forms"], "counts": edge["counts"]})
                prio = 0 if edge["counts"]["related"] > 0 else 1
                seq += 1
                heapq.heappush(frontier, (prio, 1, seq, scid, [dag.target_cid, scid]))
            elif res["role"] == "landmark":
                lcid = res["u"]
                verified_landmarks.append({"cid": lcid, "name": dag.nodes[lcid]["name"], "forms": dag.nodes[lcid]["forms"], "counts": edge["counts"]})

        _atomic_write_json(ends_path, {
            "target": verified_starts,
            "disease": [{"name": x["name"], "forms": x["forms"], "counts": x["counts"]} for x in verified_landmarks],
        })
        _atomic_write_json(state_path, dag.to_state_dict())
        print(f"[anchors] verified starts={len(verified_starts)}, upstream landmarks={len(verified_landmarks)}", flush=True)
        t_mark = mark_stage("anchors", t_mark)

        active_start_cids = [dag.upsert_node(x["name"], x["forms"], kind="start") for x in verified_starts]
        active_landmark_cids = [x["cid"] for x in verified_landmarks]
        active_landmark_names = [x["name"] for x in verified_landmarks]
        evaluated_pairs = set(dag.edges.keys())
        use_wave1_thinking = (chosen_mode == "discovery") or (pools["intersection_papers"] <= 5)

    n_keys = max(1, int(llm.stats.get("key_pool_size", 1)))
    allow_oncology = _allow_oncology_for_trees(dag.disease_trees)
    fast_wave_width = 5 if n_keys >= 3 else 4
    walk_subphases = {"peek_and_propose_s": 0.0, "edge_search_and_verify_s": 0.0, "waves": 0}

    while frontier and len(dag.expanded) < MAX_EXPANSIONS:
        wave: list[tuple[int, str, list[str]]] = []
        first_depth = frontier[0][1] if frontier else 2
        wave_cap = min(6, max(4, len(active_start_cids))) if first_depth == 1 else fast_wave_width
        while frontier and len(wave) < wave_cap and (len(dag.expanded) + len(wave)) < MAX_EXPANSIONS:
            if first_depth == 1 and frontier[0][1] != 1 and len(wave) >= 3:
                break
            _prio, depth, _seq, u_cid, path_cids = heapq.heappop(frontier)
            if u_cid in dag.expanded or u_cid == dag.disease_cid or any(w[1] == u_cid for w in wave):
                continue
            wave.append((depth, u_cid, path_cids))
        if not wave:
            break

        walk_subphases["waves"] += 1
        for depth, u_cid, _ in wave:
            dag.expanded.add(u_cid)
            print(f"[expand {len(dag.expanded)}/{MAX_EXPANSIONS}] depth={depth} node='{dag.nodes[u_cid]['name']}'", flush=True)

        # Phase A0+A1 (Pipelined per node — zero global barrier between PubMed peek and 3-channel LLM proposal!)
        t_a = time.monotonic()
        peek_ctx = [*disease_forms[:2], *active_landmark_names[:3]]
        occupied_hubs = [
            nd["name"]
            for cid, nd in dag.nodes.items()
            if cid not in (dag.target_cid, dag.disease_cid) and (cid in dag.expanded or nd.get("kind") == "start")
        ]
        node_inputs: dict[str, dict] = {}
        for depth, u_cid, path_cids in wave:
            if depth < MAX_HOPS - 1:
                u_node = dag.nodes[u_cid]
                node_inputs[u_cid] = {
                    "depth": depth,
                    "u_name": u_node["name"],
                    "u_forms": list(u_node["forms"]),
                    "anc_names": [dag.nodes[c]["name"] for c in path_cids[:-1]],
                    "path_names": [dag.nodes[c]["name"] for c in path_cids],
                    "tried_names": [dag.nodes[v]["name"] for (src, v) in evaluated_pairs if src == u_cid and v in dag.nodes],
                    "in_sents": dag.incoming_sentences(u_cid, limit=4),
                    "occ_hubs": [h for h in occupied_hubs if h != u_node["name"]],
                }

        def _peek_and_propose_one(inp: dict) -> tuple[list[dict], list[dict]]:
            out_sents = retriever.peek_outgoing_sentences(
                inp["u_forms"],
                inp["anc_names"],
                peek_ctx,
                as_of,
                limit=28,
            )
            return _propose_next_branches(
                llm,
                target=target,
                target_forms=target_forms,
                disease=disease_pref,
                current_name=inp["u_name"],
                current_forms=inp["u_forms"],
                path_names=inp["path_names"],
                incoming_sentences=inp["in_sents"],
                outgoing_sentences=out_sents,
                landmark_names=active_landmark_names,
                already_tried=inp["tried_names"],
                occupied_hubs=inp["occ_hubs"],
                depth=inp["depth"],
                mode=chosen_mode,
                enable_wave1_thinking=use_wave1_thinking,
            )

        wave_proposals: dict[str, list[dict]] = {}
        if node_inputs:
            with ThreadPoolExecutor(max_workers=len(node_inputs)) as pool:
                prop_futs = {u_cid: pool.submit(_peek_and_propose_one, inp) for u_cid, inp in node_inputs.items()}
                for u_cid, fut in prop_futs.items():
                    kept_p, blocked_p = fut.result()
                    grounding_audit["grounded_kept"] += len(kept_p)
                    for bp_item in blocked_p:
                        if bp_item.get("reason") == "bipolar_state_collapse":
                            grounding_audit["bipolar_blocked"] = grounding_audit.get("bipolar_blocked", 0) + 1
                        else:
                            grounding_audit["ungrounded_blocked"] += 1
                        grounding_audit["blocked_proposals"].append(bp_item)
                        dag.rejected.append({"left": bp_item["from"], "right": bp_item["name"], "reason": bp_item.get("reason") or "ungrounded_in_pre_cutoff_peek"})
                    wave_proposals[u_cid] = _enrich_items_with_official_ontology(kept_p)
        walk_subphases["peek_and_propose_s"] = round(walk_subphases["peek_and_propose_s"] + (time.monotonic() - t_a), 3)

        # Phase B: Deterministic single-thread DAG node upsert & pair scheduling
        search_jobs: list[tuple[int, int, str, list[str], str]] = []
        for depth, u_cid, path_cids in wave:
            cand_targets: list[str] = []
            if (u_cid, dag.disease_cid) not in evaluated_pairs:
                cand_targets.append(dag.disease_cid)
            if depth == 1:
                for scid in active_start_cids:
                    if scid != u_cid and scid not in path_cids and scid not in cand_targets and (u_cid, scid) not in evaluated_pairs:
                        cand_targets.append(scid)
            for lcid in active_landmark_cids:
                if lcid != u_cid and lcid not in path_cids and lcid not in cand_targets and (u_cid, lcid) not in evaluated_pairs:
                    cand_targets.append(lcid)
            for prop in wave_proposals.get(u_cid) or []:
                if is_bipolar_collapsed_node(prop["name"]):
                    dag.rejected.append({"left": dag.nodes[u_cid]["name"], "right": prop["name"], "reason": "bipolar_state_collapse"})
                    continue
                if is_endpoint_echo_node(prop["name"], target_forms, disease_forms, depth=depth + 1):
                    dag.rejected.append({"left": dag.nodes[u_cid]["name"], "right": prop["name"], "reason": "endpoint_echo_loop"})
                    continue
                org_err = check_anatomical_organ_mismatch(
                    prop["name"], mesh, dag.disease_trees, target_forms=target_forms, disease_forms=disease_forms
                )
                if org_err:
                    dag.rejected.append({"left": dag.nodes[u_cid]["name"], "right": prop["name"], "reason": org_err})
                    continue
                vcid = dag.upsert_node(prop["name"], prop.get("forms"), kind="intermediate", obo_id=prop.get("obo_id", ""))
                if vcid in (dag.target_cid, u_cid) or vcid in path_cids:
                    continue
                if vcid not in cand_targets and (u_cid, vcid) not in evaluated_pairs:
                    cand_targets.append(vcid)
            for vcid in cand_targets:
                evaluated_pairs.add((u_cid, vcid))
                search_jobs.append((len(search_jobs), depth, u_cid, path_cids, vcid))

        if not search_jobs:
            _atomic_write_json(out_dir / "dag_state.json", dag.to_state_dict())
            continue

        # Phase C+D (Streaming overlap: 12-worker Keep-Alive search streams 4-edge micro-batches immediately to 3-channel LLM!)
        t_cd = time.monotonic()
        verified_edges: list[dict] = []
        no_lit_jobs: list[tuple[int, list[str], str]] = []
        llm_pool_cap = max(4, n_keys * 3)
        with ThreadPoolExecutor(max_workers=12) as search_pool, ThreadPoolExecutor(max_workers=llm_pool_cap) as verify_pool:
            fut_to_job = {
                search_pool.submit(
                    retriever.search_edge_sentences,
                    dag.nodes[job[2]]["forms"],
                    dag.nodes[job[4]]["forms"],
                    as_of,
                    allow_oncology=allow_oncology,
                ): job
                for job in search_jobs
            }
            pending_bundles: list[dict] = []
            verify_futs = []
            for s_fut in as_completed(fut_to_job):
                job_idx, depth, u_cid, path_cids, vcid = fut_to_job[s_fut]
                sents = s_fut.result()
                if sents:
                    pending_bundles.append({
                        "_job_idx": job_idx,
                        "u": u_cid,
                        "v": vcid,
                        "depth": depth,
                        "path_cids": path_cids,
                        "left_name": dag.nodes[u_cid]["name"],
                        "right_name": dag.nodes[vcid]["name"],
                        "left_forms": dag.nodes[u_cid]["forms"],
                        "right_forms": dag.nodes[vcid]["forms"],
                        "mesh_note": check_mesh_disease_detour(retriever.clients, dag.nodes[vcid]["name"], mesh, dag.disease_trees) if vcid != dag.disease_cid else "",
                        "raw_sentences": sents,
                    })
                    if len(pending_bundles) >= VERIFY_BATCH_EDGES:
                        batch_chunk = list(pending_bundles)
                        pending_bundles.clear()
                        verify_futs.append(
                            verify_pool.submit(
                                _verify_candidate_edges_batch,
                                llm,
                                target=target,
                                disease=disease_pref,
                                edge_bundles=batch_chunk,
                                target_forms=target_forms,
                                disease_forms=disease_forms,
                                allow_oncology=allow_oncology,
                            )
                        )
                elif vcid not in active_landmark_cids and vcid != dag.disease_cid:
                    no_lit_jobs.append((job_idx, [dag.nodes[c]["name"] for c in path_cids], dag.nodes[vcid]["name"]))

            if pending_bundles:
                verify_futs.append(
                    verify_pool.submit(
                        _verify_candidate_edges_batch,
                        llm,
                        target=target,
                        disease=disease_pref,
                        edge_bundles=list(pending_bundles),
                        target_forms=target_forms,
                        disease_forms=disease_forms,
                        allow_oncology=allow_oncology,
                    )
                )
            for vf in verify_futs:
                verified_edges.extend(vf.result())

        for _, p_names, r_name in sorted(no_lit_jobs, key=lambda x: x[0]):
            dag.incomplete.append({"nodes": [*p_names, r_name], "stop": "no literature"})

        verified_edges.sort(key=lambda r: r.get("_job_idx", 0))
        for res in verified_edges:
            u_cid = res["u"]
            vcid = res["v"]
            depth = res["depth"]
            path_cids = res["path_cids"]
            path_names = [dag.nodes[c]["name"] for c in path_cids]
            if res["status"] != "ok":
                if vcid not in active_landmark_cids or res["status"] in ("contradicted", "downstream_detour", "reverse_direction"):
                    dag.incomplete.append({
                        "nodes": [*path_names, res["right_name"]],
                        "stop": res["status"],
                    })
                continue
            edge = dag.add_edge(u_cid, vcid, res["kept_sentences"])
            if edge is None:
                continue
            print(
                f"  + verified edge: {edge['left']} -> {edge['right']} "
                f"(related={edge['counts']['related']}, co={edge['counts']['co-occurrence']}, denied={edge['counts']['denied']})",
                flush=True,
            )
            already_reaches_disease = vcid in active_landmark_cids and (vcid, dag.disease_cid) in dag.edges and dag.edges[(vcid, dag.disease_cid)]["counts"]["related"] > 0
            is_glue_node = (
                _is_canonical_unqualified_glue(dag.nodes[vcid]["name"], target, disease_pref)
                or is_generic_process_glue_node(dag.nodes[vcid]["name"], target, disease_pref)
            )
            if vcid != dag.disease_cid and vcid not in dag.expanded and depth + 1 < MAX_HOPS and (not already_reaches_disease or depth + 1 <= 2):
                prio = (0 if not already_reaches_disease else 1) if edge["counts"]["related"] > 0 else 2
                if is_glue_node:
                    prio += 2
                seq += 1
                heapq.heappush(frontier, (prio, depth + 1, seq, vcid, [*path_cids, vcid]))
        walk_subphases["edge_search_and_verify_s"] = round(walk_subphases["edge_search_and_verify_s"] + (time.monotonic() - t_cd), 3)

        _atomic_write_json(out_dir / "dag_state.json", dag.to_state_dict())

    t_mark = mark_stage("walk", t_mark)
    stage_times["walk"]["subphases"] = walk_subphases

    _close_depth3_frontiers(
        dag,
        llm,
        retriever,
        target=target,
        disease=disease_pref,
        target_forms=target_forms,
        disease_forms=disease_forms,
        mesh=mesh,
        as_of=as_of,
        active_landmark_cids=active_landmark_cids,
        evaluated_pairs=evaluated_pairs,
        t_start=t_start,
        allow_oncology=allow_oncology,
    )
    t_mark = mark_stage("depth3_closure", t_mark)

    # Annotate 2x2 Quadrant background generality & endpoint affinity before dual-seat path ranking
    annotate_dag_quadrants(dag, retriever, as_of)
    _atomic_write_json(out_dir / "dag_state.json", dag.to_state_dict())

    axes = extract_ranked_axes(dag, max_axes=8, direct_pair_count=len(direct_pair_raw))
    risk_scorecard = annotate_axes_and_build_risk_card(
        axes, target=target, disease=disease_pref, direct_pair_count=len(direct_pair_raw)
    )
    status_note = _synthesize_status_note(llm, target, disease_pref, axes, direct_pair_raw)
    scount = compute_sentence_count(axes)

    axes_payload = {
        "axes": axes,
        "risk_scorecard": risk_scorecard,
        "joins": [],
        "incomplete": dag.incomplete,
        "dropped": [],
        "rejected_edges": dag.rejected,
        "sentence_count": scount,
        "ledger": [],
        "status": status_note,
    }
    _atomic_write_json(out_dir / "axes.json", axes_payload)
    (out_dir / "report.md").write_text(
        render_markdown_report(
            target,
            disease_pref,
            axes,
            status_note,
            dag.incomplete,
            mode=chosen_mode,
            risk_scorecard=risk_scorecard,
        ),
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(
        render_html_report(
            target,
            disease_pref,
            axes,
            status_note,
            scount,
            llm.stats,
            mode=chosen_mode,
            risk_scorecard=risk_scorecard,
        ),
        encoding="utf-8",
    )
    t_mark = mark_stage("report", t_mark)

    meta = {
        "schema": "indichain-dag-manifest/3.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": chosen_mode,
        "proposal_grounding_audit": grounding_audit,
        "risk_scorecard": risk_scorecard,
        "pair": {"target": target, "disease": disease_pref, "mesh": mesh, "as_of": as_of.isoformat() if as_of else None},
        "llm": llm.stats,
        "retriever": retriever.stats,
        "cache": cache_settings(),
        "dag_summary": {
            "total_nodes": len(dag.nodes),
            "expanded_nodes": len(dag.expanded),
            "verified_edges": len(dag.edges),
            "complete_axes": len(axes),
            "consensus_core_axes": sum(1 for a in axes if a.get("tier") == "consensus_core"),
            "anchored_exploratory_axes": sum(1 for a in axes if a.get("tier") == "anchored_exploratory"),
            "sentence_count": scount,
        },
        "stages": stage_times,
    }
    _atomic_write_json(out_dir / "run_meta.json", meta)
    print(
        f"[done] mode={chosen_mode} (grounded_kept={grounding_audit['grounded_kept']}, "
        f"ungrounded_blocked={grounding_audit['ungrounded_blocked']}) | "
        f"complete_axes={len(axes)} (core={meta['dag_summary']['consensus_core_axes']}, "
        f"exploratory={meta['dag_summary']['anchored_exploratory_axes']}), verified_edges={len(dag.edges)}, "
        f"llm_calls={llm.stats['calls']} (thinking={llm.stats['thinking_calls']}, fast={llm.stats['fast_calls']}), "
        f"total_elapsed={stage_times['report']['elapsed']}s",
        flush=True,
    )
    return axes_payload
