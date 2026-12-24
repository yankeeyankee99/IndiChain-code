"""Literature & controlled-vocabulary I/O layer (PubMed + Europe PMC + Bohrium RAG + MeSH + UniProt).

v3.0 Upgrades:
1. Dumbbell-End Multi-Source Round-Robin Opening Sampling (~250 raw papers/side -> 130 interleaved sentences):
   - Zero biased 6-class target boxing and zero global `metabolism[sh]` pollution on non-metabolic targets.
   - Guides target-side physiological sampling purely via the destination disease's official NLM MeSH Tree macro-systems
     (e.g. C20 Immune/Lymphocyte + C12 Renal/Glomerular for IgAN; C20 + C06 Mucosal/Epithelial for EoE; C10/C20 Neuromuscular for MG),
     interleaved round-robin with Bohrium RAG (60), panoramic unfiltered PubMed Review (40) + Original Research (40), and Europe PMC (50).
2. Opening Pool Reuse at Dumbbell Anchors:
   - Reuses harvested opening papers (including Bohrium RAG papers) when extracting verbatim sentences for `(Target -> Start)`
     and `(Landmark -> Disease)` edges.
3. Mid-Walk Scale & Review-Flood Mitigation:
   - Raises mid-walk edge search from 25 to 50 papers per query, and when total PubMed co-occurrence hits > 200,
     automatically supplements 30 `NOT Review[pt]` primary experimental papers.
4. Fast Cached Background Generality & Endpoint Affinity Queries:
   - Provides `get_concept_doc_count` and `get_pair_co_count` for objective 2x2 Quadrant Universal-Glue filtering.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import os
from pathlib import Path
import re
import time
from threading import Lock, Semaphore

from libraries import LiveClients, Paper, resolve_ncbi_api_key
from engine.ontology import check_anatomical_organ_mismatch, lookup_official_disease, lookup_official_target
from engine.gates import (
    accepted_doi,
    compile_all_stem_groups,
    dedup_papers,
    entity_in_sentence,
    expand_forms,
    extract_linking_sentences,
    is_oncology_text,
    passes_paper_gate,
    split_abstract_sentences,
)

# Official NLM MeSH Top-Level Disease Tree (`C01..C26`) -> broad physiological / organ / cellular context terms
_MESH_TREE_MACRO_CONTEXT: dict[str, tuple[str, ...]] = {
    "C01": ("infection", "host defense", "innate immunity", "bacterial", "viral"),
    "C02": ("viral", "interferon", "antiviral", "host cell"),
    "C04": ("tumor", "oncogenic", "microenvironment", "angiogenesis", "metastasis"),
    "C05": ("musculoskeletal", "synovial", "chondrocyte", "osteoclast", "skeletal muscle"),
    "C06": ("mucosal", "epithelial", "esophageal", "intestinal", "hepatic", "biliary", "barrier"),
    "C07": ("mucosal", "salivary", "oral"),
    "C08": ("airway", "bronchial", "epithelial", "eosinophil", "alveolar", "pulmonary"),
    "C09": ("mucosal", "sinonasal", "nasal", "epithelial", "eosinophil"),
    "C10": ("neuronal", "synaptic", "neuromuscular", "postsynaptic", "axonal", "neuroinflammation"),
    "C11": ("retinal", "ocular", "choroidal", "vascular permeability"),
    "C12": ("renal", "glomerular", "mesangial", "podocyte", "tubular", "nephritis"),
    "C13": ("renal", "uterine", "endometrial", "placental"),
    "C14": ("vascular", "endothelial", "cardiac", "myocardial", "hemodynamic", "lipoprotein"),
    "C15": ("erythrocyte", "hemolysis", "intravascular", "platelet", "thrombosis", "hematopoietic"),
    "C16": ("genetic", "developmental", "metabolic"),
    "C17": ("cutaneous", "epidermal", "keratinocyte", "mast cell", "dermal", "barrier"),
    "C18": ("hepatic", "lipoprotein", "cholesterol", "biosynthesis", "clearance", "amyloid", "metabolic"),
    "C19": ("endocrine", "hormone", "adrenal", "cortisol", "steroidogenesis", "pituitary"),
    "C20": ("immune", "lymphocyte", "T cell", "B cell", "cytokine", "autoantibody", "complement", "eosinophil"),
}


def build_disease_macro_terms(disease_trees: list[str] | None) -> list[str]:
    """Derive broad physiological/organ/immune context terms strictly from destination disease's official MeSH Tree IDs."""
    terms: list[str] = []
    seen: set[str] = set()
    for tr in disease_trees or []:
        top = str(tr or "").strip().split(".")[0].upper()
        for w in _MESH_TREE_MACRO_CONTEXT.get(top, ()):
            k = w.casefold()
            if k not in seen:
                seen.add(k)
                terms.append(w)
    return terms[:12]


def _ensure_bohrium_key() -> None:
    if os.environ.get("BOHRIUM_API_KEY"):
        return
    for p in (Path("/root/indichain-1126/chain/.env"), Path.home() / ".env"):
        if not p.is_file():
            continue
        m = re.search(r'BOHRIUM_API_KEY=["\']?([^"\'\s]+)', p.read_text(encoding="utf-8", errors="ignore"))
        if m:
            os.environ["BOHRIUM_API_KEY"] = m.group(1)
            return


_GENERIC_FACET_WORDS = frozenset({
    "protein", "proteins", "receptor", "receptors", "enzyme", "enzymes", "channel", "channels",
    "kinase", "kinases", "binding", "signaling", "signalling", "pathway", "pathways", "activity",
    "cell", "cells", "cellular", "membrane", "domain", "complex", "metabolism", "metabolic",
    "function", "response", "process", "regulation", "gene", "human", "molecule", "molecular",
    "positive", "negative", "involved", "biological", "system",
})

_COMPETING_CLASS_WORDS = (
    "small gtpases", "small gtpase", "gtpases", "gtpase",
    "rock", "superfamily", "subfamily", "families", "family", "proteins",
    "homologs", "homolog", "homologues", "homologue", "orthologs", "ortholog",
)

_BENIGN_DIFF_TITLE_RE = re.compile(r"\b(?:benign|hyperplasia|versus|vs\.?)\b", re.IGNORECASE)


def _is_oncology_sentence_row(row: dict) -> bool:
    sent = str(row.get("sentence") or "")
    if is_oncology_text(sent):
        return True
    title = str(row.get("title") or "")
    journal = str(row.get("journal") or "")
    if is_oncology_text(f"{title} {journal}") and not _BENIGN_DIFF_TITLE_RE.search(title):
        return True
    return False


def _is_pure_oncology_paper(paper: Paper, disease_forms: list[str] | None = None) -> bool:
    title = str(getattr(paper, "title", "") or "")
    text = str(getattr(paper, "text", "") or "")
    journal = str(getattr(paper, "journal", "") or "")
    blob = f"{title} {text} {journal}"
    if disease_forms and entity_in_sentence(blob, disease_forms):
        return False
    if is_oncology_text(text):
        return True
    if is_oncology_text(f"{title} {journal}") and not _BENIGN_DIFF_TITLE_RE.search(title):
        return True
    return False


def paper_matches_disambiguated_target(
    paper: Paper,
    target: str,
    disambig_terms: list[str] | tuple[str, ...] = (),
    uni_facet_words: list[str] | tuple[str, ...] = (),
) -> bool:
    """Deterministic short-symbol homonym filter (e.g., RHO Rhodopsin vs Rho GTPase)."""
    if paper is None:
        return False
    sym = str(target or "").strip()
    if not sym:
        return False
    blob = f"{getattr(paper, 'title', '') or ''} {getattr(paper, 'text', '') or ''}"
    if not blob.strip():
        return False
    blob_low = blob.casefold()

    facet_set = {str(w).strip().casefold() for w in (uni_facet_words or ()) if str(w).strip()}
    for term in disambig_terms or ():
        t = " ".join(str(term or "").split()).strip()
        if len(t) >= 5 and t.casefold() != sym.casefold() and t.casefold() not in facet_set:
            pat = re.escape(t.casefold()).replace(r"\ ", r"[\s-]+").replace(r"\-", r"[\s-]+")
            if re.search(rf"(?<![a-z0-9]){pat}s?(?![a-z0-9])", blob_low):
                return True

    sym_upper = sym.upper()
    if not re.search(rf"(?<![A-Za-z0-9]){re.escape(sym_upper)}(?![A-Za-z0-9])", blob):
        return False

    allowed_blob = " ".join(
        str(x).casefold() for x in [*(disambig_terms or ()), *(uni_facet_words or ())]
    )
    sym_pat = re.escape(sym.casefold())
    if re.search(rf"(?<![a-z0-9]){sym_pat}-[0-9]+(?![a-z0-9])", blob_low):
        return False
    for cw in _COMPETING_CLASS_WORDS:
        if re.search(rf"(?<![a-z0-9]){re.escape(cw)}(?![a-z0-9])", allowed_blob):
            continue
        cw_pat = re.escape(cw).replace(r"\ ", r"[\s-]+")
        if re.search(rf"(?<![a-z0-9]){sym_pat}(?:\s*[-/]\s*|\s+){cw_pat}(?![a-z0-9])", blob_low):
            return False
        if re.search(rf"(?<![a-z0-9]){cw_pat}(?:\s+of\s+|\s*[-/]\s*|\s+){sym_pat}(?![a-z0-9])", blob_low):
            return False
    return True


def build_pubmed_concept_clause(forms: list[str], disambig_terms: list[str] | None = None) -> str:
    """Compile surface forms + core content-stem conjunction so prepositions/word order never cause 0-hit misses."""
    clean_disambig = [
        " ".join(str(t or "").replace('"', "").split()).strip()
        for t in (disambig_terms or ())
        if " ".join(str(t or "").replace('"', "").split()).strip()
    ]
    sym_head = " ".join(str(forms[0] or "").replace('"', "").split()).strip() if forms else ""
    use_disambig = bool(clean_disambig and sym_head and len(sym_head) <= 4 and sym_head.isalpha())

    phrases = []
    seen_p: set[str] = set()
    if use_disambig:
        anchors = [f'"{t}"[tiab]' for t in clean_disambig[:6]]
        phrases.append(f'("{sym_head}"[tiab] AND (' + " OR ".join(anchors) + "))")
        seen_p.add(sym_head.casefold())
        full_t = clean_disambig[0]
        if full_t.casefold() not in seen_p:
            phrases.append(f'"{full_t}"[tiab]')
            seen_p.add(full_t.casefold())

    for f in forms[:8]:
        s = " ".join(str(f or "").replace('"', "").split()).strip()
        if not s or s.casefold() in seen_p:
            continue
        if use_disambig and len(s) <= 4 and s.isalpha():
            continue
        seen_p.add(s.casefold())
        phrases.append(f'"{s}"[tiab]')
    parts = list(phrases)
    for stem_groups in compile_all_stem_groups(forms, max_clauses=3):
        group_ors = []
        for grp in stem_groups:
            terms = [f'"{v}"[tiab]' for v in grp[:4] if v]
            if terms:
                group_ors.append("(" + " OR ".join(terms) + ")")
        if len(group_ors) >= 1:
            parts.append("(" + " AND ".join(group_ors) + ")")
    return "(" + " OR ".join(parts) + ")" if parts else ""


def build_epmc_concept_clause(forms: list[str], disambig_terms: list[str] | None = None) -> str:
    clean_disambig = [
        " ".join(str(t or "").replace('"', "").split()).strip()
        for t in (disambig_terms or ())
        if " ".join(str(t or "").replace('"', "").split()).strip()
    ]
    sym_head = " ".join(str(forms[0] or "").replace('"', "").split()).strip() if forms else ""
    use_disambig = bool(clean_disambig and sym_head and len(sym_head) <= 4 and sym_head.isalpha())

    phrases = []
    seen_p: set[str] = set()
    if use_disambig:
        anchors = [f'"{t}"' for t in clean_disambig[:6]]
        phrases.append(f'("{sym_head}" AND (' + " OR ".join(anchors) + "))")
        seen_p.add(sym_head.casefold())
        full_t = clean_disambig[0]
        if full_t.casefold() not in seen_p:
            phrases.append(f'"{full_t}"')
            seen_p.add(full_t.casefold())

    for f in forms[:7]:
        s = " ".join(str(f or "").replace('"', "").split()).strip()
        if not s or s.casefold() in seen_p:
            continue
        if use_disambig and len(s) <= 4 and s.isalpha():
            continue
        seen_p.add(s.casefold())
        phrases.append(f'"{s}"')
    for stem_groups in compile_all_stem_groups(forms, max_clauses=3):
        group_ors = []
        for grp in stem_groups:
            terms = [f'"{v}"' for v in grp[:3] if v]
            if terms:
                group_ors.append("(" + " OR ".join(terms) + ")")
        if len(group_ors) >= 1:
            phrases.append("(" + " AND ".join(group_ors) + ")")
    return "(" + " OR ".join(phrases) + ")" if phrases else ""


class LiteratureRetriever:
    """Thread-safe pre-cutoff literature & ontology retriever with pair-level memoization."""

    def __init__(self, clients: LiveClients | None = None, *, pubmed_workers: int = 10) -> None:
        _ensure_bohrium_key()
        self.clients = clients or LiveClients()
        has_ncbi_key = bool(resolve_ncbi_api_key())
        self._pm_slots = Semaphore(max(1, pubmed_workers) if has_ncbi_key else 2)
        self._pm_delay = 0.0 if has_ncbi_key else 0.12
        self._epmc_slots = Semaphore(8)
        self._bh_slots = Semaphore(4)
        self._cache_lock = Lock()
        self._pair_cache: dict[tuple, list[dict]] = {}
        self._doc_count_cache: dict[tuple, int] = {}
        self._co_count_cache: dict[tuple, int] = {}
        self._disambig_map: dict[str, dict] = {}
        self._opening_papers: list[Paper] = []
        self.stats = {
            "ncbi_api_key_active": bool(resolve_ncbi_api_key()),
            "pubmed_queries": 0,
            "pubmed_review_flood_supplements": 0,
            "pubmed_non_onco_supplements": 0,
            "epmc_queries": 0,
            "bohrium_queries": 0,
            "bohrium_verified_public": 0,
            "bohrium_dropped_unverified": 0,
            "pair_cache_hits": 0,
        }

    @staticmethod
    def _strict_symbols_for(forms: list[str] | tuple[str, ...] | None, dis: dict | None) -> tuple[str, ...]:
        if not dis or not dis.get("disambig_terms"):
            return ()
        target_cf = " ".join(str(dis.get("target") or "").split()).strip().casefold()
        syms: list[str] = []
        seen_s: set[str] = set()
        for cand in [dis.get("target") or "", *(forms or ())]:
            s = " ".join(str(cand or "").split()).strip()
            if s and len(s) <= 4 and s.isalpha() and (s.isupper() or (target_cf and s.casefold() == target_cf)):
                up = s.upper()
                if up not in seen_s:
                    seen_s.add(up)
                    syms.append(up)
        return tuple(syms)

    def _disambig_for_forms(self, forms: list[str] | None) -> dict | None:
        if not forms:
            return None
        head = " ".join(str(forms[0] or "").split()).strip().casefold()
        if not head:
            return None
        with self._cache_lock:
            return self._disambig_map.get(head)

    def resolve_pair_lexicon(self, llm, target: str, mesh_id: str) -> dict:
        off_t = lookup_official_target(target)
        off_d = lookup_official_disease(mesh_id)

        if off_t and off_d:
            disease_pref = off_d["preferred_label"]
            disease_natural = off_d["natural_name"]
            mesh_entries = off_d["official_forms"]
            disease_trees = off_d["tree_numbers"]
            uni_names = off_t["official_forms"]
            uniprot_id = off_t["uniprot_id"]
            hgnc_id = off_t["hgnc_id"]
            opening_facets = off_t["opening_facets"]
        else:
            def _safe_future(fut, retry_fn, default):
                try:
                    return fut.result() or default
                except Exception:
                    try:
                        time.sleep(0.5)
                        return retry_fn() or default
                    except Exception:
                        return default

            with ThreadPoolExecutor(max_workers=4) as pool:
                f_pref = None if off_d else pool.submit(self.clients.mesh_preferred_name, mesh_id)
                f_entry = None if off_d else pool.submit(self.clients.mesh_entry_terms, mesh_id)
                f_trees = None if off_d else pool.submit(self.clients.mesh_trees, mesh_id)
                f_uni = None if off_t else pool.submit(self._safe_uniprot, target)
                if off_d:
                    disease_pref = off_d["preferred_label"]
                    disease_natural = off_d["natural_name"]
                    mesh_entries = off_d["official_forms"]
                    disease_trees = off_d["tree_numbers"]
                else:
                    mesh_entries = _safe_future(f_entry, lambda: self.clients.mesh_entry_terms(mesh_id), [])
                    pref_fallback = mesh_entries[0] if mesh_entries else mesh_id
                    disease_pref = _safe_future(f_pref, lambda: self.clients.mesh_preferred_name(mesh_id), pref_fallback)
                    disease_natural = disease_pref
                    disease_trees = _safe_future(f_trees, lambda: self.clients.mesh_trees(mesh_id), [])
                if off_t:
                    uni_names = off_t["official_forms"]
                    uniprot_id = off_t["uniprot_id"]
                    hgnc_id = off_t["hgnc_id"]
                    opening_facets = off_t["opening_facets"]
                else:
                    try:
                        uni = f_uni.result() or {}
                    except Exception:
                        uni = {}
                    uni_names = [target, *([uni["name"]] if uni.get("name") else []), *(uni.get("aliases") or [])]
                    uniprot_id = uni.get("uniprot_id") or ""
                    hgnc_id = ""
                    opening_facets = {"molecular_terms": [], "process_terms": []}

        prompt = (
            f"Target: {target} (Official HGNC/UniProt names: {uni_names[:10]})\n"
            f"Disease: {disease_natural} (MeSH ID: {mesh_id}; Official MeSH/DOID names: {mesh_entries[:10]})\n\n"
            "Supplement any standard English PubMed abstract shorthand/synonyms missing above for:\n"
            "1. `target_aliases`: exact gene/protein symbols or full names of this specific target (exclude family classes or drugs).\n"
            "2. `disease_aliases`: exact clinical names or >=3-letter standard abbreviations of this exact disease.\n"
            'Return JSON: {"target_aliases": ["..."], "disease_aliases": ["..."]}'
        )
        try:
            extra = llm.ask_json(prompt, thinking=False)
        except Exception:
            extra = {}
        if not isinstance(extra, dict):
            extra = {}

        raw_t = extra.get("target_aliases")
        raw_d = extra.get("disease_aliases")
        t_aliases = [x for x in (raw_t if isinstance(raw_t, list) else []) if isinstance(x, str) and len(x.strip()) >= 2]
        d_aliases = [x for x in (raw_d if isinstance(raw_d, list) else []) if isinstance(x, str) and len(x.strip()) >= 3]

        long_uni_names: list[str] = []
        seen_ln: set[str] = set()
        for n in [*uni_names, *t_aliases]:
            ns = " ".join(str(n or "").split()).strip()
            if len(ns) >= 6 and ns.casefold() != target.casefold() and ns.casefold() not in seen_ln:
                seen_ln.add(ns.casefold())
                long_uni_names.append(ns)
        full_name = long_uni_names[0] if long_uni_names else ""

        noisy_short_aliases: set[str] = set()
        if full_name:
            n_full_alias_ref = self.get_concept_doc_count([full_name], None)
            seen_sa: set[str] = set()
            for raw_a in [*uni_names, *t_aliases]:
                a = " ".join(str(raw_a or "").split()).strip()
                a_cf = a.casefold()
                if not a or a_cf == target.casefold() or a_cf in seen_sa:
                    continue
                if len(a) <= 4 and a.isalpha():
                    seen_sa.add(a_cf)
                    n_alias = self.get_concept_doc_count([a], None)
                    if n_alias > 10_000 and n_alias > 3 * max(200, n_full_alias_ref):
                        noisy_short_aliases.add(a_cf)

        clean_uni_names = [n for n in uni_names if " ".join(str(n or "").split()).strip().casefold() not in noisy_short_aliases]
        clean_t_aliases = [n for n in t_aliases if " ".join(str(n or "").split()).strip().casefold() not in noisy_short_aliases]

        target_forms = expand_forms(
            target,
            [*clean_uni_names[:4], *clean_t_aliases[:4], *clean_uni_names[4:]],
            cap=10,
            official_forms=clean_uni_names,
        )
        disease_forms = expand_forms(
            disease_natural,
            [*mesh_entries[:5], *d_aliases[:4], disease_pref, *mesh_entries[5:]],
            cap=10,
            official_forms=[*mesh_entries, disease_pref],
        )

        disambig_terms: list[str] = []
        if len(target) <= 4 and target.isalpha() and full_name:
            n_sym = self.get_concept_doc_count([target], None)
            n_full = self.get_concept_doc_count([full_name], None)
            if n_sym > 15_000 and n_sym > 2 * max(200, n_full):
                official_long = [
                    " ".join(str(n or "").split()).strip()
                    for n in clean_uni_names
                    if len(" ".join(str(n or "").split()).strip()) >= 5
                    and " ".join(str(n or "").split()).strip().casefold() != target.casefold()
                ]
                official_long = list(dict.fromkeys(official_long))
                raw_facets = [
                    *(opening_facets.get("molecular_terms") or []),
                    *(opening_facets.get("process_terms") or []),
                ]
                facet_terms: list[str] = []
                for fw in raw_facets:
                    fws = " ".join(str(fw or "").split()).strip()
                    if len(fws) >= 4 and fws.casefold() not in _GENERIC_FACET_WORDS and fws.casefold() not in {x.casefold() for x in facet_terms}:
                        facet_terms.append(fws)
                        if len(facet_terms) >= 4:
                            break
                seen_dt: set[str] = set()
                for cand_dt in [full_name, *official_long, *facet_terms]:
                    k_dt = cand_dt.casefold()
                    if cand_dt and k_dt not in seen_dt:
                        seen_dt.add(k_dt)
                        disambig_terms.append(cand_dt)
                with self._cache_lock:
                    self._disambig_map[target.casefold()] = {
                        "target": target,
                        "full_name": full_name,
                        "official_names": official_long,
                        "facet_words": facet_terms,
                        "disambig_terms": list(disambig_terms),
                    }

        return {
            "target": target,
            "hgnc_id": hgnc_id,
            "target_uniprot": uniprot_id,
            "target_forms": target_forms,
            "target_full_name": full_name if disambig_terms else "",
            "target_disambig_terms": disambig_terms,
            "opening_facets": opening_facets,
            "disease": disease_pref,
            "disease_natural": disease_natural,
            "mesh": mesh_id,
            "disease_trees": disease_trees,
            "disease_forms": disease_forms,
        }

    def _safe_uniprot(self, target: str) -> dict:
        try:
            return self.clients.uniprot(target) or {}
        except Exception:
            return {}

    def _search_pubmed(self, query: str, as_of: date | None, keep: int) -> list[Paper]:
        if not query:
            return []
        with self._pm_slots:
            with self._cache_lock:
                self.stats["pubmed_queries"] += 1
            try:
                res = self.clients.search_papers(query, as_of=as_of, source="pubmed", keep=keep)
                if self._pm_delay:
                    time.sleep(self._pm_delay)
                return res
            except Exception:
                return []

    def _search_epmc(self, query: str, as_of: date | None, keep: int) -> list[Paper]:
        if not query:
            return []
        with self._epmc_slots:
            with self._cache_lock:
                self.stats["epmc_queries"] += 1
            try:
                raw_ep = self.clients.search_papers(query, as_of=as_of, source="epmc", keep=keep)
                cleaned_ep = []
                for ep in raw_ep:
                    real_pmid = ep.pmid if (ep.pmid and ep.pmid.isdigit()) else ""
                    cleaned_ep.append(
                        Paper(
                            ep.paper_id,
                            ep.title,
                            ep.text,
                            ep.published,
                            ep.source,
                            ep.doi,
                            real_pmid,
                            ep.bohrium_id,
                            ep.date_provenance,
                            ep.source_date,
                            journal=ep.journal,
                            pub_type=ep.pub_type,
                            study_level=ep.study_level,
                        )
                    )
                return cleaned_ep
            except Exception:
                return []

    def _fetch_pubmed_records_batch(self, pmids: list[str]) -> tuple[dict[str, str], dict[str, dict]]:
        """Batch-fetch authoritative PubMed XML abstracts & metadata under rate-limited slots."""
        out_abs: dict[str, str] = {}
        out_meta: dict[str, dict] = {}
        clean_ids = list(dict.fromkeys(str(pid).strip() for pid in pmids if str(pid or "").strip().isdigit()))
        if not clean_ids:
            return out_abs, out_meta
        has_rec = callable(getattr(self.clients, "_pubmed_fetch_records", None))
        has_abs = callable(getattr(self.clients, "_pubmed_abstracts", None))
        if not has_rec and not has_abs:
            return out_abs, out_meta
        for i in range(0, len(clean_ids), 50):
            chunk = clean_ids[i:i + 50]
            with self._pm_slots:
                try:
                    if has_rec:
                        c_abs, c_meta = self.clients._pubmed_fetch_records(chunk)
                        out_abs.update(c_abs or {})
                        out_meta.update(c_meta or {})
                    else:
                        c_abs = self.clients._pubmed_abstracts(chunk)
                        out_abs.update(c_abs or {})
                except Exception:
                    pass
                if self._pm_delay:
                    time.sleep(self._pm_delay)
        return out_abs, out_meta

    def _lookup_epmc_by_doi(self, doi: str) -> Paper | None:
        """Query Europe PMC by exact DOI (cache-aligned with Dual-Source Verbatim Oracle)."""
        if not doi or not callable(getattr(self.clients, "_epmc", None)):
            return None
        with self._epmc_slots:
            try:
                hits = self.clients._epmc(f'DOI:"{doi}"', as_of=None, keep=1)
                return hits[0] if hits else None
            except Exception:
                return None

    def verify_papers_against_public_sources(self, papers: list[Paper], as_of: date | None = None) -> list[Paper]:
        """Verify Bohrium-sourced papers against authoritative PubMed XML / Europe PMC abstracts.

        Replaces crawled text with authoritative PubMed/EPMC XML text when available (guaranteeing
        100% verbatim alignment with the Dual-Source Oracle) and drops unindexed/abstractless records.
        Non-Bohrium papers pass through untouched.
        """
        if not papers:
            return []
        bh_indices = [idx for idx, p in enumerate(papers) if p is not None and str(p.source or "").strip().lower() == "bohrium"]
        if not bh_indices:
            return list(papers)

        # 1. Batch PubMed XML verification for Bohrium papers that already carry a numeric PMID
        bh_pmids = [str(papers[i].pmid or "").strip() for i in bh_indices if str(papers[i].pmid or "").strip().isdigit()]
        pm_abs, pm_meta = self._fetch_pubmed_records_batch(bh_pmids)

        # 2. For Bohrium papers lacking a PubMed XML abstract, look up DOI in Europe PMC
        need_dois: list[str] = []
        seen_doi_cf: set[str] = set()
        for idx in bh_indices:
            p = papers[idx]
            pid = str(p.pmid or "").strip()
            if pid.isdigit() and (pm_abs.get(pid) or "").strip():
                continue
            doi = accepted_doi(p.doi)
            if doi and doi.casefold() not in seen_doi_cf:
                seen_doi_cf.add(doi.casefold())
                need_dois.append(doi)

        epmc_by_doi: dict[str, Paper | None] = {}
        if need_dois and callable(getattr(self.clients, "_epmc", None)):
            with ThreadPoolExecutor(max_workers=min(4, len(need_dois))) as pool:
                futs = {d.casefold(): pool.submit(self._lookup_epmc_by_doi, d) for d in need_dois}
                for d_cf, fut in futs.items():
                    epmc_by_doi[d_cf] = fut.result()

        # 3. If EPMC resolved a numeric PMID with empty EPMC abstractText, try PubMed XML once more
        extra_pmids: list[str] = []
        for ep in epmc_by_doi.values():
            if ep is None:
                continue
            ep_pid = str(ep.pmid or "").strip()
            if ep_pid.isdigit() and not (ep.text or "").strip() and ep_pid not in pm_abs:
                extra_pmids.append(ep_pid)
        if extra_pmids:
            ex_abs, ex_meta = self._fetch_pubmed_records_batch(extra_pmids)
            pm_abs.update(ex_abs)
            pm_meta.update(ex_meta)

        verified_out: list[Paper] = []
        n_verified = 0
        n_dropped = 0
        for p in papers:
            if p is None:
                continue
            if str(p.source or "").strip().lower() != "bohrium":
                verified_out.append(p)
                continue

            pid = str(p.pmid or "").strip()
            pid = pid if pid.isdigit() else ""
            doi = accepted_doi(p.doi)
            ep = epmc_by_doi.get(doi.casefold()) if doi else None

            # Enforce pre-cutoff date against authoritative EPMC metadata when available
            if ep is not None and as_of is not None and isinstance(ep.published, date) and ep.published > as_of:
                ep = None

            ep_pid = str(ep.pmid or "").strip() if ep is not None else ""
            ep_pid = ep_pid if ep_pid.isdigit() else ""
            best_pid = pid or ep_pid

            pm_text = (pm_abs.get(best_pid) or "").strip() if best_pid else ""
            if pm_text:
                meta = pm_meta.get(best_pid) or {}
                verified_out.append(
                    Paper(
                        paper_id=best_pid,
                        title=p.title,
                        text=pm_text,
                        published=p.published,
                        source="pubmed",
                        doi=doi or p.doi,
                        pmid=best_pid,
                        bohrium_id=p.bohrium_id,
                        date_provenance=p.date_provenance,
                        source_date=p.source_date,
                        journal=p.journal or str(meta.get("journal") or ""),
                        pub_type=p.pub_type,
                        study_level=p.study_level,
                    )
                )
                n_verified += 1
                continue

            ep_text = (ep.text or "").strip() if ep is not None else ""
            if ep is not None and ep_text:
                eff_doi = accepted_doi(ep.doi) or doi or p.doi
                verified_out.append(
                    Paper(
                        paper_id=best_pid or eff_doi or p.paper_id,
                        title=ep.title or p.title,
                        text=ep_text,
                        published=ep.published or p.published,
                        source="epmc",
                        doi=eff_doi,
                        pmid=best_pid,
                        bohrium_id=p.bohrium_id,
                        date_provenance=p.date_provenance,
                        source_date=p.source_date,
                        journal=ep.journal or p.journal,
                        pub_type=ep.pub_type or p.pub_type,
                        study_level=ep.study_level or p.study_level,
                    )
                )
                n_verified += 1
                continue

            n_dropped += 1

        with self._cache_lock:
            self.stats["bohrium_verified_public"] += n_verified
            self.stats["bohrium_dropped_unverified"] += n_dropped
        return verified_out

    def _search_bohrium(self, question: str, words: list[str], as_of: date | None, keep: int) -> list[Paper]:
        if not os.environ.get("BOHRIUM_API_KEY"):
            return []
        with self._bh_slots:
            with self._cache_lock:
                self.stats["bohrium_queries"] += 1
            try:
                raw = self.clients._bohrium(question, as_of=as_of, keep=keep, words=words[:5])
            except Exception:
                return []
        return self.verify_papers_against_public_sources(raw, as_of=as_of)

    def harvest_opening_pools(
        self,
        *,
        target: str,
        target_forms: list[str],
        disease: str,
        disease_forms: list[str],
        as_of: date | None,
        opening_facets: dict | None = None,
        disease_trees: list[str] | None = None,
        allow_oncology: bool | None = None,
        disease_mesh: str = "",
    ) -> dict:
        """Dumbbell-end multi-source harvest (~250 papers/side) with Round-Robin sentence interleaving (130 sentences/side)."""
        top_trees = {str(t or "").strip().split(".")[0].upper() for t in (disease_trees or []) if str(t or "").strip()}
        eff_allow_onco = (True if not top_trees else ("C04" in top_trees)) if allow_oncology is None else bool(allow_oncology)

        t_dis = self._disambig_for_forms(target_forms)
        t_dis_terms = t_dis["disambig_terms"] if t_dis else None
        t_or = build_pubmed_concept_clause(target_forms, disambig_terms=t_dis_terms)
        d_or = build_pubmed_concept_clause(disease_forms)
        t_ep = build_epmc_concept_clause(target_forms, disambig_terms=t_dis_terms)
        d_ep = build_epmc_concept_clause(disease_forms)

        # Destination disease's official NLM MeSH Tree physiological macro-system context (ZERO biased target boxing / ZERO metabolism[sh])
        macro_terms = build_disease_macro_terms(disease_trees)
        facets = opening_facets or {}
        go_proc_words = [w for w in (facets.get("process_terms") or [])[:4] if w and w.casefold() not in {"metabolic", "metabolism"}]
        sys_clauses = [f'"{w}"[tiab]' for w in [*macro_terms, *go_proc_words] if w]
        t_macro_q = f"{t_or} AND ({' OR '.join(sys_clauses)})" if sys_clauses else f"{t_or} AND (signaling[tiab] OR pathway[tiab] OR physiology[sh])"

        clean_mesh_pref = str(disease or "").replace('"', "").strip()
        d_mesh_or = f'("{clean_mesh_pref}"[MeSH Terms] OR {d_or})' if clean_mesh_pref else d_or
        d_path_filter = "(etiology[sh] OR physiopathology[sh] OR immunology[sh] OR pathology[sh] OR metabolism[sh] OR pathogenesis[tiab] OR pathophysiology[tiab])"
        d_struct_filter = "(fibrosis[tiab] OR remodeling[tiab] OR myofibroblast[tiab] OR collagen[tiab] OR mineralization[tiab] OR mucociliary[tiab] OR mucus[tiab] OR clearance[tiab])"
        d_orig_filter = "(mechanism[tiab] OR mediates[tiab] OR induces[tiab] OR drives[tiab] OR pathway[tiab]) NOT Review[pt]"

        bh_target_label = f"{target} ({t_dis['full_name']})" if (t_dis and t_dis.get("full_name")) else target
        bh_target_words = (
            [t_dis["full_name"], *[f for f in target_forms if f.casefold() != target.casefold()], target]
            if (t_dis and t_dis.get("full_name"))
            else target_forms
        )

        with ThreadPoolExecutor(max_workers=7) as pool:
            f_inter_pm = pool.submit(self._search_pubmed, f"{t_or} AND {d_mesh_or}", as_of, 40)
            # Target side (~250 papers across 5 complementary non-metabolism-biased slices)
            f_t_bh = pool.submit(
                self._search_bohrium,
                f"What distinct downstream molecular, cellular, and physiological mechanisms does {bh_target_label} execute or regulate?",
                bh_target_words,
                as_of,
                60,
            )
            f_t_macro = pool.submit(self._search_pubmed, t_macro_q, as_of, 60)
            f_t_rev = pool.submit(self._search_pubmed, f"{t_or} AND Review[pt]", as_of, 40)
            f_t_orig = pool.submit(self._search_pubmed, f"{t_or} NOT Review[pt]", as_of, 40)
            f_t_ep = pool.submit(self._search_epmc, f"{t_ep} AND (mechanism OR signaling OR function OR pathway)", as_of, 50)

            # Disease side (~285 papers across Bohrium RAG + MeSH Subheadings + Structural/Chronic Pathology + Original Research + Europe PMC)
            f_d_bh = pool.submit(
                self._search_bohrium,
                f"What upstream molecular, cellular, and organ pathogenic mechanisms cause {disease}?",
                disease_forms,
                as_of,
                60,
            )
            f_d_pm = pool.submit(self._search_pubmed, f"{d_mesh_or} AND {d_path_filter}", as_of, 70)
            f_d_struct = pool.submit(self._search_pubmed, f"{d_mesh_or} AND {d_struct_filter}", as_of, 35)
            f_d_orig = pool.submit(self._search_pubmed, f"{d_mesh_or} AND {d_orig_filter}", as_of, 40)
            f_d_ep = pool.submit(self._search_epmc, f"{d_ep} AND (pathogenesis OR mechanism OR pathophysiology)", as_of, 50)

            def _t_paper_ok(p: Paper) -> bool:
                if not passes_paper_gate(p, as_of):
                    return False
                if t_dis:
                    return paper_matches_disambiguated_target(
                        p, t_dis["target"], t_dis["official_names"], t_dis["facet_words"]
                    )
                return True

            inter_p = [p for p in dedup_papers(f_inter_pm.result()) if _t_paper_ok(p)]
            t_bh_p = [p for p in dedup_papers(f_t_bh.result()) if _t_paper_ok(p)]
            t_macro_p = [p for p in dedup_papers(f_t_macro.result()) if _t_paper_ok(p)]
            t_rev_p = [p for p in dedup_papers(f_t_rev.result()) if _t_paper_ok(p)]
            t_orig_p = [p for p in dedup_papers(f_t_orig.result()) if _t_paper_ok(p)]
            t_ep_p = [p for p in dedup_papers(f_t_ep.result()) if _t_paper_ok(p)]

            d_bh_p = [p for p in dedup_papers(f_d_bh.result()) if passes_paper_gate(p, as_of)]
            d_pm_p = [p for p in dedup_papers(f_d_pm.result()) if passes_paper_gate(p, as_of)]
            d_struct_p = [p for p in dedup_papers(f_d_struct.result()) if passes_paper_gate(p, as_of)]
            d_orig_p = [p for p in dedup_papers(f_d_orig.result()) if passes_paper_gate(p, as_of)]
            d_ep_p = [p for p in dedup_papers(f_d_ep.result()) if passes_paper_gate(p, as_of)]

        t_slices = [inter_p, t_bh_p, t_macro_p, t_rev_p, t_orig_p, t_ep_p]
        d_slices = [inter_p, d_bh_p, d_pm_p, d_struct_p, d_orig_p, d_ep_p]

        if sum(len(s) for s in d_slices) < 15:
            fallback_d = [p for p in dedup_papers(self._search_pubmed(d_mesh_or, as_of, 50)) if passes_paper_gate(p, as_of)]
            d_slices.append(fallback_d)

        t_papers = dedup_papers([p for sl in t_slices for p in sl])
        d_papers = dedup_papers([p for sl in d_slices for p in sl])
        with self._cache_lock:
            self._opening_papers = dedup_papers([*t_papers, *d_papers])

        if not eff_allow_onco:
            t_non_onco_slices = [[p for p in sl if not _is_pure_oncology_paper(p, disease_forms)] for sl in t_slices]
            t_onco_slices = [[p for p in sl if _is_pure_oncology_paper(p, disease_forms)] for sl in t_slices]
            non_onco_sents = self._interleave_pool_sentences(t_non_onco_slices, target_forms, limit=220, disambig=t_dis)
            clean_non_onco: list[dict] = []
            organ_mis_non_onco: list[dict] = []
            mixed_onco: list[dict] = []
            for r in non_onco_sents:
                mentions_dis = bool(disease_forms and entity_in_sentence(r["sentence"], disease_forms))
                if _is_oncology_sentence_row(r) and not mentions_dis:
                    mixed_onco.append(r)
                elif not mentions_dis and check_anatomical_organ_mismatch(
                    f"{r.get('title', '')} {r['sentence']}",
                    disease_mesh,
                    disease_trees or [],
                    disease_forms=disease_forms,
                ):
                    organ_mis_non_onco.append(r)
                else:
                    clean_non_onco.append(r)
            if len(clean_non_onco) >= 20:
                t_sents = clean_non_onco[:130]
            elif len(clean_non_onco) + len(organ_mis_non_onco) >= 20:
                t_sents = [*clean_non_onco, *organ_mis_non_onco][:130]
            elif len(non_onco_sents) >= 20:
                t_sents = [*clean_non_onco, *organ_mis_non_onco, *mixed_onco][:130]
            else:
                onco_sents = self._interleave_pool_sentences(t_onco_slices, target_forms, limit=130, disambig=t_dis)
                t_sents = [*clean_non_onco, *organ_mis_non_onco, *mixed_onco]
                seen_ts = {r["sentence"].casefold() for r in t_sents}
                for r in onco_sents:
                    k = r["sentence"].casefold()
                    if k not in seen_ts:
                        seen_ts.add(k)
                        t_sents.append(r)
                        if len(t_sents) >= 130:
                            break
        else:
            t_sents = self._interleave_pool_sentences(t_slices, target_forms, limit=130, disambig=t_dis)
        d_sents = self._interleave_pool_sentences(d_slices, disease_forms, limit=130)

        return {
            "intersection_papers": len(inter_p),
            "target_papers": len(t_papers),
            "disease_papers": len(d_papers),
            "macro_context_terms": macro_terms,
            "target_sentences": t_sents,
            "disease_sentences": d_sents,
            "date_audits": list(getattr(self.clients, "date_audits", [])),
        }

    @classmethod
    def _interleave_pool_sentences(
        cls,
        paper_slices: list[list[Paper]],
        anchor_forms: list[str],
        limit: int = 130,
        *,
        disambig: dict | None = None,
    ) -> list[dict]:
        """Round-robin interleave across retrieval slices so Bohrium RAG and macro-system contexts are never tail-truncated."""
        slice_rows = [cls._pool_sentences(sl, anchor_forms, limit=limit, disambig=disambig) for sl in paper_slices if sl]
        out: list[dict] = []
        seen: set[str] = set()
        idx = 0
        while len(out) < limit:
            progressed = False
            for rows in slice_rows:
                if idx < len(rows):
                    progressed = True
                    r = rows[idx]
                    k = r["sentence"].casefold()
                    if k not in seen:
                        seen.add(k)
                        out.append(r)
                        if len(out) >= limit:
                            return out
            if not progressed:
                break
            idx += 1
        return out

    @classmethod
    def _pool_sentences(
        cls,
        papers: list[Paper],
        anchor_forms: list[str],
        limit: int = 130,
        *,
        disambig: dict | None = None,
    ) -> list[dict]:
        rows: list[dict] = []
        seen: set[str] = set()
        strict_syms = cls._strict_symbols_for(anchor_forms, disambig)
        for p in papers:
            if disambig and not paper_matches_disambiguated_target(
                p, disambig["target"], disambig.get("official_names") or (), disambig.get("facet_words") or ()
            ):
                continue
            for s in split_abstract_sentences(p.text):
                if not entity_in_sentence(s, anchor_forms, strict_case_symbols=strict_syms):
                    continue
                k = s.casefold()
                if k in seen:
                    continue
                seen.add(k)
                row = {
                    "date": p.published.isoformat() if p.published else "",
                    "title": p.title,
                    "sentence": s,
                    "pmid": p.pmid,
                    "doi": p.doi,
                }
                if getattr(p, "journal", ""):
                    row["journal"] = p.journal
                rows.append(row)
                if len(rows) >= limit:
                    return rows
        return rows

    def peek_outgoing_sentences(
        self,
        node_forms: list[str],
        exclude_terms: list[str],
        disease_context_words: list[str],
        as_of: date | None,
        *,
        limit: int = 28,
    ) -> list[str]:
        """Peek at pre-cutoff outgoing mechanism sentences of `node_forms` across 2 interleaved slices (up to 28 sentences)."""
        u_dis = self._disambig_for_forms(node_forms)
        u_clause = build_pubmed_concept_clause(node_forms, disambig_terms=u_dis["disambig_terms"] if u_dis else None)
        if not u_clause:
            return []
        excl = [f'"{t}"[tiab]' for t in exclude_terms[:3] if t and len(t) >= 3 and t.casefold() not in {f.casefold() for f in node_forms}]
        not_clause = (" NOT (" + " OR ".join(excl) + ")") if excl else ""
        ctx_terms = [f'"{w}"[tiab]' for w in disease_context_words[:5] if w and len(w) >= 3]
        causal_verbs = "(induces[tiab] OR activates[tiab] OR regulates[tiab] OR mediates[tiab] OR promotes[tiab] OR stimulates[tiab] OR secretion[tiab] OR expression[tiab])"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ctx = (
                pool.submit(self._search_pubmed, f"{u_clause} AND ({' OR '.join(ctx_terms)}){not_clause}", as_of, 25)
                if ctx_terms else None
            )
            f_gen = pool.submit(self._search_pubmed, f"{u_clause} AND {causal_verbs}{not_clause}", as_of, 25)
            ctx_papers = [p for p in dedup_papers(f_ctx.result()) if passes_paper_gate(p, as_of)] if f_ctx else []
            gen_papers = [p for p in dedup_papers(f_gen.result()) if passes_paper_gate(p, as_of)]

        rows = self._interleave_pool_sentences([ctx_papers, gen_papers], node_forms, limit=limit, disambig=u_dis)
        return [r["sentence"] for r in rows]

    def search_edge_sentences(
        self,
        left_forms: list[str],
        right_forms: list[str],
        as_of: date | None,
        *,
        max_papers: int = 50,
        include_opening_pool: bool = True,
        allow_oncology: bool = True,
    ) -> list[dict]:
        """Retrieve pre-cutoff verbatim linking sentences (50 papers + 30 NOT Review[pt] supplement when hits > 200 + anchor pool reuse)."""
        l_clean = tuple(sorted({f.casefold() for f in left_forms if f}))
        r_clean = tuple(sorted({f.casefold() for f in right_forms if f}))
        if not l_clean or not r_clean:
            return []
        allow_onco = bool(allow_oncology)
        as_of_iso = as_of.isoformat() if as_of else ""
        cache_key = (l_clean, r_clean, as_of_iso, include_opening_pool, allow_onco)
        with self._cache_lock:
            if cache_key in self._pair_cache:
                self.stats["pair_cache_hits"] += 1
                return list(self._pair_cache[cache_key])
            opening_snapshot = list(self._opening_papers) if include_opening_pool else []

        l_dis = self._disambig_for_forms(left_forms)
        r_dis = self._disambig_for_forms(right_forms)
        strict_left = self._strict_symbols_for(left_forms, l_dis)
        strict_right = self._strict_symbols_for(right_forms, r_dis)
        l_clause = build_pubmed_concept_clause(left_forms, disambig_terms=l_dis["disambig_terms"] if l_dis else None)
        r_clause = build_pubmed_concept_clause(right_forms, disambig_terms=r_dis["disambig_terms"] if r_dis else None)
        pm_q = f"{l_clause} AND {r_clause}"
        papers = list(self._search_pubmed(pm_q, as_of, max_papers))

        # Check total hit count reported by esearch at zero extra HTTP cost
        hit_cnt = None
        if hasattr(self.clients, "last_pubmed_count"):
            hit_cnt = self.clients.last_pubmed_count(pm_q, as_of)
        if hit_cnt is not None:
            pair_sym_key = (min(l_clean, r_clean), max(l_clean, r_clean), as_of_iso)
            with self._cache_lock:
                self._co_count_cache[pair_sym_key] = hit_cnt
            if hit_cnt > 200:
                orig_papers = self._search_pubmed(f"({pm_q}) NOT Review[pt]", as_of, 30)
                if orig_papers:
                    papers.extend(orig_papers)
                    with self._cache_lock:
                        self.stats["pubmed_review_flood_supplements"] += 1

        def _filter_disambig(plist: list[Paper]) -> list[Paper]:
            if not l_dis and not r_dis:
                return plist
            out_p: list[Paper] = []
            for p in plist:
                if l_dis and not paper_matches_disambiguated_target(
                    p, l_dis["target"], l_dis.get("official_names") or (), l_dis.get("facet_words") or ()
                ):
                    continue
                if r_dis and not paper_matches_disambiguated_target(
                    p, r_dis["target"], r_dis.get("official_names") or (), r_dis.get("facet_words") or ()
                ):
                    continue
                out_p.append(p)
            return out_p

        candidate_papers = _filter_disambig([*papers, *opening_snapshot] if opening_snapshot else papers)
        sentences = extract_linking_sentences(
            candidate_papers,
            left_forms,
            right_forms,
            as_of,
            strict_left_symbols=strict_left,
            strict_right_symbols=strict_right,
        )

        if not allow_onco:
            non_onco_sents = [s for s in sentences if not _is_oncology_sentence_row(s)]
            onco_sents = [s for s in sentences if _is_oncology_sentence_row(s)]
            if len(non_onco_sents) < 3 and len(onco_sents) > 0:
                non_onco_q = (
                    f"({pm_q}) NOT (cancer[tiab] OR tumor[tiab] OR tumour[tiab] "
                    f"OR carcinoma[tiab] OR adenocarcinoma[tiab])"
                )
                with self._cache_lock:
                    self.stats["pubmed_non_onco_supplements"] += 1
                supp_papers = _filter_disambig(self._search_pubmed(non_onco_q, as_of, 25))
                if supp_papers:
                    candidate_papers = [*candidate_papers, *supp_papers]
                    sentences = extract_linking_sentences(
                        candidate_papers,
                        left_forms,
                        right_forms,
                        as_of,
                        strict_left_symbols=strict_left,
                        strict_right_symbols=strict_right,
                    )
                    non_onco_sents = [s for s in sentences if not _is_oncology_sentence_row(s)]
                    onco_sents = [s for s in sentences if _is_oncology_sentence_row(s)]
            sentences = [*non_onco_sents, *onco_sents]

        if len(sentences) < 3:
            ep_l = build_epmc_concept_clause(left_forms, disambig_terms=l_dis["disambig_terms"] if l_dis else None)
            ep_r = build_epmc_concept_clause(right_forms, disambig_terms=r_dis["disambig_terms"] if r_dis else None)
            ep_q = f"{ep_l} AND {ep_r}"
            ep_papers = _filter_disambig(self._search_epmc(ep_q, as_of, max_papers))
            if ep_papers:
                sentences = extract_linking_sentences(
                    [*candidate_papers, *ep_papers],
                    left_forms,
                    right_forms,
                    as_of,
                    strict_left_symbols=strict_left,
                    strict_right_symbols=strict_right,
                )
                if not allow_onco:
                    non_onco_sents = [s for s in sentences if not _is_oncology_sentence_row(s)]
                    onco_sents = [s for s in sentences if _is_oncology_sentence_row(s)]
                    sentences = [*non_onco_sents, *onco_sents]

        with self._cache_lock:
            self._pair_cache[cache_key] = sentences
        return list(sentences)

    def get_concept_doc_count(self, forms: list[str], as_of: date | None) -> int:
        """Cached PubMed background document count `N_node` for 2x2 Quadrant generality classification."""
        key_forms = tuple(sorted({f.casefold() for f in forms[:5] if f}))
        if not key_forms:
            return 0
        dis = self._disambig_for_forms(forms) if len(forms) > 1 else None
        ck = (key_forms, as_of.isoformat() if as_of else "", bool(dis))
        with self._cache_lock:
            if ck in self._doc_count_cache:
                return self._doc_count_cache[ck]
        if not hasattr(self.clients, "pubmed_hit_count"):
            return 0
        clause = build_pubmed_concept_clause(forms[:5], disambig_terms=dis["disambig_terms"] if dis else None)
        with self._pm_slots:
            cnt = self.clients.pubmed_hit_count(clause, as_of)
        with self._cache_lock:
            self._doc_count_cache[ck] = cnt
        return cnt

    def get_pair_co_count(self, forms_a: list[str], forms_b: list[str], as_of: date | None) -> int:
        """Cached PubMed co-occurrence document count `co(A, B)` (reuses edge esearch counts whenever available)."""
        ca = tuple(sorted({f.casefold() for f in forms_a if f}))
        cb = tuple(sorted({f.casefold() for f in forms_b if f}))
        if not ca or not cb:
            return 0
        as_of_iso = as_of.isoformat() if as_of else ""
        sym_key = (min(ca, cb), max(ca, cb), as_of_iso)
        with self._cache_lock:
            if sym_key in self._co_count_cache:
                return self._co_count_cache[sym_key]
        if not hasattr(self.clients, "pubmed_hit_count"):
            return 0
        dis_a = self._disambig_for_forms(forms_a)
        dis_b = self._disambig_for_forms(forms_b)
        q = (
            f"{build_pubmed_concept_clause(forms_a[:5], disambig_terms=dis_a['disambig_terms'] if dis_a else None)} AND "
            f"{build_pubmed_concept_clause(forms_b[:5], disambig_terms=dis_b['disambig_terms'] if dis_b else None)}"
        )
        with self._pm_slots:
            cnt = self.clients.pubmed_hit_count(q, as_of)
        with self._cache_lock:
            self._co_count_cache[sym_key] = cnt
        return cnt
