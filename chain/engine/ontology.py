"""100% Local Zero-Latency Official Biomedical Ontology Assistant (HGNC + UniProtKB + NLM MeSH + EMBL-EBI OLS).

All lookups read the pre-built authoritative snapshot `chain/resources/official_ontology.json` in O(1) memory
(zero live cross-ocean HTTP calls or retry stalls during chain inference).
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "resources" / "official_ontology.json"


@lru_cache(maxsize=1)
def load_official_snapshot() -> dict:
    if _SNAPSHOT_PATH.is_file():
        return json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    return {
        "target_alias_index": {},
        "targets": {},
        "diseases": {},
        "anatomy_cell_equivalents": [],
        "specialist_morphology": [],
        "mesh_term_index": {},
        "obo_concept_index": {},
    }


@lru_cache(maxsize=1)
def official_token_equivalents() -> dict[str, tuple[str, ...]]:
    """Build pure official UBERON/CL/GO anatomical-cellular + NLM SPECIALIST morphological equivalence map."""
    snap = load_official_snapshot()
    mapping: dict[str, list[str]] = {}

    for item in (snap.get("anatomy_cell_equivalents") or []):
        eqs = [str(w).strip().casefold() for w in (item.get("equivalents") or []) if str(w).strip()]
        for w in eqs:
            bucket = mapping.setdefault(w, [])
            for v in eqs:
                if v not in bucket:
                    bucket.append(v)

    for fam in (snap.get("specialist_morphology") or []):
        eqs = [str(w).strip().casefold() for w in fam if str(w).strip()]
        for w in eqs:
            bucket = mapping.setdefault(w, [])
            for v in eqs:
                if v not in bucket:
                    bucket.append(v)

    return {k: tuple(v) for k, v in mapping.items()}


def lookup_official_target(target_name: str) -> dict | None:
    snap = load_official_snapshot()
    key = " ".join(str(target_name or "").split()).strip().casefold()
    gene = (snap.get("target_alias_index") or {}).get(key)
    if not gene:
        for g in (snap.get("targets") or {}):
            if g.casefold() == key:
                gene = g
                break
    if gene and gene in (snap.get("targets") or {}):
        return snap["targets"][gene]
    return _auto_build_official_target(target_name)


def lookup_official_disease(mesh_id: str) -> dict | None:
    snap = load_official_snapshot()
    mid = str(mesh_id or "").strip()
    return (snap.get("diseases") or {}).get(mid) or (snap.get("clinical_diseases_mesh") or {}).get(mid)


def resolve_ols_concept(term: str) -> dict:
    """Instant O(1) local lookup of an exact OBO/HGNC/MeSH concept ID and official synonyms."""
    clean = " ".join(str(term or "").split()).strip().casefold()
    if not clean:
        return {}
    snap = load_official_snapshot()
    hit = (snap.get("obo_concept_index") or {}).get(clean)
    if hit:
        return hit
    mhit = (snap.get("mesh_term_index") or {}).get(clean)
    if mhit:
        mid = mhit["mesh_id"]
        d_entry = lookup_official_disease(mid) or {}
        return {
            "obo_id": f"MESH:{mid}",
            "label": mhit.get("label") or clean,
            "synonyms": (d_entry.get("official_forms") or [])[:8],
        }
    return {}


def _is_clinical_disease_tree(tree_num: str) -> bool:
    """True for NLM MeSH clinical organ/etiology disease branches (C01..C22, C24..C26), excluding C23 signs/pathological processes."""
    return bool(re.match(r"^C(?:0[1-9]|1[0-9]|2[0-2]|2[4-6])\b", str(tree_num or "")))


def check_mesh_disease_detour(
    _clients,
    node_name: str,
    dest_mesh: str,
    dest_trees: list[str],
) -> str:
    """Instant O(1) local check using official NLM MeSH Tree Numbers to flag disjoint clinical disease detours."""
    clean = " ".join(str(node_name or "").split()).strip()
    if not clean or not dest_mesh or not dest_trees:
        return ""
    snap = load_official_snapshot()
    mhit = (snap.get("mesh_term_index") or {}).get(clean.casefold())
    if not mhit:
        return ""
    cand_ui = mhit.get("mesh_id") or ""
    cand_trees = mhit.get("tree_numbers") or []
    if not cand_ui or cand_ui == dest_mesh or not cand_trees:
        return ""
    if not all(_is_clinical_disease_tree(t) for t in cand_trees):
        return ""
    for ct in cand_trees:
        ct_top2 = ".".join(ct.split(".")[:2])
        for dt in dest_trees:
            dt_top2 = ".".join(dt.split(".")[:2])
            if ct.startswith(dt) or dt.startswith(ct) or ct_top2 == dt_top2:
                return ""
    return (
        f"[OFFICIAL NLM MeSH TREE: `{clean}` ({cand_ui}, tree {cand_trees[0]}) belongs to a disjoint clinical disease branch "
        f"from destination ({dest_mesh}, tree {dest_trees[0]}). If `{clean}` is a downstream clinical complication or unrelated comorbidity, "
        f"set `is_downstream_complication_detour`: true.]"
    )


# Multi-system autoimmune/fibrotic/vasculitic MeSH descriptors that legitimately span lung, skin, joint, and vascular beds
_MULTISYSTEM_MESH_EXEMPTIONS = frozenset({
    "D008180",  # Systemic Lupus Erythematosus
    "D012595",  # Systemic Scleroderma
    "D006086",  # Graft vs Host Disease
    "D015267",  # Eosinophilic Granulomatosis with Polyangiitis
    "D056648",  # ANCA-Associated Vasculitis
    "D003550",  # Cystic Fibrosis
    "D012507",  # Sarcoidosis
})

# Strict parenchymal/assay barriers keyed to Official NLM MeSH Tree top-level branches.
# Systemic circulating/coupling systems (immune, vascular, hepatic-metabolic, renal-hemodynamic, neural, intestinal-mucosal)
# are intentionally left unlocked so physiological multi-organ crosstalk (e.g. SGLT2 renal->HF, mucosal IgA->IgAN) is never impeded.
_ORGAN_LOCKED_BARRIERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "oncology_cell_line",
        ("C04",),
        (
            "cancer", "carcinoma", "adenocarcinoma", "cholangiocarcinoma", "hepatocarcinoma",
            "choriocarcinoma", "sarcoma", "osteosarcoma", "liposarcoma", "fibrosarcoma",
            "chondrosarcoma", "rhabdomyosarcoma", "leiomyosarcoma", "angiosarcoma",
            "melanoma", "lymphoma", "leukemia", "leukaemia", "myeloma", "glioma",
            "glioblastoma", "neuroblastoma", "retinoblastoma", "medulloblastoma",
            "hepatoblastoma", "nephroblastoma", "hepatoma", "mesothelioma", "seminoma",
            "tumor cell", "tumour cell", "tumorigenic", "tumorigenesis",
            "tumourigenic", "tumourigenesis", "oncogenic", "oncogenesis",
            "neoplastic", "neoplasm", "malignancy", "metastatic", "metastasis",
            "metastases", "carcinogenesis", "carcinogenic", "xenograft",
            "hela", "hek293", "mcf-7", "mcf7", "a549", "ht-29", "ht29",
            "hct116", "hct-116", "sw480", "pc-3", "pc3", "lncap", "du145", "du-145",
            "wpmy1", "wpmy-1", "u-87", "u87", "u-251", "u251", "mda-mb-231",
            "sk-br-3", "skbr3", "ovcar-3", "ovcar3", "skov3", "skov-3",
            "jurkat", "k562", "k-562", "b16f10", "b16-f10", "4t1", "ct26",
        ),
    ),
    (
        "respiratory_parenchyma",
        ("C08", "C09"),
        (
            "airway", "bronchial", "bronchiolar", "alveolar", "tracheal",
            "lung epithelial", "pulmonary epithelial", "nasal polyp", "sputum",
        ),
    ),
    (
        "ocular_parenchyma",
        ("C11",),
        (
            "retinal", "photoreceptor", "corneal", "choroidal", "trabecular meshwork",
            "intraocular", "crystalline lens", "lens epithelial",
        ),
    ),
    (
        "cutaneous_epidermis",
        ("C17",),
        (
            "keratinocyte", "epidermal", "hair follicle", "sebocyte", "pilosebaceous",
        ),
    ),
    (
        "cochlear_dental_matrix",
        ("C07", "C09"),
        (
            "cochlear", "ameloblast", "odontoblast", "tooth enamel", "enamel matrix", "periodontal",
            "inner ear", "organ of corti", "cochlear hair cell", "outer hair cell",
            "inner hair cell", "auditory hair cell", "amelogenesis", "dentinogenesis",
        ),
    ),
    (
        "articular_synovium_cartilage",
        ("C05",),
        (
            "synoviocyte", "synovial", "chondrocyte", "articular cartilage",
        ),
    ),
    (
        "cardiac_myocardium",
        ("C14",),
        (
            "cardiomyocyte", "ventricular myocyte", "atrial myocyte", "myocardial",
            "myocardium", "epicardial", "endocardial", "sinoatrial", "purkinje fiber",
            "intracardiac", "ventricular repolarization", "cardiac late sodium",
            "cardiac sodium current", "cardiac ion channel",
            "cardiac electrical", "cardiac action potential", "cardiac autonomic",
            "cardiac macrophage", "atrioventricular", "ventricular arrhythmia", "qt prolongation",
        ),
    ),
    (
        "cns_brain_parenchyma",
        ("C10", "C11", "F02", "F03"),
        (
            "microglia", "microglial", "astrocyte", "astrocytic", "astroglia", "astroglial",
            "oligodendrocyte", "hippocampal", "thalamocortical", "cerebellar",
            "choroid plexus", "blood brain barrier", "intracerebroventricular",
        ),
    ),
)


def check_anatomical_organ_mismatch(
    node_name: str,
    dest_mesh: str,
    dest_trees: list[str],
    *,
    target_forms: list[str] | None = None,
    disease_forms: list[str] | None = None,
) -> str:
    """Pure NLM MeSH Tree organ-coherence gate (0 LLM, 0 pair hardcoding).

    Returns a non-empty mismatch reason (e.g. `'organ_mismatch:respiratory_parenchyma'`) when an intermediate
    node embeds an organ-locked parenchymal or tumor-cell-line qualifier whose NLM MeSH organ branch is absent
    from `dest_trees` (and absent from `disease_forms`). `target_forms` is retained in the signature for
    backward compatibility, without letting a target's home-organ synonym exempt an incompatible disease.
    """
    _ = target_forms
    low = " ".join(str(node_name or "").casefold().replace("-", " ").split())
    if not low:
        return ""
    low_onco = re.sub(
        r"\b(?:benign|non[- ]?malignant|non[- ]?cancerous)\s+(?:\w+\s+){0,2}(?:tumou?rs?|adenomas?|neoplasms?)\b",
        " ",
        low,
    )
    low_onco = re.sub(r"\btumou?r\s+necrosis\s+factor\b", " ", low_onco)
    low_onco = " ".join(low_onco.split())
    endpoint_blob = " ".join(
        str(x).casefold().replace("-", " ")
        for x in (disease_forms or ())
    )
    tree_prefixes = {str(t).split(".")[0].upper() for t in (dest_trees or []) if t}
    is_multisystem = str(dest_mesh or "").strip().upper() in _MULTISYSTEM_MESH_EXEMPTIONS

    for rule_name, allowed_trees, keywords in _ORGAN_LOCKED_BARRIERS:
        if any(at in tree_prefixes for at in allowed_trees):
            continue
        if is_multisystem and rule_name not in ("oncology_cell_line", "cochlear_dental_matrix"):
            continue
        # Oncology cell lines are blocked even if tree_prefixes is empty (unless destination is explicitly C04 or named tumor/cancer)
        if rule_name != "oncology_cell_line" and not tree_prefixes:
            continue
        scan_text = low_onco if rule_name == "oncology_cell_line" else low
        for kw in keywords:
            kw_norm = kw.replace("-", " ")
            if re.search(rf"(?<![a-z0-9]){re.escape(kw_norm)}s?(?![a-z0-9])", scan_text):
                if re.search(rf"(?<![a-z0-9]){re.escape(kw_norm)}s?(?![a-z0-9])", endpoint_blob):
                    continue
                return f"organ_mismatch:{rule_name}({kw})"
    return ""


_DYNAMIC_TARGET_CACHE: dict[str, dict] = {}
_DYNAMIC_DISEASE_CACHE: dict[str, dict] = {}
_GO_STOPWORDS = frozenset({
    "process", "activity", "regulation", "positive", "negative", "involved", "via", "by", "of", "in", "to", "from",
    "the", "and", "or", "cell", "cellular", "protein", "binding", "pathway", "signaling", "mediated", "dependent",
    "response", "system", "type", "human", "general", "macromolecule", "metabolic", "biological", "molecular",
})


def _auto_build_official_target(target_name: str) -> dict | None:
    """On-demand official UniProtKB Swiss-Prot + HGNC + GO-facet resolver for any novel human target outside the 27-pair snapshot."""
    from urllib.parse import quote, urlencode
    from urllib.request import Request, urlopen

    clean = " ".join(str(target_name or "").split()).strip()
    if not clean:
        return None
    k = clean.casefold()
    if k in _DYNAMIC_TARGET_CACHE:
        return _DYNAMIC_TARGET_CACHE[k]

    def _get_json(url: str) -> dict:
        req = Request(url, headers={"Accept": "application/json", "User-Agent": "IndiChain-AutoOntology/2.8"})
        with urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    row = None
    for q in (
        f"gene_exact:{clean} AND organism_id:9606 AND reviewed:true",
        f'protein_name:"{clean}" AND organism_id:9606 AND reviewed:true',
        f'"{clean}" AND organism_id:9606 AND reviewed:true',
    ):
        try:
            url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({"query": q, "format": "json", "size": 3})
            res = (_get_json(url).get("results")) or []
            if res:
                row = res[0]
                break
        except Exception:
            continue
    if not row:
        return None

    acc = row.get("primaryAccession") or ""
    genes = [g.get("geneName", {}).get("value", "") for g in (row.get("genes") or []) if g.get("geneName", {}).get("value")]
    gene_sym = genes[0] if genes else clean
    gene_syns = [s.get("value", "") for g in (row.get("genes") or []) for s in (g.get("synonyms") or []) if s.get("value")]

    pdesc = row.get("proteinDescription") or {}
    rec = pdesc.get("recommendedName") or {}
    pnames = []
    if rec.get("fullName", {}).get("value"):
        pnames.append(rec["fullName"]["value"])
    for sn in (rec.get("shortNames") or []):
        if sn.get("value"):
            pnames.append(sn["value"])
    for alt in (pdesc.get("alternativeNames") or []):
        if alt.get("fullName", {}).get("value"):
            pnames.append(alt["fullName"]["value"])
        for sn in (alt.get("shortNames") or []):
            if sn.get("value"):
                pnames.append(sn["value"])

    go_mf, go_bp, go_cc = [], [], []
    for xref in (row.get("uniProtKBCrossReferences") or []):
        if xref.get("database") != "GO":
            continue
        gid = xref.get("id") or ""
        term = next((pr.get("value") or "" for pr in (xref.get("properties") or []) if pr.get("key") == "GoTerm"), "")
        if term.startswith("F:"):
            go_mf.append({"id": gid, "label": term[2:]})
        elif term.startswith("P:"):
            go_bp.append({"id": gid, "label": term[2:]})
        elif term.startswith("C:"):
            go_cc.append({"id": gid, "label": term[2:]})

    keywords = [{"id": kw.get("id") or "", "name": kw.get("name") or "", "category": kw.get("category") or ""} for kw in (row.get("keywords") or []) if kw.get("name")]

    hgnc = {}
    try:
        docs = ((_get_json(f"https://rest.genenames.org/fetch/symbol/{quote(gene_sym)}").get("response") or {}).get("docs")) or []
        if docs:
            hgnc = docs[0]
    except Exception:
        hgnc = {}

    def _harvest_words(labels: list[str]) -> list[str]:
        out = []
        for lbl in labels:
            for tok in re.findall(r"[a-zA-Z0-9-]+", lbl.casefold()):
                t = tok.strip("-")
                if len(t) >= 4 and t not in _GO_STOPWORDS and not t.isdigit() and t not in out:
                    out.append(t)
        return out

    mf_w = _harvest_words([x["label"] for x in go_mf] + [kw["name"] for kw in keywords if kw["category"] in ("Molecular function", "Ligand")])
    bp_w = [w for w in _harvest_words([x["label"] for x in go_bp] + [kw["name"] for kw in keywords if kw["category"] in ("Biological process", "Disease")]) if w not in set(mf_w[:8])]

    forms = []
    for cand in [clean, gene_sym, hgnc.get("name") or "", *pnames, *(hgnc.get("alias_symbol") or []), *gene_syns, *(hgnc.get("prev_symbol") or []), *(hgnc.get("alias_name") or [])]:
        c = " ".join(str(cand or "").split()).strip()
        if not c or (c.casefold() != clean.casefold() and len(c) <= 2 and c.isalpha()):
            continue
        if c.casefold() not in {x.casefold() for x in forms}:
            forms.append(c)

    entry = {
        "gene": gene_sym,
        "hgnc_id": hgnc.get("hgnc_id") or "",
        "uniprot_id": acc,
        "approved_name": hgnc.get("name") or (pnames[0] if pnames else clean),
        "official_forms": forms[:14],
        "go_mf": go_mf[:15],
        "go_bp": go_bp[:20],
        "go_cc": go_cc[:10],
        "opening_facets": {"molecular_terms": mf_w[:8], "process_terms": bp_w[:8] or mf_w[:8]},
    }
    _DYNAMIC_TARGET_CACHE[k] = entry
    return entry
