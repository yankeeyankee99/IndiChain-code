"""100% pure-function deterministic evidentiary gates (zero network I/O, zero LLM calls).

Enforces:
1. Cross-source paper deduplication (PubMed + Europe PMC + Bohrium RAG) with conflicting-ID guard & provenance merge.
2. Strict day-level freeze-date cutoff (YYYY-MM-DD <= as_of; bare year/month never admitted) & public ID check.
3. Dual-track text matching & abbreviation-protected sentence slicing:
   - Immutable Raw Track: every returned sentence is sliced directly from the original abstract string and verified
     contiguously against `fold_text(abstract)` (`100.0%` byte-level verbatim compliance with `score/bench_percent.py`).
   - Deterministic Shadow Track (`shadow_fold`): normalizes Greek symbols (`α/β/γ/δ/κ/μ <-> alpha/beta/gamma/delta/kappa/mu`),
     Roman numerals (`type II <-> type 2`), and hyphen/letter-digit boundaries (`STAT-6 <-> STAT6`) for zero-hallucination matching.
4. Three-layer entity decoupling (display label / core stem groups / same-sentence co-presence).
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
import html
import re
from typing import Iterable

from libraries import Paper
from date_resolver import accepted_doi, title_key
from engine.ontology import official_token_equivalents

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SENT_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])"
    r"|(?<=[a-z]{2}[.!?])(?=[A-Z][a-z]{2,})"
    r"|(?<=[\)\]%\"'”][.!?])(?=[A-Z][a-z]{2,})"
)
_PAREN_ACRONYM_RE = re.compile(r"^(?P<full>.+?)\s*\((?P<short>[A-Za-z0-9][A-Za-z0-9/_-]{1,14})\)\s*$")

# Abbreviation periods masked before sentence splitting and restored untouched afterward
_ABBR_PERIOD_RE = re.compile(
    r"\b(?:et\s+al|Fig|Figs|vs|cf|approx|ca|sp|spp|subsp|var|Dr|Prof|Mr|Mrs|No|Nos|Vol|Ref|Refs|viz)\."
    r"|\b(?:i\.e|e\.g)\."
    r"|\b[pcgrm]\.\s*(?=[A-Z][a-z]{2}[0-9]+|[A-Z][0-9]+[A-Z])"
    r"|\b[A-Z]\.(?=\s+[a-z]{3,})",
    re.IGNORECASE,
)

_GREEK_TO_ASCII: tuple[tuple[str, str], ...] = (
    ("α", " alpha "), ("β", " beta "), ("γ", " gamma "), ("δ", " delta "),
    ("ε", " epsilon "), ("ζ", " zeta "), ("η", " eta "), ("θ", " theta "),
    ("ι", " iota "), ("κ", " kappa "), ("λ", " lambda "), ("μ", " mu "), ("µ", " mu "),
    ("ν", " nu "), ("ξ", " xi "), ("π", " pi "), ("ρ", " rho "),
    ("σ", " sigma "), ("τ", " tau "), ("υ", " upsilon "), ("φ", " phi "),
    ("χ", " chi "), ("ψ", " psi "), ("ω", " omega "),
    ("Α", " alpha "), ("Β", " beta "), ("Γ", " gamma "), ("Δ", " delta "),
    ("Κ", " kappa "), ("Λ", " lambda "), ("Μ", " mu "), ("Σ", " sigma "), ("Ω", " omega "),
)
_ROMAN_SUFFIX_RE = re.compile(r"\b(type|class|complex|phase|stage|group|receptor|interferon)\s+(iv|iii|ii|i)\b")
_ROMAN_MAP = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}
_GREEK_NAMES = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega",
})

_UK_US_PAIRS: tuple[tuple[str, str], ...] = (
    ("cholesterolemia", "cholesterolaemia"),
    ("lipidemia", "lipidaemia"),
    ("emia", "aemia"),
    ("levulin", "laevulin"),
    ("heme", "haem"),
    ("hemolysis", "haemolysis"),
    ("hemolytic", "haemolytic"),
    ("hemoglobin", "haemoglobin"),
    ("ischemia", "ischaemia"),
    ("ischemic", "ischaemic"),
    ("oxidized", "oxidised"),
    ("signaling", "signalling"),
    ("tumor", "tumour"),
    ("leukocyte", "leucocyte"),
    ("esophag", "oesophag"),
    ("edema", "oedema"),
    ("fet", "foet"),
)

_MODIFIER_TAILS = frozenset({
    "level", "levels", "concentration", "concentrations", "content", "amount",
    "expression", "pathway", "axis", "system",
})

_STOP_AND_WEAK_TOKENS = frozenset({
    "a", "an", "the", "of", "in", "on", "to", "for", "by", "with", "from", "into", "at", "as", "and", "or",
    "via", "through", "within", "between", "upon", "during", "anti",
    "level", "levels", "concentration", "concentrations", "amount", "content", "rate", "rates",
    "mediated", "dependent", "induced", "associated", "related", "specific", "human", "serum", "plasma",
    "circulating", "cellular", "cell", "surface", "intracellular", "extracellular", "protein", "gene",
    "activity", "number", "abundance", "expression", "enhanced",
    "increased", "decreased", "reduced", "elevated", "impaired", "altered", "defective",
})


def _get_token_equivalents() -> dict[str, tuple[str, ...]]:
    return official_token_equivalents()


_POLARITY_MODIFIERS = frozenset({
    "impairment", "downregulation", "upregulation", "reduction", "elevation",
    "decrease", "increase", "suppression", "attenuation", "enhancement",
    "inhibition", "loss", "excess", "deficiency", "deficit", "accumulation",
})

_GERMLINE_MUTATION_TOKENS = frozenset({
    "mutation", "mutations", "mutant", "mutants", "polymorphism", "polymorphisms",
    "allele", "alleles", "genotype", "genotypes", "haplotype", "haplotypes",
})


def is_germline_mutation_node(name: str) -> bool:
    """True if node names a germline genetic mutation/polymorphism/allele (a root genetic etiology, not a downstream protein-regulated state)."""
    low = str(name or "").casefold()
    if "somatic" in low or "hypermutation" in low:
        return False
    toks = set(re.findall(r"[a-z0-9]+", low))
    return bool(toks & _GERMLINE_MUTATION_TOKENS)


_EVENT_WORDS = frozenset({
    "mutation", "mutations", "variant", "variants", "polymorphism", "deficiency", "defect", "defects",
    "degradation", "clearance", "uptake", "internalization", "catabolism", "synthesis", "secretion",
    "production", "deposition", "accumulation", "oxidation", "activation", "inhibition", "blockade",
    "proliferation", "differentiation", "apoptosis", "inflammation", "fibrosis", "injury", "dysfunction",
    "loss", "reduction", "decrease", "increase", "elevation", "impairment", "binding", "signaling", "signalling",
    "homeostasis", "metabolism", "transport", "efflux", "influx", "switching", "recycling", "cleavage",
})
_CLAUSE_MARKERS = (
    "result in", "results in", "lead to", "leads to", "causative", "causes ", "caused by",
    "impair ", "impairs ", "promote ", "promotes ", " is ", " are ", " was ", " were ", " markedly ", " crucial ",
)


@lru_cache(maxsize=32768)
def fold_text(text: str) -> str:
    """Glyph-only normalization identical to score/bench_percent.py:fold."""
    out = html.unescape(text or "")
    out = out.replace("\u00ad", "").replace("\u200b", "")
    for src, dst in (
        ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u00ab", '"'), ("\u00bb", '"'),
        ("\u2018", "'"), ("\u2019", "'"), ("\u201a", "'"), ("\u2032", "'"),
    ):
        out = out.replace(src, dst)
    return re.sub(r"\s+", " ", out).strip()


@lru_cache(maxsize=32768)
def shadow_fold(text: str) -> str:
    """Deterministic ASCII shadow track for entity matching ONLY (never mutates output raw sentences).

    Aligns Greek letters (`IFN-γ <-> IFN-gamma`, `TGF-β1 <-> TGF-beta1`), Roman numerals (`type II <-> type 2`),
    UK/US orthography, and hyphen/space letter-digit boundaries (`STAT-6 <-> STAT6`, `IL-4R <-> IL4R`).
    """
    s = fold_text(text)
    if not s:
        return ""
    for g_char, g_word in _GREEK_TO_ASCII:
        if g_char in s:
            s = s.replace(g_char, g_word)
    s = s.casefold()
    for dash in ("-", "\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "/"):
        s = s.replace(dash, " ")
    # Separate concatenated Greek stems + trailing digits (e.g. "beta1" -> "beta 1", "il17a" unaffected)
    s = re.sub(
        r"\b(alpha|beta|gamma|delta|epsilon|kappa|lambda|mu|sigma|omega)([0-9]+[a-z]?)\b",
        r"\1 \2",
        s,
    )
    for us, uk in _UK_US_PAIRS:
        if uk in s:
            s = s.replace(uk, us)
    s = _ROMAN_SUFFIX_RE.sub(lambda m: f"{m.group(1)} {_ROMAN_MAP[m.group(2)]}", s)
    # Collapse short gene/receptor prefix + digit boundary ("stat 6" -> "stat6", "il 4r" -> "il4r")
    def _join_gene_num(m: re.Match) -> str:
        head = m.group(1)
        if head in _GREEK_NAMES or head in {"type", "class", "phase", "stage", "group", "complex", "factor", "step", "day", "age"}:
            return m.group(0)
        return f"{head}{m.group(2)}"

    s = re.sub(r"\b([a-z]{2,5})\s+([0-9]{1,2}[a-z]{0,2})\b", _join_gene_num, s)
    return re.sub(r"\s+", " ", s).strip()


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def is_verbatim_in_abstract(sentence: str, abstract: str) -> bool:
    """True iff sentence has no CJK and matches a contiguous passage in abstract verbatim."""
    if not sentence or not abstract or has_cjk(sentence):
        return False
    s_fold = fold_text(sentence)
    if len(s_fold) < 20:
        return False
    return s_fold in fold_text(abstract)


def has_public_id(paper: Paper) -> bool:
    pmid = str(paper.pmid or "").strip()
    doi = accepted_doi(paper.doi)
    return bool((pmid and pmid.isdigit()) or doi)


_BOTANICAL_ABSTRACT_RE = re.compile(
    r"\b(?:photorespiration|chloroplasts?|thylakoids?|photosystems?|arabidopsis|"
    r"pisum\s+sativum|zea\s+mays|oryza(?:\s+sativa)?|plant\s+peroxisomes?|leaf\s+extracts?|"
    r"grapevines?|vitis|stilbenes?|nicotiana|tobacco|rice|wheat|triticum|maize|"
    r"soybeans?|glycine\s+max|solanum|hortic[a-z]*|seedlings?|chlorophylls?|"
    r"stomata|xylem|phloem|cotyledons?|photosynthe(?:tic|sis))\b",
    re.IGNORECASE,
)
_MAMMALIAN_CLINICAL_ANCHOR_RE = re.compile(
    r"\b(?:human|patients?|mouse|mice|murine|rats?|mammalian|clinical|hepatocytes?|neurons?|cell\s+lines?)\b",
    re.IGNORECASE,
)

_BENIGN_TUMOR_QUALIFIER_RE = re.compile(
    r"\b(?:benign|non[- ]?malignant|non[- ]?cancerous)\s+(?:\w+\s+){0,2}(?:tumou?rs?|adenomas?|neoplasms?)\b",
    re.IGNORECASE,
)
_ONCOLOGY_COMPOUND_RE = re.compile(
    r"\b(?:[a-z]*carcinomas?|[a-z]*sarcomas?|[a-z]*blastomas?|"
    r"gliomas?|melanomas?|lymphomas?|myelomas?|leuk[ae]mias?|"
    r"mesotheliomas?|hepatomas?|seminomas?)\b",
    re.IGNORECASE,
)
_ONCOLOGY_GENERAL_RE = re.compile(
    r"\b(?:tumou?rs?(?!\s*[- ]?\s*necrosis\s*[- ]?\s*factor)|"
    r"tumou?rigen(?:ic|esis)|cancers?|carcinogen(?:esis|ic)|"
    r"oncogen(?:ic|esis|es?)|neoplas(?:ia|tic|ms?)|"
    r"malignan(?:t|cy|cies)|metastas(?:is|es)|metastatic|"
    r"xenografts?|orthotopic\s+tumou?r|cancer[- ]associated)\b",
    re.IGNORECASE,
)
_ONCOLOGY_CELL_LINE_RE = re.compile(
    r"\b(?:hela|mcf-?7|a549|ht-?29|hct-?116|sw480|pc-?3|lncap|du-?145|"
    r"wpmy-?1|u-?87(?:mg)?|u-?251|mda[- ]?mb-?231|sk-?br-?3|ovcar-?3|"
    r"sk-?ov-?3|jurkat|k-?562|b16-?f10|4t1|ct26)\b",
    re.IGNORECASE,
)


def is_oncology_text(text: str) -> bool:
    """True if text attests malignant oncology / tumor / strict cancer-cell-line context.

    Excludes tumor necrosis factor (TNF/TNFR) and strips benign/non-malignant tumor qualifiers
    before matching, and excludes dual-purpose HepG2/Caco-2 unless malignancy terms co-occur.
    """
    raw = fold_text(str(text or ""))
    if not raw:
        return False
    cleaned = _BENIGN_TUMOR_QUALIFIER_RE.sub(" ", raw)
    return bool(
        _ONCOLOGY_COMPOUND_RE.search(cleaned)
        or _ONCOLOGY_GENERAL_RE.search(cleaned)
        or _ONCOLOGY_CELL_LINE_RE.search(cleaned)
    )


_BIPOLAR_EXPLICIT_RE = re.compile(
    r"\b(?:"
    r"m1\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*m2|"
    r"m2\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*m1|"
    r"th1\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*th2|"
    r"th2\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*th1|"
    r"th17\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*tregs?|"
    r"tregs?\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*th17|"
    r"stat3\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*stat5|"
    r"stat5\s*(?:/|and|or|-|,|\bvs\.?\b|\bversus\b)\s*stat3|"
    r"pro(?:\s*[-/]+\s*|\s+and\s+)anti(?:\s*[-/]+|\b)"
    r"(?:inflammatory|fibrotic|apoptotic|oxidant|angiogenic|tumou?r)?|"
    r"pro(?:\s*[-/]\s*|\s+)[a-z]{3,}\s+(?:and|or|/|vs\.?|versus)\s+anti(?:\s*[-/]\s*|\s+)[a-z]{3,}"
    r")\b",
    re.IGNORECASE,
)
_BIPOLAR_QUALIFIER_RE = re.compile(
    r"\b(?:balance|imbalance|plasticity|ratio|polari[sz]ation|switch(?:ing)?|versus|vs\.?)\b",
    re.IGNORECASE,
)
_HYPHEN_SINGLE_ENTITY_PARTS = frozenset({
    "cell", "cells", "alpha", "beta", "gamma", "delta", "kappa", "lambda", "epsilon",
    "mediated", "dependent", "induced", "driven", "activated", "stimulated",
    "associated", "related", "specific", "like", "rich", "co", "non", "pre", "post",
    "sub", "super", "anti", "pro", "il", "tgf", "tnf", "ifn", "nf", "vegf", "fgf",
    "egf", "pdgf", "stat", "jak", "mapk", "erk", "akt", "pi3k", "mtor", "cd", "tlr",
    "nlrp", "ccl", "cxcl", "ccr", "cxcr", "mmp", "timp", "b", "t",
    "converting", "derived", "type", "bound", "positive", "negative",
    "expressing", "producing", "secreting", "releasing", "bearing",
})
_SAME_LINEAGE_SLASH_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"monocyte", "monocytes", "macrophage", "macrophages"}),
    frozenset({"neutrophil", "neutrophils", "pmn", "pmns"}),
    frozenset({"endothelial", "endothelium"}),
    frozenset({"epithelial", "epithelium"}),
    frozenset({"fibroblast", "fibroblasts", "myofibroblast", "myofibroblasts"}),
    frozenset({"chondrocyte", "chondrocytes", "cartilage"}),
    frozenset({"osteoblast", "osteoblasts", "osteocyte", "osteocytes"}),
    frozenset({"astrocyte", "astrocytes", "astroglia", "glia", "glial"}),
    frozenset({"microglia", "microglial", "macrophage", "macrophages"}),
    frozenset({"platelet", "platelets", "thrombocyte", "thrombocytes"}),
    frozenset({"hepatocyte", "hepatocytes", "hepatic"}),
    frozenset({"cardiomyocyte", "cardiomyocytes", "myocardial"}),
)
_BIPOLAR_PAIR_SKIP_TOKS = frozenset({
    "balance", "imbalance", "plasticity", "ratio", "polarization", "polarisation",
    "switch", "switching", "versus", "vs", "cell", "cells", "tissue", "pathway",
    "signaling", "signalling", "expression", "production", "secretion", "release",
    "survival", "proliferation", "differentiation", "activation", "function",
})
_BIPOLAR_POS_ACTIONS = frozenset({
    "activation", "activated", "stimulation", "stimulated", "upregulation", "upregulated",
    "induction", "induced", "promotion", "promoted", "increase", "increased",
    "elevation", "elevated", "gain", "overexpression", "overexpressed",
    "enhancement", "enhanced",
})
_BIPOLAR_NEG_ACTIONS = frozenset({
    "inhibition", "inhibited", "suppression", "suppressed", "downregulation", "downregulated",
    "repression", "repressed", "reduction", "reduced", "decrease", "decreased",
    "loss", "lost", "deficiency", "deficient", "blockade", "blocked",
    "depletion", "depleted", "attenuation", "attenuated", "inactivation", "inactivated",
})
_SCOPED_NEG_OF_RE = re.compile(
    r"^(?:inhibition|suppression|blockade|repression|attenuation|reduction|loss|depletion|inactivation|decrease)\s+of\b"
)
_POS_OF_CLAUSE_RE = re.compile(
    r"\b(?:activation|stimulation|upregulation|induction|promotion|increase|elevation|gain|overexpression|enhancement)\s+of\b"
)


def is_bipolar_collapsed_node(name: str) -> bool:
    """True iff a single node name collapses opposing biological poles or opposing actions."""
    raw = fold_text(str(name or ""))
    if not raw:
        return False
    low = raw.casefold()
    if _BIPOLAR_EXPLICIT_RE.search(low):
        return True

    if _BIPOLAR_QUALIFIER_RE.search(low) and not re.search(r"\b(?:class|isotype)\s+switch(?:ing)?\b", low):
        for lhs, rhs in re.findall(r"(?<![a-z0-9])([a-z0-9+-]{1,18})\s*/\s*([a-z0-9+-]{1,18})(?![a-z0-9])", low):
            if lhs.isdigit() and rhs.isdigit():
                continue
            if re.fullmatch(r"[a-z]+1", lhs) and rhs == "2":
                continue
            if lhs.rstrip("s") == rhs.rstrip("s"):
                continue
            if any({lhs, rhs}.issubset(grp) for grp in _SAME_LINEAGE_SLASH_GROUPS):
                continue
            return True
        for lhs, rhs in re.findall(r"(?<![a-z0-9])([a-z0-9]{2,15})-([a-z0-9]{2,15})(?![a-z0-9])", low):
            if lhs.isdigit() or rhs.isdigit():
                continue
            if re.fullmatch(r"(?:alpha|beta|gamma|delta|kappa|lambda)[0-9]*", rhs):
                continue
            if lhs in _HYPHEN_SINGLE_ENTITY_PARTS or rhs in _HYPHEN_SINGLE_ENTITY_PARTS:
                continue
            return True
        for lhs, rhs in re.findall(r"\b([a-z0-9]{2,15})\s+(?:and|vs\.?|versus)\s+([a-z0-9]{2,15})\b", low):
            if lhs in _BIPOLAR_PAIR_SKIP_TOKS or rhs in _BIPOLAR_PAIR_SKIP_TOKS:
                continue
            if lhs != rhs:
                return True

    # Pattern 2: opposing positive + negative action tokens separated by and/or/,/vs
    if re.search(r"\b(?:and|or|vs\.?|versus)\b|[/,]", low):
        has_slash = "/" in low
        segments = [seg.strip() for seg in re.split(r"\b(?:and|or|vs\.?|versus)\b|[/,]", low) if seg.strip()]
        if len(segments) >= 2:
            seg_info: list[tuple[bool, bool, list[str], str]] = []
            for seg in segments:
                toks = re.findall(r"[a-z0-9]+", seg)
                tset = set(toks)
                seg_info.append((bool(tset & _BIPOLAR_POS_ACTIONS), bool(tset & _BIPOLAR_NEG_ACTIONS), toks, seg))
            for i in range(len(seg_info)):
                for j in range(len(seg_info)):
                    if i == j:
                        continue
                    pos_i, _neg_i, toks_i, seg_i = seg_info[i]
                    _pos_j, neg_j, toks_j, seg_j = seg_info[j]
                    if pos_i and neg_j:
                        if not has_slash and j < i and _SCOPED_NEG_OF_RE.match(seg_j):
                            # Guard against single scoped inhibition: "<NegAction> of <A> and <B> <PosAction>"
                            if (
                                len(toks_i) == 1
                                or (
                                    toks_i[0] not in _BIPOLAR_POS_ACTIONS
                                    and not _POS_OF_CLAUSE_RE.search(seg_i)
                                )
                            ):
                                continue
                        return True
    return False


_GENERIC_PROCESS_GLUE_TERMS: tuple[str, ...] = (
    "reactive oxygen species",
    "oxidative stress",
    "hydrogen peroxide",
    "h2o2",
    "endoplasmic reticulum stress",
    "er stress",
    "glucose consumption",
    "lactate production",
    "glutamine metabolism",
    "cell proliferation",
    "cellular proliferation",
    "apoptosis",
    "apoptotic",
    "autophagy",
)


def is_generic_process_glue_node(name: str, target: str = "", disease: str = "") -> bool:
    """True iff node names a universal generic cellular-process or ubiquitous ROS/stress glue term,
    even when qualified by cell/tissue/organelle prefixes, unless explicitly present in target/disease.
    """
    low = " ".join(fold_text(str(name or "")).casefold().replace("-", " ").replace("/", " ").split())
    if not low:
        return False
    td_blob = " ".join(
        fold_text(f"{target} {disease}").casefold().replace("-", " ").replace("/", " ").split()
    )
    for term in _GENERIC_PROCESS_GLUE_TERMS:
        pat = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        if re.search(pat, low) and not re.search(pat, td_blob):
            return True
    return False


def passes_paper_gate(paper: Paper, as_of: date | None) -> bool:
    """Pure deterministic gate: abstract present, valid PMID/DOI, day-level date <= as_of, non-plant abstract."""
    if not paper or not (paper.text or "").strip():
        return False
    if not has_public_id(paper):
        return False
    if as_of is not None:
        if not isinstance(paper.published, date):
            return False
        if paper.published > as_of:
            return False
    blob = f"{getattr(paper, 'title', '') or ''} {paper.text}"
    if _BOTANICAL_ABSTRACT_RE.search(blob) and not _MAMMALIAN_CLINICAL_ANCHOR_RE.search(blob):
        return False
    return True


def canonical_paper_key(paper: Paper) -> str:
    pmid = str(paper.pmid or "").strip()
    if pmid and pmid.isdigit():
        return f"pmid:{pmid}"
    doi = accepted_doi(paper.doi)
    if doi:
        return f"doi:{doi.casefold()}"
    tkey = title_key(paper.title)
    if len(tkey) >= 12:
        return f"title:{tkey}"
    return f"id:{str(paper.paper_id or '').strip().casefold()}"


def _pick_study_level(a: str, b: str) -> str:
    if a and a != "Mechanistic":
        return a
    if b and b != "Mechanistic":
        return b
    return a or b


def _pick_authoritative_text(cur_text: str, cur_src: str, new_text: str, new_src: str) -> str:
    """Prefer authoritative PubMed/Europe PMC XML abstract text over Bohrium crawled text when lengths match."""
    ct = cur_text or ""
    nt = new_text or ""
    if not ct:
        return nt
    if not nt:
        return ct
    rank = {"pubmed": 2, "epmc": 1, "bohrium": 0}
    r_cur = rank.get(str(cur_src or "").lower(), 0)
    r_new = rank.get(str(new_src or "").lower(), 0)
    if r_cur > r_new and len(ct) >= 0.85 * len(nt):
        return ct
    if r_new > r_cur and len(nt) >= 0.85 * len(ct):
        return nt
    return ct if len(ct) >= len(nt) else nt


def dedup_papers(papers: Iterable[Paper]) -> list[Paper]:
    """Deterministically merge overlapping records across PubMed, Europe PMC, and Bohrium without colliding distinct PMIDs."""
    by_pmid: dict[str, int] = {}
    by_doi: dict[str, int] = {}
    by_title: dict[str, int] = {}
    merged: list[Paper] = []

    for p in papers:
        if p is None:
            continue
        pmid = str(p.pmid or "").strip()
        pmid = pmid if pmid.isdigit() else ""
        doi = accepted_doi(p.doi).casefold()
        tkey = title_key(p.title)
        tkey = tkey if len(tkey) >= 16 else ""

        idx = None
        if pmid and pmid in by_pmid:
            cand_idx = by_pmid[pmid]
            cur_c = merged[cand_idx]
            cur_doi = accepted_doi(cur_c.doi).casefold()
            if not (doi and cur_doi and doi != cur_doi):
                idx = cand_idx
        if idx is None and doi and doi in by_doi:
            cand_idx = by_doi[doi]
            cur_c = merged[cand_idx]
            if not (pmid and cur_c.pmid and pmid != cur_c.pmid):
                idx = cand_idx
        if idx is None and len(tkey) >= 35 and tkey in by_title:
            cand_idx = by_title[tkey]
            cur_c = merged[cand_idx]
            cur_doi = accepted_doi(cur_c.doi).casefold()
            id_conflict = (pmid and cur_c.pmid and pmid != cur_c.pmid) or (doi and cur_doi and doi != cur_doi)
            date_conflict = (p.published and cur_c.published and p.published != cur_c.published)
            if not id_conflict and not date_conflict:
                idx = cand_idx

        if idx is None:
            idx = len(merged)
            clean_p = Paper(
                paper_id=pmid or accepted_doi(p.doi) or p.paper_id,
                title=p.title,
                text=p.text,
                published=p.published,
                source=p.source,
                doi=accepted_doi(p.doi) or p.doi,
                pmid=pmid,
                bohrium_id=p.bohrium_id,
                date_provenance=p.date_provenance,
                source_date=p.source_date,
                journal=p.journal,
                pub_type=p.pub_type,
                study_level=p.study_level,
            )
            merged.append(clean_p)
        else:
            cur = merged[idx]
            best_text = _pick_authoritative_text(cur.text, cur.source, p.text, p.source)
            best_src = cur.source if best_text == cur.text else p.source
            best_pub = cur.published or p.published
            if cur.published and p.published and p.published < cur.published:
                best_pub = p.published
            best_doi = accepted_doi(cur.doi) or accepted_doi(p.doi) or cur.doi
            best_pmid = cur.pmid or pmid
            merged[idx] = Paper(
                paper_id=best_pmid or best_doi or cur.paper_id,
                title=cur.title or p.title,
                text=best_text,
                published=best_pub,
                source=best_src,
                doi=best_doi,
                pmid=best_pmid,
                bohrium_id=cur.bohrium_id or p.bohrium_id,
                date_provenance=cur.date_provenance or p.date_provenance,
                source_date=cur.source_date or p.source_date,
                journal=cur.journal or p.journal,
                pub_type=cur.pub_type or p.pub_type,
                study_level=_pick_study_level(cur.study_level, p.study_level),
            )

        if pmid:
            by_pmid[pmid] = idx
        if doi:
            by_doi[doi] = idx
        if tkey:
            by_title[tkey] = idx

    return merged


@lru_cache(maxsize=8192)
def _split_abstract_sentences_cached(abstract: str) -> tuple[str, ...]:
    text = re.sub(r"\s+", " ", (abstract or "").strip())
    if not text:
        return ()
    masked = _ABBR_PERIOD_RE.sub(lambda m: m.group(0).replace(".", "\x00"), text)
    parts = _SENT_SPLIT_RE.split(masked)
    out: list[str] = []
    for raw_part in parts:
        restored = raw_part.replace("\x00", ".").strip()
        if len(restored) >= 25 and not has_cjk(restored):
            out.append(restored)
    return tuple(out)


def split_abstract_sentences(abstract: str) -> list[str]:
    """Slice raw abstract into untouched verbatim sentences while masking scientific abbreviation periods."""
    return list(_split_abstract_sentences_cached(abstract or ""))


_BARE_GLUE_SYNONYMS = frozenset({
    "inflammation", "neurogenic inflammation", "oxidative stress", "reactive oxygen species", "ros",
    "hydrogen peroxide", "h2o2", "cytokine release", "cytokine secretion", "cytokine signaling", "cytokine signalling",
    "proinflammatory cytokine", "proinflammatory cytokines", "apoptosis", "cell death", "er stress",
    "endoplasmic reticulum stress", "calcium influx", "mapk pathway", "nf kb", "nf kappab",
})
_ORGAN_ORGANELLE_QUALIFIERS = frozenset({
    "liver", "hepatic", "peroxisomal", "mitochondrial", "renal", "neuronal",
    "synaptic", "trigeminal", "cardiac", "pulmonary", "retinal", "cutaneous", "esophageal", "oesophageal",
})
_GENERIC_STRESS_CYTOKINE_WORDS = frozenset({
    "oxidative", "stress", "reactive", "oxygen", "species", "ros", "hydrogen", "peroxide", "h2o2",
    "superoxide", "peroxynitrite", "nitrosative",
    "inflammation", "inflammatory", "neurogenic", "cytokine", "cytokines", "proinflammatory",
    "release", "secretion", "signaling", "signalling", "apoptosis", "apoptotic", "cell", "cells", "death",
    "er", "calcium", "influx", "mapk", "erk", "jnk", "p38", "pathway", "nf", "kb", "kappab",
    "camp", "glutamate", "glutamatergic",
    "generation", "production", "activation", "accumulation", "level", "levels", "response",
})
_GENERIC_ALIAS_DROP_TOKENS = (
    _STOP_AND_WEAK_TOKENS
    | _POLARITY_MODIFIERS
    | _EVENT_WORDS
    | _GENERIC_STRESS_CYTOKINE_WORDS
    | frozenset({
        "activated", "active", "receptor", "receptors", "kinase", "kinases",
        "phosphorylation", "dephosphorylation", "coupling", "coupled",
        "cgmp", "ip3", "dag", "gtp", "gdp", "gi", "gs", "gq",
        "pathway", "pathways", "cascade", "axis", "complex", "subunit", "domain",
        "modification", "regulation", "modulation", "second", "messenger",
    })
)
_GENERIC_TRIM_PROCESS_NOUNS = frozenset({
    "formation", "production", "generation", "synthesis", "release", "secretion",
    "activation", "signaling", "signalling", "pathway", "response", "damage",
    "injury", "dysfunction", "level", "levels",
    "influx", "efflux", "homeostasis", "cascade", "overload", "dysregulation",
    "imbalance", "modulation",
})
_GENERIC_TRIM_GLUE_TOKENS = frozenset({
    "h2o2", "hydrogen", "peroxide", "ros", "superoxide", "peroxynitrite",
    "oxidative", "nitrosative", "stress", "oxygen", "reactive",
    "inflammation", "inflammatory", "proinflammatory", "cytokine", "cytokines",
    "apoptosis", "apoptotic", "cell", "cells", "death", "calcium", "er",
    "camp", "nf", "kb", "kappab", "mapk", "erk", "jnk", "p38",
    "glutamate", "glutamatergic",
})


_CAUSAL_PREFIX_RE = re.compile(
    r"^(.+?)-(?:induced|mediated|dependent|driven|activated|stimulated)\b",
    re.IGNORECASE,
)
_LEADING_PATHOLOGY_QUALIFIERS = frozenset({
    "neuroinflammatory", "hepatic", "renal", "cardiac", "pulmonary", "synovial",
    "retinal", "esophageal", "oesophageal", "glomerular", "pericentral", "trigeminal",
    "msu", "urate",
})
_GENERIC_CELL_RECRUITMENT_TOKENS = frozenset({
    "neutrophil", "neutrophils", "macrophage", "macrophages", "monocyte", "monocytes",
    "lymphocyte", "lymphocytes", "fibroblast", "fibroblasts", "leukocyte", "leukocytes",
    "eosinophil", "eosinophils", "recruitment", "infiltration", "migration", "chemotaxis",
    "endothelial", "epithelial", "vascular", "tissue",
})


_SPECIFIC_ANAT_CELL_NOUNS: tuple[tuple[str, str], ...] = (
    ("hair cell", r"hair\s+cells?"),
    ("cochlear", r"cochlear?s?"),
    ("retinal", r"retinal?s?"),
    ("photoreceptor", r"photoreceptors?"),
    ("hepatocyte", r"hepatocytes?"),
    ("podocyte", r"podocytes?"),
    ("cardiomyocyte", r"cardiomyocytes?"),
    ("synoviocyte", r"synoviocytes?"),
    ("osteoclast", r"osteoclasts?"),
    ("astrocyte", r"astrocytes?"),
    ("microglia", r"microgli(?:a|al)"),
    ("eosinophil", r"eosinophils?"),
    ("keratinocyte", r"keratinocytes?"),
    ("esophageal", r"o?esophag(?:eal|us)"),
    ("glomerular", r"glomerul(?:ar|us|i)"),
    ("striatal", r"striat(?:al|um)"),
    ("trigeminal", r"trigeminal"),
    ("hippocampal", r"hippocamp(?:al|us)"),
)


def is_valid_synonym_form(primary: str, candidate: str) -> bool:
    """Pure deterministic check: reject full clauses, bare glue collapses, generic target-dropped aliases, and bare 1-word gene symbols on event nodes."""
    p = " ".join(str(primary or "").split()).strip()
    c = " ".join(str(candidate or "").split()).strip()
    if not p or not c:
        return False
    if p.casefold() == c.casefold():
        return True
    c_low = c.casefold()
    if any(m in c_low for m in _CLAUSE_MARKERS):
        return False
    c_words = c.split()
    if len(c_words) > 8:
        return False
    p_words = p.split()
    if len(p_words) >= 3:
        c_glue_norm = re.sub(r"\s+", " ", c_low.replace("-", " ")).strip()
        if c_glue_norm in _BARE_GLUE_SYNONYMS:
            return False
        p_toks = {t.casefold() for t in re.findall(r"[A-Za-z0-9]+", p)}
        c_toks = {t.casefold() for t in re.findall(r"[A-Za-z0-9]+", c)}
        p_quals = p_toks & _ORGAN_ORGANELLE_QUALIFIERS
        if p_quals:
            c_quals = c_toks & _ORGAN_ORGANELLE_QUALIFIERS
            c_non_quals = c_toks - _ORGAN_ORGANELLE_QUALIFIERS
            if (p_quals - c_quals) and 1 <= len(c_non_quals) <= 3 and c_non_quals.issubset(_GENERIC_STRESS_CYTOKINE_WORDS):
                return False
        # Reject generic target-dropped aliases (e.g. "activated receptor phosphorylation" for "Rhodopsin kinase phosphorylation",
        # or "cAMP inhibition" / "Gi protein coupling" for "Gi protein adenylyl cyclase inhibition")
        p_specific = {t for t in p_toks if len(t) >= 2 and t not in _GENERIC_ALIAS_DROP_TOKENS}
        c_specific = {t for t in c_toks if len(t) >= 2 and t not in _GENERIC_ALIAS_DROP_TOKENS}
        if p_specific and not c_specific:
            return False

        p_norm_anat = re.sub(r"\s+", " ", p.casefold().replace("-", " ")).strip()
        c_norm_anat = re.sub(r"\s+", " ", c_low.replace("-", " ")).strip()
        matched_anat_pats = [
            pat
            for _lbl, pat in _SPECIFIC_ANAT_CELL_NOUNS
            if re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", p_norm_anat)
        ]
        if matched_anat_pats:
            if not any(re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", c_norm_anat) for pat in matched_anat_pats):
                return False

        is_short_acronym = (len(c) <= 6 and len(c_words) == 1)
        if not is_short_acronym:
            c_stems = {_stem_token(t) for t in re.findall(r"[A-Za-z0-9]+", c)}
            # 1. Hyphenated causal prefix guard (e.g. "MSU crystal-induced NLRP3 inflammasome activation" -> reject "NLRP3 inflammasome activation")
            m_caus = _CAUSAL_PREFIX_RE.search(p)
            if m_caus:
                prefix_stems = {
                    _stem_token(t)
                    for t in re.findall(r"[A-Za-z0-9]+", m_caus.group(1))
                    if len(t) >= 2 and t.casefold() not in _STOP_AND_WEAK_TOKENS
                }
                if prefix_stems and not (prefix_stems & c_stems):
                    if not (matched_anat_pats and len(p_specific & c_specific) >= 2):
                        return False
            # 2. Leading tissue/organ/pathology qualifier guard (e.g. "Neuroinflammatory cytokine and oxidative stress signaling" -> reject "oxidative stress signaling")
            lead_tok = re.sub(r"[^A-Za-z0-9]", "", p_words[0]).casefold()
            if lead_tok in _LEADING_PATHOLOGY_QUALIFIERS:
                lead_stem = _stem_token(lead_tok)
                if lead_stem not in c_stems:
                    c_non_cell_specific = {t for t in c_specific if t not in _GENERIC_CELL_RECRUITMENT_TOKENS}
                    if not c_non_cell_specific:
                        return False
    # Guard against collapsing a multi-word biological event/mutation down to a bare 1-word gene symbol (e.g. "LDLR" for "LDL receptor mutations")
    if len(c_words) == 1 and len(p_words) >= 2:
        p_tokens = {t.casefold().rstrip("s") for t in re.findall(r"[A-Za-z0-9]+", p)}
        p_events = {w.rstrip("s") for w in _EVENT_WORDS} & p_tokens
        if p_events:
            c_tokens = {t.casefold().rstrip("s") for t in re.findall(r"[A-Za-z0-9]+", c)}
            if not ({w.rstrip("s") for w in _EVENT_WORDS} & c_tokens):
                return False
    return True


def expand_forms(
    primary: str,
    extra_forms: Iterable[str] = (),
    cap: int = 8,
    *,
    preserve_official: bool = False,
    official_forms: Iterable[str] = (),
) -> list[str]:
    """Pure deterministic surface-form expansion: acronyms, hyphen/space, plural, UK/US spelling, Greek ASCII."""
    seeds: list[str] = []
    prim_clean = " ".join(str(primary or "").split()).strip(" ,;.")
    official_set = {
        " ".join(str(x or "").split()).strip(" ,;.").casefold()
        for x in (official_forms or ())
        if str(x or "").strip()
    }

    def _allow_form(cand: str, is_off: bool) -> bool:
        if is_off:
            c_low = cand.casefold()
            return bool(cand) and len(cand.split()) <= 10 and not any(m in c_low for m in _CLAUSE_MARKERS)
        return is_valid_synonym_form(primary, cand)

    for idx, raw in enumerate([primary, *list(extra_forms or ())]):
        s = " ".join(str(raw or "").split()).strip(" ,;.")
        if not s or len(s) < 2:
            continue
        if idx > 0 and len(prim_clean) >= 3 and len(s) <= 2 and s.isalpha():
            continue
        raw_cf = s.casefold()
        if "," in s:
            parts = [p.strip() for p in s.split(",") if p.strip()]
            if len(parts) == 2 and len(parts[0].split()) <= 2 and len(parts[1].split()) <= 2:
                s = f"{parts[1]} {parts[0]}"
            elif idx > 0:
                continue
        is_off = preserve_official or (raw_cf in official_set) or (s.casefold() in official_set)
        m = _PAREN_ACRONYM_RE.match(s)
        if m:
            full_s = m.group("full").strip()
            short_s = m.group("short").strip()
            if len(full_s) >= 3 and _allow_form(full_s, is_off):
                seeds.append(full_s)
            if len(short_s) >= 2 and _allow_form(short_s, is_off):
                seeds.append(short_s)
        else:
            if _allow_form(s, is_off):
                seeds.append(s)

    out: list[str] = []
    seen: set[str] = set()

    def add(val: str) -> None:
        v = " ".join(val.split()).strip()
        k = v.casefold()
        if not v or k in seen or len(v) > 95:
            return
        seen.add(k)
        out.append(v)

    for s in seeds:
        add(s)
        if re.fullmatch(r"(?:IL|CCL|CXCL|CCR|CXCR|STAT|JAK|FGF|TGF|IFN|TNF|MMP|TLR)[0-9]+[A-Z0-9]*", s, re.IGNORECASE):
            m_sym = re.match(r"^([A-Za-z]+)([0-9]+[A-Za-z0-9]*)$", s)
            if m_sym:
                add(f"{m_sym.group(1)}-{m_sym.group(2)}")
        if "-" in s and len(s) >= 5:
            add(s.replace("-", " "))
        for g_char, g_word in _GREEK_TO_ASCII[:12]:
            if g_char in s:
                add(s.replace(g_char, f"-{g_word.strip()}").replace("--", "-"))
        for us, uk in _UK_US_PAIRS:
            low = s.casefold()
            if us in low:
                idx = low.find(us)
                add(s[:idx] + uk + s[idx + len(us):])
            elif uk in low:
                idx = low.find(uk)
                add(s[:idx] + us + s[idx + len(uk):])
        if len(s) >= 6 and " " not in s and not s.isupper():
            if s.endswith("ies") and len(s) >= 7:
                add(s[:-3] + "y")
            elif s.endswith("y") and s[-2].casefold() not in "aeiou":
                add(s[:-1] + "ies")
            elif s.endswith("s") and not s.endswith(("sis", "ss", "ous", "itis")):
                add(s[:-1])
            elif not s.endswith("s"):
                add(s + "s")

    return out[:cap]


_SPECIFIER_HEAD_NOUNS = frozenset({
    "factor", "apolipoprotein", "immunoglobulin", "vitamin", "protein", "domain",
    "repeat", "chain", "subunit", "type", "class", "group", "kinase", "cyclin",
    "hepatitis", "aurora", "complex", "complement", "interferon", "integrin",
    "selectin", "cathepsin", "caspase", "phospholipase",
})


def compile_stem_groups(forms: Iterable[str]) -> list[tuple[str, ...]]:
    """Decompose a biomedical concept into core content-token groups using official UBERON/CL/GO & SPECIALIST morphology."""
    form_list = [fold_text(f) for f in forms if fold_text(f)]
    if not form_list:
        return []
    primary = _PAREN_ACRONYM_RE.sub(lambda m: m.group("full"), form_list[0])
    for g_char, g_word in _GREEK_TO_ASCII:
        if g_char in primary:
            primary = primary.replace(g_char, g_word)
    low_primary = re.sub(r"\s+", " ", primary.casefold().replace("-", " ")).strip()

    # Recognize immune lymphocyte bigrams ("t cell", "b cell") + biochemical `<stem>ic acid(s)`
    # + `<word> <number>` specifier bigrams ("interleukin 4", "il 4", "eotaxin 3", "component 5", "type 2", "class 2")
    # + `<specifier_noun> <single-char>` ("factor b", "apolipoprotein b")
    raw_matches = re.findall(
        r"\b[tb]\s+(?:cells?|lymphocytes?)\b"
        r"|(?:[0-9]+\s+)?[a-z]{3,}ic\s+acids?\b"
        r"|bile\s+acids?\b"
        r"|\b[a-z]{2,}\s+[0-9]{1,3}[a-z]?\b(?!\s+[a-z]{3,}ic\s+acids?\b)"
        r"|[a-z]{4,}\s+[a-z]\b"
        r"|[a-z0-9]+",
        low_primary,
    )
    filtered: list[str] = []
    for m in raw_matches:
        if m.startswith(("t cell", "t lymphocyte")):
            filtered.append("t cell")
            continue
        if m.startswith(("b cell", "b lymphocyte")):
            filtered.append("b cell")
            continue
        if m.endswith((" acid", " acids")):
            clean_acid = re.sub(r"^[0-9]+\s+", "", m.rstrip("s")).strip()
            filtered.append(clean_acid)
            continue
        if " " in m:
            head, tail = m.split()
            if tail[0].isdigit():
                if head not in _STOP_AND_WEAK_TOKENS and head not in _POLARITY_MODIFIERS:
                    filtered.append(m)
                continue
            if head in _SPECIFIER_HEAD_NOUNS:
                filtered.append(m)
            else:
                if head not in _STOP_AND_WEAK_TOKENS and head not in _POLARITY_MODIFIERS and len(head) >= 3:
                    filtered.append(head)
            continue
        if (len(m) >= 3 or (len(m) == 2 and any(c.isdigit() for c in m))) and m not in _STOP_AND_WEAK_TOKENS:
            filtered.append(m)

    non_polarity = [t for t in filtered if t not in _POLARITY_MODIFIERS]
    if non_polarity:
        filtered = non_polarity

    eq_map = _get_token_equivalents()
    groups: list[tuple[str, ...]] = []
    for tok in filtered:
        if tok == "t cell":
            tup: tuple[str, ...] = ("t cell", "t cells", "t lymphocyte", "t lymphocytes")
            if tup not in groups:
                groups.append(tup)
            continue
        if tok == "b cell":
            tup = ("b cell", "b cells", "b lymphocyte", "b lymphocytes")
            if tup not in groups:
                groups.append(tup)
            continue
        if " " not in tok and len(tok) >= 6 and tok.endswith("ies"):
            base = tok[:-3] + "y"
        elif " " not in tok and len(tok) >= 6 and tok.endswith("s") and not tok.endswith(("sis", "ss", "ous", "itis")):
            base = tok[:-1]
        else:
            base = tok
        variants = list(eq_map.get(tok) or eq_map.get(base) or ())
        if not variants and tok.endswith("ic acid"):
            stem_ate = tok[:-7] + "ate"
            vset = [tok, stem_ate]
            for us, uk in _UK_US_PAIRS:
                if us in tok:
                    vset.extend([tok.replace(us, uk), stem_ate.replace(us, uk)])
                elif uk in tok:
                    vset.extend([tok.replace(uk, us), stem_ate.replace(uk, us)])
            variants = vset
        if not variants:
            vset = [tok]
            if " " in tok and tok.split()[1][0].isdigit():
                h_part, n_part = tok.split()
                vset.append(f"{h_part}-{n_part}")
                if len(h_part) <= 4:
                    vset.append(f"{h_part}{n_part}")
            elif base != tok:
                vset.append(base)
            elif " " not in tok and len(tok) >= 5 and tok.endswith("y") and tok[-2] not in "aeiou":
                vset.append(tok[:-1] + "ies")
            elif " " not in tok and len(tok) >= 5 and not tok.endswith("s"):
                vset.append(tok + "s")
            for us, uk in _UK_US_PAIRS:
                if us in tok:
                    vset.append(tok.replace(us, uk))
                elif uk in tok:
                    vset.append(tok.replace(uk, us))
            variants = vset
        tup = tuple(dict.fromkeys(variants))
        if tup not in groups:
            groups.append(tup)

    if len(groups) >= 2:
        return groups[:4]
    if len(groups) == 1 and len(primary.split()) >= 2 and " " in groups[0][0]:
        return groups
    return []


def compile_all_stem_groups(forms: Iterable[str], max_clauses: int = 3) -> list[list[tuple[str, ...]]]:
    """Compile up to `max_clauses` distinct core-stem conjunctions across primary + concise synonym forms."""
    form_list = [fold_text(f) for f in forms if fold_text(f)]
    if not form_list:
        return []
    candidates: list[list[tuple[str, ...]]] = []
    probe_forms: list[str] = []
    for idx, f in enumerate(form_list[:6]):
        probe_forms.append(f)
        if idx == 0 and " and " in f.casefold():
            parts = [p.strip() for p in re.split(r"(?i)\band\b", f) if len(p.strip().split()) >= 2]
            probe_forms.extend(parts[:2])

    for f in probe_forms:
        grp = compile_stem_groups([f])
        if not grp:
            continue
        if grp not in candidates:
            candidates.append(grp)
        _compartments = {
            "mitochondrial", "peroxisomal", "lysosomal", "endosomal",
            "intracellular", "extracellular", "salvage", "polarized", "pathogenic",
            "maternal", "ectopic", "classical", "soluble", "systemic", "circulating",
        }
        _tissue_leads = {"endothelial", "epithelial", "postsynaptic", "presynaptic", "intrathymic", "mucosal", "esophageal", "oesophageal"}
        _non_specific_trim = _GENERIC_TRIM_PROCESS_NOUNS | _GENERIC_TRIM_GLUE_TOKENS

        def _has_specific_trimmed_token(stem_seq: list[tuple[str, ...]]) -> bool:
            if not stem_seq:
                return False
            for g_item in stem_seq:
                head_toks = re.findall(r"[a-z0-9]+", str(g_item[0]).casefold())
                for t in head_toks:
                    if len(t) >= 2 and t not in _non_specific_trim:
                        return True
            return False

        if len(grp) >= 3:
            trimmed = [g for g in grp if not (set(g) & _compartments)]
            if len(trimmed) >= 2 and trimmed != grp and _has_specific_trimmed_token(trimmed) and trimmed not in candidates:
                candidates.append(trimmed)
        if len(grp) >= 4 and (set(grp[0]) & _tissue_leads):
            trimmed_t = grp[1:]
            if _has_specific_trimmed_token(trimmed_t) and trimmed_t not in candidates:
                candidates.append(trimmed_t)
    candidates.sort(key=lambda g: (0 if 2 <= len(g) <= 3 else (1 if len(g) == 4 else 2), len(g)))
    return candidates[:max_clauses]


def _single_term_in_sentence(
    s_norm: str,
    s_low: str,
    form: str,
    s_shadow: str = "",
    *,
    strict_case_symbols: Iterable[str] = (),
) -> bool:
    f = fold_text(form)
    if not f:
        return False
    f_low = f.casefold()
    strict_set = {
        fold_text(x)
        for x in (strict_case_symbols or ())
        if fold_text(x) and len(fold_text(x)) <= 4 and fold_text(x).isalpha() and fold_text(x).isupper()
    }
    if strict_set and f.isalpha() and len(f) <= 4 and f.upper() in strict_set:
        sym = f.upper()
        if len(sym) <= 2:
            return bool(re.search(rf"(?<![A-Za-z0-9-]){re.escape(sym)}(?![A-Za-z0-9-])", s_norm))
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])", s_norm))
    # 2-letter pure-alpha acronyms require strict case-sensitive match on raw track
    if len(f) <= 2 and f.isalpha():
        return bool(re.search(rf"(?<![A-Za-z0-9-]){re.escape(f)}(?![A-Za-z0-9-])", s_norm))
    if len(f) <= 4 or f.isupper():
        if re.search(rf"(?<![a-z0-9]){re.escape(f_low)}(?![a-z0-9])", s_low):
            return True
    else:
        pat = re.escape(f_low).replace(r"\ ", r"[\s-]+").replace(r"\-", r"[\s-]+")
        if re.search(rf"(?<![a-z0-9]){pat}s?(?![a-z0-9])", s_low):
            return True
    # Dual-track fallback: deterministic ASCII/Greek/Roman/hyphen shadow track (for terms >= 3 chars)
    if s_shadow and len(f) >= 3:
        f_sh = shadow_fold(f)
        if len(f_sh) >= 3:
            if len(f_sh) <= 4:
                return bool(re.search(rf"(?<![a-z0-9]){re.escape(f_sh)}(?![a-z0-9])", s_shadow))
            sh_pat = re.escape(f_sh).replace(r"\ ", r"\s+")
            return bool(re.search(rf"(?<![a-z0-9]){sh_pat}s?(?![a-z0-9])", s_shadow))
    return False


def entity_in_sentence(
    sentence: str,
    forms: Iterable[str],
    *,
    strict_case_symbols: Iterable[str] = (),
) -> bool:
    """Two-tier dual-track match within ONE verbatim sentence:
    (1) Exact surface form / synonym match (raw track or deterministic Greek/Roman/hyphen shadow track); OR
    (2) All core content-stem groups co-present in the same sentence (preposition/word-order invariant).
    """
    if not sentence:
        return False
    s_norm = fold_text(sentence)
    s_low = s_norm.casefold()
    s_shadow = shadow_fold(s_norm)
    form_list = list(forms)
    strict_tup = tuple(strict_case_symbols or ())
    for form in form_list:
        if _single_term_in_sentence(s_norm, s_low, form, s_shadow, strict_case_symbols=strict_tup):
            return True
    for stem_groups in compile_all_stem_groups(form_list, max_clauses=3):
        if all(
            any(_single_term_in_sentence(s_norm, s_low, variant, s_shadow, strict_case_symbols=strict_tup) for variant in grp)
            for grp in stem_groups
        ):
            return True
    return False


def extract_linking_sentences(
    papers: Iterable[Paper],
    left_forms: list[str],
    right_forms: list[str],
    as_of: date | None,
    *,
    paper_filter=None,
    strict_left_symbols: Iterable[str] = (),
    strict_right_symbols: Iterable[str] = (),
) -> list[dict]:
    """Pure deterministic extraction of date-gated, ID-verified, verbatim co-mentioning sentences + provenance badges."""
    unique_papers = dedup_papers(papers)
    results: list[dict] = []
    seen_sent: set[tuple[str, str]] = set()
    strict_l = tuple(strict_left_symbols or ())
    strict_r = tuple(strict_right_symbols or ())

    for p in unique_papers:
        if not passes_paper_gate(p, as_of):
            continue
        if paper_filter is not None and not paper_filter(p):
            continue
        pkey = canonical_paper_key(p)
        pmid = str(p.pmid or "").strip() if str(p.pmid or "").strip().isdigit() else ""
        doi = accepted_doi(p.doi)
        pub_str = p.published.isoformat() if isinstance(p.published, date) else ""
        for sent in split_abstract_sentences(p.text):
            if not is_verbatim_in_abstract(sent, p.text):
                continue
            if not (
                entity_in_sentence(sent, left_forms, strict_case_symbols=strict_l)
                and entity_in_sentence(sent, right_forms, strict_case_symbols=strict_r)
            ):
                continue
            s_key = (fold_text(sent).casefold(), pkey)
            if s_key in seen_sent:
                continue
            seen_sent.add(s_key)
            row = {
                "date": pub_str,
                "title": p.title,
                "sentence": sent,
                "doi": doi,
                "pmid": pmid,
            }
            if p.journal:
                row["journal"] = p.journal
            if p.pub_type:
                row["pub_type"] = p.pub_type
            if p.study_level:
                row["study_level"] = p.study_level
            results.append(row)
    return results


_GENERIC_PROPOSAL_ACTION_WORDS = frozenset({
    "activation", "activate", "activated", "activates",
    "inhibition", "inhibit", "inhibited", "inhibits", "blockade",
    "induction", "induce", "induced", "induces",
    "production", "produce", "produced", "produces",
    "secretion", "secrete", "secreted", "secretes", "release", "released",
    "upregulation", "upregulate", "upregulated", "downregulation", "downregulate", "downregulated",
    "overexpression", "expression", "expressed",
    "signaling", "signalling", "pathway", "pathways", "cascade", "axis",
    "regulation", "regulate", "regulated", "regulates", "modulation", "dysregulation",
    "mediation", "mediate", "mediated", "mediates",
    "promotion", "promote", "promoted", "promotes", "stimulation", "stimulated",
    "suppression", "suppress", "suppressed", "attenuation", "impairment", "reduction",
    "increase", "decrease", "elevation", "depletion", "loss", "accumulation", "persistence",
    "response", "responses", "process", "function", "effect", "role", "mechanism",
})


def is_proposal_grounded_in_sentences(
    name: str,
    forms: Iterable[str],
    presented_sentences: list[str],
    source_ids: Iterable[int] | None = None,
    excluded_anchor_forms: Iterable[str] | None = None,
) -> tuple[bool, list[int]]:
    """Deterministic anti-hindsight-leakage gate for `benchmark` mode (0 LLM, 0 I/O).

    Verifies that a proposed biological mechanism/entity is genuinely attested in at least one
    of the pre-cutoff sentences presented to the LLM (`presented_sentences`), after subtracting
    parent/anchor tokens (`excluded_anchor_forms`) so repeating the upstream target/node symbol
    can NEVER smuggle in an out-of-sample brainstormed downstream molecule.
    """
    if not name or not presented_sentences:
        return False, []
    form_list = expand_forms(name, list(forms or ()), cap=10)
    excl_shadow_tokens: set[str] = set()
    for ef in excluded_anchor_forms or ():
        for tok in re.findall(r"[a-z0-9]+", shadow_fold(str(ef))):
            if len(tok) >= 2:
                excl_shadow_tokens.add(tok)
                if len(tok) >= 5 and tok.endswith("s"):
                    excl_shadow_tokens.add(tok[:-1])

    # Collect distinguishing stem groups across primary + synonyms, excluding parent anchor tokens
    all_groups = compile_all_stem_groups(form_list, max_clauses=4)
    non_anchor_clauses: list[list[tuple[str, ...]]] = []
    entity_only_clauses: list[list[tuple[str, ...]]] = []

    for clause in all_groups:
        kept_non_anchor: list[tuple[str, ...]] = []
        kept_entity: list[tuple[str, ...]] = []
        for grp in clause:
            grp_toks = {t for v in grp for t in re.findall(r"[a-z0-9]+", shadow_fold(v))}
            if grp_toks and grp_toks.issubset(excl_shadow_tokens):
                continue
            kept_non_anchor.append(grp)
            if not (grp_toks & _GENERIC_PROPOSAL_ACTION_WORDS):
                kept_entity.append(grp)
        if kept_non_anchor and kept_non_anchor not in non_anchor_clauses:
            non_anchor_clauses.append(kept_non_anchor)
        if kept_entity and kept_entity not in entity_only_clauses:
            entity_only_clauses.append(kept_entity)

    # Fallback if a 1-token molecular symbol/acronym form (e.g. "STAT6", "CCL26", "CD40L") had no multi-token stem group
    atomic_non_anchor_forms: list[str] = []
    for f in form_list:
        f_toks = set(re.findall(r"[a-z0-9]+", shadow_fold(f)))
        if not f_toks or f_toks.issubset(excl_shadow_tokens) or f_toks.issubset(_GENERIC_PROPOSAL_ACTION_WORDS):
            continue
        atomic_non_anchor_forms.append(f)

    if not non_anchor_clauses and not atomic_non_anchor_forms:
        return False, []

    # Build ordered probe indices: check LLM-cited `source_ids` first, then scan remaining presented pool sentences
    n_pool = len(presented_sentences)
    ordered_indices: list[int] = []
    seen_idx: set[int] = set()
    for raw_i in source_ids or ():
        if isinstance(raw_i, int) and 0 <= raw_i < n_pool and raw_i not in seen_idx:
            seen_idx.add(raw_i)
            ordered_indices.append(raw_i)
    for idx in range(n_pool):
        if idx not in seen_idx:
            ordered_indices.append(idx)

    def _sentence_grounds_proposal(sent: str) -> bool:
        s_norm = fold_text(sent)
        if not s_norm:
            return False
        s_low = s_norm.casefold()
        s_sh = shadow_fold(s_norm)
        # 1. Exact non-anchor surface/synonym phrase match
        for af in atomic_non_anchor_forms:
            if len(af.split()) <= 3 and _single_term_in_sentence(s_norm, s_low, af, s_sh):
                # Ensure it's not matching solely an anchor prefix + generic word
                rem_toks = set(re.findall(r"[a-z0-9]+", shadow_fold(af))) - excl_shadow_tokens - _GENERIC_PROPOSAL_ACTION_WORDS
                if rem_toks or not entity_only_clauses:
                    return True
        # 2. Full non-anchor stem-clause match (e.g. ("tetramer", "dissociation") for TTR tetramer dissociation)
        for clause in non_anchor_clauses:
            if all(any(_single_term_in_sentence(s_norm, s_low, v, s_sh) for v in grp) for grp in clause):
                return True
        # 3. Distinguishing entity-anchor match (allows verb paraphrase like "eotaxin-3 expression" -> "eotaxin-3 release")
        for e_clause in entity_only_clauses:
            if len(e_clause) <= 2:
                if all(any(_single_term_in_sentence(s_norm, s_low, v, s_sh) for v in grp) for grp in e_clause):
                    return True
            else:
                hits = [any(_single_term_in_sentence(s_norm, s_low, v, s_sh) for v in grp) for grp in e_clause]
                # Require >= n-1 entity groups including the trailing specific molecular/entity head group
                if sum(hits) >= len(e_clause) - 1 and hits[-1]:
                    return True
        return False

    matched: list[int] = []
    for idx in ordered_indices:
        if _sentence_grounds_proposal(presented_sentences[idx]):
            matched.append(idx)
            if len(matched) >= 3:
                break
    return (len(matched) > 0), matched


_STUDY_AIM_PREFIX_RE = re.compile(
    r"^\s*(?:(?:background|objective|objectives|aim|aims|purpose|rationale)\s*[:.-]\s*)?"
    r"(?:"
    r"to\s+(?:investigate|examine|evaluate|assess|determine|explore|study|clarify|test|analyze|analyse|characterize|elucidate)\b"
    r"|we\s+(?:aimed|sought|set\s+out)\s+to\b"
    r"|(?:this|the\s+present|our)\s+study\s+(?:aimed|sought|was\s+designed|was\s+undertaken)\s+to\b"
    r"|here\s+we\s+(?:investigated|examined|explored|tested|asked)\s+whether\b"
    r"|whether\s+.+\s+remains\s+(?:unclear|unknown|to\s+be\s+determined)\b"
    r")",
    re.IGNORECASE,
)
_STUDY_RESULT_CLAUSE_RE = re.compile(
    r"\b(?:showed\s+that|demonstrated\s+that|revealed\s+that|found\s+that|confirmed\s+that|established\s+that)\b",
    re.IGNORECASE,
)


def is_study_aim_only_sentence(sentence: str) -> bool:
    """Deterministic post-gate: true if sentence states a research aim/question without reporting a result finding."""
    s = (sentence or "").strip()
    if not s:
        return False
    if s.endswith("?"):
        return True
    if _STUDY_AIM_PREFIX_RE.search(s) and not _STUDY_RESULT_CLAUSE_RE.search(s):
        return True
    return False


def _stem_token(tok: str) -> str:
    t = tok.casefold()
    for us, uk in _UK_US_PAIRS:
        if uk in t:
            t = t.replace(uk, us)
    if len(t) >= 6 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) >= 5 and t.endswith("s") and not t.endswith(("sis", "ss", "ous", "itis")):
        return t[:-1]
    return t


def concept_id(name: str) -> str:
    """Normalized biological concept key for DAG node deduplication without conflating distinct events."""
    s = _PAREN_ACRONYM_RE.sub(lambda m: m.group("full"), str(name or ""))
    for g_char, g_word in _GREEK_TO_ASCII:
        if g_char in s:
            s = s.replace(g_char, g_word)
    tokens = [_stem_token(t) for t in re.findall(r"[A-Za-z0-9]+", s)]
    while len(tokens) > 1 and tokens[-1] in _MODIFIER_TAILS:
        tokens.pop()
    return " ".join(tokens) or str(name or "").strip().casefold()


_ECHO_CELL_PREFIX_RE = re.compile(
    r"\b(?:[bt]\s+cells?|[bt]\s+lymphocytes?|cd[0-9]+\+?\s+t\s+cells?|nk\s+cells?)\b",
    re.IGNORECASE,
)
_ECHO_GENERIC_MODIFIERS = frozenset({
    "expression", "overexpression", "underexpression", "upregulation", "downregulation",
    "activation", "overactivation", "hyperactivation", "inactivation", "inhibition", "suppression", "stimulation", "induction",
    "activity", "overactivity", "hyperactivity", "level", "levels", "concentration", "concentrations", "abundance", "content",
    "signaling", "signalling", "pathway", "pathways", "axis", "cascade", "function", "response",
    "mediated", "dependent", "induced", "driven", "regulated", "associated", "related",
    "progression", "development", "severity", "susceptibility", "pathogenesis", "onset",
    "disease", "disorder", "syndrome", "clinical", "chronic", "acute", "active", "sustained",
    "human", "cellular", "cell", "cells", "tissue", "serum", "plasma", "circulating",
    "macrophage", "monocyte", "neutrophil", "lymphocyte", "hepatic", "renal", "peripheral",
})
_PHYSICAL_SUBSTRATE_EVENTS = frozenset({
    "tetramer", "monomer", "dimer", "oligomer", "protofibril", "fibril",
    "dissociation", "misfolding", "misfolded", "aggregation", "cleavage", "proteolysis",
    "internalization", "recycling", "degradation", "ubiquitination", "phosphorylation",
})


def is_endpoint_echo_node(
    node_name: str,
    target_forms: Iterable[str],
    disease_forms: Iterable[str],
    *,
    depth: int = 1,
) -> bool:
    """Pure graph-theoretic cycle/echo guard (0 LLM, 0 hardcoding):
    Blocks intermediate nodes that merely restate `<Target> expression/overexpression/activation/levels`
    (e.g. `BTK -> NF-kB -> B cell BTK overexpression`) or `<Disease> progression/severity/activity`.
    Preserves genuine physical substrate states at Depth 1 (e.g. `TTR tetramer dissociation`).
    """
    sh = shadow_fold(node_name)
    if not sh:
        return True
    if depth >= 2:
        s_fold = re.sub(r"\s+", " ", fold_text(node_name)).strip().casefold()
        for tf in target_forms or ():
            tf_sh = shadow_fold(str(tf))
            tf_toks = [
                t for t in re.findall(r"[a-z0-9]+", tf_sh)
                if len(t) >= 2 and not t.isdigit() and t not in _STOP_AND_WEAK_TOKENS
            ]
            if len(tf_toks) != 1:
                continue
            sym_variants = {tf_toks[0], fold_text(str(tf)).strip().casefold()}
            for sym in sym_variants:
                if not sym:
                    continue
                m_pref = re.match(
                    rf"^{re.escape(sym)}\s*[- ]\s*(?:mediated|dependent|induced)\b(?P<tail>.*)$",
                    s_fold,
                )
                if m_pref:
                    tail = m_pref.group("tail") or ""
                    if not re.search(r"\b(?:receptors?|ligands?|binding|antagonists?|agonists?)\b", tail):
                        return True
    sh_clean = _ECHO_CELL_PREFIX_RE.sub(" ", sh)
    raw_toks = [t for t in re.findall(r"[a-z0-9]+", sh_clean) if t not in _STOP_AND_WEAK_TOKENS]
    if not raw_toks:
        return True
    rem_toks = frozenset(t for t in raw_toks if t not in _ECHO_GENERIC_MODIFIERS)
    if not rem_toks:
        return False

    # 1. Never allow an intermediate node to simply echo the destination disease + generic progression/severity words
    for df in disease_forms or ():
        d_toks = frozenset(
            t for t in re.findall(r"[a-z0-9]+", shadow_fold(str(df)))
            if len(t) >= 3 and t not in _STOP_AND_WEAK_TOKENS and t not in {"disease", "disorder", "syndrome"}
        )
        if d_toks and rem_toks == d_toks:
            return True

    # 2. Block target feedback echo (`Target -> X -> Target overexpression/activation`);
    #    at Depth 1 allow physical conformational/cleavage states (`TTR tetramer dissociation`)
    if depth == 1 and (rem_toks & _PHYSICAL_SUBSTRATE_EVENTS):
        return False
    for tf in target_forms or ():
        t_toks = frozenset(
            t for t in re.findall(r"[a-z0-9]+", shadow_fold(str(tf)))
            if len(t) >= 2 and t not in _STOP_AND_WEAK_TOKENS
        )
        if t_toks and rem_toks == t_toks:
            return True
    return False


_TAUTOLOGY_WRAPPER_WORDS = frozenset({
    "cell", "cells", "lymphocyte", "lymphocytes", "effector", "immune", "immunity",
    "inflammatory", "proinflammatory", "response", "responses", "system", "state",
    "status", "level", "levels", "activity", "function", "functions", "process",
})


def _core_hop_entity_stems(name: str, root_target_atomic: set[str]) -> frozenset[str]:
    sh = shadow_fold(name)
    out: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", sh):
        if (
            len(tok) < 2
            or tok in _STOP_AND_WEAK_TOKENS
            or tok in _GENERIC_PROPOSAL_ACTION_WORDS
            or tok in _TAUTOLOGY_WRAPPER_WORDS
            or tok in root_target_atomic
        ):
            continue
        out.add(_stem_token(tok))
    return frozenset(out)


def is_tautological_hop(
    left_name: str,
    right_name: str,
    target_forms: Iterable[str] = (),
) -> bool:
    """Pure lexical-algebra tautology guard: blocks adjacent hops `A -> B` whose non-generic core entity stems
    are identical (including when one side merely appends the upstream root target symbol, e.g.,
    `Th17 cell effector function activation -> Th17/IL-23 immune activation` under root target `IL23A`).
    """
    if not left_name or not right_name:
        return False
    if concept_id(left_name) == concept_id(right_name):
        return True
    atomic_target: set[str] = set()
    for tf in target_forms or ():
        toks = [t for t in re.findall(r"[a-z0-9]+", shadow_fold(str(tf))) if len(t) >= 2 and t not in _STOP_AND_WEAK_TOKENS]
        if len(toks) == 1:
            atomic_target.add(_stem_token(toks[0]))
            # Also include base cytokine/gene stem if suffixed by subunit letter (e.g. "il23a" -> "il23")
            m_sub = re.fullmatch(r"([a-z]{2,5}[0-9]{1,2})[ab]", toks[0])
            if m_sub:
                atomic_target.add(m_sub.group(1))
    l_stems = _core_hop_entity_stems(left_name, atomic_target)
    r_stems = _core_hop_entity_stems(right_name, atomic_target)
    return bool(l_stems and r_stems and l_stems == r_stems)
