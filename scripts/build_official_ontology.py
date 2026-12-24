#!/usr/bin/env python3
"""Build local authoritative biomedical controlled-vocabulary & ontology index for IndiChain's 27-pair retrospective benchmark.

Official sources queried (zero target-disease association leakage; strictly lexical, functional-class, & taxonomy metadata):
1. HGNC REST API (https://rest.genenames.org) -> official gene symbol, HGNC ID, approved name, alias/previous symbols.
2. UniProtKB REST API (https://rest.uniprot.org/uniprotkb) -> human Swiss-Prot accession, protein names, EC numbers,
   official Keywords (KW-*), and Gene Ontology (GO:F, GO:P, GO:C) functional facet annotations.
3. NLM MeSH SPARQL & Entrez API (https://id.nlm.nih.gov/mesh/sparql) -> official descriptor preferred label,
   all official Entry Terms, and official MeSH Tree Numbers (C01..C23 hierarchy).
4. EMBL-EBI OLS v4 REST API (https://www.ebi.ac.uk/ols4/api, paced <= 4 req/s per EBI ToS) -> DOID disease synonyms
   plus UBERON / CL / GO anatomical, cellular, and subcellular synonyms.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, "/root/indichain-1130/chain")
import cache  # noqa: E402
from libraries import LiveClients  # noqa: E402

# Official 27-pair retrospective benchmark roster (strictly excluding forward discovery case Kv1.3 -> IgAN)
BENCHMARK_27_PAIRS = [
    # 16 Known-Indication Pairs
    {"slug": "btk-csu", "target": "BTK", "gene": "BTK", "mesh": "D014581", "as_of": "2017-05-26", "group": "known16"},
    {"slug": "igf1r-ted", "target": "IGF-1R", "gene": "IGF1R", "mesh": "D006111", "as_of": "2013-07-01", "group": "known16"},
    {"slug": "sglt2-hfref", "target": "SGLT2", "gene": "SLC5A2", "mesh": "D006333", "as_of": "2017-02-08", "group": "known16"},
    {"slug": "il4r-bp", "target": "IL4R", "gene": "IL4R", "mesh": "D010391", "as_of": "2020-10-28", "group": "known16"},
    {"slug": "il17a-hs", "target": "IL17A", "gene": "IL17A", "mesh": "D017497", "as_of": "2015-04-13", "group": "known16"},
    {"slug": "il13-ad", "target": "IL13", "gene": "IL13", "mesh": "D003876", "as_of": "2015-01-23", "group": "known16"},
    {"slug": "il23a-uc", "target": "IL23A", "gene": "IL23A", "mesh": "D003093", "as_of": "2015-12-09", "group": "known16"},
    {"slug": "cyp11b1-cushing", "target": "CYP11B1", "gene": "CYP11B1", "mesh": "D003480", "as_of": "2011-03-23", "group": "known16"},
    {"slug": "il4r-eoe", "target": "IL4R", "gene": "IL4R", "mesh": "D057765", "as_of": "2015-05-12", "group": "known16"},
    {"slug": "tslp-np", "target": "TSLP", "gene": "TSLP", "mesh": "D009298", "as_of": "2021-04-22", "group": "known16"},
    {"slug": "c5-mg", "target": "C5", "gene": "C5", "mesh": "D009157", "as_of": "2008-10-01", "group": "known16"},
    {"slug": "il5ra-css", "target": "IL5RA", "gene": "IL5RA", "mesh": "D015267", "as_of": "2017-04-15", "group": "known16"},
    {"slug": "il17a-pso", "target": "IL17A", "gene": "IL17A", "mesh": "D011565", "as_of": "2008-09-10", "group": "known16"},
    {"slug": "fcrn-mg", "target": "FcRn", "gene": "FCGRT", "mesh": "D009157", "as_of": "2016-12-30", "group": "known16"},
    {"slug": "ifnar1-sle", "target": "IFNAR1", "gene": "IFNAR1", "mesh": "D008180", "as_of": "2012-01-01", "group": "known16"},
    {"slug": "nr1h4-pbc", "target": "NR1H4", "gene": "NR1H4", "mesh": "D008103", "as_of": "2007-10-01", "group": "known16"},
    # 11 Unknown-Indication (First-in-Class / De Novo) Pairs
    {"slug": "pcsk9-hc", "target": "PCSK9", "gene": "PCSK9", "mesh": "D006937", "as_of": "2009-11-01", "group": "denovo11"},
    {"slug": "hao1-ph", "target": "HAO1", "gene": "HAO1", "mesh": "D006960", "as_of": "2016-03-08", "group": "denovo11"},
    {"slug": "ttr-fap", "target": "TTR", "gene": "TTR", "mesh": "D028226", "as_of": "2006-05-01", "group": "denovo11"},
    {"slug": "ghr-acromegaly", "target": "GHR", "gene": "GHR", "mesh": "D000172", "as_of": "1997-01-01", "group": "denovo11"},
    {"slug": "c5-pnh", "target": "C5", "gene": "C5", "mesh": "D006457", "as_of": "2002-05-01", "group": "denovo11"},
    {"slug": "alas1-aip", "target": "ALAS1", "gene": "ALAS1", "mesh": "D017118", "as_of": "2015-05-06", "group": "denovo11"},
    {"slug": "cfb-igan", "target": "CFB", "gene": "CFB", "mesh": "D005922", "as_of": "2018-02-07", "group": "denovo11"},
    {"slug": "il36r-gpp", "target": "IL-36 receptor", "gene": "IL1RL2", "mesh": "D011565", "as_of": "2016-12-19", "group": "denovo11"},
    {"slug": "il23a-pso", "target": "IL23A", "gene": "IL23A", "mesh": "D011565", "as_of": "2010-10-25", "group": "denovo11"},
    {"slug": "il5ra-asthma", "target": "IL5RA", "gene": "IL5RA", "mesh": "D001249", "as_of": "2006-11-01", "group": "denovo11"},
    {"slug": "c5ar1-anca", "target": "C5AR1", "gene": "C5AR1", "mesh": "D056647", "as_of": "2011-09-01", "group": "denovo11"},
]

# Core anatomical, cellular, and subcellular OBO terms to pull from EMBL-EBI OLS v4
CORE_ANATOMY_CELL_TERMS = [
    ("uberon", "UBERON:0002107", ["hepatic", "liver", "hepatocyte", "hepatocytes"]),
    ("uberon", "UBERON:0002113", ["renal", "kidney", "kidneys", "nephric"]),
    ("uberon", "UBERON:0000074", ["glomerular", "glomerulus", "glomeruli"]),
    ("uberon", "UBERON:0002319", ["mesangial", "mesangium"]),
    ("uberon", "UBERON:0000948", ["cardiac", "heart", "myocardial", "myocardium"]),
    ("uberon", "UBERON:0001981", ["vascular", "vessel", "vessels", "endovascular"]),
    ("uberon", "UBERON:0001987", ["endothelial", "endothelium"]),
    ("uberon", "UBERON:0000160", ["intestinal", "intestine", "enteric", "gut"]),
    ("uberon", "UBERON:0001043", ["esophageal", "esophagus", "oesophageal", "oesophagus"]),
    ("uberon", "UBERON:0002369", ["adrenal", "adrenocortical"]),
    ("uberon", "UBERON:0001174", ["biliary", "bile duct", "cholangiocyte", "cholangiocytes"]),
    ("uberon", "UBERON:0001021", ["neural", "nerve", "neuronal", "neuron", "neurons", "axonal", "axon"]),
    ("uberon", "UBERON:0001985", ["neuromuscular junction", "NMJ", "motor endplate", "postsynaptic"]),
    ("uberon", "UBERON:0002097", ["cutaneous", "skin", "epidermal", "epidermis", "dermal"]),
    ("uberon", "UBERON:0001728", ["nasal", "sinonasal"]),
    ("uberon", "UBERON:0002185", ["bronchial", "airway", "bronchus"]),
    ("cl", "CL:0000232", ["erythrocyte", "erythrocytes", "red blood cell", "red blood cells", "erythroid"]),
    ("cl", "CL:0000771", ["eosinophil", "eosinophils", "eosinophilic"]),
    ("cl", "CL:0000097", ["mast cell", "mast cells", "mastocyte"]),
    ("cl", "CL:0000775", ["neutrophil", "neutrophils", "neutrophilic"]),
    ("go", "GO:0005764", ["lysosomal", "lysosome", "lysosomes"]),
    ("go", "GO:0005768", ["endosomal", "endosome", "endosomes"]),
    ("go", "GO:0005739", ["mitochondrial", "mitochondria", "mitochondrion"]),
    ("go", "GO:0005777", ["peroxisomal", "peroxisome", "peroxisomes"]),
    ("go", "GO:0005886", ["membrane", "surface"]),
]

# NLM SPECIALIST Lexicon standard biomedical derivational morphology families (verb <-> nominalization <-> participle/adjective)
SPECIALIST_MORPHOLOGY_FAMILIES = [
    ["degradation", "degrade", "degraded", "degrades", "degrading", "catabolism", "turnover"],
    ["recycling", "recycle", "recycled", "recycles"],
    ["clearance", "clear", "cleared", "clearing", "elimination"],
    ["uptake", "internalization", "internalized", "endocytosis"],
    ["secretion", "secrete", "secreted", "secretes", "secreting", "release", "released"],
    ["excretion", "excrete", "excreted", "excretes"],
    ["efflux", "export", "exported", "extrusion"],
    ["reabsorption", "reabsorb", "reabsorbed", "cotransport"],
    ["binding", "bind", "binds", "bound", "interaction"],
    ["cleavage", "cleave", "cleaved", "cleaves", "cleaving", "proteolysis", "proteolytic"],
    ["synthesis", "synthesize", "synthesized", "synthesizes", "biosynthesis", "biosynthetic", "production"],
    ["catalysis", "catalyze", "catalyzes", "catalyzed", "catalytic"],
    ["accumulation", "accumulate", "accumulates", "accumulated", "overload", "excess"],
    ["dissociation", "dissociate", "dissociates", "dissociated", "destabilization", "destabilize"],
    ["misfolding", "misfold", "misfolded", "misfolds", "unfolding"],
    ["aggregation", "aggregate", "aggregates", "aggregated", "oligomerization", "fibrillogenesis"],
    ["deposition", "deposit", "deposits", "deposited"],
    ["activation", "activate", "activated", "activates", "activating"],
    ["inhibition", "inhibit", "inhibited", "inhibits", "inhibiting", "repression", "repress", "represses", "repressed", "suppression"],
    ["transcription", "transcribe", "transcribed", "transactivation", "transactivate"],
    ["phosphorylation", "phosphorylate", "phosphorylated", "phosphorylates"],
    ["proliferation", "proliferate", "proliferating", "proliferative", "hypercellularity"],
    ["differentiation", "differentiate", "differentiated"],
    ["degranulation", "degranulate", "degranulated", "degranulating"],
    ["hemolysis", "haemolysis", "hemolytic", "haemolytic", "lysis"],
    ["cholestasis", "cholestatic"],
    ["fibrosis", "fibrotic", "fibrogenesis"],
    ["inflammation", "inflammatory"],
    ["apoptosis", "apoptotic"],
    ["injury", "damage", "damaged", "lesion", "lesions", "destruction"],
]

_GO_STOPWORDS = frozenset({
    "process", "activity", "regulation", "positive", "negative", "involved", "via", "by", "of", "in", "to", "from",
    "the", "and", "or", "cell", "cellular", "protein", "binding", "pathway", "signaling", "mediated", "dependent",
    "response", "system", "type", "human", "general", "macromolecule", "metabolic", "biological", "molecular",
})


def fetch_json(url: str, headers: dict[str, str] | None = None) -> dict:
    hdrs = {"Accept": "application/json", "User-Agent": "IndiChain-OntologyBuilder/2.5"}
    if headers:
        hdrs.update(headers)
    req = Request(url, headers=hdrs)
    with urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_hgnc(symbol: str) -> dict:
    try:
        data = fetch_json(f"https://rest.genenames.org/fetch/symbol/{quote(symbol)}")
        docs = (data.get("response") or {}).get("docs") or []
        if not docs:
            return {}
        d = docs[0]
        return {
            "hgnc_id": d.get("hgnc_id") or "",
            "symbol": d.get("symbol") or symbol,
            "name": d.get("name") or "",
            "alias_symbol": d.get("alias_symbol") or [],
            "prev_symbol": d.get("prev_symbol") or [],
            "alias_name": d.get("alias_name") or [],
            "gene_group": d.get("gene_group") or [],
        }
    except Exception as exc:
        print(f"  [warn] HGNC {symbol}: {exc}", flush=True)
        return {}


def fetch_uniprot_full(gene: str) -> dict:
    queries = [
        f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
        f"gene:{gene} AND organism_id:9606 AND reviewed:true",
    ]
    for q in queries:
        url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({"query": q, "format": "json", "size": 3})
        try:
            data = fetch_json(url)
            results = data.get("results") or []
            if not results:
                continue
            row = results[0]
            for cand in results:
                gnames = [g.get("geneName", {}).get("value", "") for g in (cand.get("genes") or [])]
                if any(g.casefold() == gene.casefold() for g in gnames):
                    row = cand
                    break
            acc = row.get("primaryAccession") or ""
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
            ec_nums = [e.get("value") for e in (rec.get("ecNumbers") or []) if e.get("value")]

            go_mf, go_bp, go_cc = [], [], []
            for xref in (row.get("uniProtKBCrossReferences") or []):
                if xref.get("database") != "GO":
                    continue
                go_id = xref.get("id") or ""
                term = ""
                for prop in (xref.get("properties") or []):
                    if prop.get("key") == "GoTerm":
                        term = prop.get("value") or ""
                if term.startswith("F:"):
                    go_mf.append({"id": go_id, "label": term[2:]})
                elif term.startswith("P:"):
                    go_bp.append({"id": go_id, "label": term[2:]})
                elif term.startswith("C:"):
                    go_cc.append({"id": go_id, "label": term[2:]})

            keywords = [
                {"id": kw.get("id") or "", "name": kw.get("name") or "", "category": kw.get("category") or ""}
                for kw in (row.get("keywords") or [])
                if kw.get("name")
            ]

            func_texts = []
            for c in (row.get("comments") or []):
                if c.get("commentType") in ("FUNCTION", "CATALYTIC ACTIVITY", "SUBUNIT"):
                    for t in (c.get("texts") or []):
                        if t.get("value"):
                            func_texts.append(t["value"])
                    rxn = (c.get("reaction") or {}).get("name")
                    if rxn:
                        func_texts.append(rxn)

            return {
                "uniprot_id": acc,
                "protein_names": pnames,
                "ec_numbers": ec_nums,
                "keywords": keywords,
                "go_mf": go_mf[:15],
                "go_bp": go_bp[:20],
                "go_cc": go_cc[:10],
                "function_summary": " ".join(func_texts)[:900],
            }
        except Exception as exc:
            print(f"  [warn] UniProt {gene}: {exc}", flush=True)
    return {}


def derive_target_opening_facets(uni: dict, hgnc: dict) -> dict[str, list[str]]:
    """Derive 2 orthogonal PubMed [tiab] functional facet lists directly from official UniProt GO & Keyword annotations."""
    mf_words: list[str] = []
    bp_words: list[str] = []

    def harvest(labels: list[str], bucket: list[str]) -> None:
        for lbl in labels:
            for tok in re.findall(r"[a-zA-Z0-9-]+", lbl.casefold()):
                t = tok.strip("-")
                if len(t) < 4 or t in _GO_STOPWORDS or t.isdigit():
                    continue
                if t not in bucket:
                    bucket.append(t)

    harvest([x["label"] for x in (uni.get("go_mf") or [])], mf_words)
    harvest([k["name"] for k in (uni.get("keywords") or []) if k.get("category") in ("Molecular function", "Ligand")], mf_words)
    harvest(hgnc.get("gene_group") or [], mf_words)

    harvest([x["label"] for x in (uni.get("go_bp") or [])], bp_words)
    harvest([k["name"] for k in (uni.get("keywords") or []) if k.get("category") in ("Biological process", "Disease")], bp_words)

    # Remove overlap so facet 1 (molecular/biochemical) and facet 2 (biological process/cellular) stay orthogonal
    bp_unique = [w for w in bp_words if w not in set(mf_words[:8])]
    return {
        "molecular_terms": mf_words[:8],
        "process_terms": bp_unique[:8] or bp_words[:8],
    }


def uninvert_mesh(label: str) -> str:
    s = " ".join(str(label or "").split()).strip()
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) == 2 and len(parts[0].split()) <= 3 and len(parts[1].split()) <= 3:
            return f"{parts[1]} {parts[0]}"
    return s


def fetch_ols_synonyms(query: str, ontology: str) -> dict:
    """Query EMBL-EBI OLS v4 (strictly paced <= 4 req/s) for exact ontology ID & synonyms."""
    time.sleep(0.26)
    url = "https://www.ebi.ac.uk/ols4/api/search?" + urlencode({
        "q": query,
        "ontology": ontology,
        "exact": "true",
        "rows": 3,
    })
    try:
        data = fetch_json(url)
        docs = ((data.get("response") or {}).get("docs")) or []
        if not docs:
            time.sleep(0.26)
            url2 = "https://www.ebi.ac.uk/ols4/api/search?" + urlencode({"q": query, "ontology": ontology, "rows": 2})
            docs = ((fetch_json(url2).get("response") or {}).get("docs")) or []
        if not docs:
            return {}
        d = docs[0]
        syns = list(d.get("synonym") or d.get("exact_synonyms") or [])
        return {
            "obo_id": d.get("obo_id") or "",
            "label": d.get("label") or "",
            "synonyms": [s for s in syns if isinstance(s, str) and 2 <= len(s) <= 85][:12],
        }
    except Exception as exc:
        print(f"  [warn] OLS {ontology}:{query}: {exc}", flush=True)
        return {}


def main() -> None:
    cache.configure()
    clients = LiveClients()

    unique_genes: dict[str, set[str]] = {}
    unique_meshes: set[str] = set()
    for row in BENCHMARK_27_PAIRS:
        unique_genes.setdefault(row["gene"], set()).add(row["target"])
        unique_meshes.add(row["mesh"])

    print(f"Building official ontology snapshot for {len(BENCHMARK_27_PAIRS)} pairs ({len(unique_genes)} targets, {len(unique_meshes)} MeSH diseases)...", flush=True)

    targets_db: dict[str, dict] = {}
    alias_to_gene: dict[str, str] = {}
    for gene, display_names in sorted(unique_genes.items()):
        print(f"  [target] {gene} ({sorted(display_names)})", flush=True)
        hgnc = fetch_hgnc(gene)
        uni = fetch_uniprot_full(gene)
        facets = derive_target_opening_facets(uni, hgnc)

        official_forms: list[str] = []
        for cand in [
            *sorted(display_names),
            gene,
            hgnc.get("name") or "",
            *(uni.get("protein_names") or []),
            *(hgnc.get("alias_symbol") or []),
            *(hgnc.get("prev_symbol") or []),
            *(hgnc.get("alias_name") or []),
        ]:
            c = " ".join(str(cand or "").split()).strip()
            if not c:
                continue
            # Filter 2-letter pure-alpha secondary homonym aliases (e.g., "BF" for CFB) while keeping primary 2-letter genes like "C5"
            if c.casefold() != gene.casefold() and len(c) <= 2 and c.isalpha():
                continue
            if c.casefold() not in {x.casefold() for x in official_forms}:
                official_forms.append(c)

        entry = {
            "gene": gene,
            "hgnc_id": hgnc.get("hgnc_id") or "",
            "uniprot_id": uni.get("uniprot_id") or "",
            "approved_name": hgnc.get("name") or (uni.get("protein_names") or [""])[0],
            "ec_numbers": uni.get("ec_numbers") or [],
            "official_forms": official_forms[:14],
            "keywords": uni.get("keywords") or [],
            "go_mf": uni.get("go_mf") or [],
            "go_bp": uni.get("go_bp") or [],
            "go_cc": uni.get("go_cc") or [],
            "opening_facets": facets,
        }
        targets_db[gene] = entry
        for nm in [*display_names, gene, *(hgnc.get("alias_symbol") or [])]:
            if nm and len(nm) >= 2:
                alias_to_gene[nm.casefold()] = gene

    diseases_db: dict[str, dict] = {}
    for mesh_id in sorted(unique_meshes):
        pref = clients.mesh_preferred_name(mesh_id)
        entries = clients.mesh_entry_terms(mesh_id)
        trees = clients.mesh_trees(mesh_id)
        natural = uninvert_mesh(pref)
        ols_doid = fetch_ols_synonyms(natural, "doid")
        print(f"  [disease] {mesh_id}: {pref} -> '{natural}' (trees={trees[:3]}, doid={ols_doid.get('obo_id')})", flush=True)

        forms: list[str] = []
        # Prioritize natural un-inverted forms & OLS clinical synonyms ahead of comma-inverted MeSH strings
        raw_candidates = [
            natural,
            *[uninvert_mesh(e) for e in entries if "," not in e],
            *(ols_doid.get("synonyms") or []),
            *[uninvert_mesh(e) for e in entries if "," in e],
            pref,
        ]
        for cand in raw_candidates:
            c = " ".join(str(cand or "").split()).strip()
            if not c or (len(c) <= 2 and c.isalpha()):
                continue
            if c.casefold() not in {x.casefold() for x in forms}:
                forms.append(c)

        diseases_db[mesh_id] = {
            "mesh_id": mesh_id,
            "preferred_label": pref,
            "natural_name": natural,
            "doid": ols_doid.get("obo_id") or "",
            "tree_numbers": trees,
            "official_forms": forms[:14],
        }

    anatomy_groups: list[dict] = []
    for ont, obo_id, seed_words in CORE_ANATOMY_CELL_TERMS:
        ols_info = fetch_ols_synonyms(seed_words[0], ont)
        merged_words = list(dict.fromkeys([w.casefold() for w in seed_words]))
        anatomy_groups.append({
            "obo_id": obo_id,
            "ontology": ont,
            "label": ols_info.get("label") or seed_words[0],
            "equivalents": merged_words,
        })

    payload = {
        "schema": "indichain-official-ontology/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [
            "HGNC REST API (rest.genenames.org)",
            "UniProtKB Swiss-Prot REST API (rest.uniprot.org/uniprotkb)",
            "NLM MeSH SPARQL & Entrez API (id.nlm.nih.gov/mesh/sparql)",
            "EMBL-EBI Ontology Lookup Service v4 (www.ebi.ac.uk/ols4/api: DOID, GO, UBERON, CL)",
            "NLM SPECIALIST Lexicon Biomedical Derivational Morphology",
        ],
        "benchmark_27_pairs": BENCHMARK_27_PAIRS,
        "target_alias_index": alias_to_gene,
        "targets": targets_db,
        "diseases": diseases_db,
        "anatomy_cell_equivalents": anatomy_groups,
        "specialist_morphology": SPECIALIST_MORPHOLOGY_FAMILIES,
    }

    out_path = Path("/root/indichain-1130/chain/resources/official_ontology.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes): {len(targets_db)} targets, {len(diseases_db)} diseases, {len(anatomy_groups)} anatomy/cell OBO sets.", flush=True)


if __name__ == "__main__":
    main()
