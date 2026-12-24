"""Public library calls and paper helpers. Tests inject fakes; this file does not query on import."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from http.client import IncompleteRead, RemoteDisconnected
from io import BytesIO
import json
import os
from pathlib import Path
import re
import ssl
from threading import Lock as _NcbiLock
import time
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

try:
    import certifi
    # ponytail: Windows default CA store fails HTTPS (expired chain path); certifi verifies
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

_STDLIB_URLOPEN = urlopen
try:
    import urllib3 as _urllib3
    _KEEPALIVE_POOL = _urllib3.PoolManager(
        num_pools=16,
        maxsize=24,
        retries=False,
        cert_reqs="CERT_REQUIRED",
        ca_certs=os.environ.get("SSL_CERT_FILE") or None,
    )
except Exception:
    _KEEPALIVE_POOL = None


@dataclass
class Paper:
    paper_id: str
    title: str
    text: str
    published: date | None
    source: str
    doi: str = ""
    pmid: str = ""
    bohrium_id: str = ""
    reject_log: list[dict] | None = None
    date_provenance: dict | None = None
    source_date: dict = field(default_factory=dict)
    journal: str = ""
    pub_type: str = ""
    study_level: str = ""

    def log_reject(self, stage: str, reason: str, detail: dict | None = None) -> None:
        if self.reject_log is None:
            return
        self.reject_log.append({"stage": stage, "reason": reason, "paper_id": self.paper_id,
                                "title": self.title, "doi": self.doi, "pmid": self.pmid,
                                "date": self.published.isoformat() if self.published else "",
                                **(detail or {})})


def classify_pub_type(raw_types: Iterable[str]) -> str:
    """Objective publication genre derived strictly from NLM / Europe PMC bibliographic metadata."""
    joined = " | ".join(str(t or "").casefold() for t in raw_types if t)
    if any(k in joined for k in ("clinical trial", "randomized controlled trial", "controlled clinical trial")):
        return "Clinical Trial"
    if any(k in joined for k in ("observational study", "multicenter study", "case reports", "clinical study")):
        return "Clinical Study"
    if any(k in joined for k in ("meta-analysis", "systematic review")):
        return "Meta-Analysis"
    if any(k in joined for k in ("review", "practice guideline", "guideline")):
        return "Review"
    return "Original Research"


def classify_study_level(mesh_terms: Iterable[str], pub_type: str, title: str = "", text: str = "") -> str:
    """Objective experimental system / species tier from official PubMed MeSH headings + abstract indicators."""
    if pub_type in ("Clinical Trial", "Clinical Study", "Meta-Analysis"):
        return "Human/Clinical"
    m_low = {str(m or "").strip().casefold() for m in mesh_terms if m}
    blob = f"{title} {text}".casefold()

    has_human_mesh = "humans" in m_low
    has_animal_mesh = bool(m_low & {"animals", "mice", "rats", "disease models, animal", "rabbits", "dogs", "swine", "primates"})
    has_cell_mesh = bool(m_low & {"cells, cultured", "cell line", "cell line, tumor", "hek293 cells", "jurkat cells", "hela cells"})

    has_human_kw = any(k in blob for k in ("patients with", "patient cohort", "biopsy specimens", "renal biopsy", "clinical trial", "serum samples from patients", "healthy controls"))
    has_animal_kw = any(k in blob for k in ("in vivo", "mouse model", "murine model", "rat model", "knockout mice", "transgenic mice", "c57bl/6", "balb/c", "ddY mice"))
    has_cell_kw = any(k in blob for k in ("in vitro", "cultured cells", "cell line", "transfected", "hek293", "jurkat", "hela", "primary human", "pbmc"))

    if (has_human_mesh and has_human_kw) or (has_human_kw and not has_animal_mesh and not has_animal_kw):
        return "Human/Clinical"
    if has_human_mesh and has_animal_mesh:
        return "Human + Animal"
    if has_animal_mesh or has_animal_kw:
        return "Animal In Vivo"
    if has_cell_mesh or has_cell_kw:
        return "In Vitro Cell"
    if has_human_mesh:
        return "Human Sample"
    return "Mechanistic"


def take_qualified(
    ranked: Iterable[Paper],
    *,
    as_of: date | None,
    keep: int = 50,
    can_page: bool = True,
    fetch_cap: int = 100,
    side: str = "",
    resolver=None,
    audit: dict | None = None,
) -> list[Paper] | tuple[list[Paper], dict]:
    from date_resolver import DateResolver
    resolver = resolver or DateResolver()
    kept: list[Paper] = []
    fetched = 0
    report = {"side": side, "date_policy": "day-level-before-as-of",
              "as_of": as_of.isoformat() if as_of else None,
              "rows_processed": 0, "total_retrieved": audit.get("total_retrieved", 0) if audit else 0,
              "completed_papers": [], "rejected_papers": []}
    index = len(resolver.events)
    for paper in ranked:
        fetched += 1
        if not can_page and fetched > fetch_cap:
            break
        report["rows_processed"] += 1
        if not resolver.qualify(paper, as_of):
            report["rejected_papers"].extend(resolver.events[index:])
            index = len(resolver.events)
            continue
        index = len(resolver.events)
        if paper.date_provenance:
            report["completed_papers"].append({"title": paper.title, "date_provenance": paper.date_provenance})
        kept.append(paper)
        if len(kept) >= keep:
            break
    report["not_evaluated_due_to_fetch_cap"] = max(0, fetched - report["rows_processed"])
    if audit is not None:
        audit.update(report)
    return (kept, report) if side else kept


def paper_payload(paper: Paper) -> dict:
    """Bibliographic identity and its source trail survive every replay."""
    out = {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "text": paper.text,
        "published": paper.published.isoformat() if paper.published else None,
        "source": paper.source,
        "doi": paper.doi,
        "pmid": paper.pmid,
        "bohrium_id": paper.bohrium_id,
        "date_provenance": paper.date_provenance,
        "source_date": paper.source_date,
    }
    if paper.journal:
        out["journal"] = paper.journal
    if paper.pub_type:
        out["pub_type"] = paper.pub_type
    if paper.study_level:
        out["study_level"] = paper.study_level
    return out


def paper_from_payload(row: dict) -> Paper:
    """Read the new fields without inventing metadata absent from legacy saves."""
    published = str(row.get("published") or "").strip()
    provenance = row.get("date_provenance")
    source_date = row.get("source_date")
    return Paper(
        paper_id=str(row.get("paper_id") or ""),
        title=str(row.get("title") or ""),
        text=str(row.get("text") or ""),
        published=date.fromisoformat(published) if published else None,
        source=str(row.get("source") or ""),
        doi=str(row.get("doi") or ""),
        pmid=str(row.get("pmid") or ""),
        bohrium_id=str(row.get("bohrium_id") or ""),
        date_provenance=dict(provenance) if isinstance(provenance, dict) else None,
        source_date=dict(source_date) if isinstance(source_date, dict) else {},
        journal=str(row.get("journal") or ""),
        pub_type=str(row.get("pub_type") or ""),
        study_level=str(row.get("study_level") or ""),
    )


def merge_by_id(groups: list[list[Paper]]) -> list[Paper]:
    by_id: dict[str, Paper] = {}
    for group in groups:
        for paper in group:
            by_id.setdefault(paper.paper_id, paper)
    return list(by_id.values())


_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def publication_day(value: object) -> date | None:
    """Year, month, and day. A bare year or a month range is not a day."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    slash = text.replace("/", "-")
    if len(slash) >= 10 and slash[4] == "-" and slash[7] == "-":
        try:
            return date(int(slash[0:4]), int(slash[5:7]), int(slash[8:10]))
        except ValueError:
            return None
    parts = text.replace(",", " ").split()
    if len(parts) < 3 or not parts[0][:4].isdigit():
        return None
    month = _MONTHS.get(parts[1][:3].casefold())
    day_text = ""
    for char in parts[2]:
        if not char.isdigit():
            break
        day_text += char
    if not month or not day_text:
        return None
    try:
        return date(int(parts[0][:4]), month, int(day_text))
    except ValueError:
        return None


def _parse_day(value: object) -> date | None:
    """Accept a source's day, not a year padded with 1 January."""
    if isinstance(value, str) and value.strip().isdigit() and len(value.strip()) == 4:
        return None
    return publication_day(value)


def resolve_ncbi_api_key() -> str:
    key = (os.environ.get("NCBI_API_KEY") or "").strip().strip('"').strip("'")
    if key:
        return key
    for cand in (Path.home() / ".env", Path.home() / "env.txt", Path(".env")):
        try:
            if not cand.is_file():
                continue
            for line in cand.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("export "):
                    s = s[7:].strip()
                if s.startswith("NCBI_API_KEY="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
        except Exception:
            continue
    return ""


_NCBI_WIRE_LOCK = _NcbiLock()
_NCBI_NEXT_TS = 0.0


def _pace_ncbi_wire(url: str) -> None:
    if "eutils.ncbi.nlm.nih.gov/" not in url:
        return
    global _NCBI_NEXT_TS
    env_iv = (os.environ.get("INDICHAIN_NCBI_INTERVAL") or "").strip()
    interval = float(env_iv) if env_iv else (0.115 if resolve_ncbi_api_key() else 0.36)
    with _NCBI_WIRE_LOCK:
        now = time.monotonic()
        if now < _NCBI_NEXT_TS:
            time.sleep(_NCBI_NEXT_TS - now)
            now = time.monotonic()
        _NCBI_NEXT_TS = now + interval


def _inject_ncbi_wire_key(url: str) -> str:
    if "eutils.ncbi.nlm.nih.gov/entrez/eutils/" not in url or "api_key=" in url:
        return url
    key = resolve_ncbi_api_key()
    if not key:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}api_key={quote(key, safe='')}"


def _is_valid_wire_body(url: str, body: bytes) -> bool:
    """Schema & integrity gate before SQLite cache write: never persist truncated XML/JSON or API error payloads."""
    if not body:
        return False
    lead = body.lstrip()
    u_low = url.lower()
    if "retmode=xml" in u_low or ("eutils.ncbi.nlm.nih.gov" in u_low and lead.startswith(b"<")):
        try:
            root = ElementTree.fromstring(body)
            if root.tag.lower() == "html":
                return False
        except ElementTree.ParseError:
            return False
        return True
    if "retmode=json" in u_low or "format=json" in u_low or "open.bohrium.com" in u_low or lead.startswith((b"{", b"[")):
        try:
            obj = json.loads(body.decode("utf-8"))
        except Exception:
            return False
        if isinstance(obj, dict):
            es = obj.get("esearchresult")
            if isinstance(es, dict) and es.get("ERROR"):
                return False
            if "eutils.ncbi.nlm.nih.gov" in u_low and obj.get("error"):
                return False
        return True
    return True


def _http_body(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
    max_attempts: int = 6,
) -> bytes:
    # Every outbound call in this package goes through here: MeSH, UniProt,
    # PubMed, Europe PMC, Bohrium and the model gateway. A hit returns the exact
    # bytes the network returned the first time, so parsing and judgement below
    # are unchanged. The cache is never allowed to fail the run.
    from cache import cached_body, store_body

    hit = cached_body(url, data)
    if hit is not None and _is_valid_wire_body(url, hit):
        return hit
    wire_url = _inject_ncbi_wire_key(url)
    req_headers = headers or {"User-Agent": "Indicator3"}
    req = Request(wire_url, data=data, headers=req_headers)
    last: Exception | None = None
    for attempt in range(max(1, max_attempts)):
        try:
            _pace_ncbi_wire(wire_url)
            if urlopen is _STDLIB_URLOPEN and _KEEPALIVE_POOL is not None:
                method = "POST" if data is not None else "GET"
                try:
                    u_resp = _KEEPALIVE_POOL.request(
                        method,
                        wire_url,
                        body=data,
                        headers=req_headers,
                        timeout=_urllib3.Timeout(connect=min(10.0, float(timeout)), read=float(timeout)),
                    )
                except Exception as u_exc:
                    raise URLError(str(u_exc)) from u_exc
                if u_resp.status >= 400:
                    raise HTTPError(wire_url, int(u_resp.status), f"HTTP {u_resp.status}", u_resp.headers, BytesIO(u_resp.data or b""))
                body = bytes(u_resp.data or b"")
            else:
                with urlopen(req, timeout=timeout) as resp:
                    body = resp.read()
            if _is_valid_wire_body(url, body):
                store_body(url, data, body)
            return body
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            last = exc
        except (
            URLError,
            TimeoutError,
            ConnectionResetError,
            RemoteDisconnected,
            IncompleteRead,
            ssl.SSLError,
        ) as exc:
            last = exc
        time.sleep(min(5 * (2 ** attempt), 60))
    assert last is not None
    raise last


def _http_json(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
    max_attempts: int = 6,
) -> object:
    return json.loads(_http_body(url, data=data, headers=headers, timeout=timeout, max_attempts=max_attempts).decode("utf-8"))


def epmc_search_params(query: str, *, as_of: date | None, page: int) -> dict[str, object]:
    q = query
    if as_of is not None:
        q = f"({query}) AND FIRST_PDATE:[* TO {as_of.isoformat()}]"
    return {"query": q, "format": "json", "pageSize": 50, "page": page}


def disease_review_query(name: str, source: str, mesh_id: str = "") -> str:
    name = name.strip()
    mesh_id = (mesh_id or "").strip()
    if source == "pubmed":
        if mesh_id:
            return f'"{name}"[Majr] AND review[pt]'
        return f"({name}) AND review[pt]"
    if source == "epmc":
        key = mesh_id or name
        return f'({key}) AND PUB_TYPE:"Review"'
    return name


def mesh_terms_query(mesh_id: str) -> str:
    """Labels of the preferred concept. Some records use term, others only preferredTerm."""
    uri = f"http://id.nlm.nih.gov/mesh/{mesh_id}"
    return (
        "PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT DISTINCT ?label WHERE {\n"
        f"  <{uri}> meshv:preferredConcept ?c .\n"
        "  {\n"
        "    ?c meshv:term ?t .\n"
        "    { ?t meshv:prefLabel ?label } UNION { ?t meshv:altLabel ?label }\n"
        "  }\n"
        "  UNION {\n"
        "    ?c meshv:preferredTerm ?t .\n"
        "    { ?t meshv:prefLabel ?label } UNION { ?t meshv:altLabel ?label }\n"
        "  }\n"
        "  UNION { ?c rdfs:label ?label }\n"
        "}"
    )


def mesh_term_labels(payload: object) -> list[str]:
    rows = ((payload or {}).get("results") or {}).get("bindings") or []
    out = []
    seen = set()
    for row in rows:
        val = str((row.get("label") or {}).get("value") or "").strip()
        key = val.casefold()
        if val and key not in seen:
            seen.add(key)
            out.append(val)
    return out


MESH_SPARQL = "https://id.nlm.nih.gov/mesh/sparql"


def mesh_preferred_query(mesh_id: str) -> str:
    return (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        f"SELECT ?label WHERE {{ <http://id.nlm.nih.gov/mesh/{mesh_id}> rdfs:label ?label }}"
    )


def mesh_label(payload: object) -> str:
    rows = ((payload or {}).get("results") or {}).get("bindings") or []
    for row in rows:
        val = str((row.get("label") or {}).get("value") or "").strip()
        if val:
            return val
    return ""


def mesh_tree_query(mesh_id: str) -> str:
    return (
        "PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>\n"
        "SELECT ?tree WHERE {\n"
        f"  <http://id.nlm.nih.gov/mesh/{mesh_id}> meshv:treeNumber ?tree .\n"
        "}"
    )


def mesh_tree_numbers(payload: object) -> list[str]:
    rows = ((payload or {}).get("results") or {}).get("bindings") or []
    out = []
    seen = set()
    for row in rows:
        token = str((row.get("tree") or {}).get("value") or "").strip().split("/")[-1]
        if token and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def uniprot_one(results: object) -> dict | None:
    """One reviewed entry. Zero or several entries are not a protein."""
    rows = results if isinstance(results, list) else []
    if len(rows) != 1 or not isinstance(rows[0], dict):
        return None
    return rows[0]


def mesh_uid(payload: object) -> str:
    """One MeSH hit. Zero or several hits are not a concept."""
    result = (payload if isinstance(payload, dict) else {}).get("esearchresult") or {}
    ids = result.get("idlist") or []
    if str(result.get("count") or "") != "1" or len(ids) != 1:
        return ""
    return str(ids[0])


def mesh_summary_record(row: object) -> dict:
    if not isinstance(row, dict):
        return {}
    ui = str(row.get("ds_meshui") or "").strip()
    raw = row.get("ds_meshterms") or []
    if isinstance(raw, str):
        raw = [raw]
    forms = []
    seen = set()
    for term in raw:
        text = " ".join(str(term).split())
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            forms.append(text)
    if not ui:
        return {}
    return {"mesh": ui, "forms": forms}


def bohrium_cite_id(item: dict) -> str:
    """Identifier written for a Bohrium paper. A DOI is the report id; otherwise the number Bohrium sent."""
    doi = str(item.get("doi") or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.I).strip()
    if doi.lower().startswith("10."):
        return doi
    return str(item.get("pmid") or item.get("paperId") or item.get("id") or "")


def bohrium_records(payload: object) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data", payload)
    if isinstance(data, list):
        raw = data
    elif isinstance(data, dict):
        raw = data.get("list") or data.get("records") or data.get("papers") or []
    else:
        raw = []
    return [item for item in raw if isinstance(item, dict)]


def uniprot_aliases(row: dict, query_name: str) -> list[str]:
    genes = []
    for gene in row.get("genes") or []:
        primary = gene.get("geneName", {}).get("value")
        if primary:
            genes.append(primary)
        for syn in gene.get("synonyms") or []:
            if syn.get("value"):
                genes.append(syn["value"])
    desc = row.get("proteinDescription") or {}
    rec = (desc.get("recommendedName") or {}).get("fullName", {}).get("value")
    extra = []
    for alt in desc.get("alternativeNames") or []:
        full = (alt.get("fullName") or {}).get("value")
        if full:
            extra.append(full)
        for short in alt.get("shortNames") or []:
            if short.get("value"):
                extra.append(short["value"])
    return list(dict.fromkeys(n for n in [*genes, rec or "", *extra] if n))


def summary_doi(row: dict) -> str:
    for item in row.get("articleids") or []:
        if str(item.get("idtype") or "").casefold() == "doi" and item.get("value"):
            return str(item["value"])
    loc = str(row.get("elocationid") or "")
    if loc.lower().startswith("doi:"):
        return loc.split(":", 1)[1].strip()
    return ""


class LiveClients:
    """Required public entries. Bohrium needs BOHRIUM_API_KEY."""

    def uniprot(self, name: str) -> dict:
        queries = (
            f"gene_exact:{name} AND organism_id:9606 AND reviewed:true",
            f"gene:{name} AND organism_id:9606 AND reviewed:true",
            f'protein_name:"{name}" AND organism_id:9606 AND reviewed:true',
            f"gene:{name} AND organism_id:9606",
        )
        if re.fullmatch(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})", name):
            queries = (f"accession:{name}",) + queries
        row = None
        for query in queries:
            q = urlencode({"query": query, "format": "json", "size": 2})
            payload = _http_json(f"https://rest.uniprot.org/uniprotkb/search?{q}", timeout=20, max_attempts=3)
            results = payload.get("results") or []
            row = uniprot_one(results)
            if row is None and isinstance(results, list) and len(results) > 1:
                exact_primary = [
                    r for r in results
                    if isinstance(r, dict)
                    and any(
                        str((g.get("geneName") or {}).get("value") or "").casefold() == name.casefold()
                        for g in (r.get("genes") or [])
                    )
                ]
                row = uniprot_one(exact_primary)
            if row is not None:
                break
        if row is None:
            raise RuntimeError(f"UniProt returned no human gene for {name!r}")
        acc = row["primaryAccession"]
        aliases = uniprot_aliases(row, name)
        genes = [g.get("geneName", {}).get("value", "") for g in row.get("genes") or [] if g.get("geneName")]
        return {
            "name": genes[0] if genes else name,
            "uniprot_id": acc,
            "aliases": aliases,
        }

    def _with_reject_log(self, paper: Paper) -> Paper:
        if hasattr(self, "reject_log"):
            paper.reject_log = self.reject_log
        return paper

    def search_papers(
        self, query: str, *, as_of: date | None = None, source: str | None = None, keep: int = 50, strict: bool = False
    ) -> list[Paper]:
        try:
            if source == "pubmed":
                return self._pubmed(query, as_of, keep=keep, strict=strict)
            if source == "epmc":
                return self._epmc(query, as_of, keep=keep)
            if source == "bohrium":
                return self._bohrium(query, as_of, keep=keep)
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            if strict:
                raise
            return []
        raise ValueError(source)

    def pubmed_hit_count(self, query: str, as_of: date | None = None) -> int:
        """Fast cached PubMed document count (`retmax=1`) for background generality & co-occurrence affinity."""
        if not query:
            return 0
        params: dict[str, object] = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": 1,
        }
        if as_of is not None:
            params["datetype"] = "pdat"
            params["mindate"] = "1800/01/01"
            params["maxdate"] = as_of.strftime("%Y/%m/%d")
        try:
            payload = _http_json(
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{urlencode(params)}",
                timeout=15,
                max_attempts=3,
            )
            cnt = ((payload if isinstance(payload, dict) else {}).get("esearchresult") or {}).get("count")
            return int(str(cnt or "0"))
        except Exception:
            return 0

    def last_pubmed_count(self, query: str, as_of: date | None) -> int | None:
        counts = getattr(self, "_pubmed_counts", None)
        if not isinstance(counts, dict):
            return None
        return counts.get((query, as_of.isoformat() if as_of else ""))

    def _pubmed(self, query: str, as_of: date | None, *, keep: int = 50, strict: bool = False) -> list[Paper]:
        papers: list[Paper] = []
        retstart = 0
        page_size = min(max(keep, 20), 60)
        if not hasattr(self, "_pubmed_counts"):
            self._pubmed_counts = {}
        while len(papers) < keep:
            params = {
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "sort": "relevance",
                "retmax": page_size,
                "retstart": retstart,
            }
            if as_of is not None:
                params["datetype"] = "pdat"
                params["mindate"] = "1800/01/01"
                params["maxdate"] = as_of.strftime("%Y/%m/%d")
            try:
                search = _http_json(
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{urlencode(params)}",
                    timeout=20,
                    max_attempts=3,
                )
                es_res = search.get("esearchresult") or {}
                if retstart == 0:
                    try:
                        self._pubmed_counts[(query, as_of.isoformat() if as_of else "")] = int(str(es_res.get("count") or "0"))
                    except ValueError:
                        pass
                ids = es_res.get("idlist") or []
                if not ids:
                    break
                with ThreadPoolExecutor(max_workers=2) as sub_pool:
                    f_sum = sub_pool.submit(
                        _http_json,
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                        + urlencode({"db": "pubmed", "retmode": "json", "id": ",".join(ids)}),
                        timeout=20,
                        max_attempts=3,
                    )
                    f_rec = sub_pool.submit(self._pubmed_fetch_records, ids)
                    summary = f_sum.result()
                    abstracts, xml_meta = f_rec.result()
                result = summary.get("result") or {}
            except HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise
                if strict:
                    raise
                break
            page: list[Paper] = []
            for pmid in ids:
                row = result.get(pmid) or {}
                published = (
                    publication_day(row.get("sortpubdate"))
                    or publication_day(row.get("epubdate"))
                    or publication_day(row.get("pubdate"))
                )
                title = str(row.get("title") or pmid)
                text = abstracts.get(pmid) or ""
                x_info = xml_meta.get(pmid) or {}
                journal = str(row.get("source") or x_info.get("journal") or "").strip()
                raw_pts = [*(row.get("pubtype") or []), *(x_info.get("pubtypes") or [])]
                ptype = classify_pub_type(raw_pts)
                slevel = classify_study_level(x_info.get("mesh") or (), ptype, title, text)
                page.append(
                    Paper(
                        pmid,
                        title,
                        text,
                        published,
                        "pubmed",
                        summary_doi(row),
                        pmid,
                        journal=journal,
                        pub_type=ptype,
                        study_level=slevel,
                    )
                )
            extra = take_qualified(page, as_of=as_of, keep=keep - len(papers), can_page=True)
            papers.extend(extra)
            if len(ids) < page_size or (retstart == 0 and len(papers) >= max(5, int(keep * 0.75))) or retstart >= page_size:
                break
            retstart += page_size
        return papers[:keep]

    def _pubmed_fetch_records(self, ids: list[str]) -> tuple[dict[str, str], dict[str, dict]]:
        if not ids:
            return {}, {}
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urlencode(
            {"db": "pubmed", "rettype": "abstract", "retmode": "xml", "id": ",".join(ids)}
        )
        try:
            raw = _http_body(url, headers={"User-Agent": "Indicator3"}, timeout=25, max_attempts=3)
        except HTTPError as exc:
            if exc.code != 400:
                raise
            return {}, {}
        try:
            root = ElementTree.fromstring(raw)
        except ElementTree.ParseError:
            return {}, {}
        out_abs: dict[str, str] = {}
        out_meta: dict[str, dict] = {}
        for article in root.findall(".//PubmedArticle"):
            pmid_el = article.find(".//PMID")
            if pmid_el is None or not pmid_el.text:
                continue
            pid = pmid_el.text.strip()
            parts = ["".join(el.itertext()).strip() for el in article.findall(".//AbstractText")]
            if any(parts):
                out_abs[pid] = " ".join(p for p in parts if p)
            j_el = (
                article.find(".//Journal/ISOAbbreviation")
                or article.find(".//MedlineJournalInfo/MedlineTA")
                or article.find(".//Journal/Title")
            )
            pubtypes = [el.text.strip() for el in article.findall(".//PublicationType") if el.text and el.text.strip()]
            mesh_terms = [el.text.strip() for el in article.findall(".//MeshHeading/DescriptorName") if el.text and el.text.strip()]
            out_meta[pid] = {
                "journal": (j_el.text or "").strip().rstrip(".") if j_el is not None and j_el.text else "",
                "pubtypes": pubtypes,
                "mesh": mesh_terms,
            }
        return out_abs, out_meta

    def _pubmed_abstracts(self, ids: list[str]) -> dict[str, str]:
        return self._pubmed_fetch_records(ids)[0]

    def _epmc(self, query: str, as_of: date | None, *, keep: int = 50) -> list[Paper]:
        papers: list[Paper] = []
        page = 1
        while len(papers) < keep:
            params = urlencode(epmc_search_params(query, as_of=as_of, page=page))
            payload = _http_json(
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}",
                timeout=20,
                max_attempts=3,
            )
            hits = (payload.get("resultList") or {}).get("result") or []
            if not hits:
                break
            batch = []
            for row in hits:
                pmid = str(row.get("pmid") or row.get("id") or "")
                if not pmid:
                    continue
                published = _parse_day(row.get("firstPublicationDate") or row.get("pubYear"))
                text = str(row.get("abstractText") or "")
                title = str(row.get("title") or pmid)
                j_info = (row.get("journalInfo") or {}).get("journal") or {}
                journal = str(j_info.get("medlineAbbreviation") or j_info.get("isoabbreviation") or row.get("journalTitle") or "").strip()
                pt_raw = (row.get("pubTypeList") or {}).get("pubType") or [str(row.get("pubType") or "")]
                if isinstance(pt_raw, str):
                    pt_raw = [pt_raw]
                ptype = classify_pub_type(pt_raw)
                slevel = classify_study_level((), ptype, title, text)
                batch.append(
                    Paper(
                        pmid,
                        title,
                        text,
                        published,
                        "epmc",
                        str(row.get("doi") or ""),
                        pmid,
                        journal=journal,
                        pub_type=ptype,
                        study_level=slevel,
                    )
                )
            extra = take_qualified(batch, as_of=as_of, keep=keep - len(papers), can_page=True)
            papers.extend(extra)
            if len(hits) < 50:
                break
            page += 1
        return papers[:keep]

    def _bohrium(
        self,
        query: str,
        as_of: date | None,
        *,
        keep: int | None = 50,
        words: list[str] | None = None,
    ) -> list[Paper]:
        token = os.environ.get("BOHRIUM_API_KEY")
        if not token:
            raise RuntimeError("Bohrium paper search needs BOHRIUM_API_KEY")
        papers: list[Paper] = []
        page = 1
        while keep is None or len(papers) < keep:
            payload = _http_json(
                "https://open.bohrium.com/openapi/v2/paper/rag/pass/keyword",
                data=json.dumps(
                    {
                        "words": list(words) if words else [query],
                        "question": query,
                        "type": 1,
                        "pageSize": 50,
                        "page": page,
                    }
                ).encode(),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "User-Agent": "Indicator3",
                },
                timeout=20,
                max_attempts=3,
            )
            raw = bohrium_records(payload)
            if not raw:
                break
            batch = []
            for item in raw:
                title = str(item.get("enName") or item.get("title") or "")
                pid = bohrium_cite_id(item) or title
                retriever_date = next(
                    (item[key] for key in ("publishDate", "coverDateStart", "year", "pubYear") if item.get(key)),
                    "",
                )
                published = _parse_day(item.get("publishDate") or item.get("coverDateStart"))
                source_date = {"retriever_date": str(retriever_date or ""),
                               "usable_day": published.isoformat() if published else ""}
                text = str(item.get("abstract") or item.get("enAbstract") or "")
                doi = bohrium_cite_id({"doi": item.get("doi") or ""})
                if not str(doi).lower().startswith("10."):
                    doi = ""
                journal = str(item.get("publicationEnName") or item.get("journal") or item.get("venue") or "").strip()
                ptype = classify_pub_type([str(item.get("docType") or "")])
                slevel = classify_study_level((), ptype, title, text)
                batch.append(
                    self._with_reject_log(Paper(
                        pid,
                        str(title),
                        text,
                        published,
                        "bohrium",
                        doi,
                        str(item.get("pmid") or ""),
                        str(item.get("paperId") or ""),
                        source_date=source_date,
                        journal=journal,
                        pub_type=ptype,
                        study_level=slevel,
                    ))
                )
            from date_resolver import DateResolver
            resolver = DateResolver()
            room = len(batch) if keep is None else keep - len(papers)
            extra, audit = take_qualified(
                batch, as_of=as_of, keep=room, can_page=True,
                side="opening-search", resolver=resolver, audit={"total_retrieved": len(raw)},
            )
            self.date_audits = [*getattr(self, "date_audits", []), audit]
            papers.extend(extra)
            if len(raw) < 50:
                break
            page += 1
        return papers if keep is None else papers[:keep]

    def mesh_preferred_name(self, mesh_id: str) -> str:
        q = urlencode(
            {"query": mesh_preferred_query(mesh_id), "format": "JSON"}
        )
        payload = _http_json(f"{MESH_SPARQL}?{q}", timeout=20, max_attempts=3)
        label = mesh_label(payload)
        if not label:
            raise RuntimeError(f"MeSH returned no preferred name for {mesh_id!r}")
        return label

    def mesh_entry_terms(self, mesh_id: str) -> list[str]:
        q = urlencode(
            {"query": mesh_terms_query(mesh_id), "format": "JSON"}
        )
        return mesh_term_labels(_http_json(f"{MESH_SPARQL}?{q}", timeout=20, max_attempts=3))

    def mesh_trees(self, mesh_id: str) -> list[str]:
        ui = " ".join(str(mesh_id).split())
        if not ui:
            return []
        q = urlencode({"query": mesh_tree_query(ui), "format": "JSON"})
        return mesh_tree_numbers(_http_json(f"{MESH_SPARQL}?{q}", timeout=20, max_attempts=3))

    def mesh_concept(self, name: str) -> dict:
        """The descriptor for this string when MeSH has exactly one hit. Failure is no concept."""
        text = " ".join(str(name).split())
        if not text:
            return {}
        try:
            params = {"db": "mesh", "term": f'"{text}"[MeSH Terms]', "retmode": "json", "retmax": 2}
            found = mesh_uid(_http_json(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urlencode(params),
                timeout=15,
                max_attempts=3,
            ))
            if not found:
                return {}
            summary = _http_json(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                + urlencode({"db": "mesh", "retmode": "json", "id": found}),
                timeout=15,
                max_attempts=3,
            )
            return mesh_summary_record((summary.get("result") or {}).get(found) or {})
        except Exception:
            return {}


if __name__ == "__main__":
    assert bohrium_cite_id({"doi": "https://doi.org/10.1/ab", "paperId": "99"}) == "10.1/ab"
    assert bohrium_cite_id({"paperId": "817350575447343109", "pmid": "123"}) == "123"
    assert bohrium_cite_id({"paperId": "817350575447343109"}) == "817350575447343109"
    assert mesh_uid({"esearchresult": {"count": "1", "idlist": ["68002097"]}}) == "68002097"
    assert mesh_uid({"esearchresult": {"count": "2", "idlist": ["1", "2"]}}) == ""
    assert mesh_tree_numbers({"results": {"bindings": [{"tree": {"value": "C04.588"}}]}}) == ["C04.588"]
    assert uniprot_one([{"primaryAccession": "P12345"}, {"primaryAccession": "P99999"}]) is None
    assert uniprot_one([{"primaryAccession": "P12345"}])["primaryAccession"] == "P12345"
    assert "preferredTerm" in mesh_terms_query("D003324") and "meshv:term" in mesh_terms_query("D003324")
    assert mesh_summary_record({"ds_meshui": "D002097", "ds_meshterms": ["C-Reactive Protein"]})["mesh"] == "D002097"
    assert mesh_summary_record({"ds_meshterms": ["C-Reactive Protein"]}) == {}
    print("ok")
