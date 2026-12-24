"""Apply the indication assessment score.

Code scores disease-term resolvability, indication novelty against a known-set
file, whether a chain joins the named target to the named disease, and
reference resolvability when a DOI or PMID answers. Mechanistic concordance,
absence of direct refutation, and stepwise evidential support stay unread
until a judgment file supplies them. Missing material stays in the denominator
and is marked; it is not dropped and it is not treated as full marks.
"""

from __future__ import annotations

import hashlib
import html
import http.cookiejar
import json
import re
import unicodedata
import socket
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

socket.setdefaulttimeout(12)

WEIGHTS = {
    "mechanistic_concordance": 10,
    "disease_term_resolvability": 5,
    "indication_novelty": 25,
    "absence_of_direct_refutation": 5,
    "indication_non_nesting": 5,
    "stepwise_evidential_support": 20,
    "reference_resolvability": 30,
}
READING = {
    "mechanistic_concordance",
    "absence_of_direct_refutation",
    "stepwise_evidential_support",
}
MESH_ID = re.compile(r"D\d{6,9}\b")
DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
PMID = re.compile(r"\b(\d{7,8})\b")


_UK_US = (
    ("haem", "hem"),
    ("oesoph", "esoph"),
    ("leukaem", "leukem"),
    ("anaem", "anem"),
    ("tumour", "tumor"),
    ("oedema", "edema"),
    ("diarrhoe", "diarrhe"),
    ("paediatr", "pediatr"),
    ("generalised", "generalized"),
    ("localised", "localized"),
    ("ischaem", "ischem"),
)

_NLM_MESH_ENTRY_TERMS: dict[str, tuple[str, ...]] = {
    "D001249": ("Bronchial asthma",),
    "D003093": ("Ulcerative colitis",),
    "D003424": ("Crohn's disease", "Crohn disease"),
    "D003876": ("Atopic eczema",),
    "D006333": (
        "HFrEF",
        "HFpEF",
        "Heart failure with reduced ejection fraction",
        "Heart failure with preserved ejection fraction",
    ),
    "D006457": ("Paroxysmal nocturnal hemoglobinuria", "Marchiafava-Micheli syndrome"),
    "D012595": ("Systemic sclerosis",),
    "D015451": ("Chronic lymphocytic leukemia", "B-cell chronic lymphocytic leukemia", "CLL"),
    "D016403": ("Diffuse large B-cell lymphoma", "DLBCL"),
    "D029424": ("COPD", "Chronic obstructive airway disease", "Chronic obstructive lung disease"),
    "D051436": ("End-stage renal disease", "Chronic renal failure"),
    "D054143": ("Heart failure with reduced ejection fraction", "HFrEF"),
}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _norm_med(text: str) -> str:
    s = norm(text)
    for uk, us in _UK_US:
        s = s.replace(uk, us)
    s = re.sub(r"\btype ii\b", "type 2", s)
    s = re.sub(r"\btype i\b", "type 1", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_possessive(normed: str) -> str:
    return re.sub(r"\b([a-z]{3,}) s\b", r"\1", normed)


def _uninvert_mesh(label: str) -> list[str]:
    out = [label]
    if "," in label:
        parts = [p.strip() for p in label.split(",") if p.strip()]
        if len(parts) == 2:
            out.append(f"{parts[1]} {parts[0]}")
        elif len(parts) == 3:
            out.append(f"{parts[2]} {parts[1]} {parts[0]}")
            out.append(f"{parts[1]} {parts[2]} {parts[0]}")
        elif len(parts) == 4:
            out.append(f"{parts[3]} {parts[2]} {parts[1]} {parts[0]}")
            out.append(f"{parts[2]} {parts[1]} {parts[0]}")
    return out


@lru_cache(maxsize=1)
def _ontology_mesh_synonyms() -> dict[str, tuple[str, ...]]:
    root = Path(__file__).resolve().parents[1]
    ont_path = None
    for rel in ("chain/resources/official_ontology.json", "04_chain/resources/official_ontology.json"):
        cand = root / rel
        if cand.is_file():
            ont_path = cand
            break
    if ont_path is None:
        return {}
    try:
        ont = json.loads(ont_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    syns: dict[str, set[str]] = {}
    for sec in ("diseases", "clinical_diseases_mesh"):
        for mid, rec in (ont.get(sec) or {}).items():
            bucket = syns.setdefault(mid, set())
            for fld in ("preferred_label", "natural_name"):
                if rec.get(fld):
                    bucket.add(str(rec[fld]))
            for fld in ("entry_terms", "synonyms", "aliases"):
                for item in rec.get(fld) or ():
                    bucket.add(str(item))
    for term, rec in (ont.get("mesh_term_index") or {}).items():
        mid = rec.get("mesh_id")
        if mid:
            bucket = syns.setdefault(mid, set())
            bucket.add(str(term))
            if rec.get("label"):
                bucket.add(str(rec["label"]))
    return {k: tuple(sorted(v)) for k, v in syns.items()}


def load_known(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {"target": "", "as_of": "", "known": [], "missing": True}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["missing"] = False
    return data


def known_names(known: dict) -> set[str]:
    found = set()
    ont_syns = _ontology_mesh_synonyms()
    for row in known.get("known") or []:
        raw_terms = [row.get("name") or "", *(row.get("aliases") or [])]
        mesh = str(row.get("mesh") or "").strip()
        if mesh:
            found.add(mesh)
            raw_terms.extend(ont_syns.get(mesh, ()))
            raw_terms.extend(_NLM_MESH_ENTRY_TERMS.get(mesh, ()))
        for term in raw_terms:
            for variant in _uninvert_mesh(term):
                nv = _norm_med(variant)
                if nv:
                    found.add(nv)
                    found.add(_strip_possessive(nv))
    found.discard("")
    return found


def locate_nominate(folder: Path) -> Path:
    if (folder / "top5.md").is_file() or (folder / "top5.json").is_file():
        return folder
    nested = folder / "nominate"
    if (nested / "top5.md").is_file() or (nested / "top5.json").is_file():
        return nested
    return folder


def parse_top5_json(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("diseases") or []
    if not rows:
        want = int(payload.get("want") or 5)
        rows = (payload.get("candidates") or [])[:want]
    found = []
    for row in rows:
        name = str(row.get("name") or "").strip()
        mesh = str(row.get("mesh") or "")
        if name:
            found.append({"name": name, "mesh": mesh})
    return found


def parse_top5(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        match = re.match(r"\s*\d+\.\s+(.+?)\s*$", line)
        if not match:
            continue
        body = match.group(1)
        mesh = ""
        id_match = re.search(r"\(([D]\d{6,9})\)", body)
        if id_match:
            mesh = id_match.group(1)
            body = body[: id_match.start()].strip()
        body = re.sub(r"\s+\d+/\d+\s*$", "", body).strip()
        if body:
            rows.append({"name": body, "mesh": mesh})
    return rows


def parse_run_table(text: str) -> list[dict]:
    lines = [line for line in text.splitlines() if line.startswith("|")]
    if len(lines) < 3:
        return []
    header = [cell.strip().casefold() for cell in lines[0].strip("|").split("|")]
    name_at = next((i for i, cell in enumerate(header) if "disease" in cell or "indication" in cell), 0)
    rows = []
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells or set(cells[0]) <= set("-: "):
            continue
        name = cells[name_at] if name_at < len(cells) else ""
        name = re.sub(r"\s+\([D]\d{6,9}\)\s*$", "", name).strip()
        if name:
            rows.append({"name": name, "mesh": "", "rationale": " | ".join(cells)})
    return rows


def nominate_rows(folder: Path) -> tuple[list[dict], list[str]]:
    notes = []
    folder = locate_nominate(folder)
    top5 = folder / "top5.md"
    if top5.is_file():
        rows = parse_top5(top5.read_text(encoding="utf-8"))
        if rows:
            return rows, notes
        notes.append("top5.md has no numbered disease names")
    top5_json = folder / "top5.json"
    if top5_json.is_file():
        rows = parse_top5_json(top5_json)
        if rows:
            notes.append("names taken from top5.json")
            return rows, notes
        notes.append("top5.json has no disease names")
    runs = sorted(folder.glob("run-*/*.md"))
    runs = [path for path in runs if not path.name.endswith(".reasoning.md")]
    if not runs:
        notes.append("no top5.md and no run table")
        return [], notes
    # One run is not the five-run deliverable. Use it only when top5 is absent.
    rows = parse_run_table(runs[0].read_text(encoding="utf-8"))
    notes.append(f"no top5; using the first five disease names from {runs[0].name}")
    return rows[:5], notes


def pad(rows: list[dict]) -> list[dict]:
    padded = list(rows)
    while len(padded) < 5:
        padded.append({"name": "", "mesh": "", "empty": True})
    return padded


def is_known(row: dict, names: set[str]) -> bool:
    """Known when this name is a stored disease, or a qualified form of one.

    Matches by MeSH ID, un-inverted MeSH descriptor phrasing, official MeSH
    entry terms, or UK/US spelling-normalized phrase containment. MeSH
    descendants are not added unless they contain a registered parent phrase
    or canonical entry term.
    """
    if row.get("empty") or not row.get("name"):
        return True
    if row.get("mesh") and row["mesh"] in names:
        return True
    text = _norm_med(row["name"])
    for cand in (text, _strip_possessive(text)):
        if cand in names:
            return True
        padded = f" {cand} "
        for name in names:
            if len(name) < 4 or (name[:1] == "D" and name[1:].isdigit()):
                continue
            if f" {name} " in padded:
                return True
    return False


def score_nominate(folder: Path, known: dict) -> dict:
    rows, notes = nominate_rows(folder)
    # The flag has to be written and true. A file that predates the flag is not
    # evidence that its set was finished, so it is not scored as finished.
    audit_missing = known.get("missing") or known.get("audit_complete") is not True
    if known.get("missing"):
        notes.append("no known-indication set for this target; indication novelty was not scored")
    elif known.get("audit_complete") is not True:
        notes.append("old-indication audit is incomplete; indication novelty was not scored")
    slots = pad(rows[:5])
    names = known_names(known)
    notes.append("indication novelty is counted over the five top5 names")
    resolvable = []
    novel_flags = []
    known_hits = []
    seen = set()
    for row in slots:
        if row.get("empty"):
            resolvable.append(0)
            novel_flags.append(0)
            continue
        key = row.get("mesh") or norm(row["name"])
        repeat = key in seen
        seen.add(key)
        resolvable.append(0 if repeat or not row.get("mesh") else 1)
        if repeat:
            novel_flags.append(0)
            notes.append(f"{row['name']} repeats an earlier top5 name; novelty is 0")
            continue
        if not row.get("mesh"):
            notes.append(f"{row['name']} has no MeSH id; disease-term resolvability is 0")
        if is_known(row, names):
            novel_flags.append(0)
            known_hits.append(row["name"])
        else:
            novel_flags.append(1)
    if known_hits:
        notes.append("known indications in the top5: " + "; ".join(known_hits))
    q = sum(resolvable) / 5
    if audit_missing:
        novelty = None
        novelty_points = None
    else:
        novelty = sum(novel_flags) / 5
        novelty_points = WEIGHTS["indication_novelty"] * novelty
    items = {
        "mechanistic_concordance": unread(WEIGHTS["mechanistic_concordance"]),
        "disease_term_resolvability": scored(WEIGHTS["disease_term_resolvability"] * q, WEIGHTS["disease_term_resolvability"], q),
        "indication_novelty": (
            unread(WEIGHTS["indication_novelty"], "known-indication audit is missing or incomplete")
            if audit_missing
            else scored(novelty_points, WEIGHTS["indication_novelty"], novelty)
        ),
        "absence_of_direct_refutation": unread(WEIGHTS["absence_of_direct_refutation"]),
        "indication_non_nesting": unread(WEIGHTS["indication_non_nesting"]),
        "stepwise_evidential_support": skipped_chain(),
        "reference_resolvability": skipped_chain(),
    }
    return {
        "kind": "nominate",
        "source": str(folder),
        "diseases": slots,
        "notes": notes,
        "items": items,
        "score": total(items),
    }


def unread(max_points: int, reason: str = "reading item, not yet judged") -> dict:
    return {"points": None, "max": max_points, "status": "unread", "reason": reason}


def skipped_chain() -> dict:
    return {"points": None, "max": 0, "status": "not_in_this_part", "reason": "nomination output does not include a mechanism chain"}


def scored(points: float, max_points: int, fraction: float) -> dict:
    return {"points": round(points, 2), "max": max_points, "status": "scored", "fraction": fraction}


def total(items: dict) -> dict:
    got = 0.0
    possible = 0
    pending = []
    for name, row in items.items():
        if row.get("status") == "not_in_this_part":
            continue
        possible += row["max"]
        if row.get("points") is None:
            pending.append(name)
        else:
            got += row["points"]
    return {"points": None if pending else round(got, 2), "scored_points": round(got, 2), "possible": possible, "pending": pending}


def chain_axes(folder: Path) -> tuple[list[dict], list[str]]:
    path = folder / "axes.json"
    if not path.is_file():
        return [], ["no axes.json"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    axes = payload.get("axes") if isinstance(payload, dict) else None
    if not isinstance(axes, list):
        return [], ["axes.json has no axes list"]
    return axes, []


def hop_citations(hop: dict) -> list[dict]:
    found = []
    for sentence in hop.get("sentences") or []:
        doi = str(sentence.get("doi") or "")
        doi_match = DOI.search(doi) or DOI.search(str(sentence.get("sentence") or ""))
        pmid = str(sentence.get("pmid") or "")
        if not pmid:
            pmid_match = PMID.search(str(sentence.get("pmid") or ""))
            pmid = pmid_match.group(1) if pmid_match else ""
        found.append({"doi": doi_match.group(0).rstrip(").,;") if doi_match else "", "pmid": pmid})
    return found


class PubMedBlocked(Exception):
    pass


_PUBMED = "https://pubmed.ncbi.nlm.nih.gov/"
_pubmed_opener = None


def _pubmed_browser():
    global _pubmed_opener
    if _pubmed_opener is None:
        jar = http.cookiejar.CookieJar()
        _pubmed_opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    return _pubmed_opener


def _zero_bits(digest: bytes) -> int:
    total = 0
    for byte in digest:
        if byte == 0:
            total += 8
            continue
        for bit in range(7, -1, -1):
            if byte & (1 << bit):
                return total
            total += 1
    return total


def _pubmed_html(url: str) -> tuple[str, str]:
    time.sleep(0.4)
    opener = _pubmed_browser()
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(request, timeout=30) as response:
        page = response.read().decode("utf-8", "replace")
        final = response.geturl()
    match = re.search(r'const challengeId = "([^"]+)"', page)
    if not match:
        return page, final
    bits = int(re.search(r"const bits = (\d+)", page).group(1))
    nonce = 0
    while _zero_bits(hashlib.sha256(f"{match.group(1)}:{nonce}".encode()).digest()) < bits:
        nonce += 1
    body = json.dumps({"challenge_id": match.group(1), "nonce": str(nonce), "redirect_url": _PUBMED}).encode()
    solved = urllib.request.Request(
        _PUBMED + "_pow/solve",
        data=body,
        headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"},
    )
    with opener.open(solved, timeout=30) as response:
        response.read()
    with opener.open(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace"), response.geturl()


def _page_blocked(page: str) -> bool:
    # ponytail: search HTML can contain "No results" before the result list is filled, so that page stays unread rather than a zero. A real miss is decided from a loaded PubMed results page.
    if 'name="citation_title"' in page or 'class="docsum-title"' in page:
        return False
    return "const challengeId" in page or "recaptcha/challengepage" in page or "No results were found" in page


def pubmed_ids(term: str) -> list[str]:
    page, final = _pubmed_html(_PUBMED + "?" + urllib.parse.urlencode({"term": term, "size": "2"}))
    if _page_blocked(page):
        raise PubMedBlocked()
    landed = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?", final)
    if landed:
        return [landed.group(1)]
    ids = re.findall(r'class="docsum-title"[^>]*href="/(\d+)/"', page)
    ids += re.findall(r'href="/(\d+)/"[^>]*class="docsum-title"', page)
    if not ids:
        raise PubMedBlocked()
    return list(dict.fromkeys(ids))


def pubmed_record(pmid: str) -> dict | None:
    page, _final = _pubmed_html(_PUBMED + pmid + "/")
    if _page_blocked(page):
        raise PubMedBlocked()
    title_match = re.search(r'<meta name="citation_title" content="([^"]*)"', page)
    abstract_match = re.search(r'id="eng-abstract">(.*?)</div>', page, re.S)
    title = html.unescape(title_match.group(1)) if title_match else ""
    abstract = ""
    if abstract_match:
        abstract = re.sub(r"<[^>]+>", " ", html.unescape(abstract_match.group(1)))
        abstract = re.sub(r"\s+", " ", abstract).strip()
    if not title and not abstract:
        return None
    return {"pmid": pmid, "title": title, "abstractText": abstract}


def paper_record(citation: dict, cache: dict) -> dict | None:
    if citation.get("pmid"):
        key = f"pmid:{citation['pmid']}"
    elif citation.get("doi"):
        key = f"\"{citation['doi']}\"[aid]"
    elif citation.get("query"):
        key = citation["query"]
    else:
        return None
    if key in cache:
        return cache[key]
    if citation.get("pmid"):
        record = pubmed_record(str(citation["pmid"]))
    else:
        ids = pubmed_ids(key)
        record = pubmed_record(ids[0]) if len(ids) == 1 else None
    cache[key] = record
    return record


def resolves(citation: dict, cache: dict) -> bool:
    return paper_record(citation, cache) is not None


def score_chain(folder: Path, target: str, disease: str, check_live: bool) -> dict:
    axes, notes = chain_axes(folder)
    if not axes:
        items = {
            "mechanistic_concordance": skipped_nominate(),
            "disease_term_resolvability": skipped_nominate(),
            "indication_novelty": skipped_nominate(),
            "absence_of_direct_refutation": skipped_nominate(),
            "indication_non_nesting": skipped_nominate(),
            "stepwise_evidential_support": unread(WEIGHTS["stepwise_evidential_support"], "no path to score"),
            "reference_resolvability": scored(0, WEIGHTS["reference_resolvability"], 0),
        }
        return {"kind": "chain", "source": str(folder), "notes": notes, "items": items, "score": total(items), "e": 0}
    best = None
    for index, axis in enumerate(axes):
        hops = axis.get("hops") or []
        if not hops:
            continue
        starts = norm(hops[0].get("left") or "") == norm(target) or norm(target) in norm(hops[0].get("left") or "")
        ends = norm(hops[-1].get("right") or "") == norm(disease) or norm(disease) in norm(hops[-1].get("right") or "")
        if starts and ends and best is None:
            best = (index, hops)
    if best is None:
        notes.append("no axis connects the specified target to the specified disease")
        e = 0
        hops = []
    else:
        e = 1
        notes.append(f"scored path is complete axis {best[0] + 1}, {len(best[1])} steps")
        hops = best[1]
    real = 0
    cited = 0
    empty = 0
    blocked = False
    cache: dict = {}
    if e:
        try:
            for hop in hops:
                citations = hop_citations(hop)
                if not citations:
                    empty += 1
                    continue
                for citation in citations:
                    cited += 1
                    if not check_live:
                        continue
                    if resolves(citation, cache):
                        real += 1
        except PubMedBlocked:
            blocked = True
        if not check_live:
            notes.append("citations were not checked online; reference resolvability was not scored")
        elif blocked:
            notes.append("PubMed records did not open; reference resolvability was not scored")
    denom = cited + empty
    if e and check_live and not blocked:
        fraction = real / denom if denom else 0
        reference = scored(WEIGHTS["reference_resolvability"] * fraction, WEIGHTS["reference_resolvability"], fraction)
    elif e:
        reason = "PubMed record did not open" if blocked else "not checked online"
        reference = unread(WEIGHTS["reference_resolvability"], reason)
    else:
        reference = scored(0, WEIGHTS["reference_resolvability"], 0)
    support = unread(WEIGHTS["stepwise_evidential_support"], "no path to score" if not e else "reading item, not yet judged")
    if not e:
        support = scored(0, WEIGHTS["stepwise_evidential_support"], 0)
    items = {
        "mechanistic_concordance": skipped_nominate(),
        "disease_term_resolvability": skipped_nominate(),
        "indication_novelty": skipped_nominate(),
        "absence_of_direct_refutation": skipped_nominate(),
        "indication_non_nesting": skipped_nominate(),
        "stepwise_evidential_support": support,
        "reference_resolvability": reference,
    }
    return {"kind": "chain", "source": str(folder), "notes": notes, "items": items, "score": total(items), "e": e}


def skipped_nominate() -> dict:
    return {"points": None, "max": 0, "status": "not_in_this_part", "reason": "mechanism-chain output does not include a nomination"}


def write_result(result: dict, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def _self_check() -> None:
    text = "# Top 5\n\n1. Psoriasis (D011565)\n2. Asthma (D001249)\n"
    rows = parse_top5(text)
    assert [row["mesh"] for row in rows] == ["D011565", "D001249"]
    # An archived file written by the five-replicate aggregation carries an x/5 count.
    legacy = parse_top5("# top5\n\n1. Psoriasis (D011565) 5/5\n")
    assert legacy[0]["name"] == "Psoriasis"
    known = {"known": [{"name": "Psoriasis", "aliases": ["银屑病"]}], "missing": False}
    assert is_known(rows[0], known_names(known))
    assert not is_known(rows[1], known_names(known))
    assert is_known({"name": "Psoriasis, refractory plaque"}, known_names(known))
    assert not is_known({"name": "Psoriatic arthritis"}, known_names(known))
    polyps = {"known": [{"name": "Nasal Polyps", "aliases": ["nasal polyposis"]}]}
    assert is_known({"name": "Chronic rhinosinusitis with nasal polyposis"}, known_names(polyps))
    ami = {"known": [{"name": "Myocardial Infarction", "aliases": ["acute myocardial infarction"]}]}
    assert not is_known({"name": "Myocardial ischemia-reperfusion injury"}, known_names(ami))
    # A trial whose registered condition is the parent disease still makes the subtype
    # an old indication: NCT02978690 is registered as Psoriasis and titled as generalized
    # pustular psoriasis, and the coarser row has to count.
    coarse = {"known": [{"name": "Psoriasis", "mesh": "D011565"}]}
    assert is_known({"name": "Generalized Pustular Psoriasis"}, known_names(coarse))
    # The other way is not a match. Naming the parent is not naming the indication that
    # was approved, so a nomination of Psoriasis does not score for generalized pustular.
    fine = {"known": [{"name": "Generalized Pustular Psoriasis"}]}
    assert not is_known({"name": "Psoriasis"}, known_names(fine))
    # Comma-inverted MeSH headings and NLM entry terms must match natural clinical phrasing.
    inverted = {
        "known": [
            {"name": "Hemoglobinuria, Paroxysmal", "mesh": "D006457"},
            {"name": "Dermatitis, Atopic", "mesh": "D003876"},
            {"name": "Arthritis, Rheumatoid", "mesh": "D001172"},
            {"name": "Pulmonary Disease, Chronic Obstructive", "mesh": "D029424"},
            {"name": "Crohn Disease", "mesh": "D003424"},
        ]
    }
    inv_names = known_names(inverted)
    assert is_known({"name": "Paroxysmal nocturnal hemoglobinuria"}, inv_names)
    assert is_known({"name": "Paroxysmal nocturnal haemoglobinuria"}, inv_names)
    assert is_known({"name": "Atopic dermatitis"}, inv_names)
    assert is_known({"name": "Rheumatoid arthritis"}, inv_names)
    assert is_known({"name": "Chronic obstructive pulmonary disease"}, inv_names)
    assert is_known({"name": "COPD with eosinophilic phenotype"}, inv_names)
    assert is_known({"name": "Crohn's disease"}, inv_names)
    empty = score_nominate(Path("missing-nominate-dir"), {"missing": True, "known": []})
    assert empty["items"]["indication_novelty"]["status"] == "unread"
    incomplete = score_nominate(Path("missing-nominate-dir"), {"missing": False, "audit_complete": False, "known": []})
    assert incomplete["items"]["indication_novelty"]["status"] == "unread"
    assert empty["score"]["points"] is None
    payload = {
        "want": 5,
        "diseases": [],
        "candidates": [
            {"name": "Crohn Disease", "mesh": "D003424"},
            {"name": "Arthritis, Rheumatoid", "mesh": "D001172"},
        ],
    }
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        nest = Path(tmp) / "nominate"
        nest.mkdir()
        (nest / "top5.json").write_text(json.dumps(payload), encoding="utf-8")
        assert locate_nominate(Path(tmp)) == nest
        rows = parse_top5_json(nest / "top5.json")
        assert [row["name"] for row in rows] == ["Crohn Disease", "Arthritis, Rheumatoid"]
        (nest / "top5.md").write_text(
            "# top5\n\n1. Crohn Disease (D003424) 5/5\n"
            "2. Arthritis, Rheumatoid (D001172) 4/5\n"
            "3. Asthma (D001249) 3/5\n",
            encoding="utf-8",
        )
        cleared = {"missing": False, "audit_complete": True, "known": [{"name": "Arthritis, Rheumatoid"}]}
        scored_n = score_nominate(Path(tmp), cleared)
        assert scored_n["items"]["indication_novelty"]["fraction"] == 2 / 5
        # A set with no written flag is not treated as finished.
        unflagged = score_nominate(Path(tmp), {"missing": False, "known": [{"name": "Arthritis, Rheumatoid"}]})
        assert unflagged["items"]["indication_novelty"]["status"] == "unread"
    assert sum(WEIGHTS.values()) == 100
    print("self_check ok")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("nominate", "chain", "self-check"))
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--known")
    parser.add_argument("--target", default="")
    parser.add_argument("--disease", default="")
    parser.add_argument("--out", required=False)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.kind == "self-check":
        _self_check()
        raise SystemExit(0)
    folder = Path(args.folder)
    if args.kind == "nominate":
        result = score_nominate(folder, load_known(Path(args.known) if args.known else None))
    else:
        result = score_chain(folder, args.target, args.disease, args.live)
    dest = Path(args.out) if args.out else folder / "assessment.json"
    write_result(result, dest)
    print(dest)
    print(json.dumps(result["score"], ensure_ascii=False))
