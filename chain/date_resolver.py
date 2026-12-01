"""Resolve a publication day without treating a year as a day.

An identifier query, exact normalized title match, and unique matching record
establish identity. A title-only query must additionally return at least one
public DOI/PMID. Existing identifiers must match, not merely one supplied ID.
The resolver never lets a model write bibliographic metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import re
from typing import Callable, Iterable

from libraries import Paper, publication_day


EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.I)


def accepted_doi(value: object) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    text = re.sub(r"^(?:doi:\s*)", "", text, flags=re.I).rstrip(" .,;")
    return text if DOI_RE.fullmatch(text) else ""


def title_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _record_id(record: dict) -> str:
    return accepted_doi(record.get("doi")) or str(record.get("pmid") or "").strip()


def _checks(paper: Paper, record: dict, *, title_only: bool) -> list[dict]:
    original_doi = accepted_doi(paper.doi)
    original_pmid = str(paper.pmid or "").strip()
    remote_doi = accepted_doi(record.get("doi"))
    remote_pmid = str(record.get("pmid") or "").strip()
    same_title = bool(title_key(paper.title)) and title_key(paper.title) == title_key(record.get("title"))
    return [
        {"check": "exact_normalized_title", "passed": same_title,
         "original": paper.title, "remote": str(record.get("title") or "")},
        {"check": "doi_match", "passed": bool(original_doi) and original_doi.casefold() == remote_doi.casefold(),
         "original": original_doi, "remote": remote_doi},
        {"check": "pmid_match", "passed": bool(original_pmid) and original_pmid == remote_pmid,
         "original": original_pmid, "remote": remote_pmid},
        {"check": "public_identifier", "passed": bool(title_only and (remote_doi or remote_pmid)),
         "dois": remote_doi, "pmid": remote_pmid},
    ]


def verified_record(paper: Paper, record: object, *, title_only: bool = False) -> tuple[dict | None, str, list[dict]]:
    """Return a record only when all supplied identifiers match this exact paper."""
    if not isinstance(record, dict):
        return None, "invalid-record", []
    original_doi_text = str(paper.doi or "").strip()
    original_pmid = str(paper.pmid or "").strip()
    checks = _checks(paper, record, title_only=title_only)
    if original_doi_text and not accepted_doi(original_doi_text):
        return None, "invalid-original-doi", checks
    if original_pmid and not original_pmid.isdigit():
        return None, "invalid-original-pmid", checks
    if not same_title(paper.title, record):
        return None, "title-mismatch", checks
    doi = accepted_doi(paper.doi)
    pmid = original_pmid
    if paper.doi or paper.pmid:
        if not doi and not pmid:
            return None, "no-public-identifier", checks
        for index, (known, remote) in enumerate(((doi, accepted_doi(record.get("doi"))), (pmid, str(record.get("pmid") or "").strip())), 1):
            if known and known.casefold() != remote.casefold():
                return None, "mismatching-doi" if index == 1 else "mismatching-pmid", checks
    if not _record_id(record):
        return None, "no-public-identifier", checks
    if title_only and not (accepted_doi(record.get("doi")) or str(record.get("pmid") or "").strip()):
        return None, "title-only-lacks-public-identifier", checks
    return record, "", checks


def same_title(title: str, record: dict) -> bool:
    return bool(title_key(title)) and title_key(title) == title_key(record.get("title"))


def _provenance(paper: Paper, record: dict, query: str, checks: list[dict], recovered: date) -> dict:
    return {
        "provider": "epmc",
        "record_id": _record_id(record),
        "record": {key: record[key] for key in ("title", "doi", "pmid", "firstPublicationDate", "source", "id") if record.get(key)},
        "queries": [query],
        "identity_checks": checks,
        "original_date": dict(paper.source_date),
        "original_doi": paper.doi,
        "original_pmid": paper.pmid,
        "recovered_date": recovered.isoformat(),
        "date_source": "epmc:firstPublicationDate",
    }


def fill_date(paper: Paper, record: dict, *, provider: str, query: str = "") -> tuple[bool, str]:
    """Fill an absent day and missing IDs; never overwrite source identifiers."""
    verified, reason, checks = verified_record(paper, record)
    if verified is None:
        return False, reason
    resolved = publication_day(record.get("firstPublicationDate"))
    if not resolved:
        return False, "no-day-level-date"
    if paper.published is not None:
        return paper.published == resolved, "" if paper.published == resolved else "remote-date-conflicts-with-original"
    original_ids = (paper.doi, paper.pmid)
    if not paper.doi:
        paper.doi = accepted_doi(record.get("doi"))
    if not paper.pmid and str(record.get("pmid") or "").isdigit():
        paper.pmid = str(record["pmid"])
    paper.published = resolved
    paper.date_provenance = _provenance(paper, record, query, checks, resolved)
    paper.date_provenance["original_doi"], paper.date_provenance["original_pmid"] = original_ids
    return True, f"{provider}:exact-title-and-identifier:firstPublicationDate={resolved.isoformat()}"


@dataclass
class DateResolver:
    search: Callable[[str], dict] | dict | None = None
    events: list[dict] = field(default_factory=list)

    def _epmc(self, query: str) -> dict:
        if isinstance(self.search, dict):
            kind = "DOI" if query.startswith("DOI:") else "PMID" if query.startswith("EXT_ID:") else "TITLE"
            return self.search.get(kind, {})
        if self.search is None:
            from libraries import _http_json
            from urllib.parse import urlencode
            params = urlencode({"query": query, "format": "json", "resultType": "core", "pageSize": 25})
            return _http_json(f"{EPMC}?{params}")
        return self.search(query)

    def candidate(self, paper: Paper) -> dict:
        title_only = not (accepted_doi(paper.doi) or (str(paper.pmid or "").isdigit() and paper.pmid))
        if accepted_doi(paper.doi):
            query = f'DOI:"{accepted_doi(paper.doi)}"'
        elif str(paper.pmid or "").isdigit() and paper.pmid:
            query = f"EXT_ID:{paper.pmid} AND SRC:MED"
        elif paper.title.strip():
            clean = " ".join(paper.title.replace('"', " ").split())
            query = f'TITLE:"{clean}"'
        else:
            return {"reason": "no-usable-identifier-or-title"}
        try:
            payload = self._epmc(query)
        except Exception as exc:
            return {"reason": f"date-lookup-unavailable:{type(exc).__name__}", "query": query}
        rows = (payload.get("resultList") or {}).get("result") or [] if isinstance(payload, dict) else []
        matching = []
        reasons = []
        for row in rows:
            record, reason, checks = verified_record(paper, row, title_only=title_only)
            if record is not None:
                matching.append((record, checks))
            else:
                reasons.append(reason)
        identity = {(accepted_doi(row.get("doi")).casefold(), str(row.get("pmid") or ""), title_key(row.get("title"))) for row, _checks in matching}
        if len(matching) != 1 or len(identity) != 1:
            return {"reason": "date-identity-not-unique", "query": query,
                    "candidates": len(rows), "verified": len(matching)}
        record, checks = matching[0]
        return {"record": record, "query": query, "title_only": title_only, "identity_checks": checks}

    def _reject(self, paper: Paper, reason: str, **detail) -> None:
        event = {"title": paper.title, "original_doi": paper.doi, "original_pmid": paper.pmid,
                 "action": "reject", "reason": reason, "source_date": dict(paper.source_date), **detail}
        self.events.append(event)
        paper.log_reject("date-qualification", reason, detail)

    def qualify(self, paper: Paper, as_of: date | None) -> bool:
        if as_of is not None and paper.published is not None and paper.published > as_of:
            self._reject(paper, "known-date-after-freeze", date=paper.published.isoformat())
            return False
        if paper.published is None:
            result = self.candidate(paper)
            if "record" not in result:
                self._reject(paper, **{**result, "action": "completion-failed"})
                return False
            record = result["record"]
            verified, reason, checks = verified_record(paper, record, title_only=result.get("title_only", False))
            if verified is None:
                self._reject(paper, reason, query=result.get("query", ""))
                return False
            resolved = publication_day(record.get("firstPublicationDate"))
            if not resolved:
                self._reject(paper, "no-day-level-date", query=result.get("query", ""))
                return False
            if as_of is not None and resolved > as_of:
                self._reject(paper, "completed-date-after-freeze", query=result.get("query", ""),
                             recovered_date=resolved.isoformat(),
                             record_id=_record_id(record), identity_checks=checks)
                return False
            changed, reason = fill_date(paper, record, provider="epmc", query=result.get("query", ""))
            if not changed:
                self._reject(paper, reason or "date-completion-failed", query=result.get("query", ""))
                return False
            paper.date_provenance["title_only"] = result.get("title_only", False)
            self.events.append({**paper.date_provenance, "title": paper.title, "action": "complete"})
        return True

    def batch(self, papers: Iterable[Paper], as_of: date | None) -> list[Paper]:
        return [paper for paper in papers if self.qualify(paper, as_of)]
