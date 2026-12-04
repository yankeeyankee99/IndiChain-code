"""Read every registered study of one intervention from ClinicalTrials.gov.

The public API returns a page and a token for the next page. This module follows
the token until it stops, so a drug with more studies than one page is not
silently cut. Each page is kept as returned; normalization happens separately so
a judgement can always be traced back to the stored record.

Requested fields are limited to what the audit reads: identifier, start date,
status, study type, conditions, interventions, phase, healthy-volunteer flag.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = (
    "NCTId,BriefTitle,OfficialTitle,StartDate,Phase,OverallStatus,Condition,"
    "InterventionName,StudyType,HealthyVolunteers,EnrollmentType,"
    "ConditionMeshId,ConditionMeshTerm,DesignModule,OutcomesModule"
)
PAGE_SIZE = 200
MAX_PAGES = 100


def _default_get(url: str, timeout: int = 60) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def search(
    intervention: str,
    get=_default_get,
    page_size: int = PAGE_SIZE,
    max_pages: int = MAX_PAGES,
    retries: int = 4,
    pause: float = 1.5,
) -> dict:
    """Follow nextPageToken until it is absent. Returns pages and the query used."""
    pages = []
    token = ""
    url = ""
    total = None
    for _index in range(max_pages):
        params = {
            "query.intr": intervention,
            "pageSize": str(page_size),
            "fields": FIELDS,
            "countTotal": "true",
            "sort": "StartDate:asc",
        }
        if token:
            params["pageToken"] = token
        url = BASE + "?" + urllib.parse.urlencode(params)
        payload = _retry(get, url, retries, pause)
        studies = payload.get("studies") or []
        pages.append({"query": url, "studies": studies})
        if total is None and payload.get("totalCount") is not None:
            total = payload.get("totalCount")
        token = payload.get("nextPageToken") or ""
        if not token or not studies:
            break
    return {
        "intervention": intervention,
        "url": url,
        "pages": pages,
        "page_count": len(pages),
        "study_count": sum(len(page["studies"]) for page in pages),
        "total_count": total,
        "truncated": bool(token),
    }


def _retry(get, url: str, retries: int, pause: float) -> dict:
    last = None
    for attempt in range(max(1, retries)):
        try:
            return get(url)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            if attempt + 1 < retries and pause:
                time.sleep(pause)
    raise RuntimeError(f"clinicaltrials lookup failed: {url}: {last}") from last


def studies(payload: dict) -> list[dict]:
    rows = []
    for page in payload.get("pages") or []:
        rows.extend(page.get("studies") or [])
    return rows


def normalize(study: dict) -> dict:
    """One flat record. Missing blocks become empty values, never guessed."""
    protocol = study.get("protocolSection") or {}
    ident = protocol.get("identificationModule") or {}
    status = protocol.get("statusModule") or {}
    design = protocol.get("designModule") or {}
    conditions = protocol.get("conditionsModule") or {}
    arms = protocol.get("armsInterventionsModule") or {}
    eligibility = protocol.get("eligibilityModule") or {}
    browse = (study.get("derivedSection") or {}).get("conditionBrowseModule") or {}
    design_info = design.get("designInfo") or {}
    outcomes_module = protocol.get("outcomesModule") or {}
    start = status.get("startDateStruct") or {}
    names = []
    for row in arms.get("interventions") or []:
        if isinstance(row, dict) and row.get("name"):
            names.append(row["name"])
    return {
        "nct": ident.get("nctId") or "",
        "title": ident.get("briefTitle") or ident.get("officialTitle") or "",
        "start": start.get("date") or "",
        "start_type": start.get("type") or "",
        "status": status.get("overallStatus") or "",
        "study_type": design.get("studyType") or "",
        "phase": (design.get("phases") or [""])[0] if design.get("phases") else "",
        "conditions": [c for c in (conditions.get("conditions") or []) if c],
        "meshes": [
            {"id": m.get("id") or "", "term": m.get("term") or ""}
            for m in browse.get("meshes") or []
            if m.get("term")
        ],
        "interventions": names,
        "healthy_volunteers": eligibility.get("healthyVolunteers"),
        "primary_purpose": design_info.get("primaryPurpose") or "",
        "primary_outcomes": [
            o.get("measure") or ""
            for o in (outcomes_module.get("primaryOutcomes") or [])
            if isinstance(o, dict) and o.get("measure")
        ],
    }


def day_level(date: str) -> str:
    """Return YYYY-MM-DD. A year-month becomes the first day; a bare year becomes 1 January."""
    text = (date or "").strip()
    if not text:
        return ""
    parts = text.split("-")
    if len(parts) == 1:
        return f"{parts[0]}-01-01"
    if len(parts) == 2:
        return f"{parts[0]}-{parts[1]}-01"
    return text[:10]
