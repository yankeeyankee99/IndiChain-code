"""Opening pool: read the target inside this disease, or read the target whole.

A target with tens of thousands of papers has a dominant theme. A semantic search
over the whole target returns that theme, so the axis starts wherever the theme
starts, not wherever this disease starts. Counting the pair before the opening
search says whether that risk applies here; the count uses the same free-text
fields and the same freeze date as every hop.

The count is a decision input only. It never removes a sentence and never enters
the evidence store.
"""

from __future__ import annotations

from datetime import date
from urllib.parse import urlencode

from libraries import _http_json

# ponytail: twenty is the smallest count where an intersection pool still fills five
# seats per hop. Upgrade: calibrate on the development machine rather than by hand.
INTERSECTION_MIN = 20
_COUNT_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def _count_query(left_forms: list[str], right_forms: list[str]) -> str:
    """Both sides AND, each side an OR of its registered writings. Same text fields as a hop."""
    def side(forms: list[str]) -> str:
        parts = []
        seen = set()
        for name in forms:
            text = " ".join(str(name).replace('"', " ").split())
            if not text or text.casefold() in seen:
                continue
            seen.add(text.casefold())
            parts.append(f'"{text}"[tiab]')
        return "(" + " OR ".join(parts) + ")" if parts else '(""[tiab])'

    return f"{side(left_forms)} AND {side(right_forms)}"


def pair_count(left_forms: list[str], right_forms: list[str], as_of: date | None) -> int:
    """Papers naming both sides on or before the freeze date. A failed count raises."""
    params = {
        "db": "pubmed",
        "term": _count_query(left_forms, right_forms),
        "retmode": "json",
        "retmax": 0,
    }
    if as_of is not None:
        params["datetype"] = "pdat"
        params["mindate"] = "1800/01/01"
        params["maxdate"] = as_of.strftime("%Y/%m/%d")
    body = _http_json(f"{_COUNT_URL}?{urlencode(params)}")
    result = body.get("esearchresult") or {}
    if "count" not in result:
        raise RuntimeError(f"pair count returned no count for {params['term']}")
    return int(result["count"])


def opening_plan(count: int, *, target_papers: int | None = None, threshold: int = INTERSECTION_MIN) -> dict:
    """Which pool the opening search reads, and the numbers that decided it.

    intersection: the disease-side writings filtered the target's papers, so the
    opening sentences are about this target in this disease.

    semantic: the pair is too thin for a filtered pool (a novel target-disease
    link looks exactly like this), so the opening keeps the semantic search.
    """
    mode = "intersection" if count >= threshold else "semantic"
    return {
        "mode": mode,
        "pair_count": count,
        "threshold": threshold,
        "target_papers": target_papers,
        "share": round(count / target_papers, 5) if target_papers else None,
    }
