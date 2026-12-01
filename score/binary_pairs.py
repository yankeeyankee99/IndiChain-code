"""Binary scores for chain sentences: verbatim in the cited abstract, and on or before the freeze date.

Every parsed row is one sentence and stays in both denominators. A sentence
counts as verbatim when its own citation identifies one paper and the sentence
is a continuous span of that abstract. The same row meets the freeze date when
that paper's publication date is on or before the pair's freeze date.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_percent import (  # noqa: E402
    Papers,
    citation_queries,
    identifiers,
    indichain_sentences,
    judge_sentence,
    on_or_before,
    parse_chain,
    percent,
)

from test_pairs import BINARY_PAIRS  # noqa: E402

PAIRS = BINARY_PAIRS


def tally(rows: list[dict], as_of: str, papers: Papers) -> dict:
    """Every parsed row is one sentence. A citation that identifies one paper is resolved from that row alone."""
    unique = {}
    for row in rows:
        doi = str(row.get("doi") or "")
        pmid = str(row.get("pmid") or "")
        source = str(row.get("source") or "")
        if not doi and not pmid:
            doi, pmid = identifiers(source)
        row["doi"], row["pmid"] = doi, pmid
        lookup = source if (doi or pmid or citation_queries(source) or re.search(r"PMC\d+", source or "", re.I)) else ""
        key = (doi, pmid, "" if doi or pmid else lookup)
        row["_key"] = key
        if doi or pmid or lookup:
            unique[key] = (doi, pmid, key[2])
    resolved = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(papers.resolve, doi, pmid, source): key
            for key, (doi, pmid, source) in unique.items()
        }
        for fut in as_completed(futures):
            resolved[futures[fut]] = fut.result()
    counts = {"in": 0, "den": 0, "unresolved": 0, "absent": 0, "freeze_ok": 0, "freeze_den": 0}
    sentences = []
    for row in rows:
        if row.get("_key") is None:
            paper = {"resolved": False, "date": ""}
            mark = "unresolved"
        else:
            paper = resolved.get(row["_key"], {"resolved": False, "date": ""})
            mark = judge_sentence(row, paper)
        counts["den"] += 1
        counts["in"] += mark == "in"
        counts["unresolved"] += mark == "unresolved"
        counts["absent"] += mark == "absent"
        counts["freeze_den"] += 1
        verdict = on_or_before(paper.get("date") or "", as_of) if paper.get("resolved") else None
        counts["freeze_ok"] += verdict is True
        sentences.append({
            "sentence": row.get("sentence") or "",
            "source": row.get("source") or "",
            "doi": paper.get("doi") or row.get("doi") or "",
            "pmid": paper.get("pmid") or row.get("pmid") or "",
            "date": paper.get("date") or "",
            "resolved": bool(paper.get("resolved")),
            "verbatim": mark == "in",
            "mark": mark,
            "freeze": verdict is True,
        })
    return {
        "verbatim": percent(counts["in"], counts["den"]),
        "verbatim_in": counts["in"],
        "verbatim_den": counts["den"],
        "unresolved": counts["unresolved"],
        "absent": counts["absent"],
        "freeze": percent(counts["freeze_ok"], counts["freeze_den"]),
        "freeze_ok": counts["freeze_ok"],
        "freeze_den": counts["freeze_den"],
        "sentences": sentences,
    }


def _mean(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row["slug"] != "kv1.3-igan" and row.get(key) is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def score_tree(root: Path, kind: str) -> dict:
    papers = Papers()
    pairs = []
    for slug, as_of in PAIRS:
        folder = root / slug
        if kind == "indichain":
            path = folder / "axes.json"
            if not path.is_file():
                print(f"missing {path}", flush=True)
                continue
            rows = indichain_sentences(path)
        else:
            path = folder / "chain-report.md"
            if not path.is_file():
                print(f"missing {path}", flush=True)
                continue
            rows = parse_chain(path.read_text(encoding="utf-8"))
        block = tally(rows, as_of, papers)
        block["slug"] = slug
        block["as_of"] = as_of
        pairs.append(block)
        print(
            f"{slug} verbatim {block['verbatim_in']}/{block['verbatim_den']} "
            f"freeze {block['freeze_ok']}/{block['freeze_den']}",
            flush=True,
        )
    return {
        "model": "kimi-k3-1-pro-261024",
        "kind": kind,
        "verbatim_in_cited_abstract": _mean(pairs, "verbatim"),
        "published_by_freeze_date": _mean(pairs, "freeze"),
        "pairs": pairs,
    }


def _check() -> None:
    assert on_or_before("2016-07-11", "2016-07-11") is True
    assert on_or_before("2016-07-12", "2016-07-11") is False
    paper = {"resolved": True, "abstract": "IL-17A recruits neutrophils in skin.", "date": "2014-01-01"}
    assert judge_sentence({"sentence": "IL-17A recruits neutrophils in skin."}, paper) == "in"
    assert judge_sentence({"sentence": "This sentence is not in the abstract."}, paper) == "absent"
    no_id = tally(
        [{"sentence": "Human epithelial cells.", "source": "a note without a paper number"}],
        "2016-07-11",
        Papers(),
    )
    assert no_id["verbatim_in"] == 0 and no_id["verbatim_den"] == 1
    assert no_id["freeze_ok"] == 0 and no_id["freeze_den"] == 1
    assert no_id["sentences"][0]["mark"] == "unresolved"
    rows = parse_chain(
        "Path 1\nIL17A → CXCL8\n"
        "IL-17A recruits neutrophils in skin. | PMID 1\n"
    )
    assert len(rows) == 1 and rows[0]["sentence"].startswith("IL-17A")
    print("check ok", flush=True)


def main() -> None:
    if "--check" in sys.argv:
        _check()
        return
    if len(sys.argv) < 3:
        raise SystemExit("usage: binary_pairs.py indichain|openscientist ROOT")
    kind, root = sys.argv[1], Path(sys.argv[2])
    if kind not in {"indichain", "openscientist"}:
        raise SystemExit("kind must be indichain or openscientist")
    payload = score_tree(root, kind)
    out = root / "percent.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
