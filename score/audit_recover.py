"""Can the chain sentences that carry no identifier be recovered from the stored pools?

The question is not whether the sentence text appears somewhere else. It is whether
the existing scoring path, given the identifier found for that text, returns the same
verdict it would have returned had the identifier been kept at extraction time. A
recovery counts only when that round trip reproduces verbatim membership in the cited
abstract; anything else is a different paper quoting the same wording.

Usage:
    python audit_recover.py <mechanism-root> <output.json> [pool-root]
"""

from __future__ import annotations

import collections
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_percent as bp  # noqa: E402

SEVEN = [
    "IL4R-eosinophilic-esophagitis",
    "TSLP-chronic-rhinosinusitis-with-nasal-polyps",
    "CFB-IgA-nephropathy",
    "IL17A-hidradenitis-suppurativa",
    "C5-neuromyelitis-optica",
    "IL4R-bullous-pemphigoid",
    "C5-myasthenia-gravis",
]


def pool_index(pattern: str) -> dict[str, set[tuple[str, str]]]:
    """Every stored sentence that already carries a public identifier."""
    index: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    for path in glob.glob(pattern, recursive=True):
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for row in payload:
            if not isinstance(row, dict):
                continue
            text = str(row.get("sentence") or "").strip()
            doi = str(row.get("doi") or "").strip().lower()
            pmid = str(row.get("pmid") or "").strip()
            if text and (doi or pmid):
                index[text].add((doi, pmid))
    return index


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    pool_pattern = sys.argv[3] if len(sys.argv) > 3 else str(
        root.parents[2] / "10.29调整推理过程" / "**" / "sentences.json"
    )

    index = pool_index(pool_pattern)
    unresolved: list[tuple[str, dict]] = []
    shown = 0
    for name in SEVEN:
        for row in bp.indichain_sentences(root / name / "axes.json"):
            shown += 1
            if not row["doi"] and not row["pmid"]:
                unresolved.append((name, row))

    unique, ambiguous, absent = [], 0, 0
    for name, row in unresolved:
        hits = index.get(row["sentence"].strip(), set())
        if len(hits) == 1:
            unique.append((name, row, *next(iter(hits))))
        elif len(hits) > 1:
            ambiguous += 1
        else:
            absent += 1

    papers = bp.Papers()

    def check(item):
        name, row, doi, pmid = item
        record = papers.resolve(doi, pmid, "")
        mark = bp.judge_sentence({"sentence": row["sentence"]}, record)
        return {
            "pair": name,
            "left": row["left"],
            "right": row["right"],
            "doi": doi,
            "pmid": pmid,
            "mark": mark,
            "resolved": bool(record.get("resolved")),
            "date": record.get("date") or "",
            "sentence": row["sentence"][:240],
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        checked = list(pool.map(check, unique))

    verdicts = collections.Counter(row["mark"] for row in checked)
    report = {
        "shown": shown,
        "unresolved": len(unresolved),
        "text_found_once": len(unique),
        "text_found_twice_or_more": ambiguous,
        "text_not_found": absent,
        "verdicts_after_round_trip": dict(verdicts),
        "recoverable": verdicts.get("in", 0),
        "recoverable_share_of_unresolved": round(100 * verdicts.get("in", 0) / max(1, len(unresolved)), 1),
        "rows": checked,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"shown {shown} unresolved {len(unresolved)} "
        f"text-unique {len(unique)} ambiguous {ambiguous} not-found {absent}",
        flush=True,
    )
    print(f"round trip verdicts {dict(verdicts)}", flush=True)
    print(f"recoverable {report['recoverable']} ({report['recoverable_share_of_unresolved']}%)", flush=True)


if __name__ == "__main__":
    main()
