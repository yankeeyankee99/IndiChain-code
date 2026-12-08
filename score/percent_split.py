"""Split the three percentages into a composition and a leakage rate.

New definitions
---------------
coverage           = (verbatim + absent) / stored        # can the sentence be
                                                         # resolved to one record
verbatim_resolved  = verbatim / (verbatim + absent)      # of the resolved ones,
                                                         # how many are a span of
                                                         # the cited abstract
leakage            = post-freeze / verbatim              # of the verified quotes,
                                                         # how many cite a source
                                                         # published after the
                                                         # freeze date
The old figures divided by every stored sentence, so an unidentifiable sentence
was counted as a failed quote AND as a failed freeze date. This script keeps the
joint distribution instead of only the marginals.

Usage
-----
    python percent_split.py [out.json]
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import bench_percent as bp
from bench_percent import PAIRS, Papers, identifiers, indichain_sentences, judge_sentence, on_or_before, parse_chain

# Supplied at run time; falls back to a relative path.
ROOT = Path(os.environ.get("INDICHAIN_DRYLAB", "data/dry-lab-data"))
MECH = ROOT / "IndiChain-mechanism"

CONTROLS = {
    "GPT-6": (ROOT / "verification-controls" / "GPT-6", "chain.txt"),
    "GLM-5.3": (ROOT / "verification-controls" / "GLM-5.3", "chain.txt"),
    "DeepSeek-V4-Pro": (ROOT / "verification-controls" / "DeepSeek-V4-Pro", "chain.txt"),
    "Qwen3.7": (ROOT / "verification-controls" / "Qwen3.7", "chain.txt"),
    "Kimi K3.1 Pro": (ROOT / "verification-controls" / "Kimi K3.1 Pro", "chain.txt"),
    "OpenScientist": (ROOT / "OpenScientist" / "DeepSeek-V4-Pro", "chain-report.md"),
}

AS_OF = {slug: as_of for slug, as_of, *_ in PAIRS}
ORDER = [slug for slug, *_ in PAIRS if slug != "kv1.3-igan"]


def tally(rows: list[dict], as_of: str, papers: Papers) -> dict:
    unique = {}
    for row in rows:
        doi, pmid = row.get("doi", ""), row.get("pmid", "")
        key = (doi, pmid, "" if doi or pmid else (row.get("source") or ""))
        row["_key"] = key
        unique[key] = key
    resolved = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(papers.resolve, doi, pmid, source): (doi, pmid, source)
            for doi, pmid, source in unique.values()
            if doi or pmid or source
        }
        for future in as_completed(futures):
            resolved[futures[future]] = future.result()

    counts = Counter()
    for row in rows:
        paper = resolved.get(row["_key"], {"resolved": False, "date": ""})
        mark = judge_sentence(row, paper)
        counts["stored"] += 1
        if mark == "in":
            counts["verbatim"] += 1
            if not paper.get("resolved"):
                counts["verbatim_no_source"] += 1
                continue
            verdict = on_or_before(paper.get("date") or "", as_of)
            if verdict is True:
                counts["verbatim_pre"] += 1
            elif verdict is False:
                counts["verbatim_post"] += 1
            else:
                counts["verbatim_undated"] += 1
        elif mark == "absent":
            counts["absent"] += 1
        else:
            counts["unresolved"] += 1
    return dict(counts)


def block(counts: dict) -> dict:
    stored = counts.get("stored", 0)
    verbatim = counts.get("verbatim", 0)
    absent = counts.get("absent", 0)
    resolved = verbatim + absent
    pre = counts.get("verbatim_pre", 0)
    post = counts.get("verbatim_post", 0)
    return {
        "stored": stored,
        "verbatim": verbatim,
        "absent": absent,
        "unresolved": counts.get("unresolved", 0),
        "resolved": resolved,
        "coverage": round(resolved / stored * 100, 1) if stored else None,
        "verbatim_resolved": round(verbatim / resolved * 100, 1) if resolved else None,
        "verbatim_pre": pre,
        "verbatim_post": post,
        "verbatim_undated": counts.get("verbatim_undated", 0),
        "leakage": round(post / verbatim * 100, 1) if verbatim else None,
    }


def main() -> None:
    papers = Papers()
    systems: dict[str, dict] = {}

    # IndiChain
    pairs = []
    for slug in ORDER:
        axis = MECH / {
            "il17a-hidradenitis": "IL17A-hidradenitis-suppurativa",
            "il4r-eoe": "IL4R-eosinophilic-esophagitis",
            "il4r-bullous": "IL4R-bullous-pemphigoid",
            "cfb-igan": "CFB-IgA-nephropathy",
            "c5-mg": "C5-myasthenia-gravis",
            "c5-nmo": "C5-neuromyelitis-optica",
            "tslp-nasal-polyps": "TSLP-chronic-rhinosinusitis-with-nasal-polyps",
        }[slug] / "axes.json"
        rows = indichain_sentences(axis, distinct=True)
        b = block(tally(rows, AS_OF[slug], papers))
        b.update(slug=slug, as_of=AS_OF[slug],
                 instances=len(indichain_sentences(axis, distinct=False)))
        pairs.append(b)
        print(f"IndiChain {slug:22s} {b}", flush=True)
    systems["IndiChain"] = {"pairs": pairs}

    # Controls
    for name, (folder, fname) in CONTROLS.items():
        pairs = []
        for slug in ORDER:
            path = folder / slug / fname
            if not path.is_file():
                print(f"{name} {slug}: missing {path}", flush=True)
                continue
            rows = parse_chain(path.read_text(encoding="utf-8"))
            for row in rows:
                doi, pmid = identifiers(row.get("source", ""))
                row["doi"], row["pmid"] = doi, pmid
            b = block(tally(rows, AS_OF[slug], papers))
            b.update(slug=slug, as_of=AS_OF[slug])
            pairs.append(b)
            print(f"{name} {slug:22s} {b}", flush=True)
        systems[name] = {"pairs": pairs}

    # Means over the six pairs that keep a chain once CFB-IgAN is dropped
    six = [s for s in ORDER if s != "cfb-igan"]
    table = []
    for name, data in systems.items():
        kept = [p for p in data["pairs"] if p["slug"] in six]
        if not kept:
            continue
        mean = lambda k: round(sum(p[k] for p in kept if p[k] is not None) / len(kept), 1)  # noqa: E731
        pooled_stored = sum(p["stored"] for p in kept)
        pooled_res = sum(p["resolved"] for p in kept)
        pooled_verb = sum(p["verbatim"] for p in kept)
        pooled_post = sum(p["verbatim_post"] for p in kept)
        table.append({
            "system": name,
            "pairs": len(kept),
            "stored": pooled_stored,
            "resolved": pooled_res,
            "verbatim": pooled_verb,
            "unresolved": sum(p["unresolved"] for p in kept),
            "coverage_mean": mean("coverage"),
            "verbatim_resolved_mean": mean("verbatim_resolved"),
            "leakage_mean": mean("leakage"),
            "coverage_pooled": round(pooled_res / pooled_stored * 100, 1),
            "verbatim_resolved_pooled": round(pooled_verb / pooled_res * 100, 1),
            "leakage_pooled": round(pooled_post / pooled_verb * 100, 1),
        })

    print()
    header = f"{'system':18s}{'pairs':>6s}{'stored':>8s}{'resolv':>8s}{'verb':>7s}{'unres':>7s}{'cov%':>7s}{'verb%':>7s}{'leak%':>7s}"
    print(header)
    for row in table:
        print(f"{row['system']:18s}{row['pairs']:6d}{row['stored']:8d}{row['resolved']:8d}"
              f"{row['verbatim']:7d}{row['unresolved']:7d}{row['coverage_pooled']:7.1f}"
              f"{row['verbatim_resolved_pooled']:7.1f}{row['leakage_pooled']:7.1f}")

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("audit/fig2_split.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"systems": systems, "six_pair_table": table}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
