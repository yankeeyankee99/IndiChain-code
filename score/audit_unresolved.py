"""Reproduce where the unverified chain sentences sit on their axes.

The verbatim metric counts a sentence as unresolved when its own row carries no
DOI and no PMID, so no bibliographic record can be resolved from that row. This
script does not re-score anything: it re-reads the stored axes, applies the same
sentence selection as `bench_percent.indichain_sentences`, and reports the
position of every unresolved sentence inside its axis.

Position terms used here:
  first  - the first displayed hop of the axis (target -> first node)
  middle - any hop between the first one and the disease link
  join   - the last displayed hop, which connects the final node to the disease

Usage:
    python audit_unresolved.py <root-with-pair-folders> [out.json]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_percent as bp  # noqa: E402


def positions(payload: dict) -> dict[tuple, str]:
    pos = {}
    for axis_n, axis in enumerate(payload.get("axes") or [], 1):
        hops = bp._display_hops(axis, payload.get("joins") or [])
        for index, hop in enumerate(hops):
            if index == 0:
                kind = "first"
            elif index == len(hops) - 1:
                kind = "join"
            else:
                kind = "middle"
            pos[(axis_n, str(hop.get("left") or ""), str(hop.get("right") or ""))] = kind
    return pos


def audit_pair(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = bp.indichain_sentences(path)
    pos = positions(payload)
    unresolved = [r for r in rows if not r["doi"] and not r["pmid"]]
    counts = Counter(pos.get((r["path"], r["left"], r["right"]), "unknown") for r in unresolved)
    per_axis = Counter(r["path"] for r in unresolved)
    axes = len(payload.get("axes") or [])
    return {
        "pair": path.parent.name,
        "axes": axes,
        "shown": len(rows),
        "unresolved": len(unresolved),
        "by_position": {k: counts.get(k, 0) for k in ("first", "middle", "join", "unknown")},
        "per_axis": dict(sorted(per_axis.items())),
        "two_per_axis": all(per_axis.get(n, 0) == 2 for n in range(1, axes + 1)),
        "examples": [
            {"axis": r["path"], "left": r["left"], "right": r["right"], "sentence": r["sentence"][:120]}
            for r in unresolved[:3]
        ],
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: audit_unresolved.py ROOT [OUT.json]")
    root = Path(sys.argv[1])
    pairs = [audit_pair(p) for p in sorted(root.glob("*/axes.json"))]
    total = Counter()
    for row in pairs:
        total["shown"] += row["shown"]
        total["unresolved"] += row["unresolved"]
        for key, value in row["by_position"].items():
            total[key] += value
        print(f"{row['pair']:<46} shown={row['shown']:>4} unresolved={row['unresolved']:>3} "
              f"first={row['by_position']['first']:>2} middle={row['by_position']['middle']:>2} "
              f"join={row['by_position']['join']:>2} two-per-axis={row['two_per_axis']}")
    print(f"{'TOTAL':<46} shown={total['shown']:>4} unresolved={total['unresolved']:>3} "
          f"first={total['first']:>2} middle={total['middle']:>2} join={total['join']:>2}")
    payload = {"root": str(root), "pairs": pairs,
               "total": {k: total[k] for k in ("shown", "unresolved", "first", "middle", "join", "unknown")}}
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written {sys.argv[2]}")


if __name__ == "__main__":
    main()
