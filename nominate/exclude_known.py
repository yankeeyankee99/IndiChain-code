"""Drop known indications from a nomination top5, using the audited known set.

This runs inside the nomination stage, after merge writes its top5 and before
mesh/chain. The known set for a pair is the object `run_audit` produces from
ClinicalTrials.gov for that pair's target and freeze date; it is the same
objective, registry-derived collection the scoring side reads, so nomination
side (exclude) and scoring side (audit) agree on what "already an indication"
means. Reading the same audited set keeps the two stages consistent and stays
fast -- no registry call is repeated here.

A nominated disease is dropped when it matches the known set by name, alias, or
MeSH (the `is_known` test). The survivors are the new-indication top5, not
padded to five.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "score"
for _p in (str(ROOT / "nominate"), str(SCORE), str(SCORE / "audit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from assess import is_known, known_names  # noqa: E402


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in text.strip()) or "target"


def _find_known(target: str, as_of: str) -> dict:
    """The audited known set for (target, as_of), matched by its own fields.

    File names are not trusted: some are legacy (no as-of suffix) and some use a
    gene symbol (SLC5A2 for SGLT2). The file's own `target` and `as_of` fields
    are the source of truth, so a pair is looked up by content.
    """
    target_k = _slug(target)
    norm_t = lambda s: (s or "").replace("-", "").replace(" ", "").lower()
    for path in sorted((SCORE / "known").glob("*.json")):
        if any(k in path.name for k in ("_audit", "freeze-bak", "manual-bak")):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(data.get("as_of") or "") != as_of:
            continue
        t = data.get("target") or data.get("symbol") or ""
        if norm_t(t) == norm_t(target) or _slug(t) == target_k:
            return data
    return {"known": []}


def _read_top5(batch: Path) -> list[dict]:
    top5_json = batch / "nominate" / "top5.json"
    if not top5_json.is_file():
        return []
    payload = json.loads(top5_json.read_text(encoding="utf-8"))
    rows = payload.get("candidates") or []
    out = []
    for row in rows:
        name = str(row.get("name") or row.get("disease") or row.get("canonical_name") or "").strip()
        if not name:
            continue
        out.append({
            "name": name,
            "mesh": str(row.get("mesh") or ""),
            "group_id": row.get("group_id") or "",
        })
    return out


def exclude_known_batch(batch: Path) -> dict:
    top5_json = batch / "nominate" / "top5.json"
    if not top5_json.is_file():
        raise SystemExit("exclude needs a merge top5.json first; run --stage merge")
    meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    target = str(meta.get("target") or "")
    as_of = str(meta.get("as_of") or "")
    if not target or not as_of:
        raise SystemExit("exclude failed: batch.json needs both target and as_of")

    known = _find_known(target, as_of)
    names = known_names(known)

    candidates = _read_top5(batch)
    if not candidates:
        raise SystemExit(f"exclude: no candidates in {top5_json}")

    excluded: list[dict] = []
    kept: list[dict] = []
    for row in candidates:
        if is_known({"name": row["name"], "mesh": row["mesh"]}, names):
            excluded.append(row)
        else:
            kept.append(row)
            if len(kept) == 5:
                break

    report = {
        "target": target,
        "as_of": as_of,
        "excluded": excluded,
        "kept": kept,
        "known_definition": (
            "the audited known set for this target and freeze date: a drug "
            "developed against the target had an interventional patient trial, "
            "with a treatment or prevention primary purpose, naming the disease "
            "in the title, started before the freeze date"
        ),
    }
    _write(batch, report)
    return report


def _write(batch: Path, report: dict) -> None:
    nom = batch / "nominate"
    kept = report["kept"]
    filtered = {
        "source": str(nom / "top5.json"),
        "want": 5,
        "target": report["target"],
        "as_of": report["as_of"],
        "excluded_count": len(report.get("excluded") or []),
        "candidates": kept,
        "excluded": report.get("excluded") or [],
    }
    (nom / "top5_filtered.json").write_text(
        json.dumps(filtered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = ["# New-indication top5 (known excluded)", ""]
    for i, row in enumerate(kept, 1):
        mesh = f" ({row['mesh']})" if row.get("mesh") else ""
        md.append(f"{i}. {row['name']}{mesh}")
    (nom / "top5_filtered.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (nom / "exclude_known.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"exclude {report['target']} {report['as_of']}: "
        f"{len(report.get('excluded') or [])} known dropped, {len(kept)} kept",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    exclude_known_batch(Path(args.batch))