"""Audit one target against one freeze date and write its known-indication set.

Input is the pair the nomination stage already has: a target and a freeze date.
Everything else is queried.

    python score/audit/run_audit.py --target CTSC --as-of 2017-10-31

Steps, each one visible in the written file:

1. Resolve the target to an Ensembl id, then collect the drugs developed against
   it from Open Targets, ChEMBL, and `score/audit/seeds.json`.
2. Query ClinicalTrials.gov for each drug and follow every page. The raw pages
   are stored under `score/known/_audit/<symbol>-<as_of>/`, one file per drug.
3. Judge each study with `judge.judge`. A study counts only when it is
   interventional, started before the freeze date, is not a healthy-volunteer
   study, names the drug, and names the disease in the title. A decision file
   written by the verify stage (`nominate/verify`) can keep or drop a named
   trial, and the reason it gives is stored in `adjudication`.
4. Write `score/known/<symbol>-<as_of>.json` with `audit_complete`.

`audit_complete` is false when a drug lookup failed or a result set was cut at
the page limit. Scoring reads that flag and leaves novelty unread instead of
counting the pair as new.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORE = HERE.parent
ROOT = SCORE.parent
sys.path.insert(0, str(SCORE))
sys.path.insert(0, str(HERE))

from audit import ctgov  # noqa: E402
from audit import drugs as druglib  # noqa: E402
from audit import judge as judging  # noqa: E402


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-") or "target"


def completeness(failed: list, truncated: list, sources: dict, drugs: list) -> bool:
    """A set is complete only when nothing was missing from the retrieval."""
    return not failed and not truncated and not sources.get("chembl_error") and bool(drugs)


def load_decisions(path) -> dict:
    """Read a verify-stage decision file: drug scope plus per-trial overrides."""
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def apply_overrides(rows: list[dict], overrides: dict) -> dict:
    """Let the adjudicator keep or drop a named trial, with its reason kept.

    The four tests stay the default. An override exists for the cases where a
    registry writes a different descriptor, a misspelling, or a healthy-volunteer
    flag on a patient study; each one carries the reason it was made, and each one
    is recorded in the written file, so the default can be restored by deleting
    the decision rather than editing code.
    """
    keep = {str(row.get("nct") or ""): row for row in overrides.get("count") or []}
    drop = {str(row.get("nct") or ""): row for row in overrides.get("drop") or []}
    by_nct = {row.get("nct") or "": row for row in rows}
    applied = []
    skipped = []
    for nct, override in keep.items():
        row = by_nct.get(nct)
        if not row or not override.get("disease"):
            skipped.append({"nct": nct, "reason": "not among the queried trials, or no disease named"})
            continue
        if row.get("counts"):
            continue
        row.update(
            {
                "counts": True,
                "reason": "adjudicated_count",
                "disease": override["disease"],
                "mesh": override.get("mesh") or "",
                "basis": "adjudicated: " + str(override.get("reason") or "no reason given"),
            }
        )
        row["evidence"] = (
            f"{nct}; adjudicated count despite {row.get('reason_before') or 'the default tests'}: "
            f"{override.get('reason') or 'no reason given'}"
        )
        applied.append({"nct": nct, "action": "count", "disease": override["disease"]})
    for nct, override in drop.items():
        row = by_nct.get(nct)
        if not row:
            skipped.append({"nct": nct, "reason": "not among the queried trials"})
            continue
        if not row.get("counts"):
            continue
        row["reason_before"] = row.get("reason")
        row.update({"counts": False, "reason": "adjudicated_drop", "disease": ""})
        applied.append({"nct": nct, "action": "drop", "reason": override.get("reason") or ""})
    return {"applied": applied, "skipped": skipped}


def audit(
    target: str,
    as_of: str,
    out: Path | None = None,
    raw_root: Path | None = None,
    post=druglib._post,
    get=druglib._get,
    trial_get=ctgov._default_get,
    seeds: Path | None = None,
    workers: int = 4,
    compare: Path | None = None,
    decision_file: Path | None = None,
) -> dict:
    """Run the four steps and write the known file. Returns the written payload."""
    agreed = load_decisions(decision_file)
    scope = agreed.get("scope") or {}
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of or ""):
        raise ValueError("as_of must be YYYY-MM-DD")
    found = druglib.target_drugs(
        target,
        post=post,
        get=get,
        seeds=seeds,
        seed_patch={"include": scope.get("keep") or [], "exclude": scope.get("exclude") or []},
    )
    symbol = found["symbol"] or slug(target)
    key = f"{slug(symbol)}-{as_of}"
    raw_dir = (raw_root or (SCORE / "known" / "_audit")) / key
    raw_dir.mkdir(parents=True, exist_ok=True)

    decisions = []
    per_drug = []
    truncated = []
    failed = []
    seen_trials = {}

    def query(drug: dict) -> dict:
        names = [drug["name"]] + [a for a in drug.get("aliases") or []]
        payload = None
        query_used = ""
        error = ""
        for name in names:
            try:
                payload = ctgov.search(name, get=trial_get)
            except RuntimeError as exc:
                error = f"{type(exc).__name__}: {exc}"
                payload = None
                break
            query_used = name
            if payload["study_count"]:
                break
        return {"drug": drug, "payload": payload, "query": query_used, "error": error, "names": names}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(query, found["drugs"]))

    for result in results:
        drug = result["drug"]
        payload = result["payload"]
        if payload is None:
            if result["error"]:
                failed.append({"drug": drug["name"], "query": result["query"], "error": result["error"]})
            per_drug.append(
                {"name": drug["name"], "queried": result["query"], "studies": 0, "failed": bool(result["error"])}
            )
            continue
        (raw_dir / f"{slug(drug['name'])}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        if payload["truncated"]:
            truncated.append(drug["name"])
        trials = [ctgov.normalize(study) for study in ctgov.studies(payload)]
        counts = 0
        for trial in trials:
            nct = trial["nct"]
            if nct and nct in seen_trials:
                continue
            if nct:
                seen_trials[nct] = drug["name"]
            row = judging.judge(trial, as_of, result["names"])
            row["drug"] = drug["name"]
            decisions.append(row)
            counts += 1 if row["counts"] else 0
        per_drug.append(
            {
                "name": drug["name"],
                "queried": result["query"],
                "studies": payload["study_count"],
                "pages": payload["page_count"],
                "counted": counts,
                "sources": drug.get("sources") or [],
                "stage": drug.get("stage"),
            }
        )

    adjudicated = apply_overrides(decisions, agreed.get("overrides") or {})
    known = judging.distill(decisions)
    excluded = {}
    for row in decisions:
        if row["counts"]:
            continue
        excluded[row["reason"]] = excluded.get(row["reason"], 0) + 1

    complete = completeness(failed, truncated, found["sources"], found["drugs"])
    notes = []
    if not found["drugs"]:
        notes.append("no drug was found for this target; the empty set is a source gap, not evidence of novelty")
    if failed:
        notes.append(f"{len(failed)} drug lookup(s) failed; novelty is not scored")
    if truncated:
        notes.append("page limit reached for " + ", ".join(truncated))
    if found["sources"].get("chembl_error"):
        notes.append("chembl unavailable: " + found["sources"]["chembl_error"])
    if adjudicated["skipped"]:
        notes.append(f"{len(adjudicated['skipped'])} adjudication(s) applied to no queried trial")

    payload = {
        "target": found["target"],
        "symbol": found["symbol"],
        "approved_name": found["approved_name"],
        "ensembl": found["ensembl"],
        "uniprot": found["uniprot"],
        "as_of": as_of,
        "audit_complete": complete,
        "method": "score/audit/run_audit.py",
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "drugs": found["sources"],
            "trials": "clinicaltrials.gov/api/v2",
            "raw": str(raw_dir.relative_to(ROOT)) if raw_dir.is_relative_to(ROOT) else str(raw_dir),
        },
        "rules": {
            "design": "interventional",
            "purpose": "primary purpose is TREATMENT or PREVENTION (not basic science, supportive care, diagnostic, or other)",
            "start": "strictly before the freeze date; a trial starting on it is after it",
            "population": "not a healthy-volunteer study",
            "attribution": "drug named among interventions; disease named in the trial title",
        },
        "drugs": per_drug,
        "excluded_drugs": found.get("excluded_drugs") or [],
        "adjudication": {
            "file": str(decision_file) if decision_file else "",
            "applied": adjudicated["applied"],
            "skipped": adjudicated["skipped"],
        },
        "known": known,
        "condition_only": [
            {
                "nct": row["nct"],
                "condition": row.get("disease") or "",
                "title": row.get("title") or "",
                "drug": row.get("drug") or "",
            }
            for row in decisions
            if row.get("reason") == "condition_only"
        ],
        "compare": compare_known(known, compare) if compare else {},
        "excluded": excluded,
        "notes": notes,
        "failures": failed,
    }
    destination = out or (SCORE / "known" / f"{key}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload["path"] = str(destination)
    return payload


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _terms(row: dict) -> list[str]:
    return [row.get("name") or ""] + [str(alias) for alias in (row.get("aliases") or [])]


def _name_same(left: str, right: str) -> bool:
    left, right = _norm(left), _norm(right)
    if not left or not right:
        return False
    if left == right:
        return True
    if sorted(left.split()) == sorted(right.split()):
        return True
    short, long = sorted((left, right), key=len)
    return len(short) >= 5 and f" {short} " in f" {long} "


def _same(a: dict, b: dict) -> bool:
    """One descriptor, one shared trial, or one name or alias matching the other."""
    trials_a = {str(n) for n in ([a.get("nct")] if isinstance(a.get("nct"), str) else (a.get("nct") or [])) if n}
    trials_b = {str(n) for n in ([b.get("nct")] if isinstance(b.get("nct"), str) else (b.get("nct") or [])) if n}
    if trials_a & trials_b:
        return True
    mesh_a = str(a.get("mesh") or "").upper()
    mesh_b = str(b.get("mesh") or "").upper()
    if mesh_a and mesh_b:
        return mesh_a == mesh_b
    return any(_name_same(x, y) for x in _terms(a) for y in _terms(b))


def compare_known(known: list[dict], manual_path: Path) -> dict:
    """Diff an automated set against a file that was written by hand."""
    if not manual_path.is_file():
        return {"manual": str(manual_path), "missing": True}
    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    old = manual.get("known") or []
    matched_new = set()
    shared = []
    manual_only = []
    for row in old:
        hit = next((n for n, new in enumerate(known) if _same(row, new)), None)
        if hit is None:
            manual_only.append({"name": row.get("name"), "start": row.get("start")})
            continue
        matched_new.add(hit)
        shared.append({"manual": row.get("name"), "audit": known[hit]["name"], "start": known[hit]["start"]})
    audit_only = [
        {"name": row["name"], "start": row["start"], "mesh": row.get("mesh") or ""}
        for index, row in enumerate(known)
        if index not in matched_new
    ]
    return {
        "manual": str(manual_path),
        "audit_only": audit_only,
        "manual_only": manual_only,
        "shared": len(shared),
        "shared_rows": shared,
        "audit_count": len(known),
        "manual_count": len(old),
    }


def known_path(target: str, as_of: str) -> Path:
    """The file this audit writes for a pair, without running it."""
    return SCORE / "known" / f"{slug(target)}-{as_of}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--as-of", required=True, dest="as_of")
    parser.add_argument("--out", default="")
    parser.add_argument("--raw", default="")
    parser.add_argument("--compare", default="", help="a hand-written known file to diff against")
    parser.add_argument("--decisions", default="", help="a verify-stage decision file to apply")
    args = parser.parse_args()
    result = audit(
        args.target,
        args.as_of,
        out=Path(args.out) if args.out else None,
        raw_root=Path(args.raw) if args.raw else None,
        compare=Path(args.compare) if args.compare else None,
        decision_file=Path(args.decisions) if args.decisions else None,
    )
    print(
        f"{result['symbol']} {result['as_of']}: {len(result['drugs'])} drugs, "
        f"{len(result['known'])} known diseases, audit_complete={result['audit_complete']}"
    )
    for row in result["known"][:12]:
        print(f"  {row['start']}  {row['name']}  {row['mesh']}")
    diff = result.get("compare") or {}
    if diff and not diff.get("missing"):
        print(f"compare: audit {diff['audit_count']} vs manual {diff['manual_count']}, shared {diff['shared']}")
        for row in diff["audit_only"]:
            print(f"  + only audit:  {row['start']}  {row['name']}")
        for row in diff["manual_only"]:
            print(f"  - only manual: {row['start']}  {row['name']}")
    print(result["path"])


if __name__ == "__main__":
    main()
