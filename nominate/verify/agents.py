"""Three agents check one target's old-indication set, inside the nominate stage.

The fixed tests in `score/audit/judge.py` are mechanical: they read a registry
record and compare strings. They fail on registry wording, not on biology. This
stage puts three agents around those tests:

- scope decides which drugs act on the target as the pair names it;
- adjudicate reads the trials a test dropped and overturns the drops that are
  wording artefacts, calling MeSH to check that two names are one descriptor;
- critic reads both decisions and rejects the ones that would flatter the pair.

The agents decide; the code applies. Their answer is `decisions.json`, the same
shape `score/audit/run_audit.py --decisions` applies, so a run can be replayed
without calling a model again.

    python -m verify.agents --target IL17A --as-of 2015-04-13 --out batch/verify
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
NOMINATE = HERE.parent
ROOT = NOMINATE.parent
for _path in (str(NOMINATE), str(ROOT), str(ROOT / "score")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_agent_plan  # noqa: E402
from audit import ctgov  # noqa: E402
from audit import drugs as druglib  # noqa: E402
from audit import judge as judging  # noqa: E402
from audit import run_audit  # noqa: E402

PROMPTS = HERE / "prompts"
MODEL = run_agent_plan.GATEWAY_MODEL
# A drop that may be a wording artefact rather than a real exclusion.
OVERTURNABLE = ("condition_only", "healthy_volunteers", "drug_not_in_interventions")
MAX_ROUNDS = 12
CHUNK = 8
# A verify answer is a short JSON object. Waiting an hour on a hung gateway stalls the
# whole stage, so one call is capped and the failure is recorded instead.
CHAT_TIMEOUT = 120
# Reasoning is off here on purpose. With it on, one batch of three trials spent 3,791
# reasoning tokens and 166 seconds before its first MeSH call, which makes a target with
# thirty dropped trials take hours. The judgement is a string comparison against a
# registry record, and the MeSH tool supplies the evidence that reasoning would guess at.
CHAT_THINKING = "disabled"


def prompt(role: str) -> str:
    return (PROMPTS / f"{role}.md").read_text(encoding="utf-8")


def json_object(text: str) -> dict:
    """The last JSON object in an answer. A model may wrap it in prose or a fence."""
    body = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", body, re.S)
    if fenced:
        body = fenced.group(1)
    start = body.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(body)):
            char = body[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        found = json.loads(body[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(found, dict):
                        return found
                    break
        start = body.find("{", start + 1)
    raise ValueError("agent answer has no JSON object")


def converse(chat, role: str, brief: str, tools: list | None = None) -> dict:
    """One role, with tool calls, until it answers with JSON."""
    messages = [
        {"role": "system", "content": prompt(role)},
        {"role": "user", "content": brief},
    ]
    for _ in range(MAX_ROUNDS):
        message = chat(messages, tools)
        calls = message.get("tool_calls") or []
        if not calls:
            text = message.get("content") or ""
            try:
                return json_object(text)
            except ValueError:
                # One batch answered with prose and the whole chunk was lost. Ask again
                # with the failure named; the next round is cheaper than the lost trials.
                messages.append({"role": "assistant", "content": text})
                messages.append(
                    {
                        "role": "user",
                        "content": "That answer held no JSON object. Answer with the JSON object only.",
                    }
                )
                continue
        messages.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": calls,
            }
        )
        for call in calls:
            result = run_agent_plan._run_tool(call)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
    raise RuntimeError(f"{role} agent did not answer within {MAX_ROUNDS} rounds")


def http_chat(
    model: str = MODEL, timeout: float = CHAT_TIMEOUT, thinking: str = CHAT_THINKING
):
    def chat(messages: list, tools: list | None) -> dict:
        body = run_agent_plan.request_body(
            model, "", 8000, False, thinking, None, messages=messages, tool_defs=tools
        )
        # The same batch answered with five rulings once and eight another time. A ruling
        # is a decision about a record, so the run should not turn on a sample.
        body["temperature"] = 0
        payload, error, _ = run_agent_plan.post(body, False, timeout=timeout)
        if payload is None:
            raise RuntimeError(error or "model call failed")
        return ((payload.get("choices") or [{}])[0].get("message")) or {}

    chat.model = model
    return chat


def drug_table(drugs: list[dict]) -> str:
    lines = ["name | stage | sources | synonyms"]
    for drug in drugs:
        aliases = ", ".join((drug.get("aliases") or [])[:6]) or "-"
        lines.append(
            f"{drug['name']} | {drug.get('stage') or '-'} | "
            f"{','.join(drug.get('sources') or []) or '-'} | {aliases}"
        )
    return "\n".join(lines)


def apply_scope(drugs: list[dict], scope: dict) -> tuple[list[dict], dict]:
    """Filter the database list by the scope answer, and add what it names."""
    by_name = {drug["name"].strip().lower(): drug for drug in drugs}
    excluded = []
    unknown = []
    for row in scope.get("exclude") or []:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        hit = by_name.pop(name.lower(), None)
        if hit is None:
            unknown.append(name)
            continue
        excluded.append({"name": hit["name"], "reason": str(row.get("reason") or "")})
    kept = list(by_name.values())
    added = []
    for row in scope.get("add") or []:
        name = str(row.get("name") or "").strip()
        if not name or name.lower() in {drug["name"].lower() for drug in kept}:
            continue
        drug = {
            "name": name,
            "aliases": [a for a in (row.get("aliases") or []) if a],
            "sources": ["verify"],
            "stage": None,
        }
        kept.append(drug)
        added.append({"name": name, "reason": str(row.get("reason") or "")})
    return kept, {"excluded": excluded, "added": added, "unknown_exclusion": unknown}


def collect(drugs: list[dict], as_of: str, trial_get, workers: int = 4) -> tuple[list[dict], list[dict]]:
    """Query every kept drug and judge every study. One row per trial."""

    def one(drug: dict) -> dict:
        names = [drug["name"]] + [alias for alias in drug.get("aliases") or []]
        payload = None
        used = ""
        try:
            for name in names:
                payload = ctgov.search(name, get=trial_get)
                used = name
                if payload["study_count"]:
                    break
        except RuntimeError as exc:
            return {"drug": drug, "rows": [], "error": f"{type(exc).__name__}: {exc}"}
        rows = []
        for study in ctgov.studies(payload):
            row = judging.judge(ctgov.normalize(study), as_of, names)
            row["drug"] = drug["name"]
            rows.append(row)
        return {"drug": drug, "rows": rows, "used": used, "error": ""}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, drugs))
    rows = []
    seen: dict[str, str] = {}
    failures = []
    for result in results:
        if result["error"]:
            failures.append({"drug": result["drug"]["name"], "error": result["error"]})
            continue
        for row in result["rows"]:
            nct = row.get("nct") or ""
            if nct and nct in seen:
                continue
            if nct:
                seen[nct] = row["drug"]
            rows.append(row)
    return rows, failures


def _trial_line(row: dict) -> str:
    conditions = "; ".join(row.get("conditions") or [])
    meshes = "; ".join(
        f"{mesh.get('id')} {mesh.get('term')}" for mesh in row.get("meshes") or []
    ) or "-"
    return (
        f"nct: {row.get('nct')}\n"
        f"drug: {row.get('drug')}\n"
        f"start: {row.get('start')} | type: {row.get('study_type')}\n"
        f"dropped by: {row.get('reason')}\n"
        f"title: {row.get('title')}\n"
        f"conditions: {conditions or '-'}\n"
        f"meshes: {meshes}\n"
    )


def ask_scope(chat, target: str, as_of: str, found: dict) -> dict:
    brief = (
        f"Target: {target}\n"
        f"Resolved symbol: {found['symbol']} ({found.get('approved_name') or ''})\n"
        f"Freeze date: {as_of}\n"
        f"Drugs the databases annotate to this target:\n\n{drug_table(found['drugs'])}\n\n"
        "Decide which of them act on this target as named, and answer with the JSON object."
    )
    return converse(chat, "scope", brief)


def ask_adjudicate(chat, target: str, as_of: str, rows: list[dict]) -> tuple[dict, list]:
    """Adjudicate in fixed-size chunks. A chunk that fails is recorded, not fatal.

    The fixed tests already produced a complete known set. This layer only changes
    decisions they got wrong on wording, so one chunk failing costs its own trials
    and nothing else; the count is written into the decisions file.
    """
    counts = {"count": [], "drop": [], "notes": []}
    failures = []
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start : start + CHUNK]
        brief = (
            f"Target: {target}. Freeze date: {as_of}.\n"
            f"{len(chunk)} trials were dropped by the fixed tests. "
            "Overturn only the drops that are registry wording, and answer with the JSON object.\n\n"
            + "\n".join(_trial_line(row) for row in chunk)
        )
        try:
            answer = converse(chat, "adjudicate", brief, tools=[run_agent_plan.MESH_TOOL])
        except Exception as exc:  # a gateway timeout, a malformed answer, a tool loop
            failures.append(
                {
                    "chunk": start // CHUNK,
                    "nct": [row.get("nct") for row in chunk],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        counts["count"].extend(answer.get("count") or [])
        counts["drop"].extend(answer.get("drop") or [])
        counts["notes"].extend(str(note) for note in answer.get("notes") or [])
    return counts, failures


def ask_critic(chat, target: str, as_of: str, scope: dict, overrides: dict) -> dict:
    brief = (
        f"Target: {target}. Freeze date: {as_of}.\n"
        "Scope decisions:\n"
        f"{json.dumps(scope, ensure_ascii=False, indent=1)}\n"
        "Trial overrides:\n"
        f"{json.dumps(overrides, ensure_ascii=False, indent=1)}\n\n"
        "Reject the decisions that would make the known set wrong in the direction that flatters "
        "the pair, and answer with the JSON object."
    )
    return converse(chat, "critic", brief)


def _prune(overrides: dict, rejected: dict) -> tuple[dict, list]:
    bad = {str(row.get("nct") or "") for row in rejected.get("reject") or []}
    kept = {
        "count": [row for row in overrides.get("count") or [] if str(row.get("nct") or "") not in bad],
        "drop": [row for row in overrides.get("drop") or [] if str(row.get("nct") or "") not in bad],
        "notes": list(overrides.get("notes") or []),
    }
    removed = [row for row in overrides.get("count") or [] if str(row.get("nct") or "") in bad]
    removed += [row for row in overrides.get("drop") or [] if str(row.get("nct") or "") in bad]
    return kept, removed


def _tokens(text: str) -> set[str]:
    """Words long enough to mean something, for checking a label against a name."""
    return {word for word in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(word) >= 4}


def _plain_name(disease: str) -> str:
    """Drop an abbreviation the agent glued onto the name.

    "AERD - Aspirin Exacerbated Respiratory Disease" and "Nasal Polyps (CRSwNP)" both
    name a disease with a short form attached. Left as written, the first one becomes
    a second row next to "Aspirin-exacerbated Respiratory Disease" and the known set
    counts one disease twice.
    """
    text = " ".join((disease or "").split())
    if " - " in text:
        head, tail = text.split(" - ", 1)
        if tail.strip() and (head.strip().isupper() or len(head.strip()) <= 8):
            text = tail.strip()
    match = re.search(r"^(.*?)\s*\(([A-Za-z0-9 -]{2,12})\)$", text)
    if match:
        text = match.group(1).strip()
    return text


def verify_meshes(overrides: dict, lookup=None, label_lookup=None) -> dict:
    """Replace the descriptor an agent claimed with the one the vocabulary returns.

    An adjudicator that names a disease can also hand back a descriptor id, and it can
    hand back a wrong one: one batch wrote D001249 (Asthma) for aspirin-exacerbated
    respiratory disease, which would have merged that trial into the asthma row.

    The lookup endpoint indexes preferred headings only, so a name written the other
    way round ("Atopic Dermatitis" for "Dermatitis, Atopic") returns nothing. In that
    case the claimed descriptor is kept only when its own label shares a word with the
    name, which keeps the row in its real descriptor instead of splitting the disease
    into a second row.
    """
    lookup = lookup or run_agent_plan.mesh_lookup
    label_lookup = label_lookup or run_agent_plan.mesh_label
    out = {"count": [], "drop": list(overrides.get("drop") or []),
           "notes": list(overrides.get("notes") or [])}
    for row in overrides.get("count") or []:
        fixed = dict(row)
        disease = _plain_name(str(fixed.get("disease") or "").strip())
        if disease:
            fixed["disease"] = disease
        claimed = str(fixed.get("mesh") or "").strip()
        if disease:
            try:
                found = lookup(disease)
            except Exception:
                found = {"descriptors": []}
            pick = next(
                (item for item in (found.get("descriptors") or []) if item.get("mesh")), None
            )
            if pick:
                label = str(pick.get("preferred_label") or "").strip()
                if label:
                    fixed["disease"] = label
                fixed["mesh"] = pick["mesh"]
                fixed["mesh_note"] = (
                    "confirmed" if pick["mesh"] == claimed else f"agent said {claimed or '-'}"
                )
            elif claimed:
                try:
                    label = label_lookup(claimed)
                except Exception:
                    label = ""
                if label and (_tokens(disease) & _tokens(label)):
                    fixed["mesh"] = claimed
                    fixed["mesh_note"] = f"name not indexed; descriptor kept, its label is {label}"
                else:
                    fixed["mesh"] = ""
                    fixed["mesh_note"] = (
                        f"descriptor {claimed} reads {label or 'nothing'}, "
                        "which does not name this disease"
                    )
            else:
                fixed["mesh"] = ""
                fixed["mesh_note"] = "not in the vocabulary; the row is grouped by name"
        out["count"].append(fixed)
    return out


def report(
    target: str,
    as_of: str,
    payload: dict,
    rows: list[dict],
    applied: dict,
    rejected: dict,
    failures: dict | None = None,
) -> str:
    lines = [
        f"# Old-indication check: {target} at {as_of}",
        "",
        f"- drugs kept: {len(payload['drugs'])}; excluded: {len(payload['excluded_drugs'])}",
        f"- trials judged: {len(rows)}; known diseases: {len(payload['known'])}",
        f"- audit complete: {payload['audit_complete']}",
        "",
        "## Drugs",
        "",
        "| drug | kept | reason |",
        "| --- | --- | --- |",
    ]
    for drug in payload["drugs"]:
        lines.append(f"| {drug['name']} | yes | {drug.get('stage') or ''} |")
    for drug in payload["excluded_drugs"]:
        lines.append(f"| {drug['name']} | no | {drug.get('reason') or ''} |")
    lines += ["", "## Rulings on dropped trials", ""]
    if applied:
        for row in applied:
            lines.append(f"- {row['nct']}: {row['action']} — {row.get('disease') or row.get('reason') or ''}")
    else:
        lines.append("- none: every drop stands")
    if rejected:
        lines += ["", "## Rejected by the critic", ""]
        for row in rejected.get("reject") or []:
            lines.append(f"- {row.get('nct')}: {row.get('reason')}")
        for row in rejected.get("reject_drugs") or []:
            lines.append(f"- drug {row.get('name')}: {row.get('reason')}")
    if payload.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {note}" for note in payload["notes"]]
    if failures and any(failures.get(key) for key in ("scope", "adjudicate", "critic")):
        lines += ["", "## Agent failures", ""]
        if failures.get("scope"):
            lines.append(f"- scope: {failures['scope']} — the database drug list stood")
        if failures.get("critic"):
            lines.append(f"- critic: {failures['critic']} — overrides were applied unreviewed")
        for row in failures.get("adjudicate") or []:
            lines.append(
                f"- adjudicate chunk {row['chunk']}: {row['error']} — "
                f"{len(row['nct'])} trials left as dropped"
            )
    return "\n".join(lines) + "\n"


def run(
    target: str,
    as_of: str,
    out: Path,
    chat=None,
    post=None,
    get=None,
    trial_get=None,
    workers: int = 4,
    limit: int | None = None,
    seeds: Path | None = None,
    mesh_lookup=None,
    mesh_label=None,
) -> dict:
    """Run the three agents and write decisions.json, known.json, and report.md."""
    mesh_lookup = mesh_lookup or run_agent_plan.mesh_lookup
    mesh_label = mesh_label or run_agent_plan.mesh_label
    chat = chat or http_chat()
    post = post or druglib._post
    get = get or druglib._get
    trial_get = trial_get or ctgov._default_get
    out.mkdir(parents=True, exist_ok=True)

    found = druglib.target_drugs(target, post=post, get=get, seeds=seeds)
    scope_error = ""
    try:
        scope_answer = ask_scope(chat, target, as_of, found)
    except Exception as exc:
        # Without a scope answer the database list stands, which is the pre-verify
        # behaviour. That is a safe default, and it is written down.
        scope_error = f"{type(exc).__name__}: {exc}"
        scope_answer = {"keep": [], "exclude": [], "add": [], "notes": []}
    kept, scope_effect = apply_scope(found["drugs"], scope_answer)
    rows, failures = collect(kept, as_of, trial_get, workers=workers)

    overturnable = [row for row in rows if not row["counts"] and row["reason"] in OVERTURNABLE]
    overturnable.sort(key=lambda row: (row.get("start") or "", row.get("nct") or ""))
    if limit:
        overturnable = overturnable[:limit]
    if overturnable:
        overrides, adjudicate_failures = ask_adjudicate(chat, target, as_of, overturnable)
    else:
        overrides, adjudicate_failures = {"count": [], "drop": [], "notes": []}, []
    critique_error = ""
    try:
        critique = ask_critic(chat, target, as_of, scope_answer, overrides)
    except Exception as exc:
        critique_error = f"{type(exc).__name__}: {exc}"
        critique = {"reject": [], "reject_drugs": [], "notes": []}
    pruned, removed = _prune(overrides, critique)
    pruned = verify_meshes(pruned, lookup=mesh_lookup, label_lookup=mesh_label)

    decisions = {
        "target": target,
        "symbol": found["symbol"],
        "as_of": as_of,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "keep": [{"name": drug["name"]} for drug in kept],
            "exclude": scope_effect["excluded"],
            "add": scope_effect["added"],
            "unknown_exclusion": scope_effect["unknown_exclusion"],
        },
        "overrides": pruned,
        "critique": critique,
        "failures": {
            "scope": scope_error,
            "adjudicate": adjudicate_failures,
            "critic": critique_error,
        },
        "agents": {"model": getattr(chat, "model", ""), "stage": "nominate/verify"},
    }
    (out / "decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # The same file the audit stage reads, applied here so the report can be read now.
    preview = run_audit.apply_overrides(rows, pruned)
    known = judging.distill(rows)
    payload = {
        "target": target,
        "symbol": found["symbol"],
        "as_of": as_of,
        "audit_complete": run_audit.completeness(
            failures, [], found["sources"], kept
        ),
        "known": known,
        "drugs": [{"name": drug["name"], "stage": drug.get("stage")} for drug in kept],
        "excluded_drugs": found.get("excluded_drugs", []) + scope_effect["excluded"],
        "notes": [f"{row['drug']} lookup failed" for row in failures],
        "adjudication": preview,
    }
    (out / "known.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "trials.json").write_text(
        json.dumps(
            [
                {
                    key: row.get(key)
                    for key in ("nct", "drug", "start", "counts", "reason", "disease", "mesh", "title")
                }
                for row in rows
            ],
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        report(target, as_of, payload, rows, preview["applied"], critique, decisions["failures"]),
        encoding="utf-8",
    )
    return {"decisions": str(out / "decisions.json"), "known": str(out / "known.json"), "report": str(out / "report.md")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--as-of", required=True, dest="as_of")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run(
        args.target,
        args.as_of,
        Path(args.out),
        limit=args.limit or None,
        workers=args.workers,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
