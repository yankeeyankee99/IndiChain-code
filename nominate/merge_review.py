"""One semantic consolidation and top-five selection after five rounds.

The model reads all mechanism cards, merges names that denote the same disease,
and selects five concepts for mechanistic plausibility and coverage. It is not
asked to count votes. Code validates provenance and keeps the raw response; it
does not replace the model's disease-identity judgment with exact spelling.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from rounds import Card, cards_payload, load_runs, parse_cards

WANT = 5


class MergeError(RuntimeError):
    pass


def read_round_cards(batch: Path) -> dict[int, list[Card]]:
    runs = load_runs(batch)
    found: dict[int, list[Card]] = {}
    for run, _path, text in runs:
        found[run] = parse_cards(text, run)
    missing = [run for run, cards in found.items() if not cards]
    if missing:
        raise MergeError(
            "no mechanism cards in runs " + ", ".join(str(run) for run in missing)
        )
    return found


def merge_prompt(target: str, as_of: str, candidates: list[dict]) -> str:
    rows = json.dumps(candidates, ensure_ascii=False, indent=1)
    return f"""Target: {target}
Freeze date: {as_of}

You are consolidating candidate indications proposed in five complementary mechanism rounds. Read every candidate card. A disease reached independently from several different starting points has more mechanistic support than one reached from a single starting point. A familiar, approved, or trial-tested name is not more correct than an unfamiliar one.

Tasks:
1. Group candidate IDs that denote the same disease. Merge spelling variants, abbreviations, and explicitly qualified forms such as relapsed, refractory, or a named phenotype when they still denote the same disease. Do not merge a parent class with a specific disease. Do not merge two different diseases merely because they share an organ, mechanism, or parent. Use the card's mechanism and injury to decide.
2. Every candidate ID must appear in exactly one group. Do not drop a candidate.
3. Select five groups, or all groups if fewer than five exist, for the next mechanism-chain stage. Choose for a specific target-dependent mechanism, a coherent injury direction, specificity of the disease, and mechanistic support. A group reached from several different starting points may be preferred when mechanisms are otherwise comparable. Cover different frontiers or tissues where possible, but do not drop a mechanistically coherent group merely to make the five frontiers look different, and do not use alphabetical order as a tie-breaker. Do not prefer a disease because of an approval or trial after the freeze date.
4. The canonical name must be a specific disease, not a disease class. Keep the original names as member IDs; do not rewrite the cards.

Return JSON only, with no Markdown fence and no prose:
{{
  "groups": [
    {{
      "group_id": "G1",
      "canonical_name": "specific disease name",
      "member_ids": ["r1-01"],
      "same_disease_reason": "why these IDs are one disease; if only one member, say single candidate"
    }}
  ],
  "selected": [
    {{
      "group_id": "G1",
      "rationale": "why this disease should be tested next",
      "coverage_role": "the mechanism frontier or tissue this selection adds"
    }}
  ]
}}

Candidate cards:
{rows}
"""


def extract_json(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise MergeError("merge reply has no JSON object")
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MergeError(f"merge reply is not valid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise MergeError("merge reply must be a JSON object")
    return payload


def validate_merge(payload: dict, candidates: list[dict]) -> tuple[list[dict], list[str]]:
    errors: list[str] = []
    candidate_ids = [str(row.get("candidate_id") or "") for row in candidates]
    known = set(candidate_ids)
    groups = payload.get("groups")
    selected = payload.get("selected")
    if not isinstance(groups, list) or not groups:
        return [], ["groups must be a non-empty list"]
    if not isinstance(selected, list):
        return [], ["selected must be a list"]

    cleaned: list[dict] = []
    seen_ids: dict[str, str] = {}
    group_ids: set[str] = set()
    for index, raw in enumerate(groups, 1):
        if not isinstance(raw, dict):
            errors.append(f"group {index} is not an object")
            continue
        group_id = str(raw.get("group_id") or f"G{index}").strip()
        name = str(raw.get("canonical_name") or "").strip()
        members = raw.get("member_ids")
        if not name:
            errors.append(f"{group_id}: canonical_name is empty")
        if group_id in group_ids:
            errors.append(f"duplicate group_id {group_id}")
        group_ids.add(group_id)
        if not isinstance(members, list) or not members:
            errors.append(f"{group_id}: member_ids must be a non-empty list")
            members = []
        clean_members = []
        for member in members:
            key = str(member).strip()
            if key not in known:
                errors.append(f"{group_id}: unknown candidate id {key}")
                continue
            if key in seen_ids:
                errors.append(f"{key} appears in both {seen_ids[key]} and {group_id}")
                continue
            seen_ids[key] = group_id
            clean_members.append(key)
        cleaned.append(
            {
                "group_id": group_id,
                "canonical_name": name,
                "member_ids": clean_members,
                "same_disease_reason": str(raw.get("same_disease_reason") or "").strip(),
            }
        )
    missing = sorted(known - set(seen_ids))
    if missing:
        errors.append("candidate IDs not assigned to a group: " + ", ".join(missing))

    expected = min(WANT, len(cleaned))
    if len(selected) != expected:
        errors.append(f"selected must contain {expected} groups, got {len(selected)}")
    picked: list[dict] = []
    picked_groups: set[str] = set()
    by_id = {group["group_id"]: group for group in cleaned}
    for index, raw in enumerate(selected, 1):
        if not isinstance(raw, dict):
            errors.append(f"selection {index} is not an object")
            continue
        group_id = str(raw.get("group_id") or "").strip()
        if group_id not in by_id:
            errors.append(f"selection {index}: unknown group_id {group_id}")
            continue
        if group_id in picked_groups:
            errors.append(f"selection {index}: duplicate group_id {group_id}")
            continue
        picked_groups.add(group_id)
        group = by_id[group_id]
        picked.append(
            {
                **group,
                "rank": len(picked) + 1,
                "rationale": str(raw.get("rationale") or "").strip(),
                "coverage_role": str(raw.get("coverage_role") or "").strip(),
            }
        )
    return picked if not errors else [], errors


def _call_model(prompt: str, model: str) -> str:
    from run_agent_plan import message_parts, post, request_body

    payload, error, _elapsed = post(
        request_body(model, prompt, 32000, False, "enabled", None),
        False,
    )
    if payload is None:
        raise MergeError(error or "merge model call failed")
    content, _reasoning, finish = message_parts(payload)
    if finish != "stop" or not content.strip():
        raise MergeError("merge model did not return a final answer")
    return content


def _select(payload: dict, prompt: str, call) -> tuple[list[dict], dict[str, dict], str]:
    candidate_rows = payload["candidates"]
    first = call(prompt)
    try:
        parsed = extract_json(first)
        picked, errors = validate_merge(parsed, candidate_rows)
    except MergeError as exc:
        parsed = {}
        picked, errors = [], [str(exc)]
    if picked:
        return picked, parsed, first
    repair = (
        prompt
        + "\n\nYour previous reply failed validation:\n- "
        + "\n- ".join(errors)
        + "\n\nPrevious reply:\n"
        + first
        + "\n\nReturn a complete corrected JSON object only. Assign every candidate ID exactly once."
    )
    second = call(repair)
    parsed = extract_json(second)
    picked, errors = validate_merge(parsed, candidate_rows)
    if errors:
        raise MergeError("merge reply failed validation: " + "; ".join(errors))
    return picked, parsed, second


def _mesh_for(name: str) -> tuple[str, str]:
    try:
        from run_agent_plan import mesh_lookup

        found = mesh_lookup(name)
    except Exception:  # noqa: BLE001 — metadata failure never drops a selected candidate
        return "", ""
    descriptors = found.get("descriptors") or []
    if found.get("error") or len(descriptors) != 1:
        return "", ""
    row = descriptors[0]
    return str(row.get("mesh") or ""), str(row.get("preferred_label") or name)


def _members(card_by_id: dict[str, dict], ids: list[str]) -> list[dict]:
    return [card_by_id[key] for key in ids if key in card_by_id]


def build_top5(picked: list[dict], cards: list[dict], lookup=None) -> list[dict]:
    """Turn model-selected groups into candidates. MeSH is optional metadata."""
    finder = lookup or _mesh_for
    by_id = {row["candidate_id"]: row for row in cards}
    result = []
    for group in picked:
        members = _members(by_id, group["member_ids"])
        original_names = []
        for row in members:
            name = str(row.get("disease") or "")
            if name and name.casefold() not in {item.casefold() for item in original_names}:
                original_names.append(name)
        mesh, mesh_label = finder(group["canonical_name"])
        mechanics = []
        for row in members:
            mechanism = {
                "frontier": row.get("mechanism_frontier") or "",
                "target_dependent_mechanism": row.get("target_dependent_mechanism") or "",
                "ongoing_injury": row.get("ongoing_injury") or "",
                "therapeutic_direction": row.get("therapeutic_direction") or "",
            }
            if mechanism not in mechanics:
                mechanics.append(mechanism)
        result.append(
            {
                "rank": group["rank"],
                "name": group["canonical_name"],
                "mesh": mesh,
                "mesh_label": mesh_label,
                "member_ids": group["member_ids"],
                "aliases": original_names,
                "source_runs": sorted({int(row["round"]) for row in members}),
                "same_disease_reason": group["same_disease_reason"],
                "rationale": group["rationale"],
                "coverage_role": group["coverage_role"],
                "mechanism_cards": mechanics,
                "audit": {"status": "not_run", "evidence": []},
            }
        )
    return result


def _coverage_groups(groups: list[dict], cards: list[dict]) -> list[dict]:
    by_id = {row["candidate_id"]: row for row in cards}
    rows = []
    for group in groups:
        runs = sorted(
            {
                int(by_id[key]["round"])
                for key in group["member_ids"]
                if key in by_id
            }
        )
        rows.append(
            {
                "name": group["canonical_name"],
                "member_ids": group["member_ids"],
                "runs": runs,
                "run_count": len(runs),
            }
        )
    return rows


def _write(groups_path: Path, top5_md: Path, groups: list[dict], top5: list[dict]) -> None:
    lines = [
        "# Candidate groups (diagnostic only)",
        "",
        "The model grouped names semantically. Run count records how many different starting points reached each group; it is a mechanistic-support diagnostic, not a familiarity count.",
        "",
        "| Group | Runs | Candidate IDs | Confirmed name |",
        "|---|---:|---|---|",
    ]
    for index, row in enumerate(groups, 1):
        lines.append(
            f"| {index} | {row['run_count']} | {', '.join(row['member_ids'])} | {row['name']} |"
        )
    groups_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    top_lines = ["# Top 5", "", "Selected by one semantic consolidation over five complementary rounds.", ""]
    for row in top5:
        mesh = f" ({row['mesh']})" if row["mesh"] else ""
        top_lines.append(f"{row['rank']}. {row['name']}{mesh}")
    top5_md.write_text("\n".join(top_lines) + "\n", encoding="utf-8")


def write_merge_review(batch: Path, call=None, lookup=None) -> Path:
    """Read five runs, ask one model to consolidate, then write top5.json."""
    from run_agent_plan import model_for_batch

    cards_by_run = read_round_cards(batch)
    cards = cards_payload(cards_by_run)
    meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    model = model_for_batch(batch)
    payload = {
        "target": str(meta.get("target") or ""),
        "as_of": str(meta.get("as_of") or ""),
        "model": model,
        "want": WANT,
        "candidates": cards,
    }
    prompt = merge_prompt(payload["target"], payload["as_of"], cards)
    resolve = call or (lambda text: _call_model(text, model))
    selected, raw, reply = _select(payload, prompt, resolve)
    all_groups = raw.get("groups") or []
    # Re-validate grouping separately when the second reply is the valid one.
    _, errors = validate_merge(raw, cards)
    if errors:
        raise MergeError("; ".join(errors))
    top5 = build_top5(selected, cards, lookup=lookup)
    groups = _coverage_groups(all_groups, cards)

    nominate = batch / "nominate"
    nominate.mkdir(parents=True, exist_ok=True)
    (nominate / "merge_review.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "model_reply": reply,
                "model": model,
                "target": payload["target"],
                "as_of": payload["as_of"],
                "groups": all_groups,
                "selected": selected,
                "top5": top5,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (nominate / "candidate_cards.json").write_text(
        json.dumps({"target": payload["target"], "as_of": payload["as_of"], "candidates": cards}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    top_payload = {
        "source": str((nominate / "merge_review.json").resolve()),
        "want": WANT,
        "candidates": top5,
        "diseases": [],
        "skipped": [],
    }
    (nominate / "top5.json").write_text(
        json.dumps(top_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write(nominate / "groups.md", nominate / "top5.md", groups, top5)
    return nominate / "top5.json"


def _self_check() -> None:
    prompt = merge_prompt("TEST", "2020-01-01", [])
    assert "mechanistic support" in prompt
    assert "do not drop a mechanistically coherent group" in prompt
    assert "Frequency is not evidence" not in prompt
    assert "Do not select by frequency" not in prompt
    cards = [
        {
            "candidate_id": "r1-01",
            "round": 1,
            "disease": "Example disease",
            "mesh": "",
            "mechanism_frontier": "cell state",
            "target_dependent_mechanism": "calcium entry",
            "ongoing_injury": "barrier loss",
            "therapeutic_direction": "inhibit",
            "rationale": "r1",
            "confidence": "medium",
        },
        {
            "candidate_id": "r2-01",
            "round": 2,
            "disease": "Example disease (refractory)",
            "mesh": "",
            "mechanism_frontier": "process",
            "target_dependent_mechanism": "calcium entry",
            "ongoing_injury": "barrier loss",
            "therapeutic_direction": "inhibit",
            "rationale": "r2",
            "confidence": "medium",
        },
    ]
    good = {
        "groups": [
            {
                "group_id": "G1",
                "canonical_name": "Example disease",
                "member_ids": ["r1-01", "r2-01"],
                "same_disease_reason": "qualified form",
            }
        ],
        "selected": [{"group_id": "G1", "rationale": "coherent", "coverage_role": "epithelial"}],
    }
    picked, errors = validate_merge(good, cards)
    assert not errors and len(picked) == 1 and picked[0]["member_ids"] == ["r1-01", "r2-01"]
    bad = {"groups": [{"group_id": "G1", "canonical_name": "X", "member_ids": ["r1-01"]}], "selected": []}
    _, errors = validate_merge(bad, cards)
    assert any("not assigned" in error for error in errors)
    assert extract_json('```json\n{"groups": [], "selected": []}\n```')["groups"] == []
    top5 = build_top5(picked, cards, lookup=lambda name: ("D000001", name))
    assert top5[0]["mesh"] == "D000001" and top5[0]["name"] == "Example disease"
    assert top5[0]["source_runs"] == [1, 2]

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)
        (batch / "batch.json").write_text(
            json.dumps({"target": "TEST", "as_of": "2020-01-01", "model": "gateway-x"}) + "\n",
            encoding="utf-8",
        )
        groups = []
        selected = []
        for run in range(1, 6):
            folder = batch / "nominate" / f"run-{run}"
            folder.mkdir(parents=True)
            name = f"Disease {run}"
            table = "\n".join(
                [
                    "| Disease | MeSH | Mechanism frontier | Target-dependent mechanism | Ongoing injury | Therapeutic direction | Rationale | Confidence |",
                    "|---|---|---|---|---|---|---|---|",
                    f"| {name} | - | frontier | step | injury | inhibit | rationale | medium |",
                ]
            )
            (folder / f"K_run{run}.md").write_text(table + "\n", encoding="utf-8")
            groups.append(
                {
                    "group_id": f"G{run}",
                    "canonical_name": name,
                    "member_ids": [f"r{run}-01"],
                    "same_disease_reason": "single candidate",
                }
            )
            selected.append(
                {
                    "group_id": f"G{run}",
                    "rationale": "test rationale",
                    "coverage_role": "test coverage",
                }
            )
        answer = json.dumps({"groups": groups, "selected": selected})
        out = write_merge_review(
            batch,
            call=lambda _prompt: answer,
            lookup=lambda name: ("", ""),
        )
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert len(payload["candidates"]) == 5
        assert payload["candidates"][0]["audit"]["status"] == "not_run"
        assert (batch / "nominate" / "top5.md").is_file()
        assert len((batch / "nominate" / "top5.md").read_text(encoding="utf-8").splitlines()) >= 7
        # The merge calls the model the five rounds were nominated with, read
        # from batch.json, not a second default baked into this module.
        review = json.loads((batch / "nominate" / "merge_review.json").read_text(encoding="utf-8"))
        assert review["model"] == "gateway-x"
    print("self_check_ok")


if __name__ == "__main__":
    _self_check()
