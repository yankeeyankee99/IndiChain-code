"""Offline tests for the three-agent check. No network, no model."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))

import agents  # noqa: E402
import run_agent_plan  # noqa: E402


def _study(nct, start, conditions, interventions, title, meshes=None, healthy=None):
    payload = {
        "protocolSection": {
            "identificationModule": {"nctId": nct, "briefTitle": title},
            "statusModule": {"startDateStruct": {"date": start}},
            "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE2"]},
            "conditionsModule": {"conditions": conditions},
            "armsInterventionsModule": {"interventions": [{"name": n} for n in interventions]},
            "eligibilityModule": ({"healthyVolunteers": healthy} if healthy is not None else {}),
        }
    }
    if meshes is not None:
        payload["derivedSection"] = {
            "conditionBrowseModule": {"meshes": [{"id": i, "term": t} for i, t in meshes]}
        }
    return payload


def test_json_object() -> None:
    assert agents.json_object('{"a": 1}') == {"a": 1}
    assert agents.json_object('Here it is:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert agents.json_object('prose {"a": {"b": 3}} tail') == {"a": {"b": 3}}
    for bad in ("no json", '{"a": }', "[1, 2]"):
        try:
            agents.json_object(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_apply_scope() -> None:
    drugs = [
        {"name": "Brensocatib", "aliases": [], "sources": ["opentargets"], "stage": "APPROVAL"},
        {"name": "Broad", "aliases": [], "sources": ["opentargets"], "stage": "PHASE_4"},
    ]
    kept, effect = agents.apply_scope(
        drugs,
        {
            "keep": [{"name": "Brensocatib"}],
            "exclude": [{"name": "broad", "reason": "blocks a family"}, {"name": "Ghost"}],
            "add": [{"name": "INS1007", "aliases": ["AZD7986"], "reason": "code name only"}],
        },
    )
    assert [drug["name"] for drug in kept] == ["Brensocatib", "INS1007"]
    assert effect["excluded"] == [{"name": "Broad", "reason": "blocks a family"}]
    assert effect["unknown_exclusion"] == ["Ghost"]
    assert effect["added"][0]["name"] == "INS1007"


def _no_mesh(name: str) -> dict:
    """Offline stand-in for the MeSH lookup: knows nothing, which is a valid answer."""
    return {"descriptors": []}


def test_verify_meshes() -> None:
    """The vocabulary beats the descriptor an agent claimed.

    Two real runs failed here differently: one wrote D001249 (Asthma) for
    aspirin-exacerbated respiratory disease, which would have merged that trial into
    the asthma row; another wrote D003876 for "Atopic Dermatitis", which the lookup
    endpoint does not index because it only carries the heading "Dermatitis, Atopic".
    """
    def lookup(name: str) -> dict:
        table = {
            "Dermatitis, Atopic": [{"mesh": "D003876", "preferred_label": "Dermatitis, Atopic"}],
        }
        return {"descriptors": table.get(name, [])}

    def label_lookup(mesh: str) -> str:
        return {"D003876": "Dermatitis, Atopic", "D001249": "Asthma"}.get(mesh, "")

    given = {
        "count": [
            {"nct": "N1", "disease": "Dermatitis, Atopic", "mesh": "D003876", "reason": "flag"},
            {"nct": "N2", "disease": "Atopic Dermatitis", "mesh": "D003876", "reason": "flag"},
            {
                "nct": "N3",
                "disease": "AERD - Aspirin Exacerbated Respiratory Disease",
                "mesh": "D001249",
                "reason": "flag",
            },
        ],
        "drop": [],
        "notes": ["one"],
    }
    fixed = agents.verify_meshes(given, lookup=lookup, label_lookup=label_lookup)
    exact, reversed_words, wrong = fixed["count"]
    # The heading is found directly.
    assert exact["mesh"] == "D003876" and exact["mesh_note"] == "confirmed"
    # The natural word order is not indexed, but its descriptor names the same disease,
    # so the row stays in that descriptor instead of becoming a second row.
    assert reversed_words["mesh"] == "D003876"
    assert "not indexed" in reversed_words["mesh_note"]
    assert "Dermatitis, Atopic" in reversed_words["mesh_note"]
    # A descriptor that reads Asthma does not name this disease, and is dropped.
    assert wrong["mesh"] == ""
    assert "Asthma" in wrong["mesh_note"]
    # The abbreviation the agent glued on is dropped, so the name can match the other row.
    assert wrong["disease"] == "Aspirin Exacerbated Respiratory Disease"
    assert fixed["notes"] == ["one"]
    # The input is not mutated: a replay of the same file gives the same answer.
    assert given["count"][1]["disease"] == "Atopic Dermatitis"


def _fakes():
    def fake_post(query: str) -> dict:
        if "search(queryString" in query:
            return {"search": {"hits": [{"id": "ENSG00000109861", "name": "CTSC"}]}}
        return {
            "target": {
                "approvedSymbol": "CTSC",
                "approvedName": "cathepsin C",
                "proteinIds": [{"id": "P53634", "source": "uniprot_swissprot"}],
                "drugAndClinicalCandidates": {
                    "count": 1,
                    "rows": [{"maxClinicalStage": "APPROVAL", "drug": {"id": "X", "name": "Brensocatib"}}],
                },
            }
        }

    def fake_get(url: str) -> dict:
        return {"targets": []}

    trials = [
        _study(
            "NCT1", "2016-01-01", ["Cystic Fibrosis"], ["Brensocatib"],
            "Brensocatib in Cystic Fibrosis", meshes=[("D003550", "Cystic Fibrosis")],
        ),
        _study("NCT2", "2016-01-01", ["Asthma"], ["Brensocatib"], "Brensocatib in chronic airway disease"),
    ]

    def fake_trial_get(url: str) -> dict:
        return {"studies": trials, "totalCount": 2}

    return fake_post, fake_get, fake_trial_get


def test_run_three_agents() -> None:
    fake_post, fake_get, fake_trial_get = _fakes()
    answers = [
        {"keep": [{"name": "Brensocatib", "reason": "the only one"}], "exclude": [], "add": [], "notes": []},
        {
            "count": [{"nct": "NCT2", "disease": "Asthma", "mesh": "D001249",
                       "reason": "registry writes Asthma, title writes chronic airway disease"}],
            "drop": [],
            "notes": ["one record left"],
        },
        {"reject": [{"nct": "NCT2", "reason": "the title names no disease"}], "reject_drugs": [], "notes": []},
    ]
    seen = []

    def chat(messages, tools):
        seen.append(messages[-1]["role"])
        return {"content": json.dumps(answers.pop(0))}

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "verify"
        agents.run(
            "CTSC", "2017-10-31", out,
            chat=chat, post=fake_post, get=fake_get, trial_get=fake_trial_get,
            seeds=Path(tmp) / "none.json", mesh_lookup=_no_mesh, mesh_label=_no_mesh,
        )
        decisions = json.loads((out / "decisions.json").read_text(encoding="utf-8"))
        # The critic's rejection removes the adjudicated count.
        assert decisions["overrides"]["count"] == [], decisions["overrides"]
        assert decisions["critique"]["reject"][0]["nct"] == "NCT2"
        assert decisions["scope"]["keep"] == [{"name": "Brensocatib"}]
        known = json.loads((out / "known.json").read_text(encoding="utf-8"))
        assert [row["name"] for row in known["known"]] == ["Cystic Fibrosis"]
        assert known["audit_complete"] is True
        assert (out / "trials.json").is_file()
        report = (out / "report.md").read_text(encoding="utf-8")
        assert "NCT2" in report and "Rejected by the critic" in report
        # scope, adjudicate, critic: three calls, in that order.
        assert seen == ["user", "user", "user"]


def test_adjudicate_uses_mesh_tool() -> None:
    calls = []

    def fake_tool(call: dict) -> dict:
        calls.append((call.get("function") or {}).get("name"))
        return {"descriptors": [{"mesh": "D009402", "preferred_label": "Neurodermatitis"}]}

    original = run_agent_plan._run_tool
    run_agent_plan._run_tool = fake_tool
    try:
        def chat(messages, tools):
            if not any(message["role"] == "tool" for message in messages):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "mesh",
                                "arguments": json.dumps({"name": "Prurigo Nodularis"}),
                            },
                        }
                    ],
                }
            assert "D009402" in messages[-1]["content"]
            return {"content": json.dumps({"count": [], "drop": [], "notes": []})}

        answer = agents.converse(chat, "adjudicate", "one trial", tools=[run_agent_plan.MESH_TOOL])
        assert answer == {"count": [], "drop": [], "notes": []}
        assert calls == ["mesh"]
    finally:
        run_agent_plan._run_tool = original


def test_agent_silence_is_an_error() -> None:
    """Prose is asked for JSON once more, and then the round limit is the error."""
    asked = []

    def chat(messages, tools):
        asked.append(messages[-1]["content"])
        return {"content": "I could not decide."}

    try:
        agents.converse(chat, "scope", "a table")
    except RuntimeError:
        assert "JSON object only" in asked[1]
        return
    raise AssertionError("an answer that is never JSON must raise")


def test_plain_name() -> None:
    assert agents._plain_name("AERD - Aspirin Exacerbated Respiratory Disease") == (
        "Aspirin Exacerbated Respiratory Disease"
    )
    assert agents._plain_name("Nasal Polyps (CRSwNP)") == "Nasal Polyps"
    assert agents._plain_name("Dermatitis, Atopic") == "Dermatitis, Atopic"
    assert agents._plain_name("Prurigo Nodularis") == "Prurigo Nodularis"


def test_scope_failure_keeps_database_list() -> None:
    """A dead scope agent must not take the run down: the database list stands."""
    fake_post, fake_get, fake_trial_get = _fakes()
    state = {"first": True}

    def chat(messages, tools):
        if state["first"]:
            state["first"] = False
            raise RuntimeError("gateway timeout")
        return {"content": json.dumps({"count": [], "drop": [], "notes": []})}

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "verify"
        agents.run(
            "CTSC", "2017-10-31", out,
            chat=chat, post=fake_post, get=fake_get, trial_get=fake_trial_get,
            seeds=Path(tmp) / "none.json", mesh_lookup=_no_mesh, mesh_label=_no_mesh,
        )
        decisions = json.loads((out / "decisions.json").read_text(encoding="utf-8"))
        assert decisions["scope"]["keep"] == [{"name": "Brensocatib"}], decisions["scope"]
        assert "gateway timeout" in decisions["failures"]["scope"]
        assert "## Agent failures" in (out / "report.md").read_text(encoding="utf-8")


def test_adjudicate_chunk_failure_is_recorded() -> None:
    """One failed chunk costs only its own trials, and says so."""
    fake_post, fake_get, _ = _fakes()
    trials = [
        _study(
            f"NCT{i}", "2016-01-01", ["Asthma"], ["Brensocatib"],
            "Brensocatib in chronic airway disease",
        )
        for i in range(1, 6)
    ]

    def trial_get(url: str) -> dict:
        return {"studies": trials, "totalCount": len(trials)}

    state = {"scope": True, "answers": 0}

    def chat(messages, tools):
        if state["scope"]:
            state["scope"] = False
            return {"content": json.dumps(
                {"keep": [{"name": "Brensocatib"}], "exclude": [], "add": [], "notes": []}
            )}
        state["answers"] += 1
        if state["answers"] == 1:
            raise RuntimeError("HTTP 504: gateway timeout")
        return {"content": json.dumps({"count": [], "drop": [], "notes": []})}

    original = agents.CHUNK
    agents.CHUNK = 2
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "verify"
            agents.run(
                "CTSC", "2017-10-31", out,
                chat=chat, post=fake_post, get=fake_get, trial_get=trial_get,
                seeds=Path(tmp) / "none.json", mesh_lookup=_no_mesh, mesh_label=_no_mesh,
            )
            decisions = json.loads((out / "decisions.json").read_text(encoding="utf-8"))
            failures = decisions["failures"]["adjudicate"]
            assert len(failures) == 1, failures
            assert failures[0]["nct"] == ["NCT1", "NCT2"]
            assert "504" in failures[0]["error"]
            # three chunks plus the critic: the first chunk failed, the rest answered.
            assert state["answers"] == 4
            report = (out / "report.md").read_text(encoding="utf-8")
            assert "adjudicate chunk 0" in report
    finally:
        agents.CHUNK = original


def main() -> None:
    test_json_object()
    test_apply_scope()
    test_verify_meshes()
    test_plain_name()
    test_run_three_agents()
    test_adjudicate_uses_mesh_tool()
    test_agent_silence_is_an_error()
    test_scope_failure_keeps_database_list()
    test_adjudicate_chunk_failure_is_recorded()
    print("verify tests ok")


if __name__ == "__main__":
    main()
