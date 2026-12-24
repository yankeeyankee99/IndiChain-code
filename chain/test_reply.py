"""Offline checks for reply parsing in the two multi-turn library conversations.

Run: python chain/test_reply.py

One real failure this guards against. A replay of the C5-MG pair was given a
disease-side grouping reply that held the right object but no `IDENTITY` line.
The parser read it as "not a command", the loop broke, and the whole merge was
thrown away: 58 groups became 0, the endpoint pool grew from 540 to 620, and the
run produced 18 axes instead of 8. Formatting drift must not cost a judgment.
A reply that is genuinely unreadable is retried a bounded number of times, then
falls back to "nothing merged" as before.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live as A  # noqa: E402

ROWS = [
    {"name": "endothelial dysfunction", "record": {}},
    {"name": "endothelial function impairment", "record": {}},
]
MERGE = '{"groups":[{"names":[1,2],"display":1,"role":"node"}]}'


def no_mesh(term):
    return {"term": term, "count": "0", "records": []}


def no_uniprot(query):
    return {"query": query, "returned": 0, "rows": []}


def identity(ask, rows=None):
    return A.judge_identity(
        ask, rows if rows is not None else ROWS,
        target="T", disease="D", mesh="",
        mesh_search=no_mesh, uniprot_search=no_uniprot,
    )


def scripted(*replies):
    """An ask that returns the given replies in order and records what it was shown."""
    queue = list(replies)
    seen = []

    def ask(messages):
        seen.append([message["content"] for message in messages])
        index = len(seen) - 1
        return queue[index] if index < len(queue) else queue[-1]

    return ask, seen


# --- the bare object is the answer, with or without the command word ---------
assert A._bare_json(MERGE, "groups") == MERGE
assert A._bare_json("```json\n" + MERGE + "\n```", "groups") == MERGE
assert A._bare_json("分组如下：\n" + MERGE + "\n以上。", "groups") == MERGE
assert A._bare_json("格式像这样 {oops} 答案：" + MERGE, "groups") == MERGE
assert A._bare_json('{"foo":1}', "groups") == ""
assert A._bare_json("no object here", "groups") == ""
assert A._bare_json('{"groups":[}', "groups") == ""
print("ok  a payload is found through fences, prose and stray braces, and only when it fits")

# --- regression: the exact replay shape now merges --------------------------
ask, calls = scripted(MERGE)
merged, report = identity(ask)
assert [end["name"] for end in merged] == ["endothelial dysfunction"], merged
assert "endothelial function impairment" in merged[0]["forms"]
assert report["applied"], report
assert report["malformed"] == 0
assert len(calls) == 1, calls
print("ok  a reply that drops the IDENTITY word still merges")

# --- the prefixed form keeps working ---------------------------------------
ask, calls = scripted("IDENTITY\n" + MERGE)
merged, report = identity(ask)
assert [end["name"] for end in merged] == ["endothelial dysfunction"]
assert report["malformed"] == 0
print("ok  the prefixed form is unchanged")

# --- one bad reply is retried, not fatal ------------------------------------
ask, seen = scripted("我先看看这两个名字是不是一回事。", MERGE)
merged, report = identity(ask)
assert [end["name"] for end in merged] == ["endothelial dysfunction"], merged
assert report["applied"], report
assert report["malformed"] == 1, report
assert len(seen) == 2, seen
assert seen[1][-1] == A.IDENTITY_RETRY, seen[1][-1]
assert seen[0][0].startswith("本对靶点"), "the retry must not lose the original task"
print("ok  a malformed reply is retried with the format reminder and the merge lands")

# --- retries are bounded, then the old fallback applies ---------------------
ask, seen = scripted("嗯。", "还是嗯。", "继续嗯。", MERGE)
merged, report = identity(ask)
assert merged == [], merged
assert sorted(report.get("unjudged") or []) == [
    "endothelial dysfunction", "endothelial function impairment"
], report
assert report["missing"] is True
assert report["applied"] == []
assert report["malformed"] == A.REPLY_RETRIES + 1, report
assert len(seen) == A.REPLY_RETRIES + 1, seen
print("ok  unreadable replies stop after the retry budget and merge nothing")

# --- a library round is not a malformed reply -------------------------------
ask, seen = scripted("MESH endothelial dysfunction[MeSH Terms]", MERGE)
merged, report = identity(ask)
assert report["malformed"] == 0, report
assert len(seen) == 2, seen
assert '"count": "0"' in seen[1][-1], "the library result is fed back as the next turn"
print("ok  a library round is answered with the result, not the retry text")

# --- the target record has the same failure mode and the same fix ----------
def mesh_record(term):
    return {"records": [{"mesh": "D002097"}]} if term == "C-Reactive Protein[MeSH Terms]" else {"records": []}


def bare_record(ask):
    return A.ask_target_ids(ask, "CRP", mesh_record, no_uniprot)


ask, calls = scripted(
    "MESH C-Reactive Protein[MeSH Terms]",
    '{"mesh":"D002097","uniprot":"P02741","names":["C-reactive protein"]}',
)
record = bare_record(ask)
assert record["missing"] is False, record
assert record["mesh"] == "D002097", record
assert record["names"] == ["C-reactive protein"]
assert record["malformed"] == 0
assert record["uniprot"] == "" and record["rejected_uniprot"] == "P02741", record
print("ok  a target record without the RECORD word is accepted, invented ids still refused")

ask, seen = scripted("MESH C-Reactive Protein[MeSH Terms]", "让我想想。", "算了。", "不写了。")
record = bare_record(ask)
assert record["missing"] is True
assert record["malformed"] == A.REPLY_RETRIES + 1
# one library round, then the retry budget is spent
assert len(seen) == 1 + A.REPLY_RETRIES + 1, seen
print("ok  an unreadable target conversation is still bounded")

print("reply check ok")
