"""The five-exit branch routing, checked offline.

Run: python chain/test_route.py

One set, one meaning: a disease writing and a catalog endpoint are destinations,
a blocked writing is a decision already made, the judge decides the rest, and only
the rest is searched as a hop. The routing used to read "in the catalog" as
"already decided", so an endpoint skipped the judge and was searched as a string
no abstract contains.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live as A

TARGET_NAMES = ["C5"]
DISEASE_NAMES = ["myasthenia gravis", "MG"]
DISEASE_ENDS = [{
    "name": "AChR loss",
    "forms": ["AChR loss", "endplate damage"],
    "sentence": {"sentence": "AChR loss marks the endplate.", "pmid": "1"},
    "evidence": [{"sentence": "AChR loss marks the endplate.", "pmid": "1"}],
}]
TARGET_END = {"name": "C5a", "forms": ["C5a"], "evidence": [{"sentence": "C5 makes C5a.", "pmid": "2"}]}


def fake_chat(script):
    def chat(messages):
        prompt = str(messages[-1].get("content") or "")
        for key, reply in script:
            if key in prompt:
                return reply
        return "none"
    return chat


def walk(script, *, judge=None, blocked=None, has_edge=True):
    """has_edge False: the hop into the catalog endpoint returns no literature."""
    def sentences(clients, left_forms, right_forms, as_of, ask=None, extra=""):
        text = " ".join([*left_forms, *right_forms]).casefold()
        if not has_edge and ("achr loss" in text or "endplate damage" in text):
            return [], "no literature"
        return [{"sentence": f"{left_forms[0]} with {right_forms[0]}.", "pmid": "9"}], ""

    A.form_sentences = sentences
    A.search_writings = lambda chat, name: []
    paths, stops = A.walk_axes(
        fake_chat(script), object(), "C5", dict(TARGET_END), [dict(e) for e in DISEASE_ENDS],
        "myasthenia gravis", None, TARGET_NAMES, None, [], [] if blocked is None else blocked,
        judge_name=judge, groups=A.WritingGroups(), disease_names=DISEASE_NAMES,
    )
    return paths, stops


STEP2 = [("Left: C5a", "C5b-9 complex")]
STEP3 = [("Left: C5a", "C5b-9 complex"), ("Left: C5b-9 complex", "AChR loss")]

# 1. a catalog endpoint closes the branch by its writing
paths, stops = walk(STEP3)
assert [step["name"] for step in paths[0]] == ["C5a", "C5b-9 complex", "AChR loss"], paths
assert not stops
print("ok  catalog endpoint keeps the node and closes the branch")

# 2. no edge into the endpoint: close from here onto the disease
paths, stops = walk(STEP3, has_edge=False)
assert [step["name"] for step in paths[0]] == ["C5a", "C5b-9 complex", "myasthenia gravis"], paths
print("ok  no edge into the endpoint falls back to the disease hop")

# 3. a rejected writing is written back to the block, and the block is a set the
#    walk carries: read_proposed skips a name already in it, and branch() drops one
#    that a sibling branch adds while the other branch is still in flight.
blocked = []
paths, stops = walk([("Left: C5a", "tissue damage")],
                    judge=lambda name: {"action": "drop", "writings": [name]}, blocked=blocked)
assert not paths and [item.get("stop") for item in stops] == ["identity"], stops
assert blocked == ["tissue damage"], blocked
assert A._blocked("Tissue damage", blocked) and A._blocked("tissue  damage", blocked)
print("ok  a rejected writing is dropped, remembered, and matched by its later writing")

# 4. the judge decides when the name is in none of the sets
paths, stops = walk(STEP2, judge=lambda name: {"action": "drop", "writings": [name]})
assert not paths and stops[0]["stop"] == "identity", stops
print("ok  the judge drops a plain node")

# 5. judge keep falls through to an ordinary hop and the walk goes on
asked = []
paths, stops = walk(STEP3, judge=lambda name: asked.append(name) or {"action": "keep"})
assert asked == ["C5b-9 complex"], asked
assert [step["name"] for step in paths[0]] == ["C5a", "C5b-9 complex", "AChR loss"], paths
print("ok  judge keep falls through to the hop")

# 6. a disease writing closes the branch
paths, stops = walk([("Left: C5a", "MG")])
assert [step["name"] for step in paths[0]] == ["C5a", "myasthenia gravis"], paths
print("ok  a disease writing goes to arrive")

print("route check ok")
