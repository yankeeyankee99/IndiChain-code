"""A hop node must be a string an abstract can carry.

The run this tests found 24 of 39 incomplete axes stopping at "no literature", and
every one of those nodes was a nominalised event: "loss of nicotinic acetylcholine
receptors", "neuromuscular junction damage", "postsynaptic membrane lysis". Papers
do describe those events, but not with those strings, so a hop that ANDs two of
them returns nothing at all.

canonical_node() is the repair: after a hop finds nothing, the node is reworded
and the same pair is counted against the same left side and the same freeze date.
Two properties matter and both are asserted here:

    1. A miss keeps the original name. This tier adds a writing; it never drops a
       node, so a run cannot lose an axis because a rewrite failed.
    2. A rewrite may not drop the event word. "AChR loss" and "AChR" are not the
       same finding, and admitting the second one would be a wider claim.
"""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))

from datetime import date

import axis_live
from axis_live import canonical_node, walk_axes
from endpoint_check import events, node_readable
from libraries import Paper


def test_readability():
    assert events("loss of nicotinic acetylcholine receptors") == {"loss"}
    assert node_readable("loss of nicotinic acetylcholine receptors", "AChR loss")
    assert node_readable("postsynaptic membrane lysis", "lysis of the postsynaptic membrane")
    # The event word may not disappear: that is a different, weaker claim.
    assert not node_readable("postsynaptic membrane lysis", "postsynaptic membrane")
    assert not node_readable("neuromuscular junction damage", "neuromuscular junction")
    # An entity has no event word, so any well-formed other writing is allowed.
    assert node_readable("C5a", "complement C5a")


def test_canonical_node_adopts_the_writing_the_pair_accepts():
    asked = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        if "TASK writings" in prompt:
            return "AChR loss\nloss of AChR\nAChR"
        return ""

    seen = []

    def count(left_forms, right_forms, as_of):
        seen.append(list(right_forms))
        return 3 if right_forms == ["AChR loss"] else 0

    original = axis_live.pair_count
    axis_live.pair_count = count
    try:
        audit = []
        adopted = canonical_node(
            None, ask, "loss of nicotinic acetylcholine receptors",
            left_forms=["C5b-9 complex"], as_of=date(2008, 10, 1), audit=audit,
        )
    finally:
        axis_live.pair_count = original

    assert adopted == "AChR loss"
    assert audit and audit[-1]["adopted"] == "AChR loss"
    # "AChR" drops the event word, so it is never even counted.
    assert ["AChR"] not in seen
    assert asked, "a rewrite tier was reached"


def test_canonical_node_keeps_the_name_when_nothing_is_accepted():
    def ask(prompt: str) -> str:
        return "impaired neuromuscular transmission" if "TASK writings" in prompt else ""

    def count(left_forms, right_forms, as_of):
        return 0

    original = axis_live.pair_count
    axis_live.pair_count = count
    try:
        audit = []
        adopted = canonical_node(
            None, ask, "defective neuromuscular transmission",
            left_forms=["oxidative stress"], as_of=date(2008, 10, 1), audit=audit,
        )
    finally:
        axis_live.pair_count = original

    assert adopted == "defective neuromuscular transmission"
    assert audit and audit[-1]["adopted"] == ""
    assert [row["form"] for row in audit[-1]["tried"]] == ["impaired neuromuscular transmission"]


class Quiet:
    def search_papers(self, query, *, as_of=None, source=None, keep=50, strict=False):
        return []


class Rewrites:
    """Nothing for the copied phrasing, one sentence for the rewording."""

    def __init__(self):
        self.queries = []

    def search_papers(self, query, *, as_of=None, source=None, keep=50, strict=False):
        self.queries.append(query)
        if '"AChR loss"[tiab]' not in query:
            return []
        return [Paper("9", "t", "C5b-9 complex causes AChR loss at the endplate.",
                      date(2000, 1, 1), "pubmed", "", "9", "")]


def _ask(messages, *, node: str, rewrite: str):
    prompt = messages if isinstance(messages, str) else messages[-1]["content"]
    if "Propose" in prompt:
        return node
    if "TASK writings" in prompt:
        return rewrite
    if "The whole reply is one line" in prompt:
        return "related"
    return ""


def _start():
    return {
        "name": "C5b-9 complex",
        "forms": ["C5b-9 complex"],
        "evidence": [{"sentence": "C5b-9 complex forms the pore.", "pmid": "1"}],
    }


def _pathology():
    return {"name": "DiseaseB", "forms": ["DiseaseB"]}


def test_compact_writings_are_counted_before_long_ones():
    """A model still produces long, explanatory phrases. They must not spend the budget first.

    Measured on the third run's dead nodes: "complement-mediated lysis of the
    postsynaptic membrane" counted 0, while "endplate damage" and "AChR loss"
    counted 1 and 3 on the same hop. So the order of the candidates decides
    whether the node is recovered at all.
    """
    long_phrase = "complement-mediated loss of nicotinic acetylcholine receptors"

    def ask(prompt: str) -> str:
        if "TASK writings" in prompt:
            return f"{long_phrase}\nAChR loss"
        return ""

    seen = []

    def count(left_forms, right_forms, as_of):
        seen.append(right_forms[0])
        return 3 if right_forms == ["AChR loss"] else 0

    original = axis_live.pair_count
    axis_live.pair_count = count
    try:
        audit = []
        adopted = canonical_node(
            None, ask, "loss of nicotinic acetylcholine receptors",
            left_forms=["C5b-9 complex"], as_of=date(2008, 10, 1), audit=audit,
        )
    finally:
        axis_live.pair_count = original

    assert adopted == "AChR loss"
    assert seen[0] == "AChR loss", f"compact writing must be tried first, order was {seen}"
    assert long_phrase not in seen, "the accepted writing ends the search"


def test_switch_off_does_not_rewrite():
    calls = {"n": 0}

    def count(left_forms, right_forms, as_of):
        calls["n"] += 1
        return 5

    original = axis_live.pair_count
    axis_live.pair_count = count
    try:
        audit = []
        found, gaps = walk_axes(
            lambda m: _ask(m, node="loss of AChR", rewrite="AChR loss"),
            Quiet(), "C5b-9 complex", _start(), [_pathology()], "DiseaseB", None,
            node_rewrite=False, node_audit=audit,
        )
    finally:
        axis_live.pair_count = original

    assert found == [] and gaps and gaps[0]["stop"] == "no literature"
    assert calls["n"] == 0, "the switch is off, so no count is made"
    assert audit == []


def test_switch_on_counts_the_same_pair_and_adopts():
    clients = Rewrites()

    def count(left_forms, right_forms, as_of):
        return 2 if right_forms == ["AChR loss"] else 0

    original = axis_live.pair_count
    axis_live.pair_count = count
    try:
        audit = []
        found, gaps = walk_axes(
            lambda m: _ask(m, node="loss of AChR", rewrite="AChR loss"),
            clients, "C5b-9 complex", _start(), [_pathology()], "DiseaseB", None,
            node_rewrite=True, node_audit=audit,
        )
    finally:
        axis_live.pair_count = original

    # The hop is retried with the accepted writing, so this node is no longer a
    # dead end and the dead string never comes back as the stop reason.
    assert audit and audit[0]["name"] == "loss of AChR" and audit[0]["adopted"] == "AChR loss"
    assert any('"AChR loss"[tiab]' in query for query in clients.queries)
    if gaps:
        assert all(row.get("proposed") != "loss of AChR" for row in gaps)
        assert all(row["stop"] != "no literature" or row.get("proposed") != "loss of AChR" for row in gaps)


if __name__ == "__main__":
    test_readability()
    test_canonical_node_adopts_the_writing_the_pair_accepts()
    test_canonical_node_keeps_the_name_when_nothing_is_accepted()
    test_compact_writings_are_counted_before_long_ones()
    test_switch_off_does_not_rewrite()
    test_switch_on_counts_the_same_pair_and_adopts()
    print("ok")
