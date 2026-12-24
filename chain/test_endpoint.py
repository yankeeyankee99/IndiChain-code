"""Offline checks for endpoint verification. No network.

Run: python chain/test_endpoint.py

Guards:
1. A transient NCBI 5xx inside a writing search drops the end, never crashes the run.
2. Attestation returns every qualified candidate (a gate, not a selection); the
   catalog is chosen by the caller afterwards, not by position inside attestation.
3. The soft budget caps how many candidates are attested; candidates past the cap
   are marked "unexamined", never "drop".
4. When fewer than END_CAP qualify before the cap and candidates remain, the budget
   page-extends so the catalog can still be filled (cost trades for completeness).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live as A  # noqa: E402


def sentence(form, anchor):
    return {
        "sentence": f"{form} with {anchor}.",
        "pmid": "1", "date": "1990-01-01", "title": "t", "doi": "d",
    }


def make_run(*, boom=False, dropme=()):
    A.shape_forms = lambda name: [name]
    A.mesh_forms = lambda clients, name: []
    A.literature_forms = lambda *a, **k: []
    A.model_forms = lambda *a, **k: []
    A.readable = lambda tier, name, form: True
    blocked = set(dropme)

    def form_sentences(clients, left, right, as_of, *a, **k):
        if boom:
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        if left[0] in blocked:
            return [], "no literature"
        return [sentence(left[0], right[0])], ""

    A.form_sentences = form_sentences

    def go(rows, budget=None):
        audit = []
        kept = A.canonical_ends(
            None, None, rows, side="target", anchor_forms=["C5"], anchor_label="C5",
            context="myasthenia gravis", as_of=None, audit=audit, budget=budget,
        )
        return kept, audit

    return go


# 1. 5xx on every writing is a drop, not a crash
go = make_run(boom=True)
busy = [{"name": f"end{i}", "sentence": {"sentence": f"end{i} in MG."}} for i in range(5)]
kept, audit = go(busy)
assert not kept, kept
assert len(audit) == 5, len(audit)
assert all(item["decision"] == "drop" for item in audit)
assert all("retrieval error" in str(t["reason"]) for item in audit for t in item["tried"] if t["tier"] == "shape")
print("ok  1: a 5xx on every writing is a drop, not a crash")

# 2. No hard cap: attestation returns every qualified candidate
go = make_run()
rows = [{"name": f"end{i}", "sentence": {"sentence": f"end{i} in MG."}} for i in range(8)]
kept, audit = go(rows)
assert len(kept) == 8, len(kept)
assert [item["name"] for item in kept] == [f"end{i}" for i in range(8)]
assert not any(item.get("decision") == "unexamined" for item in audit)
print("ok  2: attestation returns every qualified candidate, no hard cap")

# 3. Soft budget caps attestation; past-cap candidates are unexamined, not drop
go = make_run()
kept, audit = go(rows, budget=5)
assert len(kept) == 5, len(kept)
assert [item["name"] for item in kept] == ["end0", "end1", "end2", "end3", "end4"]
unexam = [item for item in audit if item.get("decision") == "unexamined"]
assert len(unexam) == 3, unexam
assert {item["name"] for item in unexam} == {"end5", "end6", "end7"}
print("ok  3: soft budget leaves the tail unexamined, not dropped")

# 4. Page-extend: fewer than END_CAP qualify -> keep attesting past the cap
go = make_run(dropme={"end0", "end1"})
kept, audit = go(rows, budget=5)
# end0, end1 drop; end2..end7 qualify; budget 5 would stop at end4 with only 3
# kept, so the budget pages once and attests end5..end7 to fill the catalog.
assert len(kept) == 6, len(kept)
assert [item["name"] for item in kept] == [f"end{i}" for i in range(2, 8)]
assert {item["name"] for item in audit if item.get("decision") == "drop"} == {"end0", "end1"}
assert not any(item.get("decision") == "unexamined" for item in audit)
print("ok  4: budget page-extends to fill the catalog when few qualify")

# 5. Verbatim self-query: the literal name is tried first and attested, even when
#    readable would reject candidate==original (and well_formed would reject a
#    single-token disease name). This is the fix for the Atherosclerosis drop.
def make_run_verbatim():
    from endpoint_check import readable
    A.shape_forms = lambda name: []
    A.mesh_forms = lambda clients, name: []
    A.literature_forms = lambda *a, **k: []
    A.model_forms = lambda *a, **k: []
    A.readable = readable

    def form_sentences(clients, left, right, as_of, *a, **k):
        return [sentence(left[0], right[0])], ""

    A.form_sentences = form_sentences

    def go(rows):
        audit = []
        kept = A.canonical_ends(
            None, None, rows, side="disease", anchor_forms=["HC"], anchor_label="Hypercholesterolemia",
            context="hypercholesterolemia", as_of=None, audit=audit,
        )
        return kept, audit

    return go

go = make_run_verbatim()
kept, audit = go([{"name": "Atherosclerosis", "sentence": {"sentence": "Atherosclerosis in HC."}}])
assert len(kept) == 1, kept
assert kept[0]["name"] == "Atherosclerosis"
assert kept[0]["verify"]["decision"] == "keep", kept[0]["verify"]
assert kept[0]["verify"]["tried"][0]["tier"] == "shape", kept[0]["verify"]["tried"]
assert not any(a.get("decision") == "drop" for a in audit), audit
print("ok  5: the literal name is self-attested (verbatim path) even when it is a single token")

print("endpoint check ok")