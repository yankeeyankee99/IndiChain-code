"""Offline checks for endpoint verification. No network.

Run: python chain/test_endpoint.py

Two failures this guards against. A transient NCBI 5xx inside a writing
search used to escape canonical_ends and kill the whole run. And verifying
every candidate when the caller only keeps kept[:END_CAP] cost an hour of
PubMed calls for rows that could never enter the catalog.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axis_live as A  # noqa: E402


def sentence(form, anchor):
    return {
        "sentence": f"{form} with {anchor}.",
        "pmid": "1", "date": "1990-01-01", "title": "t", "doi": "d",
    }


def run(rows, *, boom=False):
    A.shape_forms = lambda name: [name]
    A.mesh_forms = lambda clients, name: []
    A.literature_forms = lambda *a, **k: []
    A.model_forms = lambda *a, **k: []
    A.readable = lambda tier, name, form: True

    def form_sentences(clients, left, right, as_of, *a, **k):
        if boom:
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        return [sentence(left[0], right[0])], ""

    A.form_sentences = form_sentences
    audit = []
    kept = A.canonical_ends(
        None, None, rows, side="target", anchor_forms=["C5"], anchor_label="C5",
        context="myasthenia gravis", as_of=None, audit=audit,
    )
    return kept, audit


rows = [{"name": f"end{i}", "sentence": {"sentence": f"end{i} in MG."}} for i in range(8)]

kept, audit = run(rows)
assert len(kept) == 5, len(kept)
assert [item["name"] for item in kept] == [f"end{i}" for i in range(5)]
skipped = [item for item in audit if "END_CAP reached" in str(item.get("reason") or "")]
assert len(skipped) == 3, skipped
assert {item["name"] for item in skipped} == {"end5", "end6", "end7"}
print("ok  early stop keeps the same first five and records the rest as drops")

kept, audit = run(rows, boom=True)
assert not kept, kept
assert len(audit) == 8, len(audit)
assert all(item["decision"] == "drop" for item in audit)
assert all("retrieval error" in str(t["reason"]) for item in audit for t in item["tried"] if t["tier"] == "shape")
print("ok  a 5xx on every writing is a drop, not a crash")

print("endpoint check ok")
