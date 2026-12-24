"""Regression tests for MeSH comma-inversion, NLM entry-term, and UK/US spelling matching in known-indication filtering."""
from __future__ import annotations

import sys
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parents[1] / "score"
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

import assess  # noqa: E402


def test_comma_inverted_mesh_and_entry_terms() -> None:
    known = {
        "known": [
            {"name": "Hemoglobinuria, Paroxysmal", "mesh": "D006457"},
            {"name": "Dermatitis, Atopic", "mesh": "D003876"},
            {"name": "Arthritis, Rheumatoid", "mesh": "D001172"},
            {"name": "Colitis, Ulcerative", "mesh": "D003093"},
            {"name": "Lupus Erythematosus, Systemic", "mesh": "D008180"},
            {"name": "Spondylitis, Ankylosing", "mesh": "D013167"},
            {"name": "Pulmonary Disease, Chronic Obstructive", "mesh": "D029424"},
            {"name": "Crohn Disease", "mesh": "D003424"},
            {"name": "Diabetes Mellitus, Type II", "mesh": ""},
        ]
    }
    names = assess.known_names(known)
    for hit in (
        "Paroxysmal nocturnal hemoglobinuria",
        "Paroxysmal nocturnal haemoglobinuria",
        "Atopic dermatitis",
        "Rheumatoid arthritis",
        "Ulcerative colitis",
        "Systemic lupus erythematosus",
        "Ankylosing spondylitis",
        "Chronic obstructive pulmonary disease",
        "COPD",
        "Crohn's disease",
        "Type 2 diabetes mellitus",
    ):
        assert assess.is_known({"name": hit}, names), f"Expected known match for {hit!r}"

    for novel in (
        "IgA nephropathy",
        "Myasthenia gravis",
        "Nasal polyps",
        "Eosinophilic oesophagitis",
    ):
        assert not assess.is_known({"name": novel}, names), f"Unexpected match for {novel!r}"
