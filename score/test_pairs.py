"""Current mechanism-chain test pairs for this working copy.

The target disease is never inserted into a nomination prompt. Freeze date is
the first start date of a patient trial of a drug developed against that target
for that disease. A trial that starts on the freeze date is not before it, so
the target disease remains eligible at that freeze.
"""

from __future__ import annotations

import json
from pathlib import Path

PAIRS = (
    ("kv1.3-igan", "Kv1.3", "IgA nephropathy", "2026-04-30"),
    ("il17a-hidradenitis", "IL17A", "Hidradenitis Suppurativa", "2015-04-13"),
    ("il4r-eoe", "IL4R", "Eosinophilic Esophagitis", "2015-05-12"),
    ("il4r-bullous", "IL4R", "Pemphigoid, Bullous", "2020-10-28"),
    ("cfb-igan", "CFB", "Glomerulonephritis, IGA", "2018-02-07"),
    ("c5-nmo", "C5", "Neuromyelitis Optica", "2009-04-01"),
    ("tslp-nasal-polyps", "TSLP", "Nasal Polyps", "2021-04-22"),
    ("il23p19-uc", "IL-23 p19", "Ulcerative Colitis", "2015-12-09"),
    ("dpp1-bronchiectasis", "DPP1 (CTSC)", "Non-Cystic Fibrosis Bronchiectasis", "2017-10-31"),
)

BINARY_PAIRS = tuple((slug, as_of) for slug, _target, _disease, as_of in PAIRS)

KNOWN_FILES = {
    "kv1.3-igan": "Kv1.3.json",
    "il17a-hidradenitis": "IL17A.json",
    "il4r-eoe": "IL4R-2015-05-12.json",
    "il4r-bullous": "IL4R-2020-10-28.json",
    "cfb-igan": "CFB.json",
    "c5-nmo": "C5-2009-04-01.json",
    "tslp-nasal-polyps": "TSLP.json",
    "il23p19-uc": "IL23P19-2015-12-09.json",
    "dpp1-bronchiectasis": "DPP1-2017-10-31.json",
}

NEW_RECORDS = (
    {
        "slug": "il23p19-uc",
        "target": "IL-23 p19",
        "disease": "Ulcerative Colitis",
        "drug": "mirikizumab (LY3074828, Omvoh)",
        "approval_date": "2023-10-26 (FDA)",
        "freeze_date": "2015-12-09",
        "first_trial": "NCT02589665; Phase 2; start 2015-12-09; ulcerative colitis.",
        "source": "ClinicalTrials.gov API v2, checked 2026-11-30; FDA Drug Trials Snapshot OMVOH.",
    },
    {
        "slug": "dpp1-bronchiectasis",
        "target": "DPP1 (CTSC)",
        "disease": "Non-Cystic Fibrosis Bronchiectasis",
        "drug": "brensocatib (INS1007, Brinsupri)",
        "approval_date": "2025-08-12 (FDA)",
        "freeze_date": "2017-10-31",
        "first_trial": "NCT03218917; Phase 2; start 2017-10-31; non-cystic fibrosis bronchiectasis.",
        "source": "ClinicalTrials.gov API v2, checked 2026-11-30; FDA Drug Trials Snapshot BRINSUPRI.",
    },
)

def check() -> None:
    assert len(PAIRS) == 9
    slugs = [row[0] for row in PAIRS]
    assert len(set(slugs)) == len(slugs)
    assert "c5-mg" not in slugs
    assert "cd19-igg4" not in slugs
    assert "il5-copd" not in slugs
    assert "il5ra-churg-strauss" not in slugs
    assert dict((row[0], row[1]) for row in PAIRS)["il23p19-uc"] == "IL-23 p19"
    assert dict((row[0], row[1]) for row in PAIRS)["dpp1-bronchiectasis"] == "DPP1 (CTSC)"
    assert len(BINARY_PAIRS) == len(PAIRS)
    assert {row["slug"] for row in NEW_RECORDS} == {"il23p19-uc", "dpp1-bronchiectasis"}
    check_against_known()
    print("check ok")


def check_against_known() -> None:
    """A pair is only a test if its disease was not already a known indication.

    The known set is written by the audit stage. If the set for a pair holds the
    pair's own disease, the freeze date is wrong and the pair measures nothing.
    """
    here = Path(__file__).resolve().parent
    import assess

    for slug, _target, disease, as_of in PAIRS:
        name = KNOWN_FILES.get(slug)
        path = here / "known" / name if name else None
        if not path or not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload.get("as_of") == as_of, (
            f"{slug}: known file is built for {payload.get('as_of')}, the pair uses {as_of}"
        )
        names = assess.known_names(payload)
        assert not assess.is_known({"name": disease}, names), (
            f"{slug}: {disease} is already in the known set at {as_of}"
        )



if __name__ == "__main__":
    check()
