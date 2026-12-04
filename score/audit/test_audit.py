"""Offline tests for the audit. Every external reply is a recorded fixture."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORE = HERE.parent
sys.path.insert(0, str(SCORE))

from audit import ctgov, drugs, judge, run_audit  # noqa: E402


def study(nct, start, conditions, interventions, study_type="INTERVENTIONAL", healthy=None, title="", meshes=None):
    payload = {
        "protocolSection": {
            "identificationModule": {"nctId": nct, "briefTitle": title or f"{nct} title"},
            "statusModule": {"startDateStruct": {"date": start}, "overallStatus": "COMPLETED"},
            "designModule": {"studyType": study_type, "phases": ["PHASE2"]},
            "conditionsModule": {"conditions": conditions},
            "armsInterventionsModule": {
                "interventions": [{"name": name} for name in interventions]
            },
            "eligibilityModule": ({"healthyVolunteers": healthy} if healthy is not None else {}),
        }
    }
    if meshes is not None:
        payload["derivedSection"] = {
            "conditionBrowseModule": {
                "meshes": [{"id": mid, "term": term} for mid, term in meshes]
            }
        }
    return payload


def test_pagination() -> None:
    pages = {
        "": {"studies": [study("NCT1", "2017-01", ["Bronchiectasis"], ["Brensocatib"])], "nextPageToken": "t1"},
        "t1": {"studies": [study("NCT2", "2018-02", ["Bronchiectasis"], ["Brensocatib"])]},
    }
    seen = []

    def fake_get(url: str):
        seen.append(url)
        token = "t1" if "pageToken=t1" in url else ""
        return pages[token]

    payload = ctgov.search("Brensocatib", get=fake_get, page_size=1)
    assert payload["page_count"] == 2, payload
    assert payload["study_count"] == 2
    assert payload["truncated"] is False
    assert len(seen) == 2

    # A page limit that is hit leaves the run marked as truncated.
    payload = ctgov.search("Brensocatib", get=fake_get, page_size=1, max_pages=1)
    assert payload["truncated"] is True
    assert payload["study_count"] == 1


def test_normalize_and_dates() -> None:
    row = ctgov.normalize(study("NCT3", "2017-10-31", ["A", "B"], ["Drug X", "Placebo"], healthy=False))
    assert row["nct"] == "NCT3"
    assert row["conditions"] == ["A", "B"]
    assert row["interventions"] == ["Drug X", "Placebo"]
    assert row["healthy_volunteers"] is False
    assert ctgov.day_level("2017") == "2017-01-01"
    assert ctgov.day_level("2017-10") == "2017-10-01"
    assert ctgov.day_level("2017-10-31") == "2017-10-31"
    assert ctgov.day_level("") == ""


def test_judge_rules() -> None:
    freeze = "2017-10-31"
    names = ["Brensocatib", "INS1007"]

    counted = judge.judge(
        ctgov.normalize(
            study(
                "NCT10",
                "2017-02-01",
                ["Bronchiectasis"],
                ["Brensocatib"],
                healthy=False,
                title="A Study of Brensocatib in Bronchiectasis",
                meshes=[("D001996", "Bronchiectasis")],
            )
        ),
        freeze,
        names,
    )
    assert counted["counts"] is True
    assert counted["disease"] == "Bronchiectasis"
    assert counted["mesh"] == "D001996"
    assert counted["basis"] == "named in title"
    assert "before 2017-10-31" in counted["evidence"]

    on_freeze = judge.judge(
        ctgov.normalize(study("NCT11", "2017-10-31", ["Bronchiectasis"], ["Brensocatib"])), freeze, names
    )
    assert on_freeze["counts"] is False and on_freeze["reason"] == "started_on_or_after_freeze"

    observational = judge.judge(
        ctgov.normalize(study("NCT12", "2016-01-01", ["Bronchiectasis"], ["Brensocatib"], study_type="OBSERVATIONAL")),
        freeze,
        names,
    )
    assert observational["reason"] == "not_interventional"

    healthy = judge.judge(
        ctgov.normalize(study("NCT13", "2016-01-01", ["Healthy Volunteers"], ["Brensocatib"], healthy=True)),
        freeze,
        names,
    )
    assert healthy["reason"] == "healthy_volunteers"

    other_drug = judge.judge(
        ctgov.normalize(study("NCT14", "2016-01-01", ["Bronchiectasis"], ["Placebo"])), freeze, names
    )
    assert other_drug["reason"] == "drug_not_in_interventions"

    # No title match, so the first listed condition is the one attributed.
    three = [("D006973", "Hypertension"), ("D003924", "Diabetes Mellitus"), ("D001996", "Bronchiectasis")]
    third = judge.judge(
        ctgov.normalize(
            study("NCT15", "2016-01-01", ["Hypertension", "Diabetes", "Bronchiectasis"], ["Brensocatib"], meshes=three)
        ),
        freeze,
        names,
    )
    assert third["counts"] is False and third["reason"] == "condition_only"

    titled = judge.judge(
        ctgov.normalize(
            study(
                "NCT16",
                "2016-01-01",
                ["Hypertension", "Diabetes", "Bronchiectasis"],
                ["Brensocatib"],
                title="Brensocatib in bronchiectasis",
                meshes=three,
            )
        ),
        freeze,
        names,
    )
    assert titled["counts"] is True and titled["disease"] == "Bronchiectasis"
    assert titled["basis"] == "named in title"

    # A possessive in the title still names the disease.
    possessive = judge.judge(
        ctgov.normalize(
            study(
                "NCT20",
                "2016-01-01",
                ["Crohn Disease"],
                ["Brensocatib"],
                title="A Study in Patients With Crohn's Disease",
                meshes=[("D003424", "Crohn Disease")],
            )
        ),
        freeze,
        names,
    )
    assert possessive["counts"] is True and possessive["mesh"] == "D003424"

    # A condition named in the title but with no MeSH block still counts, unnamed descriptor.
    bare = judge.judge(
        ctgov.normalize(
            study("NCT18", "2016-01-01", ["Sarcoidosis"], ["Brensocatib"], title="Brensocatib in Sarcoidosis")
        ),
        freeze,
        names,
    )
    assert bare["counts"] is True and bare["mesh"] == ""
    assert bare["basis"] == "condition named in title, no specific descriptor"

    # A title whose disease is only recorded under a generic heading must not
    # collapse to that heading; the specific condition name is kept instead.
    # This mirrors NCT02130882: the title says "Hypereosinophilic Syndrome",
    # the registry records the specific condition "Hypereosinophilia" (suffix
    # differs), and the only descriptor is the generic "Syndrome".
    generic_mesh = judge.judge(
        ctgov.normalize(
            study(
                "NCT21",
                "2016-01-01",
                ["Hypereosinophilia"],
                ["Brensocatib"],
                title="Safety and Efficacy in Subjects With Hypereosinophilic Syndrome",
                meshes=[("D013577", "Syndrome"), ("D004802", "Eosinophilia")],
            )
        ),
        freeze,
        names,
    )
    assert generic_mesh["counts"] is True
    assert generic_mesh["disease"] == "Hypereosinophilia"
    # The generic "Syndrome" heading must not leak in as the disease name or
    # its descriptor; the specific condition keeps no descriptor here.
    assert generic_mesh["mesh"] == ""
    assert generic_mesh["basis"] == "condition named in title, no specific descriptor"

    # The title uses a synonym that is not the MeSH term: the condition string still matches.
    synonym = judge.judge(
        ctgov.normalize(
            study(
                "NCT19",
                "2016-01-01",
                ["Non-Cystic Fibrosis Bronchiectasis"],
                ["Brensocatib"],
                title="Brensocatib in non-cystic fibrosis bronchiectasis",
                meshes=[("D001996", "Bronchiectasis")],
            )
        ),
        freeze,
        names,
    )
    assert synonym["counts"] is True
    # The descriptor term is a substring of the title wording, so the descriptor is kept.
    assert synonym["basis"] == "named in title" and synonym["mesh"] == "D001996"

    # A title that uses the acronym the condition spells out names the disease.
    acronym = judge.judge(
        ctgov.normalize(
            study(
                "NCT20",
                "2016-01-01",
                ["Chronic Obstructive Pulmonary Disease (COPD)"],
                names,
                title="Tezepelumab COPD Exacerbation Study",
                meshes=[("D029424", "Pulmonary Disease, Chronic Obstructive")],
            )
        ),
        freeze,
        names,
    )
    assert acronym["counts"] is True, acronym
    assert acronym["mesh"] == "D029424" and acronym["basis"] == "named in title"

    # The condition spells the disease out without brackets; the title still uses its initials.
    spelled = judge.judge(
        ctgov.normalize(
            study(
                "NCT22",
                "2016-01-01",
                ["Chronic Obstructive Pulmonary Disease"],
                names,
                title="Dupilumab in COPD With Type 2 Inflammation",
                meshes=[("D029424", "Pulmonary Disease, Chronic Obstructive")],
            )
        ),
        freeze,
        names,
    )
    assert spelled["counts"] is True, spelled
    assert spelled["mesh"] == "D029424"

    # Inflection alone does not break the name: polyps / polyposis, allergy / allergic.
    for nct, condition, title in (
        ("NCT23", "Nasal Polyps", "Dupilumab in Chronic Rhinosinusitis With Nasal Polyposis"),
        ("NCT24", "Food Allergy", "Dupilumab in Food Allergic Patients"),
    ):
        row = judge.judge(
            ctgov.normalize(study(nct, "2016-01-01", [condition], names, title=title)),
            freeze,
            names,
        )
        assert row["counts"] is True, row
        assert row["basis"] == "condition named in title, no specific descriptor"

    # An acronym for different words does not stand in for this disease.
    other = judge.judge(
        ctgov.normalize(
            study(
                "NCT21",
                "2016-01-01",
                ["Chronic Obstructive Pulmonary Disease (COPD)"],
                names,
                title="A Study of Pancreatic Disease",
                meshes=[("D029424", "Pulmonary Disease, Chronic Obstructive")],
            )
        ),
        freeze,
        names,
    )
    assert other["counts"] is False and other["reason"] == "condition_only"

    no_start = judge.judge(
        ctgov.normalize(study("NCT17", "", ["Bronchiectasis"], ["Brensocatib"])), freeze, names
    )
    assert no_start["reason"] == "no_start_date"


def test_distill() -> None:
    rows = [
        {"counts": True, "disease": "Bronchiectasis", "mesh": "D001996", "start": "2018-06-01", "nct": "NCT2", "evidence": "e2"},
        {"counts": True, "disease": "Bronchiectasis", "mesh": "D001996", "start": "2017-02-01", "nct": "NCT1", "evidence": "e1"},
        {"counts": True, "disease": "Paroxysmal Hemoglobinuria, Nocturnal", "mesh": "D006457", "start": "2005-05-01", "nct": "NCT3", "evidence": "e3"},
        {"counts": True, "disease": "Hemoglobinuria, Paroxysmal", "mesh": "D006457", "start": "2004-10-01", "nct": "NCT4", "evidence": "e4"},
        {"counts": False, "disease": "Asthma", "mesh": "", "start": "2016-01-01", "nct": "NCT0", "reason": "healthy_volunteers"},
    ]
    out = judge.distill(rows)
    assert len(out) == 2, out
    by_mesh = {row["mesh"]: row for row in out}
    assert by_mesh["D001996"]["start"] == "2017-02-01"
    assert by_mesh["D001996"]["nct"] == ["NCT2", "NCT1"]
    # Two spellings of one descriptor stay one row, and the earliest start survives.
    assert by_mesh["D006457"]["start"] == "2004-10-01"
    assert by_mesh["D006457"]["nct"] == ["NCT3", "NCT4"]


def test_distill_without_descriptor() -> None:
    """With no descriptor, punctuation and case alone must not split one disease in two."""
    rows = [
        {"counts": True, "disease": "Aspirin-exacerbated Respiratory Disease", "mesh": "", "start": "2018-09-05", "nct": "NCT1"},
        {"counts": True, "disease": "Aspirin Exacerbated Respiratory Disease", "mesh": "", "start": "2020-06-01", "nct": "NCT2"},
        {"counts": True, "disease": "Hand Eczema", "mesh": "", "start": "2020-08-01", "nct": "NCT3"},
    ]
    out = judge.distill(rows)
    assert len(out) == 2, out
    first = [row for row in out if row["nct"][0] == "NCT1"][0]
    assert first["start"] == "2018-09-05" and first["nct"] == ["NCT1", "NCT2"]


def test_drug_sources() -> None:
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
                    "rows": [
                        {
                            "maxClinicalStage": "APPROVAL",
                            "drug": {
                                "id": "CHEMBL3900409",
                                "name": "BRENSOCATIB",
                                "synonyms": [
                                    {"label": "INS1007"},
                                    {"label": "Brensocatib"},
                                    {"label": "AZD7986"},
                                ],
                            },
                        }
                    ],
                },
            }
        }

    def fake_get(url: str) -> dict:
        if "target.json" in url:
            return {"targets": [{"target_chembl_id": "CHEMBL2252"}]}
        if "mechanism.json" in url:
            return {
                "mechanisms": [
                    {"molecule_chembl_id": "CHEMBL3900409", "max_phase": 3},
                    {"molecule_chembl_id": "CHEMBL2107934", "max_phase": 1},
                ]
            }
        return {"pref_name": "GSK-2793660" if "CHEMBL2107934" in url else "BRENSOCATIB"}

    found = drugs.target_drugs("CTSC", post=fake_post, get=fake_get, seeds=Path("/nonexistent"))
    names = [row["name"] for row in found["drugs"]]
    assert names == ["BRENSOCATIB", "GSK-2793660"], names
    assert found["drugs"][0]["sources"] == ["opentargets", "chembl"]
    # Synonyms the database lists become aliases, so a trial that writes the code
    # name instead of the approved name is still attributed to the drug.
    assert found["drugs"][0]["aliases"] == ["INS1007", "AZD7986"], found["drugs"][0]["aliases"]
    assert found["uniprot"] == "P53634"

    with tempfile.TemporaryDirectory() as tmp:
        seed = Path(tmp) / "seeds.json"
        seed.write_text(json.dumps({"CTSC": [{"name": "AZD7986", "aliases": ["INS1007"]}]}), encoding="utf-8")
        found = drugs.target_drugs("CTSC", post=fake_post, get=fake_get, seeds=seed)
        assert "AZD7986" in [row["name"] for row in found["drugs"]]
        assert found["sources"]["seed"] == 1

        # An exclusion is recorded with the reason that was written for it.
        seed.write_text(
            json.dumps({"CTSC": {"exclude": [{"name": "BRENSOCATIB", "reason": "p40 not p19"}]}}),
            encoding="utf-8",
        )
        found = drugs.target_drugs("CTSC", post=fake_post, get=fake_get, seeds=seed)
        assert "BRENSOCATIB" not in [row["name"] for row in found["drugs"]]
        assert found["excluded_drugs"] == [{"name": "BRENSOCATIB", "reason": "p40 not p19"}]
        assert found["sources"]["excluded"] == 1


def test_target_names() -> None:
    assert drugs.candidates("CTSC") == ["CTSC"]
    assert drugs.candidates("DPP1 (CTSC)") == ["DPP1 (CTSC)", "DPP1", "CTSC"]
    assert drugs.candidates("IL-23 p19") == ["IL-23 p19", "IL23A"]
    assert "KCNA3" in drugs.candidates("Kv1.3")

    asked = []

    def fake_post(query: str) -> dict:
        term = query.split('queryString: "')[1].split('"')[0]
        asked.append(term)
        if term.upper() == "IL23A":
            return {"search": {"hits": [{"id": "ENSG00000110944", "name": "IL23A"}]}}
        return {"search": {"hits": []}}

    found = drugs.resolve_target("IL-23 p19", post=fake_post)
    assert found["ensembl"] == "ENSG00000110944"
    assert found["query_used"] == "IL23A"
    assert asked == ["IL-23 p19", "IL23A"]

    # Open Targets has no hit for the hyphenated receptor name, only for IGF1R.
    assert "IGF1R" in drugs.candidates("IGF-1R")


def test_merge_forms() -> None:
    """A salt and its parent are one molecule, and the stronger stage wins."""
    rows = drugs.merge(
        [
            {"name": "GEFAPIXANT", "stage": "APPROVAL", "source": "opentargets"},
            {"name": "GEFAPIXANT CITRATE", "stage": "4", "source": "opentargets"},
            {"name": "DAPAGLIFLOZIN", "stage": "WITHDRAWAL", "source": "opentargets"},
            {"name": "DAPAGLIFLOZIN PROPANEDIOL", "stage": "APPROVAL", "source": "opentargets"},
            {"name": "ERTUGLIFLOZIN PIDOLATE", "stage": "APPROVAL", "source": "opentargets"},
        ]
    )
    by_name = {row["name"]: row for row in rows}
    assert set(by_name) == {"GEFAPIXANT", "DAPAGLIFLOZIN", "ERTUGLIFLOZIN"}, set(by_name)
    assert by_name["GEFAPIXANT"]["aliases"] == ["GEFAPIXANT CITRATE"]
    assert by_name["DAPAGLIFLOZIN"]["stage"] == "APPROVAL"
    assert drugs.base_name("TOFOGLIFLOZIN ANHYDROUS") == "TOFOGLIFLOZIN"
    # A molecule that is only a salt stays as written; the last word is not always a form.
    assert drugs.base_name("INSULIN GLARGINE") == "INSULIN GLARGINE"


def test_audit_end_to_end() -> None:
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
        study(
            "NCT03218917",
            "2017-10-31",
            ["Non-Cystic Fibrosis Bronchiectasis"],
            ["Brensocatib"],
            title="Brensocatib in non-cystic fibrosis bronchiectasis",
            meshes=[("D001996", "Bronchiectasis")],
        ),
        study(
            "NCT02088684",
            "2015-05-01",
            ["Cystic Fibrosis"],
            ["Brensocatib"],
            title="A Study of Brensocatib in Cystic Fibrosis",
            meshes=[("D003550", "Cystic Fibrosis")],
        ),
        study(
            "NCT09999999",
            "2019-01-01",
            ["Asthma"],
            ["Brensocatib"],
            title="Brensocatib in Asthma",
            meshes=[("D001249", "Asthma")],
        ),
        # Interventional, before the freeze, drug named, but the disease is only
        # in the condition field. It is listed separately, not counted.
        study(
            "NCT02088685",
            "2016-01-01",
            ["Chronic Bronchitis"],
            ["Brensocatib"],
            title="Brensocatib in Chronic Airway Disease",
        ),
    ]

    def fake_trial_get(url: str) -> dict:
        return {"studies": trials, "totalCount": len(trials)}

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        payload = run_audit.audit(
            "CTSC",
            "2017-10-31",
            out=tmpdir / "known.json",
            raw_root=tmpdir / "raw",
            post=fake_post,
            get=fake_get,
            trial_get=fake_trial_get,
            seeds=tmpdir / "none.json",
        )
        assert payload["audit_complete"] is True, payload["notes"]
        assert [row["name"] for row in payload["known"]] == ["Cystic Fibrosis"]
        assert payload["excluded"]["started_on_or_after_freeze"] == 2
        # A dropped trial stays inspectable: what it was, and why it was dropped.
        assert [row["nct"] for row in payload["condition_only"]] == ["NCT02088685"]
        assert payload["condition_only"][0]["condition"] == "Chronic Bronchitis"
        written = json.loads((tmpdir / "known.json").read_text(encoding="utf-8"))
        assert written["audit_complete"] is True
        # The file states the rule the code applies: a condition-only trial is not counted.
        assert written["rules"]["attribution"].endswith("disease named in the trial title")
        assert (tmpdir / "raw" / "CTSC-2017-10-31" / "Brensocatib.json").is_file()

        # A failed drug lookup raises: no file is written from a half-run.
        def failing_post(query: str) -> dict:
            raise RuntimeError("opentargets down")

        try:
            run_audit.audit("CTSC", "2017-10-31", out=tmpdir / "b.json", raw_root=tmpdir / "raw2",
                            post=failing_post, get=fake_get, trial_get=fake_trial_get)
            raise AssertionError("a failed target lookup must raise")
        except RuntimeError:
            pass
        assert not (tmpdir / "b.json").exists()

        # A failed drug-database call leaves the known set unwritten but marks it unread.
        def broken_get(url: str) -> dict:
            raise RuntimeError("chembl down")

        partial = run_audit.audit(
            "CTSC",
            "2017-10-31",
            out=tmpdir / "c.json",
            raw_root=tmpdir / "raw3",
            post=fake_post,
            get=broken_get,
            trial_get=fake_trial_get,
            seeds=tmpdir / "none.json",
        )
        assert partial["audit_complete"] is False
        assert any("chembl unavailable" in note for note in partial["notes"])


def test_decision_file() -> None:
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
        study(
            "NCT1",
            "2016-01-01",
            ["Cystic Fibrosis"],
            ["Brensocatib"],
            title="Brensocatib in Cystic Fibrosis",
            meshes=[("D003550", "Cystic Fibrosis")],
        ),
        # The disease is only in the condition field, so the default drops it.
        study("NCT2", "2016-01-01", ["Asthma"], ["Brensocatib"], title="Brensocatib in chronic airway disease"),
    ]

    def fake_trial_get(url: str) -> dict:
        return {"studies": trials, "totalCount": 2}

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        base = {"target": "CTSC", "as_of": "2017-10-31"}

        # An adjudicated count brings back a trial the default drops, and keeps why.
        keep = tmpdir / "keep.json"
        keep.write_text(
            json.dumps(
                {
                    **base,
                    "overrides": {
                        "count": [{"nct": "NCT2", "disease": "Asthma", "mesh": "D001249",
                                   "reason": "title names the disease only in the condition field"}],
                        "drop": [{"nct": "NCT404", "reason": "not in the record"}],
                    },
                }
            ),
            encoding="utf-8",
        )
        payload = run_audit.audit(
            "CTSC", "2017-10-31", out=tmpdir / "a.json", raw_root=tmpdir / "raw",
            post=fake_post, get=fake_get, trial_get=fake_trial_get,
            seeds=tmpdir / "none.json", decision_file=keep,
        )
        names = [row["name"] for row in payload["known"]]
        assert names == ["Asthma", "Cystic Fibrosis"], names
        assert payload["adjudication"]["applied"] == [{"nct": "NCT2", "action": "count", "disease": "Asthma"}]
        assert payload["adjudication"]["skipped"][0]["nct"] == "NCT404"
        assert any("applied to no queried trial" in note for note in payload["notes"])
        asthma = next(row for row in payload["known"] if row["name"] == "Asthma")
        assert asthma["mesh"] == "D001249"
        assert asthma["basis"].startswith("adjudicated:")

        # An adjudicated drop removes a trial the default keeps.
        drop = tmpdir / "drop.json"
        drop.write_text(
            json.dumps({**base, "overrides": {"drop": [{"nct": "NCT1", "reason": "healthy re-analysis"}]}}),
            encoding="utf-8",
        )
        payload = run_audit.audit(
            "CTSC", "2017-10-31", out=tmpdir / "b.json", raw_root=tmpdir / "raw",
            post=fake_post, get=fake_get, trial_get=fake_trial_get,
            seeds=tmpdir / "none.json", decision_file=drop,
        )
        assert payload["known"] == []
        assert payload["excluded"]["adjudicated_drop"] == 1

        # The scope block removes a drug before any trial is fetched.
        scope = tmpdir / "scope.json"
        scope.write_text(
            json.dumps({**base, "scope": {"exclude": [{"name": "Brensocatib", "reason": "not selective"}]}}),
            encoding="utf-8",
        )
        payload = run_audit.audit(
            "CTSC", "2017-10-31", out=tmpdir / "c.json", raw_root=tmpdir / "raw",
            post=fake_post, get=fake_get, trial_get=fake_trial_get,
            seeds=tmpdir / "none.json", decision_file=scope,
        )
        assert payload["drugs"] == []
        assert payload["excluded_drugs"] == [{"name": "Brensocatib", "reason": "not selective"}]
        assert payload["audit_complete"] is False


def test_compare() -> None:
    known = [
        {"name": "Allergic Asthma", "mesh": "D011160", "start": "2007-09-01"},
        {"name": "Cardio-pulmonary Bypass", "mesh": "D002315", "start": "2002-01-01", "nct": ["NCT00048308"]},
        {"name": "Myasthenia Gravis", "mesh": "D009157", "start": "2008-10-01"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        manual = Path(tmp) / "manual.json"
        manual.write_text(
            json.dumps(
                {
                    "known": [
                        {"name": "Asthma", "start": "2007-09"},
                        {"name": "Myasthenia Gravis", "mesh": "D009157", "start": "2008-10"},
                        {"name": "Coronary Artery Bypass", "start": "2002-01", "nct": "NCT00048308"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        diff = run_audit.compare_known(known, manual)
        assert diff["audit_count"] == 3 and diff["manual_count"] == 3
        # Same trial under a different disease wording counts as shared.
        assert diff["shared"] == 3, diff
        assert diff["audit_only"] == []
        assert diff["manual_only"] == []
        assert run_audit.compare_known(known, Path(tmp) / "absent.json")["missing"] is True

    # The same disease written with the words in a different order is one row.
    manual = Path(tempfile.mkdtemp()) / "m.json"
    manual.write_text(
        json.dumps(
            {
                "known": [
                    {
                        "name": "Hemoglobinuria, Paroxysmal",
                        "aliases": ["paroxysmal nocturnal hemoglobinuria"],
                        "start": "2004-10",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    diff = run_audit.compare_known(
        [{"name": "Paroxysmal Nocturnal Hemoglobinuria", "mesh": "", "start": "2007-11-01"}], manual
    )
    assert diff["shared"] == 1 and diff["audit_only"] == [] and diff["manual_only"] == []


def main() -> None:
    test_pagination()
    test_normalize_and_dates()
    test_judge_rules()
    test_distill()
    test_distill_without_descriptor()
    test_drug_sources()
    test_target_names()
    test_merge_forms()
    test_audit_end_to_end()
    test_decision_file()
    test_compare()
    print("audit tests ok")


if __name__ == "__main__":
    main()
