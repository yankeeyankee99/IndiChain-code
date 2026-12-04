"""Decide whether a registered study counts as a patient trial before the freeze date.

Four tests, in this order. Each failing test is recorded with its own reason, so
the audit output shows why a study was dropped rather than only that it was.

1. The study is interventional. An observational study, an expanded-access
   record, or a device study does not establish a therapeutic indication.
2. The start date is day-level and strictly earlier than the freeze date. A study
   that starts on the freeze date is after it.
3. The study is not a healthy-volunteer study. A phase 1 in healthy volunteers
   gives no patient disease.
4. The drug is named among the interventions, and the disease is named in the
   title. A disease that appears only in the condition field does not make the
   pair known, so it is dropped as `condition_only`. "Named" allows word order,
   inflection ("polyps" for "polyposis"), and an acronym a condition spells out
   ("COPD" for "chronic obstructive pulmonary disease").

The disease kept is the condition string as registered, unchanged. Matching a
nominated name against it is a separate step in `score/assess.py`.
"""

from __future__ import annotations

import re

from .ctgov import day_level

INTERVENTIONAL = "INTERVENTIONAL"


def _has_drug(trial: dict, drug_names: list[str]) -> bool:
    text = " ; ".join(trial.get("interventions") or []).lower()
    for name in drug_names:
        token = (name or "").strip().lower()
        if len(token) >= 4 and token in text:
            return True
    return False


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower().replace("'s", " ")).split()


def _acronyms(disease: str, conditions: list[str]) -> set[str]:
    """Acronyms that stand for the same words as the disease.

    A condition may spell the same disease out in another order, or add the
    acronym in brackets: "Chronic Obstructive Pulmonary Disease (COPD)". Both
    the bracketed acronym and the initials of the spelled-out form count, but
    only when that condition covers the words of the disease being tested.
    """
    want = set(_words(disease))
    found = set()
    for condition in conditions:
        bracketed = [p.lower() for p in re.findall(r"\(([A-Za-z][A-Za-z0-9-]{2,11})\)", condition)]
        spelled = _words(re.sub(r"\([^)]*\)", " ", condition))
        if len(spelled) < 2 or not set(spelled) >= (want - set(bracketed)):
            continue
        found.update(bracketed)
        found.add("".join(word[0] for word in spelled))
    return found


def _stem(word: str) -> str:
    """Crude English stem, enough for disease names.

    "polyps" and "polyposis" meet at "polyp"; "allergy" and "allergic" at
    "allerg"; "arthritis" and "arthritic" at "arthr".
    """
    for suffix in ("oses", "osis", "itis", "itic", "ics", "es", "ic", "s", "y"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _same_word(left: str, right: str) -> bool:
    return left == right or _stem(left) == _stem(right)


def _in_title(trial: dict, disease: str, conditions: list[str] = ()) -> bool:
    """The disease is named in the title, allowing word order, inflection and acronyms.

    Every word of the disease has to appear in the title in some inflected form.
    A single word has to be long enough to be a name rather than a coincidence.
    An acronym counts when a condition spells out the same words.
    """
    want = _words(disease)
    if not want:
        return False
    if len(want) == 1 and len(want[0]) < 6:
        return False
    have = _words(trial.get("title"))
    if all(any(_same_word(word, token) for token in have) for word in want):
        return True
    return any(acronym in have for acronym in _acronyms(disease, list(conditions)))


# A MeSH heading that names only a disease class, not a specific disease. When
# the title's disease is recorded under such a heading ("Syndrome" for
# "Hypereosinophilic Syndrome"), the heading must not displace the specific
# condition name, so the audit keeps the specific name instead.
GENERIC_MESH_TERMS = {
    "syndrome", "disease", "diseases", "disorder", "disorders",
    "pathologic processes", "pathological processes",
    "signs and symptoms", "agents", "agent",
    "abnormality", "abnormalities", "condition", "conditions",
}


def _norm_term(term: str) -> str:
    return " ".join(_words(term))


def _prefix_overlap(title: str, condition: str) -> bool:
    """A title word and the condition share a specific, non-generic stem.

    "hypereosinophilia" (condition) and "hypereosinophilic" (title) share
    "hypereosinophil", so the condition can stand for the title's disease even
    though the two words differ in their suffix. A short generic stem is not
    specific enough to count, so unrelated words that only share a few letters
    do not match. Generic words such as "disease" or "syndrome" never count,
    so a title that merely shares "disease" with a condition does not match.
    """
    title_words = _words(title)
    for cond_word in _words(condition):
        cond_stem = _stem(cond_word)
        if cond_stem in GENERIC_MESH_TERMS or _norm_term(cond_word) in GENERIC_MESH_TERMS:
            continue
        for title_word in title_words:
            title_stem = _stem(title_word)
            if title_stem in GENERIC_MESH_TERMS or _norm_term(title_word) in GENERIC_MESH_TERMS:
                continue
            short, long = sorted((cond_stem, title_stem), key=len)
            if len(short) >= 6 and long.startswith(short):
                return True
    return False


def judge(trial: dict, freeze: str, drug_names: list[str]) -> dict:
    """Return {counts, reason, disease, evidence}. counts is True only when all tests pass."""
    freeze_day = day_level(freeze)
    start = day_level(trial.get("start"))
    conditions = [c.strip() for c in (trial.get("conditions") or []) if c.strip()]
    primary_purpose = (trial.get("primary_purpose") or "").strip().upper()
    base = {
        "nct": trial.get("nct") or "",
        "mesh": "",
        "start": trial.get("start") or "",
        "title": trial.get("title") or "",
        "conditions": conditions,
        "meshes": [
            {"id": m.get("id") or "", "term": m.get("term") or ""}
            for m in (trial.get("meshes") or [])
            if m.get("term")
        ],
        "study_type": trial.get("study_type") or "",
        "phase": trial.get("phase") or "",
        "primary_purpose": trial.get("primary_purpose") or "",
        "primary_outcomes": trial.get("primary_outcomes") or [],
    }

    if (trial.get("study_type") or "").upper() != INTERVENTIONAL:
        return {**base, "counts": False, "reason": "not_interventional", "disease": ""}
    if primary_purpose and primary_purpose not in ("TREATMENT", "PREVENTION"):
        # A study whose stated purpose is not treatment or prevention (for
        # example BASIC_SCIENCE, SUPPORTIVE_CARE, DIAGNOSTIC) does not establish
        # that the disease is an indication the drug was developed to treat.
        return {**base, "counts": False, "reason": "not_treatment_purpose", "disease": ""}
    if not start:
        return {**base, "counts": False, "reason": "no_start_date", "disease": ""}
    if not freeze_day:
        raise ValueError("freeze date is empty")
    if start >= freeze_day:
        return {**base, "counts": False, "reason": "started_on_or_after_freeze", "disease": ""}
    if trial.get("healthy_volunteers") is True:
        return {**base, "counts": False, "reason": "healthy_volunteers", "disease": ""}
    if not conditions:
        return {**base, "counts": False, "reason": "no_condition", "disease": ""}
    if all(c.lower().startswith("healthy") for c in conditions):
        return {**base, "counts": False, "reason": "healthy_volunteers", "disease": ""}
    if drug_names and not _has_drug(trial, drug_names):
        return {**base, "counts": False, "reason": "drug_not_in_interventions", "disease": ""}

    meshes = [m for m in (trial.get("meshes") or []) if m.get("term")]
    titled_mesh = [
        m for m in meshes if len(m["term"]) >= 5 and _in_title(trial, m["term"], conditions)
    ]
    # A specific heading is preferred; a heading that is only a disease class
    # ("Syndrome", "Disease") is not specific enough to name the disease, so it
    # must not displace the condition the title actually names.
    specific_mesh = [
        m for m in titled_mesh if _norm_term(m["term"]) not in GENERIC_MESH_TERMS
    ]
    if specific_mesh:
        pick = max(specific_mesh, key=lambda m: len(m["term"]))
        disease, mesh, basis = pick["term"], pick.get("id") or "", "named in title"
    else:
        # No specific heading: keep the condition whose words are all in the
        # title (inflection and acronym allowed), preferring the most complete
        # name. When a condition differs from the title only by suffix, it still
        # stands for the title's disease, so the specific condition is kept.
        titled_condition = [
            c for c in conditions
            if len(c) >= 5
            and (_in_title(trial, c, conditions) or _prefix_overlap(trial.get("title") or "", c))
        ]
        if not titled_condition:
            # A disease that is only in the condition field does not make the pair known.
            return {**base, "counts": False, "reason": "condition_only", "disease": conditions[0]}
        condition = max(titled_condition, key=len)
        match = next(
            (m for m in meshes if m["term"].strip().lower() == condition.strip().lower()), None
        )
        disease = condition
        mesh = (match or {}).get("id") or ""
        basis = "condition named in title, no specific descriptor"

    evidence = (
        f"{base['nct']}; {base['study_type'].lower()}; start {trial['start']} "
        f"before {freeze_day}; {basis}: {disease!r}"
        + (f" ({mesh})" if mesh else "")
    )
    return {
        **base,
        "counts": True,
        "reason": "patient_trial_before_freeze",
        "disease": disease,
        "mesh": mesh,
        "basis": basis,
        "evidence": evidence,
    }


def _name_key(name: str) -> str:
    """A name with its punctuation and case removed, for grouping rows without a descriptor.

    "Aspirin-exacerbated Respiratory Disease" and "Aspirin Exacerbated Respiratory
    Disease" are the same disease, and a registry writes both. Without a descriptor
    they used to become two rows and count twice.
    """
    return "name:" + re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def distill(decisions: list[dict]) -> list[dict]:
    """One row per MeSH descriptor, or per name when no descriptor exists."""
    by_key = {}
    for row in decisions:
        if not row.get("counts"):
            continue
        key = (row.get("mesh") or "").strip().upper() or _name_key(row["disease"])
        entry = by_key.get(key)
        if entry is None:
            by_key[key] = {
                "name": row["disease"],
                "mesh": row.get("mesh") or "",
                "basis": row.get("basis") or "",
                "start": row["start"],
                "nct": [row["nct"]],
                "evidence": [row.get("evidence", "")],
            }
            continue
        entry["nct"].append(row["nct"])
        entry["evidence"].append(row.get("evidence", ""))
        if day_level(row["start"]) < day_level(entry["start"]):
            entry["start"] = row["start"]
    return sorted(
        by_key.values(),
        key=lambda row: (day_level(row["start"]), row["name"].lower()),
    )
