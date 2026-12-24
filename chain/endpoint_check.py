"""Endpoint names as retrieval keys.

A node is only reachable when its string occurs in an abstract. A span copied
from a definitional sentence often is not a term: "damage to the postsynaptic
membrane" is a clause, "postsynaptic membrane damage" never occurs in a title
or abstract, and a hop that searches for it returns nothing. The same holds on
the target side, where a copy can be a fragment ("binding site for C6") or a
sentence piece ("a series of phosphorylationevents").

This module produces other writings of the same concept, cheap ones first:

    shape       the string itself (a parenthetical abbreviation, a slash)
    mesh        the descriptor's preferred name and entry terms
    literature  the span papers actually use, read off Bohrium sentences
    model       the model's own alternatives, last because it is the least tied
                to a corpus

The caller decides: a writing is adopted only when PubMed returns a sentence
that names it and the anchor, so a wrong or widened name costs nothing.
"""

from __future__ import annotations

import json
import re

from net_live import split_sentences

# Suffixes a copied span carries that MeSH does not index as part of the term.
_TAIL = (" complex", " complexes", " activity", " pathway", " signaling", " signalling", " cascade")
_SLASH = re.compile(r"\s*/\s*")
_SPAN = re.compile(r"^\s*(\d+)\s*(?:\t|\s{2,})\s*(.+)$")


def text(value: object) -> str:
    return " ".join(str(value or "").split())


def key(value: object) -> str:
    """Letters and digits only. A head noun survives a missing space or a hyphen."""
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value or "").lower())


def tokens(value: object) -> list[str]:
    return [item for item in re.split(r"[^0-9A-Za-z\u4e00-\u9fff]+", str(value or "")) if item]


def head(value: object) -> str:
    parts = tokens(value)
    return parts[-1] if parts else ""


def _same_stem(a: object, b: object) -> bool:
    """Two word forms are the same concept under inflection/derivation.

    Keeps the MeSH entry terms "atheroscleroses" and "atherosclerotic" for
    "atherosclerosis", but not "atherogenesis" (only the "athero" prefix is
    shared) nor "cardiomyocyte"/"cardiomyopathy" (a cell vs a disease).
    Conservative by design: rejecting a spelling costs one more tier; accepting
    a different concept would adopt a wrong retrieval key.
    """
    ka = key(a)
    kb = key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    common = 0
    for x, y in zip(ka, kb):
        if x != y:
            break
        common += 1
    shorter = min(len(ka), len(kb))
    if max(len(ka), len(kb)) - shorter > 2:
        return False
    return shorter >= 6 and common >= max(6, (shorter * 4) // 5)


def keeps_head(original: str, candidate: str) -> bool:
    """A rewriting keeps the head noun. Dropping it is a change of concept.

    "postsynaptic membrane damage" may become "endplate damage" (damage stays)
    but not "postsynaptic membrane", which names the site rather than the injury.
    A single-word concept under word-form change (atherosclerosis, atheroscleroses,
    atherosclerotic) keeps its referent and is accepted when a candidate word
    shares a long common stem with it.
    """
    wanted = key(head(original))
    if wanted and wanted in key(candidate):
        return True
    if len(tokens(original)) == 1:
        return any(_same_stem(original, word) for word in tokens(candidate))
    return False


def well_formed(candidate: str) -> bool:
    """One generic noun is not a destination. Two tokens or more is a term."""
    return len(tokens(candidate)) >= 2


def shape_forms(name: str) -> list[str]:
    """Rewrites that need no lookup: an inner parenthetical, a slash alternative."""
    source = text(name)
    found: list[str] = []

    match = re.search(r"\s*\(([^()]{2,14})\)\s*", source)
    if match:
        inner = text(match.group(1))
        bare = text(source[: match.start()] + " " + source[match.end():])
        if bare and bare != source:
            found.append(bare)
        if inner:
            joined = text(source[: match.start()] + " " + inner + " " + source[match.end():])
            if joined != source:
                found.append(joined)

    if "/" in source:
        parts = [text(part) for part in _SLASH.split(source) if text(part)]
        if len(parts) == 2:
            found.extend(parts)

    return _clean(found, name)


def mesh_forms(clients, name: str) -> list[str]:
    """Preferred name and entry terms of the one descriptor this string names.

    An exact phrase often misses ("C5b-9 complex" is not a descriptor). Dropping
    one trailing suffix and asking again recovers it; two descriptors is a miss.
    """
    probe = text(name)
    attempts = [probe]
    low = probe.casefold()
    for tail in _TAIL:
        if low.endswith(tail):
            trimmed = text(probe[: -len(tail)])
            if trimmed:
                attempts.append(trimmed)
    for attempt in attempts:
        concept = clients.mesh_concept(attempt)
        forms = [text(item) for item in (concept.get("forms") or []) if text(item)]
        if concept.get("mesh") and forms:
            return _clean(forms, name)
    return []


def literature_forms(clients, ask, name: str, context: str, as_of, keep: int = 30) -> list[str]:
    """The spans papers use for this concept, read off sentences Bohrium returned.

    A miss is a miss: no key, no call. The reply is read as index, tab, span.
    """
    words = [*tokens(name)[:6], *tokens(context)[:6]]
    try:
        papers = clients._bohrium(
            f"papers that describe {name} in {context}", as_of, keep=keep, words=words,
        )
    except Exception:
        return []
    rows: list[str] = []
    seen = set()
    for paper in papers:
        for sentence in split_sentences(paper.text):
            folded = sentence.casefold()
            if folded in seen:
                continue
            seen.add(folded)
            rows.append(sentence)
            if len(rows) >= 120:
                break
        if len(rows) >= 120:
            break
    if not rows:
        return []
    listed = "\n".join(f"{index}. {row}" for index, row in enumerate(rows, 1))
    reply = ask(
        "TASK spans\n"
        f"Concept: {name}\n"
        f"Context: {context}\n"
        "Each numbered line is one sentence from a paper about this context.\n"
        "Write the exact continuous span of that sentence that names this concept.\n"
        "A line is the index, a tab, and the span. If the sentence does not name the concept, write the index, a tab, none.\n"
        "Keep the paper's own wording. Do not translate, pluralise, or add words.\n"
        "Do not stop before the last index.\n\n"
        + listed
    )
    found: list[str] = []
    for line in (reply or "").splitlines():
        match = _SPAN.match(line)
        if not match:
            continue
        span = text(match.group(2))
        if not span or span.casefold() == "none":
            continue
        found.append(span)
    return _clean(found, name)


def model_forms(ask, name: str, context: str, source: str = "") -> list[str]:
    """The model's own alternatives. Last tier, because only the corpus can say yes."""
    reply = ask(
        "TASK writings\n"
        f"Concept: {name}\n"
        f"Context: {context}\n"
        + (f"Sentence it was copied from: {source}\n" if source else "")
        + "Write up to five other ways papers name this same concept at the same granularity.\n"
        "One writing per line. No numbering, no explanation.\n"
        "Use the wording of titles and abstracts, not a definition.\n"
        "Do not write a wider class, a narrower subtype, or one generic noun.\n"
    )
    found: list[str] = []
    for line in (reply or "").splitlines():
        value = text(line.lstrip("-* \t"))
        if not value or value.upper().startswith("TASK") or ":" in value[:24]:
            continue
        found.append(value)
        if len(found) >= 5:
            break
    return _clean(found, name)


def corpus_forms(ask, name: str, context: str, source: str = "") -> list[str]:
    """Writings in the shape a title prints them: short, abbreviated, unqualified.

    An endpoint may be tried as a descriptive phrase, because the endpoint gate
    still checks it against the disease anchor. A hop node has no such partner:
    an AND search only fires when the phrase itself occurs in the abstracts, so
    every extra modifier lowers the chance of a hit. Measured on the dead C5-MG
    nodes, "complement-mediated lysis of the postsynaptic membrane" counted 0
    while "endplate damage" and "AChR loss" counted 1 and 3 on the same hop.

    Sorted short first, so a long phrase the model still produces is paid for
    only after the compact writings have missed.
    """
    reply = ask(
        "TASK writings\n"
        f"Concept: {name}\n"
        f"Context: {context}\n"
        + (f"Sentence it was copied from: {source}\n" if source else "")
        + "Papers rarely print this concept the way it is described above.\n"
        "Write up to five shorter writings that a title or abstract would print instead.\n"
        "Rules:\n"
        "- Two to four words whenever the field has such a phrase.\n"
        "- Use the abbreviation the field prints: AChR, MAC, NMJ, ROS, ECM.\n"
        "- Never add a modifier that explains the cause: no '-mediated', '-induced', '-dependent', '-driven', '-specific'.\n"
        "- Restate the event only, not the mechanism behind it.\n"
        "- Do not write a wider class, a narrower subtype, or one generic noun.\n"
        "One writing per line. No numbering, no explanation.\n"
    )
    found: list[str] = []
    for line in (reply or "").splitlines():
        value = text(line.lstrip("-* \t"))
        if not value or value.upper().startswith("TASK") or ":" in value[:24]:
            continue
        found.append(value)
        if len(found) >= 5:
            break
    return sorted(_clean(found, name), key=lambda item: (len(item.split()), len(item)))


def tiers(clients, ask, name: str, context: str, as_of, source: str = "") -> list[tuple[str, str]]:
    """Every writing to try, in the order the caller should try it.

    Generation is lazy in the caller: a tier is only reached when the tiers
    before it produced nothing the corpus accepts.
    """
    return [("shape", form) for form in shape_forms(name)]


def readable(tier: str, original: str, candidate: str) -> bool:
    """A candidate is worth a query only when it is the same concept, phrased as a term.

    A MeSH entry term is already defined by the vocabulary as a synonym of the
    descriptor, so re-gating it behind an independent string check re-introduces a
    rule that excludes a correct spelling (the "atheroscleroses"/"atherosclerotic"
    failure). The shape/literature/model tiers are still gated: those writings are
    generated, not dictionary-attested.
    """
    if not candidate or candidate.casefold() == original.casefold():
        return False
    if tier == "mesh":
        return True
    if not well_formed(candidate):
        return False
    return keeps_head(original, candidate)


# The word that carries the claim. "AChR loss" and "AChR" are not the same finding,
# so a rewriting of a hop node must keep one of these.
_EVENT = frozenset({
    "loss", "losses", "deficiency", "reduction", "decrease", "depletion", "absence", "lack",
    "damage", "injury", "lesion", "lysis", "destruction", "disruption", "impairment",
    "release", "secretion", "production", "activation", "stimulation", "induction",
    "degradation", "breakdown", "cleavage", "aggregation", "deposition", "accumulation",
    "signaling", "signalling", "transmission", "dysfunction", "failure",
    "expression", "binding", "infiltration", "chemotaxis", "migration", "proliferation",
})


def events(value: object) -> set[str]:
    return {token.casefold() for token in tokens(value)} & _EVENT


def node_readable(original: str, candidate: str) -> bool:
    """A hop node may be reworded, but not weakened.

    The endpoint rule keeps the head noun. That rule is too strict here: papers
    usually reverse the phrase ("loss of AChR" appears as "AChR loss"), so the
    head noun moves to the front. What must survive is the event word.
    """
    if not candidate or text(candidate).casefold() == text(original).casefold():
        return False
    if not well_formed(candidate):
        return False
    wanted = events(original)
    return not wanted or bool(wanted & events(candidate))


def _clean(forms: list[str], original: str) -> list[str]:
    out: list[str] = []
    seen = {text(original).casefold()}
    for form in forms:
        value = text(form)
        folded = value.casefold()
        if not value or folded in seen:
            continue
        seen.add(folded)
        out.append(value)
    return out


if __name__ == "__main__":
    assert key("dermo-epidermal junction") == "dermoepidermaljunction"
    assert head("IL-17-expressing neutrophils") == "neutrophils"
    assert keeps_head("postsynaptic membrane damage", "endplate damage")
    assert not keeps_head("postsynaptic membrane damage", "postsynaptic membrane")
    assert keeps_head("loss of AQP4", "AQP4 loss")
    assert not well_formed("neutrophils")
    assert well_formed("endplate damage")
    assert shape_forms("dermo-epidermal junction (DEJ) separation")[0] == "dermo-epidermal junction separation"
    assert shape_forms("tubular atrophy/interstitial fibrosis") == ["tubular atrophy", "interstitial fibrosis"]
    assert readable("model", "postsynaptic membrane damage", "endplate damage")
    assert not readable("model", "postsynaptic membrane damage", "postsynaptic membrane")
    assert readable("mesh", "Atherosclerosis", "Atheroscleroses")
    assert readable("mesh", "Atherosclerosis", "Atherogenesis")
    assert _same_stem("atherosclerosis", "atheroscleroses")
    assert _same_stem("atherosclerosis", "atherosclerotic")
    assert not _same_stem("atherosclerosis", "atherogenesis")
    assert not _same_stem("cardiomyocyte", "cardiomyopathy")
    assert _same_stem("hypercholesterolemia", "hypercholesterolemias")
    assert not _same_stem("loss", "losses")
    assert events("loss of nicotinic acetylcholine receptors") == {"loss"}
    assert node_readable("loss of nicotinic acetylcholine receptors", "AChR loss")
    assert node_readable("loss of nicotinic acetylcholine receptors", "nicotinic acetylcholine receptor loss")
    assert node_readable("postsynaptic membrane lysis", "lysis of the postsynaptic membrane")
    assert node_readable("defective neuromuscular transmission", "impaired neuromuscular transmission")
    assert not node_readable("postsynaptic membrane lysis", "postsynaptic membrane")
    assert not node_readable("neuromuscular junction damage", "neuromuscular junction")
    assert not node_readable("loss of AChR", "loss")
    assert node_readable("C5a", "complement C5a")
    assert not node_readable("C5a", "C5a")
    assert keeps_head("Atherosclerosis", "Atheroscleroses")
    assert keeps_head("Atherosclerosis", "atherosclerotic disease")
    assert not keeps_head("Atherosclerosis", "Atherogenesis")
    assert not keeps_head("cardiomyocyte", "cardiomyopathy")
    assert keeps_head("receptor", "receptors")
    print("ok")
