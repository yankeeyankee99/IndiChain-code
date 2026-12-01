"""Five complementary nomination rounds and their structured mechanism cards.

Rounds 1-4 explore different mechanistic frontiers in parallel. Round 5 reads
their cards and fills gaps. The model proposes; code only validates card shape
and provenance. Disease consolidation happens once, after all five rounds.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROUND_MARK = "<<<ROUND_INSTRUCTIONS>>>"
PRIOR_MARK = "<<<PRIOR_CARDS>>>"
LIST_SCOPE_MARK = "<<<LIST_SCOPE>>>"
FAMILY_MARK = "<<<PRODUCT_FAMILIES>>>"

# One mechanism space per batch, derived once and read by all five rounds.
# It must not name a target, a molecule, or a disease: it only divides the
# output space by structure, so the same branches are reachable in every round.
LIST_SCOPE = (
    "### Mechanism space shared by all five rounds\n\n"
    "Derive one closed mechanism space for this target. The same three lists are used "
    "by every round, so do not bias them toward any single round's starting point and "
    "do not use prior candidate cards to decide what to include. Divide the space by "
    "structure: released molecules, changes in cell state, and functional or structural "
    "tissue outputs must all be represented. Actions and Processes hold at most 15 "
    "numbered items each. One action or process branch may carry several molecularly "
    "distinct products, so Products holds at most 30 items; it may be longer than "
    "Actions, but never shorter, because every action branch needs at least one "
    "product. When the action or process branches would exceed the limit, merge "
    "cell-state branches that are structurally isomorphic - the same state described "
    "at different depths - but keep every branch whose released product differs in "
    "molecular identity (isotypes, family members, receptor subtypes, splice variants) "
    "as its own separate product item, and as its own action and process item wherever "
    "the skeleton has room. Never merge two branches only because their products are "
    "both released molecules, and never pack several distinct product identities into "
    "one numbered item; each identity needs its own item. Every product family the "
    "biological context declares by name must be carried in Products: give each "
    "declared branch its own numbered product item. A class name on its own does "
    "not carry the family, and one item must not hold two branches. A surface receptor "
    "or surface marker is not a released output: do not list the same identity once as "
    "a released form and again as a surface form. Carry the change in cell-surface "
    "composition as one tissue-output item instead of one item per molecule. If the "
    "declared branches would exceed the product limit, free slots by merging cell-state "
    "and tissue-output product items, never by deleting or re-merging a "
    "molecular-identity branch. Do not rank or omit branches by expected importance."
)

CARD_COLUMNS = (
    "Disease",
    "MeSH",
    "Mechanism frontier",
    "Target-dependent mechanism",
    "Ongoing injury",
    "Therapeutic direction",
    "Rationale",
    "Confidence",
)

_ROUNDS = {
    1: (
        "Round 1 - target-dependent cell states",
        "Start from cells whose differentiation, activation, survival, metabolism, "
        "migration, or effector state depends on the target. Ask which diseases are "
        "driven by that state. A disease is equally eligible when its ongoing injury is "
        "mediated by a released product, a cell state, or a structural or functional tissue "
        "output; name the output type in the Mechanism frontier.",
    ),
    2: (
        "Round 2 - molecular and cell-to-cell processes",
        "Start from intracellular signalling, intercellular contact, recruitment, "
        "killing, antigen handling, matrix turnover, and barrier regulation that the "
        "target can change. Ask which diseases carry that process in their ongoing injury.",
    ),
    3: (
        "Round 3 - cell functions and tissue outputs",
        "Start from cell functions such as contraction, electrical conduction, transport, "
        "adhesion, migration, proliferation, survival, metabolic flux, and barrier integrity. "
        "A product may be a released molecule, a change in cell state, or a structural or "
        "functional tissue output; all three are equally eligible. Do not treat a secreted "
        "product as ineligible when it mediates the disease's ongoing injury.",
    ),
    4: (
        "Round 4 - tissue, organ, and system consequences",
        "Start from the tissue or organ whose function is lost when the target-dependent "
        "step changes. Move from cell state to tissue consequence and then to a specific "
        "disease. Do not assign diseases by organ system quota and do not exclude the "
        "nervous system in advance.",
    ),
    5: (
        "Round 5 - gap completion",
        "Read the candidate cards from rounds 1-4. Identify mechanistic frontiers, cell "
        "states, tissue consequences, and plausible specific diseases that are absent or "
        "thinly represented. Propose a complete new list. Do not merely repeat the most "
        "frequent prior diseases and do not rank by repetition.",
    ),
}

_ROUND_DISEASE_CAP = {1: 15, 2: 15, 3: 15, 4: 15, 5: 15}


@dataclass(frozen=True)
class Card:
    round: int
    ordinal: int
    disease: str
    mesh: str
    frontier: str
    mechanism: str
    injury: str
    direction: str
    rationale: str
    confidence: str

    @property
    def candidate_id(self) -> str:
        return f"r{self.round}-{self.ordinal:02d}"

    def as_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "round": self.round,
            "disease": self.disease,
            "mesh": self.mesh,
            "mechanism_frontier": self.frontier,
            "target_dependent_mechanism": self.mechanism,
            "ongoing_injury": self.injury,
            "therapeutic_direction": self.direction,
            "rationale": self.rationale,
            "confidence": self.confidence,
        }


def round_instructions(run: int) -> str:
    if run not in _ROUNDS:
        raise ValueError(f"run must be 1-5, got {run}")
    title, body = _ROUNDS[run]
    return f"### {title}\n\n{body}"


def disease_cap(run: int) -> int:
    return _ROUND_DISEASE_CAP[run]


_LIST_SECTIONS = ("Actions", "Processes", "Products")
LIST_ITEM_LIMIT = 15
# One action or process branch can carry several molecularly distinct products,
# so the product list may be longer than the action/process skeleton. The
# skeleton stays capped: five rounds divide their per-round disease budget
# across its branches, and a longer skeleton dilutes every branch.
PRODUCT_ITEM_LIMIT = 2 * LIST_ITEM_LIMIT

# A numbered product item that packs several distinct product identities into
# one parenthesised list has collapsed several structural branches into one.
# This is a pure shape test: it names no molecule and applies to every target
# alike. Scope text alone did not stop the model from bundling, so the check
# makes the existing retry fire when it happens.
_PAREN_GROUP_RE = re.compile(r"\(([^)]*)\)")


def _short_identity(part: str) -> bool:
    """A short proper-name-like token, not ordinary prose."""
    token = part.strip()
    if not token or len(token) > 12 or " " in token:
        return False
    return any(ch.isupper() or ch.isdigit() or ord(ch) > 127 for ch in token)


def _bundles_identities(text: str) -> bool:
    for group in _PAREN_GROUP_RE.findall(text):
        parts = [p.strip() for p in group.split(",")]
        if len(parts) >= 3 and sum(1 for p in parts if _short_identity(p)) >= 3:
            return True
    return False


_BRANCH_SPLIT_RE = re.compile(r"[,;/]")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z-]+")
_IDENTITY_MIN_CHARS = 2

# The same molecular identity can sit in two compartments: released into the
# extracellular space, or displayed on the cell surface. Listing it once per
# compartment doubles one branch in the list all five rounds read, and a surface
# receptor is not a released output. Two compartments for one identity can be a
# real distinction, so a single case is tolerated; a run of them means the whole
# family was duplicated by compartment, which is the shape this rejects. Pure
# shape over the placement word: no molecule, target, or disease is named.
_SECRETED_WORDS = {"secreted", "released", "soluble", "circulating", "extracellular"}
_SURFACE_WORDS = {"surface", "membrane", "membrane-bound", "cell-surface", "cellsurface"}
COMPARTMENT_DUP_LIMIT = 3


_GLUE_WORDS = {
    "class",
    "subclass",
    "family",
    "type",
    "group",
    "category",
    "members",
    "branch",
    "branches",
}


def _class_before(text: str) -> str:
    """The class word a parenthesised branch list is attached to."""
    words = _WORD_RE.findall(text[-80:])
    for word in reversed(words):
        if word.casefold() not in _GLUE_WORDS:
            return word.lower()
    return ""


def declared_branches(context: str) -> list[tuple[str, list[str]]]:
    """Countable product families the biological context declares by name.

    The shape is the mirror image of the bundling test: a class word followed by
    a parenthesised list of at least three short proper-name-like tokens. In the
    context that shape is a declaration that the class has named branches; inside
    one product item the same shape is the collapse of those branches into one
    item. Pure shape: it names no molecule, target, or disease, so it applies to
    every target alike, and it only reads the context the model already wrote.
    """
    families: list[tuple[str, list[str]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for match in _PAREN_GROUP_RE.finditer(context or ""):
        parts = [part.strip() for part in _BRANCH_SPLIT_RE.split(match.group(1))]
        if len(parts) < 3 or any(not _short_identity(part) for part in parts):
            continue
        members = [part for part in parts if len(part) >= _IDENTITY_MIN_CHARS]
        if len(members) < 3 or not _shares_stem(members):
            continue
        cls = _class_before(context[: match.start()])
        if not cls:
            continue
        key = (cls, tuple(member.casefold() for member in members))
        if key in seen:
            continue
        seen.add(key)
        families.append((cls, members))
    return families


def _names_word(text: str, name: str) -> bool:
    pattern = r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# Branches of one family share a naming stem: isotypes, family members,
# receptor subtypes, splice variants. A heterogeneous list of unrelated
# released molecules shares no stem and is a class written with examples, not a
# family with branches, so it must not be walked branch by branch. Pure shape:
# no molecule, target, or disease is named.
FAMILY_STEM_MIN = 2
# A round has 15 diseases; a family requirement that ate most of them would
# crowd out every other mechanism. Whole families are enforced until this
# budget is spent, largest first, so the rule stays feasible for any target.
FAMILY_BRANCH_BUDGET = 10


def _common_stem(members: list[str]) -> str:
    folded = [member.casefold() for member in members if member]
    if not folded:
        return ""
    prefix = folded[0]
    for word in folded[1:]:
        index = 0
        limit = min(len(prefix), len(word))
        while index < limit and prefix[index] == word[index]:
            index += 1
        prefix = prefix[:index]
        if not prefix:
            return ""
    return prefix


def _shares_stem(members: list[str]) -> bool:
    stem = _common_stem(members)
    return len(stem) >= FAMILY_STEM_MIN and stem.isalpha()


def _split_placement(text: str) -> tuple[str, str]:
    """Split a product item into its compartment word and the identity behind it."""
    words = re.findall(r"[A-Za-z][A-Za-z-]*", text)
    if len(words) < 2:
        return "", ""
    head = words[0].casefold()
    identity = " ".join(word.casefold() for word in words[1:])
    if head in _SECRETED_WORDS:
        return "secreted", identity
    if head in _SURFACE_WORDS:
        return "surface", identity
    return "", ""


def _doubled_compartments(product_texts: list[str]) -> list[str]:
    """Identities that occupy both a released-form and a surface-form item."""
    placed: dict[str, set[str]] = {}
    for text in product_texts:
        placement, identity = _split_placement(text)
        if placement:
            placed.setdefault(identity, set()).add(placement)
    return sorted(identity for identity, kinds in placed.items() if len(kinds) == 2)


def section_items(lists: str) -> dict[str, list[tuple[int, str]]]:
    """Numbered items of each shared list, in the order they were written."""
    items: dict[str, list[tuple[int, str]]] = {name: [] for name in _LIST_SECTIONS}
    current = ""
    for line in (lists or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            current = heading if heading in items else ""
            continue
        match = re.match(r"(\d+)\.\s+(.+)", stripped)
        if current and match:
            items[current].append((int(match.group(1)), match.group(2).strip()))
    return items


def audit_list_coverage(lists: str, context: str = "") -> tuple[bool, list[str]]:
    """Check the structural integrity of the three shared lists.

    Scope is enforced by the prompts; this only rejects a malformed draft so a
    broken list never becomes the one mechanism space all five rounds read.

    Rejected: an action or process list longer than LIST_ITEM_LIMIT, a product
    list longer than PRODUCT_ITEM_LIMIT, a product item that bundles several
    distinct product identities into one numbered item, a whole family of
    identities repeated once per compartment (released form and surface form),
    and a product family the biological context declared by name that the product
    list then dropped, reduced to one member, or carried only as a bare class
    name. The family check requires each declared branch to occupy its own
    numbered item, so a class name cannot stand in for the branches the context
    named. That is what stops a declared branch (an isotype, a family member, a
    receptor subtype, a splice variant) from silently disappearing between the
    context and the five rounds that all read this list. The compartment check
    stops a branch from being counted twice: a surface receptor is not a released
    output, and duplicates spend product slots the rounds need for real branches.
    """
    problems: list[str] = []
    parsed = section_items(lists)
    numbers: dict[str, list[int]] = {
        name: [number for number, _ in parsed[name]] for name in _LIST_SECTIONS
    }
    product_items = parsed["Products"]
    for name in _LIST_SECTIONS:
        seen = numbers[name]
        if not seen:
            problems.append(f"{name}: no numbered items")
            continue
        if seen != list(range(1, len(seen) + 1)):
            problems.append(f"{name}: numbering is not 1..{len(seen)}")
            continue
        limit = PRODUCT_ITEM_LIMIT if name == "Products" else LIST_ITEM_LIMIT
        if len(seen) > limit:
            problems.append(
                f"{name} has {len(seen)} items, above the {limit}-item limit: "
                "merge structurally isomorphic cell-state branches, keep each "
                "molecularly distinct product branch separate"
            )
    if numbers["Actions"] and numbers["Processes"]:
        if len(numbers["Actions"]) != len(numbers["Processes"]):
            problems.append(
                "Actions and Processes are not aligned: "
                + ", ".join(f"{name}={len(numbers[name])}" for name in _LIST_SECTIONS)
            )
    if numbers["Actions"] and numbers["Products"]:
        if len(numbers["Products"]) < len(numbers["Actions"]):
            problems.append(
                f"Products has {len(numbers['Products'])} items against "
                f"{len(numbers['Actions'])} Actions: every action branch needs at "
                "least one product, so Products may be longer but never shorter"
            )
    for number, text in product_items:
        if _bundles_identities(text):
            problems.append(
                f"Products item {number} bundles several distinct product identities "
                "into one numbered item; give each identity its own item"
            )
    product_texts = [text for _, text in product_items]
    doubled = _doubled_compartments(product_texts)
    if len(doubled) >= COMPARTMENT_DUP_LIMIT:
        problems.append(
            f"Products lists {len(doubled)} identities twice, once as a released form "
            f"and once as a surface form ({', '.join(doubled[:5])}): a surface receptor "
            "or surface marker is not a released output and must not repeat the released "
            "branch; carry the change in cell-surface composition as one tissue-output "
            "item instead of one item per molecule"
        )
    for cls, members in declared_branches(context):
        missing: list[str] = []
        for member in members:
            # A declared branch has landed only when it occupies a numbered item
            # that names no other branch of the same family. The class word alone,
            # or several branches sharing one item, does not carry the family.
            own_items = [
                text
                for text in product_texts
                if _names_word(text, member)
                and not any(
                    _names_word(text, other) for other in members if other != member
                )
            ]
            if not own_items:
                missing.append(member)
        if not missing:
            continue
        if len(missing) == len(members):
            problems.append(
                f"Products does not carry the product family the context declares as "
                f"'{cls}': missing {', '.join(missing)}; a class name alone does not "
                "carry the family, give each declared branch its own numbered item"
            )
        else:
            problems.append(
                f"Products carries only part of the product family the context declares "
                f"as '{cls}': missing {', '.join(missing)}; one item must not hold two "
                "branches, give each declared branch its own numbered item"
            )
    return (not problems), problems


_ITEM_WORD_RE = re.compile(r"[A-Za-z][A-Za-z-]*")
_PRODUCT_CITE_RE = re.compile(r"\bProducts?\s+(\d+)\b", re.I)
FAMILY_MIN_BRANCHES = 3
# label -> [(product number, branch member, whole item text), ...]
Families = list[tuple[str, list[tuple[int, str, str]]]]


def _paren_member(text: str) -> str:
    """A product item's short branch label when it carries one in parentheses."""
    groups = _PAREN_GROUP_RE.findall(text)
    if len(groups) == 1:
        parts = [part.strip() for part in _BRANCH_SPLIT_RE.split(groups[0])]
        if len(parts) == 1 and _short_identity(parts[0]):
            return parts[0]
    return ""


def _shape_families(items: list[tuple[int, str]]) -> Families:
    """Families read from the product list itself, independent of the context.

    A family is a run of at least three items sharing one qualifier (the same
    words before or after the branch token) whose branch tokens are distinct
    short names. Reading the list as well as the context means the round-level
    coverage rule cannot be switched off by leaving branches unnamed in the
    background; whatever the list actually carries is what the rounds must walk.
    """
    groups: dict[str, list[tuple[int, str, str]]] = {}
    for number, text in items:
        words = _ITEM_WORD_RE.findall(_PAREN_GROUP_RE.sub(" ", text))
        if len(words) < 2:
            continue
        member = _paren_member(text)
        prefix = " ".join(words[:-1])
        suffix = " ".join(words[1:])
        if prefix.strip():
            groups.setdefault("prefix:" + prefix.casefold(), []).append(
                (number, member or words[-1], text)
            )
        if suffix.strip():
            groups.setdefault("suffix:" + suffix.casefold(), []).append(
                (number, member or words[0], text)
            )
    candidates: Families = []
    for key, entries in groups.items():
        numbers = {number for number, _, _ in entries}
        members = {member for _, member, _ in entries}
        if len(numbers) < FAMILY_MIN_BRANCHES or len(members) < FAMILY_MIN_BRANCHES:
            continue
        if any(not _short_identity(member) for member in members):
            continue
        if not _shares_stem(list(members)):
            continue
        label = key.split(":", 1)[1]
        candidates.append((label, sorted(entries)))
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    return candidates


def product_families(lists: str, context: str = "") -> Families:
    """Molecular-identity families that every nomination round must walk."""
    items = section_items(lists)["Products"]
    families: Families = []
    taken: list[frozenset[int]] = []
    for cls, members in declared_branches(context):
        branches: list[tuple[int, str, str]] = []
        for member in members:
            own = [
                (number, text)
                for number, text in items
                if _names_word(text, member)
                and not any(
                    _names_word(text, other) for other in members if other != member
                )
            ]
            if len(own) == 1:
                branches.append((own[0][0], member, own[0][1]))
        if len(branches) >= FAMILY_MIN_BRANCHES:
            key = frozenset(number for number, _, _ in branches)
            if any(len(key & used) >= FAMILY_MIN_BRANCHES for used in taken):
                continue
            families.append((cls, sorted(branches)))
            taken.append(key)
    for label, branches in _shape_families(items):
        key = frozenset(number for number, _, _ in branches)
        if any(len(key & used) >= FAMILY_MIN_BRANCHES for used in taken):
            continue
        families.append((label, branches))
        taken.append(key)
    families.sort(key=lambda item: (-len(item[1]), item[0]))
    enforced: Families = []
    spent = 0
    for label, branches in families:
        if spent + len(branches) > FAMILY_BRANCH_BUDGET:
            continue
        enforced.append((label, branches))
        spent += len(branches)
    return enforced


def family_requirements(families: Families) -> str:
    """The block injected into every round prompt, naming no target or disease."""
    if not families:
        return "No product family in this mechanism space has three or more distinct molecular branches."
    lines = [
        "### Product families with distinct molecular branches",
        "",
        "The items below are separate molecular branches of one family. In this round, "
        "give each branch at least one disease, and at most three diseases may cite the "
        "same branch. A disease must end at the branch it cites: one branch does not "
        "stand in for a sibling. Keep the rest of the mechanism space covered too; do "
        "not spend the whole round on one family. Cite the product number in the "
        "target-dependent mechanism of the row that walks that branch.",
        "",
    ]
    for label, branches in families:
        lines.append(
            f"- {label}: "
            + "; ".join(f"Product {number} ({member})" for number, member, _ in branches)
        )
    return "\n".join(lines)


def _member_in(text: str, member: str) -> bool:
    """The branch token as a word, allowing a numeric suffix (IgA, IgA1)."""
    pattern = r"(?<![A-Za-z])" + re.escape(member) + r"(?![A-Za-z])"
    return re.search(pattern, text or "", flags=re.IGNORECASE) is not None


def family_gaps(families: Families, content: str) -> list[str]:
    """Branches this round's table left without any disease of its own.

    A row walks a branch when it cites that product number, quotes the item, or
    names the branch token. Rounds that cite numbers are exact; rounds written
    in prose are still read on the branch they name, so a missing branch is a
    real gap and not a citation-style difference.
    """
    cited = {int(number) for number in _PRODUCT_CITE_RE.findall(content or "")}
    lowered = (content or "").casefold()
    gaps: list[str] = []
    for label, branches in families:
        for number, member, text in branches:
            if number in cited or text.casefold() in lowered or _member_in(content, member):
                continue
            gap = f"Product {number} ({member}) of the family '{label}'"
            if gap not in gaps:
                gaps.append(gap)
    return gaps


def family_fix_feedback(gaps: list[str]) -> str:
    """One request to repair the missing branches, without rewriting the table."""
    return (
        "\n\n## Branch coverage feedback on the previous table\n"
        "No row gave a disease to these product branches: " + "; ".join(gaps) + ".\n\n"
        "Keep every row that already stands. Add rows, or extend an existing row's "
        "target-dependent mechanism, so each listed branch is cited by at least one "
        "disease whose ongoing injury follows that branch. Cite the product number. "
        "A sibling branch does not stand in for a missing one, and no branch may be "
        "cited by more than three diseases. Return the complete table again, with the "
        "same columns and no prose outside the table."
    )


def lists_fix_feedback(problems: list[str], previous: str = "") -> str:
    """Ask for one corrected draft when the structural check rejects a list.

    The previous draft is echoed back and the correction is restricted to the
    failing points. Without that restriction a fix turn rewrites the whole list,
    and a draft that was already correct on most branches gets collapsed while
    repairing one gap.
    """
    head = (
        "\n\n## Structural feedback on the previous draft\n"
        + "; ".join(problems)
        + ".\n\n"
    )
    if previous.strip():
        head += (
            "Previous draft (copy every item verbatim unless it is one of the points "
            "above):\n\n" + previous.strip() + "\n\n"
        )
    return (
        head
        + "Make only the changes the points above require. Keep every existing item "
        "verbatim: give each declared branch that lacks one its own numbered product "
        "item; if that would exceed the product limit, merge several cell-state or "
        "tissue-output product items into one to free slots, and never delete or "
        "re-merge any molecular-identity item. A class name on its own does not carry "
        "a family, and one item must not hold two branches. When an identity is listed "
        "once as a released form and again as a surface form, keep the released item, "
        "drop the surface duplicate, and carry the change in cell-surface composition "
        "as a single tissue-output item. "
        f"Keep Actions and Processes at no more than {LIST_ITEM_LIMIT} items each and "
        f"Products at no more than {PRODUCT_ITEM_LIMIT}, renumbering each list 1..N "
        "and keeping them aligned. Stop after the third list."
    )


def render_prompt(template: str, run: int, prior_cards: str = "") -> str:
    """Put this round's lens and, for round 5 only, prior cards into a template."""
    if run not in _ROUNDS:
        raise ValueError(f"run must be 1-5, got {run}")
    if ROUND_MARK not in template:
        raise ValueError(f"prompt is missing {ROUND_MARK}")
    if run == 5 and not prior_cards.strip():
        raise ValueError("round 5 needs the cards from rounds 1-4")
    text = template.replace(ROUND_MARK, round_instructions(run))
    if PRIOR_MARK in text:
        replacement = prior_cards.strip() or "None. This round explores independently."
        text = text.replace(PRIOR_MARK, replacement)
    return text


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("**", "")).strip()


def parse_cards(text: str, run: int) -> list[Card]:
    """Read the one mechanism table. A malformed row is skipped, not guessed."""
    lines = [line for line in (text or "").splitlines() if line.strip().startswith("|")]
    if len(lines) < 3:
        return []
    header = [cell.casefold() for cell in _cells(lines[0])]
    positions = {}
    for wanted in CARD_COLUMNS:
        key = wanted.casefold()
        positions[wanted] = next(
            (i for i, cell in enumerate(header) if cell == key),
            -1,
        )
    if positions["Disease"] < 0 or positions["Rationale"] < 0:
        return []
    cards: list[Card] = []
    for line in lines[2:]:
        cells = _cells(line)
        if not cells or set(cells[0]) <= set("-: "):
            continue

        def cell(column: str) -> str:
            index = positions[column]
            return _clean(cells[index]) if 0 <= index < len(cells) else ""

        disease = cell("Disease")
        if not disease or disease.casefold() in {"disease", "indication"}:
            continue
        mesh = cell("MeSH")
        if not re.fullmatch(r"D\d{6,9}", mesh):
            mesh = ""
        cards.append(
            Card(
                round=run,
                ordinal=len(cards) + 1,
                disease=disease,
                mesh=mesh,
                frontier=cell("Mechanism frontier"),
                mechanism=cell("Target-dependent mechanism"),
                injury=cell("Ongoing injury"),
                direction=cell("Therapeutic direction"),
                rationale=cell("Rationale"),
                confidence=cell("Confidence"),
            )
        )
    return cards


def prior_context(run_cards: dict[int, list[Card]]) -> str:
    """A compact handoff for round 5, preserving every prior candidate and reason."""
    lines = [
        "These are the structured candidates already proposed in rounds 1-4.",
        "Use them to find gaps, not to count votes. Do not copy a disease unless the new "
        "round adds a distinct mechanistic reason or a different frontier.",
        "",
    ]
    for run in range(1, 5):
        cards = run_cards.get(run) or []
        lines.append(f"## Round {run}")
        if not cards:
            lines.append("- No structured cards were recovered.")
        for card in cards:
            lines.append(
                f"- {card.candidate_id} | {card.disease} | frontier: {card.frontier or 'not stated'} "
                f"| mechanism: {card.mechanism or 'not stated'} "
                f"| injury: {card.injury or 'not stated'} "
                f"| direction: {card.direction or 'not stated'} "
                f"| rationale: {card.rationale or 'not stated'}"
            )
        lines.append("")
    return "\n".join(lines).strip()


def cards_payload(run_cards: dict[int, list[Card]]) -> list[dict]:
    return [
        card.as_dict()
        for run in sorted(run_cards)
        for card in run_cards[run]
    ]


def write_cards(path, run_cards: dict[int, list[Card]]) -> None:
    path.write_text(
        json.dumps(
            {
                "rounds": {
                    str(run): [card.as_dict() for card in cards]
                    for run, cards in sorted(run_cards.items())
                },
                "candidates": cards_payload(run_cards),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def find_answer(folder: Path, run_n: int) -> Path:
    """The one nomination answer of one round."""
    if not folder.is_dir():
        raise SystemExit(f"merge failed: missing nomination folder {folder}")
    preferred = sorted(
        p
        for p in folder.glob(f"*_run{run_n}.md")
        if "_lists" not in p.name
        and "reasoning" not in p.name.casefold()
        and "thinking" not in p.name.casefold()
    )
    if preferred:
        return preferred[0]
    if (folder / "list.txt").is_file():
        return folder / "list.txt"
    md = [
        p
        for p in folder.glob("*.md")
        if "reasoning" not in p.name.casefold() and "thinking" not in p.name.casefold() and "_lists" not in p.name
    ]
    if len(md) == 1:
        return md[0]
    raise SystemExit(
        f"merge failed: {folder} needs one nomination answer "
        f"(*_run{run_n}.md or list.txt)."
    )


def runs_root(batch: Path) -> Path:
    if (batch / "nominate" / "run-1").is_dir():
        return batch / "nominate"
    if (batch / "run-1").is_dir():
        return batch
    return batch / "nominate"


def load_runs(batch: Path) -> list[tuple[int, Path, str]]:
    """All five round answers, in round order. Any gap stops the merge."""
    found = []
    missing = []
    root = runs_root(batch)
    for n in range(1, 6):
        folder = root / f"run-{n}"
        try:
            path = find_answer(folder, n)
        except SystemExit:
            missing.append(n)
            continue
        found.append((n, path, path.read_text(encoding="utf-8", errors="replace")))
    if missing:
        raise SystemExit(
            "merge failed: nomination runs incomplete. "
            f"Missing run folders or answers for: {missing}. "
            "Need nominate/run-1 … run-5 before merge."
        )
    return found


def _self_check() -> None:
    template = "A\n" + ROUND_MARK + "\nB\n" + PRIOR_MARK + "\nC\n"
    one = render_prompt(template, 1)
    three = render_prompt(template, 3)
    assert "Round 1" in one and "None. This round explores independently." in one
    # Every output type stays eligible in every round: no round may ban
    # any output type as a starting point.
    assert "equally eligible" in one and "equally eligible" in three
    assert "Do not lead with secreted products" not in one
    # The shared mechanism space divides by structure and names no target or molecule.
    assert LIST_SCOPE_MARK == "<<<LIST_SCOPE>>>"
    assert "every round" in LIST_SCOPE and PRODUCT_ITEM_LIMIT > LIST_ITEM_LIMIT
    assert "every action branch needs at least one product" in LIST_SCOPE
    assert "surface receptor" in LIST_SCOPE and "cell-surface" in LIST_SCOPE
    for named in ("IgA", "IgG", "Kv1.3", "nephropathy", "psoriasis", "myasthenia"):
        assert named.lower() not in LIST_SCOPE.lower()
    # Scope rules may divide the range only; they must never name a disease,
    # an organ, a molecule, or a target.
    scope_files = (
        Path(__file__).resolve().parent / "prompt_context.md",
        Path(__file__).resolve().parent / "prompt4_lists.md",
    )
    forbidden = (
        "IgA", "IgG", "Kv1.3", "nephropathy", "psoriasis", "myasthenia",
        "neuromyelitis", "astrocyte", "aquaporin", "AQP4", "optic", "C5",
    )
    for path in scope_files:
        text = path.read_text(encoding="utf-8")
        for named in forbidden:
            assert named.lower() not in text.lower(), f"{path.name} names {named}"
    context_text = scope_files[0].read_text(encoding="utf-8")
    assert "every category" in context_text and "not a judgement of importance" in context_text
    assert "<<<AS_OF>>>" in context_text and "<<<TARGET>>>" in context_text
    assert "differentiation trajectories" in context_text and "two short sections" in context_text
    assert "terminal effector state" in context_text
    lists_text = scope_files[1].read_text(encoding="utf-8")
    assert "scope to be covered, not a relevance filter" in lists_text
    assert "add the missing branches within the limits above" in lists_text
    assert "Products holds at most 30" in lists_text
    assert "every named branch must appear as its own product" in lists_text
    assert f"at most {LIST_ITEM_LIMIT} numbered items" in lists_text
    assert "molecular identity" in lists_text and "structurally isomorphic" in lists_text
    assert "at most 15 numbered items" in LIST_SCOPE and "molecular identity" in LIST_SCOPE
    assert "never pack several distinct product identities" in LIST_SCOPE
    # The class-name escape hatch let one item stand in for every named branch,
    # which is exactly how a declared branch disappeared before the five rounds.
    assert "one class item" not in LIST_SCOPE
    assert "one class item" not in lists_text
    assert "own numbered product item" in LIST_SCOPE and "own numbered item" in lists_text
    assert "Give every lineage the same structural depth" in context_text
    assert "its own list item on its own line" in context_text
    assert "never join the states" in context_text
    assert "switches the class" in context_text
    assert "never pack several distinct product identities" in lists_text
    assert len({round_instructions(n) for n in range(1, 6)}) == 5
    assert "non-secretory" not in three.lower()
    try:
        render_prompt(template, 5)
        raise AssertionError("round 5 must require prior cards")
    except ValueError:
        pass
    five = render_prompt(template, 5, "- r1-01 | Asthma")
    assert "Round 5" in five and "r1-01" in five
    table = "\n".join(
        [
            "| Disease | MeSH | Mechanism frontier | Target-dependent mechanism | Ongoing injury | Therapeutic direction | Rationale | Confidence |",
            "|---|---|---|---|---|---|---|---|",
            "| Example disease | D000001 | cell state | calcium entry | barrier loss | inhibit target | coherent | medium |",
            "| No mesh | - | tissue | contraction | loss of tone | restore tone | plausible | low |",
        ]
    )
    cards = parse_cards(table, 2)
    assert len(cards) == 2
    assert cards[0].mesh == "D000001" and cards[1].mesh == ""
    assert cards[0].candidate_id == "r2-01"
    context = prior_context({1: cards})
    assert "Example disease" in context and "No mesh" in context
    good = (
        "## Actions\n1. a\n2. b\n"
        "## Processes\n1. p\n2. q\n"
        "## Products\n1. x\n2. y\n"
    )
    ok, problems = audit_list_coverage(good)
    assert ok and problems == []
    short = good.replace("## Products\n1. x\n2. y", "## Products\n1. x")
    ok, problems = audit_list_coverage(short)
    assert not ok and any("never shorter" in p for p in problems)
    longer = good.replace("## Products\n1. x\n2. y", "## Products\n1. x\n2. y\n3. z")
    ok, problems = audit_list_coverage(longer)
    assert ok, problems
    gapped = good.replace("2. q", "3. q")
    ok, problems = audit_list_coverage(gapped)
    assert not ok and any("numbering" in p for p in problems)
    missing = good.replace("## Processes", "## Process")
    ok, problems = audit_list_coverage(missing)
    assert not ok and any("no numbered items" in p for p in problems)
    feedback = lists_fix_feedback(problems)
    assert all(p in feedback for p in problems) and "keeping them aligned" in feedback
    over = (
        "## Actions\n" + "".join(f"{i}. a\n" for i in range(1, LIST_ITEM_LIMIT + 2))
        + "## Processes\n" + "".join(f"{i}. p\n" for i in range(1, LIST_ITEM_LIMIT + 2))
        + "## Products\n" + "".join(f"{i}. r\n" for i in range(1, LIST_ITEM_LIMIT + 2))
    )
    ok, problems = audit_list_coverage(over)
    assert not ok and any("limit" in p for p in problems)
    assert str(LIST_ITEM_LIMIT) in lists_fix_feedback(problems)
    at_limit = (
        "## Actions\n" + "".join(f"{i}. a\n" for i in range(1, LIST_ITEM_LIMIT + 1))
        + "## Processes\n" + "".join(f"{i}. p\n" for i in range(1, LIST_ITEM_LIMIT + 1))
        + "## Products\n" + "".join(f"{i}. r\n" for i in range(1, LIST_ITEM_LIMIT + 1))
    )
    ok, problems = audit_list_coverage(at_limit)
    assert ok and problems == []
    product_at_limit = (
        "## Actions\n" + "".join(f"{i}. a\n" for i in range(1, LIST_ITEM_LIMIT + 1))
        + "## Processes\n" + "".join(f"{i}. p\n" for i in range(1, LIST_ITEM_LIMIT + 1))
        + "## Products\n" + "".join(f"{i}. r\n" for i in range(1, PRODUCT_ITEM_LIMIT + 1))
    )
    ok, problems = audit_list_coverage(product_at_limit)
    assert ok, problems
    product_over = product_at_limit.replace(
        f"{PRODUCT_ITEM_LIMIT}. r\n",
        f"{PRODUCT_ITEM_LIMIT}. r\n{PRODUCT_ITEM_LIMIT + 1}. r\n",
    )
    ok, problems = audit_list_coverage(product_over)
    assert not ok and any("limit" in p for p in problems)
    bundled = good.replace(
        "## Products\n1. x\n2. y",
        "## Products\n1. Released molecules (AbA, AbB, AbC, AbD)\n2. y",
    )
    ok, problems = audit_list_coverage(bundled)
    assert not ok and any("bundles" in p for p in problems)
    assert "own item" in lists_fix_feedback(problems)
    labelled = good.replace(
        "## Products\n1. x\n2. y",
        "## Products\n1. change in cell state (activated, migrating)\n2. y",
    )
    ok, problems = audit_list_coverage(labelled)
    assert ok, problems
    declared = "B cell lineage\nImmunoglobulins (AbA, AbB, AbC)."
    assert declared_branches(declared) == [("immunoglobulins", ["AbA", "AbB", "AbC"])]
    assert declared_branches("Proteases (long name a, long name b, long name c)") == []
    assert declared_branches("Pairs (A, B)") == []
    dropped = good.replace("## Products\n1. x\n2. y", "## Products\n1. AbA\n2. y")
    ok, problems = audit_list_coverage(dropped, declared)
    assert not ok and any("only part" in p for p in problems)
    complete = good.replace(
        "## Products\n1. x\n2. y", "## Products\n1. AbA\n2. AbB\n3. AbC"
    )
    ok, problems = audit_list_coverage(complete, declared)
    assert ok, problems
    as_class = good.replace(
        "## Products\n1. x\n2. y", "## Products\n1. Immunoglobulins\n2. y"
    )
    ok, problems = audit_list_coverage(as_class, declared)
    assert not ok and any("does not carry" in p for p in problems)
    shared_item = good.replace(
        "## Products\n1. x\n2. y", "## Products\n1. AbA and AbB\n2. AbC"
    )
    ok, problems = audit_list_coverage(shared_item, declared)
    assert not ok and any("only part" in p for p in problems)
    keep = complete.replace("3. AbC", "3. AbC_draft_marker")
    feedback = lists_fix_feedback(problems, keep)
    assert "verbatim" in feedback and "AbC_draft_marker" in feedback
    assert "one class item" not in feedback
    doubled = good.replace(
        "## Products\n1. x\n2. y",
        "## Products\n1. Secreted AbA\n2. Surface AbA\n3. Secreted AbB\n"
        "4. Surface AbB\n5. Secreted AbC\n6. Surface AbC",
    )
    ok, problems = audit_list_coverage(doubled)
    assert not ok and any("twice" in p for p in problems), problems
    assert "surface form" in lists_fix_feedback(problems)
    single_compartment = good.replace(
        "## Products\n1. x\n2. y", "## Products\n1. Secreted AbA\n2. Surface AbA"
    )
    ok, problems = audit_list_coverage(single_compartment)
    assert ok, problems
    released_only = good.replace(
        "## Products\n1. x\n2. y",
        "## Products\n1. Secreted AbA\n2. Secreted AbB\n3. Secreted AbC",
    )
    ok, problems = audit_list_coverage(released_only, declared)
    assert ok, problems
    family_lists = good.replace(
        "## Products\n1. x\n2. y",
        "## Products\n1. Secreted AbA\n2. Secreted AbB\n3. Secreted AbC",
    )
    families = product_families(family_lists)
    assert len(families) == 1 and families[0][0] == "secreted"
    assert [number for number, _, _ in families[0][1]] == [1, 2, 3]
    assert families == product_families(family_lists, "")
    requirements = family_requirements(families)
    assert "Product 2 (AbB)" in requirements and "at least one disease" in requirements
    assert family_gaps(families, "| a | Product 1 |\n| b | Product 2 |") == [
        "Product 3 (AbC) of the family 'secreted'"
    ]
    assert family_gaps(families, "| a | Product 1 |\n| b | Product 2 |\n| c | Product 3 |") == []
    assert "Keep every row" in family_fix_feedback(family_gaps(families, "| a | Product 1 |"))
    print("self_check_ok")


if __name__ == "__main__":
    _self_check()
