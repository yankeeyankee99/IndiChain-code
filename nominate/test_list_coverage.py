"""Tests for the structural coverage check on the shared mechanism lists.

Runs standalone (python test_list_coverage.py) and is also collected by pytest.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rounds import (  # noqa: E402
    LIST_ITEM_LIMIT,
    PRODUCT_ITEM_LIMIT,
    audit_list_coverage,
    declared_branches,
    family_fix_feedback,
    family_gaps,
    family_requirements,
    lists_fix_feedback,
    product_families,
)


def _block(heading: str, n: int, prefix: str) -> str:
    return f"## {heading}\n" + "".join(f"{i}. {prefix}{i}\n" for i in range(1, n + 1))


def _lists(a: int = 2, p: int = 2, r: int = 2) -> str:
    return _block("Actions", a, "a") + _block("Processes", p, "p") + _block("Products", r, "r")


def test_aligned_lists_pass() -> None:
    ok, problems = audit_list_coverage(_lists())
    assert ok is True
    assert problems == []


def test_labelled_product_rows_pass() -> None:
    text = (
        "## Actions\n1. migratory state\n2. secretory state\n"
        "## Processes\n1. chemotaxis\n2. exocytosis\n"
        "## Products\n"
        "1. Released molecules: histamine; Change in cell state: migrated cells; "
        "Functional/structural tissue output: barrier loss\n"
        "2. Released molecules: cytokine; Change in cell state: activated cells; "
        "Functional/structural tissue output: matrix turnover\n"
    )
    ok, problems = audit_list_coverage(text)
    assert ok, problems


def test_unequal_section_lengths_fail() -> None:
    for a, p, r in ((2, 2, 1), (1, 2, 2), (3, 2, 2)):
        ok, problems = audit_list_coverage(_lists(a, p, r))
        assert not ok
        assert any("aligned" in item or "shorter" in item for item in problems)


def test_products_may_exceed_skeleton() -> None:
    ok, problems = audit_list_coverage(_lists(2, 2, 4))
    assert ok, problems


def test_product_limit_is_wider_than_skeleton() -> None:
    assert PRODUCT_ITEM_LIMIT > LIST_ITEM_LIMIT
    ok, problems = audit_list_coverage(
        _lists(LIST_ITEM_LIMIT, LIST_ITEM_LIMIT, PRODUCT_ITEM_LIMIT)
    )
    assert ok, problems
    ok, problems = audit_list_coverage(
        _lists(LIST_ITEM_LIMIT, LIST_ITEM_LIMIT, PRODUCT_ITEM_LIMIT + 1)
    )
    assert not ok
    assert any("limit" in item for item in problems)


def _declared() -> str:
    return "B cell lineage\nImmunoglobulins (AbA, AbB, AbC)."


def test_declared_family_dropped_entirely_fails() -> None:
    ok, problems = audit_list_coverage(_lists(), _declared())
    assert not ok
    assert any("does not carry" in item for item in problems)


def test_declared_family_must_be_carried_in_full() -> None:
    text = _lists().replace("## Products\n1. r1\n2. r2", "## Products\n1. AbA\n2. r2")
    ok, problems = audit_list_coverage(text, _declared())
    assert not ok
    assert any("only part" in item for item in problems)


def test_declared_family_fully_named_passes() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n1. AbA\n2. AbB\n3. AbC"
    )
    ok, problems = audit_list_coverage(text, _declared())
    assert ok, problems


def test_declared_family_as_one_class_item_fails() -> None:
    # A bare class name is the escape hatch that let every named branch vanish
    # between the context and the five rounds.
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n1. Immunoglobulins\n2. r2"
    )
    ok, problems = audit_list_coverage(text, _declared())
    assert not ok
    assert any("does not carry" in item for item in problems)


def test_two_declared_branches_in_one_item_fail() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n1. AbA and AbB\n2. AbC"
    )
    ok, problems = audit_list_coverage(text, _declared())
    assert not ok
    assert any("only part" in item for item in problems)


def test_fix_feedback_preserves_the_previous_draft() -> None:
    problems = ["Products carries only part of the product family ...: missing AbB"]
    previous = _lists().replace("2. r2", "2. AbA_kept_marker")
    feedback = lists_fix_feedback(problems, previous)
    assert "verbatim" in feedback
    assert "AbA_kept_marker" in feedback
    assert "one class item" not in feedback
    assert "cell-state" in feedback


def test_shapeless_branch_lists_are_ignored() -> None:
    context = "Proteases (long name a, long name b, long name c). Pairs (A, B)."
    ok, problems = audit_list_coverage(_lists(), context)
    assert ok, problems


def test_broken_numbering_fails() -> None:
    ok, problems = audit_list_coverage(_lists().replace("2. p2", "3. p2"))
    assert not ok
    assert any("numbering" in item for item in problems)


def test_missing_section_fails() -> None:
    ok, problems = audit_list_coverage(_lists().replace("## Processes", "## Process"))
    assert not ok
    assert any("no numbered items" in item for item in problems)


def test_empty_text_fails() -> None:
    ok, problems = audit_list_coverage("")
    assert not ok
    assert len(problems) >= 3


def test_fix_feedback_carries_every_problem() -> None:
    problems = ["Products: no numbered items", "the three lists are not aligned"]
    feedback = lists_fix_feedback(problems)
    assert all(problem in feedback for problem in problems)
    assert "keeping them aligned" in feedback


def test_over_item_limit_fails() -> None:
    over = LIST_ITEM_LIMIT + 1
    ok, problems = audit_list_coverage(_lists(over, over, over))
    assert not ok
    assert any("limit" in item for item in problems)
    feedback = lists_fix_feedback(problems)
    assert str(LIST_ITEM_LIMIT) in feedback


def test_at_item_limit_passes() -> None:
    ok, problems = audit_list_coverage(
        _lists(LIST_ITEM_LIMIT, LIST_ITEM_LIMIT, LIST_ITEM_LIMIT)
    )
    assert ok, problems
    assert problems == []


def test_over_limit_on_one_section_fails() -> None:
    ok, problems = audit_list_coverage(
        _lists(LIST_ITEM_LIMIT + 1, LIST_ITEM_LIMIT, LIST_ITEM_LIMIT)
    )
    assert not ok
    assert any("limit" in item for item in problems)


def test_bundled_product_identities_fail() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2",
        "## Products\n1. Released molecules (AbA, AbB, AbC, AbD)\n2. r2",
    )
    ok, problems = audit_list_coverage(text)
    assert not ok
    assert any("bundles" in item for item in problems)
    assert "own item" in lists_fix_feedback(problems)


def test_parenthesised_prose_passes() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2",
        "## Products\n1. change in cell state (activated, migrating)\n2. r2",
    )
    ok, problems = audit_list_coverage(text)
    assert ok, problems


def test_family_repeated_per_compartment_fails() -> None:
    # Listing each identity once as released and once as surface spends the
    # product budget twice on one branch; a surface receptor is not a release.
    text = _lists().replace(
        "## Products\n1. r1\n2. r2",
        "## Products\n1. Secreted AbA\n2. Surface AbA\n3. Secreted AbB\n"
        "4. Surface AbB\n5. Secreted AbC\n6. Surface AbC",
    )
    ok, problems = audit_list_coverage(text)
    assert not ok
    assert any("twice" in item for item in problems)
    assert "surface" in lists_fix_feedback(problems)


def test_single_compartment_pair_is_tolerated() -> None:
    # One identity can legitimately differ between its released and surface form.
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n1. Secreted AbA\n2. Surface AbA"
    )
    ok, problems = audit_list_coverage(text)
    assert ok, problems


def test_released_only_family_passes() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2",
        "## Products\n1. Secreted AbA\n2. Secreted AbB\n3. Secreted AbC",
    )
    ok, problems = audit_list_coverage(text, _declared())
    assert ok, problems


def test_family_budget_never_exceeds_a_round() -> None:
    lines = []
    number = 1
    for prefix, stem in (("Secreted", "Ab"), ("Bound", "Cd"), ("Free", "Ef")):
        for suffix in "ABCD":
            lines.append(f"{number}. {prefix} {stem}{suffix}")
            number += 1
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n" + "\n".join(lines) + "\n"
    )
    families = product_families(text)
    assert 0 < sum(len(branches) for _, branches in families) <= 10
    assert len(families) == 2


def test_heterogeneous_branch_list_is_not_a_family() -> None:
    assert declared_branches("Cytokines (AbA, CdB, EfG)") == []
    ok, problems = audit_list_coverage(_lists(), "Cytokines (AbA, CdB, EfG)")
    assert ok, problems


def test_shared_stem_family_is_declared() -> None:
    assert declared_branches("Isotypes (AbA, AbB, AbC)") == [
        ("isotypes", ["AbA", "AbB", "AbC"])
    ]


def test_class_name_skips_glue_words() -> None:
    # "immunoglobulin class (AbA, AbB, AbC)" must name the family, not the word
    # "class", or the fix feedback cannot say which family is short.
    assert declared_branches("immunoglobulin class (AbA, AbB, AbC)") == [
        ("immunoglobulin", ["AbA", "AbB", "AbC"])
    ]


def test_bundling_flagged_only_in_products() -> None:
    text = _lists().replace(
        "## Actions\n1. a1\n2. a2",
        "## Actions\n1. states (AbA, AbB, AbC, AbD)\n2. a2",
    )
    ok, problems = audit_list_coverage(text)
    assert ok, problems


def _family_lists() -> str:
    return _lists().replace(
        "## Products\n1. r1\n2. r2",
        "## Products\n1. Secreted Ab class M (AbA)\n"
        "2. Secreted Ab class G (AbB)\n3. Secreted Ab class A (AbC)\n4. r4",
    )


def test_family_read_from_list_shape() -> None:
    families = product_families(_family_lists())
    assert len(families) == 1
    label, branches = families[0]
    assert label == "secreted ab class"
    assert [number for number, _, _ in branches] == [1, 2, 3]
    assert [member for _, member, _ in branches] == ["AbA", "AbB", "AbC"]


def test_family_survives_missing_context_declaration() -> None:
    # The round-level rule must not be switchable off by leaving the branches
    # unnamed in the background: the list's own shape is enough.
    assert product_families(_family_lists(), "") == product_families(_family_lists())


def test_declared_family_is_not_duplicated_by_shape() -> None:
    families = product_families(_family_lists(), _declared())
    assert len(families) == 1
    assert families[0][0] == "immunoglobulins"


def test_two_branches_are_not_a_family() -> None:
    text = _lists().replace(
        "## Products\n1. r1\n2. r2", "## Products\n1. Secreted AbA\n2. Secreted AbB"
    )
    assert product_families(text) == []


def test_requirements_name_every_branch() -> None:
    requirements = family_requirements(product_families(_family_lists()))
    assert "Product 1 (AbA)" in requirements
    assert "Product 3 (AbC)" in requirements
    assert "at least one disease" in requirements
    assert "No product family" in family_requirements([])


def test_gaps_report_the_branch_no_row_walked() -> None:
    families = product_families(_family_lists())
    gaps = family_gaps(
        families,
        "| Disease | MeSH | frontier | mechanism | injury | direction | rationale | c |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| One | D000001 | x | Product 1 and Product 2 | y | inhibit | z | low |",
    )
    assert len(gaps) == 1 and "Product 3 (AbC)" in gaps[0]


def test_gaps_accept_a_quoted_item() -> None:
    families = product_families(_family_lists())
    content = "| One | secreted ab class a (AbC) | Product 1 | Product 2 |"
    assert family_gaps(families, content) == []


def test_family_fix_feedback_keeps_the_table() -> None:
    feedback = family_fix_feedback(["Product 3 (AbC) of the family 'secreted ab class'"])
    assert "Keep every row" in feedback
    assert "Product 3 (AbC)" in feedback
    assert "three diseases" in feedback


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("list_coverage_tests ok")
