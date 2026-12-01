
"""Compare structured claims against golden expectations."""

from .dataset_models import ClaimExpectation
from .response_models import ExtractedClaim


def matches_context(
    claim: ExtractedClaim,
    expectation: ClaimExpectation,
) -> bool:
    """Check whether the claim represents the expected context."""

    if claim.predicate != expectation.predicate:
        return False

    if claim.subject != expectation.subject:
        return False

    for field in (
        "unit",
        "period",
        "quantity",
        "quantity_unit",
    ):
        expected = getattr(expectation, field)
        actual = getattr(claim, field)

        if expected is not None and actual != expected:
            return False

    return True


def matches_value(
    claim: ExtractedClaim,
    expectation: ClaimExpectation,
) -> bool:
    """Evaluate the expected comparison condition."""

    actual = claim.value
    expected = expectation.value

    if expectation.value_type == "boolean":
        if not isinstance(actual, bool):
            return False

    elif expectation.value_type in (
        "number",
        "any_monetary_amount",
    ):
        if isinstance(actual, bool) or not isinstance(
            actual, (int, float)
        ):
            return False

    if expectation.comparison == "exists":
        return actual is not None

    if expectation.comparison == "equals":
        return actual == expected

    if expectation.comparison == "not_equals":
        return actual != expected

    if expectation.comparison == "greater_than":
        if (
            isinstance(actual, bool)
            or isinstance(expected, bool)
            or not isinstance(actual, (int, float))
            or not isinstance(expected, (int, float))
        ):
            return False

        return actual > expected

    raise ValueError(
        f"Unsupported comparison: {expectation.comparison}"
    )


def matches_expectation(
    claim: ExtractedClaim,
    expectation: ClaimExpectation,
) -> bool:
    """Check both claim context and comparison condition."""

    return (
        matches_context(claim, expectation)
        and matches_value(claim, expectation)
    )
