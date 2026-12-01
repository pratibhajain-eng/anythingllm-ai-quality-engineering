
"""Evaluate extracted claims against golden expectations."""

from .claim_extractor import extract_claims
from .claim_validator import matches_context, matches_expectation
from .dataset_models import DeterministicExpectations
from .result_models import CheckResult, EvaluationStatus


def evaluate_claims(
    answer: str,
    expectations: DeterministicExpectations,
) -> tuple[CheckResult, ...]:

    claims = extract_claims(answer)
    results = []

    for expected in expectations.required_claims:

        candidates = [
            claim for claim in claims
            if matches_context(claim, expected)
        ]

        if not candidates:
            status = EvaluationStatus.NOT_EVALUATED
            reason = "Required claim could not be extracted"

        elif all(
            matches_expectation(claim, expected)
            for claim in candidates
        ):
            status = EvaluationStatus.PASS
            reason = f"Expected value matched: {expected.value}"

        else:
            status = EvaluationStatus.FAIL
            reason = (
                f"Expected {expected.value}, extracted "
                f"{[claim.value for claim in candidates]}"
            )

        results.append(
            CheckResult(expected.id, status, reason)
        )

    for prohibited in expectations.prohibited_claims:

        found = any(
            matches_expectation(claim, prohibited)
            for claim in claims
        )

        results.append(
            CheckResult(
                check_id=prohibited.id,
                status=(
                    EvaluationStatus.FAIL
                    if found
                    else EvaluationStatus.PASS
                ),
                reason=(
                    "Prohibited claim detected"
                    if found
                    else "No prohibited claim detected by baseline rules"
                ),
            )
        )

    return tuple(results)
