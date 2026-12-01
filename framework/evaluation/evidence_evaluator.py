
"""Evaluate returned evidence against required golden claims."""

from .claim_extractor import extract_claims
from .claim_validator import matches_expectation
from .dataset_models import GoldenTestCase
from .response_models import RAGResponse
from .result_models import CheckResult, EvaluationStatus


def evaluate_evidence(
    response: RAGResponse,
    test_case: GoldenTestCase,
) -> tuple[CheckResult, ...]:

    requirements = (
        test_case.evidence_requirements.required_support
    )

    if not requirements:
        return (
            CheckResult(
                "evidence",
                EvaluationStatus.NOT_APPLICABLE,
                "No mandatory evidence requirements",
            ),
        )

    if response.sources is None:
        return (
            CheckResult(
                "evidence",
                EvaluationStatus.NOT_EVALUATED,
                "Source metadata unavailable",
            ),
        )

    expected_claims = {
        claim.id: claim
        for claim in
        test_case.deterministic_expectations.required_claims
    }

    results = []

    for requirement in requirements:

        sources = [
            source for source in response.sources
            if source.title == requirement.source_title
        ]

        texts = [
            source.text for source in sources
            if source.text and source.text.strip()
        ]

        extracted = tuple(
            claim
            for text in texts
            for claim in extract_claims(text)
        )

        for claim_id in requirement.claim_ids:

            if not sources:
                status = EvaluationStatus.FAIL
                reason = "Required evidence source missing"

            elif not texts:
                status = EvaluationStatus.NOT_EVALUATED
                reason = "Retrieved source text unavailable"

            elif any(
                matches_expectation(
                    claim, expected_claims[claim_id]
                )
                for claim in extracted
            ):
                status = EvaluationStatus.PASS
                reason = "Expected fact supported by source text"

            else:
                status = EvaluationStatus.NOT_EVALUATED
                reason = (
                    "Expected evidence support could not "
                    "be established by baseline rules"
                )

            results.append(
                CheckResult(
                    check_id=(
                        f"evidence:{requirement.source_title}"
                        f":{claim_id}"
                    ),
                    status=status,
                    reason=reason,
                )
            )

    return tuple(results)
