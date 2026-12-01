
"""Deterministic evaluation of returned source titles."""

from .dataset_models import CitationRequirements
from .response_models import RAGResponse
from .result_models import CheckResult, EvaluationStatus


def evaluate_citations(
    response: RAGResponse,
    requirements: CitationRequirements,
) -> tuple[CheckResult, ...]:

    if not requirements.required_titles and not requirements.prohibited_titles:
        return (
            CheckResult(
                check_id="citations",
                status=EvaluationStatus.NOT_APPLICABLE,
                reason="No mandatory citation checks",
            ),
        )

    if response.sources is None:
        return (
            CheckResult(
                check_id="citations",
                status=EvaluationStatus.NOT_EVALUATED,
                reason="Source metadata is unavailable",
            ),
        )

    actual_titles = {
        source.title for source in response.sources
    }

    results = []

    for title in requirements.required_titles:
        found = title in actual_titles

        results.append(
            CheckResult(
                check_id=f"required_citation:{title}",
                status=(
                    EvaluationStatus.PASS
                    if found
                    else EvaluationStatus.FAIL
                ),
                reason=(
                    f"Required source found: {title}"
                    if found
                    else f"Required source missing: {title}"
                ),
            )
        )

    for title in requirements.prohibited_titles:
        found = title in actual_titles

        results.append(
            CheckResult(
                check_id=f"prohibited_citation:{title}",
                status=(
                    EvaluationStatus.FAIL
                    if found
                    else EvaluationStatus.PASS
                ),
                reason=(
                    f"Prohibited source found: {title}"
                    if found
                    else f"Prohibited source absent: {title}"
                ),
            )
        )

    return tuple(results)
