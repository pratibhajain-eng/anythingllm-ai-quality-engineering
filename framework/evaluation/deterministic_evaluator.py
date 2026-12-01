
"""Integrated deterministic RAG evaluation."""

from .claim_evaluator import evaluate_claims
from .citation_evaluator import evaluate_citations
from .evidence_evaluator import evaluate_evidence
from .dataset_models import GoldenTestCase
from .response_models import RAGResponse
from .result_models import EvaluationResult


def evaluate(
    response: RAGResponse,
    test_case: GoldenTestCase,
) -> EvaluationResult:

    return EvaluationResult(
        test_case_id=test_case.id,

        claim_results=evaluate_claims(
            response.answer,
            test_case.deterministic_expectations,
        ),

        citation_results=evaluate_citations(
            response,
            test_case.citation_requirements,
        ),

        evidence_results=evaluate_evidence(
            response,
            test_case,
        ),
    )
