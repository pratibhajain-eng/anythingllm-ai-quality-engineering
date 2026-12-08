from dataclasses import asdict

from framework.evaluation.dataset_models import GoldenTestCase
from framework.evaluation.response_models import RAGResponse
from framework.evaluation.result_models import EvaluationResult
from framework.evaluation.judge_models import JudgeResult


def collect_evaluation_result(
    test_case: GoldenTestCase,
    response: RAGResponse,
    deterministic_result: EvaluationResult,
    judge_result: JudgeResult | None = None,
) -> dict:

    return {
        "test_case_id": test_case.id,
        "category": test_case.evaluation_type,
        "question": test_case.question,
        "expected_facts": test_case.expected_facts,
        "forbidden_claims": test_case.forbidden_claims,
        "pass_criteria": test_case.pass_criteria,
        "actual_answer": response.answer,

        "sources": [
            asdict(source)
            for source in (response.sources or [])
        ],

        "deterministic": {
            "verdict": deterministic_result.status.value,
            "claims": [
                asdict(check)
                for check in deterministic_result.claim_results
            ],
            "citations": [
                asdict(check)
                for check in deterministic_result.citation_results
            ],
            "evidence": [
                asdict(check)
                for check in deterministic_result.evidence_results
            ],
        },

        "llm_judge": (
    judge_result.model_dump(mode="json")
    if judge_result is not None
    else None
    ),
    }