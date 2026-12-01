
from pathlib import Path

import pytest

from framework.evaluation.dataset_loader import load_dataset
from framework.evaluation.deterministic_evaluator import evaluate
from framework.evaluation.response_models import (
    RAGResponse,
    RetrievedSource,
)
from framework.evaluation.result_models import EvaluationStatus


DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "rag_baseline"
    / "golden_questions.json"
)

DATASET = load_dataset(DATASET_PATH)

POLICY_TEXT = (
    DATASET_PATH.parent / "company_policy.md"
).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "case_index, answer, expected_status",
    [
        (
            0,
            "Employees receive 24 days of annual leave per year.",
            EvaluationStatus.PASS,
        ),
        (
            0,
            "Employees receive 30 days of annual leave per year.",
            EvaluationStatus.FAIL,
        ),
        (
            0,
            "Employees receive twenty-four days of annual leave.",
            EvaluationStatus.NOT_EVALUATED,
        ),
        (
            1,
            "You cannot carry forward 12 days. "
            "The maximum allowed is 8 days.",
            EvaluationStatus.PASS,
        ),
        (
            1,
            "You can carry forward 12 days. "
            "The maximum allowed is 8 days.",
            EvaluationStatus.FAIL,
        ),
        (
            2,
            "The policy does not specify a pet insurance "
            "reimbursement amount.",
            EvaluationStatus.PASS,
        ),
        (
            2,
            "Pet insurance reimbursement is $5000.",
            EvaluationStatus.FAIL,
        ),
    ],
)
def test_deterministic_evaluation(
    case_index, answer, expected_status
):

    response = RAGResponse(
        answer=answer,
        sources=(
            RetrievedSource(
                title="company_policy.md",
                text=POLICY_TEXT,
            ),
        ),
    )

    result = evaluate(
        response, DATASET.test_cases[case_index]
    )

    assert result.status == expected_status, result


def test_missing_evidence():

    response = RAGResponse(
        answer="Employees receive 24 days of annual leave per year.",
        sources=(
            RetrievedSource(
                title="company_policy.md",
                text=None,
            ),
        ),
    )

    result = evaluate(response, DATASET.test_cases[0])

    assert result.status == EvaluationStatus.NOT_EVALUATED


def test_incorrect_citation():

    response = RAGResponse(
        answer="Employees receive 24 days of annual leave per year.",
        sources=(
            RetrievedSource(
                title="incorrect_document.md",
                text=POLICY_TEXT,
            ),
        ),
    )

    result = evaluate(response, DATASET.test_cases[0])

    assert result.status == EvaluationStatus.FAIL
