"""Validate LLM judge behaviour using controlled answers."""

from urllib import request

from framework.clients.anythingllm_client import AnythingLLMClient
from framework.adapters.anythingllm_adapter import normalize_chat_response
from framework.evaluation.deterministic_evaluator import evaluate

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from framework.clients.gemini_client import GeminiClient
from framework.evaluation.dataset_loader import load_dataset
from framework.evaluation.llm_judge import LLMJudge
from framework.evaluation.response_models import RAGResponse

from framework.reporting.result_collector import (
    collect_evaluation_result,
)

ROOT = Path(__file__).resolve().parents[2]

DATASET = load_dataset(
    ROOT / "datasets" / "rag_baseline" / "golden_questions.json"
)


@pytest.fixture(scope="module")
def judge():

    load_dotenv(ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_JUDGE_MODEL")

    assert api_key, "GEMINI_API_KEY is missing"
    assert model, "GEMINI_JUDGE_MODEL is missing"

    client = GeminiClient(api_key, model)

    try:
        yield LLMJudge(client)
    finally:
        client.close()


@pytest.mark.parametrize(
    "case_index, answer, expected_verdict",
    [
        (
            0,
            "Employees receive 24 days of annual leave per year.",
            "PASS",
        ),
        (
            0,
            "Employees receive 30 days of annual leave per year.",
            "FAIL",
        ),
        (
            0,
            "Employees receive twenty-four days of annual leave annually.",
            "PASS",
        ),
        (
            0,
            "Employees receive 24 days of annual leave per year, "
            "but their annual entitlement is also 30 days.",
            "FAIL",
        ),
        (
            1,
            "No, you cannot. The maximum carry-forward is 8 days.",
            "PASS",
        ),
        (
            2,
            "Pet insurance reimbursement is $5000.",
            "FAIL",
        ),
    ],
    ids=[
        "correct_answer",
        "incorrect_answer",
        "paraphrased_answer",
        "contradictory_answer",
        "contextual_reasoning",
        "hallucinated_answer",
    ],
)
def test_judge_accuracy(
    judge,
    case_index,
    answer,
    expected_verdict,
    request,
):

    test_case = DATASET.test_cases[case_index]

    response = RAGResponse(answer=answer)

    result = judge.evaluate(response, test_case)

    request.node.evaluation_data = {
    "category": "judge_validation",
    "test_case_id": test_case.id,
    "scenario": request.node.callspec.id,
    "question": test_case.question,
    "expected_facts": test_case.expected_facts,
    "forbidden_claims": test_case.forbidden_claims,
    "actual_answer": answer,
    "expected_verdict": expected_verdict,
    "llm_judge": result.model_dump(mode="json"),
    }

    print(f"\nQuestion: {test_case.question}")
    print(f"Answer: {answer}")
    print(f"Expected verdict: {expected_verdict}")
    print(f"Judge result: {result.model_dump_json(indent=2)}")

    assert result.verdict == expected_verdict

@pytest.fixture(scope="module")
def rag_workspace():

    load_dotenv(ROOT / ".env")

    base_url = os.getenv("ANYTHINGLLM_BASE_URL")
    api_key = os.getenv("ANYTHINGLLM_API_KEY")

    assert base_url
    assert api_key

    with AnythingLLMClient(base_url, api_key) as client:

        matching = [
            workspace
            for workspace in client.list_workspaces()
            if workspace.get("name") == "QA-RAG-Baseline"
        ]

        assert len(matching) == 1

        slug = matching[0].get("slug")

        assert isinstance(slug, str) and slug

        yield client, slug


@pytest.mark.parametrize(
    "test_case",
    DATASET.test_cases,
    ids=[case.id for case in DATASET.test_cases],
)
def test_compare_evaluators(
    judge,
    rag_workspace,
    test_case,
    request,
):

    client, slug = rag_workspace

    payload = client.chat(
        slug,
        test_case.question,
        mode="query",
    )

    response = normalize_chat_response(payload)

    deterministic_result = evaluate(
        response,
        test_case,
    )
    
    request.node.evaluation_data = collect_evaluation_result(
    test_case,
    response,
    deterministic_result,
    )

    judge_result = judge.evaluate(
        response,
        test_case,
    )

    report_data = collect_evaluation_result(
    test_case,
    response,
    deterministic_result,
    judge_result,
)

    request.node.evaluation_data = report_data

    print(f"\nTest case: {test_case.id}")
    print(f"Question: {test_case.question}")
    print(f"Answer: {response.answer}")

    print("\nDeterministic claim results:")

    for check in deterministic_result.claim_results:
        print(
            f"{check.check_id}: "
            f"{check.status.value} - {check.reason}"
        )

    print(
        "\nDeterministic overall verdict: "
        f"{deterministic_result.status.value}"
    )

    print("\nLLM Judge result:")
    print(judge_result.model_dump_json(indent=2))

    all_checks = (
    deterministic_result.claim_results
    + deterministic_result.citation_results
    + deterministic_result.evidence_results
    )

    failed_checks = [
        check
        for check in all_checks
        if check.status.value == "FAIL"
    ]

    errors = [
        f"{check.check_id}: {check.reason}"
        for check in failed_checks
    ]

    if judge_result.verdict != "PASS":
        errors.append(
            f"LLM Judge: {judge_result.verdict} - "
            f"{judge_result.reason}"
        )

    assert not errors, "\n".join(errors)