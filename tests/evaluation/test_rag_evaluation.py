
"""Live data-driven evaluation against AnythingLLM."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from framework.clients.anythingllm_client import AnythingLLMClient
from framework.adapters.anythingllm_adapter import normalize_chat_response
from framework.evaluation.dataset_loader import load_dataset
from framework.evaluation.deterministic_evaluator import evaluate


ROOT = Path(__file__).resolve().parents[2]

DATASET = load_dataset(
    ROOT / "datasets" / "rag_baseline" / "golden_questions.json"
)


@pytest.fixture(scope="module")
def rag_client():

    load_dotenv(ROOT / ".env")

    base_url = os.getenv("ANYTHINGLLM_BASE_URL")
    api_key = os.getenv("ANYTHINGLLM_API_KEY")

    assert base_url, "ANYTHINGLLM_BASE_URL is missing"
    assert api_key, "ANYTHINGLLM_API_KEY is missing"

    with AnythingLLMClient(base_url, api_key) as client:
        yield client


@pytest.fixture(scope="module")
def workspace_slug(rag_client):

    workspaces = rag_client.list_workspaces()

    matching = [
        workspace
        for workspace in workspaces
        if workspace.get("name") == "QA-RAG-Baseline"
    ]

    assert len(matching) == 1

    slug = matching[0].get("slug")

    assert isinstance(slug, str) and slug

    return slug


@pytest.mark.parametrize(
    "test_case",
    DATASET.test_cases,
    ids=[case.id for case in DATASET.test_cases],
)
def test_rag_evaluation(
    rag_client, workspace_slug, test_case
):

    payload = rag_client.chat(
        workspace_slug,
        test_case.question,
        mode="query",
    )

    response = normalize_chat_response(payload)

    result = evaluate(response, test_case)

    print(f"\nTest case: {test_case.id}")
    print(f"Question: {test_case.question}")
    print(f"Answer: {response.answer}")

    checks = (
        result.claim_results
        + result.citation_results
        + result.evidence_results
    )

    for check in checks:
        print(
            f"{check.check_id}: "
            f"{check.status.value} - {check.reason}"
        )

    print(f"Overall status: {result.status.value}")

    assert result.passed, (
        f"Baseline evaluation status: {result.status.value}\n"
        + "\n".join(
            f"{check.check_id}: "
            f"{check.status.value} - {check.reason}"
            for check in checks
        )
    )
