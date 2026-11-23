import os
import re
from pathlib import Path

import httpx
import pytest
from dotenv import load_dotenv


def test_workspace_chat_returns_annual_leave_answer() -> None:
    """Verify that the QA RAG workspace answers a controlled policy question."""
    repository_root = Path(__file__).resolve().parents[2]
    load_dotenv(repository_root / ".env")

    base_url = os.getenv("ANYTHINGLLM_BASE_URL")
    api_key = os.getenv("ANYTHINGLLM_API_KEY")
    assert base_url, "ANYTHINGLLM_BASE_URL is not configured"
    assert api_key, "ANYTHINGLLM_API_KEY is not configured"

    headers = {"Authorization": f"Bearer {api_key}"}
    api_root = f"{base_url.rstrip('/')}/api"
    question = "How many annual leave days do Acme Robotics employees receive per year?"

    with httpx.Client(headers=headers, timeout=60.0) as client:
        try:
            workspace_response = client.get(f"{api_root}/v1/workspaces")
        except httpx.HTTPError as exc:
            pytest.fail(
                f"Provider availability error during workspace discovery: {type(exc).__name__}"
            )

        if workspace_response.status_code >= 500:
            pytest.fail(
                "Provider availability error during workspace discovery: "
                f"HTTP {workspace_response.status_code}"
            )
        assert workspace_response.status_code == 200

        workspace_payload = workspace_response.json()
        assert isinstance(workspace_payload, dict)
        workspaces = workspace_payload.get("workspaces")
        assert isinstance(workspaces, list)

        matching_workspaces = [
            workspace
            for workspace in workspaces
            if isinstance(workspace, dict)
            and workspace.get("name") == "QA-RAG-Baseline"
        ]
        assert len(matching_workspaces) == 1, (
            "Expected exactly one QA-RAG-Baseline workspace"
        )
        workspace_slug = matching_workspaces[0].get("slug")
        assert isinstance(workspace_slug, str) and workspace_slug

        try:
            chat_response = client.post(
                f"{api_root}/v1/workspace/{workspace_slug}/chat",
                json={"message": question, "mode": "query"},
            )
        except httpx.HTTPError as exc:
            pytest.fail(f"Provider availability error during chat: {type(exc).__name__}")

    if chat_response.status_code >= 500:
        pytest.fail(
            f"Provider availability error during chat: HTTP {chat_response.status_code}"
        )
    assert chat_response.status_code == 200

    try:
        chat_payload = chat_response.json()
    except ValueError:
        pytest.fail("Invalid application response: chat response was not JSON")

    assert isinstance(chat_payload, dict)
    if chat_payload.get("type") == "abort" or chat_payload.get("error"):
        pytest.fail("Provider availability error: chat response reported an error")

    assert chat_payload.get("type") == "textResponse"
    answer = chat_payload.get("textResponse")
    assert isinstance(answer, str) and answer.strip(), (
        "Application response did not contain a nonempty generated answer"
    )

    expected_answer_facts = "24 days of annual leave per year"
    normalized_answer = re.sub(r"\s+", " ", answer).strip().lower()
    annual_leave_numbers = re.findall(
        r"\b(\d+)\s+days?\b[^.!?]{0,50}\bannual leave\b"
        r"|\bannual leave\b[^.!?]{0,50}\b(\d+)\s+days?\b",
        normalized_answer,
    )
    answer_is_correct = (
        bool(re.search(r"\b24\s+days?\b", normalized_answer))
        and "annual leave" in normalized_answer
        and bool(re.search(r"\b(?:per|each) year\b|\bannually\b", normalized_answer))
        and not re.search(
            r"\b(?:not|no|isn't|is not)\b[^.!?]{0,30}\b24\s+days?\b",
            normalized_answer,
        )
        and all(
            int(number) == 24
            for match in annual_leave_numbers
            for number in match
            if number
        )
    )
    print(f"Question: {question}")
    print(f"Generated answer: {answer.strip()}")
    print(f"Expected answer facts: {expected_answer_facts}")
    print(f"Answer correctness: {'PASS' if answer_is_correct else 'FAIL'}")

    assert re.search(r"\b24\s+days?\b", normalized_answer)
    assert "annual leave" in normalized_answer
    assert re.search(r"\b(?:per|each) year\b|\bannually\b", normalized_answer)
    assert not re.search(
        r"\b(?:not|no|isn't|is not)\b[^.!?]{0,30}\b24\s+days?\b",
        normalized_answer,
    )
    assert all(
        int(number) == 24
        for match in annual_leave_numbers
        for number in match
        if number
    ), "Answer contains a contradictory annual-leave day count"

    sources = chat_payload.get("sources")
    assert isinstance(sources, list), (
        "Citation metadata unavailable: response.sources is not a list"
    )
    source_titles = [
        source.get("title")
        for source in sources
        if isinstance(source, dict) and isinstance(source.get("title"), str)
    ]
    assert source_titles, (
        "Citation metadata unavailable: source title fields were not provided"
    )
    print(f"Cited source title: {', '.join(dict.fromkeys(source_titles))}")
    assert "company_policy.md" in source_titles

    policy_sources = [
        source
        for source in sources
        if isinstance(source, dict) and source.get("title") == "company_policy.md"
    ]
    assert policy_sources, (
        "Citation evidence unavailable: company_policy.md was not returned as a source"
    )

    policy_texts = [
        source.get("text")
        for source in policy_sources
        if isinstance(source.get("text"), str) and source.get("text").strip()
    ]
    assert policy_texts, (
        "Citation evidence unavailable: company_policy.md has no usable text field"
    )

    normalized_policy_text = re.sub(r"\s+", " ", " ".join(policy_texts)).lower()
    source_evidence_supports_answer = bool(
        re.search(
            r"\bemployees receive 24 days of annual leave per year\b",
            normalized_policy_text,
        )
    )
    print(
        "Source evidence check: "
        f"{'PASS' if source_evidence_supports_answer else 'FAIL'}"
    )
    assert re.search(
        r"\bemployees receive 24 days of annual leave per year\b",
        normalized_policy_text,
    ), "Cited source text does not support the 24-day annual-leave fact"
