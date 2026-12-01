from __future__ import annotations

import httpx
import pytest

from framework.clients.anythingllm_client import (
    AnythingLLMAPIError,
    AnythingLLMAuthenticationError,
    AnythingLLMClient,
    AnythingLLMMalformedResponseError,
    AnythingLLMProviderError,
    AnythingLLMTransportError,
)


BASE_URL = "https://anythingllm.example.test"
API_KEY = "test-api-key"


def make_client(handler):
    return AnythingLLMClient(
        BASE_URL,
        API_KEY,
        transport=httpx.MockTransport(handler),
    )


def test_list_workspaces_success_preserves_endpoint_and_authentication():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == f"{BASE_URL}/api/v1/workspaces"
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        return httpx.Response(
            200,
            json={"workspaces": [{"id": 1, "name": "QA-RAG-Baseline", "slug": "qa-rag"}]},
        )

    with make_client(handler) as client:
        assert client.list_workspaces() == [
            {"id": 1, "name": "QA-RAG-Baseline", "slug": "qa-rag"}
        ]


def test_chat_success_preserves_endpoint_payload_and_query_mode():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == f"{BASE_URL}/api/v1/workspace/qa-rag/chat"
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert request.read() == b'{"message":"question","mode":"query"}'
        return httpx.Response(200, json={"type": "textResponse", "textResponse": "answer"})

    with make_client(handler) as client:
        assert client.chat("qa-rag", "question") == {
            "type": "textResponse",
            "textResponse": "answer",
        }


def test_invalid_authentication_raises_authentication_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid key"})

    with make_client(handler) as client:
        with pytest.raises(AnythingLLMAuthenticationError):
            client.list_workspaces()


def test_transport_failure_raises_transport_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with make_client(handler) as client:
        with pytest.raises(AnythingLLMTransportError):
            client.list_workspaces()


def test_malformed_json_raises_malformed_response_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    with make_client(handler) as client:
        with pytest.raises(AnythingLLMMalformedResponseError):
            client.list_workspaces()


def test_explicit_provider_error_raises_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"type": "abort", "error": "LLM unavailable"})

    with make_client(handler) as client:
        with pytest.raises(AnythingLLMProviderError):
            client.chat("qa-rag", "question")


def test_unexplained_server_error_remains_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"message": "service unavailable"})

    with make_client(handler) as client:
        with pytest.raises(AnythingLLMAPIError):
            client.chat("qa-rag", "question")

@pytest.mark.parametrize(
    "message, expected_category",
    [
        ("Model unavailable", "MODEL_UNAVAILABLE"),
        ("Quota exceeded", "QUOTA_OR_RATE_LIMIT"),
        ("Invalid API key", "PROVIDER_AUTHENTICATION_ERROR"),
        ("Request timed out", "PROVIDER_TIMEOUT"),
        ("Unexpected upstream error", "UNKNOWN_PROVIDER_ERROR"),
    ],
)

def test_provider_error_classification(
    message, expected_category
):
    with pytest.raises(
        AnythingLLMProviderError,
        match=expected_category,
    ):
        AnythingLLMClient._raise_for_explicit_provider_error(
            {
                "type": "abort",
                "error": message,
            }
        )
