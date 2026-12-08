from unittest.mock import patch, Mock

import pytest
from google.genai import errors

from framework.clients.gemini_client import (
    GeminiClient,
    GeminiProviderError,
)


@pytest.fixture
def gemini_client():

    with patch(
        "framework.clients.gemini_client.genai.Client"
    ):
        client = GeminiClient(
            api_key="fake-key",
            model="test-model",
            max_attempts=3,
            initial_delay=0,
        )

        yield client

        client.close()


def provider_error(code):

    return errors.APIError(
        code,
        {
            "error": {
                "code": code,
                "message": "Simulated provider error",
            }
        },
    )


def successful_response():

    return Mock(
        text="""{
            "verdict": "PASS",
            "reason": "Answer is correct",
            "missing_facts": [],
            "detected_forbidden_claims": []
        }"""
    )


def test_success_without_retry(gemini_client):

    generate = gemini_client.client.models.generate_content

    generate.return_value = successful_response()

    result = gemini_client.evaluate("system", "user")

    assert result.verdict == "PASS"
    assert generate.call_count == 1


def test_retry_after_provider_unavailable(gemini_client):

    generate = gemini_client.client.models.generate_content

    generate.side_effect = [
        provider_error(503),
        successful_response(),
    ]

    result = gemini_client.evaluate("system", "user")

    assert result.verdict == "PASS"
    assert generate.call_count == 2


def test_retry_exhausted(gemini_client):

    generate = gemini_client.client.models.generate_content

    generate.side_effect = provider_error(503)

    with pytest.raises(GeminiProviderError) as exc:

        gemini_client.evaluate("system", "user")

    assert exc.value.error_type == "PROVIDER_UNAVAILABLE"
    assert exc.value.status_code == 503
    assert exc.value.attempts == 3
    assert generate.call_count == 3


@pytest.mark.parametrize(
    "status_code, expected_error",
    [
        (400, "INVALID_REQUEST"),
        (401, "PROVIDER_AUTHENTICATION_ERROR"),
        (403, "PROVIDER_AUTHENTICATION_ERROR"),
        (404, "MODEL_NOT_FOUND"),
        (429, "QUOTA_OR_RATE_LIMIT"),
    ],
)
def test_non_retryable_errors(
    gemini_client,
    status_code,
    expected_error,
):

    generate = gemini_client.client.models.generate_content

    generate.side_effect = provider_error(status_code)

    with pytest.raises(GeminiProviderError) as exc:

        gemini_client.evaluate("system", "user")

    assert exc.value.error_type == expected_error
    assert exc.value.attempts == 1
    assert generate.call_count == 1


def test_exponential_backoff(gemini_client):

    gemini_client.initial_delay = 1.0

    generate = gemini_client.client.models.generate_content

    generate.side_effect = [
        provider_error(503),
        provider_error(503),
        successful_response(),
    ]

    with patch(
        "framework.clients.gemini_client.time.sleep"
    ) as sleep:

        result = gemini_client.evaluate("system", "user")

    assert result.verdict == "PASS"
    assert generate.call_count == 3

    assert [
        call.args[0]
        for call in sleep.call_args_list
    ] == [1.0, 2.0]


def test_quality_failure_is_not_retried(gemini_client):

    generate = gemini_client.client.models.generate_content

    generate.return_value = Mock(
        text="""{
            "verdict": "FAIL",
            "reason": "Incorrect answer",
            "missing_facts": [],
            "detected_forbidden_claims": []
        }"""
    )

    result = gemini_client.evaluate("system", "user")

    assert result.verdict == "FAIL"
    assert generate.call_count == 1