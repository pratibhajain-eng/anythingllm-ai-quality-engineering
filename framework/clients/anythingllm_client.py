"""Small HTTPX client for AnythingLLM API integration tests."""

from __future__ import annotations

from socket import timeout
from typing import Any

import httpx
import re


class AnythingLLMError(Exception):
    """Base class for expected AnythingLLM client failures."""


class AnythingLLMTransportError(AnythingLLMError):
    """The request could not be completed by HTTPX."""


class AnythingLLMAuthenticationError(AnythingLLMError):
    """The API rejected the supplied credentials."""


class AnythingLLMAPIError(AnythingLLMError):
    """The API returned an unsuccessful HTTP status."""


class AnythingLLMMalformedResponseError(AnythingLLMError):
    """The API response did not satisfy the expected JSON contract."""


class AnythingLLMProviderError(AnythingLLMError):
    """The API explicitly reported an upstream/provider failure."""


class AnythingLLMClient:
    """Reusable authenticated HTTPX client for the tested AnythingLLM endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 10.0,
        chat_timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must not be empty")
        if not api_key:
            raise ValueError("api_key must not be empty")

        self._chat_timeout = chat_timeout
        self._client = httpx.Client(
            base_url=f"{base_url.rstrip('/')}/api/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> "AnythingLLMClient":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def list_workspaces(self) -> list[dict[str, Any]]:
        """Return the API's workspace records after basic contract validation."""
        payload = self._request_json("GET", "v1/workspaces")
        if not isinstance(payload, dict) or not isinstance(
            payload.get("workspaces"), list
        ):
            raise AnythingLLMMalformedResponseError(
                "Workspace response did not contain a workspaces list"
            )

        workspaces = payload["workspaces"]
        if not all(isinstance(workspace, dict) for workspace in workspaces):
            raise AnythingLLMMalformedResponseError(
                "Workspace response contained a non-object workspace"
            )
        return workspaces

    def chat(
        self,
        workspace_slug: str,
        message: str,
        *,
        mode: str = "query",
    ) -> dict[str, Any]:
        """Return a workspace chat payload without evaluating its RAG answer."""
        payload = self._request_json(
            "POST",
            f"v1/workspace/{workspace_slug}/chat",
            json={"message": message, "mode": mode},
            timeout=self._chat_timeout,
        )
        if not isinstance(payload, dict):
            raise AnythingLLMMalformedResponseError(
                "Chat response was not a JSON object"
            )
        self._raise_for_explicit_provider_error(payload)
        return payload

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        try:
            response = self._client.request(
                method,
                path,
                json=json,
                timeout=(
                    self._client.timeout
                    if timeout is None
                    else timeout
                ),
            )
        except httpx.HTTPError as exc:
            raise AnythingLLMTransportError(
                f"AnythingLLM request failed: {type(exc).__name__}"
            ) from exc

        if response.status_code in (401, 403):
            raise AnythingLLMAuthenticationError(
                f"AnythingLLM authentication failed: HTTP {response.status_code}"
            )

        if response.is_error:
            provider_payload = self._try_json(response)
            if isinstance(provider_payload, dict):
                self._raise_for_explicit_provider_error(provider_payload)
            raise AnythingLLMAPIError(
                f"AnythingLLM API request failed: HTTP {response.status_code}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise AnythingLLMMalformedResponseError(
                "AnythingLLM response was not valid JSON"
            ) from exc

    @staticmethod
    def _try_json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            return None

    @staticmethod
    def _raise_for_explicit_provider_error(
        payload: dict[str, Any],
    ) -> None:

        if payload.get("type") != "abort" and not payload.get("error"):
            return

        error = (
            payload.get("error")
            or payload.get("message")
            or payload.get("textResponse")
            or "No provider error details available"
        )

        if isinstance(error, dict):
            error = error.get("message") or error.get("code") or "Unknown error"

        message = str(error)
        normalized = message.lower()

        if any(
            term in normalized
            for term in (
                "model unavailable",
                "model is unavailable",
                "model not found",
                "model is not found",
                "model is not available",
                "not supported for generatecontent",
            )
        ) or (
            "model" in normalized
            and "not found" in normalized
        ):
            category = "MODEL_UNAVAILABLE"

        elif any(
            term in normalized
            for term in (
                "quota",
                "resource_exhausted",
                "rate limit",
                "too many requests",
                "429",
            )
        ):
            category = "QUOTA_OR_RATE_LIMIT"

        elif any(
            term in normalized
            for term in (
                "invalid api key",
                "api key not valid",
                "unauthorized",
                "authentication",
                "permission denied",
            )
        ):
            category = "PROVIDER_AUTHENTICATION_ERROR"

        elif any(
            term in normalized
            for term in (
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        ):
            category = "PROVIDER_TIMEOUT"

        else:
            category = "UNKNOWN_PROVIDER_ERROR"

        # Redact common credential formats.
        message = re.sub(
            r"AIza[A-Za-z0-9_-]{20,}",
            "[REDACTED]",
            message,
        )

        message = re.sub(
            r"(?i)bearer\s+\S+",
            "Bearer [REDACTED]",
            message,
        )

        message = re.sub(
            r"(?i)(api[_ -]?key|token|key)\s*[=:]\s*[^\s&,;]+",
            r"\1=[REDACTED]",
            message,
        )

        raise AnythingLLMProviderError(
            f"{category}: {message[:1000]}"
        )