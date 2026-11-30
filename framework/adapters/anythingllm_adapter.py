
"""Convert AnythingLLM chat payloads into normalized RAG responses."""

from typing import Any

from framework.clients.anythingllm_client import (
    AnythingLLMMalformedResponseError,
)
from framework.evaluation.response_models import (
    RAGResponse,
    RetrievedSource,
)


def normalize_chat_response(
    payload: dict[str, Any],
) -> RAGResponse:
    """Validate and normalize an AnythingLLM chat response."""

    if payload.get("type") != "textResponse":
        raise AnythingLLMMalformedResponseError(
            "Expected a textResponse payload"
        )

    answer = payload.get("textResponse")

    if not isinstance(answer, str) or not answer.strip():
        raise AnythingLLMMalformedResponseError(
            "Response does not contain a valid answer"
        )

    raw_sources = payload.get("sources")

    if raw_sources is None:
        return RAGResponse(
            answer=answer.strip(),
            sources=None,
        )

    if not isinstance(raw_sources, list):
        raise AnythingLLMMalformedResponseError(
            "Response sources must be a list"
        )

    sources = []

    for source in raw_sources:
        if not isinstance(source, dict):
            raise AnythingLLMMalformedResponseError(
                "Source must be a JSON object"
            )

        title = source.get("title")
        text = source.get("text")

        if not isinstance(title, str) or not title.strip():
            raise AnythingLLMMalformedResponseError(
                "Source does not contain a valid title"
            )

        if text is not None and not isinstance(text, str):
            raise AnythingLLMMalformedResponseError(
                "Source text must be a string"
            )

        sources.append(
            RetrievedSource(
                title=title.strip(),
                text=text,
            )
        )

    return RAGResponse(
        answer=answer.strip(),
        sources=tuple(sources),
    )
