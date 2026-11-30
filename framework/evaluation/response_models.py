
"""Application-independent models for RAG evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedSource:
    """A source document or chunk returned by a RAG application."""

    title: str
    text: str | None = None


@dataclass(frozen=True)
class RAGResponse:
    """Normalized response from a RAG application."""

    answer: str
    sources: tuple[RetrievedSource, ...] | None = None
