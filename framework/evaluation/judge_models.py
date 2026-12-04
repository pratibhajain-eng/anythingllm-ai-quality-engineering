"""Structured results for LLM-based evaluation."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class JudgeResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    verdict: Literal[
        "PASS",
        "FAIL",
        "NOT_EVALUATED",
    ]

    reason: str = Field(min_length=1)

    missing_facts: list[str]

    detected_forbidden_claims: list[str]