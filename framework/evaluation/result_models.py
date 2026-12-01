
"""Result models for RAG quality evaluation."""

from dataclasses import dataclass
from enum import Enum


class EvaluationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    status: EvaluationStatus
    reason: str


@dataclass(frozen=True)
class EvaluationResult:
    test_case_id: str
    claim_results: tuple[CheckResult, ...]
    citation_results: tuple[CheckResult, ...]
    evidence_results: tuple[CheckResult, ...]

    @property
    def status(self) -> EvaluationStatus:
        checks = (
            self.claim_results
            + self.citation_results
            + self.evidence_results
        )

        if any(
            check.status == EvaluationStatus.FAIL
            for check in checks
        ):
            return EvaluationStatus.FAIL

        if any(
            check.status == EvaluationStatus.NOT_EVALUATED
            for check in checks
        ):
            return EvaluationStatus.NOT_EVALUATED

        if any(
            check.status == EvaluationStatus.PASS
            for check in checks
        ):
            return EvaluationStatus.PASS

        return EvaluationStatus.NOT_EVALUATED

    @property
    def passed(self) -> bool:
        return self.status == EvaluationStatus.PASS
