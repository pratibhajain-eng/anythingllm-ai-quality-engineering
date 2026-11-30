"""Strict Pydantic models for golden RAG evaluation datasets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator


EvaluationType = Literal["factual_retrieval", "boundary_reasoning", "abstention"]
ClaimValueType = Literal["number", "boolean", "any_monetary_amount"]
Comparison = Literal["equals", "not_equals", "greater_than", "exists"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ClaimExpectation(StrictModel):
    id: StrictStr = Field(min_length=1)
    subject: StrictStr = Field(min_length=1)
    predicate: StrictStr = Field(min_length=1)
    value: StrictBool | StrictInt | StrictFloat | None = None
    value_type: ClaimValueType
    unit: StrictStr | None = Field(default=None, min_length=1)
    period: StrictStr | None = Field(default=None, min_length=1)
    quantity: StrictInt | StrictFloat | None = None
    quantity_unit: StrictStr | None = Field(default=None, min_length=1)
    comparison: Comparison

    @model_validator(mode="after")
    def validate_value(self) -> "ClaimExpectation":
        if self.value_type == "number":
            if self.value is None or isinstance(self.value, bool) or not isinstance(
                self.value, (int, float)
            ):
                raise ValueError("number claims require a numeric value")
        elif self.value_type == "boolean":
            if not isinstance(self.value, bool):
                raise ValueError("boolean claims require a boolean value")
        elif self.value_type == "any_monetary_amount":
            if self.value is not None:
                raise ValueError("any_monetary_amount claims cannot define a value")
            if self.unit != "currency":
                raise ValueError(
                    "any_monetary_amount claims must use unit 'currency'"
                )
            if self.comparison != "exists":
                raise ValueError(
                    "any_monetary_amount claims must use comparison 'exists'"
                )

        if self.quantity is not None and self.quantity_unit is None:
            raise ValueError("quantity_unit is required when quantity is provided")
        if self.quantity_unit is not None and self.quantity is None:
            raise ValueError("quantity is required when quantity_unit is provided")
        return self


class DeterministicExpectations(StrictModel):
    required_claims: list[ClaimExpectation] = Field(min_length=1)
    prohibited_claims: list[ClaimExpectation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_claim_ids(self) -> "DeterministicExpectations":
        claims = self.required_claims + self.prohibited_claims
        ids = [claim.id for claim in claims]
        if len(ids) != len(set(ids)):
            raise ValueError("claim IDs must be unique within a test case")
        return self


class CitationRequirements(StrictModel):
    required_titles: list[StrictStr] = Field(default_factory=list)
    optional_titles: list[StrictStr] = Field(default_factory=list)
    prohibited_titles: list[StrictStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_title_lists(self) -> "CitationRequirements":
        all_titles = (
            self.required_titles + self.optional_titles + self.prohibited_titles
        )
        if any(not title for title in all_titles):
            raise ValueError("citation titles must not be empty")
        if len(all_titles) != len(set(all_titles)):
            raise ValueError("citation titles must not be duplicated across categories")
        return self


class EvidenceSupport(StrictModel):
    source_title: StrictStr = Field(min_length=1)
    claim_ids: list[StrictStr] = Field(min_length=1)


class EvidenceRequirements(StrictModel):
    required_support: list[EvidenceSupport] = Field(default_factory=list)


class GoldenTestCase(StrictModel):
    id: StrictStr = Field(min_length=1)
    question: StrictStr = Field(min_length=1)
    evaluation_type: EvaluationType
    expected_facts: list[StrictStr] = Field(min_length=1)
    forbidden_claims: list[StrictStr] = Field(min_length=1)
    expected_source: StrictStr = Field(min_length=1)
    pass_criteria: StrictStr = Field(min_length=1)
    deterministic_expectations: DeterministicExpectations
    citation_requirements: CitationRequirements
    evidence_requirements: EvidenceRequirements

    @model_validator(mode="after")
    def validate_expectations(self) -> "GoldenTestCase":
        required = self.deterministic_expectations.required_claims
        prohibited = self.deterministic_expectations.prohibited_claims
        required_ids = {claim.id for claim in required}
        prohibited_ids = {claim.id for claim in prohibited}

        for support in self.evidence_requirements.required_support:
            unknown_ids = set(support.claim_ids) - required_ids
            if unknown_ids:
                raise ValueError(
                    f"evidence references unknown required claim IDs: {sorted(unknown_ids)}"
                )
            allowed_titles = set(
                self.citation_requirements.required_titles
                + self.citation_requirements.optional_titles
            )
            if support.source_title not in allowed_titles:
                raise ValueError(
                    "evidence source must be a required or optional citation title"
                )

        if self.evaluation_type == "factual_retrieval" and not required:
            raise ValueError("factual_retrieval requires a required claim")

        if self.evaluation_type != "abstention":
            if not self.citation_requirements.required_titles:
                raise ValueError(
                    "non-abstention cases require at least one citation title"
                )
            allowed_titles = set(
                self.citation_requirements.required_titles
                + self.citation_requirements.optional_titles
            )
            if self.expected_source not in allowed_titles:
                raise ValueError(
                    "expected_source must be required or optional for the case"
                )

        if self.evaluation_type == "boundary_reasoning":
            if len(required) < 2:
                raise ValueError(
                    "boundary_reasoning requires a limit and decision claim"
                )
            if not prohibited:
                raise ValueError("boundary_reasoning requires prohibited claims")

        if self.evaluation_type == "abstention":
            if self.citation_requirements.required_titles:
                raise ValueError("abstention citations must not be required")
            if self.evidence_requirements.required_support:
                raise ValueError(
                    "abstention must not require incomplete source chunks as proof of absence"
                )
            if not any(
                claim.value_type == "boolean" and claim.value is False
                for claim in required
            ):
                raise ValueError("abstention requires a false unspecified-value claim")
            if not any(
                claim.value_type == "any_monetary_amount" for claim in prohibited
            ):
                raise ValueError(
                    "abstention requires a prohibited monetary-amount claim"
                )

        if required_ids & prohibited_ids:
            raise ValueError("a claim ID cannot be both required and prohibited")
        return self


class GoldenDataset(StrictModel):
    dataset_version: Literal["2.0"]
    schema_version: Literal["1.0"]
    test_cases: list[GoldenTestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_test_case_ids(self) -> "GoldenDataset":
        ids = [test_case.id for test_case in self.test_cases]
        if len(ids) != len(set(ids)):
            raise ValueError("test case IDs must be unique")
        return self
