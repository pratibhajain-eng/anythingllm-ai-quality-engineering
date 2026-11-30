from __future__ import annotations

import json
from pathlib import Path

import pytest

from framework.evaluation.dataset_loader import DatasetLoadError, load_dataset


DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "rag_baseline"
    / "golden_questions.json"
)


def read_dataset() -> dict:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def write_dataset(tmp_path: Path, dataset: dict) -> Path:
    path = tmp_path / "golden_questions.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    return path


def test_load_dataset_returns_strictly_validated_dataset():
    dataset = load_dataset(DATASET_PATH)

    assert dataset.dataset_version == "2.0"
    assert dataset.schema_version == "1.0"
    assert [test_case.id for test_case in dataset.test_cases] == [
        "TC-RAG-001",
        "TC-RAG-002",
        "TC-RAG-003",
    ]
    assert dataset.test_cases[0].deterministic_expectations.required_claims[0].value == 24
    assert dataset.test_cases[1].deterministic_expectations.required_claims[1].quantity == 12
    assert dataset.test_cases[1].deterministic_expectations.required_claims[1].value is False
    assert dataset.test_cases[2].citation_requirements.optional_titles == [
        "company_policy.md"
    ]
    assert dataset.test_cases[2].evidence_requirements.required_support == []


@pytest.mark.parametrize(
    ("mutation", "expected_message"),
    [
        (lambda data: data["test_cases"][0].pop("question"), "question"),
        (
            lambda data: data["test_cases"][0].update({"unknown_field": True}),
            "unknown_field",
        ),
        (
            lambda data: data["test_cases"][0].update({"evaluation_type": "other"}),
            "evaluation_type",
        ),
        (
            lambda data: data["test_cases"].append(data["test_cases"][0].copy()),
            "test case IDs must be unique",
        ),
    ],
)
def test_load_dataset_rejects_invalid_dataset(tmp_path, mutation, expected_message):
    dataset = read_dataset()
    mutation(dataset)

    with pytest.raises(DatasetLoadError, match=expected_message):
        load_dataset(write_dataset(tmp_path, dataset))


def test_load_dataset_rejects_wrong_types(tmp_path):
    dataset = read_dataset()
    dataset["test_cases"][0]["deterministic_expectations"]["required_claims"][0][
        "value"
    ] = "24"

    with pytest.raises(DatasetLoadError, match="valid integer|valid number"):
        load_dataset(write_dataset(tmp_path, dataset))


def test_load_dataset_rejects_empty_required_values(tmp_path):
    dataset = read_dataset()
    dataset["test_cases"][0]["question"] = ""

    with pytest.raises(DatasetLoadError, match="question"):
        load_dataset(write_dataset(tmp_path, dataset))


def test_load_dataset_rejects_inconsistent_evidence_reference(tmp_path):
    dataset = read_dataset()
    dataset["test_cases"][0]["evidence_requirements"]["required_support"][0][
        "claim_ids"
    ] = ["missing-claim"]

    with pytest.raises(DatasetLoadError, match="unknown required claim IDs"):
        load_dataset(write_dataset(tmp_path, dataset))


def test_load_dataset_rejects_evidence_from_unallowed_source(tmp_path):
    dataset = read_dataset()
    dataset["test_cases"][0]["evidence_requirements"]["required_support"][0][
        "source_title"
    ] = "unlisted.md"

    with pytest.raises(DatasetLoadError, match="required or optional citation title"):
        load_dataset(write_dataset(tmp_path, dataset))


def test_load_dataset_rejects_abstention_evidence_requirement(tmp_path):
    dataset = read_dataset()
    dataset["test_cases"][2]["evidence_requirements"]["required_support"] = [
        {"source_title": "company_policy.md", "claim_ids": ["pet_insurance_reimbursement_unspecified"]}
    ]

    with pytest.raises(DatasetLoadError, match="incomplete source chunks"):
        load_dataset(write_dataset(tmp_path, dataset))
