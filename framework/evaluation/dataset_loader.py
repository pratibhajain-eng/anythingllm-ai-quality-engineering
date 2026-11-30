"""Loading and validation for golden RAG datasets."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from .dataset_models import GoldenDataset


class DatasetLoadError(ValueError):
    """Raised when a golden dataset cannot be read or validated."""


def load_dataset(path: str | Path) -> GoldenDataset:
    """Read and strictly validate a golden dataset JSON file."""
    dataset_path = Path(path)
    try:
        contents = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetLoadError(
            f"Could not read golden dataset '{dataset_path}': {exc}"
        ) from exc

    try:
        return GoldenDataset.model_validate_json(contents)
    except ValidationError as exc:
        raise DatasetLoadError(
            f"Invalid golden dataset '{dataset_path}':\n{exc}"
        ) from exc
