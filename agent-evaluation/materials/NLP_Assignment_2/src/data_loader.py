"""Dataset loading utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load the exam JSON file and return the list of question records.

    The file is read as UTF-8 and returned unchanged; no fields are dropped
    or modified.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    if not data:
        raise ValueError(f"Dataset {path} is empty.")

    return data
