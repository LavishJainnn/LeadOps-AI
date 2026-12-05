"""Reproducible seeding, replay, evaluation, and demonstration scripts for LeadOps AI."""

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
DATASETS_DIR = REPO_ROOT / "test datasets"


def ensure_backend_on_path() -> None:
    """Ensure backend/ is importable as `app.*` without modifying .env."""
    backend_str = str(BACKEND_DIR)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)


def load_jsonl(filename: str) -> list[dict[str, Any]]:
    """Load a synthetic JSONL dataset from `test datasets/`."""
    path = DATASETS_DIR / filename
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
