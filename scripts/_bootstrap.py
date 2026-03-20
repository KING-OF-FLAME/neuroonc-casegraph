"""Helpers for running repo-local scripts without installing the package first."""

from __future__ import annotations

import sys
from pathlib import Path


def add_src_to_path() -> Path:
    """Ensure `src/` is importable when a script is executed directly."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    src_path = str(src_dir)
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    return repo_root

