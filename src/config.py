"""Tiny dependency-free .env loader (KEY=VALUE lines). Real environment variables always win."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path | str | None = None) -> list[str]:
    """Load KEY=VALUE pairs from ``path`` (default: <project>/.env) into os.environ.

    Blank lines and ``#`` comments are skipped, surrounding quotes are stripped, empty values are
    ignored, and variables already set in the environment are never overwritten.
    Returns the names of the variables that were loaded."""
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return []
    loaded: list[str] = []
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return loaded
