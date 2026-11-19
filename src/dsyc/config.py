"""Config loading and path resolution.

All paths and numbers live in YAML under ``configs/``. Data and output roots
can be moved (e.g. to cluster scratch) with the env vars ``DSYC_DATA`` and
``DSYC_OUTPUTS``; they default to ``data/`` and ``outputs/`` in the repo.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    return Path(os.environ.get("DSYC_DATA", REPO_ROOT / "data")).expanduser()


def outputs_root() -> Path:
    return Path(os.environ.get("DSYC_OUTPUTS", REPO_ROOT / "outputs")).expanduser()


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as f:
        return yaml.safe_load(f) or {}
