"""Provenance for every run: git state, environment, checksums, manifest.

Every run directory gets a ``manifest.json`` (config, git commit, seeds, model
revisions, timestamps) and an ``env.json`` (Python, packages, CUDA, GPU).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from dsyc.config import REPO_ROOT

KEY_PACKAGES = [
    "dsyc", "numpy", "pandas", "pillow", "torch", "transformers", "vllm",
    "google-genai", "huggingface-hub", "statsmodels", "qwen-vl-utils",
]


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def git_state() -> dict[str, Any]:
    """Current commit and whether tracked files have uncommitted changes."""
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return {"commit": _git("rev-parse", "HEAD"), "dirty": dirty}


def require_clean_tree() -> None:
    """Refuse to start a run whose code is not fully committed."""
    if git_state()["dirty"]:
        raise RuntimeError(
            "Uncommitted changes in tracked files. Commit before running so the "
            "run can be tied to an exact git commit."
        )


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _gpu_info() -> list[dict[str, str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, mem, driver = (s.strip() for s in line.split(","))
        gpus.append({"name": name, "memory": mem, "driver": driver})
    return gpus


def env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "packages": {p: _pkg_version(p) for p in KEY_PACKAGES},
        "gpus": _gpu_info(),
    }
    try:
        import torch  # optional

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        pass
    return info


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_run_metadata(
    run_dir: str | Path,
    config: dict[str, Any],
    seeds: dict[str, int],
    model_revisions: dict[str, str],
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Write manifest.json and env.json into ``run_dir``; return the manifest."""
    if not allow_dirty:
        require_clean_tree()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "started_utc": utc_now(),
        "git": git_state(),
        "seeds": seeds,
        "model_revisions": model_revisions,
        "config": config,
        "argv": sys.argv,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (run_dir / "env.json").write_text(json.dumps(env_info(), indent=2))
    return manifest
