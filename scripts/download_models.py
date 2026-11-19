"""Download open-model weights at their pinned HF revisions.

Usage: uv run python scripts/download_models.py [model-name ...]
Weights go to $HF_HUB_CACHE (set it to scratch on the cluster). Gated models
(Gemma, MedGemma) need an accepted license and `hf auth login` first.
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from dsyc.config import REPO_ROOT, load_yaml
from dsyc.provenance import utc_now


def main(names: list[str]) -> None:
    for path in sorted((REPO_ROOT / "configs/models").glob("*.yaml")):
        cfg = load_yaml(path)
        if cfg.get("backend") == "gemini" or (names and cfg["name"] not in names):
            continue
        if not cfg.get("revision"):
            raise RuntimeError(f"{path.name}: pin a revision before downloading")
        local = snapshot_download(cfg["hf_id"], revision=cfg["revision"])
        size = sum(f.stat().st_size for f in Path(local).rglob("*") if f.is_file()) / 1e9
        print(f"[{utc_now()}] {cfg['hf_id']}@{cfg['revision']} -> {local} ({size:.1f} GB)")


if __name__ == "__main__":
    main(sys.argv[1:])
