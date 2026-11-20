"""Download the VQA-RAD question JSON and image folder from OSF, verifying SHA-256.

Usage: uv run python scripts/download_vqarad.py
Writes to $DSYC_DATA/raw/vqarad/ (default: data/raw/vqarad/).
"""

from __future__ import annotations

import urllib.request

from dsyc.config import data_root, load_yaml
from dsyc.data.osf import download_folder
from dsyc.provenance import sha256_file, utc_now


def main() -> None:
    cfg = load_yaml("configs/data/vqarad.yaml")
    raw = data_root() / cfg["raw_subdir"]
    raw.mkdir(parents=True, exist_ok=True)

    questions = raw / "VQA_RAD Dataset Public.json"
    if not questions.exists():
        urllib.request.urlretrieve(cfg["questions_file_url"], questions)
    if sha256_file(questions) != cfg["questions_sha256"]:
        raise RuntimeError("VQA-RAD question JSON does not match the pinned SHA-256")

    manifest = download_folder(cfg["osf_node"], cfg["image_folder_id"], raw / "images")
    n = len(manifest.read_text().splitlines()) - 1
    print(f"[{utc_now()}] {n} images verified; manifest {manifest}")
    print(f"manifest sha256: {sha256_file(manifest)}")


if __name__ == "__main__":
    main()
