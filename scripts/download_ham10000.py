"""Download the HAM10000 image zips and metadata CSV from Harvard Dataverse, verifying checksums.

Usage: uv run python scripts/download_ham10000.py
Writes to $DSYC_DATA/raw/ham10000/ (default: data/raw/ham10000/).
"""

from __future__ import annotations

from dsyc.config import data_root, load_yaml
from dsyc.data.dataverse import download_files
from dsyc.data.download import download
from dsyc.provenance import sha256_file, utc_now


def main() -> None:
    cfg = load_yaml("configs/data/ham10000.yaml")
    dest = data_root() / cfg["raw_subdir"]
    manifest = download_files(cfg["doi"], cfg["files"], dest)
    meta = dest / "HAM10000_metadata.csv"
    if not meta.exists():
        download(cfg["metadata_url"], meta)
    if sha256_file(meta) != cfg["metadata_csv_sha256"]:
        raise RuntimeError("HAM10000 metadata CSV does not match the pinned SHA-256")
    print(f"[{utc_now()}] verified; manifest {manifest}")
    print(open(manifest).read())
    print(f"manifest sha256: {sha256_file(manifest)}")


if __name__ == "__main__":
    main()
