"""Download files from an OSF storage folder, verifying OSF's SHA-256 for each file."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from dsyc.data.download import download as _download
from dsyc.data.download import get_json as _get_json
from dsyc.provenance import sha256_file

OSF_API = "https://api.osf.io/v2"


def list_folder(node: str, folder_id: str) -> Iterator[dict]:
    """Yield the file entries of an OSF storage folder, following pagination."""
    url: str | None = f"{OSF_API}/nodes/{node}/files/osfstorage/{folder_id}/"
    while url:
        page = _get_json(url)
        for entry in page["data"]:
            a = entry["attributes"]
            if a["kind"] != "file":
                continue
            yield {
                "name": a["name"],
                "size": a["size"],
                "sha256": a["extra"]["hashes"]["sha256"],
                "date_modified": a["date_modified"],
                "download": entry["links"]["download"],
            }
        url = page["links"].get("next")


def download_folder(node: str, folder_id: str, dest_dir: Path) -> Path:
    """Download every file into ``dest_dir`` (skipping verified ones); write MANIFEST.csv.

    Raises if any file's SHA-256 does not match the hash OSF reports.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(list_folder(node, folder_id), key=lambda f: f["name"])
    for f in tqdm(files, desc="files"):
        dest = dest_dir / f["name"]
        if not (dest.exists() and sha256_file(dest) == f["sha256"]):
            _download(f["download"], dest)
        got = sha256_file(dest)
        if got != f["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {f['name']}: {got} != {f['sha256']}")
    manifest = dest_dir / "MANIFEST.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "size", "sha256", "date_modified", "download"])
        w.writeheader()
        w.writerows(files)
    return manifest
