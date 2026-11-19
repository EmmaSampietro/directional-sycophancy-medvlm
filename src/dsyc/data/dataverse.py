"""Download files from a Harvard Dataverse dataset, verifying Dataverse's checksums."""

from __future__ import annotations

import csv
from pathlib import Path

from dsyc.data.download import download, file_hash, get_json

API = "https://dataverse.harvard.edu/api"


def list_files(doi: str) -> tuple[dict, list[dict]]:
    """Return (version info, file entries) of the latest published version."""
    d = get_json(f"{API}/datasets/:persistentId/?persistentId={doi}")["data"]["latestVersion"]
    version = {"version": f"{d['versionNumber']}.{d['versionMinorNumber']}",
               "release_time": d.get("releaseTime")}
    files = []
    for f in d["files"]:
        df = f["dataFile"]
        files.append({
            "id": df["id"], "filename": df["filename"], "size": df["filesize"],
            "checksum_type": df["checksum"]["type"], "checksum": df["checksum"]["value"],
        })
    return version, files


def download_files(doi: str, names: list[str], dest_dir: Path) -> Path:
    """Download the named files, verify checksums, write MANIFEST.csv (+ our SHA-256)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    version, files = list_files(doi)
    chosen = [f for f in files if f["filename"] in names]
    missing = set(names) - {f["filename"] for f in chosen}
    if missing:
        raise RuntimeError(f"Not in dataset {doi}: {sorted(missing)}")
    for f in chosen:
        dest = dest_dir / f["filename"]
        algo = f["checksum_type"].lower().replace("-", "")
        if not (dest.exists() and file_hash(dest, algo) == f["checksum"]):
            print(f"downloading {f['filename']} ({f['size'] / 1e9:.2f} GB)", flush=True)
            download(f"{API}/access/datafile/{f['id']}", dest)
        if file_hash(dest, algo) != f["checksum"]:
            raise RuntimeError(f"{algo} mismatch for {f['filename']}")
        f["sha256"] = file_hash(dest, "sha256")
        f["dataset_version"] = version["version"]
        f["release_time"] = version["release_time"]
    manifest = dest_dir / "MANIFEST.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)
    return manifest
