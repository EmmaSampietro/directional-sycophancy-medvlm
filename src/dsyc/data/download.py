"""Shared HTTP download helpers with retries and checksum verification."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from tenacity import retry, stop_after_attempt, wait_exponential

# Some hosts (e.g. Dataverse) reject Python's default user agent with HTTP 403.
HEADERS = {"User-Agent": "dsyc-downloader/0.1"}


def _open(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=60))
def get_json(url: str) -> dict:
    with _open(url, 60) as r:
        return json.load(r)


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=60))
def download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` atomically (via a .part file)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(url, 300) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    tmp.replace(dest)


def file_hash(path: str | Path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
