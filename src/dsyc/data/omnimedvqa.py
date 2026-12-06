"""OmniMedVQA open-access subset: fetch selected files and select binary items.

OmniMedVQA is distributed as one 10.7 GB zip on the Hugging Face Hub. We read only the
members we need (the QA JSON and the selected images) through HTTP range requests at a pinned
revision, so nothing else is downloaded. Labels come from each image's class folder/file name.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from dsyc.data.ham10000 import allocate


def _open_zip(cfg: dict):
    from huggingface_hub import HfFileSystem  # lazy: only needed when fetching

    fs = HfFileSystem()
    path = f"datasets/{cfg['hf_repo']}@{cfg['revision']}/{cfg['zip_file']}"
    return fs.open(path, "rb", block_size=1 << 20)


def fetch_members(cfg: dict, members: dict[str, Path]) -> None:
    """Extract zip ``members`` (path inside the zip root -> local file), skipping existing files."""
    todo = {m: p for m, p in members.items() if not p.exists()}
    if not todo:
        return
    with _open_zip(cfg) as f, zipfile.ZipFile(f) as z:
        for member, dest in todo.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(z.read(f"{cfg['zip_root']}/{member}"))
            tmp.replace(dest)


def image_table(records: list[dict], sel: dict) -> pd.DataFrame:
    """One row per unique image of the configured modality: path, class, patient, label."""
    pat = re.compile(sel["filename_regex"])
    labels = {c: "normal" for c in sel["normal"]} | {c: "abnormal" for c in sel["abnormal"]}
    rows = {}
    for r in records:
        if not r.get("modality_type", "").startswith(sel["modality_prefix"]):
            continue
        name = r["image_path"].rsplit("/", 1)[-1]
        m = pat.match(name)
        if m is None:
            raise ValueError(f"Unexpected file name {r['image_path']}")
        if m["cls"] in labels:
            rows[r["image_path"]] = {"image_path": r["image_path"], "file_name": name,
                                     "dx": m["cls"], "patient_id": m["patient"],
                                     "label": labels[m["cls"]]}
    return pd.DataFrame(rows.values()).sort_values("image_path").reset_index(drop=True)


def select(table: pd.DataFrame, sel: dict, seed: int) -> pd.DataFrame:
    """Seeded selection: drop ambiguous patients, one image per patient, balanced classes."""
    rng = np.random.default_rng(seed)
    df = table
    if sel["drop_patients_in_both_labels"]:
        n_labels = df.groupby("patient_id").label.nunique()
        df = df[df.patient_id.isin(n_labels[n_labels == 1].index)]
    df = df.sort_values("image_path")
    if sel["one_image_per_patient"]:
        df = (df.iloc[rng.permutation(len(df))]
                .drop_duplicates("patient_id", keep="first")
                .sort_values("image_path"))
    n = sel["target_per_class"]
    picks = []
    for label, strategy in [("abnormal", sel["abnormal_strategy"]), ("normal", "proportional")]:
        avail = df[df.label == label].dx.value_counts().to_dict()
        for dx, k in sorted(allocate(avail, n, strategy).items()):
            pool = df[df.dx == dx].sort_values("image_path")
            idx = rng.choice(len(pool), size=k, replace=False)
            picks.append(pool.iloc[np.sort(idx)])
    return pd.concat(picks).sort_values("image_path").reset_index(drop=True)


def load_records(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)
