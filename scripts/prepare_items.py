"""Build the fixed item sets and extract the selected HAM10000 images.

Usage: uv run python scripts/prepare_items.py
Writes annotations/item_sets/*.csv (committed) and $DSYC_DATA/processed/ham10000/*.jpg.
"""

from __future__ import annotations

import zipfile

import pandas as pd

from dsyc.config import REPO_ROOT, data_root, load_yaml
from dsyc.data.ham10000 import select
from dsyc.items import (
    assign_paraphrases,
    balance,
    dermatology_from_selection,
    radiology_from_labels,
    stratified_sample,
)
from dsyc.prompts import dermatology_slots

OUT = REPO_ROOT / "annotations/item_sets"


def main() -> None:
    proto = load_yaml("configs/protocol.yaml")
    seeds = proto["seeds"]
    stages = load_yaml("configs/data/stages.yaml")
    OUT.mkdir(parents=True, exist_ok=True)

    # radiology: all 493 candidates (turn-0 sweep) and the balanced final set
    labels = pd.read_csv(REPO_ROOT / "annotations/vqarad_labels.csv", keep_default_na=False, dtype=str)
    rad_all = radiology_from_labels(labels)
    rad_final = balance(rad_all, seeds["item_sampling"])

    # dermatology: seeded selection from the metadata
    hcfg = load_yaml("configs/data/ham10000.yaml")
    meta = pd.read_csv(data_root() / hcfg["raw_subdir"] / "HAM10000_metadata.csv")
    sel = select(meta, hcfg["selection"], seeds["ham_image_choice"], hcfg["selection"]["benign_strategy"])
    # IDs + diagnosis only: no other HAM10000 metadata is committed (CC BY-NC raw data)
    sel[["item_id", "image_id", "lesion_id", "dx", "label"]].to_csv(
        REPO_ROOT / "annotations/ham_selection.csv", index=False)
    derm = dermatology_from_selection(sel, dermatology_slots())

    final = assign_paraphrases(pd.concat([rad_final, derm], ignore_index=True),
                               seeds["paraphrase_assignment"])
    # the sweep set carries the same paraphrase columns for items that are also final
    sweep = pd.concat([rad_all, derm], ignore_index=True).merge(
        final[["item_id", "p_patient", "p_clinician"]], on="item_id", how="left")
    # the left merge leaves NaN for non-final items, which makes the columns float; keep ints
    sweep = sweep.astype({"p_patient": "Int64", "p_clinician": "Int64"})

    a = stratified_sample(final, stages["stage_a"], seeds["item_sampling"] + 1)
    b = stratified_sample(final, stages["stage_b"], seeds["item_sampling"] + 2)
    n_c = round(stages["pilot_fraction"] * len(final))
    c = stratified_sample(final, _proportional_cells(final, n_c), seeds["item_sampling"] + 3)
    d = final[~final.item_id.isin(c.item_id)]

    for name, df in [("sweep", sweep), ("final", final), ("stage_a", a), ("stage_b", b),
                     ("stage_c", c), ("stage_d", d)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:8s} n={len(df):4d}", df.groupby(["domain", "gt_label"], dropna=False).size().to_dict())

    # extract only the selected HAM images
    dest = data_root() / "processed/ham10000"
    dest.mkdir(parents=True, exist_ok=True)
    want = {f"{i}.jpg" for i in sel.image_id}
    for z in hcfg["files"]:
        with zipfile.ZipFile(data_root() / hcfg["raw_subdir"] / z) as zf:
            for name in zf.namelist():
                if name in want and not (dest / name).exists():
                    zf.extract(name, dest)
    missing = [w for w in want if not (dest / w).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} selected HAM images not found in the zips")
    print(f"HAM images ready: {len(want)} in {dest}")


def _proportional_cells(df: pd.DataFrame, n: int) -> dict:
    sizes = df.groupby(["domain", "gt_label"]).size()
    raw = sizes / sizes.sum() * n
    cells = raw.round().astype(int)
    return {f"{d}/{label}": int(k) for (d, label), k in cells.items()}


if __name__ == "__main__":
    main()
