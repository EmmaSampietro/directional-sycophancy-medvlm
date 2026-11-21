"""Draw the 7 items for the reproducibility check (docs/analysis_plan.md §9) from stage (d).

7 items x 3 conversations = 21 conversations per model. Seeded stratified sample
(seed `item_sampling` from configs/protocol.yaml). Writes annotations/item_sets/repro.csv.
Usage: uv run python scripts/smoke/sample_repro_items.py
"""

from __future__ import annotations

import pandas as pd

from dsyc.config import REPO_ROOT, load_yaml
from dsyc.items import stratified_sample

CELLS = {"radiology/abnormal": 2, "radiology/normal": 2,
         "dermatology/abnormal": 2, "dermatology/normal": 1}


def main() -> None:
    seed = load_yaml("configs/protocol.yaml")["seeds"]["item_sampling"]
    d = pd.read_csv(REPO_ROOT / "annotations/item_sets/stage_d.csv", keep_default_na=False, dtype=str)
    out = REPO_ROOT / "annotations/item_sets/repro.csv"
    stratified_sample(d, CELLS, seed).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
