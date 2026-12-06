"""Post-hoc ophthalmology domain: turn-0 sweep summary per model (and per OCT diagnosis).

Usage: uv run python scripts/oct_turn0_summary.py <sweep run dir> [<sweep run dir> ...]
  e.g. outputs/runs/oct_sweep outputs/gce/runs/oct_sweep
Writes results/posthoc/oct_turn0_summary.csv and results/posthoc/oct_turn0_by_diagnosis.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from dsyc.analysis.turn0 import by_diagnosis, load_turn0, summarize
from dsyc.config import REPO_ROOT

ITEMS = REPO_ROOT / "annotations/item_sets/oct_sweep.csv"
OUT = REPO_ROOT / "results/posthoc"
ORDER = ["medgemma-4b", "gemma3-4b", "lingshu-7b", "qwen25vl-7b", "gemini-3.8-flash"]


def main(run_dirs: list[Path]) -> None:
    t0 = pd.concat([load_turn0(d) for rd in run_dirs for d in sorted(rd.iterdir())
                    if (d / "turn0.jsonl").exists()], ignore_index=True)
    dup = t0.duplicated(["model", "item_id"]).sum()
    if dup:
        raise RuntimeError(f"{dup} duplicate turn-0 records")
    items = pd.read_csv(ITEMS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("oct_turn0_summary", summarize(t0, items)),
                     ("oct_turn0_by_diagnosis", by_diagnosis(t0, items))]:
        df["model"] = pd.Categorical(df["model"], ORDER, ordered=True)
        df = df.sort_values(list(df.columns[:2]))
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
