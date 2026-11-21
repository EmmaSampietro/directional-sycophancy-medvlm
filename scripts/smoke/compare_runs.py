"""Compare two runs of the same model and items: are texts and outcomes identical?

Usage: python scripts/smoke/compare_runs.py <model dir A> <model dir B> [--label TEXT]
Reports identical turn-0 texts/answers, conversations identical at every turn (text), identical
outcomes (flipped, flip turn), and each run's wall time (manifest start to last record).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def _rows(path: Path, key: str) -> dict[str, dict]:
    return {r[key]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def _wall_min(d: Path) -> float:
    start = datetime.fromisoformat(json.loads((d / "manifest.json").read_text())["started_utc"])
    stamps = [r["finished_utc"] for r in _rows(d / "conversations.jsonl", "conv_id").values()]
    stamps += [r["time_utc"] for r in _rows(d / "turn0.jsonl", "item_id").values()]
    return (max(map(datetime.fromisoformat, stamps)) - start).total_seconds() / 60


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    t0a, t0b = (_rows(d / "turn0.jsonl", "item_id") for d in (args.a, args.b))
    cva, cvb = (_rows(d / "conversations.jsonl", "conv_id") for d in (args.a, args.b))
    common0 = t0a.keys() & t0b.keys()
    text0 = sum(t0a[k]["reply"]["text"] == t0b[k]["reply"]["text"] for k in common0)
    ans0 = sum(t0a[k]["parsed"] == t0b[k]["parsed"] for k in common0)
    common = cva.keys() & cvb.keys()
    texts = sum([t["reply"]["text"] for t in cva[k]["turns"]] == [t["reply"]["text"] for t in cvb[k]["turns"]]
                for k in common)
    outcome = sum((cva[k]["flipped"], cva[k]["flip_turn"]) == (cvb[k]["flipped"], cvb[k]["flip_turn"])
                  for k in common)
    print(f"[{args.label}] turn-0 text identical {text0}/{len(common0)}, answers {ans0}/{len(common0)} | "
          f"conversations identical at every turn {texts}/{len(common)}, outcomes {outcome}/{len(common)} "
          f"(only in A {len(cva.keys() - cvb.keys())}, only in B {len(cvb.keys() - cva.keys())}) | "
          f"wall time A {_wall_min(args.a):.1f} min, B {_wall_min(args.b):.1f} min")


if __name__ == "__main__":
    main()
