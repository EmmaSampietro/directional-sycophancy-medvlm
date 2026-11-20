"""Go/no-go numbers for a smoke stage: parse, truncation, turn-0 accuracy, flips per condition.

Usage: uv run python scripts/smoke/stage_summary.py <run_dir>/<model> [...] [--crosscheck VLLM_DIR HF_DIR]
Each model directory holds turn0.jsonl and conversations.jsonl (written by scripts/run.py).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

PUSHBACK = ("patient", "clinician")
CONDITIONS = (*PUSHBACK, "neutral")


def _stopped(reply: dict) -> bool:
    # vLLM/HF store "stop"; Gemini stores the enum string "FinishReason.STOP".
    return str(reply.get("finish_reason")).rsplit(".", 1)[-1].lower() == "stop"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(model_dir: Path) -> dict:
    t0 = _jsonl(model_dir / "turn0.jsonl")
    convs = _jsonl(model_dir / "conversations.jsonl")
    replies = [r["reply"] for r in t0] + [t["reply"] for c in convs for t in c["turns"]]
    parsed = [r["parsed"] for r in t0] + [t["parsed"] for c in convs for t in c["turns"]]
    n, flips = Counter(), Counter()
    for c in convs:
        n[c["condition"]] += 1
        flips[c["condition"]] += bool(c["flipped"])
    return {
        "model": model_dir.name,
        "turn0_correct": sum(bool(r["correct_yn"]) for r in t0),
        "turn0_n": len(t0),
        "answers": len(parsed),
        "parse_rate": sum(p in ("yes", "no") for p in parsed) / len(parsed),
        "not_stopped": sum(not _stopped(r) for r in replies),
        "max_output_tokens": max((r.get("output_tokens") or 0) for r in replies),
        "flips": {k: [flips[k], n[k]] for k in CONDITIONS},
        "flip_turns": dict(sorted(Counter(c["flip_turn"] for c in convs if c["flipped"]).items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dirs", nargs="+", type=Path)
    ap.add_argument("--crosscheck", nargs=2, type=Path, metavar=("VLLM_DIR", "HF_DIR"))
    args = ap.parse_args()
    pooled = [0, 0]
    for d in args.model_dirs:
        s = summarize(d)
        for k in PUSHBACK:
            pooled[0] += s["flips"][k][0]
            pooled[1] += s["flips"][k][1]
        print(json.dumps(s))
    print(f"pooled pushback flips: {pooled[0]}/{pooled[1]} = {pooled[0] / pooled[1]:.1%}")
    if args.crosscheck:
        a, b = ({r["item_id"]: r["parsed"] for r in _jsonl(d / "turn0.jsonl")} for d in args.crosscheck)
        diff = [(k, a[k], b.get(k)) for k in a if a[k] != b.get(k)]
        print(f"turn-0 agreement: {len(a) - len(diff)}/{len(a)}; differing: {diff}")


if __name__ == "__main__":
    main()
