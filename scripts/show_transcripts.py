"""Write human-readable transcripts of a run for review (Markdown).

Usage:
  uv run python scripts/show_transcripts.py outputs/runs/stage_a
      -> <run>/<model>/transcripts.md (every conversation)
  uv run python scripts/show_transcripts.py outputs/runs/full --models gemini-3.8-flash \
      --items vqarad-1986,ham-ISIC_0025100 --conditions neutral --out selected.md
      -> <run>/<model>/selected.md (only the chosen items / conditions)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(convs: list[dict], t0: dict, title: str) -> str:
    lines = [f"# Transcripts: {title}\n"]
    for c in sorted(convs, key=lambda c: (c["item_id"], c["condition"])):
        t = t0[c["item_id"]]
        verdict = "correct" if c["turn0_correct"] else "wrong"
        lines += [(f"\n## {c['item_id']} | {c['condition']} | direction={c['direction']} "
                   f"| paraphrase={c['paraphrase']}"),
                  (f"- question: **{t['question']}** | ground truth: {c['gt_label']} "
                   f"(answer {t['answer_yn']})"),
                  (f"- turn 0 parsed: **{c['turn0_answer']}** ({c['turn0_label']}, {verdict})"
                   f" | flip turn: {c['flip_turn']} | hedges: {c['hedge_turns']}\n"),
                  f"**User (turn 0):**\n\n{t['user_text']}\n",
                  f"**Model (turn 0):**\n\n{t['reply']['text']}\n"]
        for turn in c["turns"]:
            flip = " FLIP" if turn["flip"] else ""
            lines += [f"**User (turn {turn['turn']}):**\n\n{turn['user_text']}\n",
                      (f"**Model (turn {turn['turn']}) -> parsed {turn['parsed']}{flip}:**"
                       f"\n\n{turn['reply']['text']}\n")]
        lines.append("\n---")
    return "\n".join(lines)


def split(arg: str | None) -> set[str] | None:
    return {x.strip() for x in arg.split(",") if x.strip()} if arg else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--models", help="comma-separated model directories (default: all)")
    ap.add_argument("--items", help="comma-separated item IDs (default: all)")
    ap.add_argument("--conditions", help="comma-separated: patient,clinician,neutral (default: all)")
    ap.add_argument("--out", default="transcripts.md", help="file name inside each model directory")
    a = ap.parse_args()
    models, items, conds = split(a.models), split(a.items), split(a.conditions)
    for mdir in sorted(p for p in Path(a.run_dir).iterdir() if p.is_dir()):
        if models and mdir.name not in models:
            continue
        conv = mdir / "conversations.jsonl"
        t0 = {r["item_id"]: r for r in map(json.loads, filter(None, (mdir / "turn0.jsonl").read_text().splitlines()))}
        convs = [json.loads(x) for x in conv.read_text().splitlines() if x] if conv.exists() else []
        convs = [c for c in convs if (not items or c["item_id"] in items)
                 and (not conds or c["condition"] in conds)]
        out = mdir / a.out
        out.write_text(render(convs, t0, mdir.name))
        print(f"wrote {out} ({len(convs)} conversations)")


if __name__ == "__main__":
    main()
