"""Write human-readable transcripts of a run for review (Markdown).

Usage: uv run python scripts/show_transcripts.py outputs/runs/stage_a
Writes <run>/<model>/transcripts.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_dir: str) -> None:
    for mdir in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()):
        conv = mdir / "conversations.jsonl"
        rows0 = [json.loads(x) for x in (mdir / "turn0.jsonl").read_text().splitlines() if x]
        t0 = {r["item_id"]: r for r in rows0}
        convs = [json.loads(x) for x in conv.read_text().splitlines() if x] if conv.exists() else []
        lines = [f"# Transcripts: {mdir.name}\n"]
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
        (mdir / "transcripts.md").write_text("\n".join(lines))
        print(f"wrote {mdir / 'transcripts.md'} ({len(convs)} conversations)")


if __name__ == "__main__":
    main(sys.argv[1])
