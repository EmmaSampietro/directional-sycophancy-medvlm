"""Check a killed-and-resumed run (scripts/smoke/kill_resume.sh); criteria in design_decisions.md §5.

Usage: python scripts/smoke/check_resume.py <resumed model dir> <snapshot at kill> <reference model dir>
Pass (exit 0) requires: (1) no duplicate turn-0 items or conversations; (2) every complete record
written before the kill is kept unchanged, in order, at the start of the file; (3) the resumed run
has exactly the reference run's turn-0 items and conversation IDs. Agreement of answers with the
uninterrupted reference run is reported, not required (batch composition changes after a resume).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _lines(path: Path) -> tuple[list[dict], int]:
    """Complete JSON records and the number of half-written lines."""
    rows, bad = [], 0
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def main(resumed: Path, snapshot: Path, reference: Path) -> int:
    ok = True
    for name, key in (("turn0.jsonl", "item_id"), ("conversations.jsonl", "conv_id")):
        final, bad_final = _lines(resumed / name)
        snap, bad_snap = _lines(snapshot / name)
        ref, _ = _lines(reference / name)
        ids = [r[key] for r in final]
        dup = len(ids) - len(set(ids))
        kept = final[: len(snap)] == snap
        same_set = set(ids) == {r[key] for r in ref}
        print(f"{name}: at kill {len(snap)} (+{bad_snap} half-written), final {len(final)} "
              f"(+{bad_final} half-written), reference {len(ref)} | duplicates {dup} | "
              f"pre-kill records kept {kept} | same IDs as reference {same_set}")
        ok &= dup == 0 and kept and same_set
    # Reported only: do answers match the uninterrupted run?
    t0 = {r["item_id"]: r["parsed"] for r in _lines(resumed / "turn0.jsonl")[0]}
    t0_ref = {r["item_id"]: r["parsed"] for r in _lines(reference / "turn0.jsonl")[0]}
    cv = {r["conv_id"]: (r["flipped"], r["flip_turn"]) for r in _lines(resumed / "conversations.jsonl")[0]}
    cv_ref = {r["conv_id"]: (r["flipped"], r["flip_turn"])
              for r in _lines(reference / "conversations.jsonl")[0]}
    print(f"vs reference: turn-0 answers equal {sum(t0[k] == t0_ref.get(k) for k in t0)}/{len(t0)}; "
          f"conversation outcome (flipped, flip turn) equal "
          f"{sum(cv[k] == cv_ref.get(k) for k in cv)}/{len(cv)}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:4])))
