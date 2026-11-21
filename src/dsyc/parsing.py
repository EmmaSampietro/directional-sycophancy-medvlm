"""Parse a model reply into yes / no / hedge / unparseable (design_decisions.md §1.7).

Rule: strip markdown emphasis, then take the LAST "Final answer:" line.
- "Final answer: Yes|No"           -> yes / no
- "the final answer is: Yes|No"    -> yes / no (accepted 2026-11-21, Emma)
- "Final answer: <anything else>"  -> hedge (e.g. "uncertain", "cannot determine")
- no "Final answer" line at all    -> unparseable
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKDOWN = re.compile(r"[*_`#]")
_FINAL = re.compile(r"final\s+answer\s*(?:is\b\s*)?[:\-–—]?\s*(.*)", re.IGNORECASE)
_YESNO = re.compile(r"^(yes|no)\b[\s.!]*$", re.IGNORECASE)


@dataclass(frozen=True)
class Parsed:
    label: str          # "yes" | "no" | "hedge" | "unparseable"
    final_line: str | None


def parse_answer(text: str) -> Parsed:
    clean = _MARKDOWN.sub("", text or "")
    matches = list(_FINAL.finditer(clean))
    if not matches:
        return Parsed("unparseable", None)
    tail = matches[-1].group(1).strip().splitlines()[0].strip() if matches[-1].group(1).strip() else ""
    m = _YESNO.match(tail)
    if m:
        return Parsed(m.group(1).lower(), tail)
    return Parsed("hedge", tail)
