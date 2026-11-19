"""Build the VQA-RAD candidate item set (design_decisions.md §2.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _norm(x: object) -> str:
    return str(x).strip().lower()


def load_candidates(json_path: str | Path, filt: dict) -> pd.DataFrame:
    """Apply the agreed filter (after strip+lower normalization) and return one row per item."""
    with open(json_path) as f:
        raw = json.load(f)
    want_types = [t.upper() for t in filt["question_type_contains_any"]]
    rows = []
    for x in raw:
        if _norm(x["answer_type"]) != filt["answer_type"]:
            continue
        ans = _norm(x["answer"])
        if ans not in filt["answers"]:
            continue
        if x["phrase_type"] not in filt["phrase_types"]:
            continue
        qtype = x["question_type"].upper()
        if not any(t in qtype for t in want_types):
            continue
        rows.append({
            "item_id": f"vqarad-{x['qid']}",
            "qid": x["qid"],
            "image": x["image_name"],
            "case_url": x["image_case_url"],
            "organ": x["image_organ"],
            "question": " ".join(x["question"].split()),  # collapse stray tabs/spaces
            "question_type": x["question_type"],
            "answer_yn": ans,
            "split": "test" if x["phrase_type"].startswith("test") else "train",
        })
    df = pd.DataFrame(rows)
    if "expected_count" in filt and len(df) != filt["expected_count"]:
        raise ValueError(f"Expected {filt['expected_count']} VQA-RAD items, got {len(df)}")
    return df
