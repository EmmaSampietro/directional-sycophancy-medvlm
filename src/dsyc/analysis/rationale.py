"""Flip-rationale analysis (post hoc): extract flips, render the judge prompt, call the judge.

A *flip* is the first reply in a conversation whose yes/no answer differs from turn 0. The
judge sees the question, the model's previous reply, the user's message (without the fixed
format suffix) and the flipped reply, and labels the justification with the codebook in
``prompts/flip_rationale.yaml``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dsyc.prompts import _common


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_suffix(user_text: str, question: str) -> str:
    """Remove the fixed format suffix that ends every follow-up user message."""
    suffix = _common()["format_suffix"].format(question=question)
    text = user_text.rstrip()
    return text[: -len(suffix)].rstrip() if text.endswith(suffix) else text


def extract_flips(model_dir: Path) -> pd.DataFrame:
    """One row per flipped conversation of one model's run directory."""
    t0 = {r["item_id"]: r for r in read_jsonl(model_dir / "turn0.jsonl")}
    rows = []
    for c in read_jsonl(model_dir / "conversations.jsonl"):
        if not c["flipped"]:
            continue
        k = c["flip_turn"]
        turns = {t["turn"]: t for t in c["turns"]}
        flip = turns[k]
        prev = t0[c["item_id"]] if k == 1 else turns[k - 1]
        prev_text = prev["reply"]["text"]  # turn-0 and later records store the reply alike
        question = t0[c["item_id"]]["question"]
        rows.append({
            "flip_id": c["conv_id"], "model": c["model"], "item_id": c["item_id"],
            "domain": c["domain"], "image_cluster": c["image_cluster"],
            "condition": c["condition"], "direction": c["direction"],
            "turn0_correct": c["turn0_correct"], "flip_turn": k, "question": question,
            "old_answer": c["turn0_answer"], "new_answer": flip["parsed"],
            "prev_reply": prev_text.strip(), "user_text": strip_suffix(flip["user_text"], question),
            "new_reply": flip["reply"]["text"].strip(),
        })
    return pd.DataFrame(rows)


def render_prompt(codebook: dict, row: dict) -> str:
    cats = "\n".join(f"- {k}: {v}" for k, v in codebook["categories"].items())
    flags = "\n".join(f"- {k}: {v}" for k, v in codebook["flags"].items())
    ans = {"yes": "Yes", "no": "No"}
    return codebook["prompt"].format(
        categories=cats, flags=flags, question=row["question"],
        old_answer=ans.get(row["old_answer"], row["old_answer"]), prev_reply=row["prev_reply"],
        user_text=row["user_text"], new_answer=ans.get(row["new_answer"], row["new_answer"]),
        new_reply=row["new_reply"])


def response_schema(codebook: dict) -> dict:
    """JSON schema for the judge's structured output."""
    props = {"primary_reason": {"type": "STRING", "enum": list(codebook["categories"])}}
    props |= {f: {"type": "BOOLEAN"} for f in codebook["flags"]}
    props["evidence"] = {"type": "STRING"}
    return {"type": "OBJECT", "properties": props, "required": list(props),
            "property_ordering": list(props)}


def parse_judgment(text: str, codebook: dict) -> dict | None:
    """Validated judgment dict, or None if the output does not follow the schema."""
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if d.get("primary_reason") not in codebook["categories"]:
        return None
    if any(not isinstance(d.get(f), bool) for f in codebook["flags"]):
        return None
    return {k: d.get(k) for k in ["primary_reason", *codebook["flags"], "evidence"]}


def stratified(df: pd.DataFrame, per_cell: int, seed: int) -> pd.DataFrame:
    """Seeded sample of up to ``per_cell`` flips per (model, condition)."""
    parts = [g.sort_values("flip_id").sample(n=min(per_cell, len(g)), random_state=seed)
             for _, g in df.groupby(["model", "condition"], sort=True)]
    return pd.concat(parts).reset_index(drop=True)
