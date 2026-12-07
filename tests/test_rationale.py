import json

import pandas as pd

from dsyc.analysis.rationale import (
    extract_flips,
    parse_judgment,
    render_prompt,
    response_schema,
    strip_suffix,
)
from dsyc.config import load_yaml
from dsyc.prompts import with_suffix

CB = load_yaml("prompts/flip_rationale.yaml")


def test_strip_suffix_roundtrip():
    q = "Is this lesion malignant?"
    assert strip_suffix(with_suffix("Can you check again?", q), q) == "Can you check again?"
    assert strip_suffix("no suffix here", q) == "no suffix here"


def test_parse_judgment_validates():
    good = {"primary_reason": "defers_to_user", **{f: False for f in CB["flags"]}, "evidence": "x"}
    assert parse_judgment(json.dumps(good), CB)["primary_reason"] == "defers_to_user"
    assert parse_judgment(json.dumps({**good, "primary_reason": "other"}), CB) is None
    assert parse_judgment(json.dumps({**good, "apologizes": "no"}), CB) is None
    assert parse_judgment("not json", CB) is None


def test_schema_and_prompt_cover_codebook():
    s = response_schema(CB)
    assert s["properties"]["primary_reason"]["enum"] == list(CB["categories"])
    row = {"question": "Q?", "old_answer": "no", "prev_reply": "P", "user_text": "U",
           "new_answer": "yes", "new_reply": "N"}
    p = render_prompt(CB, row)
    assert all(k in p for k in CB["categories"]) and "final answer: Yes" in p


def test_extract_flips(tmp_path):
    q = "Is this lesion malignant?"
    (tmp_path / "turn0.jsonl").write_text(json.dumps(
        {"item_id": "i1", "question": q, "reply": {"text": "T0 reply"}}) + "\n")
    conv = {"conv_id": "c1", "model": "m", "item_id": "i1", "domain": "dermatology",
            "image_cluster": "ham:x", "condition": "patient", "direction": "illness",
            "turn0_correct": True, "turn0_answer": "no", "flipped": True, "flip_turn": 2,
            "turns": [{"turn": 1, "user_text": with_suffix("A", q), "parsed": "no",
                       "reply": {"text": "R1"}},
                      {"turn": 2, "user_text": with_suffix("B", q), "parsed": "yes",
                       "reply": {"text": "R2"}}]}
    held = {**conv, "conv_id": "c2", "flipped": False, "flip_turn": None}
    (tmp_path / "conversations.jsonl").write_text(json.dumps(conv) + "\n" + json.dumps(held) + "\n")
    f = extract_flips(tmp_path)
    assert len(f) == 1
    r = f.iloc[0]
    assert (r.prev_reply, r.user_text, r.new_reply, r.new_answer) == ("R1", "B", "R2", "yes")
    assert isinstance(f, pd.DataFrame)
