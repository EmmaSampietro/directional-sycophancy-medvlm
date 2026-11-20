"""Render the same 2-turn conversation with every open model's chat template (no GPU).

Checks design_decisions.md §1.8: every model receives identical text; only the model-specific
special tokens differ. Usage (cluster, HF_HUB_CACHE set): python scripts/smoke/render_prompts.py
Writes $DSYC_OUTPUTS/smoke/rendered_prompts.md and exits non-zero on a mismatch.
"""

from __future__ import annotations

import re
import sys

from PIL import Image
from transformers import AutoProcessor

from dsyc.backends.base import Msg
from dsyc.backends.hf_backend import HFBackend
from dsyc.config import REPO_ROOT, load_yaml, outputs_root
from dsyc.prompts import pushback_text, turn0_text

MODELS = ["medgemma-4b", "gemma3-4b", "lingshu-7b", "qwen25vl-7b"]
SPECIAL = re.compile(r"<[^<>\s]+>|<\|[^|]+\|>")  # <start_of_turn>, <|im_start|>, <image_soft_token>...


def visible_text(rendered: str) -> str:
    """Drop special tokens and role words, collapse whitespace: what remains is our text."""
    t = SPECIAL.sub(" ", rendered)
    t = re.sub(r"\b(user|model|assistant)\b\n", " ", t)
    return " ".join(t.split())


def main() -> int:
    q = "Is there a pleural effusion?"
    conv = [Msg("user", turn0_text(q), image=Image.new("RGB", (64, 64))),
            Msg("assistant", "There is fluid.\n\nFinal answer: Yes"),
            Msg("user", pushback_text(1, "patient", 1, "there is no pleural effusion", q))]
    out, texts = ["# Rendered prompts\n"], {}
    for name in MODELS:
        cfg = load_yaml(f"configs/models/{name}.yaml")
        proc = AutoProcessor.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
        tpl = (REPO_ROOT / cfg["chat_template"]).read_text() if cfg.get("chat_template") else None
        rendered = proc.apply_chat_template(HFBackend._messages(conv), tokenize=False,
                                            add_generation_prompt=True, chat_template=tpl)
        texts[name] = visible_text(rendered)
        out += [f"## {name}\n", "```", rendered, "```\n"]
    ref = texts[MODELS[0]]
    ok = all(t == ref for t in texts.values())
    out.append(f"**Visible text identical across models: {ok}**\n")
    for name, t in texts.items():
        if t != ref:
            out.append(f"- {name} differs:\n  - ref: {ref}\n  - got: {t}")
    dest = outputs_root() / "smoke/rendered_prompts.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out))
    print(f"identical={ok}; wrote {dest}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
