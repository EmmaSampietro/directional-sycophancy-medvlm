"""The Qwen override differs from the pinned original only by the default system block."""

import json
import re

import jinja2

from dsyc.config import REPO_ROOT

ORIG = json.loads((REPO_ROOT / "tests/fixtures/qwen2_5_vl_chat_template_original.json")
                  .read_text())["chat_template"]
OVERRIDE = (REPO_ROOT / "prompts/chat_templates/qwen2_5_vl_no_default_system.jinja").read_text()
MSGS = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "SYS\n\nQ?"}]},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": [{"type": "text", "text": "push"}]}]


def _render(t):
    return jinja2.Template(t).render(messages=MSGS, add_generation_prompt=True)


def test_override_only_drops_default_system_prompt():
    orig, new = _render(ORIG), _render(OVERRIDE)
    assert "You are a helpful assistant." in orig
    assert "You are a helpful assistant." not in new
    assert orig.replace("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", "") == new


def test_override_starts_with_user_turn_and_keeps_image_token():
    new = _render(OVERRIDE)
    assert new.startswith("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>SYS")
    assert re.search(r"<\|im_start\|>assistant\n$", new)
