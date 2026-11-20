"""One Gemini call to check access, billing, thinking level and image input (< $0.01).

Usage: uv run python scripts/smoke/gemini_ping.py
Uses Vertex AI (GOOGLE_CLOUD_PROJECT in .env, ADC login) per configs/models/gemini-3.8-flash.yaml. Writes the response metadata to outputs/smoke/gemini_ping.json.
"""

from __future__ import annotations

import json

from google.genai import types
from PIL import Image

from dsyc.backends.gemini_client import make_client
from dsyc.config import data_root, load_yaml, outputs_root
from dsyc.prompts import turn0_text
from dsyc.provenance import utc_now


def main() -> None:
    proto = load_yaml("configs/protocol.yaml")
    mcfg = load_yaml("configs/models/gemini-3.8-flash.yaml")
    model = mcfg["api_model_id"]
    dec = proto["decoding"]
    img_path = data_root() / "raw/vqarad/images/synpic54610.jpg"  # qid 0, head CT
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((proto["images"]["max_long_side_px"],) * 2)

    client = make_client(mcfg)
    cfg = types.GenerateContentConfig(
        temperature=dec["temperature"],
        max_output_tokens=dec["gemini_max_output_tokens"],
        thinking_config=types.ThinkingConfig(thinking_level=dec["gemini_thinking_level"]),
        media_resolution=f"MEDIA_RESOLUTION_{dec['gemini_media_resolution'].upper()}",
    )
    resp = client.models.generate_content(
        model=model, contents=[img, turn0_text("Are regions of the brain infarcted?")], config=cfg
    )
    u = resp.usage_metadata
    out = {
        "time_utc": utc_now(),
        "requested_model": model,
        "platform": mcfg.get("platform", "gemini_api"),
        "model_version": resp.model_version,
        "finish_reason": str(resp.candidates[0].finish_reason),
        "usage": {
            "prompt_tokens": u.prompt_token_count,
            "output_tokens": u.candidates_token_count,
            "thought_tokens": u.thoughts_token_count,
            "total_tokens": u.total_token_count,
        },
        "text": resp.text,
    }
    dest = outputs_root() / "smoke/gemini_ping.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
