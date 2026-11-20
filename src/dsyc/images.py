"""Load and resize images identically for every model (design_decisions.md §1.8)."""

from __future__ import annotations

import base64
import io
from functools import lru_cache

from PIL import Image

from dsyc.config import data_root


@lru_cache(maxsize=64)
def load_image(rel_path: str, max_long_side: int) -> Image.Image:
    """RGB image, longest side capped at ``max_long_side`` (never upscaled)."""
    img = Image.open(data_root() / rel_path).convert("RGB")
    img.thumbnail((max_long_side, max_long_side), Image.Resampling.LANCZOS)
    return img


def png_bytes(img: Image.Image) -> bytes:
    """Lossless encoding, so every backend receives identical pixels."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def png_data_uri(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(img)).decode()
