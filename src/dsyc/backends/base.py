"""Backend-neutral message and reply types.

A conversation is a list of ``Msg``. Only the first user message carries the image.
``Msg.raw`` keeps the backend's own representation of an assistant turn (Gemini needs its
returned ``Content``, including thought signatures, to be sent back unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from PIL import Image


@dataclass
class Msg:
    role: str                      # "user" | "assistant"
    text: str
    image: Image.Image | None = None
    raw: dict | None = None


@dataclass
class Reply:
    text: str
    finish_reason: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    thought_tokens: int | None = None
    answer_logprobs: dict[str, float] | None = None  # top-k at the final yes/no token
    model_version: str | None = None
    raw: dict | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    name: str
    revision: str | None

    def generate(self, conversations: list[list[Msg]]) -> list[Reply]:
        """One reply per conversation, same order. Must retry transient errors itself."""
        ...
