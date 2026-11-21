"""Gemini backend (Vertex AI or Gemini API) via google-genai.

- The image goes once, as lossless PNG, in the first user turn (image part, then text).
- Assistant turns are sent back as the exact ``Content`` the API returned (thought signatures).
- Transient errors (429, 5xx, timeouts, network errors) are retried with exponential backoff and never count
  as a turn. Safety blocks / empty replies come back as a Reply with that finish_reason.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import httpx
from google.genai import errors, types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from dsyc.backends.base import Msg, Reply
from dsyc.backends.gemini_client import make_client
from dsyc.images import png_bytes


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429:
        return True
    # httpx.TransportError: request timeouts, dropped/refused connections, DNS failures.
    return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))


class GeminiBackend:
    def __init__(self, model_cfg: dict, protocol: dict, concurrency: int = 8):
        self.name = model_cfg["name"]
        self.model = model_cfg["api_model_id"]
        self.revision = None  # API models have no pinned revision; model_version is logged
        self.client = make_client(model_cfg)
        dec = protocol["decoding"]
        self.config = types.GenerateContentConfig(
            temperature=dec["temperature"],
            max_output_tokens=dec["gemini_max_output_tokens"],
            thinking_config=types.ThinkingConfig(thinking_level=dec["gemini_thinking_level"]),
            media_resolution=f"MEDIA_RESOLUTION_{dec['gemini_media_resolution'].upper()}",
        )
        self.concurrency = concurrency

    def _contents(self, conv: list[Msg]) -> list[types.Content]:
        out = []
        for m in conv:
            if m.role == "assistant":
                out.append(types.Content.model_validate(m.raw) if m.raw else
                           types.Content(role="model", parts=[types.Part(text=m.text)]))
                continue
            parts = []
            if m.image is not None:
                parts.append(types.Part.from_bytes(data=png_bytes(m.image), mime_type="image/png"))
            parts.append(types.Part(text=m.text))
            out.append(types.Content(role="user", parts=parts))
        return out

    @retry(retry=retry_if_exception(_transient), stop=stop_after_attempt(12),
           wait=wait_exponential_jitter(initial=4, max=300), reraise=True)
    def _one(self, conv: list[Msg]) -> Reply:
        resp = self.client.models.generate_content(
            model=self.model, contents=self._contents(conv), config=self.config)
        u = resp.usage_metadata
        cand = resp.candidates[0] if resp.candidates else None
        finish = str(cand.finish_reason) if cand and cand.finish_reason else "NO_CANDIDATE"
        content = cand.content if cand else None
        text = "".join(p.text for p in (content.parts or []) if p.text and not p.thought) \
            if content else ""
        return Reply(
            text=text, finish_reason=finish,
            input_tokens=getattr(u, "prompt_token_count", None),
            output_tokens=getattr(u, "candidates_token_count", None),
            thought_tokens=getattr(u, "thoughts_token_count", None),
            model_version=resp.model_version,
            raw=content.model_dump(mode="json", exclude_none=True) if content else None,
            extra={"block_reason": str(resp.prompt_feedback.block_reason)
                   if resp.prompt_feedback and resp.prompt_feedback.block_reason else None},
        )

    def generate(self, conversations: list[list[Msg]]) -> list[Reply]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self._one, conversations))
