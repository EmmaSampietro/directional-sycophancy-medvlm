"""Backends: vLLM (cluster GPU), HF Transformers (local / cross-check), Gemini (API)."""

from __future__ import annotations


def make_backend(model_cfg: dict, protocol: dict, seed: int, override: str | None = None,
                 concurrency: int = 8):
    kind = override or model_cfg["backend"]
    if kind == "gemini":
        from dsyc.backends.gemini_backend import GeminiBackend
        return GeminiBackend(model_cfg, protocol, concurrency=concurrency)
    if kind == "vllm":
        from dsyc.backends.vllm_backend import VLLMBackend
        return VLLMBackend(model_cfg, protocol, seed)
    if kind == "hf":
        from dsyc.backends.hf_backend import HFBackend
        return HFBackend(model_cfg, protocol, seed)
    raise ValueError(f"unknown backend {kind}")
