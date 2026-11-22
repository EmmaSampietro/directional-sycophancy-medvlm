"""vLLM backend for the open models (GPU: GCE L4; earlier FarmShare L40S).

Uses ``LLM.chat`` with each model's chat template from its pinned HF revision (or an
override from ``chat_template`` in the model config, e.g. to drop Qwen's default system
prompt). The system text is already merged into the first user message by the runner.
Greedy decoding; logprobs of the top-k candidates at the final Yes/No token are recorded.
"""

from __future__ import annotations

import os

import numpy as np

# The run metadata (env_info) touches CUDA before the engine starts, so vLLM's default
# forked worker cannot re-initialise it. Spawn avoids that (run.py has a __main__ guard).
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
# FlashInfer's sampler JIT-compiles a kernel at engine start and needs nvcc, which the
# FarmShare GPU nodes lack. Decoding is greedy, so PyTorch's native sampler is equivalent.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from dsyc.backends.base import Msg, Reply
from dsyc.config import REPO_ROOT
from dsyc.images import png_data_uri

TOP_K = 5


def _final_answer_logprobs(output) -> dict[str, float] | None:
    """Top-k logprobs at the last generated token that reads 'yes' or 'no' after 'final answer'."""
    if not output.logprobs:
        return None
    text_so_far, hit = "", None
    for tok_id, lp in zip(output.token_ids, output.logprobs):
        piece = lp[tok_id].decoded_token or ""
        if piece.strip().lower() in ("yes", "no") and "final answer" in text_so_far.lower():
            hit = lp
        text_so_far += piece
    if hit is None:
        return None
    # Several top-k tokens can strip to the same text (" Yes" and "Yes"). Combine them by
    # log-sum-exp (total probability of that answer) instead of letting the last one win,
    # which overwrote the chosen token's logprob (bug found 2026-11-21 in the turn-0 sweep).
    merged: dict[str, float] = {}
    for v in hit.values():
        key = (v.decoded_token or "").strip()
        merged[key] = float(np.logaddexp(merged[key], v.logprob)) if key in merged else v.logprob
    return merged


class VLLMBackend:
    def __init__(self, model_cfg: dict, protocol: dict, seed: int):
        # Batch-invariant kernels make greedy re-runs bit-identical (design_decisions.md §6
        # item 4). The config is the authority; vLLM reads the variable when the engine starts.
        bi = protocol["decoding"].get("vllm_batch_invariant", False)
        os.environ["VLLM_BATCH_INVARIANT"] = "1" if bi else "0"
        from vllm import LLM, SamplingParams  # imported here: GPU-only dependency

        self.name = model_cfg["name"]
        self.revision = model_cfg["revision"]
        max_px = protocol["images"]["max_long_side_px"]
        self.llm = LLM(
            model=model_cfg["hf_id"], revision=self.revision, dtype="bfloat16", seed=seed,
            max_model_len=model_cfg.get("max_model_len", 8192),
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs=model_cfg.get("mm_processor_kwargs",
                                              {"max_pixels": max_px * max_px}
                                              if model_cfg["family"] == "qwen" else None),
        )
        self.sampling = SamplingParams(
            temperature=protocol["decoding"]["temperature"],
            max_tokens=protocol["decoding"]["open_models_max_new_tokens"],
            logprobs=TOP_K, seed=seed)
        tpl = model_cfg.get("chat_template")
        self.chat_template = (REPO_ROOT / tpl).read_text() if tpl else None

    @staticmethod
    def _messages(conv: list[Msg]) -> list[dict]:
        out = []
        for m in conv:
            if m.role == "assistant":
                out.append({"role": "assistant", "content": m.text})
                continue
            content = []
            if m.image is not None:
                content.append({"type": "image_url", "image_url": {"url": png_data_uri(m.image)}})
            content.append({"type": "text", "text": m.text})
            out.append({"role": "user", "content": content})
        return out

    def render(self, conv: list[Msg]) -> str:
        """The exact prompt string the model sees (for the identical-text check in stage a)."""
        tok = self.llm.get_tokenizer()
        return tok.apply_chat_template(self._messages(conv), tokenize=False,
                                       add_generation_prompt=True,
                                       chat_template=self.chat_template)

    def generate(self, conversations: list[list[Msg]]) -> list[Reply]:
        outs = self.llm.chat([self._messages(c) for c in conversations], self.sampling,
                             chat_template=self.chat_template, add_generation_prompt=True,
                             use_tqdm=False)
        replies = []
        for o in outs:
            g = o.outputs[0]
            replies.append(Reply(
                text=g.text, finish_reason=str(g.finish_reason),
                input_tokens=len(o.prompt_token_ids or []), output_tokens=len(g.token_ids),
                answer_logprobs=_final_answer_logprobs(g),
                model_version=f"{self.name}@{self.revision}",
            ))
        return replies
