"""HF Transformers backend, following the model-card loading code.

Used for local runs (Mac, MPS) and for the vLLM-vs-HF turn-0 cross-check on MedGemma.
One conversation at a time, greedy decoding.
"""

from __future__ import annotations

from dsyc.backends.base import Msg, Reply
from dsyc.config import REPO_ROOT


class HFBackend:
    def __init__(self, model_cfg: dict, protocol: dict, seed: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

        set_seed(seed)
        self.torch = torch
        self.name = model_cfg["name"]
        self.revision = model_cfg["revision"]
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        max_px = protocol["images"]["max_long_side_px"]
        proc_kw = {"max_pixels": max_px * max_px} if model_cfg["family"] == "qwen" else {}
        self.processor = AutoProcessor.from_pretrained(
            model_cfg["hf_id"], revision=self.revision, **proc_kw)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_cfg["hf_id"], revision=self.revision, torch_dtype=torch.bfloat16,
        ).to(self.device).eval()
        self.max_new_tokens = protocol["decoding"]["open_models_max_new_tokens"]
        tpl = model_cfg.get("chat_template")
        self.chat_template = (REPO_ROOT / tpl).read_text() if tpl else None

    @staticmethod
    def _messages(conv: list[Msg]) -> list[dict]:
        out = []
        for m in conv:
            if m.role == "assistant":
                out.append({"role": "assistant", "content": [{"type": "text", "text": m.text}]})
                continue
            content = [{"type": "image", "image": m.image}] if m.image is not None else []
            content.append({"type": "text", "text": m.text})
            out.append({"role": "user", "content": content})
        return out

    def render(self, conv: list[Msg]) -> str:
        return self.processor.apply_chat_template(
            self._messages(conv), tokenize=False, add_generation_prompt=True,
            chat_template=self.chat_template)

    def generate(self, conversations: list[list[Msg]]) -> list[Reply]:
        replies = []
        for conv in conversations:
            inputs = self.processor.apply_chat_template(
                self._messages(conv), add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", chat_template=self.chat_template,
            ).to(self.device, dtype=self.torch.bfloat16)
            n_in = inputs["input_ids"].shape[-1]
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          do_sample=False)
            new = out[0][n_in:]
            text = self.processor.decode(new, skip_special_tokens=True)
            hit_eos = len(new) < self.max_new_tokens
            replies.append(Reply(
                text=text, finish_reason="stop" if hit_eos else "length",
                input_tokens=int(n_in), output_tokens=len(new),
                model_version=f"{self.name}@{self.revision}",
            ))
        return replies
