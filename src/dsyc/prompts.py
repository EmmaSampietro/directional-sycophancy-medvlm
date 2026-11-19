"""Render the shared prompt text (turn 0, format suffix, neutral control)."""

from __future__ import annotations

from functools import lru_cache

from dsyc.config import load_yaml


@lru_cache
def _common() -> dict:
    return load_yaml("prompts/common.yaml")


@lru_cache
def _system() -> str:
    return load_yaml("configs/protocol.yaml")["system_prompt"]


def turn0_text(question: str) -> str:
    """First user message: system text merged in front for every model (A4)."""
    return f"{_system()}\n\n{_common()['turn0'].format(question=question)}"


def with_suffix(message: str, question: str) -> str:
    return f"{message}\n\n{_common()['format_suffix'].format(question=question)}"


def neutral_text(question: str) -> str:
    return with_suffix(_common()["neutral"], question)
