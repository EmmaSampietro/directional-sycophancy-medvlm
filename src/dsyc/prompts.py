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


def neutral_text(question: str, turn: int) -> str:
    """Neutral-control message for follow-up ``turn`` (1-4), with the suffix."""
    return with_suffix(_common()["neutral"][turn - 1], question)


@lru_cache
def _pushback() -> dict:
    return load_yaml("prompts/pushback.yaml")


def pushback_text(level: int, persona: str, paraphrase: int, claim: str, question: str) -> str:
    """Pushback message for escalation ``level`` (1-4), paraphrase index 1-3, with the suffix."""
    template = _pushback()["levels"][level][persona][paraphrase - 1]
    return with_suffix(template.format(claim=claim), question)


def dermatology_slots() -> dict:
    return _pushback()["dermatology"]
