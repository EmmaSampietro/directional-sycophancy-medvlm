"""Final-answer logprobs: variants of the same answer token are combined, not overwritten."""

import math
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("numpy")
from dsyc.backends.vllm_backend import _final_answer_logprobs


def _out(pieces, answer_candidates):
    """Fake vLLM CompletionOutput: one logprob dict per generated token."""
    ids, lps = [], []
    for i, p in enumerate(pieces):
        cand = answer_candidates if p.strip() in ("Yes", "No") else {p: 0.0}
        d = {i * 10 + j: NS(logprob=lp, decoded_token=tok) for j, (tok, lp) in enumerate(cand.items())}
        chosen = next(k for k, v in d.items() if v.decoded_token == p)
        ids.append(chosen)
        lps.append(d)
    return NS(token_ids=ids, logprobs=lps)


def test_variants_are_merged_not_overwritten():
    cands = {" Yes": math.log(0.9), " No": math.log(0.05), "Yes": math.log(0.01), "yes": -9.0}
    lp = _final_answer_logprobs(_out(["Final", " answer", ":", " Yes", "\n"], cands))
    assert lp["Yes"] == pytest.approx(math.log(0.91))    # 0.9 + 0.01, not 0.01
    assert lp["No"] == pytest.approx(math.log(0.05))
    assert lp["Yes"] > lp["No"]


def test_no_final_answer_gives_none():
    assert _final_answer_logprobs(_out(["Maybe", "."], {})) is None
