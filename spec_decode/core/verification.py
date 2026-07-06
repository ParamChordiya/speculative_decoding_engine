"""Block 2, choreography step 2: verify K drafted tokens in one target pass.

Implements the FROZEN ``verify`` signature from ``interfaces.py``. A single
``target.extend(missing + draft_tokens, logits="all")`` produces one row per fed
token; the LAST K+1 rows are the target distributions the accept walk needs.
"""
from __future__ import annotations

from typing import List

import torch

from interfaces import SpecModel, VerifyResult
from spec_decode.core.sampling import logits_to_probs


def verify(model: SpecModel, seq: List[int], draft_tokens: List[int],
           temperature: float, vocab_size: int) -> VerifyResult:
    """Score the drafted tokens against the target in a single extend.

    Choreography step 2: ``missing = seq[model.cache_len:]`` (always >= 1 -- at
    minimum the last committed token). We extend the target over
    ``missing + draft_tokens`` with ``logits="all"`` and keep the LAST K+1 rows.

    Row alignment (the classic off-by-one): the row emitted at the position of
    the last committed token predicts d_1. So among the K+1 kept rows, row i
    (0-based) predicts draft token i+1 for i < K, and row K is the bonus
    distribution (the position immediately after the last draft token).

    Args:
        model: target SpecModel; its cache holds a prefix of ``seq`` on entry.
        seq: prompt + committed generated ids.
        draft_tokens: the K tokens proposed by the draft.
        temperature: temperature applied per row via logits_to_probs.
        vocab_size: shared sampling width; every row is sliced to this first.

    Returns:
        VerifyResult(probs) with probs shape (K+1, vocab_size) CPU float32,
        post-temperature.
    """
    K = len(draft_tokens)
    assert K >= 1, "verify requires at least one draft token"

    missing = seq[model.cache_len:]
    assert missing, "target cache holds the whole seq; no committed token to align on"

    fed: List[int] = list(missing) + list(draft_tokens)
    rows = model.extend(fed, logits="all")  # (len(fed), V) CPU f32
    last = rows[-(K + 1):, :vocab_size]     # (K+1, vocab_size)
    probs = logits_to_probs(last, temperature)  # temperature-scale each row
    return VerifyResult(probs=probs.to(torch.float32))
