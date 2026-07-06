"""Block 2, choreography step 1: draft K tokens autoregressively.

Implements the FROZEN ``draft_n_tokens`` signature from ``interfaces.py``. The
draft model is advanced over the uncached suffix of ``seq`` to obtain the q_1
basis, then K autoregressive extend-one steps sample d_1..d_K. All sampling math
runs on CPU in float32 through an explicit generator (convention 1).
"""
from __future__ import annotations

from typing import List, Optional

import torch

from interfaces import DraftResult, SpecModel
from spec_decode.core.sampling import logits_to_probs, sample_from_probs


def draft_n_tokens(model: SpecModel, seq: List[int], K: int, temperature: float,
                   generator: Optional[torch.Generator], vocab_size: int) -> DraftResult:
    """Draft K tokens from ``model`` continuing ``seq``.

    Choreography step 1: extend the draft with ``missing = seq[model.cache_len:]``
    (>= 1 token) using ``logits="last"`` to get the q_1 basis, then K-1 further
    single-token extends. Each of the K steps slices the returned logits row to
    ``[:vocab_size]``, converts to probs at ``temperature``, and samples one token.

    The draft evaluates d_1..d_{K-1} (feeding each sampled token back) but NOT
    d_K: d_K is sampled from the last extend's row without being fed back into
    the model.

    Args:
        model: draft SpecModel; its cache holds a prefix of ``seq`` on entry.
        seq: prompt + committed generated ids.
        K: number of tokens to draft (>= 1).
        temperature: 0 -> greedy argmax (consumes no RNG); > 0 -> sample.
        generator: CPU torch.Generator for reproducibility (None -> default RNG).
        vocab_size: shared sampling width; every logits row is sliced to this.

    Returns:
        DraftResult(tokens, probs) where tokens is a length-K list of ints and
        probs is a (K, vocab_size) CPU float32 tensor of the post-temperature
        draft distributions q_1..q_K.
    """
    assert K >= 1, "draft_n_tokens requires K >= 1"

    missing = seq[model.cache_len:]
    assert missing, "draft cache holds the whole seq; nothing to condition on"

    tokens: List[int] = []
    prob_rows: List[torch.Tensor] = []

    # Step 1: advance over the uncached suffix -> q_1 basis (last row only).
    row = model.extend(missing, logits="last")[0, :vocab_size]
    for j in range(K):
        probs = logits_to_probs(row, temperature)  # (vocab_size,) CPU f32
        if temperature == 0:
            # Greedy determinism: take argmax directly, consume no RNG.
            tok = int(probs.argmax().item())
        else:
            tok = sample_from_probs(probs, generator)
        tokens.append(tok)
        prob_rows.append(probs)
        if j < K - 1:
            # Feed d_j back to obtain q_{j+1}; d_K is never fed back.
            row = model.extend([tok], logits="last")[0, :vocab_size]

    probs_tensor = torch.stack(prob_rows, dim=0).to(torch.float32)  # (K, vocab_size)
    return DraftResult(tokens=tokens, probs=probs_tensor)
