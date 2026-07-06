"""Block 3: distribution-preserving rejection sampling for speculative decoding.

All sampling math runs on CPU in float32 (interfaces.py convention 1). Randomness
flows through an explicit ``torch.Generator`` (CPU) so runs reproduce across
CUDA / MPS / CPU. Public functions here match the FROZEN signatures documented in
``interfaces.py`` (``spec_decode/core/sampling.py`` section).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from interfaces import SAMPLING_DEVICE, SAMPLING_DTYPE


def _as_sampling_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` as a contiguous CPU float32 tensor (a copy if conversion needed)."""
    return t.to(device=SAMPLING_DEVICE, dtype=SAMPLING_DTYPE)


def logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convert logits to a probability distribution over the last dim.

    Args:
        logits: (V,) or (..., V) tensor, any dtype/device.
        temperature: > 0 -> softmax(logits / T); == 0 -> exact one-hot at argmax.

    Returns:
        CPU float32 tensor with the same shape as ``logits``; rows sum to 1
        (exactly one-hot when ``temperature == 0``).
    """
    x = _as_sampling_tensor(logits)

    if temperature == 0:
        # Exact greedy: one-hot at the (first) argmax along the last dim.
        idx = x.argmax(dim=-1, keepdim=True)
        probs = torch.zeros_like(x)
        probs.scatter_(-1, idx, 1.0)
        return probs

    # T > 0: numerically stable softmax (subtract the per-row max before exp).
    scaled = x / temperature
    scaled = scaled - scaled.amax(dim=-1, keepdim=True)
    exp = torch.exp(scaled)
    return exp / exp.sum(dim=-1, keepdim=True)


def sample_from_probs(probs: torch.Tensor,
                      generator: Optional[torch.Generator]) -> int:
    """Draw a single token id from a categorical distribution via multinomial.

    Args:
        probs: (V,) tensor. Tiny negatives from fp error are clamped to 0 and the
            vector is renormalized before sampling.
        generator: CPU ``torch.Generator`` for reproducibility (None -> default RNG).

    Returns:
        Sampled token id (int).

    Raises:
        ValueError: if ``probs`` contains NaN/inf, or has zero total mass.
    """
    p = _as_sampling_tensor(probs)

    if not torch.isfinite(p).all():
        raise ValueError("sample_from_probs: probs contains NaN or inf")

    # Clamp fp-noise negatives to 0, then renormalize.
    p = p.clamp_min(0.0)
    total = p.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise ValueError("sample_from_probs: probs sum to zero; nothing to sample")
    p = p / total

    idx = torch.multinomial(p, num_samples=1, generator=generator)
    return int(idx.item())


def compute_adjusted_distribution(target_probs: torch.Tensor,
                                  draft_probs: torch.Tensor) -> torch.Tensor:
    """Residual distribution used to resample after a rejection.

    Computes ``normalize(clamp(target - draft, min=0))``. If the residual has zero
    total mass (a measure-zero event given a rejection occurred, but reachable via
    fp edge cases / identical distributions) it falls back to ``target_probs``.

    Args:
        target_probs: (V,) target distribution p.
        draft_probs:  (V,) draft distribution q.

    Returns:
        CPU float32 (V,) distribution summing to 1.
    """
    p = _as_sampling_tensor(target_probs)
    q = _as_sampling_tensor(draft_probs)

    residual = (p - q).clamp_min(0.0)
    total = residual.sum()
    if float(total) <= 0.0:
        # Degenerate residual (e.g. p == q): fall back to the target distribution.
        return p
    return residual / total


def rejection_sample(draft_probs: torch.Tensor,
                     target_probs: torch.Tensor,
                     draft_token: int,
                     temperature: float,
                     generator: Optional[torch.Generator] = None,
                     ) -> Tuple[bool, Optional[int]]:
    """Accept-or-resample a single drafted token, preserving the target marginal.

    ``draft_probs`` (q) and ``target_probs`` (p) are ALREADY temperature-scaled
    probability vectors (produced by :func:`logits_to_probs`). ``temperature`` here
    only selects the greedy special case.

    Args:
        draft_probs: (V,) draft distribution q the token was sampled from.
        target_probs: (V,) target distribution p to preserve.
        draft_token: the drafted token id being verified.
        temperature: 0 -> greedy rule; > 0 -> stochastic accept rule.
        generator: CPU ``torch.Generator`` (None -> default RNG). Not consumed on
            the greedy path.

    Returns:
        ``(accepted, resampled)``. On accept: ``(True, None)``. On reject:
        ``(False, token)`` where ``token`` is drawn from the adjusted distribution
        (or is ``argmax(target)`` in the greedy case).
    """
    p = _as_sampling_tensor(target_probs)
    q = _as_sampling_tensor(draft_probs)

    if temperature == 0:
        # Greedy: accept iff the target's argmax matches the drafted token.
        # No RNG is consumed.
        argmax_tok = int(p.argmax().item())
        if argmax_tok == draft_token:
            return True, None
        return False, argmax_tok

    # Stochastic speculative-sampling accept rule (all comparisons in float32).
    p_tok = p[draft_token]
    q_tok = q[draft_token]
    r = torch.rand((), generator=generator, dtype=SAMPLING_DTYPE)

    if float(q_tok) <= 0.0:
        # q == 0: never divide. p > 0 -> accept unconditionally; p == 0 -> reject.
        accepted = float(p_tok) > 0.0
    else:
        ratio = torch.minimum(torch.ones((), dtype=SAMPLING_DTYPE), p_tok / q_tok)
        accepted = bool((r < ratio).item())

    if accepted:
        return True, None

    adjusted = compute_adjusted_distribution(p, q)
    resampled = sample_from_probs(adjusted, generator)
    return False, resampled
