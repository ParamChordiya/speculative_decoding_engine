"""Shared helpers for SpecModel implementations (HFModel, QuantizedModel).

Nothing here is abstract or imported by interfaces.py; it's plumbing shared by
the concrete backends in this package.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch


class GenerateTokenMixin:
    """Provides the default stateless `generate_token`.

    forward() -> last-position logits -> probs (temperature-scaled) -> sample.
    Subclasses must implement `forward(input_ids) -> (1, S, V) CPU float32`.

    Sampling helpers live in spec_decode.core.sampling, which is developed in
    parallel by another block — imported lazily so this module (and anything
    that merely constructs a model) never fails to import if that module is
    momentarily missing or mid-edit.
    """

    def generate_token(self, input_ids: torch.Tensor, temperature: float,
                        generator: Optional[torch.Generator] = None):
        from spec_decode.core.sampling import logits_to_probs, sample_from_probs

        logits = self.forward(input_ids)  # (1, S, V) CPU float32
        last_logits = logits[0, -1]  # (V,)
        probs = logits_to_probs(last_logits, temperature)
        token_id = sample_from_probs(probs, generator)
        return token_id, probs


def resolve_stop_token_ids(model, tokenizer=None) -> Tuple[int, set]:
    """Derive (eos_token_id, stop_token_ids) from a HF model's generation_config.

    `eos_token_id` on generation_config may be an int, a list, or None across
    transformers versions. Folds in tokenizer.eos_token_id too, since some
    checkpoints only set one or the other.
    """
    stop_ids: set = set()
    primary: Optional[int] = None

    gen_cfg = getattr(model, "generation_config", None)
    eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if eos is not None:
        if isinstance(eos, Iterable) and not isinstance(eos, (int, str)):
            eos_list = [int(e) for e in eos]
        else:
            eos_list = [int(eos)]
        if eos_list:
            primary = eos_list[0]
            stop_ids.update(eos_list)

    if tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            stop_ids.add(int(tok_eos))
            if primary is None:
                primary = int(tok_eos)

    if primary is None:
        # Fall back to the model config's eos_token_id if present, else 0.
        cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", None)
        if isinstance(cfg_eos, Iterable) and not isinstance(cfg_eos, (int, str)):
            cfg_eos = next(iter(cfg_eos), None)
        primary = int(cfg_eos) if cfg_eos is not None else 0
        stop_ids.add(primary)

    return primary, stop_ids


def infer_vocab_size(model) -> int:
    """Width of the logits the model actually returns (incl. any lm_head padding)."""
    lm_head = getattr(model, "get_output_embeddings", None)
    if callable(lm_head):
        head = model.get_output_embeddings()
        if head is not None and hasattr(head, "out_features"):
            return int(head.out_features)
    return int(model.config.vocab_size)
