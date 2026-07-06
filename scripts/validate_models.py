#!/usr/bin/env python
"""Block 1 validation checkpoint.

Loads the primary model pair (HF fp16 draft + GGUF q4_k_m target), runs one
prompt through BOTH models' stateless `forward()`, asserts finite logits of
shape (1, S, V), and prints the top-5 next-token predictions from each model
plus the shared vocab_size and each model's device/backend.

Usage: .venv/bin/python scripts/validate_models.py
Exit 0 on success, nonzero with a clear message on failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Run correctly as a plain script even when the editable-install .pth is
# unavailable (see PLAN.md decision 9: macOS UF_HIDDEN on .pth files).
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

PROMPT = "The capital of France is"


def _top5(logits_row: torch.Tensor, tokenizer, vocab_size: int):
    probs = torch.softmax(logits_row[:vocab_size].float(), dim=-1)
    top_probs, top_ids = torch.topk(probs, 5)
    out = []
    for tid, p in zip(top_ids.tolist(), top_probs.tolist()):
        text = tokenizer.decode([tid])
        out.append((tid, text, p))
    return out


def main() -> int:
    try:
        from spec_decode.models import registry
    except Exception as e:
        print(f"FAIL: could not import spec_decode.models.registry: {e!r}")
        return 1

    print("Loading primary pair (HF fp16 draft + GGUF q4_k_m target)...")
    try:
        pair = registry.load_pair("primary")
    except Exception as e:
        print(f"FAIL: could not load the primary model pair: {e!r}")
        return 1

    tokenizer = pair.tokenizer
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    seq_len = ids.shape[-1]
    print(f"Prompt: {PROMPT!r}  ({seq_len} tokens)\n")

    for role, model in (("draft", pair.draft), ("target", pair.target)):
        try:
            logits = model.forward(ids)
        except Exception as e:
            print(f"FAIL: {role} ({model.name}) forward() raised: {e!r}")
            return 1

        if logits.shape != (1, seq_len, model.vocab_size):
            print(
                f"FAIL: {role} forward() returned shape {tuple(logits.shape)}, "
                f"expected (1, {seq_len}, {model.vocab_size})"
            )
            return 1
        if logits.dtype != torch.float32:
            print(f"FAIL: {role} forward() returned dtype {logits.dtype}, expected float32")
            return 1
        if not torch.isfinite(logits).all():
            print(f"FAIL: {role} forward() produced non-finite logits")
            return 1

        print(
            f"{role.upper()}: {model.name}\n"
            f"  backend={type(model).__name__}  device={model.device}  "
            f"vocab_size={model.vocab_size}"
        )
        for rank, (tid, text, p) in enumerate(_top5(logits[0, -1], tokenizer, pair.vocab_size), 1):
            print(f"    #{rank}  id={tid:<8d} text={text!r:<20} prob={p:.4f}")
        print()

    print(f"Shared vocab_size (min of draft/target widths): {pair.vocab_size}")
    print("OK: validate_models checkpoint passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
