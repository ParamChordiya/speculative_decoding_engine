"""build_pair(): deep tokenizer/vocab validation across backends (convention 2 & 3)."""
from __future__ import annotations

import interfaces
from spec_decode.models.quantized_model import QuantizedModel

# Unicode-rich probe for id<->text round-trip checks between a HF tokenizer and
# a llama.cpp GGUF vocab. Exercises multi-byte UTF-8, accents, CJK, and emoji.
PROBE_STRING = "Hello, world! héllo wörld — 你好, 世界! 🚀 café naïve"


def build_pair(draft: interfaces.SpecModel, target: interfaces.SpecModel, tokenizer) -> interfaces.ModelPair:
    """Validate draft/target share a vocabulary, then build the ModelPair.

    (a) HF <-> HF: both models' own tokenizers (if they expose one) must have
        identical vocab dicts.
    (b) HF <-> GGUF: both backends' vocab_size must be >= len(tokenizer)
        (padding-only difference allowed), and an id->text round-trip through
        llama.cpp's detokenize() must match the HF tokenizer's decoding.
    (c) shared vocab_size = min(draft.vocab_size, target.vocab_size) -- computed
        by ModelPair.__post_init__, which also asserts len(tokenizer) <= it.
    """
    _validate_tokenizers(draft, target, tokenizer)
    return interfaces.ModelPair(draft=draft, target=target, tokenizer=tokenizer)


def _validate_tokenizers(draft: interfaces.SpecModel, target: interfaces.SpecModel, tokenizer) -> None:
    draft_tok = getattr(draft, "tokenizer", None)
    target_tok = getattr(target, "tokenizer", None)

    if draft_tok is not None and target_tok is not None:
        if draft_tok.get_vocab() != target_tok.get_vocab():
            raise ValueError(
                f"draft ({draft.name}) and target ({target.name}) wrap HF "
                "tokenizers with different vocab dicts. Draft and target MUST "
                "use identical tokenizers (interfaces.py convention 2)."
            )
        return

    gguf_models = [m for m in (draft, target) if isinstance(m, QuantizedModel)]
    if not gguf_models:
        # Neither side exposes a comparable tokenizer; nothing more to check.
        return

    for model in (draft, target):
        if model.vocab_size < len(tokenizer):
            raise ValueError(
                f"{model.name} reports vocab_size={model.vocab_size}, smaller "
                f"than the shared tokenizer's {len(tokenizer)} tokens. This "
                "backend does not share the tokenizer's vocabulary."
            )

    for gguf_model in gguf_models:
        _check_roundtrip(gguf_model, tokenizer)


def _check_roundtrip(gguf_model: QuantizedModel, tokenizer) -> None:
    ids = tokenizer.encode(PROBE_STRING, add_special_tokens=False)
    try:
        raw = gguf_model.llama.detokenize(ids)
    except Exception as e:
        raise ValueError(
            f"{gguf_model.name}: llama.cpp detokenize() failed on ids produced "
            f"by the shared HF tokenizer ({e!r}). The GGUF vocab likely does "
            "not match the tokenizer."
        ) from e

    decoded = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    if decoded != PROBE_STRING:
        raise ValueError(
            f"Tokenizer round-trip mismatch for {gguf_model.name}: HF tokenizer "
            f"encodes {PROBE_STRING!r} -> ids -> llama.cpp detokenizes to "
            f"{decoded!r}. Draft and target do not share an identical vocabulary."
        )
