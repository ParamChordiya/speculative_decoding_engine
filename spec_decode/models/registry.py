"""Repo-id registry + loader helpers for the model pairs used across this project.

Weights resolve through huggingface_hub (cache-hit fast); never assume a local
path exists (CLAUDE.md convention).
"""
from __future__ import annotations

import interfaces
from spec_decode.models.hf_model import HFModel
from spec_decode.models.pair import build_pair
from spec_decode.models.quantized_model import QuantizedModel

# --- Local (Mac) pair ids ---------------------------------------------------
DRAFT_HF = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_GGUF = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
DRAFT_GGUF = ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf")
TARGET_HF_FALLBACK = "Qwen/Qwen2.5-1.5B-Instruct"
# Stretch target for the local speedup headline: a 7B target is ~5x slower per
# token than the 1.5B one, giving the draft/target latency asymmetry that
# speculative decoding needs (with the 1.5B target, even a GGUF draft barely
# pays for itself; see PLAN.md "What ran where").
TARGET_GGUF_7B = ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m.gguf")

# --- Colab (CUDA) headline pair ids -----------------------------------------
COLAB_DRAFT_HF = "meta-llama/Llama-3.2-1B-Instruct"
COLAB_TARGET_BNB = "meta-llama/Llama-3.1-8B-Instruct"

# Ungated alternative (gated Llama repos require an accepted license on the HF
# account running the Colab notebook; Qwen is open and needs no gating).
COLAB_DRAFT_HF_ALT = "Qwen/Qwen2.5-1.5B-Instruct"
COLAB_TARGET_HF_ALT_BNB = "Qwen/Qwen2.5-7B-Instruct"

_CONFIGS = ("primary", "all_gguf", "hf_only", "stretch_7b")


def load_pair(config: str = "primary") -> interfaces.ModelPair:
    """Build one of the standard local model pairs.

    - "primary":  HF fp16 draft (auto device) + GGUF q4_k_m target (llama.cpp)
    - "all_gguf": GGUF q8_0 draft + GGUF q4_k_m target (both llama.cpp); the
                  tokenizer is still the HF tokenizer from DRAFT_HF.
    - "hf_only":  HF fp16 draft + HF fp16 target (fallback if llama-cpp-python
                  is unavailable).
    - "stretch_7b": GGUF q8_0 draft + GGUF q4_k_m 7B target (the local speedup
                  headline: real draft/target latency asymmetry).
    """
    if config not in _CONFIGS:
        raise ValueError(f"Unknown config {config!r}; expected one of {_CONFIGS}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DRAFT_HF)

    if config == "primary":
        draft = HFModel.from_pretrained(DRAFT_HF)
        target = QuantizedModel.from_gguf(*TARGET_GGUF)
    elif config == "all_gguf":
        draft = QuantizedModel.from_gguf(*DRAFT_GGUF)
        target = QuantizedModel.from_gguf(*TARGET_GGUF)
    elif config == "stretch_7b":
        draft = QuantizedModel.from_gguf(*DRAFT_GGUF)
        target = QuantizedModel.from_gguf(*TARGET_GGUF_7B)
    else:  # hf_only
        draft = HFModel.from_pretrained(DRAFT_HF)
        target = HFModel.from_pretrained(TARGET_HF_FALLBACK)

    return build_pair(draft, target, tokenizer)
