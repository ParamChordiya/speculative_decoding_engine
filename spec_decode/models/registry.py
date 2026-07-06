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
# NB: this file is sharded on the Hub (>4GB); llama.cpp loads the whole model
# from the first shard as long as every shard sits in the same directory
# (hf_hub_download puts them in the same snapshot dir).
TARGET_GGUF_7B = ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")
TARGET_GGUF_7B_EXTRA_SHARDS = ("qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",)
TARGET_HF_3B = "Qwen/Qwen2.5-3B-Instruct"

# --- Colab (CUDA) headline pair ids -----------------------------------------
COLAB_DRAFT_HF = "meta-llama/Llama-3.2-1B-Instruct"
COLAB_TARGET_BNB = "meta-llama/Llama-3.1-8B-Instruct"

# Ungated alternative (gated Llama repos require an accepted license on the HF
# account running the Colab notebook; Qwen is open and needs no gating).
COLAB_DRAFT_HF_ALT = "Qwen/Qwen2.5-1.5B-Instruct"
COLAB_TARGET_HF_ALT_BNB = "Qwen/Qwen2.5-7B-Instruct"

_CONFIGS = ("primary", "all_gguf", "hf_only", "stretch_7b", "mixed", "mixed_3b")


def load_pair(config: str = "primary") -> interfaces.ModelPair:
    """Build one of the standard local model pairs.

    - "primary":  HF fp16 draft (auto device) + GGUF q4_k_m target (llama.cpp)
    - "all_gguf": GGUF q8_0 draft + GGUF q4_k_m target (both llama.cpp); the
                  tokenizer is still the HF tokenizer from DRAFT_HF.
    - "hf_only":  HF fp16 draft + HF fp16 target (fallback if llama-cpp-python
                  is unavailable).
    - "stretch_7b": GGUF q8_0 draft + GGUF q4_k_m 7B target. NOTE: measured on
                  M-series Metal, llama.cpp verify cost scales ~linearly for
                  batch 2..7 (mat-vec kernels re-read all weights per position),
                  so this config cannot show speedup locally; kept as the
                  measurement that documents that finding.
    - "mixed":    GGUF q8_0 draft (llama.cpp, ~9ms/step) + HF fp16 1.5B target
                  on MPS, whose batched verify is parallel-efficient
                  (batch-5 extend = 1.29x batch-1). The local speedup config.
    - "mixed_3b": same draft + HF fp16 3B target (bigger latency asymmetry).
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
        from huggingface_hub import hf_hub_download
        for shard in TARGET_GGUF_7B_EXTRA_SHARDS:
            hf_hub_download(TARGET_GGUF_7B[0], shard)
        draft = QuantizedModel.from_gguf(*DRAFT_GGUF)
        target = QuantizedModel.from_gguf(*TARGET_GGUF_7B)
    elif config == "mixed":
        draft = QuantizedModel.from_gguf(*DRAFT_GGUF)
        target = HFModel.from_pretrained(TARGET_HF_FALLBACK)
    elif config == "mixed_3b":
        draft = QuantizedModel.from_gguf(*DRAFT_GGUF)
        target = HFModel.from_pretrained(TARGET_HF_3B)
    else:  # hf_only
        draft = HFModel.from_pretrained(DRAFT_HF)
        target = HFModel.from_pretrained(TARGET_HF_FALLBACK)

    return build_pair(draft, target, tokenizer)
