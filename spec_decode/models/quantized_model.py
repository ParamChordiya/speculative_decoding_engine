"""QuantizedModel: SpecModel backed by llama-cpp-python (GGUF weights).

Fed HF-tokenizer token ids directly (convention 2) -- never calls llama.cpp's
own tokenizer in the decode path. `logits_all=True` is mandatory: rejection
sampling needs full-vocab logits at every drafted position, not just the
final one.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch

from interfaces import SpecModel
from spec_decode.device import get_device
from spec_decode.models.base import GenerateTokenMixin


def _flatten_ids(input_ids: torch.Tensor) -> List[int]:
    if input_ids.dim() == 2:
        input_ids = input_ids[0]
    return [int(x) for x in input_ids.tolist()]


def _remove_kv_from(llama, start: int) -> Optional[str]:
    """Explicitly drop KV cache entries at position >= start.

    llama-cpp-python has renamed this a few times across versions; try the
    known names and report which one worked (or None if none exist -- in
    which case we still trust `n_tokens` bookkeeping, since llama.cpp masks
    attention by absolute position, but memory/slot reuse is not reclaimed).
    """
    ctx = getattr(llama, "_ctx", None)
    candidates = []
    if ctx is not None:
        candidates.append((ctx, "kv_cache_seq_rm"))
        candidates.append((ctx, "kv_self_seq_rm"))
    candidates.append((llama, "kv_cache_seq_rm"))
    candidates.append((llama, "_kv_cache_seq_rm"))

    for obj, attr in candidates:
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                fn(-1, start, -1)
                return attr
            except Exception:
                continue
    return None


class QuantizedModel(GenerateTokenMixin, SpecModel):
    """SpecModel wrapping a llama_cpp.Llama instance loaded from a GGUF file."""

    def __init__(self, llama, name: Optional[str] = None, device: Optional[str] = None):
        self.llama = llama
        self._name = name or getattr(llama, "model_path", None) or "gguf-model"
        self._device = device or "cpu"
        self._token_history: List[int] = []
        self._kv_remove_api: Optional[str] = None

    @classmethod
    def from_gguf(cls, repo_id: str, filename: str, n_ctx: int = 1024,
                  n_gpu_layers: int = -1, verbose: bool = False) -> "QuantizedModel":
        from huggingface_hub import hf_hub_download
        import llama_cpp

        model_path = hf_hub_download(repo_id, filename)
        llama = llama_cpp.Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            verbose=verbose,
        )
        device = "cpu" if n_gpu_layers == 0 else get_device()
        name = f"{repo_id}/{filename}[gguf/ngl={n_gpu_layers}]"
        model = cls(llama, name=name, device=device)
        # Warm the KV-removal API probe so failures surface early, not mid-decode.
        model._kv_remove_api = _remove_kv_from(llama, 0)
        return model

    @classmethod
    def from_bnb(cls, repo_id: str):
        """See spec_decode.models.hf_model.HFModel.from_bnb (bnb returns an HFModel,
        not a QuantizedModel -- llama.cpp GGUF and bitsandbytes are separate
        quantization paths). Kept as a pointer here to avoid a surprising import.
        """
        from spec_decode.models.hf_model import HFModel
        return HFModel.from_bnb(repo_id)

    # --- properties -----------------------------------------------------
    @property
    def device(self) -> str:
        return self._device

    @property
    def vocab_size(self) -> int:
        return int(self.llama.n_vocab())

    @property
    def eos_token_id(self) -> int:
        return int(self.llama.token_eos())

    @property
    def name(self) -> str:
        return self._name

    # --- stateless --------------------------------------------------------
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Fresh evaluation of `input_ids`, no cache side effects.

        llama.cpp has no side-channel "stateless" eval, so this snapshots the
        full context (save_state), does a throwaway reset+eval to read logits,
        then restores the snapshot byte-for-bit (load_state). Falls back to
        re-evaluating the tracked token history if save_state/load_state is
        unavailable in the installed llama-cpp-python version.
        """
        seq = _flatten_ids(input_ids)
        prior_history = list(self._token_history)

        saved_state = None
        try:
            saved_state = self.llama.save_state()
        except Exception:
            saved_state = None

        self.llama.reset()
        _remove_kv_from(self.llama, 0)
        self.llama.eval(seq)
        rows = np.array(self.llama.scores[: self.llama.n_tokens], copy=True)

        if saved_state is not None:
            self.llama.load_state(saved_state)
        else:
            self.llama.reset()
            _remove_kv_from(self.llama, 0)
            if prior_history:
                self.llama.eval(prior_history)
        self._token_history = prior_history

        return torch.from_numpy(rows).to(torch.float32).unsqueeze(0)

    # --- stateful incremental ----------------------------------------------
    def reset_cache(self) -> None:
        self.llama.reset()
        _remove_kv_from(self.llama, 0)
        self._token_history = []

    @property
    def cache_len(self) -> int:
        return int(self.llama.n_tokens)

    def extend(self, token_ids: Sequence[int], logits: str = "all") -> torch.Tensor:
        if logits not in ("all", "last"):
            raise ValueError(f"logits must be 'all' or 'last', got {logits!r}")
        token_ids = [int(t) for t in token_ids]
        if not token_ids:
            raise ValueError("extend() requires at least one token id")

        start = self.llama.n_tokens
        self.llama.eval(token_ids)
        end = self.llama.n_tokens
        rows = np.array(self.llama.scores[start:end], copy=True)
        self._token_history.extend(token_ids)

        result = torch.from_numpy(rows).to(torch.float32)
        if logits == "last":
            return result[-1:]
        return result

    def truncate_cache(self, new_len: int) -> None:
        if new_len >= self.cache_len:
            return
        self._kv_remove_api = _remove_kv_from(self.llama, new_len) or self._kv_remove_api
        self.llama.n_tokens = new_len
        self._token_history = self._token_history[:new_len]
