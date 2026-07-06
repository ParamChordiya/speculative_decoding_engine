"""HFModel: SpecModel backed by a `transformers` causal LM (fp16/fp32, HF cache)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from interfaces import SpecModel
from spec_decode.device import get_device, get_dtype, synchronize as device_synchronize
from spec_decode.models.base import GenerateTokenMixin, infer_vocab_size, resolve_stop_token_ids


def _infer_model_device(model) -> str:
    try:
        dev_type = next(model.parameters()).device.type
    except StopIteration:
        dev_type = "cpu"
    if dev_type not in ("cuda", "mps", "cpu"):
        dev_type = "cpu"
    return dev_type


def _dtype_tag(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}.get(
        dtype, str(dtype).replace("torch.", "")
    )


def _cache_seq_len(cache) -> int:
    """Robustly read a transformers Cache's current sequence length.

    Prefers the raw key tensor shape over `get_seq_length()`/`_seen_tokens`
    bookkeeping since those can lag behind a manual crop on some versions;
    tries both the legacy `key_cache` list API and the newer `layers` API.
    """
    if cache is None:
        return 0

    key_cache = getattr(cache, "key_cache", None)
    if key_cache:
        first = key_cache[0]
        if first is not None and first.numel() > 0:
            return int(first.shape[-2])
        return 0

    layers = getattr(cache, "layers", None)
    if layers:
        first_layer = layers[0]
        keys = getattr(first_layer, "keys", None)
        if keys is not None and keys.numel() > 0:
            return int(keys.shape[-2])
        return 0

    get_len = getattr(cache, "get_seq_length", None)
    if callable(get_len):
        try:
            return int(get_len())
        except Exception:
            return 0
    return 0


def _crop_cache(cache, new_len: int) -> None:
    """Roll a transformers Cache back to its first `new_len` tokens in place."""
    crop = getattr(cache, "crop", None)
    if callable(crop):
        crop(new_len)
        return

    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for i in range(len(key_cache)):
            if key_cache[i] is not None:
                key_cache[i] = key_cache[i][..., :new_len, :]
            if value_cache[i] is not None:
                value_cache[i] = value_cache[i][..., :new_len, :]
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = new_len
        return

    layers = getattr(cache, "layers", None)
    if layers:
        for layer in layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[..., :new_len, :]
            if getattr(layer, "values", None) is not None:
                layer.values = layer.values[..., :new_len, :]
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = new_len
        return

    raise RuntimeError(
        f"Don't know how to crop cache of type {type(cache).__name__}: no "
        "crop()/key_cache/layers attribute found. Update HFModel._crop_cache "
        "for this transformers version."
    )


class HFModel(GenerateTokenMixin, SpecModel):
    """SpecModel wrapping a `transformers` AutoModelForCausalLM.

    Two construction paths:
      - HFModel(model, tokenizer, name=...)      direct injection (tests)
      - HFModel.from_pretrained(repo_id, ...)    loads weights from the HF Hub
    """

    def __init__(self, model, tokenizer=None, name: Optional[str] = None,
                 device: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

        self._device = device or _infer_model_device(model)
        self._name = name or getattr(model, "name_or_path", None) or model.__class__.__name__
        self._vocab_size = infer_vocab_size(model)
        self._eos_token_id, self._stop_token_ids = resolve_stop_token_ids(model, tokenizer)

        from transformers import DynamicCache
        self._DynamicCache = DynamicCache
        self._cache = DynamicCache()

    @classmethod
    def from_pretrained(cls, repo_id: str, device: Optional[str] = None,
                         dtype: Optional[torch.dtype] = None,
                         quantization_config=None) -> "HFModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or get_device()
        dtype = dtype or get_dtype(device)
        tokenizer = AutoTokenizer.from_pretrained(repo_id)

        load_kwargs = dict(dtype=dtype)
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
            load_kwargs["device_map"] = "auto"
        try:
            model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
        except TypeError:
            # Older transformers (<4.56ish) use `torch_dtype` instead of `dtype`.
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
        model.eval()
        if quantization_config is None:
            model = model.to(device)

        tag = "bnb4bit" if quantization_config is not None else _dtype_tag(dtype)
        name = f"{repo_id}[{tag}/{device}]"
        return cls(model, tokenizer, name=name, device=device)

    @classmethod
    def from_bnb(cls, repo_id: str) -> "HFModel":
        """4-bit bitsandbytes load for CUDA machines (Colab headline target).

        Untestable on this (non-CUDA) machine; kept intentionally simple.
        """
        device = get_device()
        if device != "cuda":
            raise RuntimeError(
                f"HFModel.from_bnb requires CUDA for bitsandbytes 4-bit; detected "
                f"device={device!r}. This path is for the CUDA/Colab headline run only."
            )
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as e:
            raise RuntimeError(
                "transformers.BitsAndBytesConfig unavailable; install bitsandbytes "
                "+ a recent transformers to use HFModel.from_bnb."
            ) from e

        quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        return cls.from_pretrained(repo_id, device=device, dtype=torch.float16,
                                    quantization_config=quant_config)

    # --- properties ---------------------------------------------------------
    @property
    def device(self) -> str:
        return self._device

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    @property
    def stop_token_ids(self) -> set:
        return set(self._stop_token_ids)

    @property
    def name(self) -> str:
        return self._name

    # --- stateless -----------------------------------------------------------
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Fresh pass, no cache side effects. -> (1, S, V) CPU float32."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(self._device)
        attention_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
        return outputs.logits.to("cpu", dtype=torch.float32)

    # --- stateful incremental ------------------------------------------------
    def reset_cache(self) -> None:
        self._cache = self._DynamicCache()

    @property
    def cache_len(self) -> int:
        return _cache_seq_len(self._cache)

    def extend(self, token_ids: Sequence[int], logits: str = "all") -> torch.Tensor:
        if logits not in ("all", "last"):
            raise ValueError(f"logits must be 'all' or 'last', got {logits!r}")
        token_ids = list(token_ids)
        if not token_ids:
            raise ValueError("extend() requires at least one token id")

        past_len = self.cache_len
        total_len = past_len + len(token_ids)
        new_ids = torch.tensor([token_ids], dtype=torch.long, device=self._device)
        attention_mask = torch.ones((1, total_len), dtype=torch.long, device=self._device)
        cache_position = torch.arange(past_len, total_len, device=self._device)

        kwargs = dict(
            input_ids=new_ids,
            attention_mask=attention_mask,
            past_key_values=self._cache,
            use_cache=True,
            cache_position=cache_position,
            return_dict=True,
        )
        with torch.inference_mode():
            try:
                outputs = self.model(**kwargs)
            except TypeError:
                # Older transformers: top-level forward doesn't accept cache_position.
                kwargs.pop("cache_position")
                outputs = self.model(**kwargs)

        self._cache = outputs.past_key_values
        row_logits = outputs.logits[0].to("cpu", dtype=torch.float32)  # (S_new, V)

        if logits == "last":
            return row_logits[-1:]
        return row_logits

    def truncate_cache(self, new_len: int) -> None:
        if new_len >= self.cache_len:
            return
        _crop_cache(self._cache, new_len)

    # --- misc ------------------------------------------------------------
    def synchronize(self) -> None:
        device_synchronize(self._device)
