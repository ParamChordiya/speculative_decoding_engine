"""Block 1 tests: SpecModel implementations.

No-weights tests (always run, CPU-only): a tiny random Qwen2ForCausalLM
exercises HFModel's stateful KV-cache contract (extend/forward/truncate_cache
consistency -- interfaces.py's KV-consistency contract).

Slow tests (`-m slow`, need real GGUF weights + llama-cpp-python): the same
battery for QuantizedModel.from_gguf, plus a build_pair() check on the real
primary pair.
"""
from __future__ import annotations

import pytest
import torch

from spec_decode.models.hf_model import HFModel

VOCAB = 128


def _build_tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model


@pytest.fixture
def hf_model():
    model = _build_tiny_model()
    return HFModel(model, tokenizer=None, name="tiny-qwen2-test")


def _rand_ids(n: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (n,), generator=g).tolist()


def _forward_last_rows(model: HFModel, seq, n_last: int) -> torch.Tensor:
    fwd = model.forward(torch.tensor([seq], dtype=torch.long))
    assert fwd.shape == (1, len(seq), model.vocab_size)
    return fwd[0, -n_last:]


# --------------------------------------------------------------------------
# No-weights tests (tiny random model, CPU)
# --------------------------------------------------------------------------
def test_extend_vs_forward_consistency(hf_model):
    seq = _rand_ids(6, seed=1)
    rows = hf_model.extend(seq, logits="all")
    fwd_rows = _forward_last_rows(hf_model, seq, n_last=6)

    assert rows.shape == (6, hf_model.vocab_size)
    assert rows.dtype == torch.float32
    assert torch.allclose(rows, fwd_rows, atol=1e-4)


def test_incremental_consistency(hf_model):
    a, b, c = _rand_ids(3, seed=2), _rand_ids(2, seed=3), _rand_ids(4, seed=4)
    hf_model.extend(a)
    hf_model.extend(b)
    rows_c = hf_model.extend(c)

    full = a + b + c
    fwd_rows = _forward_last_rows(hf_model, full, n_last=len(c))
    assert torch.allclose(rows_c, fwd_rows, atol=1e-4)
    assert hf_model.cache_len == len(full)


def test_truncate_correctness(hf_model):
    seq = _rand_ids(5, seed=5)
    hf_model.extend(seq)
    assert hf_model.cache_len == 5

    hf_model.truncate_cache(2)
    assert hf_model.cache_len == 2

    t6 = _rand_ids(1, seed=6)
    row = hf_model.extend(t6, logits="last")

    expected_seq = seq[:2] + t6
    fwd_rows = _forward_last_rows(hf_model, expected_seq, n_last=1)
    assert row.shape == (1, hf_model.vocab_size)
    assert torch.allclose(row, fwd_rows, atol=1e-4)


def test_truncate_is_noop_when_new_len_ge_cache_len(hf_model):
    seq = _rand_ids(4, seed=7)
    hf_model.extend(seq)

    hf_model.truncate_cache(10)  # strictly greater than cache_len -> no-op
    assert hf_model.cache_len == 4

    hf_model.truncate_cache(4)  # equal to cache_len -> no-op
    assert hf_model.cache_len == 4


def test_logits_last_shape(hf_model):
    seq = _rand_ids(3, seed=8)
    row = hf_model.extend(seq, logits="last")
    assert row.shape == (1, hf_model.vocab_size)


def test_reset_cache(hf_model):
    hf_model.extend(_rand_ids(3, seed=9))
    assert hf_model.cache_len == 3
    hf_model.reset_cache()
    assert hf_model.cache_len == 0


def test_extend_rejects_empty(hf_model):
    with pytest.raises(ValueError):
        hf_model.extend([])


def test_extend_rejects_bad_logits_arg(hf_model):
    with pytest.raises(ValueError):
        hf_model.extend([1, 2], logits="bogus")


# --------------------------------------------------------------------------
# Slow tests: real GGUF weights + llama-cpp-python
# --------------------------------------------------------------------------
def _weights_ready() -> bool:
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        return False

    from huggingface_hub import try_to_load_from_cache

    from spec_decode.models import registry

    target_repo, target_file = registry.TARGET_GGUF
    if not isinstance(try_to_load_from_cache(target_repo, target_file), str):
        return False
    if not isinstance(try_to_load_from_cache(registry.DRAFT_HF, "config.json"), str):
        return False
    return True


requires_weights = pytest.mark.skipif(
    not _weights_ready(), reason="GGUF weights and/or llama-cpp-python not available locally"
)


def _quant_factory(n_gpu_layers: int = 0):
    from spec_decode.models import registry
    from spec_decode.models.quantized_model import QuantizedModel

    repo_id, filename = registry.TARGET_GGUF
    return QuantizedModel.from_gguf(repo_id, filename, n_ctx=64, n_gpu_layers=n_gpu_layers, verbose=False)


def _top1_or_close(a: torch.Tensor, b: torch.Tensor, atol: float = 1e-3) -> bool:
    if torch.allclose(a, b, atol=atol):
        return True
    return bool((a.argmax(dim=-1) == b.argmax(dim=-1)).all())


@pytest.mark.slow
@requires_weights
def test_quantized_extend_vs_fresh_full_eval():
    seq = [3, 7, 1, 42, 9, 15]
    m = _quant_factory()
    rows = m.extend(seq, logits="all")

    fresh = _quant_factory()
    fresh_rows = fresh.extend(seq, logits="all")
    assert _top1_or_close(rows, fresh_rows)


@pytest.mark.slow
@requires_weights
def test_quantized_extend_vs_forward():
    seq = [3, 7, 1, 42, 9, 15]
    m = _quant_factory()
    rows = m.extend(seq, logits="all")
    fwd = m.forward(torch.tensor([seq]))[0]
    assert _top1_or_close(rows, fwd)
    # forward() must not disturb the cache: a subsequent extend continues cleanly.
    assert m.cache_len == len(seq)


@pytest.mark.slow
@requires_weights
def test_quantized_incremental_consistency():
    a, b, c = [3, 7, 1], [42, 9], [15, 22, 5, 11]
    m = _quant_factory()
    m.extend(a)
    m.extend(b)
    rows_c = m.extend(c)

    fresh = _quant_factory()
    fresh_rows = fresh.extend(a + b + c, logits="all")
    assert _top1_or_close(rows_c, fresh_rows[-len(c):])


@pytest.mark.slow
@requires_weights
def test_quantized_truncate_correctness():
    seq = [3, 7, 1, 42, 9]
    m = _quant_factory()
    m.extend(seq)
    assert m.cache_len == 5

    m.truncate_cache(2)
    assert m.cache_len == 2

    t6 = [88]
    row = m.extend(t6, logits="last")

    fresh = _quant_factory()
    fresh_rows = fresh.extend(seq[:2] + t6, logits="all")
    assert _top1_or_close(row, fresh_rows[-1:])


@pytest.mark.slow
@requires_weights
def test_quantized_truncate_is_noop():
    seq = [3, 7, 1, 42]
    m = _quant_factory()
    m.extend(seq)
    m.truncate_cache(10)
    assert m.cache_len == 4


@pytest.mark.slow
@requires_weights
def test_quantized_metal_smoke():
    m = _quant_factory(n_gpu_layers=-1)
    row = m.extend([3, 7, 1], logits="last")
    assert row.shape == (1, m.vocab_size)
    assert torch.isfinite(row).all()


@pytest.mark.slow
@requires_weights
def test_build_pair_primary():
    from spec_decode.models import registry

    pair = registry.load_pair("primary")
    assert pair.vocab_size == min(pair.draft.vocab_size, pair.target.vocab_size)
    assert len(pair.tokenizer) <= pair.vocab_size
