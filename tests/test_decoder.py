"""Block 2 decode-loop correctness gate (mock-based, fast, CPU).

The headline is exact greedy equivalence: SpeculativeDecoder(T=0) must emit the
same token ids as AutoregressiveBaseline(T=0) against the same target. The
distributional test proves the T=1 speculative sampler preserves the target
marginal. Everything runs on MockSpecModel (a deterministic in-memory LM whose
next-token distribution is a pure function of the last token), so a cache
misalignment surfaces as a broken cache-prefix audit.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import stats

from spec_decode.core.decoder import AutoregressiveBaseline, SpeculativeDecoder
from spec_decode.models.pair import build_pair
from tests.mock_model import MockSpecModel, WhitespaceTokenizer

V = 48
EOS = 45  # kept out of the way so it rarely fires within short generations
PROMPTS = [
    "hello world foo bar",
    "the quick brown fox",
    "alpha beta gamma delta",
    "one two three four five",
]


def _tokenizer() -> WhitespaceTokenizer:
    return WhitespaceTokenizer(V)


def _pair(draft_seed: int = 3, target_seed: int = 8, tok=None):
    tok = tok or _tokenizer()
    draft = MockSpecModel(seed=draft_seed, vocab_size=V, eos_id=EOS)
    target = MockSpecModel(seed=target_seed, vocab_size=V, eos_id=EOS)
    return build_pair(draft, target, tok), draft, target


def _committed_seq(tok, prompt, result):
    return tok.encode(prompt) + result.token_ids


def _assert_cache_prefix(model, seq):
    """Each model's KV cache must always be a prefix of the committed sequence."""
    assert model.cache_len <= len(seq)
    assert model.cache_tokens == seq[: model.cache_len]


# ---------------------------------------------------------------------------
# 1. Greedy exact equivalence (headline)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K", [1, 2, 4, 8])
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_exact_equivalence(K, prompt):
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=K)
    base = AutoregressiveBaseline(target, tok)

    r_spec = spec.generate(prompt, max_tokens=40, temperature=0.0)
    r_base = base.generate(prompt, max_tokens=40, temperature=0.0)

    assert r_spec.token_ids == r_base.token_ids
    assert r_spec.token_sources  # non-empty
    # The spec run's target cache must stay a valid prefix of the committed seq.
    r_spec2 = spec.generate(prompt, max_tokens=40, temperature=0.0)
    _assert_cache_prefix(target, _committed_seq(tok, prompt, r_spec2))


def test_greedy_equivalence_when_eos_fires():
    tok = _tokenizer()
    prompt = "alpha beta gamma"
    draft = MockSpecModel(seed=1, vocab_size=V, eos_id=EOS)
    target = MockSpecModel(seed=2, vocab_size=V, eos_id=EOS)
    # Guarantee the greedy walk from the last prompt token reaches EOS.
    target.force_eos_reachable(tok.encode(prompt)[-1])
    pair = build_pair(draft, target, tok)

    spec = SpeculativeDecoder(pair, K=4)
    base = AutoregressiveBaseline(target, tok)
    r_spec = spec.generate(prompt, max_tokens=200, temperature=0.0)
    r_base = base.generate(prompt, max_tokens=200, temperature=0.0)

    assert r_spec.token_ids == r_base.token_ids
    assert r_spec.finish_reason == "stop"
    assert r_spec.token_ids[-1] == EOS
    assert EOS not in r_spec.token_ids[:-1]  # cut inclusive at the first stop token


def test_greedy_equivalence_max_tokens_truncates_mid_round():
    # Same-seed draft/target => every drafted token is accepted, so each round
    # emits K+1 tokens; an odd max_tokens forces a trim inside the final round.
    tok = _tokenizer()
    draft = MockSpecModel(seed=0, vocab_size=V, eos_id=EOS)
    target = MockSpecModel(seed=0, vocab_size=V, eos_id=EOS)
    pair = build_pair(draft, target, tok)
    prompt = "one two three four five"

    spec = SpeculativeDecoder(pair, K=4)
    base = AutoregressiveBaseline(target, tok)
    r_spec = spec.generate(prompt, max_tokens=6, temperature=0.0)
    r_base = base.generate(prompt, max_tokens=6, temperature=0.0)

    assert r_spec.finish_reason == "length"
    assert len(r_spec.token_ids) == 6
    assert r_spec.token_ids == r_base.token_ids
    # A round emitted more than was committed => mid-round trim happened.
    emitted_total = sum(it.accepted + 1 for it in r_spec.iterations)
    assert emitted_total > len(r_spec.token_ids)


# ---------------------------------------------------------------------------
# 2. Distributional equivalence (T=1): pooled token frequencies must match
# ---------------------------------------------------------------------------
def test_distributional_equivalence():
    tok = _tokenizer()
    pair, draft, target = _pair(draft_seed=3, target_seed=8, tok=tok)
    spec = SpeculativeDecoder(pair, K=4)
    base = AutoregressiveBaseline(target, tok)

    prompts = ["sample prompt text here", "the quick brown fox"]
    n_seeds, max_tokens = 1000, 25
    spec_counts = np.zeros(V)
    base_counts = np.zeros(V)
    for s in range(n_seeds):
        prompt = prompts[s % len(prompts)]
        for t in spec.generate(prompt, max_tokens=max_tokens, temperature=1.0, seed=s).token_ids:
            spec_counts[t] += 1
        for t in base.generate(prompt, max_tokens=max_tokens, temperature=1.0, seed=100000 + s).token_ids:
            base_counts[t] += 1

    mask = (spec_counts + base_counts) > 0
    _, p, _, _ = stats.chi2_contingency(np.vstack([spec_counts[mask], base_counts[mask]]))

    ps = spec_counts + 1.0
    ps /= ps.sum()
    pb = base_counts + 1.0
    pb /= pb.sum()
    sym_kl = float(np.sum(ps * np.log(ps / pb)) + np.sum(pb * np.log(pb / ps)))

    assert p > 0.01, f"chi2 p={p} (speculative vs baseline token frequencies differ)"
    assert sym_kl < 5e-3, f"symmetric KL={sym_kl} too large"


# ---------------------------------------------------------------------------
# 3. Acceptance bookkeeping
# ---------------------------------------------------------------------------
def test_all_tokens_accepted_when_draft_equals_target():
    tok = _tokenizer()
    draft = MockSpecModel(seed=5, vocab_size=V, eos_id=EOS)
    target = MockSpecModel(seed=5, vocab_size=V, eos_id=EOS)  # identical distributions
    pair = build_pair(draft, target, tok)
    spec = SpeculativeDecoder(pair, K=4)

    r = spec.generate("foo bar baz", max_tokens=40, temperature=1.0, seed=123)
    assert r.acceptance_rate == 1.0
    assert all(it.bonus for it in r.iterations)
    assert not any(it.resampled for it in r.iterations)
    assert all(it.accepted == it.k for it in r.iterations)


def _onehot_model(shift: int, seed: int) -> MockSpecModel:
    m = MockSpecModel(seed=seed, vocab_size=V, eos_id=EOS)
    for t in range(V):
        m.peak_row(t, (t + shift) % V, margin=50.0)
    return m


def test_zero_acceptance_matches_baseline():
    # target argmax = (last+1)%V, draft argmax = (last+2)%V => never agree at T=0.
    tok = _tokenizer()
    draft = _onehot_model(shift=2, seed=9)
    target = _onehot_model(shift=1, seed=10)
    pair = build_pair(draft, target, tok)
    spec = SpeculativeDecoder(pair, K=4)
    base = AutoregressiveBaseline(target, tok)

    r = spec.generate("one two three", max_tokens=20, temperature=0.0)
    b = base.generate("one two three", max_tokens=20, temperature=0.0)

    assert r.acceptance_rate == 0.0
    assert all(it.resampled for it in r.iterations)
    assert not any(it.bonus for it in r.iterations)
    assert all(it.accepted == 0 for it in r.iterations)
    assert r.token_ids == b.token_ids  # every emitted token is the target's greedy pick


# ---------------------------------------------------------------------------
# 4. max_tokens exact + sources / iterations consistency
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K,max_tokens", [(1, 5), (2, 13), (4, 7), (8, 10), (8, 3)])
def test_max_tokens_and_source_consistency(K, max_tokens):
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=K)
    r = spec.generate("foo bar baz qux", max_tokens=max_tokens, temperature=1.0, seed=42)

    n = len(r.token_ids)
    assert n <= max_tokens
    assert len(r.token_sources) == n
    assert all(it.accepted <= K for it in r.iterations)

    # Committed count == full emission minus the final-round trim (all but the
    # last round commit exactly accepted+1; the last round may be trimmed).
    full = sum(it.accepted + 1 for it in r.iterations)
    all_but_last = sum(it.accepted + 1 for it in r.iterations[:-1]) if r.iterations else 0
    assert all_but_last <= n <= full
    if r.finish_reason == "length":
        assert n == max_tokens


# ---------------------------------------------------------------------------
# 5. Choreography audit: cache prefix stays aligned over many rounds
# ---------------------------------------------------------------------------
def test_choreography_cache_prefix_audit_many_rounds():
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=4)

    r = spec.generate("audit prompt text goes here", max_tokens=250, temperature=1.0, seed=7)
    assert len(r.iterations) >= 50  # exercised many rounds

    seq = _committed_seq(tok, "audit prompt text goes here", r)
    _assert_cache_prefix(draft, seq)
    _assert_cache_prefix(target, seq)


def test_choreography_audit_across_configs():
    for K in (1, 2, 4, 8):
        for seed in (0, 11, 202):
            tok = _tokenizer()
            pair, draft, target = _pair(tok=tok)
            spec = SpeculativeDecoder(pair, K=K)
            prompt = "cache alignment probe"
            r = spec.generate(prompt, max_tokens=60, temperature=1.0, seed=seed)
            seq = _committed_seq(tok, prompt, r)
            _assert_cache_prefix(draft, seq)
            _assert_cache_prefix(target, seq)


# ---------------------------------------------------------------------------
# 6. Determinism + timing sanity
# ---------------------------------------------------------------------------
def test_determinism_same_seed():
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=4)
    a = spec.generate("hello there world", max_tokens=30, temperature=1.0, seed=99)
    b = spec.generate("hello there world", max_tokens=30, temperature=1.0, seed=99)
    assert a.token_ids == b.token_ids
    assert a.token_sources == b.token_sources


def test_timings_and_ttft():
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=4)
    r = spec.generate("timing probe prompt", max_tokens=30, temperature=1.0, seed=1)

    assert r.ttft_s > 0.0
    assert r.total_time_s > 0.0
    assert r.ttft_s <= r.total_time_s + 1e-6
    segment_sum = sum(it.draft_time_s + it.verify_time_s + it.sampling_time_s
                      for it in r.iterations)
    # Per-round segments are a subset of wall time (loose upper bound).
    assert segment_sum <= r.total_time_s + 1e-3


def test_on_token_callback_streams_committed_tokens():
    tok = _tokenizer()
    pair, draft, target = _pair(tok=tok)
    spec = SpeculativeDecoder(pair, K=4)

    seen = []
    def cb(token_id, source, text_delta):
        seen.append((token_id, source, text_delta))

    r = spec.generate("callback probe", max_tokens=20, temperature=1.0, seed=2, on_token=cb)
    assert [s[0] for s in seen] == r.token_ids
    assert all(s[1] in ("accepted", "resampled", "bonus") for s in seen)
    assert "".join(s[2] for s in seen) == r.text
