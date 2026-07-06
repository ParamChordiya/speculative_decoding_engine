"""Unit correctness gate for Block 3 rejection sampling (spec_decode/core/sampling.py).

The headline test is ``test_statistical_equivalence``: it drives the *real*
pipeline (sample from q, then accept-or-resample against p) for tens of thousands
of trials and proves the emitted-token marginal equals the target p via a
chi-squared goodness-of-fit test and a KL bound. Nothing here re-implements the
sampling math being tested.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import stats

from spec_decode.core.sampling import (
    compute_adjusted_distribution,
    logits_to_probs,
    rejection_sample,
    sample_from_probs,
)

TOL = 1e-6


def _t(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32)


# ---------------------------------------------------------------------------
# logits_to_probs
# ---------------------------------------------------------------------------
def test_logits_to_probs_softmax_matches_manual():
    logits = _t([2.0, 1.0, -1.0, 0.5])
    probs = logits_to_probs(logits, temperature=1.0)
    ref = torch.softmax(logits.double(), dim=-1)
    assert probs.dtype == torch.float32
    assert str(probs.device) == "cpu"
    assert probs.shape == logits.shape
    assert torch.allclose(probs.double(), ref, atol=1e-6)
    assert abs(float(probs.sum()) - 1.0) < TOL


def test_logits_to_probs_temperature_scaling():
    logits = _t([2.0, 1.0, 0.0])
    hot = logits_to_probs(logits, temperature=0.5)
    cold = logits_to_probs(logits, temperature=2.0)
    ref_hot = torch.softmax((logits / 0.5).double(), dim=-1)
    ref_cold = torch.softmax((logits / 2.0).double(), dim=-1)
    assert torch.allclose(hot.double(), ref_hot, atol=1e-6)
    assert torch.allclose(cold.double(), ref_cold, atol=1e-6)
    # Lower temperature sharpens the peak.
    assert float(hot.max()) > float(cold.max())


def test_logits_to_probs_numerically_stable_large_logits():
    logits = _t([1000.0, 1001.0, 999.0, -1000.0])
    probs = logits_to_probs(logits, temperature=1.0)
    assert torch.isfinite(probs).all()
    assert abs(float(probs.sum()) - 1.0) < TOL
    # argmax logit gets the most mass; underflowing entry is exactly 0.
    assert int(probs.argmax()) == 1
    assert float(probs[3]) == 0.0


def test_logits_to_probs_greedy_one_hot():
    logits = _t([0.1, 3.0, 2.9, -5.0])
    probs = logits_to_probs(logits, temperature=0.0)
    assert torch.equal(probs, _t([0.0, 1.0, 0.0, 0.0]))
    assert abs(float(probs.sum()) - 1.0) < TOL


def test_logits_to_probs_batched_shapes():
    logits = torch.randn(3, 4, 7)
    probs = logits_to_probs(logits, temperature=1.0)
    assert probs.shape == (3, 4, 7)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, 4), atol=1e-6)
    onehot = logits_to_probs(logits, temperature=0.0)
    assert torch.equal(onehot.sum(dim=-1), torch.ones(3, 4))
    assert torch.equal(onehot.argmax(dim=-1), logits.argmax(dim=-1))


def test_logits_to_probs_accepts_float16_and_returns_float32():
    logits = _t([2.0, 1.0, 0.0]).half()
    probs = logits_to_probs(logits, temperature=1.0)
    assert probs.dtype == torch.float32
    assert abs(float(probs.sum()) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# compute_adjusted_distribution  (hand-computed cases)
# ---------------------------------------------------------------------------
def test_adjusted_hand_computed_single_survivor():
    # p - q = [.3, 0, -.3] -> clamp -> [.3, 0, 0] -> normalize -> [1, 0, 0]
    p = _t([0.5, 0.3, 0.2])
    q = _t([0.2, 0.3, 0.5])
    adj = compute_adjusted_distribution(p, q)
    assert torch.allclose(adj, _t([1.0, 0.0, 0.0]), atol=TOL)


def test_adjusted_hand_computed_multi_survivor():
    # p - q = [.5, .2, 0] -> sum .7 -> [5/7, 2/7, 0]
    p = _t([0.6, 0.3, 0.1])
    q = _t([0.1, 0.1, 0.1])
    adj = compute_adjusted_distribution(p, q)
    assert torch.allclose(adj, _t([5.0 / 7.0, 2.0 / 7.0, 0.0]), atol=TOL)
    assert abs(float(adj.sum()) - 1.0) < TOL


def test_adjusted_fallback_when_identical():
    # p == q -> residual all zero -> fall back to p exactly.
    p = _t([0.2, 0.5, 0.3])
    adj = compute_adjusted_distribution(p, p.clone())
    assert torch.allclose(adj, p, atol=TOL)


def test_adjusted_disjoint_supports_returns_target():
    # q disjoint from p -> residual == p.
    p = _t([0.5, 0.5, 0.0, 0.0])
    q = _t([0.0, 0.0, 0.5, 0.5])
    adj = compute_adjusted_distribution(p, q)
    assert torch.allclose(adj, p, atol=TOL)


def test_adjusted_one_hot_inputs():
    # Same one-hot -> residual zero -> fallback to p (one-hot at 1).
    p = _t([0.0, 1.0, 0.0])
    same = compute_adjusted_distribution(p, p.clone())
    assert torch.allclose(same, p, atol=TOL)
    # Disjoint one-hots -> residual is p.
    q = _t([1.0, 0.0, 0.0])
    diff = compute_adjusted_distribution(p, q)
    assert torch.allclose(diff, _t([0.0, 1.0, 0.0]), atol=TOL)


# ---------------------------------------------------------------------------
# sample_from_probs guards
# ---------------------------------------------------------------------------
def test_sample_from_probs_deterministic_one_hot():
    probs = _t([0.0, 0.0, 1.0, 0.0])
    g = torch.Generator().manual_seed(123)
    assert sample_from_probs(probs, g) == 2


def test_sample_from_probs_clamps_tiny_negatives():
    # A fp-noise negative should be clamped, not crash; index 1 dominates.
    probs = _t([-1e-8, 1.0, -2e-9])
    g = torch.Generator().manual_seed(0)
    assert sample_from_probs(probs, g) == 1


def test_sample_from_probs_raises_on_nan():
    probs = _t([float("nan"), 0.5, 0.5])
    with pytest.raises(ValueError):
        sample_from_probs(probs, None)


def test_sample_from_probs_raises_on_all_zero():
    probs = _t([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sample_from_probs(probs, None)


def test_sample_from_probs_float16_rounding_renormalizes():
    # float16 round-trip makes the vector not sum to exactly 1; must still work.
    probs = logits_to_probs(_t([3.0, 2.0, 1.0, 0.5, -2.0]), 1.0).half().float()
    assert abs(float(probs.sum()) - 1.0) > 0  # generally != exactly 1
    g = torch.Generator().manual_seed(7)
    tok = sample_from_probs(probs, g)
    assert 0 <= tok < 5


# ---------------------------------------------------------------------------
# rejection_sample: greedy (T == 0)
# ---------------------------------------------------------------------------
def test_greedy_accept_when_match():
    p = logits_to_probs(_t([0.1, 5.0, 0.2]), 0.0)  # one-hot at 1
    q = logits_to_probs(_t([0.0, 9.0, 0.0]), 0.0)  # one-hot at 1
    acc, res = rejection_sample(q, p, draft_token=1, temperature=0.0)
    assert acc is True and res is None


def test_greedy_reject_emits_target_argmax():
    p = logits_to_probs(_t([0.1, 5.0, 0.2]), 0.0)  # argmax 1
    q = _t([1.0, 0.0, 0.0])
    acc, res = rejection_sample(q, p, draft_token=0, temperature=0.0)
    assert acc is False and res == 1


def test_greedy_consumes_no_rng():
    # After a greedy call the generator state must be untouched.
    p = logits_to_probs(_t([0.1, 5.0, 0.2]), 0.0)
    q = _t([1.0, 0.0, 0.0])
    g_ref = torch.Generator().manual_seed(42)
    expected = float(torch.rand((), generator=g_ref))

    g = torch.Generator().manual_seed(42)
    rejection_sample(q, p, draft_token=0, temperature=0.0, generator=g)
    after = float(torch.rand((), generator=g))
    assert after == expected


def test_one_hot_general_rule_degenerates_to_greedy():
    # With one-hot p, q the T>0 rule must behave exactly like greedy.
    p = _t([0.0, 1.0, 0.0])
    q_match = _t([0.0, 1.0, 0.0])
    q_miss = _t([1.0, 0.0, 0.0])
    g = torch.Generator().manual_seed(1)
    # matching draft token -> p/q = 1 -> always accept
    for _ in range(20):
        acc, res = rejection_sample(q_match, p, draft_token=1, temperature=1.0, generator=g)
        assert acc is True and res is None
    # draft token where q=1 but p=0 -> ratio 0 -> always reject, resample to argmax(p)=1
    for _ in range(20):
        acc, res = rejection_sample(q_miss, p, draft_token=0, temperature=1.0, generator=g)
        assert acc is False and res == 1


# ---------------------------------------------------------------------------
# rejection_sample: edge cases
# ---------------------------------------------------------------------------
def test_edge_q_zero_p_positive_accepts_unconditionally():
    q = _t([0.0, 0.5, 0.5])
    p = _t([0.4, 0.3, 0.3])
    for seed in range(25):
        g = torch.Generator().manual_seed(seed)
        acc, res = rejection_sample(q, p, draft_token=0, temperature=1.0, generator=g)
        assert acc is True and res is None


def test_edge_q_zero_p_zero_rejects_and_resamples_valid():
    q = _t([0.0, 0.5, 0.5])
    p = _t([0.0, 0.6, 0.4])
    # adjusted = normalize(clamp(p - q, 0)) = normalize([0, .1, 0]) = [0, 1, 0]
    for seed in range(25):
        g = torch.Generator().manual_seed(seed)
        acc, res = rejection_sample(q, p, draft_token=0, temperature=1.0, generator=g)
        assert acc is False and res == 1
    adj = compute_adjusted_distribution(p, q)
    assert abs(float(adj.sum()) - 1.0) < TOL


def test_edge_probabilities_with_exact_zeros_pipeline_runs():
    q = _t([0.0, 0.25, 0.0, 0.75])
    p = _t([0.1, 0.4, 0.0, 0.5])
    g = torch.Generator().manual_seed(3)
    x = sample_from_probs(q, g)
    assert x in (1, 3)  # zero-prob entries never drawn
    acc, res = rejection_sample(q, p, draft_token=x, temperature=1.0, generator=g)
    assert isinstance(acc, bool)
    if not acc:
        assert 0 <= res < 4


def test_edge_float16_rounded_inputs_robust():
    p = logits_to_probs(_t([2.0, 1.5, 0.3, -1.0, 0.9]), 1.0).half().float()
    q = logits_to_probs(_t([0.5, 1.0, 2.0, 0.1, -0.5]), 1.0).half().float()
    g = torch.Generator().manual_seed(9)
    for _ in range(200):
        x = sample_from_probs(q, g)
        acc, res = rejection_sample(q, p, draft_token=x, temperature=1.0, generator=g)
        assert isinstance(acc, bool)
        if not acc:
            assert 0 <= res < 5


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def test_same_seed_same_accept_resample_sequence():
    torch.manual_seed(0)
    p = logits_to_probs(torch.randn(30), 1.0)
    q = logits_to_probs(torch.randn(30), 1.0)

    def run(seed):
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(500):
            x = sample_from_probs(q, g)
            out.append(rejection_sample(q, p, draft_token=x, temperature=1.0, generator=g))
        return out

    assert run(2024) == run(2024)
    # A different seed diverges (sanity: the RNG actually matters).
    assert run(2024) != run(2025)


# ---------------------------------------------------------------------------
# HEADLINE: statistical equivalence of the emitted marginal to the target p
# ---------------------------------------------------------------------------
def _kl(empirical: np.ndarray, target: np.ndarray) -> float:
    """KL(empirical || target) over the support of the empirical distribution."""
    mask = empirical > 0
    return float(np.sum(empirical[mask] * np.log(empirical[mask] / target[mask])))


def _chisquare_pvalue(counts: np.ndarray, target: np.ndarray, n: int) -> float:
    """Chi-squared GOF p-value; bins with expected < 5 are aggregated into one."""
    expected = n * target
    keep = expected >= 5.0
    exp_main = expected[keep]
    obs_main = counts[keep]
    exp_other = float(expected[~keep].sum())
    obs_other = float(counts[~keep].sum())
    if exp_other > 0.0:
        exp_final = np.append(exp_main, exp_other)
        obs_final = np.append(obs_main, obs_other)
    else:
        exp_final, obs_final = exp_main, obs_main
    # Rescale expected so totals match exactly (guards fp drift in sum(target)).
    exp_final = exp_final * (obs_final.sum() / exp_final.sum())
    _, pvalue = stats.chisquare(f_obs=obs_final, f_exp=exp_final)
    return float(pvalue)


def _make_pairs(seed: int, vocab: int):
    """Random (p, q) pairs: general, skewed, near-identical, mismatched-support."""
    rng = np.random.default_rng(seed)
    pairs = []

    # General moderate distributions.
    pairs.append((rng.dirichlet(np.ones(vocab)), rng.dirichlet(np.ones(vocab))))

    # Skewed pair (small Dirichlet alpha -> a few dominant tokens).
    pairs.append((rng.dirichlet(np.full(vocab, 0.3)),
                  rng.dirichlet(np.full(vocab, 0.3))))

    # Near-identical pair (q is a small perturbation of p).
    base = rng.dirichlet(np.ones(vocab))
    perturbed = base + rng.normal(0.0, 0.004, vocab)
    perturbed = np.clip(perturbed, 1e-6, None)
    perturbed /= perturbed.sum()
    pairs.append((base, perturbed))

    # Different concentration between p and q.
    pairs.append((rng.dirichlet(np.full(vocab, 2.0)),
                  rng.dirichlet(np.full(vocab, 0.5))))

    return pairs


def test_statistical_equivalence():
    """Full pipeline preserves the target marginal p (chi-squared + KL gate)."""
    VOCAB = 30
    N = 50_000
    pairs = _make_pairs(seed=12345, vocab=VOCAB)

    results = []
    for idx, (p_np, q_np) in enumerate(pairs):
        p_np = p_np / p_np.sum()
        q_np = q_np / q_np.sum()
        p = torch.tensor(p_np, dtype=torch.float32)
        q = torch.tensor(q_np, dtype=torch.float32)

        g = torch.Generator().manual_seed(1000 + idx)
        counts = np.zeros(VOCAB, dtype=np.int64)
        for _ in range(N):
            x = sample_from_probs(q, g)
            acc, res = rejection_sample(q, p, draft_token=x, temperature=1.0, generator=g)
            emitted = x if acc else res
            counts[emitted] += 1

        empirical = counts / counts.sum()
        pvalue = _chisquare_pvalue(counts.astype(float), p.numpy().astype(float), N)
        kl = _kl(empirical, p.numpy().astype(float))
        results.append((idx, pvalue, kl))

        assert pvalue > 0.01, f"pair {idx}: chi-squared p-value {pvalue:.4g} <= 0.01"
        assert kl < 5e-3, f"pair {idx}: KL(emp||p) {kl:.3e} >= 5e-3"
        assert math.isfinite(kl)

    # Emit observed statistics for the report (visible with `pytest -s`).
    for idx, pvalue, kl in results:
        print(f"[stat-gate] pair {idx}: chi2 p-value={pvalue:.4f}  KL(emp||p)={kl:.3e}")
