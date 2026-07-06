#!/usr/bin/env python
"""Materialize the unit- and decoder-level statistical gates into results/.

The pytest suites (tests/test_sampling.py, tests/test_decoder.py) enforce these
gates on every run but only emit pass/fail. The paper needs the actual
statistics as a citable artifact, so this script re-executes the same two
procedures with fixed seeds and writes results/unit_gate.json:

  1. sampling-level: draw x ~ q, run the real rejection_sample(), emit x or the
     adjusted-distribution resample; the emitted-token marginal must equal the
     target p (chi-squared + KL), for several (p, q) families.
  2. decoder-level: full SpeculativeDecoder vs AutoregressiveBaseline on
     deterministic mock models; pooled token frequencies compared across many
     seeds (chi-squared contingency + symmetric KL), plus greedy exact-match.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, str(Path(_REPO_ROOT) / "tests"))

import torch
from scipy import stats

from spec_decode.core.sampling import rejection_sample, sample_from_probs

VOCAB = 30
TRIALS = 50_000


def _kl(p: torch.Tensor, q: torch.Tensor) -> float:
    mask = p > 0
    return float((p[mask] * (p[mask] / q[mask]).log()).sum())


def sampling_gate() -> list:
    gen = torch.Generator().manual_seed(0)
    pairs = {
        "dirichlet_1.0": (torch.distributions.Dirichlet(torch.ones(VOCAB)).sample(),
                          torch.distributions.Dirichlet(torch.ones(VOCAB)).sample()),
        "skewed_0.3": (torch.distributions.Dirichlet(torch.full((VOCAB,), 0.3)).sample(),
                       torch.distributions.Dirichlet(torch.full((VOCAB,), 0.3)).sample()),
        "near_identical": (None, None),
        "mismatched_concentration": (
            torch.distributions.Dirichlet(torch.full((VOCAB,), 2.0)).sample(),
            torch.distributions.Dirichlet(torch.full((VOCAB,), 0.5)).sample()),
    }
    base = torch.distributions.Dirichlet(torch.ones(VOCAB)).sample()
    noisy = (base + 0.01 * torch.rand(VOCAB)).clamp(min=0)
    pairs["near_identical"] = (base, noisy / noisy.sum())

    rows = []
    for name, (p, q) in pairs.items():
        rng = torch.Generator().manual_seed(1234)
        counts = torch.zeros(VOCAB, dtype=torch.long)
        for _ in range(TRIALS):
            x = sample_from_probs(q, rng)
            accepted, resampled = rejection_sample(q, p, x, temperature=1.0, generator=rng)
            counts[x if accepted else resampled] += 1
        import numpy as np
        expected = (p.double() * TRIALS).numpy()
        keep = expected >= 5
        obs = counts.numpy().astype(np.float64)
        obs_k = np.array(list(obs[keep]) + ([obs[~keep].sum()] if (~keep).any() else []))
        exp_k = np.array(list(expected[keep]) + ([expected[~keep].sum()] if (~keep).any() else []))
        exp_k = exp_k / exp_k.sum() * obs_k.sum()
        chi2, p_value = stats.chisquare(obs_k, exp_k)
        emp = counts.float() / counts.sum()
        rows.append({"pair": name, "trials": TRIALS, "vocab": VOCAB,
                     "chi2": round(float(chi2), 2), "dof": len(obs_k) - 1,
                     "p_value": round(float(p_value), 4),
                     "kl_emp_vs_target": round(_kl(emp, p + 1e-12), 6)})
        print("sampling:", rows[-1])
    return rows


def decoder_gate() -> dict:
    from mock_model import MockSpecModel, WhitespaceTokenizer

    from interfaces import ModelPair
    from spec_decode.core.decoder import AutoregressiveBaseline, SpeculativeDecoder

    V, N_SEEDS, MAX_TOKENS, K = 48, 1000, 25, 4
    draft, target = MockSpecModel(seed=3, vocab_size=V), MockSpecModel(seed=8, vocab_size=V)
    tok = WhitespaceTokenizer(vocab_size=V)
    pair = ModelPair(draft=draft, target=target, tokenizer=tok)
    dec = SpeculativeDecoder(pair, K=K)
    base = AutoregressiveBaseline(target, tok)

    cs, cb = torch.zeros(V, dtype=torch.long), torch.zeros(V, dtype=torch.long)
    prompt = "1 2 3"
    for seed in range(N_SEEDS):
        for t in dec.generate(prompt, max_tokens=MAX_TOKENS, temperature=1.0, seed=seed).token_ids:
            cs[t] += 1
        for t in base.generate(prompt, max_tokens=MAX_TOKENS, temperature=1.0, seed=seed).token_ids:
            cb[t] += 1
    table = torch.stack([cs, cb]).numpy()
    table = table[:, table.sum(0) > 0]
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    fs = (cs.float() + 1) / (cs.sum() + V)
    fb = (cb.float() + 1) / (cb.sum() + V)
    sym_kl = _kl(fs, fb) + _kl(fb, fs)

    greedy_exact = all(
        dec.generate(prompt, max_tokens=40, K=k, temperature=0.0, seed=0).token_ids
        == base.generate(prompt, max_tokens=40, temperature=0.0, seed=0).token_ids
        for k in (1, 2, 4, 8)
    )
    out = {"n_seeds": N_SEEDS, "max_tokens": MAX_TOKENS, "K": K, "vocab": V,
           "tokens_per_method": int(cs.sum()),
           "chi2": round(float(chi2), 2), "dof": int(dof),
           "p_value": round(float(p_value), 4), "sym_kl_smoothed": round(float(sym_kl), 6),
           "greedy_exact_match_K_1_2_4_8": bool(greedy_exact)}
    print("decoder:", out)
    return out


def main() -> int:
    out = {
        "description": "Statistical gates below the real-model gate: (1) the "
                       "rejection-sampling marginal test, (2) the mock-model "
                       "decoder distributional + greedy-exactness test. Same "
                       "procedures as tests/test_sampling.py / tests/test_decoder.py, "
                       "fixed seeds, run standalone to record the statistics.",
        "sampling_gate": sampling_gate(),
        "decoder_gate": decoder_gate(),
    }
    Path("results/unit_gate.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote results/unit_gate.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
