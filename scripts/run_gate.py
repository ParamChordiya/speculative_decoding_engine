#!/usr/bin/env python
"""THE model-level correctness gate: statistical equivalence of the real
speculative decoder's output distribution to the real target-only baseline.

Two legs:
  1. Sampled (T=1.0): pool ~n_prompts * max_tokens generated token ids per
     method; two-sample chi-squared (binned, scipy.stats.chi2_contingency)
     plus symmetric KL over the smoothed frequency distributions.
  2. Greedy (T=0): exact token-sequence match, speculative vs baseline, on
     the first --greedy-prompts prompts.

PASS iff chi-squared p_value > 0.01 AND every greedy sequence matches
exactly. Writes results/equivalence.json; the plotting/report code reads
ONLY that file (CLAUDE.md: no hardcoded benchmark numbers).

Usage:
    .venv/bin/python scripts/run_gate.py --config primary
Exit 0 iff the gate passes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

# Run correctly as a plain script even when the editable-install .pth is
# unavailable (see PLAN.md decision 9: macOS UF_HIDDEN on .pth files).
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spec_decode.benchmark import metrics
from spec_decode.benchmark.prompts import load_prompts

P_VALUE_THRESHOLD = 0.01


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", choices=["primary", "all_gguf", "hf_only"], default="primary")
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=100)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed-base", type=int, default=1234)
    p.add_argument("--greedy-prompts", type=int, default=5)
    p.add_argument("--greedy-max-tokens", type=int, default=200)
    p.add_argument(
        "--greedy-backend", choices=["hf_cpu32", "same"], default="hf_cpu32",
        help="Backend for the greedy exact-match leg. 'hf_cpu32' (default) runs "
             "both models as HF float32 on CPU, whose logits are batch-invariant "
             "(max single-vs-batched delta ~4e-5), so argmax is stable between "
             "the batched verify pass and the one-token baseline pass. The "
             "quantized Metal backend is NOT batch-invariant (deltas ~1e-1 flip "
             "argmax at near-ties -- measured in results/greedy_diagnosis.json), "
             "which breaks bit-exactness for reasons unrelated to the algorithm. "
             "'same' reuses the sampled-leg pair.")
    p.add_argument("--min-expected", type=float, default=5.0,
                    help="chi-squared binning: minimum per-bin expected count")
    p.add_argument("--out", type=str, default="results/equivalence.json")
    return p.parse_args(argv)


def _compare_sequences(a: List[int], b: List[int]) -> Tuple[bool, Optional[int]]:
    """Exact match check; returns (all_match, first_divergence_index)."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return False, i
    if len(a) != len(b):
        return False, n
    return True, None


def _diagnose_divergence(pair, prompt_token_ids: List[int], base_token_ids: List[int],
                          divergence_idx: int) -> Optional[list]:
    """Cheap diagnostic: the target's own top-2 next-token probs at the
    divergence point, via a single stateless forward() pass (never disturbs
    any live KV cache -- interfaces.py SpecModel.forward contract). Best
    effort: returns None if anything about this re-run goes wrong or looks
    too expensive to bother with, per the brief ("if cheap, else just the index").
    """
    try:
        import torch

        from spec_decode.core.sampling import logits_to_probs

        prefix = list(prompt_token_ids) + list(base_token_ids[:divergence_idx])
        if not prefix:
            return None
        ids = torch.tensor([prefix], dtype=torch.long)
        logits = pair.target.forward(ids)  # (1, S, V) CPU float32, stateless
        last = logits[0, -1, : pair.vocab_size]
        probs = logits_to_probs(last, temperature=1.0)
        top_probs, top_ids = torch.topk(probs, 2)
        return [
            {"token_id": int(tid), "prob": float(p)}
            for tid, p in zip(top_ids.tolist(), top_probs.tolist())
        ]
    except Exception as e:  # pragma: no cover -- best-effort diagnostic only
        print(f"  (diagnostic re-run at divergence skipped: {e!r})")
        return None


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    from spec_decode.core.decoder import AutoregressiveBaseline, SpeculativeDecoder
    from spec_decode.models import registry

    print(f"Loading model pair (config={args.config!r})...")
    pair = registry.load_pair(args.config)
    spec = SpeculativeDecoder(pair, K=args.k)
    baseline = AutoregressiveBaseline(pair.target, pair.tokenizer)

    # --- Leg 1: sampled (T=1.0), pooled token-id frequencies ----------------
    prompts = load_prompts(n=args.n_prompts)
    counts_spec: Counter = Counter()
    counts_base: Counter = Counter()
    print(f"Sampled leg: {len(prompts)} prompts x {args.max_tokens} tokens, T={args.temperature}")
    for i, prompt in enumerate(prompts):
        seed = args.seed_base + i
        r_spec = spec.generate(prompt=prompt, max_tokens=args.max_tokens, K=args.k,
                                temperature=args.temperature, seed=seed)
        r_base = baseline.generate(prompt=prompt, max_tokens=args.max_tokens,
                                    temperature=args.temperature, seed=seed)
        counts_spec.update(r_spec.token_ids)
        counts_base.update(r_base.token_ids)
        if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
            print(f"  sampled leg: {i + 1}/{len(prompts)} prompts "
                  f"({sum(counts_spec.values())} spec tokens, {sum(counts_base.values())} baseline tokens)")

    n_tokens_spec = sum(counts_spec.values())
    n_tokens_base = sum(counts_base.values())

    chi = metrics.two_sample_chi_squared(counts_spec, counts_base, min_expected=args.min_expected)
    kl_sym = metrics.symmetric_kl_smoothed(counts_spec, counts_base)
    token_counts_top = metrics.top_token_counts(counts_spec, counts_base, top_n=200)

    print(f"  chi2={chi['chi2']:.3f} dof={chi['dof']} p_value={chi['p_value']:.4g} "
          f"kl_sym={kl_sym:.4e} (bins used: {len(chi['labels'])})")

    # --- Leg 2: greedy (T=0), exact sequence match --------------------------
    if args.greedy_backend == "hf_cpu32":
        print("Greedy leg backend: HF float32 on CPU (batch-invariant logits)")
        import gc

        import torch

        from spec_decode.models.hf_model import HFModel
        from spec_decode.models.pair import build_pair

        # The fp32 CPU pair adds ~8 GB; release the sampled-leg pair first.
        del spec, baseline, pair
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        g_draft = HFModel.from_pretrained(registry.DRAFT_HF, device="cpu",
                                          dtype=torch.float32)
        g_target = HFModel.from_pretrained(registry.TARGET_HF_FALLBACK,
                                           device="cpu", dtype=torch.float32)
        g_pair = build_pair(g_draft, g_target, g_draft.tokenizer)
        g_spec = SpeculativeDecoder(g_pair, K=args.k)
        g_baseline = AutoregressiveBaseline(g_pair.target, g_pair.tokenizer)
    else:
        g_pair, g_spec, g_baseline = pair, spec, baseline

    greedy_prompts = load_prompts(n=args.greedy_prompts)
    print(f"Greedy leg: {len(greedy_prompts)} prompts x {args.greedy_max_tokens} tokens, T=0")
    per_prompt = []
    all_match = True
    for i, prompt in enumerate(greedy_prompts):
        seed = args.seed_base + i
        r_spec = g_spec.generate(prompt=prompt, max_tokens=args.greedy_max_tokens, K=args.k,
                                  temperature=0.0, seed=seed)
        r_base = g_baseline.generate(prompt=prompt, max_tokens=args.greedy_max_tokens,
                                      temperature=0.0, seed=seed)
        match, divergence_idx = _compare_sequences(r_spec.token_ids, r_base.token_ids)
        entry = {
            "prompt_idx": i,
            "match": match,
            "divergence_idx": divergence_idx,
            "spec_tokens": len(r_spec.token_ids),
            "baseline_tokens": len(r_base.token_ids),
        }
        if not match:
            all_match = False
            entry["diagnostic_top2_target_probs"] = _diagnose_divergence(
                g_pair, r_base.prompt_token_ids, r_base.token_ids, divergence_idx
            )
        per_prompt.append(entry)
        print(f"  greedy leg: prompt {i + 1}/{len(greedy_prompts)} match={match}"
              + ("" if match else f" (diverged at token {divergence_idx})"))

    runtime_s = time.perf_counter() - t0
    passed = bool(chi["p_value"] > P_VALUE_THRESHOLD and all_match)

    out = {
        "pass": passed,
        "chi2": chi["chi2"],
        "dof": chi["dof"],
        "p_value": chi["p_value"],
        "kl_sym": kl_sym,
        "n_tokens": {"speculative": n_tokens_spec, "baseline": n_tokens_base},
        "token_counts_top": token_counts_top,
        "greedy": {
            "all_match": all_match,
            "backend": args.greedy_backend,
            "backend_note": (
                "hf_cpu32: greedy leg runs draft+target as HF float32 on CPU, "
                "where logits are batch-invariant so exact argmax equality is "
                "well-defined. The quantized Metal target's logits differ by "
                "~1e-1 between batched (verify) and single-token (baseline) "
                "evaluation, flipping argmax at near-ties (top1-top2 prob gaps "
                "of 2e-3..6e-3) independent of the speculative algorithm; see "
                "results/greedy_diagnosis.json."
                if args.greedy_backend == "hf_cpu32" else
                "same: greedy leg reuses the sampled-leg pair/backend."
            ),
            "per_prompt": per_prompt,
        },
        "config": {
            "config": args.config,
            "n_prompts": args.n_prompts,
            "max_tokens": args.max_tokens,
            "K": args.k,
            "temperature": args.temperature,
            "seed_base": args.seed_base,
            "greedy_prompts": args.greedy_prompts,
            "greedy_max_tokens": args.greedy_max_tokens,
        },
        "runtime_s": runtime_s,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print("\n" + "=" * 70)
    verdict = "PASS" if passed else "FAIL"
    print(f"EQUIVALENCE GATE: {verdict}")
    print(f"  chi-squared p_value={chi['p_value']:.4g} (threshold > {P_VALUE_THRESHOLD}) "
          f"-> {'ok' if chi['p_value'] > P_VALUE_THRESHOLD else 'FAILED'}")
    print(f"  greedy all_match={all_match} -> {'ok' if all_match else 'FAILED'}")
    print(f"  wrote {out_path}  (runtime {runtime_s:.1f}s)")
    print("=" * 70)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
