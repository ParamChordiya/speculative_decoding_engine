#!/usr/bin/env python
"""Diagnose greedy-leg divergences from the equivalence gate.

Hypothesis under test: divergences are argmax flips at near-ties caused by
batch-size-dependent numerics in the target backend (llama.cpp evaluates K+1
tokens per verify pass; the baseline evaluates 1 token per pass), not an
algorithmic bug in the speculative decoder.

For each greedy prompt that diverged we:
  1. re-run baseline + speculative greedy, find the first divergence index i;
  2. evaluate the target FRESH on the common prefix one-token-at-a-time
     (exactly the baseline's evaluation mode) -> row_single;
  3. evaluate the same context again but with the last tokens in a BATCH
     (the verify pass's evaluation mode) -> row_batched;
  4. report the top-1/top-2 probability gap and whether argmax(row_single)
     != argmax(row_batched) -- i.e. whether batching alone flips the token.

Writes results/greedy_diagnosis.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from spec_decode.benchmark.prompts import load_prompts
from spec_decode.core.decoder import AutoregressiveBaseline, SpeculativeDecoder
from spec_decode.models import registry

GREEDY_PROMPTS = 5
MAX_TOKENS = 200
K = 4


def first_divergence(a: list, b: list) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def main() -> int:
    print("Loading primary pair...")
    pair = registry.load_pair("primary")
    target = pair.target
    dec = SpeculativeDecoder(pair, K=K)
    base = AutoregressiveBaseline(target, pair.tokenizer)
    prompts = load_prompts(GREEDY_PROMPTS)

    findings = []
    for idx, prompt in enumerate(prompts):
        r_base = base.generate(prompt, max_tokens=MAX_TOKENS, temperature=0.0, seed=0)
        r_spec = dec.generate(prompt, max_tokens=MAX_TOKENS, temperature=0.0, seed=0)
        i = first_divergence(r_base.token_ids, r_spec.token_ids)
        if i < 0:
            print(f"prompt {idx}: exact match ({len(r_base.token_ids)} tokens)")
            findings.append({"prompt_idx": idx, "diverged": False})
            continue

        prefix = r_base.prompt_token_ids + r_base.token_ids[:i]
        tok_base, tok_spec = r_base.token_ids[i], r_spec.token_ids[i]

        # (2) single-token evaluation mode (baseline's view of this context)
        target.reset_cache()
        target.extend(prefix[:-1], logits="last")
        row_single = target.extend([prefix[-1]], logits="last")[0][: pair.vocab_size].float()

        # (3) batched evaluation mode (verify's view: last token arrives in a
        # batch of K+1). Re-eval with the final 5 prefix tokens in one call.
        target.reset_cache()
        split = max(0, len(prefix) - 5)
        if split:
            target.extend(prefix[:split], logits="last")
        rows = target.extend(prefix[split:], logits="all")
        row_batched = rows[-1][: pair.vocab_size].float()

        p_single = torch.softmax(row_single, dim=-1)
        top2 = torch.topk(p_single, 2)
        gap = (top2.values[0] - top2.values[1]).item()
        argmax_single = int(row_single.argmax())
        argmax_batched = int(row_batched.argmax())
        max_abs_delta = (row_single - row_batched).abs().max().item()

        f = {
            "prompt_idx": idx,
            "diverged": True,
            "divergence_index": i,
            "baseline_token": tok_base,
            "spec_token": tok_spec,
            "top1_id": int(top2.indices[0]),
            "top2_id": int(top2.indices[1]),
            "top1_minus_top2_prob": gap,
            "argmax_single": argmax_single,
            "argmax_batched": argmax_batched,
            "batching_flips_argmax": argmax_single != argmax_batched,
            "divergent_tokens_are_top2": {tok_base, tok_spec}
            <= {int(top2.indices[0]), int(top2.indices[1])},
            "max_abs_logit_delta_single_vs_batched": max_abs_delta,
        }
        findings.append(f)
        print(
            f"prompt {idx}: diverged at {i}; base={tok_base!r} spec={tok_spec!r}; "
            f"top1-top2 prob gap={gap:.3e}; batching flips argmax="
            f"{f['batching_flips_argmax']}; divergent tokens are the top-2="
            f"{f['divergent_tokens_are_top2']}; max|dlogit|={max_abs_delta:.3e}"
        )

    out = Path("results/greedy_diagnosis.json")
    out.write_text(json.dumps({"findings": findings, "timestamp": time.time()}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
