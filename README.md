# spec-decode — a speculative decoding inference engine

A from-scratch implementation of speculative decoding (Leviathan et al., ICML 2023;
Chen et al., DeepMind 2023): a small **draft** model proposes `K` tokens, the large
**target** model verifies all of them in a **single** forward pass, and a
rejection-sampling rule (`accept iff r < min(1, p/q)`, resample from
`normalize(max(0, p − q))`) makes the output distribution **provably identical** to
sampling the target model alone.

The project's north star is that equivalence claim, and it is *tested, not assumed* —
see the correctness gate below. All numbers in this README are measured, and every one
of them traces to a JSON file under [`results/`](results/).

![architecture](results/figures/architecture.png)

## Headline numbers (measured)

**Correctness (the gate everything else depends on)** — `results/equivalence.json`:

| Test | Result |
|---|---|
| Token-distribution equivalence, ~9,200 sampled tokens per method (real quantized pair, T=1.0) | chi² = 162.5, dof = 200, **p = 0.976** — indistinguishable |
| Greedy (T=0) exact sequence match, 5 prompts × ≤200 tokens (batch-invariant fp32 backend) | **5/5 identical** |
| Synthetic unit gate: emitted-token marginal vs target distribution, 50k trials × 4 distribution families | p = 0.19–0.96, KL ≈ 2e-4 |

**Speed (Apple M-series, 18 GB, macOS)** — `results/summary.json`:

| Config (draft → target) | Baseline | Speculative | Speedup |
|---|---|---|---|
| **mixed_3b**: Qwen2.5-0.5B q8 (llama.cpp) → Qwen2.5-3B fp16 (MPS) | 16.8 tok/s | **27.2 tok/s** (K=6) | **1.61×** |
| **mixed**: same draft → Qwen2.5-1.5B fp16 (MPS) | 28.1 tok/s | 43.0 tok/s (K=4) | 1.53× |
| primary: 0.5B HF fp16 (MPS) → 1.5B q4_k_m (Metal) | 73.5 tok/s | 24.4 tok/s (K=4) | 0.33× |
| stretch_7b: 0.5B q8 → 7B q4_k_m (both llama.cpp Metal) | 23.2 tok/s | 12.0 tok/s (K=4) | 0.52× |

Acceptance rates: 70–76% at K=1 declining monotonically to ~20% at K=12, exactly the
per-position decay the method predicts (see `results/figures/acceptance_by_position.png`).

**Why some configs are *slower* — the two systems lessons this repo measures:**

1. *The draft must out-speed the target.* A 1.5B q4 target on Metal decodes at 13.6 ms/token
   — faster than an HF-transformers 0.5B draft step on MPS (18.0 ms, from
   `results/time_splits_main.json`). No K can win from there.
2. *Verification must actually be parallel.* llama.cpp's Metal path uses mat-vec kernels for
   batches of 2–7, re-reading all weights per position: a 5-token verify pass on the 7B
   target costs 165 ms vs 51 ms for 2 tokens (measured; kernel switch at batch ≥ 8 flattens
   it to ~141 ms — derived from the run JSONs in `results/verify_batch_scaling.json`). Speculative decoding's "one cheap verify pass" premise does not hold
   there. Torch-MPS GEMM *is* batch-parallel (batch-5 extend = 1.20× batch-1,
   `results/mps_batch_scaling.json`), which is why the mixed configs win. On CUDA (the standard deployment target), batched verification is
   parallel-efficient — see the Colab runner below for the 8B headline setup.

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -e .
# macOS note: if `import spec_decode` fails from scripts, run
#   chflags nohidden .venv/lib/python*/site-packages/*.pth
# (pip-written .pth files can carry UF_HIDDEN; python skips hidden .pth files)

# Streaming demo — green = draft token accepted by the target, yellow = target-sourced
# (resampled after a rejection, or the free bonus token):
spec-decode generate -p "Explain speculative decoding in two sentences." \
    --config mixed_3b --k 6 --max-tokens 120 --seed 42

# Full benchmark + markdown report:
spec-decode benchmark --config mixed_3b --sweep

# K-sweep only:
spec-decode sweep --config mixed_3b
```

Weights (Qwen2.5 0.5B/1.5B/3B + GGUF quantizations) download automatically from
Hugging Face on first use. Configs: `primary`, `all_gguf`, `mixed`, `mixed_3b`,
`stretch_7b`, `hf_only` — see `spec_decode/models/registry.py`.

### Reproduce the correctness gate

```bash
.venv/bin/python scripts/run_gate.py --config primary        # exit 0 iff the gate passes
.venv/bin/python -m pytest tests/ -q                          # 106 fast + 7 slow tests
```

### The 8B headline on a free Colab T4

```bash
python scripts/colab_benchmark.py --pair llama   # Llama-3.2-1B draft + Llama-3.1-8B 4-bit (gated; needs HF token)
python scripts/colab_benchmark.py --pair qwen    # ungated alternative: Qwen2.5-1.5B + Qwen2.5-7B 4-bit
```

Writes the same `results/*.json` schema, so the report and all figures regenerate
from Colab output unchanged.

## Figures

| | |
|---|---|
| ![speedup](results/figures/speedup_bar.png) | ![sweep](results/figures/throughput_vs_k.png) |
| ![acceptance](results/figures/acceptance_by_position.png) | ![equivalence](results/figures/token_frequency_overlay.png) |

The token-frequency overlay is the equivalence gate made visible: ~9,200 speculative vs
~9,200 target-only tokens, statistically indistinguishable (chi² p = 0.976).

## How it works

```
spec_decode/
├── models/     SpecModel abstraction: HFModel (transformers, KV-cache w/ crop),
│               QuantizedModel (llama.cpp GGUF, full logits_all, KV rollback),
│               ModelPair with tokenizer/vocab validation
├── core/       drafting (K autoregressive draft steps, cached),
│               verification (ONE batched target pass, last K+1 logit rows),
│               sampling (rejection rule + adjusted-distribution resample, CPU fp32),
│               decoder (the loop: draft → verify → accept-walk → commit → truncate caches)
├── benchmark/  runner, metrics (frozen JSON schema), 100 vendored prompts
└── reporting/  markdown report builder + matplotlib figures (all read results/*.json)
```

Design invariants (frozen in [`interfaces.py`](interfaces.py)):
- All sampling math on **CPU float32** with an explicit `torch.Generator` — reproducible
  across CUDA/MPS/CPU, immune to fp16 sampling artifacts.
- One shared tokenizer; llama.cpp is fed token ids directly, never re-tokenizes.
- On rejection at position *i*: discard the whole draft suffix, resample from
  `normalize(clamp(target − draft, 0))`; if all K accepted, sample a **bonus** token from
  the already-computed K+1-th target distribution.
- Greedy (T=0) is the exact one-hot special case of the same rule.

## Correctness gate details

`tests/test_sampling.py` proves the rejection-sampling math against analytic ground truth
(50k-trial empirical marginals). `tests/test_decoder.py` proves the full loop on
deterministic mock models: greedy speculative ≡ greedy target-only *bit-for-bit*, and
sampled token frequencies match (p = 0.71 over ~24k tokens). `scripts/run_gate.py` proves
it on real models (table above). One measured subtlety, documented in
`results/greedy_diagnosis.json`: llama.cpp Metal logits differ by ~0.1 between batched and
single-token evaluation of the *same context* (quantized mat-vec vs mat-mat kernels), which
flips argmax at near-ties (top-2 gaps < 6e-3). That is backend numerics, not algorithm —
the greedy gate therefore runs on an fp32 CPU pair where logits are batch-invariant (4e-5).

## Papers

- Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative
  Decoding.* ICML 2023. arXiv:2211.17192
- C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. *Accelerating Large
  Language Model Decoding with Speculative Sampling.* arXiv:2302.01318 (DeepMind, 2023)

See [`PLAN.md`](PLAN.md) for the full build log (what ran where, every decision recorded)
and [`REVIEW.md`](REVIEW.md) for the adversarial self-review.
