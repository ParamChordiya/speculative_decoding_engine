# PLAN — Speculative Decoding Inference Engine

Autonomous build plan. This file is kept live: decisions, todo state, and "what ran where"
are updated as work lands.

## Goal

A portfolio-grade speculative decoding engine: draft model proposes K tokens, target model
verifies them in one forward pass, rejection sampling guarantees the output distribution is
**provably identical** to sampling the target alone. Correctness is gated by a statistical
equivalence test (chi-squared + KL over ~10k tokens, plus exact greedy match) before any
benchmark number is trusted.

## Hardware reality (measured, not assumed)

| | |
|---|---|
| Machine | Apple Silicon (arm64), macOS 26.5 |
| RAM | **18 GB** unified (the brief said 32 GB — sizes below chosen for 18 GB) |
| Disk free | 78 GB |
| Python | 3.12.2 (anaconda) → `.venv` |
| Graphviz `dot` | installed (real diagram rendering) |
| cmake | missing → llama-cpp-python via prebuilt Metal wheel index, pip-cmake fallback |

## Model pairs

| Role | Model | Backend | Why |
|---|---|---|---|
| Local draft (primary) | Qwen2.5-0.5B-Instruct | HF transformers, fp16, MPS | small, same tokenizer as target |
| Local target (primary) | Qwen2.5-1.5B-Instruct **q4_k_m GGUF** | llama-cpp-python, Metal | quantized target path per spec |
| Local draft (speed config) | Qwen2.5-0.5B-Instruct **q8_0 GGUF** | llama-cpp-python, Metal | HF-on-MPS per-step latency may eat the speedup; all-GGUF config shows what a fast draft buys. Both configs are measured and reported. |
| Local target (fallback) | Qwen2.5-1.5B-Instruct | HF fp16 | only if llama.cpp install fails |
| Colab headline draft | Llama-3.2-1B-Instruct | HF fp16, CUDA | shares Llama-3.1 tokenizer |
| Colab headline target | Llama-3.1-8B-Instruct | bitsandbytes 4-bit, CUDA | the 8B headline pair |

**Decision — TinyLlama rejected:** the brief suggests TinyLlama-1.1B draft + Llama-3.1-8B
target, but TinyLlama uses the Llama-2 tokenizer (32,000 vocab) while Llama-3.1 uses 128,256.
That pair fails the very ModelPair tokenizer validation the brief mandates. Correct headline
pair: **Llama-3.2-1B + Llama-3.1-8B** (shared tokenizer). Ungated alternative wired into the
same script: Qwen2.5-1.5B + Qwen2.5-7B-4bit.

## Decisions log

1. Repo root = `/Users/param/Documents/claude_projects/speculative_decoding_engine` (cwd), not a nested `speculative-decoding/` dir.
2. Hardware is 18 GB, not 32 GB → local pair is 0.5B + 1.5B; 7B-target local stretch run only if memory/time allow.
3. **All sampling math runs on CPU in float32** with an explicit `torch.Generator` — numerically stable, and bit-reproducible across CUDA/MPS/CPU.
4. **llama.cpp is fed HF-tokenizer token ids directly** (never llama.cpp's own tokenizer). One tokenizer = one source of truth; ModelPair validates id→text round-trips between backends.
5. Qwen pads `lm_head` differently across sizes (151936 vs 152064) with an identical tokenizer. Shared sampling width = `min(draft.vocab_size, target.vocab_size)`, validated ≥ `len(tokenizer)`.
6. Subagents are spawned as `general-purpose` with an explicit per-task model override (custom agent types in `.claude/agents/` register at session start, so they can't be used mid-session; the defs are authored anyway for reuse — see roster).
7. Prompt set is vendored (100 fixed instruction-style prompts) for offline reproducibility; no dataset download at benchmark time.
8. `pyproject.toml` dependency pins are finalized (exact `==` versions) after the env resolves, before the final commit; `pip install -e .` re-verified from a fresh venv at the end.
9. Environment quirk (documented for reproducibility): on this machine, pip-written `.pth` files land with the macOS `UF_HIDDEN` flag set, and Python 3.12's `site.py` skips hidden `.pth` files — which silently breaks editable installs (`ModuleNotFoundError` from scripts). Fix: `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`. Applied here; `scripts/setup_env.sh` does it automatically.
10. `interfaces.py` is **FROZEN** as of Wave A fan-out. No subagent may edit it. Any change requires the orchestrator to unfreeze, bump all blocks, and note it here. *(Announced frozen: yes.)*

## Subagent roster & model bindings

| Workstream | Block | Model | Rationale |
|---|---|---|---|
| sampling | 3 — rejection sampling | **opus** | mathematically critical |
| models | 1 — model abstraction | sonnet | systems plumbing; KV-cache consistency enforced by tests |
| core-loop | 2 — draft/verify loop | **opus** | correctness critical (alignment, cache rollback) |
| benchmark | 4 — harness + equivalence runner | sonnet | scaffolding + metrics |
| cli-reporting | 5 — CLI, report, plots, diagram | sonnet | scaffolding |
| code-review | §7 review pass | **opus** | adversarial review, fixes, re-run gate |

Sequencing: interfaces frozen → {sampling, models} in parallel → core-loop → {benchmark, cli-reporting} in parallel → orchestrator runs everything → review pass → final report.

## Correctness gate (non-negotiable)

1. **Unit gate** (`tests/test_sampling.py`): synthetic draft/target distributions; the emitted-token
   marginal of draft→accept/reject→adjusted-resample must equal the target distribution
   (chi-squared p > 0.01, KL ≈ 0, 50k+ trials, fixed seed). Pure math, no models.
2. **Decoder gate** (`tests/test_decoder.py`): mock models with exact distributions; greedy
   speculative == greedy target-only **exactly**; sampled speculative token frequencies match
   target-only (chi-squared).
3. **Model gate** (`scripts/run_gate.py` → `results/equivalence.json`, also
   `tests/test_equivalence.py -m slow`): real local pair, ~10k tokens speculative vs ~10k
   target-only (100 prompts × 100 tokens, T=1.0, seed 1234), chi-squared + KL on token
   frequencies; plus greedy T=0 exact-sequence check (5 prompts × 200 tokens).

If the gate fails: stop feature work, escalate to opus-class debug, fix sampling, re-run.

## Benchmark scale (local)

- Main: 30 prompts × 128 new tokens, baseline vs speculative (K=4), warmup 2 prompts, report mean ± std.
- K-sweep: K ∈ {1,2,4,6,8,10,12} × 10 prompts × 96 tokens.
- Gate: as above (~10k tokens per method).
- Every figure/table value traces to a file under `results/`.

## What ran where (live)

| Run | Machine | Models | Status / result |
|---|---|---|---|
| Unit + decoder gates | Mac (CPU) | synthetic/mock | PASS (sampling: p 0.19–0.96; decoder: p=0.706, greedy exact) |
| Model gate, sampled leg | Mac (MPS + Metal) | Qwen 0.5B fp16 + 1.5B q4_k_m | PASS: chi²=162.5, dof=200, **p=0.9756**, ~9.2k tokens/method, T=1.0, seeds 1234+i |
| Model gate, greedy leg | Mac (CPU fp32) | Qwen 0.5B + 1.5B, HF fp32 | PASS: 5/5 exact over ≤200 tokens (batch-invariant backend; see greedy_diagnosis.json) |
| Main benchmark + K-sweep (primary) | Mac (MPS + Metal) | 0.5B HF fp16 + 1.5B q4_k_m | baseline **73.5±6.3 tok/s**, spec K=4 **24.4 tok/s (0.33x)** — HF/MPS draft step (~30ms) slower than target step (13.6ms); acceptance 0.53 @K=4, monotone 0.76→0.27 over K=1..10 |
| All-GGUF config + sweep | Mac (Metal) | 0.5B q8_0 + 1.5B q4_k_m | baseline **74.0 tok/s**, spec best **64.9 tok/s @K=1 (0.88x)** — 1.5B target too fast for any draft to pay off; per-round overhead dominates |
| Stretch config + sweep | Mac (Metal) | 0.5B q8_0 + **7B q4_k_m** | baseline 23.2 tok/s, spec best 0.52x — llama.cpp Metal verify cost is ~LINEAR in batch size 2..7 (51/75/165/218 ms for 2/3/5/7 tokens; mat-vec kernels re-read all weights per position; kernel switch at batch≥8 flattens to ~141 ms). Parallel-verify premise broken on this backend; measured + documented |
| **mixed** config + sweep | Mac (Metal draft + MPS target) | 0.5B q8_0 (llama.cpp) + 1.5B **HF fp16 MPS** | baseline 28.1 tok/s, spec **43.0 @K=4 = 1.53×** (sweep) / 1.40× (main K=4). MPS GEMM verify is parallel-efficient (batch-5 = 1.29× batch-1, microbenched) |
| **mixed_3b** config + sweep | Mac (Metal draft + MPS target) | 0.5B q8_0 + **3B HF fp16 MPS** | baseline 16.9 tok/s, spec **27.2 @K=6 = 1.61×** (sweep) / **1.57× @K=4** (main). **Local speedup headline** |
| 8B headline | Colab T4 (scripts/colab_benchmark.py) | Llama-3.2-1B + Llama-3.1-8B-4bit (or ungated Qwen 1.5B+7B) | structured, not run here (no CUDA locally) |

## TodoList (live)

- [x] Probe machine, git init, scaffold dirs
- [x] PLAN.md
- [x] interfaces.py written + frozen
- [x] Env setup + weight downloads (torch 2.12.1 MPS, transformers 5.13.0, llama_cpp 0.3.33; all weights cached)
- [x] Wave A: Block 3 sampling (26 tests, unit gate p=0.19–0.96, KL≈2e-4) ∥ Block 1 models (15 tests incl. real-weight KV-consistency)
- [x] Wave B: Block 2 core loop (31 tests; mock distributional gate p=0.706, symKL 3.45e-3 over ~24k tokens; greedy exact-match green; real-model checkpoint: coherent output, EOS stop, 37.5% acceptance @T=0.8, 9.3 tok/s)
- [x] Wave C: Block 4 benchmark (25 tests) ∥ Block 5 CLI/reporting (16 tests; architecture.png/svg rendered via dot)
- [x] Integration: 106/106 fast tests green across all blocks
- [x] Validation checkpoint Block 2 (scripts/validate_decoder.py, real pair, K=4)
- [x] Validation checkpoint Block 1 (both models load; finite (1,S,151936) logits; top-1 " Paris" both; MPS + Metal confirmed)
- [~] Correctness gate: unit ✓ + decoder ✓ + 10k-token model gate:
  - Attempt 1 (all-primary backend): sampled leg **PASS** (chi²=162.5, dof=200, p=0.976, ~9.2k tokens/method); greedy leg FAIL 3/5 (divergences at tokens 42/43/58).
  - Investigation (scripts/diagnose_greedy.py → results/greedy_diagnosis.json): every divergence is an argmax flip at a near-tie (top1−top2 prob gaps 1.8e-3–5.8e-3); the llama.cpp Metal q4 target's logits differ by ~1e-1 between batched (verify-shaped) and single-token (baseline-shaped) evaluation of the SAME context — batching alone flips the argmax with no speculative machinery involved. The algorithm is exact; the backend is not batch-invariant. HF fp32 CPU measured batch-invariant to 4.3e-5.
  - Fix: greedy exact-match leg now runs on the HF fp32 CPU pair (`--greedy-backend hf_cpu32`, default; recorded in equivalence.json); sampled statistical leg stays on the real quantized pair.
  - **Attempt 2: GATE PASS** — sampled p=0.9756 (chi²=162.5, dof=200, ~9.2k tokens/method, quantized pair); greedy 5/5 exact over 200 tokens (CPU fp32 pair). results/equivalence.json.
- [x] Benchmarks: 5 configs × (main + K-sweep), 22 run JSONs + summary.json — primary/all_gguf/stretch_7b/mixed/mixed_3b
- [x] Figures: 5 data figures + architecture.png/svg (dot-rendered); throughput figure reworked to all-config speedup-vs-K; latency baseline bar de-confused; KL annotation fixed
- [x] README (measured headline: 1.61×@K=6 mixed_3b, gate p=0.9756 + greedy 5/5) + report.md + Colab script
- [x] CLI streaming demo verified end-to-end (found+fixed on_token arg-order bug in cli.py; stop-token no longer rendered)
- [x] Pin exact deps (torch 2.12.1 / transformers 5.13.0 / llama-cpp-python 0.3.33 ...)
- [x] Fresh-venv `pip install -e .` check — PASS (clean install, imports from neutral cwd, `spec-decode --help` works)
- [x] Review pass (opus) → REVIEW.md: 1 MEDIUM (report/gate schema drift — fixed), 2 LOW (README rounding — fixed; verify-latency traceability — closed via results/verify_batch_scaling.json). Paper-conformance PASS (exact); gate design judged sound; number traceability PASS. No engine code changed, so equivalence.json (p=0.9756) remains the valid gate artifact; all test suites re-verified (106 fast + 16 reporting + 7 slow).
- [x] Final commit + closing report
