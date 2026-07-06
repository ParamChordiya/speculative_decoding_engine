# A Device-Agnostic Speculative Decoding Engine: Implementation and Empirical Analysis of Draft–Verify Acceleration on Consumer Hardware

**Abstract.** Single-stream autoregressive decoding of large language models is bound by memory bandwidth: each generated token requires one full forward pass through the target model, and successive passes cannot be parallelized. Speculative decoding restructures this computation — a small draft model proposes $K$ tokens autoregressively, and the target model scores all of them in one batched pass — while a rejection-sampling rule provably preserves the target model's output distribution. We present a from-scratch, device-agnostic (CUDA/MPS/CPU) implementation and an empirical study across five draft/target backend configurations on a consumer Apple-silicon laptop. Distribution equivalence is verified at three levels, culminating in a two-sample test over roughly 9,200 real-model tokens per method ($\chi^2 = 162.5$, $\mathrm{dof} = 200$, $p = 0.976$) and exact greedy-sequence agreement. The best configuration reaches a measured **1.61$\times$** wall-clock speedup at $K{=}6$, on an acceptance profile declining from 69.7% at $K{=}1$ to 37.8% at the optimum, while three of five configurations *decelerate* — because the draft fails to out-speed a small target, or because the quantized Metal backend executes "parallel" verification serially, an effect we isolate and quantify. The failures are as instructive as the successes: speculative decoding pays off only when verification is genuinely batch-parallel and the draft/target latency gap is real.

**Keywords:** speculative decoding, speculative sampling, LLM inference, rejection sampling, KV cache, quantization, Apple silicon, llama.cpp, Metal, MPS

---

## 1. Introduction

Generating text from a decoder-only transformer is a serial process. Producing token $t+1$ requires a forward pass conditioned on tokens $1..t$; producing token $t+2$ requires the output of that pass. No amount of parallel hardware removes this dependency chain — at batch size one, each decoding step reads essentially all model weights to produce a single token, so the process is bound by memory bandwidth rather than arithmetic throughput [5, 6]. A modern accelerator that can multiply matrices at hundreds of TFLOP/s spends a single-stream decode step mostly waiting on weight reads.

Speculative decoding [1, 2] attacks the dependency chain itself. The observation is that *verifying* a proposed continuation is parallelizable even though *generating* one is not: if some cheap process guesses the next $K$ tokens, the target model can score all $K$ positions in one forward pass, because every position's inputs are known in advance. A small draft model supplies the guesses; a carefully constructed accept/reject rule keeps only the prefix of guesses the target model "agrees with," and — critically — resamples the first rejected position from an adjusted distribution such that the overall output distribution is *mathematically identical* to sampling the target model alone. Acceleration therefore never trades away output quality; the only question is whether the bookkeeping costs less than the target passes it saves.

That question is usually answered on server-class GPUs. This paper answers it on consumer hardware — an Apple-silicon laptop with 18 GB of unified memory — where quantized inference runtimes, Metal compute kernels, and PyTorch's MPS backend interact in ways that can silently invalidate speculative decoding's premises. Our contributions:

- **A from-scratch, device-agnostic implementation.** A five-block engine (model abstraction, draft-verify loop, rejection sampling, benchmark harness, CLI) that runs unmodified on CUDA, MPS, and CPU, mixes backends freely (Hugging Face Transformers fp16, llama.cpp GGUF 4/8-bit), and performs all sampling arithmetic in float32 on the CPU with an explicit generator for cross-device reproducibility.
- **A verified distribution-equivalence result.** Correctness is gated, not assumed, at three levels: a 50,000-trial statistical test of the rejection-sampling rule against analytic ground truth; an end-to-end decoder test on deterministic mock models including bit-exact greedy agreement; and a real-model gate comparing about 9,200 speculative tokens against as many target-only tokens ($\chi^2$ two-sample test, $p = 0.976$). <!-- src: results/unit_gate.json, results/equivalence.json -->
- **An empirical $K$-sweep across five backend configurations,** measuring throughput, acceptance by draft position, time-to-first-token, latency decomposition, and peak memory. The sweep surfaces two failure modes that we isolate with targeted microbenchmarks: a draft that is slower per step than a small quantized target, and a quantized Metal backend whose verification cost grows *linearly* in batch size for batches of 2–7 because it executes matrix–vector kernels per position. <!-- src: results/summary.json, results/verify_batch_scaling.json, results/mps_batch_scaling.json -->

## 2. Background and Related Work

**Autoregressive decoding is latency-bound.** A decoder-only transformer with cached keys and values performs, per generated token, one matrix–vector-shaped pass over its weights. At batch size one the arithmetic intensity of this pass is far below the compute/bandwidth break-even of modern accelerators, so step latency approaches (weights read) / (memory bandwidth) — the *memory-bandwidth-bound* regime. Larger batches amortize the weight reads across many streams and move inference toward the *compute-bound* regime; this is exactly the lever that serving-side optimizations pull. Continuous batching schedules many concurrent requests at iteration granularity [6], and PagedAttention partitions KV-cache memory into paged blocks so those batches fit [5]. Both raise *throughput* across requests; neither shortens the latency of a single stream, which is the setting this paper targets.

**Orthogonal accelerations.** Weight quantization — GPTQ's second-order one-shot approach [7], AWQ's activation-aware scaling [8], NF4 4-bit data types [9], and llama.cpp's k-quant formats [13] — shrinks the weights that each step must read and is fully composable with speculative decoding: our target models are 4-bit quantized. Knowledge distillation [15] transfers a large model's behavior into a smaller one; it changes the model rather than the decoding procedure, and (unlike speculative decoding) offers no guarantee of matching the large model's distribution.

**Speculative decoding.** Blockwise parallel decoding [3] first exploited the verify-in-parallel observation, using auxiliary prediction heads and exact-match acceptance for greedy decoding. Leviathan et al. [1] and Chen et al. [2] independently generalized this to *sampling* with a modified rejection rule that preserves the target distribution exactly (Section 3), using a separate small draft model. Follow-on work varies the draft source: Medusa [4] attaches several additional decoding heads to the target model itself and verifies a *tree* of candidates under a purpose-built attention mask; self-speculative approaches such as Draft & Verify [14] skip layers of the target to draft, requiring no second model. We implement the two-model formulation of [1, 2] because it cleanly separates the mathematical guarantee (rejection sampling) from the systems question (when do the economics work), which is the object of our study.

## 3. Method

### 3.1 Setting and notation

Let $p(\cdot \mid s)$ denote the target model's next-token distribution given context $s$, and $q(\cdot \mid s)$ the draft model's. Both are computed as temperature-scaled softmaxes over a shared vocabulary $V$; the same temperature $T$ is applied to both. One round of speculative decoding proceeds:

1. **Draft.** Sample $K$ tokens autoregressively from the draft: $x_i \sim q(\cdot \mid s + x_1..x_{i-1})$ for $i = 1..K$, retaining each full distribution $q_i$.
2. **Verify.** Run the target once over the $K$ new positions (with its KV cache covering $s$), obtaining $K{+}1$ distributions: $p_i = p(\cdot \mid s + x_1..x_{i-1})$ for $i = 1..K$, plus the *bonus* distribution $p_{K+1} = p(\cdot \mid s + x_1..x_K)$.
3. **Accept/reject.** Walk $i = 1..K$: draw $r_i \sim \mathrm{Uniform}(0,1)$ and accept $x_i$ iff

$$r_i < \min\!\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right).$$

   At the first rejection, position $a{+}1$, discard $x_{a+1}..x_K$ and emit one replacement token drawn from the *adjusted* distribution

$$p'_{a+1}(x) = \frac{\max\!\big(0,\; p_{a+1}(x) - q_{a+1}(x)\big)}{\sum_{y \in V} \max\!\big(0,\; p_{a+1}(y) - q_{a+1}(y)\big)}.$$

4. **Bonus.** If all $K$ drafts are accepted, emit one extra token sampled from $p_{K+1}$ — free, because that distribution was already computed by the verify pass.

The round emits between $1$ and $K{+}1$ tokens for exactly one target pass and $K$ draft steps; the loop repeats until an end-of-sequence token or a length budget.

### 3.2 Why the output distribution equals the target's

*Proof sketch (single position; [1, 2]).* Fix a context and abbreviate $p, q$ for the target and draft distributions there. The emitted token $Y$ is either an accepted draft or an adjusted resample. For any token $y$:

$$\Pr[Y = y,\ \text{accept}] \;=\; q(y)\cdot\min\!\left(1, \frac{p(y)}{q(y)}\right) \;=\; \min\big(p(y),\, q(y)\big).$$

The total rejection probability is $1 - \sum_z \min(p(z), q(z)) = \sum_z \max(0, p(z) - q(z))$, which is exactly the normalizer of $p'$, so

$$\Pr[Y = y,\ \text{reject}] \;=\; \left[\textstyle\sum_z \max(0, p(z)-q(z))\right] \cdot p'(y) \;=\; \max\big(0,\, p(y) - q(y)\big).$$

Summing the two cases gives $\Pr[Y = y] = \min(p,q)(y) + \max(0, p-q)(y) = p(y)$. $\square$

Induction over positions extends this to sequences: conditioned on any committed prefix, the next emitted token is distributed as $p(\cdot \mid \text{prefix})$ — whether it arrives as an accepted draft, a resample, or a bonus draw (the bonus is a direct sample from $p_{K+1}$). The marginal process is therefore indistinguishable from autoregressive sampling of the target alone.

**Greedy special case.** As $T \to 0$ both distributions collapse to one-hot argmax vectors, and the general rule degenerates to: accept iff $\arg\max p_i = x_i$, else emit $\arg\max p_i$. Our implementation treats $T{=}0$ explicitly (no RNG is consumed), and the general-rule-on-one-hots equivalence is unit-tested.

**Expected yield.** Under the idealized assumption of a position-independent acceptance rate $\alpha$, a round emits $(1-\alpha^{K+1})/(1-\alpha)$ tokens in expectation [1]. Measured acceptance in fact *decays* with draft position (Section 6.2), so this expression is an upper bound that becomes loose as $K$ grows — one of the two reasons large $K$ underperforms in practice.

## 4. Implementation

![Figure 1: System architecture. The five blocks and the draft→verify→accept loop, with the reject→resample branch drawn explicitly. Rendered from `diagrams/architecture.dot` via Graphviz.](../results/figures/architecture.png)

The engine is organized as five blocks (Figure 1) coded against a frozen interface file that fixes every shared signature, the KV-cache choreography, and the benchmark JSON schema before any block was written — which allowed the blocks to be developed in parallel without integration drift.

**Model abstraction.** A `SpecModel` interface exposes a stateless `forward` and a stateful incremental API: `extend(tokens) -> logits` appends tokens to the model's KV cache and returns full-vocabulary logits for the new positions; `truncate_cache(n)` rolls the cache back (a no-op when already shorter — the contract that makes post-rejection cleanup uniform). Two implementations exist. `HFModel` wraps any Hugging Face causal LM with a `DynamicCache`, cropping it in place on rollback. `QuantizedModel` wraps llama.cpp: the KV rollback sets `n_tokens` and explicitly removes stale cache entries via the current `kv_cache_seq_rm` API, and — essential for correctness — the runtime is configured with `logits_all=True` so *full-vocabulary* logits are available at every drafted position, not just the final one; rejection sampling is impossible with top-k-truncated outputs. Both wrappers pass a KV-consistency test battery: after any extend/truncate sequence, logits must match a fresh evaluation of the same tokens.

**One tokenizer.** The draft's Hugging Face tokenizer is the single source of truth; llama.cpp receives token ids directly and never re-tokenizes. Pair construction validates tokenizer identity across backends (vocabulary comparison for HF–HF pairs; id→text round-trips for HF–GGUF pairs) and computes the shared sampling width as the minimum of the two logit widths, since model families pad their output layers differently. This validation exists because plausible-looking pairs fail it: TinyLlama [12] uses a 32,000-token Llama-2 vocabulary and cannot legally pair with Llama-3.1's 128,256-token one, which is why our CUDA headline script pairs Llama-3.2-1B with Llama-3.1-8B [11] instead.

**Numerics and reproducibility.** All sampling mathematics — temperature scaling, the accept test, the adjusted-distribution construction, multinomial draws — executes on CPU in float32 through an explicit `torch.Generator`, regardless of where the models run. Model wrappers return CPU float32 logits at their boundary. This costs microseconds per round (Section 6.4) and buys bit-reproducible runs across CUDA, MPS, and CPU, immunity to fp16 underflow in probability space, and a well-defined division in $p/q$ (with the $q = 0$ edge cases handled explicitly).

**Cache choreography.** Between rounds both models' caches hold a prefix of the committed sequence; each round extends the draft cache with the uncached suffix, extends the target cache once with (last committed token + all $K$ drafts), takes the last $K{+}1$ logit rows — the alignment where row $i$ predicts draft token $i{+}1$ — and truncates both caches back to the accepted length after the accept walk. Getting the "last $K{+}1$ rows" alignment wrong is the classic off-by-one in speculative decoders; it is pinned by mock-model tests in which any misalignment breaks a cache-prefix invariant assertion.

**Device handling.** A single `get_device()` helper selects CUDA/MPS/CPU; timers call a device-appropriate synchronize before reading the clock. The same benchmark scripts run unmodified on a CUDA machine; a self-contained Colab script reproduces the benchmark JSON schema for the 8B-class pairing (Llama-3.2-1B fp16 draft + Llama-3.1-8B 4-bit target via bitsandbytes NF4 [9]).

## 5. Experimental Setup

**Hardware and software.** All measurements in this paper were produced on one consumer machine: an Apple-silicon (M3-class, arm64) laptop with 18 GB of unified memory, macOS 26.5; Python 3.12.2, PyTorch 2.12.1 (MPS backend), Transformers 5.13.0, llama-cpp-python 0.3.33 (Metal). No CUDA device was available; the 8B-class configuration is provided as a runnable Colab-T4 script that emits the identical results schema, but its numbers are deliberately absent from this paper because they were not measured here.

**Models.** All local pairs draw from the Qwen2.5 instruct family [10], which shares one tokenizer across sizes: Qwen2.5-0.5B (draft; HF fp16 or GGUF q8_0), and targets Qwen2.5-1.5B (GGUF q4_k_m or HF fp16), Qwen2.5-3B (HF fp16), Qwen2.5-7B (GGUF q4_k_m). Five configurations cover the backend cross-product:

| Config | Draft (backend) | Target (backend) |
|---|---|---|
| `primary` | 0.5B fp16 (Transformers, MPS) | 1.5B q4_k_m (llama.cpp, Metal) |
| `all_gguf` | 0.5B q8_0 (llama.cpp, Metal) | 1.5B q4_k_m (llama.cpp, Metal) |
| `stretch_7b` | 0.5B q8_0 (llama.cpp, Metal) | 7B q4_k_m (llama.cpp, Metal) |
| `mixed` | 0.5B q8_0 (llama.cpp, Metal) | 1.5B fp16 (Transformers, MPS) |
| `mixed_3b` | 0.5B q8_0 (llama.cpp, Metal) | 3B fp16 (Transformers, MPS) |

**Prompts.** A fixed, vendored set of 100 instruction-style prompts (48–788 characters; explanation, summarization-with-passage, reasoning, coding, how-to, comparison, and creative categories) is versioned in the repository for offline reproducibility; no benchmark-time dataset download occurs. Prompts are chat-templated identically for both decoding paths. <!-- src: spec_decode/benchmark/prompts_data.json -->

**Protocol.** Main benchmarks: the first 30 prompts, 2 used as untimed warm-up (28 recorded), 128 new tokens per prompt, $T = 0.8$, $K = 4$, per-prompt seed $= \text{prompt index}$. $K$-sweeps: 10 prompts (2 warm-up), 96 tokens, $K \in \{1, 2, 4, 6, 8, 10, 12\}$. Equivalence gate: 100 prompts $\times$ 100 tokens per method at $T = 1.0$, seeds $1234{+}i$, plus a greedy leg of 5 prompts $\times$ up to 200 tokens at $T = 0$. Every run writes a JSON artifact; every number below cites its artifact. <!-- src: results/*.json -->

**Metrics.** *Throughput*: generated tokens / wall-clock per prompt, reported mean $\pm$ std across recorded prompts, with a device synchronize before each clock read. *TTFT*: start of generation to the first committed token (for speculative decoding this includes the first full draft+verify round). *Acceptance rate*: accepted draft tokens / drafted tokens, pooled over the run; *positional acceptance* is the same statistic restricted to draft position $i$. *Latency split*: draft / verify / sampling / other wall-time per generated token, from per-round timers. *Peak memory*: process-wide high-water RSS (`ru_maxrss`); as a high-water mark it is non-decreasing across runs in one process, so per-config values are upper bounds. VRAM is absent because no CUDA device was present.

## 6. Results

### 6.1 Distribution equivalence (the correctness gate)

Three levels of verification, from algebra to real models:

**Level 1 — the sampling rule in isolation.** For four synthetic $(p, q)$ families over a 30-token vocabulary (uniform-Dirichlet, heavy-tailed, near-identical, mismatched concentration), 50,000 trials of draw-from-$q$ → accept/reject → adjusted-resample were compared against the analytic target $p$. Goodness-of-fit $p$-values were 0.652, 0.260, 0.225, and 0.978, with $\mathrm{KL}(\hat{p} \,\|\, p) \le 3.5{\times}10^{-4}$ in all cases — the emitted marginal is statistically indistinguishable from $p$. <!-- src: results/unit_gate.json (sampling_gate) -->

**Level 2 — the full decoder on deterministic mock models.** With draft and target implemented as fixed stochastic matrices (vocabulary 48), pooling 1,000 seeded generations of 25 tokens per method gave a two-sample $\chi^2 = 67.0$ ($\mathrm{dof} = 47$, $p = 0.029$, above the 0.01 gate threshold and consistent with the null) over 20,950 tokens per method, and greedy decoding produced *bit-identical* sequences to the baseline for every $K \in \{1, 2, 4, 8\}$. <!-- src: results/unit_gate.json (decoder_gate) -->

**Level 3 — real models.** Using the `primary` pair, 100 prompts $\times$ 100 tokens at $T = 1.0$ produced 9,209 speculative and 9,214 baseline tokens under matched seeds. A two-sample $\chi^2$ test over 201 frequency bins (binned so every expected count $\ge 5$) gives

$$\chi^2 = 162.5,\quad \mathrm{dof} = 200,\quad p = 0.976$$

— no detectable difference between the speculative output distribution and target-only sampling. The greedy leg produced exactly identical token sequences on 5/5 prompts (200, 122, 147, 200, 200 tokens; the shorter two stopped at EOS in both paths). <!-- src: results/equivalence.json -->

![Figure 2: Token-frequency overlay for the top-200 tokens by combined count, speculative vs. target-only, log scale, annotated with the test statistics. The two curves are visually and statistically indistinguishable.](../results/figures/token_frequency_overlay.png)

Two honest footnotes. First, the reported smoothed symmetric KL (0.471) is dominated by add-0.5 smoothing over the sparse union support (about 9,200 samples spread over thousands of token types); the calibrated instrument is the binned $\chi^2$. Second, the greedy leg runs both paths on an fp32-CPU backend. The reason is measured, not asserted: on the quantized Metal backend, evaluating the *same context* with the final tokens in a batch of five versus one at a time shifts logits by up to roughly 0.1 — enough to flip the argmax at near-ties (observed top-1/top-2 probability gaps of $1.8{\times}10^{-3}$–$5.8{\times}10^{-3}$), with no speculative machinery involved. Batch-invariance of logits is a *backend* property that bit-exact greedy comparison presupposes; fp32 CPU exhibits it, the quantized Metal path does not. <!-- src: results/greedy_diagnosis.json -->

### 6.2 Throughput, speedup, and the $K$-sweep

![Figure 3: Baseline vs. speculative throughput per configuration (main runs, $K{=}4$, 128 tokens, 28 prompts), speedup factors labeled.](../results/figures/speedup_bar.png)

**Table 1 — main results** ($K = 4$, $T = 0.8$, 128 new tokens, mean $\pm$ std over 28 prompts). <!-- src: results/{primary,all_gguf,stretch_7b,mixed,mixed_3b}_{baseline,speculative}_*.json aggregates; speedups from results/summary.json -->

| Config | Baseline tok/s | Speculative tok/s | Speedup | Acceptance | TTFT base (s) | TTFT spec (s) | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|
| `mixed_3b` | 16.00 ± 0.71 | **25.07 ± 2.59** | **1.57×** | 43.3% | 0.237 | 0.389 | 5.62 |
| `mixed` | 26.38 ± 2.70 | 36.91 ± 6.53 | 1.40× | 51.0% | 0.187 | 0.268 | 4.06 |
| `all_gguf` | 73.99 ± 6.34 | 37.00 ± 4.74 | 0.50× | 52.4% | 0.125 | 0.248 | 3.45 |
| `stretch_7b` | 23.15 ± 2.16 | 11.95 ± 1.35 | 0.52× | 40.2% | 0.479 | 0.736 | 5.90 |
| `primary` | 73.46 ± 6.25 | 24.44 ± 3.10 | 0.33× | 53.4% | 0.122 | 0.307 | 3.14 |

![Figure 4: Speedup versus $K$ for all five configurations, each normalized by its own autoregressive baseline (sweep runs: 96 tokens, 8 recorded prompts). Only the two configurations with a Transformers-on-MPS target rise clearly above 1.0×.](../results/figures/throughput_vs_k.png)

**Table 2 — $K$-sweep for the best configuration** (`mixed_3b`: 0.5B q8_0 draft, 3B fp16 MPS target; 96 tokens, 8 prompts; baseline 16.85 ± 0.07 tok/s). <!-- src: results/mixed_3b_sweep_*.json; speedups from results/summary.json -->

| $K$ | tok/s | Acceptance | Speedup |
|---|---|---|---|
| 1 | 22.57 ± 1.09 | 69.7% | 1.34× |
| 2 | 26.03 ± 1.60 | 60.2% | 1.55× |
| 4 | 25.57 ± 1.93 | 42.1% | 1.52× |
| **6** | **27.17 ± 4.70** | 37.8% | **1.61×** |
| 8 | 21.46 ± 3.22 | 25.6% | 1.27× |
| 10 | 17.92 ± 2.71 | 22.2% | 1.06× |
| 12 | 19.27 ± 4.57 | 22.8% | 1.14× |

The measured optimum is $K = 6$ at 1.61×, but the honest reading of Table 2 is a *plateau*: $K \in \{2, 4, 6\}$ all deliver 1.52–1.61× and their standard deviations overlap (K=6's std of 4.70 tok/s spans the K=2 mean); beyond the plateau, throughput decays as acceptance collapses. The companion configuration `mixed` peaks at $K = 4$ (43.02 tok/s, 1.53×) with the same plateau shape. The three configurations below 1.0× in Figure 4 decelerate at nearly *every* $K$ (`stretch_7b` only ties its baseline, 1.01×, at $K{=}1$); Sections 6.4–6.5 show precisely why. <!-- src: results/summary.json optimal_k -->

### 6.3 Acceptance by draft position

![Figure 5: Acceptance rate by draft position within $K{=}4$ rounds (`all_gguf` run shown; the `primary` and `mixed_3b` profiles in the text follow the same monotone decline). Position 1 is accepted far more often than position 4 — the signature of compounding draft/target divergence.](../results/figures/acceptance_by_position.png)

For the `primary` main run, positional acceptance falls monotonically: 75.4%, 57.7%, 44.7%, 35.9% for positions 1–4; for `mixed_3b` (a larger draft/target quality gap): 66.4%, 48.0%, 34.8%, 24.2%. <!-- src: results/time-of-run aggregates: primary_speculative_K4 accept_by_position; mixed_3b_speculative_K4 accept_by_position --> This shape is the mechanism behind the $K$-sweep: each additional draft position is conditioned on a longer *unverified* prefix, so its acceptance probability is roughly the product of survival through all earlier positions times a decreasing marginal agreement. Sweep-level pooled acceptance tells the same story from another angle, declining from 69.7% at $K{=}1$ to 22.8% at $K{=}12$ for `mixed_3b`. The practical consequence: the marginal value of drafting token $K{+}1$ shrinks geometrically, while its cost (one more draft step, one more verify position) is constant or growing — producing an interior optimum in $K$.

### 6.4 Where the time goes

![Figure 6: Per-token latency decomposition for the best configuration (`mixed_3b`, $K{=}4$) against its baseline.](../results/figures/latency_breakdown.png)

For `mixed_3b` at $K = 4$: 40.0 ms per generated token, split into draft 12.7 ms, verify 23.7 ms, sampling 0.88 ms, other 2.8 ms — against a 62.0 ms/token baseline (the reciprocal of 16.0 tok/s plus prompt prefill amortization). Two facts matter. First, *sampling overhead is negligible* (2.2% of wall time), vindicating the CPU-float32 design: correctness-critical math need not live on the accelerator. Second, the engine spends 32% of its time drafting — at 8.5 ms per draft step against the 3B target's roughly 60 ms verify round, the draft is cheap enough that even a 42% acceptance rate at $K{=}4$ nets a large win. <!-- src: results/time_splits_main.json (mixed_3b) -->

The same decomposition explains the `primary` failure: its Transformers-fp16-on-MPS draft costs 18.0 ms *per draft step* — more than the llama.cpp 1.5B target's entire 13.6 ms baseline step. A draft slower than its target cannot produce speedup at any $K$ or acceptance rate; framework per-step overhead (Python dispatch, MPS kernel launch) dominates model size at this scale. Swapping the same 0.5B draft to llama.cpp q8_0 (8.4 ms/step, `all_gguf`) fixes the draft but still loses — for the reason below. <!-- src: results/time_splits_main.json (primary, all_gguf) -->

### 6.5 When "parallel" verification is not parallel

Speculative decoding's arithmetic rests on one systems assumption: scoring $K{+}1$ known positions costs roughly one decode step, not $K{+}1$. On the quantized Metal backend, that assumption is measurably false for the relevant batch sizes. Verify cost per round on the 7B q4_k_m target grows nearly linearly — 51.0 ms for a 2-token pass, 74.7 ms for 3, 164.9 ms for 5, 218.5 ms for 7 — then *drops* to a flat 141–142 ms at batches of 9–13, the signature of a kernel-path switch: below the threshold, llama.cpp's Metal path executes quantized matrix–*vector* products per position, re-reading the weights each time; above it, a matrix–matrix kernel reads the weights once. <!-- src: results/verify_batch_scaling.json --> By contrast, the Transformers-MPS backend extends its cache with 5 tokens in 42.3 ms versus 35.2 ms for one token — a 1.20× ratio, i.e., genuinely batch-parallel. <!-- src: results/mps_batch_scaling.json -->

This single backend property cleanly partitions Figure 4: the two configurations whose *verifier* runs on torch-MPS GEMM sit above 1.0×; the three whose verifier is llama.cpp-Metal at batch sizes 2–7 sit below it, regardless of how favorable their draft economics are. `stretch_7b` is the sharpest illustration: a textbook-asymmetric pair (8.5 ms draft steps against a 43 ms/token target) that still *halves* throughput at $K{=}4$ because each 5-token verify pass costs nearly four single-token steps. <!-- src: results/time_splits_main.json (stretch_7b), results/verify_batch_scaling.json -->

## 7. Discussion

**Why the optimal $K$ sits where it does.** Three forces set the optimum. (i) The geometric decay of positional acceptance (Section 6.3) means no single constant $\alpha$ reproduces a round's yield in the idealized $(1-\alpha^{K+1})/(1-\alpha)$: measured yield for `mixed_3b` at $K{=}4$ is $2917/1084 \approx 2.7$ tokens per round, above the $\approx 1.7$ that the pooled rate $\alpha = 0.43$ gives in that formula, because the pooled average understates the high early-position acceptance (66.4% at position 1) that dominates a round while later positions (24.2% at position 4) add little. <!-- src: results/time_splits_main.json (mixed_3b gen_tokens/rounds) --> (ii) Draft cost grows linearly in $K$ (8.5 ms per step). (iii) Verify cost grows with batch size — mildly on MPS, brutally on quantized Metal. On the MPS-verifier configurations these forces balance at $K \in [2, 6]$; on the Metal-verifier configurations force (iii) is so strong that the optimum collapses to $K = 1$ (or, equivalently, to not speculating at all). A useful rule of thumb from Table 2: past the point where pooled acceptance drops below roughly 40%, additional $K$ hurts.

**Where the overhead lives.** Across all five configurations, rejection-sampling arithmetic is under 1 ms per generated token — the mathematically delicate part of speculative decoding is computationally free. The engineering-relevant costs are the two systems terms: per-step framework overhead in the draft loop, and the batch-scaling behavior of the verifier. Both are properties of the *runtime*, not the algorithm, and both flipped configurations between speedup and slowdown in our measurements. We suggest that implementations report a draft-step/target-step latency ratio and a verify-batch scaling curve alongside acceptance rates; without them, acceptance is uninterpretable as a predictor of speedup.

**Limitations.** (1) All results are single-stream, batch-size-one, on one consumer machine; server-side batching changes the economics entirely, and our wall-clock constants are specific to Apple-silicon Metal/MPS kernels as of the pinned software versions. (2) Acceptance rates are properties of the specific draft/target pair (same family, instruction-tuned, $T = 0.8$); different families, temperatures, or domains will shift every curve. (3) The 8B-class pairing is provided as a Colab script but was not executed for this paper; no numbers are claimed for it. (4) The sampled-leg equivalence test has the statistical resolution of about 9,200 tokens per method — it bounds, rather than eliminates, distributional deviation; the exact result is established analytically (Section 3.2) and bit-exactly in the greedy limit. (5) The greedy real-model leg required an fp32-CPU backend because quantized-Metal logits are not batch-invariant; we report this as a measured backend property, but it means bit-exact greedy equivalence on the quantized backend itself is unattainable *by any implementation* whose baseline and verifier use different batch shapes. (6) Peak-memory figures are process-wide high-water marks and thus upper bounds per configuration. (7) Sweep points use 8 recorded prompts; adjacent-$K$ differences within one standard deviation (e.g., the $K{=}2$–$6$ plateau) should be read as ties.

## 8. Conclusion and Future Work

We built a speculative decoding engine from scratch, proved — statistically at three levels, and bit-exactly in the greedy limit — that it preserves the target model's output distribution, and measured when it actually pays on consumer hardware. The headline is a 1.61× single-stream speedup at $K{=}6$ (plateau 1.52–1.61× across $K{=}2$–$6$) with a 0.5B-draft/3B-target pair; the anti-headline is that three plausible configurations decelerate, for two measured reasons that have nothing to do with the algorithm: a draft whose per-step framework overhead exceeds a small target's entire decode step, and a quantized backend that verifies serially below batch size 8. The guarantee is free; the speedup is a systems property.

Future work follows directly. *Continuous batching* [6] interacts with speculation non-trivially — accepted-length variance de-synchronizes streams within a batch. *Tree verification* (Medusa-style [4]) amortizes one verify pass over multiple candidate continuations, raising expected yield at fixed verify cost — particularly attractive where verify passes are expensive. *Adaptive $K$* could exploit the strong per-round acceptance signal we observe (positional decay curves in Section 6.3) to shrink $K$ when recent acceptance drops, harvesting the plateau without paying the tail. *Self-speculation* [14] removes the second model entirely, which matters on memory-constrained devices like the 18 GB machine used here. Finally, the Colab script ships with the repository precisely so that the 8B-class CUDA measurement — where batched verification is known to be parallel-efficient — can be added to this paper's tables by anyone with a free T4.

---

## Originality note

All prose in this paper is original writing. No sentence or distinctive phrasing is reproduced from the cited works or any other source; external *ideas* are attributed via the numbered citations. All equations are typeset fresh for this paper. All figures are generated by this project's own code from this project's own measurements, and every empirical value is traceable to a specific artifact under `results/` in the accompanying repository (source annotations are embedded as comments in this document's Markdown). The two candidate values that could not be traced to a measurement artifact were removed or re-measured into artifacts (`results/mps_batch_scaling.json`, `results/time_splits_main.json`, `results/unit_gate.json`) before inclusion.

## References

[1] Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. arXiv:2211.17192.

[2] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318, 2023.

[3] M. Stern, N. Shazeer, J. Uszkoreit. *Blockwise Parallel Decoding for Deep Autoregressive Models.* NeurIPS 2018. arXiv:1811.03115.

[4] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, T. Dao. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML 2024. arXiv:2401.10774.

[5] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, I. Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. arXiv:2309.06180.

[6] G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.

[7] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023. arXiv:2210.17323.

[8] J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, S. Han. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys 2024. arXiv:2306.00978.

[9] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. arXiv:2305.14314.

[10] Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024. Model weights: Hugging Face model cards for Qwen2.5-{0.5B,1.5B,3B,7B}-Instruct.

[11] A. Grattafiori et al. (Meta). *The Llama 3 Herd of Models.* arXiv:2407.21783, 2024. Model weights: Hugging Face model cards for Llama-3.2-1B-Instruct and Llama-3.1-8B-Instruct.

[12] P. Zhang, G. Zeng, T. Wang, W. Lu. *TinyLlama: An Open-Source Small Language Model.* arXiv:2401.02385, 2024.

[13] G. Gerganov et al. *llama.cpp: LLM inference in C/C++.* Software, https://github.com/ggml-org/llama.cpp.

[14] J. Zhang, J. Wang, H. Li, L. Shou, K. Chen, G. Chen, S. Mehrotra. *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding.* arXiv:2309.08168, 2023.

[15] G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* NIPS Deep Learning Workshop 2014. arXiv:1503.02531.
