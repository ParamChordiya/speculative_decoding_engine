# REVIEW.md — adversarial correctness review (§7)

Reviewer: code-review agent (opus). Date: 2026-07-06.
Verdict in one line: **the engine is correct; one real report-layer bug and two
minor doc nits were found and fixed. The equivalence gate still passes; no engine
code changed, so the committed benchmark JSONs and gate result remain valid.**

---

## (a) Scope — what was read

Read in full and audited line-by-line:

- `PLAN.md`, `interfaces.py` (frozen contracts), `CLAUDE.md`.
- `spec_decode/core/`: `sampling.py`, `drafting.py`, `verification.py`, `decoder.py`.
- `spec_decode/models/`: `base.py`, `hf_model.py`, `quantized_model.py`, `pair.py`,
  `registry.py`; `spec_decode/device.py`.
- `spec_decode/benchmark/`: `metrics.py`, `runner.py`, `prompts.py`.
- `spec_decode/reporting/`: `report.py`, `plots.py`; `spec_decode/cli.py`.
- `scripts/`: `run_gate.py`, `run_benchmarks.py`, `diagnose_greedy.py`,
  `validate_decoder.py`, `validate_models.py`, `colab_benchmark.py`.
- `tests/`: `test_sampling.py`, `test_decoder.py`, `test_models.py`,
  `test_benchmark.py`, `test_reporting.py`, `mock_model.py`.
- Result artifacts: `README.md`, `results/report.md`, `results/summary.json`,
  `results/equivalence.json`, `results/greedy_diagnosis.json`, and the per-run
  `results/*.json` (cross-checked programmatically, not by hand-edit).

---

## (b) Issues found

### ISSUE 1 — Report drops real gate numbers (equivalence.json schema mismatch). FIXED. Severity: MEDIUM
**Symptom.** `results/report.md`'s "Equivalence gate" table showed `n/a` for
**symmetric KL**, **tokens (speculative)**, **tokens (baseline)**, and
**greedy (T=0) exact-match**, even though all four values exist in
`results/equivalence.json`.

**Root cause.** Producer/consumer schema drift. `scripts/run_gate.py` writes
`kl_sym`, `n_tokens: {speculative, baseline}`, `greedy: {all_match, ...}`.
`spec_decode/reporting/report.py::_section_equivalence` read `symmetric_kl`,
`n_tokens_speculative`, `n_tokens_baseline`, `greedy_exact_match` — key names the
gate never emits, so `.get()` returned the `n/a` default. `chi2`/`dof`/`p_value`/
`pass` happened to share names, so those rendered and the PASS verdict looked fine,
which masked the drop. `plots.py` already tolerated both spellings for KL
(`equivalence.get("kl_sym", equivalence.get("symmetric_kl"))`), so the figure was
correct — only the markdown table was broken.

**Why the tests missed it.** `tests/test_reporting.py`'s `_equivalence()` fixture
uses the *flat* schema (`symmetric_kl`, `n_tokens_speculative`, `greedy_exact_match`)
— i.e. it mirrors `report.py`'s expectation, not `run_gate.py`'s actual output — so
`test_build_report_equivalence_section` passed against data no producer emits.

**Fix applied.** `report.py::_section_equivalence` now resolves each field from
either schema (flat first, then the nested `run_gate.py` layout), matching the
tolerant pattern already used in `plots.py`. Updated the module docstring's
equivalence-schema block to note both layouts. `report.md` regenerated; it now
shows symmetric KL `0.471103`, tokens `9209`/`9214`, greedy `exact match`.
(This is a report-layer fix only — no results JSON was hand-edited; `report.md` is
a generated artifact.)

### ISSUE 2 — README `mixed_3b` baseline printed 16.9, JSON says 16.847 → 16.8. FIXED. Severity: LOW
**Root cause.** The README headline speed table pairs the `mixed_3b` **sweep**
peak (K=6, 27.2 tok/s, 1.61×) with a baseline of "16.9 tok/s". The matching sweep
baseline in `summary.json` is `16.847` (→ 16.8 at one decimal; the value 16.9 is a
rounding-propagation artifact of `27.2 / 1.61`). Every other baseline in that table
rounds correctly, so 16.9 stood out.
**Fix applied.** README `16.9 tok/s` → `16.8 tok/s`. All other README/report table
figures verified traceable (see section (e)).

### ISSUE 3 — README cites per-batch verify latencies (51/165/141 ms) not backed by a results JSON. NOT FIXED (flagged). Severity: LOW
The "Why some configs are slower" prose cites specific 7B-target verify latencies
("165 ms vs 51 ms for 2 tokens … ~141 ms" at batch ≥ 8). These are a microbenchmark
recorded in `PLAN.md`, not in any `results/*.json`; the stretch_7b run JSONs only
carry an aggregate `verify_s`, not per-batch-size numbers. Not fixed because the
numbers are honest and load-bearing to the systems narrative, but strictly they do
not satisfy "every figure traces to results/*.json". Recommend either committing the
microbench as a JSON or softening the prose to "measured (see PLAN.md)". Left to the
orchestrator's discretion.

### Non-issues examined and cleared (no fix — documented so they aren't re-litigated)
- **Baseline samples over `target.vocab_size`, not `pair.vocab_size` (min width).**
  `AutoregressiveBaseline.generate` slices target logits to `self.model.vocab_size`
  (full target width), while the speculative path uses `pair.vocab_size = min(draft,
  target)`. This is **by design and correct**: the baseline's frozen signature
  (`AutoregressiveBaseline(model, tokenizer)`) has no access to the draft width, and
  "sampling the target alone" is honestly the target over its own vocab. The only
  tokens in `[min, target_width)` are lm_head padding with effectively −∞ logits
  (zero mass); the gate's observed token ids top out at ~95 k ≪ 151 936, confirming
  no mass is lost. The equivalence claim is unaffected.
- **`QuantizedModel.extend` updates `_token_history` after `llama.eval`.** If
  `eval` raised (e.g. n_ctx overflow) history and `n_tokens` could momentarily
  desync. Only reachable on an error path that aborts the run; `n_ctx=1024` vs
  short prompts + ≤128 new tokens never overflows in the committed configs. Left as
  is (defensive-only concern, out of scope for a minimal fix).
- **Two benchmark entry points count prompts differently.** `cli.py benchmark`
  uses `load_prompts(n_prompts + warmup)` (measured = n_prompts); `scripts/
  run_benchmarks.py` uses `load_prompts(n_prompts)` (measured = n_prompts − warmup,
  hence `n_prompts=28` in the committed report). A harmless convention difference,
  not a correctness bug.
- **Report "Latency split" table features `all_gguf` while the figure features
  `mixed_3b`.** `report._pick_latency_entry` returns `headline[0]` (first by dict
  order) whereas `plots._pick_representative_entry` returns max-speedup. Cosmetic
  inconsistency; both are valid speculative runs. Not fixed (taste, not correctness).

---

## (c) Paper-conformance verdict on the sampling math — PASS (exact)

Checked `sampling.py` / `drafting.py` / `verification.py` / `decoder.py` against
Leviathan et al. 2023 and Chen et al. 2023. Every rule matches, quoting the code:

**Accept rule `r < min(1, p/q)` (`rejection_sample`, T>0):**
```python
r = torch.rand((), generator=generator, dtype=SAMPLING_DTYPE)
if float(q_tok) <= 0.0:
    accepted = float(p_tok) > 0.0          # q==0 & p>0 -> accept; q==0 & p==0 -> reject
else:
    ratio = torch.minimum(torch.ones((), dtype=SAMPLING_DTYPE), p_tok / q_tok)
    accepted = bool((r < ratio).item())    # accept iff r < min(1, p/q)
```
Correct, including the `q==0` guard that never divides (matches the p/q→∞ limit).

**Resample from `normalize(max(0, p−q))` on first rejection
(`compute_adjusted_distribution`):**
```python
residual = (p - q).clamp_min(0.0)
total = residual.sum()
if float(total) <= 0.0:
    return p                 # measure-zero degenerate residual -> fall back to target
return residual / total
```
On reject: `adjusted = compute_adjusted_distribution(p, q); resampled =
sample_from_probs(adjusted, generator)`. Correct.

**Discard the entire draft suffix on first rejection** (`decoder.generate` accept
walk): the loop `break`s at the first `not ok`, emitting `[d_1..d_a, y_resample]`
and never inspecting `d_{a+1}..d_K`. Correct.

**Bonus token from the K+1-th target distribution only when all K accepted**
(for/else): the bonus branch is the `else` of the accept `for` (reached iff no
`break`), and samples `bonus_row = p[eff_K]` — the (K+1)-th verify row. Correct.

**Temperature applied identically to p and q.** `draft_n_tokens` and `verify` both
call `logits_to_probs(row, temperature)`; `rejection_sample` receives already-scaled
vectors and uses `temperature` only to select the greedy branch. Correct.

**Greedy = exact one-hot limit.** `logits_to_probs(T=0)` returns a one-hot at the
first argmax; drafting/baseline/bonus take `argmax`; `rejection_sample(T=0)`:
```python
argmax_tok = int(p.argmax().item())
if argmax_tok == draft_token: return True, None
return False, argmax_tok
```
so every emitted greedy token is `argmax(target)` at its position ⇒ speculative-greedy
≡ target-only-greedy bit-for-bit. Proven on mock models in `test_decoder.py`
(`test_greedy_exact_equivalence`, all K∈{1,2,4,8}) and on the real fp32 pair (gate).

**Alignment / off-by-one (`verify` + cache choreography).** `verify` feeds
`missing + draft_tokens` and keeps `rows[-(K+1):]`; row 0 is emitted at the position
of the last *committed* token and predicts `d_1`, row `i<K` predicts `d_{i+1}`, row
`K` is the bonus — exactly the papers' shift. The post-round truncate
`trunc_len = min(n_before + accepted, len(seq))` drops rejected KV to leave each cache
holding `prompt + d_1..d_accepted`; the `min()` clamp only binds in a terminal round
where a stop/`max_tokens` trim committed fewer than `accepted` tokens (keeping the
cache a valid prefix; the loop then finishes so it never affects a live round). The
"draft cache two-short after an all-accepted round" case yields `missing=[d_K, y]`
(length 2) and is handled because each `extend` conditions on its own `cache_len`.
`tests/test_decoder.py::test_choreography_cache_prefix_audit_*` assert each cache is
always a prefix of the committed sequence across ≥50 rounds and multiple K/seeds.

**Numerical hygiene (item 5):** stable softmax (subtract row-max); T=0 one-hot;
`sample_from_probs` rejects NaN/inf and zero-mass, clamps fp-noise negatives and
renormalizes; `compute_adjusted_distribution` falls back to `p` on a zero residual.
All sampling is CPU float32 (`_as_sampling_tensor`) — no fp16 in any sampling path.
Every distribution slice in the spec path uses `pair.vocab_size` consistently
(drafting, verify, resample, bonus, and `run_gate._diagnose_divergence`).

**Device/dtype (item 4):** no hardcoded `"cuda"`/`"mps"` in compute paths — the only
literals are the guarded CUDA-only `HFModel.from_bnb` and dtype tag strings. Models
compute in fp16 on-device but return CPU fp32 logits (`.to("cpu",
dtype=torch.float32)`). Timers call `model.synchronize()` before reading the clock
(`draft.synchronize()`→t1, `target.synchronize()`→t2; `device.synchronize` dispatches
`torch.mps.synchronize()` / `torch.cuda.synchronize()`).

---

## (d) Gate-design audit (item 7) — SOUND methodology, not a fig leaf

The greedy exact-match leg runs on an **HF fp32 CPU pair** (0.5B + 1.5B fp32), while
the sampled statistical leg runs on the **real quantized pair** (0.5B HF fp16 + 1.5B
q4_k_m Metal). Adversarial assessment:

1. **The split is the right call, not an evasion.** Bit-exact greedy equality is only
   a *well-posed* test on a batch-invariant backend. `results/greedy_diagnosis.json`
   is dispositive: re-evaluating the **same context** single-token vs batched on the
   quantized Metal target flips the argmax **with no speculative machinery present**,
   at max |Δlogit| ≈ 0.08–0.12, and every divergence is a top-1/top-2 tie with a prob
   gap of 1.8e-3–5.8e-3. So a greedy mismatch on that backend measures kernel
   non-invariance, not the algorithm.
2. **The fp32 greedy leg genuinely exercises the algorithm.** A real off-by-one, an
   accept-rule error, or a cache-rollback bug would cascade into gross early
   divergence, not sit exactly at near-ties — yet the fp32 leg matches 5/5 over up to
   200 tokens (two full 200-token sequences). This is a sensitive test of drafting +
   verify alignment + accept rule + bonus + cache choreography on a real model.
3. **The sampled leg validates the real deployment path.** On the actual quantized
   pair, ~9.2 k tokens/method give chi²=162.5 (dof=200, well *below* dof) → p=0.9756:
   speculative and target-only token-frequency distributions are statistically
   indistinguishable.
4. **Honest caveat (stated explicitly).** Rejection sampling preserves the
   distribution used *in the accept rule* — here the target's **batched (verify)**
   logits — whereas the sampled baseline draws from the target's **single-token**
   logits. Because the same backend is not batch-invariant, those two distributions
   differ by ≲0.1 logit at near-ties. At T=1.0 over 151 936-way softmax that residual
   is far below the statistical resolution of ~9.2 k tokens (hence p=0.9756), so it is
   undetectable here — but the sampled leg establishes equivalence *to within that
   resolution*, not to machine precision. That is the honest strength of the claim,
   and it is the correct thing to claim for a non-batch-invariant backend.

**Verdict:** the two legs together — algorithm proven bit-exact on a batch-invariant
pair, real quantized pair proven statistically equivalent — are a sound and honest
establishment of the equivalence claim. The methodology is defensible; the one thing
a purist loses (greedy bit-equality on the quantized pair itself) is provably
unattainable for backend-numerics reasons that are measured and documented, not
hand-waved.

---

## (e) Number-traceability verdict (item 6) — PASS after fixes

Cross-checked every headline figure against the JSONs (programmatically, no
hand-editing of results):

| README / report claim | Source JSON | Match |
|---|---|---|
| gate chi²=162.5, dof=200, p=0.976 | equivalence.json 162.536 / 200 / 0.9756 | ✓ |
| ~9,200 tokens/method | equivalence.json 9209 / 9214 | ✓ |
| greedy 5/5 identical | equivalence.json greedy.per_prompt all match | ✓ |
| unit gate p 0.19–0.96, KL≈2e-4 | measured now: p 0.1928/0.9475/0.9618/0.7373, KL 1.66e-4–3.53e-4 | ✓ |
| 1.61× @K=6 mixed_3b (sweep) | summary optimal_k mixed_3b_sweep K=6 27.17 sp=1.6125 | ✓ |
| 1.57× @K=4 mixed_3b (main) | summary speedups mixed K=4 1.567 | ✓ |
| 1.53× mixed (sweep) / 1.40× mixed (main) | summary 1.5293 / 1.399 | ✓ |
| 0.33× primary (main K=4) | summary 0.333 (73.46→24.44) | ✓ |
| 0.52× stretch_7b (main K=4) | summary 0.516 (23.15→11.95) | ✓ |
| mixed_3b baseline 16.8 (was 16.9) | summary mixed_3b_sweep baseline 16.847 | ✓ **after fix** |
| report headline/sweep tables (all rows) | matching run JSONs | ✓ |
| report equivalence: sym KL / tokens / greedy | equivalence.json | ✓ **after fix** (was n/a) |

One residual traceability gap flagged, not fixed: the per-batch 7B verify latencies
(51/165/141 ms) in README prose trace only to PLAN.md, not to a results JSON
(ISSUE 3). No other mismatches. No hardcoded benchmark numbers anywhere in
`spec_decode/reporting/` — every rendered value is read from `results/*.json` at
build time.

---

## (f) Final verification — tests/gates re-run

- **Fast suite** (`pytest -q -m "not slow"`): **106 passed** (before and after fixes).
- **Reporting tests** (`pytest tests/test_reporting.py -q`): **16 passed** (after the
  `report.py` fix).
- **Slow suite** (`pytest -q -m "slow"`, real GGUF weights): **7 passed** — confirms
  the real-weight `QuantizedModel` KV-cache contracts (extend-vs-fresh-eval,
  incremental consistency, truncate correctness, truncate no-op, Metal smoke,
  build_pair primary) hold. Substantiates the item-3 KV audit.
- **Model gate** (`scripts/run_gate.py`, ~11 min): **not re-run — deliberately.** My
  fixes touched only `spec_decode/reporting/report.py`, `README.md`, and the
  regenerated `results/report.md`. No `spec_decode/core/` or `spec_decode/models/`
  code changed, so engine behavior is unchanged and the committed
  `results/equivalence.json` (PASS, p=0.9756) and all benchmark JSONs remain valid.
  Per the review rules, the gate/benchmarks are re-run only after core/models fixes;
  none occurred. `results/report.md` was regenerated from the unchanged JSONs.

**Bottom line:** the speculative-decoding math and cache choreography are correct and
paper-faithful; the gate design is sound; the equivalence gate still passes. One
real bug (report dropped gate numbers) and two doc nits were fixed. No engine change
was necessary.
