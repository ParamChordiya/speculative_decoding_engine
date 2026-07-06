# Speculative Decoding — Benchmark Report

## Machine & configuration

- Platform: `macOS-26.5-arm64-arm-64bit`
- Device: `mps`
- Benchmark generated at: `2026-07-06T21:51:15.142015+00:00`
- Config `all_gguf`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf[gguf/ngl=-1]` backend=`QuantizedModel->QuantizedModel` T=0.8 max_tokens=128 seed=0 n_prompts=28
- Config `all_gguf_sweep`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf[gguf/ngl=-1]` backend=`QuantizedModel->QuantizedModel` T=0.8 max_tokens=96 seed=0 n_prompts=8
- Config `mixed_3b`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-3B-Instruct[fp16/mps]` backend=`QuantizedModel->HFModel` T=0.8 max_tokens=128 seed=0 n_prompts=28
- Config `mixed_3b_sweep`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-3B-Instruct[fp16/mps]` backend=`QuantizedModel->HFModel` T=0.8 max_tokens=96 seed=0 n_prompts=8
- Config `mixed`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-1.5B-Instruct[fp16/mps]` backend=`QuantizedModel->HFModel` T=0.8 max_tokens=128 seed=0 n_prompts=28
- Config `mixed_sweep`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-1.5B-Instruct[fp16/mps]` backend=`QuantizedModel->HFModel` T=0.8 max_tokens=96 seed=0 n_prompts=8
- Config `primary`: draft=`Qwen/Qwen2.5-0.5B-Instruct[fp16/mps]` target=`Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf[gguf/ngl=-1]` backend=`HFModel->QuantizedModel` T=0.8 max_tokens=128 seed=0 n_prompts=28
- Config `primary_sweep`: draft=`Qwen/Qwen2.5-0.5B-Instruct[fp16/mps]` target=`Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf[gguf/ngl=-1]` backend=`HFModel->QuantizedModel` T=0.8 max_tokens=96 seed=0 n_prompts=8
- Config `stretch_7b`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf[gguf/ngl=-1]` backend=`QuantizedModel->QuantizedModel` T=0.8 max_tokens=128 seed=0 n_prompts=28
- Config `stretch_7b_sweep`: draft=`Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf[gguf/ngl=-1]` target=`Qwen/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf[gguf/ngl=-1]` backend=`QuantizedModel->QuantizedModel` T=0.8 max_tokens=96 seed=0 n_prompts=8

## Headline: baseline vs speculative

| Config | K | Baseline tok/s (mean ± std) | Speculative tok/s (mean ± std) | Speedup | Acceptance rate | TTFT baseline | TTFT speculative |
|---|---|---|---|---|---|---|---|
| all_gguf | 4 | 73.99 ± 6.34 | 37.00 ± 4.74 | 0.50× | 52.4% | 0.125 | 0.248 |
| mixed_3b | 4 | 16.00 ± 0.71 | 25.07 ± 2.59 | 1.57× | 43.3% | 0.237 | 0.389 |
| mixed | 4 | 26.38 ± 2.70 | 36.91 ± 6.53 | 1.40× | 51.0% | 0.187 | 0.268 |
| primary | 4 | 73.46 ± 6.25 | 24.44 ± 3.10 | 0.33× | 53.4% | 0.122 | 0.307 |
| stretch_7b | 4 | 23.15 ± 2.16 | 11.95 ± 1.35 | 0.52× | 40.2% | 0.479 | 0.736 |

## K-sweep

Config: `all_gguf_sweep`  (T=0.8, max_tokens=96)

| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |
|---|---|---|---|
| 1 | 64.91 | 75.7% | 0.83× |
| 2 | 55.51 | 67.5% | 0.71× |
| 4 | 41.60 | 56.0% | 0.53× |
| 6 | 31.33 | 40.9% | 0.40× |
| 8 | 34.54 | 36.9% | 0.44× |
| 10 | 30.78 | 28.8% | 0.39× |
| 12 | 27.57 | 25.6% | 0.35× |

**Optimal K = 1** (tok/s = 64.91).

Config: `mixed_3b_sweep`  (T=0.8, max_tokens=96)

| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |
|---|---|---|---|
| 1 | 22.57 | 69.7% | 1.34× |
| 2 | 26.03 | 60.2% | 1.55× |
| 4 | 25.57 | 42.1% | 1.52× |
| 6 | 27.17 | 37.8% | 1.61× |
| 8 | 21.46 | 25.6% | 1.27× |
| 10 | 17.92 | 22.2% | 1.06× |
| 12 | 19.27 | 22.8% | 1.14× |

**Optimal K = 6** (tok/s = 27.17).

Config: `mixed_sweep`  (T=0.8, max_tokens=96)

| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |
|---|---|---|---|
| 1 | 32.42 | 74.4% | 1.15× |
| 2 | 42.22 | 69.4% | 1.50× |
| 4 | 43.02 | 53.8% | 1.53× |
| 6 | 37.28 | 41.9% | 1.33× |
| 8 | 37.12 | 39.9% | 1.32× |
| 10 | 26.92 | 27.7% | 0.96× |
| 12 | 25.06 | 27.1% | 0.89× |

**Optimal K = 4** (tok/s = 43.02).

Config: `primary_sweep`  (T=0.8, max_tokens=96)

| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |
|---|---|---|---|
| 1 | 46.02 | 76.0% | 0.59× |
| 2 | 35.37 | 65.5% | 0.45× |
| 4 | 24.19 | 53.3% | 0.31× |
| 6 | 16.37 | 39.3% | 0.21× |
| 8 | 15.17 | 32.3% | 0.19× |
| 10 | 12.65 | 27.4% | 0.16× |
| 12 | 14.19 | 32.3% | 0.18× |

**Optimal K = 1** (tok/s = 46.02).

Config: `stretch_7b_sweep`  (T=0.8, max_tokens=96)

| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |
|---|---|---|---|
| 1 | 25.29 | 70.8% | 1.01× |
| 2 | 21.01 | 55.9% | 0.84× |
| 4 | 12.77 | 41.8% | 0.51× |
| 6 | 10.42 | 31.5% | 0.42× |
| 8 | 13.87 | 26.4% | 0.55× |
| 10 | 12.62 | 20.6% | 0.50× |
| 12 | 13.04 | 18.6% | 0.52× |

**Optimal K = 1** (tok/s = 25.29).

## Equivalence gate

| Metric | Value |
|---|---|
| chi2 | 162.54 |
| dof | 200 |
| p-value | 0.9756 |
| symmetric KL | 0.471103 |
| tokens (speculative) | 9209 |
| tokens (baseline) | 9214 |
| greedy (T=0) exact-match | exact match |

**Overall verdict: PASS**

## Latency split (speculative run)

Run: `all_gguf_speculative_K4_T0.8_20260706T205633Z`

| Phase | Seconds | % of total |
|---|---|---|
| draft | 28.921 | 41.7% |
| verify | 33.725 | 48.7% |
| sampling | 1.791 | 2.6% |
| other | 4.879 | 7.0% |
