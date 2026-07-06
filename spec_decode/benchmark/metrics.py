"""Aggregation of GenerationResults into the frozen benchmark JSON schema.

See interfaces.py "Benchmark JSON schema" docstring section -- that section is
the contract this module must produce EXACTLY. Nothing here reads or writes
any hardcoded benchmark number (CLAUDE.md); every figure comes from the
GenerationResult objects the caller hands in.

Timing hygiene: we do NOT take our own wall-clock timestamps around
GenerationResult.total_time_s / ttft_s -- those are produced by the decoder
itself (Block 2), which follows interfaces.py convention 4 (call
model.synchronize() before reading a clock). A plain `time.perf_counter()`
read immediately after a synchronize() is sufficient on CUDA/MPS/CPU alike;
torch.cuda.Event-based timing would be more precise for sub-millisecond
kernel-level profiling, but this harness only needs whole-generation wall
time, so that precision is unneeded complexity here.
"""
from __future__ import annotations

import json
import platform as _platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

import interfaces
from spec_decode.device import get_device

REQUIRED_CONFIG_KEYS = (
    "draft", "target", "backend", "K", "temperature", "max_tokens",
    "seed", "n_prompts", "config_name",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Memory instrumentation
# ---------------------------------------------------------------------------
def reset_peak_memory() -> None:
    """Reset CUDA's peak-allocation counter before a run.

    RSS (resident set size) has no analogous reset: `ru_maxrss` is a
    whole-process high-water mark that only ever grows, so peak_rss_bytes
    across successive runs in the same process is non-decreasing by
    definition (this is standard `getrusage` semantics, not a bug).
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def get_peak_rss_bytes() -> int:
    """Peak resident set size in bytes, normalized across platforms.

    `resource.getrusage(...).ru_maxrss` is bytes on macOS/BSD but KiB on
    Linux -- normalize by `sys.platform`. Falls back to psutil's *current*
    RSS (not a true peak) if `resource` is unavailable (e.g. Windows).
    """
    try:
        import resource
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return int(ru_maxrss)
        return int(ru_maxrss) * 1024
    except Exception:
        pass
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def get_peak_vram_bytes() -> Optional[int]:
    """Peak CUDA allocator usage since the last reset_peak_memory(), or None."""
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    return None


def detect_machine(device: Optional[str] = None) -> dict:
    return {"platform": _platform.platform(), "device": device or get_device()}


# ---------------------------------------------------------------------------
# Per-run aggregation (the frozen schema)
# ---------------------------------------------------------------------------
def _accept_by_position(all_iterations: List["interfaces.IterationStats"]) -> Optional[List[float]]:
    """For position p (1-indexed): fraction of iterations with k >= p whose
    accepted count also >= p (i.e. draft token at position p survived
    verification). List length = max k observed across all iterations.
    """
    if not all_iterations:
        return None
    max_k = max(it.k for it in all_iterations)
    out = []
    for p in range(1, max_k + 1):
        eligible = [it for it in all_iterations if it.k >= p]
        if not eligible:
            out.append(0.0)
            continue
        hits = sum(1 for it in eligible if it.accepted >= p)
        out.append(hits / len(eligible))
    return out


def _per_prompt_entry(idx: int, result: "interfaces.GenerationResult") -> dict:
    draft_s = sum(it.draft_time_s for it in result.iterations)
    verify_s = sum(it.verify_time_s for it in result.iterations)
    sampling_s = sum(it.sampling_time_s for it in result.iterations)
    return {
        "prompt_idx": idx,
        "gen_tokens": result.generated_tokens,
        "wall_s": result.total_time_s,
        "ttft_s": result.ttft_s,
        "tokens_per_s": result.tokens_per_second,
        "drafted": result.drafted,
        "accepted": result.accepted,
        "iterations": [[it.k, it.accepted, int(it.bonus)] for it in result.iterations],
        "draft_s": draft_s,
        "verify_s": verify_s,
        "sampling_s": sampling_s,
    }


def aggregate_run(
    results: Sequence["interfaces.GenerationResult"],
    prompt_indices: Optional[Sequence[int]] = None,
    *,
    mode: str,
    config: dict,
    run_id: str,
    machine: Optional[dict] = None,
    timestamp: Optional[str] = None,
) -> dict:
    """Build one ``results/<run_id>.json`` dict per the frozen schema.

    `results` must already exclude warmup prompts. `prompt_indices` (parallel
    list, default 0..len-1) records the *original* prompt-list index of each
    result so warmup exclusion doesn't renumber prompts in the output.
    """
    if mode not in ("baseline", "speculative"):
        raise ValueError(f"mode must be 'baseline' or 'speculative', got {mode!r}")
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")

    if prompt_indices is None:
        prompt_indices = list(range(len(results)))
    if len(prompt_indices) != len(results):
        raise ValueError("prompt_indices must be the same length as results")

    per_prompt = [_per_prompt_entry(idx, r) for idx, r in zip(prompt_indices, results)]

    n = len(per_prompt)
    tokens_per_s = np.array([p["tokens_per_s"] for p in per_prompt], dtype=np.float64)
    ttft = np.array([p["ttft_s"] for p in per_prompt], dtype=np.float64)

    tokens_per_s_mean = float(tokens_per_s.mean()) if n else 0.0
    tokens_per_s_std = float(tokens_per_s.std(ddof=0)) if n else 0.0
    ttft_mean_s = float(ttft.mean()) if n else 0.0

    total_drafted = sum(p["drafted"] for p in per_prompt)
    total_accepted = sum(p["accepted"] for p in per_prompt)
    if mode == "speculative":
        acceptance_rate = (total_accepted / total_drafted) if total_drafted > 0 else None
    else:
        acceptance_rate = None

    all_iterations = [it for r in results for it in r.iterations]
    accept_by_position = _accept_by_position(all_iterations) if mode == "speculative" else None

    total_draft_s = sum(p["draft_s"] for p in per_prompt)
    total_verify_s = sum(p["verify_s"] for p in per_prompt)
    total_sampling_s = sum(p["sampling_s"] for p in per_prompt)
    total_wall_s = sum(p["wall_s"] for p in per_prompt)
    # Clamp guards float noise / measurement granularity, not a real deficit --
    # draft/verify/sampling are sub-intervals of wall_s by construction.
    other_s = max(0.0, total_wall_s - (total_draft_s + total_verify_s + total_sampling_s))

    aggregate = {
        "tokens_per_s_mean": tokens_per_s_mean,
        "tokens_per_s_std": tokens_per_s_std,
        "ttft_mean_s": ttft_mean_s,
        "acceptance_rate": acceptance_rate,
        "accept_by_position": accept_by_position,
        "time_split": {
            "draft_s": total_draft_s,
            "verify_s": total_verify_s,
            "sampling_s": total_sampling_s,
            "other_s": other_s,
        },
        "peak_rss_bytes": get_peak_rss_bytes(),
        "peak_vram_bytes": get_peak_vram_bytes(),
    }

    return {
        "run_id": run_id,
        "timestamp": timestamp or _now_iso(),
        "machine": machine or detect_machine(),
        "mode": mode,
        "config": dict(config),
        "per_prompt": per_prompt,
        "aggregate": aggregate,
    }


def write_run_json(path, run_dict: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run_dict, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# results/summary.json
# ---------------------------------------------------------------------------
def _group_key(config: dict) -> Tuple[str, float, int]:
    return (config["config_name"], config["temperature"], config["max_tokens"])


def build_summary(results_dir) -> dict:
    """Read every run JSON in `results_dir`, pair speculative runs with their
    matching baseline (same config_name + temperature + max_tokens) to compute
    speedup, find the optimal K among any K-sweep group, copy the equivalence
    verdict if present, and write + return the summary dict.
    """
    results_dir = Path(results_dir)
    runs: Dict[str, dict] = {}
    for p in sorted(results_dir.glob("*.json")):
        if p.name in ("summary.json", "equivalence.json"):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                run = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if "run_id" not in run or "config" not in run or "aggregate" not in run:
            continue
        runs[run.get("run_id", p.stem)] = run

    groups: Dict[Tuple[str, float, int], List[str]] = defaultdict(list)
    for run_id, run in runs.items():
        groups[_group_key(run["config"])].append(run_id)

    speedups = []
    optimal_k = []
    for (config_name, temperature, max_tokens), run_ids in groups.items():
        baseline_ids = [rid for rid in run_ids if runs[rid]["mode"] == "baseline"]
        spec_ids = [rid for rid in run_ids if runs[rid]["mode"] == "speculative"]

        baseline_id = None
        baseline_tps = None
        if baseline_ids:
            # Most recent baseline by timestamp wins if more than one exists.
            baseline_id = sorted(baseline_ids, key=lambda rid: runs[rid].get("timestamp", ""))[-1]
            baseline_tps = runs[baseline_id]["aggregate"]["tokens_per_s_mean"]

        for rid in spec_ids:
            spec = runs[rid]
            spec_tps = spec["aggregate"]["tokens_per_s_mean"]
            speedup = (spec_tps / baseline_tps) if baseline_tps else None
            speedups.append({
                "config_name": config_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "K": spec["config"]["K"],
                "speculative_run_id": rid,
                "speculative_tokens_per_s": spec_tps,
                "baseline_run_id": baseline_id,
                "baseline_tokens_per_s": baseline_tps,
                "speedup": speedup,
            })

        if len(spec_ids) >= 2:
            best_rid = max(spec_ids, key=lambda rid: runs[rid]["aggregate"]["tokens_per_s_mean"])
            best = runs[best_rid]
            best_tps = best["aggregate"]["tokens_per_s_mean"]
            optimal_k.append({
                "config_name": config_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "K": best["config"]["K"],
                "run_id": best_rid,
                "tokens_per_s_mean": best_tps,
                "speedup": (best_tps / baseline_tps) if baseline_tps else None,
            })

    equivalence_path = results_dir / "equivalence.json"
    equivalence = None
    if equivalence_path.exists():
        with open(equivalence_path, "r", encoding="utf-8") as f:
            equivalence = json.load(f)

    summary = {
        "generated_at": _now_iso(),
        "runs": {
            rid: {"mode": run["mode"], "config": run["config"], "aggregate": run["aggregate"]}
            for rid, run in runs.items()
        },
        "speedups": speedups,
        "optimal_k": optimal_k,
        "equivalence": equivalence,
    }

    write_path = results_dir / "summary.json"
    with open(write_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    return summary


# ---------------------------------------------------------------------------
# Two-sample chi-squared + symmetric KL over token-id frequency distributions
# (used by scripts/run_gate.py; factored here so it's independently testable)
# ---------------------------------------------------------------------------
def build_contingency_bins(
    counts_a: Dict[int, int], counts_b: Dict[int, int], min_expected: float = 5.0,
) -> Tuple[np.ndarray, List[Optional[int]]]:
    """Build a 2xB contingency table over the union of observed token ids,
    lumping low-count tokens into a single tail bin so every column's expected
    count under scipy.stats.chi2_contingency is >= min_expected.

    Row totals (total tokens per sample) are fixed regardless of binning, so
    the expected count for row i, column j is
        row_i_total * col_total_j / grand_total,
    which is proportional to col_total_j. The binding constraint is the row
    with the SMALLER total, so a bin clears min_expected on both rows iff
        col_total_j >= min_expected * grand_total / min(total_a, total_b).
    Sorting bins by combined (column) count and keeping every bin at or above
    that threshold -- lumping the remainder into one "OTHER" bin (label
    None) -- satisfies the contract without ever dropping a token's mass.
    """
    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    if total_a == 0 or total_b == 0:
        raise ValueError("both samples must contain at least one observed token")
    grand_total = total_a + total_b
    threshold = min_expected * grand_total / min(total_a, total_b)

    tokens = sorted(
        set(counts_a) | set(counts_b),
        key=lambda t: counts_a.get(t, 0) + counts_b.get(t, 0),
        reverse=True,
    )

    kept, tail = [], []
    for t in tokens:
        combined = counts_a.get(t, 0) + counts_b.get(t, 0)
        (kept if combined >= threshold else tail).append(t)

    row_a = [counts_a.get(t, 0) for t in kept]
    row_b = [counts_b.get(t, 0) for t in kept]
    labels: List[Optional[int]] = list(kept)
    if tail:
        row_a.append(sum(counts_a.get(t, 0) for t in tail))
        row_b.append(sum(counts_b.get(t, 0) for t in tail))
        labels.append(None)  # "OTHER" (lumped tail) bin

    table = np.array([row_a, row_b], dtype=np.int64)
    return table, labels


def two_sample_chi_squared(
    counts_a: Dict[int, int], counts_b: Dict[int, int], min_expected: float = 5.0,
) -> dict:
    """Two-sample chi-squared test of homogeneity between two token-id count
    distributions (e.g. speculative vs baseline generation), via a 2xB
    contingency table binned by build_contingency_bins.
    """
    table, labels = build_contingency_bins(counts_a, counts_b, min_expected=min_expected)
    chi2, p_value, dof, expected = stats.chi2_contingency(table)
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "table": table,
        "labels": labels,
        "expected": expected,
    }


def symmetric_kl_smoothed(
    counts_a: Dict[int, int], counts_b: Dict[int, int], alpha: float = 0.5,
) -> float:
    """Symmetric KL divergence KL(A||B) + KL(B||A) between add-`alpha`-smoothed
    frequency distributions over the FULL union support (no lumping -- lumping
    is a chi-squared-test binning device, not part of the divergence itself).
    """
    tokens = sorted(set(counts_a) | set(counts_b))
    a = np.array([counts_a.get(t, 0) + alpha for t in tokens], dtype=np.float64)
    b = np.array([counts_b.get(t, 0) + alpha for t in tokens], dtype=np.float64)
    pa = a / a.sum()
    pb = b / b.sum()
    kl_ab = float(np.sum(pa * np.log(pa / pb)))
    kl_ba = float(np.sum(pb * np.log(pb / pa)))
    return kl_ab + kl_ba


def top_token_counts(
    counts_a: Dict[int, int], counts_b: Dict[int, int], top_n: int = 200,
) -> List[List[int]]:
    """Top `top_n` token ids by combined count, as [token_id, count_a, count_b]
    triples -- feeds the equivalence-report overlay figure."""
    tokens = sorted(
        set(counts_a) | set(counts_b),
        key=lambda t: counts_a.get(t, 0) + counts_b.get(t, 0),
        reverse=True,
    )[:top_n]
    return [[int(t), int(counts_a.get(t, 0)), int(counts_b.get(t, 0))] for t in tokens]
