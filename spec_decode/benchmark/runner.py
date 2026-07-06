"""Benchmark driver: run the baseline / speculative decoder over a fixed
prompt set and produce a run dict matching the frozen schema (metrics.py).

`spec_decode.core.decoder` (SpeculativeDecoder / AutoregressiveBaseline) is
imported lazily, inside the methods that need it, so this module stays
importable even before Block 2 lands (per the orchestrator's build order).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import interfaces
from spec_decode.benchmark import metrics


def _backend_name(pair: "interfaces.ModelPair") -> str:
    """Human-readable backend tag derived from the actual model classes in
    use (never hardcoded), e.g. 'HFModel->QuantizedModel'."""
    return f"{type(pair.draft).__name__}->{type(pair.target).__name__}"


def make_run_id(config_name: str, mode: str, K: Optional[int], temperature: float,
                 timestamp: Optional[str] = None) -> str:
    """run_id = f'{config}_{mode}_K{k}_T{temp}_{timestamp}'; K=0 tags baseline
    (0 is never a real K, so the label stays unambiguous)."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    k_label = K if K is not None else 0
    return f"{config_name}_{mode}_K{k_label}_T{temperature}_{ts}"


class Benchmark:
    """Drives baseline / speculative generation over `prompts`, excluding the
    first `warmup` prompts from the aggregated stats (they still run, so
    caches / lazy compilation / disk reads are warm for the measured ones).
    """

    def __init__(self, pair: "interfaces.ModelPair", prompts: List[str],
                 max_tokens: int, temperature: float, seed_base: int, warmup: int = 2):
        self.pair = pair
        self.prompts = prompts
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed_base = seed_base
        self.warmup = warmup

    def _run(self, mode: str, K: Optional[int], config_name: str,
              run_id: Optional[str] = None) -> dict:
        from spec_decode.core.decoder import AutoregressiveBaseline, SpeculativeDecoder

        if mode == "speculative":
            engine = SpeculativeDecoder(self.pair, K=K)
        elif mode == "baseline":
            engine = AutoregressiveBaseline(self.pair.target, self.pair.tokenizer)
        else:
            raise ValueError(f"mode must be 'baseline' or 'speculative', got {mode!r}")

        metrics.reset_peak_memory()

        results = []
        indices = []
        n = len(self.prompts)
        for i, prompt in enumerate(self.prompts):
            seed = self.seed_base + i
            kwargs = dict(prompt=prompt, max_tokens=self.max_tokens,
                          temperature=self.temperature, seed=seed)
            if mode == "speculative":
                kwargs["K"] = K
            result = engine.generate(**kwargs)

            if i >= self.warmup:
                results.append(result)
                indices.append(i)

            if (i + 1) % 5 == 0 or (i + 1) == n:
                label = f"K={K}" if mode == "speculative" else "baseline"
                print(f"  [{config_name}/{label}] {i + 1}/{n} prompts")

        config = {
            "draft": self.pair.draft.name if mode == "speculative" else None,
            "target": self.pair.target.name,
            "backend": _backend_name(self.pair),
            "K": K if mode == "speculative" else None,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed_base,
            "n_prompts": len(results),
            "config_name": config_name,
        }
        run_id = run_id or make_run_id(config_name, mode, K, self.temperature)
        return metrics.aggregate_run(results, indices, mode=mode, config=config, run_id=run_id)

    def run_baseline(self, config_name: str = "baseline", run_id: Optional[str] = None) -> dict:
        return self._run("baseline", None, config_name, run_id=run_id)

    def run_speculative(self, K: int, config_name: str = "speculative",
                         run_id: Optional[str] = None) -> dict:
        return self._run("speculative", K, config_name, run_id=run_id)


class KSweep:
    """Runs one baseline + one speculative run per K in `Ks` over the same
    prompt set, so a K-vs-throughput curve can be read straight off the run
    JSONs (interfaces.K_SWEEP by default).
    """

    def __init__(self, pair: "interfaces.ModelPair", prompts: List[str],
                 Ks: Optional[List[int]] = None, max_tokens: int = 96,
                 temperature: float = 0.8, seed_base: int = 0, warmup: int = 2,
                 config_name: str = "sweep"):
        self.bench = Benchmark(pair, prompts, max_tokens, temperature, seed_base, warmup)
        self.Ks = list(Ks) if Ks is not None else list(interfaces.K_SWEEP)
        self.config_name = config_name

    def run(self, writer=None) -> List[dict]:
        """Runs the baseline once, then speculative for each K. If `writer` is
        given, it's called with each run dict as soon as it's produced
        (typically `metrics.write_run_json(out_dir / f"{run['run_id']}.json", run)`);
        always returns the full list regardless.
        """
        runs = []

        baseline = self.bench.run_baseline(config_name=self.config_name)
        runs.append(baseline)
        if writer is not None:
            writer(baseline)

        for K in self.Ks:
            run = self.bench.run_speculative(K, config_name=self.config_name)
            runs.append(run)
            if writer is not None:
                writer(run)

        return runs
