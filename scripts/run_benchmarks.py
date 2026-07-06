#!/usr/bin/env python
"""Main benchmark CLI: baseline vs speculative (and optionally a K-sweep) over
the vendored prompt set, writing results/<run_id>.json + rebuilding
results/summary.json. No number here is ever hardcoded -- everything comes
from the GenerationResults produced by the real decoder/baseline.

Usage:
    .venv/bin/python scripts/run_benchmarks.py --config primary
    .venv/bin/python scripts/run_benchmarks.py --config primary --sweep
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

# Run correctly as a plain script even when the editable-install .pth is
# unavailable (see PLAN.md decision 9: macOS UF_HIDDEN on .pth files).
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import interfaces
from spec_decode.benchmark import metrics
from spec_decode.benchmark.prompts import load_prompts
from spec_decode.benchmark.runner import Benchmark, KSweep, make_run_id


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",
                    choices=["primary", "all_gguf", "hf_only", "stretch_7b", "mixed", "mixed_3b"],
                    default="primary")
    p.add_argument("--n-prompts", type=int, default=30)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed-base", type=int, default=0,
                    help="per-prompt seed = seed_base + prompt index (not specified by the "
                         "brief; defaults to 0 for reproducibility)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--sweep", action="store_true", help="also run a K-sweep over interfaces.K_SWEEP")
    p.add_argument("--sweep-prompts", type=int, default=10)
    p.add_argument("--sweep-max-tokens", type=int, default=96)
    p.add_argument("--out", type=str, default="results/")
    return p.parse_args(argv)


def _fmt_row(run: dict) -> str:
    cfg = run["config"]
    agg = run["aggregate"]
    k = cfg["K"] if cfg["K"] is not None else "-"
    acc = f"{agg['acceptance_rate']:.3f}" if agg["acceptance_rate"] is not None else "-"
    return (f"{run['mode']:<12}{k!s:<4}{cfg['temperature']:<6}{cfg['max_tokens']:<6}"
            f"{agg['tokens_per_s_mean']:<10.2f}{agg['tokens_per_s_std']:<8.2f}{acc:<8}")


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from spec_decode.models import registry
    print(f"Loading model pair (config={args.config!r})...")
    pair = registry.load_pair(args.config)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    all_runs = []

    prompts = load_prompts(n=args.n_prompts)
    bench = Benchmark(pair, prompts, args.max_tokens, args.temperature, args.seed_base, args.warmup)

    print(f"Running baseline ({len(prompts)} prompts, {args.warmup} warmup)...")
    baseline_run = bench.run_baseline(
        config_name=args.config,
        run_id=make_run_id(args.config, "baseline", None, args.temperature, timestamp),
    )
    metrics.write_run_json(out_dir / f"{baseline_run['run_id']}.json", baseline_run)
    all_runs.append(baseline_run)

    print(f"Running speculative K={args.k} ({len(prompts)} prompts, {args.warmup} warmup)...")
    spec_run = bench.run_speculative(
        args.k,
        config_name=args.config,
        run_id=make_run_id(args.config, "speculative", args.k, args.temperature, timestamp),
    )
    metrics.write_run_json(out_dir / f"{spec_run['run_id']}.json", spec_run)
    all_runs.append(spec_run)

    if args.sweep:
        print(f"Running K-sweep over {list(interfaces.K_SWEEP)} "
              f"({args.sweep_prompts} prompts, {args.sweep_max_tokens} max_tokens)...")
        sweep_prompts = load_prompts(n=args.sweep_prompts)
        sweep = KSweep(
            pair, sweep_prompts, Ks=interfaces.K_SWEEP,
            max_tokens=args.sweep_max_tokens, temperature=args.temperature,
            seed_base=args.seed_base, warmup=min(args.warmup, max(1, args.sweep_prompts // 5)),
            config_name=f"{args.config}_sweep",
        )

        def _write(run: dict) -> None:
            run["run_id"] = make_run_id(run["config"]["config_name"], run["mode"],
                                          run["config"]["K"], run["config"]["temperature"], timestamp)
            metrics.write_run_json(out_dir / f"{run['run_id']}.json", run)

        sweep_runs = sweep.run(writer=_write)
        all_runs.extend(sweep_runs)

    print("Rebuilding results/summary.json...")
    metrics.build_summary(out_dir)

    print("\n" + "=" * 70)
    print(f"{'mode':<12}{'K':<4}{'T':<6}{'max_tok':<6}{'tok/s':<10}{'std':<8}{'accept':<8}")
    print("-" * 70)
    for run in all_runs:
        print(_fmt_row(run))
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
