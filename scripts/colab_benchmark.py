#!/usr/bin/env python
"""8B headline benchmark runner -- structured for a Colab T4 GPU runtime.

NOT runnable on this (non-CUDA, Apple Silicon) development machine; the local
benchmarks live in scripts/run_benchmarks.py. This script writes the exact
same results/*.json format (interfaces.py "Benchmark JSON schema"), so the
report and figures regenerate identically whether the numbers came from the
Mac or from Colab -- just copy the output JSONs into the main repo's results/.

--- Colab setup (run once per runtime) -------------------------------------
    !pip install -q -U torch transformers accelerate bitsandbytes \
        huggingface_hub scipy numpy
    # then `git clone`/upload this repo and `pip install -e .` from its root,
    # or just make sure `spec_decode` and `interfaces.py` are on sys.path.

--pair qwen   (default, ungated): Qwen2.5-1.5B-Instruct draft (fp16) +
              Qwen2.5-7B-Instruct target (bitsandbytes 4-bit). No HF token
              needed -- Qwen checkpoints are open.
--pair llama  (gated): Llama-3.2-1B-Instruct draft (fp16) +
              Llama-3.1-8B-Instruct target (bitsandbytes 4-bit). Requires an
              HF account that has accepted both models' licenses on
              huggingface.co, authenticated via one of:
                huggingface-cli login
                export HF_TOKEN=hf_xxx
                python scripts/colab_benchmark.py --pair llama --hf-token hf_xxx

Usage:
    python scripts/colab_benchmark.py --pair qwen
    python scripts/colab_benchmark.py --pair qwen --sweep
    python scripts/colab_benchmark.py --pair llama --hf-token hf_xxx --k 4
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

# NOTE: intentionally no torch/transformers/spec_decode imports at module
# level -- this file must stay importable-clean (no side effects, no CUDA
# requirement) even though it can only ever be *run* on a CUDA machine.

PAIRS = {
    "qwen": {
        "draft": "Qwen/Qwen2.5-1.5B-Instruct",
        "target": "Qwen/Qwen2.5-7B-Instruct",
        "gated": False,
    },
    "llama": {
        "draft": "meta-llama/Llama-3.2-1B-Instruct",
        "target": "meta-llama/Llama-3.1-8B-Instruct",
        "gated": True,
    },
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", choices=list(PAIRS), default="qwen")
    p.add_argument("--n-prompts", type=int, default=30)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--sweep", action="store_true", help="also run a K-sweep over interfaces.K_SWEEP")
    p.add_argument("--sweep-prompts", type=int, default=10)
    p.add_argument("--sweep-max-tokens", type=int, default=96)
    p.add_argument("--out", type=str, default="results/")
    p.add_argument("--hf-token", type=str, default=None,
                    help="HF access token for gated repos (or set HF_TOKEN env var / "
                         "run `huggingface-cli login` beforehand)")
    return p.parse_args(argv)


def _require_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "colab_benchmark.py requires a CUDA GPU: the 8B target only fits/runs "
            "acceptably via bitsandbytes 4-bit on an accelerator. Run this on a Colab "
            "GPU runtime (Runtime > Change runtime type > T4 GPU), or use "
            "scripts/run_benchmarks.py for the local Mac pairs."
        )


def build_colab_pair(pair_name: str, hf_token: str | None = None):
    """HF fp16 draft (CUDA) + 4-bit bitsandbytes target (HFModel.from_bnb),
    sharing the draft's tokenizer -- mirrors spec_decode.models.registry.load_pair
    but for the CUDA-only Colab pairs, which can't be constructed on this repo's
    dev machine.
    """
    _require_cuda()
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token)

    from transformers import AutoTokenizer

    from spec_decode.models.hf_model import HFModel
    from spec_decode.models.pair import build_pair

    spec = PAIRS[pair_name]
    if spec["gated"]:
        print(f"NOTE: {spec['target']} and {spec['draft']} are gated repos -- make sure "
              "this HF account has accepted both licenses and is authenticated "
              "(--hf-token / HF_TOKEN / `huggingface-cli login`).")

    tokenizer = AutoTokenizer.from_pretrained(spec["draft"])
    draft = HFModel.from_pretrained(spec["draft"])
    target = HFModel.from_bnb(spec["target"])
    return build_pair(draft, target, tokenizer)


def main(argv=None) -> int:
    args = parse_args(argv)
    _require_cuda()

    from spec_decode.benchmark import metrics
    from spec_decode.benchmark.prompts import load_prompts
    from spec_decode.benchmark.runner import Benchmark, KSweep, make_run_id
    import interfaces

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building pair --pair={args.pair} "
          f"({PAIRS[args.pair]['draft']} + {PAIRS[args.pair]['target']}[bnb4bit])...")
    pair = build_colab_pair(args.pair, hf_token=args.hf_token)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config_name = f"colab_{args.pair}"
    all_runs = []

    prompts = load_prompts(n=args.n_prompts)
    bench = Benchmark(pair, prompts, args.max_tokens, args.temperature, args.seed_base, args.warmup)

    print(f"Running baseline ({len(prompts)} prompts, {args.warmup} warmup)...")
    baseline_run = bench.run_baseline(
        config_name=config_name,
        run_id=make_run_id(config_name, "baseline", None, args.temperature, timestamp),
    )
    metrics.write_run_json(out_dir / f"{baseline_run['run_id']}.json", baseline_run)
    all_runs.append(baseline_run)

    print(f"Running speculative K={args.k} ({len(prompts)} prompts, {args.warmup} warmup)...")
    spec_run = bench.run_speculative(
        args.k,
        config_name=config_name,
        run_id=make_run_id(config_name, "speculative", args.k, args.temperature, timestamp),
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
            seed_base=args.seed_base, config_name=f"{config_name}_sweep",
        )

        def _write(run: dict) -> None:
            run["run_id"] = make_run_id(run["config"]["config_name"], run["mode"],
                                          run["config"]["K"], run["config"]["temperature"], timestamp)
            metrics.write_run_json(out_dir / f"{run['run_id']}.json", run)

        all_runs.extend(sweep.run(writer=_write))

    print("Rebuilding results/summary.json...")
    metrics.build_summary(out_dir)

    print("\nDone. Copy the results/*.json files produced here back into the main "
          "repo's results/ directory -- the report and figures read only those files.")
    for run in all_runs:
        agg = run["aggregate"]
        k = run["config"]["K"] if run["config"]["K"] is not None else "-"
        print(f"  {run['run_id']}: K={k} {agg['tokens_per_s_mean']:.2f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
