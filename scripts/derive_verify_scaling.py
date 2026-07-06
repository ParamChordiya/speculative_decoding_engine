#!/usr/bin/env python
"""Derive per-round verify latency vs batch size from the stretch_7b sweep runs.

Closes REVIEW.md ISSUE-3: the README's llama.cpp-Metal verify-scaling numbers
(~51 ms for a 2-token pass vs ~165 ms for 5 tokens) must trace to a results
artifact, not prose. This script computes them from the committed run JSONs
(aggregate.time_split.verify_s divided by the pooled iteration count) and
writes results/verify_batch_scaling.json. No number is hardcoded.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> int:
    rows = []
    for f in sorted(glob.glob("results/*.json")):
        if Path(f).name in ("summary.json", "equivalence.json",
                            "greedy_diagnosis.json", "verify_batch_scaling.json"):
            continue
        d = json.load(open(f))
        cfg = d.get("config", {})
        if d.get("mode") != "speculative" or not str(cfg.get("config_name", "")).startswith("stretch_7b"):
            continue
        n_iters = sum(len(p["iterations"]) for p in d["per_prompt"])
        if not n_iters:
            continue
        ts = d["aggregate"]["time_split"]
        rows.append({
            "run_id": d["run_id"],
            "K": cfg.get("K"),
            "verify_batch_tokens": (cfg.get("K") or 0) + 1,
            "rounds": n_iters,
            "verify_ms_per_round": round(1000 * ts["verify_s"] / n_iters, 1),
            "draft_ms_per_round": round(1000 * ts["draft_s"] / n_iters, 1),
        })
    if not rows:
        print("no stretch_7b speculative runs found under results/")
        return 1
    rows.sort(key=lambda r: r["K"] or 0)
    out = {
        "description": (
            "llama.cpp Metal (q4_k_m 7B target) verify-pass latency by batch "
            "size, derived from the stretch_7b run JSONs. Near-linear growth "
            "for batches 2..7 (mat-vec kernels re-read weights per position); "
            "flattens at batch >= 8 (mat-mat kernel path)."
        ),
        "derivation": "aggregate.time_split.verify_s / total iterations, per run",
        "rows": rows,
    }
    path = Path("results/verify_batch_scaling.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(f"K={r['K']:>2}  batch={r['verify_batch_tokens']:>2}  "
              f"verify={r['verify_ms_per_round']:>6.1f} ms/round  "
              f"draft={r['draft_ms_per_round']:>5.1f} ms/round")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
