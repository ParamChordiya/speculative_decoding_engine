"""Markdown report builder.

``build_report`` reads **only** three kinds of file under ``results/`` and
writes ``results/report.md``. Every number in the report traces back to one of
these files -- nothing here is hardcoded (CLAUDE.md convention).

1. ``results/<run_id>.json`` -- one file per benchmark run, in the FROZEN
   schema documented in ``interfaces.py`` ("Benchmark JSON schema" section):
   ``mode``, ``machine``, ``config`` (draft/target/backend/K/temperature/
   max_tokens/seed/n_prompts/config_name), ``per_prompt`` (per-prompt timings
   + iterations), and ``aggregate`` (tokens_per_s_mean/std, ttft_mean_s,
   acceptance_rate, accept_by_position, time_split, peak_rss_bytes,
   peak_vram_bytes).

2. ``results/summary.json`` -- built by ``spec_decode.benchmark.metrics.
   build_summary`` (Block 4). Its actual shape (read directly from that
   implementation, since both sides of this contract now exist)::

       {
         "generated_at": str,
         "runs": {
           "<run_id>": {"mode": "baseline"|"speculative",
                        "config": {...9 keys, see above...},
                        "aggregate": {...8 keys, see above...}},
           ...
         },
         "speedups": [
           {"config_name": str, "temperature": float, "max_tokens": int,
            "K": int|null, "speculative_run_id": str,
            "speculative_tokens_per_s": float, "baseline_run_id": str|null,
            "baseline_tokens_per_s": float|null, "speedup": float|null},
           ...  # one entry per speculative run, baseline paired by
               # (config_name, temperature, max_tokens)
         ],
         "optimal_k": [
           {"config_name": str, "temperature": float, "max_tokens": int,
            "K": int, "run_id": str, "tokens_per_s_mean": float,
            "speedup": float|null},
           ...  # one entry per (config_name, temperature, max_tokens) GROUP
               # that has >= 2 speculative runs -- i.e. a K-sweep group
         ],
         "equivalence": {...same shape as results/equivalence.json...} | null
       }

   A group is a K-sweep iff it shows up in "optimal_k" (build_summary only
   adds an entry there when >= 2 speculative runs share a
   (config_name, temperature, max_tokens) key); a group with exactly one
   speculative run is a plain single-K "headline" benchmark. This module
   splits "speedups" into headline vs sweep groups purely from that signal,
   so it never has to guess at a config_name naming convention.

3. ``results/equivalence.json`` -- the model correctness gate verdict. Two
   key layouts are accepted (``_section_equivalence`` reads either): the flat
   one below, and the nested one ``scripts/run_gate.py`` actually writes
   (``kl_sym`` for symmetric KL; ``n_tokens: {speculative, baseline}``;
   ``greedy: {all_match, ...}``)::

       {
         "chi2": float, "dof": int, "p_value": float, "symmetric_kl": float,
         "n_tokens_speculative": int, "n_tokens_baseline": int,
         "greedy_exact_match": bool, "pass": bool,
         "token_counts_top": [[token_id, count_spec, count_base], ...]
       }

Any of the three may be absent (pipeline not yet run to that stage); the
corresponding report section is then a "not yet run" placeholder instead of a
crash or an invented number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _load_runs(results_dir: Path) -> dict[str, dict]:
    """Load every FULL per-run JSON under results_dir, keyed by run_id.

    Excludes summary.json/equivalence.json. Unlike summary.json's "runs"
    entry (mode/config/aggregate only), these full records also carry
    per_prompt and machine -- needed for the latency section and header.
    """
    runs: dict[str, dict] = {}
    for p in sorted(results_dir.glob("*.json")):
        if p.name in ("summary.json", "equivalence.json"):
            continue
        try:
            data = _load_json(p)
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and "mode" in data and "run_id" in data:
            runs[data["run_id"]] = data
    return runs


def _fmt(x: Optional[float], nd: int = 2) -> str:
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "n/a"


def _fmt_pct(x: Optional[float], nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}%" if isinstance(x, (int, float)) else "n/a"


def _fmt_speedup(x: Optional[float]) -> str:
    return f"{x:.2f}×" if isinstance(x, (int, float)) else "n/a"


def _group_key(entry: dict) -> tuple:
    return (entry.get("config_name"), entry.get("temperature"), entry.get("max_tokens"))


def _split_headline_and_sweep(summary: dict):
    """Partition summary["speedups"] into standalone (headline) runs vs
    K-sweep groups, using summary["optimal_k"] as the sweep-group signal.

    Returns (headline_entries, sweep_groups, optimal_by_key) where
    sweep_groups maps a (config_name, temperature, max_tokens) key to its
    list of speedup entries, and optimal_by_key maps that same key to its
    "optimal_k" entry.
    """
    speedups = summary.get("speedups") or []
    optimal_k = summary.get("optimal_k") or []
    optimal_by_key = {_group_key(e): e for e in optimal_k}
    sweep_keys = set(optimal_by_key)

    headline = [e for e in speedups if _group_key(e) not in sweep_keys]
    sweep_groups: dict[tuple, list[dict]] = {}
    for e in speedups:
        key = _group_key(e)
        if key in sweep_keys:
            sweep_groups.setdefault(key, []).append(e)
    return headline, sweep_groups, optimal_by_key


# ---------------------------------------------------------------------------
# Section builders (each returns a list of markdown lines)
# ---------------------------------------------------------------------------
def _section_header(summary: Optional[dict], run_files: dict[str, dict]) -> list[str]:
    lines = ["## Machine & configuration", ""]
    machine = None
    for r in run_files.values():
        if r.get("machine"):
            machine = r["machine"]
            break
    if machine:
        lines.append(f"- Platform: `{machine.get('platform', 'n/a')}`")
        lines.append(f"- Device: `{machine.get('device', 'n/a')}`")
    else:
        lines.append("- _Machine info not yet available._")
    generated_at = (summary or {}).get("generated_at")
    if generated_at:
        lines.append(f"- Benchmark generated at: `{generated_at}`")

    configs_seen: set[str] = set()
    for entry in (summary or {}).get("speedups", []):
        run = run_files.get(entry.get("speculative_run_id"))
        if run is None or entry.get("config_name") in configs_seen:
            continue
        configs_seen.add(entry["config_name"])
        cfg = run.get("config", {})
        lines.append(
            f"- Config `{entry['config_name']}`: draft=`{cfg.get('draft')}` "
            f"target=`{cfg.get('target')}` backend=`{cfg.get('backend')}` "
            f"T={cfg.get('temperature')} max_tokens={cfg.get('max_tokens')} "
            f"seed={cfg.get('seed')} n_prompts={cfg.get('n_prompts')}"
        )
    lines.append("")
    return lines


def _section_headline(summary: Optional[dict], run_files: dict[str, dict]) -> list[str]:
    lines = ["## Headline: baseline vs speculative", ""]
    if not summary or not summary.get("speedups"):
        lines.append("_Benchmark not yet run — no `results/summary.json` speedup entries found._")
        lines.append("")
        return lines

    headline, _, _ = _split_headline_and_sweep(summary)
    if not headline:
        lines.append(
            "_No standalone (non-sweep) benchmark run found yet — only K-sweep data is available._"
        )
        lines.append("")
        return lines

    runs = summary.get("runs", {})
    lines.append(
        "| Config | K | Baseline tok/s (mean ± std) | Speculative tok/s (mean ± std) "
        "| Speedup | Acceptance rate | TTFT baseline | TTFT speculative |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for e in headline:
        base_agg = runs.get(e.get("baseline_run_id"), {}).get("aggregate", {})
        spec_agg = runs.get(e.get("speculative_run_id"), {}).get("aggregate", {})
        base_tps = f"{_fmt(e.get('baseline_tokens_per_s'))} ± {_fmt(base_agg.get('tokens_per_s_std'))}"
        spec_tps = f"{_fmt(e.get('speculative_tokens_per_s'))} ± {_fmt(spec_agg.get('tokens_per_s_std'))}"
        acc = _fmt_pct(spec_agg.get("acceptance_rate"))
        ttft_b = _fmt(base_agg.get("ttft_mean_s"), nd=3)
        ttft_s = _fmt(spec_agg.get("ttft_mean_s"), nd=3)
        lines.append(
            f"| {e.get('config_name', 'n/a')} | {e.get('K', 'n/a')} | {base_tps} | {spec_tps} "
            f"| {_fmt_speedup(e.get('speedup'))} | {acc} | {ttft_b} | {ttft_s} |"
        )
    lines.append("")
    return lines


def _section_sweep(summary: Optional[dict]) -> list[str]:
    lines = ["## K-sweep", ""]
    if not summary or not summary.get("optimal_k"):
        lines.append("_K-sweep not yet run — no `results/summary.json` sweep groups found._")
        lines.append("")
        return lines

    _, sweep_groups, optimal_by_key = _split_headline_and_sweep(summary)
    if not sweep_groups:
        lines.append("_K-sweep not yet run — no `results/summary.json` sweep groups found._")
        lines.append("")
        return lines

    runs = summary.get("runs", {})
    for key in sorted(sweep_groups, key=lambda k: (k[0] or "")):
        config_name, temperature, max_tokens = key
        entries = sweep_groups[key]
        optimal = optimal_by_key.get(key, {})

        lines.append(f"Config: `{config_name}`  (T={temperature}, max_tokens={max_tokens})")
        lines.append("")
        lines.append("| K | tok/s (mean) | Acceptance rate | Speedup vs baseline |")
        lines.append("|---|---|---|---|")
        for e in sorted(entries, key=lambda e: e.get("K") or 0):
            spec_agg = runs.get(e.get("speculative_run_id"), {}).get("aggregate", {})
            lines.append(
                f"| {e.get('K')} | {_fmt(e.get('speculative_tokens_per_s'))} "
                f"| {_fmt_pct(spec_agg.get('acceptance_rate'))} | {_fmt_speedup(e.get('speedup'))} |"
            )
        if optimal:
            lines.append("")
            lines.append(
                f"**Optimal K = {optimal.get('K')}** "
                f"(tok/s = {_fmt(optimal.get('tokens_per_s_mean'))})."
            )
        lines.append("")
    return lines


def _section_equivalence(equivalence: Optional[dict]) -> list[str]:
    lines = ["## Equivalence gate", ""]
    if not equivalence:
        lines.append(
            "_Equivalence gate not yet run — no `results/equivalence.json` found._"
        )
        lines.append("")
        return lines

    verdict = equivalence.get("pass")
    verdict_str = "PASS" if verdict else ("FAIL" if verdict is not None else "n/a")

    # Tolerate both equivalence.json schemas: the flat one documented in this
    # module's docstring and the nested one scripts/run_gate.py actually writes
    # (symmetric_kl/kl_sym; n_tokens_* flat vs n_tokens.{speculative,baseline};
    # greedy_exact_match vs greedy.all_match). plots.py does the same for kl.
    kl = equivalence.get("symmetric_kl", equivalence.get("kl_sym"))
    n_tokens = equivalence.get("n_tokens") or {}
    n_spec = equivalence.get("n_tokens_speculative", n_tokens.get("speculative", "n/a"))
    n_base = equivalence.get("n_tokens_baseline", n_tokens.get("baseline", "n/a"))
    greedy = equivalence.get("greedy_exact_match")
    if greedy is None:
        greedy = (equivalence.get("greedy") or {}).get("all_match")

    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| chi2 | {_fmt(equivalence.get('chi2'))} |")
    lines.append(f"| dof | {equivalence.get('dof', 'n/a')} |")
    lines.append(f"| p-value | {_fmt(equivalence.get('p_value'), nd=4)} |")
    lines.append(f"| symmetric KL | {_fmt(kl, nd=6)} |")
    lines.append(f"| tokens (speculative) | {n_spec} |")
    lines.append(f"| tokens (baseline) | {n_base} |")
    greedy_str = "exact match" if greedy else ("MISMATCH" if greedy is not None else "n/a")
    lines.append(f"| greedy (T=0) exact-match | {greedy_str} |")
    lines.append("")
    lines.append(f"**Overall verdict: {verdict_str}**")
    lines.append("")
    return lines


def _pick_latency_entry(summary: dict) -> Optional[dict]:
    """The speedup entry whose speculative run's latency split to show.

    Prefers the standalone headline run; falls back to the best (optimal) run
    of the first K-sweep group if no standalone run exists.
    """
    headline, sweep_groups, optimal_by_key = _split_headline_and_sweep(summary)
    if headline:
        return headline[0]
    for key in sorted(sweep_groups, key=lambda k: (k[0] or "")):
        optimal = optimal_by_key.get(key)
        if not optimal:
            continue
        for e in sweep_groups[key]:
            if e.get("speculative_run_id") == optimal.get("run_id"):
                return e
    return None


def _section_latency(summary: Optional[dict], run_files: dict[str, dict]) -> list[str]:
    lines = ["## Latency split (speculative run)", ""]
    if not summary or not summary.get("speedups"):
        lines.append("_Not yet available — benchmark has not produced a speculative run._")
        lines.append("")
        return lines

    entry = _pick_latency_entry(summary)
    run = run_files.get((entry or {}).get("speculative_run_id"))
    if run is None or "time_split" not in run.get("aggregate", {}):
        lines.append("_Not yet available — the speculative run JSON has no `time_split`._")
        lines.append("")
        return lines

    time_split: dict[str, float] = run["aggregate"]["time_split"]
    total = sum(v for v in time_split.values() if isinstance(v, (int, float))) or None
    lines.append(f"Run: `{run['run_id']}`")
    lines.append("")
    lines.append("| Phase | Seconds | % of total |")
    lines.append("|---|---|---|")
    for phase in ("draft_s", "verify_s", "sampling_s", "other_s"):
        v = time_split.get(phase)
        pct = f"{v / total * 100:.1f}%" if (v is not None and total) else "n/a"
        lines.append(f"| {phase.replace('_s', '')} | {_fmt(v, nd=3)} | {pct} |")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_report(results_dir: str = "results") -> str:
    """Read results/*.json + summary.json + equivalence.json and write report.md.

    Returns the path to the written ``report.md`` (as a str). Never raises on
    missing input files -- absent stages render as a "not yet run" placeholder
    section instead.
    """
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    summary = _load_json(results_path / "summary.json")
    equivalence = _load_json(results_path / "equivalence.json")
    if equivalence is None:
        equivalence = (summary or {}).get("equivalence")
    run_files = _load_runs(results_path)

    lines: list[str] = ["# Speculative Decoding — Benchmark Report", ""]
    lines += _section_header(summary, run_files)
    lines += _section_headline(summary, run_files)
    lines += _section_sweep(summary)
    lines += _section_equivalence(equivalence)
    lines += _section_latency(summary, run_files)

    out_path = results_path / "report.md"
    out_path.write_text("\n".join(lines).rstrip() + "\n")
    return str(out_path)
