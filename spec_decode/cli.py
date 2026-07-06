"""Command-line interface for the speculative decoding engine.

Entry point: ``spec-decode`` (see ``pyproject.toml``). Three subcommands:

  generate   -- interactive demo: streams tokens live, color-coded by source.
  benchmark  -- runs the Block 4 benchmark harness, then builds the report.
  sweep      -- runs the Block 4 K-sweep, rebuilds summary.json, plots K.

Block 2 (spec_decode.core.decoder: SpeculativeDecoder / AutoregressiveBaseline)
is imported lazily, inside the function bodies that need it, so
``spec-decode --help`` / ``spec-decode generate --help`` keep working even
before that module exists (it's built in parallel against the same frozen
``interfaces.py`` contracts). Block 4 (spec_decode.benchmark) already exists
and is imported directly where used.

``benchmark``/``sweep`` group runs by ``(config_name, temperature,
max_tokens)`` (see ``spec_decode.benchmark.metrics.build_summary``): a plain
single-K run and its K-sweep counterpart are kept in *separate* groups by
using a distinct ``config_name`` for the sweep (``f"{config}_sweep"``), so
``reporting.report``/``reporting.plots`` can tell headline vs sweep data
apart purely from the number of speculative runs in a group (>=2 => sweep).
"""
from __future__ import annotations

import sys
from typing import Optional

import click

_CONFIGS = ("primary", "all_gguf", "hf_only", "stretch_7b", "mixed", "mixed_3b")

# Fixed so results are reproducible run-to-run (CLAUDE.md convention 1: an
# explicit torch.Generator seed everywhere sampling happens); not a reported
# benchmark number, just an RNG seed default.
_SEED_BASE = 1234
_WARMUP = 2


@click.group()
def main() -> None:
    """spec-decode: draft-then-verify speculative decoding engine."""


# ---------------------------------------------------------------------------
# generate -- the live demo
# ---------------------------------------------------------------------------
@main.command()
@click.option("--prompt", "-p", required=True, help="Prompt text to generate from.")
@click.option(
    "--config", type=click.Choice(_CONFIGS), default="primary", show_default=True,
    help="Model pair configuration (spec_decode.models.registry.load_pair).",
)
@click.option("--k", type=int, default=4, show_default=True, help="Draft tokens per round.")
@click.option("--temperature", type=float, default=0.8, show_default=True)
@click.option("--max-tokens", type=int, default=200, show_default=True)
@click.option("--seed", type=int, default=None, help="RNG seed (default: nondeterministic).")
def generate(prompt: str, config: str, k: int, temperature: float, max_tokens: int,
             seed: Optional[int]) -> None:
    """Stream a speculative-decoding generation live, token by token."""
    import interfaces
    from spec_decode.core.decoder import SpeculativeDecoder
    from spec_decode.models import registry

    click.secho(f"config={config}  K={k}  T={temperature}  max_tokens={max_tokens}  seed={seed}",
                dim=True)
    click.secho(prompt, dim=True, nl=False)

    color_by_source = {
        interfaces.SRC_ACCEPTED: "green",
        interfaces.SRC_RESAMPLED: "yellow",
        interfaces.SRC_BONUS: "yellow",
    }

    def on_token(token_id: int, source: str, text: str) -> None:
        # Frozen callback contract (interfaces.py): (token_id, source, text_delta).
        if token_id in pair.stop_token_ids:
            return  # don't render "<|im_end|>" etc. in the stream
        click.secho(text, fg=color_by_source.get(source, None), nl=False)
        sys.stdout.flush()

    click.echo("Loading model pair...", err=True)
    pair = registry.load_pair(config)
    decoder = SpeculativeDecoder(pair, K=k)

    result = decoder.generate(
        prompt, max_tokens=max_tokens, K=k, temperature=temperature, seed=seed,
        on_token=on_token,
    )

    click.echo()  # close out the streamed line
    click.secho("-" * 60, dim=True)
    acc = result.acceptance_rate
    acc_str = f"{acc:.1%}" if acc is not None else "n/a"
    click.echo(
        f"{click.style('acceptance rate', bold=True)}: {acc_str}   "
        f"{click.style('tokens/s', bold=True)}: {result.tokens_per_second:.2f}   "
        f"{click.style('drafted/accepted', bold=True)}: {result.drafted}/{result.accepted}   "
        f"{click.style('K', bold=True)}: {k}"
    )
    click.echo(
        f"generated_tokens: {result.generated_tokens}   "
        f"ttft: {result.ttft_s:.3f}s   total: {result.total_time_s:.3f}s   "
        f"finish_reason: {result.finish_reason}"
    )


# ---------------------------------------------------------------------------
# benchmark -- run the harness, build the report + figures
# ---------------------------------------------------------------------------
@main.command()
@click.option("--config", type=click.Choice(_CONFIGS), default="primary", show_default=True)
@click.option("--n-prompts", type=int, default=30, show_default=True)
@click.option("--max-tokens", type=int, default=128, show_default=True)
@click.option("--k", type=int, default=4, show_default=True)
@click.option("--temperature", type=float, default=0.8, show_default=True)
@click.option("--sweep", is_flag=True, default=False, help="Also run the K-sweep before reporting.")
@click.option("--results-dir", default="results", show_default=True)
def benchmark(config: str, n_prompts: int, max_tokens: int, k: int, temperature: float,
              sweep: bool, results_dir: str) -> None:
    """Run baseline + speculative benchmarks, then build report.md and figures."""
    from pathlib import Path

    import interfaces
    from spec_decode.benchmark import metrics
    from spec_decode.benchmark.prompts import load_prompts
    from spec_decode.benchmark.runner import Benchmark, KSweep
    from spec_decode.models import registry

    out_dir = Path(results_dir)

    def _write(run: dict) -> None:
        metrics.write_run_json(out_dir / f"{run['run_id']}.json", run)

    click.echo(f"Loading model pair (config={config})...")
    pair = registry.load_pair(config)

    click.echo(
        f"Running benchmark: config={config} n_prompts={n_prompts} "
        f"max_tokens={max_tokens} K={k} T={temperature} -> {results_dir}/"
    )
    bench = Benchmark(
        pair, load_prompts(n=n_prompts + _WARMUP), max_tokens=max_tokens,
        temperature=temperature, seed_base=_SEED_BASE, warmup=_WARMUP,
    )
    _write(bench.run_baseline(config_name=config))
    _write(bench.run_speculative(K=k, config_name=config))

    if sweep:
        click.echo(f"Running K-sweep over K={list(interfaces.K_SWEEP)}...")
        ksweep = KSweep(
            pair, load_prompts(n=n_prompts + _WARMUP), Ks=list(interfaces.K_SWEEP),
            max_tokens=max_tokens, temperature=temperature, seed_base=_SEED_BASE,
            warmup=_WARMUP, config_name=f"{config}_sweep",
        )
        ksweep.run(writer=_write)

    metrics.build_summary(results_dir)

    from spec_decode.reporting import plots, report

    report_path = report.build_report(results_dir=results_dir)
    figures = plots.generate_all_figures(results_dir=results_dir)

    click.secho(f"Report written to {report_path}", fg="green")
    n_figs = sum(1 for v in figures.values() if v)
    click.echo(f"Figures: {n_figs}/{len(figures)} written to {results_dir}/figures/")


# ---------------------------------------------------------------------------
# sweep -- K-sweep only, throughput-vs-K figure
# ---------------------------------------------------------------------------
@main.command()
@click.option("--config", type=click.Choice(_CONFIGS), default="primary", show_default=True)
@click.option("--sweep-prompts", type=int, default=10, show_default=True)
@click.option("--max-tokens", type=int, default=96, show_default=True)
@click.option("--results-dir", default="results", show_default=True)
def sweep(config: str, sweep_prompts: int, max_tokens: int, results_dir: str) -> None:
    """Run the K-sweep, rebuild summary.json, plot throughput vs K."""
    from pathlib import Path

    import interfaces
    from spec_decode.benchmark import metrics
    from spec_decode.benchmark.prompts import load_prompts
    from spec_decode.benchmark.runner import KSweep
    from spec_decode.models import registry

    out_dir = Path(results_dir)
    config_name = f"{config}_sweep"

    click.echo(f"Loading model pair (config={config})...")
    pair = registry.load_pair(config)

    click.echo(
        f"Running K-sweep: config={config} sweep_prompts={sweep_prompts} "
        f"max_tokens={max_tokens} K={list(interfaces.K_SWEEP)} -> {results_dir}/"
    )
    ksweep = KSweep(
        pair, load_prompts(n=sweep_prompts + _WARMUP), Ks=list(interfaces.K_SWEEP),
        max_tokens=max_tokens, temperature=0.8, seed_base=_SEED_BASE, warmup=_WARMUP,
        config_name=config_name,
    )
    ksweep.run(writer=lambda run: metrics.write_run_json(out_dir / f"{run['run_id']}.json", run))

    summary = metrics.build_summary(results_dir)

    from spec_decode.reporting import plots

    fig_path = plots.plot_throughput_vs_k(results_dir=results_dir)

    optimal_k = None
    for entry in summary.get("optimal_k", []):
        if entry.get("config_name") == config_name:
            optimal_k = entry.get("K")
            break

    if fig_path:
        click.secho(f"Figure written to {fig_path}", fg="green")
    if optimal_k is not None:
        click.secho(f"Optimal K = {optimal_k}", fg="green", bold=True)
    else:
        click.secho("Optimal K not available (summary.json missing sweep data).", fg="yellow")


if __name__ == "__main__":
    main()
