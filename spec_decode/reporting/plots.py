"""Figure generation for the benchmark report.

Every figure reads only ``results/*.json`` (the frozen per-run schema from
``interfaces.py``), ``results/summary.json``, and ``results/equivalence.json``
-- see ``spec_decode/reporting/report.py``'s module docstring for the
summary/equivalence shape this module assumes. No number is hardcoded.

Palette & mark conventions (dataviz skill, light/print-safe surface):
    speculative = blue   #2a78d6  (categorical slot 1 -- the accent)
    baseline    = gray   #52514e  (secondary ink -- the "context" series)
    4-phase latency breakdown (draft/verify/sampling/other) uses categorical
    slots 1-4 (blue / aqua / yellow / green) since that is a part-to-whole
    comparison, not a baseline-vs-accent one.

All figures are saved as PNG at dpi=220 into ``results/figures/``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless: every figure here is saved to disk, never shown
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Palette (see dataviz skill references/palette.md -- light mode)
# ---------------------------------------------------------------------------
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

BLUE = "#2a78d6"    # categorical slot 1 -- speculative / accent
AQUA = "#1baf7a"    # categorical slot 2
YELLOW = "#eda100"  # categorical slot 3
GREEN = "#008300"   # categorical slot 4
VIOLET = "#4a3aa7"  # categorical slot 5
GRAY = INK_SECONDARY  # baseline / context (emphasis pattern)

DPI = 220

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 11,
    "text.color": INK_PRIMARY,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_PRIMARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Recessive hairline grid, no top/right spines, muted ticks."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _figures_dir(results_dir: str) -> Path:
    p = Path(results_dir) / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_runs(results_dir: Path) -> dict[str, dict]:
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


def _group_key(entry: dict) -> tuple:
    return (entry.get("config_name"), entry.get("temperature"), entry.get("max_tokens"))


def _split_headline_and_sweep(summary: dict):
    """Partition summary["speedups"] into standalone (headline) runs vs
    K-sweep groups, using summary["optimal_k"] as the sweep-group signal (a
    group appears there iff it has >= 2 speculative runs). See
    ``spec_decode/reporting/report.py``'s module docstring for the full
    summary.json shape this assumes.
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
# 1. throughput vs K
# ---------------------------------------------------------------------------
def plot_throughput_vs_k(results_dir: str = "results") -> Optional[str]:
    """tokens/sec vs K from the sweep runs, baseline as a horizontal reference."""
    results_path = Path(results_dir)
    summary = _load_json(results_path / "summary.json")
    if not summary or not summary.get("optimal_k"):
        print("plot_throughput_vs_k: skipping (no results/summary.json sweep data)")
        return None

    _, sweep_groups, optimal_by_key = _split_headline_and_sweep(summary)
    if not sweep_groups:
        print("plot_throughput_vs_k: skipping (no results/summary.json sweep data)")
        return None

    # One K-sweep group per figure; pick deterministically if more than one.
    key = sorted(sweep_groups, key=lambda k: (k[0] or ""))[0]
    config_name = key[0]
    entries = sorted(sweep_groups[key], key=lambda e: e.get("K") or 0)
    ks = [e["K"] for e in entries]
    tps = [e["speculative_tokens_per_s"] for e in entries]
    baseline_tps = entries[0].get("baseline_tokens_per_s") if entries else None
    optimal_k = optimal_by_key.get(key, {}).get("K")

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=DPI)
    _style_axes(ax)
    ax.plot(ks, tps, color=BLUE, linewidth=2, marker="o", markersize=7,
             markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="Speculative (K sweep)", zorder=3)

    if baseline_tps is not None:
        ax.axhline(baseline_tps, color=GRAY, linewidth=2, linestyle="--",
                    label="Baseline (autoregressive)", zorder=2)

    # Headroom above the highest point so the optimal-K annotation never
    # collides with the title (render-and-look check from the dataviz skill).
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.2)

    if optimal_k is not None and optimal_k in ks:
        idx = ks.index(optimal_k)
        ax.annotate(
            f"optimal K={optimal_k}\n{tps[idx]:.1f} tok/s",
            xy=(optimal_k, tps[idx]), xytext=(0, 14), textcoords="offset points",
            ha="center", fontsize=10, color=INK_PRIMARY,
            arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=1),
        )

    ax.set_xlabel("K (draft tokens per round)")
    ax.set_ylabel("Tokens / second")
    ax.set_title("Throughput vs K", pad=14)
    ax.text(0.5, 1.1, f"config `{config_name}`", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=9.5, color=INK_MUTED)
    ax.set_xticks(ks)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    out = _figures_dir(results_dir) / "throughput_vs_k.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------------------
# 2. acceptance rate by draft position
# ---------------------------------------------------------------------------
def plot_acceptance_by_position(results_dir: str = "results") -> Optional[str]:
    """Acceptance rate per draft position (1..K); the story is monotonic decline."""
    results_path = Path(results_dir)
    summary = _load_json(results_path / "summary.json")
    run_files = _load_runs(results_path)

    run = None
    if summary:
        headline, sweep_groups, _ = _split_headline_and_sweep(summary)
        for e in headline:
            candidate = run_files.get(e.get("speculative_run_id"))
            if candidate and candidate.get("aggregate", {}).get("accept_by_position"):
                run = candidate
                break
        if run is None:
            # Fall back to the largest-K run in any sweep group.
            all_sweep_entries = [e for entries in sweep_groups.values() for e in entries]
            for e in sorted(all_sweep_entries, key=lambda e: -(e.get("K") or 0)):
                candidate = run_files.get(e.get("speculative_run_id"))
                if candidate and candidate.get("aggregate", {}).get("accept_by_position"):
                    run = candidate
                    break

    if run is None:
        print("plot_acceptance_by_position: skipping (no run with accept_by_position found)")
        return None

    rates = run["aggregate"]["accept_by_position"]
    positions = list(range(1, len(rates) + 1))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=DPI)
    _style_axes(ax)
    bars = ax.bar(positions, [r * 100 for r in rates], color=BLUE, width=0.6, zorder=3)

    ax.set_xlabel("Draft position")
    ax.set_ylabel("Acceptance rate (%)")
    ax.set_title("Acceptance rate by draft position", pad=14)
    ax.text(0.5, 1.12, f"run `{run['run_id']}`", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=9.5, color=INK_MUTED)
    ax.set_xticks(positions)
    ax.set_ylim(0, 100)

    # Direct-label the first and last bars -- the endpoints tell the story.
    for i in (0, len(rates) - 1):
        ax.annotate(f"{rates[i] * 100:.0f}%", xy=(positions[i], rates[i] * 100),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=10, color=INK_SECONDARY)

    if len(rates) > 1 and rates[0] > rates[-1]:
        # Axes-fraction placement (not anchored to a bar) so the note never
        # collides with a bar regardless of the exact values.
        ax.text(
            0.98, 0.97,
            "acceptance declines with draft position\n(later drafts diverge more from the target)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=INK_SECONDARY,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=AXIS, linewidth=1),
        )

    fig.tight_layout()
    out = _figures_dir(results_dir) / "acceptance_by_position.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------------------
# 3. speedup bar (baseline vs speculative per config)
# ---------------------------------------------------------------------------
def plot_speedup_bar(results_dir: str = "results") -> Optional[str]:
    """Baseline vs speculative tokens/sec bars per config, speedup labeled."""
    results_path = Path(results_dir)
    summary = _load_json(results_path / "summary.json")
    if not summary or not summary.get("speedups"):
        print("plot_speedup_bar: skipping (no results/summary.json speedup entries)")
        return None

    headline, _, _ = _split_headline_and_sweep(summary)
    speedups = [e for e in headline if e.get("baseline_tokens_per_s") is not None]
    if not speedups:
        print("plot_speedup_bar: skipping (no standalone run has a matching baseline)")
        return None

    configs = [e["config_name"] for e in speedups]
    base_vals = [e["baseline_tokens_per_s"] for e in speedups]
    spec_vals = [e["speculative_tokens_per_s"] for e in speedups]

    x = range(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(configs)), 4.5), dpi=DPI)
    _style_axes(ax)
    bars_base = ax.bar([i - width / 2 for i in x], base_vals, width=width,
                        color=GRAY, label="Baseline", zorder=3)
    bars_spec = ax.bar([i + width / 2 for i in x], spec_vals, width=width,
                        color=BLUE, label="Speculative", zorder=3)

    for i, e in enumerate(speedups):
        speedup = e.get("speedup")
        label = f"{speedup:.2f}×" if isinstance(speedup, (int, float)) else "n/a"
        ax.annotate(label, xy=(i + width / 2, spec_vals[i]),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=10, fontweight="bold", color=INK_PRIMARY)

    ax.set_xticks(list(x))
    ax.set_xticklabels(configs)
    ax.set_ylabel("Tokens / second")
    ax.set_title("Baseline vs speculative throughput")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    out = _figures_dir(results_dir) / "speedup_bar.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------------------
# 4. latency breakdown (draft/verify/sampling/other), per-token normalized
# ---------------------------------------------------------------------------
def _pick_representative_entry(summary: dict) -> Optional[dict]:
    """The speedup entry to feature in single-run figures (latency breakdown).

    Prefers a standalone (non-sweep) run; falls back to the optimal run of
    the first K-sweep group.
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


def plot_latency_breakdown(results_dir: str = "results") -> Optional[str]:
    """Stacked draft/verify/sampling/other seconds per token, spec vs baseline."""
    results_path = Path(results_dir)
    summary = _load_json(results_path / "summary.json")
    if not summary or not summary.get("speedups"):
        print("plot_latency_breakdown: skipping (no results/summary.json speedup entries)")
        return None

    run_files = _load_runs(results_path)
    e = _pick_representative_entry(summary)
    spec_run = run_files.get((e or {}).get("speculative_run_id"))
    base_run = run_files.get((e or {}).get("baseline_run_id"))
    if spec_run is None or base_run is None:
        print("plot_latency_breakdown: skipping (main run JSON files not found)")
        return None

    def _per_token_split(run: dict) -> Optional[dict[str, float]]:
        time_split = run.get("aggregate", {}).get("time_split")
        per_prompt = run.get("per_prompt", [])
        total_tokens = sum(p.get("gen_tokens", 0) for p in per_prompt)
        if not time_split or not total_tokens:
            return None
        return {k: v / total_tokens for k, v in time_split.items()}

    spec_split = _per_token_split(spec_run)
    base_split = _per_token_split(base_run)
    if spec_split is None or base_split is None:
        print("plot_latency_breakdown: skipping (missing time_split or token counts)")
        return None

    phases = ["draft_s", "verify_s", "sampling_s", "other_s"]
    colors = {"draft_s": BLUE, "verify_s": AQUA, "sampling_s": YELLOW, "other_s": GREEN}
    labels = {"draft_s": "draft", "verify_s": "verify", "sampling_s": "sampling", "other_s": "other"}

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=DPI)
    _style_axes(ax)

    bar_labels = ["Speculative", "Baseline"]
    bottoms = [0.0, 0.0]
    for phase in phases:
        vals = [spec_split.get(phase, 0.0), base_split.get(phase, 0.0)]
        ax.bar(bar_labels, vals, bottom=bottoms, width=0.5, color=colors[phase],
               label=labels[phase], zorder=3)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    for i, total in enumerate(bottoms):
        ax.annotate(f"{total * 1000:.1f} ms/token", xy=(i, total), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=10, color=INK_PRIMARY)

    ax.set_ylabel("Seconds / generated token")
    ax.set_title("Latency breakdown (per token)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()

    out = _figures_dir(results_dir) / "latency_breakdown.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------------------
# 5. token frequency overlay (equivalence gate visualization)
# ---------------------------------------------------------------------------
def plot_token_frequency_overlay(results_dir: str = "results") -> Optional[str]:
    """Overlay speculative vs baseline token frequencies (rank-ordered, log-y)."""
    results_path = Path(results_dir)
    equivalence = _load_json(results_path / "equivalence.json")
    if not equivalence or not equivalence.get("token_counts_top"):
        print("plot_token_frequency_overlay: skipping (no results/equivalence.json token_counts_top)")
        return None

    rows = equivalence["token_counts_top"]
    rows = sorted(rows, key=lambda r: -(r[1] + r[2]))
    ranks = list(range(1, len(rows) + 1))
    spec_counts = [r[1] for r in rows]
    base_counts = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=DPI)
    _style_axes(ax, grid_axis="both")
    ax.plot(ranks, spec_counts, color=BLUE, linewidth=2, marker="o", markersize=5,
             markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1,
             label="Speculative", zorder=3)
    ax.plot(ranks, base_counts, color=GRAY, linewidth=2, marker="s", markersize=5,
             markerfacecolor=GRAY, markeredgecolor=SURFACE, markeredgewidth=1,
             label="Baseline (target-only)", zorder=3)

    ax.set_yscale("log")
    ax.set_xlabel("Token rank (by combined frequency)")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Token frequency: speculative vs baseline")
    ax.legend(frameon=False, loc="best")

    chi2 = equivalence.get("chi2")
    dof = equivalence.get("dof")
    p_value = equivalence.get("p_value")
    kl = equivalence.get("symmetric_kl")
    text = (
        f"chi2 = {chi2:.2f}\n" if isinstance(chi2, (int, float)) else "chi2 = n/a\n"
    )
    text += f"dof = {dof}\n" if dof is not None else "dof = n/a\n"
    text += (
        f"p = {p_value:.4f}\n" if isinstance(p_value, (int, float)) else "p = n/a\n"
    )
    text += f"symmetric KL = {kl:.6f}" if isinstance(kl, (int, float)) else "symmetric KL = n/a"
    ax.text(
        0.98, 0.98, text, transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
        color=INK_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=AXIS, linewidth=1),
    )

    fig.tight_layout()
    out = _figures_dir(results_dir) / "token_frequency_overlay.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def generate_all_figures(results_dir: str = "results") -> dict[str, Optional[str]]:
    """Run all five figure functions; skip (with a printed note) missing data."""
    fns = {
        "throughput_vs_k": plot_throughput_vs_k,
        "acceptance_by_position": plot_acceptance_by_position,
        "speedup_bar": plot_speedup_bar,
        "latency_breakdown": plot_latency_breakdown,
        "token_frequency_overlay": plot_token_frequency_overlay,
    }
    out: dict[str, Optional[str]] = {}
    for name, fn in fns.items():
        out[name] = fn(results_dir)
    return out
