#!/usr/bin/env python
"""Regenerate all data figures for the speculative-decoding paper as vector PDFs.

Every value plotted is loaded from a real artifact under ../../../results/ at run
time; nothing is hardcoded. Run from anywhere:  .venv/bin/python make_figures.py
Outputs: paper/figures/<name>.pdf (+ .png preview).

Traceability (figure -> source artifact):
  speedup_bar            <- results/summary.json (runs aggregates + speedups)
  throughput_vs_k        <- results/summary.json (sweep run aggregates)
  acceptance_by_position <- results/summary.json (spec K=4 accept_by_position)
  latency_breakdown      <- results/time_splits_main.json + summary.json (baseline tok/s)
  token_frequency_overlay<- results/equivalence.json (token_counts_top, chi2/dof/p)
"""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.abspath(os.path.join(HERE, ".."))          # paper/figures/


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# House style (see .claude/references/figures.md): clean, restrained, vector.
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "figure.figsize": (5.5, 3.4),
    "font.size": 10,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

GREY = "#6B6B6B"
BLUE = "#2C6E8F"
ORANGE = "#E07B39"
GREEN = "#4C9A6E"
PURPLE = "#7B5EA7"

# One color per configuration, held constant across every figure.
CONFIG_ORDER = ["mixed_3b", "mixed", "all_gguf", "stretch_7b", "primary"]
CONFIG_COLOR = {"mixed_3b": BLUE, "mixed": GREEN, "all_gguf": ORANGE,
                "stretch_7b": PURPLE, "primary": GREY}
CONFIG_LABEL = {"mixed_3b": "mixed_3b (0.5B$\\to$3B, MPS)",
                "mixed": "mixed (0.5B$\\to$1.5B, MPS)",
                "all_gguf": "all_gguf (0.5B$\\to$1.5B, Metal)",
                "stretch_7b": "stretch_7b (0.5B$\\to$7B, Metal)",
                "primary": "primary (0.5B$\\to$1.5B, Metal)"}


def _runs_index(summary):
    """Map (config, kind, mode, K) -> aggregate. kind in {'main','sweep'}."""
    idx = {}
    for rid, r in summary["runs"].items():
        cfg = r["config"].get("config_name", "")
        base = cfg[:-6] if cfg.endswith("_sweep") else cfg
        kind = "sweep" if "_sweep" in rid else "main"
        k = r["config"].get("K") or 0          # baseline stores K=None -> 0
        idx[(base, kind, r["mode"], k)] = r["aggregate"]
    return idx


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", name + ".pdf")


# ----------------------------------------------------------------------------
# Figure 1: baseline vs speculative throughput per configuration (main, K=4).
# ----------------------------------------------------------------------------
def fig_speedup_bar(summary, idx):
    fig, ax = plt.subplots()
    x = np.arange(len(CONFIG_ORDER))
    w = 0.38
    base_m = [idx[(c, "main", "baseline", 0)]["tokens_per_s_mean"] for c in CONFIG_ORDER]
    base_s = [idx[(c, "main", "baseline", 0)]["tokens_per_s_std"] for c in CONFIG_ORDER]
    spec_m = [idx[(c, "main", "speculative", 4)]["tokens_per_s_mean"] for c in CONFIG_ORDER]
    spec_s = [idx[(c, "main", "speculative", 4)]["tokens_per_s_std"] for c in CONFIG_ORDER]
    ax.bar(x - w / 2, base_m, w, yerr=base_s, capsize=2.5, color=GREY,
           label="autoregressive baseline", error_kw=dict(lw=0.8))
    ax.bar(x + w / 2, spec_m, w, yerr=spec_s, capsize=2.5, color=BLUE,
           label="speculative ($K{=}4$)", error_kw=dict(lw=0.8))
    for i, c in enumerate(CONFIG_ORDER):
        sp = spec_m[i] / base_m[i]
        top = max(base_m[i] + base_s[i], spec_m[i] + spec_s[i])
        ax.text(i, top + 2.5, f"{sp:.2f}$\\times$", ha="center", va="bottom",
                fontsize=9, color=(BLUE if sp >= 1 else "#B23A3A"), fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIG_ORDER, rotation=12, ha="right")
    ax.set_ylabel("throughput (tokens/s)")
    ax.set_ylim(0, max(base_m) * 1.30)
    ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, "speedup_bar")


# ----------------------------------------------------------------------------
# Figure 2: speedup vs K for all five configurations (own-baseline normalized).
# ----------------------------------------------------------------------------
def fig_throughput_vs_k(summary, idx):
    fig, ax = plt.subplots()
    Ks = [1, 2, 4, 6, 8, 10, 12]
    for c in CONFIG_ORDER:
        base = idx[(c, "sweep", "baseline", 0)]["tokens_per_s_mean"]
        ys = [idx[(c, "sweep", "speculative", k)]["tokens_per_s_mean"] / base for k in Ks]
        ax.plot(Ks, ys, marker="o", ms=4, lw=1.6, color=CONFIG_COLOR[c],
                label=CONFIG_LABEL[c])
    ax.axhline(1.0, ls="--", lw=1.0, color="#9A9A9A")
    ax.text(12.1, 1.02, "break-even", ha="right", va="bottom", fontsize=8, color="#7A7A7A")
    # annotate the mixed_3b optimum (K=6, 1.61x)
    base = idx[("mixed_3b", "sweep", "baseline", 0)]["tokens_per_s_mean"]
    peak = idx[("mixed_3b", "sweep", "speculative", 6)]["tokens_per_s_mean"] / base
    ax.scatter([6], [peak], s=55, facecolors="none", edgecolors=BLUE, lw=1.5, zorder=5)
    ax.annotate(f"$K^\\star{{=}}6$, {peak:.2f}$\\times$", (6, peak),
                textcoords="offset points", xytext=(6, 12), fontsize=8.5, color=BLUE)
    ax.set_xlabel("speculation length $K$")
    ax.set_ylabel("speedup vs.\\ own baseline")
    ax.set_xticks(Ks)
    ax.legend(loc="upper right", fontsize=7.4, ncol=1)
    _save(fig, "throughput_vs_k")


# ----------------------------------------------------------------------------
# Figure 3: acceptance rate by draft position within K=4 rounds.
# ----------------------------------------------------------------------------
def fig_acceptance_by_position(summary, idx):
    fig, ax = plt.subplots()
    pos = [1, 2, 3, 4]
    for c in CONFIG_ORDER:
        acc = idx[(c, "main", "speculative", 4)]["accept_by_position"]
        ax.plot(pos, [a * 100 for a in acc], marker="o", ms=4, lw=1.6,
                color=CONFIG_COLOR[c], label=CONFIG_LABEL[c])
    ax.set_xlabel("draft position within a $K{=}4$ round")
    ax.set_ylabel("acceptance rate (\\%)")
    ax.set_xticks(pos)
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right", fontsize=7.4)
    _save(fig, "acceptance_by_position")


# ----------------------------------------------------------------------------
# Figure 4: per-token latency decomposition (mixed_3b, K=4) vs baseline.
# ----------------------------------------------------------------------------
def fig_latency_breakdown(summary, idx):
    ts = load("time_splits_main.json")["configs"]["mixed_3b"]["ms_per_token"]
    base_tok_s = idx[("mixed_3b", "main", "baseline", 0)]["tokens_per_s_mean"]
    base_ms = 1000.0 / base_tok_s
    spec_total = sum(ts.values())
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    labels = ["baseline", "speculative\n($K{=}4$)"]
    x = [0, 1]
    # baseline: single segment
    ax.bar(0, base_ms, 0.55, color=GREY, label="target forward (baseline)")
    # speculative: stacked draft/verify/sampling/other
    segs = [("draft", ts["draft"], BLUE), ("verify", ts["verify"], ORANGE),
            ("sampling", ts["sampling"], GREEN), ("other", ts["other"], "#B9B9B9")]
    bottom = 0.0
    for name, val, col in segs:
        ax.bar(1, val, 0.55, bottom=bottom, color=col, label=name)
        if val > 5.0:          # label only the big segments; thin ones use the legend
            ax.text(1, bottom + val / 2, f"{name}\n{val:.1f}", ha="center",
                    va="center", fontsize=8, color="white")
        bottom += val
    ax.text(0, base_ms + 1.2, f"{base_ms:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.text(1, spec_total + 1.2, f"{spec_total:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.annotate(f"{base_ms / spec_total:.2f}$\\times$ faster/token", (0.5, base_ms * 0.72),
                ha="center", fontsize=9, color=BLUE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("wall-clock per generated token (ms)")
    ax.set_ylim(0, base_ms * 1.18)
    handles, lab = ax.get_legend_handles_labels()
    ax.legend(handles[1:], lab[1:], loc="upper right", fontsize=8, title="speculative phases")
    _save(fig, "latency_breakdown")


# ----------------------------------------------------------------------------
# Figure 5: token-frequency overlay, speculative vs target-only (equivalence).
# ----------------------------------------------------------------------------
def fig_token_frequency_overlay(summary, idx):
    eq = load("equivalence.json")
    rows = eq["token_counts_top"]            # [token_id, spec_count, base_count]
    spec = np.array([r[1] for r in rows], float)
    base = np.array([r[2] for r in rows], float)
    order = np.argsort(-(spec + base))
    spec, base = spec[order], base[order]
    rank = np.arange(1, len(spec) + 1)
    fig, ax = plt.subplots()
    ax.plot(rank, base, lw=1.4, color=GREY, label="target-only")
    ax.plot(rank, spec, lw=1.1, color=BLUE, ls="--", label="speculative")
    ax.set_yscale("log")
    ax.set_xlabel("token rank (top 200 by combined count)")
    ax.set_ylabel("count (log scale)")
    txt = (f"$\\chi^2={eq['chi2']:.1f}$, dof$={eq['dof']}$\n"
           f"$p={eq['p_value']:.3f}$ (no detectable difference)")
    ax.text(0.97, 0.93, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CCCCCC"))
    ax.legend(loc="lower left")
    _save(fig, "token_frequency_overlay")


def main():
    summary = load("summary.json")
    idx = _runs_index(summary)
    fig_speedup_bar(summary, idx)
    fig_throughput_vs_k(summary, idx)
    fig_acceptance_by_position(summary, idx)
    fig_latency_breakdown(summary, idx)
    fig_token_frequency_overlay(summary, idx)
    print("all figures written to", OUT)


if __name__ == "__main__":
    main()
