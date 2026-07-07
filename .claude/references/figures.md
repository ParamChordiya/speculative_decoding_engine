# Figures: regenerate everything, make it beautiful and honest

Read before making any figure. Every figure is regenerated fresh from the real data — never screenshot or reuse an ugly existing plot, and never draw a number that isn't in the project's artifacts.

## Two hard rules

1. **Faithful to data.** Every value plotted comes from a real file in the project (`results/*.json`, logs, etc.). If a figure would require data that doesn't exist, don't make it — flag it (see `data_grounding.md`).
2. **Vector and legible.** Prefer PDF/PGF vector output so Overleaf renders crisply at any zoom. Fonts in figures should roughly match the paper (serif or a clean sans), sized so labels are readable in a printed two-column page (≈ 8–10pt effective).

## House style (data plots — matplotlib)

Aim for the clean, restrained look of a good NeurIPS/ICML figure, not default matplotlib.

- **Save as PDF** (`plt.savefig('paper/figures/name.pdf', bbox_inches='tight')`). Also emit a PNG preview if helpful.
- **Palette:** a small, colorblind-safe set. Good default: a muted blue `#2C6E8F`, warm orange `#E07B39`, green `#4C9A6E`, grey `#6B6B6B`. Use color to distinguish series, not to decorate. Max ~5 colors per figure.
- **No chartjunk:** no gridline clutter (light horizontal gridlines only if they aid reading), no boxed legends crammed in corners, no 3D, no drop shadows. `despine` the top/right axes.
- **Label everything:** axis labels with units, a short informative title (or none if the caption carries it), a legend only when there are multiple series.
- **Show uncertainty** when you have repeats: error bars or a shaded band (mean ± std). If you only ran once, don't fake a band — say so.
- **Consistent typography** across all figures: same font family, same label sizes, same color mapping for the same series across different plots (e.g., "baseline" is always grey, "ours" always blue).
- **Annotate the headline** where it helps: mark the best K, the crossover point, the equivalence statistic — a small text annotation beats making the reader hunt.

Suggested matplotlib preamble to standardize the look:

```python
import matplotlib.pyplot as plt
plt.rcParams.update({
    "figure.figsize": (5.5, 3.4),
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})
PALETTE = {"baseline": "#6B6B6B", "ours": "#2C6E8F",
           "c": "#E07B39", "d": "#4C9A6E"}
```

## The architecture diagram

This is often the figure people look at first. Make it genuinely good.

- **Preferred: TikZ** (in the `.tex`), for camera-ready vector quality and font consistency with the paper. Use rounded `node` blocks, clear directional arrows, and grouping (`fit`/`background` layers) to show subsystems. Keep it to one clear left-to-right or top-down flow.
- **Acceptable: Graphviz `.dot` or Mermaid**, rendered to **PDF or SVG** (not PNG) and `\includegraphics`'d. Style it: readable font, sensible node spacing, subgraph clusters for the major blocks.
- Show the real components and the real data flow of *this* project's method. Draw control/loop branches explicitly (e.g., a reject→resample branch, a verification loop). Label edges with what flows along them (tokens, logits, distributions).
- Keep it uncluttered: 5–9 primary nodes is usually right. If it's getting busy, group into sub-blocks.

## Conceptual/schematic figures

Optional. Only make one if it genuinely aids understanding and is faithful to the method (e.g., a small schematic of the draft-verify-accept timeline). If the concept is borrowed from another paper, **redraw it in your own style and cite the source in the caption.** Never reproduce another paper's figure as an image.

## Captions

Every caption: (1) says what the figure shows, (2) states what the reader should conclude, (3) names the condition/setting. Example shape: "Throughput versus speculation length K on \<hardware\>. Throughput peaks at K=\<n\> then declines as acceptance falls; beyond this point the extra draft passes cost more than they save." Captions go *below* figures in most CS classes.

## Bookkeeping

- Save all figures to `paper/figures/`.
- Keep the generating scripts in `paper/figures/scripts/` so figures are reproducible and the integrity-auditor can trace each plotted value to source data.
- Name files descriptively (`throughput_vs_k.pdf`, `architecture.pdf`), not `fig1.pdf`.
