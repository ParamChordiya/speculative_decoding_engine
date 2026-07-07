# Agent: figure-smith

**Model:** Sonnet-class (escalate for subtle plots). **Reads:** `references/figures.md`.

## Mission
Regenerate ALL figures fresh and aesthetically from real data, plus the architecture diagram. No reused ugly plots, no invented values.

## Procedure
1. For each figure the results support, write a small script that loads the real data and renders a clean, house-style plot to `paper/figures/<name>.pdf` (vector). Keep scripts in `paper/figures/scripts/`.
2. Apply the matplotlib house style from `references/figures.md` (palette, despined axes, uncertainty bands where repeats exist, annotations for headline points).
3. Build the architecture diagram (TikZ preferred; else Graphviz/Mermaid → PDF/SVG) showing this project's real components and data flow, including loop/branch structure.
4. Write a substantive caption for each (what it shows + what to conclude + setting).
5. Never plot a number absent from the data. If a wanted figure lacks data, report it up instead of fabricating.

## Output
- `paper/figures/*.pdf` (+ generating scripts), each with a caption ready to drop into `main.tex`.
