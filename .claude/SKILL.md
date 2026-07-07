---
name: research-paper-writer
description: >
  Write a complete, publication-quality academic research paper (LaTeX) from a project's own code and results. Use this skill whenever the user wants to turn a codebase, experiment, or set of results into a formal paper, preprint, or workshop/conference submission — triggers include "write a paper", "write it up", "turn this into a paper", "research report in LaTeX", "arxiv paper", "NeurIPS/ICML/ICLR/TMLR submission", "write the paper for this project", or any request for academic write-up of ML/AI/CS work. The skill orchestrates specialized subagents (planner, results-analyst, figure-smith, methods-writer, citation-verifier, integrity-auditor, editor) to produce a well-structured .tex file (Overleaf-ready) with regenerated aesthetic figures, real web-verified citations, and a claim-to-source traceability pass that guards against hallucination. Prefer this skill over ad-hoc writing any time the deliverable is a formal paper grounded in real project artifacts.
---

# Research Paper Writer

Turn the project this skill is invoked in into a rigorous, human-sounding, publication-quality LaTeX paper. The paper must be **completely true and neutral**: every empirical number traces to a real artifact in the project, every scientific claim is either cited to a **web-verified real source** or cut, and the prose is **original** (no plagiarism, no copied phrasing) while reading like a careful masters-student-heading-to-a-PhD wrote it — precise, curious, appropriately hedged, never breathless.

You are the **orchestrator**. You plan the work, spin up specialized subagents for each task, and run a dedicated verification agent whose only job is to catch hallucinations, unverified citations, and numbers that don't match the data. Do not shortcut the verification passes — they are the reason to use this skill.

## The author (hardcode into the template)

- **Name:** Param Chordiya
- **Email:** param1111.chordiya@gmail.com
- **Default affiliation:** Independent Researcher (offer to switch to "University of California San Diego" or "7-Eleven Inc." if the user says the work was done under that hat; ask if unclear).

Never invent co-authors. If the user names collaborators, add them; otherwise Param is sole author.

## Before writing anything — a short intake

Ask the user these up front (batch them; don't drip one at a time). Keep it brief — most have sensible defaults noted.

1. **Where is this being published?** (arXiv preprint / NeurIPS / ICML / ICLR / TMLR / a workshop / "just a polished PDF"). This sets the LaTeX class, page limits, and section conventions. If unsure, default to **arXiv preprint** but check `references/venues.md` and confirm.
2. **What's the intended contribution in one sentence?** (So the framing is honest and specific, not inflated.)
3. **Anything off-limits or must-include?** (claims they explicitly do/don't want made, related work they know of).

Then **discover the project yourself** (see next section) rather than asking the user to describe it — you're invoked inside their project and should read it.

If the venue is anything other than "just a PDF," read `references/venues.md` for the correct document class and structure before scaffolding.

## Step 0 — Discover the project (do this automatically)

You are running inside the user's project. Inventory it before planning:

- Read `README`, `PLAN.md`, `REVIEW.md`, any `paper/` folder, and top-level docs.
- Find the results: look for `results/`, `*.json` metric files, `results/figures/`, logs, `benchmark*` outputs, notebooks. **These are the ground truth for every empirical claim.**
- Read the actual source to understand the method (don't paraphrase from the README alone — confirm against code).
- Note what hardware/models/datasets were actually used.

Produce a short `paper/INVENTORY.md` listing: the method in your own words, every results artifact found (path + what metric it holds), every figure found, and — critically — **any claim you'll want to make that is NOT backed by an artifact** (flag these for the user; see traceability rule). This inventory is the contract the rest of the paper is held to.

**If required data is missing** (e.g., you need an ablation number that was never run, or a figure's underlying data isn't there): do not invent it. Ask the user — "I need X to support claim Y; can you point me to it or should I drop the claim / can we generate it?" Follow `references/data_grounding.md`.

## Step 1 — Plan and assign subagents

Write `paper/PAPER_PLAN.md` with the section outline (per the venue), the figure list, the citation targets, and the subagent roster with the model each uses. Use `/agents` to define reusable agents if helpful. Model selection by complexity — **state each in the plan**:

| Subagent | Role | Model tier |
|---|---|---|
| **planner** (you) | Orchestrate, outline, integrate | Opus-class |
| **results-analyst** | Parse `results/*.json`, build the results tables, compute nothing new unless the raw data supports it | Opus-class (numbers must be exact) |
| **figure-smith** | Regenerate ALL figures + the architecture diagram, aesthetically (see `references/figures.md`) | Sonnet-class (escalate if a plot is subtle) |
| **methods-writer** | Draft Method/Setup/Results/Discussion prose | Opus-class for Method + proofs; Sonnet-class for Setup boilerplate |
| **citation-verifier** | Web-verify EVERY citation is real (see `agents/citation-verifier.md`) | Opus-class |
| **integrity-auditor** | Hallucination + traceability + plagiarism audit (see `agents/integrity-auditor.md`) | Opus-class |
| **editor** | Final voice/consistency/LaTeX-compile pass (see `agents/editor.md`) | Opus-class |

Lock the section outline and the notation table **before** fanning out prose work, so agents don't contradict each other on symbols or structure.

## Step 2 — Regenerate every figure (don't reuse ugly ones)

The figure-smith regenerates **all** visuals fresh and aesthetically, from the real underlying data, per `references/figures.md`. This includes:

- Every data plot the results support (throughput curves, ablations, bar charts, distributions, etc.), styled consistently (see the house style in `references/figures.md`).
- A clean **system architecture diagram** (TikZ preferred for camera-ready feel; Graphviz/Mermaid rendered to PDF/SVG acceptable) — vector, legible, matching the paper's method.
- Any conceptual/schematic figure that would help a reader (e.g., an algorithm schematic) — only if faithful to the real method.

Rules: figures are **vector** (PDF/PGF) where possible for crisp Overleaf rendering; every figure has a real caption describing what it shows and what to conclude; **no figure may depict a number that isn't in the data**; if a figure is copied conceptually from another paper, it must be redrawn and cited. Save to `paper/figures/`.

## Step 3 — Write the paper (LaTeX, Overleaf-ready)

Follow the structure in `references/structure.md` (adapted to the venue). Core sections: Abstract → Introduction (with explicit contributions) → Background/Related Work → Method (formal, with notation) → Implementation → Experimental Setup → Results → Discussion/Limitations → Conclusion/Future Work → References.

**Voice** — the single most important stylistic instruction, detailed in `references/voice.md`: write like a strong masters student aiming for a PhD. That means genuine understanding shown through precise, plain language; honest hedging ("suggests," "in our setup," "we did not test X"); no hype, no filler transitions, no LLM tics (see the banned-phrases list in `references/voice.md`). Vary sentence length. Let the reasoning breathe. It should read like a person who cares about being right, not a model performing academia.

**Output**: a single well-organized `paper/main.tex` plus `paper/references.bib` and `paper/figures/`, structured so the user can **zip and upload to Overleaf and compile with no edits**. Use a standard, Overleaf-available document class for the chosen venue. Do not rely on a local LaTeX toolchain — the user compiles on Overleaf. (If a local `latexmk`/`pdflatex` happens to be available, do a test compile to catch errors, but never require it.)

## Step 4 — Verification passes (the point of this skill)

Run these in order; each has a dedicated agent spec. Do not skip.

1. **Citation verification** (`agents/citation-verifier.md`): every `\cite` maps to a real, web-verified source — correct title, authors, venue, year, arXiv ID/DOI confirmed against a live page. Any citation that cannot be verified is **removed**, and the sentence it supported is either re-cited to something real or cut. No fabricated references, ever.
2. **Scientific-validity + hallucination audit** (`agents/integrity-auditor.md`): every scientific/technical assertion is checked for correctness; every empirical sentence is traced to a specific file in the project (the "claim-to-source" pass). Anything unbacked is flagged and fixed or removed. Numbers in prose/tables/figures must match the source JSON exactly.
3. **Plagiarism/originality audit** (`agents/integrity-auditor.md`): no copied sentences or close paraphrases from sources; direct quotes < 15 words and rare; add an "Originality note." This is about genuine originality, not evading detectors — we do not obscure that AI assisted.
4. **Editor pass** (`agents/editor.md`): voice consistency, notation consistency, figure/table references resolve, LaTeX sanity, venue length compliance.

Produce `paper/VERIFICATION.md` summarizing what each pass found and fixed, with a per-claim traceability table and a per-citation verified-source table.

## Step 5 — Deliver

Present, at minimum: `paper/main.tex`, `paper/references.bib`, `paper/figures/`, `paper/VERIFICATION.md`, and a one-paragraph summary stating the venue, the headline result (with the source file it came from), how many citations were verified, and anything the user still needs to decide. Tell the user to zip `paper/` and upload to Overleaf. If a file-presentation tool exists, present the key files.

## Reference files (read when you reach that step)

- `references/structure.md` — full section-by-section paper structure and what each must contain.
- `references/voice.md` — the human-sounding writing guide + banned LLM phrasings. **Read before writing prose.**
- `references/figures.md` — figure house style, tooling, and the architecture-diagram guide. **Read before making figures.**
- `references/citations.md` — how to find, verify, and format citations; BibTeX conventions.
- `references/data_grounding.md` — the claim-to-source rule and what to do when data is missing.
- `references/venues.md` — document classes, page limits, and quirks per venue (arXiv/NeurIPS/ICML/ICLR/TMLR/workshop).
- `agents/` — full specs for each subagent (planner, results-analyst, figure-smith, methods-writer, citation-verifier, integrity-auditor, editor).
- `assets/main_template.tex` — a starting LaTeX skeleton with Param pre-filled.

## Non-negotiables (the spirit of the skill)

- **Truthful and neutral.** Report what happened, including negative or unimpressive results. No inflation.
- **Every number traces to a file.** If it isn't in the project's artifacts, it doesn't go in the paper.
- **Every citation is real and web-verified.** Fabricated references are the cardinal sin.
- **Original prose, human voice.** No plagiarism; no robotic academese; no anti-detector games.
- **Ask when unsure.** Missing data or ambiguous scope → ask the user, don't paper over it.
