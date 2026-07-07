# Paper structure

Adapt to the venue (see `venues.md`), but this is the canonical CS/ML empirical-paper skeleton. Each section lists what it MUST contain. Keep section headings plain; don't restate the heading in the first sentence.

## Title
Specific and technical. Names the method and the finding, not a slogan. Avoid "A Novel..." and "Revolutionary...". Good shape: "\<Method\>: \<what it does\> and \<what we measured\> on \<setting\>."

## Abstract (150–250 words)
Problem → approach → single honest headline result *with scope* → correctness/validity guarantee. No citations, no hype. See `voice.md`.

## 1. Introduction
- The problem, concretely, with the mechanism of why it's hard (not just "X is important").
- The key idea in 2–3 sentences.
- **Contributions** as an explicit bulleted list — each contribution specific and verifiable ("an open, device-agnostic implementation of X"; "an empirical K-sweep on consumer hardware"; "a verified distribution-equivalence result"). Do not overclaim; every bullet must be delivered later.

## 2. Background & Related Work
- Enough background that a first-year grad student could follow the method.
- Position the work against real prior work (all web-verified citations). Say how this differs, honestly, including where it's a re-implementation rather than a new idea.
- Distinguish the regime/assumptions (e.g., memory-bandwidth-bound vs compute-bound; single-batch vs served).

## 3. Method
- Formal setup with a **notation table** if the math warrants it. Define every symbol before use.
- The algorithm precisely — pseudocode (algorithm2e or algorithmic) where it helps.
- Any correctness argument as a clearly labeled **proof sketch**, not a hand-wave. State assumptions.
- Explain *why* each non-obvious design choice is made (see `voice.md`). Typeset all equations fresh; never image-paste equations from other papers.

## 4. Implementation
- Architecture, with the **regenerated architecture figure** embedded (`\ref` it).
- Engineering specifics that matter for reproduction (precision, caching, device handling, libraries + versions).
- Keep it about *this* system; cite tools rather than describing them at length.

## 5. Experimental Setup
- Models, datasets/prompt sets (with counts), hardware (state exactly which machine ran which experiment), hyperparameters, seeds, warm-up policy.
- Precise metric definitions — a reader must be able to recompute each metric from the definition.
- Enough that the experiments are reproducible in principle.

## 6. Results
- Lead with the headline table (baseline vs method: the real numbers from `results/`).
- Embed every regenerated figure with a substantive caption (what it shows + what to conclude) and a paragraph of analysis in the text.
- Report negative/uninteresting results too. If something didn't help, say so.
- Every number must match its source artifact exactly (the integrity-auditor checks this).

## 7. Discussion & Limitations
- Interpret the results: *why* are they what they are? Tie to mechanism.
- Limitations, specific and honest (single model pair, no batched serving, timing caveats on MPS/CPU, small proof scale, etc.).
- Threats to validity.

## 8. Conclusion & Future Work
- One tight paragraph of what was shown (no new claims).
- Concrete, credible future directions — the things you'd actually do next.

## References
- BibTeX, consistent style, every entry web-verified (see `citations.md`). arXiv ID or DOI on each where it exists.

## Back matter (as appropriate)
- **Originality note** (short paragraph: prose is original, results are from this project's own runs, all external ideas cited, AI assistance not obscured).
- Optional appendix: extra plots, full hyperparameters, additional proofs. Appendices don't count against most page limits — move detail here rather than cutting it.

## Optional but nice
- A reproducibility statement (link to the repo, how to run).
- Broader-impact / ethics statement only if the venue requires it; keep it honest and non-boilerplate.
