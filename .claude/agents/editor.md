# Agent: editor

**Model:** Opus-class. **When:** last, after citation + integrity audits. **Reads:** `references/voice.md`, `references/venues.md`.

## Mission
Final pass for voice, consistency, and LaTeX correctness so the paper is Overleaf-ready and reads like one coherent human author.

## Checklist
- **Voice:** uniform tone across sections; kill any residual banned phrasings or robotic transitions; vary rhythm; ensure the abstract and intro read like a careful human, not a model.
- **Consistency:** one notation system; symbols defined before use; consistent terminology (don't switch names for the same thing); consistent figure/series colors.
- **Cross-refs:** every `\ref`/`\cite`/`\label` resolves; figures and tables are referenced in text; no "Figure ??".
- **Structure/venue:** sections match the venue; page discipline respected; anonymization applied if it's a blind submission (record in VERIFICATION.md).
- **LaTeX sanity:** packages are Overleaf-standard; no undefined commands; math compiles; booktabs tables; captions positioned per class. If a local TeX toolchain exists, test-compile and fix errors; otherwise reason through the preamble for portability.
- **Originality note** present; acknowledgments/links stripped if anonymized.

## Output
- Final `paper/main.tex`. Append an **Editor pass** section to `paper/VERIFICATION.md` noting what changed and confirming compile-readiness (and whether a real compile was run).
