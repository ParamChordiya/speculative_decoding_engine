# Venues: document classes, limits, and conventions

Ask the user where they're publishing before scaffolding, then match the class here. All of these compile on Overleaf without a local toolchain. When in doubt about the *current* style-file version or page limit for a given year, web-search the venue's official "call for papers" / "author kit" page — these change annually.

## Default: arXiv preprint
- No official class required. Best choice: a clean, self-contained class. Two solid options:
  - **`article`** with a well-set preamble (geometry, natbib, hyperref, booktabs, amsmath, algorithm2e, graphicx, xcolor) — maximal portability.
  - The community **`arxiv.sty`** preprint style (the "Preprint. Under review." look) if the user wants that aesthetic.
- No page limit. Numeric or author-year citations both fine; author-year (`natbib`, `plainnat`) reads well for preprints.
- Include an abstract, no venue banner. This is the safe default if the user is unsure.

## NeurIPS
- Use the official **`neurips_<year>.sty`** (download the current author kit; confirm the year's file via the NeurIPS site).
- Camera-ready is typically **9 content pages** + unlimited references/appendix; submission has its own limit — verify for the year.
- **Numeric** citations, `\usepackage[numbers]{natbib}` per the style. Anonymize for submission (`\usepackage{neurips_<year>}` without `final`).
- Has a required checklist and optional broader-impact — confirm current requirements.

## ICML
- Official **`icml<year>.sty`** + `icml<year>.bst`. Two-column? No — ICML is single-column, specific format; use the kit.
- ~8 pages + references/appendix (verify per year). Numeric citations via the provided style.
- Anonymize for submission (`\usepackage{icml<year>}`; add `accepted` for camera-ready).

## ICLR
- Official **`iclr<year>_conference.sty`**. Single-column.
- ~9 pages typical (verify). Author-year citations (natbib). Anonymize for double-blind submission.

## TMLR (Transactions on Machine Learning Research)
- Official **TMLR class** (based on the JMLR style). No hard page limit — length should fit the contribution.
- Not anonymous by default at acceptance, but submission is double-blind — use the anonymized option during review.
- Good fit for independent researchers and rolling submission; a strong default if the user wants a real peer-reviewed venue without the conference cycle.

## Workshops (NeurIPS/ICML/ICLR workshops)
- Usually reuse the parent conference's style with a shorter limit (**4–6 pages** typical). Confirm the specific workshop's page limit and whether it's archival.
- Lower bar, faster review — a good entry point. Structure can be lighter (sometimes merge Background into Intro).

## Cross-cutting

- **hyperref** last (or per class guidance) so links work; **booktabs** for tables (no vertical rules, use `\toprule/\midrule/\bottomrule`); **algorithm2e** or **algorithmic** for pseudocode; **amsmath/amssymb** for math; **graphicx** for figures; **xcolor** for the palette.
- Keep the preamble portable — avoid packages not on Overleaf's default TeX Live.
- For anonymized submissions, strip the hardcoded author block and any self-identifying links/acknowledgments; keep a note in `VERIFICATION.md` that anonymization was applied.
- Tables and figures: `\centering`, `booktabs`, captions positioned per class convention (below figures, above tables is common).

## What to do

1. Ask the user the venue.
2. If it's a real conference/journal, web-search the current author kit and use the official class (don't guess the filename/year).
3. If "just a PDF" or unsure → arXiv-style `article` default.
4. Set citations, page discipline, and anonymization accordingly, and record the choice in `PAPER_PLAN.md`.
