# Citations: real, web-verified, correctly formatted

Fabricated or wrong citations are the cardinal sin of an AI-written paper. Every reference must correspond to a real work, verified against a live source, with correct metadata.

## The verification standard

A citation is "verified" only when you have, via **web search / web fetch**, confirmed against a primary source (arXiv abstract page, the publisher/venue page, DBLP, or the official proceedings):

- exact **title**
- **author list** (correct names, order)
- **venue and year** (e.g., "ICML 2023", "SOSP 2023", "arXiv preprint 2023")
- **arXiv ID and/or DOI** where one exists

Do not rely on memory for any of these fields — model memory of citation metadata is frequently wrong (mangled author lists, wrong years, invented arXiv IDs). Search and confirm each one. Prefer the canonical arXiv or official venue entry over blog reposts, slides, or secondary summaries.

## Process

1. While drafting, mark each place a citation is needed with a placeholder note of *what claim* it supports.
2. For each needed citation, search for the actual paper. Open the primary page. Extract the verified fields.
3. If a work can't be found or confirmed, **do not cite it** — either find a real source for the claim or remove/soften the claim so it needs no citation. Never fill a gap with a plausible-looking but unconfirmed reference.
4. Cite tools and models you actually used (their papers or model cards): the framework, the quantization method, the base models. Cite them for what they are, not for claims they don't make.
5. Build `references.bib` from the verified fields only.

## BibTeX conventions

- Use consistent entry types: `@inproceedings` for conference papers, `@article` for journals/TMLR, `@misc` with `howpublished`/`eprint` for arXiv-only works.
- Include `eprint` + `archivePrefix = {arXiv}` (and `doi` when present) so links resolve.
- Consistent key scheme: `firstauthorlastname_year_keyword` (e.g., `leviathan_2023_speculative`).
- Don't pad the bibliography. Every entry must be cited in the text; every in-text `\cite` must resolve to an entry.

Example verified entry shape (fill from your own verification, don't copy blindly):

```bibtex
@inproceedings{leviathan_2023_speculative,
  title     = {Fast Inference from Transformers via Speculative Decoding},
  author    = {Leviathan, Yaniv and Kalman, Matan and Matias, Yossi},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year      = {2023},
  eprint    = {2211.17192},
  archivePrefix = {arXiv}
}
```

(Confirm every field above against the live arXiv/ICML page before trusting it — this is an illustration of *format*, not a pre-verified fact.)

## In-text citation style

- Match the venue's natbib/biblatex convention (numeric for NeurIPS/ICML camera-ready, author-year for many others — see `venues.md`).
- Cite the idea's real originator, not a convenient secondary source.
- Don't over-cite a single sentence; one well-chosen citation beats five.

## Output for the verification report

The citation-verifier produces a table in `paper/VERIFICATION.md`: each citation key, the claim it supports, the verified source URL, and the confirmed year/venue/ID. Any citation that was removed for non-verifiability is listed with the claim that was cut or re-sourced.
