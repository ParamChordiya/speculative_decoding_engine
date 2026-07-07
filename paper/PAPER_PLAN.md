# Paper plan

## Decisions (autonomous defaults; user asked for an arXiv paper, no yes/no prompts)

- **Venue:** arXiv preprint. No page limit; abstract, no venue banner.
- **Class / fonts:** `article` (11pt) + `lmodern` (T1). Latin Modern chosen over `times`/`mathptmx`
  because those pull Courier/rsfs metrics absent from a minimal TeX Live; `lmodern` compiles
  identically on Overleaf and on BasicTeX, so the local test-compile validates the shipped file.
- **Citations:** numeric `natbib` (`plainnat`, `sort&compress`).
- **Author:** Param Chordiya, Independent Researcher, param1111.chordiya@gmail.com (sole author).
- **Framing:** keep the existing honest scope — headline 1.61× at K=6 (plateau 1.52–1.61×),
  and the equally-weighted "3 of 5 configs decelerate" finding. No inflation.

## Section outline (locked)

Abstract → 1 Introduction (+contributions) → 2 Background & Related Work → 3 Method
(notation table, Algorithm 1, Proposition + proof sketch, greedy case, expected yield) →
4 Implementation (TikZ architecture Fig 1) → 5 Experimental Setup (config table) →
6 Results (6.1 equivalence, 6.2 throughput/K-sweep, 6.3 acceptance-by-position, 6.4 latency,
6.5 verify-not-parallel) → 7 Discussion & Limitations → 8 Conclusion & Future Work →
Originality Note → Reproducibility → References.

## Notation (locked; single system across the paper)

`p,q` target/draft dists · `V` vocab · `T` temperature · `K` speculation length ·
`x_i,q_i` i-th draft + its dist · `p_i` target dist at position i · `p_{K+1}` bonus ·
`r_i` accept draw · `a` last accepted index · `p'_{a+1}` adjusted resample · `α` acceptance rate.

## Figures / tables

- Fig 1 architecture (TikZ, in-tex). Fig 2 token overlay. Fig 3 (a) speedup bar (b) speedup-vs-K.
  Fig 4 acceptance-by-position. Figs 2–4 are vector PDFs from `figures/scripts/make_figures.py`.
- Table 1 notation · Table 2 configs · Table 3 main results (K=4) · Table 4 mixed_3b K-sweep.

## Citation targets (all verified — see VERIFICATION.md)

Speculative decoding: leviathan2023fast, chen2023accelerating, stern2018blockwise, cai2024medusa,
zhang2023draft. Serving: kwon2023efficient, yu2022orca. Quantization: frantar2023gptq, lin2024awq,
dettmers2023qlora, gerganov2023llamacpp. Models: qwen2024qwen25 (+4 HF cards), grattafiori2024llama3
(+2 HF cards), zhang2024tinyllama. Related: hinton2015distilling.

## Subagent roster + models used

| Agent | Role | Model tier | Outcome |
|---|---|---|---|
| planner (orchestrator) | discover, plan, author main.tex, integrate, compile | Opus | — |
| results-analyst | numbers extracted from `results/*.json` | Opus (done inline by orchestrator) | RSS drift caught & fixed |
| figure-smith | 5 vector PDFs from real data | Opus (done inline) | figures rendered + visually QA'd |
| method-code auditor | §3/§4 claims vs source | Sonnet-class subagent | 11 confirmed, 0 discrepancies |
| citation-verifier | web-verify every reference | Opus-class subagent | 21/21 verified, 0 corrections |
| integrity-auditor | number→artifact traceability | Opus-class subagent | see VERIFICATION.md |
| editor | voice/consistency/LaTeX/compile | Opus (done inline) | banned-phrase scan clean; compiles 15pp |

## Build

`cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` → `main.pdf`
(15 pp). Or zip `paper/` and upload to Overleaf (`main.tex` is the root).
