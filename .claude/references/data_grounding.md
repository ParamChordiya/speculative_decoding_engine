# Data grounding: every claim traces to a real artifact

This is the core anti-hallucination mechanism. The paper is only as trustworthy as the link between its sentences and the project's actual files.

## The claim-to-source rule

Every **empirical** sentence in the paper (any number, comparison, trend, or "we observed X") must trace to a specific artifact in the project — a `results/*.json`, a log, a figure's underlying data file. Every **scientific/technical** claim (how a method behaves, what a prior result showed) must trace to either the project's own results or a **web-verified citation**.

During the integrity audit, build a **traceability table** in `paper/VERIFICATION.md`:

| Claim (short) | Location in paper | Source artifact / citation | Match? |
|---|---|---|---|
| "1.9× speedup at K=4" | §6, Table 1 | results/summary.json → speedup.k4 | exact |
| "acceptance falls with position" | §6, Fig 3 | results/accept_by_pos.json | exact |
| "verification is a single forward pass" | §3 | method (code: core/verification.py) | consistent |

Anything that can't be filled in is a problem: either fix the number to match the source, add the missing citation, or **cut the claim.**

## Numbers must match exactly

The number in the prose, the number in the table, and the number in the source JSON must be identical (modulo stated rounding). No "approximately 2×" when the file says 1.74×. No rounding that flatters. If you round for readability, round honestly and consistently, and keep full precision available in an appendix or the artifact.

## When required data is missing — ASK, don't invent

If the paper needs something the project doesn't contain — an ablation that was never run, a baseline that wasn't measured, the data behind a figure you want to draw — do **not** fabricate it or "estimate" it into existence. Instead:

1. Note exactly what's missing and what claim it would support.
2. Ask the user, concretely: "To support the claim that X, I need Y (e.g., the per-K latency breakdown). I don't see it in `results/`. Can you point me to it, or should we (a) generate it by running \<the relevant script\>, or (b) drop that claim from the paper?"
3. Proceed only on the user's answer. If they want it generated and the project has the code to generate it, offer to run it. If not, cut the claim cleanly — a smaller true paper beats a bigger padded one.

## Method claims vs. result claims

- **Method** claims (what the algorithm does, why a design choice is correct) trace to the **code** and, for correctness arguments, to a proof sketch + the relevant citation. Confirm the prose matches what the code actually does — read the source, don't trust the README's description alone.
- **Result** claims trace to **measured artifacts**. If the method section says something the experiments didn't test, mark it clearly as untested/expected rather than claiming it as a finding.

## The honesty defaults

- Report negative results and non-effects. "Increasing K beyond 8 reduced throughput in our setup" is a real, useful finding.
- Prefer "in our experiments" / "on this model pair" to universal claims.
- If a result is noisy or from a single run, say so and don't over-interpret.
