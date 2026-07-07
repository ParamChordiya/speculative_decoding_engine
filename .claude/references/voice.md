# Voice: writing like a strong masters student heading to a PhD

Read this before writing any prose. The goal is writing that reads like a careful, curious human researcher — someone who understands the work deeply and is trying hard to be *correct and clear*, not to sound impressive. Reviewers can smell both hype and machine-generated filler; avoid both.

## The target persona

A masters student applying to PhD programs, writing their first serious paper. They are: technically precise, a little humble, genuinely excited about the idea but disciplined about claims, and allergic to overstatement. They explain *why* things matter, not just *that* they were done. They admit what they didn't test. They write the way they'd explain the work to a sharp labmate over coffee — then tighten it into publication prose.

## Concrete style rules

**Precision over flourish.** Prefer the specific to the grand. Not "revolutionary speedups" — "a 1.9× throughput improvement in our single-batch setup." Every adjective should earn its place.

**Honest hedging.** Use "suggests," "indicates," "in our experiments," "we observe," "appears to." Reserve "demonstrates" and "proves" for things actually proven. State scope explicitly: "on this model pair," "for greedy decoding," "at batch size 1."

**Vary rhythm.** Mix short declarative sentences with longer explanatory ones. Uniform sentence length is the strongest tell of machine writing. Read a paragraph aloud in your head — if every sentence has the same shape, break it up.

**Explain the why.** When you introduce a method choice, give the reason a human would: "We resample from the adjusted distribution rather than the raw target because sampling from the target directly would double-count the draft model's mass and bias the output." Reasoning that shows understanding is what separates a PhD-track write-up from a summary.

**Own the reasoning with "we."** Use first-person plural for choices and observations ("we found," "we chose," "we were surprised that"). It's standard in ML papers and reads human. A measured note of genuine surprise or a small dead-end, honestly reported, makes a paper more credible, not less.

**Concede limitations plainly.** A short, specific limitations discussion ("we evaluated a single model pair and did not test batched serving, where the accept/reject bookkeeping interacts with scheduling in ways we haven't measured") builds far more trust than a paper that pretends to be complete.

## Banned phrasings and tics

Do not use these. They are the fingerprints of generic LLM writing and will make the paper read as machine-generated:

- "delve into," "dive into," "deep dive"
- "it's worth noting that," "it is important to note," "notably," "importantly" (as sentence-openers, repeatedly)
- "in today's fast-paced / rapidly evolving world of..."
- "leverage" (as a verb meaning "use") — say "use"
- "robust," "seamless," "powerful," "cutting-edge," "state-of-the-art" used as vague praise rather than measured claims
- "plays a crucial/pivotal/vital role"
- "a testament to," "underscores the importance of"
- "furthermore, moreover, additionally" stacked as mechanical connectives
- "unlock," "harness," "supercharge," "revolutionize," "game-changer"
- "elevate," "empower," "streamline"
- "the landscape of," "navigate the complexities of"
- "boasts," "showcases," "highlights" (as filler verbs)
- em-dash-and-restate constructions used reflexively
- Rule-of-three lists everywhere ("faster, cheaper, and simpler") as a default rhythm
- "not only... but also" as a habitual construction
- opening a paragraph with "In this section, we will..." (just do the thing)
- hollow topic sentences that restate the section heading

## Abstract-specific

150–250 words depending on venue. State: the problem, what you did, the single most honest headline result *with its scope*, and the correctness/validity guarantee if there is one. No citations in the abstract. No hype adjectives. A reader should finish it knowing exactly what the paper delivers and what it doesn't claim.

## A quick before/after

**Machine-flavored:** "In this work, we delve into the powerful technique of speculative decoding, which unlocks seamless and robust speedups by leveraging a lightweight draft model to supercharge inference."

**Human, PhD-track:** "Speculative decoding accelerates autoregressive generation by letting a small draft model propose several tokens that the large model then verifies in a single pass. We implement the method from scratch and measure where its speedup actually comes from — and where the overhead hides — on consumer hardware."

## Final read-through

Before declaring the prose done, reread as if you were a skeptical reviewer: Is any sentence claiming more than the data supports? Does any paragraph sound like it could have been written about any paper? Is the notation consistent? Would a human researcher actually phrase it this way? Fix what fails.
