#!/usr/bin/env python
"""Block 2 validation checkpoint (real models).

Loads the primary pair (HF fp16 draft + GGUF q4_k_m target), runs the
SpeculativeDecoder with K=4, T=0.8, seed=7, max_tokens=64 on a short prompt, and
prints per-round diagnostics (accepted count, bonus/resampled, the committed
draft/target token texts, and the running decoded text) plus an overall
acceptance rate and tokens/sec.

Usage: .venv/bin/python scripts/validate_decoder.py
Exit 0 on success; nonzero if the loop crashes or acceptance is exactly 0.
"""
from __future__ import annotations

import os
import sys

# Allow running as a bare script (`python scripts/validate_decoder.py`) without
# relying on the cwd being on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPT = "Explain why the sky is blue in two sentences."
K = 4
TEMPERATURE = 0.8
SEED = 7
MAX_TOKENS = 64


def _decode_tok(tokenizer, tok: int) -> str:
    try:
        return tokenizer.decode([tok])
    except Exception:
        return f"<{tok}>"


def main() -> int:
    try:
        from spec_decode.core.decoder import SpeculativeDecoder
        from spec_decode.models import registry
    except Exception as e:
        print(f"FAIL: import error: {e!r}")
        return 1

    print("Loading primary pair (HF fp16 draft + GGUF q4_k_m target)...")
    try:
        pair = registry.load_pair("primary")
    except Exception as e:
        print(f"FAIL: could not load the primary model pair: {e!r}")
        return 1

    tokenizer = pair.tokenizer
    print(f"  draft : {pair.draft.name}  (device={pair.draft.device})")
    print(f"  target: {pair.target.name}  (device={pair.target.device})")
    print(f"  shared vocab_size={pair.vocab_size}")
    print(f"\nPrompt: {PROMPT!r}")
    print(f"Config: K={K} T={TEMPERATURE} seed={SEED} max_tokens={MAX_TOKENS}\n")

    decoder = SpeculativeDecoder(pair, K=K)

    # Collect the committed (token, source, delta) stream to segment by round.
    stream: list[tuple[int, str, str]] = []
    decoder_cb = lambda tid, src, delta: stream.append((tid, src, delta))

    try:
        result = decoder.generate(
            PROMPT, max_tokens=MAX_TOKENS, K=K, temperature=TEMPERATURE,
            seed=SEED, on_token=decoder_cb,
        )
    except Exception as e:
        import traceback
        print("FAIL: SpeculativeDecoder.generate raised:")
        traceback.print_exc()
        return 1

    # ---- per-round diagnostics (segment the committed stream by iteration) ----
    idx = 0
    running = ""
    for i, it in enumerate(result.iterations, 1):
        expected = it.accepted + 1
        remaining = len(stream) - idx
        c = min(expected, remaining) if remaining > 0 else 0
        round_toks = stream[idx: idx + c]
        idx += c
        running += "".join(d for _, _, d in round_toks)

        accepted_texts = [_decode_tok(tokenizer, t) for t, s, _ in round_toks if s == "accepted"]
        tail = [(t, s) for t, s, _ in round_toks if s != "accepted"]
        tail_desc = ""
        if tail:
            tt, ts = tail[0]
            tail_desc = f"  {ts}={_decode_tok(tokenizer, tt)!r}"
        flag = "bonus" if it.bonus else ("resampled" if it.resampled else "-")
        print(
            f"round {i:2d}: drafted={it.k} accepted={it.accepted} [{flag}]"
            f"  accepted_draft={accepted_texts}{tail_desc}"
        )
        print(f"          text> {running!r}")
        if idx >= len(stream):
            break

    print("\n" + "=" * 70)
    print(f"Final text: {result.text!r}")
    print(f"finish_reason={result.finish_reason}  generated={result.generated_tokens} tokens")
    acc = result.acceptance_rate
    print(f"drafted={result.drafted}  accepted={result.accepted}  "
          f"acceptance_rate={acc:.3f}" if acc is not None else "acceptance_rate=None")
    print(f"ttft={result.ttft_s:.3f}s  total={result.total_time_s:.3f}s  "
          f"tokens/sec={result.tokens_per_second:.2f}")

    if acc is None or acc == 0.0:
        print("\nFAIL: acceptance rate is 0 (no drafted token was ever accepted).")
        return 1
    if not (0.40 <= acc <= 0.80):
        print(f"\nNOTE: acceptance {acc:.3f} outside the expected 0.40-0.80 band "
              "(not a hard failure).")
    print("\nOK: validate_decoder checkpoint passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
