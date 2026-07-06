"""Block 2 decode loop: SpeculativeDecoder (draft-then-verify) + AutoregressiveBaseline.

Both implement the FROZEN signatures in ``interfaces.py`` and share the same
tokenization / RNG / stop / timing discipline. The speculative loop is the exact
"Decode-loop cache choreography" from interfaces.py; the baseline is the
deliberately-boring reference the equivalence gate compares against.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional

import torch

from interfaces import (
    DEFAULT_K,
    SRC_ACCEPTED,
    SRC_BASELINE,
    SRC_BONUS,
    SRC_RESAMPLED,
    GenerationResult,
    IterationStats,
    ModelPair,
    SpecModel,
)
from spec_decode.core.drafting import draft_n_tokens
from spec_decode.core.sampling import logits_to_probs, rejection_sample, sample_from_probs
from spec_decode.core.verification import verify

OnToken = Callable[[int, str, str], None]


# ---------------------------------------------------------------------------
# Shared helpers (identical tokenization + RNG for both decoders)
# ---------------------------------------------------------------------------
def _tokenize_prompt(tokenizer, prompt: str) -> List[int]:
    """Turn a prompt string into ids, applying the chat template if present.

    If ``tokenizer.chat_template`` is not None, wrap the prompt as a single user
    turn with ``add_generation_prompt=True``; otherwise plain ``encode``. Both
    decoders call this so their prompt ids are byte-for-byte identical.
    """
    if getattr(tokenizer, "chat_template", None) is not None:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    else:
        ids = tokenizer.encode(prompt)
    return _flatten_ids(ids)


def _flatten_ids(ids) -> List[int]:
    """Normalize a tokenizer return value to a flat list of int ids.

    Handles the plain-list path as well as transformers' BatchEncoding / dict
    return (newer versions of apply_chat_template return ``{"input_ids": ...}``)
    and a batched ``[[...]]`` shape.
    """
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):  # torch.Tensor / np.ndarray
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):  # batched -> first row
        ids = ids[0]
    return [int(t) for t in ids]


def _make_generator(seed: Optional[int]) -> Optional[torch.Generator]:
    """CPU generator seeded with ``seed`` (None -> None, i.e. default RNG)."""
    if seed is None:
        return None
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def _text_delta(tokenizer, token_ids: List[int], prev_text: str) -> tuple[str, str]:
    """Return (full_text, delta) for the growing generated string.

    ``full_text`` is ``decode(token_ids)``; ``delta`` is the suffix beyond
    ``prev_text``. Decoding the whole prefix each step (rather than per-token)
    keeps multi-byte BPE sequences intact.
    """
    full_text = tokenizer.decode(token_ids)
    if full_text.startswith(prev_text):
        delta = full_text[len(prev_text):]
    else:
        # Rare BPE re-segmentation changed an earlier char; surface the whole tail.
        delta = full_text
    return full_text, delta


# ---------------------------------------------------------------------------
# Speculative decoder
# ---------------------------------------------------------------------------
class SpeculativeDecoder:
    """Draft-then-verify speculative decoding over a validated ModelPair."""

    def __init__(self, pair: ModelPair, K: int = DEFAULT_K):
        self.pair = pair
        self.draft = pair.draft
        self.target = pair.target
        self.tokenizer = pair.tokenizer
        self.vocab_size = pair.vocab_size
        self.K = K

    def generate(self, prompt: str, max_tokens: int, K: Optional[int] = None,
                 temperature: float = 1.0, seed: Optional[int] = None,
                 on_token: Optional[OnToken] = None) -> GenerationResult:
        eff_K = self.K if K is None else K
        assert eff_K >= 1, "K must be >= 1"

        vocab_size = self.vocab_size
        stop_ids = set(self.pair.stop_token_ids)
        g = _make_generator(seed)

        prompt_ids = _tokenize_prompt(self.tokenizer, prompt)

        start = time.perf_counter()

        # --- reset + prefill: caches hold prompt_ids[:-1]; seq holds prompt_ids ---
        self.draft.reset_cache()
        self.target.reset_cache()
        if len(prompt_ids) > 1:
            self.draft.extend(prompt_ids[:-1], logits="last")
            self.target.extend(prompt_ids[:-1], logits="last")

        seq: List[int] = list(prompt_ids)
        token_ids: List[int] = []
        token_sources: List[str] = []
        iterations: List[IterationStats] = []
        prev_text = ""
        ttft_s = 0.0
        finish_reason = "length"

        while len(token_ids) < max_tokens:
            n_before = len(seq)

            # 1. DRAFT ---------------------------------------------------------
            t0 = time.perf_counter()
            draft_res = draft_n_tokens(self.draft, seq, eff_K, temperature, g, vocab_size)
            self.draft.synchronize()
            t1 = time.perf_counter()

            # 2. VERIFY --------------------------------------------------------
            verify_res = verify(self.target, seq, draft_res.tokens, temperature, vocab_size)
            self.target.synchronize()
            t2 = time.perf_counter()

            # 3. ACCEPT walk (sampling segment) --------------------------------
            q = draft_res.probs      # (K, V)
            p = verify_res.probs     # (K+1, V)
            d = draft_res.tokens
            accepted = 0
            emitted: List[int] = []
            sources: List[str] = []
            bonus = False
            resampled = False

            for i in range(eff_K):
                ok, resample_tok = rejection_sample(q[i], p[i], d[i], temperature, g)
                if ok:
                    emitted.append(d[i])
                    sources.append(SRC_ACCEPTED)
                    accepted += 1
                else:
                    emitted.append(int(resample_tok))
                    sources.append(SRC_RESAMPLED)
                    resampled = True
                    break
            else:
                # All eff_K accepted -> bonus token from the bonus row p[K].
                bonus_row = p[eff_K]
                if temperature == 0:
                    y = int(bonus_row.argmax().item())
                else:
                    y = sample_from_probs(bonus_row, g)
                emitted.append(y)
                sources.append(SRC_BONUS)
                bonus = True
            t3 = time.perf_counter()

            # 4. COMMIT emitted tokens (with stop / max_tokens trimming) --------
            finished = False
            for tok, src in zip(emitted, sources):
                if len(token_ids) >= max_tokens:
                    finished = True
                    finish_reason = "length"
                    break
                seq.append(tok)
                token_ids.append(tok)
                token_sources.append(src)
                full_text, delta = _text_delta(self.tokenizer, token_ids, prev_text)
                prev_text = full_text
                if on_token is not None:
                    on_token(tok, src, delta)
                if tok in stop_ids:
                    finished = True
                    finish_reason = "stop"
                    break
                if len(token_ids) >= max_tokens:
                    finished = True
                    finish_reason = "length"
                    break

            # Drop rejected KV: keep prefix seq_before + d_1..d_accepted. The
            # min() keeps the cache a valid prefix of seq even when a stop/trim
            # committed fewer than `accepted` tokens (terminal round only); in a
            # normal round it equals n_before + accepted exactly (interfaces.py
            # step 4). truncate_cache is a no-op on the shorter draft cache.
            trunc_len = min(n_before + accepted, len(seq))
            self.target.truncate_cache(trunc_len)
            self.draft.truncate_cache(trunc_len)

            iterations.append(IterationStats(
                k=eff_K,
                accepted=accepted,
                bonus=bonus,
                resampled=resampled,
                draft_time_s=t1 - t0,
                verify_time_s=t2 - t1,
                sampling_time_s=t3 - t2,
            ))

            if ttft_s == 0.0 and token_ids:
                ttft_s = time.perf_counter() - start

            if finished:
                break

        total_time_s = time.perf_counter() - start
        return GenerationResult(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            token_ids=token_ids,
            token_sources=token_sources,
            text=self.tokenizer.decode(token_ids),
            iterations=iterations,
            total_time_s=total_time_s,
            ttft_s=ttft_s,
            finish_reason=finish_reason,
        )


# ---------------------------------------------------------------------------
# Autoregressive baseline (reference implementation)
# ---------------------------------------------------------------------------
class AutoregressiveBaseline:
    """Plain target-only greedy/stochastic decoding: the equivalence reference."""

    def __init__(self, model: SpecModel, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = model.vocab_size

    def generate(self, prompt: str, max_tokens: int, temperature: float = 1.0,
                 seed: Optional[int] = None,
                 on_token: Optional[OnToken] = None) -> GenerationResult:
        vocab_size = self.vocab_size
        stop_ids = set(self.model.stop_token_ids)
        g = _make_generator(seed)

        prompt_ids = _tokenize_prompt(self.tokenizer, prompt)

        start = time.perf_counter()
        self.model.reset_cache()

        seq: List[int] = list(prompt_ids)
        token_ids: List[int] = []
        token_sources: List[str] = []
        prev_text = ""
        ttft_s = 0.0
        finish_reason = "length"

        # Prefill the whole prompt; last row predicts the first generated token.
        row = self.model.extend(prompt_ids, logits="last")[0, :vocab_size]
        self.model.synchronize()

        while len(token_ids) < max_tokens:
            probs = logits_to_probs(row, temperature)
            if temperature == 0:
                tok = int(probs.argmax().item())
            else:
                tok = sample_from_probs(probs, g)

            seq.append(tok)
            token_ids.append(tok)
            token_sources.append(SRC_BASELINE)
            full_text, delta = _text_delta(self.tokenizer, token_ids, prev_text)
            prev_text = full_text
            if on_token is not None:
                on_token(tok, SRC_BASELINE, delta)
            if ttft_s == 0.0:
                ttft_s = time.perf_counter() - start

            if tok in stop_ids:
                finish_reason = "stop"
                break
            if len(token_ids) >= max_tokens:
                finish_reason = "length"
                break

            row = self.model.extend([tok], logits="last")[0, :vocab_size]
            self.model.synchronize()

        total_time_s = time.perf_counter() - start
        return GenerationResult(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            token_ids=token_ids,
            token_sources=token_sources,
            text=self.tokenizer.decode(token_ids),
            iterations=[],
            total_time_s=total_time_s,
            ttft_s=ttft_s,
            finish_reason=finish_reason,
        )
