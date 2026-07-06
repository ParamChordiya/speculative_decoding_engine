"""FROZEN shared contracts for the speculative decoding engine.

============================================================================
THIS FILE IS FROZEN. Do not edit. All blocks code against these contracts.
Any change must go through the orchestrator (see PLAN.md, decision 9).
============================================================================

Conventions that every block MUST follow
----------------------------------------
1.  Sampling math (probabilities, rejection sampling, multinomial draws) runs
    on **CPU in float32**, always, regardless of where the models run. All
    public model APIs therefore return logits as **CPU float32 tensors**.
    Randomness goes through an explicit ``torch.Generator`` (CPU) so runs are
    reproducible across CUDA / MPS / CPU.
2.  Token ids come from ONE shared Hugging Face tokenizer (``ModelPair.tokenizer``).
    Backends that have their own tokenizer (llama.cpp) are fed ids directly and
    must never re-tokenize text.
3.  ``vocab_size`` on ModelPair is the shared sampling width =
    ``min(draft.vocab_size, target.vocab_size)`` (models may pad lm_head
    differently). All distributions are sliced to ``[:vocab_size]`` before any
    sampling math. Validation asserts ``len(tokenizer) <= vocab_size``.
4.  Devices: use ``spec_decode.device.get_device()``; never hardcode "cuda".
    Timers must call ``model.synchronize()`` before reading a clock.

Decode-loop cache choreography (Block 2 implements exactly this)
----------------------------------------------------------------
Let ``seq`` = prompt ids + committed generated ids (list of ints).

Invariant at the top of each round: each model's KV cache holds some *prefix*
of ``seq`` (typically ``seq[:-1]``; after a fully-accepted round the draft
cache may be two short). Rounds proceed:

1. DRAFT:   missing = seq[draft.cache_len:]            # >= 1 token
            logits  = draft.extend(missing, logits="last")   -> q_1 basis
            sample d_1 from q_1; then for j = 2..K:
            q_j = draft.extend([d_{j-1}]); sample d_j.
            DraftResult.probs stacks q_1..q_K (post-temperature, CPU f32).
2. VERIFY:  missing = seq[target.cache_len:] + [d_1..d_K]    # last committed
            rows    = target.extend(missing, logits="all")   # token + drafts
            Take the LAST K+1 rows: row i (0-based) is the target distribution
            that predicts d_{i+1} for i < K; row K is the bonus distribution.
3. ACCEPT:  walk i = 1..K with (q_i, p_i, d_i); first rejection at position a+1
            discards d_{a+1}..d_K and resamples y from
            normalize(clamp(p_{a+1} - q_{a+1}, min=0)). If all K accepted,
            y is sampled from the bonus row. Emitted = [d_1..d_a, y].
4. COMMIT:  seq += emitted;
            target.truncate_cache(len(seq_before) + a)   # drop rejected KV
            draft.truncate_cache(len(seq_before) + a)    # no-op if shorter
            (truncate_cache(n) with n >= cache_len is a NO-OP by contract).
5. STOP:    if any emitted token is in stop_token_ids, cut at it (inclusive)
            and finish; trim so generated count never exceeds max_tokens.

Alignment note: the "last K+1 rows" rule is exactly the off-by-one the papers
require — the row at the position of the last *committed* token predicts d_1.

Frozen function signatures (implemented in the listed modules)
--------------------------------------------------------------
spec_decode/core/sampling.py:
    logits_to_probs(logits: Tensor[V] | Tensor[..., V], temperature: float) -> Tensor
        # T > 0: softmax(logits / T) in float32. T == 0: exact one-hot argmax.
    sample_from_probs(probs: Tensor[V], generator: torch.Generator | None) -> int
    compute_adjusted_distribution(target_probs: Tensor[V], draft_probs: Tensor[V]) -> Tensor[V]
        # normalize(clamp(target - draft, min=0)); if the residual is all zero
        # (measure-zero given a rejection occurred) fall back to target_probs.
    rejection_sample(draft_probs: Tensor[V], target_probs: Tensor[V],
                     draft_token: int, temperature: float,
                     generator: torch.Generator | None = None)
        -> tuple[bool, int | None]
        # probs are ALREADY temperature-scaled (via logits_to_probs).
        # accept iff r < min(1, p/q), r ~ U(0,1); q==0 & p>0 -> accept;
        # q==0 & p==0 -> reject. On reject return the resampled token from
        # compute_adjusted_distribution. temperature==0 uses the greedy rule:
        # accept iff argmax(target)==draft_token else emit argmax(target).

spec_decode/core/drafting.py:
    draft_n_tokens(model: SpecModel, seq: list[int], K: int, temperature: float,
                   generator: torch.Generator | None, vocab_size: int) -> DraftResult

spec_decode/core/verification.py:
    verify(model: SpecModel, seq: list[int], draft_tokens: list[int],
           temperature: float, vocab_size: int) -> VerifyResult

spec_decode/core/decoder.py:
    class SpeculativeDecoder:
        __init__(self, pair: ModelPair, K: int = DEFAULT_K)
        generate(self, prompt: str, max_tokens: int, K: int | None = None,
                 temperature: float = 1.0, seed: int | None = None,
                 on_token: Callable[[int, str, str], None] | None = None)
            -> GenerationResult
    class AutoregressiveBaseline:
        __init__(self, model: SpecModel, tokenizer)
        generate(...same signature, no K...) -> GenerationResult
        # token_sources all "baseline"; same RNG discipline (CPU generator).
    # Both apply the tokenizer chat template when the tokenizer has one.

spec_decode/models/pair.py:
    build_pair(draft: SpecModel, target: SpecModel, tokenizer) -> ModelPair
        # deep validation: tokenizer identity/round-trip across backends,
        # vocab width rules (convention 3), clear error on mismatch.

Benchmark JSON schema (results/*.json) — FROZEN
-----------------------------------------------
Per-run file ``results/<run_id>.json``::

    {
      "run_id": str, "timestamp": str, "machine": {"platform": str, "device": str},
      "mode": "baseline" | "speculative",
      "config": {"draft": str|null, "target": str, "backend": str, "K": int|null,
                 "temperature": float, "max_tokens": int, "seed": int,
                 "n_prompts": int, "config_name": str},
      "per_prompt": [{"prompt_idx": int, "gen_tokens": int, "wall_s": float,
                      "ttft_s": float, "tokens_per_s": float,
                      "drafted": int, "accepted": int,
                      "iterations": [[K, accepted, bonus01], ...],
                      "draft_s": float, "verify_s": float, "sampling_s": float}],
      "aggregate": {"tokens_per_s_mean": float, "tokens_per_s_std": float,
                    "ttft_mean_s": float, "acceptance_rate": float|null,
                    "accept_by_position": [float, ...] | null,
                    "time_split": {"draft_s": float, "verify_s": float,
                                    "sampling_s": float, "other_s": float},
                    "peak_rss_bytes": int, "peak_vram_bytes": int|null}
    }

``results/summary.json`` aggregates: one entry per run_id + speedup pairs
(speculative vs matching baseline), optimal K from the sweep, and the
equivalence-gate verdict copied from ``results/equivalence.json``.
Reports and plots read ONLY these files; no number is ever hardcoded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SAMPLING_DEVICE = "cpu"
SAMPLING_DTYPE = torch.float32
DEFAULT_K = 4
K_SWEEP = [1, 2, 4, 6, 8, 10, 12]


# ---------------------------------------------------------------------------
# Model abstraction (Block 1)
# ---------------------------------------------------------------------------
class SpecModel(ABC):
    """A causal LM usable as draft or target.

    Stateless API (validation / one-shot):
      - forward(input_ids)            full-sequence logits
      - generate_token(...)           sample one next token

    Stateful incremental API (the decode hot path):
      - reset_cache() / cache_len / extend(...) / truncate_cache(...)

    All returned logits are CPU float32 (convention 1).
    """

    # --- properties -------------------------------------------------------
    @property
    @abstractmethod
    def device(self) -> str:
        """'cuda' | 'mps' | 'cpu' (where the model computes)."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Width of the logits the model actually returns (incl. padding)."""

    @property
    @abstractmethod
    def eos_token_id(self) -> int:
        """Primary EOS id."""

    @property
    def stop_token_ids(self) -> set:
        """All ids that terminate generation (defaults to {eos_token_id})."""
        return {self.eos_token_id}

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable id, e.g. 'Qwen/Qwen2.5-0.5B-Instruct[fp16/mps]'."""

    # --- stateless --------------------------------------------------------
    @abstractmethod
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids (1, S) long, any device -> logits (1, S, V) CPU float32.

        Must not disturb the incremental cache state.
        """

    def generate_token(self, input_ids: torch.Tensor, temperature: float,
                       generator: Optional[torch.Generator] = None):
        """-> (token_id: int, full_distribution: Tensor[V] CPU float32).

        Default implementation in spec_decode/models/base.py uses forward()
        + logits_to_probs + sample_from_probs.
        """
        raise NotImplementedError

    # --- stateful incremental --------------------------------------------
    @abstractmethod
    def reset_cache(self) -> None:
        """Drop all cached state; cache_len becomes 0."""

    @property
    @abstractmethod
    def cache_len(self) -> int:
        """Number of tokens currently held in the KV cache."""

    @abstractmethod
    def extend(self, token_ids: Sequence[int], logits: str = "all") -> torch.Tensor:
        """Append token_ids to the cached sequence; run the model over them.

        Returns CPU float32 logits for the NEW positions only:
          logits == "all"  -> (len(token_ids), V)
          logits == "last" -> (1, V)
        Row j is the distribution predicting the token AFTER token_ids[j].
        """

    @abstractmethod
    def truncate_cache(self, new_len: int) -> None:
        """Roll the cache back to its first ``new_len`` tokens.

        MUST be a no-op when new_len >= cache_len. After truncation a
        subsequent extend() must produce logits identical to a fresh
        evaluation of the same full sequence (KV consistency contract —
        tested in tests/test_models.py).
        """

    # --- misc ---------------------------------------------------------------
    def synchronize(self) -> None:
        """Block until device work is done (for timing). Default: no-op."""
        return None


# ---------------------------------------------------------------------------
# Dataclasses shared across blocks
# ---------------------------------------------------------------------------
@dataclass
class DraftResult:
    """Output of draft_n_tokens."""
    tokens: List[int]                 # K sampled draft tokens
    probs: torch.Tensor               # (K, vocab_size) CPU f32, post-temperature


@dataclass
class VerifyResult:
    """Output of verify(): the last K+1 target distributions.

    probs[i] (i < K) is the target distribution predicting draft token i+1;
    probs[K] is the bonus distribution (position after the last draft token).
    """
    probs: torch.Tensor               # (K+1, vocab_size) CPU f32, post-temperature


@dataclass
class IterationStats:
    """Per-round record for metrics (acceptance-by-position derives from these)."""
    k: int
    accepted: int                     # 0..k draft tokens accepted this round
    bonus: bool                       # all k accepted -> bonus token emitted
    resampled: bool                   # a rejection occurred -> resampled token
    draft_time_s: float = 0.0
    verify_time_s: float = 0.0
    sampling_time_s: float = 0.0


# token_sources values:
SRC_ACCEPTED = "accepted"     # draft token accepted by target (CLI: green)
SRC_RESAMPLED = "resampled"   # rejection -> adjusted-distribution resample (yellow)
SRC_BONUS = "bonus"           # all-K-accepted bonus token from target (yellow)
SRC_BASELINE = "baseline"     # token from the autoregressive baseline


@dataclass
class GenerationResult:
    prompt: str
    prompt_token_ids: List[int]
    token_ids: List[int]              # generated tokens only (no prompt)
    token_sources: List[str]          # same length; SRC_* values above
    text: str                         # decoded generated text
    iterations: List[IterationStats]  # empty for baseline runs
    total_time_s: float = 0.0
    ttft_s: float = 0.0               # start of generate() -> first committed token
    finish_reason: str = "length"     # "length" | "stop"

    # -- derived ------------------------------------------------------------
    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def tokens_per_second(self) -> float:
        return self.generated_tokens / self.total_time_s if self.total_time_s > 0 else 0.0

    @property
    def drafted(self) -> int:
        return sum(it.k for it in self.iterations)

    @property
    def accepted(self) -> int:
        return sum(it.accepted for it in self.iterations)

    @property
    def acceptance_rate(self) -> Optional[float]:
        return (self.accepted / self.drafted) if self.drafted else None


@dataclass
class ModelPair:
    """Draft + target + the single shared tokenizer.

    Construct via spec_decode.models.pair.build_pair(), which performs deep
    tokenizer/vocab validation and computes the shared sampling vocab_size.
    """
    draft: SpecModel
    target: SpecModel
    tokenizer: Any
    vocab_size: int = 0               # shared sampling width (convention 3)

    def __post_init__(self):
        if self.vocab_size == 0:
            self.vocab_size = min(self.draft.vocab_size, self.target.vocab_size)
        if self.vocab_size != min(self.draft.vocab_size, self.target.vocab_size):
            raise ValueError("ModelPair.vocab_size must be min(draft, target) width")
        if len(self.tokenizer) > self.vocab_size:
            raise ValueError(
                f"Tokenizer has {len(self.tokenizer)} tokens but shared logit "
                f"width is only {self.vocab_size}: models do not share this "
                f"tokenizer. Draft and target MUST use identical tokenizers."
            )

    @property
    def stop_token_ids(self) -> set:
        return set(self.draft.stop_token_ids) | set(self.target.stop_token_ids)
