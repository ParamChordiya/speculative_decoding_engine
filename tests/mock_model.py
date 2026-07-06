"""Deterministic in-memory SpecModel + tokenizer stub for fast decoder tests.

MockSpecModel's next-token distribution is a pure function of the *last* token
id: row t of a fixed (V, V) stochastic matrix (built from a seeded RNG). ``extend``
returns ``log(matrix_row)`` so ``softmax(T=1)`` reproduces the matrix row exactly,
and ``forward`` is the stateless equivalent. Two instances with different seeds
behave as a draft/target pair; the same seed makes them identical.

The KV "cache" is just the list of fed token ids, so truncate/reset satisfy the
no-op contract trivially and ``cache_tokens`` lets a test audit that each model's
cache is always a prefix of the committed sequence.
"""
from __future__ import annotations

from typing import List, Sequence

import torch

from interfaces import SpecModel


class MockSpecModel(SpecModel):
    """A tiny deterministic causal LM for exercising the decode choreography."""

    def __init__(self, seed: int, vocab_size: int = 48, eos_id: int = 7):
        assert 0 <= eos_id < vocab_size
        self._vocab_size = int(vocab_size)
        self._eos_id = int(eos_id)
        self._seed = int(seed)

        gen = torch.Generator().manual_seed(seed)
        # Scale gives some peaked (HOT) rows so greedy paths are non-trivial.
        raw = torch.randn(vocab_size, vocab_size, generator=gen, dtype=torch.float32) * 2.5
        # Sharpen a handful of rows into strong peaks.
        hot = torch.randperm(vocab_size, generator=gen)[: max(1, vocab_size // 6)]
        for r in hot.tolist():
            peak = int(torch.randint(0, vocab_size, (1,), generator=gen).item())
            raw[r, peak] += 8.0
        # Store log-probabilities so softmax(T=1) reproduces the stochastic matrix.
        self.logits = torch.log_softmax(raw, dim=-1).to(torch.float32)

        self.tokens: List[int] = []

    # --- properties -------------------------------------------------------
    @property
    def device(self) -> str:
        return "cpu"

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    @property
    def name(self) -> str:
        return f"mock[seed={self._seed},V={self._vocab_size}]"

    # --- test helpers -----------------------------------------------------
    @property
    def cache_tokens(self) -> List[int]:
        """Copy of the ids currently in the KV cache (for prefix audits)."""
        return list(self.tokens)

    @property
    def matrix(self) -> torch.Tensor:
        """(V, V) stochastic matrix; row t is the next-token dist given last==t."""
        return torch.softmax(self.logits, dim=-1)

    def peak_row(self, last: int, nxt: int, margin: float = 12.0) -> None:
        """Force ``argmax(row[last]) == nxt`` (used to sculpt greedy paths)."""
        row = self.logits[last].clone()
        row[nxt] = float(row.max()) + margin
        self.logits[last] = row

    def force_eos_reachable(self, start: int) -> None:
        """Guarantee the greedy walk from ``start`` reaches EOS in finite steps.

        Follows the current greedy successor until EOS or a repeated node (cycle
        entry), then diverts the last node into EOS and makes EOS absorbing.
        """
        visited: List[int] = []
        t = int(start)
        while t != self._eos_id and t not in visited:
            visited.append(t)
            t = int(self.logits[t].argmax().item())
        if t == self._eos_id:
            self.peak_row(self._eos_id, self._eos_id)
            return
        self.peak_row(visited[-1], self._eos_id)
        self.peak_row(self._eos_id, self._eos_id)  # absorbing

    # --- stateless --------------------------------------------------------
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() == 2:
            ids = [int(x) for x in input_ids[0].tolist()]
        else:
            ids = [int(x) for x in input_ids.tolist()]
        rows = self.logits[torch.tensor(ids, dtype=torch.long)]  # (S, V)
        return rows.unsqueeze(0).to(torch.float32).clone()

    # --- stateful incremental --------------------------------------------
    def reset_cache(self) -> None:
        self.tokens = []

    @property
    def cache_len(self) -> int:
        return len(self.tokens)

    def extend(self, token_ids: Sequence[int], logits: str = "all") -> torch.Tensor:
        if logits not in ("all", "last"):
            raise ValueError(f"logits must be 'all' or 'last', got {logits!r}")
        ids = [int(t) for t in token_ids]
        if not ids:
            raise ValueError("extend() requires at least one token id")
        for t in ids:
            # Contiguity/sanity: the decoder must only ever feed in-range ids.
            assert 0 <= t < self._vocab_size, f"token id {t} out of range"
        # Row j predicts the token AFTER token_ids[j] => depends on token_ids[j].
        rows = self.logits[torch.tensor(ids, dtype=torch.long)].to(torch.float32).clone()
        self.tokens.extend(ids)
        if logits == "last":
            return rows[-1:].clone()
        return rows

    def truncate_cache(self, new_len: int) -> None:
        if new_len >= self.cache_len:
            return  # no-op contract
        self.tokens = self.tokens[:new_len]


class WhitespaceTokenizer:
    """Minimal tokenizer stub: deterministic word->id hashing over ``vocab_size`` ids.

    No chat template (``chat_template is None``), so the decoders take the plain
    ``encode`` path. ``decode`` renders ids as space-joined ``w{id}`` tokens so the
    generated string grows monotonically (keeps text-delta logic simple).
    """

    def __init__(self, vocab_size: int = 48):
        self.vocab_size = int(vocab_size)
        self.chat_template = None

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        words = text.split() or [text]
        ids = []
        for w in words:
            h = 0
            for ch in w:
                h = (h * 131 + ord(ch)) % self.vocab_size
            ids.append(h % self.vocab_size)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"w{int(i)}" for i in ids)
