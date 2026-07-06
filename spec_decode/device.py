"""Device selection helpers (convention 4: never hardcode 'cuda').

Used by model loaders to pick a compute device/dtype and by the decode loop
to synchronize before reading a clock for timing.
"""
from __future__ import annotations

import torch


def get_device() -> str:
    """Best available device: 'cuda' > 'mps' > 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device: str) -> torch.dtype:
    """float16 on accelerators, float32 on cpu (matmul-friendly defaults)."""
    if device in ("cuda", "mps"):
        return torch.float16
    return torch.float32


def synchronize(device: str) -> None:
    """Block until pending device work completes (for accurate timing)."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    # cpu: no-op
