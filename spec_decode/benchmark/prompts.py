"""Vendored benchmark prompt set (offline, reproducible -- CLAUDE.md convention 7).

100 fixed instruction-style prompts live in ``prompts_data.json`` next to this
file: a mix of explain / summarize-a-paragraph / creative / reasoning / code /
how-to / comparison prompts of varying length, ids 0-99 in a fixed order. No
network access, no dataset download, at benchmark time -- everything needed is
already on disk.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

_DATA_PATH = Path(__file__).with_name("prompts_data.json")


@lru_cache(maxsize=1)
def _load_all() -> List[dict]:
    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    records = sorted(records, key=lambda r: r["id"])
    ids = [r["id"] for r in records]
    if ids != list(range(len(records))):
        raise ValueError(
            f"{_DATA_PATH} must contain contiguous ids 0..{len(records) - 1}; got {ids}"
        )
    return records


def load_prompts(n: Optional[int] = None, offset: int = 0) -> List[str]:
    """Return prompt texts in deterministic id order.

    Args:
        n: number of prompts to return (default: all). Raises if `offset + n`
           exceeds the vendored set size.
        offset: starting index (id) into the fixed order.
    """
    records = _load_all()
    total = len(records)
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if n is None:
        n = total - offset
    if offset + n > total:
        raise ValueError(
            f"requested prompts [{offset}:{offset + n}) but only {total} are vendored"
        )
    return [r["prompt"] for r in records[offset:offset + n]]
